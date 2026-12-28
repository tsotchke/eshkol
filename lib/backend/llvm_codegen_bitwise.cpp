// Extracted modular LLVM codegen translation unit (zero behavior change).
#include "llvm_codegen_tu_prelude.h"

#ifdef ESHKOL_LLVM_BACKEND_ENABLED

Value* EshkolLLVMCodeGen::codegenNot(const eshkol_operations_t* op) {
        return flow_->codegenNot(op);
    }

Value* EshkolLLVMCodeGen::codegenWhen(const eshkol_operations_t* op) {
        return flow_->codegenWhen(op);
    }

Value* EshkolLLVMCodeGen::codegenUnless(const eshkol_operations_t* op) {
        return flow_->codegenUnless(op);
    }

Value* EshkolLLVMCodeGen::emitBitwiseBignumDispatch(Value* a, Value* b, int op_code, const char* int_op_name) {
        Value* is_bn_a = isHeapSubtype(a, HEAP_SUBTYPE_BIGNUM);
        Value* is_bn_b = isHeapSubtype(b, HEAP_SUBTYPE_BIGNUM);
        Value* either_bn = builder->CreateOr(is_bn_a, is_bn_b);

        Function* func = builder->GetInsertBlock()->getParent();
        BasicBlock* bn_bb = BasicBlock::Create(*context, std::string(int_op_name) + "_bignum", func);
        BasicBlock* int_bb = BasicBlock::Create(*context, std::string(int_op_name) + "_int", func);
        BasicBlock* merge_bb = BasicBlock::Create(*context, std::string(int_op_name) + "_merge", func);

        builder->CreateCondBr(either_bn, bn_bb, int_bb);

        // Bignum path: call runtime
        builder->SetInsertPoint(bn_bb);
        Value* arena_ptr = getArenaPtr();
        Value* a_alloca = builder->CreateAlloca(tagged_value_type);
        Value* b_alloca = builder->CreateAlloca(tagged_value_type);
        Value* r_alloca = builder->CreateAlloca(tagged_value_type);
        builder->CreateStore(a, a_alloca);
        builder->CreateStore(b, b_alloca);
        FunctionType* fn_type = FunctionType::get(void_type,
            {ptr_type, ptr_type, ptr_type, int32_type, ptr_type}, false);
        FunctionCallee bn_fn = module->getOrInsertFunction("eshkol_bignum_bitwise_tagged", fn_type);
        builder->CreateCall(bn_fn, {arena_ptr, a_alloca, b_alloca,
            ConstantInt::get(int32_type, op_code), r_alloca});
        Value* bn_result = builder->CreateLoad(tagged_value_type, r_alloca);
        builder->CreateBr(merge_bb);
        BasicBlock* bn_exit = builder->GetInsertBlock();

        // Int64 path
        builder->SetInsertPoint(int_bb);
        Value* a_int = tagged_->unpackInt64(a);
        Value* b_int = tagged_->unpackInt64(b);
        Value* int_result_raw;
        if (op_code == 0) int_result_raw = builder->CreateAnd(a_int, b_int);
        else if (op_code == 1) int_result_raw = builder->CreateOr(a_int, b_int);
        else int_result_raw = builder->CreateXor(a_int, b_int);
        Value* int_result = tagged_->packInt64(int_result_raw);
        builder->CreateBr(merge_bb);
        BasicBlock* int_exit = builder->GetInsertBlock();

        builder->SetInsertPoint(merge_bb);
        PHINode* phi = builder->CreatePHI(tagged_value_type, 2);
        phi->addIncoming(bn_result, bn_exit);
        phi->addIncoming(int_result, int_exit);
        return phi;
    }

Value* EshkolLLVMCodeGen::codegenBitwiseAnd(const eshkol_operations_t* op) {
        if (op->call_op.num_vars != 2) {
            eshkol_arity_error_current("bitwise-and requires exactly 2 arguments");
            return nullptr;
        }
        TypedValue tv_a = codegenTypedAST(&op->call_op.variables[0]);
        TypedValue tv_b = codegenTypedAST(&op->call_op.variables[1]);
        if (!tv_a.llvm_value || !tv_b.llvm_value) return nullptr;
        Value* a = typedValueToTaggedValue(tv_a);
        Value* b = typedValueToTaggedValue(tv_b);
        return emitBitwiseBignumDispatch(a, b, 0, "bitand");
    }

Value* EshkolLLVMCodeGen::codegenBitwiseOr(const eshkol_operations_t* op) {
        if (op->call_op.num_vars != 2) {
            eshkol_arity_error_current("bitwise-or requires exactly 2 arguments");
            return nullptr;
        }
        TypedValue tv_a = codegenTypedAST(&op->call_op.variables[0]);
        TypedValue tv_b = codegenTypedAST(&op->call_op.variables[1]);
        if (!tv_a.llvm_value || !tv_b.llvm_value) return nullptr;
        Value* a = typedValueToTaggedValue(tv_a);
        Value* b = typedValueToTaggedValue(tv_b);
        return emitBitwiseBignumDispatch(a, b, 1, "bitor");
    }

Value* EshkolLLVMCodeGen::codegenBitwiseXor(const eshkol_operations_t* op) {
        if (op->call_op.num_vars != 2) {
            eshkol_arity_error_current("bitwise-xor requires exactly 2 arguments");
            return nullptr;
        }
        TypedValue tv_a = codegenTypedAST(&op->call_op.variables[0]);
        TypedValue tv_b = codegenTypedAST(&op->call_op.variables[1]);
        if (!tv_a.llvm_value || !tv_b.llvm_value) return nullptr;
        Value* a = typedValueToTaggedValue(tv_a);
        Value* b = typedValueToTaggedValue(tv_b);
        return emitBitwiseBignumDispatch(a, b, 2, "bitxor");
    }

Value* EshkolLLVMCodeGen::codegenBitwiseNot(const eshkol_operations_t* op) {
        if (op->call_op.num_vars != 1) {
            eshkol_arity_error_current("bitwise-not requires exactly 1 argument");
            return nullptr;
        }
        TypedValue tv_a = codegenTypedAST(&op->call_op.variables[0]);
        if (!tv_a.llvm_value) return nullptr;
        Value* a = typedValueToTaggedValue(tv_a);

        // Check if bignum
        Value* is_bn = isHeapSubtype(a, HEAP_SUBTYPE_BIGNUM);
        Function* func = builder->GetInsertBlock()->getParent();
        BasicBlock* bn_bb = BasicBlock::Create(*context, "bitnot_bignum", func);
        BasicBlock* int_bb = BasicBlock::Create(*context, "bitnot_int", func);
        BasicBlock* merge_bb = BasicBlock::Create(*context, "bitnot_merge", func);
        builder->CreateCondBr(is_bn, bn_bb, int_bb);

        // Bignum path: call runtime with op=3 (not), right operand unused
        builder->SetInsertPoint(bn_bb);
        Value* arena_ptr = getArenaPtr();
        Value* a_alloca = builder->CreateAlloca(tagged_value_type);
        Value* dummy_alloca = builder->CreateAlloca(tagged_value_type);
        Value* r_alloca = builder->CreateAlloca(tagged_value_type);
        builder->CreateStore(a, a_alloca);
        builder->CreateStore(Constant::getNullValue(tagged_value_type), dummy_alloca);
        FunctionType* fn_type = FunctionType::get(void_type,
            {ptr_type, ptr_type, ptr_type, int32_type, ptr_type}, false);
        FunctionCallee bn_fn = module->getOrInsertFunction("eshkol_bignum_bitwise_tagged", fn_type);
        builder->CreateCall(bn_fn, {arena_ptr, a_alloca, dummy_alloca,
            ConstantInt::get(int32_type, 3), r_alloca});
        Value* bn_result = builder->CreateLoad(tagged_value_type, r_alloca);
        builder->CreateBr(merge_bb);
        BasicBlock* bn_exit = builder->GetInsertBlock();

        // Int64 path
        builder->SetInsertPoint(int_bb);
        Value* a_int = tagged_->unpackInt64(a);
        Value* int_result = tagged_->packInt64(builder->CreateNot(a_int, "bitwise_not"));
        builder->CreateBr(merge_bb);
        BasicBlock* int_exit = builder->GetInsertBlock();

        builder->SetInsertPoint(merge_bb);
        PHINode* phi = builder->CreatePHI(tagged_value_type, 2);
        phi->addIncoming(bn_result, bn_exit);
        phi->addIncoming(int_result, int_exit);
        return phi;
    }

Value* EshkolLLVMCodeGen::codegenArithmeticShift(const eshkol_operations_t* op) {
        if (op->call_op.num_vars != 2) {
            eshkol_arity_error_current("arithmetic-shift requires exactly 2 arguments");
            return nullptr;
        }
        TypedValue tv_n = codegenTypedAST(&op->call_op.variables[0]);
        TypedValue tv_count = codegenTypedAST(&op->call_op.variables[1]);
        if (!tv_n.llvm_value || !tv_count.llvm_value) return nullptr;
        Value* n = typedValueToTaggedValue(tv_n);
        Value* count = typedValueToTaggedValue(tv_count);
        return emitArithmeticShiftTagged(n, count);
    }

Value* EshkolLLVMCodeGen::codegenBitShift(const eshkol_operations_t* op, bool shift_right) {
        const char* name = shift_right ? "bit-shift-right" : "bit-shift-left";
        if (op->call_op.num_vars != 2) {
            eshkol_arity_error_current("%s requires exactly 2 arguments", name);
            return nullptr;
        }
        TypedValue tv_n = codegenTypedAST(&op->call_op.variables[0]);
        TypedValue tv_k = codegenTypedAST(&op->call_op.variables[1]);
        if (!tv_n.llvm_value || !tv_k.llvm_value) return nullptr;
        Value* n = typedValueToTaggedValue(tv_n);
        Value* k = typedValueToTaggedValue(tv_k);
        if (shift_right) {
            // arithmetic-shift takes a signed count; negate for a right shift.
            k = tagged_->packInt64(
                builder->CreateNeg(tagged_->unpackInt64(k), "bsr_count"));
        }
        return emitArithmeticShiftTagged(n, k);
    }

Value* EshkolLLVMCodeGen::codegenPopcount(const eshkol_operations_t* op) {
        if (op->call_op.num_vars != 1) {
            eshkol_arity_error_current("popcount requires exactly 1 argument");
            return nullptr;
        }
        TypedValue tv_n = codegenTypedAST(&op->call_op.variables[0]);
        if (!tv_n.llvm_value) return nullptr;
        Value* n = typedValueToTaggedValue(tv_n);

        // Bignum operand -> runtime dispatch (op=5); `right` is unused.
        Value* is_bn = isHeapSubtype(n, HEAP_SUBTYPE_BIGNUM);
        Function* func = builder->GetInsertBlock()->getParent();

        // Reject non-integer operands before reinterpreting their bits as a
        // machine int (previously e.g. a string's heap pointer was popcounted
        // directly, silently returning garbage instead of erroring).
        Value* pc_type_tag = getTaggedValueType(n);
        Value* pc_base_type = getBaseType(pc_type_tag);
        Value* is_int64_pc = builder->CreateICmpEQ(pc_base_type,
            ConstantInt::get(int8_type, ESHKOL_VALUE_INT64));
        Value* is_valid_pc = builder->CreateOr(is_bn, is_int64_pc);

        BasicBlock* pc_error_bb = BasicBlock::Create(*context, "popcount_type_error", func);
        BasicBlock* pc_valid_bb = BasicBlock::Create(*context, "popcount_valid", func);
        builder->CreateCondBr(is_valid_pc, pc_valid_bb, pc_error_bb);

        builder->SetInsertPoint(pc_error_bb);
        arith_->emitTypeError("popcount: expected an integer");
        // emitTypeError terminates with `unreachable`; no br needed.

        builder->SetInsertPoint(pc_valid_bb);
        BasicBlock* bn_bb = BasicBlock::Create(*context, "popcount_bignum", func);
        BasicBlock* int_bb = BasicBlock::Create(*context, "popcount_int", func);
        BasicBlock* merge_bb = BasicBlock::Create(*context, "popcount_merge", func);
        builder->CreateCondBr(is_bn, bn_bb, int_bb);

        builder->SetInsertPoint(bn_bb);
        Value* arena_ptr = getArenaPtr();
        Value* n_alloca = builder->CreateAlloca(tagged_value_type);
        Value* r_alloca = builder->CreateAlloca(tagged_value_type);
        builder->CreateStore(n, n_alloca);
        FunctionType* fn_type = FunctionType::get(void_type,
            {ptr_type, ptr_type, ptr_type, int32_type, ptr_type}, false);
        FunctionCallee bn_fn =
            module->getOrInsertFunction("eshkol_bignum_bitwise_tagged", fn_type);
        builder->CreateCall(bn_fn, {arena_ptr, n_alloca, n_alloca,
            ConstantInt::get(int32_type, 5), r_alloca});
        Value* bn_result = builder->CreateLoad(tagged_value_type, r_alloca);
        builder->CreateBr(merge_bb);
        BasicBlock* bn_exit = builder->GetInsertBlock();

        // int64 path: n >= 0 ? ctpop(n) : -1 - ctpop(~n)
        builder->SetInsertPoint(int_bb);
        Value* n_int = tagged_->unpackInt64(n);
        Function* ctpop = ESHKOL_GET_INTRINSIC(
            module.get(), Intrinsic::ctpop, {int64_type});
        Value* is_neg = builder->CreateICmpSLT(n_int, ConstantInt::get(int64_type, 0));
        Value* magnitude = builder->CreateSelect(is_neg,
            builder->CreateNot(n_int, "popcount_not"), n_int, "popcount_mag");
        Value* bits = builder->CreateCall(ctpop, {magnitude}, "popcount_bits");
        Value* negated = builder->CreateSub(
            ConstantInt::get(int64_type, -1), bits, "popcount_neg");
        Value* int_result = tagged_->packInt64(
            builder->CreateSelect(is_neg, negated, bits, "popcount_result"));
        builder->CreateBr(merge_bb);
        BasicBlock* int_exit = builder->GetInsertBlock();

        builder->SetInsertPoint(merge_bb);
        PHINode* phi = builder->CreatePHI(tagged_value_type, 2);
        phi->addIncoming(bn_result, bn_exit);
        phi->addIncoming(int_result, int_exit);
        return phi;
    }

Value* EshkolLLVMCodeGen::emitArithmeticShiftTagged(Value* n, Value* count) {
        Value* is_bn = isHeapSubtype(n, HEAP_SUBTYPE_BIGNUM);

        // Overflow probe for a left shift of an int64 operand:
        //   count in [0, 62] : exact iff ((n << count) >> count) == n
        //   count >= 63      : take the exact path unconditionally
        // The probe shift is clamped so it can never produce poison.
        Value* n_probe = tagged_->unpackInt64(n);
        Value* c_probe = tagged_->unpackInt64(count);
        Value* zero64p = ConstantInt::get(int64_type, 0);
        Value* c62 = ConstantInt::get(int64_type, 62);
        Value* is_left = builder->CreateICmpSGE(c_probe, zero64p, "ash_is_left");
        Value* safe_c = builder->CreateSelect(
            builder->CreateICmpUGT(c_probe, c62), c62, c_probe, "ash_safe_count");
        Value* round_trip = builder->CreateAShr(
            builder->CreateShl(n_probe, safe_c), safe_c, "ash_round_trip");
        Value* wide_count = builder->CreateICmpSGT(c_probe, c62);
        Value* lost_bits = builder->CreateICmpNE(round_trip, n_probe);
        Value* overflows = builder->CreateAnd(is_left,
            builder->CreateOr(wide_count, lost_bits), "ash_overflows");

        Value* need_exact = builder->CreateOr(is_bn, overflows, "ash_need_exact");

        Function* func = builder->GetInsertBlock()->getParent();
        BasicBlock* bn_bb = BasicBlock::Create(*context, "ashift_bignum", func);
        BasicBlock* int_bb = BasicBlock::Create(*context, "ashift_int", func);
        BasicBlock* merge_bb = BasicBlock::Create(*context, "ashift_merge", func);
        builder->CreateCondBr(need_exact, bn_bb, int_bb);

        // Bignum path: call runtime
        builder->SetInsertPoint(bn_bb);
        Value* arena_ptr = getArenaPtr();
        Value* n_alloca = builder->CreateAlloca(tagged_value_type);
        Value* c_alloca = builder->CreateAlloca(tagged_value_type);
        Value* r_alloca = builder->CreateAlloca(tagged_value_type);
        builder->CreateStore(n, n_alloca);
        builder->CreateStore(count, c_alloca);
        FunctionType* fn_type = FunctionType::get(void_type,
            {ptr_type, ptr_type, ptr_type, int32_type, ptr_type}, false);
        FunctionCallee bn_fn = module->getOrInsertFunction("eshkol_bignum_bitwise_tagged", fn_type);
        builder->CreateCall(bn_fn, {arena_ptr, n_alloca, c_alloca,
            ConstantInt::get(int32_type, 4), r_alloca});
        Value* bn_result = builder->CreateLoad(tagged_value_type, r_alloca);
        builder->CreateBr(merge_bb);
        BasicBlock* bn_exit = builder->GetInsertBlock();

        // Int64 path: existing shift logic
        builder->SetInsertPoint(int_bb);
        Value* n_int = tagged_->unpackInt64(n);
        Value* count_int = tagged_->unpackInt64(count);
        Value* zero = ConstantInt::get(int64_type, 0);
        Value* is_left_shift = builder->CreateICmpSGE(count_int, zero, "is_left");
        Value* neg_count = builder->CreateNeg(count_int, "neg_count");
        Value* max_shift = ConstantInt::get(int64_type, 63);
        Value* left_amt = builder->CreateSelect(
            builder->CreateICmpUGT(count_int, max_shift), max_shift, count_int);
        Value* right_amt = builder->CreateSelect(
            builder->CreateICmpUGT(neg_count, max_shift), max_shift, neg_count);
        Value* left_result = builder->CreateShl(n_int, left_amt, "shl");
        Value* right_result = builder->CreateAShr(n_int, right_amt, "ashr");
        Value* int_result = tagged_->packInt64(
            builder->CreateSelect(is_left_shift, left_result, right_result, "shift_result"));
        builder->CreateBr(merge_bb);
        BasicBlock* int_exit = builder->GetInsertBlock();

        builder->SetInsertPoint(merge_bb);
        PHINode* phi = builder->CreatePHI(tagged_value_type, 2);
        phi->addIncoming(bn_result, bn_exit);
        phi->addIncoming(int_result, int_exit);
        return phi;
    }

Value* EshkolLLVMCodeGen::codegenTypePredicate(const eshkol_operations_t* op, uint8_t expected_type) {
        if (op->call_op.num_vars != 1) {
            eshkol_arity_error_current("Type predicate requires exactly 1 argument");
            return nullptr;
        }

        TypedValue tv = codegenTypedAST(&op->call_op.variables[0]);
        if (!tv.llvm_value) return nullptr;
        Value* arg = typedValueToTaggedValue(tv);

        Value* type = getTaggedValueType(arg);
        Value* base_type = getBaseType(type);
        Value* matches = builder->CreateICmpEQ(base_type,
            ConstantInt::get(int8_type, expected_type));

        return packBoolToTaggedValue(matches);
    }

Value* EshkolLLVMCodeGen::codegenHeapSubtypePredicate(const eshkol_operations_t* op, uint8_t expected_subtype) {
        if (op->call_op.num_vars != 1) {
            eshkol_arity_error_current("Type predicate requires exactly 1 argument");
            return nullptr;
        }

        TypedValue tv = codegenTypedAST(&op->call_op.variables[0]);
        if (!tv.llvm_value) return nullptr;
        Value* arg = typedValueToTaggedValue(tv);

        Value* matches = isHeapSubtype(arg, expected_subtype);
        return packBoolToTaggedValue(matches);
    }

Value* EshkolLLVMCodeGen::codegenVectorPredicate(const eshkol_operations_t* op) {
        if (op->call_op.num_vars != 1) {
            eshkol_arity_error_current("vector? requires exactly 1 argument");
            return nullptr;
        }

        TypedValue tv = codegenTypedAST(&op->call_op.variables[0]);
        if (!tv.llvm_value) return nullptr;
        Value* arg = typedValueToTaggedValue(tv);
        // Dense AD tensor results use a callable carrier internally.  Resolve
        // that carrier before applying the public vector? predicate so type
        // identity remains stable inside differentiation (SW-188).
        arg = tagged_->resolveDenseTensorNode(arg);

        // Check for both HEAP_SUBTYPE_VECTOR (Scheme vectors) and HEAP_SUBTYPE_TENSOR (numeric tensors)
        // In Eshkol, #(...) syntax creates tensors, but vector? should return #t for them
        Value* is_vector = isHeapSubtype(arg, HEAP_SUBTYPE_VECTOR);
        Value* is_tensor = isHeapSubtype(arg, HEAP_SUBTYPE_TENSOR);
        Value* matches = builder->CreateOr(is_vector, is_tensor);
        return packBoolToTaggedValue(matches);
    }

Value* EshkolLLVMCodeGen::extractStringPtr(Value* tagged_val) {
        Value* ptr_int = unpackInt64FromTaggedValue(tagged_val);
        return builder->CreateIntToPtr(ptr_int, builder->getPtrTy());
    }

Value* EshkolLLVMCodeGen::codegenSymbolToString(const eshkol_operations_t* op) {
        if (op->call_op.num_vars != 1) {
            eshkol_arity_error_current("symbol->string requires exactly 1 argument");
            return nullptr;
        }

        TypedValue tv = codegenTypedAST(&op->call_op.variables[0]);
        if (!tv.llvm_value) return nullptr;
        Value* arg = typedValueToTaggedValue(tv);

        // PAIP Ch 10 (ICC 22713/22715): validate runtime tag before dereferencing.
        // Logic variables (?x) have ESHKOL_VALUE_LOGIC_VAR with integer var_id in
        // data.int_val — resolve via eshkol_logic_var_name() to match VM parity ("?x").
        // Non-symbol / non-logic-var values raise a clean type error instead of SIGSEGV.
        Function* cur_fn = builder->GetInsertBlock()->getParent();
        Value* base_type = tagged_->getBaseType(tagged_->getType(arg));
        Value* is_lvar = builder->CreateICmpEQ(
            base_type, ConstantInt::get(int8_type, ESHKOL_VALUE_LOGIC_VAR), "sym2str_is_lvar");

        BasicBlock* lvar_bb = BasicBlock::Create(*context, "sym2str_lvar", cur_fn);
        BasicBlock* sym_bb = BasicBlock::Create(*context, "sym2str_sym", cur_fn);
        BasicBlock* merge_bb = BasicBlock::Create(*context, "sym2str_merge", cur_fn);
        builder->CreateCondBr(is_lvar, lvar_bb, sym_bb);

        // Branch 1: ESHKOL_VALUE_LOGIC_VAR -> eshkol_logic_var_name(var_id)
        builder->SetInsertPoint(lvar_bb);
        Value* var_id = unpackInt64FromTaggedValue(arg);
        FunctionType* lv_name_ty = FunctionType::get(builder->getPtrTy(), {int64_type}, false);
        FunctionCallee lv_name_fn = module->getOrInsertFunction("eshkol_logic_var_name", lv_name_ty);
        Value* lv_cstr = builder->CreateCall(lv_name_fn, {var_id}, "lv_name");
        FunctionType* strlen_ty = FunctionType::get(int64_type, {builder->getPtrTy()}, false);
        FunctionCallee strlen_fn = module->getOrInsertFunction("strlen", strlen_ty);
        Value* lv_len = builder->CreateCall(strlen_fn, {lv_cstr}, "lv_len");
        Value* lv_arena = getArenaPtr();
        Value* lv_new_str = builder->CreateCall(mem->getArenaAllocateStringWithHeader(),
            {lv_arena, lv_len});
        Value* lv_copy_len = builder->CreateAdd(lv_len, ConstantInt::get(int64_type, 1));
        builder->CreateMemCpy(lv_new_str, MaybeAlign(1), lv_cstr, MaybeAlign(1), lv_copy_len);
        Value* lv_packed = tagged_->packHeapPtr(lv_new_str);
        BasicBlock* lvar_end_bb = builder->GetInsertBlock();
        builder->CreateBr(merge_bb);

        // Branch 2: HEAP_SUBTYPE_SYMBOL (fail-closed type check for any other type)
        builder->SetInsertPoint(sym_bb);
        tagged_->requireContainer(arg, eshkol::TaggedValueCodegen::containerBit(HEAP_SUBTYPE_SYMBOL),
                                  "symbol->string", "symbol");

        // Get pointer to symbol data (points directly to string chars)
        Value* ptr_int = unpackInt64FromTaggedValue(arg);
        Value* ptr = builder->CreateIntToPtr(ptr_int, builder->getPtrTy());

        // Get string length from header->size at offset -4 (i32)
        // Header layout: subtype(1) + flags(1) + ref_count(2) + size(4) = 8 bytes total
        // size field starts at offset 4 in header, so from data pointer it's at -4
        Value* size_ptr = builder->CreateGEP(int8_type, ptr, ConstantInt::get(int64_type, eshkol::CodegenContext::headerFieldOffset(eshkol::CodegenContext::ObjectHeaderField::Size)));
        Value* size_val = builder->CreateLoad(int32_type, size_ptr);
        // Size includes null terminator, so subtract 1 to get actual string length
        Value* length = builder->CreateZExt(
            builder->CreateSub(size_val, ConstantInt::get(int32_type, 1)),
            int64_type);

        // Allocate new string with header
        Value* arena_ptr = getArenaPtr();
        Value* new_str = builder->CreateCall(mem->getArenaAllocateStringWithHeader(),
            {arena_ptr, length});

        // Copy string data (source and dest both point to string chars at offset 0)
        // Copy length+1 bytes to include null terminator
        Value* copy_len = builder->CreateAdd(length, ConstantInt::get(int64_type, 1));
        builder->CreateMemCpy(new_str, MaybeAlign(1), ptr, MaybeAlign(1), copy_len);
        Value* sym_packed = tagged_->packHeapPtr(new_str);
        BasicBlock* sym_end_bb = builder->GetInsertBlock();
        builder->CreateBr(merge_bb);

        builder->SetInsertPoint(merge_bb);
        PHINode* phi = builder->CreatePHI(tagged_value_type, 2, "sym2str_res");
        phi->addIncoming(lv_packed, lvar_end_bb);
        phi->addIncoming(sym_packed, sym_end_bb);
        return phi;
    }

Value* EshkolLLVMCodeGen::codegenStringToSymbol(const eshkol_operations_t* op) {
        if (op->call_op.num_vars != 1) {
            eshkol_arity_error_current("string->symbol requires exactly 1 argument");
            return nullptr;
        }

        TypedValue tv = codegenTypedAST(&op->call_op.variables[0]);
        if (!tv.llvm_value) return nullptr;
        Value* arg = typedValueToTaggedValue(tv);
        tagged_->requireContainer(arg, eshkol::TaggedValueCodegen::containerBit(HEAP_SUBTYPE_STRING),
                                  "string->symbol", "string");  // SW-221 boundary

        Value* ptr_int = unpackInt64FromTaggedValue(arg);
        Value* ptr = builder->CreateIntToPtr(ptr_int, builder->getPtrTy());

        // Route through eshkol_string_to_symbol_cstr_out so ?-prefixed names
        // (e.g. (string->symbol "?arg1")) construct the identical ESHKOL_VALUE_LOGIC_VAR
        // as quoted '?arg1, matching VM/WASM semantics (PAIP ch12-parameter parity).
        AllocaInst* out_slot = builder->CreateAlloca(tagged_value_type, nullptr, "str2sym_out");
        llvm::FunctionType* fn_ty = llvm::FunctionType::get(
            builder->getVoidTy(), {builder->getPtrTy(), builder->getPtrTy()}, false);
        llvm::FunctionCallee fn = module->getOrInsertFunction(
            "eshkol_string_to_symbol_cstr_out", fn_ty);
        builder->CreateCall(fn, {ptr, out_slot});

        return builder->CreateLoad(tagged_value_type, out_slot, "str2sym_res");
    }

Value* EshkolLLVMCodeGen::codegenGensym(const eshkol_operations_t* op) {
        if (op->call_op.num_vars != 0) {
            eshkol_arity_error_current("gensym requires exactly 0 arguments");
            return nullptr;
        }

        Value* arena_ptr = getArenaPtr();

        llvm::FunctionType* fn_ty = llvm::FunctionType::get(
            builder->getPtrTy(), {builder->getPtrTy()}, false);
        llvm::FunctionCallee fn = module->getOrInsertFunction(
            "eshkol_gensym_ptr", fn_ty);
        Value* sym_ptr = builder->CreateCall(fn, {arena_ptr}, "gensym_sym");

        return tagged_->packHeapPtr(sym_ptr);
    }

Value* EshkolLLVMCodeGen::codegenPtrToString(const eshkol_operations_t* op) {
        if (op->call_op.num_vars != 1) {
            eshkol_arity_error_current("ptr->string requires exactly 1 argument");
            return nullptr;
        }

        TypedValue tv = codegenTypedAST(&op->call_op.variables[0]);
        if (!tv.llvm_value) return nullptr;
        Value* arg = typedValueToTaggedValue(tv);

        // Extract raw pointer from tagged value
        Value* ptr_int = unpackInt64FromTaggedValue(arg);
        Value* raw_ptr = builder->CreateIntToPtr(ptr_int, builder->getPtrTy());

        // NULL check: if pointer is null, return empty string
        Function* current_fn = builder->GetInsertBlock()->getParent();
        BasicBlock* null_bb = BasicBlock::Create(*context, "ptr_null", current_fn);
        BasicBlock* valid_bb = BasicBlock::Create(*context, "ptr_valid", current_fn);
        BasicBlock* merge_bb = BasicBlock::Create(*context, "ptr_merge", current_fn);

        Value* is_null = builder->CreateICmpEQ(ptr_int, ConstantInt::get(int64_type, 0));
        builder->CreateCondBr(is_null, null_bb, valid_bb);

        // NULL path: allocate empty string
        builder->SetInsertPoint(null_bb);
        Value* arena_null = getArenaPtr();
        Value* empty_str = builder->CreateCall(mem->getArenaAllocateStringWithHeader(),
            {arena_null, ConstantInt::get(int64_type, 0)});
        builder->CreateBr(merge_bb);

        // Valid path: copy C string
        builder->SetInsertPoint(valid_bb);
        FunctionType* strlen_ty = FunctionType::get(size_type, {builder->getPtrTy()}, false);
        FunctionCallee strlen_fn = module->getOrInsertFunction("strlen", strlen_ty);
        Value* length_size = builder->CreateCall(strlen_fn, {raw_ptr});
        Value* length = length_size->getType() == int64_type
            ? length_size : builder->CreateZExt(length_size, int64_type);

        Value* arena_ptr = getArenaPtr();
        Value* new_str = builder->CreateCall(mem->getArenaAllocateStringWithHeader(),
            {arena_ptr, length});

        Value* copy_len = builder->CreateAdd(length, ConstantInt::get(int64_type, 1));
        builder->CreateMemCpy(new_str, MaybeAlign(1), raw_ptr, MaybeAlign(1), copy_len);
        builder->CreateBr(merge_bb);

        // Merge
        builder->SetInsertPoint(merge_bb);
        PHINode* result = builder->CreatePHI(builder->getPtrTy(), 2);
        result->addIncoming(empty_str, null_bb);
        result->addIncoming(new_str, valid_bb);

        return tagged_->packHeapPtr(result);
    }

Value* EshkolLLVMCodeGen::codegenPtrToStringN(const eshkol_operations_t* op) {
        if (op->call_op.num_vars != 2) {
            eshkol_arity_error_current("ptr->string-n requires exactly 2 arguments");
            return nullptr;
        }

        TypedValue ptr_tv = codegenTypedAST(&op->call_op.variables[0]);
        TypedValue length_tv = codegenTypedAST(&op->call_op.variables[1]);
        if (!ptr_tv.llvm_value || !length_tv.llvm_value) return nullptr;

        Value* ptr_tagged = typedValueToTaggedValue(ptr_tv);
        Value* length_tagged = typedValueToTaggedValue(length_tv);
        Value* ptr_int = unpackInt64FromTaggedValue(ptr_tagged);
        Value* raw_ptr = builder->CreateIntToPtr(ptr_int, builder->getPtrTy());
        Value* length = unpackInt64FromTaggedValue(length_tagged);

        Function* current_fn = builder->GetInsertBlock()->getParent();
        BasicBlock* negative_bb =
            BasicBlock::Create(*context, "ptr_n_negative", current_fn);
        BasicBlock* dispatch_bb =
            BasicBlock::Create(*context, "ptr_n_dispatch", current_fn);
        BasicBlock* empty_bb =
            BasicBlock::Create(*context, "ptr_n_empty", current_fn);
        BasicBlock* valid_bb =
            BasicBlock::Create(*context, "ptr_n_valid", current_fn);
        BasicBlock* merge_bb =
            BasicBlock::Create(*context, "ptr_n_merge", current_fn);

        Value* is_negative = builder->CreateICmpSLT(
            length, ConstantInt::get(int64_type, 0), "ptr_n_is_negative");
        builder->CreateCondBr(is_negative, negative_bb, dispatch_bb);

        builder->SetInsertPoint(negative_bb);
        Function* raise_func = module->getFunction("eshkol_raise");
        if (!raise_func) {
            FunctionType* raise_type = FunctionType::get(
                builder->getVoidTy(), {builder->getPtrTy()}, false);
            raise_func = Function::Create(raise_type, Function::ExternalLinkage,
                                          "eshkol_raise", module.get());
            raise_func->setDoesNotReturn();
        }
        Function* make_exc_func =
            module->getFunction("eshkol_make_exception_with_header");
        if (!make_exc_func) {
            FunctionType* make_type = FunctionType::get(
                builder->getPtrTy(),
                {builder->getInt32Ty(), builder->getPtrTy()}, false);
            make_exc_func = Function::Create(
                make_type, Function::ExternalLinkage,
                "eshkol_make_exception_with_header", module.get());
        }
        Value* error_msg =
            codegenString("ptr->string-n: length must be nonnegative");
        Value* exc_type = ConstantInt::get(
            builder->getInt32Ty(), ESHKOL_EXCEPTION_ERROR);
        Value* exception =
            builder->CreateCall(make_exc_func, {exc_type, error_msg});
        builder->CreateCall(raise_func, {exception});
        builder->CreateUnreachable();

        builder->SetInsertPoint(dispatch_bb);
        Value* is_null = builder->CreateICmpEQ(
            ptr_int, ConstantInt::get(int64_type, 0), "ptr_n_is_null");
        Value* is_empty = builder->CreateICmpEQ(
            length, ConstantInt::get(int64_type, 0), "ptr_n_is_empty");
        builder->CreateCondBr(builder->CreateOr(is_null, is_empty),
                              empty_bb, valid_bb);

        builder->SetInsertPoint(empty_bb);
        Value* empty_arena =
            getArenaPtr();
        Value* empty_str = builder->CreateCall(
            mem->getArenaAllocateStringWithHeader(),
            {empty_arena, ConstantInt::get(int64_type, 0)});
        builder->CreateBr(merge_bb);

        builder->SetInsertPoint(valid_bb);
        Value* arena_ptr =
            getArenaPtr();
        Value* new_str = builder->CreateCall(
            mem->getArenaAllocateStringWithHeader(), {arena_ptr, length});
        builder->CreateMemCpy(new_str, MaybeAlign(1), raw_ptr,
                              MaybeAlign(1), length);
        Value* terminator = builder->CreateGEP(
            builder->getInt8Ty(), new_str, length, "ptr_n_terminator");
        builder->CreateStore(ConstantInt::get(builder->getInt8Ty(), 0),
                             terminator);
        builder->CreateBr(merge_bb);

        builder->SetInsertPoint(merge_bb);
        PHINode* result = builder->CreatePHI(builder->getPtrTy(), 2);
        result->addIncoming(empty_str, empty_bb);
        result->addIncoming(new_str, valid_bb);
        return tagged_->packHeapPtr(result);
    }

Value* EshkolLLVMCodeGen::packCharToTaggedValue(Value* char_val) {
        // Save current insertion point
        IRBuilderBase::InsertPoint saved_ip = builder->saveIP();

        // Create alloca at function entry to ensure dominance
        Function* func = builder->GetInsertBlock()->getParent();
        if (func && !func->empty()) {
            BasicBlock& entry = func->getEntryBlock();
            builder->SetInsertPoint(&entry, entry.begin());
        }

        Value* tagged_val_ptr = builder->CreateAlloca(tagged_value_type, nullptr, "char_tagged");

        // Restore insertion point for the actual stores
        builder->restoreIP(saved_ip);

        Value* type_ptr = builder->CreateStructGEP(tagged_value_type, tagged_val_ptr, 0);
        builder->CreateStore(ConstantInt::get(int8_type, ESHKOL_VALUE_CHAR), type_ptr);
        Value* flags_ptr = builder->CreateStructGEP(tagged_value_type, tagged_val_ptr, 1);
        builder->CreateStore(ConstantInt::get(int8_type, 0), flags_ptr);
        Value* reserved_ptr = builder->CreateStructGEP(tagged_value_type, tagged_val_ptr, 2);
        builder->CreateStore(ConstantInt::get(int16_type, 0), reserved_ptr);
        Value* data_ptr = builder->CreateStructGEP(tagged_value_type, tagged_val_ptr, 4);

        // Ensure char_val is i64
        Value* char_as_i64;
        if (char_val->getType()->isIntegerTy(64)) {
            char_as_i64 = char_val;
        } else {
            char_as_i64 = builder->CreateZExt(char_val, int64_type);
        }
        builder->CreateStore(char_as_i64, data_ptr);
        return builder->CreateLoad(tagged_value_type, tagged_val_ptr);
    }

Value* EshkolLLVMCodeGen::codegenVector(const eshkol_operations_t* op) {
        uint64_t num_elems = op->call_op.num_vars;

        // Consolidated pointer system: Use header-based allocation
        // arena_allocate_vector_with_header creates: [header(8)] + [length(8)] + [elements]
        // Header contains subtype=HEAP_SUBTYPE_VECTOR, returns pointer to length field
        Value* arena_ptr = getArenaPtr();
        Value* vec_ptr = builder->CreateCall(mem->getArenaAllocateVectorWithHeader(),
            {arena_ptr, ConstantInt::get(int64_type, num_elems)});
        ctx_->emitConstructorAllocationCheck(vec_ptr);

        // Store length at beginning (vec_ptr points to length field)
        Value* len_ptr = builder->CreateBitCast(vec_ptr, PointerType::getUnqual(*context));
        builder->CreateStore(ConstantInt::get(int64_type, num_elems), len_ptr);

        // Get pointer to elements (after length field)
        Value* elem_base = builder->CreateGEP(int8_type, vec_ptr,
            ConstantInt::get(int64_type, 8));
        Value* elem_base_typed = builder->CreateBitCast(elem_base, PointerType::getUnqual(*context));

        // Store each element - use codegenTypedAST to properly handle all types
        for (uint64_t i = 0; i < num_elems; i++) {
            TypedValue elem_tv = codegenTypedAST(&op->call_op.variables[i]);
            if (!elem_tv.llvm_value) return nullptr;

            // Convert TypedValue to tagged value for storage
            Value* tagged_elem = typedValueToTaggedValue(elem_tv);

            Value* elem_ptr = builder->CreateGEP(tagged_value_type, elem_base_typed,
                ConstantInt::get(int64_type, i));
            builder->CreateStore(tagged_elem, elem_ptr);
        }

        // Consolidated pointer: HEAP_PTR with HEAP_SUBTYPE_VECTOR in header
        return packPtrToTaggedValue(vec_ptr, ESHKOL_VALUE_HEAP_PTR);
    }

Value* EshkolLLVMCodeGen::codegenNumericPredicate(const eshkol_operations_t* op, const std::string& pred) {
        if (op->call_op.num_vars != 1) {
            eshkol_arity_error_current("%s requires exactly 1 argument", pred.c_str());
            return nullptr;
        }

        // For float-only predicates (nan?, infinite?, finite?), use double path directly
        if (pred == "nan?" || pred == "infinite?" || pred == "finite?") {
            Value* arg = codegenAST(&op->call_op.variables[0]);
            if (!arg) return nullptr;
            Value* val = toDouble(arg);
            Value* result;
            if (pred == "nan?") {
                result = builder->CreateFCmpUNO(val, val, "is_nan");
            } else if (pred == "infinite?") {
                Function* fabs_fn = ESHKOL_GET_INTRINSIC(module.get(), Intrinsic::fabs, {double_type});
                Value* abs_val = builder->CreateCall(fabs_fn, {val}, "abs_val");
                Value* pos_inf = ConstantFP::getInfinity(double_type, false);
                result = builder->CreateFCmpOEQ(abs_val, pos_inf, "is_infinite");
            } else {
                Function* fabs_fn = ESHKOL_GET_INTRINSIC(module.get(), Intrinsic::fabs, {double_type});
                Value* abs_val = builder->CreateCall(fabs_fn, {val}, "abs_val");
                Value* pos_inf = ConstantFP::getInfinity(double_type, false);
                Value* not_inf = builder->CreateFCmpOLT(abs_val, pos_inf, "not_inf");
                Value* not_nan = builder->CreateFCmpORD(val, val, "not_nan");
                result = builder->CreateAnd(not_inf, not_nan, "is_finite");
            }
            return packBoolToTaggedValue(result);
        }

        // For zero?/positive?/negative?/even?/odd?: use type dispatch for precision
        TypedValue tv = codegenTypedAST(&op->call_op.variables[0]);
        if (!tv.llvm_value) return nullptr;
        Value* tagged = typedValueToTaggedValue(tv);
        Value* type = getTaggedValueType(tagged);
        Value* base_type = getBaseType(type);

        Function* func = builder->GetInsertBlock()->getParent();
        BasicBlock* int_bb = BasicBlock::Create(*context, "numpred_int", func);
        BasicBlock* complex_check_bb = BasicBlock::Create(*context, "numpred_complex_check", func);
        BasicBlock* heap_check_bb = BasicBlock::Create(*context, "numpred_heap_check", func);
        BasicBlock* heap_dispatch_bb = BasicBlock::Create(*context, "numpred_heap_dispatch", func);
        BasicBlock* bignum_bb = BasicBlock::Create(*context, "numpred_bignum", func);
        BasicBlock* rational_check_bb = BasicBlock::Create(*context, "numpred_rational_check", func);
        BasicBlock* rational_bb = BasicBlock::Create(*context, "numpred_rational", func);
        BasicBlock* other_heap_bb = BasicBlock::Create(*context, "numpred_other_heap", func);
        BasicBlock* double_bb = BasicBlock::Create(*context, "numpred_double", func);
        BasicBlock* merge_bb = BasicBlock::Create(*context, "numpred_merge", func);

        Value* is_int = builder->CreateICmpEQ(base_type, ConstantInt::get(int8_type, ESHKOL_VALUE_INT64));
        builder->CreateCondBr(is_int, int_bb, complex_check_bb);

        // INT64 path — direct integer ops, no precision loss
        builder->SetInsertPoint(int_bb);
        Value* int_val = unpackInt64FromTaggedValue(tagged);
        Value* int_result;
        if (pred == "zero?") {
            int_result = builder->CreateICmpEQ(int_val, ConstantInt::get(int64_type, 0));
        } else if (pred == "positive?") {
            int_result = builder->CreateICmpSGT(int_val, ConstantInt::get(int64_type, 0));
        } else if (pred == "negative?") {
            int_result = builder->CreateICmpSLT(int_val, ConstantInt::get(int64_type, 0));
        } else if (pred == "even?") {
            Value* low_bit = builder->CreateAnd(int_val, ConstantInt::get(int64_type, 1));
            int_result = builder->CreateICmpEQ(low_bit, ConstantInt::get(int64_type, 0));
        } else { // odd?
            Value* low_bit = builder->CreateAnd(int_val, ConstantInt::get(int64_type, 1));
            int_result = builder->CreateICmpNE(low_bit, ConstantInt::get(int64_type, 0));
        }
        builder->CreateBr(merge_bb);
        BasicBlock* int_exit = builder->GetInsertBlock();

        // Check for complex numbers (zero? and positive? are meaningful for complex)
        builder->SetInsertPoint(complex_check_bb);
        Value* is_complex = builder->CreateICmpEQ(base_type, ConstantInt::get(int8_type, ESHKOL_VALUE_COMPLEX));
        BasicBlock* complex_bb = BasicBlock::Create(*context, "numpred_complex", func);
        builder->CreateCondBr(is_complex, complex_bb, heap_check_bb);

        // Complex path: for zero?, check both real and imag are 0.0
        // For positive?/negative?/even?/odd?, complex numbers return false
        builder->SetInsertPoint(complex_bb);
        Value* complex_result;
        if (pred == "zero?") {
            Value* complex_struct = unpackComplexFromTagged(tagged);
            Value* re = getComplexReal(complex_struct);
            Value* im = getComplexImag(complex_struct);
            Value* re_zero = builder->CreateFCmpOEQ(re, ConstantFP::get(double_type, 0.0));
            Value* im_zero = builder->CreateFCmpOEQ(im, ConstantFP::get(double_type, 0.0));
            complex_result = builder->CreateAnd(re_zero, im_zero);
        } else {
            // positive?/negative?/even?/odd? not meaningful for complex
            complex_result = ConstantInt::get(int1_type, 0);
        }
        builder->CreateBr(merge_bb);
        BasicBlock* complex_exit = builder->GetInsertBlock();

        // Heap values need subtype dispatch: bignums and exact rationals have
        // distinct representations and must not fall through to false.
        builder->SetInsertPoint(heap_check_bb);
        Value* is_heap = builder->CreateICmpEQ(base_type, ConstantInt::get(int8_type, ESHKOL_VALUE_HEAP_PTR));
        builder->CreateCondBr(is_heap, heap_dispatch_bb, double_bb);

        builder->SetInsertPoint(heap_dispatch_bb);
        Value* ptr_val = unpackInt64FromTaggedValue(tagged);
        Value* heap_ptr = builder->CreateIntToPtr(ptr_val, PointerType::get(*context, 0));
        Value* subtype = getObjectSubtype(ptr_val);
        Value* is_bignum = builder->CreateICmpEQ(
            subtype, ConstantInt::get(int8_type, HEAP_SUBTYPE_BIGNUM));
        builder->CreateCondBr(is_bignum, bignum_bb, rational_check_bb);

        builder->SetInsertPoint(rational_check_bb);
        Value* is_rational = builder->CreateICmpEQ(
            subtype, ConstantInt::get(int8_type, HEAP_SUBTYPE_RATIONAL));
        BasicBlock* taylor_check_bb = BasicBlock::Create(*context, "numpred_taylor_check", func);
        builder->CreateCondBr(is_rational, rational_bb, taylor_check_bb);

        // SW-158: a Taylor tower (HEAP_SUBTYPE_TAYLOR) is a differentiation
        // carrier, not a "non-number" heap object — before this check it
        // fell into other_heap_bb below and every one of zero?/positive?/
        // negative?/even?/odd? silently returned #f for a tower operand,
        // regardless of its actual primal. Route it to the double path,
        // whose extractDoubleFromTagged (-> arith_->extractAsDouble) already
        // knows how to read a tower's c[0] primal coefficient.
        builder->SetInsertPoint(taylor_check_bb);
        Value* is_taylor = builder->CreateICmpEQ(
            subtype, ConstantInt::get(int8_type, HEAP_SUBTYPE_TAYLOR));
        builder->CreateCondBr(is_taylor, double_bb, other_heap_bb);

        // All bignum-backed numeric predicates share the same runtime helpers.
        std::string runtime_name;
        if (pred == "zero?") runtime_name = "eshkol_bignum_is_zero";
        else if (pred == "positive?") runtime_name = "eshkol_bignum_is_positive";
        else if (pred == "negative?") runtime_name = "eshkol_bignum_is_negative";
        else if (pred == "even?") runtime_name = "eshkol_bignum_is_even";
        else runtime_name = "eshkol_bignum_is_odd";

        FunctionType* pred_fn_type = FunctionType::get(
            int1_type, {PointerType::get(*context, 0)}, false);
        FunctionCallee pred_fn = module->getOrInsertFunction(runtime_name, pred_fn_type);

        // Bignum path — call runtime predicates
        builder->SetInsertPoint(bignum_bb);
        Value* bignum_result = builder->CreateCall(pred_fn, {heap_ptr});
        builder->CreateBr(merge_bb);
        BasicBlock* bignum_exit = builder->GetInsertBlock();

        // Rational path. eshkol_rational_t is a discriminated union:
        // small rationals use numerator (field 0); bignum rationals use
        // big_num (field 4). Its denominator is canonical and positive, so
        // the numerator alone determines negative?/positive?/zero?.
        builder->SetInsertPoint(rational_bb);
        Type* int32_ty = Type::getInt32Ty(*context);
        StructType* rational_ty = StructType::get(*context, {
            int64_type, int64_type, int32_ty, int32_ty,
            PointerType::get(*context, 0), PointerType::get(*context, 0)
        });
        Value* rational_is_big_ptr = builder->CreateStructGEP(
            rational_ty, heap_ptr, 2, "rational_is_big_ptr");
        Value* rational_is_big_raw = builder->CreateLoad(
            int32_ty, rational_is_big_ptr, "rational_is_big");
        Value* rational_is_big = builder->CreateICmpNE(
            rational_is_big_raw, ConstantInt::get(int32_ty, 0));
        BasicBlock* rational_small_bb = BasicBlock::Create(*context, "numpred_rational_small", func);
        BasicBlock* rational_big_bb = BasicBlock::Create(*context, "numpred_rational_big", func);
        BasicBlock* rational_merge_bb = BasicBlock::Create(*context, "numpred_rational_merge", func);
        builder->CreateCondBr(rational_is_big, rational_big_bb, rational_small_bb);

        builder->SetInsertPoint(rational_small_bb);
        Value* rational_num_ptr = builder->CreateStructGEP(
            rational_ty, heap_ptr, 0, "rational_num_ptr");
        Value* rational_num = builder->CreateLoad(
            int64_type, rational_num_ptr, "rational_num");
        Value* rational_small_result;
        if (pred == "zero?") {
            rational_small_result = builder->CreateICmpEQ(
                rational_num, ConstantInt::get(int64_type, 0));
        } else if (pred == "positive?") {
            rational_small_result = builder->CreateICmpSGT(
                rational_num, ConstantInt::get(int64_type, 0));
        } else if (pred == "negative?") {
            rational_small_result = builder->CreateICmpSLT(
                rational_num, ConstantInt::get(int64_type, 0));
        } else {
            // even?/odd? apply only to integers, not proper rationals.
            rational_small_result = ConstantInt::get(int1_type, 0);
        }
        builder->CreateBr(rational_merge_bb);
        BasicBlock* rational_small_exit = builder->GetInsertBlock();

        builder->SetInsertPoint(rational_big_bb);
        Value* rational_big_num_ptr = builder->CreateStructGEP(
            rational_ty, heap_ptr, 4, "rational_big_num_ptr");
        Value* rational_big_num = builder->CreateLoad(
            PointerType::get(*context, 0), rational_big_num_ptr, "rational_big_num");
        Value* rational_big_result;
        if (pred == "zero?" || pred == "positive?" || pred == "negative?") {
            rational_big_result = builder->CreateCall(pred_fn, {rational_big_num});
        } else {
            rational_big_result = ConstantInt::get(int1_type, 0);
        }
        builder->CreateBr(rational_merge_bb);
        BasicBlock* rational_big_exit = builder->GetInsertBlock();

        builder->SetInsertPoint(rational_merge_bb);
        PHINode* rational_result = builder->CreatePHI(int1_type, 2);
        rational_result->addIncoming(rational_small_result, rational_small_exit);
        rational_result->addIncoming(rational_big_result, rational_big_exit);
        builder->CreateBr(merge_bb);
        BasicBlock* rational_exit = builder->GetInsertBlock();

        // Other heap values are not numbers.
        builder->SetInsertPoint(other_heap_bb);
        Value* other_heap_result = ConstantInt::get(int1_type, 0);
        builder->CreateBr(merge_bb);
        BasicBlock* other_heap_exit = builder->GetInsertBlock();

        // Double path — existing float behavior
        builder->SetInsertPoint(double_bb);
        Value* dbl_val = extractDoubleFromTagged(tagged);
        Value* zero = ConstantFP::get(double_type, 0.0);
        Value* dbl_result;
        if (pred == "zero?") {
            dbl_result = builder->CreateFCmpOEQ(dbl_val, zero);
        } else if (pred == "positive?") {
            dbl_result = builder->CreateFCmpOGT(dbl_val, zero);
        } else if (pred == "negative?") {
            dbl_result = builder->CreateFCmpOLT(dbl_val, zero);
        } else if (pred == "even?") {
            Value* as_int = builder->CreateFPToSI(dbl_val, int64_type);
            Value* mod2 = builder->CreateSRem(as_int, ConstantInt::get(int64_type, 2));
            dbl_result = builder->CreateICmpEQ(mod2, ConstantInt::get(int64_type, 0));
        } else { // odd?
            Value* as_int = builder->CreateFPToSI(dbl_val, int64_type);
            Value* mod2 = builder->CreateSRem(as_int, ConstantInt::get(int64_type, 2));
            dbl_result = builder->CreateICmpNE(mod2, ConstantInt::get(int64_type, 0));
        }
        builder->CreateBr(merge_bb);
        BasicBlock* dbl_exit = builder->GetInsertBlock();

        // Merge
        builder->SetInsertPoint(merge_bb);
        PHINode* result = builder->CreatePHI(int1_type, 6);
        result->addIncoming(int_result, int_exit);
        result->addIncoming(complex_result, complex_exit);
        result->addIncoming(bignum_result, bignum_exit);
        result->addIncoming(rational_result, rational_exit);
        result->addIncoming(other_heap_result, other_heap_exit);
        result->addIncoming(dbl_result, dbl_exit);

        return packBoolToTaggedValue(result);
    }

Value* EshkolLLVMCodeGen::codegenEq(const eshkol_operations_t* op) {
        if (op->call_op.num_vars != 2) {
            eshkol_arity_error_current("eq? requires exactly 2 arguments");
            return nullptr;
        }

        // Use codegenTypedAST for proper handling
        TypedValue tv1 = codegenTypedAST(&op->call_op.variables[0]);
        TypedValue tv2 = codegenTypedAST(&op->call_op.variables[1]);
        if (!tv1.llvm_value || !tv2.llvm_value) return nullptr;

        Value* arg1 = typedValueToTaggedValue(tv1);
        Value* arg2 = typedValueToTaggedValue(tv2);
        return emitEqTagged(arg1, arg2);
    }

Value* EshkolLLVMCodeGen::emitPromisePredicate(Value* arg) {
    // Check: type == HEAP_PTR, not a raw lazy-future allocation, and
    // header subtype == HEAP_SUBTYPE_PROMISE. Futures carry the same
    // tagged-value type but have no arena header at ptr-8, so reading
    // their would-be header is undefined.
    constexpr uint8_t FUTURE_FLAG = 10;
    Value* type_tag = builder->CreateExtractValue(arg, {0});
    Value* flags = builder->CreateExtractValue(arg, {1});
    Value* is_heap = builder->CreateICmpEQ(type_tag,
        ConstantInt::get(int8_type, ESHKOL_VALUE_HEAP_PTR));
    Value* is_future = builder->CreateICmpEQ(flags,
        ConstantInt::get(int8_type, FUTURE_FLAG));
    Value* is_headered_heap = builder->CreateAnd(
        is_heap, builder->CreateNot(is_future));

    Function* current_func = builder->GetInsertBlock()->getParent();
    BasicBlock* check_sub_bb = BasicBlock::Create(*context, "promise_check_sub", current_func);
    BasicBlock* false_bb = BasicBlock::Create(*context, "promise_false", current_func);
    BasicBlock* merge_bb = BasicBlock::Create(*context, "promise_merge", current_func);

    builder->CreateCondBr(is_headered_heap, check_sub_bb, false_bb);

    builder->SetInsertPoint(check_sub_bb);
    Value* ptr = builder->CreateIntToPtr(
        builder->CreateExtractValue(arg, {4}), PointerType::getUnqual(*context));
    Value* header = builder->CreateLoad(int8_type,
        builder->CreateGEP(int8_type, ptr, ConstantInt::get(int64_type, eshkol::CodegenContext::headerFieldOffset(eshkol::CodegenContext::ObjectHeaderField::Subtype))));
    Value* is_promise = builder->CreateICmpEQ(header,
        ConstantInt::get(int8_type, HEAP_SUBTYPE_PROMISE));
    builder->CreateBr(merge_bb);

    builder->SetInsertPoint(false_bb);
    builder->CreateBr(merge_bb);

    builder->SetInsertPoint(merge_bb);
    PHINode* phi = builder->CreatePHI(Type::getInt1Ty(*context), 2, "is_promise");
    phi->addIncoming(is_promise, check_sub_bb);
    phi->addIncoming(ConstantInt::getFalse(*context), false_bb);
    return phi;
}

Value* EshkolLLVMCodeGen::emitEqTagged(Value* arg1, Value* arg2) {
        if (!freestanding_codegen_ && !wasm_codegen_) {
            arg1 = eshkol::llvm_codegen_detail::resolveRegionAlias(*builder, *module, tagged_value_type, arg1);
            arg2 = eshkol::llvm_codegen_detail::resolveRegionAlias(*builder, *module, tagged_value_type, arg2);
        }
        // Get types
        Value* type1 = getTaggedValueType(arg1);
        Value* type2 = getTaggedValueType(arg2);
        Value* base_type1 = getBaseType(type1);
        Value* base_type2 = getBaseType(type2);

        // Types must be equal for eq?
        Value* types_match = builder->CreateICmpEQ(base_type1, base_type2);

        // SYMBOL FIX: Detect if we're comparing pointer types (STRING_PTR, CONS_PTR, etc.)
        Value* is_string_ptr = builder->CreateICmpEQ(base_type1,
            ConstantInt::get(int8_type, ESHKOL_VALUE_HEAP_PTR));
        Value* is_cons_ptr = builder->CreateICmpEQ(base_type1,
            ConstantInt::get(int8_type, ESHKOL_VALUE_HEAP_PTR));
        Value* is_closure_ptr = builder->CreateICmpEQ(base_type1,
            ConstantInt::get(int8_type, ESHKOL_VALUE_CALLABLE));
        Value* is_ptr_type = builder->CreateOr(is_string_ptr, builder->CreateOr(is_cons_ptr, is_closure_ptr));

        // For pointer types, compare pointers; for integers, compare as int64
        Value* ptr1 = unpackPtrFromTaggedValue(arg1);
        Value* ptr2 = unpackPtrFromTaggedValue(arg2);
        Value* ptr_equal = builder->CreateICmpEQ(ptr1, ptr2);

        Value* int1 = unpackInt64FromTaggedValue(arg1);
        Value* int2 = unpackInt64FromTaggedValue(arg2);
        Value* int_equal = builder->CreateICmpEQ(int1, int2);

        Value* data_equal = builder->CreateSelect(is_ptr_type, ptr_equal, int_equal);

        // For doubles, use bitwise comparison (exact equality, not numeric)
        Value* is_double = builder->CreateICmpEQ(base_type1,
            ConstantInt::get(int8_type, ESHKOL_VALUE_DOUBLE));
        Value* double1 = unpackDoubleFromTaggedValue(arg1);
        Value* double2 = unpackDoubleFromTaggedValue(arg2);
        Value* double1_bits = builder->CreateBitCast(double1, int64_type);
        Value* double2_bits = builder->CreateBitCast(double2, int64_type);
        Value* double_bits_equal = builder->CreateICmpEQ(double1_bits, double2_bits);

        // Select appropriate comparison based on type
        Value* value_equal = builder->CreateSelect(is_double, double_bits_equal, data_equal);

        // Both types and values must match
        Value* result = builder->CreateAnd(types_match, value_equal);

        return packBoolToTaggedValue(result);
    }

Value* EshkolLLVMCodeGen::codegenEqv(const eshkol_operations_t* op) {
        if (op->call_op.num_vars != 2) {
            eshkol_arity_error_current("eqv? requires exactly 2 arguments");
            return nullptr;
        }

        TypedValue tv1 = codegenTypedAST(&op->call_op.variables[0]);
        TypedValue tv2 = codegenTypedAST(&op->call_op.variables[1]);
        if (!tv1.llvm_value || !tv2.llvm_value) return nullptr;

        Value* arg1 = typedValueToTaggedValue(tv1);
        Value* arg2 = typedValueToTaggedValue(tv2);
        return emitEqvTagged(arg1, arg2);
    }

Value* EshkolLLVMCodeGen::emitEqvTagged(Value* arg1, Value* arg2) {
        if (!freestanding_codegen_ && !wasm_codegen_) {
            arg1 = eshkol::llvm_codegen_detail::resolveRegionAlias(*builder, *module, tagged_value_type, arg1);
            arg2 = eshkol::llvm_codegen_detail::resolveRegionAlias(*builder, *module, tagged_value_type, arg2);
        }
        // Get types
        Value* type1 = getTaggedValueType(arg1);
        Value* type2 = getTaggedValueType(arg2);
        Value* base_type1 = getBaseType(type1);
        Value* base_type2 = getBaseType(type2);

        // Check numeric types including bignums
        Value* is_int1 = builder->CreateICmpEQ(base_type1, ConstantInt::get(int8_type, ESHKOL_VALUE_INT64));
        Value* is_int2 = builder->CreateICmpEQ(base_type2, ConstantInt::get(int8_type, ESHKOL_VALUE_INT64));
        Value* is_double1 = builder->CreateICmpEQ(base_type1, ConstantInt::get(int8_type, ESHKOL_VALUE_DOUBLE));
        Value* is_double2 = builder->CreateICmpEQ(base_type2, ConstantInt::get(int8_type, ESHKOL_VALUE_DOUBLE));
        Value* is_bignum1 = isHeapSubtype(arg1, HEAP_SUBTYPE_BIGNUM);
        Value* is_bignum2 = isHeapSubtype(arg2, HEAP_SUBTYPE_BIGNUM);

        // Exact rationals and complex numbers (ESH-0114): eqv? must compare by
        // value, not by heap-pointer identity. Route these operands through the
        // deep-equality runtime, which compares reduced numerator/denominator
        // (rationals) or real/imag components (complex).
        Value* is_rat1 = isHeapSubtype(arg1, HEAP_SUBTYPE_RATIONAL);
        Value* is_rat2 = isHeapSubtype(arg2, HEAP_SUBTYPE_RATIONAL);
        Value* is_cplx1 = builder->CreateICmpEQ(base_type1, ConstantInt::get(int8_type, ESHKOL_VALUE_COMPLEX));
        Value* is_cplx2 = builder->CreateICmpEQ(base_type2, ConstantInt::get(int8_type, ESHKOL_VALUE_COMPLEX));
        Value* use_deep = builder->CreateOr(
            builder->CreateOr(is_rat1, is_rat2),
            builder->CreateOr(is_cplx1, is_cplx2));

        Function* func = builder->GetInsertBlock()->getParent();
        BasicBlock* deep_bb = BasicBlock::Create(*context, "eqv_deep", func);
        BasicBlock* scalar_bb = BasicBlock::Create(*context, "eqv_scalar", func);
        BasicBlock* outer_merge_bb = BasicBlock::Create(*context, "eqv_outer_merge", func);
        builder->CreateCondBr(use_deep, deep_bb, scalar_bb);

        // Deep path: value equality for rationals/complex via runtime helper.
        builder->SetInsertPoint(deep_bb);
        Value* deep_arg1 = builder->CreateAlloca(tagged_value_type, nullptr, "eqv_deep_a1");
        Value* deep_arg2 = builder->CreateAlloca(tagged_value_type, nullptr, "eqv_deep_a2");
        builder->CreateStore(arg1, deep_arg1);
        builder->CreateStore(arg2, deep_arg2);
        Value* deep_result = builder->CreateCall(eshkol_deep_equal_func, {deep_arg1, deep_arg2});
        BasicBlock* deep_exit = builder->GetInsertBlock();
        builder->CreateBr(outer_merge_bb);

        builder->SetInsertPoint(scalar_bb);

        // If either operand is bignum, use bignum compare (handles bignum-bignum and bignum-int64)
        Value* either_bignum = builder->CreateOr(is_bignum1, is_bignum2);

        BasicBlock* bignum_bb = BasicBlock::Create(*context, "eqv_bignum", func);
        BasicBlock* normal_bb = BasicBlock::Create(*context, "eqv_normal", func);
        BasicBlock* merge_bb = BasicBlock::Create(*context, "eqv_merge", func);

        builder->CreateCondBr(either_bignum, bignum_bb, normal_bb);

        // Bignum path: call eshkol_bignum_compare_tagged(left, right, 2=eq, &result)
        builder->SetInsertPoint(bignum_bb);
        Value* bn_result = arith_->emitBignumCompareCall(arg1, arg2, 2);
        // Extract boolean from result tagged value
        Value* bn_bool_val = unpackInt64FromTaggedValue(bn_result);
        Value* bn_eq = builder->CreateICmpNE(bn_bool_val, ConstantInt::get(int64_type, 0));
        builder->CreateBr(merge_bb);
        BasicBlock* bignum_exit = builder->GetInsertBlock();

        // Normal path: existing int/double/pointer comparison
        builder->SetInsertPoint(normal_bb);
        Value* is_num1 = builder->CreateOr(is_int1, is_double1);
        Value* is_num2 = builder->CreateOr(is_int2, is_double2);
        Value* both_numbers = builder->CreateAnd(is_num1, is_num2);
        Value* types_match = builder->CreateICmpEQ(base_type1, base_type2);

        // Integer comparison
        Value* data1 = unpackInt64FromTaggedValue(arg1);
        Value* data2 = unpackInt64FromTaggedValue(arg2);
        Value* int_equal = builder->CreateICmpEQ(data1, data2);

        // Double comparison (audit M2).
        // R7RS §6.1: eqv? on inexacts distinguishes "differing
        // representations of the same number" — standard Scheme
        // practice is that (eqv? 0.0 -0.0) returns #f. FCmpOEQ
        // returned #t here because it treats +0.0 == -0.0 in IEEE
        // semantics. Compare bit-patterns instead so signed-zero
        // distinction is preserved; same-bit-pattern NaN compares
        // equal (reflexivity is permitted by §6.1).
        Value* double1 = unpackDoubleFromTaggedValue(arg1);
        Value* double2 = unpackDoubleFromTaggedValue(arg2);
        Value* d1_bits = builder->CreateBitCast(double1, int64_type);
        Value* d2_bits = builder->CreateBitCast(double2, int64_type);
        Value* double_equal = builder->CreateICmpEQ(d1_bits, d2_bits);

        Value* both_double = builder->CreateAnd(is_double1, is_double2);
        Value* same_type_num_equal = builder->CreateSelect(both_double, double_equal, int_equal);
        Value* num_result = builder->CreateAnd(types_match, same_type_num_equal);

        // Non-number: pointer/value equality
        Value* is_heap = builder->CreateICmpEQ(base_type1, ConstantInt::get(int8_type, ESHKOL_VALUE_HEAP_PTR));
        Value* is_callable = builder->CreateICmpEQ(base_type1, ConstantInt::get(int8_type, ESHKOL_VALUE_CALLABLE));
        Value* is_ptr_type = builder->CreateOr(is_heap, is_callable);
        Value* ptr1 = unpackPtrFromTaggedValue(arg1);
        Value* ptr2 = unpackPtrFromTaggedValue(arg2);
        Value* ptr_equal = builder->CreateICmpEQ(ptr1, ptr2);
        Value* non_num_data_equal = builder->CreateSelect(is_ptr_type, ptr_equal, int_equal);
        Value* non_num_result = builder->CreateAnd(types_match, non_num_data_equal);

        Value* normal_result = builder->CreateSelect(both_numbers, num_result, non_num_result);
        builder->CreateBr(merge_bb);
        BasicBlock* normal_exit = builder->GetInsertBlock();

        // Merge (scalar path: bignum vs normal)
        builder->SetInsertPoint(merge_bb);
        PHINode* result = builder->CreatePHI(int1_type, 2);
        result->addIncoming(bn_eq, bignum_exit);
        result->addIncoming(normal_result, normal_exit);
        BasicBlock* scalar_exit = builder->GetInsertBlock();
        builder->CreateBr(outer_merge_bb);

        // Outer merge: deep (rational/complex) path vs scalar path.
        builder->SetInsertPoint(outer_merge_bb);
        PHINode* outer_result = builder->CreatePHI(int1_type, 2);
        outer_result->addIncoming(deep_result, deep_exit);
        outer_result->addIncoming(result, scalar_exit);

        return packBoolToTaggedValue(outer_result);
    }

Value* EshkolLLVMCodeGen::codegenEqual(const eshkol_operations_t* op) {
        if (op->call_op.num_vars != 2) {
            eshkol_arity_error_current("equal? requires exactly 2 arguments");
            return nullptr;
        }

        TypedValue tv1 = codegenTypedAST(&op->call_op.variables[0]);
        TypedValue tv2 = codegenTypedAST(&op->call_op.variables[1]);
        if (!tv1.llvm_value || !tv2.llvm_value) return nullptr;

        Value* arg1 = typedValueToTaggedValue(tv1);
        Value* arg2 = typedValueToTaggedValue(tv2);
        return emitEqualTagged(arg1, arg2);
    }

Value* EshkolLLVMCodeGen::emitEqualTagged(Value* arg1, Value* arg2) {
        if (!freestanding_codegen_ && !wasm_codegen_) {
            arg1 = eshkol::llvm_codegen_detail::resolveRegionAlias(*builder, *module, tagged_value_type, arg1);
            arg2 = eshkol::llvm_codegen_detail::resolveRegionAlias(*builder, *module, tagged_value_type, arg2);
        }
        // Use the runtime deep equality function for all comparisons
        // This handles all edge cases: nested lists, empty lists (NULL vs CONS_PTR with null), etc.
        Value* arg1_ptr = builder->CreateAlloca(tagged_value_type, nullptr, "equal_arg1");
        Value* arg2_ptr = builder->CreateAlloca(tagged_value_type, nullptr, "equal_arg2");
        builder->CreateStore(arg1, arg1_ptr);
        builder->CreateStore(arg2, arg2_ptr);

        Value* result = builder->CreateCall(eshkol_deep_equal_func, {arg1_ptr, arg2_ptr});
        return packBoolToTaggedValue(result);
    }

Value* EshkolLLVMCodeGen::emitTypeNameTagged(Value* tagged) {
        Function* f = module->getFunction("eshkol_type_name_into");
        if (!f) {
            FunctionType* ft = FunctionType::get(builder->getVoidTy(),
                {builder->getPtrTy(), builder->getPtrTy()}, false);
            f = Function::Create(ft, Function::ExternalLinkage,
                "eshkol_type_name_into", module.get());
        }
        Function* cur = builder->GetInsertBlock()->getParent();
        IRBuilder<> entry_builder(&cur->getEntryBlock(), cur->getEntryBlock().begin());
        AllocaInst* in = entry_builder.CreateAlloca(tagged_value_type, nullptr, "type_name_in");
        AllocaInst* out = entry_builder.CreateAlloca(tagged_value_type, nullptr, "type_name_out");
        builder->CreateStore(tagged, in);
        builder->CreateCall(f, {in, out});
        return builder->CreateLoad(tagged_value_type, out, "type_name");
    }

Value* EshkolLLVMCodeGen::codegenErrorObjectPredicate(const eshkol_operations_t* op) {
        if (op->call_op.num_vars != 1) {
            eshkol_arity_error_current("error-object? requires exactly 1 argument");
            return nullptr;
        }
        TypedValue arg = codegenTypedAST(&op->call_op.variables[0]);
        Value* tagged = typedValueToTaggedValue(arg);
        if (!tagged) return nullptr;

        Function* cur = builder->GetInsertBlock()->getParent();
        IRBuilder<> entry_builder(&cur->getEntryBlock(), cur->getEntryBlock().begin());
        AllocaInst* slot = entry_builder.CreateAlloca(tagged_value_type, nullptr, "errobj_arg");
        builder->CreateStore(tagged, slot);

        Function* f = module->getFunction("eshkol_error_object_p");
        if (!f) {
            FunctionType* ft = FunctionType::get(builder->getInt32Ty(), {builder->getPtrTy()}, false);
            f = Function::Create(ft, Function::ExternalLinkage, "eshkol_error_object_p", module.get());
        }
        Value* r = builder->CreateCall(f, {slot});
        Value* b = builder->CreateICmpNE(r, ConstantInt::get(builder->getInt32Ty(), 0));
        return packBoolToTaggedValue(b);
    }

Value* EshkolLLVMCodeGen::codegenErrorObjectAccessor(const eshkol_operations_t* op,
                                      const char* runtime_fn, const char* scheme_name) {
        if (op->call_op.num_vars != 1) {
            eshkol_arity_error_current("%s requires exactly 1 argument", scheme_name);
            return nullptr;
        }
        TypedValue arg = codegenTypedAST(&op->call_op.variables[0]);
        Value* tagged = typedValueToTaggedValue(arg);
        if (!tagged) return nullptr;

        Function* cur = builder->GetInsertBlock()->getParent();
        IRBuilder<> entry_builder(&cur->getEntryBlock(), cur->getEntryBlock().begin());
        AllocaInst* slot = entry_builder.CreateAlloca(tagged_value_type, nullptr, "errobj_arg");
        AllocaInst* out = entry_builder.CreateAlloca(tagged_value_type, nullptr, "errobj_out");
        builder->CreateStore(tagged, slot);

        Function* f = module->getFunction(runtime_fn);
        if (!f) {
            FunctionType* ft = FunctionType::get(builder->getVoidTy(),
                {builder->getPtrTy(), builder->getPtrTy()}, false);
            f = Function::Create(ft, Function::ExternalLinkage, runtime_fn, module.get());
        }
        builder->CreateCall(f, {slot, out});
        return builder->CreateLoad(tagged_value_type, out, "errobj_result");
    }

Value* EshkolLLVMCodeGen::codegenError(const eshkol_operations_t* op) {
        // Use exception system: create exception and raise it
        // This allows (error "msg" ...) to be caught by guard

        // Get or declare exception functions (with header for consolidated HEAP_PTR type)
        Function* make_exc_func = module->getFunction("eshkol_make_exception_with_header");
        if (!make_exc_func) {
            FunctionType* make_type = FunctionType::get(builder->getPtrTy(),
                {builder->getInt32Ty(), builder->getPtrTy()}, false);
            make_exc_func = Function::Create(make_type, Function::ExternalLinkage, "eshkol_make_exception_with_header", module.get());
        }

        Function* raise_func = module->getFunction("eshkol_raise");
        if (!raise_func) {
            FunctionType* raise_type = FunctionType::get(builder->getVoidTy(), {builder->getPtrTy()}, false);
            raise_func = Function::Create(raise_type, Function::ExternalLinkage, "eshkol_raise", module.get());
            raise_func->setDoesNotReturn();
        }

        // Build error message from first string argument (if any)
        Value* error_msg = codegenString("error");
        if (op->call_op.num_vars > 0) {
            TypedValue first_arg = codegenTypedAST(&op->call_op.variables[0]);
            if (first_arg.llvm_value) {
                Value* tagged_arg = typedValueToTaggedValue(first_arg);
                if (tagged_arg) {
                    Value* type_byte = builder->CreateExtractValue(tagged_arg, {0});
                    Value* data_i64 = builder->CreateExtractValue(tagged_arg, {4});

                    // Check if first arg is a string
                    Value* is_string = builder->CreateICmpEQ(type_byte,
                        ConstantInt::get(int8_type, ESHKOL_VALUE_HEAP_PTR));

                    Function* current_func = builder->GetInsertBlock()->getParent();
                    BasicBlock* string_block = BasicBlock::Create(*context, "error_str_msg", current_func);
                    BasicBlock* default_block = BasicBlock::Create(*context, "error_default_msg", current_func);
                    BasicBlock* continue_block = BasicBlock::Create(*context, "error_continue", current_func);

                    builder->CreateCondBr(is_string, string_block, default_block);

                    // String case: use as message
                    builder->SetInsertPoint(string_block);
                    Value* str_ptr = builder->CreateIntToPtr(data_i64, PointerType::get(*context, 0));
                    builder->CreateBr(continue_block);

                    // Default case: use "error"
                    builder->SetInsertPoint(default_block);
                    builder->CreateBr(continue_block);

                    // Merge
                    builder->SetInsertPoint(continue_block);
                    PHINode* msg_phi = builder->CreatePHI(builder->getPtrTy(), 2, "error_msg");
                    msg_phi->addIncoming(str_ptr, string_block);
                    msg_phi->addIncoming(error_msg, default_block);

                    error_msg = msg_phi;
                }
            }
        }

        // Create exception
        Value* exception = builder->CreateCall(make_exc_func, {
            ConstantInt::get(builder->getInt32Ty(), ESHKOL_EXCEPTION_ERROR),
            error_msg
        }, "error_exception");

        // R7RS §6.11: attach the remaining arguments as irritants so
        // error-object-irritants can recover them. Uses the pointer-based
        // adder to stay ABI-safe.
        if (op->call_op.num_vars > 1) {
            Function* add_irritant_func = module->getFunction("eshkol_exception_add_irritant_ptr");
            if (!add_irritant_func) {
                FunctionType* add_type = FunctionType::get(builder->getVoidTy(),
                    {builder->getPtrTy(), builder->getPtrTy()}, false);
                add_irritant_func = Function::Create(add_type, Function::ExternalLinkage,
                    "eshkol_exception_add_irritant_ptr", module.get());
            }
            Function* cur = builder->GetInsertBlock()->getParent();
            IRBuilder<> entry_builder(&cur->getEntryBlock(), cur->getEntryBlock().begin());
            AllocaInst* irritant_slot = entry_builder.CreateAlloca(tagged_value_type, nullptr, "error_irritant");
            for (uint64_t i = 1; i < op->call_op.num_vars; i++) {
                TypedValue irr = codegenTypedAST(&op->call_op.variables[i]);
                if (!irr.llvm_value) continue;
                Value* irr_tagged = typedValueToTaggedValue(irr);
                if (!irr_tagged) continue;
                builder->CreateStore(irr_tagged, irritant_slot);
                builder->CreateCall(add_irritant_func, {exception, irritant_slot});
            }
        }

        // Raise exception
        builder->CreateCall(raise_func, {exception});
        builder->CreateUnreachable();

        // The caller keeps emitting the rest of the enclosing form; that
        // unreachable IR continues in its own block.
        eshkol::continueAfterNoReturn(*builder, "error_dead");

        return packNullToTaggedValue();
    }

Value* EshkolLLVMCodeGen::codegenSequence(const eshkol_operations_t* op) {
        Value* last_value = nullptr;
        for (uint64_t i = 0; i < op->sequence_op.num_expressions; i++) {
            if (eshkol::llvm_compat::terminatorOrNull(builder->GetInsertBlock())) {
                break;
            }
            const eshkol_ast_t* expr = &op->sequence_op.expressions[i];
            last_value = codegenAST(expr);
            if (eshkol::llvm_compat::terminatorOrNull(builder->GetInsertBlock())) {
                break;
            }
        }
        if (!last_value) {
            return UndefValue::get(tagged_value_type);
        }
        return last_value;
    }

Value* EshkolLLVMCodeGen::codegenExternVar(const eshkol_operations_t* op) {
        const char* var_name = op->extern_var_op.name;
        const char* real_name = op->extern_var_op.real_name ? op->extern_var_op.real_name : var_name;

        // Check if the variable is already in the symbol table
        auto it = symbol_table.find(var_name);
        if (it != symbol_table.end()) {
            return it->second;
        }

        // Map type strings to LLVM types
        auto mapStringToType = [this](const char* type_str) -> Type* {
            if (strcmp(type_str, "int") == 0 || strcmp(type_str, "i32") == 0)
                return int32_type;
            if (strcmp(type_str, "long") == 0 || strcmp(type_str, "i64") == 0)
                return int64_type;
            if (strcmp(type_str, "float") == 0 || strcmp(type_str, "f32") == 0)
                return Type::getFloatTy(*context);
            if (strcmp(type_str, "double") == 0 || strcmp(type_str, "f64") == 0)
                return double_type;
            if (strcmp(type_str, "char*") == 0 || strcmp(type_str, "string") == 0 ||
                strcmp(type_str, "ptr") == 0 || strcmp(type_str, "void*") == 0) {
                return PointerType::getUnqual(*context); // char* / void*
            }
            // Default to int32 for unknown types
            eshkol_warn("Unknown type '%s', defaulting to int32", type_str);
            return int32_type;
        };

        // Get the LLVM type based on the operation's type string
        Type* var_type = mapStringToType(op->extern_var_op.type);

        GlobalVariable* externVar = module->getNamedGlobal(real_name);
        if (!externVar) {
            // Create a global variable with external linkage
            externVar = new GlobalVariable(
                *module,
                var_type,
                false, // isConstant
                GlobalValue::ExternalLinkage,
                nullptr,
                real_name
            );
        }

        // Add to symbol table so it can be used later
        symbol_table[var_name] = externVar;
        global_symbol_table[var_name] = externVar;
                                                                                                        
        eshkol_debug("Declared external variable: %s (real: %s) with type %s",
                     var_name, real_name, op->extern_var_op.type);

        return externVar;
    }

    // ── The `ffi` capability at a program's own foreign declaration ──────
    //
    // `(extern … :real sym)` is the one construct that reaches outside the
    // language, and on the native engines it reaches anything the process can
    // resolve: the JIT searches the whole process and an ahead-of-time build
    // links libc. So this is where the `ffi` capability has to hold, or it
    // governs nothing a native program can call.
    //
    // A module shipped with the language is exempt. Those declarations are how
    // core.net, core.tls, agent.sqlite and the rest reach the runtime entry
    // points they are built on, and each of those entry points carries its own
    // gate already; making them ask for `ffi` as well would mean a policy
    // granting `network` could not open a socket.

    // The entry points that are the policy itself. A program must not be able
    // to reach them through a foreign declaration: a policy that the governed
    // code can switch off is not a policy. core.capabilities reaches them the
    // same way and is exempt, being part of the module tree.
    static bool externNamesThePolicy(const char* real_name) {
        if (!real_name) return false;
        static const char* const kPolicyEntryPoints[] = {
            "eshkol_capability_runtime_clear",
            "eshkol_capability_runtime_host_reset",
            "eshkol_capability_runtime_begin_install",
            "eshkol_capability_runtime_end_install",
            "eshkol_capability_runtime_allow",
            "eshkol_capability_runtime_install",
            "eshkol_capability_runtime_deny",
            "eshkol_capability_require",
            "eshkol_capability_enforce",
        };
        for (const char* entry : kPolicyEntryPoints) {
            if (std::strcmp(real_name, entry) == 0) return true;
        }
        return false;
    }

    // Whether this declaration is the program's own rather than a module's.
    // A file the runtime cannot place counts as the program's own, so an
    // unplaceable source cannot buy an exemption.
    static bool externIsProgramOwn() {
        const char* host = eshkol_source_file_host_path(eshkol::llvm_codegen_detail::sourceFileIdActive());
        return !(host && eshkol_path_is_stdlib_module(host));
    }

    // Bind the declared name to a wrapper that asks for `ffi` and then calls
    // the symbol, instead of to the symbol itself, so every call site goes
    // through the gate without the call path knowing anything about it.
    // With no policy installed the wrapper costs one allow query that always
    // permits; under a policy that withholds `ffi` the wrapper raises and the
    // symbol is never entered.
Function* EshkolLLVMCodeGen::externFfiGateWrapper(Function* target, const char* real_name) {
        FunctionType* target_type = target->getFunctionType();
        const std::string wrapper_name = std::string("__eshkol_ffi_gate.") + real_name;
        if (Function* existing = module->getFunction(wrapper_name)) {
            if (existing->getFunctionType() == target_type) return existing;
        }

        Function* wrapper = Function::Create(
            target_type, Function::InternalLinkage, wrapper_name, module.get());
        BasicBlock* entry = BasicBlock::Create(*context, "entry", wrapper);
        IRBuilder<> gate_builder(entry);

        FunctionType* enforce_type = FunctionType::get(
            void_type,
            {PointerType::getUnqual(*context), PointerType::getUnqual(*context)},
            false);
        FunctionCallee enforce = module->getOrInsertFunction(
            "eshkol_capability_enforce", enforce_type);
        Value* capability = eshkol::llvm_compat::createGlobalString(
            gate_builder, "ffi", "eshkol_ffi_capability");
        Value* operation = eshkol::llvm_compat::createGlobalString(
            gate_builder, real_name, "eshkol_ffi_operation");
        gate_builder.CreateCall(enforce, {capability, operation});

        std::vector<Value*> forwarded;
        forwarded.reserve(wrapper->arg_size());
        for (auto& argument : wrapper->args()) forwarded.push_back(&argument);
        CallInst* call = gate_builder.CreateCall(target_type, target, forwarded);
        if (target_type->isVarArg()) {
            // A variadic callee cannot be forwarded by re-packing arguments;
            // a guaranteed tail call hands the frame over unchanged. "thunk" is
            // what the language reference asks of a function that forwards its
            // arguments this way, and it is what tells the backends to keep the
            // variadic registers intact across the call.
            wrapper->addFnAttr("thunk");
            call->setTailCallKind(CallInst::TCK_MustTail);
        }
        if (target_type->getReturnType()->isVoidTy()) {
            gate_builder.CreateRetVoid();
        } else {
            gate_builder.CreateRet(call);
        }
        return wrapper;
    }

Value* EshkolLLVMCodeGen::codegenExtern(const eshkol_operations_t* op) {
        const char* return_type_str = op->extern_op.return_type;
        const char* func_name = op->extern_op.name;
        const char* real_func_name = op->extern_op.real_name ? op->extern_op.real_name : func_name;
        uint64_t num_params = op->extern_op.num_params;

        bool is_vaarg = false;

        eshkol_debug("Creating external function declaration: %s (real: %s)", func_name, real_func_name);

        // Who wrote this declaration decides whether the `ffi` capability
        // applies to it, and whether it may name the policy at all.
        // Freestanding and standalone WASM targets have no hosted capability
        // runtime (`eshkol_capability_enforce`), so they bind directly while
        // still rejecting attempts to declare policy entry points.
        const bool extern_is_program_own = externIsProgramOwn();
        const bool wrap_with_ffi_gate =
            extern_is_program_own && !freestanding_codegen_ && !wasm_codegen_;
        if (extern_is_program_own && externNamesThePolicy(real_func_name)) {
            eshkol_error_at(
                eshkol::llvm_codegen_detail::sourceFilepath().empty() ? nullptr : eshkol::llvm_codegen_detail::sourceFilepath().c_str(),
                current_source_line, current_source_column,
                eshkol::llvm_codegen_detail::sourceText().empty() ? nullptr : eshkol::llvm_codegen_detail::sourceText().c_str(),
                "extern '%s' names '%s', which is the capability policy itself. "
                "A program cannot declare the policy's own entry points; install "
                "and inspect a policy through core.capabilities.",
                func_name, real_func_name);
            markFatalCodegenError();
            return nullptr;
        }

        // FFI POINTER-ARG GUARD (ESH-0363): record the DECLARED parameter type
        // keywords before anything can return early. Both the "already
        // declared" fast paths below skip the type mapping entirely, and a
        // module that redeclares an extern (e.g. two `(require …)`s reaching the
        // same wrapper) would otherwise leave its call sites unguarded.
        {
            std::vector<std::string> declared;
            declared.reserve(num_params);
            for (uint64_t i = 0; i < num_params; i++) {
                if (op->extern_op.parameters[i].type == ESHKOL_STRING &&
                    op->extern_op.parameters[i].str_val.ptr) {
                    declared.emplace_back(op->extern_op.parameters[i].str_val.ptr);
                } else {
                    declared.emplace_back();
                }
            }
            extern_param_type_names_[func_name] = declared;
            extern_param_type_names_[real_func_name] = std::move(declared);
        }

        // EXTERN CONFLICT FIX: Check if function already exists in the module or function_table
        // This avoids creating conflicting declarations (e.g., printf with void vs int return)
        // which causes LLVM to create mangled names like printf.4
        if (Function* existing_func = module->getFunction(real_func_name)) {
            // Function already exists - use the existing declaration
            applyExternFunctionAttributes(op->extern_op, existing_func);
            function_table[func_name] = wrap_with_ffi_gate
                ? externFfiGateWrapper(existing_func, real_func_name)
                : existing_func;
            eshkol_info("External function '%s' already declared, reusing existing declaration", real_func_name);
            // ESH-0362: reuse binds the Eshkol name to a signature the
            // declaration did not ask for. That is intentional for benign
            // return-type disagreements (the `printf` void-vs-int case this path
            // exists for), but a differing PARAMETER COUNT silently changes the
            // call shape: `(extern void h :real strlen)` reused the runtime's own
            // 1-parameter `strlen` declaration, so `(h)` was a 0-vs-1 arity
            // mismatch that the call site used to paper over by padding a null
            // argument — i.e. handing `strlen` a null pointer to dereference.
            // The call site now rejects it, so name the disagreement here, where
            // it can actually be fixed.
            FunctionType* existing_ft = existing_func->getFunctionType();
            bool declared_variadic = false;
            for (uint64_t p = 0; p < num_params; p++) {
                if (op->extern_op.parameters[p].type == ESHKOL_STRING &&
                    op->extern_op.parameters[p].str_val.ptr &&
                    std::strcmp(op->extern_op.parameters[p].str_val.ptr, "...") == 0) {
                    declared_variadic = true;
                    break;
                }
            }
            if (!existing_ft->isVarArg() && !declared_variadic &&
                existing_ft->getNumParams() != num_params) {
                eshkol_warn(
                    "extern '%s' declares %llu parameter(s) but C symbol '%s' is "
                    "already declared in this module with %u — the existing "
                    "declaration wins, so calls to '%s' must supply %u argument(s). "
                    "Declare the extern with the symbol's real signature to avoid "
                    "the surprise.",
                    func_name, (unsigned long long)num_params, real_func_name,
                    existing_ft->getNumParams(), func_name,
                    existing_ft->getNumParams());
            }
            return nullptr;
        }

        // Also check function_table in case it was declared with a different real name
        auto ft_it = function_table.find(func_name);
        if (ft_it != function_table.end() && ft_it->second) {
            applyExternFunctionAttributes(op->extern_op, ft_it->second);
            if (wrap_with_ffi_gate &&
                !ft_it->second->getName().starts_with("__eshkol_ffi_gate.")) {
                function_table[func_name] =
                    externFfiGateWrapper(ft_it->second, real_func_name);
            }
            eshkol_info("External function '%s' already in function_table, skipping re-declaration", func_name);
            return nullptr;
        }

        // Map type strings to LLVM types
        auto mapStringToType = [this](const char* type_str) -> Type* {
            if (strcmp(type_str, "void") == 0 || strcmp(type_str, "null") == 0) return void_type;
            if (strcmp(type_str, "int") == 0) return int32_type;
            if (strcmp(type_str, "long") == 0) return int64_type;
            if (strcmp(type_str, "float") == 0) return Type::getFloatTy(*context);
            if (strcmp(type_str, "double") == 0) return double_type;
            if (strcmp(type_str, "char*") == 0 || strcmp(type_str, "string") == 0) {
                return PointerType::getUnqual(*context);
            }
            if (strcmp(type_str, "...") == 0) return nullptr;
            // Fixed-width machine scalar types (freestanding / FFI / WASM)
            if (strcmp(type_str, "u8") == 0 || strcmp(type_str, "i8") == 0) return int8_type;
            if (strcmp(type_str, "u16") == 0 || strcmp(type_str, "i16") == 0) return int16_type;
            if (strcmp(type_str, "u32") == 0 || strcmp(type_str, "i32") == 0) return int32_type;
            if (strcmp(type_str, "u64") == 0 || strcmp(type_str, "i64") == 0) return int64_type;
            if (strcmp(type_str, "usize") == 0 || strcmp(type_str, "isize") == 0) {
                return module->getDataLayout().getIntPtrType(*context);
            }
            if (strcmp(type_str, "f32") == 0) return Type::getFloatTy(*context);
            if (strcmp(type_str, "f64") == 0) return double_type;
            // `void*` is accepted as a friendlier alias for `ptr` — a C
            // declaration copy-pasted as `(extern ptr foo void*)` used to
            // silently default to int64 with only a warning, corrupting the
            // call ABI (a pointer argument/return packed as a 64-bit int).
            if (strcmp(type_str, "ptr") == 0 || strcmp(type_str, "void*") == 0)
                return PointerType::getUnqual(*context);
            // Default to int64 for unknown types
            eshkol_warn("Unknown type '%s', defaulting to int64", type_str);
            return int64_type;
        };

        // Get return type
        Type* return_type = mapStringToType(return_type_str);

        // Get parameter types
        std::vector<Type*> param_types;
        for (uint64_t i = 0; i < num_params; i++) {
            if (op->extern_op.parameters[i].type == ESHKOL_STRING) {
                Type* param_type = mapStringToType(op->extern_op.parameters[i].str_val.ptr);
                if (param_type != nullptr)
                    param_types.push_back(param_type);
                else {
                    is_vaarg = true;
                    // Variadic externs are NOT safe on arm64: the AArch64
                    // AAPCS64 variadic calling convention spills named+
                    // variadic args to the stack from the register save
                    // area, but Eshkol's codegen passes fixed-position
                    // args in registers as if the callee were non-variadic
                    // — args after the fixed prefix arrive corrupted (seen
                    // in practice: `open(path, O_CREAT, mode)`'s `mode`
                    // arrived as garbage, see lib/core/memory_store.esk
                    // header comment). Only fixed-arity `extern`s are
                    // safe; wrap variadic libc functions (printf, open,
                    // ioctl, …) behind a small fixed-arity C shim instead
                    // of declaring them `extern` directly with `...`.
                    eshkol_warn(
                        "extern '%s' (real: %s) is declared variadic ('...'): "
                        "variadic externs are unsafe on arm64 (argument "
                        "corruption past the fixed prefix — see "
                        "lib/core/memory_store.esk header comment and "
                        "docs/reference/agent/ffi.md). Only fixed-arity "
                        "externs are portable; wrap this function behind a "
                        "fixed-arity C shim instead.",
                        func_name, real_func_name);
                }
            } else {
                eshkol_warn("Parameter type must be a string, defaulting to int64");
                param_types.push_back(int64_type);
            }
        }

        // Create function type
        FunctionType* func_type = FunctionType::get(
            return_type, param_types, is_vaarg
        );

        // Create function declaration using the real function name
        Function* extern_func = Function::Create(
            func_type,
            Function::ExternalLinkage,
            real_func_name,
            module.get()
        );
        applyExternFunctionAttributes(op->extern_op, extern_func);

        // Add to function table using the given name so it can be called by
        // that name. A program's own declaration is bound to the `ffi` gate
        // wrapper rather than to the symbol, so every call site passes the gate.
        function_table[func_name] = wrap_with_ffi_gate
            ? externFfiGateWrapper(extern_func, real_func_name)
            : extern_func;

        eshkol_info("Declared external function: %s (real: %s) with %llu parameters",
                   func_name, real_func_name, (unsigned long long)num_params);

        // extern declarations don't return a value at runtime, just nullptr
        return nullptr;
    }

Value* EshkolLLVMCodeGen::codegenEval(const eshkol_operations_t* op) {
        if (op->call_op.num_vars < 1) {
            eshkol_error("eval requires at least 1 argument");
            return packNullToTaggedValue();
        }

        Value* sexp = codegenAST(&op->call_op.variables[0]);
        if (!sexp) return packNullToTaggedValue();
        sexp = ensureTaggedValue(sexp);

        Value* arena_ptr = getArenaPtr();

        if (op->call_op.num_vars >= 2) {
            // (eval expr env) — sret wrapper to avoid struct-return ABI mismatch
            // between JIT-emitted IR and the host C runtime.
            Value* env = codegenAST(&op->call_op.variables[1]);
            if (!env) return packNullToTaggedValue();
            env = ensureTaggedValue(env);

            Function* eval_env_func = module->getFunction("eshkol_eval_env_sret");
            if (!eval_env_func) {
                FunctionType* ft = FunctionType::get(builder->getVoidTy(),
                    {builder->getPtrTy(), builder->getPtrTy(),
                     builder->getPtrTy(), builder->getPtrTy()}, false);
                eval_env_func = Function::Create(ft, Function::ExternalLinkage,
                    "eshkol_eval_env_sret", module.get());
            }
            Value* sexp_ptr = builder->CreateAlloca(tagged_value_type, nullptr, "eval_env_sexp");
            builder->CreateStore(sexp, sexp_ptr);
            Value* env_ptr = builder->CreateAlloca(tagged_value_type, nullptr, "eval_env_env");
            builder->CreateStore(env, env_ptr);
            Value* result_ptr = builder->CreateAlloca(tagged_value_type, nullptr, "eval_env_result");
            builder->CreateCall(eval_env_func, {result_ptr, sexp_ptr, env_ptr, arena_ptr});
            return builder->CreateLoad(tagged_value_type, result_ptr);
        } else {
            // (eval expr) — use eshkol_eval via sret pattern (pointer passing)
            // to avoid struct ABI mismatches between JIT-compiled and C runtime code.
            Function* eval_func = module->getFunction("eshkol_eval_sret");
            if (!eval_func) {
                FunctionType* ft = FunctionType::get(builder->getVoidTy(),
                    {builder->getPtrTy(), builder->getPtrTy(), builder->getPtrTy()}, false);
                eval_func = Function::Create(ft, Function::ExternalLinkage,
                    "eshkol_eval_sret", module.get());
            }
            Value* sexp_ptr = builder->CreateAlloca(tagged_value_type, nullptr, "eval_sexp");
            builder->CreateStore(sexp, sexp_ptr);
            Value* result_ptr = builder->CreateAlloca(tagged_value_type, nullptr, "eval_result");
            builder->CreateCall(eval_func, {result_ptr, sexp_ptr, arena_ptr});
            return builder->CreateLoad(tagged_value_type, result_ptr);
        }
    }

Value* EshkolLLVMCodeGen::codegenNullEnvironment(const eshkol_operations_t* op) {
        (void)op;  // Version argument ignored — only R7RS (7) is supported
        return packNullToTaggedValue();  // '() — empty alist
    }

Value* EshkolLLVMCodeGen::codegenSchemeReportEnvironment(const eshkol_operations_t* op) {
        (void)op;  // Version argument ignored

        // R7RS base library procedure names
        static const std::vector<std::string> r7rs_procs = {
            // Numeric
            "+", "-", "*", "/", "=", "<", ">", "<=", ">=",
            "abs", "max", "min", "modulo", "remainder", "quotient",
            "floor", "ceiling", "truncate", "round",
            "exact?", "inexact?", "zero?", "positive?", "negative?",
            "number?", "integer?", "real?", "complex?",
            "exact->inexact", "inexact->exact", "exact", "inexact",
            "addr-of", "compiler-fence", "memory-fence",
            "null-ptr", "ptr->usize", "usize->ptr", "ptr-add",
            "atomic-load", "atomic-store!", "atomic-exchange!",
            "atomic-compare-exchange!",
            "atomic-fetch-add!", "atomic-fetch-sub!", "atomic-fetch-and!",
            "atomic-fetch-or!", "atomic-fetch-xor!", "target-intrinsic", "unsafe-asm",
            "define-layout", "static-assert", "sizeof", "alignof", "offsetof",
            "bit-offset", "field-addr", "field-ref", "field-set!",
            "volatile-field-ref", "volatile-field-set!",
            "volatile-load", "volatile-store!",
            "exact-integer?", "square",
            "floor-quotient", "floor-remainder", "floor/",
            "truncate-quotient", "truncate-remainder", "truncate/",
            "number->string", "string->number",
            "sin", "cos", "tan", "exp", "log", "sqrt", "expt",
            "nan?", "infinite?", "finite?",
            // Boolean
            "not", "boolean?", "boolean=?",
            // Pairs and lists
            "cons", "car", "cdr", "pair?", "null?", "list?",
            "list", "length", "append", "reverse", "map", "for-each", "filter", "list-copy",
            "list-set!",
            "assoc", "assv", "assq", "member", "memv", "memq",
            "caar", "cadr", "cdar", "cddr",
            // Symbols
            "symbol?", "symbol->string", "string->symbol", "symbol=?",
            // Characters
            "char?", "char->integer", "integer->char",
            "char-upcase", "char-downcase",
            "char=?", "char<?", "char>?", "char<=?", "char>=?",
            "char-ci=?", "char-ci<?", "char-ci>?", "char-ci<=?", "char-ci>=?",
            "char-alphabetic?", "char-numeric?", "char-whitespace?",
            "char-upper-case?", "char-lower-case?", "char-foldcase", "digit-value",
            // Strings
            "string?", "string-length", "string-ref",
            "string-append", "substring", "string-copy", "string-copy!",
            "string->list", "list->string",
            "string=?", "string<?", "string>?", "string<=?", "string>=?",
            "string-ci=?", "string-ci<?", "string-ci>?", "string-ci<=?", "string-ci>=?",
            "string-foldcase", "string-for-each", "string-map",
            // Vectors
            "vector?", "make-vector", "vector", "vector-length",
            "vector-ref", "vector-set!", "vector-copy!", "vector-copy", "vector-append",
            "vector-fill!", "vector->list", "list->vector",
            "vector-for-each", "vector-map",
            // Control
            "procedure?", "apply", "map", "for-each",
            "call-with-current-continuation", "values", "call-with-values",
            // I/O
            "display", "newline", "write", "read",
            "open-input-file", "open-output-file", "open-output-file-append", "read-line", "read-string", "close-port",
            "close-input-port", "close-output-port",
            "eof-object?", "eof-object",
            "read-char", "peek-char", "char-ready?", "write-char", "write-string",
            "current-input-port", "current-output-port", "current-error-port",
            "input-port?", "output-port?", "port?", "textual-port?", "binary-port?",
            "open-input-string", "open-output-string", "get-output-string",
            "string-port?", "input-port-open?", "output-port-open?",
            "open-binary-input-file", "open-binary-output-file",
            "read-u8", "peek-u8", "write-u8", "read-bytevector", "write-bytevector",
            "read-bytevector!", "u8-ready?",
            // Exceptions
            "error", "with-exception-handler", "raise", "guard",
            "error-object?", "error-object-message", "error-object-irritants",
            // Continuations
            "call/cc", "call-with-current-continuation", "dynamic-wind",
            "call-with-port", "call-with-input-file", "call-with-output-file",
            "with-input-from-file", "with-output-to-file",
            "write-shared", "write-simple",
            // Promises
            "delay", "force", "promise?", "make-promise",
            // Rationals
            "rational?", "numerator", "denominator", "make-rational", "rationalize",
            // Bytevectors
            "make-bytevector", "bytevector", "bytevector-length",
            "bytevector-u8-ref", "bytevector-u8-set!",
            "bytevector-copy", "bytevector-copy!", "bytevector-append",
            "bytevector?", "utf8->string", "string->utf8",
            "dequant-q4_0", "dequant-q8_0",
            // System
            "exit", "emergency-exit", "command-line",
            "getenv", "get-environment-variable",
            "file-exists?", "delete-file",
            "current-second", "current-jiffy", "jiffies-per-second",
            "features",
            // v1.2 system/path/process
            "os-type", "os-arch", "hostname", "username",
            "cpu-count", "getpid", "home-directory",
            "sleep-ms", "executable-exists?", "executable-path",
            "monotonic-time-ms", "temp-directory", "prevent-sleep", "allow-sleep",
            "__arena-used",
            "current-timestamp", "current-time-ns", "format-iso8601", "parse-iso8601",
            "format-relative", "local-timezone-offset",
            "path-join", "path-dirname", "path-basename", "path-extname",
            "path-is-absolute?", "path-normalize", "realpath",
            "file-stat", "file-copy", "mkdir-recursive", "mkdtemp",
            "make-temp-file", "make-temp-dir",
            "directory-delete-recursive",
            "shell-quote", "fork", "execv",
            "process-spawn", "process-wait", "poll-fd",
            "tensor-save", "tensor-load",
            "file-chmod", "symlink-create", "symlink-read",
            "directory-walk", "mkstemp", "process-kill",
            "file-mtime", "file-atime", "file-lock", "file-unlock",
            "path-relative", "path-resolve", "glob-expand", "glob-match",
            "process-setpgid", "process-kill-tree",
            "process-spawn-pty", "process-read-nonblocking",
            "process-pid", "file-mmap", "file-munmap",
            "unix-socket-connect", "socket-send", "socket-recv", "socket-close",
            "term-set-scroll-region", "term-reset-scroll-region",
            "term-enable-mouse", "term-disable-mouse", "term-read-mouse-event",
            "term-enable-alternate-screen", "term-disable-alternate-screen",
            "term-clipboard-write", "term-clipboard-read", "term-hyperlink",
            "term-detect-capabilities", "term-bell",
            "fs-watch-native", "fs-watch-recursive", "fs-watch-poll", "fs-unwatch",
            "ansi-strip", "string-display-width", "string-truncate-display",
            "url-encode", "url-decode", "url-parse",
            "base64-encode-string", "base64-decode-string",
            "base64url-encode", "base64url-decode", "uuid-v4",
            "constant-time-equal?", "sha256-file",
            "regex-compile", "regex-free", "regex-match", "regex-match?",
            "regex-match-groups", "regex-split",
            "diff-lines", "fuzzy-match", "semver-parse",
            "semver-compare", "semver-satisfies?",
            "make-pipe", "fd-write", "make-line-reader",
            "line-reader-poll", "line-reader-close", "fd-close",
            "make-event-loop", "event-loop-add-fd!", "event-loop-remove-fd!",
            "event-loop-poll", "event-loop-close", "event-loop-backend",
            "make-coroutine", "coroutine-resume", "coroutine-raise",
            "coroutine-yield", "coroutine-status", "coroutine-release!",
            "current-coroutine", "coroutine?", "coroutine-stats",
            "make-lru-cache", "lru-get", "lru-set!", "lru-has?",
            "lru-delete!", "lru-clear!", "lru-size", "format", "_format-list",
            "http-server-create", "http-server-port", "http-server-accept",
            "http-server-respond", "http-server-close", "http-request",
            "websocket-connect", "websocket-send", "websocket-send-binary",
            "websocket-receive", "websocket-close",
            "compression-available", "deflate", "inflate", "gzip", "gunzip",
            "yoga-node-create", "yoga-node-set!", "yoga-node-add-child!",
            "yoga-node-calculate!", "yoga-node-get-computed", "yoga-node-free!",
            "ts-parser-new", "ts-parser-free", "ts-parse", "ts-tree-free",
            "ts-node-type", "ts-node-text", "ts-node-children",
            "ts-query-new", "ts-query-matches", "ts-query-free",
            "ts-available", "ts-tree-root",
            "http-set-proxy", "http-set-tls-client-cert",
            "display-error",
            "string-ends-with?", "string-index-of",
            "string-pad-left", "string-pad-right",
            "kb-save", "kb-load", "tensor-token-estimate",
            "fg-marginal", "fg-entropy", "free-energy-bethe", "kb-retract!",
            "make-substitution", "unify", "walk",
            "make-fact", "make-kb", "kb-assert!", "kb-query", "kb-query-prefix",
            "make-factor-graph", "fg-add-factor!", "fg-infer!",
            "free-energy", "expected-free-energy",
            "make-workspace", "ws-register!", "ws-step!",
            "make-dnc-memory", "dnc-content-address", "dnc-loc-address",
            "dnc-read", "dnc-write!", "dnc-alloc-weights", "dnc-read-grad",
            "dnc-memory?",
            "sdnc-program", "sdnc-run", "sdnc-weight-grad", "sdnc-params",
            "sdnc-set-params!", "sdnc-improve!", "sdnc?",
            "ad-tape-new", "ad-tape-release", "ad-tape-length", "ad-const", "ad-var",
            "ad-add", "ad-sub", "ad-mul", "ad-div", "ad-pow",
            "ad-sin", "ad-cos", "ad-exp", "ad-log", "ad-sqrt",
            "ad-neg", "ad-abs", "ad-relu", "ad-sigmoid", "ad-tanh",
            "ad-backward", "ad-gradient", "ad-gradient-of",
            "ad-node-value", "ad-value", "ad-value-of",
            "onnx-export-tensor",
            "logic-var?", "substitution?", "fact?", "kb?",
            "factor-graph?", "workspace?", "tensor?", "dual?",
            "fg-update-cpt!", "kb-count",
            "image-read", "image-write", "image-to-grayscale",
            // Native pixel fills (Noesis 2026-05-07 substrate request)
            "tensor-rect-fill!", "tensor-disk-fill!",
            // Eval
            "eval",
        };

        // Build alist: ((symbol . symbol) ...) — each entry is (name . name)
        // Start from null, prepend each symbol
        Value* result = packNullToTaggedValue();

        for (auto it = r7rs_procs.rbegin(); it != r7rs_procs.rend(); ++it) {
            // Create symbol for the procedure name
            Value* sym = packPtrToTaggedValue(
                ctx_->internStringWithHeader(it->c_str(), HEAP_SUBTYPE_SYMBOL),
                ESHKOL_VALUE_HEAP_PTR);

            // cons symbol onto the list
            Value* cons_i64 = codegenTaggedArenaConsCellFromTaggedValue(sym, result);
            result = packPtrToTaggedValue(cons_i64, ESHKOL_VALUE_HEAP_PTR);
        }

        return result;
    }

Value* EshkolLLVMCodeGen::codegenInteractionEnvironment(const eshkol_operations_t* op) {
        (void)op;

        // Collect unique symbol names from global symbol table
        // Skip internal names (those containing "_func", "_sexpr", etc.)
        std::vector<std::string> names;
        for (const auto& [name, _] : global_symbol_table) {
            // Skip internal/implementation entries
            if (name.find("_func") != std::string::npos) continue;
            if (name.find("_sexpr") != std::string::npos) continue;
            if (name.find("lambda_") == 0) continue;
            if (name.empty()) continue;
            names.push_back(name);
        }
        std::sort(names.begin(), names.end());

        // Build alist of (symbol-name . symbol-name) pairs
        Value* result = packNullToTaggedValue();

        for (auto it = names.rbegin(); it != names.rend(); ++it) {
            Value* sym = packPtrToTaggedValue(
                ctx_->internStringWithHeader(it->c_str(), HEAP_SUBTYPE_SYMBOL),
                ESHKOL_VALUE_HEAP_PTR);

            Value* cons_i64 = codegenTaggedArenaConsCellFromTaggedValue(sym, result);
            result = packPtrToTaggedValue(cons_i64, ESHKOL_VALUE_HEAP_PTR);
        }

        return result;
    }

Value* EshkolLLVMCodeGen::codegenIfCall(const eshkol_operations_t* op) {
        return flow_->codegenIf(op);
    }

Value* EshkolLLVMCodeGen::codegenBegin(const eshkol_operations_t* op) {
        return flow_->codegenBegin(op);
    }

Value* EshkolLLVMCodeGen::codegenConsCell(const eshkol_ast_t* ast) {
        // Generate code for a cons cell AST node using arena allocation
        if (!ast->cons_cell.car || !ast->cons_cell.cdr) {
            eshkol_error("Invalid cons cell structure");
            return nullptr;
        }
        
        // Production implementation: use arena allocation for cons cells
        Value* car_val = codegenAST(ast->cons_cell.car);
        Value* cdr_val = codegenAST(ast->cons_cell.cdr);
        
        if (!car_val || !cdr_val) return nullptr;
        
        // Use arena-based allocation for proper cons cell creation
        return codegenArenaConsCell(car_val, cdr_val);
    }

Function* EshkolLLVMCodeGen::getTailTransferSlotFunc() {
        Function* f = module->getFunction("eshkol_tail_transfer_slot");
        if (!f) {
            FunctionType* ft = FunctionType::get(builder->getPtrTy(), {}, false);
            f = Function::Create(ft, Function::ExternalLinkage,
                                 "eshkol_tail_transfer_slot", module.get());
        }
        return f;
    }

FunctionType* EshkolLLVMCodeGen::tailUniformEntryType() {
        return FunctionType::get(tagged_value_type,
                                 {builder->getPtrTy(), int64_type}, false);
    }

Function* EshkolLLVMCodeGen::getOrDeclareTailBody(Function* target) {
        if (!target) return nullptr;
        std::string name = target->getName().str() + kTailBodySuffix;
        if (Function* existing = module->getFunction(name)) {
            return existing->getFunctionType() == target->getFunctionType() ? existing
                                                                            : nullptr;
        }
        Function* body = Function::Create(target->getFunctionType(),
                                          Function::InternalLinkage, name, module.get());
        body->setCallingConv(target->getCallingConv());
        tail_body_decls_.push_back(body);
        return body;
    }

Function* EshkolLLVMCodeGen::getOrCreateTailUniformEntry(Function* target) {
        if (!target) return nullptr;
        std::string name = target->getName().str() + kTailUniformSuffix;
        if (Function* existing = module->getFunction(name)) {
            return existing->getFunctionType() == tailUniformEntryType() ? existing
                                                                        : nullptr;
        }
        // The record's buffer is what the entry reads from, so a procedure with
        // more parameters than the buffer holds cannot be a transfer target.
        if (target->getFunctionType()->getNumParams() >
            (unsigned)ESHKOL_TAIL_TRANSFER_MAX_ARGS) {
            return nullptr;
        }
        Function* body = getOrDeclareTailBody(target);
        if (!body) return nullptr;

        Function* uniform = Function::Create(tailUniformEntryType(),
                                             Function::InternalLinkage, name, module.get());
        uniform->addFnAttr(Attribute::NoInline);

        IRBuilder<>::InsertPointGuard guard(*builder);
        auto saved_debug_loc = builder->getCurrentDebugLocation();
        builder->SetCurrentDebugLocation(DebugLoc());

        BasicBlock* entry = BasicBlock::Create(*context, "entry", uniform);
        builder->SetInsertPoint(entry);

        Argument* argv = uniform->getArg(0);
        Argument* argc = uniform->getArg(1);
        argv->setName("tt_argv");
        argc->setName("tt_argc");

        const unsigned nparams = target->getFunctionType()->getNumParams();
        std::vector<Value*> args;
        args.reserve(nparams);
        for (unsigned i = 0; i < nparams; ++i) {
            Value* slot = builder->CreateGEP(tagged_value_type, argv,
                                             ConstantInt::get(int64_type, i));
            // Slots the transfer did not fill are read as tagged null rather
            // than as whatever a previous transfer left behind.
            Value* supplied = builder->CreateICmpULT(ConstantInt::get(int64_type, i),
                                                     argc, "tt_arg_supplied");
            Value* loaded = builder->CreateLoad(tagged_value_type, slot, "tt_arg");
            args.push_back(builder->CreateSelect(supplied, loaded,
                                                 packNullToTaggedValue(), "tt_arg_sel"));
        }

        CallInst* call = builder->CreateCall(body, args);
        builder->CreateRet(call);

        builder->SetCurrentDebugLocation(saved_debug_loc);
        return uniform;
    }

Value* EshkolLLVMCodeGen::tailTransferField(Value* slot, size_t offset, const char* name) {
        return builder->CreateGEP(int8_type, slot,
                                  ConstantInt::get(int64_type, (int64_t)offset), name);
    }

Value* EshkolLLVMCodeGen::emitTailTransfer(Function* callee, const std::vector<Value*>& args) {
        if (!callee || !tail_transfer_home_) return nullptr;
        // Only the function that will receive a driver may transfer.
        BasicBlock* here = builder->GetInsertBlock();
        if (!here || here->getParent() != tail_transfer_home_) return nullptr;
        // The record fixes the widest argument list a transfer can express.
        if (args.size() > (size_t)ESHKOL_TAIL_TRANSFER_MAX_ARGS) return nullptr;
        // The uniform entry supplies the callee's declared parameters from the
        // record, so the site has to be an exact-arity call to a non-variadic
        // callee; anything else keeps the ordinary path and its diagnostics.
        FunctionType* callee_type = callee->getFunctionType();
        if (callee_type->isVarArg()) return nullptr;
        if (args.size() != callee_type->getNumParams()) return nullptr;
        for (unsigned i = 0; i < callee_type->getNumParams(); ++i) {
            // Only by-value tagged data crosses a transfer. A pointer argument
            // -- a capture slot, or a raw pointer at an FFI declaration -- is
            // refused: ADR-0006 principle 8 forbids a caller-frame pointer from
            // crossing a tail transfer, and the transfer returns from the frame
            // that owns it. Every such site in the tree is an `extern` FFI
            // declaration, and those must not be transferred in any case.
            if (!args[i] || args[i]->getType() != tagged_value_type) return nullptr;
            if (callee_type->getParamType(i) != tagged_value_type) return nullptr;
        }
        if (callee_type->getReturnType() != tagged_value_type) return nullptr;

        Function* uniform = getOrCreateTailUniformEntry(callee);
        if (!uniform) return nullptr;

        Value* slot = builder->CreateCall(getTailTransferSlotFunc(), {}, "tt_slot");
        for (size_t i = 0; i < args.size(); ++i) {
            Value* dst = tailTransferField(
                slot,
                offsetof(eshkol_tail_transfer_t, argv) + i * sizeof(eshkol_tagged_value_t),
                "tt_argv_slot");
            builder->CreateStore(args[i], dst);
        }
        builder->CreateStore(
            ConstantInt::get(int32_type, (uint32_t)args.size()),
            tailTransferField(slot, offsetof(eshkol_tail_transfer_t, argc), "tt_argc_p"));
        builder->CreateStore(
            uniform,
            tailTransferField(slot, offsetof(eshkol_tail_transfer_t, target), "tt_target_p"));
        // `pending` last: everything the driver will read is in place before the
        // flag that tells it to read them.
        builder->CreateStore(
            ConstantInt::get(int32_type, 1),
            tailTransferField(slot, offsetof(eshkol_tail_transfer_t, pending), "tt_pending_p"));

        tail_transfer_emitted_ = true;
        return packNullToTaggedValue();
    }

Function* EshkolLLVMCodeGen::getOrCreateClosureTailUniformEntry(unsigned nargs) {
        const std::string name = "__eshkol_closure_tail_uniform_" + std::to_string(nargs);
        if (Function* existing = module->getFunction(name)) {
            return existing->getFunctionType() == tailUniformEntryType() ? existing : nullptr;
        }
        Function* uniform = Function::Create(tailUniformEntryType(),
                                             Function::InternalLinkage, name, module.get());
        uniform->addFnAttr(Attribute::NoInline);

        IRBuilder<>::InsertPointGuard guard(*builder);
        auto saved_debug_loc = builder->getCurrentDebugLocation();
        builder->SetCurrentDebugLocation(DebugLoc());
        Function* prev_function = current_function;
        current_function = uniform;

        BasicBlock* entry = BasicBlock::Create(*context, "entry", uniform);
        builder->SetInsertPoint(entry);
        Argument* argv = uniform->getArg(0);
        argv->setName("tt_argv");
        uniform->getArg(1)->setName("tt_argc");

        // Every value leaves the record before anything runs: the procedure
        // entered below may queue the next transfer into the same buffer.
        Value* closure = builder->CreateLoad(tagged_value_type, argv, "tt_closure");
        std::vector<Value*> args;
        for (unsigned i = 0; i < nargs; ++i) {
            args.push_back(builder->CreateLoad(tagged_value_type,
                builder->CreateGEP(tagged_value_type, argv, ConstantInt::get(int64_type, i + 1)),
                "tt_arg"));
        }

        // Name the code address the dispatcher will enter, but only for a
        // closure whose declared arity takes exactly these arguments: then
        // nothing between here and that entry can raise, so the name is
        // consumed by the entry it names and never outlives this call.
        Value* slot = builder->CreateCall(getTailTransferSlotFunc(), {}, "tt_slot");
        Value* handoff_p = tailTransferField(
            slot, offsetof(eshkol_tail_transfer_t, handoff), "tt_handoff_p");
        BasicBlock* is_closure_bb = BasicBlock::Create(*context, "tt_is_closure", uniform);
        BasicBlock* env_bb = BasicBlock::Create(*context, "tt_env", uniform);
        BasicBlock* no_env_bb = BasicBlock::Create(*context, "tt_no_env", uniform);
        BasicBlock* name_bb = BasicBlock::Create(*context, "tt_name", uniform);
        BasicBlock* call_bb = BasicBlock::Create(*context, "tt_call", uniform);
        Value* callable = builder->CreateICmpEQ(getBaseType(getTaggedValueType(closure)),
            ConstantInt::get(int8_type, ESHKOL_VALUE_CALLABLE));
        builder->CreateCondBr(callable, is_closure_bb, call_bb);

        builder->SetInsertPoint(is_closure_bb);
        Value* closure_ptr = builder->CreateIntToPtr(unpackInt64FromTaggedValue(closure),
                                                     builder->getPtrTy());
        Value* env_ptr = builder->CreateLoad(builder->getPtrTy(),
            builder->CreateGEP(int8_type, closure_ptr,
                ConstantInt::get(int64_type, offsetof(eshkol_closure_t, env))));
        // Through the shared subtype accessor, so this adds no new site that
        // computes the object header's offset for itself.
        Value* is_plain_closure = tagged_->checkCallableSubtype(closure,
                                                                CALLABLE_SUBTYPE_CLOSURE);
        BasicBlock* closure_ok_bb = BasicBlock::Create(*context, "tt_closure_ok", uniform);
        builder->CreateCondBr(is_plain_closure, closure_ok_bb, call_bb);
        builder->SetInsertPoint(closure_ok_bb);
        builder->CreateCondBr(builder->CreateIsNull(env_ptr), no_env_bb, env_bb);

        // Arity exactly as the dispatcher reads it: the environment's packed
        // word, or the closure's own fields when it has no environment.
        builder->SetInsertPoint(env_bb);
        Value* packed = builder->CreateLoad(int64_type, env_ptr, "tt_packed");
        Value* env_fixed = builder->CreateAnd(builder->CreateLShr(packed, 32),
                                              ConstantInt::get(int64_type, 0xFFFF));
        Value* env_variadic = builder->CreateICmpNE(builder->CreateLShr(packed, 63),
                                                    ConstantInt::get(int64_type, 0));
        builder->CreateBr(name_bb);
        builder->SetInsertPoint(no_env_bb);
        Value* own_fixed = loadClosureArity(closure_ptr);
        Value* own_flags = builder->CreateLoad(int8_type,
            builder->CreateGEP(int8_type, closure_ptr,
                ConstantInt::get(int64_type, offsetof(eshkol_closure_t, flags))));
        Value* own_variadic = builder->CreateICmpNE(
            builder->CreateAnd(own_flags, ConstantInt::get(int8_type, CLOSURE_FLAG_VARIADIC)),
            ConstantInt::get(int8_type, 0));
        builder->CreateBr(name_bb);

        builder->SetInsertPoint(name_bb);
        PHINode* fixed = builder->CreatePHI(int64_type, 2, "tt_fixed");
        fixed->addIncoming(env_fixed, env_bb);
        fixed->addIncoming(own_fixed, no_env_bb);
        PHINode* variadic = builder->CreatePHI(int1_type, 2, "tt_variadic");
        variadic->addIncoming(env_variadic, env_bb);
        variadic->addIncoming(own_variadic, no_env_bb);
        Value* exact = builder->CreateAnd(
            builder->CreateNot(variadic),
            builder->CreateICmpEQ(fixed, ConstantInt::get(int64_type, nargs)));
        BasicBlock* store_bb = BasicBlock::Create(*context, "tt_store_handoff", uniform);
        builder->CreateCondBr(exact, store_bb, call_bb);
        builder->SetInsertPoint(store_bb);
        builder->CreateStore(builder->CreateLoad(builder->getPtrTy(), closure_ptr, "tt_code"),
                             handoff_p);
        builder->CreateBr(call_bb);

        builder->SetInsertPoint(call_bb);
        Value* result = codegenClosureCall(closure, args, "tail-call");
        if (!eshkol::llvm_compat::terminatorOrNull(builder->GetInsertBlock())) {
            builder->CreateStore(ConstantPointerNull::get(builder->getPtrTy()), handoff_p);
            builder->CreateRet(result);
        }

        current_function = prev_function;
        builder->SetCurrentDebugLocation(saved_debug_loc);
        return uniform;
    }

Value* EshkolLLVMCodeGen::emitClosureTailTransfer(const eshkol_operations_t* op) {
        BasicBlock* here = builder->GetInsertBlock();
        if (!closure_tail_home_ || !here || here->getParent() != closure_tail_home_) return nullptr;
        // argv[0] holds the closure, so one slot fewer remains for arguments.
        if (op->call_op.num_vars + 1 > (uint64_t)ESHKOL_TAIL_TRANSFER_MAX_ARGS) return nullptr;
        Function* uniform = getOrCreateClosureTailUniformEntry((unsigned)op->call_op.num_vars);
        if (!uniform) return nullptr;

        // The operator first, then the operands left to right: the order the
        // ordinary closure call evaluates them in.
        Value* callee = codegenAST(op->call_op.func);
        if (!callee || eshkol::llvm_compat::terminatorOrNull(builder->GetInsertBlock())) {
            return callee ? UndefValue::get(tagged_value_type) : nullptr;
        }
        callee = ensureTaggedValue(callee);
        std::vector<Value*> args;
        for (uint64_t i = 0; i < op->call_op.num_vars; ++i) {
            Value* arg = codegenAST(&op->call_op.variables[i]);
            if (eshkol::llvm_compat::terminatorOrNull(builder->GetInsertBlock())) {
                return UndefValue::get(tagged_value_type);
            }
            args.push_back(arg ? ensureTaggedValue(arg) : packNullToTaggedValue());
        }

        Value* slot = builder->CreateCall(getTailTransferSlotFunc(), {}, "tt_slot");
        auto store_slot = [&](unsigned i, Value* v) {
            builder->CreateStore(v, tailTransferField(
                slot, offsetof(eshkol_tail_transfer_t, argv) + i * sizeof(eshkol_tagged_value_t),
                "tt_argv_slot"));
        };
        store_slot(0, callee);
        for (size_t i = 0; i < args.size(); ++i) store_slot((unsigned)i + 1, args[i]);
        builder->CreateStore(
            ConstantInt::get(int32_type, (uint32_t)(args.size() + 1)),
            tailTransferField(slot, offsetof(eshkol_tail_transfer_t, argc), "tt_argc_p"));
        builder->CreateStore(
            uniform,
            tailTransferField(slot, offsetof(eshkol_tail_transfer_t, target), "tt_target_p"));
        builder->CreateStore(
            ConstantInt::get(int32_type, 1),
            tailTransferField(slot, offsetof(eshkol_tail_transfer_t, pending), "tt_pending_p"));
        closure_tail_emitted_ = true;
        return packNullToTaggedValue();
    }

bool EshkolLLVMCodeGen::splitFunctionForTailDriver(Function* f) {
        if (!f || f->isDeclaration()) return false;
        Function* body = getOrDeclareTailBody(f);
        if (!body || !body->isDeclaration()) return false;

        body->setAttributes(f->getAttributes());
        body->setCallingConv(f->getCallingConv());
        // The debug-info scope has to travel with the instructions that carry
        // DILocations into it, or the verifier rejects every one of them.
        if (DISubprogram* sp = f->getSubprogram()) {
            f->setSubprogram(nullptr);
            body->setSubprogram(sp);
        }

        // Move the basic blocks, then rebind the parameters.
        body->splice(body->begin(), f);
        for (unsigned i = 0; i < f->arg_size(); ++i) {
            Argument* from = f->getArg(i);
            Argument* to = body->getArg(i);
            to->setName(from->getName());
            from->replaceAllUsesWith(to);
        }

        IRBuilder<>::InsertPointGuard guard(*builder);
        auto saved_debug_loc = builder->getCurrentDebugLocation();
        builder->SetCurrentDebugLocation(DebugLoc());

        BasicBlock* entry = BasicBlock::Create(*context, "tt_driver_entry", f);
        BasicBlock* loop = BasicBlock::Create(*context, "tt_loop", f);
        BasicBlock* drive = BasicBlock::Create(*context, "tt_drive", f);
        BasicBlock* done = BasicBlock::Create(*context, "tt_done", f);

        builder->SetInsertPoint(entry);
        std::vector<Value*> fwd;
        fwd.reserve(f->arg_size());
        for (Argument& a : f->args()) fwd.push_back(&a);
        Value* slot = builder->CreateCall(getTailTransferSlotFunc(), {}, "tt_slot");
        // Entered by a closure uniform entry on behalf of a driver further
        // out: run the body and return, leaving any transfer it queues for
        // that driver. Driving here too would add a driver frame per hop.
        Value* handoff_p = tailTransferField(
            slot, offsetof(eshkol_tail_transfer_t, handoff), "tt_handoff_p");
        BasicBlock* handoff_bb = BasicBlock::Create(*context, "tt_handoff", f);
        BasicBlock* first_bb = BasicBlock::Create(*context, "tt_first_call", f);
        Value* handoff = builder->CreateLoad(builder->getPtrTy(), handoff_p, "tt_handoff");
        builder->CreateCondBr(builder->CreateICmpEQ(handoff, f), handoff_bb, first_bb);
        builder->SetInsertPoint(handoff_bb);
        builder->CreateStore(ConstantPointerNull::get(builder->getPtrTy()), handoff_p);
        builder->CreateRet(builder->CreateCall(body, fwd, "tt_handed_off"));
        builder->SetInsertPoint(first_bb);
        Value* first = builder->CreateCall(body, fwd, "tt_first");
        Value* pending_p = tailTransferField(
            slot, offsetof(eshkol_tail_transfer_t, pending), "tt_pending_p");
        Value* target_p = tailTransferField(
            slot, offsetof(eshkol_tail_transfer_t, target), "tt_target_p");
        Value* argc_p = tailTransferField(
            slot, offsetof(eshkol_tail_transfer_t, argc), "tt_argc_p");
        Value* argv_p = tailTransferField(
            slot, offsetof(eshkol_tail_transfer_t, argv), "tt_argv_p");
        builder->CreateBr(loop);

        builder->SetInsertPoint(loop);
        PHINode* result = builder->CreatePHI(tagged_value_type, 2, "tt_result");
        result->addIncoming(first, first_bb);
        Value* pending = builder->CreateLoad(int32_type, pending_p, "tt_pending");
        builder->CreateCondBr(
            builder->CreateICmpNE(pending, ConstantInt::get(int32_type, 0)), drive, done);

        builder->SetInsertPoint(drive);
        Value* target = builder->CreateLoad(builder->getPtrTy(), target_p, "tt_target");
        Value* argc = builder->CreateZExt(
            builder->CreateLoad(int32_type, argc_p, "tt_argc"), int64_type);
        // Clear before dispatching: the callee is entitled to queue the next
        // transfer, and must not have this one's flag still standing.
        builder->CreateStore(ConstantInt::get(int32_type, 0), pending_p);
        Value* next = builder->CreateCall(tailUniformEntryType(), target,
                                          {argv_p, argc}, "tt_next");
        result->addIncoming(next, builder->GetInsertBlock());
        builder->CreateBr(loop);

        builder->SetInsertPoint(done);
        builder->CreateRet(result);

        builder->SetCurrentDebugLocation(saved_debug_loc);
        eshkol_debug("Tail transfer: split %s into driver + %s",
                     f->getName().str().c_str(), body->getName().str().c_str());
        return true;
    }

void EshkolLLVMCodeGen::finalizeTailTransferThunks() {
        const llvm::Triple mod_triple = eshkolGetModuleTargetTriple(*module);
        const llvm::Triple::ArchType arch = mod_triple.getArch();
        const char* transfer_only = std::getenv("ESHKOL_TAIL_TRANSFER_ONLY");
        const bool aggregate_musttail_ok =
            !(transfer_only && transfer_only[0] == '1') &&
            (arch == llvm::Triple::aarch64 || arch == llvm::Triple::aarch64_be ||
             arch == llvm::Triple::aarch64_32);

        IRBuilder<>::InsertPointGuard guard(*builder);
        auto saved_debug_loc = builder->getCurrentDebugLocation();
        builder->SetCurrentDebugLocation(DebugLoc());

        for (Function* body : tail_body_decls_) {
            if (!body || !body->isDeclaration()) continue;
            std::string name = body->getName().str();
            const size_t suffix_len = std::strlen(kTailBodySuffix);
            if (name.size() <= suffix_len) continue;
            std::string base_name = name.substr(0, name.size() - suffix_len);
            Function* target = module->getFunction(base_name);
            if (!target || target->getFunctionType() != body->getFunctionType()) {
                Function* internal_target =
                    module->getFunction(sharedLibraryImplSymbolName(base_name));
                if (internal_target &&
                    internal_target->getFunctionType() == body->getFunctionType()) {
                    target = internal_target;
                }
            }
            if (!target || target->getFunctionType() != body->getFunctionType()) {
                // Nothing to forward to. Leaving the declaration would fail the
                // link; an explicit trap is the loud form of "the compiler lost
                // track of this callee".
                eshkol_error("Tail transfer: no public entry for %s", name.c_str());
                markFatalCodegenError();
                continue;
            }
            BasicBlock* entry = BasicBlock::Create(*context, "entry", body);
            builder->SetInsertPoint(entry);
            std::vector<Value*> fwd;
            fwd.reserve(body->arg_size());
            for (Argument& a : body->args()) fwd.push_back(&a);
            CallInst* call = builder->CreateCall(target, fwd);
            call->setTailCallKind(aggregate_musttail_ok ? CallInst::TCK_MustTail
                                                        : CallInst::TCK_Tail);
            builder->CreateRet(call);
        }
        builder->SetCurrentDebugLocation(saved_debug_loc);
    }

const std::set<std::string>& EshkolLLVMCodeGen::guardNonRaisingOperators() {
        static const std::set<std::string> ops = {
            "+", "-", "*",
            "not", "eq?", "eqv?", "equal?",
            "null?", "pair?", "zero?", "boolean?", "symbol?", "string?",
            "number?", "procedure?", "vector?", "char?",
            "cons", "list", "quote"
        };
        return ops;
    }

bool EshkolLLVMCodeGen::guardClauseExprCannotRaise(const eshkol_ast_t* e,
                                    const std::string& loop_name) {
        if (!e) return true;
        switch (e->type) {
            case ESHKOL_OP:
                break;
            case ESHKOL_CONS:
                // quoted data: no evaluation happens inside it
                return true;
            default:
                // literals and bare variable references
                return true;
        }
        const eshkol_operations_t* op = &e->operation;
        {
            enum class AstRoute { Call, If, Sequence, OtherOperations };
            switch (eshkol::routeAstOperation(op->op,
                eshkol::AstRouteGroup<AstRoute::Call, ESHKOL_CALL_OP>{},
                eshkol::AstRouteGroup<AstRoute::If,
                    ESHKOL_IF_OP, ESHKOL_WHEN_OP, ESHKOL_UNLESS_OP
                >{},
                eshkol::AstRouteGroup<AstRoute::Sequence,
                    ESHKOL_SEQUENCE_OP, ESHKOL_AND_OP, ESHKOL_OR_OP
                >{},
                eshkol::AstRouteGroup<AstRoute::OtherOperations,
                    ESHKOL_INVALID_OP, ESHKOL_COMPOSE_OP, ESHKOL_ADD_OP, ESHKOL_SUB_OP,
                    ESHKOL_MUL_OP, ESHKOL_DIV_OP, ESHKOL_DEFINE_OP, ESHKOL_EXTERN_OP,
                    ESHKOL_EXTERN_VAR_OP, ESHKOL_LAMBDA_OP, ESHKOL_LET_OP, ESHKOL_LET_STAR_OP,
                    ESHKOL_LETREC_OP, ESHKOL_LETREC_STAR_OP, ESHKOL_COND_OP, ESHKOL_CASE_OP,
                    ESHKOL_MATCH_OP, ESHKOL_DO_OP, ESHKOL_QUOTE_OP, ESHKOL_QUASIQUOTE_OP,
                    ESHKOL_UNQUOTE_OP, ESHKOL_UNQUOTE_SPLICING_OP, ESHKOL_SET_OP, ESHKOL_DEFINE_TYPE_OP, ESHKOL_HOTT_OP,
                    ESHKOL_IMPORT_OP, ESHKOL_REQUIRE_OP, ESHKOL_PROVIDE_OP, ESHKOL_WITH_REGION_OP,
                    ESHKOL_OWNED_OP, ESHKOL_MOVE_OP, ESHKOL_BORROW_OP, ESHKOL_SHARED_OP,
                    ESHKOL_WEAK_REF_OP, ESHKOL_TENSOR_OP, ESHKOL_DIFF_OP, ESHKOL_DERIVATIVE_OP,
                    ESHKOL_GRADIENT_OP, ESHKOL_JACOBIAN_OP, ESHKOL_HESSIAN_OP, ESHKOL_DIVERGENCE_OP,
                    ESHKOL_CURL_OP, ESHKOL_LAPLACIAN_OP, ESHKOL_DIRECTIONAL_DERIV_OP, ESHKOL_TAYLOR_OP,
                    ESHKOL_DERIVATIVE_N_OP, ESHKOL_TYPE_ANNOTATION_OP, ESHKOL_FORALL_OP, ESHKOL_GUARD_OP,
                    ESHKOL_RAISE_OP, ESHKOL_LET_VALUES_OP, ESHKOL_LET_STAR_VALUES_OP, ESHKOL_VALUES_OP,
                    ESHKOL_CALL_WITH_VALUES_OP, ESHKOL_DEFINE_SYNTAX_OP, ESHKOL_LET_SYNTAX_OP, ESHKOL_LETREC_SYNTAX_OP,
                    ESHKOL_CALL_CC_OP, ESHKOL_DYNAMIC_WIND_OP, ESHKOL_LOGIC_VAR_OP, ESHKOL_UNIFY_OP,
                    ESHKOL_MAKE_SUBST_OP, ESHKOL_WALK_OP, ESHKOL_MAKE_FACT_OP, ESHKOL_MAKE_KB_OP,
                    ESHKOL_KB_ASSERT_OP, ESHKOL_KB_QUERY_OP, ESHKOL_MAKE_FACTOR_GRAPH_OP, ESHKOL_FG_ADD_FACTOR_OP,
                    ESHKOL_FG_INFER_OP, ESHKOL_FREE_ENERGY_OP, ESHKOL_EXPECTED_FREE_ENERGY_OP, ESHKOL_MAKE_WORKSPACE_OP,
                    ESHKOL_WS_REGISTER_OP, ESHKOL_WS_STEP_OP, ESHKOL_FG_UPDATE_CPT_OP, ESHKOL_FG_OBSERVE_OP,
                    ESHKOL_LOGIC_VAR_PRED_OP, ESHKOL_SUBSTITUTION_PRED_OP, ESHKOL_KB_PRED_OP, ESHKOL_FACT_PRED_OP,
                    ESHKOL_FACTOR_GRAPH_PRED_OP, ESHKOL_WORKSPACE_PRED_OP, ESHKOL_CASE_LAMBDA_OP, ESHKOL_DEFINE_RECORD_TYPE_OP,
                    ESHKOL_PARAMETERIZE_OP, ESHKOL_MAKE_PARAMETER_OP, ESHKOL_COND_EXPAND_OP, ESHKOL_INCLUDE_OP,
                    ESHKOL_SYNTAX_ERROR_OP, ESHKOL_KB_QUERY_PREFIX_OP, ESHKOL_DNC_MAKE_OP, ESHKOL_DNC_CONTENT_ADDR_OP,
                    ESHKOL_DNC_LOC_ADDR_OP, ESHKOL_DNC_READ_OP, ESHKOL_DNC_WRITE_OP, ESHKOL_DNC_ALLOC_WEIGHTS_OP,
                    ESHKOL_DNC_READ_GRAD_OP, ESHKOL_DNC_PRED_OP, ESHKOL_SDNC_PROGRAM_OP, ESHKOL_SDNC_RUN_OP,
                    ESHKOL_SDNC_WEIGHT_GRAD_OP, ESHKOL_SDNC_PARAMS_OP, ESHKOL_SDNC_SET_PARAMS_OP, ESHKOL_SDNC_IMPROVE_OP,
                    ESHKOL_SDNC_PRED_OP, ESHKOL_THE_OP
                >{}
            )) {
            case AstRoute::Call: {
                const eshkol_ast_t* f = op->call_op.func;
                std::string name = (f && f->type == ESHKOL_VAR && f->variable.id)
                                       ? f->variable.id : std::string();
                if (name.empty()) return false;
                const bool ok = (name == "if") ||
                                (guardNonRaisingOperators().count(name) > 0 &&
                                 !hasUserShadow(name));
                if (!ok) return false;
                for (uint64_t i = 0; i < op->call_op.num_vars; i++) {
                    if (!guardClauseExprCannotRaise(&op->call_op.variables[i], loop_name)) {
                        return false;
                    }
                }
                return true;
            }
            case AstRoute::If:
                for (uint64_t i = 0; i < op->call_op.num_vars; i++) {
                    if (!guardClauseExprCannotRaise(&op->call_op.variables[i], loop_name)) {
                        return false;
                    }
                }
                return true;
            case AstRoute::Sequence:
                for (uint64_t i = 0; i < op->sequence_op.num_expressions; i++) {
                    if (!guardClauseExprCannotRaise(&op->sequence_op.expressions[i], loop_name)) {
                        return false;
                    }
                }
                return true;
            case AstRoute::OtherOperations:
                return false;
        }
        }
    }

bool EshkolLLVMCodeGen::guardHasCatchAllClause(const eshkol_operations_t* g) {
        for (uint64_t i = 0; i < g->guard_op.num_clauses; i++) {
            const eshkol_ast_t* clause = &g->guard_op.clauses[i];
            if (clause->type != ESHKOL_OP ||
                clause->operation.op != ESHKOL_CALL_OP) {
                continue;
            }
            const eshkol_ast_t* test = clause->operation.call_op.func;
            if (!test) continue;
            if (test->type == ESHKOL_VAR && test->variable.id &&
                strcmp(test->variable.id, "else") == 0) {
                return true;
            }
            if (test->type == ESHKOL_BOOL && test->int64_val) {
                return true;
            }
        }
        return false;
    }

void EshkolLLVMCodeGen::collectLoopBoundNames(const eshkol_ast_t* ast, std::set<std::string>& out) {
        if (!ast) return;
        if (ast->type == ESHKOL_CONS) {
            collectLoopBoundNames(ast->cons_cell.car, out);
            collectLoopBoundNames(ast->cons_cell.cdr, out);
            return;
        }
        if (ast->type != ESHKOL_OP) return;
        const eshkol_operations_t* op = &ast->operation;

        // The operation payload is a tagged union. Every access below must
        // match the active member selected by op->op: treating an unhandled
        // operation as call_op reads unrelated pointer/count fields from the
        // union. That was undefined behaviour for layouts such as
        // with_region_op and the AD operators, and was observed as an invalid
        // eshkol_type_t load while compiling ordinary memory fixtures.
        auto collectCallOperands = [&](const eshkol_operations_t* call) {
            collectLoopBoundNames(call->call_op.func, out);
            for (uint64_t i = 0; i < call->call_op.num_vars; i++) {
                collectLoopBoundNames(&call->call_op.variables[i], out);
            }
        };

        {
            enum class AstRoute {
                If, Compose, Let, Lambda, Sequence, Guard,
                Define, Extern, ExternVar, Set, The, Tensor,
                Diff, Derivative, Taylor, Gradient, Jacobian, Hessian,
                Divergence, Curl, Laplacian, DirectionalDeriv, Raise, Values,
                CallWithValues, LetValues, Match, CallCc, DynamicWind, WithRegion,
                Owned, Move, Borrow, Shared, WeakRef, CaseLambda,
                LetSyntax, Parameterize, OtherOperations
            };
            switch (eshkol::routeAstOperation(op->op,
                eshkol::AstRouteGroup<AstRoute::If,
                    ESHKOL_IF_OP, ESHKOL_CALL_OP, ESHKOL_COND_OP, ESHKOL_DO_OP,
                    ESHKOL_WHEN_OP, ESHKOL_UNLESS_OP, ESHKOL_QUOTE_OP, ESHKOL_QUASIQUOTE_OP,
                    ESHKOL_UNQUOTE_OP, ESHKOL_UNQUOTE_SPLICING_OP, ESHKOL_UNIFY_OP, ESHKOL_MAKE_SUBST_OP,
                    ESHKOL_WALK_OP, ESHKOL_MAKE_FACT_OP, ESHKOL_MAKE_KB_OP, ESHKOL_KB_ASSERT_OP,
                    ESHKOL_KB_QUERY_OP, ESHKOL_KB_QUERY_PREFIX_OP, ESHKOL_LOGIC_VAR_PRED_OP, ESHKOL_SUBSTITUTION_PRED_OP,
                    ESHKOL_KB_PRED_OP, ESHKOL_FACT_PRED_OP, ESHKOL_FACTOR_GRAPH_PRED_OP, ESHKOL_WORKSPACE_PRED_OP,
                    ESHKOL_MAKE_FACTOR_GRAPH_OP, ESHKOL_FG_ADD_FACTOR_OP, ESHKOL_FG_INFER_OP, ESHKOL_FG_UPDATE_CPT_OP,
                    ESHKOL_FG_OBSERVE_OP, ESHKOL_FREE_ENERGY_OP, ESHKOL_EXPECTED_FREE_ENERGY_OP, ESHKOL_MAKE_WORKSPACE_OP,
                    ESHKOL_WS_REGISTER_OP, ESHKOL_WS_STEP_OP, ESHKOL_DNC_MAKE_OP, ESHKOL_DNC_CONTENT_ADDR_OP,
                    ESHKOL_DNC_LOC_ADDR_OP, ESHKOL_DNC_READ_OP, ESHKOL_DNC_WRITE_OP, ESHKOL_DNC_ALLOC_WEIGHTS_OP,
                    ESHKOL_DNC_READ_GRAD_OP, ESHKOL_DNC_PRED_OP, ESHKOL_SDNC_PROGRAM_OP, ESHKOL_SDNC_RUN_OP,
                    ESHKOL_SDNC_WEIGHT_GRAD_OP, ESHKOL_SDNC_PARAMS_OP, ESHKOL_SDNC_SET_PARAMS_OP, ESHKOL_SDNC_IMPROVE_OP,
                    ESHKOL_SDNC_PRED_OP, ESHKOL_MAKE_PARAMETER_OP
                >{},
                eshkol::AstRouteGroup<AstRoute::Compose, ESHKOL_COMPOSE_OP>{},
                eshkol::AstRouteGroup<AstRoute::Let,
                    ESHKOL_LET_OP, ESHKOL_LET_STAR_OP, ESHKOL_LETREC_OP, ESHKOL_LETREC_STAR_OP
                >{},
                eshkol::AstRouteGroup<AstRoute::Lambda, ESHKOL_LAMBDA_OP>{},
                eshkol::AstRouteGroup<AstRoute::Sequence,
                    ESHKOL_SEQUENCE_OP, ESHKOL_AND_OP, ESHKOL_OR_OP
                >{},
                eshkol::AstRouteGroup<AstRoute::Guard, ESHKOL_GUARD_OP>{},
                eshkol::AstRouteGroup<AstRoute::Define, ESHKOL_DEFINE_OP>{},
                eshkol::AstRouteGroup<AstRoute::Extern, ESHKOL_EXTERN_OP>{},
                eshkol::AstRouteGroup<AstRoute::ExternVar,
                    ESHKOL_EXTERN_VAR_OP, ESHKOL_INVALID_OP, ESHKOL_ADD_OP, ESHKOL_SUB_OP,
                    ESHKOL_MUL_OP, ESHKOL_DIV_OP, ESHKOL_DEFINE_TYPE_OP, ESHKOL_HOTT_OP, ESHKOL_IMPORT_OP,
                    ESHKOL_REQUIRE_OP, ESHKOL_PROVIDE_OP, ESHKOL_TYPE_ANNOTATION_OP, ESHKOL_FORALL_OP,
                    ESHKOL_DEFINE_SYNTAX_OP, ESHKOL_COND_EXPAND_OP, ESHKOL_INCLUDE_OP, ESHKOL_SYNTAX_ERROR_OP,
                    ESHKOL_LOGIC_VAR_OP
                >{},
                eshkol::AstRouteGroup<AstRoute::Set, ESHKOL_SET_OP>{},
                eshkol::AstRouteGroup<AstRoute::The, ESHKOL_THE_OP>{},
                eshkol::AstRouteGroup<AstRoute::Tensor, ESHKOL_TENSOR_OP>{},
                eshkol::AstRouteGroup<AstRoute::Diff, ESHKOL_DIFF_OP>{},
                eshkol::AstRouteGroup<AstRoute::Derivative, ESHKOL_DERIVATIVE_OP>{},
                eshkol::AstRouteGroup<AstRoute::Taylor,
                    ESHKOL_TAYLOR_OP, ESHKOL_DERIVATIVE_N_OP
                >{},
                eshkol::AstRouteGroup<AstRoute::Gradient, ESHKOL_GRADIENT_OP>{},
                eshkol::AstRouteGroup<AstRoute::Jacobian, ESHKOL_JACOBIAN_OP>{},
                eshkol::AstRouteGroup<AstRoute::Hessian, ESHKOL_HESSIAN_OP>{},
                eshkol::AstRouteGroup<AstRoute::Divergence, ESHKOL_DIVERGENCE_OP>{},
                eshkol::AstRouteGroup<AstRoute::Curl, ESHKOL_CURL_OP>{},
                eshkol::AstRouteGroup<AstRoute::Laplacian, ESHKOL_LAPLACIAN_OP>{},
                eshkol::AstRouteGroup<AstRoute::DirectionalDeriv, ESHKOL_DIRECTIONAL_DERIV_OP>{},
                eshkol::AstRouteGroup<AstRoute::Raise, ESHKOL_RAISE_OP>{},
                eshkol::AstRouteGroup<AstRoute::Values, ESHKOL_VALUES_OP>{},
                eshkol::AstRouteGroup<AstRoute::CallWithValues, ESHKOL_CALL_WITH_VALUES_OP>{},
                eshkol::AstRouteGroup<AstRoute::LetValues,
                    ESHKOL_LET_VALUES_OP, ESHKOL_LET_STAR_VALUES_OP
                >{},
                eshkol::AstRouteGroup<AstRoute::Match, ESHKOL_MATCH_OP>{},
                eshkol::AstRouteGroup<AstRoute::CallCc, ESHKOL_CALL_CC_OP>{},
                eshkol::AstRouteGroup<AstRoute::DynamicWind, ESHKOL_DYNAMIC_WIND_OP>{},
                eshkol::AstRouteGroup<AstRoute::WithRegion, ESHKOL_WITH_REGION_OP>{},
                eshkol::AstRouteGroup<AstRoute::Owned, ESHKOL_OWNED_OP>{},
                eshkol::AstRouteGroup<AstRoute::Move, ESHKOL_MOVE_OP>{},
                eshkol::AstRouteGroup<AstRoute::Borrow, ESHKOL_BORROW_OP>{},
                eshkol::AstRouteGroup<AstRoute::Shared, ESHKOL_SHARED_OP>{},
                eshkol::AstRouteGroup<AstRoute::WeakRef, ESHKOL_WEAK_REF_OP>{},
                eshkol::AstRouteGroup<AstRoute::CaseLambda, ESHKOL_CASE_LAMBDA_OP>{},
                eshkol::AstRouteGroup<AstRoute::LetSyntax,
                    ESHKOL_LET_SYNTAX_OP, ESHKOL_LETREC_SYNTAX_OP
                >{},
                eshkol::AstRouteGroup<AstRoute::Parameterize, ESHKOL_PARAMETERIZE_OP>{},
                eshkol::AstRouteGroup<AstRoute::OtherOperations,
                    ESHKOL_CASE_OP, ESHKOL_DEFINE_RECORD_TYPE_OP
                >{}
            )) {
            // These forms use the func/variables[] layout, even though some
            // are special forms rather than ordinary calls.
            case AstRoute::If:
                collectCallOperands(op);
                return;
            case AstRoute::Compose:
                collectLoopBoundNames(op->compose_op.func_a, out);
                collectLoopBoundNames(op->compose_op.func_b, out);
                return;
            case AstRoute::Let: {
                if (op->let_op.name) out.insert(op->let_op.name);
                for (uint64_t i = 0; i < op->let_op.num_bindings; i++) {
                    const eshkol_ast_t* b = &op->let_op.bindings[i];
                    if (b->type == ESHKOL_CONS && b->cons_cell.car &&
                        b->cons_cell.car->type == ESHKOL_VAR &&
                        b->cons_cell.car->variable.id) {
                        out.insert(b->cons_cell.car->variable.id);
                    }
                    collectLoopBoundNames(b, out);
                }
                collectLoopBoundNames(op->let_op.body, out);
                return;
            }
            case AstRoute::Lambda: {
                for (uint64_t i = 0; i < op->lambda_op.num_params; i++) {
                    const eshkol_ast_t* prm = &op->lambda_op.parameters[i];
                    if (prm->type == ESHKOL_VAR && prm->variable.id) {
                        out.insert(prm->variable.id);
                    }
                }
                if (op->lambda_op.rest_param) out.insert(op->lambda_op.rest_param);
                collectLoopBoundNames(op->lambda_op.body, out);
                return;
            }
            case AstRoute::Sequence:
                for (uint64_t i = 0; i < op->sequence_op.num_expressions; i++) {
                    collectLoopBoundNames(&op->sequence_op.expressions[i], out);
                }
                return;
            case AstRoute::Guard:
                if (op->guard_op.var_name) out.insert(op->guard_op.var_name);
                for (uint64_t i = 0; i < op->guard_op.num_body_exprs; i++) {
                    collectLoopBoundNames(&op->guard_op.body[i], out);
                }
                for (uint64_t i = 0; i < op->guard_op.num_clauses; i++) {
                    collectLoopBoundNames(&op->guard_op.clauses[i], out);
                }
                return;
            case AstRoute::Define:
                if (op->define_op.name) out.insert(op->define_op.name);
                collectLoopBoundNames(op->define_op.value, out);
                return;
            case AstRoute::Extern:
                for (uint64_t i = 0; i < op->extern_op.num_params; i++) {
                    collectLoopBoundNames(&op->extern_op.parameters[i], out);
                }
                return;
            case AstRoute::ExternVar:
                return;
            case AstRoute::Set:
                collectLoopBoundNames(op->set_op.value, out);
                return;
            case AstRoute::The:
                collectLoopBoundNames(op->the_op.expr, out);
                return;
            case AstRoute::Tensor:
                for (uint64_t i = 0; i < op->tensor_op.total_elements; i++) {
                    collectLoopBoundNames(&op->tensor_op.elements[i], out);
                }
                return;
            case AstRoute::Diff:
                collectLoopBoundNames(op->diff_op.expression, out);
                return;
            case AstRoute::Derivative:
                collectLoopBoundNames(op->derivative_op.function, out);
                collectLoopBoundNames(op->derivative_op.point, out);
                return;
            case AstRoute::Taylor:
                collectLoopBoundNames(op->taylor_op.function, out);
                collectLoopBoundNames(op->taylor_op.point, out);
                collectLoopBoundNames(op->taylor_op.order, out);
                return;
            case AstRoute::Gradient:
                collectLoopBoundNames(op->gradient_op.function, out);
                collectLoopBoundNames(op->gradient_op.point, out);
                return;
            case AstRoute::Jacobian:
                collectLoopBoundNames(op->jacobian_op.function, out);
                collectLoopBoundNames(op->jacobian_op.point, out);
                return;
            case AstRoute::Hessian:
                collectLoopBoundNames(op->hessian_op.function, out);
                collectLoopBoundNames(op->hessian_op.point, out);
                return;
            case AstRoute::Divergence:
                collectLoopBoundNames(op->divergence_op.function, out);
                collectLoopBoundNames(op->divergence_op.point, out);
                return;
            case AstRoute::Curl:
                collectLoopBoundNames(op->curl_op.function, out);
                collectLoopBoundNames(op->curl_op.point, out);
                return;
            case AstRoute::Laplacian:
                collectLoopBoundNames(op->laplacian_op.function, out);
                collectLoopBoundNames(op->laplacian_op.point, out);
                return;
            case AstRoute::DirectionalDeriv:
                collectLoopBoundNames(op->directional_deriv_op.function, out);
                collectLoopBoundNames(op->directional_deriv_op.point, out);
                collectLoopBoundNames(op->directional_deriv_op.direction, out);
                return;
            case AstRoute::Raise:
                collectLoopBoundNames(op->raise_op.exception, out);
                return;
            case AstRoute::Values:
                for (uint64_t i = 0; i < op->values_op.num_values; i++) {
                    collectLoopBoundNames(&op->values_op.expressions[i], out);
                }
                return;
            case AstRoute::CallWithValues:
                collectLoopBoundNames(op->call_with_values_op.producer, out);
                collectLoopBoundNames(op->call_with_values_op.consumer, out);
                return;
            case AstRoute::LetValues:
                for (uint64_t i = 0; i < op->let_values_op.num_bindings; i++) {
                    for (uint64_t j = 0; j < op->let_values_op.binding_var_counts[i]; j++) {
                        if (op->let_values_op.binding_vars[i][j]) {
                            out.insert(op->let_values_op.binding_vars[i][j]);
                        }
                    }
                    collectLoopBoundNames(&op->let_values_op.producers[i], out);
                }
                collectLoopBoundNames(op->let_values_op.body, out);
                return;
            case AstRoute::Match:
                collectLoopBoundNames(op->match_op.expr, out);
                for (uint64_t i = 0; i < op->match_op.num_clauses; i++) {
                    collectLoopBoundNames(op->match_op.clauses[i].guard, out);
                    collectLoopBoundNames(op->match_op.clauses[i].body, out);
                }
                return;
            case AstRoute::CallCc:
                collectLoopBoundNames(op->call_cc_op.proc, out);
                return;
            case AstRoute::DynamicWind:
                collectLoopBoundNames(op->dynamic_wind_op.before, out);
                collectLoopBoundNames(op->dynamic_wind_op.thunk, out);
                collectLoopBoundNames(op->dynamic_wind_op.after, out);
                return;
            case AstRoute::WithRegion:
                for (uint64_t i = 0; i < op->with_region_op.num_body_exprs; i++) {
                    collectLoopBoundNames(&op->with_region_op.body[i], out);
                }
                return;
            case AstRoute::Owned:
                collectLoopBoundNames(op->owned_op.value, out);
                return;
            case AstRoute::Move:
                collectLoopBoundNames(op->move_op.value, out);
                return;
            case AstRoute::Borrow:
                collectLoopBoundNames(op->borrow_op.value, out);
                for (uint64_t i = 0; i < op->borrow_op.num_body_exprs; i++) {
                    collectLoopBoundNames(&op->borrow_op.body[i], out);
                }
                return;
            case AstRoute::Shared:
                collectLoopBoundNames(op->shared_op.value, out);
                return;
            case AstRoute::WeakRef:
                collectLoopBoundNames(op->weak_ref_op.value, out);
                return;
            case AstRoute::CaseLambda:
                for (uint64_t i = 0; i < op->case_lambda_op.num_clauses; i++) {
                    collectLoopBoundNames(&op->case_lambda_op.clauses[i], out);
                }
                return;
            case AstRoute::LetSyntax:
                collectLoopBoundNames(op->let_syntax_op.body, out);
                return;
            case AstRoute::Parameterize:
                for (uint64_t i = 0; i < op->parameterize_op.num_bindings; i++) {
                    collectLoopBoundNames(&op->parameterize_op.params[i], out);
                    collectLoopBoundNames(&op->parameterize_op.values[i], out);
                }
                collectLoopBoundNames(op->parameterize_op.body, out);
                return;
            case AstRoute::OtherOperations:
                // Unknown future tags are leaves until their union layout is
                // explicitly added here. A safe false negative is preferable
                // to interpreting a new payload through call_op and invoking
                // undefined behaviour during compilation.
                return;
        }
        }
    }


#endif // ESHKOL_LLVM_BACKEND_ENABLED
