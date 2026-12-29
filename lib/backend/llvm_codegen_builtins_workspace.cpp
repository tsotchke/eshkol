// Extracted modular LLVM codegen translation unit (zero behavior change).
#include "llvm_codegen_tu_prelude.h"

#ifdef ESHKOL_LLVM_BACKEND_ENABLED

Function* EshkolLLVMCodeGen::createBuiltinArithmeticFunction(const std::string& operation, size_t arity) {
        // FIX: For arity=0, just use arity=2 (fold will call with 2 args anyway)
        if (arity == 0) {
            eshkol_debug("Arity 0 requested for %s, using arity 2 instead", operation.c_str());
            arity = 2;
        }
        
        // Use deterministic names based on operation and arity only
        std::string func_name = "builtin_" + operation + "_" + std::to_string(arity) + "arg";
        
        // Check if function already exists
        auto existing_it = function_table.find(func_name);
        if (existing_it != function_table.end()) {
            return existing_it->second;
        }
        
        // Create polymorphic function type with tagged_value parameters
        std::vector<Type*> param_types(arity, tagged_value_type);
        FunctionType* func_type = FunctionType::get(
            tagged_value_type,  // Return tagged_value
            param_types,
            false // not varargs
        );

        Function* builtin_func = Function::Create(
            func_type,
#ifdef _WIN32
            Function::InternalLinkage,
#else
            Function::LinkOnceODRLinkage,  // Allow deduplication when linking with stdlib
#endif
            func_name,
            module.get()
        );

        // Save current insertion point
        IRBuilderBase::InsertPoint old_point = builder->saveIP();
        
        // Create function body
        BasicBlock* entry = BasicBlock::Create(*context, "entry", builtin_func);
        builder->SetInsertPoint(entry);
        
        // Apply polymorphic operation to all arguments (binary reduction)
        auto arg_it = builtin_func->arg_begin();
        Value* result = &*arg_it++;

        // Handle unary minus: (- x)
        if (arity == 1 && operation == "-") {
            result = polymorphicUnaryNeg(&*builtin_func->arg_begin());
        }
        // Handle unary plus: (+ x) => x (identity, result is already set)
        else if (arity == 1 && operation == "+") {
            // result is already the single argument, just return it
        }
        // Binary and n-ary operations
        else {
            for (size_t i = 1; i < arity && arg_it != builtin_func->arg_end(); ++i, ++arg_it) {
                Value* operand = &*arg_it;

                if (operation == "+") {
                    result = polymorphicAdd(result, operand);
                } else if (operation == "-") {
                    result = polymorphicSub(result, operand);
                } else if (operation == "*") {
                    result = polymorphicMul(result, operand);
                } else if (operation == "/") {
                    result = polymorphicDiv(result, operand);
                } else {
                    eshkol_error("Unknown arithmetic operation: %s", operation.c_str());
                    result = packInt64ToTaggedValue(ConstantInt::get(int64_type, 0), true);
                    break;
                }
            }
        }
        
        builder->CreateRet(result);
        
        // Restore IRBuilder state
        if (old_point.isSet()) {
            builder->restoreIP(old_point);
        }
        
        // Add to function table
        registerContextFunction(func_name, builtin_func);
        
        eshkol_debug("Created polymorphic builtin function: %s for operation '%s' with arity %zu",
                    func_name.c_str(), operation.c_str(), arity);

        return builtin_func;
    }

Function* EshkolLLVMCodeGen::createBuiltinComparisonFunction(const std::string& operation) {
        std::string func_name = "builtin_cmp_" + operation;

        // Sanitize special characters in function name for LLVM
        for (char& c : func_name) {
            if (c == '<') c = 'L';
            else if (c == '>') c = 'G';
            else if (c == '=') c = 'E';
        }

        // Check if function already exists
        auto existing_it = function_table.find(func_name);
        if (existing_it != function_table.end()) {
            return existing_it->second;
        }

        // Create function type: (tagged_value, tagged_value) -> tagged_value
        std::vector<Type*> param_types = {tagged_value_type, tagged_value_type};
        FunctionType* func_type = FunctionType::get(
            tagged_value_type,  // Return tagged boolean
            param_types,
            false
        );

        Function* builtin_func = Function::Create(
            func_type,
            Function::ExternalLinkage,
            func_name,
            module.get()
        );

        // Save current insertion point
        IRBuilderBase::InsertPoint old_point = builder->saveIP();

        // Create function body
        BasicBlock* entry = BasicBlock::Create(*context, "entry", builtin_func);
        builder->SetInsertPoint(entry);

        auto arg_it = builtin_func->arg_begin();
        Value* arg1 = &*arg_it++;
        Value* arg2 = &*arg_it;

        // Check if either operand is a bignum — if so, use bignum compare for precision
        Value* is_bn1 = isHeapSubtype(arg1, HEAP_SUBTYPE_BIGNUM);
        Value* is_bn2 = isHeapSubtype(arg2, HEAP_SUBTYPE_BIGNUM);
        Value* either_bignum = builder->CreateOr(is_bn1, is_bn2);

        BasicBlock* bignum_cmp = BasicBlock::Create(*context, "cmp_bignum", builtin_func);
        BasicBlock* double_cmp = BasicBlock::Create(*context, "cmp_double", builtin_func);
        BasicBlock* cmp_done = BasicBlock::Create(*context, "cmp_done", builtin_func);

        builder->CreateCondBr(either_bignum, bignum_cmp, double_cmp);

        // Bignum path: use runtime compare
        builder->SetInsertPoint(bignum_cmp);
        int bn_op = 0;
        if (operation == "<") bn_op = 0;
        else if (operation == ">") bn_op = 1;
        else if (operation == "=") bn_op = 2;
        else if (operation == "<=") bn_op = 3;
        else if (operation == ">=") bn_op = 4;
        Value* bn_result = arith_->emitBignumCompareCall(arg1, arg2, bn_op);
        builder->CreateBr(cmp_done);
        BasicBlock* bignum_exit = builder->GetInsertBlock();

        // Double path: existing float comparison
        builder->SetInsertPoint(double_cmp);
        Value* val1 = extractDoubleFromTagged(arg1);
        Value* val2 = extractDoubleFromTagged(arg2);
        Value* cmp_result;
        if (operation == "<") {
            cmp_result = builder->CreateFCmpOLT(val1, val2, "cmp_lt");
        } else if (operation == ">") {
            cmp_result = builder->CreateFCmpOGT(val1, val2, "cmp_gt");
        } else if (operation == "<=") {
            cmp_result = builder->CreateFCmpOLE(val1, val2, "cmp_le");
        } else if (operation == ">=") {
            cmp_result = builder->CreateFCmpOGE(val1, val2, "cmp_ge");
        } else if (operation == "=") {
            cmp_result = builder->CreateFCmpOEQ(val1, val2, "cmp_eq");
        } else {
            eshkol_error("Unknown comparison operation: %s", operation.c_str());
            cmp_result = ConstantInt::get(int1_type, 0);
        }
        // R7RS comparison predicates must yield a proper boolean (#t/#f), not
        // the raw int 0/1.  The bignum path above already returns ESHKOL_VALUE_BOOL
        // (eshkol_bignum_compare_tagged); pack the double path as a boolean too so
        // first-class / apply'd use of =, <, >, <=, >= returns #t/#f.  (Direct
        // call sites are unaffected — they go through ArithmeticCodegen::compare.)
        Value* dbl_tagged_result = packBoolToTaggedValue(cmp_result);
        builder->CreateBr(cmp_done);
        BasicBlock* dbl_exit = builder->GetInsertBlock();

        // Merge
        builder->SetInsertPoint(cmp_done);
        PHINode* result = builder->CreatePHI(tagged_value_type, 2);
        result->addIncoming(bn_result, bignum_exit);
        result->addIncoming(dbl_tagged_result, dbl_exit);

        builder->CreateRet(result);

        // Restore IRBuilder state
        if (old_point.isSet()) {
            builder->restoreIP(old_point);
        }

        // Add to function table
        registerContextFunction(func_name, builtin_func);

        eshkol_debug("Created builtin comparison function: %s for operation '%s'",
                    func_name.c_str(), operation.c_str());

        return builtin_func;
    }

Function* EshkolLLVMCodeGen::createBuiltinEqualityFunction(const std::string& pred_name) {
        std::string func_name = "builtin_eqpred_" + pred_name;
        for (char& c : func_name) {
            if (c == '?') c = 'Q';
            else if (c == '=') c = 'E';
        }

        auto existing_it = function_table.find(func_name);
        if (existing_it != function_table.end()) {
            return existing_it->second;
        }

        std::vector<Type*> param_types = {tagged_value_type, tagged_value_type};
        FunctionType* func_type = FunctionType::get(tagged_value_type, param_types, false);
        Function* builtin_func = Function::Create(
            func_type, Function::ExternalLinkage, func_name, module.get());

        IRBuilderBase::InsertPoint old_point = builder->saveIP();
        BasicBlock* entry = BasicBlock::Create(*context, "entry", builtin_func);
        builder->SetInsertPoint(entry);

        auto arg_it = builtin_func->arg_begin();
        Value* arg1 = &*arg_it++;
        Value* arg2 = &*arg_it;

        Value* result;
        if (pred_name == "eq?") {
            result = emitEqTagged(arg1, arg2);
        } else if (pred_name == "eqv?") {
            result = emitEqvTagged(arg1, arg2);
        } else {  // equal?
            result = emitEqualTagged(arg1, arg2);
        }
        builder->CreateRet(result);

        if (old_point.isSet()) {
            builder->restoreIP(old_point);
        }

        registerContextFunction(func_name, builtin_func);
        eshkol_debug("Created builtin equality function: %s for predicate '%s'",
                    func_name.c_str(), pred_name.c_str());
        return builtin_func;
    }

Function* EshkolLLVMCodeGen::createBuiltinPredicateFunction(const std::string& pred_name) {
        std::string func_name = "builtin_pred_" + pred_name;

        // Sanitize special characters in function name for LLVM
        for (char& c : func_name) {
            if (c == '?') c = 'Q';
        }

        // Check if function already exists
        auto existing_it = function_table.find(func_name);
        if (existing_it != function_table.end()) {
            return existing_it->second;
        }

        // Create function type: (tagged_value) -> tagged_value
        std::vector<Type*> param_types = {tagged_value_type};
        FunctionType* func_type = FunctionType::get(
            tagged_value_type,
            param_types,
            false
        );

        Function* builtin_func = Function::Create(
            func_type,
            Function::ExternalLinkage,
            func_name,
            module.get()
        );

        // Save current insertion point
        IRBuilderBase::InsertPoint old_point = builder->saveIP();

        // Create function body
        BasicBlock* entry = BasicBlock::Create(*context, "entry", builtin_func);
        builder->SetInsertPoint(entry);

        Value* arg = &*builtin_func->arg_begin();

        Value* result;
        if (pred_name == "even?") {
            Value* val = unpackInt64FromTaggedValue(arg);
            Value* remainder = builder->CreateSRem(val, ConstantInt::get(int64_type, 2));
            Value* is_even = builder->CreateICmpEQ(remainder, ConstantInt::get(int64_type, 0));
            result = packBoolToTaggedValue(is_even);
        } else if (pred_name == "odd?") {
            Value* val = unpackInt64FromTaggedValue(arg);
            Value* remainder = builder->CreateSRem(val, ConstantInt::get(int64_type, 2));
            Value* is_odd = builder->CreateICmpNE(remainder, ConstantInt::get(int64_type, 0));
            result = packBoolToTaggedValue(is_odd);
        } else if (pred_name == "zero?") {
            Value* val = unpackInt64FromTaggedValue(arg);
            Value* is_zero = builder->CreateICmpEQ(val, ConstantInt::get(int64_type, 0));
            result = packBoolToTaggedValue(is_zero);
        } else if (pred_name == "positive?") {
            Value* val = extractDoubleFromTagged(arg);
            Value* is_pos = builder->CreateFCmpOGT(val, ConstantFP::get(double_type, 0.0));
            result = packBoolToTaggedValue(is_pos);
        } else if (pred_name == "negative?") {
            Value* val = extractDoubleFromTagged(arg);
            Value* is_neg = builder->CreateFCmpOLT(val, ConstantFP::get(double_type, 0.0));
            result = packBoolToTaggedValue(is_neg);
        } else if (pred_name == "null?") {
            Value* type_tag = getTaggedValueType(arg);
            Value* base_type = getBaseType(type_tag);
            // Check for NULL type or CONS_PTR with null pointer
            Value* is_null_type = builder->CreateICmpEQ(base_type,
                ConstantInt::get(int8_type, ESHKOL_VALUE_NULL));
            Value* is_cons_type = builder->CreateICmpEQ(base_type,
                ConstantInt::get(int8_type, ESHKOL_VALUE_HEAP_PTR));
            Value* data_val = unpackInt64FromTaggedValue(arg);
            Value* is_null_ptr = builder->CreateICmpEQ(data_val,
                ConstantInt::get(int64_type, 0));
            Value* is_cons_null = builder->CreateAnd(is_cons_type, is_null_ptr);
            Value* is_null = builder->CreateOr(is_null_type, is_cons_null);
            result = packBoolToTaggedValue(is_null);
        } else if (pred_name == "pair?") {
            Value* type_tag = getTaggedValueType(arg);
            Value* base_type = getBaseType(type_tag);
            // Match CollectionCodegen::isPair for a first-class predicate.
            // A symbol/string/vector is also a non-null heap object. Only inspect
            // the subtype after validating both the tag and the pointer.
            Value* heap = builder->CreateICmpEQ(base_type,
                ConstantInt::get(int8_type, ESHKOL_VALUE_HEAP_PTR));
            Value* address = unpackInt64FromTaggedValue(arg);
            Value* present = builder->CreateICmpNE(address,
                ConstantInt::get(int64_type, 0));
            BasicBlock* from = builder->GetInsertBlock();
            BasicBlock* inspect = BasicBlock::Create(*context, "pair.inspect", builtin_func);
            BasicBlock* merge = BasicBlock::Create(*context, "pair.merge", builtin_func);
            builder->CreateCondBr(builder->CreateAnd(heap, present), inspect, merge);
            builder->SetInsertPoint(inspect);
            Value* cons = builder->CreateICmpEQ(getObjectSubtype(address),
                ConstantInt::get(int8_type, HEAP_SUBTYPE_CONS));
            builder->CreateBr(merge);
            BasicBlock* checked = builder->GetInsertBlock();
            builder->SetInsertPoint(merge);
            auto* is_pair = builder->CreatePHI(int1_type, 2, "is_pair");
            is_pair->addIncoming(ConstantInt::getFalse(*context), from);
            is_pair->addIncoming(cons, checked);
            result = packBoolToTaggedValue(is_pair);
        } else if (pred_name == "nan?") {
            // NaN check: x != x is true only for NaN (unordered comparison)
            Value* val = extractDoubleFromTagged(arg);
            Value* is_nan = builder->CreateFCmpUNO(val, val, "is_nan");
            result = packBoolToTaggedValue(is_nan);
        } else if (pred_name == "infinite?") {
            // Infinite check: |x| == infinity
            Value* val = extractDoubleFromTagged(arg);
            Function* fabs_fn = ESHKOL_GET_INTRINSIC(
                module.get(), Intrinsic::fabs, {double_type});
            Value* abs_val = builder->CreateCall(fabs_fn, {val}, "abs_val");
            Value* pos_inf = ConstantFP::getInfinity(double_type, false);
            Value* is_inf = builder->CreateFCmpOEQ(abs_val, pos_inf, "is_infinite");
            result = packBoolToTaggedValue(is_inf);
        } else if (pred_name == "finite?") {
            // Finite check: not NaN and not infinite
            Value* val = extractDoubleFromTagged(arg);
            Function* fabs_fn = ESHKOL_GET_INTRINSIC(
                module.get(), Intrinsic::fabs, {double_type});
            Value* abs_val = builder->CreateCall(fabs_fn, {val}, "abs_val");
            Value* pos_inf = ConstantFP::getInfinity(double_type, false);
            Value* not_inf = builder->CreateFCmpOLT(abs_val, pos_inf, "not_inf");
            Value* not_nan = builder->CreateFCmpORD(val, val, "not_nan");
            Value* is_finite = builder->CreateAnd(not_inf, not_nan, "is_finite");
            result = packBoolToTaggedValue(is_finite);
        } else {
            eshkol_error("Unknown predicate: %s", pred_name.c_str());
            result = packBoolToTaggedValue(ConstantInt::getFalse(*context));
        }

        builder->CreateRet(result);

        // Restore IRBuilder state
        if (old_point.isSet()) {
            builder->restoreIP(old_point);
        }

        // Add to function table
        registerContextFunction(func_name, builtin_func);

        eshkol_debug("Created builtin predicate function: %s for predicate '%s'",
                    func_name.c_str(), pred_name.c_str());

        return builtin_func;
    }

Function* EshkolLLVMCodeGen::createBuiltinCharFunction(const std::string& op_name) {
        std::string func_name = "builtin_char_" + op_name;
        for (char& c : func_name) { if (c == '-') c = '_'; }

        auto existing_it = function_table.find(func_name);
        if (existing_it != function_table.end()) {
            return existing_it->second;
        }

        FunctionType* func_type = FunctionType::get(
            tagged_value_type, {tagged_value_type}, false);
        Function* builtin_func = Function::Create(
            func_type, Function::ExternalLinkage, func_name, module.get());

        IRBuilderBase::InsertPoint old_point = builder->saveIP();
        BasicBlock* entry = BasicBlock::Create(*context, "entry", builtin_func);
        builder->SetInsertPoint(entry);

        Value* arg = &*builtin_func->arg_begin();
        Value* raw_cp = unpackInt64FromTaggedValue(arg);
        if (op_name == "char-foldcase") {
            Function* fold_fn = module->getFunction("eshkol_unicode_simple_foldcase");
            if (!fold_fn) {
                FunctionType* ft = FunctionType::get(int32_type, {int32_type}, false);
                fold_fn = Function::Create(ft, Function::ExternalLinkage,
                                           "eshkol_unicode_simple_foldcase", module.get());
            }
            Value* cp32 = builder->CreateTrunc(raw_cp, int32_type);
            Value* folded = builder->CreateCall(fold_fn, {cp32});
            builder->CreateRet(packCharToTaggedValue(builder->CreateZExt(folded, int64_type)));
        } else {
            Value* ch = builder->CreateTrunc(raw_cp, int8_type);
            Value* result;
            if (op_name == "char-upcase") {
                // 'a'..'z' -> subtract 32
                Value* ge = builder->CreateICmpUGE(ch, ConstantInt::get(int8_type, 'a'));
                Value* le = builder->CreateICmpULE(ch, ConstantInt::get(int8_type, 'z'));
                Value* in_range = builder->CreateAnd(ge, le);
                Value* conv = builder->CreateSub(ch, ConstantInt::get(int8_type, 32));
                result = builder->CreateSelect(in_range, conv, ch);
            } else {
                // char-downcase: 'A'..'Z' -> add 32
                Value* ge = builder->CreateICmpUGE(ch, ConstantInt::get(int8_type, 'A'));
                Value* le = builder->CreateICmpULE(ch, ConstantInt::get(int8_type, 'Z'));
                Value* in_range = builder->CreateAnd(ge, le);
                Value* conv = builder->CreateAdd(ch, ConstantInt::get(int8_type, 32));
                result = builder->CreateSelect(in_range, conv, ch);
            }
            builder->CreateRet(packCharToTaggedValue(builder->CreateZExt(result, int64_type)));
        }

        if (old_point.isSet()) {
            builder->restoreIP(old_point);
        }

        registerContextFunction(func_name, builtin_func);
        return builtin_func;
    }

Function* EshkolLLVMCodeGen::createBuiltinSretWrapper(const std::string& c_name,
                                       size_t arity) {
        std::string func_name = "builtin_sret_" + c_name;
        auto existing = function_table.find(func_name);
        if (existing != function_table.end()) {
            return existing->second;
        }

        // Closure-ABI wrapper: (tagged_value…) → tagged_value.
        std::vector<Type*> param_types(arity, tagged_value_type);
        FunctionType* wrap_ty =
            FunctionType::get(tagged_value_type, param_types, false);
        Function* wrap_fn = Function::Create(
            wrap_ty,
#ifdef _WIN32
            Function::InternalLinkage,
#else
            Function::LinkOnceODRLinkage,
#endif
            func_name, module.get());

        // Underlying sret signature: void(ptr_out, ptr_a1, ptr_a2, …).
        std::vector<Type*> sret_param_types(1 + arity,
                                            PointerType::getUnqual(*context));
        FunctionType* sret_ty =
            FunctionType::get(Type::getVoidTy(*context),
                              sret_param_types, false);
        FunctionCallee sret_fn =
            module->getOrInsertFunction(c_name, sret_ty);

        IRBuilderBase::InsertPoint old_point = builder->saveIP();
        BasicBlock* entry = BasicBlock::Create(*context, "entry", wrap_fn);
        builder->SetInsertPoint(entry);

        // Alloca slots for result + each argument.
        Value* out_slot = builder->CreateAlloca(tagged_value_type, nullptr, "out");
        std::vector<Value*> arg_slots;
        arg_slots.reserve(arity);
        auto it = wrap_fn->arg_begin();
        for (size_t i = 0; i < arity; ++i) {
            Value* slot = builder->CreateAlloca(tagged_value_type, nullptr,
                                                ("arg" + std::to_string(i)).c_str());
            builder->CreateStore(&*it, slot);
            arg_slots.push_back(slot);
            ++it;
        }

        std::vector<Value*> call_args;
        call_args.reserve(1 + arity);
        call_args.push_back(out_slot);
        for (Value* s : arg_slots) call_args.push_back(s);
        builder->CreateCall(sret_fn, call_args);

        Value* result = builder->CreateLoad(tagged_value_type, out_slot, "result");
        builder->CreateRet(result);

        if (old_point.isSet()) builder->restoreIP(old_point);

        function_table[func_name] = wrap_fn;
        return wrap_fn;
    }

const std::pair<std::string, size_t>*
    EshkolLLVMCodeGen::lookupSretBuiltin(const std::string& var_name) const {
        static const std::unordered_map<std::string,
                                        std::pair<std::string, size_t>> table = {
            // Reverse-mode AD tape ops
            {"ad-tape-new",   {"eshkol_ad_tape_new_sret",   0}},
            {"ad-tape-release", {"eshkol_ad_tape_release_sret", 1}},
            {"ad-tape-length", {"eshkol_ad_tape_length_sret", 1}},
            {"ad-const",      {"eshkol_ad_const_sret",      2}},
            {"ad-var",        {"eshkol_ad_var_sret",        2}},
            {"ad-add",        {"eshkol_ad_add_sret",        3}},
            {"ad-sub",        {"eshkol_ad_sub_sret",        3}},
            {"ad-mul",        {"eshkol_ad_mul_sret",        3}},
            {"ad-div",        {"eshkol_ad_div_sret",        3}},
            {"ad-pow",        {"eshkol_ad_pow_sret",        3}},
            {"ad-gradient-of", {"eshkol_ad_gradient_sret",  2}},
            {"ad-value-of",   {"eshkol_ad_node_value_sret", 2}},
            {"ad-sin",        {"eshkol_ad_sin_sret",        2}},
            {"ad-cos",        {"eshkol_ad_cos_sret",        2}},
            {"ad-exp",        {"eshkol_ad_exp_sret",        2}},
            {"ad-log",        {"eshkol_ad_log_sret",        2}},
            {"ad-sqrt",       {"eshkol_ad_sqrt_sret",       2}},
            {"ad-neg",        {"eshkol_ad_neg_sret",        2}},
            {"ad-abs",        {"eshkol_ad_abs_sret",        2}},
            {"ad-relu",       {"eshkol_ad_relu_sret",       2}},
            {"ad-sigmoid",    {"eshkol_ad_sigmoid_sret",    2}},
            {"ad-tanh",       {"eshkol_ad_tanh_sret",       2}},
        };
        auto it = table.find(var_name);
        if (it == table.end()) return nullptr;
        return &it->second;
    }

const EshkolLLVMCodeGen::InlineBuiltinSpec* EshkolLLVMCodeGen::lookupInlineBuiltin(const std::string& name) const {
        static const std::unordered_map<std::string, InlineBuiltinSpec> table = {
            // Output — R7RS 6.13.3: an optional trailing port.
            {"display", {1, true, VariadicRest::ByCount, nullptr, 2}},
            {"write",   {1, true, VariadicRest::ByCount, nullptr, 2}},
            {"newline", {0, true, VariadicRest::ByCount, nullptr, 1}},
            {"hash-ref", {2, true, VariadicRest::ByCount, nullptr, 3}},
            // Strings — comparisons
            // R7RS comparison CHAINS: (string<? a b c) is legal, so these are
            // variadic rows. Marked so a use site that knows its arity gets a
            // wrapper at that arity instead of the 2-argument default; at the
            // overwhelmingly common arity 2 the generated body is identical.
            {"string=?",  {2, true, VariadicRest::Chain}}, {"string<?",  {2, true, VariadicRest::Chain}}, {"string>?",  {2, true, VariadicRest::Chain}},
            {"string<=?", {2, true, VariadicRest::Chain}}, {"string>=?", {2, true, VariadicRest::Chain}},
            {"string-ci=?",  {2, true, VariadicRest::Chain}}, {"string-ci<?",  {2, true, VariadicRest::Chain}}, {"string-ci>?",  {2, true, VariadicRest::Chain}},
            {"string-ci<=?", {2, true, VariadicRest::Chain}}, {"string-ci>=?", {2, true, VariadicRest::Chain}},
            // Strings — accessors and constructors
            {"string-append", {2, true, VariadicRest::LeftFold}},
            {"string-length", {1}}, {"string-ref", {2}},
            {"substring", {3}},
            {"string->list", {1}}, {"list->string", {1}},
            {"string->number", {1}}, {"number->string", {1}},
            {"string->symbol", {1}}, {"symbol->string", {1}},
            {"string-upcase", {1}}, {"string-downcase", {1}},
            {"string-set!", {3}}, {"string-fill!", {2}},
            // ARITY MUST MATCH THE FORM BEING WRAPPED. `make-string` was
            // listed here at arity 1 when LE-01 first populated this table,
            // which made `(h make-string 3 #\x)` return "   " — the fill
            // character silently dropped, because a fixed-arity closure passes
            // exactly `arity` arguments and the second never reached the
            // lowering. Found by the value-position sweep, which is the point
            // of the sweep: a table of arities maintained by hand needs a
            // mechanical check that each row matches what the builtin does.
            // R7RS `(make-string k [char])` is optional-argument and the
            // closure ABI carries ONE arity, so the row has to pick a form.
            // It wraps the FULL one, and that choice is not arbitrary: R7RS
            // 6.7 says that when `char` is omitted "the contents are
            // unspecified", so the 1-argument value reference producing
            // different filler than the 1-argument call does is CONFORMING,
            // while dropping a fill character the caller actually supplied is
            // a wrong answer. Wrap the form whose result is specified. The
            // 1-argument difference is recorded, with that reasoning, in
            // tests/value_position/BASELINE.json rather than left to be
            // rediscovered.
            {"make-string", {2}},
            // Characters
            {"char=?",  {2, true, VariadicRest::Chain}}, {"char<?",  {2, true, VariadicRest::Chain}}, {"char>?",  {2, true, VariadicRest::Chain}},
            {"char<=?", {2, true, VariadicRest::Chain}}, {"char>=?", {2, true, VariadicRest::Chain}},
            {"char-ci=?",  {2, true, VariadicRest::Chain}}, {"char-ci<?",  {2, true, VariadicRest::Chain}}, {"char-ci>?",  {2, true, VariadicRest::Chain}},
            {"char-ci<=?", {2, true, VariadicRest::Chain}}, {"char-ci>=?", {2, true, VariadicRest::Chain}},
            {"char->integer", {1}}, {"integer->char", {1}},
            {"char-alphabetic?", {1}}, {"char-numeric?", {1}},
            {"char-whitespace?", {1}}, {"char-upper-case?", {1}},
            {"char-lower-case?", {1}}, {"digit-value", {1}},
            // Vectors
            {"vector-ref", {2}}, {"vector-set!", {3}}, {"vector-length", {1}},
            {"vector-fill!", {2}}, {"make-vector", {2}},  // as make-string: the value form takes the fill (SW-216)
            {"vector->list", {1}}, {"list->vector", {1}},
            // Numerics
            {"expt", {2}}, {"pow", {2}},
            // SW-230: the math builtins, first-class through the generic
            // wrapper (see isFirstClassMathBuiltin). `atan` and `round` take 1
            // or 2 arguments; a value reference dispatches on the count.
            {"atan2", {2}},
            {"exp", {1}}, {"exp2", {1}}, {"log", {1}}, {"log2", {1}}, {"log10", {1}},
            {"sin", {1}}, {"cos", {1}}, {"tan", {1}}, {"asin", {1}}, {"acos", {1}},
            {"atan", {1, true, VariadicRest::ByCount, nullptr, 2}},
            {"sinh", {1}}, {"cosh", {1}}, {"tanh", {1}},
            {"asinh", {1}}, {"acosh", {1}}, {"atanh", {1}},
            {"sqrt", {1}}, {"cbrt", {1}}, {"abs", {1}}, {"fabs", {1}},
            {"min", {2, true, VariadicRest::LeftFold}},
            {"max", {2, true, VariadicRest::LeftFold}},
            {"modulo", {2}}, {"quotient", {2}}, {"remainder", {2}},
            {"gcd", {2, true, VariadicRest::LeftFold}},
            {"lcm", {2, true, VariadicRest::LeftFold}},
            {"exact->inexact", {1}}, {"inexact->exact", {1}},
            {"exact", {1}}, {"inexact", {1}},
            {"numerator", {1}}, {"denominator", {1}},
            {"square", {1}},
            // Rounding (SW-35). These are routed here instead of to
            // createBuiltinUnaryMathFunction because their call-position
            // lowering is EXACTNESS-AWARE — exact integers and bignums are the
            // identity, rationals go through eshkol_rational_<op>_tagged — and
            // the hand-written wrapper read a rational's heap pointer as a
            // double instead. Generating the body from codegenCall is what
            // makes the value route inherit that lowering rather than
            // re-implement a subset of it.
            {"floor", {1}}, {"ceiling", {1}}, {"ceil", {1}},
            {"truncate", {1}}, {"trunc", {1}},
            {"round", {1, true, VariadicRest::ByCount, nullptr, 2}},
            // Booleans / symbols / general predicates
            {"not", {1}}, {"boolean=?", {2, true}}, {"symbol=?", {2, true}},
            // The R7RS numeric-tower predicate family, complete (SW-34).
            // `complex?` was the one missing row, and its absence was a LOUD
            // compile-time "Undefined variable: complex?" the moment the name
            // was read as a value, while the same name in call position
            // worked — which is why the predicate matrix carried a documented
            // exclusion for it. The family is listed as a family, not
            // name-by-name as need arises, because that is how the gap
            // appeared in the first place.
            {"number?", {1}}, {"complex?", {1}}, {"real?", {1}},
            {"rational?", {1}}, {"integer?", {1}},
            {"exact?", {1}}, {"inexact?", {1}}, {"exact-integer?", {1}},
            {"nan?", {1}}, {"infinite?", {1}}, {"finite?", {1}},
            // Type predicates
            {"string?", {1}}, {"symbol?", {1}},
            {"vector?", {1}}, {"boolean?", {1}}, {"char?", {1}},
            {"procedure?", {1}}, {"list?", {1}}, {"null?", {1}},
            {"pair?", {1}},
            // Lists
            // NOTE: `append` and `string-copy` are deliberately absent. Neither
            // is lowered inline: both are REST-ARG stdlib procedures —
            // `(define (append . lists) …)` in lib/core/list/transform.esk and
            // `(define (string-copy str . bounds) …)` in lib/core/strings.esk —
            // so a reference to either resolves to the stdlib function long
            // before this table is consulted. Both are still broken as values:
            // `(h append '(1) '(2))` answers `1`, and `(h string-copy "abc")`
            // SIGSEGVs under AOT. A rest-arg procedure referenced as a value
            // loses its variadic flag; that is a separate defect in the
            // stdlib-procedure-as-value path, reported rather than papered
            // over by a table row that would never be reached anyway.
            {"list-tail", {2}}, {"set-car!", {2}}, {"set-cdr!", {2}},
            // ---- LE-16: mechanical value-position audit -------------------------
            // Every row below was discovered and arity-verified by
            // scripts/gen_builtins_first_class_test.py (compile-only probing against
            // the language-surface manifest, tests/coverage/language_surface.json),
            // not hand-guessed: for a builtin with a known arity (VM BUILTINS[] table)
            // that arity was verified to compile; for one without, arities were tried
            // in order and the first that produced neither an error NOR a soft
            // eshkol_warn ("requires N arguments", a wrong-arity call that still
            // returns rc=0) was kept. See LE-16 in .icc/ledger/entries/LE-16.yaml.
            // Consciousness faculty (LE-16)
            {"fg-entropy", {2}}, {"fg-marginal", {2}}, {"free-energy-bethe", {2}}, {"kb-count", {1}},
            {"kb-load", {1}}, {"kb-retract!", {2}}, {"kb-save", {2}},
            // Control flow (LE-16)
            {"%make-lazy-promise", {2}}, {"%make-lazy-promise-force", {2}}, {"with-exception-handler", {2}},
            // Agent FFI / system (LE-16)
            {"allow-sleep", {1}}, {"ansi-strip", {1}}, {"append-file", {2}},
            {"command-line", {0}}, {"compression-available", {0}}, {"constant-time-equal?", {2}},
            {"cpu-count", {0}}, {"current-directory", {0}}, {"current-jiffy", {0}},
            {"current-second", {0}}, {"current-seconds", {0}}, {"current-time", {0}},
            {"current-time-ms", {0}}, {"current-time-ns", {0}}, {"current-timestamp", {0}},
            {"deflate", {1}}, {"delete-directory", {1}}, {"delete-file", {1}},
            {"diff-lines", {2}}, {"directory-delete-recursive", {1}}, {"directory-exists?", {1}},
            {"directory-list", {1}}, {"directory-walk", {1}}, {"emergency-exit", {0}},
            {"event-loop-add-fd!", {3}}, {"event-loop-backend", {0}}, {"event-loop-close", {1}},
            {"event-loop-poll", {2}}, {"event-loop-remove-fd!", {2}}, {"executable-path", {1}},
            // Stackful coroutines: the transferred value is optional on both ends.
            {"make-coroutine", {1}}, {"coroutine-resume", {1, true, VariadicRest::ByCount, nullptr, 2}},
            {"coroutine-raise", {2}}, {"coroutine-yield", {0, true, VariadicRest::ByCount, nullptr, 1}},
            {"coroutine-status", {1}}, {"coroutine-release!", {1}}, {"current-coroutine", {0}},
            {"coroutine?", {1}}, {"coroutine-stats", {0}},
            {"execv", {2}}, {"fd-close", {1}}, {"fd-write", {2}},
            {"file-atime", {1}}, {"file-chmod", {2}}, {"file-copy", {2}},
            {"file-delete", {1}}, {"file-lock", {1}}, {"file-mmap", {3}},
            {"file-mtime", {1}}, {"file-munmap", {1}}, {"file-readable?", {1}},
            {"file-rename", {2}}, {"file-size", {1}}, {"file-stat", {1}},
            {"file-unlock", {1}}, {"file-writable?", {1}}, {"fork", {0}},
            {"format-iso8601", {1}}, {"format-relative", {1}}, {"fs-unwatch", {1}},
            {"fs-watch-native", {2}}, {"fs-watch-poll", {1}}, {"fs-watch-recursive", {2}},
            {"future", {1}}, {"future-ready?", {1}}, {"fuzzy-match", {4}},
            {"get-environment-variable", {1}}, {"getpid", {0}}, {"glob-expand", {1}},
            {"glob-match", {2}}, {"gunzip", {1}}, {"gzip", {1}},
            {"home-directory", {0}}, {"hostname", {0}}, {"http-request", {5}},
            {"http-server-accept", {3}}, {"http-server-close", {1}}, {"http-server-create", {1}},
            {"http-server-port", {1}}, {"http-server-respond", {4}}, {"http-set-proxy", {1}},
            {"http-set-tls-client-cert", {3}}, {"image-read", {1}}, {"image-to-grayscale", {1}},
            {"image-write", {3}}, {"inflate", {1}}, {"jiffies-per-second", {0}},
            {"line-reader-close", {1}}, {"line-reader-poll", {1}}, {"local-timezone-offset", {0}},
            {"lru-clear!", {1}}, {"lru-delete!", {2}}, {"lru-get", {2}},
            {"lru-has?", {2}}, {"lru-set!", {3}}, {"lru-size", {1}},
            {"make-directory", {1}}, {"make-event-loop", {1}}, {"make-line-reader", {2}},
            {"make-lru-cache", {1}}, {"make-pipe", {0}}, {"make-prng", {1}},
            {"make-temp-dir", {2}}, {"make-temp-file", {3}}, {"mkdir-recursive", {1}},
            {"mkdtemp", {1}}, {"mkstemp", {1}}, {"monotonic-time-ms", {0}},
            {"null-ptr", {0}}, {"os-arch", {0}}, {"os-type", {0}},
            {"parse-iso8601", {1}}, {"path-basename", {1}}, {"path-dirname", {1}},
            {"path-extname", {1}}, {"path-is-absolute?", {1}}, {"path-join", {2}},
            {"path-normalize", {1}}, {"path-relative", {2}}, {"path-resolve", {2}},
            {"poll-fd", {0}}, {"prevent-sleep", {1}}, {"prng-random", {1}},
            {"prng-random-integer", {2}}, {"prng?", {1}}, {"process-kill", {2}},
            {"process-kill-tree", {2}}, {"process-pid", {0}}, {"process-read-nonblocking", {2}},
            {"process-setpgid", {2}}, {"process-spawn", {3}}, {"process-spawn-pty", {1}},
            {"process-wait", {1}}, {"ptr->string", {1}}, {"ptr->string-n", {2}},
            {"quantum-random", {0}}, {"quantum-random-int", {1}}, {"quantum-random-range", {2}},
            {"rand", {1}}, {"randint", {3}}, {"randn", {1}},
            {"random", {0}}, {"realpath", {1}}, {"regex-compile", {1}},
            {"regex-free", {1}}, {"regex-match", {2}}, {"regex-match-groups", {2}},
            {"regex-match?", {2}}, {"regex-split", {2}}, {"semver-compare", {2}},
            {"semver-parse", {1}}, {"semver-satisfies?", {2}}, {"set-current-directory!", {1}},
            {"set-random-seed!", {1}}, {"sha256-file", {1}}, {"shell-quote", {1}},
            {"sleep", {1}}, {"sleep-ms", {1}}, {"socket-close", {1}},
            {"socket-recv", {2}}, {"socket-send", {2}}, {"string-display-width", {1}},
            {"symlink-create", {2}}, {"symlink-read", {1}}, {"temp-directory", {0}},
            {"term-bell", {0}}, {"term-clipboard-read", {0}}, {"term-clipboard-write", {1}},
            {"term-detect-capabilities", {0}}, {"term-disable-alternate-screen", {0}}, {"term-disable-mouse", {0}},
            {"term-enable-alternate-screen", {0}}, {"term-enable-mouse", {0}}, {"term-hyperlink", {2}},
            {"term-read-mouse-event", {1}}, {"term-reset-scroll-region", {0}}, {"term-set-scroll-region", {2}},
            {"thread-pool-info", {0}}, {"thread-pool-size", {0}}, {"thread-pool-stats", {0}},
            {"trace", {1}}, {"ts-available", {0}}, {"ts-node-children", {1}},
            {"ts-node-text", {2}}, {"ts-node-type", {1}}, {"ts-parse", {2}},
            {"ts-parser-free", {1}}, {"ts-parser-new", {1}}, {"ts-query-free", {1}},
            {"ts-query-matches", {3}}, {"ts-query-new", {2}}, {"ts-tree-free", {1}},
            {"ts-tree-root", {1}}, {"unix-socket-connect", {1}}, {"url-parse", {1}},
            {"username", {0}}, {"usize->ptr", {1}}, {"utf8->string", {1}},
            {"uuid-v4", {0}}, {"websocket-close", {1}}, {"websocket-connect", {2}},
            {"websocket-receive", {2}}, {"websocket-send", {2}}, {"websocket-send-binary", {2}},
            {"yoga-node-add-child!", {2}}, {"yoga-node-calculate!", {3}}, {"yoga-node-create", {0}},
            {"yoga-node-free!", {1}}, {"yoga-node-get-computed", {2}}, {"yoga-node-set!", {3}},
            // Hash tables (LE-16)
            {"hash-clear!", {1}}, {"hash-count", {1}}, {"hash-delete!", {2}},
            {"hash-has-key?", {2}}, {"hash-keys", {1}},
            {"hash-remove!", {2}}, {"hash-set!", {3}}, {"hash-table-clear!", {1}},
            {"hash-table-contains?", {2}}, {"hash-table-delete!", {2}}, {"hash-table-exists?", {2}},
            {"hash-table-keys", {1}}, {"hash-table-ref", {2, true, VariadicRest::ByCount, nullptr, 3}}, {"hash-table-ref/default", {3}},
            {"hash-table-set!", {3}}, {"hash-table-size", {1}}, {"hash-table-values", {1}},
            {"hash-table/count", {1}}, {"hash-table?", {1}}, {"hash-values", {1}},
            {"make-hash-table", {0}},
            // Higher-order (LE-16)
            {"apply", {2}}, {"map", {2}}, {"parallel-execute", {2}},
            {"parallel-filter", {2}}, {"parallel-fold", {3}}, {"parallel-for-each", {2}},
            {"parallel-map", {2}}, {"reduce", {3}}, {"vector-for-each", {2}},
            {"vector-map", {2}},
            // Ports/IO (LE-16)
            {"call-with-input-file", {2}}, {"call-with-output-file", {2}}, {"call-with-port", {2}},
            {"close-input-port", {1}}, {"close-output-port", {1}}, {"close-port", {1}},
            {"current-error-port", {0}}, {"current-input-port", {1}}, {"current-output-port", {1}},
            {"display-error", {1}}, {"eof-object", {1}}, {"eof-object?", {1}},
            {"file-exists?", {1}}, {"flush-output-port", {1}},
            {"format", {1, true}},
            {"get-output-string", {1}}, {"input-port?", {1}}, {"open-binary-input-file", {1}},
            {"open-binary-output-file", {1}}, {"open-input-file", {1}}, {"open-input-string", {1}},
            {"open-output-file", {1}}, {"open-output-file-append", {1}}, {"open-output-string", {0}},
            {"output-port?", {1}}, {"peek-char", {1}}, {"peek-u8", {1}},
            {"port?", {1}}, {"read", {0}}, {"read-bytevector", {2}},
            {"read-char", {1}}, {"read-file", {1}}, {"read-line", {1}},
            {"read-string", {1}}, {"read-u8", {1}}, {"with-input-from-file", {2}},
            {"with-output-to-file", {2}}, {"write-bytevector", {2}}, {"write-char", {1}},
            {"write-file", {2}}, {"write-line", {1}}, {"write-shared", {1}},
            {"write-simple", {1}}, {"write-string", {2}}, {"write-u8", {2}},
            // Lists/pairs (LE-16)
            {"acons", {3}}, {"last", {1}}, {"last-pair", {1}},
            {"list*", {1, true}}, {"remq", {2}}, {"remv", {2}},
            {"split-at", {2}},
            // Memory/region (LE-16)
            {"region-close", {1}}, {"region-open", {1}}, {"region-open?", {1}},
            // Misc (LE-16)
            {"__eshkol_parameter_convert", {2}}, {"__eshkol_parameter_pop", {1}}, {"__eshkol_parameter_push", {2}},
            {"_format-list", {2}}, {"gensym", {0}}, {"i128", {1}},
            {"i128->int", {1}}, {"i128->string", {1}}, {"i128-add", {2}},
            {"i128-ashr", {2}}, {"i128-lshr", {2}}, {"i128-mul", {2}},
            {"i128-neg", {1}}, {"i128-quotient", {2}}, {"i128-remainder", {2}},
            {"i128-shl", {2}}, {"i128-sub", {2}}, {"int->i128", {1}},
            {"linear-solve", {2}}, {"vqe-energy-primitive", {2}},
            // Core/environment (LE-16)
            {"current-environment", {0}}, {"error", {1, true}},
            {"error-object-irritants", {1}},
            {"error-object-message", {1}}, {"inject-left", {1}}, {"inject-right", {1}},
            {"interaction-environment", {0}}, {"null-environment", {0}}, {"procedure-arity", {1}},
            {"scheme-report-environment", {0}}, {"type-of", {1}}, {"type-name", {1}}, {"void", {0}},
            // Numerics (LE-16)
            {"%", {2}}, {"/rational", {2}}, {"angle", {1}},
            {"arithmetic-shift", {2}}, {"bit-count", {1}}, {"bit-shift-left", {2}},
            {"bit-shift-right", {2}}, {"bitwise-and", {2}}, {"bitwise-not", {1}},
            {"bitwise-or", {2}}, {"bitwise-xor", {2}}, {"floor-quotient", {2}},
            {"floor-remainder", {2}}, {"floor/", {2}}, {"imag-part", {1}},
            {"magnitude", {1}}, {"make-polar", {2}}, {"make-rational", {2}},
            {"make-rectangular", {2}}, {"mod", {2}}, {"popcount", {1}},
            {"rationalize", {2}}, {"real-part", {1}}, {"truncate-quotient", {2}},
            {"truncate-remainder", {2}}, {"truncate/", {2}},
            // Predicates (LE-16)
            {"binary-port?", {1}}, {"bytevector?", {1}}, {"char-ready?", {1}},
            {"error-object?", {1}}, {"exact-rational?", {1}}, {"executable-exists?", {1}},
            {"i128<=?", {2}}, {"i128<?", {2}}, {"i128=?", {2}},
            {"i128>=?", {2}}, {"i128>?", {2}}, {"i128?", {1}},
            {"input-port-open?", {1}}, {"left?", {1}}, {"output-port-open?", {1}},
            {"make-promise", {1}}, {"force", {1}},
            {"parameter?", {1}}, {"promise?", {1}}, {"right?", {1}},
            {"string-port?", {1}}, {"textual-port?", {1}}, {"u8-ready?", {1}},
            // Strings/chars (LE-16)
            {"matrix-to-string", {1}}, {"split", {3}},
            {"string", {1, true, VariadicRest::RestUnary, "list->string"}},
            {"string->i128", {1}}, {"string->utf8", {1}}, {"string-byte-length", {1}},
            {"string-copy!", {3}}, {"string-foldcase", {1}}, {"string-for-each", {2}},
            {"string-index-of", {3}}, {"string-map", {2}}, {"string-pad-left", {3}},
            {"string-pad-right", {3}}, {"string-split", {2}}, {"string-truncate-display", {3}},
            // Tensor/AD (LE-16)
            {"ad-backward", {2}}, {"ad-counters", {0}}, {"ad-finite-difference-evals", {0}},
            {"ad-gradient", {2}}, {"ad-node-value", {2}}, {"ad-note-finite-difference!", {0}},
            {"ad-primal-calls", {0}}, {"ad-reset-counters!", {0}}, {"ad-reverse-passes", {0}},
            {"ad-tape-allocations", {0}}, {"ad-value", {2}}, {"adagrad-step", {4}},
            {"arange", {1}}, {"avg-pool2d", {3}}, {"batch-matmul", {2}},
            {"batch-norm", {4}}, {"bce-loss", {2}}, {"binary-cross-entropy-loss", {2}},
            {"causal-mask", {1}}, {"celu", {1}}, {"check-grad-health", {1}},
            {"clip-grad-norm!", {2}}, {"concatenate", {3}}, {"contrastive-loss", {3}},
            {"conv1d", {3}}, {"conv2d", {3}}, {"conv3d", {2}},
            {"cosine-annealing-lr", {4}}, {"cosine-embedding-loss", {3}}, {"cross-entropy-loss", {2}},
            {"dataloader-has-next?", {1}}, {"dataloader-length", {1}}, {"dataloader-next", {1}},
            {"dataloader-reset", {1}}, {"dataloader-reset!", {1}}, {"dequant-q4_0", {2}},
            {"dequant-q8_0", {2}}, {"dropout", {2}}, {"dual?", {1}},
            {"elu", {1}}, {"embedding", {2}}, {"exponential-decay-lr", {3}},
            {"eye", {1}}, {"feed-forward", {5}}, {"flatten", {1}},
            {"focal-loss", {2}}, {"gelu", {1}}, {"gpu-matmul", {2}},
            {"gpu-softmax", {1}}, {"gpu-transpose", {1}}, {"hard-sigmoid", {1}},
            {"hard-swish", {1}}, {"hinge-loss", {2}}, {"huber-loss", {2}},
            {"kaiming-normal!", {2}}, {"kaiming-uniform!", {2}}, {"kl-div-loss", {2}},
            {"label-smoothing-loss", {3}}, {"layer-norm", {4}}, {"leaky-relu", {1}},
            {"lecun-normal!", {2}}, {"linear-warmup-lr", {3}}, {"linspace", {3}},
            {"mae-loss", {2}}, {"make-dataloader", {2}}, {"make-tensor", {2}},
            {"matmul", {2}}, {"max-pool2d", {3}}, {"mish", {1}},
            {"model-load", {1}}, {"model-save", {2}}, {"mse-loss", {2}},
            {"norm", {1}}, {"ones", {1}}, {"onnx-export-tensor", {1}},
            {"outer", {2}}, {"pad", {2}}, {"padding-mask", {2}},
            {"positional-encoding", {2}}, {"relu", {1}}, {"reshape", {2}},
            {"rmsprop-step", {4}}, {"rotary-embedding", {3}}, {"scaled-dot-attention", {3}},
            {"selu", {1}}, {"sgd-step", {3}}, {"sigmoid", {1}},
            {"silu", {1}}, {"slice", {3}}, {"smooth-l1-loss", {2}},
            {"softmax", {1}}, {"softplus", {1}}, {"squeeze", {1}}, {"swish", {1}},
            {"stack", {3}}, {"step-decay-lr", {4}}, {"tensor->vector", {1}},
            {"tensor-abs", {1}}, {"tensor-add", {2}}, {"tensor-argmax", {1}},
            {"tensor-argmin", {1}}, {"tensor-cholesky", {1}}, {"tensor-corrcoef", {2}},
            {"tensor-cos", {1}}, {"tensor-cov", {2}}, {"tensor-data", {1}},
            {"tensor-det", {1}}, {"tensor-disk-fill!", {5}}, {"tensor-div", {2}},
            {"tensor-dtype", {1}}, {"tensor-exp", {1}}, {"tensor-get", {2}},
            {"tensor-inverse", {1}}, {"tensor-length", {1}}, {"tensor-load", {1}},
            {"tensor-log", {1}}, {"tensor-lu", {1}}, {"tensor-matmul", {2}},
            {"tensor-max", {1}}, {"tensor-maximum", {2}}, {"tensor-mean", {1}},
            {"tensor-min", {1}}, {"tensor-minimum", {2}}, {"tensor-mul", {2}},
            {"tensor-neg", {1}}, {"tensor-pow", {2}}, {"tensor-qr", {1}},
            {"tensor-ref", {2}}, {"tensor-reshape", {2}}, {"tensor-save", {2}},
            {"tensor-scale", {2}}, {"tensor-set", {3}}, {"tensor-set!", {3}},
            {"tensor-shape", {1}}, {"tensor-sin", {1}}, {"tensor-solve", {2}},
            {"tensor-sqrt", {1}}, {"tensor-std", {1}}, {"tensor-sub", {2}},
            {"tensor-sum", {1}}, {"tensor-svd", {1}}, {"tensor-token-estimate", {1}},
            {"tensor-transpose", {1}}, {"tensor-var", {1}}, {"tensor?", {1}},
            {"tile", {2}}, {"train-test-split", {2}}, {"transpose", {1}},
            {"triplet-loss", {3}}, {"unsqueeze", {2}}, {"xavier-normal!", {3}},
            {"xavier-uniform!", {3}}, {"zero-grad!", {1}}, {"zeros", {1}},
            // Vectors (LE-16)
            {"bytevector", {0, true, VariadicRest::Bytevector}},
            {"bytevector-append", {2, true, VariadicRest::LeftFold}},
            {"bytevector-copy", {1}},
            {"bytevector-copy!", {3}}, {"bytevector-length", {1}}, {"bytevector-u8-ref", {2}},
            {"bytevector-u8-set!", {3}}, {"make-bytevector", {2}},
            {"vector", {1, true, VariadicRest::RestUnary, "list->vector"}},
            // `list` and `values` are rows like any other. They used to be
            // a hard-coded pair in codegenVariable and a hand-written
            // per-arity factory in resolveLambdaFunction; both are now
            // table-driven, which is how SW-173 stops being possible.
            {"list", {1, true, VariadicRest::Identity}},
            {"values", {1, true, VariadicRest::Identity}},
            {"vector->tensor", {1}},
            {"vector-append", {2, true, VariadicRest::LeftFold}},
            {"vector-copy", {1}},
            {"vector-copy!", {3}}, {"vector-to-string", {1}}, {"vref", {2}},
        };
        auto it = table.find(name);
        if (it == table.end()) return nullptr;
        return &it->second;
    }

std::string EshkolLLVMCodeGen::inlineBuiltinSymbolSuffix(const std::string& name) {
        std::string out;
        for (char c : name) {
            if (std::isalnum(static_cast<unsigned char>(c))) out += c;
            else out += '_' + std::to_string(static_cast<int>(c));
        }
        return out;
    }

Function* EshkolLLVMCodeGen::createInlineBuiltinWrapper(const std::string& name, size_t arity) {
        /* The ARITY is part of the symbol. A variadic builtin is wrapped
         * at whatever arity each use site needs — `(map list xs)` wants a
         * 1-argument wrapper and `(map list xs ys)` a 2-argument one — and
         * a name-only cache key silently handed the second site the first
         * site's function, which LLVM's verifier rejects outright
         * ("Incorrect number of arguments passed to called function"). */
        std::string func_name = "builtin_fc_" + inlineBuiltinSymbolSuffix(name)
                              + "_a" + std::to_string(arity);

        if (Function* existing = module->getFunction(func_name)) {
            return existing;
        }
        if (inline_builtin_wrapper_in_progress_.count(name)) {
            return nullptr;
        }

        std::vector<Type*> param_types(arity, tagged_value_type);
        FunctionType* wrap_ty =
            FunctionType::get(tagged_value_type, param_types, false);
        Function* wrap_fn = Function::Create(
            wrap_ty,
#ifdef _WIN32
            Function::InternalLinkage,
#else
            Function::LinkOnceODRLinkage,
#endif
            func_name, module.get());

        IRBuilderBase::InsertPoint old_point = builder->saveIP();
        Function* old_current_function = current_function;
        BasicBlock* entry = BasicBlock::Create(*context, "entry", wrap_fn);
        builder->SetInsertPoint(entry);
        current_function = wrap_fn;

        // Bind the wrapper's parameters under synthetic identifiers and build
        // `(name p0 … pN-1)`. Any prior symbol_table entry for those names is
        // saved and restored so a nested wrapper cannot clobber an outer one.
        std::vector<eshkol_ast_t> arg_asts(arity);
        std::vector<std::pair<std::string, Value*>> saved_bindings;
        saved_bindings.reserve(arity);
        auto arg_it = wrap_fn->arg_begin();
        for (size_t i = 0; i < arity; ++i) {
            inline_builtin_synthetic_names_.push_back(
                "__fc_builtin_arg" + std::to_string(i));
            const std::string& arg_name = inline_builtin_synthetic_names_.back();
            Argument* param = &*arg_it++;
            param->setName(arg_name);

            auto prev = symbol_table.find(arg_name);
            saved_bindings.push_back(
                {arg_name, prev == symbol_table.end() ? nullptr : prev->second});
            symbol_table[arg_name] = param;

            arg_asts[i] = eshkol_ast_t{};
            arg_asts[i].type = ESHKOL_VAR;
            arg_asts[i].variable.id = const_cast<char*>(arg_name.c_str());
        }

        inline_builtin_synthetic_names_.push_back(name);
        eshkol_ast_t head_ast{};
        head_ast.type = ESHKOL_VAR;
        head_ast.variable.id =
            const_cast<char*>(inline_builtin_synthetic_names_.back().c_str());

        eshkol_operations_t call{};
        call.op = ESHKOL_CALL_OP;
        call.call_op.func = &head_ast;
        call.call_op.variables = arg_asts.empty() ? nullptr : arg_asts.data();
        call.call_op.num_vars = arity;

        inline_builtin_wrapper_in_progress_.insert(name);
        Value* result = codegenCall(&call);
        inline_builtin_wrapper_in_progress_.erase(name);

        for (const auto& [arg_name, prev] : saved_bindings) {
            if (prev) symbol_table[arg_name] = prev;
            else symbol_table.erase(arg_name);
        }

        bool ok = false;
        if (builder->GetInsertBlock() &&
            eshkol::llvm_compat::terminatorOrNull(builder->GetInsertBlock())) {
            // The lowering ended the block itself (e.g. a raise/exit path).
            ok = true;
        } else if (result) {
            Value* tagged = ensureTaggedValue(result);
            if (tagged && tagged->getType() == tagged_value_type) {
                builder->CreateRet(tagged);
                ok = true;
            }
        }

        current_function = old_current_function;
        if (old_point.isSet()) builder->restoreIP(old_point);

        if (!ok) {
            // Never leave a body-less definition in the module: it would
            // verify-fail the whole unit. Drop it and let the caller fall
            // back to its previous behaviour for this name.
            wrap_fn->eraseFromParent();
            return nullptr;
        }
        return wrap_fn;
    }

Value* EshkolLLVMCodeGen::codegenInlineBuiltinAsValue(const std::string& name) {
        const InlineBuiltinSpec* spec = lookupInlineBuiltin(name);
        if (!spec) return nullptr;
        if (name == "format") {
            // `format` is variadic: `(format fmt . args)` delegates to `(_format-list fmt args)`.
            Function* wrapper = createInlineBuiltinWrapper("_format-list", 2);
            if (!wrapper) return nullptr;
            return emitFunctionAsCallableValue(wrapper, 1, /*is_variadic=*/true, /*fixed_params=*/1);
        }
        Function* wrapper = createInlineBuiltinWrapper(name, spec->arity);
        if (!wrapper) return nullptr;
        return emitFunctionAsCallableValue(wrapper, spec->arity);
    }

bool EshkolLLVMCodeGen::isFirstClassMathBuiltin(const std::string& name) const {
        if (eshkol_taylor_unary_opcode(name.c_str()) < 0 &&
            eshkol_taylor_binary_opcode(name.c_str()) < 0) return false;
        if (findActivation(name)) return false;
        return lookupInlineBuiltin(name) != nullptr;
    }

Function* EshkolLLVMCodeGen::createBuiltinIOFunction(const std::string& io_name) {
        std::string wrapper_name = "builtin_io_" + io_name;
        auto existing_it = function_table.find(wrapper_name);
        if (existing_it != function_table.end()) {
            return existing_it->second;
        }

        // All three signatures take (tagged_value, ...) -> tagged_value so
        // the closure dispatcher can call them uniformly. `newline` ignores
        // its arg (present because the dispatcher always passes one).
        FunctionType* wrapper_type = FunctionType::get(
            tagged_value_type,
            {tagged_value_type},
            false
        );

        Function* wrapper_func = Function::Create(
            wrapper_type,
            Function::ExternalLinkage,
            wrapper_name,
            module.get()
        );

        IRBuilderBase::InsertPoint old_point = builder->saveIP();
        BasicBlock* entry = BasicBlock::Create(*context, "entry", wrapper_func);
        builder->SetInsertPoint(entry);

        Value* arg = &*wrapper_func->arg_begin();

        if (io_name == "display" || io_name == "write") {
            // Spill arg to stack so runtime can take a pointer.
            Value* arg_ptr = builder->CreateAlloca(tagged_value_type, nullptr, "io_arg");
            builder->CreateStore(arg, arg_ptr);

            const char* rt_name = (io_name == "display") ? "eshkol_display_value"
                                                         : "eshkol_write_value";
            FunctionType* rt_type = FunctionType::get(
                Type::getVoidTy(*context),
                {PointerType::getUnqual(*context)},
                false);
            Function* rt_func = cast<Function>(
                module->getOrInsertFunction(rt_name, rt_type).getCallee());
            builder->CreateCall(rt_func, {arg_ptr});
        } else {
            // newline: write '\n' to the current-output-port FILE* via fputc,
            // so `parameterize ((current-output-port p)) (newline)` lands in
            // p instead of stdout. Arg is ignored (closure dispatcher passes
            // one regardless).
            (void)arg;
            FunctionType* getfp_type = FunctionType::get(
                PointerType::getUnqual(*context), {}, false);
            Function* getfp_func = cast<Function>(
                module->getOrInsertFunction(
                    "eshkol_runtime_current_output_fp", getfp_type).getCallee());
            Value* fp = builder->CreateCall(getfp_func, {});

            FunctionType* fputc_type = FunctionType::get(
                int32_type, {int32_type, PointerType::getUnqual(*context)}, false);
            Function* fputc_func = cast<Function>(
                module->getOrInsertFunction("fputc", fputc_type).getCallee());
            builder->CreateCall(fputc_func, {ConstantInt::get(int32_type, '\n'), fp});
        }

        // Return () regardless — display/write/newline are side-effecting.
        builder->CreateRet(packNullToTaggedValue());
        builder->restoreIP(old_point);
        registerContextFunction(wrapper_name, wrapper_func);
        return wrapper_func;
    }

Function* EshkolLLVMCodeGen::getOrDeclareRuntimeFunc(const char* name, FunctionType* fn_type) {
        Function* func = module->getFunction(name);
        if (!func) {
            func = Function::Create(fn_type, Function::ExternalLinkage, name, module.get());
        }
        return func;
    }

Value* EshkolLLVMCodeGen::loadArenaPtr() {
        return getArenaPtr();
    }

Value* EshkolLLVMCodeGen::allocaAndStore(Value* tagged_val, const char* name) {
        Value* alloca_ptr = builder->CreateAlloca(tagged_value_type, nullptr, name);
        builder->CreateStore(tagged_val, alloca_ptr);
        return alloca_ptr;
    }

Value* EshkolLLVMCodeGen::allocaResult(const char* name) {
        return builder->CreateAlloca(tagged_value_type, nullptr, name);
    }

Value* EshkolLLVMCodeGen::allocaJmpBuf(const char* name) {
        FunctionType* size_type = FunctionType::get(int64_type, {}, false);
        Function* size_func = module->getFunction(eshkol::runtime::jmp_buf_size_symbol);
        if (!size_func) {
            size_func = Function::Create(
                size_type,
                Function::ExternalLinkage,
                eshkol::runtime::jmp_buf_size_symbol,
                module.get());
        }

        Value* size = builder->CreateCall(size_func, {}, std::string(name) + "_size");
        AllocaInst* jmp_buf = builder->CreateAlloca(builder->getInt8Ty(), size, name);
        jmp_buf->setAlignment(Align(16));
        return jmp_buf;
    }

Function* EshkolLLVMCodeGen::getOrDeclareSetjmpFunc() {
        const Triple& target_triple = module->getTargetTriple();
        const bool is_windows_target = target_triple.isOSWindows();
        const char* setjmp_symbol = is_windows_target ? "_setjmpex" : "setjmp";
        FunctionType* setjmp_type = is_windows_target
            ? FunctionType::get(builder->getInt32Ty(), {builder->getPtrTy(), builder->getPtrTy()}, false)
            : FunctionType::get(builder->getInt32Ty(), {builder->getPtrTy()}, false);
        Function* setjmp_func = module->getFunction(setjmp_symbol);
        if (!setjmp_func) {
            setjmp_func = Function::Create(
                setjmp_type,
                Function::ExternalLinkage,
                setjmp_symbol,
                module.get());
        }
        setjmp_func->addFnAttr(Attribute::ReturnsTwice);
        return setjmp_func;
    }

std::vector<Value*> EshkolLLVMCodeGen::makeSetjmpArgs(Value* jmp_buf_alloc) {
        std::vector<Value*> args = {jmp_buf_alloc};
        const Triple& target_triple = module->getTargetTriple();
        if (!target_triple.isOSWindows()) {
            return args;
        }

        Value* setjmp_context = nullptr;
        if (target_triple.getArch() == Triple::aarch64) {
            // Windows ARM64 uses the function-entry SP as the hidden _setjmpex
            // context argument. Match Clang's lowering here.
            Function* sponentry = ESHKOL_GET_INTRINSIC(module.get(), Intrinsic::sponentry, {builder->getPtrTy()});
            setjmp_context = builder->CreateCall(sponentry, {}, "setjmp_sponentry");
        } else {
            // Windows x64 lowers _setjmpex with the current frame address.
            Function* frameaddress = ESHKOL_GET_INTRINSIC(module.get(), Intrinsic::frameaddress, {builder->getPtrTy()});
            setjmp_context = builder->CreateCall(
                frameaddress,
                {ConstantInt::get(builder->getInt32Ty(), 0)},
                "setjmp_frame");
        }

        args.push_back(setjmp_context);
        return args;
    }

Value* EshkolLLVMCodeGen::loadResult(Value* result_alloca, const char* name) {
        return builder->CreateLoad(tagged_value_type, result_alloca, name);
    }

Value* EshkolLLVMCodeGen::codegenLogicVarPred(const eshkol_operations_t* op) {
        // (logic-var? x) → bool
        if (op->call_op.num_vars < 1) return packBoolToTaggedValue(ConstantInt::getFalse(*context));

        Value* val = ensureTaggedValue(codegenAST(&op->call_op.variables[0]));

        // Delegate to eshkol_logic_var_id_of() — THE logic-variable predicate.
        // Inlining a type-byte compare here made `logic-var?` disagree with
        // unification and the KB matcher about what a logic variable is: a
        // ?-prefixed SYMBOL (what a quoted ?x, or a symbol from read /
        // string->symbol / kb-load, arrives as) answered #f while the same
        // value bound as a variable in a query.
        Value* val_slot = builder->CreateAlloca(tagged_value_type, nullptr, "lv_arg");
        builder->CreateStore(val, val_slot);
        FunctionType* pred_type = FunctionType::get(
            builder->getInt1Ty(), {builder->getPtrTy(), builder->getPtrTy()}, false);
        Function* pred_fn = module->getFunction("eshkol_logic_var_id_of");
        if (!pred_fn) {
            pred_fn = Function::Create(pred_type, Function::ExternalLinkage,
                                       "eshkol_logic_var_id_of", module.get());
        }
        Value* is_lv = builder->CreateCall(pred_fn,
            {val_slot, ConstantPointerNull::get(builder->getPtrTy())}, "is_logic_var");
        return packBoolToTaggedValue(is_lv);
    }

Value* EshkolLLVMCodeGen::codegenSubstPred(const eshkol_operations_t* op) {
        // (substitution? x) → bool — check HEAP_PTR with HEAP_SUBTYPE_SUBSTITUTION
        if (op->call_op.num_vars < 1) return packBoolToTaggedValue(ConstantInt::getFalse(*context));

        Value* val = ensureTaggedValue(codegenAST(&op->call_op.variables[0]));

        // Check type == HEAP_PTR
        Value* type_field = builder->CreateExtractValue(val, {0}, "sp_type");
        Value* is_heap = builder->CreateICmpEQ(type_field,
            ConstantInt::get(int8_type, ESHKOL_VALUE_HEAP_PTR), "is_heap");

        // If heap ptr, check subtype header
        BasicBlock* check_subtype = BasicBlock::Create(*context, "check_subtype", current_function);
        BasicBlock* not_subst = BasicBlock::Create(*context, "not_subst", current_function);
        BasicBlock* merge = BasicBlock::Create(*context, "subst_merge", current_function);

        builder->CreateCondBr(is_heap, check_subtype, not_subst);

        builder->SetInsertPoint(check_subtype);
        Value* data_int = builder->CreateExtractValue(val, {4}, "sp_data");
        Value* data_ptr = builder->CreateIntToPtr(data_int, ptr_type);
        // Header is at offset -8 from data_ptr
        Value* header_ptr = builder->CreateGEP(int8_type, data_ptr,
            ConstantInt::get(int64_type, eshkol::CodegenContext::headerFieldOffset(eshkol::CodegenContext::ObjectHeaderField::Subtype)), "header_ptr");
        Value* subtype_byte = builder->CreateLoad(int8_type, header_ptr, "subtype");
        Value* is_subst = builder->CreateICmpEQ(subtype_byte,
            ConstantInt::get(int8_type, HEAP_SUBTYPE_SUBSTITUTION), "is_subst");
        builder->CreateBr(merge);

        builder->SetInsertPoint(not_subst);
        builder->CreateBr(merge);

        builder->SetInsertPoint(merge);
        PHINode* phi = builder->CreatePHI(int1_type, 2, "subst_pred");
        phi->addIncoming(is_subst, check_subtype);
        phi->addIncoming(ConstantInt::getFalse(*context), not_subst);

        return packBoolToTaggedValue(phi);
    }

Value* EshkolLLVMCodeGen::codegenKBPred(const eshkol_operations_t* op) {
        // (kb? x) → bool — check HEAP_PTR with HEAP_SUBTYPE_KNOWLEDGE_BASE
        if (op->call_op.num_vars < 1) return packBoolToTaggedValue(ConstantInt::getFalse(*context));

        Value* val = ensureTaggedValue(codegenAST(&op->call_op.variables[0]));

        Value* type_field = builder->CreateExtractValue(val, {0}, "kp_type");
        Value* is_heap = builder->CreateICmpEQ(type_field,
            ConstantInt::get(int8_type, ESHKOL_VALUE_HEAP_PTR), "is_heap");

        BasicBlock* check_subtype = BasicBlock::Create(*context, "check_kb_sub", current_function);
        BasicBlock* not_kb = BasicBlock::Create(*context, "not_kb", current_function);
        BasicBlock* merge = BasicBlock::Create(*context, "kb_merge", current_function);

        builder->CreateCondBr(is_heap, check_subtype, not_kb);

        builder->SetInsertPoint(check_subtype);
        Value* data_int = builder->CreateExtractValue(val, {4}, "kp_data");
        Value* data_ptr = builder->CreateIntToPtr(data_int, ptr_type);
        Value* header_ptr = builder->CreateGEP(int8_type, data_ptr,
            ConstantInt::get(int64_type, eshkol::CodegenContext::headerFieldOffset(eshkol::CodegenContext::ObjectHeaderField::Subtype)), "header_ptr");
        Value* subtype_byte = builder->CreateLoad(int8_type, header_ptr, "subtype");
        Value* is_kb = builder->CreateICmpEQ(subtype_byte,
            ConstantInt::get(int8_type, HEAP_SUBTYPE_KNOWLEDGE_BASE), "is_kb");
        builder->CreateBr(merge);

        builder->SetInsertPoint(not_kb);
        builder->CreateBr(merge);

        builder->SetInsertPoint(merge);
        PHINode* phi = builder->CreatePHI(int1_type, 2, "kb_pred");
        phi->addIncoming(is_kb, check_subtype);
        phi->addIncoming(ConstantInt::getFalse(*context), not_kb);

        return packBoolToTaggedValue(phi);
    }

Value* EshkolLLVMCodeGen::codegenFactPred(const eshkol_operations_t* op) {
        // (fact? x) → bool — check HEAP_PTR with HEAP_SUBTYPE_FACT
        if (op->call_op.num_vars < 1) return packBoolToTaggedValue(ConstantInt::getFalse(*context));

        Value* val = ensureTaggedValue(codegenAST(&op->call_op.variables[0]));

        Value* type_field = builder->CreateExtractValue(val, {0}, "fp_type");
        Value* is_heap = builder->CreateICmpEQ(type_field,
            ConstantInt::get(int8_type, ESHKOL_VALUE_HEAP_PTR), "is_heap");

        BasicBlock* check_subtype = BasicBlock::Create(*context, "check_fact_sub", current_function);
        BasicBlock* not_fact = BasicBlock::Create(*context, "not_fact", current_function);
        BasicBlock* merge = BasicBlock::Create(*context, "fact_merge", current_function);

        builder->CreateCondBr(is_heap, check_subtype, not_fact);

        builder->SetInsertPoint(check_subtype);
        Value* data_int = builder->CreateExtractValue(val, {4}, "fp_data");
        Value* data_ptr = builder->CreateIntToPtr(data_int, ptr_type);
        Value* header_ptr = builder->CreateGEP(int8_type, data_ptr,
            ConstantInt::get(int64_type, eshkol::CodegenContext::headerFieldOffset(eshkol::CodegenContext::ObjectHeaderField::Subtype)), "header_ptr");
        Value* subtype_byte = builder->CreateLoad(int8_type, header_ptr, "subtype");
        Value* is_fact = builder->CreateICmpEQ(subtype_byte,
            ConstantInt::get(int8_type, HEAP_SUBTYPE_FACT), "is_fact");
        builder->CreateBr(merge);

        builder->SetInsertPoint(not_fact);
        builder->CreateBr(merge);

        builder->SetInsertPoint(merge);
        PHINode* phi = builder->CreatePHI(int1_type, 2, "fact_pred");
        phi->addIncoming(is_fact, check_subtype);
        phi->addIncoming(ConstantInt::getFalse(*context), not_fact);

        return packBoolToTaggedValue(phi);
    }

Value* EshkolLLVMCodeGen::codegenFactorGraphPred(const eshkol_operations_t* op) {
        // (factor-graph? x) → bool — check HEAP_PTR with HEAP_SUBTYPE_FACTOR_GRAPH
        if (op->call_op.num_vars < 1) return packBoolToTaggedValue(ConstantInt::getFalse(*context));

        Value* val = ensureTaggedValue(codegenAST(&op->call_op.variables[0]));

        Value* type_field = builder->CreateExtractValue(val, {0}, "fgp_type");
        Value* is_heap = builder->CreateICmpEQ(type_field,
            ConstantInt::get(int8_type, ESHKOL_VALUE_HEAP_PTR), "is_heap");

        BasicBlock* check_subtype = BasicBlock::Create(*context, "check_fg_sub", current_function);
        BasicBlock* not_fg = BasicBlock::Create(*context, "not_fg", current_function);
        BasicBlock* merge = BasicBlock::Create(*context, "fg_merge", current_function);

        builder->CreateCondBr(is_heap, check_subtype, not_fg);

        builder->SetInsertPoint(check_subtype);
        Value* data_int = builder->CreateExtractValue(val, {4}, "fgp_data");
        Value* data_ptr = builder->CreateIntToPtr(data_int, ptr_type);
        Value* header_ptr = builder->CreateGEP(int8_type, data_ptr,
            ConstantInt::get(int64_type, eshkol::CodegenContext::headerFieldOffset(eshkol::CodegenContext::ObjectHeaderField::Subtype)), "header_ptr");
        Value* subtype_byte = builder->CreateLoad(int8_type, header_ptr, "subtype");
        Value* is_fg = builder->CreateICmpEQ(subtype_byte,
            ConstantInt::get(int8_type, HEAP_SUBTYPE_FACTOR_GRAPH), "is_fg");
        builder->CreateBr(merge);

        builder->SetInsertPoint(not_fg);
        builder->CreateBr(merge);

        builder->SetInsertPoint(merge);
        PHINode* phi = builder->CreatePHI(int1_type, 2, "fg_pred");
        phi->addIncoming(is_fg, check_subtype);
        phi->addIncoming(ConstantInt::getFalse(*context), not_fg);

        return packBoolToTaggedValue(phi);
    }

Value* EshkolLLVMCodeGen::codegenWorkspacePred(const eshkol_operations_t* op) {
        // (workspace? x) → bool — check HEAP_PTR with HEAP_SUBTYPE_WORKSPACE
        if (op->call_op.num_vars < 1) return packBoolToTaggedValue(ConstantInt::getFalse(*context));

        Value* val = ensureTaggedValue(codegenAST(&op->call_op.variables[0]));

        Value* type_field = builder->CreateExtractValue(val, {0}, "wsp_type");
        Value* is_heap = builder->CreateICmpEQ(type_field,
            ConstantInt::get(int8_type, ESHKOL_VALUE_HEAP_PTR), "is_heap");

        BasicBlock* check_subtype = BasicBlock::Create(*context, "check_ws_sub", current_function);
        BasicBlock* not_ws = BasicBlock::Create(*context, "not_ws", current_function);
        BasicBlock* merge = BasicBlock::Create(*context, "ws_merge", current_function);

        builder->CreateCondBr(is_heap, check_subtype, not_ws);

        builder->SetInsertPoint(check_subtype);
        Value* data_int = builder->CreateExtractValue(val, {4}, "wsp_data");
        Value* data_ptr = builder->CreateIntToPtr(data_int, ptr_type);
        Value* header_ptr = builder->CreateGEP(int8_type, data_ptr,
            ConstantInt::get(int64_type, eshkol::CodegenContext::headerFieldOffset(eshkol::CodegenContext::ObjectHeaderField::Subtype)), "header_ptr");
        Value* subtype_byte = builder->CreateLoad(int8_type, header_ptr, "subtype");
        Value* is_ws = builder->CreateICmpEQ(subtype_byte,
            ConstantInt::get(int8_type, HEAP_SUBTYPE_WORKSPACE), "is_ws");
        builder->CreateBr(merge);

        builder->SetInsertPoint(not_ws);
        builder->CreateBr(merge);

        builder->SetInsertPoint(merge);
        PHINode* phi = builder->CreatePHI(int1_type, 2, "ws_pred");
        phi->addIncoming(is_ws, check_subtype);
        phi->addIncoming(ConstantInt::getFalse(*context), not_ws);

        return packBoolToTaggedValue(phi);
    }

#if 0  // Replaced by LogicWorkspaceCodegen — kept #if 0 stub bodies for now
       // until the next commit removes them entirely; dispatch in
       // codegenOperation already routes through logic_workspace_->.
    Value* codegenMakeWorkspace(const eshkol_operations_t* op) {
        // (make-workspace dim max-modules) → ws
        if (op->call_op.num_vars < 2) return packNullToTaggedValue();

        Value* dim = ensureTaggedValue(codegenAST(&op->call_op.variables[0]));
        Value* max_mod = ensureTaggedValue(codegenAST(&op->call_op.variables[1]));

        Value* dim_a = allocaAndStore(dim, "ws_dim");
        Value* mm_a = allocaAndStore(max_mod, "ws_mm");
        Value* result_a = allocaResult("ws_res");

        FunctionType* fn_type = FunctionType::get(void_type,
            {ptr_type, ptr_type, ptr_type, ptr_type}, false);
        Function* func = getOrDeclareRuntimeFunc("eshkol_make_workspace_tagged", fn_type);

        builder->CreateCall(func, {loadArenaPtr(), dim_a, mm_a, result_a});
        return loadResult(result_a, "ws_result");
    }

    Value* codegenWSRegister(const eshkol_operations_t* op) {
        // (ws-register! ws name process-fn) → void
        if (op->call_op.num_vars < 3) return packNullToTaggedValue();

        Value* ws = ensureTaggedValue(codegenAST(&op->call_op.variables[0]));
        Value* name = ensureTaggedValue(codegenAST(&op->call_op.variables[1]));
        Value* process_fn = ensureTaggedValue(codegenAST(&op->call_op.variables[2]));

        Value* ws_a = allocaAndStore(ws, "wsr_ws");
        Value* name_a = allocaAndStore(name, "wsr_name");
        Value* fn_a = allocaAndStore(process_fn, "wsr_fn");

        FunctionType* fn_type = FunctionType::get(void_type,
            {ptr_type, ptr_type, ptr_type, ptr_type}, false);
        Function* func = getOrDeclareRuntimeFunc("eshkol_ws_register_tagged", fn_type);

        builder->CreateCall(func, {loadArenaPtr(), ws_a, name_a, fn_a});
        return packNullToTaggedValue();
    }

    Value* codegenWSStep(const eshkol_operations_t* op) {
        // (ws-step! ws) → ws (mutated in-place)
        // Full implementation: invoke each module's closure, softmax, broadcast winner
        if (op->call_op.num_vars < 1) return packNullToTaggedValue();

        Value* ws_tv = ensureTaggedValue(codegenAST(&op->call_op.variables[0]));

        Function* current_func = builder->GetInsertBlock()->getParent();
        Type* ptr_type = PointerType::getUnqual(*context);
        Type* i32_type = Type::getInt32Ty(*context);

        // Extract workspace raw pointer from tagged value data field
        Value* ws_ptr_i64 = builder->CreateExtractValue(ws_tv, {4}, "ws_data");
        Value* ws_ptr = builder->CreateIntToPtr(ws_ptr_i64, ptr_type, "ws_ptr");

        // Load num_modules (uint32_t at offset 0)
        Value* num_modules_ptr = builder->CreateGEP(int8_type, ws_ptr,
            ConstantInt::get(int64_type, 0));
        Value* num_modules = builder->CreateLoad(i32_type, num_modules_ptr, "num_modules");

        // Early exit: no modules → return workspace unchanged
        BasicBlock* has_modules_bb = BasicBlock::Create(*context, "ws_has_modules", current_func);
        BasicBlock* no_modules_bb = BasicBlock::Create(*context, "ws_no_modules", current_func);
        Value* has_modules = builder->CreateICmpUGT(num_modules,
            ConstantInt::get(i32_type, 0));
        builder->CreateCondBr(has_modules, has_modules_bb, no_modules_bb);

        builder->SetInsertPoint(no_modules_bb);
        // Will merge below

        builder->SetInsertPoint(has_modules_bb);

        // Load dim (uint32_t at offset 8)
        Value* dim_ptr = builder->CreateGEP(int8_type, ws_ptr,
            ConstantInt::get(int64_type, 8));
        Value* dim = builder->CreateLoad(i32_type, dim_ptr, "ws_dim");

        // Load content pointer (double* at offset 16)
        Value* content_pptr = builder->CreateGEP(int8_type, ws_ptr,
            ConstantInt::get(int64_type, 16));
        Value* content_ptr = builder->CreateLoad(ptr_type, content_pptr, "content_ptr");

        // Call eshkol_ws_make_content_tensor to wrap content as tensor tagged value
        Value* content_tv_a = allocaResult("content_tv");
        {
            FunctionType* fn_type = FunctionType::get(void_type,
                {ptr_type, ptr_type, i32_type, ptr_type}, false);
            Function* func = getOrDeclareRuntimeFunc("eshkol_ws_make_content_tensor", fn_type);
            builder->CreateCall(func, {loadArenaPtr(), content_ptr, dim, content_tv_a});
        }
        Value* content_tv = loadResult(content_tv_a, "content_tv");

        // Allocate results array dynamically in the arena for the exact module
        // count so arbitrarily many registered cognitive modules stay safe.
        Value* num_modules_i64 = builder->CreateZExt(num_modules, int64_type, "num_modules_i64");
        Value* results_bytes = builder->CreateMul(num_modules_i64,
            ConstantInt::get(int64_type, 16), "ws_results_bytes");
        FunctionType* alloc_fn_type = FunctionType::get(ptr_type,
            {ptr_type, int64_type}, false);
        Function* arena_alloc_fn = getOrDeclareRuntimeFunc("arena_allocate", alloc_fn_type);
        Value* results_arr = builder->CreateCall(arena_alloc_fn,
            {loadArenaPtr(), results_bytes}, "ws_results");

        // Modules start at ws_ptr + sizeof(eshkol_workspace_t) = ws_ptr + 24
        Value* modules_base = builder->CreateGEP(int8_type, ws_ptr,
            ConstantInt::get(int64_type, 24), "modules_base");

        // Loop: call each module's closure
        // Use alloca counter for simplicity (LLVM mem2reg optimizes this)
        Value* i_alloca = builder->CreateAlloca(i32_type, nullptr, "ws_i");
        builder->CreateStore(ConstantInt::get(i32_type, 0), i_alloca);

        BasicBlock* loop_cond_bb = BasicBlock::Create(*context, "ws_loop_cond", current_func);
        BasicBlock* loop_body_bb = BasicBlock::Create(*context, "ws_loop_body", current_func);
        BasicBlock* loop_exit_bb = BasicBlock::Create(*context, "ws_loop_exit", current_func);

        builder->CreateBr(loop_cond_bb);

        // Loop condition: i < num_modules
        builder->SetInsertPoint(loop_cond_bb);
        Value* i_val = builder->CreateLoad(i32_type, i_alloca, "ws_i_val");
        Value* cond = builder->CreateICmpULT(i_val, num_modules, "ws_loop_cond");
        builder->CreateCondBr(cond, loop_body_bb, loop_exit_bb);

        // Loop body
        builder->SetInsertPoint(loop_body_bb);

        // Each workspace_module_t is 32 bytes: name(8) + process_fn(16) + salience(8)
        // process_fn is at offset 8 within each module
        Value* i_ext = builder->CreateZExt(i_val, int64_type, "i_ext");
        Value* module_offset = builder->CreateMul(i_ext,
            ConstantInt::get(int64_type, 32), "mod_offset");
        Value* fn_offset = builder->CreateAdd(module_offset,
            ConstantInt::get(int64_type, 8), "fn_offset");
        Value* fn_ptr = builder->CreateGEP(int8_type, modules_base, fn_offset, "fn_gep");

        // Load the process_fn tagged value (16 bytes)
        Value* fn_tv = builder->CreateLoad(tagged_value_type, fn_ptr, "fn_tv");

        // Call the closure with content_tv as the argument
        std::vector<Value*> closure_args = {content_tv};
        Value* result_tv = codegenClosureCall(fn_tv, closure_args, "ws-step-module");

        // Store result in results array
        Value* result_slot = builder->CreateGEP(tagged_value_type, results_arr,
            i_val, "result_slot");
        builder->CreateStore(result_tv, result_slot);

        // Increment counter
        Value* i_next = builder->CreateAdd(i_val, ConstantInt::get(i32_type, 1), "i_next");
        builder->CreateStore(i_next, i_alloca);
        builder->CreateBr(loop_cond_bb);

        // Loop exit: call finalize
        builder->SetInsertPoint(loop_exit_bb);
        {
            FunctionType* fn_type = FunctionType::get(void_type,
                {ptr_type, ptr_type, i32_type}, false);
            Function* func = getOrDeclareRuntimeFunc("eshkol_ws_step_finalize", fn_type);
            builder->CreateCall(func, {ws_ptr, results_arr, num_modules});
        }

        // Merge: both paths return ws_tv
        BasicBlock* merge_bb = BasicBlock::Create(*context, "ws_step_merge", current_func);
        builder->CreateBr(merge_bb);

        // Wire up the no-modules path
        // no_modules_bb doesn't have a terminator yet
        builder->SetInsertPoint(no_modules_bb);
        builder->CreateBr(merge_bb);

        builder->SetInsertPoint(merge_bb);
        return ws_tv;
    }
#endif

// ============================================================================
// ControlFlowCodegen Callback Implementations
// ============================================================================

namespace ControlFlowCallbacks {
    void finishIterScopeBeforeExitWrapper(void* context) {
        auto* codegen = static_cast<EshkolLLVMCodeGen*>(context);
        if (codegen) codegen->finishIterScopeBeforeExit();
    }

    // Thread-local storage for TypedValue to handle reentrant calls
    // When control flow operations are nested (e.g., begin inside cond inside and),
    // each level needs its own TypedValue storage
    // CRITICAL: Using std::deque instead of std::vector because deque does NOT
    // invalidate pointers to existing elements when push_back is called.
    // This prevents pointer invalidation during nested control flow operations.
    static thread_local std::deque<TypedValue> typed_value_stack;

    llvm::Value* codegenASTWrapper(const void* ast, void* context) {
        auto* codegen = static_cast<EshkolLLVMCodeGen*>(context);
        return codegen->codegenAST(static_cast<const eshkol_ast_t*>(ast));
    }

    bool isVarSetWrapper(const void* ast, const char* name, void* context) {
        auto* codegen = static_cast<EshkolLLVMCodeGen*>(context);
        return name && codegen->astSetsVar(static_cast<const eshkol_ast_t*>(ast), name);
    }

    bool isReassignedTopLevelNameWrapper(const char* name, void* context) {
        auto* codegen = static_cast<EshkolLLVMCodeGen*>(context);
        return codegen->isReassignedTopLevelName(name);
    }

    bool isVarObservedWrapper(const void* ast, const char* name, void* context) {
        auto* codegen = static_cast<EshkolLLVMCodeGen*>(context);
        return name && codegen->astMayBeObservedAfterMutation(
            static_cast<const eshkol_ast_t*>(ast), name);
    }

    bool continuationEscapeWrapper(const void* ast, void* context) {
        auto* codegen = static_cast<EshkolLLVMCodeGen*>(context);
        return codegen->astHasEscapingCallCC(static_cast<const eshkol_ast_t*>(ast));
    }

    void* codegenTypedASTWrapper(const void* ast, void* context) {
        auto* codegen = static_cast<EshkolLLVMCodeGen*>(context);
        // Push a new TypedValue onto the stack to handle reentrancy
        typed_value_stack.push_back(codegen->codegenTypedAST(static_cast<const eshkol_ast_t*>(ast)));
        return &typed_value_stack.back();
    }

    llvm::Value* typedToTaggedWrapper(void* typed_value, void* context) {
        auto* codegen = static_cast<EshkolLLVMCodeGen*>(context);
        auto* tv = static_cast<TypedValue*>(typed_value);
        llvm::Value* result = codegen->typedValueToTaggedValue(*tv);
        // Keep the storage alive for sibling callbacks. BindingCodegen may pass
        // this same TypedValue pointer to registerFuncBindingWrapper after the
        // value has been converted to tagged form; popping here leaves that
        // callback with a pointer into poisoned deque storage under ASan.
        return result;
    }

    void codegenFuncDefineWrapper(const void* op, void* context) {
        auto* codegen = static_cast<EshkolLLVMCodeGen*>(context);
        codegen->codegenNestedFunctionDefinition(static_cast<const eshkol_operations_t*>(op));
    }

    void codegenVarDefineWrapper(const void* op, void* context) {
        auto* codegen = static_cast<EshkolLLVMCodeGen*>(context);
        // REFACTOR: Use new BindingCodegen for variable definitions
        codegen->binding_->define(static_cast<const eshkol_operations_t*>(op));
    }

    llvm::Value* eqvCompareWrapper(llvm::Value* a, llvm::Value* b, void* context) {
        auto* codegen = static_cast<EshkolLLVMCodeGen*>(context);
        return codegen->callBuiltinEqv(a, b);
    }

    llvm::Value* detectAndPackWrapper(llvm::Value* val, void* context) {
        auto* codegen = static_cast<EshkolLLVMCodeGen*>(context);
        // Use detectValueType to properly identify CONS_PTR from PtrToInt values
        TypedValue tv = codegen->detectValueType(val);
        return codegen->typedValueToTaggedValue(tv);
    }

    llvm::Value* consCreateWrapper(llvm::Value* car, llvm::Value* cdr, void* context) {
        auto* codegen = static_cast<EshkolLLVMCodeGen*>(context);
        return codegen->codegenTaggedArenaConsCellFromTaggedValue(car, cdr);
    }

    int getTypedValueTypeWrapper(void* typed_value, void* context) {
        auto* tv = static_cast<TypedValue*>(typed_value);
        return static_cast<int>(tv->type);
    }

    void registerFuncBindingWrapper(const char* var_name, void* typed_value, void* context) {
        auto* codegen = static_cast<EshkolLLVMCodeGen*>(context);
        auto* tv = static_cast<TypedValue*>(typed_value);

        if (!tv || !tv->llvm_value) return;

        // Try to recover the Function* from the value
        Function* matching_func = nullptr;

        // Check if the value is a direct Function*
        if (isa<Function>(tv->llvm_value)) {
            matching_func = dyn_cast<Function>(tv->llvm_value);
        }
        // Check if it's a PtrToInt of a Function*
        else if (PtrToIntInst* ptoi = dyn_cast<PtrToIntInst>(tv->llvm_value)) {
            if (Function* func = dyn_cast<Function>(ptoi->getPointerOperand())) {
                matching_func = func;
            }
        }
        // Check if it's a ConstantExpr (PtrToInt)
        else if (ConstantExpr* ce = dyn_cast<ConstantExpr>(tv->llvm_value)) {
            if (ce->getOpcode() == Instruction::PtrToInt) {
                if (Function* func = dyn_cast<Function>(ce->getOperand(0))) {
                    matching_func = func;
                }
            }
        }
        // NOTE: Removed dangerous fallback that used eshkol::llvm_codegen_detail::lastGeneratedLambdaName()
        // This fallback was causing incorrect function registration for closures
        // returned from function calls (e.g., (define quadruple (apply-twice double))
        // would incorrectly register quadruple_func -> double instead of the closure's function)

        if (matching_func) {
            std::string func_key = std::string(var_name) + "_func";

            // Store function reference
            codegen->symbol_table[func_key] = matching_func;
            codegen->global_symbol_table[func_key] = matching_func;

            // Also store scoped key if inside a function
            if (codegen->current_function) {
                std::string scoped_key = codegen->current_function->getName().str() + "." + func_key;
                codegen->symbol_table[scoped_key] = matching_func;
                codegen->global_symbol_table[scoped_key] = matching_func;
                eshkol_debug("registerFuncBindingWrapper: stored scoped %s -> %s",
                            scoped_key.c_str(), matching_func->getName().str().c_str());
            }

            eshkol_debug("registerFuncBindingWrapper: stored %s -> %s",
                        func_key.c_str(), matching_func->getName().str().c_str());
        }
    }

    llvm::Value* extractConsCarWrapper(llvm::Value* cons_ptr, void* context) {
        auto* codegen = static_cast<EshkolLLVMCodeGen*>(context);
        // Use extractCarAsTaggedValue which handles i64-to-ptr conversion
        // (not extractConsCarAsTaggedValue which expects ptr directly)
        return codegen->extractCarAsTaggedValue(cons_ptr);
    }

    llvm::Function* getConsAccessorWrapper(void* context) {
        auto* codegen = static_cast<EshkolLLVMCodeGen*>(context);
        return codegen->getTaggedConsGetPtrFunc();
    }

    llvm::Value* codegenASTTypedWrapper(const eshkol_ast_t* ast, void* context) {
        auto* codegen = static_cast<EshkolLLVMCodeGen*>(context);
        return codegen->codegenAST(ast);
    }

    // MapCodegen callbacks
    llvm::Value* codegenLambdaWrapper(const eshkol_operations_t* op, void* context) {
        auto* codegen = static_cast<EshkolLLVMCodeGen*>(context);
        return codegen->codegenLambda(op);
    }

    llvm::Value* closureCallWrapper(llvm::Value* closure, const std::vector<llvm::Value*>& args, void* context) {
        auto* codegen = static_cast<EshkolLLVMCodeGen*>(context);
        return codegen->codegenClosureCall(closure, args);
    }

    llvm::Value* closureCallWithInfoWrapper(llvm::Value* closure, const std::vector<llvm::Value*>& args, const char* info, void* context) {
        auto* codegen = static_cast<EshkolLLVMCodeGen*>(context);
        return codegen->codegenClosureCall(closure, args, info);
    }

    llvm::Value* closureSpreadCallWrapper(llvm::Value* closure, llvm::Value* slots,
                                         llvm::Value* count, int width, void* context) {
        return static_cast<EshkolLLVMCodeGen*>(context)->codegenClosureSpreadCall(
            closure, slots, count, width);
    }

    llvm::Value* closureListCallWrapper(llvm::Value* closure, llvm::Value* list, void* context) {
        return static_cast<EshkolLLVMCodeGen*>(context)->codegenClosureListCall(closure, list);
    }

    llvm::Value* gradientSpreadCallWrapper(llvm::Value* closure, llvm::Value* point_vector,
                                           llvm::Value* dual_elems, llvm::Value* declared_arity,
                                           void* context) {
        auto* codegen = static_cast<EshkolLLVMCodeGen*>(context);
        return codegen->codegenGradientSpreadCall(closure, point_vector, dual_elems, declared_arity);
    }

    llvm::Function* getClosureAllocWrapper(void* context) {
        auto* codegen = static_cast<EshkolLLVMCodeGen*>(context);
        return codegen->getArenaAllocateClosureWithHeaderFunc();
    }

    llvm::Function* getConsSetPtrWrapper(void* context) {
        auto* codegen = static_cast<EshkolLLVMCodeGen*>(context);
        return codegen->getTaggedConsSetPtrFunc();
    }

    llvm::Value* resolveLambdaWrapper(const eshkol_ast_t* ast, size_t arity, void* context) {
        auto* codegen = static_cast<EshkolLLVMCodeGen*>(context);
        return codegen->resolveLambdaFunction(ast, arity);
    }

    bool variadicLookupWrapper(const char* name, void* context) {
        auto* codegen = static_cast<EshkolLLVMCodeGen*>(context);
        return name && codegen->lookupVariadicProcedure(name, nullptr);
    }

    bool applyVariadicInfoWrapper(const char* name, uint64_t* fixed_params, void* context) {
        auto* codegen = static_cast<EshkolLLVMCodeGen*>(context);
        return name && codegen->lookupVariadicProcedure(name, fixed_params);
    }

    llvm::Value* indirectCallWrapper(llvm::Value* arg, size_t arity, void* context) {
        auto* codegen = static_cast<EshkolLLVMCodeGen*>(context);
        // Cast Value* to Argument* - this is only called with actual function arguments
        return codegen->codegenIndirectFunctionCall(llvm::cast<llvm::Argument>(arg), arity);
    }

    void pushFunctionContextWrapper(void* context) {
        auto* codegen = static_cast<EshkolLLVMCodeGen*>(context);
        codegen->pushFunctionContext();
    }

    void popFunctionContextWrapper(void* context) {
        auto* codegen = static_cast<EshkolLLVMCodeGen*>(context);
        codegen->popFunctionContext();
    }

    bool isSelfTailRecursiveWrapper(const void* lambda_op, const char* func_name, void* context) {
        auto* codegen = static_cast<EshkolLLVMCodeGen*>(context);
        const eshkol_operations_t* op = static_cast<const eshkol_operations_t*>(lambda_op);
        return codegen->isSelfTailRecursive(op, func_name ? func_name : "");
    }

    llvm::Function* getBuiltinArithmeticWrapper(const std::string& op, void* context) {
        auto* codegen = static_cast<EshkolLLVMCodeGen*>(context);
        return codegen->createBuiltinArithmeticFunction(op, 2);
    }

    llvm::Function* getBuiltinPredicateWrapper(const std::string& name, void* context) {
        auto* codegen = static_cast<EshkolLLVMCodeGen*>(context);
        if (name == "<" || name == ">" || name == "<=" || name == ">=" || name == "=") {
            return codegen->createBuiltinComparisonFunction(name);
        }
        if (name == "eq?" || name == "eqv?" || name == "equal?") {
            return codegen->createBuiltinEqualityFunction(name);
        }
        if (name == "even?" || name == "odd?" || name == "zero?" ||
            name == "positive?" || name == "negative?" || name == "null?" ||
            name == "pair?" || name == "nan?" || name == "infinite?" ||
            name == "finite?") {
            return codegen->createBuiltinPredicateFunction(name);
        }
        return nullptr;
    }

    llvm::Value* applyForwardRefWrapper(const std::string& func_name, llvm::Value* list_int, void* context) {
        auto* codegen = static_cast<EshkolLLVMCodeGen*>(context);
        return codegen->emitApplyForwardRef(func_name, list_int);
    }

    llvm::Value* applyBuiltinWrapper(const std::string& func_name, const std::vector<llvm::Value*>& args, llvm::Value* arg_count, void* context) {
        auto* codegen = static_cast<EshkolLLVMCodeGen*>(context);
        auto& builder = *codegen->builder;
        auto& ctx = codegen->ctx_;
        llvm::Function* current_func = builder.GetInsertBlock()->getParent();

        // Extract dimensions from arguments (unpack int64 from tagged values)
        std::vector<llvm::Value*> all_dims;
        for (size_t i = 0; i < args.size(); i++) {
            llvm::Value* dim = codegen->tagged_->unpackInt64(args[i]);
            all_dims.push_back(dim);
        }

        // Ensure we have at least one dimension value (use 1 as default)
        while (all_dims.size() < 4) {
            all_dims.push_back(llvm::ConstantInt::get(ctx->int64Type(), 1));
        }

        // Branch based on arg_count to handle 1D, 2D, 3D, 4D
        llvm::BasicBlock* check_1d = llvm::BasicBlock::Create(*codegen->context, "apply_check_1d", current_func);
        llvm::BasicBlock* create_1d = llvm::BasicBlock::Create(*codegen->context, "apply_1d", current_func);
        llvm::BasicBlock* check_2d = llvm::BasicBlock::Create(*codegen->context, "apply_check_2d", current_func);
        llvm::BasicBlock* create_2d = llvm::BasicBlock::Create(*codegen->context, "apply_2d", current_func);
        llvm::BasicBlock* check_3d = llvm::BasicBlock::Create(*codegen->context, "apply_check_3d", current_func);
        llvm::BasicBlock* create_3d = llvm::BasicBlock::Create(*codegen->context, "apply_3d", current_func);
        llvm::BasicBlock* create_4d = llvm::BasicBlock::Create(*codegen->context, "apply_4d", current_func);
        llvm::BasicBlock* done_block = llvm::BasicBlock::Create(*codegen->context, "apply_done", current_func);

        builder.CreateBr(check_1d);

        // Check for 1D
        builder.SetInsertPoint(check_1d);
        llvm::Value* is_1d = builder.CreateICmpEQ(arg_count, llvm::ConstantInt::get(ctx->int64Type(), 1));
        builder.CreateCondBr(is_1d, create_1d, check_2d);

        // Lambda to create tensor and fill it
        auto createAndFillTensor = [&](const std::vector<llvm::Value*>& dims, llvm::BasicBlock* block) -> llvm::Value* {
            builder.SetInsertPoint(block);

            // Compute total
            llvm::Value* total = dims[0];
            for (size_t i = 1; i < dims.size(); i++) {
                total = builder.CreateMul(total, dims[i]);
            }

            // Determine fill value and memset flag based on func_name
            llvm::Value* fill_value = nullptr;
            bool use_memset = false;

            if (func_name == "zeros") {
                use_memset = true;
            } else if (func_name == "ones") {
                llvm::Value* one_double = llvm::ConstantFP::get(ctx->doubleType(), 1.0);
                fill_value = builder.CreateBitCast(one_double, ctx->int64Type());
            }

            // Create tensor
            llvm::Value* tensor_ptr = codegen->tensor_->createTensorWithDims(dims, fill_value, use_memset);
            if (!tensor_ptr) return codegen->tagged_->packNull();

            // For rand/randn, fill with random values
            if (func_name == "rand" || func_name == "randn") {
                llvm::StructType* tensor_type = ctx->tensorType();
                llvm::Value* elems_field = builder.CreateStructGEP(tensor_type, tensor_ptr, 2);
                llvm::Value* elems_ptr = builder.CreateLoad(ctx->ptrType(), elems_field);

                llvm::Function* drand48_func = codegen->module->getFunction(
                    eshkol::runtime::drand48_symbol);
                if (!drand48_func) {
                    llvm::FunctionType* drand48_type = llvm::FunctionType::get(ctx->doubleType(), {}, false);
                    drand48_func = llvm::Function::Create(
                        drand48_type, llvm::Function::ExternalLinkage,
                        eshkol::runtime::drand48_symbol, codegen->module.get());
                }

                llvm::BasicBlock* loop_cond = llvm::BasicBlock::Create(*codegen->context, "fill_cond", current_func);
                llvm::BasicBlock* loop_body = llvm::BasicBlock::Create(*codegen->context, "fill_body", current_func);
                llvm::BasicBlock* loop_exit = llvm::BasicBlock::Create(*codegen->context, "fill_exit", current_func);

                llvm::Value* counter = builder.CreateAlloca(ctx->int64Type(), nullptr, "fill_i");
                builder.CreateStore(llvm::ConstantInt::get(ctx->int64Type(), 0), counter);
                builder.CreateBr(loop_cond);

                builder.SetInsertPoint(loop_cond);
                llvm::Value* i = builder.CreateLoad(ctx->int64Type(), counter);
                llvm::Value* cmp = builder.CreateICmpULT(i, total);
                builder.CreateCondBr(cmp, loop_body, loop_exit);

                builder.SetInsertPoint(loop_body);
                llvm::Value* val;
                if (func_name == "rand") {
                    val = builder.CreateCall(drand48_func, {});
                } else {
                    // randn: Box-Muller transform
                    llvm::Function* log_func = eshkol::libm_codegen::unary(
                        *codegen->module, "log", ctx->doubleType());
                    llvm::Function* sqrt_func = eshkol::libm_codegen::unary(
                        *codegen->module, "sqrt", ctx->doubleType());
                    llvm::Function* cos_func = eshkol::libm_codegen::unary(
                        *codegen->module, "cos", ctx->doubleType());

                    llvm::Value* u1 = builder.CreateCall(drand48_func, {});
                    llvm::Value* u2 = builder.CreateCall(drand48_func, {});
                    llvm::Value* log_u1 = builder.CreateCall(log_func, {u1});
                    llvm::Value* neg_two = llvm::ConstantFP::get(ctx->doubleType(), -2.0);
                    llvm::Value* radius = builder.CreateCall(sqrt_func, {builder.CreateFMul(neg_two, log_u1)});
                    llvm::Value* two_pi = llvm::ConstantFP::get(ctx->doubleType(), 6.283185307179586476925286766559);
                    llvm::Value* theta = builder.CreateFMul(two_pi, u2);
                    val = builder.CreateFMul(radius, builder.CreateCall(cos_func, {theta}));
                }
                llvm::Value* val_bits = builder.CreateBitCast(val, ctx->int64Type());
                llvm::Value* elem_ptr = builder.CreateGEP(ctx->int64Type(), elems_ptr, i);
                builder.CreateStore(val_bits, elem_ptr);
                llvm::Value* next_i = builder.CreateAdd(i, llvm::ConstantInt::get(ctx->int64Type(), 1));
                builder.CreateStore(next_i, counter);
                builder.CreateBr(loop_cond);

                builder.SetInsertPoint(loop_exit);
            }

            return codegen->tagged_->packHeapPtr(tensor_ptr);
        };

        // Create 1D tensor
        std::vector<llvm::Value*> dims_1d = {all_dims[0]};
        llvm::Value* result_1d = createAndFillTensor(dims_1d, create_1d);
        llvm::BasicBlock* exit_1d = builder.GetInsertBlock();
        builder.CreateBr(done_block);

        // Check for 2D
        builder.SetInsertPoint(check_2d);
        llvm::Value* is_2d = builder.CreateICmpEQ(arg_count, llvm::ConstantInt::get(ctx->int64Type(), 2));
        builder.CreateCondBr(is_2d, create_2d, check_3d);

        // Create 2D tensor
        std::vector<llvm::Value*> dims_2d = {all_dims[0], all_dims[1]};
        llvm::Value* result_2d = createAndFillTensor(dims_2d, create_2d);
        llvm::BasicBlock* exit_2d = builder.GetInsertBlock();
        builder.CreateBr(done_block);

        // Check for 3D
        builder.SetInsertPoint(check_3d);
        llvm::Value* is_3d = builder.CreateICmpEQ(arg_count, llvm::ConstantInt::get(ctx->int64Type(), 3));
        builder.CreateCondBr(is_3d, create_3d, create_4d);

        // Create 3D tensor
        std::vector<llvm::Value*> dims_3d = {all_dims[0], all_dims[1], all_dims[2]};
        llvm::Value* result_3d = createAndFillTensor(dims_3d, create_3d);
        llvm::BasicBlock* exit_3d = builder.GetInsertBlock();
        builder.CreateBr(done_block);

        // Create 4D tensor (default for 4+ dims)
        std::vector<llvm::Value*> dims_4d = {all_dims[0], all_dims[1], all_dims[2], all_dims[3]};
        llvm::Value* result_4d = createAndFillTensor(dims_4d, create_4d);
        llvm::BasicBlock* exit_4d = builder.GetInsertBlock();
        builder.CreateBr(done_block);

        // Merge results with PHI
        builder.SetInsertPoint(done_block);
        llvm::PHINode* result_phi = builder.CreatePHI(ctx->taggedValueType(), 4, "apply_result");
        result_phi->addIncoming(result_1d, exit_1d);
        result_phi->addIncoming(result_2d, exit_2d);
        result_phi->addIncoming(result_3d, exit_3d);
        result_phi->addIncoming(result_4d, exit_4d);

        return result_phi;
    }
}


#endif // ESHKOL_LLVM_BACKEND_ENABLED
