// Extracted modular LLVM codegen translation unit (zero behavior change).
#include "llvm_codegen_tu_prelude.h"

#ifdef ESHKOL_LLVM_BACKEND_ENABLED

Value* EshkolLLVMCodeGen::codegenRandom(const eshkol_operations_t* op) {
        // Call drand48() to get random double
        Function* drand48_func = function_table["drand48"];
        if (!drand48_func) {
            eshkol_error("drand48 function not found");
            return nullptr;
        }

        Value* random_val = builder->CreateCall(drand48_func, {});
        return packDoubleToTaggedValue(random_val);
    }

Value* EshkolLLVMCodeGen::codegenSetRandomSeed(const eshkol_operations_t* op) {
        if (op->call_op.num_vars != 1) {
            eshkol_arity_error_current("set-random-seed! requires exactly 1 argument (seed)");
            return packDoubleToTaggedValue(ConstantFP::get(double_type, 0.0));
        }
        TypedValue tv = codegenTypedAST(&op->call_op.variables[0]);
        if (!tv.llvm_value) return nullptr;
        Value* seed = safeExtractInt64(tv.llvm_value);

        /* Use the same canonical runtime declaration as direct `srand48`
         * calls. The older helper called libc's srand48, which left the
         * generated code and the Eshkol runtime on different states. */
        Function* seed_fn = function_table["srand48"];
        if (!seed_fn) {
            FunctionType* ft = FunctionType::get(builder->getVoidTy(),
                                                 {int64_type}, false);
            seed_fn = Function::Create(ft, GlobalValue::ExternalLinkage,
                                       eshkol::runtime::srand48_symbol,
                                       module.get());
            function_table["srand48"] = seed_fn;
        }
        builder->CreateCall(seed_fn, {seed});

        // R7RS convention: side-effecting forms return an unspecified value.
        return packDoubleToTaggedValue(ConstantFP::get(double_type, 0.0));
    }

Value* EshkolLLVMCodeGen::codegenMakePrng(const eshkol_operations_t* op) {
        if (op->call_op.num_vars != 1) {
            eshkol_arity_error_current("make-prng requires exactly 1 argument (seed)");
            return nullptr;
        }
        TypedValue tv = codegenTypedAST(&op->call_op.variables[0]);
        if (!tv.llvm_value) return nullptr;
        Value* seed = safeExtractInt64(tv.llvm_value);

        Function* make_fn = function_table["eshkol_prng_make"];
        if (!make_fn) {
            FunctionType* ft = FunctionType::get(builder->getPtrTy(),
                                                 {int64_type}, false);
            make_fn = Function::Create(ft, GlobalValue::ExternalLinkage,
                                       "eshkol_prng_make", module.get());
            function_table["eshkol_prng_make"] = make_fn;
        }
        Value* state_ptr = builder->CreateCall(make_fn, {seed});
        return packPtrToTaggedValue(state_ptr, ESHKOL_VALUE_HEAP_PTR);
    }

Value* EshkolLLVMCodeGen::codegenPrngP(const eshkol_operations_t* op) {
        if (op->call_op.num_vars != 1) {
            eshkol_arity_error_current("prng? requires exactly 1 argument");
            return packBoolToTaggedValue(ConstantInt::getFalse(*context));
        }
        TypedValue tv = codegenTypedAST(&op->call_op.variables[0]);
        if (!tv.llvm_value) return nullptr;
        Value* tagged = ensureTaggedValue(tv.llvm_value);
        Value* matches = isHeapSubtype(tagged, HEAP_SUBTYPE_PRNG);
        return packBoolToTaggedValue(matches);
    }

Value* EshkolLLVMCodeGen::codegenPrngRandom(const eshkol_operations_t* op) {
        if (op->call_op.num_vars != 1) {
            eshkol_arity_error_current("prng-random requires exactly 1 argument (prng)");
            return nullptr;
        }
        TypedValue tv = codegenTypedAST(&op->call_op.variables[0]);
        if (!tv.llvm_value) return nullptr;
        Value* tagged = ensureTaggedValue(tv.llvm_value);
        // Extract the i64 pointer bits from the tagged HEAP_PTR.
        Value* ptr_int = unpackInt64FromTaggedValue(tagged);
        Value* state_ptr = builder->CreateIntToPtr(ptr_int, builder->getPtrTy());

        Function* rnd_fn = function_table["eshkol_prng_random"];
        if (!rnd_fn) {
            FunctionType* ft = FunctionType::get(double_type,
                                                 {builder->getPtrTy()}, false);
            rnd_fn = Function::Create(ft, GlobalValue::ExternalLinkage,
                                      "eshkol_prng_random", module.get());
            function_table["eshkol_prng_random"] = rnd_fn;
        }
        Value* result = builder->CreateCall(rnd_fn, {state_ptr});
        return packDoubleToTaggedValue(result);
    }

Value* EshkolLLVMCodeGen::codegenPrngRandomInteger(const eshkol_operations_t* op) {
        if (op->call_op.num_vars != 2) {
            eshkol_arity_error_current("prng-random-integer requires exactly 2 arguments (prng n)");
            return nullptr;
        }
        TypedValue tv_p = codegenTypedAST(&op->call_op.variables[0]);
        TypedValue tv_n = codegenTypedAST(&op->call_op.variables[1]);
        if (!tv_p.llvm_value || !tv_n.llvm_value) return nullptr;
        Value* tagged = ensureTaggedValue(tv_p.llvm_value);
        Value* ptr_int = unpackInt64FromTaggedValue(tagged);
        Value* state_ptr = builder->CreateIntToPtr(ptr_int, builder->getPtrTy());
        Value* n = safeExtractInt64(tv_n.llvm_value);

        Function* ri_fn = function_table["eshkol_prng_random_integer"];
        if (!ri_fn) {
            FunctionType* ft = FunctionType::get(int64_type,
                                                 {builder->getPtrTy(), int64_type},
                                                 false);
            ri_fn = Function::Create(ft, GlobalValue::ExternalLinkage,
                                     "eshkol_prng_random_integer", module.get());
            function_table["eshkol_prng_random_integer"] = ri_fn;
        }
        Value* result = builder->CreateCall(ri_fn, {state_ptr, n});
        return packInt64ToTaggedValue(result);
    }

Value* EshkolLLVMCodeGen::codegenQuantumRandom(const eshkol_operations_t* op) {
        Function* qrng_double_func = function_table["eshkol_qrng_double"];
        if (!qrng_double_func) {
            eshkol_error("eshkol_qrng_double function not found");
            return nullptr;
        }
        Value* random_val = builder->CreateCall(qrng_double_func, {});
        return packDoubleToTaggedValue(random_val);
    }

Value* EshkolLLVMCodeGen::codegenVqeEnergyPrimitive(const eshkol_operations_t* op) {
        if (!op || op->call_op.num_vars != 2) {
            eshkol_arity_error_current("vqe-energy requires exactly a Hamiltonian and parameter vector");
            return nullptr;
        }

        Value* ham = ensureTaggedValue(codegenAST(&op->call_op.variables[0]));
        Value* params = ensureTaggedValue(codegenAST(&op->call_op.variables[1]));
        if (!ham || !params) return nullptr;

        Value* handle = unpackInt64FromTaggedValue(ham);
        Value* params_slot = builder->CreateAlloca(tagged_value_type, nullptr,
                                                   "vqe_energy_params");
        builder->CreateStore(params, params_slot);

        FunctionCallee plain_energy = module->getOrInsertFunction(
            "eshkol_vqe_energy_from_tagged",
            FunctionType::get(double_type, {int64_type, builder->getPtrTy()}, false));
        FunctionCallee ad_prepare = module->getOrInsertFunction(
            "eshkol_vqe_ad_prepare",
            FunctionType::get(builder->getPtrTy(), {int64_type, builder->getPtrTy()}, false));
        FunctionCallee prepared_energy = module->getOrInsertFunction(
            "eshkol_vqe_ad_prepared_energy",
            FunctionType::get(double_type, {builder->getPtrTy()}, false));
        FunctionCallee prepared_inputs = module->getOrInsertFunction(
            "eshkol_vqe_ad_prepared_inputs",
            FunctionType::get(builder->getPtrTy(), {builder->getPtrTy()}, false));
        FunctionCallee prepared_count = module->getOrInsertFunction(
            "eshkol_vqe_ad_prepared_input_count",
            FunctionType::get(int64_type, {builder->getPtrTy()}, false));
        FunctionCallee prepared_vjp = module->getOrInsertFunction(
            "eshkol_vqe_ad_prepared_vjp",
            FunctionType::get(builder->getPtrTy(), {builder->getPtrTy()}, false));

        Function* current_func = builder->GetInsertBlock()->getParent();
        BasicBlock* non_ad_block = BasicBlock::Create(*context, "vqe_energy_plain", current_func);
        BasicBlock* ad_block = BasicBlock::Create(*context, "vqe_energy_ad", current_func);
        BasicBlock* ad_ready_block = BasicBlock::Create(*context, "vqe_energy_ad_ready", current_func);
        BasicBlock* ad_fail_block = BasicBlock::Create(*context, "vqe_energy_ad_fail", current_func);
        BasicBlock* done_block = BasicBlock::Create(*context, "vqe_energy_done", current_func);

        Value* in_ad_mode = builder->CreateLoad(int1_type, ctx_->adModeActive());
        builder->CreateCondBr(in_ad_mode, ad_block, non_ad_block);

        builder->SetInsertPoint(non_ad_block);
        Value* plain = builder->CreateCall(plain_energy, {handle, params_slot});
        Value* plain_tagged = packDoubleToTaggedValue(plain);
        builder->CreateBr(done_block);
        BasicBlock* non_ad_exit = builder->GetInsertBlock();

        builder->SetInsertPoint(ad_block);
        Value* prepared = builder->CreateCall(ad_prepare, {handle, params_slot});
        Value* prep_ok = builder->CreateICmpNE(
            prepared, ConstantPointerNull::get(builder->getPtrTy()));
        builder->CreateCondBr(prep_ok, ad_ready_block, ad_fail_block);

        builder->SetInsertPoint(ad_ready_block);
        Value* energy = builder->CreateCall(prepared_energy, {prepared});
        Value* inputs = builder->CreateCall(prepared_inputs, {prepared});
        Value* count = builder->CreateCall(prepared_count, {prepared});
        Value* vjp = builder->CreateCall(prepared_vjp, {prepared});
        Value* custom_node = autodiff_->recordADNodeCustom(energy, inputs, count, vjp);
        if (!custom_node) {
            eshkol_error("vqe-energy: could not record custom AD node");
            return nullptr;
        }
        Value* ad_tagged = packPtrToTaggedValue(custom_node, ESHKOL_VALUE_CALLABLE);
        builder->CreateBr(done_block);
        BasicBlock* ad_ready_exit = builder->GetInsertBlock();

        builder->SetInsertPoint(ad_fail_block);
        Value* failed_tagged = packDoubleToTaggedValue(ConstantFP::getNaN(double_type));
        builder->CreateBr(done_block);
        BasicBlock* ad_fail_exit = builder->GetInsertBlock();

        builder->SetInsertPoint(done_block);
        PHINode* result = builder->CreatePHI(tagged_value_type, 3, "vqe_energy_result");
        result->addIncoming(plain_tagged, non_ad_exit);
        result->addIncoming(ad_tagged, ad_ready_exit);
        result->addIncoming(failed_tagged, ad_fail_exit);
        return result;
    }

Value* EshkolLLVMCodeGen::quantumRandomBound(Value* value) {
    if (!value) return nullptr;
    if (value->getType()->isIntegerTy())
        return builder->CreateSExtOrTrunc(value, int64_type);
    const bool tagged = value->getType() == tagged_value_type;
    Value* number = tagged ? extractDoubleFromTagged(value) : value;
    if (!number || number->getType() != double_type) return nullptr;
    Type* conversion_types[] = {int64_type, double_type};
    Function* truncate = ESHKOL_GET_INTRINSIC(module.get(), Intrinsic::fptosi_sat, conversion_types);
    Value* converted = builder->CreateCall(truncate, {number});
    if (!tagged) return converted;
    // Exact integer arguments retain their low bits above 2^53.
    Value* tag = getBaseType(getTaggedValueType(value));
    Value* is_integer = builder->CreateICmpEQ(tag, ConstantInt::get(int8_type, ESHKOL_VALUE_INT64));
    return builder->CreateSelect(is_integer, unpackInt64FromTaggedValue(value), converted);
}

Value* EshkolLLVMCodeGen::codegenQuantumRandomInt(const eshkol_operations_t* op) {
    if (op->call_op.num_vars != 1) {
        eshkol_arity_error_current("quantum-random-int requires exactly 1 argument (bound)");
        return nullptr;
    }
    Value* bound = quantumRandomBound(codegenTypedAST(&op->call_op.variables[0]).llvm_value);
    Function* range = function_table["eshkol_qrng_range"];
    if (!bound || !range) return nullptr;
    Value* one = ConstantInt::get(int64_type, 1);
    Value* positive = builder->CreateSelect(builder->CreateICmpSGT(bound, one), bound, one);
    return builder->CreateCall(range, {ConstantInt::get(int64_type, 0), builder->CreateSub(positive, one)});
}

Value* EshkolLLVMCodeGen::codegenQuantumRandomRange(const eshkol_operations_t* op) {
    if (op->call_op.num_vars != 2) {
        eshkol_arity_error_current("quantum-random-range requires exactly 2 arguments (min max)");
        return nullptr;
    }
    Value* lower = quantumRandomBound(codegenTypedAST(&op->call_op.variables[0]).llvm_value);
    Value* upper = quantumRandomBound(codegenTypedAST(&op->call_op.variables[1]).llvm_value);
    Function* range = function_table["eshkol_qrng_range"];
    if (!lower || !upper || !range) return nullptr;
    return builder->CreateCall(range, {lower, upper});
}

Value* EshkolLLVMCodeGen::createComplexNumber(Value* real_val, Value* imag_val) {
        // Allocate complex struct on stack
        Value* complex_ptr = builder->CreateAlloca(ctx_->complexNumberType(), nullptr, "complex_alloca");

        // Store real component (field 0)
        Value* real_ptr = builder->CreateStructGEP(ctx_->complexNumberType(), complex_ptr,
            0, "real_ptr");
        builder->CreateStore(real_val, real_ptr);

        // Store imaginary component (field 1)
        Value* imag_ptr = builder->CreateStructGEP(ctx_->complexNumberType(), complex_ptr,
            1, "imag_ptr");
        builder->CreateStore(imag_val, imag_ptr);

        // Load the struct
        return builder->CreateLoad(ctx_->complexNumberType(), complex_ptr, "complex");
    }

Value* EshkolLLVMCodeGen::packComplexToTagged(Value* complex_struct) {
        // Get the calling thread's allocation arena.
        FunctionType* arena_type = FunctionType::get(ptr_type, {}, false);
        FunctionCallee arena_accessor = module->getOrInsertFunction(
            "eshkol_current_arena", arena_type);
        Value* arena_ptr = builder->CreateCall(arena_accessor, {}, "arena");

        // Use the shared user-number layout descriptor for both allocation
        // and region evacuation; this payload has no object-header width.
        Value* size = sizeConst(eshkol_ad_payload_size(ESHKOL_AD_PAYLOAD_USER_NUMBER));
        Function* alloc_func = function_table["arena_allocate"];
        Value* complex_heap_ptr = builder->CreateCall(alloc_func, {arena_ptr, size}, "complex_ptr");

        // Store complex struct to heap
        builder->CreateStore(complex_struct, complex_heap_ptr);

        // Pack as tagged value with COMPLEX type
        Value* ptr_int = builder->CreatePtrToInt(complex_heap_ptr, int64_type);

        // Build tagged value struct
        Value* tagged = UndefValue::get(tagged_value_type);
        tagged = builder->CreateInsertValue(tagged, ConstantInt::get(int8_type, ESHKOL_VALUE_COMPLEX), {0});
        tagged = builder->CreateInsertValue(tagged, ConstantInt::get(int8_type, ESHKOL_VALUE_INEXACT_FLAG), {1});
        tagged = builder->CreateInsertValue(tagged, ConstantInt::get(int16_type, 0), {2});
        tagged = builder->CreateInsertValue(tagged, ConstantInt::get(int32_type, 0), {3});
        tagged = builder->CreateInsertValue(tagged, ptr_int, {4});

        return tagged;
    }

Value* EshkolLLVMCodeGen::unpackComplexFromTagged(Value* tagged_val) {
        Value* ptr_int = builder->CreateExtractValue(tagged_val, {4}, "complex_ptr_int");
        Value* ptr = builder->CreateIntToPtr(ptr_int, ptr_type, "complex_ptr");
        return builder->CreateLoad(ctx_->complexNumberType(), ptr, "complex");
    }

Value* EshkolLLVMCodeGen::getComplexReal(Value* complex_struct) {
        return builder->CreateExtractValue(complex_struct, {0}, "real");
    }

Value* EshkolLLVMCodeGen::getComplexImag(Value* complex_struct) {
        return builder->CreateExtractValue(complex_struct, {1}, "imag");
    }

Value* EshkolLLVMCodeGen::codegenI128Runtime(const eshkol_operations_t* op, const char* fn_name,
                              int expected_args, bool needs_arena,
                              bool has_op, int op_code) {
        if ((int)op->call_op.num_vars != expected_args) {
            eshkol_error("%s: wrong number of arguments", fn_name);
            return nullptr;
        }

        Function* parent = builder->GetInsertBlock()->getParent();
        IRBuilder<> entry_builder(&parent->getEntryBlock(),
                                  parent->getEntryBlock().begin());

        // Evaluate each argument to a tagged value and spill to an entry alloca.
        std::vector<Value*> arg_allocas;
        arg_allocas.reserve(expected_args);
        for (int i = 0; i < expected_args; i++) {
            Value* tv = codegenAST(&op->call_op.variables[i]);
            if (!tv) return nullptr;
            // codegenAST returns a RAW i64/double for primitive literals (e.g. a
            // fixnum arg or a shift count) and a tagged struct for everything
            // else; box the raw form so the runtime always sees a full 16-byte
            // tagged value (opaque pointers no longer catch the mismatch).
            tv = ensureTaggedValue(tv);
            Value* slot = entry_builder.CreateAlloca(tagged_value_type, nullptr, "i128_arg");
            builder->CreateStore(tv, slot);
            arg_allocas.push_back(slot);
        }
        Value* result_alloca = entry_builder.CreateAlloca(tagged_value_type, nullptr, "i128_res");

        Type* ptr_ty = PointerType::getUnqual(*context);
        std::vector<Type*>  param_types;
        std::vector<Value*> call_args;
        if (needs_arena) {
            Value* arena_ptr = getArenaPtr();
            param_types.push_back(ptr_ty);
            call_args.push_back(arena_ptr);
        }
        for (Value* slot : arg_allocas) {
            param_types.push_back(ptr_ty);
            call_args.push_back(slot);
        }
        if (has_op) {
            param_types.push_back(int32_type);
            call_args.push_back(ConstantInt::get(int32_type, op_code));
        }
        param_types.push_back(ptr_ty);            // result*
        call_args.push_back(result_alloca);

        FunctionType* ft = FunctionType::get(Type::getVoidTy(*context), param_types, false);
        auto* callee = module->getOrInsertFunction(fn_name, ft).getCallee();
        builder->CreateCall(ft, callee, call_args);
        return builder->CreateLoad(tagged_value_type, result_alloca, "i128_result");
    }

void EshkolLLVMCodeGen::guardComplexAwayFromOrigin(Value* re, Value* im, const char* who) {
        Function* fn = builder->GetInsertBlock()->getParent();
        BasicBlock* at_origin = BasicBlock::Create(*context, "cplx_at_origin", fn);
        BasicBlock* away = BasicBlock::Create(*context, "cplx_away_from_origin", fn);
        Value* zero = ConstantFP::get(double_type, 0.0);
        Value* is_origin = builder->CreateAnd(
            builder->CreateFCmpOEQ(arith_->extractAsDouble(re), zero),
            builder->CreateFCmpOEQ(arith_->extractAsDouble(im), zero));
        builder->CreateCondBr(is_origin, at_origin, away);
        builder->SetInsertPoint(at_origin);
        ctx_->emitRaise((std::string(who) +
            ": not differentiable at 0+0i (the magnitude and the angle of a complex "
            "number have no derivative at the origin)").c_str());
        builder->SetInsertPoint(away);
    }

Value* EshkolLLVMCodeGen::carrierNegate(Value* v) {
        return arith_->sub(packDoubleToTaggedValue(ConstantFP::get(double_type, 0.0)), v);
    }

Value* EshkolLLVMCodeGen::carrierMagnitude(Value* re, Value* im) {
        guardComplexAwayFromOrigin(re, im, "magnitude");
        return codegenMathFunctionOnTagged(
            arith_->add(arith_->mul(re, re), arith_->mul(im, im)), "sqrt", /*operand_is_real=*/true);
    }

Value* EshkolLLVMCodeGen::carrierAngle(Value* re, Value* im) {
        guardComplexAwayFromOrigin(re, im, "angle");
        return codegenBinaryMathFunctionOnTagged(im, re, "atan2");
    }

Value* EshkolLLVMCodeGen::complexUnaryWithCarriers(Value* z_tagged, ComplexUnaryKind kind,
                                    const std::function<Value*()>& plain) {
        Function* fn = builder->GetInsertBlock()->getParent();
        BasicBlock* carrier_cplx = BasicBlock::Create(*context, "cplx_unary_carrier", fn);
        BasicBlock* check_real = BasicBlock::Create(*context, "cplx_unary_check_real", fn);
        BasicBlock* plain_bb = BasicBlock::Create(*context, "cplx_unary_plain", fn);
        BasicBlock* join = BasicBlock::Create(*context, "cplx_unary_join", fn);
        std::vector<std::pair<Value*, BasicBlock*>> results;

        builder->CreateCondBr(complex_->isCarrierComplex(z_tagged), carrier_cplx, check_real);

        builder->SetInsertPoint(carrier_cplx);
        {
            Value* re = complex_->componentTagged(z_tagged, false);
            Value* im = complex_->componentTagged(z_tagged, true);
            Value* r = nullptr;
            switch (kind) {
                case CPX_REAL_PART: r = re; break;
                case CPX_IMAG_PART: r = im; break;
                case CPX_MAGNITUDE: r = carrierMagnitude(re, im); break;
                case CPX_ANGLE:     r = carrierAngle(re, im); break;
                case CPX_CONJUGATE: r = arith_->makeRectangular(re, carrierNegate(im)); break;
            }
            results.push_back({r, builder->GetInsertBlock()});
            builder->CreateBr(join);
        }

        // A real carrier: real-part and conjugate are the identity, magnitude is
        // the absolute value. Its imaginary part and its angle are constants.
        builder->SetInsertPoint(check_real);
        if (kind == CPX_REAL_PART || kind == CPX_CONJUGATE || kind == CPX_MAGNITUDE) {
            BasicBlock* carrier_real = BasicBlock::Create(*context, "cplx_unary_real_carrier", fn);
            Value* is_cplx = builder->CreateICmpEQ(getBaseType(getTaggedValueType(z_tagged)),
                ConstantInt::get(int8_type, ESHKOL_VALUE_COMPLEX));
            Value* real_carrier = builder->CreateAnd(builder->CreateNot(is_cplx),
                                                     arith_->isDerivativeCarrier(z_tagged));
            builder->CreateCondBr(real_carrier, carrier_real, plain_bb);
            builder->SetInsertPoint(carrier_real);
            Value* r = (kind == CPX_MAGNITUDE) ? arith_->abs(z_tagged) : z_tagged;
            results.push_back({r, builder->GetInsertBlock()});
            builder->CreateBr(join);
        } else {
            builder->CreateBr(plain_bb);
        }

        builder->SetInsertPoint(plain_bb);
        Value* plain_result = plain();
        if (!plain_result) return nullptr;
        plain_result = ensureTaggedValue(plain_result);
        results.push_back({plain_result, builder->GetInsertBlock()});
        builder->CreateBr(join);

        builder->SetInsertPoint(join);
        PHINode* out = builder->CreatePHI(tagged_value_type, (unsigned)results.size(), "cplx_unary");
        for (auto& r : results) out->addIncoming(r.first, r.second);
        return out;
    }

Value* EshkolLLVMCodeGen::cpxDouble(double v) { return packDoubleToTaggedValue(ConstantFP::get(double_type, v)); }

Value* EshkolLLVMCodeGen::cpxExact(int64_t v) { return packInt64ToTaggedValue(ConstantInt::get(int64_type, v), true); }

EshkolLLVMCodeGen::CPair EshkolLLVMCodeGen::cpxOf(Value* z) { return {arith_->complexComponent(z, false), arith_->complexComponent(z, true)}; }

Value* EshkolLLVMCodeGen::cpxPack(const CPair& p) { return arith_->makeRectangular(p.re, p.im); }

Value* EshkolLLVMCodeGen::cpxReal(Value* v, const char* name) { return codegenMathFunctionOnTagged(v, name, /*operand_is_real=*/true); }

EshkolLLVMCodeGen::CPair EshkolLLVMCodeGen::cpxAdd(const CPair& a, const CPair& b) { return {arith_->add(a.re, b.re), arith_->add(a.im, b.im)}; }

EshkolLLVMCodeGen::CPair EshkolLLVMCodeGen::cpxSub(const CPair& a, const CPair& b) { return {arith_->sub(a.re, b.re), arith_->sub(a.im, b.im)}; }

EshkolLLVMCodeGen::CPair EshkolLLVMCodeGen::cpxMul(const CPair& a, const CPair& b) {
        return {arith_->sub(arith_->mul(a.re, b.re), arith_->mul(a.im, b.im)),
                arith_->add(arith_->mul(a.re, b.im), arith_->mul(a.im, b.re))};
    }

EshkolLLVMCodeGen::CPair EshkolLLVMCodeGen::cpxDiv(const CPair& a, const CPair& b) {
        Value* den = arith_->add(arith_->mul(b.re, b.re), arith_->mul(b.im, b.im));
        return {arith_->div(arith_->add(arith_->mul(a.re, b.re), arith_->mul(a.im, b.im)), den),
                arith_->div(arith_->sub(arith_->mul(a.im, b.re), arith_->mul(a.re, b.im)), den)};
    }

EshkolLLVMCodeGen::CPair EshkolLLVMCodeGen::cpxScale(const CPair& a, Value* k) { return {arith_->mul(a.re, k), arith_->mul(a.im, k)}; }

EshkolLLVMCodeGen::CPair EshkolLLVMCodeGen::cpxMulI(const CPair& a) { return {carrierNegate(a.im), a.re}; }

EshkolLLVMCodeGen::CPair EshkolLLVMCodeGen::cpxDivI(const CPair& a) { return {a.im, carrierNegate(a.re)}; }

EshkolLLVMCodeGen::CPair EshkolLLVMCodeGen::cpxConst(int64_t re) { return {cpxExact(re), cpxExact(0)}; }

EshkolLLVMCodeGen::CPair EshkolLLVMCodeGen::cpxExp(const CPair& a) {
        Value* e = cpxReal(a.re, "exp");
        return {arith_->mul(e, cpxReal(a.im, "cos")), arith_->mul(e, cpxReal(a.im, "sin"))};
    }

EshkolLLVMCodeGen::CPair EshkolLLVMCodeGen::cpxLog(const CPair& a) {
        return {cpxReal(carrierMagnitude(a.re, a.im), "log"), carrierAngle(a.re, a.im)};
    }

EshkolLLVMCodeGen::CPair EshkolLLVMCodeGen::cpxSqrt(const CPair& a) {
        Value* m = cpxReal(carrierMagnitude(a.re, a.im), "sqrt");
        Value* half = arith_->mul(carrierAngle(a.re, a.im), cpxDouble(0.5));
        return {arith_->mul(m, cpxReal(half, "cos")), arith_->mul(m, cpxReal(half, "sin"))};
    }

EshkolLLVMCodeGen::CPair EshkolLLVMCodeGen::cpxSin(const CPair& a) {
        return {arith_->mul(cpxReal(a.re, "sin"), cpxReal(a.im, "cosh")),
                arith_->mul(cpxReal(a.re, "cos"), cpxReal(a.im, "sinh"))};
    }

EshkolLLVMCodeGen::CPair EshkolLLVMCodeGen::cpxCos(const CPair& a) {
        return {arith_->mul(cpxReal(a.re, "cos"), cpxReal(a.im, "cosh")),
                carrierNegate(arith_->mul(cpxReal(a.re, "sin"), cpxReal(a.im, "sinh")))};
    }

EshkolLLVMCodeGen::CPair EshkolLLVMCodeGen::cpxSinh(const CPair& a) {
        return {arith_->mul(cpxReal(a.re, "sinh"), cpxReal(a.im, "cos")),
                arith_->mul(cpxReal(a.re, "cosh"), cpxReal(a.im, "sin"))};
    }

EshkolLLVMCodeGen::CPair EshkolLLVMCodeGen::cpxCosh(const CPair& a) {
        return {arith_->mul(cpxReal(a.re, "cosh"), cpxReal(a.im, "cos")),
                arith_->mul(cpxReal(a.re, "sinh"), cpxReal(a.im, "sin"))};
    }

EshkolLLVMCodeGen::CPair EshkolLLVMCodeGen::cpxAsin(const CPair& z) {            // -i log(iz + sqrt(1 - z^2))
        CPair root = cpxSqrt(cpxSub(cpxConst(1), cpxMul(z, z)));
        return cpxDivI(cpxLog(cpxAdd(cpxMulI(z), root)));
    }

Value* EshkolLLVMCodeGen::complexCarrierMath(Value* z_tagged, const std::string& func_name) {
        CPair z = cpxOf(z_tagged);
        auto scaled_log = [&](double base_ln) { return cpxScale(cpxLog(z), cpxDouble(1.0 / base_ln)); };
        if (func_name == "exp")   return cpxPack(cpxExp(z));
        if (func_name == "exp2")  return cpxPack(cpxExp(cpxScale(z, cpxDouble(0.69314718055994530942))));
        if (func_name == "log")   return cpxPack(cpxLog(z));
        if (func_name == "log2")  return cpxPack(scaled_log(0.69314718055994530942));
        if (func_name == "log10") return cpxPack(scaled_log(2.30258509299404568402));
        if (func_name == "sqrt")  return cpxPack(cpxSqrt(z));
        if (func_name == "sin")   return cpxPack(cpxSin(z));
        if (func_name == "cos")   return cpxPack(cpxCos(z));
        if (func_name == "tan")   return cpxPack(cpxDiv(cpxSin(z), cpxCos(z)));
        if (func_name == "sinh")  return cpxPack(cpxSinh(z));
        if (func_name == "cosh")  return cpxPack(cpxCosh(z));
        if (func_name == "tanh")  return cpxPack(cpxDiv(cpxSinh(z), cpxCosh(z)));
        if (func_name == "asin")  return cpxPack(cpxAsin(z));
        if (func_name == "acos") {                                   // pi/2 - asin z
            CPair s = cpxAsin(z);
            return cpxPack({arith_->sub(cpxDouble(1.57079632679489661923), s.re), carrierNegate(s.im)});
        }
        if (func_name == "atan") {                                   // (i/2)(log(1 - iz) - log(1 + iz))
            CPair iz = cpxMulI(z);
            CPair lo = cpxLog(cpxSub(cpxConst(1), iz));
            CPair hi = cpxLog(cpxAdd(cpxConst(1), iz));
            return cpxPack(cpxScale(cpxMulI(cpxSub(lo, hi)), cpxDouble(0.5)));
        }
        if (func_name == "asinh") {                                  // log(z + sqrt(z^2 + 1))
            return cpxPack(cpxLog(cpxAdd(z, cpxSqrt(cpxAdd(cpxMul(z, z), cpxConst(1))))));
        }
        if (func_name == "acosh") {                                  // log(z + sqrt(z+1) sqrt(z-1))
            CPair rp = cpxSqrt(cpxAdd(z, cpxConst(1)));
            CPair rm = cpxSqrt(cpxSub(z, cpxConst(1)));
            return cpxPack(cpxLog(cpxAdd(z, cpxMul(rp, rm))));
        }
        if (func_name == "atanh") {                                  // (log(1 + z) - log(1 - z)) / 2
            CPair hi = cpxLog(cpxAdd(cpxConst(1), z));
            CPair lo = cpxLog(cpxSub(cpxConst(1), z));
            return cpxPack(cpxScale(cpxSub(hi, lo), cpxDouble(0.5)));
        }
        return nullptr;
    }

Value* EshkolLLVMCodeGen::complexCarrierPow(Value* base, Value* expo) {
        Function* fn = builder->GetInsertBlock()->getParent();
        BasicBlock* int_bb = BasicBlock::Create(*context, "cpow_int", fn);
        BasicBlock* gen_bb = BasicBlock::Create(*context, "cpow_general", fn);
        BasicBlock* join_bb = BasicBlock::Create(*context, "cpow_join", fn);
        Value* is_int = builder->CreateICmpEQ(getBaseType(getTaggedValueType(expo)),
            ConstantInt::get(int8_type, ESHKOL_VALUE_INT64));
        builder->CreateCondBr(is_int, int_bb, gen_bb);

        // exact integer exponent
        builder->SetInsertPoint(int_bb);
        CPair a = cpxOf(base);
        Value* n = unpackInt64FromTaggedValue(expo);
        Value* neg = builder->CreateICmpSLT(n, ConstantInt::get(int64_type, 0));
        Value* m0 = builder->CreateSelect(neg, builder->CreateNeg(n), n);
        CPair one = cpxConst(1);
        BasicBlock* pre = builder->GetInsertBlock();
        BasicBlock* head = BasicBlock::Create(*context, "cpow_head", fn);
        BasicBlock* body = BasicBlock::Create(*context, "cpow_body", fn);
        BasicBlock* take = BasicBlock::Create(*context, "cpow_take", fn);
        BasicBlock* next = BasicBlock::Create(*context, "cpow_next", fn);
        BasicBlock* done = BasicBlock::Create(*context, "cpow_done", fn);
        builder->CreateBr(head);
        builder->SetInsertPoint(head);
        PHINode* m = builder->CreatePHI(int64_type, 2, "cpow_m");
        PHINode* acc_re = builder->CreatePHI(tagged_value_type, 2, "cpow_acc_re");
        PHINode* acc_im = builder->CreatePHI(tagged_value_type, 2, "cpow_acc_im");
        PHINode* b_re = builder->CreatePHI(tagged_value_type, 2, "cpow_b_re");
        PHINode* b_im = builder->CreatePHI(tagged_value_type, 2, "cpow_b_im");
        m->addIncoming(m0, pre);
        acc_re->addIncoming(one.re, pre);
        acc_im->addIncoming(one.im, pre);
        b_re->addIncoming(a.re, pre);
        b_im->addIncoming(a.im, pre);
        builder->CreateCondBr(builder->CreateICmpNE(m, ConstantInt::get(int64_type, 0)), body, done);

        builder->SetInsertPoint(body);
        Value* bit = builder->CreateICmpNE(builder->CreateAnd(m, ConstantInt::get(int64_type, 1)),
                                           ConstantInt::get(int64_type, 0));
        BasicBlock* body_exit = builder->GetInsertBlock();
        builder->CreateCondBr(bit, take, next);
        builder->SetInsertPoint(take);
        CPair taken = cpxMul({acc_re, acc_im}, {b_re, b_im});
        BasicBlock* take_exit = builder->GetInsertBlock();
        builder->CreateBr(next);
        builder->SetInsertPoint(next);
        PHINode* nacc_re = builder->CreatePHI(tagged_value_type, 2, "cpow_nacc_re");
        PHINode* nacc_im = builder->CreatePHI(tagged_value_type, 2, "cpow_nacc_im");
        nacc_re->addIncoming(taken.re, take_exit);
        nacc_re->addIncoming(acc_re, body_exit);
        nacc_im->addIncoming(taken.im, take_exit);
        nacc_im->addIncoming(acc_im, body_exit);
        Value* m_next = builder->CreateLShr(m, ConstantInt::get(int64_type, 1));
        CPair sq = cpxMul({b_re, b_im}, {b_re, b_im});
        BasicBlock* next_exit = builder->GetInsertBlock();
        m->addIncoming(m_next, next_exit);
        acc_re->addIncoming(nacc_re, next_exit);
        acc_im->addIncoming(nacc_im, next_exit);
        b_re->addIncoming(sq.re, next_exit);
        b_im->addIncoming(sq.im, next_exit);
        builder->CreateBr(head);

        builder->SetInsertPoint(done);
        CPair pos = {acc_re, acc_im};
        BasicBlock* recip_bb = BasicBlock::Create(*context, "cpow_recip", fn);
        BasicBlock* int_join = BasicBlock::Create(*context, "cpow_int_join", fn);
        BasicBlock* done_exit = builder->GetInsertBlock();
        builder->CreateCondBr(neg, recip_bb, int_join);
        builder->SetInsertPoint(recip_bb);
        CPair inv = cpxDiv(one, pos);
        BasicBlock* recip_exit = builder->GetInsertBlock();
        builder->CreateBr(int_join);
        builder->SetInsertPoint(int_join);
        PHINode* ir = builder->CreatePHI(tagged_value_type, 2, "cpow_int_re");
        PHINode* ii = builder->CreatePHI(tagged_value_type, 2, "cpow_int_im");
        ir->addIncoming(inv.re, recip_exit);
        ir->addIncoming(pos.re, done_exit);
        ii->addIncoming(inv.im, recip_exit);
        ii->addIncoming(pos.im, done_exit);
        Value* int_res = cpxPack({ir, ii});
        BasicBlock* int_exit = builder->GetInsertBlock();
        builder->CreateBr(join_bb);

        // any other exponent: exp(b log a)
        builder->SetInsertPoint(gen_bb);
        Value* gen_res = cpxPack(cpxExp(cpxMul(cpxOf(expo), cpxLog(cpxOf(base)))));
        BasicBlock* gen_exit = builder->GetInsertBlock();
        builder->CreateBr(join_bb);

        builder->SetInsertPoint(join_bb);
        PHINode* out = builder->CreatePHI(tagged_value_type, 2, "cpow");
        out->addIncoming(int_res, int_exit);
        out->addIncoming(gen_res, gen_exit);
        return out;
    }

Value* EshkolLLVMCodeGen::codegenMakeRectangular(const eshkol_operations_t* op) {
        if (op->call_op.num_vars != 2) {
            eshkol_arity_error_current("make-rectangular requires exactly 2 arguments");
            return nullptr;
        }

        Value* real_tagged = codegenAST(&op->call_op.variables[0]);
        Value* imag_tagged = codegenAST(&op->call_op.variables[1]);
        if (!real_tagged || !imag_tagged) return nullptr;

        // A component that carries a derivative is kept; see ADR-0025. This used
        // to take the primal of each argument, so a derivative entering a
        // complex number was dropped here and came back as 0 (SW-180).
        return arith_->makeRectangular(real_tagged, imag_tagged);
    }

Value* EshkolLLVMCodeGen::codegenMakePolar(const eshkol_operations_t* op) {
        if (op->call_op.num_vars != 2) {
            eshkol_arity_error_current("make-polar requires exactly 2 arguments");
            return nullptr;
        }

        Value* mag_tagged = codegenAST(&op->call_op.variables[0]);
        Value* ang_tagged = codegenAST(&op->call_op.variables[1]);
        if (!mag_tagged || !ang_tagged) return nullptr;

        // r cis(theta) = (r cos theta, r sin theta). With a derivative carrier
        // in either argument the formula is evaluated on the carriers (ADR-0025).
        mag_tagged = ensureTaggedValue(mag_tagged);
        ang_tagged = ensureTaggedValue(ang_tagged);
        {
            Function* polar_fn = builder->GetInsertBlock()->getParent();
            BasicBlock* polar_carrier = BasicBlock::Create(*context, "mkpolar_carrier", polar_fn);
            BasicBlock* polar_plain = BasicBlock::Create(*context, "mkpolar_plain", polar_fn);
            BasicBlock* polar_join = BasicBlock::Create(*context, "mkpolar_join", polar_fn);
            builder->CreateCondBr(builder->CreateOr(arith_->isDerivativeCarrier(mag_tagged),
                                                    arith_->isDerivativeCarrier(ang_tagged)),
                                  polar_carrier, polar_plain);
            builder->SetInsertPoint(polar_carrier);
            Value* carrier_z = arith_->makeRectangular(
                arith_->mul(mag_tagged, codegenMathFunctionOnTagged(ang_tagged, "cos", /*operand_is_real=*/true)),
                arith_->mul(mag_tagged, codegenMathFunctionOnTagged(ang_tagged, "sin", /*operand_is_real=*/true)));
            BasicBlock* polar_carrier_exit = builder->GetInsertBlock();
            builder->CreateBr(polar_join);

            builder->SetInsertPoint(polar_plain);
            Value* plain_z = [&]() -> Value* {

        Value* mag = extractDoubleFromTagged(mag_tagged);
        Value* ang = extractDoubleFromTagged(ang_tagged);

        // real = mag * cos(angle), imag = mag * sin(angle)
        Function* cos_fn = ESHKOL_GET_INTRINSIC(module.get(), Intrinsic::cos, {double_type});
        Function* sin_fn = ESHKOL_GET_INTRINSIC(module.get(), Intrinsic::sin, {double_type});

        Value* cos_ang = builder->CreateCall(cos_fn, {ang}, "cos_ang");
        Value* sin_ang = builder->CreateCall(sin_fn, {ang}, "sin_ang");

        Value* real_val = builder->CreateFMul(mag, cos_ang, "polar_real");
        Value* imag_val = builder->CreateFMul(mag, sin_ang, "polar_imag");

        Value* complex_struct = createComplexNumber(real_val, imag_val);
        return packComplexToTagged(complex_struct);
            }();
            BasicBlock* polar_plain_exit = builder->GetInsertBlock();
            builder->CreateBr(polar_join);

            builder->SetInsertPoint(polar_join);
            PHINode* polar_z = builder->CreatePHI(tagged_value_type, 2, "mkpolar");
            polar_z->addIncoming(carrier_z, polar_carrier_exit);
            polar_z->addIncoming(plain_z, polar_plain_exit);
            return polar_z;
        }
    }

Value* EshkolLLVMCodeGen::codegenRealPart(const eshkol_operations_t* op) {
        if (op->call_op.num_vars != 1) {
            eshkol_arity_error_current("real-part requires exactly 1 argument");
            return nullptr;
        }

        TypedValue z_typed = codegenTypedAST(&op->call_op.variables[0]);
        if (!z_typed.llvm_value) return nullptr;
        Value* z_tagged = typedValueToTaggedValue(z_typed);
        z_tagged = ensureTaggedValue(z_tagged);
        return complexUnaryWithCarriers(z_tagged, CPX_REAL_PART, [&]() -> Value* {

        // Check if it's a complex number or just a real
        Value* type_tag = builder->CreateExtractValue(z_tagged, {0}, "type");
        Value* is_complex = builder->CreateICmpEQ(type_tag,
            ConstantInt::get(int8_type, ESHKOL_VALUE_COMPLEX), "is_complex");

        Function* current_func = builder->GetInsertBlock()->getParent();
        BasicBlock* complex_bb = BasicBlock::Create(*context, "real_complex", current_func);
        BasicBlock* real_bb = BasicBlock::Create(*context, "real_real", current_func);
        BasicBlock* merge_bb = BasicBlock::Create(*context, "real_merge", current_func);

        builder->CreateCondBr(is_complex, complex_bb, real_bb);

        // Complex path: extract real part
        builder->SetInsertPoint(complex_bb);
        Value* complex_struct = unpackComplexFromTagged(z_tagged);
        Value* real_from_complex = getComplexReal(complex_struct);
        builder->CreateBr(merge_bb);

        // Real path: return as-is (real part of real is itself)
        builder->SetInsertPoint(real_bb);
        Value* real_from_real = extractDoubleFromTagged(z_tagged);
        BasicBlock* real_exit_bb = builder->GetInsertBlock();  // capture AFTER extractDoubleFromTagged creates blocks
        builder->CreateBr(merge_bb);

        // Merge
        builder->SetInsertPoint(merge_bb);
        PHINode* real_val = builder->CreatePHI(double_type, 2, "real_result");
        real_val->addIncoming(real_from_complex, complex_bb);
        real_val->addIncoming(real_from_real, real_exit_bb);

        return packDoubleToTaggedValue(real_val);
        });
    }

Value* EshkolLLVMCodeGen::codegenImagPart(const eshkol_operations_t* op) {
        if (op->call_op.num_vars != 1) {
            eshkol_arity_error_current("imag-part requires exactly 1 argument");
            return nullptr;
        }

        TypedValue z_typed = codegenTypedAST(&op->call_op.variables[0]);
        if (!z_typed.llvm_value) return nullptr;
        Value* z_tagged = typedValueToTaggedValue(z_typed);
        z_tagged = ensureTaggedValue(z_tagged);
        return complexUnaryWithCarriers(z_tagged, CPX_IMAG_PART, [&]() -> Value* {

        // Check if it's a complex number or just a real
        Value* type_tag = builder->CreateExtractValue(z_tagged, {0}, "type");
        Value* is_complex = builder->CreateICmpEQ(type_tag,
            ConstantInt::get(int8_type, ESHKOL_VALUE_COMPLEX), "is_complex");

        Function* current_func = builder->GetInsertBlock()->getParent();
        BasicBlock* complex_bb = BasicBlock::Create(*context, "imag_complex", current_func);
        BasicBlock* real_bb = BasicBlock::Create(*context, "imag_real", current_func);
        BasicBlock* merge_bb = BasicBlock::Create(*context, "imag_merge", current_func);

        builder->CreateCondBr(is_complex, complex_bb, real_bb);

        // Complex path: extract imaginary part
        builder->SetInsertPoint(complex_bb);
        Value* complex_struct = unpackComplexFromTagged(z_tagged);
        Value* imag_from_complex = getComplexImag(complex_struct);
        builder->CreateBr(merge_bb);

        // Real path: imaginary part of real is 0
        builder->SetInsertPoint(real_bb);
        Value* zero = ConstantFP::get(double_type, 0.0);
        builder->CreateBr(merge_bb);

        // Merge
        builder->SetInsertPoint(merge_bb);
        PHINode* imag_val = builder->CreatePHI(double_type, 2, "imag_result");
        imag_val->addIncoming(imag_from_complex, complex_bb);
        imag_val->addIncoming(zero, real_bb);

        return packDoubleToTaggedValue(imag_val);
        });
    }

Value* EshkolLLVMCodeGen::codegenMagnitude(const eshkol_operations_t* op) {
        if (op->call_op.num_vars != 1) {
            eshkol_arity_error_current("magnitude requires exactly 1 argument");
            return nullptr;
        }

        Value* z_tagged = codegenAST(&op->call_op.variables[0]);
        if (!z_tagged) return nullptr;
        z_tagged = ensureTaggedValue(z_tagged);
        return complexUnaryWithCarriers(z_tagged, CPX_MAGNITUDE, [&]() -> Value* {

        // Check if complex or real
        Value* type_tag = builder->CreateExtractValue(z_tagged, {0}, "type");
        Value* is_complex = builder->CreateICmpEQ(type_tag,
            ConstantInt::get(int8_type, ESHKOL_VALUE_COMPLEX), "is_complex");

        Function* current_func = builder->GetInsertBlock()->getParent();
        BasicBlock* complex_bb = BasicBlock::Create(*context, "mag_complex", current_func);
        BasicBlock* real_bb = BasicBlock::Create(*context, "mag_real", current_func);
        BasicBlock* merge_bb = BasicBlock::Create(*context, "mag_merge", current_func);

        builder->CreateCondBr(is_complex, complex_bb, real_bb);

        // Complex path: overflow-safe magnitude
        // max(|a|,|b|) * sqrt((a/max)² + (b/max)²)
        builder->SetInsertPoint(complex_bb);
        Value* complex_struct = unpackComplexFromTagged(z_tagged);
        Value* real = getComplexReal(complex_struct);
        Value* imag = getComplexImag(complex_struct);
        Function* fabs_mag_fn = ESHKOL_GET_INTRINSIC(module.get(), Intrinsic::fabs, {double_type});
        Function* sqrt_fn = ESHKOL_GET_INTRINSIC(module.get(), Intrinsic::sqrt, {double_type});
        Function* maxnum_fn = ESHKOL_GET_INTRINSIC(module.get(), Intrinsic::maxnum, {double_type});
        Value* abs_real = builder->CreateCall(fabs_mag_fn, {real}, "abs_real_mag");
        Value* abs_imag = builder->CreateCall(fabs_mag_fn, {imag}, "abs_imag_mag");
        Value* max_ri = builder->CreateCall(maxnum_fn, {abs_real, abs_imag}, "max_ri");
        Value* max_is_zero = builder->CreateFCmpOEQ(max_ri,
            ConstantFP::get(double_type, 0.0), "max_zero");
        Value* r_scaled = builder->CreateFDiv(real, max_ri, "r_scaled");
        Value* i_scaled = builder->CreateFDiv(imag, max_ri, "i_scaled");
        Value* r2 = builder->CreateFMul(r_scaled, r_scaled, "r2");
        Value* i2 = builder->CreateFMul(i_scaled, i_scaled, "i2");
        Value* sum = builder->CreateFAdd(r2, i2, "sum_sq");
        Value* safe_mag = builder->CreateFMul(max_ri,
            builder->CreateCall(sqrt_fn, {sum}, "sqrt_sum"), "safe_mag");
        Value* mag_complex = builder->CreateSelect(max_is_zero,
            ConstantFP::get(double_type, 0.0), safe_mag, "magnitude");
        builder->CreateBr(merge_bb);

        // Real path: abs(real)
        builder->SetInsertPoint(real_bb);
        Value* real_val = extractDoubleFromTagged(z_tagged);
        Function* fabs_fn = ESHKOL_GET_INTRINSIC(module.get(), Intrinsic::fabs, {double_type});
        Value* mag_real = builder->CreateCall(fabs_fn, {real_val}, "abs_real");
        BasicBlock* mag_real_exit_bb = builder->GetInsertBlock();
        builder->CreateBr(merge_bb);

        // Merge
        builder->SetInsertPoint(merge_bb);
        PHINode* mag_val = builder->CreatePHI(double_type, 2, "mag_result");
        mag_val->addIncoming(mag_complex, complex_bb);
        mag_val->addIncoming(mag_real, mag_real_exit_bb);

        return packDoubleToTaggedValue(mag_val);
        });
    }

Value* EshkolLLVMCodeGen::codegenAngle(const eshkol_operations_t* op) {
        if (op->call_op.num_vars != 1) {
            eshkol_arity_error_current("angle requires exactly 1 argument");
            return nullptr;
        }

        Value* z_tagged = codegenAST(&op->call_op.variables[0]);
        if (!z_tagged) return nullptr;
        z_tagged = ensureTaggedValue(z_tagged);
        return complexUnaryWithCarriers(z_tagged, CPX_ANGLE, [&]() -> Value* {

        // Check if complex or real
        Value* type_tag = builder->CreateExtractValue(z_tagged, {0}, "type");
        Value* is_complex = builder->CreateICmpEQ(type_tag,
            ConstantInt::get(int8_type, ESHKOL_VALUE_COMPLEX), "is_complex");

        Function* current_func = builder->GetInsertBlock()->getParent();
        BasicBlock* complex_bb = BasicBlock::Create(*context, "ang_complex", current_func);
        BasicBlock* real_bb = BasicBlock::Create(*context, "ang_real", current_func);
        BasicBlock* merge_bb = BasicBlock::Create(*context, "ang_merge", current_func);

        builder->CreateCondBr(is_complex, complex_bb, real_bb);

        // Complex path: atan2(imag, real)
        builder->SetInsertPoint(complex_bb);
        Value* complex_struct = unpackComplexFromTagged(z_tagged);
        Value* real = getComplexReal(complex_struct);
        Value* imag = getComplexImag(complex_struct);

        // Get or declare atan2
        llvm::Function* atan2_fn = eshkol::libm_codegen::binary(
            *module, "atan2", double_type);
        Value* ang_complex = builder->CreateCall(atan2_fn, {imag, real}, "angle");
        builder->CreateBr(merge_bb);

        // Real path: 0 for positive, pi for negative
        builder->SetInsertPoint(real_bb);
        Value* real_val = extractDoubleFromTagged(z_tagged);
        Value* is_negative = builder->CreateFCmpOLT(real_val, ConstantFP::get(double_type, 0.0));
        Value* ang_real = builder->CreateSelect(is_negative,
            ConstantFP::get(double_type, 3.14159265358979323846), // pi
            ConstantFP::get(double_type, 0.0));
        BasicBlock* ang_real_exit_bb = builder->GetInsertBlock();
        builder->CreateBr(merge_bb);

        // Merge
        builder->SetInsertPoint(merge_bb);
        PHINode* ang_val = builder->CreatePHI(double_type, 2, "ang_result");
        ang_val->addIncoming(ang_complex, complex_bb);
        ang_val->addIncoming(ang_real, ang_real_exit_bb);

        return packDoubleToTaggedValue(ang_val);
        });
    }

Value* EshkolLLVMCodeGen::codegenComplexPredicate(const eshkol_operations_t* op) {
        if (op->call_op.num_vars != 1) {
            eshkol_arity_error_current("complex? requires exactly 1 argument");
            return nullptr;
        }

        TypedValue x_typed = codegenTypedAST(&op->call_op.variables[0]);
        if (!x_typed.llvm_value) return nullptr;

        // R7RS: complex? returns #t for any number (integer, real, complex)
        // since the numeric tower is integer ⊂ rational ⊂ real ⊂ complex —
        // and #f for everything that is not a number.
        //
        // HEAP_PTR is the *consolidated* pointer tag: bignums and rationals
        // share it with strings, symbols, pairs, vectors, hash tables and every
        // other heap object, and are told apart by the header subtype. Accepting
        // the bare tag therefore reported `(complex? "hello")`, `(complex? 'foo)`
        // and `(complex? '(1 2 3))` as #t. Match the numeric-subtype test that
        // `number?` and `real?` already use.
        Value* x_tagged = typedValueToTaggedValue(x_typed);
        Value* type_tag = getBaseType(getTaggedValueType(x_tagged));

        Value* is_int = builder->CreateICmpEQ(type_tag,
            ConstantInt::get(int8_type, ESHKOL_VALUE_INT64));
        Value* is_double = builder->CreateICmpEQ(type_tag,
            ConstantInt::get(int8_type, ESHKOL_VALUE_DOUBLE));
        Value* is_complex = builder->CreateICmpEQ(type_tag,
            ConstantInt::get(int8_type, ESHKOL_VALUE_COMPLEX));
        Value* is_bignum = isHeapSubtype(x_tagged, HEAP_SUBTYPE_BIGNUM);
        Value* is_rational = isHeapSubtype(x_tagged, HEAP_SUBTYPE_RATIONAL);
        Value* is_ad = isCallableSubtype(x_tagged, CALLABLE_SUBTYPE_AD_NODE);

        Value* is_numeric = builder->CreateOr(is_int, is_double);
        is_numeric = builder->CreateOr(is_numeric, is_complex);
        is_numeric = builder->CreateOr(is_numeric, is_bignum);
        is_numeric = builder->CreateOr(is_numeric, is_rational);
        is_numeric = builder->CreateOr(is_numeric, is_ad);

        return packBoolToTaggedValue(is_numeric);
    }

Value* EshkolLLVMCodeGen::codegenConjugate(const eshkol_operations_t* op) {
        if (op->call_op.num_vars != 1) {
            eshkol_arity_error_current("conjugate requires exactly 1 argument");
            return nullptr;
        }

        Value* z_tagged = codegenAST(&op->call_op.variables[0]);
        if (!z_tagged) return nullptr;
        z_tagged = ensureTaggedValue(z_tagged);
        return complexUnaryWithCarriers(z_tagged, CPX_CONJUGATE, [&]() -> Value* {

        // Check if complex or real
        Value* type_tag = builder->CreateExtractValue(z_tagged, {0}, "type");
        Value* is_complex = builder->CreateICmpEQ(type_tag,
            ConstantInt::get(int8_type, ESHKOL_VALUE_COMPLEX), "is_complex");

        Function* current_func = builder->GetInsertBlock()->getParent();
        BasicBlock* complex_bb = BasicBlock::Create(*context, "conj_complex", current_func);
        BasicBlock* real_bb = BasicBlock::Create(*context, "conj_real", current_func);
        BasicBlock* merge_bb = BasicBlock::Create(*context, "conj_merge", current_func);

        builder->CreateCondBr(is_complex, complex_bb, real_bb);

        // Complex path: negate imaginary part
        builder->SetInsertPoint(complex_bb);
        Value* complex_struct = unpackComplexFromTagged(z_tagged);
        Value* real = getComplexReal(complex_struct);
        Value* imag = getComplexImag(complex_struct);
        Value* neg_imag = builder->CreateFNeg(imag, "neg_imag");
        Value* conj_struct = createComplexNumber(real, neg_imag);
        Value* conj_tagged = packComplexToTagged(conj_struct);
        builder->CreateBr(merge_bb);

        // Real path: conjugate of real is itself
        builder->SetInsertPoint(real_bb);
        builder->CreateBr(merge_bb);

        // Merge
        builder->SetInsertPoint(merge_bb);
        PHINode* result = builder->CreatePHI(tagged_value_type, 2, "conj_result");
        result->addIncoming(conj_tagged, complex_bb);
        result->addIncoming(z_tagged, real_bb);

        return result;
        });
    }

Value* EshkolLLVMCodeGen::codegenSumInject(const eshkol_operations_t* op, int tag) {
        if (op->call_op.num_vars != 1) {
            eshkol_arity_error_current("%s requires exactly 1 argument", tag == 0 ? "inject-left" : "inject-right");
            return nullptr;
        }

        Value* val = codegenAST(&op->call_op.variables[0]);
        if (!val) return nullptr;
        val = ensureTaggedValue(val);

        // Create cons cell: (tag . value)
        Value* tag_val = tagged_->packInt64(ConstantInt::get(int64_type, tag), true);
        Value* cons_int = codegenTaggedArenaConsCellFromTaggedValue(tag_val, val);

        // Pack as HEAP_PTR tagged value (same as regular cons cells)
        Value* cons_ptr = builder->CreateIntToPtr(cons_int, ptr_type);
        return tagged_->packHeapPtr(cons_ptr);
    }

Value* EshkolLLVMCodeGen::codegenSumTag(const eshkol_operations_t* op) {
        if (op->call_op.num_vars != 1) {
            eshkol_arity_error_current("sum-tag requires exactly 1 argument");
            return nullptr;
        }

        Value* sum_tagged = codegenAST(&op->call_op.variables[0]);
        if (!sum_tagged) return nullptr;

        // Extract cons pointer and get car (the tag)
        Value* ptr_int = tagged_->safeExtractInt64(sum_tagged);
        Value* cons_ptr = builder->CreateIntToPtr(ptr_int, ptr_type);

        return extractConsCarAsTaggedValue(cons_ptr);
    }

Value* EshkolLLVMCodeGen::codegenSumValue(const eshkol_operations_t* op) {
        if (op->call_op.num_vars != 1) {
            eshkol_arity_error_current("sum-value requires exactly 1 argument");
            return nullptr;
        }

        Value* sum_tagged = codegenAST(&op->call_op.variables[0]);
        if (!sum_tagged) return nullptr;

        // Extract cons pointer and get cdr (the value)
        Value* ptr_int = tagged_->safeExtractInt64(sum_tagged);

        return extractCdrAsTaggedValue(ptr_int);
    }

Value* EshkolLLVMCodeGen::codegenSumPredicate(const eshkol_operations_t* op, int expected_tag) {
        if (op->call_op.num_vars != 1) {
            eshkol_arity_error_current("%s requires exactly 1 argument", expected_tag == 0 ? "left?" : "right?");
            return nullptr;
        }

        Value* sum_tagged = codegenAST(&op->call_op.variables[0]);
        if (!sum_tagged) return nullptr;

        // Extract cons pointer and get car (the tag)
        Value* ptr_int = tagged_->safeExtractInt64(sum_tagged);
        Value* cons_ptr = builder->CreateIntToPtr(ptr_int, ptr_type);

        Value* tag_tagged = extractConsCarAsTaggedValue(cons_ptr);

        // Extract the int64 from the tag
        Value* tag_int = tagged_->unpackInt64(tag_tagged);
        Value* matches = builder->CreateICmpEQ(tag_int,
            ConstantInt::get(int64_type, expected_tag));

        return tagged_->packBool(matches);
    }

Value* EshkolLLVMCodeGen::isPowerOfTwo(Value* n) {
        // n > 0 && (n & (n-1)) == 0
        Value* gt_zero = builder->CreateICmpSGT(n, ConstantInt::get(int64_type, 0));
        Value* n_minus_1 = builder->CreateSub(n, ConstantInt::get(int64_type, 1));
        Value* and_result = builder->CreateAnd(n, n_minus_1);
        Value* is_zero = builder->CreateICmpEQ(and_result, ConstantInt::get(int64_type, 0));
        return builder->CreateAnd(gt_zero, is_zero);
    }

Value* EshkolLLVMCodeGen::bitReverse(Value* idx, Value* log2n) {
        Function* current_func = builder->GetInsertBlock()->getParent();

        Value* result_ptr = builder->CreateAlloca(int64_type, nullptr, "br_result");
        Value* val_ptr = builder->CreateAlloca(int64_type, nullptr, "br_val");
        Value* bits_ptr = builder->CreateAlloca(int64_type, nullptr, "br_bits");

        builder->CreateStore(ConstantInt::get(int64_type, 0), result_ptr);
        builder->CreateStore(idx, val_ptr);
        builder->CreateStore(log2n, bits_ptr);

        BasicBlock* loop_cond = BasicBlock::Create(*context, "br_loop_cond", current_func);
        BasicBlock* loop_body = BasicBlock::Create(*context, "br_loop_body", current_func);
        BasicBlock* loop_exit = BasicBlock::Create(*context, "br_loop_exit", current_func);

        builder->CreateBr(loop_cond);

        builder->SetInsertPoint(loop_cond);
        Value* bits = builder->CreateLoad(int64_type, bits_ptr);
        Value* continue_loop = builder->CreateICmpSGT(bits, ConstantInt::get(int64_type, 0));
        builder->CreateCondBr(continue_loop, loop_body, loop_exit);

        builder->SetInsertPoint(loop_body);
        Value* result_val = builder->CreateLoad(int64_type, result_ptr);
        Value* val = builder->CreateLoad(int64_type, val_ptr);

        // result = (result << 1) | (val & 1)
        Value* shifted = builder->CreateShl(result_val, ConstantInt::get(int64_type, 1));
        Value* low_bit = builder->CreateAnd(val, ConstantInt::get(int64_type, 1));
        Value* new_result = builder->CreateOr(shifted, low_bit);
        builder->CreateStore(new_result, result_ptr);

        // val >>= 1
        Value* new_val = builder->CreateLShr(val, ConstantInt::get(int64_type, 1));
        builder->CreateStore(new_val, val_ptr);

        // bits--
        Value* new_bits = builder->CreateSub(bits, ConstantInt::get(int64_type, 1));
        builder->CreateStore(new_bits, bits_ptr);

        builder->CreateBr(loop_cond);

        builder->SetInsertPoint(loop_exit);
        return builder->CreateLoad(int64_type, result_ptr);
    }

Value* EshkolLLVMCodeGen::computeLog2(Value* n) {
        Function* current_func = builder->GetInsertBlock()->getParent();

        Value* result_ptr = builder->CreateAlloca(int64_type, nullptr, "log2_result");
        Value* val_ptr = builder->CreateAlloca(int64_type, nullptr, "log2_val");

        builder->CreateStore(ConstantInt::get(int64_type, 0), result_ptr);
        Value* n_div_2 = builder->CreateLShr(n, ConstantInt::get(int64_type, 1));
        builder->CreateStore(n_div_2, val_ptr);

        BasicBlock* loop_cond = BasicBlock::Create(*context, "log2_cond", current_func);
        BasicBlock* loop_body = BasicBlock::Create(*context, "log2_body", current_func);
        BasicBlock* loop_exit = BasicBlock::Create(*context, "log2_exit", current_func);

        builder->CreateBr(loop_cond);

        builder->SetInsertPoint(loop_cond);
        Value* val = builder->CreateLoad(int64_type, val_ptr);
        Value* continue_loop = builder->CreateICmpSGT(val, ConstantInt::get(int64_type, 0));
        builder->CreateCondBr(continue_loop, loop_body, loop_exit);

        builder->SetInsertPoint(loop_body);
        Value* result = builder->CreateLoad(int64_type, result_ptr);
        Value* new_result = builder->CreateAdd(result, ConstantInt::get(int64_type, 1));
        builder->CreateStore(new_result, result_ptr);

        Value* new_val = builder->CreateLShr(val, ConstantInt::get(int64_type, 1));
        builder->CreateStore(new_val, val_ptr);

        builder->CreateBr(loop_cond);

        builder->SetInsertPoint(loop_exit);
        return builder->CreateLoad(int64_type, result_ptr);
    }

Value* EshkolLLVMCodeGen::codegenFFT(const eshkol_operations_t* op, bool inverse) {
        if (op->call_op.num_vars != 1) {
            eshkol_arity_error_current("%s requires exactly 1 argument", inverse ? "ifft" : "fft");
            return nullptr;
        }

        Value* input_tagged = codegenAST(&op->call_op.variables[0]);
        if (!input_tagged) return nullptr;

        Function* current_func = builder->GetInsertBlock()->getParent();

        // Extract pointer from tagged value
        Value* data_ptr_int = builder->CreateExtractValue(input_tagged, {4}, "data_ptr_int");
        Value* data_ptr = builder->CreateIntToPtr(data_ptr_int, ptr_type, "data_ptr");

        // Detect whether input is a tensor or a Scheme vector by reading the
        // object header subtype byte directly at (data_ptr - 8).
        // No extra basic blocks needed — just GEP + load + compare.
        // Tensor: eshkol_tensor_t struct {dimensions*, num_dimensions, elements*, total_elements}
        // Vector: [length:i64][elem0:tagged_value][elem1:tagged_value]...
        Value* subtype = getObjectSubtype(data_ptr_int);
        Value* is_tensor_input = builder->CreateICmpEQ(subtype,
            ConstantInt::get(int8_type, HEAP_SUBTYPE_TENSOR), "is_tensor");

        // Extract length based on input type
        BasicBlock* tensor_len_bb = BasicBlock::Create(*context, "fft_tensor_len", current_func);
        BasicBlock* vector_len_bb = BasicBlock::Create(*context, "fft_vector_len", current_func);
        BasicBlock* len_merge_bb = BasicBlock::Create(*context, "fft_len_merge", current_func);

        builder->CreateCondBr(is_tensor_input, tensor_len_bb, vector_len_bb);

        // Tensor path: length = tensor->total_elements (field 3)
        builder->SetInsertPoint(tensor_len_bb);
        Value* tensor_len_ptr = builder->CreateStructGEP(types->getTensorType(), data_ptr,
            eshkol::TypeSystem::TENSOR_TOTAL_ELEMENTS_IDX, "tensor_total_elems_ptr");
        Value* tensor_len = builder->CreateLoad(int64_type, tensor_len_ptr, "tensor_len");
        builder->CreateBr(len_merge_bb);
        BasicBlock* tensor_len_exit = builder->GetInsertBlock();

        // Vector path: length = *(int64_t*)data_ptr (first 8 bytes)
        builder->SetInsertPoint(vector_len_bb);
        Value* vector_len = builder->CreateLoad(int64_type, data_ptr, "vec_len");
        builder->CreateBr(len_merge_bb);
        BasicBlock* vector_len_exit = builder->GetInsertBlock();

        // Merge length
        builder->SetInsertPoint(len_merge_bb);
        PHINode* len = builder->CreatePHI(int64_type, 2, "fft_len");
        len->addIncoming(tensor_len, tensor_len_exit);
        len->addIncoming(vector_len, vector_len_exit);

        // Check power of 2
        Value* is_pow2 = isPowerOfTwo(len);
        BasicBlock* valid_bb = BasicBlock::Create(*context, "fft_valid", current_func);
        BasicBlock* error_bb = BasicBlock::Create(*context, "fft_error", current_func);
        builder->CreateCondBr(is_pow2, valid_bb, error_bb);

        // Error path: report error and exit for non-power-of-2
        builder->SetInsertPoint(error_bb);
        {
            Function* printf_fn = function_table["printf"];
            Function* exit_fn = function_table["exit"];
            if (printf_fn && exit_fn) {
                Value* err_msg = builder->CreateGlobalString(
                    "Error: FFT requires input length to be a power of 2\n");
                builder->CreateCall(printf_fn, {err_msg});
                builder->CreateCall(exit_fn, {ConstantInt::get(Type::getInt32Ty(*context), 1)});
            }
        }
        builder->CreateUnreachable();

        BasicBlock* merge_bb = BasicBlock::Create(*context, "fft_merge", current_func);

        // Valid path: compute FFT
        builder->SetInsertPoint(valid_bb);

        // Compute log2(N)
        Value* log2n = computeLog2(len);

        // Get the calling thread's allocation arena.
        FunctionType* arena_type = FunctionType::get(ptr_type, {}, false);
        FunctionCallee arena_accessor = module->getOrInsertFunction(
            "eshkol_current_arena", arena_type);
        Value* arena_ptr = builder->CreateCall(arena_accessor, {}, "arena");

        // Guard against int64 overflow: len > 2^57 would overflow len * 8
        Value* len_too_large = builder->CreateICmpSGT(len,
            ConstantInt::get(int64_type, (1LL << 57)), "fft_len_overflow");
        BasicBlock* fft_size_ok_bb = BasicBlock::Create(*context, "fft_size_ok", current_func);
        BasicBlock* fft_size_err_bb = BasicBlock::Create(*context, "fft_size_err", current_func);
        builder->CreateCondBr(len_too_large, fft_size_err_bb, fft_size_ok_bb);

        builder->SetInsertPoint(fft_size_err_bb);
        {
            Function* printf_fn = function_table["printf"];
            Function* exit_fn = function_table["exit"];
            if (printf_fn && exit_fn) {
                Value* err_msg = builder->CreateGlobalString(
                    "Error: FFT input too large (exceeds 2^57 elements)\n");
                builder->CreateCall(printf_fn, {err_msg});
                builder->CreateCall(exit_fn, {ConstantInt::get(Type::getInt32Ty(*context), 1)});
            }
            builder->CreateUnreachable();
        }

        builder->SetInsertPoint(fft_size_ok_bb);

        // Allocate working arrays for real and imaginary parts (doubles)
        Value* array_size = builder->CreateMul(len, ConstantInt::get(int64_type, 8));
        Function* alloc_func = function_table["arena_allocate"];
        Value* real_arr = builder->CreateCall(alloc_func, {arena_ptr, array_size}, "fft_real");
        Value* imag_arr = builder->CreateCall(alloc_func, {arena_ptr, array_size}, "fft_imag");

        // Null check arena allocations
        Value* real_null = builder->CreateICmpEQ(real_arr,
            ConstantPointerNull::get(PointerType::get(*context, 0)), "fft_real_null");
        Value* imag_null = builder->CreateICmpEQ(imag_arr,
            ConstantPointerNull::get(PointerType::get(*context, 0)), "fft_imag_null");
        Value* any_null = builder->CreateOr(real_null, imag_null, "fft_alloc_fail");
        BasicBlock* fft_alloc_ok_bb = BasicBlock::Create(*context, "fft_alloc_ok", current_func);
        BasicBlock* fft_alloc_err_bb = BasicBlock::Create(*context, "fft_alloc_err", current_func);
        builder->CreateCondBr(any_null, fft_alloc_err_bb, fft_alloc_ok_bb);

        builder->SetInsertPoint(fft_alloc_err_bb);
        {
            Function* printf_fn = function_table["printf"];
            Function* exit_fn = function_table["exit"];
            if (printf_fn && exit_fn) {
                Value* err_msg = builder->CreateGlobalString(
                    "Error: arena allocation failed for FFT working arrays\n");
                builder->CreateCall(printf_fn, {err_msg});
                builder->CreateCall(exit_fn, {ConstantInt::get(Type::getInt32Ty(*context), 1)});
            }
            builder->CreateUnreachable();
        }

        builder->SetInsertPoint(fft_alloc_ok_bb);

        // Initialize working arrays with bit-reversed input
        // Branch based on input type: tensor elements are raw doubles, vector elements are tagged values
        BasicBlock* init_tensor_bb = BasicBlock::Create(*context, "fft_init_tensor", current_func);
        BasicBlock* init_vector_bb = BasicBlock::Create(*context, "fft_init_vector", current_func);
        BasicBlock* init_done_bb = BasicBlock::Create(*context, "fft_init_done", current_func);

        builder->CreateCondBr(is_tensor_input, init_tensor_bb, init_vector_bb);

        // === Tensor init path: elements are i64 bit patterns of doubles ===
        builder->SetInsertPoint(init_tensor_bb);
        {
            // Get tensor elements pointer: tensor->elements (field 2)
            Value* tensor_elems_ptr = builder->CreateStructGEP(types->getTensorType(), data_ptr,
                eshkol::TypeSystem::TENSOR_ELEMENTS_IDX, "tensor_elems_field");
            Value* tensor_elems = builder->CreateLoad(ptr_type, tensor_elems_ptr, "tensor_elems");

            Value* ti_ptr = builder->CreateAlloca(int64_type, nullptr, "fft_ti");
            builder->CreateStore(ConstantInt::get(int64_type, 0), ti_ptr);

            BasicBlock* t_cond = BasicBlock::Create(*context, "fft_tinit_cond", current_func);
            BasicBlock* t_body = BasicBlock::Create(*context, "fft_tinit_body", current_func);
            BasicBlock* t_exit = BasicBlock::Create(*context, "fft_tinit_exit", current_func);

            builder->CreateBr(t_cond);

            builder->SetInsertPoint(t_cond);
            Value* ti_val = builder->CreateLoad(int64_type, ti_ptr);
            Value* t_continue = builder->CreateICmpSLT(ti_val, len);
            builder->CreateCondBr(t_continue, t_body, t_exit);

            builder->SetInsertPoint(t_body);
            Value* t_br_idx = bitReverse(ti_val, log2n);

            // Load element as i64 bit pattern, bitcast to double
            Value* t_elem_ptr = builder->CreateGEP(int64_type, tensor_elems, t_br_idx);
            Value* t_elem_i64 = builder->CreateLoad(int64_type, t_elem_ptr, "t_elem_bits");
            Value* t_elem_dbl = builder->CreateBitCast(t_elem_i64, double_type, "t_elem_dbl");

            // Store real part, imag = 0 (tensor elements are real-valued)
            Value* t_out_real_ptr = builder->CreateGEP(double_type, real_arr, ti_val);
            Value* t_out_imag_ptr = builder->CreateGEP(double_type, imag_arr, ti_val);
            builder->CreateStore(t_elem_dbl, t_out_real_ptr);
            builder->CreateStore(ConstantFP::get(double_type, 0.0), t_out_imag_ptr);

            Value* ti_next = builder->CreateAdd(ti_val, ConstantInt::get(int64_type, 1));
            builder->CreateStore(ti_next, ti_ptr);
            builder->CreateBr(t_cond);

            builder->SetInsertPoint(t_exit);
            builder->CreateBr(init_done_bb);
        }

        // === Vector init path: elements are tagged values (may be complex or real) ===
        builder->SetInsertPoint(init_vector_bb);
        {
            // Element base of input vector (skip 8-byte length field)
            Value* elem_base = builder->CreateGEP(int8_type, data_ptr, ConstantInt::get(int64_type, 8));

            Value* vi_ptr = builder->CreateAlloca(int64_type, nullptr, "fft_vi");
            builder->CreateStore(ConstantInt::get(int64_type, 0), vi_ptr);

            BasicBlock* v_cond = BasicBlock::Create(*context, "fft_vinit_cond", current_func);
            BasicBlock* v_body = BasicBlock::Create(*context, "fft_vinit_body", current_func);
            BasicBlock* v_exit = BasicBlock::Create(*context, "fft_vinit_exit", current_func);

            builder->CreateBr(v_cond);

            builder->SetInsertPoint(v_cond);
            Value* vi_val = builder->CreateLoad(int64_type, vi_ptr);
            Value* v_continue = builder->CreateICmpSLT(vi_val, len);
            builder->CreateCondBr(v_continue, v_body, v_exit);

            builder->SetInsertPoint(v_body);

            Value* v_br_idx = bitReverse(vi_val, log2n);

            // Load input element at br_idx as tagged value
            Value* elem_ptr = builder->CreateGEP(tagged_value_type, elem_base, v_br_idx);
            Value* elem_tagged = builder->CreateLoad(tagged_value_type, elem_ptr, "elem");

            // Check if element is complex or real
            Value* elem_type = builder->CreateExtractValue(elem_tagged, {0}, "elem_type");
            Value* is_complex = builder->CreateICmpEQ(elem_type, ConstantInt::get(int8_type, ESHKOL_VALUE_COMPLEX));

            BasicBlock* elem_complex_bb = BasicBlock::Create(*context, "elem_complex", current_func);
            BasicBlock* elem_real_bb = BasicBlock::Create(*context, "elem_real", current_func);
            BasicBlock* elem_merge_bb = BasicBlock::Create(*context, "elem_merge", current_func);

            builder->CreateCondBr(is_complex, elem_complex_bb, elem_real_bb);

            // Complex element path
            builder->SetInsertPoint(elem_complex_bb);
            Value* complex_struct = unpackComplexFromTagged(elem_tagged);
            Value* c_real = getComplexReal(complex_struct);
            Value* c_imag = getComplexImag(complex_struct);
            builder->CreateBr(elem_merge_bb);
            BasicBlock* elem_complex_exit = builder->GetInsertBlock();

            // Real element path
            builder->SetInsertPoint(elem_real_bb);
            Value* r_real = extractDoubleFromTagged(elem_tagged);
            Value* r_imag = ConstantFP::get(double_type, 0.0);
            builder->CreateBr(elem_merge_bb);
            BasicBlock* elem_real_exit = builder->GetInsertBlock();

            // Merge
            builder->SetInsertPoint(elem_merge_bb);
            PHINode* elem_real_val = builder->CreatePHI(double_type, 2, "elem_real");
            elem_real_val->addIncoming(c_real, elem_complex_exit);
            elem_real_val->addIncoming(r_real, elem_real_exit);
            PHINode* elem_imag_val = builder->CreatePHI(double_type, 2, "elem_imag");
            elem_imag_val->addIncoming(c_imag, elem_complex_exit);
            elem_imag_val->addIncoming(r_imag, elem_real_exit);

            // Store at position i in working arrays
            Value* v_out_real_ptr = builder->CreateGEP(double_type, real_arr, vi_val);
            Value* v_out_imag_ptr = builder->CreateGEP(double_type, imag_arr, vi_val);
            builder->CreateStore(elem_real_val, v_out_real_ptr);
            builder->CreateStore(elem_imag_val, v_out_imag_ptr);

            Value* vi_next = builder->CreateAdd(vi_val, ConstantInt::get(int64_type, 1));
            builder->CreateStore(vi_next, vi_ptr);
            builder->CreateBr(v_cond);

            builder->SetInsertPoint(v_exit);
            builder->CreateBr(init_done_bb);
        }

        // Both init paths merge here
        builder->SetInsertPoint(init_done_bb);

        // Butterfly computation
        // for (s = 1; s <= log2n; s++)
        Value* s_ptr = builder->CreateAlloca(int64_type, nullptr, "fft_s");
        builder->CreateStore(ConstantInt::get(int64_type, 1), s_ptr);

        BasicBlock* stage_cond = BasicBlock::Create(*context, "fft_stage_cond", current_func);
        BasicBlock* stage_body = BasicBlock::Create(*context, "fft_stage_body", current_func);
        BasicBlock* stage_exit = BasicBlock::Create(*context, "fft_stage_exit", current_func);

        builder->CreateBr(stage_cond);

        builder->SetInsertPoint(stage_cond);
        Value* s_val = builder->CreateLoad(int64_type, s_ptr);
        Value* stage_continue = builder->CreateICmpSLE(s_val, log2n);
        builder->CreateCondBr(stage_continue, stage_body, stage_exit);

        builder->SetInsertPoint(stage_body);

        // m = 2^s
        Value* m = builder->CreateShl(ConstantInt::get(int64_type, 1), s_val, "m");
        Value* m_half = builder->CreateLShr(m, ConstantInt::get(int64_type, 1), "m_half");

        // Twiddle factor angle: -2*pi/m for FFT, +2*pi/m for IFFT
        Value* m_double = builder->CreateSIToFP(m, double_type);
        Value* angle_base = builder->CreateFDiv(
            ConstantFP::get(double_type, inverse ? 6.283185307179586476925286766559 : -6.283185307179586476925286766559),
            m_double, "angle_base");

        // Inner loop: for (k = 0; k < N; k += m)
        Value* k_ptr = builder->CreateAlloca(int64_type, nullptr, "fft_k");
        builder->CreateStore(ConstantInt::get(int64_type, 0), k_ptr);

        BasicBlock* k_cond = BasicBlock::Create(*context, "fft_k_cond", current_func);
        BasicBlock* k_body = BasicBlock::Create(*context, "fft_k_body", current_func);
        BasicBlock* k_exit = BasicBlock::Create(*context, "fft_k_exit", current_func);

        builder->CreateBr(k_cond);

        builder->SetInsertPoint(k_cond);
        Value* k_val = builder->CreateLoad(int64_type, k_ptr);
        Value* k_continue = builder->CreateICmpSLT(k_val, len);
        builder->CreateCondBr(k_continue, k_body, k_exit);

        builder->SetInsertPoint(k_body);

        // Innermost loop: for (j = 0; j < m/2; j++)
        Value* j_ptr = builder->CreateAlloca(int64_type, nullptr, "fft_j");
        builder->CreateStore(ConstantInt::get(int64_type, 0), j_ptr);

        BasicBlock* j_cond = BasicBlock::Create(*context, "fft_j_cond", current_func);
        BasicBlock* j_body = BasicBlock::Create(*context, "fft_j_body", current_func);
        BasicBlock* j_exit = BasicBlock::Create(*context, "fft_j_exit", current_func);

        builder->CreateBr(j_cond);

        builder->SetInsertPoint(j_cond);
        Value* j_val = builder->CreateLoad(int64_type, j_ptr);
        Value* j_continue = builder->CreateICmpSLT(j_val, m_half);
        builder->CreateCondBr(j_continue, j_body, j_exit);

        builder->SetInsertPoint(j_body);

        // Compute twiddle factor: w = e^(i * j * angle_base)
        Value* j_double = builder->CreateSIToFP(j_val, double_type);
        Value* angle = builder->CreateFMul(j_double, angle_base, "angle");

        // Get cos and sin intrinsics
        Function* cos_fn = ESHKOL_GET_INTRINSIC(module.get(), Intrinsic::cos, {double_type});
        Function* sin_fn = ESHKOL_GET_INTRINSIC(module.get(), Intrinsic::sin, {double_type});
        Value* w_real = builder->CreateCall(cos_fn, {angle}, "w_real");
        Value* w_imag = builder->CreateCall(sin_fn, {angle}, "w_imag");

        // Indices
        Value* idx_u = builder->CreateAdd(k_val, j_val, "idx_u");
        Value* idx_t = builder->CreateAdd(idx_u, m_half, "idx_t");

        // Load values at indices
        Value* u_real_ptr = builder->CreateGEP(double_type, real_arr, idx_u);
        Value* u_imag_ptr = builder->CreateGEP(double_type, imag_arr, idx_u);
        Value* t_real_ptr = builder->CreateGEP(double_type, real_arr, idx_t);
        Value* t_imag_ptr = builder->CreateGEP(double_type, imag_arr, idx_t);

        Value* u_real = builder->CreateLoad(double_type, u_real_ptr, "u_real");
        Value* u_imag = builder->CreateLoad(double_type, u_imag_ptr, "u_imag");
        Value* t_real = builder->CreateLoad(double_type, t_real_ptr, "t_real");
        Value* t_imag = builder->CreateLoad(double_type, t_imag_ptr, "t_imag");

        // Complex multiply: w * t = (w_real * t_real - w_imag * t_imag, w_real * t_imag + w_imag * t_real)
        Value* wt_real_1 = builder->CreateFMul(w_real, t_real);
        Value* wt_real_2 = builder->CreateFMul(w_imag, t_imag);
        Value* wt_real = builder->CreateFSub(wt_real_1, wt_real_2, "wt_real");

        Value* wt_imag_1 = builder->CreateFMul(w_real, t_imag);
        Value* wt_imag_2 = builder->CreateFMul(w_imag, t_real);
        Value* wt_imag = builder->CreateFAdd(wt_imag_1, wt_imag_2, "wt_imag");

        // Butterfly: x[u] = u + wt, x[t] = u - wt
        Value* new_u_real = builder->CreateFAdd(u_real, wt_real);
        Value* new_u_imag = builder->CreateFAdd(u_imag, wt_imag);
        Value* new_t_real = builder->CreateFSub(u_real, wt_real);
        Value* new_t_imag = builder->CreateFSub(u_imag, wt_imag);

        builder->CreateStore(new_u_real, u_real_ptr);
        builder->CreateStore(new_u_imag, u_imag_ptr);
        builder->CreateStore(new_t_real, t_real_ptr);
        builder->CreateStore(new_t_imag, t_imag_ptr);

        // j++
        Value* j_next = builder->CreateAdd(j_val, ConstantInt::get(int64_type, 1));
        builder->CreateStore(j_next, j_ptr);
        builder->CreateBr(j_cond);

        // Exit j loop
        builder->SetInsertPoint(j_exit);

        // k += m
        Value* k_next = builder->CreateAdd(k_val, m);
        builder->CreateStore(k_next, k_ptr);
        builder->CreateBr(k_cond);

        // Exit k loop
        builder->SetInsertPoint(k_exit);

        // s++
        Value* s_next = builder->CreateAdd(s_val, ConstantInt::get(int64_type, 1));
        builder->CreateStore(s_next, s_ptr);
        builder->CreateBr(stage_cond);

        // Exit stage loop
        builder->SetInsertPoint(stage_exit);

        // For IFFT: divide all elements by N
        if (inverse) {
            Value* n_double = builder->CreateSIToFP(len, double_type, "n_double");

            Value* div_i_ptr = builder->CreateAlloca(int64_type, nullptr, "div_i");
            builder->CreateStore(ConstantInt::get(int64_type, 0), div_i_ptr);

            BasicBlock* div_cond = BasicBlock::Create(*context, "ifft_div_cond", current_func);
            BasicBlock* div_body = BasicBlock::Create(*context, "ifft_div_body", current_func);
            BasicBlock* div_exit = BasicBlock::Create(*context, "ifft_div_exit", current_func);

            builder->CreateBr(div_cond);

            builder->SetInsertPoint(div_cond);
            Value* div_i = builder->CreateLoad(int64_type, div_i_ptr);
            Value* div_continue = builder->CreateICmpSLT(div_i, len);
            builder->CreateCondBr(div_continue, div_body, div_exit);

            builder->SetInsertPoint(div_body);
            Value* div_real_ptr = builder->CreateGEP(double_type, real_arr, div_i);
            Value* div_imag_ptr = builder->CreateGEP(double_type, imag_arr, div_i);
            Value* div_real = builder->CreateLoad(double_type, div_real_ptr);
            Value* div_imag = builder->CreateLoad(double_type, div_imag_ptr);
            Value* scaled_real = builder->CreateFDiv(div_real, n_double);
            Value* scaled_imag = builder->CreateFDiv(div_imag, n_double);
            builder->CreateStore(scaled_real, div_real_ptr);
            builder->CreateStore(scaled_imag, div_imag_ptr);

            Value* div_i_next = builder->CreateAdd(div_i, ConstantInt::get(int64_type, 1));
            builder->CreateStore(div_i_next, div_i_ptr);
            builder->CreateBr(div_cond);

            builder->SetInsertPoint(div_exit);
        }

        // Allocate output vector of complex numbers
        Function* alloc_vec_func = mem->getArenaAllocateVectorWithHeader();
        Value* out_vec = builder->CreateCall(alloc_vec_func, {arena_ptr, len}, "fft_out_vec");
        ctx_->emitConstructorAllocationCheck(out_vec);

        // Store length
        builder->CreateStore(len, out_vec);

        // Store complex results
        Value* out_elem_base = builder->CreateGEP(int8_type, out_vec, ConstantInt::get(int64_type, 8));

        Value* out_i_ptr = builder->CreateAlloca(int64_type, nullptr, "out_i");
        builder->CreateStore(ConstantInt::get(int64_type, 0), out_i_ptr);

        BasicBlock* out_cond = BasicBlock::Create(*context, "fft_out_cond", current_func);
        BasicBlock* out_body = BasicBlock::Create(*context, "fft_out_body", current_func);
        BasicBlock* out_exit = BasicBlock::Create(*context, "fft_out_exit", current_func);

        builder->CreateBr(out_cond);

        builder->SetInsertPoint(out_cond);
        Value* out_i = builder->CreateLoad(int64_type, out_i_ptr);
        Value* out_continue = builder->CreateICmpSLT(out_i, len);
        builder->CreateCondBr(out_continue, out_body, out_exit);

        builder->SetInsertPoint(out_body);

        // Load final real/imag values
        Value* final_real_ptr = builder->CreateGEP(double_type, real_arr, out_i);
        Value* final_imag_ptr = builder->CreateGEP(double_type, imag_arr, out_i);
        Value* final_real = builder->CreateLoad(double_type, final_real_ptr);
        Value* final_imag = builder->CreateLoad(double_type, final_imag_ptr);

        // Create complex number and pack to tagged value
        Value* complex_result = createComplexNumber(final_real, final_imag);
        Value* complex_tagged = packComplexToTagged(complex_result);

        // Store in output vector
        Value* out_elem_ptr = builder->CreateGEP(tagged_value_type, out_elem_base, out_i);
        builder->CreateStore(complex_tagged, out_elem_ptr);

        // out_i++
        Value* out_i_next = builder->CreateAdd(out_i, ConstantInt::get(int64_type, 1));
        builder->CreateStore(out_i_next, out_i_ptr);
        builder->CreateBr(out_cond);

        builder->SetInsertPoint(out_exit);

        // Pack output vector as tagged value
        Value* out_vec_int = builder->CreatePtrToInt(out_vec, int64_type);
        Value* result_tagged = UndefValue::get(tagged_value_type);
        result_tagged = builder->CreateInsertValue(result_tagged, ConstantInt::get(int8_type, ESHKOL_VALUE_HEAP_PTR), {0});
        result_tagged = builder->CreateInsertValue(result_tagged, ConstantInt::get(int8_type, HEAP_SUBTYPE_VECTOR), {1});
        result_tagged = builder->CreateInsertValue(result_tagged, ConstantInt::get(int16_type, 0), {2});
        result_tagged = builder->CreateInsertValue(result_tagged, ConstantInt::get(int32_type, 0), {3});
        result_tagged = builder->CreateInsertValue(result_tagged, out_vec_int, {4});

        builder->CreateBr(merge_bb);

        // Final merge (error path terminates with unreachable, only valid path reaches here)
        builder->SetInsertPoint(merge_bb);
        return result_tagged;
    }

Value* EshkolLLVMCodeGen::codegenReduce(const eshkol_operations_t* op) {
        if (op->call_op.num_vars != 2 && op->call_op.num_vars != 3) {
            eshkol_error("reduce requires 2 or 3 arguments: (reduce f list) or (reduce f init list)");
            return nullptr;
        }

        Value* proc = resolveLambdaFunction(&op->call_op.variables[0], 2);
        Function* proc_fn = proc ? dyn_cast<Function>(proc) : nullptr;
        // A procedure that closes over variables cannot be called directly
        // below: the direct call passes (acc, elem) and no capture
        // arguments. Its closure value carries the environment, so dispatch
        // on that value instead (closure_capture_scope.h).
        if (eshkol::functionHasCaptureParameters(proc_fn)) {
            proc_fn = nullptr;
        }
        // RUNTIME CLOSURE FALLBACK (ESH-0070 class): when the procedure is
        // not statically resolvable — a function parameter, a binding that
        // shadows a same-named top-level function, or a closure produced at
        // runtime — evaluate the operand and fold by calling the closure
        // value per element, exactly as map does. Without this, reduce
        // either substituted the shadowed global (silent wrong results) or
        // emitted nothing for the call and crashed at runtime.
        Value* proc_closure = nullptr;
        if (!proc_fn) {
            proc_closure = codegenAST(&op->call_op.variables[0]);
            if (!proc_closure) {
                eshkol_error("Failed to resolve function for reduce");
                return nullptr;
            }
            proc_closure = ensureTaggedValue(proc_closure);
        }

        Value* init_val = nullptr;
        Value* list = nullptr;
        bool has_explicit_init = (op->call_op.num_vars == 3);

        if (has_explicit_init) {
            // 3 args: (reduce f init list)
            init_val = codegenAST(&op->call_op.variables[1]);
            list = codegenAST(&op->call_op.variables[2]);
        } else {
            // 2 args: (reduce f list) - use first element as init
            list = codegenAST(&op->call_op.variables[1]);
        }
        if (!list) return nullptr;
        list = safeExtractInt64(requireListArgument(list, "reduce"));

        Function* current_func = builder->GetInsertBlock()->getParent();

        // Check for empty list
        BasicBlock* entry_block = builder->GetInsertBlock();
        BasicBlock* not_empty = BasicBlock::Create(*context, "reduce_not_empty", current_func);
        BasicBlock* reduce_done = BasicBlock::Create(*context, "reduce_done", current_func);

        // Compute empty-list result BEFORE the branch (must dominate PHI)
        Value* empty_result;
        if (has_explicit_init) {
            empty_result = ensureTaggedValue(init_val);
        } else {
            empty_result = packNullToTaggedValue();
        }

        Value* is_empty = builder->CreateICmpEQ(list, ConstantInt::get(int64_type, 0));
        builder->CreateCondBr(is_empty, reduce_done, not_empty);

        builder->SetInsertPoint(not_empty);

        Value* acc_tagged;
        Value* rest;
        Value* is_cdr = ConstantInt::get(int1_type, 1);
        Value* list_cons = builder->CreateIntToPtr(list, builder->getPtrTy());

        if (has_explicit_init) {
            // Use provided init value as accumulator, iterate over entire list
            acc_tagged = ensureTaggedValue(init_val);
            rest = list;
        } else {
            // Get first element as initial accumulator
            acc_tagged = extractCarAsTaggedValue(list);
            // Get rest of list
            rest = builder->CreateCall(getTaggedConsGetPtrFunc(), {list_cons, is_cdr});
        }

        // Now fold over rest
        Value* acc_ptr = builder->CreateAlloca(tagged_value_type, nullptr, "reduce_acc");
        Value* curr_ptr = builder->CreateAlloca(int64_type, nullptr, "reduce_curr");

        builder->CreateStore(acc_tagged, acc_ptr);
        builder->CreateStore(rest, curr_ptr);

        BasicBlock* fold_cond = BasicBlock::Create(*context, "reduce_fold_cond", current_func);
        BasicBlock* fold_body = BasicBlock::Create(*context, "reduce_fold_body", current_func);
        BasicBlock* fold_exit = BasicBlock::Create(*context, "reduce_fold_exit", current_func);

        builder->CreateBr(fold_cond);

        builder->SetInsertPoint(fold_cond);
        Value* curr = builder->CreateLoad(int64_type, curr_ptr);
        Value* curr_not_null = builder->CreateICmpNE(curr, ConstantInt::get(int64_type, 0));
        builder->CreateCondBr(curr_not_null, fold_body, fold_exit);

        builder->SetInsertPoint(fold_body);
        curr = builder->CreateLoad(int64_type, curr_ptr);
        Value* elem = extractCarAsTaggedValue(curr);
        Value* acc = builder->CreateLoad(tagged_value_type, acc_ptr);

        // Call proc(acc, elem) — direct call when statically resolved,
        // closure dispatch otherwise (see fallback above).
        Value* new_acc = proc_fn
            ? builder->CreateCall(proc_fn, {acc, elem})
            : codegenClosureCall(proc_closure, {acc, elem}, "reduce");
        if (!new_acc) {
            eshkol_error("reduce: closure dispatch failed");
            return nullptr;
        }
        new_acc = ensureTaggedValue(new_acc);
        builder->CreateStore(new_acc, acc_ptr);

        // Move to next
        Value* curr_cons = builder->CreateIntToPtr(curr, builder->getPtrTy());
        Value* next = builder->CreateCall(getTaggedConsGetPtrFunc(), {curr_cons, is_cdr});
        builder->CreateStore(next, curr_ptr);

        builder->CreateBr(fold_cond);

        builder->SetInsertPoint(fold_exit);
        Value* final_acc = builder->CreateLoad(tagged_value_type, acc_ptr);
        builder->CreateBr(reduce_done);
        BasicBlock* fold_exit_end = builder->GetInsertBlock();

        builder->SetInsertPoint(reduce_done);
        PHINode* result = builder->CreatePHI(tagged_value_type, 2, "reduce_result");
        result->addIncoming(empty_result, entry_block);
        result->addIncoming(final_acc, fold_exit_end);

        return result;
    }

Value* EshkolLLVMCodeGen::codegenBooleanPredicate(const eshkol_operations_t* op) {
        if (op->call_op.num_vars != 1) {
            eshkol_arity_error_current("boolean? requires exactly 1 argument");
            return nullptr;
        }

        Value* val = codegenAST(&op->call_op.variables[0]);
        if (!val) return nullptr;

        // Booleans have type tag ESHKOL_VALUE_BOOL
        Value* type_tag = getTaggedValueType(val);
        Value* is_bool = builder->CreateICmpEQ(type_tag,
            ConstantInt::get(int8_type, ESHKOL_VALUE_BOOL));

        return packBoolToTaggedValue(is_bool);
    }

Value* EshkolLLVMCodeGen::codegenListPredicate(const eshkol_operations_t* op) {
        if (op->call_op.num_vars != 1) {
            eshkol_arity_error_current("list? requires exactly 1 argument");
            return nullptr;
        }

        Value* val = codegenAST(&op->call_op.variables[0]);
        if (!val) return nullptr;
        // Ensure tagged for PHI node compatibility (codegenAST may return raw i64/double)
        val = ensureTaggedValue(val);

        // Create basic blocks for the loop
        Function* func = builder->GetInsertBlock()->getParent();
        // Capture entry_block AFTER ensureTaggedValue (it may create basic blocks)
        BasicBlock* entry_block = builder->GetInsertBlock();
        BasicBlock* loop_header = BasicBlock::Create(*context, "list_check_header", func);
        BasicBlock* is_cons_block = BasicBlock::Create(*context, "list_check_is_cons", func);
        BasicBlock* get_cdr_type_block = BasicBlock::Create(*context, "list_get_cdr_type", func);
        BasicBlock* exit_true = BasicBlock::Create(*context, "list_check_true", func);
        BasicBlock* exit_false = BasicBlock::Create(*context, "list_check_false", func);
        BasicBlock* exit_merge = BasicBlock::Create(*context, "list_check_merge", func);

        // Branch to loop header with initial value
        builder->CreateBr(loop_header);

        // Loop header: check current value type
        builder->SetInsertPoint(loop_header);
        PHINode* current = builder->CreatePHI(tagged_value_type, 2, "list_current");
        current->addIncoming(val, entry_block);

        // Get type of current value
        Value* type_tag = getTaggedValueType(current);
        Value* base_type = getBaseType(type_tag);

        // Check if null (proper list terminator) - success!
        Value* is_null = builder->CreateICmpEQ(base_type,
            ConstantInt::get(int8_type, ESHKOL_VALUE_NULL));
        builder->CreateCondBr(is_null, exit_true, is_cons_block);

        // Check if cons cell.  HEAP_PTR alone is not enough — strings,
        // tensors, vectors, hash-tables, knowledge-bases, etc. all live
        // behind a HEAP_PTR with their own heap subtype byte.  Treating
        // any heap pointer as a cons walks garbage memory through
        // arena_tagged_cons_get_type and produces nondeterministic
        // results (e.g. (list? "abcdefgh") returning #t in stdlib-
        // compiled scope but #f from a fresh user file).  Insist that
        // the heap subtype byte at ptr-8 says HEAP_SUBTYPE_CONS.
        builder->SetInsertPoint(is_cons_block);
        Value* is_heap_ptr = builder->CreateICmpEQ(base_type,
            ConstantInt::get(int8_type, ESHKOL_VALUE_HEAP_PTR));
        BasicBlock* check_cons_subtype = BasicBlock::Create(*context, "list_check_cons_subtype", func);
        builder->CreateCondBr(is_heap_ptr, check_cons_subtype, exit_false);

        builder->SetInsertPoint(check_cons_subtype);
        Value* is_cons = isHeapSubtype(current, HEAP_SUBTYPE_CONS);
        builder->CreateCondBr(is_cons, get_cdr_type_block, exit_false);

        // Get cdr type from the cons cell
        builder->SetInsertPoint(get_cdr_type_block);
        // Unpack the cons pointer
        Value* cons_ptr_int = unpackInt64FromTaggedValue(current);
        Value* cons_ptr = builder->CreateIntToPtr(cons_ptr_int, builder->getPtrTy());

        // Get cdr type using arena_tagged_cons_get_type(cell, true)
        Value* is_cdr_flag = ConstantInt::getTrue(*context); // true = cdr
        Value* cdr_type = builder->CreateCall(getTaggedConsGetTypeFunc(), {cons_ptr, is_cdr_flag});
        Value* cdr_base_type = getBaseType(cdr_type);

        // For the loop to continue, we need to construct the cdr as a tagged value
        // If cdr type is NULL, we're done (proper list)
        Value* cdr_is_null = builder->CreateICmpEQ(cdr_base_type,
            ConstantInt::get(int8_type, ESHKOL_VALUE_NULL));

        // If cdr type is CONS_PTR, continue checking
        Value* cdr_is_cons = builder->CreateICmpEQ(cdr_base_type,
            ConstantInt::get(int8_type, ESHKOL_VALUE_HEAP_PTR));

        // If cdr is null, it's a proper list ending
        BasicBlock* cdr_check_cons = BasicBlock::Create(*context, "list_cdr_check_cons", func);
        builder->CreateCondBr(cdr_is_null, exit_true, cdr_check_cons);

        builder->SetInsertPoint(cdr_check_cons);
        // If cdr is another cons cell, get its pointer and continue loop
        BasicBlock* cdr_continue = BasicBlock::Create(*context, "list_cdr_continue", func);
        builder->CreateCondBr(cdr_is_cons, cdr_continue, exit_false);

        builder->SetInsertPoint(cdr_continue);
        // Get cdr pointer and pack as tagged value for next iteration
        Value* cdr_ptr_val = builder->CreateCall(getTaggedConsGetPtrFunc(), {cons_ptr, is_cdr_flag});
        Value* cdr_ptr = builder->CreateIntToPtr(cdr_ptr_val, builder->getPtrTy());
        Value* cdr_tagged = packPtrToTaggedValue(cdr_ptr, ESHKOL_VALUE_HEAP_PTR);
        current->addIncoming(cdr_tagged, cdr_continue);
        builder->CreateBr(loop_header);

        // Exit true: it's a proper list
        builder->SetInsertPoint(exit_true);
        Value* true_result = packBoolToTaggedValue(ConstantInt::getTrue(*context));
        builder->CreateBr(exit_merge);

        // Exit false: not a proper list
        builder->SetInsertPoint(exit_false);
        Value* false_result = packBoolToTaggedValue(ConstantInt::getFalse(*context));
        builder->CreateBr(exit_merge);

        // Merge results
        builder->SetInsertPoint(exit_merge);
        PHINode* result = builder->CreatePHI(tagged_value_type, 2, "list_result");
        result->addIncoming(true_result, exit_true);
        result->addIncoming(false_result, exit_false);

        return result;
    }

Value* EshkolLLVMCodeGen::codegenProcedurePredicate(const eshkol_operations_t* op) {
        if (op->call_op.num_vars != 1) {
            eshkol_arity_error_current("procedure? requires exactly 1 argument");
            return nullptr;
        }

        Value* val = codegenAST(&op->call_op.variables[0]);
        if (!val) return nullptr;

        Value* type_tag = getTaggedValueType(val);
        Value* base_type = getBaseType(type_tag);

        // M1 CONSOLIDATION: Closures are now CALLABLE type with subtypes
        // A procedure is CALLABLE with subtype CLOSURE, LAMBDA_SEXPR, or PRIMITIVE
        // (AD_NODE is CALLABLE but not a "procedure" in Scheme sense)
        Value* is_callable = builder->CreateICmpEQ(base_type,
            ConstantInt::get(int8_type, ESHKOL_VALUE_CALLABLE));

        // For CALLABLE, check subtype to ensure it's a procedure (not AD_NODE)
        // But for procedure? we accept any callable except AD_NODE
        // Subtypes: CLOSURE=0, LAMBDA_SEXPR=1, AD_NODE=2, PRIMITIVE=3, CONTINUATION=4
        // Procedures: CLOSURE, LAMBDA_SEXPR, PRIMITIVE (NOT AD_NODE)

        Function* current_func = builder->GetInsertBlock()->getParent();
        BasicBlock* check_subtype = BasicBlock::Create(*context, "proc_check_subtype", current_func);
        BasicBlock* is_proc_true = BasicBlock::Create(*context, "proc_true", current_func);
        BasicBlock* is_proc_false = BasicBlock::Create(*context, "proc_false", current_func);
        BasicBlock* proc_merge = BasicBlock::Create(*context, "proc_merge", current_func);

        builder->CreateCondBr(is_callable, check_subtype, is_proc_false);

        // Check subtype - read from header at ptr-8
        builder->SetInsertPoint(check_subtype);
        Value* ptr_val = unpackPtrFromTaggedValue(val);
        Value* header_ptr = builder->CreateGEP(int8_type, ptr_val, ConstantInt::get(int64_type, eshkol::CodegenContext::headerFieldOffset(eshkol::CodegenContext::ObjectHeaderField::Subtype)));
        Value* subtype = builder->CreateLoad(int8_type, header_ptr);

        // AD_NODE=2 is NOT a procedure, everything else is
        Value* is_ad_node = builder->CreateICmpEQ(subtype,
            ConstantInt::get(int8_type, CALLABLE_SUBTYPE_AD_NODE));
        Value* is_real_proc = builder->CreateNot(is_ad_node);
        builder->CreateCondBr(is_real_proc, is_proc_true, is_proc_false);

        // True branch
        builder->SetInsertPoint(is_proc_true);
        builder->CreateBr(proc_merge);

        // False branch
        builder->SetInsertPoint(is_proc_false);
        builder->CreateBr(proc_merge);

        // Merge and phi
        builder->SetInsertPoint(proc_merge);
        PHINode* result = builder->CreatePHI(Type::getInt1Ty(*context), 2, "is_procedure");
        result->addIncoming(ConstantInt::getTrue(*context), is_proc_true);
        result->addIncoming(ConstantInt::getFalse(*context), is_proc_false);

        return packBoolToTaggedValue(result);
    }

Value* EshkolLLVMCodeGen::codegenProcedureArity(const eshkol_operations_t* op) {
        if (op->call_op.num_vars != 1) {
            eshkol_arity_error_current("procedure-arity requires exactly 1 argument");
            return nullptr;
        }
        Value* val = codegenAST(&op->call_op.variables[0]);
        if (!val) return nullptr;
        Value* tagged = ensureTaggedValue(val);
        Value* ptr_int = unpackInt64FromTaggedValue(tagged);
        Value* ptr = builder->CreateIntToPtr(ptr_int, builder->getPtrTy());

        Function* fn = function_table["eshkol_closure_get_arity"];
        if (!fn) {
            FunctionType* ft = FunctionType::get(int64_type,
                                                  {builder->getPtrTy()}, false);
            fn = Function::Create(ft, GlobalValue::ExternalLinkage,
                                  "eshkol_closure_get_arity", module.get());
            function_table["eshkol_closure_get_arity"] = fn;
        }
        Value* arity = builder->CreateCall(fn, {ptr});
        return packInt64ToTaggedValue(arity);
    }

Value* EshkolLLVMCodeGen::codegenSetPairField(const eshkol_operations_t* op, bool is_cdr_bit) {
        const char* name = is_cdr_bit ? "set-cdr!" : "set-car!";
        if (op->call_op.num_vars != 2) {
            eshkol_arity_error_current("%s requires exactly 2 arguments: pair and new-value", name);
            return nullptr;
        }

        Value* pair = codegenAST(&op->call_op.variables[0]);
        Value* new_value = codegenAST(&op->call_op.variables[1]);
        if (!pair || !new_value) return nullptr;

        Value* pair_int = safeExtractInt64(pair);
        Value* cons_ptr = builder->CreateIntToPtr(pair_int, builder->getPtrTy());
        Value* slot_flag = ConstantInt::get(int1_type, is_cdr_bit ? 1 : 0);

        // Preferred path: the replacement is a full tagged_value. Spill
        // it to an entry-block alloca and pass the pointer to the
        // tagged-value cons setter (same call used by allocConsCell).
        if (new_value->getType() == tagged_value_type) {
            // ESH-0214c region write barrier: set-car!/set-cdr! can splice a
            // region-allocated value into a pair that lives outside the region;
            // deep-promote it so it survives region_pop. Fast path (no active
            // region) is a single load+branch in the runtime helper.
            // The slot is the car (offset 0) or cdr (offset 16) of the tagged
            // cons cell that arena_tagged_cons_set_tagged_value writes.
            Value* pair_slot = builder->CreateGEP(builder->getInt8Ty(), cons_ptr,
                ConstantInt::get(Type::getInt64Ty(*context), is_cdr_bit ? 16 : 0), "pair_slot");
            Value* barriered = ctx_ ? ctx_->emitRegionWriteBarrierSlot(cons_ptr, pair_slot, new_value)
                                    : new_value;
            IRBuilderBase::InsertPoint saved_ip = builder->saveIP();
            Function* func = builder->GetInsertBlock()->getParent();
            if (func && !func->empty()) {
                BasicBlock& entry = func->getEntryBlock();
                builder->SetInsertPoint(&entry, entry.begin());
            }
            Value* tv_slot = builder->CreateAlloca(tagged_value_type, nullptr, "set_pair_tv");
            builder->restoreIP(saved_ip);
            builder->CreateStore(barriered, tv_slot);
            builder->CreateCall(getTaggedConsSetTaggedValueFunc(),
                                {cons_ptr, slot_flag, tv_slot});
            return packUnspecifiedToTaggedValue();  // ADR-0024
        }

        // Fallback: non-tagged scalar. detectValueType still classifies
        // i64/double/i1 correctly here; only the tagged_value case was
        // broken.
        TypedValue new_val_typed = detectValueType(new_value);
        uint8_t type_tag = new_val_typed.type;

        if (new_val_typed.isInt64()) {
            builder->CreateCall(getTaggedConsSetInt64Func(),
                {cons_ptr, slot_flag, new_val_typed.llvm_value,
                 ConstantInt::get(int8_type, type_tag)});
        } else if (new_val_typed.isDouble()) {
            builder->CreateCall(getTaggedConsSetDoubleFunc(),
                {cons_ptr, slot_flag, new_val_typed.llvm_value,
                 ConstantInt::get(int8_type, type_tag)});
        } else {
            builder->CreateCall(getTaggedConsSetPtrFunc(),
                {cons_ptr, slot_flag, new_val_typed.llvm_value,
                 ConstantInt::get(int8_type, type_tag)});
        }
        return packUnspecifiedToTaggedValue();  // ADR-0024
    }

Value* EshkolLLVMCodeGen::codegenSetCar(const eshkol_operations_t* op) {
        return codegenSetPairField(op, /*is_cdr_bit=*/false);
    }

Value* EshkolLLVMCodeGen::codegenSetCdr(const eshkol_operations_t* op) {
        return codegenSetPairField(op, /*is_cdr_bit=*/true);
    }

Value* EshkolLLVMCodeGen::codegenIndirectFunctionCall(Argument* func_arg, size_t arity) {
        // Create wrapper function type:
        // First param is the function pointer (as tagged_value)
        // Remaining params are the actual arguments (tagged_value each)
        std::vector<Type*> wrapper_param_types;
        wrapper_param_types.push_back(tagged_value_type);  // Function pointer
        for (size_t i = 0; i < arity; i++) {
            wrapper_param_types.push_back(tagged_value_type);  // Arguments
        }
        FunctionType* wrapper_type = FunctionType::get(tagged_value_type, wrapper_param_types, false);

        static int indirect_counter = 0;
        std::string wrapper_name = "indirect_call_" + std::to_string(indirect_counter++);

        Function* wrapper_func = Function::Create(
            wrapper_type,
            Function::InternalLinkage,
            wrapper_name,
            module.get()
        );

        BasicBlock* entry = BasicBlock::Create(*context, "entry", wrapper_func);
        IRBuilderBase::InsertPoint old_point = builder->saveIP();
        builder->SetInsertPoint(entry);

        // Get arguments
        auto arg_it = wrapper_func->arg_begin();
        Value* func_tagged = &*arg_it++;  // First arg is the function pointer

        // Extract the function pointer from the tagged_value
        Value* func_ptr_int = unpackInt64FromTaggedValue(func_tagged);
        Value* func_ptr = builder->CreateIntToPtr(func_ptr_int, PointerType::getUnqual(*context));

        // Create the function type for the indirect call (just the actual args, not the func ptr)
        std::vector<Type*> callee_param_types(arity, tagged_value_type);
        FunctionType* callee_type = FunctionType::get(tagged_value_type, callee_param_types, false);

        // Create function pointer type
        PointerType* func_ptr_type = PointerType::getUnqual(*context);
        Value* typed_func_ptr = builder->CreateBitCast(func_ptr, func_ptr_type);

        // Gather the actual arguments (skip the first which is the function pointer)
        std::vector<Value*> call_args;
        while (arg_it != wrapper_func->arg_end()) {
            call_args.push_back(&*arg_it++);
        }

        // Create indirect call
        Value* result = builder->CreateCall(callee_type, typed_func_ptr, call_args);
        builder->CreateRet(result);

        builder->restoreIP(old_point);

        // Store the function argument reference for later use when calling the wrapper
        // We need to capture the actual function value to pass to the wrapper
        symbol_table["__indirect_func_arg__"] = func_arg;

        return wrapper_func;
    }

Value* EshkolLLVMCodeGen::codegenMap(const eshkol_operations_t* op) {
        return map_->map(op);
    }

bool EshkolLLVMCodeGen::isShadowedByLocalRuntimeBinding(const std::string& name) {
        return eshkol::staticCalleeHiddenByRuntimeBinding(
            &symbol_table, &global_symbol_table, current_function, name);
    }

Value* EshkolLLVMCodeGen::resolveLambdaFunction(const eshkol_ast_t* func_ast, size_t required_arity) {
        if (!func_ast) {
            eshkol_error("resolveLambdaFunction: func_ast is nullptr");
            return nullptr;
        }

        // A named-let loop procedure that closes over variables takes one
        // capture cell per free variable after its parameters, which a fast
        // path calling it with its user arguments cannot supply. It is not
        // resolved to its function here: every consumer then evaluates the
        // name as a value, which is the closure over the loop's capture cells
        // (codegenNamedLetEscapeClosure), and calls that.
        if (func_ast->type == ESHKOL_VAR && func_ast->variable.id) {
            auto escape_it = named_let_escapes.find(func_ast->variable.id);
            if (escape_it != named_let_escapes.end() && escape_it->second.loop_func &&
                !escape_it->second.captures.empty()) {
                return nullptr;
            }
        }
        
        // Handle inline lambda expressions
        if (func_ast->type == ESHKOL_OP && func_ast->operation.op == ESHKOL_LAMBDA_OP) {
            eshkol_debug("Generating inline lambda for map/gradient/jacobian/etc.");
            Value* lambda_result = codegenLambda(&func_ast->operation);
            if (!lambda_result) {
                eshkol_error("codegenLambda returned nullptr for inline lambda");
                return nullptr;
            }

            // CLOSURE FIX FOR MAP: If codegenLambda returned a closure (packed pointer),
            // we need to get the actual Function* from the last generated lambda.
            // This allows map to call the function with the captures as additional arguments.
            if (!isa<Function>(lambda_result)) {
                // Lambda has captures and returned a closure - get the underlying function
                // The last generated lambda name is stored in eshkol::llvm_codegen_detail::lastGeneratedLambdaName()
                if (!eshkol::llvm_codegen_detail::lastGeneratedLambdaName().empty()) {
                    // Check function_table first
                    auto func_it = function_table.find(eshkol::llvm_codegen_detail::lastGeneratedLambdaName());
                    if (func_it != function_table.end() && func_it->second) {
                        eshkol_debug("Retrieved Function* %s from function_table for map",
                                    eshkol::llvm_codegen_detail::lastGeneratedLambdaName().c_str());
                        return func_it->second;
                    }
                    // Also check global_symbol_table (lambdas are stored here)
                    auto global_it = global_symbol_table.find(eshkol::llvm_codegen_detail::lastGeneratedLambdaName());
                    if (global_it != global_symbol_table.end() && global_it->second) {
                        if (isa<Function>(global_it->second)) {
                            eshkol_debug("Retrieved Function* %s from global_symbol_table for map",
                                        eshkol::llvm_codegen_detail::lastGeneratedLambdaName().c_str());
                            return global_it->second;
                        }
                    }
                }
                eshkol_warn("Could not extract function from closure for inline lambda");
            }

            eshkol_debug("Successfully generated inline lambda: %p", lambda_result);
            return lambda_result;
        }

        // Handle arithmetic operators as first-class functions (e.g., (map + v1 v2))
        if (func_ast->type == ESHKOL_OP) {
            {
                enum class AstRoute { Add, Sub, Mul, Div, OtherOperations };
                switch (eshkol::routeAstOperation(func_ast->operation.op,
                    eshkol::AstRouteGroup<AstRoute::Add, ESHKOL_ADD_OP>{},
                    eshkol::AstRouteGroup<AstRoute::Sub, ESHKOL_SUB_OP>{},
                    eshkol::AstRouteGroup<AstRoute::Mul, ESHKOL_MUL_OP>{},
                    eshkol::AstRouteGroup<AstRoute::Div, ESHKOL_DIV_OP>{},
                    eshkol::AstRouteGroup<AstRoute::OtherOperations,
                        ESHKOL_INVALID_OP, ESHKOL_COMPOSE_OP, ESHKOL_IF_OP, ESHKOL_CALL_OP,
                        ESHKOL_DEFINE_OP, ESHKOL_SEQUENCE_OP, ESHKOL_EXTERN_OP, ESHKOL_EXTERN_VAR_OP,
                        ESHKOL_LAMBDA_OP, ESHKOL_LET_OP, ESHKOL_LET_STAR_OP, ESHKOL_LETREC_OP,
                        ESHKOL_LETREC_STAR_OP, ESHKOL_AND_OP, ESHKOL_OR_OP, ESHKOL_COND_OP,
                        ESHKOL_CASE_OP, ESHKOL_MATCH_OP, ESHKOL_DO_OP, ESHKOL_WHEN_OP,
                        ESHKOL_UNLESS_OP, ESHKOL_QUOTE_OP, ESHKOL_QUASIQUOTE_OP, ESHKOL_UNQUOTE_OP,
                        ESHKOL_UNQUOTE_SPLICING_OP, ESHKOL_SET_OP, ESHKOL_DEFINE_TYPE_OP, ESHKOL_HOTT_OP, ESHKOL_IMPORT_OP,
                        ESHKOL_REQUIRE_OP, ESHKOL_PROVIDE_OP, ESHKOL_WITH_REGION_OP, ESHKOL_OWNED_OP,
                        ESHKOL_MOVE_OP, ESHKOL_BORROW_OP, ESHKOL_SHARED_OP, ESHKOL_WEAK_REF_OP,
                        ESHKOL_TENSOR_OP, ESHKOL_DIFF_OP, ESHKOL_DERIVATIVE_OP, ESHKOL_GRADIENT_OP,
                        ESHKOL_JACOBIAN_OP, ESHKOL_HESSIAN_OP, ESHKOL_DIVERGENCE_OP, ESHKOL_CURL_OP,
                        ESHKOL_LAPLACIAN_OP, ESHKOL_DIRECTIONAL_DERIV_OP, ESHKOL_TAYLOR_OP, ESHKOL_DERIVATIVE_N_OP,
                        ESHKOL_TYPE_ANNOTATION_OP, ESHKOL_FORALL_OP, ESHKOL_GUARD_OP, ESHKOL_RAISE_OP,
                        ESHKOL_LET_VALUES_OP, ESHKOL_LET_STAR_VALUES_OP, ESHKOL_VALUES_OP, ESHKOL_CALL_WITH_VALUES_OP,
                        ESHKOL_DEFINE_SYNTAX_OP, ESHKOL_LET_SYNTAX_OP, ESHKOL_LETREC_SYNTAX_OP, ESHKOL_CALL_CC_OP,
                        ESHKOL_DYNAMIC_WIND_OP, ESHKOL_LOGIC_VAR_OP, ESHKOL_UNIFY_OP, ESHKOL_MAKE_SUBST_OP,
                        ESHKOL_WALK_OP, ESHKOL_MAKE_FACT_OP, ESHKOL_MAKE_KB_OP, ESHKOL_KB_ASSERT_OP,
                        ESHKOL_KB_QUERY_OP, ESHKOL_MAKE_FACTOR_GRAPH_OP, ESHKOL_FG_ADD_FACTOR_OP, ESHKOL_FG_INFER_OP,
                        ESHKOL_FREE_ENERGY_OP, ESHKOL_EXPECTED_FREE_ENERGY_OP, ESHKOL_MAKE_WORKSPACE_OP, ESHKOL_WS_REGISTER_OP,
                        ESHKOL_WS_STEP_OP, ESHKOL_FG_UPDATE_CPT_OP, ESHKOL_FG_OBSERVE_OP, ESHKOL_LOGIC_VAR_PRED_OP,
                        ESHKOL_SUBSTITUTION_PRED_OP, ESHKOL_KB_PRED_OP, ESHKOL_FACT_PRED_OP, ESHKOL_FACTOR_GRAPH_PRED_OP,
                        ESHKOL_WORKSPACE_PRED_OP, ESHKOL_CASE_LAMBDA_OP, ESHKOL_DEFINE_RECORD_TYPE_OP, ESHKOL_PARAMETERIZE_OP,
                        ESHKOL_MAKE_PARAMETER_OP, ESHKOL_COND_EXPAND_OP, ESHKOL_INCLUDE_OP, ESHKOL_SYNTAX_ERROR_OP,
                        ESHKOL_KB_QUERY_PREFIX_OP, ESHKOL_DNC_MAKE_OP, ESHKOL_DNC_CONTENT_ADDR_OP, ESHKOL_DNC_LOC_ADDR_OP,
                        ESHKOL_DNC_READ_OP, ESHKOL_DNC_WRITE_OP, ESHKOL_DNC_ALLOC_WEIGHTS_OP, ESHKOL_DNC_READ_GRAD_OP,
                        ESHKOL_DNC_PRED_OP, ESHKOL_SDNC_PROGRAM_OP, ESHKOL_SDNC_RUN_OP, ESHKOL_SDNC_WEIGHT_GRAD_OP,
                        ESHKOL_SDNC_PARAMS_OP, ESHKOL_SDNC_SET_PARAMS_OP, ESHKOL_SDNC_IMPROVE_OP, ESHKOL_SDNC_PRED_OP,
                        ESHKOL_THE_OP
                    >{}
                )) {
                case AstRoute::Add:
                    return createBuiltinArithmeticFunction("+", required_arity > 0 ? required_arity : 2);
                case AstRoute::Sub:
                    return createBuiltinArithmeticFunction("-", required_arity > 0 ? required_arity : 2);
                case AstRoute::Mul:
                    return createBuiltinArithmeticFunction("*", required_arity > 0 ? required_arity : 2);
                case AstRoute::Div:
                    return createBuiltinArithmeticFunction("/", required_arity > 0 ? required_arity : 2);
                case AstRoute::OtherOperations:
                    break;
            }
            }
        }

        if (func_ast->type == ESHKOL_VAR) {
            std::string func_name = func_ast->variable.id;
            eshkol_debug("resolveLambdaFunction: looking for variable '%s'", func_name.c_str());

            // SHADOWING GUARD (ESH-0070 class): a function parameter or local
            // alloca binding lexically shadows any same-named top-level
            // function, so the static lookups below would silently
            // substitute the shadowed top-level function for the local
            // binding — e.g.
            //   (define fn (lambda (x) (* x 100)))
            //   (define (apply-map fn lst) (map fn lst))   ; used global fn
            // Decline static resolution — callers fall back to runtime
            // closure dispatch on the local value, which is the only
            // resolution that agrees with lexical scope. See
            // isShadowedByLocalRuntimeBinding for the exemption that keeps
            // let-bound / locally defined lambdas on the scoped static path.
            if (isShadowedByLocalRuntimeBinding(func_name)) {
                eshkol_debug("resolveLambdaFunction: '%s' is shadowed by a local "
                             "binding in '%s' — deferring to runtime dispatch",
                             func_name.c_str(),
                             current_function->getName().str().c_str());
                return nullptr;
            }

            // A top-level value binding that can be reassigned is a runtime
            // callee even when function_table still contains the lambda that
            // originally initialized it. Preserve a same-named lexical lambda
            // only when the shared storage-owner fact proves that alias is its
            // current binding.
            if (eshkol::staticCalleeTopLevelBindingIsDynamic(
                    &symbol_table, &global_symbol_table, current_function, func_name,
                    isReassignedTopLevelName(func_name.c_str()))) {
                return nullptr;
            }

            // BUILTIN FIRST-CLASS FIX: Check for builtin math functions FIRST before raw function_table lookup
            // These need wrapper functions that take/return tagged_value_type
            // SW-35 / SW-230: the second value-position route (`map`, `for-each`,
            // `filter`, `sort` resolve their procedure here) consults the same
            // table-driven wrapper as codegenVariable, at the arity the use
            // site needs -- `(map atan ys xs)` is atan at arity 2.
            if (isFirstClassMathBuiltin(func_name)) {
                const InlineBuiltinSpec* math_spec = lookupInlineBuiltin(func_name);
                size_t math_arity = required_arity > 0 ? required_arity : math_spec->arity;
                if (Function* generic = createInlineBuiltinWrapper(func_name, math_arity)) {
                    return generic;
                }
            }

            // Strategy 0: Check function_table for regular defined functions (NOT raw C builtins)
            auto direct_it = function_table.find(func_name);
            if (direct_it != function_table.end() && direct_it->second) {
                // SAFETY: Skip raw C functions - they need wrappers for first-class use
                Function* found_func = direct_it->second;
                FunctionType* ft = found_func->getFunctionType();
                // A raw C math function has signature: double -> double
                // A wrapped function has signature: tagged_value -> tagged_value
                bool is_raw_c_func = (ft->getNumParams() > 0 &&
                                      ft->getParamType(0)->isDoubleTy() &&
                                      ft->getReturnType()->isDoubleTy());
                if (!is_raw_c_func) {
                    eshkol_debug("resolveLambdaFunction: found '%s' in function_table", func_name.c_str());
                    return found_func;
                }
                // Otherwise, fall through to other strategies or wrapper creation
                eshkol_debug("resolveLambdaFunction: '%s' is raw C function, skipping", func_name.c_str());
            }

            // SCOPED LOOKUP FIX: Try scoped key FIRST to resolve local lambdas correctly
            // This prevents conflicts when multiple functions define local variables with the same name
            // (e.g., each test function defining a local 'f' lambda)
            std::string func_key = func_name + "_func";
            if (current_function) {
                std::string scoped_func_key = current_function->getName().str() + "." + func_key;
                auto scoped_it = symbol_table.find(scoped_func_key);
                if (scoped_it != symbol_table.end() && scoped_it->second) {
                    eshkol_debug("resolveLambdaFunction: found '%s' in symbol_table (scoped)", scoped_func_key.c_str());
                    if (isa<Function>(scoped_it->second)) {
                        return scoped_it->second;
                    }
                }
                scoped_it = global_symbol_table.find(scoped_func_key);
                if (scoped_it != global_symbol_table.end() && scoped_it->second) {
                    eshkol_debug("resolveLambdaFunction: found '%s' in global_symbol_table (scoped)", scoped_func_key.c_str());
                    if (isa<Function>(scoped_it->second)) {
                        return scoped_it->second;
                    }
                }
            }

            // Strategy 1: Try to find lambda function directly with _func suffix in LOCAL table
            auto func_it = symbol_table.find(func_key);
            if (func_it != symbol_table.end() && func_it->second) {
                eshkol_debug("resolveLambdaFunction: found '%s' in symbol_table", func_key.c_str());
                if (isa<Function>(func_it->second)) {
                    return func_it->second;
                }
                eshkol_debug("resolveLambdaFunction: '%s' is not a Function*", func_key.c_str());
            }

            // Strategy 2: Try global symbol table
            func_it = global_symbol_table.find(func_key);
            if (func_it != global_symbol_table.end() && func_it->second) {
                eshkol_debug("resolveLambdaFunction: found '%s' in global_symbol_table", func_key.c_str());
                if (isa<Function>(func_it->second)) {
                    return func_it->second;
                }
                eshkol_debug("resolveLambdaFunction: '%s' in global is not a Function*", func_key.c_str());
            }

            eshkol_debug("resolveLambdaFunction: '%s' not found in symbol tables", func_key.c_str());

            // Strategy 3: Try REPL context (for cross-evaluation function calls)
            Function* repl_func = tryResolveReplFunction(func_name);
            if (repl_func) {
                return repl_func;
            }
            repl_func = tryResolveReplFunction(func_key);
            if (repl_func) {
                return repl_func;
            }

            // Handle builtin functions using polymorphic arithmetic (Phase 2.4)
            // Note: For now we only support binary operations (arity 2)
            if (func_name == "+" && required_arity == 2) {
                return polymorphicAdd();
            }
            if (func_name == "*" && required_arity == 2) {
                return polymorphicMul();
            }
            if (func_name == "-" && required_arity == 2) {
                return polymorphicSub();
            }
            if (func_name == "/" && required_arity == 2) {
                return polymorphicDiv();
            }
            
            // Handle all arities with polymorphic functions
            if (func_name == "+" || func_name == "*" || func_name == "-" || func_name == "/") {
                return createBuiltinArithmeticFunction(func_name, required_arity);
            }

            // Handle comparison operators as first-class functions (for sort, etc.)
            if (func_name == "<" || func_name == ">" || func_name == "<=" ||
                func_name == ">=" || func_name == "=") {
                return createBuiltinComparisonFunction(func_name);
            }

            // Handle identity/equality predicates as first-class functions
            // (for map/filter/apply with eq?/eqv?/equal?).
            if (func_name == "eq?" || func_name == "eqv?" || func_name == "equal?") {
                return createBuiltinEqualityFunction(func_name);
            }

            // Handle predicates as first-class functions (for filter, etc.)
            if (func_name == "even?" || func_name == "odd?" || func_name == "zero?" ||
                func_name == "positive?" || func_name == "negative?" || func_name == "null?" ||
                func_name == "pair?" || func_name == "nan?" || func_name == "infinite?" ||
                func_name == "finite?") {
                return createBuiltinPredicateFunction(func_name);
            }


            // SW-173: VARIADIC BUILTINS MATERIALISE AT THE CALL SITE'S ARITY.
            //
            // `map` resolves its procedure HERE and then calls it with as
            // many arguments as it has lists (map_codegen passes num_lists as
            // required_arity), so a variadic builtin has to be wrapped at
            // THAT arity. What stood here instead was a hand-written
            // per-arity factory for `list` alone, and it built
            // `(cons a0 (cons a1 TERMINATOR))` with the terminator packed as
            // the tagged INTEGER 0 rather than nil:
            //
            //   (map list (list 1 2 3))  =>  ((1 . 0) (2 . 0) (3 . 0))
            //   (list 1)                 =>  (1)            ; call position
            //
            // improper lists that `length`, `equal?` and every list walker
            // then choked on, from a program with no error in it. That is
            // the LE-01/LE-16 failure mode once more — a SECOND, hand-written
            // implementation of a builtin drifting from the authoritative
            // one — so the fix is the LE-16 mechanism rather than a correct
            // terminator in the duplicate: generate the body from
            // codegenCall, for every variadic row rather than for `list`.
            //
            // Non-variadic rows are deliberately left alone here: their arity
            // is a property of the builtin, not of the call site, and asking
            // for `(substring s)` because someone mapped `substring` over one
            // list would turn a wrong answer into a failed compilation.
            if (required_arity > 0) {
                if (const InlineBuiltinSpec* spec = lookupInlineBuiltin(func_name)) {
                    if (spec->variadic) {
                        if (Function* generic =
                                createInlineBuiltinWrapper(func_name, required_arity)) {
                            return generic;
                        }
                        // Fall through if the lowering declined, rather than
                        // failing to resolve at all.
                    }
                }
            }

            // Handle car builtin function (for use with map)
            if (func_name == "car") {
                const std::string wrapper_name = "builtin_car_1arg";
                if (Function* existing = module->getFunction(wrapper_name)) {
                    return existing;
                }

                FunctionType* wrapper_type = FunctionType::get(
                    tagged_value_type,
                    {tagged_value_type},
                    false
                );

                Function* wrapper_func = Function::Create(
                    wrapper_type,
#ifdef _WIN32
                    Function::InternalLinkage,
#else
                    Function::LinkOnceODRLinkage,
#endif
                    wrapper_name,
                    module.get()
                );

                BasicBlock* entry = BasicBlock::Create(*context, "entry", wrapper_func);
                IRBuilderBase::InsertPoint old_point = builder->saveIP();
                builder->SetInsertPoint(entry);

                Value* arg = &*wrapper_func->arg_begin();
                // The standard library maps this wrapper over the cursors
                // of for-each. Accept both cons tags before unpacking.
                requireListArgument(arg, "car");
                Value* cons_ptr_int = unpackInt64FromTaggedValue(arg);
                Value* result = extractCarAsTaggedValue(cons_ptr_int);
                builder->CreateRet(result);

                builder->restoreIP(old_point);
                registerContextFunction(wrapper_name, wrapper_func);
                return wrapper_func;
            }

            // Handle cadr builtin function (for use with map) - car of cdr
            if (func_name == "cadr") {
                const std::string wrapper_name = "builtin_cadr_1arg";
                if (Function* existing = module->getFunction(wrapper_name)) {
                    return existing;
                }

                FunctionType* wrapper_type = FunctionType::get(
                    tagged_value_type,
                    {tagged_value_type},
                    false
                );

                Function* wrapper_func = Function::Create(
                    wrapper_type,
#ifdef _WIN32
                    Function::InternalLinkage,
#else
                    Function::LinkOnceODRLinkage,
#endif
                    wrapper_name,
                    module.get()
                );

                BasicBlock* entry = BasicBlock::Create(*context, "entry", wrapper_func);
                IRBuilderBase::InsertPoint old_point = builder->saveIP();
                builder->SetInsertPoint(entry);

                Value* arg = &*wrapper_func->arg_begin();
                Value* cons_ptr_int = unpackInt64FromTaggedValue(arg);
                Value* cons_ptr = builder->CreateIntToPtr(cons_ptr_int, builder->getPtrTy());

                // Get cdr first (is_cdr=true)
                Value* get_cdr = ConstantInt::get(int1_type, true);
                Value* cdr_ptr = builder->CreateCall(getTaggedConsGetPtrFunc(), {cons_ptr, get_cdr});

                // Then get car of cdr using extractCarAsTaggedValue
                Value* result = extractCarAsTaggedValue(cdr_ptr);
                builder->CreateRet(result);

                builder->restoreIP(old_point);
                registerContextFunction(wrapper_name, wrapper_func);
                return wrapper_func;
            }

            // Handle cdr builtin function (for use with map)
            if (func_name == "cdr") {
                const std::string wrapper_name = "builtin_cdr_1arg";
                if (Function* existing = module->getFunction(wrapper_name)) {
                    return existing;
                }

                FunctionType* wrapper_type = FunctionType::get(
                    tagged_value_type,
                    {tagged_value_type},
                    false
                );

                Function* wrapper_func = Function::Create(
                    wrapper_type,
#ifdef _WIN32
                    Function::InternalLinkage,
#else
                    Function::LinkOnceODRLinkage,
#endif
                    wrapper_name,
                    module.get()
                );

                BasicBlock* entry = BasicBlock::Create(*context, "entry", wrapper_func);
                IRBuilderBase::InsertPoint old_point = builder->saveIP();
                builder->SetInsertPoint(entry);

                Value* arg = &*wrapper_func->arg_begin();
                requireListArgument(arg, "cdr");
                Value* cons_ptr_int = unpackInt64FromTaggedValue(arg);
                // Use extractCdrAsTaggedValue for proper type handling
                Value* result = extractCdrAsTaggedValue(cons_ptr_int);
                builder->CreateRet(result);

                builder->restoreIP(old_point);
                registerContextFunction(wrapper_name, wrapper_func);
                return wrapper_func;
            }

            // Handle cons builtin function (for use with fold-right, etc.)
            if (func_name == "cons") {
                const std::string wrapper_name = "builtin_cons_2arg";
                if (Function* existing = module->getFunction(wrapper_name)) {
                    return existing;
                }

                FunctionType* wrapper_type = FunctionType::get(
                    tagged_value_type,
                    {tagged_value_type, tagged_value_type},
                    false
                );

                Function* wrapper_func = Function::Create(
                    wrapper_type,
#ifdef _WIN32
                    Function::InternalLinkage,
#else
                    Function::LinkOnceODRLinkage,
#endif
                    wrapper_name,
                    module.get()
                );

                BasicBlock* entry = BasicBlock::Create(*context, "entry", wrapper_func);
                IRBuilderBase::InsertPoint old_point = builder->saveIP();
                builder->SetInsertPoint(entry);

                auto args_it = wrapper_func->arg_begin();
                Value* car_val = &*args_it++;
                Value* cdr_val = &*args_it;

                // Create cons cell with car and cdr
                // M1 Migration: Use consolidated HEAP_PTR
                Value* new_cons = codegenTaggedArenaConsCellFromTaggedValue(car_val, cdr_val);
                Value* result = packPtrToTaggedValue(
                    builder->CreateIntToPtr(new_cons, builder->getPtrTy()),
                    ESHKOL_VALUE_HEAP_PTR);
                builder->CreateRet(result);

                builder->restoreIP(old_point);
                registerContextFunction(wrapper_name, wrapper_func);
                return wrapper_func;
            }

            // append builtin wrapper removed - now in stdlib.esk (core/list/transform.esk)

            // Handle display builtin function — first-class wrapper.
            // ABI must be tagged_value -> tagged_value because the closure
            // dispatcher and `map` cons-builder both treat the result as a
            // tagged value. The previous version returned `i64 0`, which
            // crashed `(map display lst)` when the i64 was fed back into
            // unpackDouble in the cons-cell builder.
            if (func_name == "display") {
                const std::string wrapper_name = "builtin_display_1arg";
                if (Function* existing = module->getFunction(wrapper_name)) {
                    return existing;
                }

                FunctionType* wrapper_type = FunctionType::get(
                    tagged_value_type,
                    {tagged_value_type},
                    false
                );

                Function* wrapper_func = Function::Create(
                    wrapper_type,
#ifdef _WIN32
                    Function::InternalLinkage,
#else
                    Function::LinkOnceODRLinkage,
#endif
                    wrapper_name,
                    module.get()
                );

                BasicBlock* entry = BasicBlock::Create(*context, "entry", wrapper_func);
                IRBuilderBase::InsertPoint old_point = builder->saveIP();
                builder->SetInsertPoint(entry);

                // Spill the arg to the stack so the runtime can read by ptr.
                Value* arg_tagged = &*wrapper_func->arg_begin();
                Value* arg_ptr = builder->CreateAlloca(tagged_value_type, nullptr, "display_arg");
                builder->CreateStore(arg_tagged, arg_ptr);

                // Use the runtime helper directly (bypasses any context-state
                // dependency on eshkol_display_value_func being initialised).
                FunctionType* rt_type = FunctionType::get(
                    Type::getVoidTy(*context),
                    {PointerType::getUnqual(*context)},
                    false);
                FunctionCallee rt_fn = module->getOrInsertFunction(
                    "eshkol_display_value", rt_type);
                builder->CreateCall(rt_fn, {arg_ptr});

                // Return tagged null — display has no useful result.
                builder->CreateRet(packNullToTaggedValue());

                builder->restoreIP(old_point);
                registerContextFunction(wrapper_name, wrapper_func);

                return wrapper_func;
            }
            
        }
        
        return nullptr;
    }

Value* EshkolLLVMCodeGen::codegenApply(const eshkol_operations_t* op) {
        // ESH-0227: proper tail call through `apply`. `(apply f a1 ... aM
        // (list b1 ... bK))`, where `f` names the enclosing function's active
        // TCO loop and the total spelled-out argument count (M + K) matches the
        // loop's arity, is a legitimate R7RS tail call. Lower it to the very
        // same loop back-edge a direct `(f a1 ... aM b1 ... bK)` self-call
        // gets, instead of a genuine (stack-growing) call — otherwise using
        // `apply` as a loop's back-edge overflows the native stack (one frame
        // per iteration) regardless of the target's body.
        //
        // Only fires when every argument is statically spelled: any leading
        // apply operands plus a final `(list ...)` literal tail. A
        // dynamically-shaped final list (or a non-list last operand) falls
        // through to the normal, correctly non-tail apply path below. The
        // whole-function tail analysis (allSelfCallsInTailPosition, ESH-0227)
        // guarantees TCO is only enabled here when this apply-self-call is
        // genuinely in tail position, so emitting the branch is sound.
        if (Value* tco_result = tryApplyTailCall(op)) {
            return tco_result;
        }
        return call_apply_->apply(op);
    }

Value* EshkolLLVMCodeGen::tryApplyTailCall(const eshkol_operations_t* op) {
        if (!binding_) return nullptr;
        // (apply proc last) needs at least the procedure + one final list.
        if (op->call_op.num_vars < 2) return nullptr;

        // First operand must be a bare variable naming the active TCO loop.
        const eshkol_ast_t* proc = &op->call_op.variables[0];
        if (proc->type != ESHKOL_VAR || !proc->variable.id) return nullptr;
        if (!binding_->isTCOActive(proc->variable.id)) return nullptr;

        // Final operand must be a `(list ...)` literal so every element is a
        // compile-time-known argument node (no runtime list walking).
        const eshkol_ast_t* last = &op->call_op.variables[op->call_op.num_vars - 1];
        if (last->type != ESHKOL_OP || last->operation.op != ESHKOL_CALL_OP) {
            return nullptr;
        }
        const eshkol_operations_t& list_call = last->operation;
        if (!list_call.call_op.func ||
            list_call.call_op.func->type != ESHKOL_VAR ||
            !list_call.call_op.func->variable.id ||
            std::string(list_call.call_op.func->variable.id) != "list") {
            return nullptr;
        }

        // Assemble the full argument list: leading apply operands (between the
        // procedure and the final list), then the list literal's elements.
        std::vector<const eshkol_ast_t*> arg_nodes;
        for (uint64_t i = 1; i + 1 < op->call_op.num_vars; i++) {
            arg_nodes.push_back(&op->call_op.variables[i]);
        }
        for (uint64_t i = 0; i < list_call.call_op.num_vars; i++) {
            arg_nodes.push_back(&list_call.call_op.variables[i]);
        }

        auto& tco_ctx = binding_->getTCOContext();
        if (arg_nodes.size() != tco_ctx.param_allocas.size()) {
            // Arity does not match the loop — not a valid loop back-edge; let
            // the normal apply path handle it (and report any real error).
            return nullptr;
        }
        return emitTCOBackEdge(arg_nodes, tco_ctx);
    }

Value* EshkolLLVMCodeGen::emitApplyForwardRef(const std::string& func_name, Value* list_int) {
        if (!eshkol::llvm_codegen_detail::replModeEnabled()) return nullptr;

        size_t arity = 0;
        bool registered = false;
        bool is_repl_user_function = false;
        bool is_variadic = false;
        size_t fixed_params = 0;
        {
            std::lock_guard<std::mutex> lock(eshkol::llvm_codegen_detail::replMutex());
            auto it = eshkol::llvm_codegen_detail::replFunctionArities().find(func_name);
            if (it != eshkol::llvm_codegen_detail::replFunctionArities().end()) {
                arity = it->second;
                registered = true;
            }
            // The arity registry is also populated for native stdlib
            // procedures so that their REPL callable metadata is available.
            // Only Scheme functions defined in a prior REPL batch have a
            // __repl_fwd_<name> slot. Sending a stdlib name down this path
            // creates an unresolved external slot (for example, append).
            is_repl_user_function =
                eshkol::llvm_codegen_detail::replUserFunctionNames().count(func_name) > 0 &&
                eshkol::llvm_codegen_detail::replUserVariableNames().count(func_name) == 0;
            auto vit = eshkol::llvm_codegen_detail::replVariadicFunctions().find(func_name);
            if (vit != eshkol::llvm_codegen_detail::replVariadicFunctions().end() && vit->second.second) {
                is_variadic = true;
                fixed_params = vit->second.first;
            }
        }
        if (!registered || !is_repl_user_function) return nullptr;

        size_t fn_param_count = is_variadic ? (fixed_params + 1) : arity;

        // Function signature matches what direct-call uses for the
        // forward-ref slot.
        std::vector<Type*> param_types(fn_param_count, tagged_value_type);
        FunctionType* func_type = FunctionType::get(tagged_value_type, param_types, false);

        std::string global_ptr_name = "__repl_fwd_" + func_name;
        GlobalVariable* func_ptr_global = module->getGlobalVariable(global_ptr_name);
        if (!func_ptr_global) {
            func_ptr_global = new GlobalVariable(
                *module, ptr_type, /*isConstant=*/false,
                GlobalValue::ExternalLinkage, /*Initializer=*/nullptr,
                global_ptr_name);
        }

        Function* cons_get_ptr = mem->getTaggedConsGetPtr();

        // Extract fixed-arg-count positional args from the runtime list.
        // For each slot, if the list is null fill with NULL; else extract
        // car and advance to cdr. This mirrors applyUserFunction's loop.
        size_t extract_count = is_variadic ? fixed_params : arity;
        std::vector<Value*> call_args;
        Value* current = list_int;
        for (size_t i = 0; i < extract_count; i++) {
            Function* parent = builder->GetInsertBlock()->getParent();
            BasicBlock* has_elem = BasicBlock::Create(*context, "fwd_apply_has", parent);
            BasicBlock* no_elem  = BasicBlock::Create(*context, "fwd_apply_no",  parent);
            BasicBlock* cont     = BasicBlock::Create(*context, "fwd_apply_ct",  parent);

            Value* is_null = builder->CreateICmpEQ(current, ConstantInt::get(int64_type, 0));
            builder->CreateCondBr(is_null, no_elem, has_elem);

            builder->SetInsertPoint(no_elem);
            Value* default_val = packNullToTaggedValue();
            builder->CreateBr(cont);

            builder->SetInsertPoint(has_elem);
            Value* cons_ptr = builder->CreateIntToPtr(current, ptr_type);
            Value* elem = extractConsCarAsTaggedValue(cons_ptr);
            Value* is_cdr = ConstantInt::get(int1_type, 1);
            Value* next = builder->CreateCall(cons_get_ptr, {cons_ptr, is_cdr});
            BasicBlock* has_exit = builder->GetInsertBlock();
            builder->CreateBr(cont);

            builder->SetInsertPoint(cont);
            PHINode* arg_phi = builder->CreatePHI(tagged_value_type, 2, "fwd_apply_arg");
            arg_phi->addIncoming(default_val, no_elem);
            arg_phi->addIncoming(elem, has_exit);
            PHINode* next_phi = builder->CreatePHI(int64_type, 2, "fwd_apply_next");
            next_phi->addIncoming(ConstantInt::get(int64_type, 0), no_elem);
            next_phi->addIncoming(next, has_exit);

            call_args.push_back(arg_phi);
            current = next_phi;
        }

        if (is_variadic) {
            // Pass remaining list (already cons cells) as the trailing rest arg.
            Value* rest_tagged = packPtrToTaggedValue(current, ESHKOL_VALUE_HEAP_PTR);
            call_args.push_back(rest_tagged);
        }

        Value* func_ptr = builder->CreateLoad(ptr_type, func_ptr_global, func_name + "_fwd_ptr");
        return builder->CreateCall(func_type, func_ptr, call_args, func_name + "_fwd_apply");
    }

Value* EshkolLLVMCodeGen::codegenListStar(const eshkol_operations_t* op) {
        if (op->call_op.num_vars == 0) {
            eshkol_warn("list* requires at least 1 argument");
            return nullptr;
        }
        
        // Single argument case: just return the argument itself
        if (op->call_op.num_vars == 1) {
            return codegenAST(&op->call_op.variables[0]);
        }
        
        // Multiple arguments: build improper list where last element is the terminal
        // (list* 1 2 3 4) => (1 . (2 . (3 . 4)))  (4 is terminal, not null)
        
        // Start with the last element as terminal.  Keep the full tagged value
        // here: a proper-list terminal is already a HEAP_PTR tagged_value, and
        // reducing it through detectValueType() would reclassify its payload as
        // an INT64 before storing the cdr.
        Value* result_tagged = ensureTaggedValue(
            codegenAST(&op->call_op.variables[op->call_op.num_vars - 1]));
        
        // Build cons chain from second-to-last element backwards to first
        for (int64_t i = op->call_op.num_vars - 2; i >= 0; i--) {
            Value* element = codegenAST(&op->call_op.variables[i]);
            if (element) {
                // Create the cons cell from complete tagged values so both the
                // element and the terminal retain their runtime type tags.
                Value* element_tagged = ensureTaggedValue(element);
                Value* cons_cell = codegenTaggedArenaConsCellFromTaggedValue(
                    element_tagged, result_tagged);
                result_tagged = packPtrToTaggedValue(cons_cell, ESHKOL_VALUE_HEAP_PTR);
            }
        }

        return result_tagged;
    }

Value* EshkolLLVMCodeGen::codegenAcons(const eshkol_operations_t* op) {
        if (op->call_op.num_vars != 3) {
            eshkol_arity_error_current("acons requires exactly 3 arguments: key, value, and alist");
            return nullptr;
        }
        
        Value* key = codegenAST(&op->call_op.variables[0]);
        Value* value = codegenAST(&op->call_op.variables[1]);
        Value* alist = codegenAST(&op->call_op.variables[2]);
        
        if (!key || !value || !alist) return nullptr;
        
        // Preserve full runtime tagged-value fidelity for key, value, and alist.
        Value* key_tv = ensureTaggedValue(key);
        Value* val_tv = ensureTaggedValue(value);
        Value* alist_tv = ensureTaggedValue(alist);
        Value* new_pair_i64 = codegenTaggedArenaConsCellFromTaggedValue(key_tv, val_tv);
        Value* new_pair_tv = packPtrToTaggedValue(new_pair_i64, ESHKOL_VALUE_HEAP_PTR);
        Value* new_alist_i64 = codegenTaggedArenaConsCellFromTaggedValue(new_pair_tv, alist_tv);
        return packPtrToTaggedValue(new_alist_i64, ESHKOL_VALUE_HEAP_PTR);
    }

Value* EshkolLLVMCodeGen::codegenSplitAt(const eshkol_operations_t* op) {
        if (op->call_op.num_vars != 2) {
            eshkol_arity_error_current("split-at requires exactly 2 arguments: list and index");
            return nullptr;
        }
        
        Value* list_raw = codegenAST(&op->call_op.variables[0]);
        Value* index_raw = codegenAST(&op->call_op.variables[1]);
        if (!list_raw || !index_raw) return nullptr;

        // CRITICAL FIX: Safely extract i64 from possibly-tagged value
        Value* list = safeExtractInt64(list_raw);
        Value* index = safeExtractInt64(index_raw);

        Function* current_func = builder->GetInsertBlock()->getParent();

        // CRITICAL FIX: Do not use arena scoping - split-at results must persist
        // Arena scoping causes memory corruption by resetting used pointer

        // Initialize result lists: prefix and suffix
        Value* prefix_head = builder->CreateAlloca(int64_type, nullptr, "splitat_prefix_head");
        Value* prefix_tail = builder->CreateAlloca(int64_type, nullptr, "splitat_prefix_tail");
        Value* current_input = builder->CreateAlloca(int64_type, nullptr, "splitat_current");
        Value* counter = builder->CreateAlloca(int64_type, nullptr, "splitat_counter");
        
        builder->CreateStore(ConstantInt::get(int64_type, 0), prefix_head);
        builder->CreateStore(ConstantInt::get(int64_type, 0), prefix_tail);
        builder->CreateStore(list, current_input);
        builder->CreateStore(ConstantInt::get(int64_type, 0), counter);
        
        // Create loop blocks
        BasicBlock* loop_condition = BasicBlock::Create(*context, "splitat_loop_cond", current_func);
        BasicBlock* loop_body = BasicBlock::Create(*context, "splitat_loop_body", current_func);
        BasicBlock* loop_exit = BasicBlock::Create(*context, "splitat_loop_exit", current_func);
        
        builder->CreateBr(loop_condition);
        
        // Loop condition: check if counter < index AND current != null
        builder->SetInsertPoint(loop_condition);
        Value* count_val = builder->CreateLoad(int64_type, counter);
        Value* current_val = builder->CreateLoad(int64_type, current_input);
        
        Value* count_less = builder->CreateICmpULT(count_val, index);
        Value* current_not_null = builder->CreateICmpNE(current_val, ConstantInt::get(int64_type, 0));
        Value* continue_loop = builder->CreateAnd(count_less, current_not_null);
        
        builder->CreateCondBr(continue_loop, loop_body, loop_exit);
        
        // Loop body: take current element for prefix and advance
        builder->SetInsertPoint(loop_body);
        
        Value* input_cons_ptr = builder->CreateIntToPtr(current_val, builder->getPtrTy());
        
        // Copy the element, complete with its type, into the prefix.
        Value* input_element_tagged = extractCarAsTaggedValue(current_val);
        Value* new_prefix_cons = codegenTaggedArenaConsCellCopying(
            input_element_tagged, packNullToTaggedValue());
        
        // Update prefix list (similar to take)
        Value* prefix_head_val = builder->CreateLoad(int64_type, prefix_head);
        Value* prefix_head_empty = builder->CreateICmpEQ(prefix_head_val, ConstantInt::get(int64_type, 0));
        
        BasicBlock* set_prefix_head = BasicBlock::Create(*context, "splitat_set_prefix_head", current_func);
        BasicBlock* update_prefix_tail = BasicBlock::Create(*context, "splitat_update_prefix_tail", current_func);
        BasicBlock* continue_splitat = BasicBlock::Create(*context, "splitat_continue", current_func);
        
        builder->CreateCondBr(prefix_head_empty, set_prefix_head, update_prefix_tail);
        
        builder->SetInsertPoint(set_prefix_head);
        builder->CreateStore(new_prefix_cons, prefix_head);
        builder->CreateStore(new_prefix_cons, prefix_tail);
        builder->CreateBr(continue_splitat);
        
        builder->SetInsertPoint(update_prefix_tail);
        Value* prefix_tail_val = builder->CreateLoad(int64_type, prefix_tail);
        Value* prefix_tail_cons_ptr = builder->CreateIntToPtr(prefix_tail_val, builder->getPtrTy());
        
        // Use getTaggedConsSetPtrFunc() to set cdr
        // M1 Migration: Use consolidated HEAP_PTR
        Value* is_cdr_set = ConstantInt::get(int1_type, 1);
        Value* ptr_type_tag = ConstantInt::get(int8_type, ESHKOL_VALUE_HEAP_PTR);
        builder->CreateCall(getTaggedConsSetPtrFunc(),
            {prefix_tail_cons_ptr, is_cdr_set, new_prefix_cons, ptr_type_tag});
        builder->CreateStore(new_prefix_cons, prefix_tail);
        builder->CreateBr(continue_splitat);
        
        // Continue: move to next input element and increment counter
        builder->SetInsertPoint(continue_splitat);
        
        // Use getTaggedConsGetPtrFunc() to get cdr
        Value* is_cdr_get = ConstantInt::get(int1_type, 1);
        Value* input_cdr = builder->CreateCall(getTaggedConsGetPtrFunc(),
            {input_cons_ptr, is_cdr_get});
        builder->CreateStore(input_cdr, current_input);
        
        Value* new_count = builder->CreateAdd(count_val, ConstantInt::get(int64_type, 1));
        builder->CreateStore(new_count, counter);
        
        builder->CreateBr(loop_condition);
        
        // Loop exit: return pair of (prefix . suffix)
        builder->SetInsertPoint(loop_exit);
        Value* final_prefix = builder->CreateLoad(int64_type, prefix_head);
        Value* final_suffix = builder->CreateLoad(int64_type, current_input);
        
        // Create result pair: (prefix . suffix) with type preservation
        TypedValue prefix_typed = TypedValue(final_prefix,
            final_prefix == ConstantInt::get(int64_type, 0) ? ESHKOL_VALUE_NULL : ESHKOL_VALUE_HEAP_PTR, true);
        TypedValue suffix_typed = TypedValue(final_suffix,
            final_suffix == ConstantInt::get(int64_type, 0) ? ESHKOL_VALUE_NULL : ESHKOL_VALUE_HEAP_PTR, true);
        Value* result_pair = codegenTaggedArenaConsCell(prefix_typed, suffix_typed);

        // CRITICAL FIX: No arena scope cleanup - cons cells must persist
        // Wrap raw i64 ptr as HEAP_PTR tagged value (see list*/acons notes).
        Value* result_pair_ptr = builder->CreateIntToPtr(result_pair, ptr_type);
        return tagged_->packHeapPtr(result_pair_ptr);
    }

Value* EshkolLLVMCodeGen::codegenRemove(const eshkol_operations_t* op, const std::string& comparison_type) {
        if (op->call_op.num_vars != 2) {
            eshkol_arity_error_current("remove requires exactly 2 arguments: item/predicate and list");
            return nullptr;
        }

        // (remove pred list) removes the elements pred accepts; (remove item
        // list) removes the elements equal to item under the comparison this
        // entry point names (remove: equal?, remv: eqv?, remq: eq?).
        //
        // A predicate is called directly only when resolveLambdaFunction
        // resolves it statically: an inline lambda, or a name whose binding is
        // a never-reassigned lambda in scope (static_callee_binding.h). A
        // procedure that captures variables is called through its closure
        // value, as reduce does. Every other operand is evaluated once and
        // dispatched on at runtime: a procedure value is called, anything else
        // is compared.
        const eshkol_ast_t* first_arg = &op->call_op.variables[0];
        Function* pred_func = nullptr;
        const bool allows_predicate = comparison_type == "equal";
        if (allows_predicate &&
            ((first_arg->type == ESHKOL_OP && first_arg->operation.op == ESHKOL_LAMBDA_OP) ||
             first_arg->type == ESHKOL_VAR)) {
            Value* proc = resolveLambdaFunction(first_arg, 1);
            pred_func = proc ? dyn_cast<Function>(proc) : nullptr;
            if (pred_func &&
                (eshkol::functionHasCaptureParameters(pred_func) ||
                 pred_func->arg_size() != 1 ||
                 pred_func->getFunctionType()->getParamType(0) != tagged_value_type ||
                 pred_func->getReturnType() != tagged_value_type)) {
                pred_func = nullptr;
            }
        }

        Value* list = codegenAST(&op->call_op.variables[1]);
        if (!list) return nullptr;
        Value* list_int = safeExtractInt64(list);

        Value* item_tagged = nullptr;
        Value* item_is_callable = nullptr;
        Function* item_equal = nullptr;
        if (!pred_func) {
            Value* item = codegenAST(first_arg);
            if (!item) return nullptr;
            item_tagged = ensureTaggedValue(item);
            if (allows_predicate) {
                Value* item_base = getBaseType(getTaggedValueType(item_tagged));
                item_is_callable = builder->CreateICmpEQ(item_base,
                    ConstantInt::get(int8_type, ESHKOL_VALUE_CALLABLE));
            }
            const char* equivalence = comparison_type == "eq" ? "eq?"
                                    : comparison_type == "eqv" ? "eqv?"
                                    : "equal?";
            item_equal = createBuiltinEqualityFunction(equivalence);
            if (!item_equal) {
                eshkol_error("remove: failed to materialise %s for element comparison", equivalence);
                return nullptr;
            }
        }

        Function* current_func = builder->GetInsertBlock()->getParent();

        // CRITICAL FIX: Do not use arena scoping - remove results must persist
        // Arena scoping causes memory corruption by resetting used pointer

        // Initialize result list
        Value* result_head = builder->CreateAlloca(int64_type, nullptr, "remove_result_head");
        Value* result_tail = builder->CreateAlloca(int64_type, nullptr, "remove_result_tail");
        Value* current_input = builder->CreateAlloca(int64_type, nullptr, "remove_current");

        builder->CreateStore(ConstantInt::get(int64_type, 0), result_head);
        builder->CreateStore(ConstantInt::get(int64_type, 0), result_tail);
        builder->CreateStore(list_int, current_input);

        // Create loop blocks
        BasicBlock* loop_condition = BasicBlock::Create(*context, "remove_loop_cond", current_func);
        BasicBlock* loop_body = BasicBlock::Create(*context, "remove_loop_body", current_func);
        BasicBlock* skip_element = BasicBlock::Create(*context, "remove_skip_elem", current_func);
        BasicBlock* keep_element = BasicBlock::Create(*context, "remove_keep_elem", current_func);
        BasicBlock* loop_exit = BasicBlock::Create(*context, "remove_loop_exit", current_func);

        builder->CreateBr(loop_condition);

        // Loop condition: check if current_input != null
        builder->SetInsertPoint(loop_condition);
        Value* current_val = builder->CreateLoad(int64_type, current_input);
        Value* is_not_null = builder->CreateICmpNE(current_val, ConstantInt::get(int64_type, 0));
        builder->CreateCondBr(is_not_null, loop_body, loop_exit);

        // Loop body: get current element and check if it should be removed
        builder->SetInsertPoint(loop_body);

        Value* input_cons_ptr = builder->CreateIntToPtr(current_val, builder->getPtrTy());
        Value* input_element_tagged = extractCarAsTaggedValue(current_val);

        // Determine if element should be removed. A predicate's answer is
        // tested with Scheme truthiness: only #f keeps the element.
        Value* is_match = nullptr;
        if (pred_func) {
            Value* pred_result = builder->CreateCall(pred_func, {input_element_tagged});
            is_match = isTruthy(ensureTaggedValue(pred_result));
        } else if (!allows_predicate) {
            is_match = isTruthy(builder->CreateCall(item_equal, {input_element_tagged, item_tagged}));
        } else {
            BasicBlock* pred_call_bb = BasicBlock::Create(*context, "remove_pred_call", current_func);
            BasicBlock* item_cmp_bb = BasicBlock::Create(*context, "remove_item_cmp", current_func);
            BasicBlock* match_merge_bb = BasicBlock::Create(*context, "remove_match_merge", current_func);
            builder->CreateCondBr(item_is_callable, pred_call_bb, item_cmp_bb);

            builder->SetInsertPoint(pred_call_bb);
            Value* rt_pred_result = codegenClosureCall(item_tagged, {input_element_tagged}, "remove");
            if (!rt_pred_result) {
                eshkol_error("remove: closure dispatch failed");
                return nullptr;
            }
            Value* rt_pred_match = isTruthy(ensureTaggedValue(rt_pred_result));
            BasicBlock* pred_call_end = builder->GetInsertBlock();
            builder->CreateBr(match_merge_bb);

            builder->SetInsertPoint(item_cmp_bb);
            Value* equal_result = builder->CreateCall(item_equal, {input_element_tagged, item_tagged});
            Value* item_cmp_match = isTruthy(equal_result);
            BasicBlock* item_cmp_end = builder->GetInsertBlock();
            builder->CreateBr(match_merge_bb);

            builder->SetInsertPoint(match_merge_bb);
            PHINode* match_phi = builder->CreatePHI(int1_type, 2, "remove_is_match");
            match_phi->addIncoming(rt_pred_match, pred_call_end);
            match_phi->addIncoming(item_cmp_match, item_cmp_end);
            is_match = match_phi;
        }

        // If it matches (predicate true or equals item), skip it; otherwise keep it
        builder->CreateCondBr(is_match, skip_element, keep_element);

        // Keep element: copy it, complete with its type, into the result.
        builder->SetInsertPoint(keep_element);
        Value* new_result_cons = codegenTaggedArenaConsCellCopying(
            input_element_tagged, packNullToTaggedValue());
        
        // Update result list
        Value* head_val = builder->CreateLoad(int64_type, result_head);
        Value* head_is_empty = builder->CreateICmpEQ(head_val, ConstantInt::get(int64_type, 0));
        
        BasicBlock* set_head = BasicBlock::Create(*context, "remove_set_head", current_func);
        BasicBlock* update_tail = BasicBlock::Create(*context, "remove_update_tail", current_func);
        
        builder->CreateCondBr(head_is_empty, set_head, update_tail);
        
        builder->SetInsertPoint(set_head);
        builder->CreateStore(new_result_cons, result_head);
        builder->CreateStore(new_result_cons, result_tail);
        builder->CreateBr(skip_element);
        
        builder->SetInsertPoint(update_tail);
        Value* tail_val = builder->CreateLoad(int64_type, result_tail);
        Value* tail_cons_ptr = builder->CreateIntToPtr(tail_val, builder->getPtrTy());
        
        // Use getTaggedConsSetPtrFunc() to set cdr
        // M1 Migration: Use consolidated HEAP_PTR
        Value* is_cdr_set = ConstantInt::get(int1_type, 1);
        Value* ptr_type_tag = ConstantInt::get(int8_type, ESHKOL_VALUE_HEAP_PTR);
        builder->CreateCall(getTaggedConsSetPtrFunc(),
            {tail_cons_ptr, is_cdr_set, new_result_cons, ptr_type_tag});
        builder->CreateStore(new_result_cons, result_tail);
        builder->CreateBr(skip_element);
        
        // Skip element: move to next input element (for both keep and remove cases)
        builder->SetInsertPoint(skip_element);
        
        // Use getTaggedConsGetPtrFunc() to get cdr
        Value* is_cdr_get = ConstantInt::get(int1_type, 1);
        Value* input_cdr = builder->CreateCall(getTaggedConsGetPtrFunc(),
            {input_cons_ptr, is_cdr_get});
        builder->CreateStore(input_cdr, current_input);
        
        builder->CreateBr(loop_condition);
        
        // Loop exit: return result
        builder->SetInsertPoint(loop_exit);
        Value* final_result = builder->CreateLoad(int64_type, result_head);

        // CRITICAL FIX: No arena scope cleanup - cons cells must persist

        // FIX: Pack result as proper tagged value
        // M1 Migration: Use consolidated HEAP_PTR
        Value* result_is_empty = builder->CreateICmpEQ(final_result, ConstantInt::get(int64_type, 0));

        // Create null tagged value
        Value* null_tagged = packNullToTaggedValue();

        // Create HEAP_PTR tagged value (consolidated format)
        Value* cons_tagged = packPtrToTaggedValue(
            builder->CreateIntToPtr(final_result, builder->getPtrTy()),
            ESHKOL_VALUE_HEAP_PTR);

        // Select appropriate tagged value
        Value* result = builder->CreateSelect(result_is_empty, null_tagged, cons_tagged);

        return result;
    }

Value* EshkolLLVMCodeGen::codegenLast(const eshkol_operations_t* op) {
        if (op->call_op.num_vars != 1) {
            eshkol_arity_error_current("last requires exactly 1 argument: list");
            return nullptr;
        }

        Value* list_raw = codegenAST(&op->call_op.variables[0]);
        if (!list_raw) return nullptr;
        // CRITICAL FIX: Safely extract i64 from possibly-tagged value
        Value* list = safeExtractInt64(list_raw);

        Function* current_func = builder->GetInsertBlock()->getParent();

        // Check if list is empty
        Value* list_is_empty = builder->CreateICmpEQ(list, ConstantInt::get(int64_type, 0));
        
        BasicBlock* empty_case = BasicBlock::Create(*context, "last_empty", current_func);
        BasicBlock* traverse_case = BasicBlock::Create(*context, "last_traverse", current_func);
        BasicBlock* loop_condition = BasicBlock::Create(*context, "last_loop_cond", current_func);
        BasicBlock* loop_body = BasicBlock::Create(*context, "last_loop_body", current_func);
        BasicBlock* loop_exit = BasicBlock::Create(*context, "last_loop_exit", current_func);
        BasicBlock* final_block = BasicBlock::Create(*context, "last_final", current_func);
        
        builder->CreateCondBr(list_is_empty, empty_case, traverse_case);
        
        // Empty case: return null (0)
        builder->SetInsertPoint(empty_case);
        Value* null_tagged_for_empty = packNullToTaggedValue();  // CRITICAL FIX: Create before branching!
        builder->CreateBr(final_block);
        
        // Traverse case: find last element
        builder->SetInsertPoint(traverse_case);
        
        // Initialize current and previous pointers
        Value* current_ptr = builder->CreateAlloca(int64_type, nullptr, "last_current");
        Value* previous_ptr = builder->CreateAlloca(int64_type, nullptr, "last_previous");
        
        builder->CreateStore(list, current_ptr);
        builder->CreateStore(ConstantInt::get(int64_type, 0), previous_ptr);
        
        builder->CreateBr(loop_condition);
        
        // Loop condition: check if current != null
        builder->SetInsertPoint(loop_condition);
        Value* current_val = builder->CreateLoad(int64_type, current_ptr);
        Value* current_not_null = builder->CreateICmpNE(current_val, ConstantInt::get(int64_type, 0));
        builder->CreateCondBr(current_not_null, loop_body, loop_exit);
        
        // Loop body: advance to next element
        builder->SetInsertPoint(loop_body);
        
        // Store current as previous
        builder->CreateStore(current_val, previous_ptr);
        
        Value* cons_ptr = builder->CreateIntToPtr(current_val, builder->getPtrTy());
        Value* is_cdr = ConstantInt::get(int1_type, 1);
        Value* cdr_val = builder->CreateCall(getTaggedConsGetPtrFunc(), {cons_ptr, is_cdr});
        builder->CreateStore(cdr_val, current_ptr);
        
        builder->CreateBr(loop_condition);
        
        builder->SetInsertPoint(loop_exit);
        Value* last_cons = builder->CreateLoad(int64_type, previous_ptr);
        
        // CRITICAL FIX: Use extractCarAsTaggedValue - no bitcast needed!
        // Extract last element as tagged_value (preserves type correctly)
        Value* last_element_tagged = extractCarAsTaggedValue(last_cons);
        BasicBlock* actual_loop_exit = builder->GetInsertBlock();  // CAPTURE ACTUAL PREDECESSOR!
        builder->CreateBr(final_block);
        
        // Final result selection - return tagged_value
        // CRITICAL FIX: PHI nodes must be first in basic block!
        builder->SetInsertPoint(final_block);
        PHINode* phi = builder->CreatePHI(tagged_value_type, 2, "last_result");
        phi->addIncoming(null_tagged_for_empty, empty_case); // null for empty list
        phi->addIncoming(last_element_tagged, actual_loop_exit);  // USE ACTUAL PREDECESSOR!
        
        return phi;
    }

Value* EshkolLLVMCodeGen::codegenLastPair(const eshkol_operations_t* op) {
        if (op->call_op.num_vars != 1) {
            eshkol_arity_error_current("last-pair requires exactly 1 argument: list");
            return nullptr;
        }

        Value* list_raw = codegenAST(&op->call_op.variables[0]);
        if (!list_raw) return nullptr;
        // CRITICAL FIX: Safely extract i64 from possibly-tagged value
        Value* list = safeExtractInt64(list_raw);

        Function* current_func = builder->GetInsertBlock()->getParent();

        // Check if list is empty
        Value* list_is_empty = builder->CreateICmpEQ(list, ConstantInt::get(int64_type, 0));
        
        BasicBlock* empty_case = BasicBlock::Create(*context, "lastpair_empty", current_func);
        BasicBlock* traverse_case = BasicBlock::Create(*context, "lastpair_traverse", current_func);
        BasicBlock* loop_condition = BasicBlock::Create(*context, "lastpair_loop_cond", current_func);
        BasicBlock* loop_body = BasicBlock::Create(*context, "lastpair_loop_body", current_func);
        BasicBlock* loop_exit = BasicBlock::Create(*context, "lastpair_loop_exit", current_func);
        BasicBlock* final_block = BasicBlock::Create(*context, "lastpair_final", current_func);
        
        builder->CreateCondBr(list_is_empty, empty_case, traverse_case);
        
        // Empty case: return null (0)
        builder->SetInsertPoint(empty_case);
        builder->CreateBr(final_block);
        
        // Traverse case: find last pair (cons cell where cdr is null)
        builder->SetInsertPoint(traverse_case);
        
        // Initialize current pointer
        Value* current_ptr = builder->CreateAlloca(int64_type, nullptr, "lastpair_current");
        builder->CreateStore(list, current_ptr);
        
        builder->CreateBr(loop_condition);
        
        builder->SetInsertPoint(loop_condition);
        Value* current_val = builder->CreateLoad(int64_type, current_ptr);
        
        Value* cons_ptr = builder->CreateIntToPtr(current_val, builder->getPtrTy());
        Value* is_cdr = ConstantInt::get(int1_type, 1);
        Value* cdr_val = builder->CreateCall(getTaggedConsGetPtrFunc(), {cons_ptr, is_cdr});
        
        // Check if cdr is null (this is the last pair)
        Value* cdr_is_null = builder->CreateICmpEQ(cdr_val, ConstantInt::get(int64_type, 0));
        builder->CreateCondBr(cdr_is_null, loop_exit, loop_body);
        
        // Loop body: advance to next element
        builder->SetInsertPoint(loop_body);
        builder->CreateStore(cdr_val, current_ptr);
        builder->CreateBr(loop_condition);
        
        // Loop exit: current contains the last pair
        builder->SetInsertPoint(loop_exit);
        Value* last_pair = builder->CreateLoad(int64_type, current_ptr);
        builder->CreateBr(final_block);
        
        // Final result selection
        builder->SetInsertPoint(final_block);
        PHINode* phi = builder->CreatePHI(int64_type, 2, "lastpair_result");
        phi->addIncoming(ConstantInt::get(int64_type, 0), empty_case); // null for empty list
        phi->addIncoming(last_pair, loop_exit);

        // FIX: Pack result as proper tagged value
        // M1 Migration: Use consolidated HEAP_PTR
        Value* result_is_empty = builder->CreateICmpEQ(phi, ConstantInt::get(int64_type, 0));

        // Create null tagged value
        Value* null_tagged = packNullToTaggedValue();

        // Create HEAP_PTR tagged value (consolidated format)
        Value* cons_tagged = packPtrToTaggedValue(
            builder->CreateIntToPtr(phi, builder->getPtrTy()),
            ESHKOL_VALUE_HEAP_PTR);

        // Select appropriate tagged value
        Value* result = builder->CreateSelect(result_is_empty, null_tagged, cons_tagged);

        return result;
    }


#endif // ESHKOL_LLVM_BACKEND_ENABLED
