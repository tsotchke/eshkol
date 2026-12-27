//
// Copyright (C) tsotchke
//
// SPDX-License-Identifier: MIT
//
// Closure invocation, wide variadic/apply dispatchers, spread/list calls,
// and gradient spread helpers for EshkolLLVMCodeGen (extracted from llvm_codegen.cpp).
//

#include "llvm_codegen_tu_prelude.h"

#ifdef ESHKOL_LLVM_BACKEND_ENABLED

Function* EshkolLLVMCodeGen::closureEntryPoint(Function* body, size_t num_captures) {
        if (!body || num_captures <= eshkol::kClosureCallCaptureSlots) return body;
        const std::string name = body->getName().str() + ".slots";
        FunctionType* body_type = body->getFunctionType();
        const size_t leading = body_type->getNumParams() - num_captures;
        Type* pointer_type = PointerType::getUnqual(*context);
        std::vector<Type*> types(body_type->param_begin(),
                                 body_type->param_begin() + leading);
        types.push_back(pointer_type);
        FunctionType* entry_type =
            FunctionType::get(body_type->getReturnType(), types, false);
        if (Function* existing = module->getFunction(name)) {
            // The name is derived from the body's, so an existing function is
            // this body's entry; its signature is checked all the same, since
            // a call through a mismatched entry would misplace every argument.
            if (existing->getFunctionType() == entry_type) return existing;
            eshkol_error("closure entry '%s' exists with a different signature",
                         name.c_str());
            markFatalCodegenError();
            return existing;
        }
        Function* entry = Function::Create(
            entry_type, Function::InternalLinkage, name, module.get());
        IRBuilder<> ir(*context);
        ir.SetInsertPoint(BasicBlock::Create(*context, "entry", entry));
        std::vector<Value*> forwarded;
        forwarded.reserve(leading + num_captures);
        auto parameter = entry->arg_begin();
        for (size_t i = 0; i < leading; ++i, ++parameter) forwarded.push_back(&*parameter);
        Value* slot0 = &*parameter;
        slot0->setName("capture_slots");
        for (size_t i = 0; i < num_captures; ++i) {
            forwarded.push_back(ir.CreateGEP(tagged_value_type, slot0,
                                             ConstantInt::get(int64_type, i)));
        }
        CallInst* call = ir.CreateCall(body, forwarded);
        call->setCallingConv(body->getCallingConv());
        ir.CreateRet(call);
        return entry;
    }

// Lower the capture-slot ABI once per argument count. Call sites pass the
// environment base and the evaluated user arguments to a module-local thunk.
Value* EshkolLLVMCodeGen::codegenClosureEntryCall(Value* function_ptr, Value* captures,
                                                  Value* capture_count,
                                                  const std::vector<Value*>& arguments) {
        const std::string arity = std::to_string(arguments.size());
        const std::string name = (wasm_codegen_ ? "__eshkol_wasm_closure_call_"
                                                : "__eshkol_native_closure_call_") + arity;
        // A Scheme procedure can have the same spelling. Retain the compiler's
        // function by identity in the module, independently of its printed name.
        const std::string key = (wasm_codegen_ ? "eshkol.wasm.closure.call."
                                               : "eshkol.native.closure.call.") + arity;
        auto* cache = module->getOrInsertNamedMetadata(key);
        Function* thunk;
        if (cache->getNumOperands()) {
            thunk = mdconst::extract<Function>(cache->getOperand(0)->getOperand(0));
        } else {
            Type* pointer_type = PointerType::getUnqual(*context);
            std::vector<Type*> types{pointer_type, pointer_type};
            if (wasm_codegen_) types.push_back(int64_type);
            types.insert(types.end(), arguments.size(), tagged_value_type);
            thunk = Function::Create(FunctionType::get(tagged_value_type, types, false),
                                     Function::InternalLinkage, name, module.get());
            cache->addOperand(MDNode::get(*context, ValueAsMetadata::get(thunk)));
            thunk->addFnAttr(Attribute::NoInline);
            IRBuilder<> ir(BasicBlock::Create(*context, "entry", thunk));
            auto parameter = thunk->arg_begin();
            Value* target = &*parameter++;
            Value* environment = &*parameter++;
            Value* count = wasm_codegen_ ? &*parameter++ : nullptr;
            std::vector<Value*> user_args;
            for (; parameter != thunk->arg_end(); ++parameter) user_args.push_back(&*parameter);

            auto call_with_slots = [&](unsigned slots) {
                std::vector<Value*> values = user_args;
                std::vector<Type*> signature(values.size(), tagged_value_type);
                for (unsigned i = 0; i < slots; ++i) {
                    values.push_back(ir.CreateGEP(tagged_value_type, environment,
                                                  ConstantInt::get(int64_type, i)));
                    signature.push_back(pointer_type);
                }
                auto* type = FunctionType::get(tagged_value_type, signature, false);
                ir.CreateRet(ir.CreateCall(type, target, values));
            };

            const unsigned slots = eshkol::kClosureCallCaptureSlots;
            if (wasm_codegen_) {
                // call_indirect requires an exact signature. An entry point for
                // a larger environment takes just the address of slot zero.
                auto* large = BasicBlock::Create(*context, "captures_base_only", thunk);
                auto* dispatch = ir.CreateSwitch(count, large, slots + 1);
                for (unsigned n = 0; n <= slots; ++n) {
                    auto* arm = BasicBlock::Create(*context, "captures_" + std::to_string(n), thunk);
                    dispatch->addCase(ConstantInt::get(int64_type, n), arm);
                    ir.SetInsertPoint(arm);
                    call_with_slots(n);
                }
                ir.SetInsertPoint(large);
                call_with_slots(1);
            } else {
                // Native caller-cleanup ABIs pass the full pointer tail. Each
                // body consumes its declared prefix, including the large-env adapter.
                call_with_slots(slots);
            }
        }
        std::vector<Value*> parameters{function_ptr, captures};
        if (wasm_codegen_) parameters.push_back(capture_count);
        parameters.insert(parameters.end(), arguments.begin(), arguments.end());
        return builder->CreateCall(thunk, parameters);
    }

Function* EshkolLLVMCodeGen::getProcedureCallErrorFunc() {
        Function* fn = module->getFunction("eshkol_procedure_call_error");
        if (!fn) {
            fn = Function::Create(FunctionType::get(builder->getVoidTy(),
                    {builder->getPtrTy(), int64_type, int64_type, int64_type}, false),
                Function::ExternalLinkage, "eshkol_procedure_call_error", module.get());
            fn->setDoesNotReturn();
        }
        return fn;
    }

Value* EshkolLLVMCodeGen::codegenClosureCall(Value* func_result, const std::vector<Value*>& call_args,
                              const char* caller_info,
                              bool parameter_dispatch,
                              const ClosureSpreadArgs* spread,
                              const KnownCallableTarget* known, bool fixed_literal) {
        if (known) {
            return builder->CreateCall(known->signature, known->address, call_args);
        }
        func_result = ensureTaggedValue(func_result);
        Function* current_func = builder->GetInsertBlock()->getParent();
        BasicBlock* merge_bb = BasicBlock::Create(*context, "call_merge", current_func);

        // Spread mode: the arguments live in the caller's staging array rather
        // than in call_args, and the count is a runtime value. Load every slot
        // once here, in the block that dominates both the variadic and the
        // non-variadic dispatch, so each arm can share them (the static path
        // hoists its padded-array loads for the same reason).
        ArrayType* spread_args_type = spread
            ? ArrayType::get(tagged_value_type, spread->width) : nullptr;
        std::vector<Value*> spread_arg_vals;
        Value* spread_count = nullptr;
        Value* full_spread_count = nullptr;
        if (spread) {
            spread_arg_vals.reserve((size_t)spread->width);
            for (int i = 0; i < spread->width; i++) {
                spread_arg_vals.push_back(builder->CreateLoad(tagged_value_type,
                    builder->CreateGEP(spread_args_type, spread->args_ptr,
                        {ConstantInt::get(int64_type, 0), ConstantInt::get(int64_type, i)}),
                    "spread_arg"));
            }
            // Re-clamp here rather than trusting the caller: this value feeds
            // both dispatches, and neither may select an arm that does not exist.
            Value* supplied_count = spread->full_count ? spread->full_count : spread->count;
            full_spread_count = supplied_count;
            spread_count = builder->CreateSelect(
                builder->CreateICmpUGT(supplied_count,
                    ConstantInt::get(int64_type, spread->width)),
                    ConstantInt::get(int64_type, spread->width), spread->count,
                "spread_count");
        }
        // A spread call always carries at least one argument (the caller routes
        // the zero-argument case to a static call), so the "no arguments" forms
        // below stay bound to the static path.
        const bool have_first_arg = spread ? true : !call_args.empty();
        auto firstArg = [&]() -> Value* {
            return spread ? spread_arg_vals[0] : call_args[0];
        };

        // A parameter object is both a heap object and a procedure.  Dispatch
        // it before the ordinary closure path so it never gets interpreted as
        // an eshkol_closure_t.  Zero arguments read the real dynamic stack;
        // one or more preserve the historical setter behaviour using the first
        // argument, after its parameter-specific converter has run.
        Value* parameter_result = nullptr;
        BasicBlock* parameter_exit_bb = nullptr;
        if (parameter_dispatch) {
            Value* is_parameter = isHeapSubtype(func_result, HEAP_SUBTYPE_PARAMETER);
            BasicBlock* parameter_bb = BasicBlock::Create(*context, "call_parameter", current_func);
            BasicBlock* dispatch_bb = BasicBlock::Create(*context, "call_non_parameter", current_func);
            builder->CreateCondBr(is_parameter, parameter_bb, dispatch_bb);

            builder->SetInsertPoint(parameter_bb);
            Value* parameter_bits = unpackInt64FromTaggedValue(func_result);
            Value* parameter_ptr = builder->CreateIntToPtr(parameter_bits, ptr_type,
                                                           "call_parameter_handle");
            if (!have_first_arg) {
                parameter_result = codegenParameterRef(parameter_ptr);
            } else {
                Value* converted = codegenParameterConverterFor(
                    parameter_ptr, firstArg(), "parameter-procedure-converter");
                parameter_result = codegenParameterSet(parameter_ptr, converted);
            }
            builder->CreateBr(merge_bb);
            parameter_exit_bb = builder->GetInsertBlock();

            builder->SetInsertPoint(dispatch_bb);
        }
        // Check if the result is a CLOSURE_PTR (legacy) or CALLABLE (consolidated) or a direct function pointer
        // M1 Migration: Check both legacy and consolidated formats for backward compatibility
        Value* type_tag = getTaggedValueType(func_result);
        Value* base_type = getBaseType(type_tag);
        Value* is_legacy_closure = builder->CreateICmpEQ(base_type,
            ConstantInt::get(int8_type, ESHKOL_VALUE_CALLABLE));
        Value* is_callable_type = builder->CreateICmpEQ(base_type,
            ConstantInt::get(int8_type, ESHKOL_VALUE_CALLABLE));
        Value* is_closure = builder->CreateOr(is_legacy_closure, is_callable_type);

        BasicBlock* closure_bb = BasicBlock::Create(*context, "call_closure", current_func);
        BasicBlock* direct_bb = BasicBlock::Create(*context, "call_direct", current_func);

        builder->CreateCondBr(is_closure, closure_bb, direct_bb);

        // CLOSURE PATH: Extract func_ptr and captures, dispatch by capture count
        builder->SetInsertPoint(closure_bb);

        // Declare results vector early for arithmetic results and capture results
        std::vector<std::pair<BasicBlock*, Value*>> results;

        Value* closure_ptr_i64 = unpackInt64FromTaggedValue(func_result);
        Value* closure_ptr = builder->CreateIntToPtr(closure_ptr_i64, PointerType::getUnqual(*context));

        // CONTINUATION SHORT-CIRCUIT: Check if this is a continuation closure
        // before doing any normal dispatch. Reading header subtype at closure_ptr - 8.
        {
            Value* header_ptr = builder->CreateGEP(int8_type, closure_ptr,
                ConstantInt::get(int64_type, eshkol::CodegenContext::headerFieldOffset(eshkol::CodegenContext::ObjectHeaderField::Subtype)));
            Value* subtype_byte = builder->CreateLoad(int8_type, header_ptr);
            Value* is_continuation = builder->CreateICmpEQ(subtype_byte,
                ConstantInt::get(int8_type, CALLABLE_SUBTYPE_CONTINUATION));

            BasicBlock* continuation_invoke_bb = BasicBlock::Create(*context, "invoke_continuation", current_func);
            BasicBlock* normal_closure_dispatch = BasicBlock::Create(*context, "normal_closure_dispatch", current_func);
            builder->CreateCondBr(is_continuation, continuation_invoke_bb, normal_closure_dispatch);

            // Continuation invoke path:
            // 1. Load env ptr from closure (offset 8)
            // 2. Load state ptr from captures[0] (env + 8, after num_captures)
            // 3. Store the value at state + 8 (after jmp_buf_ptr)
            // 4. Load jmp_buf_ptr from state + 0
            // 5. longjmp back to the call/cc site
            builder->SetInsertPoint(continuation_invoke_bb);

            Value* cont_env_ptr_addr = builder->CreateGEP(int8_type, closure_ptr,
                ConstantInt::get(int64_type, 8));
            Value* cont_env_ptr = builder->CreateLoad(PointerType::getUnqual(*context), cont_env_ptr_addr);

            // captures[0] is at env + 8 (after size_t num_captures)
            Value* cap0_ptr = builder->CreateGEP(int8_type, cont_env_ptr,
                ConstantInt::get(int64_type, 8));
            Value* state_tagged = builder->CreateLoad(tagged_value_type, cap0_ptr);
            Value* state_int = unpackInt64FromTaggedValue(state_tagged);
            Value* state_ptr = builder->CreateIntToPtr(state_int, PointerType::getUnqual(*context));

            // Store value at state->value using the public runtime ABI layout.
            Value* value_slot = builder->CreateGEP(int8_type, state_ptr,
                ConstantInt::get(
                    int64_type,
                    offsetof(eshkol_continuation_state_t, value)));
            Value* invoke_value = nullptr;
            if (!spread && call_args.size() == 1) {
                invoke_value = call_args[0];
            } else if (spread) {
                /* Spread calls carry a runtime-sized list. Direct calls use
                 * the complete frame below; retain the existing first-value
                 * behavior for the separate dynamic spread ABI. */
                invoke_value = have_first_arg ? firstArg() : packNullToTaggedValue();
            } else {
                Function* alloc_mv = module->getFunction("arena_allocate_multi_value");
                if (!alloc_mv) {
                    FunctionType* alloc_type = FunctionType::get(
                        builder->getPtrTy(), {builder->getPtrTy(), int64_type}, false);
                    alloc_mv = Function::Create(alloc_type, Function::ExternalLinkage,
                                                "arena_allocate_multi_value", module.get());
                }
                Value* mv_ptr = builder->CreateCall(
                    alloc_mv, {getArenaPtr(),
                               ConstantInt::get(int64_type, call_args.size())},
                    "continuation_values");
                const size_t value_offset = sizeof(size_t);
                for (size_t i = 0; i < call_args.size(); ++i) {
                    Value* element = ensureTaggedValue(call_args[i]);
                    Value* element_ptr = builder->CreateGEP(
                        int8_type, mv_ptr,
                        ConstantInt::get(int64_type,
                            value_offset + i * sizeof(eshkol_tagged_value_t)));
                    builder->CreateStore(element,
                        builder->CreatePointerCast(element_ptr, ptr_type));
                }
                invoke_value = packPtrToTaggedValue(mv_ptr, ESHKOL_VALUE_HEAP_PTR);
            }
            builder->CreateStore(invoke_value, value_slot);
            // SW-205: inside a parallel callback, a continuation owned by
            // another thread (or by the caller) is recorded at the callback's
            // unwind boundary and resumed by the caller after the join. This
            // call does not return in that case; otherwise it is a no-op.
            {
                Function* transfer_check = module->getFunction("eshkol_continuation_transfer_check");
                if (!transfer_check) {
                    transfer_check = Function::Create(
                        FunctionType::get(builder->getVoidTy(), {builder->getPtrTy()}, false),
                        Function::ExternalLinkage, "eshkol_continuation_transfer_check", module.get());
                }
                builder->CreateCall(transfer_check, {state_ptr});
            }

            // Unwind dynamic-wind stack before longjmp
            // Load the dynamic-wind and promise marks from the same public
            // ABI rather than assuming host-specific padding.
            Value* wind_mark_ptr = builder->CreateGEP(int8_type, state_ptr,
                ConstantInt::get(
                    int64_type,
                    offsetof(eshkol_continuation_state_t, wind_mark)));
            Value* wind_mark = builder->CreateLoad(PointerType::getUnqual(*context), wind_mark_ptr);

            // Reroot rather than merely unwind: a continuation captured
            // inside a `dynamic-wind` whose extent has since been left must
            // re-run that extent's `before` thunk on the way back in, not just
            // the `after` thunks of extents being left. Unwinding alone is
            // only correct for escapes, where the target is an ancestor.
            Function* unwind_func = module->getFunction("eshkol_reroot_dynamic_wind");
            if (!unwind_func) {
                FunctionType* unwind_type = FunctionType::get(builder->getVoidTy(),
                    {builder->getPtrTy()}, false);
                unwind_func = Function::Create(unwind_type, Function::ExternalLinkage,
                    "eshkol_reroot_dynamic_wind", module.get());
            }
            builder->CreateCall(unwind_func, {wind_mark});

            // A continuation may escape from the middle of a promise thunk.
            // Roll back every promise evaluation entered after the capture
            // point before longjmp, just as the exception runtime does.  The
            // saved mark follows wind_mark in eshkol_continuation_state_t.
            Value* promise_mark_ptr = builder->CreateGEP(int8_type, state_ptr,
                ConstantInt::get(
                    int64_type,
                    offsetof(eshkol_continuation_state_t, promise_mark)));
            Value* promise_mark = builder->CreateLoad(
                PointerType::getUnqual(*context), promise_mark_ptr);
            Function* promise_unwind_func =
                module->getFunction("eshkol_promise_eval_unwind_to");
            if (!promise_unwind_func) {
                FunctionType* promise_unwind_type = FunctionType::get(
                    builder->getVoidTy(), {builder->getPtrTy()}, false);
                promise_unwind_func = Function::Create(
                    promise_unwind_type, Function::ExternalLinkage,
                    "eshkol_promise_eval_unwind_to", module.get());
            }
            builder->CreateCall(promise_unwind_func, {promise_mark});

            // #341: a continuation may also escape from inside an open region —
            // a `with-region` body or a live `region-open` handle. Close every
            // region entered since capture, deep-promoting the value we just
            // stored into state->value out of each one first, so the delivered
            // value never points into an arena this jump is about to free. The
            // region mark lives on the same public ABI struct as wind_mark /
            // promise_mark, so the runtime reads it from `state` itself rather
            // than us loading and passing it.
            Function* region_unwind_func =
                module->getFunction("eshkol_region_unwind_for_continuation");
            if (!region_unwind_func) {
                FunctionType* region_unwind_type = FunctionType::get(
                    builder->getVoidTy(), {builder->getPtrTy()}, false);
                region_unwind_func = Function::Create(
                    region_unwind_type, Function::ExternalLinkage,
                    "eshkol_region_unwind_for_continuation", module.get());
            }
            builder->CreateCall(region_unwind_func, {state_ptr});

            Function* restore_handlers_func = module->getFunction(
                "eshkol_continuation_restore_handlers");
            if (!restore_handlers_func) {
                FunctionType* restore_handlers_type = FunctionType::get(
                    builder->getVoidTy(), {builder->getPtrTy()}, false);
                restore_handlers_func = Function::Create(
                    restore_handlers_type, Function::ExternalLinkage,
                    "eshkol_continuation_restore_handlers", module.get());
            }
            builder->CreateCall(restore_handlers_func, {state_ptr});

            // Hand off to the runtime, which restores the continuation's saved
            // stack image to its original addresses and then longjmps. Doing
            // the longjmp here instead would resume on whatever now occupies
            // the capturing frame's memory — the SW-51 crash. Continuations
            // captured without a usable image fall back to a plain longjmp
            // inside the helper, preserving escape-only behaviour exactly.
            Function* resume_func = module->getFunction("eshkol_continuation_resume");
            if (!resume_func) {
                FunctionType* resume_type = FunctionType::get(builder->getVoidTy(),
                    {builder->getPtrTy()}, false);
                resume_func = Function::Create(resume_type, Function::ExternalLinkage,
                    "eshkol_continuation_resume", module.get());
                resume_func->addFnAttr(Attribute::NoReturn);
            }
            builder->CreateCall(resume_func, {state_ptr});
            builder->CreateUnreachable();

            // Normal closure dispatch continues here
            builder->SetInsertPoint(normal_closure_dispatch);
        }

        // Load func_ptr from closure (offset 0)
        Value* func_ptr_from_closure = builder->CreateLoad(int64_type, closure_ptr);
        Value* actual_func_ptr = builder->CreateIntToPtr(func_ptr_from_closure, PointerType::getUnqual(*context));

        // VARIADIC ARITHMETIC FIX: Check if closure wraps a builtin arithmetic function
        // If so, we need to handle all arguments with polymorphic arithmetic instead of
        // using the fixed-arity function stored in the closure
        // Only do this check if we have arguments (skip for empty arg calls)
        //
        // Spread mode skips this fold, and that is a value-preserving skip, not
        // a dropped case. The fold exists so a 2-ary builtin closure can absorb
        // MORE than two arguments (`(fold + …)`); with exactly two it computes
        // polymorphicOp(a, b), which is verbatim the body of the function the
        // closure points at (createBuiltinArithmeticFunction emits
        // `builtin_<op>_2arg(a, b) = polymorphicOp(a, b)`), so calling through
        // the pointer gives the identical value. Those four closures are arity
        // 2, and a spread arm is only entered when the closure's declared arity
        // equals the arm, so no other arm can be one of them.
        if (!spread && !call_args.empty()) {
            Function* builtin_add = createBuiltinArithmeticFunction("+", 2);
            Function* builtin_sub = createBuiltinArithmeticFunction("-", 2);
            Function* builtin_mul = createBuiltinArithmeticFunction("*", 2);
            Function* builtin_div = createBuiltinArithmeticFunction("/", 2);

            BasicBlock* arith_add_bb = BasicBlock::Create(*context, "closure_arith_add", current_func);
            BasicBlock* arith_sub_check = BasicBlock::Create(*context, "closure_arith_sub_check", current_func);
            BasicBlock* arith_sub_bb = BasicBlock::Create(*context, "closure_arith_sub", current_func);
            BasicBlock* arith_mul_check = BasicBlock::Create(*context, "closure_arith_mul_check", current_func);
            BasicBlock* arith_mul_bb = BasicBlock::Create(*context, "closure_arith_mul", current_func);
            BasicBlock* arith_div_check = BasicBlock::Create(*context, "closure_arith_div_check", current_func);
            BasicBlock* arith_div_bb = BasicBlock::Create(*context, "closure_arith_div", current_func);
            BasicBlock* arith_regular = BasicBlock::Create(*context, "closure_arith_regular", current_func);

            // Check for builtin + (addition)
            Value* is_add = builder->CreateICmpEQ(actual_func_ptr, builtin_add);
            builder->CreateCondBr(is_add, arith_add_bb, arith_sub_check);

            // ADD path: use polymorphicAdd on all args
            builder->SetInsertPoint(arith_add_bb);
            {
                Value* result = call_args[0];
                for (size_t i = 1; i < call_args.size(); i++) {
                    result = polymorphicAdd(result, call_args[i]);
                }
                builder->CreateBr(merge_bb);
                // Store result for phi - we'll add to results later
                results.push_back({builder->GetInsertBlock(), result});
            }

            // Check for builtin - (subtraction)
            builder->SetInsertPoint(arith_sub_check);
            Value* is_sub = builder->CreateICmpEQ(actual_func_ptr, builtin_sub);
            builder->CreateCondBr(is_sub, arith_sub_bb, arith_mul_check);

            builder->SetInsertPoint(arith_sub_bb);
            {
                Value* result;
                if (call_args.size() == 1) {
                    // Unary minus: (- x)
                    result = polymorphicUnaryNeg(call_args[0]);
                } else {
                    result = call_args[0];
                    for (size_t i = 1; i < call_args.size(); i++) {
                        result = polymorphicSub(result, call_args[i]);
                    }
                }
                builder->CreateBr(merge_bb);
                results.push_back({builder->GetInsertBlock(), result});
            }

            // Check for builtin * (multiplication)
            builder->SetInsertPoint(arith_mul_check);
            Value* is_mul = builder->CreateICmpEQ(actual_func_ptr, builtin_mul);
            builder->CreateCondBr(is_mul, arith_mul_bb, arith_div_check);

            builder->SetInsertPoint(arith_mul_bb);
            {
                Value* result = call_args[0];
                for (size_t i = 1; i < call_args.size(); i++) {
                    result = polymorphicMul(result, call_args[i]);
                }
                builder->CreateBr(merge_bb);
                results.push_back({builder->GetInsertBlock(), result});
            }

            // Check for builtin / (division)
            builder->SetInsertPoint(arith_div_check);
            Value* is_div = builder->CreateICmpEQ(actual_func_ptr, builtin_div);
            builder->CreateCondBr(is_div, arith_div_bb, arith_regular);

            builder->SetInsertPoint(arith_div_bb);
            {
                Value* result = call_args[0];
                for (size_t i = 1; i < call_args.size(); i++) {
                    result = polymorphicDiv(result, call_args[i]);
                }
                builder->CreateBr(merge_bb);
                results.push_back({builder->GetInsertBlock(), result});
            }

            // Regular closure path continues from here
            builder->SetInsertPoint(arith_regular);
        }

        // Load env pointer from closure (offset 8)
        Value* env_ptr_addr = builder->CreateGEP(int8_type, closure_ptr,
            ConstantInt::get(int64_type, 8));
        Value* env_ptr = builder->CreateLoad(PointerType::getUnqual(*context), env_ptr_addr);

        // HOMOICONICITY FIX: Check if env_ptr is null (0 captures case)
        Value* env_is_null = builder->CreateICmpEQ(env_ptr,
            ConstantPointerNull::get(PointerType::getUnqual(*context)));
        BasicBlock* env_valid = BasicBlock::Create(*context, "env_valid", current_func);
        BasicBlock* env_null = BasicBlock::Create(*context, "env_null", current_func);
        BasicBlock* env_checked = BasicBlock::Create(*context, "env_checked", current_func);

        builder->CreateCondBr(env_is_null, env_null, env_valid);

        // Null env path - 0 captures, but need to get arity and variadic flag from closure
        builder->SetInsertPoint(env_null);
        // Closure structure (eshkol_closure_t from eshkol.h):
        //   func_ptr(8) + env(8) + sexpr_ptr(8) + name(8) + return_type(1)
        //   + input_arity(1) + flags(1) + input_arity_high(1) + hott_type_id(4)
        // Offsets come from the struct itself rather than being written out.
        // Two bytes wide (ESHKOL_CLOSURE_ARITY), so a procedure with more than
        // 255 parameters is matched against its real arity rather than that
        // count modulo 256.
        Value* input_arity_i64 = loadClosureArity(closure_ptr);

        // VARIADIC FIX: Read flags from closure and check for CLOSURE_FLAG_VARIADIC (0x01)
        Value* flags_ptr = builder->CreateGEP(int8_type, closure_ptr,
            ConstantInt::get(int64_type, offsetof(eshkol_closure_t, flags)));
        Value* flags_byte = builder->CreateLoad(int8_type, flags_ptr);
        Value* flags_i64 = builder->CreateZExt(flags_byte, int64_type);
        Value* is_variadic_from_flags = builder->CreateAnd(flags_i64, ConstantInt::get(int64_type, 1)); // CLOSURE_FLAG_VARIADIC
        Value* variadic_bit = builder->CreateShl(is_variadic_from_flags, ConstantInt::get(int64_type, 63));

        // Pack: 0 captures (bits 0-31), input_arity in bits 32-47, variadic in bit 63
        Value* null_env_packed = builder->CreateOr(
            builder->CreateShl(input_arity_i64, ConstantInt::get(int64_type, 32)),
            variadic_bit);
        builder->CreateBr(env_checked);

        // Valid env path - load packed_info from env (offset 0)
        // Packed format: bits 0-31 = num_captures, bits 32-47 = fixed_params, bit 63 = is_variadic
        builder->SetInsertPoint(env_valid);
        Value* packed_info = builder->CreateLoad(int64_type, env_ptr);
        builder->CreateBr(env_checked);

        // Merge paths with phi node
        builder->SetInsertPoint(env_checked);
        PHINode* packed_phi = builder->CreatePHI(int64_type, 2, "packed_info");
        packed_phi->addIncoming(null_env_packed, env_null);
        packed_phi->addIncoming(packed_info, env_valid);

        // Unpack the fields
        Value* num_captures = builder->CreateAnd(packed_phi,
            ConstantInt::get(int64_type, UINT64_C(0xFFFFFFFF)), "num_captures");
        Value* fixed_params = builder->CreateAnd(
            builder->CreateLShr(packed_phi, ConstantInt::get(int64_type, 32)),
            ConstantInt::get(int64_type, 0xFFFF), "fixed_params");
        Value* is_variadic = builder->CreateAnd(
            builder->CreateLShr(packed_phi, ConstantInt::get(int64_type, 63)),
            ConstantInt::get(int64_type, 1), "is_variadic");

        // Load captures base (at offset 8 in env, after packed_info field)
        Value* captures_base = builder->CreateGEP(int8_type, env_ptr,
            ConstantInt::get(int64_type, 8));
        Value* captures_typed = builder->CreateBitCast(captures_base,
            PointerType::getUnqual(*context));

        // One call shape for every closure. The code address in a closure
        // object (closureEntryPoint) is either a body that takes one pointer
        // per capture slot, for at most MAX_CLOSURE_DISPATCH_CAPTURES
        // captures, or an entry function that takes the address of capture
        // slot 0 and forwards every slot address to a larger body. Either way
        // the first capture argument is &captures[0], so the dispatch below --
        // which passes the addresses of the first MAX slots after the user
        // arguments -- enters both with the same call, after the same arity
        // check and rest-list construction. The capture count never selects
        // a path.

        // THE CALL PROTOCOL (SW-216): a procedure is entered only with an
        // argument count its declaration accepts -- exactly fixed_params, or
        // at least fixed_params for a variadic one. Anything else raises one
        // catchable R7RS error with the canonical "Arity mismatch: " wording
        // (eshkol_procedure_call_error). This used to pad a short call with
        // null and silently drop a surplus argument, and a fixed-arity apply
        // had a separate overflow-only refusal; this check replaces both.
        Value* is_variadic_cond = builder->CreateICmpNE(is_variadic,
            ConstantInt::get(int64_type, 0));
        {
            Value* supplied = spread
                ? (full_spread_count ? full_spread_count : spread_count)
                : ConstantInt::get(int64_type, call_args.size());
            Value* bad_count = builder->CreateSelect(is_variadic_cond,
                builder->CreateICmpULT(supplied, fixed_params),
                builder->CreateICmpNE(supplied, fixed_params), "call_arity_bad");
            BasicBlock* arity_bad_bb = BasicBlock::Create(*context, "call_arity_bad", current_func);
            BasicBlock* arity_ok_bb = BasicBlock::Create(*context, "call_arity_ok", current_func);
            builder->CreateCondBr(bad_count, arity_bad_bb, arity_ok_bb);
            builder->SetInsertPoint(arity_bad_bb);
            Value* callee_slot = builder->CreateAlloca(tagged_value_type, nullptr, "call_arity_callee");
            builder->CreateStore(func_result, callee_slot);
            builder->CreateCall(getProcedureCallErrorFunc(),
                {callee_slot, fixed_params, supplied, is_variadic});
            builder->CreateUnreachable();
            builder->SetInsertPoint(arity_ok_bb);
        }
        // A literal fixed lambda cannot enter a variadic arm. Keep the
        // shared arity and capture checks, but omit that entire dispatcher.
        BasicBlock* variadic_bb = fixed_literal ? nullptr :
            BasicBlock::Create(*context, "variadic_closure", current_func);
        BasicBlock* non_variadic_bb = BasicBlock::Create(*context, "non_variadic_closure", current_func);
        if (fixed_literal) builder->CreateBr(non_variadic_bb);
        else builder->CreateCondBr(is_variadic_cond, variadic_bb, non_variadic_bb);
        std::vector<std::pair<BasicBlock*, Value*>> variadic_results;
        // A static call wider than the inline window takes the module-level
        // dispatcher below instead of emitting one arm per fixed arity here.
        // Below this width the arms stay at the call site: their cost is the
        // square of the argument count, which is still small here, and the
        // module needs no dispatcher at all. Above it one dispatcher carries
        // every arity, so the square is paid once per module instead of once
        // per call site.
        //
        // The dispatcher's staging window is the widest FIXED parameter list a
        // value call admits, so a call that passes more arguments than that --
        // a variadic procedure's rest list -- cannot go through it: the window
        // would bound the rest list and the callee would receive a truncated
        // one. Those calls keep the inline arms, whose count is bounded the
        // same way while the rest list is built from the call's own staging
        // array, which is as wide as the call.
        const int kInlineVariadicWindow = 64;
        const bool wide_variadic_call =
            !fixed_literal && !spread && (int)call_args.size() > kInlineVariadicWindow &&
            (int)call_args.size() <= kMaxVariadicFixedArms;

        // ===== VARIADIC PATH: Package extra args into rest list =====

        // A call wider than the inline window hands the whole dispatch to one
        // module-level entry instead of emitting it here. The arms are
        // quadratic in their count -- arm f enters the procedure with f
        // arguments -- so emitting them at every wide call site made the
        // compile cost grow with the square of the argument count; emitted
        // once per module, that cost is paid once, and a wide call site costs
        // one store per argument plus a call.
        if (wide_variadic_call) {
            builder->SetInsertPoint(variadic_bb);
            IRBuilderBase::InsertPoint wide_ip = builder->saveIP();
            BasicBlock& wide_entry = current_func->getEntryBlock();
            builder->SetInsertPoint(&wide_entry, wide_entry.begin());
            // Allocate full kMaxVariadicFixedArms capacity so the shared
            // __eshkol_wide_variadic_call dispatcher never reads past a
            // shorter staging buffer in modules with mixed-width calls.
            ArrayType* wide_args_type = ArrayType::get(tagged_value_type, kMaxVariadicFixedArms);
            Value* wide_args = builder->CreateAlloca(wide_args_type, nullptr, "wide_call_args");
            builder->restoreIP(wide_ip);
            builder->CreateStore(Constant::getNullValue(wide_args_type), wide_args);
            for (size_t i = 0; i < call_args.size(); i++) {
                builder->CreateStore(call_args[i],
                    builder->CreateGEP(wide_args_type, wide_args,
                        {ConstantInt::get(int64_type, 0), ConstantInt::get(int64_type, i)}));
            }
            Value* wide_result = builder->CreateCall(
                getOrCreateWideVariadicDispatcher((int)call_args.size()),
                {func_result, wide_args, ConstantInt::get(int64_type, call_args.size())},
                "wide_call_result");
            builder->CreateBr(merge_bb);
            variadic_results.push_back({builder->GetInsertBlock(), wide_result});
        }

        if (!wide_variadic_call && !fixed_literal) {
            // Pre-allocate allocas at function entry to ensure dominance
            IRBuilderBase::InsertPoint saved_ip = builder->saveIP();
            BasicBlock& entry_block = current_func->getEntryBlock();
            builder->SetInsertPoint(&entry_block, entry_block.begin());

            // Create allocas for each arg's car and cdr storage
            std::vector<Value*> arg_ptrs;
            std::vector<Value*> rest_ptrs;
            for (size_t i = 0; i < call_args.size(); i++) {
                arg_ptrs.push_back(builder->CreateAlloca(tagged_value_type, nullptr, "var_arg_ptr"));
                rest_ptrs.push_back(builder->CreateAlloca(tagged_value_type, nullptr, "var_rest_ptr"));
            }
            // Spread mode builds the rest list with a runtime loop instead of an
            // unrolled chain, so it needs one car slot, one accumulator and one
            // index rather than a slot pair per static argument.
            Value* spread_car_slot = nullptr;
            Value* spread_rest_slot = nullptr;
            Value* spread_rest_acc = nullptr;
            Value* spread_rest_idx = nullptr;
            // A static call wider than the unrolled limit builds its rest list
            // with the same runtime loop, reading the arguments from a staging
            // array: an unrolled chain per fixed-arity arm would cost O(N^2)
            // cons sites, and capping the arms at the limit left a closure with
            // more fixed parameters than the limit without an arm to enter.
            const int MAX_VARIADIC_FIXED_LIMIT = 16;
            const bool static_rest_loop =
                !spread && (int)call_args.size() > MAX_VARIADIC_FIXED_LIMIT;
            ArrayType* static_args_type = static_rest_loop
                ? ArrayType::get(tagged_value_type, call_args.size()) : nullptr;
            Value* static_args_array = nullptr;
            if (static_rest_loop) {
                static_args_array = builder->CreateAlloca(static_args_type, nullptr, "var_static_args");
            }
            if (spread || static_rest_loop) {
                spread_car_slot = builder->CreateAlloca(tagged_value_type, nullptr, "var_spread_car");
                spread_rest_slot = builder->CreateAlloca(tagged_value_type, nullptr, "var_spread_cdr");
                spread_rest_acc = builder->CreateAlloca(tagged_value_type, nullptr, "var_spread_rest");
                spread_rest_idx = builder->CreateAlloca(int64_type, nullptr, "var_spread_i");
            }

            // Restore insertion point
            builder->restoreIP(saved_ip);
            builder->SetInsertPoint(variadic_bb);

            // Generate a dispatch table for variadic closure calls. The closure
            // metadata supplies fixed_params dynamically, but the LLVM function
            // type must be concrete. Specialize on fixed_params first so the rest
            // list is built once per fixed-arity arm, then specialize only the
            // final call by capture count.
            // One arm per fixed arity the call can enter: the staging width in
            // spread mode, the argument count for a static call, each bounded by
            // kMaxVariadicFixedArms.
            //
            // The bound is what keeps this dispatch LINEAR in the argument count.
            // Arm f enters the procedure with f arguments and gets its own cached
            // entry thunk, so the arms alone cost O(arms^2) IR; following the
            // argument count without a bound makes a call with tens of thousands
            // of arguments build billions of IR operands. With the bound, a wide
            // call costs one staging store per argument plus a fixed amount of
            // dispatch, and the default arm refuses a procedure whose fixed
            // parameter list is wider than the bound.
            const int max_variadic_fixed = std::min<int>(
                kMaxVariadicFixedArms, spread ? spread->width : (int)call_args.size());

            /* Spread mode: build the rest list ONCE, with a runtime loop bounded
             * below by the runtime `fixed_params`, instead of an unrolled cons chain
             * per fixed-arity arm. Arm f is reached only when fixed_params == f, so
             * a list consed from slots [fixed_params, count) is exactly the list
             * that arm's unrolled chain would have produced — same elements, same
             * order, built back to front the same way. Emitting it once is also what
             * keeps the arm count from multiplying the cons chains: the unrolled
             * form costs O(width²) cons sites per call.
             */
            Value* spread_rest_list = nullptr;
            if (spread && spread->list_int) {
                // Preserve the complete source list.  Advance exactly the
                // runtime fixed prefix; the resulting tagged pointer is already
                // the proper rest list and must not be rebuilt through the
                // bounded staging array.
                Value* cursor_ptr = builder->CreateAlloca(int64_type, nullptr, "var_list_cursor");
                Value* cursor_i = builder->CreateAlloca(int64_type, nullptr, "var_list_i");
                builder->CreateStore(spread->list_int, cursor_ptr);
                builder->CreateStore(ConstantInt::get(int64_type, 0), cursor_i);
                BasicBlock* skip_cond = BasicBlock::Create(*context, "var_list_skip_cond", current_func);
                BasicBlock* skip_body = BasicBlock::Create(*context, "var_list_skip_body", current_func);
                BasicBlock* skip_done = BasicBlock::Create(*context, "var_list_skip_done", current_func);
                builder->CreateBr(skip_cond);
                builder->SetInsertPoint(skip_cond);
                Value* skip_cursor = builder->CreateLoad(int64_type, cursor_ptr);
                Value* skip_index = builder->CreateLoad(int64_type, cursor_i);
                Value* can_skip = builder->CreateAnd(
                    builder->CreateICmpULT(skip_index, fixed_params),
                    builder->CreateICmpNE(skip_cursor, ConstantInt::get(int64_type, 0)));
                builder->CreateCondBr(can_skip, skip_body, skip_done);
                builder->SetInsertPoint(skip_body);
                Value* skip_cons = builder->CreateIntToPtr(skip_cursor, builder->getPtrTy());
                Value* skip_next = builder->CreateCall(getTaggedConsGetPtrFunc(),
                    {skip_cons, ConstantInt::getTrue(*context)});
                builder->CreateStore(skip_next, cursor_ptr);
                builder->CreateStore(builder->CreateAdd(skip_index, ConstantInt::get(int64_type, 1)), cursor_i);
                builder->CreateBr(skip_cond);
                builder->SetInsertPoint(skip_done);
                Value* tail_ptr = builder->CreateLoad(int64_type, cursor_ptr);
                Value* tail_heap = packPtrToTaggedValue(tail_ptr, ESHKOL_VALUE_HEAP_PTR);
                Value* tail_null = packPtrToTaggedValue(
                    ConstantInt::get(int64_type, 0), ESHKOL_VALUE_NULL);
                spread_rest_list = builder->CreateSelect(
                    builder->CreateICmpEQ(tail_ptr, ConstantInt::get(int64_type, 0)),
                    tail_null, tail_heap, "var_list_tail");
            } else if (spread || static_rest_loop) {
                ArrayType* rest_src_type = spread ? spread_args_type : static_args_type;
                Value* rest_src = spread ? spread->args_ptr : static_args_array;
                Value* rest_src_count = spread
                    ? spread_count : ConstantInt::get(int64_type, call_args.size());
                if (static_rest_loop) {
                    for (size_t i = 0; i < call_args.size(); i++) {
                        builder->CreateStore(call_args[i], builder->CreateGEP(static_args_type,
                            static_args_array,
                            {ConstantInt::get(int64_type, 0), ConstantInt::get(int64_type, i)}));
                    }
                }
                Value* null_rest = packPtrToTaggedValue(
                    ConstantInt::get(int64_type, 0), ESHKOL_VALUE_NULL);
                builder->CreateStore(null_rest, spread_rest_acc);
                builder->CreateStore(
                    builder->CreateSub(rest_src_count, ConstantInt::get(int64_type, 1)),
                    spread_rest_idx);

                BasicBlock* rest_cond = BasicBlock::Create(*context, "var_spread_rest_cond", current_func);
                BasicBlock* rest_body = BasicBlock::Create(*context, "var_spread_rest_body", current_func);
                BasicBlock* rest_done = BasicBlock::Create(*context, "var_spread_rest_done", current_func);
                builder->CreateBr(rest_cond);

                builder->SetInsertPoint(rest_cond);
                Value* rest_i = builder->CreateLoad(int64_type, spread_rest_idx);
                // Signed: the index walks down to fixed_params - 1, and count may be 0.
                builder->CreateCondBr(builder->CreateICmpSGE(rest_i, fixed_params),
                                      rest_body, rest_done);

                builder->SetInsertPoint(rest_body);
                Value* rest_arena = getArenaPtr();
                Value* rest_cons = builder->CreateCall(getArenaAllocateConsWithHeaderFunc(), {rest_arena});
                ctx_->emitConstructorAllocationCheck(rest_cons);
                Value* rest_elem = builder->CreateLoad(tagged_value_type,
                    builder->CreateGEP(rest_src_type, rest_src,
                        {ConstantInt::get(int64_type, 0), rest_i}));
                builder->CreateStore(rest_elem, spread_car_slot);
                builder->CreateCall(getTaggedConsSetTaggedValueFunc(),
                    {rest_cons, ConstantInt::get(int1_type, 0), spread_car_slot});
                builder->CreateStore(builder->CreateLoad(tagged_value_type, spread_rest_acc),
                                     spread_rest_slot);
                builder->CreateCall(getTaggedConsSetTaggedValueFunc(),
                    {rest_cons, ConstantInt::get(int1_type, 1), spread_rest_slot});
                builder->CreateStore(
                    packPtrToTaggedValue(builder->CreatePtrToInt(rest_cons, int64_type),
                                         ESHKOL_VALUE_HEAP_PTR),
                    spread_rest_acc);
                builder->CreateStore(builder->CreateSub(rest_i, ConstantInt::get(int64_type, 1)),
                                     spread_rest_idx);
                builder->CreateBr(rest_cond);

                builder->SetInsertPoint(rest_done);
                spread_rest_list = builder->CreateLoad(tagged_value_type, spread_rest_acc,
                                                       "var_spread_rest_list");
            }
            BasicBlock* variadic_switch_default = BasicBlock::Create(*context, "var_cap_default", current_func);
            SwitchInst* var_fixed_sw = builder->CreateSwitch(
                fixed_params,
                variadic_switch_default,
                max_variadic_fixed + 1);

            for (int fixed_count = 0; fixed_count <= max_variadic_fixed; fixed_count++) {
                BasicBlock* fixed_bb = BasicBlock::Create(*context,
                    "var_fixed_" + std::to_string(fixed_count), current_func);
                var_fixed_sw->addCase(ConstantInt::get(int64_type, fixed_count), fixed_bb);
                builder->SetInsertPoint(fixed_bb);

                Value* rest_list = spread_rest_list;
                if (!spread && !static_rest_loop) {
                    rest_list = packPtrToTaggedValue(
                        ConstantInt::get(int64_type, 0), ESHKOL_VALUE_NULL);
                    for (int64_t i = (int64_t)call_args.size() - 1; i >= fixed_count; i--) {
                        Value* arena_ptr = getArenaPtr();
                        Value* cons_cell = builder->CreateCall(getArenaAllocateConsWithHeaderFunc(), {arena_ptr});
                        ctx_->emitConstructorAllocationCheck(cons_cell);

                        builder->CreateStore(call_args[(size_t)i], arg_ptrs[(size_t)i]);
                        builder->CreateCall(getTaggedConsSetTaggedValueFunc(),
                            {cons_cell, ConstantInt::get(int1_type, 0), arg_ptrs[(size_t)i]});

                        builder->CreateStore(rest_list, rest_ptrs[(size_t)i]);
                        builder->CreateCall(getTaggedConsSetTaggedValueFunc(),
                            {cons_cell, ConstantInt::get(int1_type, 1), rest_ptrs[(size_t)i]});

                        Value* cons_int = builder->CreatePtrToInt(cons_cell, int64_type);
                        rest_list = packPtrToTaggedValue(cons_int, ESHKOL_VALUE_HEAP_PTR);
                    }
                }

                const auto& supplied = spread ? spread_arg_vals : call_args;
                std::vector<Value*> user_args(supplied.begin(), supplied.begin() + fixed_count);
                user_args.push_back(rest_list);
                Value* result = codegenClosureEntryCall(actual_func_ptr, captures_typed,
                                                        num_captures, user_args);
                builder->CreateBr(merge_bb);
                variadic_results.push_back({builder->GetInsertBlock(), result});
            }

            builder->SetInsertPoint(variadic_switch_default);
            if (spread) {
                // Same refusal as the fixed-arity path: more fixed parameters
                // than this window has arms for.
                emitSpreadTooWideRaise(spread->width);
            } else {
                // The arity check above has already refused a call that supplies
                // fewer than fixed_params arguments, so the only way here is a
                // declared fixed parameter list wider than the ceiling. Refuse it
                // loudly; this arm used to yield tagged null, which gave the
                // caller a wrong answer with no diagnostic.
                ctx_->emitRaise(("call: the procedure declares more than " +
                                 std::to_string(kMaxVariadicFixedArms) +
                                 " fixed parameters before its rest parameter, "
                                 "more than a call through a procedure value "
                                 "dispatches on").c_str());
            }
        }

        // ===== NON-VARIADIC PATH: Call as before =====
        // (Capture-count overflow is already rejected by the shared guard before
        // the variadic/non-variadic split above.)
        builder->SetInsertPoint(non_variadic_bb);

        // Argument count already validated by the call protocol check above.

        // ARITY MISMATCH FIX (x86_64 crash prevention):
        // When call_args.size() < fixed_params, we need to pad with undefined values.
        // This happens when a closure is called with fewer arguments than it expects,
        // which is common in Y-combinator patterns like: (self) where self expects 1 arg.
        // On ARM64 this "works" due to ABI differences, but crashes on x86_64.

        // Pre-allocate padded argument array at function entry
        // Note: Keep this small to avoid generating too many switch cases.
        // Correct calls only need the static call-site arity; the extra cushion
        // preserves the existing partial-application/Y-combinator padding path
        // without emitting the full 16x32 worst-case matrix at every call site.
        const int MAX_CALL_ARGS_LIMIT = 16;
        // Spread mode dispatches over the caller's staging width, so its arms
        // cover every arity the caller can pass — the static cushion below is
        // for call sites whose argument count is fixed.
        // A static call site passes exactly call_args.size() values, so its
        // arms must reach that count whatever it is: the cushion is a lower
        // bound for padding, never an upper bound on the arguments a call
        // carries. Clamping a 17-argument call to 16 called the entry with
        // one argument short.
        const int max_call_args = spread
            ? spread->width
            : std::max<int>((int)call_args.size(),
                            std::min<int>(MAX_CALL_ARGS_LIMIT,
                                          std::max<int>((int)call_args.size(), 4)));
        // The dispatch count is max(fixed parameters, static argument count),
        // so arms below the static count can never be selected.
        const int first_arg_arm = spread ? 0 : (int)call_args.size();
        ArrayType* padded_args_type = ArrayType::get(tagged_value_type, max_call_args);
        Value* padded_args_array = nullptr;
        if (spread) {
            // The caller already provided the array, already padded with tagged
            // null past the live count.
            padded_args_array = spread->args_ptr;
        } else {
            IRBuilderBase::InsertPoint saved_ip_nonvar = builder->saveIP();
            BasicBlock& nonvar_entry = current_func->getEntryBlock();
            builder->SetInsertPoint(&nonvar_entry, nonvar_entry.begin());

            // Alloca array for padded arguments
            padded_args_array = builder->CreateAlloca(padded_args_type, nullptr, "padded_args");

            builder->restoreIP(saved_ip_nonvar);

            // Store actual call_args into array
            for (size_t i = 0; i < call_args.size() && i < (size_t)max_call_args; i++) {
                Value* slot_ptr = builder->CreateGEP(padded_args_type, padded_args_array,
                    {ConstantInt::get(int64_type, 0), ConstantInt::get(int64_type, i)});
                builder->CreateStore(call_args[i], slot_ptr);
            }

            // Fill remaining slots with undefined (null) values for arity mismatch handling
            Value* undef_val = packNullToTaggedValue();
            for (size_t i = call_args.size(); i < (size_t)max_call_args; i++) {
                Value* slot_ptr = builder->CreateGEP(padded_args_type, padded_args_array,
                    {ConstantInt::get(int64_type, 0), ConstantInt::get(int64_type, i)});
                builder->CreateStore(undef_val, slot_ptr);
            }
        }

        // Determine actual arg count to use: max(argument count, fixed_params).
        // Spread mode's argument count is a runtime value; everything downstream
        // already treats this as one.
        Value* call_args_count = spread
            ? (full_spread_count ? full_spread_count : spread_count)
            : ConstantInt::get(int64_type, call_args.size());
        Value* use_fixed = builder->CreateICmpUGT(fixed_params, call_args_count);
        Value* actual_arg_count = builder->CreateSelect(use_fixed, fixed_params, call_args_count,
            "actual_arg_count");

        // Clamp to this call site's emitted argument arms to prevent overflow
        Value* is_overflow = builder->CreateICmpUGT(actual_arg_count,
            ConstantInt::get(int64_type, max_call_args));
        if (spread) {
            // A procedure declaring more parameters than the staging window
            // has arms for cannot be entered from here; clamping would enter
            // it with too few arguments.
            BasicBlock* wide_bb = BasicBlock::Create(*context, "spread_too_wide", current_func);
            BasicBlock* fits_bb = BasicBlock::Create(*context, "spread_fits", current_func);
            builder->CreateCondBr(is_overflow, wide_bb, fits_bb);
            builder->SetInsertPoint(wide_bb);
            emitSpreadTooWideRaise(spread->width);
            builder->SetInsertPoint(fits_bb);
        }
        Value* clamped_arg_count = builder->CreateSelect(is_overflow,
            ConstantInt::get(int64_type, max_call_args), actual_arg_count);

        // Load the padded arguments in the common predecessor of the arity arms.
        std::vector<Value*> hoisted_arg_vals;
        if (spread) {
            // Already loaded once, before the variadic split, so both dispatches
            // share them.
            hoisted_arg_vals = spread_arg_vals;
        } else {
            hoisted_arg_vals.reserve((size_t)max_call_args);
            for (int i = 0; i < max_call_args; i++) {
                Value* arg_ptr = builder->CreateGEP(padded_args_type, padded_args_array,
                    {ConstantInt::get(int64_type, 0), ConstantInt::get(int64_type, i)});
                hoisted_arg_vals.push_back(builder->CreateLoad(tagged_value_type, arg_ptr));
            }
        }
        BasicBlock* nonvar_switch_default = BasicBlock::Create(*context, "cap_default", current_func);
        SwitchInst* sw = builder->CreateSwitch(clamped_arg_count, nonvar_switch_default,
            max_call_args + 1 - first_arg_arm);

        for (int arg_count = first_arg_arm; arg_count <= max_call_args; arg_count++) {
            BasicBlock* case_bb = BasicBlock::Create(*context,
                "args_" + std::to_string(arg_count), current_func);
            sw->addCase(ConstantInt::get(int64_type, arg_count), case_bb);

            builder->SetInsertPoint(case_bb);

            std::vector<Value*> user_args(hoisted_arg_vals.begin(), hoisted_arg_vals.begin() + arg_count);
            Value* result = codegenClosureEntryCall(actual_func_ptr, captures_typed,
                                                    num_captures, user_args);
            builder->CreateBr(merge_bb);
            results.push_back({builder->GetInsertBlock(), result});
        }

        // Default for an argument count outside the emitted arms.
        builder->SetInsertPoint(nonvar_switch_default);
        Value* default_result = packNullToTaggedValue();
        builder->CreateBr(merge_bb);
        results.push_back({nonvar_switch_default, default_result});

        // Combine variadic_results with results for the merge
        for (auto& p : variadic_results) {
            results.push_back(p);
        }

        // DIRECT PATH: Check if callable, otherwise return value as-is
        // This handles Y combinator patterns where non-functions may be "called"
        builder->SetInsertPoint(direct_bb);

        // NON-CALLABLE FIX: Check if this is actually a callable type
        // Only INT64 (function pointer) and LAMBDA_SEXPR should be called directly
        // CONS_PTR, STRING_PTR, NULL, BOOL, DOUBLE etc. should be returned as-is
        // A number is never a procedure: an integer operand used to be called
        // as a raw function pointer and fault at its own value (SW-204).
        Value* is_callable = builder->CreateICmpEQ(base_type,
            ConstantInt::get(int8_type, ESHKOL_VALUE_CALLABLE));

        BasicBlock* do_direct_call = BasicBlock::Create(*context, "do_direct_call", current_func);
        BasicBlock* return_as_is = BasicBlock::Create(*context, "return_as_is", current_func);
        builder->CreateCondBr(is_callable, do_direct_call, return_as_is);

        // A value that is not a procedure is never "called" into a result
        // (SW-204): applying it is a catchable R7RS error.
        builder->SetInsertPoint(return_as_is);
        {
            Value* callee_slot = builder->CreateAlloca(tagged_value_type, nullptr, "call_nonproc_callee");
            builder->CreateStore(func_result, callee_slot);
            builder->CreateCall(getProcedureCallErrorFunc(),
                {callee_slot, ConstantInt::get(int64_type, -1),
                 spread ? (full_spread_count ? full_spread_count : spread_count)
                        : ConstantInt::get(int64_type, call_args.size()),
                 ConstantInt::get(int64_type, 0)});
            builder->CreateUnreachable();
        }

        // Actually call the function pointer
        builder->SetInsertPoint(do_direct_call);
        Value* direct_func_ptr_i64 = unpackInt64FromTaggedValue(func_result);
        Value* direct_func_ptr = builder->CreateIntToPtr(direct_func_ptr_i64, PointerType::getUnqual(*context));

        // A raw function pointer has no closure metadata to read, so the call
        // shape is the argument count itself: static here, and in spread mode a
        // runtime count, which needs the same one-arm-per-count dispatch as the
        // closure path above.
        std::vector<std::pair<BasicBlock*, Value*>> direct_results;
        if (spread) {
            BasicBlock* direct_default = BasicBlock::Create(*context, "do_direct_default", current_func);
            SwitchInst* direct_sw = builder->CreateSwitch(spread_count, direct_default,
                max_call_args + 1);
            for (int arg_count = 0; arg_count <= max_call_args; arg_count++) {
                BasicBlock* arm = BasicBlock::Create(*context,
                    "do_direct_args_" + std::to_string(arg_count), current_func);
                direct_sw->addCase(ConstantInt::get(int64_type, arg_count), arm);
                builder->SetInsertPoint(arm);
                std::vector<Value*> direct_args(spread_arg_vals.begin(),
                                                spread_arg_vals.begin() + arg_count);
                std::vector<Type*> direct_types((size_t)arg_count, tagged_value_type);
                Value* r = builder->CreateCall(
                    FunctionType::get(tagged_value_type, direct_types, false),
                    direct_func_ptr, direct_args);
                builder->CreateBr(merge_bb);
                direct_results.push_back({builder->GetInsertBlock(), r});
            }
            builder->SetInsertPoint(direct_default);
            direct_results.push_back({direct_default, packNullToTaggedValue()});
            builder->CreateBr(merge_bb);
        } else {
            std::vector<Type*> direct_param_types(call_args.size(), tagged_value_type);
            FunctionType* direct_func_type = FunctionType::get(tagged_value_type, direct_param_types, false);

            Value* direct_result = builder->CreateCall(direct_func_type, direct_func_ptr, call_args);
            builder->CreateBr(merge_bb);
            direct_results.push_back({builder->GetInsertBlock(), direct_result});
        }

        // MERGE: PHI node to select result from all paths
        builder->SetInsertPoint(merge_bb);
        PHINode* phi = builder->CreatePHI(tagged_value_type,
                                          results.size() + direct_results.size()
                                              + (parameter_dispatch ? 1 : 0),
                                          "call_result");
        for (auto& [bb, val] : results) {
            phi->addIncoming(val, bb);
        }
        for (auto& [bb, val] : direct_results) {
            phi->addIncoming(val, bb);
        }
        if (parameter_dispatch) {
            phi->addIncoming(ensureTaggedValue(parameter_result), parameter_exit_bb);
        }

        return phi;
    }

bool EshkolLLVMCodeGen::checkProcedureParameterCount(uint64_t num_params, const char* name) {
        if (num_params <= (uint64_t)kMaxProcedureParameters) return true;
        // One wording for every engine and both declaration forms: a program
        // refused here is refused by the bytecode compiler in the same terms.
        eshkol_error_at(
            eshkol::llvm_codegen_detail::sourceFilepath().empty() ? nullptr : eshkol::llvm_codegen_detail::sourceFilepath().c_str(),
            current_source_line, current_source_column,
            eshkol::llvm_codegen_detail::sourceText().empty() ? nullptr : eshkol::llvm_codegen_detail::sourceText().c_str(),
            "A procedure takes at most %d parameters; %s declares %llu",
            kMaxProcedureParameters, name ? name : "this procedure",
            (unsigned long long)num_params);
        markFatalCodegenError();
        return false;
    }

Value* EshkolLLVMCodeGen::loadClosureArity(Value* closure_ptr) {
        auto byte_at = [&](size_t offset) {
            return builder->CreateZExt(
                builder->CreateLoad(int8_type,
                    builder->CreateGEP(int8_type, closure_ptr,
                                       ConstantInt::get(int64_type, offset))),
                int64_type);
        };
        return builder->CreateOr(
            byte_at(offsetof(eshkol_closure_t, input_arity)),
            builder->CreateShl(byte_at(offsetof(eshkol_closure_t, input_arity_high)),
                               ConstantInt::get(int64_type, 8)),
            "closure_arity");
    }

Function* EshkolLLVMCodeGen::getOrCreateWideVariadicDispatcher(int args_at_this_site) {
        const char* name = "__eshkol_wide_variadic_call";
        FunctionType* type = FunctionType::get(
            tagged_value_type, {tagged_value_type, ptr_type, int64_type}, false);
        if (Function* existing = module->getFunction(name)) {
            // The body is emitted at module finalisation, by which time every
            // wide site has been counted. If one is ever defined earlier, a
            // site wider than the width it was built with cannot be
            // dispatched through it: compare against the width recorded at
            // definition, not the running maximum, or the check can never
            // fire.
            if (!existing->isDeclaration() &&
                std::min(kMaxVariadicFixedArms, args_at_this_site) >
                    wide_variadic_defined_width_) {
                eshkol_error("wide-call dispatcher was defined for %d arguments, "
                             "too narrow for a call passing %d",
                             wide_variadic_defined_width_, args_at_this_site);
                markFatalCodegenError();
                return nullptr;
            }
            wide_variadic_max_args_ = std::max(wide_variadic_max_args_, args_at_this_site);
            return existing->getFunctionType() == type ? existing : nullptr;
        }
        wide_variadic_max_args_ = std::max(wide_variadic_max_args_, args_at_this_site);
        // Declared here, defined by finalizeWideVariadicDispatcher() once the
        // module's widest call is known: the arms it needs are quadratic in
        // their count, so a module whose widest call is a hundred arguments
        // must not pay for the arms a two-hundred-argument call would need.
        Function* dispatcher = Function::Create(type, Function::InternalLinkage, name,
                                                module.get());
        // Wide dispatch stubs emit dozens of arms loading 16-byte tagged_value_t
        // arguments; optimizing them at -O1+ collapses arms into a multi-thousand
        // instruction basic block where LLVM's AArch64 MachineScheduler goes O(N^2)
        // (>12 minutes per AOT module). Keep cold wide dispatchers unoptimized.
        dispatcher->addFnAttr(Attribute::NoInline);
        dispatcher->addFnAttr(Attribute::OptimizeNone);
        dispatcher->getArg(0)->setName("procedure");
        dispatcher->getArg(1)->setName("argv");
        dispatcher->getArg(2)->setName("argc");
        return dispatcher;
    }

Function* EshkolLLVMCodeGen::getOrCreateWideApplyDispatcher() {
        const char* name = "__eshkol_wide_apply_call";
        FunctionType* type = FunctionType::get(
            tagged_value_type,
            {tagged_value_type, ptr_type, int64_type, int64_type}, false);
        if (Function* existing = module->getFunction(name)) {
            return existing->getFunctionType() == type ? existing : nullptr;
        }
        const bool is_wasm = eshkolGetModuleTargetTriple(*module).isWasm();
        const bool is_repl = eshkol::llvm_codegen_detail::replModeEnabled();
        const bool uses_stdlib = eshkol::llvm_codegen_detail::usesStdlib();
        // When linking against precompiled stdlib.o, reuse the single
        // compiled wide-apply dispatcher exported by stdlib.o instead of
        // re-emitting 768 arms (0..255 x 3 switches) into every user module.
        // Without this, LLVM's AArch64 SelectionDAGISel spends >45s per user
        // module that calls dynamic (apply f xs).
        if (!library_mode && !is_repl && !is_wasm && uses_stdlib) {
            return Function::Create(type, Function::ExternalLinkage, name,
                                    module.get());
        }
        const std::string& host_path = eshkol::llvm_codegen_detail::sourceHostpath();
        const bool export_from_stdlib =
            library_mode && !is_wasm &&
            (module->getName() == "stdlib" ||
             (!host_path.empty() && eshkol_path_is_stdlib_module(host_path.c_str())));
        Function* dispatcher = Function::Create(
            type,
            export_from_stdlib ? Function::ExternalLinkage : Function::InternalLinkage,
            name,
            module.get());
        // Wide dispatch stubs emit dozens of arms loading 16-byte tagged_value_t
        // arguments; optimizing them at -O1+ collapses arms into a multi-thousand
        // instruction basic block where LLVM's AArch64 MachineScheduler goes O(N^2)
        // (>12 minutes per AOT module). Keep cold wide dispatchers unoptimized.
        dispatcher->addFnAttr(Attribute::NoInline);
        dispatcher->addFnAttr(Attribute::OptimizeNone);
        dispatcher->getArg(0)->setName("procedure");
        dispatcher->getArg(1)->setName("argv");
        dispatcher->getArg(2)->setName("argc");
        dispatcher->getArg(3)->setName("list");

        IRBuilder<>::InsertPointGuard guard(*builder);
        auto saved_debug_loc = builder->getCurrentDebugLocation();
        builder->SetCurrentDebugLocation(DebugLoc());
        Function* prev_function = current_function;
        current_function = dispatcher;

        builder->SetInsertPoint(BasicBlock::Create(*context, "entry", dispatcher));
        // The staging window carries the fixed arguments an arm needs -- no
        // procedure has more fixed parameters than a value call dispatches on
        // -- while the REST list is the original list's own tail, advanced
        // past that procedure's fixed count. Nothing is copied twice and
        // nothing is dropped, however long the list is.
        ArrayType* staging = ArrayType::get(tagged_value_type, kMaxVariadicFixedArms);
        Value* argv = builder->CreatePointerCast(dispatcher->getArg(1),
                                                 PointerType::getUnqual(staging));
        Value* argc = dispatcher->getArg(2);
        Value* staged = builder->CreateSelect(
            builder->CreateICmpUGT(argc, ConstantInt::get(int64_type, kMaxVariadicFixedArms)),
            ConstantInt::get(int64_type, kMaxVariadicFixedArms), argc, "staged_count");
        ClosureSpreadArgs spread{argv, staged, kMaxVariadicFixedArms,
                                 dispatcher->getArg(3), argc};
        Value* result = codegenClosureCall(dispatcher->getArg(0), {}, "apply-list",
                                           false, &spread);
        if (!eshkol::llvm_compat::terminatorOrNull(builder->GetInsertBlock())) {
            builder->CreateRet(result ? result : packNullToTaggedValue());
        }

        current_function = prev_function;
        builder->SetCurrentDebugLocation(saved_debug_loc);
        return dispatcher;
    }

void EshkolLLVMCodeGen::finalizeWideVariadicDispatcher() {
        Function* dispatcher = module->getFunction("__eshkol_wide_variadic_call");
        if (!dispatcher || !dispatcher->isDeclaration()) return;
        const int width = std::min(kMaxVariadicFixedArms,
                                   std::max(1, wide_variadic_max_args_));
        wide_variadic_defined_width_ = width;

        IRBuilder<>::InsertPointGuard guard(*builder);
        auto saved_debug_loc = builder->getCurrentDebugLocation();
        builder->SetCurrentDebugLocation(DebugLoc());
        Function* prev_function = current_function;
        current_function = dispatcher;

        builder->SetInsertPoint(BasicBlock::Create(*context, "entry", dispatcher));
        // The staging array the caller filled, addressed as the widest call in
        // this module; `argc` says how much of it is live, and the spread path
        // reads no further.
        ArrayType* staging = ArrayType::get(tagged_value_type, width);
        Value* args_ptr = builder->CreatePointerCast(dispatcher->getArg(1),
                                                     PointerType::getUnqual(staging));
        ClosureSpreadArgs spread{args_ptr, dispatcher->getArg(2), width,
                                 nullptr, dispatcher->getArg(2)};
        Value* result = codegenClosureCall(dispatcher->getArg(0), {}, "wide-variadic-call",
                                           false, &spread);
        if (!eshkol::llvm_compat::terminatorOrNull(builder->GetInsertBlock())) {
            builder->CreateRet(result ? result : packNullToTaggedValue());
        }

        current_function = prev_function;
        builder->SetCurrentDebugLocation(saved_debug_loc);
    }

Value* EshkolLLVMCodeGen::requireListArgument(Value* list, const char* who) {
        if (!list) return list;
        // One predicate decides what a list is, in the runtime, for every
        // caller: it accepts both cons tags, null-checks the header before
        // reading it, and raises naming the procedure. The walkers below treat
        // a cursor that is not a cons as the end of their input, so without
        // this a non-list argument either answers silently or is walked as a
        // cons address.
        Value* tagged = ensureTaggedValue(list);
        Value* slot = builder->CreateAlloca(tagged_value_type, nullptr, "list_arg_check");
        builder->CreateStore(tagged, slot);
        Function* check = module->getFunction("eshkol_require_list_argument");
        if (!check) {
            check = Function::Create(
                FunctionType::get(void_type, {ptr_type, ptr_type}, false),
                Function::ExternalLinkage, "eshkol_require_list_argument", module.get());
        }
        builder->CreateCall(check, {slot, builder->CreateGlobalString(who ? who : "iteration")});
        return list;
    }

void EshkolLLVMCodeGen::emitSpreadTooWideRaise(int width) {
        // Reached by apply and by any other call through a procedure value, so
        // the wording names neither.
        ctx_->emitRaise(("call: the procedure declares more than " + std::to_string(width) +
                         " fixed parameters, more than a call through a procedure "
                         "value dispatches on; call it by name").c_str());
    }

Value* EshkolLLVMCodeGen::codegenClosureSpreadCall(Value* closure, Value* slots, Value* count, int width) {
        Function* function = builder->GetInsertBlock()->getParent();
        BasicBlock* empty = BasicBlock::Create(*context, "spread_empty", function);
        BasicBlock* nonempty = BasicBlock::Create(*context, "spread_nonempty", function);
        BasicBlock* done = BasicBlock::Create(*context, "spread_done", function);
        builder->CreateCondBr(builder->CreateICmpEQ(count, ConstantInt::get(int64_type, 0)),
                              empty, nonempty);
        builder->SetInsertPoint(empty);
        Value* empty_result = codegenClosureCall(closure, {}, "apply");
        BasicBlock* empty_exit = builder->GetInsertBlock();
        builder->CreateBr(done);
        builder->SetInsertPoint(nonempty);
        ClosureSpreadArgs spread{slots, count, width};
        Value* spread_result = codegenClosureCall(closure, {}, "apply", true, &spread);
        BasicBlock* spread_exit = builder->GetInsertBlock();
        builder->CreateBr(done);
        builder->SetInsertPoint(done);
        PHINode* result = builder->CreatePHI(tagged_value_type, 2, "spread_result");
        result->addIncoming(empty_result, empty_exit);
        result->addIncoming(spread_result, spread_exit);
        return result;
    }

Value* EshkolLLVMCodeGen::codegenClosureListCall(Value* closure, Value* list_int) {
        constexpr int PREFIX_WINDOW = 16;
        Function* function = builder->GetInsertBlock()->getParent();
        BasicBlock* pre = builder->GetInsertBlock();
        BasicBlock* empty_call = BasicBlock::Create(*context, "apply_list_empty", function);
        BasicBlock* nonempty_call = BasicBlock::Create(*context, "apply_list_nonempty", function);
        BasicBlock* merge_call = BasicBlock::Create(*context, "apply_list_merge", function);
        builder->CreateCondBr(builder->CreateICmpEQ(list_int, ConstantInt::get(int64_type, 0)),
                              empty_call, nonempty_call);
        builder->SetInsertPoint(empty_call);
        Value* empty_result = codegenClosureCall(closure, {}, "apply-list-empty");
        BasicBlock* empty_exit = builder->GetInsertBlock();
        builder->CreateBr(merge_call);
        builder->SetInsertPoint(nonempty_call);
        ArrayType* args_type = ArrayType::get(tagged_value_type, PREFIX_WINDOW);
        IRBuilderBase::InsertPoint saved = builder->saveIP();
        builder->SetInsertPoint(&function->getEntryBlock(), function->getEntryBlock().begin());
        Value* args = builder->CreateAlloca(args_type, nullptr, "apply_list_prefix");
        Value* total_ptr = builder->CreateAlloca(int64_type, nullptr, "apply_list_total");
        Value* tail_ptr = builder->CreateAlloca(int64_type, nullptr, "apply_list_tail");
        builder->restoreIP(saved);
        builder->CreateStore(Constant::getNullValue(args_type), args);
        BasicBlock* cond = BasicBlock::Create(*context, "apply_list_cond", function);
        BasicBlock* body = BasicBlock::Create(*context, "apply_list_body", function);
        BasicBlock* done = BasicBlock::Create(*context, "apply_list_done", function);
        pre = builder->GetInsertBlock();
        builder->CreateBr(cond);
        builder->SetInsertPoint(cond);
        PHINode* i = builder->CreatePHI(int64_type, 2, "apply_list_i");
        PHINode* cur = builder->CreatePHI(int64_type, 2, "apply_list_cur");
        i->addIncoming(ConstantInt::get(int64_type, 0), pre);
        cur->addIncoming(list_int, pre);
        Value* keep = builder->CreateAnd(
            builder->CreateICmpULT(i, ConstantInt::get(int64_type, PREFIX_WINDOW)),
            builder->CreateICmpNE(cur, ConstantInt::get(int64_type, 0)));
        builder->CreateCondBr(keep, body, done);
        builder->SetInsertPoint(body);
        Value* cell = builder->CreateIntToPtr(cur, builder->getPtrTy());
        Value* elem = extractConsCarAsTaggedValue(cell);
        builder->CreateStore(elem, builder->CreateGEP(args_type, args,
            {ConstantInt::get(int64_type, 0), i}));
        Value* next = builder->CreateCall(getTaggedConsGetPtrFunc(),
            {cell, ConstantInt::getTrue(*context)});
        Value* next_i = builder->CreateAdd(i, ConstantInt::get(int64_type, 1));
        BasicBlock* back = builder->GetInsertBlock();
        builder->CreateBr(cond);
        i->addIncoming(next_i, back);
        cur->addIncoming(next, back);
        builder->SetInsertPoint(done);
        // Count the complete proper list separately from the bounded prefix;
        // fixed-arity dispatch must observe overflow instead of mistaking a
        // 256-element list for a 16-element call.
        builder->CreateStore(i, total_ptr);
        builder->CreateStore(cur, tail_ptr);
        BasicBlock* total_cond = BasicBlock::Create(*context, "apply_list_total_cond", function);
        BasicBlock* total_body = BasicBlock::Create(*context, "apply_list_total_body", function);
        BasicBlock* total_done = BasicBlock::Create(*context, "apply_list_total_done", function);
        builder->CreateBr(total_cond);
        builder->SetInsertPoint(total_cond);
        Value* total_cur = builder->CreateLoad(int64_type, tail_ptr);
        builder->CreateCondBr(builder->CreateICmpNE(total_cur, ConstantInt::get(int64_type, 0)), total_body, total_done);
        builder->SetInsertPoint(total_body);
        Value* total_cell = builder->CreateIntToPtr(total_cur, builder->getPtrTy());
        Value* total_next = builder->CreateCall(getTaggedConsGetPtrFunc(),
            {total_cell, ConstantInt::getTrue(*context)});
        builder->CreateStore(total_next, tail_ptr);
        Value* total_old = builder->CreateLoad(int64_type, total_ptr);
        builder->CreateStore(builder->CreateAdd(total_old, ConstantInt::get(int64_type, 1)), total_ptr);
        builder->CreateBr(total_cond);
        builder->SetInsertPoint(total_done);
        Value* total = builder->CreateLoad(int64_type, total_ptr);

        // A list longer than the inline window may be the fixed arguments of a
        // procedure that declares more of them than this window has arms for.
        // Those go through the module's one dispatcher, which carries an arm
        // for every arity a value call admits: without it, applying a
        // procedure of twenty parameters to twenty arguments raised, while
        // calling the same procedure directly, or by name, passed them.
        BasicBlock* wide_bb = BasicBlock::Create(*context, "apply_list_wide", function);
        BasicBlock* narrow_bb = BasicBlock::Create(*context, "apply_list_narrow", function);
        Value* wide_enough =
            builder->CreateICmpUGT(total, ConstantInt::get(int64_type, PREFIX_WINDOW));
        builder->CreateCondBr(wide_enough, wide_bb, narrow_bb);

        builder->SetInsertPoint(wide_bb);
        // The dispatcher reads an arm's fixed arguments from one staging array
        // as wide as the arities it dispatches on, so that prefix is copied
        // into one here; the list itself travels with it, and a variadic
        // procedure's rest list is that list's own tail past its fixed count.
        // A list longer than the window therefore costs nothing extra and
        // loses nothing.
        ArrayType* wide_type = ArrayType::get(tagged_value_type, kMaxVariadicFixedArms);
        IRBuilderBase::InsertPoint wide_saved = builder->saveIP();
        builder->SetInsertPoint(&function->getEntryBlock(), function->getEntryBlock().begin());
        Value* wide_args = builder->CreateAlloca(wide_type, nullptr, "apply_list_wide_args");
        builder->restoreIP(wide_saved);
        builder->CreateStore(Constant::getNullValue(wide_type), wide_args);
        BasicBlock* wide_cond = BasicBlock::Create(*context, "apply_wide_cond", function);
        BasicBlock* wide_body = BasicBlock::Create(*context, "apply_wide_body", function);
        BasicBlock* wide_call = BasicBlock::Create(*context, "apply_wide_call", function);
        BasicBlock* wide_pre = builder->GetInsertBlock();
        builder->CreateBr(wide_cond);
        builder->SetInsertPoint(wide_cond);
        PHINode* wide_i = builder->CreatePHI(int64_type, 2, "apply_wide_i");
        PHINode* wide_cur = builder->CreatePHI(int64_type, 2, "apply_wide_cur");
        wide_i->addIncoming(ConstantInt::get(int64_type, 0), wide_pre);
        wide_cur->addIncoming(list_int, wide_pre);
        // Stage only what an arm can read: the window's width, or the whole
        // list when it is shorter.
        Value* wide_staged_limit = builder->CreateSelect(
            builder->CreateICmpUGT(total,
                ConstantInt::get(int64_type, kMaxVariadicFixedArms)),
            ConstantInt::get(int64_type, kMaxVariadicFixedArms), total);
        builder->CreateCondBr(
            builder->CreateAnd(builder->CreateICmpULT(wide_i, wide_staged_limit),
                               builder->CreateICmpNE(wide_cur,
                                   ConstantInt::get(int64_type, 0))),
            wide_body, wide_call);
        builder->SetInsertPoint(wide_body);
        Value* wide_cell = builder->CreateIntToPtr(wide_cur, builder->getPtrTy());
        builder->CreateStore(extractConsCarAsTaggedValue(wide_cell),
            builder->CreateGEP(wide_type, wide_args,
                {ConstantInt::get(int64_type, 0), wide_i}));
        Value* wide_next = builder->CreateCall(getTaggedConsGetPtrFunc(),
            {wide_cell, ConstantInt::getTrue(*context)});
        // Both incoming values are built before the branch: an instruction
        // created afterwards would land past the block's terminator.
        Value* wide_next_i = builder->CreateAdd(wide_i, ConstantInt::get(int64_type, 1));
        BasicBlock* wide_back = builder->GetInsertBlock();
        builder->CreateBr(wide_cond);
        wide_i->addIncoming(wide_next_i, wide_back);
        wide_cur->addIncoming(wide_next, wide_back);
        builder->SetInsertPoint(wide_call);
        Value* wide_result = builder->CreateCall(
            getOrCreateWideApplyDispatcher(),
            {ensureTaggedValue(closure), wide_args, total, list_int},
            "apply_wide_result");
        BasicBlock* wide_exit = builder->GetInsertBlock();
        builder->CreateBr(merge_call);

        builder->SetInsertPoint(narrow_bb);
        ClosureSpreadArgs spread{args, i, PREFIX_WINDOW, list_int, total};
        Value* spread_result = codegenClosureCall(closure, {}, "apply-list", true, &spread);
        BasicBlock* spread_exit = builder->GetInsertBlock();
        builder->CreateBr(merge_call);
        builder->SetInsertPoint(merge_call);
        PHINode* result = builder->CreatePHI(tagged_value_type, 3, "apply_list_result");
        result->addIncoming(empty_result, empty_exit);
        result->addIncoming(spread_result, spread_exit);
        result->addIncoming(wide_result, wide_exit);
        return result;
    }

Function* EshkolLLVMCodeGen::getOrCreateGradSpreadHelper() {
        const char* helper_name = "__eshkol_ad_gradient_spread_call";
        if (Function* existing = module->getFunction(helper_name)) {
            return existing;
        }

        // (closure, whole-point vector, dual-element array, declared arity)
        FunctionType* helper_type = FunctionType::get(
            tagged_value_type,
            {tagged_value_type, tagged_value_type, PointerType::getUnqual(*context), int64_type},
            false);
        // Module-local: the only callers are this module's gradient sites, so it
        // never needs to be a discardable-or-not linkonce/weak definition.
        Function* helper = Function::Create(helper_type, Function::InternalLinkage,
                                           helper_name, module.get());
        Value* closure_arg = helper->getArg(0);
        Value* vector_arg = helper->getArg(1);
        Value* elems_arg = helper->getArg(2);
        Value* arity_arg = helper->getArg(3);
        closure_arg->setName("closure");
        vector_arg->setName("point_vector");
        elems_arg->setName("dual_elems");
        arity_arg->setName("declared_arity");

        IRBuilderBase::InsertPoint saved = builder->saveIP();
        BasicBlock* entry = BasicBlock::Create(*context, "entry", helper);
        builder->SetInsertPoint(entry);

        ArrayType* args_type = ArrayType::get(tagged_value_type, GRAD_MAX_ARITY);
        Value* args_array = builder->CreateAlloca(args_type, nullptr, "grad_spread_args");
        Value* null_tagged = packNullToTaggedValue();
        for (int i = 0; i < GRAD_MAX_ARITY; i++) {
            builder->CreateStore(null_tagged, builder->CreateGEP(args_type, args_array,
                {ConstantInt::get(int64_type, 0), ConstantInt::get(int64_type, i)}));
        }

        BasicBlock* over_bb = BasicBlock::Create(*context, "grad_arity_over", helper);
        BasicBlock* within_bb = BasicBlock::Create(*context, "grad_arity_ok", helper);
        BasicBlock* vector_bb = BasicBlock::Create(*context, "grad_call_vector", helper);
        BasicBlock* spread_bb = BasicBlock::Create(*context, "grad_call_spread", helper);
        BasicBlock* done_bb = BasicBlock::Create(*context, "grad_call_done", helper);

        Value* over_ceiling = builder->CreateAnd(
            builder->CreateICmpUGT(arity_arg, ConstantInt::get(int64_type, GRAD_MAX_ARITY)),
            builder->CreateICmpNE(arity_arg, ConstantInt::get(int64_type, GRAD_VARIADIC_ARITY)));
        builder->CreateCondBr(over_ceiling, over_bb, within_bb);

        builder->SetInsertPoint(over_bb);
        {
            Function* arity_err_fn = module->getFunction("eshkol_type_error_with_operand");
            if (!arity_err_fn) {
                FunctionType* ft = FunctionType::get(builder->getVoidTy(),
                    {builder->getPtrTy(), builder->getPtrTy(), builder->getPtrTy()}, false);
                arity_err_fn = Function::Create(ft, Function::ExternalLinkage,
                    "eshkol_type_error_with_operand", module.get());
                arity_err_fn->setDoesNotReturn();
            }
            Value* slot = builder->CreateAlloca(tagged_value_type, nullptr, "grad_arity_err_slot");
            builder->CreateStore(closure_arg, slot);
            Value* proc = builder->CreateGlobalString("gradient", "grad_arity_proc");
            Value* expected = builder->CreateGlobalString(
                "callable whose argument count is at most "
                + std::to_string(GRAD_MAX_ARITY)
                + " (a loss with more coordinates must take its point as one "
                  "vector argument)",
                "grad_arity_expected");
            builder->CreateCall(arity_err_fn, {proc, expected, slot});
            builder->CreateUnreachable();
        }

        // Arity 1 is the vectorized single-argument loss; arity 0 (unreadable)
        // and the variadic sentinel legitimately want that same form. A
        // closure flagged VARIADIC is always spread: the caller passes the
        // point's dimension as its arity (SW-248), and a one-coordinate point
        // is one scalar argument to it, not a vector -- `(gradient * '(3.0))`
        // through a wrapper is #(1).
        builder->SetInsertPoint(within_bb);
        Value* closure_flags = builder->CreateLoad(int8_type, builder->CreateGEP(int8_type,
            builder->CreateIntToPtr(unpackInt64FromTaggedValue(closure_arg), builder->getPtrTy()),
            ConstantInt::get(int64_type, 34)));
        Value* closure_is_variadic = builder->CreateICmpNE(
            builder->CreateAnd(closure_flags, ConstantInt::get(int8_type, CLOSURE_FLAG_VARIADIC)),
            ConstantInt::get(int8_type, 0));
        Value* wants_vector = builder->CreateAnd(builder->CreateNot(closure_is_variadic),
            builder->CreateOr(
                builder->CreateICmpULE(arity_arg, ConstantInt::get(int64_type, 1)),
                builder->CreateICmpEQ(arity_arg, ConstantInt::get(int64_type, GRAD_VARIADIC_ARITY))));
        builder->CreateCondBr(wants_vector, vector_bb, spread_bb);

        builder->SetInsertPoint(vector_bb);
        Value* vector_result = ensureTaggedValue(codegenClosureCall(closure_arg,
            std::vector<Value*>{vector_arg}, "autodiff"));
        BasicBlock* vector_exit = builder->GetInsertBlock();
        builder->CreateBr(done_bb);

        // Arity 2..GRAD_MAX_ARITY: stage that many dual elements and let the
        // closure dispatcher spread them (see ClosureSpreadArgs).
        builder->SetInsertPoint(spread_bb);
        Value* copy_idx = builder->CreateAlloca(int64_type, nullptr, "grad_spread_i");
        builder->CreateStore(ConstantInt::get(int64_type, 0), copy_idx);
        BasicBlock* copy_cond = BasicBlock::Create(*context, "grad_spread_copy_cond", helper);
        BasicBlock* copy_body = BasicBlock::Create(*context, "grad_spread_copy_body", helper);
        BasicBlock* copy_done = BasicBlock::Create(*context, "grad_spread_copy_done", helper);
        builder->CreateBr(copy_cond);

        builder->SetInsertPoint(copy_cond);
        Value* ci = builder->CreateLoad(int64_type, copy_idx);
        builder->CreateCondBr(builder->CreateICmpULT(ci, arity_arg), copy_body, copy_done);

        builder->SetInsertPoint(copy_body);
        // Reads exactly the elements the inlined per-arity cases read: the
        // dual vector's slots [0, arity).
        Value* src = builder->CreateLoad(tagged_value_type,
            builder->CreateGEP(tagged_value_type, elems_arg, ci));
        builder->CreateStore(src, builder->CreateGEP(args_type, args_array,
            {ConstantInt::get(int64_type, 0), ci}));
        builder->CreateStore(builder->CreateAdd(ci, ConstantInt::get(int64_type, 1)), copy_idx);
        builder->CreateBr(copy_cond);

        builder->SetInsertPoint(copy_done);
        ClosureSpreadArgs spread_args;
        spread_args.args_ptr = args_array;
        spread_args.count = arity_arg;
        spread_args.width = GRAD_MAX_ARITY;
        Value* spread_result = ensureTaggedValue(codegenClosureCall(closure_arg,
            std::vector<Value*>{}, "autodiff", true, &spread_args));
        BasicBlock* spread_exit = builder->GetInsertBlock();
        builder->CreateBr(done_bb);

        builder->SetInsertPoint(done_bb);
        PHINode* result = builder->CreatePHI(tagged_value_type, 2, "grad_call_result");
        result->addIncoming(vector_result, vector_exit);
        result->addIncoming(spread_result, spread_exit);
        builder->CreateRet(result);

        if (saved.isSet()) builder->restoreIP(saved);
        return helper;
    }

Value* EshkolLLVMCodeGen::codegenGradientSpreadCall(Value* closure_val, Value* point_vector,
                                     Value* dual_elems, Value* declared_arity) {
        Function* helper = getOrCreateGradSpreadHelper();
        return builder->CreateCall(helper, {ensureTaggedValue(closure_val),
                                            ensureTaggedValue(point_vector),
                                            dual_elems, declared_arity});
    }


#endif // ESHKOL_LLVM_BACKEND_ENABLED
