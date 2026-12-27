// Extracted modular LLVM codegen translation unit (zero behavior change).
#include "llvm_codegen_tu_prelude.h"

#ifdef ESHKOL_LLVM_BACKEND_ENABLED

Value* EshkolLLVMCodeGen::codegenTensor(const eshkol_ast_t* ast) {
        if (!ast || ast->type != ESHKOL_TENSOR) return nullptr;
        
        // Use class member tensor_type (shared by all tensor operations)

        // Get arena for OALR-compliant allocation
        Value* arena_ptr = getArenaPtr();

        // Allocate tensor with header via arena (OALR compliant - no malloc)
        Value* typed_tensor_ptr = builder->CreateCall(mem->getArenaAllocateTensorWithHeader(), {arena_ptr});

        // Allocate and populate dimensions array via arena
        Value* dims_size = ConstantInt::get(int64_type,
                                          ast->tensor_val.num_dimensions * sizeof(uint64_t));
        Value* typed_dims_ptr = builder->CreateCall(mem->getArenaAllocate(), {arena_ptr, dims_size});
        
        for (uint64_t i = 0; i < ast->tensor_val.num_dimensions; i++) {
            Value* dim_ptr = builder->CreateGEP(int64_type, typed_dims_ptr, 
                                              ConstantInt::get(int64_type, i));
            builder->CreateStore(ConstantInt::get(int64_type, ast->tensor_val.dimensions[i]), dim_ptr);
        }
        
        // Allocate and populate elements array via arena (OALR compliant)
        Value* elements_size = ConstantInt::get(int64_type,
                                             ast->tensor_val.total_elements * sizeof(int64_t));
        Value* typed_elements_ptr = builder->CreateCall(mem->getArenaAllocate(), {arena_ptr, elements_size});
        
        for (uint64_t i = 0; i < ast->tensor_val.total_elements; i++) {
            Value* element_val = codegenAST(&ast->tensor_val.elements[i]);
            if (element_val) {
                // CRITICAL FIX: Store elements as int64, but preserve double bit patterns
                if (element_val->getType() != int64_type) {
                    if (element_val->getType()->isIntegerTy()) {
                        element_val = builder->CreateSExtOrTrunc(element_val, int64_type);
                    } else if (element_val->getType()->isFloatingPointTy()) {
                        // Use BitCast for doubles, NOT FPToSI (which truncates to integer!)
                        element_val = builder->CreateBitCast(element_val, int64_type);
                    } else {
                        // SW-182: this lowering is for a literal whose elements
                        // are raw numbers. An element that evaluates to anything
                        // else (a variable, a call, a parameter: a tagged value)
                        // used to be stored as the constant 0 with no
                        // diagnostic. A lowering must never invent a value, so
                        // this is a compile-time failure. A literal with
                        // computed elements is an ESHKOL_TENSOR_OP, which
                        // TensorCodegen::tensorOperation evaluates element by
                        // element.
                        eshkol_error("tensor literal element %llu is not a raw number; "
                                     "a literal with computed elements must be built as a tensor operation",
                                     (unsigned long long)i);
                        return nullptr;
                    }
                }
                
                Value* elem_ptr = builder->CreateGEP(int64_type, typed_elements_ptr,
                                                   ConstantInt::get(int64_type, i));
                builder->CreateStore(element_val, elem_ptr);
            }
        }
        
        // Store fields in tensor structure
        Value* dims_field_ptr = builder->CreateStructGEP(tensor_type, typed_tensor_ptr, 0);
        builder->CreateStore(typed_dims_ptr, dims_field_ptr);
        
        Value* num_dims_field_ptr = builder->CreateStructGEP(tensor_type, typed_tensor_ptr, 1);
        builder->CreateStore(ConstantInt::get(int64_type, ast->tensor_val.num_dimensions), num_dims_field_ptr);
        
        Value* elements_field_ptr = builder->CreateStructGEP(tensor_type, typed_tensor_ptr, 2);
        builder->CreateStore(typed_elements_ptr, elements_field_ptr);
        
        Value* total_elements_field_ptr = builder->CreateStructGEP(tensor_type, typed_tensor_ptr, 3);
        builder->CreateStore(ConstantInt::get(int64_type, ast->tensor_val.total_elements), total_elements_field_ptr);
        
        // Return pointer to tensor as int64
        return builder->CreatePtrToInt(typed_tensor_ptr, int64_type);
    }

void EshkolLLVMCodeGen::emitVrefBoundsRaise(const char* message) {
        Function* raise_func = module->getFunction("eshkol_raise");
        if (!raise_func) {
            FunctionType* raise_type = FunctionType::get(
                builder->getVoidTy(), {builder->getPtrTy()}, false);
            raise_func = Function::Create(raise_type, Function::ExternalLinkage,
                "eshkol_raise", module.get());
            raise_func->setDoesNotReturn();
        }
        Function* make_exc_func = module->getFunction("eshkol_make_exception_with_header");
        if (!make_exc_func) {
            FunctionType* make_type = FunctionType::get(builder->getPtrTy(),
                {builder->getInt32Ty(), builder->getPtrTy()}, false);
            make_exc_func = Function::Create(make_type, Function::ExternalLinkage,
                "eshkol_make_exception_with_header", module.get());
        }
        Value* msg = builder->CreateGlobalString(message);
        Value* exc_type = ConstantInt::get(builder->getInt32Ty(), ESHKOL_EXCEPTION_ERROR);
        Value* exc = builder->CreateCall(make_exc_func, {exc_type, msg});
        builder->CreateCall(raise_func, {exc});
        builder->CreateUnreachable();
    }

Value* EshkolLLVMCodeGen::codegenTensorVectorRef(const eshkol_operations_t* op) {
        // vref: (vref tensor index) - shorthand for (tensor-get tensor index)
        // Simplified 1D tensor access for numerical arrays
        // PHASE 3/4 FIX: Now AD-aware - detects and preserves AD node pointers
        if (op->call_op.num_vars != 2) {
            eshkol_arity_error_current("vref requires exactly 2 arguments: tensor and index");
            return nullptr;
        }

        Value* vector_val = codegenAST(&op->call_op.variables[0]);
        Value* index = codegenAST(&op->call_op.variables[1]);
        if (!vector_val || !index) return nullptr;

        // RUNTIME LIST-INDEX UNWRAP — Bug II fix (2026-05-07):
        // NumPy/JAX idiom `(tensor-ref t (list i j k))` passes a list
        // as the index. Previously routed through
        // `eshkol_unwrap_list_index`, which returns ONLY the car of
        // the cons — silently collapsing every (0 _ _) read on a 3D
        // tensor to flat[0]. Replaced with `eshkol_vref_unwrap_index`,
        // which peeks at the tensor's own dims/ndim at runtime: if
        // it's a tensor, walks the cons chain and computes a proper
        // row-major linear offset; otherwise falls back to the old
        // car-only behavior (preserving scheme-vector and scalar
        // gradient semantics).
        //
        // tagged_value_t passed by pointer — backend convention for
        // runtime-call marshalling; direct struct-by-value surfaces
        // ABI differences between LLVM-emitted struct calls and C-level
        // ones on ARM64, which we don't want to depend on.
        if (index->getType() != tagged_value_type) {
            TypedValue tv = detectValueType(index);
            index = typedValueToTaggedValue(tv);
        }
        {
            Function* unwrap_fn = module->getFunction("eshkol_vref_unwrap_index");
            if (!unwrap_fn) {
                FunctionType* ft = FunctionType::get(
                    int64_type,
                    {builder->getPtrTy(), builder->getPtrTy()},
                    false);
                unwrap_fn = Function::Create(ft, Function::ExternalLinkage,
                    "eshkol_vref_unwrap_index", module.get());
            }
            // Materialise both tagged_values to stable alloca slots so
            // the helper can read them as `const eshkol_tagged_value_t*`.
            IRBuilderBase::InsertPoint saved = builder->saveIP();
            Function* cur_fn = builder->GetInsertBlock()->getParent();
            builder->SetInsertPoint(&cur_fn->getEntryBlock(), cur_fn->getEntryBlock().begin());
            Value* vec_slot = builder->CreateAlloca(tagged_value_type, nullptr, "vref_vec_slot");
            Value* idx_slot = builder->CreateAlloca(tagged_value_type, nullptr, "vref_idx_slot");
            builder->restoreIP(saved);
            // vector_val may not yet be tagged (e.g. raw heap pointer from
            // CreateTensor) — coerce so the helper can inspect its type tag.
            Value* vec_tagged = vector_val;
            if (vec_tagged->getType() != tagged_value_type) {
                TypedValue vtv = detectValueType(vec_tagged);
                vec_tagged = typedValueToTaggedValue(vtv);
            }
            builder->CreateStore(vec_tagged, vec_slot);
            builder->CreateStore(index, idx_slot);
            Value* unwrapped_i64 = builder->CreateCall(unwrap_fn, {vec_slot, idx_slot});
            // Repack as INT64 tagged_value so the downstream dispatch sees
            // a scalar and routes to the regular tensor-int-index path.
            index = packInt64ToTaggedValue(unwrapped_i64, true);
        }
        
        // CRITICAL FIX: Detect if input is AD_NODE_PTR (scalar gradient case) vs TENSOR_PTR
        // Gradient with scalar functions passes single AD node, not tensor!
        Function* current_func = builder->GetInsertBlock()->getParent();

        // Consolidated pointer system: Check for CALLABLE, HEAP_PTR, or scalar
        // - CALLABLE (9): AD nodes, closures, lambdas
        // - HEAP_PTR (8): vectors, tensors (distinguished by header subtype)
        // - DOUBLE/INT64: scalar value (gradient returns scalar for scalar input)
        Value* input_type = getTaggedValueType(vector_val);
        Value* input_base_type = getBaseType(input_type);

        Value* is_callable = builder->CreateICmpEQ(input_base_type,
            ConstantInt::get(int8_type, ESHKOL_VALUE_CALLABLE));
        Value* is_double = builder->CreateICmpEQ(input_base_type,
            ConstantInt::get(int8_type, ESHKOL_VALUE_DOUBLE));
        Value* is_int64 = builder->CreateICmpEQ(input_base_type,
            ConstantInt::get(int8_type, ESHKOL_VALUE_INT64));
        Value* is_scalar = builder->CreateOr(is_double, is_int64);

        BasicBlock* scalar_input = BasicBlock::Create(*context, "vref_scalar_input", current_func);
        BasicBlock* ad_node_input = BasicBlock::Create(*context, "vref_ad_node_input", current_func);
        BasicBlock* heap_ptr_dispatch = BasicBlock::Create(*context, "vref_heap_ptr_dispatch", current_func);
        BasicBlock* scheme_vector_input = BasicBlock::Create(*context, "vref_scheme_vector_input", current_func);
        BasicBlock* tensor_input = BasicBlock::Create(*context, "vref_tensor_input", current_func);
        BasicBlock* vref_final = BasicBlock::Create(*context, "vref_final", current_func);

        BasicBlock* check_callable = BasicBlock::Create(*context, "vref_check_callable", current_func);
        // Scalar inputs: (tensor-ref 6.0 0) → return 6.0 directly
        // The tensor path reads its source through this slot, so a dense
        // AD node can hand it a projection instead of the node (ADR-0023).
        IRBuilderBase::InsertPoint vref_saved_ip = builder->saveIP();
        if (current_func && !current_func->empty()) {
            BasicBlock& vref_entry = current_func->getEntryBlock();
            builder->SetInsertPoint(&vref_entry, vref_entry.begin());
        }
        Value* vref_src_slot = builder->CreateAlloca(int64_type, nullptr, "vref_src");
        builder->restoreIP(vref_saved_ip);
        builder->CreateStore(safeExtractInt64(vector_val), vref_src_slot);
        builder->CreateCondBr(is_scalar, scalar_input, check_callable);

        builder->SetInsertPoint(check_callable);
        BasicBlock* check_heap_ptr = BasicBlock::Create(*context, "vref_check_heap_ptr", current_func);
        builder->CreateCondBr(is_callable, ad_node_input, check_heap_ptr);

        // Anything that is not a scalar or an AD node must be a Scheme vector
        // or a tensor (SW-221): a list, string or other heap object used to
        // fall through to the tensor path and fault reading a tensor header.
        builder->SetInsertPoint(check_heap_ptr);
        tagged_->requireContainer(vector_val,
            eshkol::TaggedValueCodegen::containerBit(HEAP_SUBTYPE_VECTOR) |
                eshkol::TaggedValueCodegen::containerBit(HEAP_SUBTYPE_TENSOR),
            "tensor-ref", "tensor or vector");
        builder->CreateBr(heap_ptr_dispatch);

        // HEAP_PTR dispatch: Read header subtype to distinguish vector vs tensor
        builder->SetInsertPoint(heap_ptr_dispatch);
        Value* heap_ptr_int = unpackInt64FromTaggedValue(vector_val);
        Value* heap_ptr = builder->CreateIntToPtr(heap_ptr_int, builder->getPtrTy());
        // Header is at ptr - 8 bytes
        Value* header_ptr = builder->CreateGEP(int8_type, heap_ptr,
            ConstantInt::get(int64_type, eshkol::CodegenContext::headerFieldOffset(eshkol::CodegenContext::ObjectHeaderField::Subtype)));
        // Subtype is first byte of header
        Value* subtype = builder->CreateLoad(int8_type, header_ptr);

        Value* is_vector_subtype = builder->CreateICmpEQ(subtype,
            ConstantInt::get(int8_type, HEAP_SUBTYPE_VECTOR));
        builder->CreateCondBr(is_vector_subtype, scheme_vector_input, tensor_input);
        
        // SCALAR INPUT: (tensor-ref scalar 0) → return scalar directly
        // This handles gradient returning a scalar for scalar-input functions
        builder->SetInsertPoint(scalar_input);
        Value* scalar_result = ensureTaggedValue(vector_val);
        builder->CreateBr(vref_final);
        BasicBlock* scalar_exit = builder->GetInsertBlock();

        // AD NODE INPUT: Extract value directly from AD node structure (NOT tensor!)
        builder->SetInsertPoint(ad_node_input);
        
        // Unpack AD node pointer from tagged_value
        Value* ad_node_ptr = unpackPtrFromTaggedValue(vector_val);

        // A CALLABLE AD node with a tensor_value is a DENSE tensor node (the
        // dense reverse path's result). Indexing it means indexing its
        // elements, so it is projected through the runtime and read by the
        // tensor path below; only a node without a tensor value is the scalar
        // node the comment above describes. Returning the dense node itself
        // gave `(tensor-ref (matmul A x) i)` the whole vector (SW-181).
        {
            Value* vref_node = ad_node_ptr->getType()->isPointerTy()
                ? ad_node_ptr : builder->CreateIntToPtr(ad_node_ptr, builder->getPtrTy());
            Value* vref_tv = builder->CreateLoad(builder->getPtrTy(),
                builder->CreateStructGEP(ctx_->adNodeType(), vref_node, 6));
            BasicBlock* vref_dense = BasicBlock::Create(*context, "vref_dense_node", current_func);
            BasicBlock* vref_scalar_node = BasicBlock::Create(*context, "vref_scalar_node", current_func);
            builder->CreateCondBr(builder->CreateICmpNE(vref_tv,
                ConstantPointerNull::get(builder->getPtrTy())), vref_dense, vref_scalar_node);

            builder->SetInsertPoint(vref_dense);
            Function* vref_proj_fn = module->getFunction("eshkol_ad_dense_node_elements");
            if (!vref_proj_fn) {
                vref_proj_fn = Function::Create(
                    FunctionType::get(builder->getPtrTy(), {builder->getPtrTy()}, false),
                    Function::ExternalLinkage, "eshkol_ad_dense_node_elements", module.get());
            }
            Value* vref_projected = builder->CreateCall(vref_proj_fn, {vref_node});
            builder->CreateStore(builder->CreatePtrToInt(vref_projected, int64_type), vref_src_slot);
            builder->CreateBr(tensor_input);

            builder->SetInsertPoint(vref_scalar_node);
        }
        
        // AD node struct: {type, value, gradient, input1, input2, id}
        // We want field 1 (value)
        // Return value as tagged_value (gradient expects this)
        Value* ad_result = packPtrToTaggedValue(ad_node_ptr, ESHKOL_VALUE_CALLABLE);
        builder->CreateBr(vref_final);
        BasicBlock* ad_node_exit = builder->GetInsertBlock();

        // SCHEME VECTOR INPUT: Handle Scheme vectors (from (vector ...))
        // Scheme vector layout: [length (8 bytes)] + [tagged_value elements (16 bytes each)]
        builder->SetInsertPoint(scheme_vector_input);

        Value* scheme_vec_ptr_int = unpackInt64FromTaggedValue(vector_val);
        Value* scheme_vec_ptr = builder->CreateIntToPtr(scheme_vec_ptr_int, builder->getPtrTy());

        // Get index as int64
        Value* scheme_index_int = safeExtractInt64(index);

        // Bounds check: 0 <= idx < length.  The Scheme-vector length word lives
        // at offset 0; without this guard (tensor-ref (vector ...) idx) with an
        // out-of-range idx was an out-of-bounds heap READ (ASAN: SEGV).
        {
            Value* svec_len = builder->CreateLoad(int64_type, scheme_vec_ptr);
            Value* svec_neg = builder->CreateICmpSLT(scheme_index_int,
                ConstantInt::get(int64_type, 0));
            Value* svec_big = builder->CreateICmpSGE(scheme_index_int, svec_len);
            Value* svec_bad = builder->CreateOr(svec_neg, svec_big);
            BasicBlock* svec_ok = BasicBlock::Create(*context, "vref_svec_bounds_ok", current_func);
            BasicBlock* svec_fail = BasicBlock::Create(*context, "vref_svec_bounds_fail", current_func);
            builder->CreateCondBr(svec_bad, svec_fail, svec_ok);
            builder->SetInsertPoint(svec_fail);
            emitVrefBoundsRaise("tensor-ref: index out of bounds");
            builder->SetInsertPoint(svec_ok);
        }

        // Get pointer to elements (after length field - 8 bytes offset)
        Value* scheme_elem_base = builder->CreateGEP(int8_type, scheme_vec_ptr,
            ConstantInt::get(int64_type, 8));
        Value* scheme_elem_base_typed = builder->CreateBitCast(scheme_elem_base, PointerType::getUnqual(*context));

        // Get element at index
        Value* scheme_elem_ptr = builder->CreateGEP(tagged_value_type, scheme_elem_base_typed, scheme_index_int);
        Value* scheme_result = builder->CreateLoad(tagged_value_type, scheme_elem_ptr);
        builder->CreateBr(vref_final);
        BasicBlock* scheme_vector_exit = builder->GetInsertBlock();

        // TENSOR INPUT: Normal tensor access path (existing logic)
        builder->SetInsertPoint(tensor_input);
        Value* tagged_slot_result = nullptr;
        BasicBlock* tagged_slot_exit = nullptr;

        // Unpack if tagged_value (lambda parameters are tagged_value)
        Value* vector_ptr_int = builder->CreateLoad(int64_type, vref_src_slot);
        Value* index_int = safeExtractInt64(index);
        
        // Use class member tensor_type (shared by all tensor operations)
        
        Value* vector_ptr = builder->CreateIntToPtr(vector_ptr_int, builder->getPtrTy());

        // Get elements array
        Value* elements_field = builder->CreateStructGEP(tensor_type, vector_ptr, 2);
        Value* elements_ptr = builder->CreateLoad(PointerType::getUnqual(*context), elements_field);
        Value* typed_elements_ptr = builder->CreatePointerCast(elements_ptr, builder->getPtrTy());

        // Bounds check: 0 <= idx < total_elements.  This 2-arg tensor-ref/vref
        // path indexed the flat element buffer with no guard, so a negative or
        // out-of-range index (e.g. (tensor-ref t 900000000000)) was an
        // out-of-bounds heap READ (ASAN: SEGV on READ). Field 3 is
        // total_elements. Mirrors the guard the collection vector-ref path and
        // tensor-set! already enforce.
        {
            Value* total_field = builder->CreateStructGEP(tensor_type, vector_ptr, 3);
            Value* total_elems = builder->CreateLoad(int64_type, total_field);
            Value* tref_neg = builder->CreateICmpSLT(index_int,
                ConstantInt::get(int64_type, 0));
            Value* tref_big = builder->CreateICmpSGE(index_int, total_elems);
            Value* tref_bad = builder->CreateOr(tref_neg, tref_big);
            BasicBlock* tref_ok = BasicBlock::Create(*context, "vref_tensor_bounds_ok", current_func);
            BasicBlock* tref_fail = BasicBlock::Create(*context, "vref_tensor_bounds_fail", current_func);
            builder->CreateCondBr(tref_bad, tref_fail, tref_ok);
            builder->SetInsertPoint(tref_fail);
            emitVrefBoundsRaise("tensor-ref: index out of bounds");
            builder->SetInsertPoint(tref_ok);
        }

        // A jet tensor (a forward-mode derivative carrier stored by
        // construction or a mutator, ADR-0020 amendment 2) or a boxed carrier
        // holds 16-byte tagged values: the slot IS the value, whole, with
        // nothing to decode. Reading it as an 8-byte f64 answered the carrier's
        // pointer bits (0 or a denormal) for a derivative that passed through
        // `(tensor ...)` (SW-197).
        {
            Value* tref_dtype = builder->CreateLoad(int64_type,
                builder->CreateStructGEP(tensor_type, vector_ptr, 4), "tref_dtype");
            Value* tref_is_tagged = ctx_->emitDtypeHasTaggedSlots(tref_dtype);
            BasicBlock* tref_tagged = BasicBlock::Create(*context, "vref_tensor_tagged_slot", current_func);
            BasicBlock* tref_numeric = BasicBlock::Create(*context, "vref_tensor_numeric_slot", current_func);
            builder->CreateCondBr(tref_is_tagged, tref_tagged, tref_numeric);
            builder->SetInsertPoint(tref_tagged);
            tagged_slot_result = builder->CreateLoad(tagged_value_type,
                builder->CreateGEP(tagged_value_type, typed_elements_ptr, index_int), "tref_tagged_value");
            builder->CreateBr(vref_final);
            tagged_slot_exit = builder->GetInsertBlock();
            builder->SetInsertPoint(tref_numeric);
        }

        // Load element as int64 (could be double bitcasted OR AD node pointer)
        Value* elem_ptr = builder->CreateGEP(int64_type, typed_elements_ptr, index_int);
        Value* elem_as_int64 = builder->CreateLoad(int64_type, elem_ptr);
        
        // A tensor's element slot holds EITHER an f64 bit pattern or, while a
        // reverse-mode sweep is running, a pointer to the AD tape node standing
        // in for that element. Which one it is is decided by whether AD mode is
        // active — NOT by inspecting the bits.
        //
        // Reading it back out used to guess from the bits in BOTH modes:
        // `bits < 1000` meant "small integer" and a zero IEEE-754 exponent
        // field meant "pointer". Both tests misread genuine f64 data, because a
        // SUBNORMAL double has a zero exponent field by definition. A tensor
        // element such as 2.7e-309 (bits 0x0001f62a6a61f608) was therefore
        // handed back as a CALLABLE holding 0x0001f62a6a61f608 as an address,
        // and the next arithmetic op dereferenced that bit pattern -> SIGSEGV at
        // exactly the element's value. Subnormals in the bits<1000 window
        // (up to ~4.9e-321) were silently returned as the integers 1..999.
        //
        // Found during tensor-operand and checkpoint-resume hardening: a model
        // resumed from a checkpoint reaches subnormal magnitudes as a matter of
        // course — an Adam moment that stops receiving gradient decays by
        // beta^step — so the fault was deterministic (its address WAS the stored
        // value) and only ever appeared after a resume, never on a fresh run
        // whose moments are still exactly 0.0.
        //
        // Outside AD mode a tensor element is unconditionally an f64 bit
        // pattern, so no guessing is needed or allowed. This matches what the
        // compound-tensor element read already does.
        Value* in_ad_mode = builder->CreateLoad(int1_type, ad_mode_active);

        BasicBlock* ad_mode_check = BasicBlock::Create(*context, "vref_ad_mode_check", current_func);
        BasicBlock* normal_mode_check = BasicBlock::Create(*context, "vref_normal_mode_check", current_func);
        BasicBlock* vref_merge = BasicBlock::Create(*context, "vref_merge", current_func);
        
        builder->CreateCondBr(in_ad_mode, ad_mode_check, normal_mode_check);

        // AD mode path: MUST STILL distinguish AD nodes from regular doubles!
        // Captured tensors like 'x' contain regular doubles even when ad_mode_active=true
        builder->SetInsertPoint(ad_mode_check);
        Value* is_small_in_ad = builder->CreateICmpULT(elem_as_int64,
            ConstantInt::get(int64_type, 1000));
        BasicBlock* ad_mode_small = BasicBlock::Create(*context, "vref_ad_small", current_func);
        BasicBlock* ad_mode_large = BasicBlock::Create(*context, "vref_ad_large", current_func);
        builder->CreateCondBr(is_small_in_ad, ad_mode_small, ad_mode_large);

        // AD mode, small value: integer
        builder->SetInsertPoint(ad_mode_small);
        Value* ad_int_tagged = packInt64ToTaggedValue(elem_as_int64, true);
        builder->CreateBr(vref_merge);
        BasicBlock* ad_small_exit = builder->GetInsertBlock();

        // AD mode, large value: CRITICAL FIX - use IEEE754 exponent check like normal mode
        // AD node pointers are memory addresses (no exponent bits in high position)
        // Doubles have exponent bits set (0x7FF0000000000000 mask)
        builder->SetInsertPoint(ad_mode_large);
        Value* ad_exponent_mask = ConstantInt::get(int64_type, 0x7FF0000000000000ULL);
        Value* ad_exponent_bits = builder->CreateAnd(elem_as_int64, ad_exponent_mask);
        Value* ad_has_exponent = builder->CreateICmpNE(ad_exponent_bits,
            ConstantInt::get(int64_type, 0));
        // Require the candidate to also sit below the pointer ceiling, matching
        // the predicate the matmul/reduce AD paths use. A zero exponent alone
        // admits every subnormal; the ceiling rejects the large-mantissa ones.
        Value* ad_below_ptr_ceiling = builder->CreateICmpULT(elem_as_int64,
            ConstantInt::get(int64_type, 0x0001000000000000ULL));
        Value* ad_is_double_like = builder->CreateOr(ad_has_exponent,
            builder->CreateNot(ad_below_ptr_ceiling));

        BasicBlock* ad_large_is_double = BasicBlock::Create(*context, "vref_ad_large_double", current_func);
        BasicBlock* ad_large_is_ptr = BasicBlock::Create(*context, "vref_ad_large_ptr", current_func);
        builder->CreateCondBr(ad_is_double_like, ad_large_is_double, ad_large_is_ptr);

        // AD mode, large value with exponent: it's a double (e.g., captured constant tensor)
        builder->SetInsertPoint(ad_large_is_double);
        Value* ad_elem_double = builder->CreateBitCast(elem_as_int64, double_type);
        Value* ad_double_tagged = packDoubleToTaggedValue(ad_elem_double);
        builder->CreateBr(vref_merge);
        BasicBlock* ad_double_exit = builder->GetInsertBlock();

        // AD mode, large value without exponent: AD node pointer
        builder->SetInsertPoint(ad_large_is_ptr);
        Value* ad_ptr = builder->CreateIntToPtr(elem_as_int64, PointerType::getUnqual(*context));
        Value* ad_tagged = packPtrToTaggedValue(ad_ptr, ESHKOL_VALUE_CALLABLE);
        builder->CreateBr(vref_merge);
        BasicBlock* ad_large_exit = builder->GetInsertBlock();
        
        // Normal mode path: the slot is an f64 bit pattern, full stop. No
        // bit-pattern classification — that is what misread subnormals as
        // pointers and as small integers.
        builder->SetInsertPoint(normal_mode_check);
        Value* elem_double = builder->CreateBitCast(elem_as_int64, double_type);
        Value* double_tagged = packDoubleToTaggedValue(elem_double);
        builder->CreateBr(vref_merge);
        BasicBlock* double_exit = builder->GetInsertBlock();
        
        // Merge: Return tagged_value (double, or an AD node while a sweep runs)
        builder->SetInsertPoint(vref_merge);
        PHINode* result_phi = builder->CreatePHI(tagged_value_type, 4, "vref_result");
        result_phi->addIncoming(ad_int_tagged, ad_small_exit);
        result_phi->addIncoming(ad_double_tagged, ad_double_exit);  // AD mode double (captured tensors)
        result_phi->addIncoming(ad_tagged, ad_large_exit);          // AD mode AD node pointer
        result_phi->addIncoming(double_tagged, double_exit);
        builder->CreateBr(vref_final);
        
        // Final merge: Return tensor element, Scheme vector element, or AD node
        builder->SetInsertPoint(vref_final);
        PHINode* final_result = builder->CreatePHI(tagged_value_type, 5, "vref_final_result");
        final_result->addIncoming(scalar_result, scalar_exit);
        final_result->addIncoming(ad_result, ad_node_exit);
        final_result->addIncoming(scheme_result, scheme_vector_exit);
        final_result->addIncoming(tagged_slot_result, tagged_slot_exit);
        final_result->addIncoming(result_phi, vref_merge);

        return final_result;
    }

Value* EshkolLLVMCodeGen::codegenMatmul(const eshkol_operations_t* op) {
        if (op->call_op.num_vars != 2) {
            eshkol_arity_error_current("matmul requires exactly 2 arguments");
            return nullptr;
        }

        Value* tensor_a = codegenAST(&op->call_op.variables[0]);
        Value* tensor_b = codegenAST(&op->call_op.variables[1]);
        if (!tensor_a || !tensor_b) return nullptr;

        // AD-aware input extraction: each input may be a plain tensor (HEAP_PTR)
        // or an AD node wrapping a tensor (CALLABLE with CALLABLE_SUBTYPE_AD_NODE).
        // We extract both the tensor struct pointer (for computation) and the
        // AD node pointer (for gradient tracking, nullptr if not AD).
        auto extractTensorAndADNode = [&](Value* input, Value*& out_tensor_ptr, Value*& out_ad_node) {
            if (input->getType() != tagged_value_type) {
                // Raw pointer, not tagged — just convert
                out_tensor_ptr = builder->CreateIntToPtr(input, builder->getPtrTy());
                out_ad_node = ConstantPointerNull::get(PointerType::getUnqual(*context));
                return;
            }

            Function* cur_fn = builder->GetInsertBlock()->getParent();
            auto null_ptr = ConstantPointerNull::get(PointerType::getUnqual(*context));

            // Extract type tag and check if CALLABLE
            Value* type_tag = tagged_->getType(input);
            Value* base_type = tagged_->getBaseType(type_tag);
            Value* is_callable = builder->CreateICmpEQ(base_type,
                ConstantInt::get(builder->getInt8Ty(), ESHKOL_VALUE_CALLABLE));

            BasicBlock* callable_bb = BasicBlock::Create(*context, "mm_callable", cur_fn);
            BasicBlock* plain_bb = BasicBlock::Create(*context, "mm_plain", cur_fn);
            BasicBlock* merge_bb = BasicBlock::Create(*context, "mm_input_merge", cur_fn);

            builder->CreateCondBr(is_callable, callable_bb, plain_bb);

            // CALLABLE path: check AD node subtype
            builder->SetInsertPoint(callable_bb);
            Value* raw_ptr_int = unpackInt64FromTaggedValue(input);
            Value* raw_ptr = builder->CreateIntToPtr(raw_ptr_int, builder->getPtrTy());
            Value* is_ad = tagged_->checkCallableSubtype(input, CALLABLE_SUBTYPE_AD_NODE);

            BasicBlock* ad_bb = BasicBlock::Create(*context, "mm_ad_input", cur_fn);
            BasicBlock* not_ad_bb = BasicBlock::Create(*context, "mm_not_ad", cur_fn);
            builder->CreateCondBr(is_ad, ad_bb, not_ad_bb);

            // AD node path: build a zero-copy tensor view over the node's dense
            // buffer.
            //
            // `tensor_value` (field 6) is the dense f64 ELEMENT buffer -- the
            // convention every tensor AD-node producer follows (the qLLM
            // bridge's make_node, recordADNodeTensor, and the dense matmul
            // below) -- with `shape` (13) / `ndim` (14) describing it. This
            // block used to load field 6 and hand it on AS a tensor struct,
            // which would have misread the first three words of the element
            // buffer as {dims, ndim, elements}; it had never executed, because
            // nothing on the compiled path produced an AD-node-tagged tensor
            // until the dense path landed (SW-48).
            builder->SetInsertPoint(ad_bb);
            StructType* ad_type = ctx_->adNodeType();
            Value* ad_elems = builder->CreateLoad(builder->getPtrTy(),
                builder->CreateStructGEP(ad_type, raw_ptr, 6));
            // A CALLABLE AD node with no tensor value is a SCALAR node, which
            // is a type error for matmul: route it to the checked unpack so it
            // raises a catchable condition rather than reading a null buffer.
            BasicBlock* ad_tensor_bb = BasicBlock::Create(*context, "mm_ad_tensor", cur_fn);
            builder->CreateCondBr(
                builder->CreateICmpNE(ad_elems, null_ptr), ad_tensor_bb, plain_bb);

            builder->SetInsertPoint(ad_tensor_bb);
            Value* ad_shape = builder->CreateLoad(builder->getPtrTy(),
                builder->CreateStructGEP(ad_type, raw_ptr, 13));
            Value* ad_ndim = builder->CreateLoad(int64_type,
                builder->CreateStructGEP(ad_type, raw_ptr, 14));
            Function* mm_total_fn = module->getFunction("eshkol_ad_node_total_elements");
            if (!mm_total_fn) {
                FunctionType* mm_total_ty = FunctionType::get(
                    int64_type, {builder->getPtrTy()}, false);
                mm_total_fn = Function::Create(mm_total_ty, Function::ExternalLinkage,
                                               "eshkol_ad_node_total_elements", module.get());
            }
            Value* ad_total = builder->CreateCall(mm_total_fn, {raw_ptr}, "mm_ad_total");
            Value* mm_view_arena = getArenaPtr();
            Value* tensor_from_ad = builder->CreateCall(
                mem->getArenaAllocateTensorWithHeader(), {mm_view_arena}, "mm_ad_view");
            builder->CreateStore(ad_shape,
                builder->CreateStructGEP(tensor_type, tensor_from_ad, 0));
            builder->CreateStore(ad_ndim,
                builder->CreateStructGEP(tensor_type, tensor_from_ad, 1));
            builder->CreateStore(ad_elems,
                builder->CreateStructGEP(tensor_type, tensor_from_ad, 2));
            builder->CreateStore(ad_total,
                builder->CreateStructGEP(tensor_type, tensor_from_ad, 3));
            builder->CreateStore(ConstantInt::get(int64_type, 0),
                builder->CreateStructGEP(tensor_type, tensor_from_ad, 4));
            BasicBlock* ad_exit = builder->GetInsertBlock();
            builder->CreateBr(merge_bb);

            // Not-AD callable path: treat raw pointer as tensor struct
            builder->SetInsertPoint(not_ad_bb);
            BasicBlock* not_ad_exit = builder->GetInsertBlock();
            builder->CreateBr(merge_bb);

            // Plain tensor path (not callable)
            // ESH-0069: route the plain (non-AD) operand through the centralized
            // type-checked unpack so a vector/int/string raises a catchable type
            // error (or a numeric vector is coerced) instead of segfaulting on a
            // misread struct. That one facility also decides whether a tensor of
            // forward-mode dual numbers may pass: matmul is listed as a dual
            // carrier there because the dispatch below gives it an exact dual
            // rule (dualTensorMatmul).
            builder->SetInsertPoint(plain_bb);
            Value* plain_ptr = tensor_->unpackTensorOperandChecked(input, "matmul");
            BasicBlock* plain_exit = builder->GetInsertBlock();
            builder->CreateBr(merge_bb);

            // Merge: tensor_struct_ptr and ad_node_ptr
            builder->SetInsertPoint(merge_bb);

            PHINode* tensor_phi = builder->CreatePHI(builder->getPtrTy(), 3, "tensor_ptr");
            tensor_phi->addIncoming(tensor_from_ad, ad_exit);  // AD: tensor from field 6
            tensor_phi->addIncoming(raw_ptr, not_ad_exit);     // Non-AD callable: raw ptr
            tensor_phi->addIncoming(plain_ptr, plain_exit);    // Plain tensor

            PHINode* ad_phi = builder->CreatePHI(builder->getPtrTy(), 3, "ad_node_ptr");
            ad_phi->addIncoming(raw_ptr, ad_exit);             // AD: the AD node itself
            ad_phi->addIncoming(null_ptr, not_ad_exit);        // Not AD: nullptr
            ad_phi->addIncoming(null_ptr, plain_exit);         // Plain: nullptr

            out_tensor_ptr = tensor_phi;
            out_ad_node = ad_phi;
        };

        Value* ptr_a = nullptr;
        Value* ptr_b = nullptr;
        Value* ad_node_a = nullptr;
        Value* ad_node_b = nullptr;
        extractTensorAndADNode(tensor_a, ptr_a, ad_node_a);
        extractTensorAndADNode(tensor_b, ptr_b, ad_node_b);

        // === ESH-0121: DUAL-TENSOR MATMUL DISPATCH ===
        // If either operand is a dual tensor (dtype == DUAL; produced by reshape
        // of a Scheme vector of forward-mode DUAL_NUMBER jets during the Hessian's
        // forward-over-forward sweep), the standard reverse-mode-only matmul path
        // would flatten the jets to plain doubles and silently zero every second
        // derivative. Route it to the exact forward-mode dual matmul instead, which
        // carries the mixed e1e2 term through via the dual product rule.
        BasicBlock* mm_dual_bb = nullptr;
        BasicBlock* mm_dual_exit = nullptr;
        BasicBlock* mm_done_bb = nullptr;
        Value* mm_dual_result = nullptr;
        {
            Value* a_dtype = builder->CreateLoad(int64_type,
                builder->CreateStructGEP(tensor_type, ptr_a, 4));
            Value* b_dtype = builder->CreateLoad(int64_type,
                builder->CreateStructGEP(tensor_type, ptr_b, 4));
            // ADR-0058: an exact tensor takes the same tagged kernel, which
            // multiplies and sums through the generic exact ring.
            Value* a_is_dual = ctx_->emitDtypeIsTaggedNumeric(a_dtype);
            Value* b_is_dual = ctx_->emitDtypeIsTaggedNumeric(b_dtype);
            Value* any_dual = builder->CreateOr(a_is_dual, b_is_dual);

            Function* mm_fn = builder->GetInsertBlock()->getParent();
            mm_dual_bb = BasicBlock::Create(*context, "matmul_dual", mm_fn);
            BasicBlock* mm_normal_bb = BasicBlock::Create(*context, "matmul_normal", mm_fn);
            mm_done_bb = BasicBlock::Create(*context, "matmul_dual_done", mm_fn);
            builder->CreateCondBr(any_dual, mm_dual_bb, mm_normal_bb);

            builder->SetInsertPoint(mm_dual_bb);
            Value* dual_ptr = tensor_->dualTensorMatmul(ptr_a, ptr_b,
                builder->CreateOr(builder->CreateIsNotNull(ad_node_a),
                                  builder->CreateIsNotNull(ad_node_b)));
            mm_dual_result = packPtrToTaggedValue(dual_ptr, ESHKOL_VALUE_HEAP_PTR);
            mm_dual_exit = builder->GetInsertBlock();
            builder->CreateBr(mm_done_bb);

            // Fall through: the entire standard matmul below emits into mm_normal_bb.
            builder->SetInsertPoint(mm_normal_bb);
        }

        // === SAFE DIMENSION EXTRACTION (PEP 465 semantics) ===
        // 1D vectors are promoted for matmul, then contracted from result:
        //   1D×1D → dot product (scalar) — handled by tensor-dot, but guard here too
        //   2D×1D → [M] (promoted to [K,1], result [M,1] contracted to [M])
        //   1D×2D → [N] (promoted to [1,K], result [1,N] contracted to [N])
        //   2D×2D → [M,N] (standard)
        Function* current_func = builder->GetInsertBlock()->getParent();

        // Get A properties
        Value* a_dims_field_ptr = builder->CreateStructGEP(tensor_type, ptr_a, 0);
        Value* a_dims_ptr = builder->CreateLoad(builder->getPtrTy(), a_dims_field_ptr);
        Value* a_ndim_field = builder->CreateStructGEP(tensor_type, ptr_a, 1);
        Value* a_ndim = builder->CreateLoad(int64_type, a_ndim_field);
        Value* a_total_field = builder->CreateStructGEP(tensor_type, ptr_a, 3);
        Value* a_total = builder->CreateLoad(int64_type, a_total_field);

        // Get B properties
        Value* b_dims_field_ptr = builder->CreateStructGEP(tensor_type, ptr_b, 0);
        Value* b_dims_ptr = builder->CreateLoad(builder->getPtrTy(), b_dims_field_ptr);
        Value* b_ndim_field = builder->CreateStructGEP(tensor_type, ptr_b, 1);
        Value* b_ndim = builder->CreateLoad(int64_type, b_ndim_field);

        // Matmul's backward is defined only for 1-D/2-D operands. Reject
        // higher-rank tensors before reading rank-dependent dimensions or
        // recording an AD_NODE_MATMUL with a false 2-D interpretation.
        Value* a_rank_ok = builder->CreateOr(
            builder->CreateICmpEQ(a_ndim, ConstantInt::get(int64_type, 1)),
            builder->CreateICmpEQ(a_ndim, ConstantInt::get(int64_type, 2)));
        Value* b_rank_ok = builder->CreateOr(
            builder->CreateICmpEQ(b_ndim, ConstantInt::get(int64_type, 1)),
            builder->CreateICmpEQ(b_ndim, ConstantInt::get(int64_type, 2)));
        BasicBlock* rank_ok = BasicBlock::Create(*context, "mm_rank_ok", current_func);
        BasicBlock* rank_err = BasicBlock::Create(*context, "mm_rank_err", current_func);
        builder->CreateCondBr(builder->CreateAnd(a_rank_ok, b_rank_ok), rank_ok, rank_err);
        builder->SetInsertPoint(rank_err);
        ctx_->emitRaiseFmt("matmul: operands must have rank 1 or 2", {});
        builder->SetInsertPoint(rank_ok);

        // --- Extract A dimensions (safe: only read dims[1] inside 2D branch) ---
        Value* a_is_1d = builder->CreateICmpEQ(a_ndim, ConstantInt::get(int64_type, 1));
        BasicBlock* a_1d_bb = BasicBlock::Create(*context, "mm_a_1d", current_func);
        BasicBlock* a_2d_bb = BasicBlock::Create(*context, "mm_a_2d", current_func);
        BasicBlock* a_merge_bb = BasicBlock::Create(*context, "mm_a_merge", current_func);
        builder->CreateCondBr(a_is_1d, a_1d_bb, a_2d_bb);

        builder->SetInsertPoint(a_1d_bb);
        Value* a_M_1d = ConstantInt::get(int64_type, 1);
        Value* a_K_1d = a_total;
        builder->CreateBr(a_merge_bb);

        builder->SetInsertPoint(a_2d_bb);
        Value* a_M_2d = builder->CreateLoad(int64_type, a_dims_ptr);
        Value* a_K_ptr = builder->CreateGEP(int64_type, a_dims_ptr, ConstantInt::get(int64_type, 1));
        Value* a_K_2d = builder->CreateLoad(int64_type, a_K_ptr);
        builder->CreateBr(a_merge_bb);

        builder->SetInsertPoint(a_merge_bb);
        PHINode* M = builder->CreatePHI(int64_type, 2, "M");
        M->addIncoming(a_M_1d, a_1d_bb);
        M->addIncoming(a_M_2d, a_2d_bb);
        PHINode* K = builder->CreatePHI(int64_type, 2, "K");
        K->addIncoming(a_K_1d, a_1d_bb);
        K->addIncoming(a_K_2d, a_2d_bb);

        // --- Extract B dimensions (safe: only read dims[1] inside 2D branch) ---
        Value* b_dim0 = builder->CreateLoad(int64_type, b_dims_ptr);
        Value* b_is_1d = builder->CreateICmpEQ(b_ndim, ConstantInt::get(int64_type, 1));
        BasicBlock* b_1d_bb = BasicBlock::Create(*context, "mm_b_1d", current_func);
        BasicBlock* b_2d_bb = BasicBlock::Create(*context, "mm_b_2d", current_func);
        BasicBlock* b_merge_bb = BasicBlock::Create(*context, "mm_b_merge", current_func);
        builder->CreateCondBr(b_is_1d, b_1d_bb, b_2d_bb);

        builder->SetInsertPoint(b_1d_bb);
        Value* b_N_1d = ConstantInt::get(int64_type, 1);
        builder->CreateBr(b_merge_bb);

        builder->SetInsertPoint(b_2d_bb);
        Value* b_N_ptr = builder->CreateGEP(int64_type, b_dims_ptr, ConstantInt::get(int64_type, 1));
        Value* b_N_2d = builder->CreateLoad(int64_type, b_N_ptr);
        builder->CreateBr(b_merge_bb);

        builder->SetInsertPoint(b_merge_bb);
        PHINode* N = builder->CreatePHI(int64_type, 2, "N");
        N->addIncoming(b_N_1d, b_1d_bb);
        N->addIncoming(b_N_2d, b_2d_bb);

        // --- K-dimension compatibility validation ---
        Value* k_match = builder->CreateICmpEQ(K, b_dim0);
        FunctionCallee valid_shape_fn = module->getOrInsertFunction(
            "eshkol_matmul_shape_valid",
            FunctionType::get(int64_type, {int64_type, int64_type, int64_type}, false));
        Value* shape_valid = builder->CreateICmpNE(
            builder->CreateCall(valid_shape_fn, {M, K, N}),
            ConstantInt::get(int64_type, 0));
        BasicBlock* shape_ok_bb = BasicBlock::Create(*context, "mm_shape_ok", current_func);
        BasicBlock* shape_err_bb = BasicBlock::Create(*context, "mm_shape_err", current_func);
        builder->CreateCondBr(builder->CreateAnd(k_match, shape_valid), shape_ok_bb, shape_err_bb);

        builder->SetInsertPoint(shape_err_bb);
        {
            Function* printf_fn = module->getFunction("printf");
            Function* exit_fn = module->getFunction("exit");
            if (printf_fn && exit_fn) {
                Value* fmt = builder->CreateGlobalString(
                    "Error: matmul inner dimensions mismatch (%lld vs %lld)\n");
                builder->CreateCall(printf_fn, {fmt, K, b_dim0});
                builder->CreateCall(exit_fn, {ConstantInt::get(builder->getInt32Ty(), 1)});
            }
            builder->CreateUnreachable();
        }

        builder->SetInsertPoint(shape_ok_bb);

        // Get element pointers from tensors A and B
        Value* a_elems_field = builder->CreateStructGEP(tensor_type, ptr_a, 2);
        Value* a_elems = builder->CreateLoad(builder->getPtrTy(), a_elems_field);
        Value* b_elems_field = builder->CreateStructGEP(tensor_type, ptr_b, 2);
        Value* b_elems = builder->CreateLoad(builder->getPtrTy(), b_elems_field);

        // === PEP 465 RESULT SHAPE CONTRACTION ===
        Value* both_2d = builder->CreateAnd(
            builder->CreateICmpEQ(a_ndim, ConstantInt::get(int64_type, 2)),
            builder->CreateICmpEQ(b_ndim, ConstantInt::get(int64_type, 2)));

        BasicBlock* res_2d_bb = BasicBlock::Create(*context, "mm_res_2d", current_func);
        BasicBlock* res_1d_bb = BasicBlock::Create(*context, "mm_res_1d", current_func);
        BasicBlock* res_merge_bb = BasicBlock::Create(*context, "mm_res_merge", current_func);
        builder->CreateCondBr(both_2d, res_2d_bb, res_1d_bb);

        // 2D result: [M, N]
        builder->SetInsertPoint(res_2d_bb);
        std::vector<Value*> result_dims_2d = {M, N};
        Value* result_ptr_2d = tensor_->createTensorWithDims(result_dims_2d, nullptr, true);
        if (!result_ptr_2d) return packNullToTaggedValue();
        builder->CreateBr(res_merge_bb);
        BasicBlock* res_2d_exit = builder->GetInsertBlock();

        // 1D result: A was 1D → [N]; B was 1D → [M]
        builder->SetInsertPoint(res_1d_bb);
        Value* contracted_dim = builder->CreateSelect(a_is_1d, N, M);
        std::vector<Value*> result_dims_1d = {contracted_dim};
        Value* result_ptr_1d = tensor_->createTensorWithDims(result_dims_1d, nullptr, true);
        if (!result_ptr_1d) return packNullToTaggedValue();
        builder->CreateBr(res_merge_bb);
        BasicBlock* res_1d_exit = builder->GetInsertBlock();

        // Merge result tensor pointer
        builder->SetInsertPoint(res_merge_bb);
        PHINode* result_ptr = builder->CreatePHI(builder->getPtrTy(), 2, "result_ptr");
        result_ptr->addIncoming(result_ptr_2d, res_2d_exit);
        result_ptr->addIncoming(result_ptr_1d, res_1d_exit);

        // Propagate element dtype from the operands onto the result tensor so
        // matmul on f16/bf16 inputs keeps its logical precision (the signal a
        // future GPU GEMM path dispatches on). f64 stays the default.
        tensor_->emitDtypePropagateBinary(result_ptr, ptr_a, ptr_b);

        // Get result element pointer
        Value* c_elems_field = builder->CreateStructGEP(tensor_type, result_ptr, 2);
        Value* c_elems = builder->CreateLoad(builder->getPtrTy(), c_elems_field);

        // ── ADR-0002 Position A: DENSE TENSOR AD NODE ───────────────────────
        //
        // Two exact reverse-mode lowerings of the same matmul:
        //
        //   dense (shipped)   ONE AD_NODE_MATMUL node carrying A, B, the
        //                     result and {M,K,N}; the result tensor's elements
        //                     hold plain doubles and the chain rule travels
        //                     through the node.  Tape size scales with the
        //                     number of TENSOR ops.
        //   scalarizing       2*M*N*K scalar tape nodes; the result tensor's
        //                     element slots hold AD-node POINTERS.  Selected by
        //                     ESHKOL_DENSE_TENSOR_AD_NODES=0, and kept because
        //                     it is the verified oracle the dense path is
        //                     differentially tested against.
        //
        // The choice is made HERE, at codegen time, so the emitted IR contains
        // one lowering or the other -- never a runtime switch between them.
        // See docs/design/adr/0002-ad-staged-dense-kernels.md and
        // .icc/silent-wrong-ledger.yaml SW-48.
        const bool mm_dense_ad = autodiff_ && eshkol::denseTensorADNodesEnabled()
                                 && ctx_->adModeActive() != nullptr;
        Value* mm_a_use = a_elems;
        Value* mm_b_use = b_elems;
        Value* mm_parent_a = nullptr;
        Value* mm_parent_b = nullptr;
        Value* mm_ad_enabled = nullptr;
        Value* mm_dense_result = nullptr;

        BasicBlock* after_matmul_compute = nullptr;
        if (mm_dense_ad) {
            // Under AD the operands' element slots may hold scalar AD-node
            // pointers (that is how `gradient` seeds a tensor differentiation
            // point).  The numeric kernel needs doubles, so densify first and
            // record one parent node per operand -- a pack node for a
            // scalarized operand, or the operand's own dense node when it came
            // from another dense tensor op.  Outside AD mode nothing is packed
            // and the operands are used exactly as they are.
            Value* ad_enabled = builder->CreateLoad(builder->getInt1Ty(), ctx_->adModeActive());
            BasicBlock* mm_pack_bb  = BasicBlock::Create(*context, "matmul_dense_pack", current_func);
            BasicBlock* mm_plain_bb = BasicBlock::Create(*context, "matmul_dense_plain", current_func);
            BasicBlock* mm_join_bb  = BasicBlock::Create(*context, "matmul_dense_join", current_func);
            builder->CreateCondBr(ad_enabled, mm_pack_bb, mm_plain_bb);

            builder->SetInsertPoint(mm_pack_bb);
            Value* a_dims_for_pack = builder->CreateLoad(builder->getPtrTy(),
                builder->CreateStructGEP(tensor_type, ptr_a, 0));
            Value* a_nd_for_pack = builder->CreateLoad(int64_type,
                builder->CreateStructGEP(tensor_type, ptr_a, 1));
            Value* b_dims_for_pack = builder->CreateLoad(builder->getPtrTy(),
                builder->CreateStructGEP(tensor_type, ptr_b, 0));
            Value* b_nd_for_pack = builder->CreateLoad(int64_type,
                builder->CreateStructGEP(tensor_type, ptr_b, 1));
            // M*K and K*N are the PEP-465 PROMOTED element counts, which is
            // exactly what eshkol_backward_matmul reads and writes.
            Value* a_total_dense = builder->CreateMul(M, K);
            Value* b_total_dense = builder->CreateMul(K, N);

            Value* a_dense = nullptr;
            Value* b_dense = nullptr;
            Value* parent_a = autodiff_->emitDenseTensorOperand(
                ad_node_a, a_elems, a_total_dense, a_dims_for_pack, a_nd_for_pack,
                &a_dense, "mm_a");
            Value* parent_b = autodiff_->emitDenseTensorOperand(
                ad_node_b, b_elems, b_total_dense, b_dims_for_pack, b_nd_for_pack,
                &b_dense, "mm_b");
            if (!parent_a || !parent_b || !a_dense || !b_dense) {
                eshkol_error("matmul: failed to record the dense tensor AD operand nodes");
                return packNullToTaggedValue();
            }
            BasicBlock* mm_pack_exit = builder->GetInsertBlock();
            builder->CreateBr(mm_join_bb);

            builder->SetInsertPoint(mm_plain_bb);
            builder->CreateBr(mm_join_bb);

            builder->SetInsertPoint(mm_join_bb);
            auto mm_null_ptr = ConstantPointerNull::get(PointerType::getUnqual(*context));
            PHINode* a_use_phi = builder->CreatePHI(builder->getPtrTy(), 2, "mm_a_use");
            a_use_phi->addIncoming(a_dense, mm_pack_exit);
            a_use_phi->addIncoming(a_elems, mm_plain_bb);
            PHINode* b_use_phi = builder->CreatePHI(builder->getPtrTy(), 2, "mm_b_use");
            b_use_phi->addIncoming(b_dense, mm_pack_exit);
            b_use_phi->addIncoming(b_elems, mm_plain_bb);
            PHINode* parent_a_phi = builder->CreatePHI(builder->getPtrTy(), 2, "mm_parent_a");
            parent_a_phi->addIncoming(parent_a, mm_pack_exit);
            parent_a_phi->addIncoming(mm_null_ptr, mm_plain_bb);
            PHINode* parent_b_phi = builder->CreatePHI(builder->getPtrTy(), 2, "mm_parent_b");
            parent_b_phi->addIncoming(parent_b, mm_pack_exit);
            parent_b_phi->addIncoming(mm_null_ptr, mm_plain_bb);

            mm_a_use = a_use_phi;
            mm_b_use = b_use_phi;
            mm_parent_a = parent_a_phi;
            mm_parent_b = parent_b_phi;
            mm_ad_enabled = ad_enabled;
        } else if (autodiff_) {
            GlobalVariable* ad_mode = ctx_->adModeActive();
            if (ad_mode) {
                Value* ad_enabled = builder->CreateLoad(builder->getInt1Ty(), ad_mode);
                BasicBlock* ad_compute = BasicBlock::Create(*context, "matmul_ad_compute", current_func);
                BasicBlock* numeric_compute = BasicBlock::Create(*context, "matmul_numeric_compute", current_func);
                after_matmul_compute = BasicBlock::Create(*context, "matmul_after_compute", current_func);
                builder->CreateCondBr(ad_enabled, ad_compute, numeric_compute);

                auto adNodeFromBits = [&](Value* elem_bits, const std::string& name) -> Value* {
                    BasicBlock* check_large = BasicBlock::Create(*context, name + "_check_large", current_func);
                    BasicBlock* const_small = BasicBlock::Create(*context, name + "_const_small", current_func);
                    BasicBlock* const_double = BasicBlock::Create(*context, name + "_const_double", current_func);
                    BasicBlock* existing_node = BasicBlock::Create(*context, name + "_existing_node", current_func);
                    BasicBlock* merge = BasicBlock::Create(*context, name + "_merge", current_func);

                    Value* is_small = builder->CreateICmpULT(elem_bits,
                        ConstantInt::get(int64_type, 1000));
                    builder->CreateCondBr(is_small, const_small, check_large);

                    builder->SetInsertPoint(const_small);
                    Value* small_as_double = builder->CreateSIToFP(elem_bits, double_type);
                    Value* small_node = autodiff_->createADConstant(small_as_double);
                    builder->CreateBr(merge);
                    BasicBlock* const_small_exit = builder->GetInsertBlock();

                    builder->SetInsertPoint(check_large);
                    Value* exponent_mask = ConstantInt::get(int64_type, 0x7FF0000000000000ULL);
                    Value* exponent_bits = builder->CreateAnd(elem_bits, exponent_mask);
                    Value* has_exponent = builder->CreateICmpNE(exponent_bits,
                        ConstantInt::get(int64_type, 0));
                    Value* no_exponent = builder->CreateNot(has_exponent);
                    Value* non_zero = builder->CreateICmpNE(elem_bits,
                        ConstantInt::get(int64_type, 0));
                    Value* below_pointer_ceiling = builder->CreateICmpULT(elem_bits,
                        ConstantInt::get(int64_type, 0x0001000000000000ULL));
                    Value* pointer_like = builder->CreateAnd(no_exponent,
                        builder->CreateAnd(non_zero, below_pointer_ceiling));
                    builder->CreateCondBr(pointer_like, existing_node, const_double);

                    builder->SetInsertPoint(const_double);
                    Value* double_value = builder->CreateBitCast(elem_bits, double_type);
                    Value* double_node = autodiff_->createADConstant(double_value);
                    builder->CreateBr(merge);
                    BasicBlock* const_double_exit = builder->GetInsertBlock();

                    builder->SetInsertPoint(existing_node);
                    Value* ptr_node = builder->CreateIntToPtr(elem_bits, builder->getPtrTy());
                    builder->CreateBr(merge);
                    BasicBlock* existing_node_exit = builder->GetInsertBlock();

                    builder->SetInsertPoint(merge);
                    PHINode* node_phi = builder->CreatePHI(builder->getPtrTy(), 3, name + "_node");
                    node_phi->addIncoming(small_node, const_small_exit);
                    node_phi->addIncoming(double_node, const_double_exit);
                    node_phi->addIncoming(ptr_node, existing_node_exit);
                    return node_phi;
                };

                builder->SetInsertPoint(ad_compute);
                Value* row_idx = builder->CreateAlloca(int64_type, nullptr, "matmul_ad_i");
                builder->CreateStore(ConstantInt::get(int64_type, 0), row_idx);
                BasicBlock* row_cond = BasicBlock::Create(*context, "matmul_ad_i_cond", current_func);
                BasicBlock* row_body = BasicBlock::Create(*context, "matmul_ad_i_body", current_func);
                BasicBlock* row_exit = BasicBlock::Create(*context, "matmul_ad_i_exit", current_func);
                builder->CreateBr(row_cond);

                builder->SetInsertPoint(row_cond);
                Value* row = builder->CreateLoad(int64_type, row_idx);
                builder->CreateCondBr(builder->CreateICmpULT(row, M), row_body, row_exit);

                builder->SetInsertPoint(row_body);
                Value* col_idx = builder->CreateAlloca(int64_type, nullptr, "matmul_ad_j");
                builder->CreateStore(ConstantInt::get(int64_type, 0), col_idx);
                BasicBlock* col_cond = BasicBlock::Create(*context, "matmul_ad_j_cond", current_func);
                BasicBlock* col_body = BasicBlock::Create(*context, "matmul_ad_j_body", current_func);
                BasicBlock* col_exit = BasicBlock::Create(*context, "matmul_ad_j_exit", current_func);
                builder->CreateBr(col_cond);

                builder->SetInsertPoint(col_cond);
                Value* col = builder->CreateLoad(int64_type, col_idx);
                builder->CreateCondBr(builder->CreateICmpULT(col, N), col_body, col_exit);

                builder->SetInsertPoint(col_body);
                Value* acc = builder->CreateAlloca(builder->getPtrTy(), nullptr, "matmul_ad_acc");
                Value* zero_node = autodiff_->createADConstant(ConstantFP::get(double_type, 0.0));
                builder->CreateStore(zero_node, acc);
                Value* k_idx = builder->CreateAlloca(int64_type, nullptr, "matmul_ad_k");
                builder->CreateStore(ConstantInt::get(int64_type, 0), k_idx);
                BasicBlock* k_cond = BasicBlock::Create(*context, "matmul_ad_k_cond", current_func);
                BasicBlock* k_body = BasicBlock::Create(*context, "matmul_ad_k_body", current_func);
                BasicBlock* k_exit = BasicBlock::Create(*context, "matmul_ad_k_exit", current_func);
                builder->CreateBr(k_cond);

                builder->SetInsertPoint(k_cond);
                Value* kk = builder->CreateLoad(int64_type, k_idx);
                builder->CreateCondBr(builder->CreateICmpULT(kk, K), k_body, k_exit);

                builder->SetInsertPoint(k_body);
                Value* a_index = builder->CreateAdd(builder->CreateMul(row, K), kk);
                Value* b_index = builder->CreateAdd(builder->CreateMul(kk, N), col);
                Value* a_elem_ptr = builder->CreateGEP(int64_type, a_elems, a_index);
                Value* b_elem_ptr = builder->CreateGEP(int64_type, b_elems, b_index);
                Value* a_bits = builder->CreateLoad(int64_type, a_elem_ptr);
                Value* b_bits = builder->CreateLoad(int64_type, b_elem_ptr);
                Value* a_node = adNodeFromBits(a_bits, "matmul_ad_a");
                Value* b_node = adNodeFromBits(b_bits, "matmul_ad_b");
                Value* product = autodiff_->recordADNodeBinary(4, a_node, b_node);
                Value* old_acc = builder->CreateLoad(builder->getPtrTy(), acc);
                Value* new_acc = autodiff_->recordADNodeBinary(2, old_acc, product);
                builder->CreateStore(new_acc, acc);
                builder->CreateStore(builder->CreateAdd(kk, ConstantInt::get(int64_type, 1)), k_idx);
                builder->CreateBr(k_cond);

                builder->SetInsertPoint(k_exit);
                Value* final_node = builder->CreateLoad(builder->getPtrTy(), acc);
                Value* final_node_bits = builder->CreatePtrToInt(final_node, int64_type);
                Value* c_index = builder->CreateAdd(builder->CreateMul(row, N), col);
                Value* c_elem_ptr = builder->CreateGEP(int64_type, c_elems, c_index);
                builder->CreateStore(final_node_bits, c_elem_ptr);
                builder->CreateStore(builder->CreateAdd(col, ConstantInt::get(int64_type, 1)), col_idx);
                builder->CreateBr(col_cond);

                builder->SetInsertPoint(col_exit);
                builder->CreateStore(builder->CreateAdd(row, ConstantInt::get(int64_type, 1)), row_idx);
                builder->CreateBr(row_cond);

                builder->SetInsertPoint(row_exit);
                builder->CreateBr(after_matmul_compute);

                builder->SetInsertPoint(numeric_compute);
            }
        }

        // Declare and call eshkol_matmul_dispatch runtime function (GPU-aware dispatch)
        Function* matmul_func = module->getFunction("eshkol_matmul_dispatch");
        if (!matmul_func) {
            std::vector<Type*> params = {
                builder->getPtrTy(),   // A
                builder->getPtrTy(),   // B
                builder->getPtrTy(),   // C
                int64_type,            // M
                int64_type,            // K
                int64_type,            // N
                builder->getInt32Ty()  // dtype (eshkol_tensor_dtype_t)
            };
            FunctionType* func_type = FunctionType::get(builder->getVoidTy(), params, false);
            matmul_func = Function::Create(func_type, Function::ExternalLinkage,
                                           "eshkol_matmul_dispatch", module.get());
        }

        // Result dtype (set by dtype propagation, ESH-0020) routes f16/bf16
        // operands to the cuBLAS GemmEx tensor-core path (ESH-0021).
        Value* mm_dtype_i64 = builder->CreateLoad(int64_type,
            builder->CreateStructGEP(tensor_type, result_ptr, 4));
        Value* mm_dtype = builder->CreateTrunc(mm_dtype_i64, builder->getInt32Ty());

        // Call the runtime matmul dispatch (routes to GPU GemmEx / GPU / CPU BLAS).
        // mm_a_use / mm_b_use are a_elems / b_elems unless the dense tensor AD
        // path densified the operands above.
        builder->CreateCall(matmul_func, {mm_a_use, mm_b_use, c_elems, M, K, N, mm_dtype});
        if (after_matmul_compute) {
            builder->CreateBr(after_matmul_compute);
            builder->SetInsertPoint(after_matmul_compute);
        }

        // ── ADR-0002 Position A: RECORD THE ONE DENSE NODE ──────────────────
        //
        // Three things were unfinished where this block used to sit dead behind
        // a named constant (.icc/silent-wrong-ledger.yaml SW-48), and only the
        // first of them was the crash:
        //
        //   1. the guard `autodiff_ && ad_mode && !after_matmul_compute` was
        //      UNSATISFIABLE -- `after_matmul_compute` is assigned non-null
        //      under exactly `autodiff_ && ad_mode` a few lines above -- so
        //      recordADNodeTensor had zero live callers while reading like a
        //      switch awaiting a flip.  Flipping it SIGSEGV'd, because a tensor
        //      node was recognised by a non-null `tensor_gradient`, which
        //      recordADNodeTensor leaves null: the node fell into the SCALAR
        //      reverse dispatch and dereferenced the input1/input2 a tensor
        //      node legitimately leaves null.  The reverse sweep now recognises
        //      a tensor node by its `tensor_value` (autodiff_codegen.cpp,
        //      "TENSOR NODE FAST PATH"), which it carries from the moment it is
        //      recorded, and the C dispatcher bridges a scalar-seeded
        //      one-element node into its tensor gradient.
        //   2. the node was DROPPED: the block computed it, set its params, and
        //      the function then returned a plain HEAP_PTR tensor, so nothing
        //      downstream could find it.  It is now what matmul RETURNS under
        //      AD -- tagged CALLABLE with the AD-node subtype the allocator
        //      stamps, the same shape extractTensorAndADNode reads on the
        //      operand side.
        //   3. the result tensor's element slots held scalarized AD-node
        //      pointers, because the scalarizing loop is what ran.  On this
        //      path that loop is not emitted at all: the numeric kernel wrote
        //      plain doubles into c_elems and the chain rule lives in the node,
        //      which is where tensor-sum and tensor-mean now read it.
        if (mm_dense_ad && mm_ad_enabled) {
            BasicBlock* dense_rec_bb  = BasicBlock::Create(*context, "matmul_dense_record", current_func);
            BasicBlock* dense_skip_bb = BasicBlock::Create(*context, "matmul_dense_skip", current_func);
            BasicBlock* dense_done_bb = BasicBlock::Create(*context, "matmul_dense_done", current_func);
            builder->CreateCondBr(mm_ad_enabled, dense_rec_bb, dense_skip_bb);

            builder->SetInsertPoint(dense_rec_bb);
            Value* dense_arena = getArenaPtr();
            Function* dense_alloc = mem->getArenaAllocate();
            if (!dense_arena || !dense_alloc) {
                eshkol_error("matmul: no arena for the dense tensor AD node");
                return packNullToTaggedValue();
            }

            // saved_tensors = {A, B}: the DENSE operand buffers the kernel just
            // consumed, so the backward differentiates the arithmetic that ran
            // rather than a re-read of slots that may hold node pointers.
            Value* dense_saved = builder->CreateCall(dense_alloc,
                {dense_arena, ConstantInt::get(int64_type, 2 * 8)});
            builder->CreateStore(mm_a_use,
                builder->CreateGEP(builder->getPtrTy(), dense_saved,
                    ConstantInt::get(int64_type, 0)));
            builder->CreateStore(mm_b_use,
                builder->CreateGEP(builder->getPtrTy(), dense_saved,
                    ConstantInt::get(int64_type, 1)));

            // shape/ndim are the RESULT tensor's own, so a PEP-465 contracted
            // 1-D result is described honestly instead of as a padded [M,N].
            Value* dense_res_dims = builder->CreateLoad(builder->getPtrTy(),
                builder->CreateStructGEP(tensor_type, result_ptr, 0));
            Value* dense_res_nd = builder->CreateLoad(int64_type,
                builder->CreateStructGEP(tensor_type, result_ptr, 1));

            Value* ad_node = autodiff_->recordADNodeTensor(
                static_cast<uint32_t>(AD_NODE_MATMUL),
                mm_parent_a, mm_parent_b,   // dense operand nodes
                nullptr, nullptr,           // input3/4 unused
                c_elems,                    // tensor_value: the dense result
                dense_saved, ConstantInt::get(int64_type, 2),
                dense_res_dims, dense_res_nd);
            if (!ad_node) {
                eshkol_error("matmul: failed to record the dense tensor AD node");
                return packNullToTaggedValue();
            }

            // params: M, K, N -- what eshkol_backward_matmul contracts over.
            StructType* dense_ad_type = ctx_->adNodeType();
            ArrayType* dense_params_ty = ArrayType::get(int64_type, 6);
            Value* dense_params = builder->CreateStructGEP(dense_ad_type, ad_node, 12);
            builder->CreateStore(M,
                builder->CreateConstGEP2_32(dense_params_ty, dense_params, 0, 0));
            builder->CreateStore(K,
                builder->CreateConstGEP2_32(dense_params_ty, dense_params, 0, 1));
            builder->CreateStore(N,
                builder->CreateConstGEP2_32(dense_params_ty, dense_params, 0, 2));

            Value* dense_node_tagged = packPtrToTaggedValue(ad_node, ESHKOL_VALUE_CALLABLE);
            BasicBlock* dense_rec_exit = builder->GetInsertBlock();
            builder->CreateBr(dense_done_bb);

            // Outside AD mode the dense path records nothing and matmul returns
            // the tensor it always returned.
            builder->SetInsertPoint(dense_skip_bb);
            Value* dense_plain_tagged = packPtrToTaggedValue(result_ptr, ESHKOL_VALUE_HEAP_PTR);
            BasicBlock* dense_skip_exit = builder->GetInsertBlock();
            builder->CreateBr(dense_done_bb);

            builder->SetInsertPoint(dense_done_bb);
            PHINode* dense_res_phi = builder->CreatePHI(tagged_value_type, 2, "matmul_dense_result");
            dense_res_phi->addIncoming(dense_node_tagged, dense_rec_exit);
            dense_res_phi->addIncoming(dense_plain_tagged, dense_skip_exit);
            mm_dense_result = dense_res_phi;
        }

        // Return tagged result tensor. ESH-0121: merge with the dual-matmul path.
        // On the dense tensor AD path the result is already chosen: an AD-node
        // handle under AD, the plain tensor outside it.
        Value* mm_normal_result = mm_dense_result
            ? mm_dense_result
            : packPtrToTaggedValue(result_ptr, ESHKOL_VALUE_HEAP_PTR);
        BasicBlock* mm_normal_exit = builder->GetInsertBlock();
        builder->CreateBr(mm_done_bb);

        builder->SetInsertPoint(mm_done_bb);
        PHINode* mm_result_phi = builder->CreatePHI(tagged_value_type, 2, "matmul_result");
        mm_result_phi->addIncoming(mm_dual_result, mm_dual_exit);
        mm_result_phi->addIncoming(mm_normal_result, mm_normal_exit);
        return mm_result_phi;
    }

Value* EshkolLLVMCodeGen::codegenTrace(const eshkol_operations_t* op) {
        if (op->call_op.num_vars != 1) {
            eshkol_arity_error_current("trace requires exactly 1 argument");
            return nullptr;
        }

        Value* src_val = codegenAST(&op->call_op.variables[0]);
        if (!src_val) return nullptr;

        // Get tensor pointer
        Value* tensor_ptr_int = unpackInt64FromTaggedValue(src_val);
        Value* tensor_ptr = builder->CreateIntToPtr(tensor_ptr_int, builder->getPtrTy());

        // Load tensor structure
        Value* dims_ptr_field = builder->CreateStructGEP(tensor_type, tensor_ptr, 0);
        Value* dims_ptr = builder->CreateLoad(PointerType::getUnqual(*context), dims_ptr_field);
        Value* ndim_field = builder->CreateStructGEP(tensor_type, tensor_ptr, 1);
        Value* ndim = builder->CreateLoad(int64_type, ndim_field);
        Value* elems_ptr_field = builder->CreateStructGEP(tensor_type, tensor_ptr, 2);
        Value* elems_ptr = builder->CreateLoad(PointerType::getUnqual(*context), elems_ptr_field);

        // Verify 2D matrix
        Value* is_2d = builder->CreateICmpEQ(ndim, ConstantInt::get(int64_type, 2));

        Function* current_func = builder->GetInsertBlock()->getParent();
        BasicBlock* valid_bb = BasicBlock::Create(*context, "trace_valid", current_func);
        BasicBlock* invalid_bb = BasicBlock::Create(*context, "trace_invalid", current_func);
        BasicBlock* merge_bb = BasicBlock::Create(*context, "trace_merge", current_func);

        builder->CreateCondBr(is_2d, valid_bb, invalid_bb);

        // Invalid case - return 0
        builder->SetInsertPoint(invalid_bb);
        Value* zero_result = ConstantFP::get(double_type, 0.0);
        builder->CreateBr(merge_bb);
        BasicBlock* invalid_exit = builder->GetInsertBlock();

        // Valid case - sum diagonal
        builder->SetInsertPoint(valid_bb);
        Value* rows = builder->CreateLoad(int64_type, dims_ptr);
        Value* cols_ptr = builder->CreateGEP(int64_type, dims_ptr,
            ConstantInt::get(int64_type, 1));
        Value* cols = builder->CreateLoad(int64_type, cols_ptr);

        // min(rows, cols) for diagonal length
        Value* rows_less = builder->CreateICmpULT(rows, cols);
        Value* diag_len = builder->CreateSelect(rows_less, rows, cols);

        // Sum loop
        BasicBlock* loop_cond = BasicBlock::Create(*context, "trace_cond", current_func);
        BasicBlock* loop_body = BasicBlock::Create(*context, "trace_body", current_func);
        BasicBlock* loop_exit = BasicBlock::Create(*context, "trace_exit", current_func);

        Value* sum_alloca = builder->CreateAlloca(double_type, nullptr, "trace_sum");
        Value* i_alloca = builder->CreateAlloca(int64_type, nullptr, "trace_i");
        builder->CreateStore(ConstantFP::get(double_type, 0.0), sum_alloca);
        builder->CreateStore(ConstantInt::get(int64_type, 0), i_alloca);
        builder->CreateBr(loop_cond);

        builder->SetInsertPoint(loop_cond);
        Value* i = builder->CreateLoad(int64_type, i_alloca);
        Value* cond = builder->CreateICmpULT(i, diag_len);
        builder->CreateCondBr(cond, loop_body, loop_exit);

        builder->SetInsertPoint(loop_body);
        // Linear index: i * cols + i = i * (cols + 1)
        Value* cols_plus_1 = builder->CreateAdd(cols, ConstantInt::get(int64_type, 1));
        Value* idx = builder->CreateMul(i, cols_plus_1);
        Value* elem_ptr = builder->CreateGEP(int64_type, elems_ptr, idx);
        Value* elem_bits = builder->CreateLoad(int64_type, elem_ptr);
        Value* elem_val = builder->CreateBitCast(elem_bits, double_type);

        Value* cur_sum = builder->CreateLoad(double_type, sum_alloca);
        Value* new_sum = builder->CreateFAdd(cur_sum, elem_val);
        builder->CreateStore(new_sum, sum_alloca);

        Value* next_i = builder->CreateAdd(i, ConstantInt::get(int64_type, 1));
        builder->CreateStore(next_i, i_alloca);
        builder->CreateBr(loop_cond);

        builder->SetInsertPoint(loop_exit);
        Value* trace_result = builder->CreateLoad(double_type, sum_alloca);
        builder->CreateBr(merge_bb);
        BasicBlock* valid_exit = builder->GetInsertBlock();

        // Merge
        builder->SetInsertPoint(merge_bb);
        PHINode* result_phi = builder->CreatePHI(double_type, 2, "trace_result");
        result_phi->addIncoming(zero_result, invalid_exit);
        result_phi->addIncoming(trace_result, valid_exit);

        return packDoubleToTaggedValue(result_phi);
    }

Value* EshkolLLVMCodeGen::codegenNorm(const eshkol_operations_t* op) {
        if (op->call_op.num_vars != 1) {
            eshkol_arity_error_current("norm requires exactly 1 argument");
            return nullptr;
        }

        Value* src_val = codegenAST(&op->call_op.variables[0]);
        if (!src_val) return nullptr;

        // Check type. NB: a tensor #(...) is ALSO an ESHKOL_VALUE_HEAP_PTR
        // (with HEAP_SUBTYPE_TENSOR), so dispatching on HEAP_PTR alone would
        // mis-route a tensor down the scheme-vector path and read its 8-byte
        // double elements as 16-byte tagged values → out-of-bounds → SIGSEGV
        // (the norm(tensor) crash from the GPU-LLM brief §5). Only a true
        // heterogeneous vector (HEAP_SUBTYPE_VECTOR) takes the scheme-vector
        // path; tensors and everything else take the tensor path. getObjectSubtype
        // is a pure GEP+load (no basic blocks), so it is safe to compute here
        // before the conditional branch.
        Value* val_type = getTaggedValueType(src_val);
        Value* norm_is_heap = builder->CreateICmpEQ(val_type,
            ConstantInt::get(int8_type, ESHKOL_VALUE_HEAP_PTR));
        Value* norm_ptr_int = unpackInt64FromTaggedValue(src_val);
        Value* norm_subtype = getObjectSubtype(norm_ptr_int);
        Value* norm_is_vec_subtype = builder->CreateICmpEQ(norm_subtype,
            ConstantInt::get(int8_type, HEAP_SUBTYPE_VECTOR));
        Value* is_scheme_vector = builder->CreateAnd(norm_is_heap, norm_is_vec_subtype);

        Function* current_func = builder->GetInsertBlock()->getParent();
        BasicBlock* scheme_vec_bb = BasicBlock::Create(*context, "norm_svec", current_func);
        BasicBlock* tensor_bb = BasicBlock::Create(*context, "norm_tensor", current_func);
        BasicBlock* merge_bb = BasicBlock::Create(*context, "norm_merge", current_func);

        builder->CreateCondBr(is_scheme_vector, scheme_vec_bb, tensor_bb);

        // Scheme vector path
        builder->SetInsertPoint(scheme_vec_bb);
        Value* svec_ptr_int = unpackInt64FromTaggedValue(src_val);
        Value* svec_ptr = builder->CreateIntToPtr(svec_ptr_int, builder->getPtrTy());
        Value* svec_len = builder->CreateLoad(int64_type, svec_ptr);

        BasicBlock* svec_loop_cond = BasicBlock::Create(*context, "norm_svec_cond", current_func);
        BasicBlock* svec_loop_body = BasicBlock::Create(*context, "norm_svec_body", current_func);
        BasicBlock* svec_loop_exit = BasicBlock::Create(*context, "norm_svec_exit", current_func);

        Value* svec_sum = builder->CreateAlloca(double_type, nullptr, "norm_svec_sum");
        Value* svec_i = builder->CreateAlloca(int64_type, nullptr, "norm_svec_i");
        builder->CreateStore(ConstantFP::get(double_type, 0.0), svec_sum);
        builder->CreateStore(ConstantInt::get(int64_type, 0), svec_i);
        builder->CreateBr(svec_loop_cond);

        builder->SetInsertPoint(svec_loop_cond);
        Value* si = builder->CreateLoad(int64_type, svec_i);
        Value* scond = builder->CreateICmpULT(si, svec_len);
        builder->CreateCondBr(scond, svec_loop_body, svec_loop_exit);

        builder->SetInsertPoint(svec_loop_body);
        Value* svec_elems = builder->CreateGEP(int8_type, svec_ptr,
            ConstantInt::get(int64_type, 8));
        Value* svec_elems_typed = builder->CreatePointerCast(svec_elems, PointerType::getUnqual(*context));
        Value* svec_elem_ptr = builder->CreateGEP(tagged_value_type, svec_elems_typed, si);
        Value* svec_elem_tagged = builder->CreateLoad(tagged_value_type, svec_elem_ptr);
        Value* svec_elem_val = unpackDoubleFromTaggedValue(svec_elem_tagged);

        Value* squared = builder->CreateFMul(svec_elem_val, svec_elem_val);
        Value* cur_sum = builder->CreateLoad(double_type, svec_sum);
        Value* new_sum = builder->CreateFAdd(cur_sum, squared);
        builder->CreateStore(new_sum, svec_sum);

        Value* next_si = builder->CreateAdd(si, ConstantInt::get(int64_type, 1));
        builder->CreateStore(next_si, svec_i);
        builder->CreateBr(svec_loop_cond);

        builder->SetInsertPoint(svec_loop_exit);
        Value* svec_final_sum = builder->CreateLoad(double_type, svec_sum);
        Value* svec_norm = builder->CreateCall(mathFunc("sqrt"), {svec_final_sum});
        builder->CreateBr(merge_bb);
        BasicBlock* svec_exit = builder->GetInsertBlock();

        // Tensor path
        builder->SetInsertPoint(tensor_bb);
        Value* tensor_ptr_int = unpackInt64FromTaggedValue(src_val);
        Value* tensor_ptr = builder->CreateIntToPtr(tensor_ptr_int, builder->getPtrTy());
        Value* total_field = builder->CreateStructGEP(tensor_type, tensor_ptr, 3);
        Value* total = builder->CreateLoad(int64_type, total_field);
        Value* elems_field = builder->CreateStructGEP(tensor_type, tensor_ptr, 2);
        Value* elems_ptr = builder->CreateLoad(PointerType::getUnqual(*context), elems_field);

        BasicBlock* tensor_loop_cond = BasicBlock::Create(*context, "norm_tensor_cond", current_func);
        BasicBlock* tensor_loop_body = BasicBlock::Create(*context, "norm_tensor_body", current_func);
        BasicBlock* tensor_loop_exit = BasicBlock::Create(*context, "norm_tensor_exit", current_func);

        Value* tensor_sum = builder->CreateAlloca(double_type, nullptr, "norm_tensor_sum");
        Value* tensor_i = builder->CreateAlloca(int64_type, nullptr, "norm_tensor_i");
        builder->CreateStore(ConstantFP::get(double_type, 0.0), tensor_sum);
        builder->CreateStore(ConstantInt::get(int64_type, 0), tensor_i);
        builder->CreateBr(tensor_loop_cond);

        builder->SetInsertPoint(tensor_loop_cond);
        Value* ti = builder->CreateLoad(int64_type, tensor_i);
        Value* tcond = builder->CreateICmpULT(ti, total);
        builder->CreateCondBr(tcond, tensor_loop_body, tensor_loop_exit);

        builder->SetInsertPoint(tensor_loop_body);
        Value* tensor_elem_ptr = builder->CreateGEP(int64_type, elems_ptr, ti);
        Value* tensor_elem_bits = builder->CreateLoad(int64_type, tensor_elem_ptr);
        Value* tensor_elem_val = builder->CreateBitCast(tensor_elem_bits, double_type);

        Value* t_squared = builder->CreateFMul(tensor_elem_val, tensor_elem_val);
        Value* t_cur_sum = builder->CreateLoad(double_type, tensor_sum);
        Value* t_new_sum = builder->CreateFAdd(t_cur_sum, t_squared);
        builder->CreateStore(t_new_sum, tensor_sum);

        Value* next_ti = builder->CreateAdd(ti, ConstantInt::get(int64_type, 1));
        builder->CreateStore(next_ti, tensor_i);
        builder->CreateBr(tensor_loop_cond);

        builder->SetInsertPoint(tensor_loop_exit);
        Value* tensor_final_sum = builder->CreateLoad(double_type, tensor_sum);
        Value* tensor_norm = builder->CreateCall(mathFunc("sqrt"), {tensor_final_sum});
        builder->CreateBr(merge_bb);
        BasicBlock* tensor_exit = builder->GetInsertBlock();

        // Merge
        builder->SetInsertPoint(merge_bb);
        PHINode* norm_result = builder->CreatePHI(double_type, 2, "norm_result");
        norm_result->addIncoming(svec_norm, svec_exit);
        norm_result->addIncoming(tensor_norm, tensor_exit);

        return packDoubleToTaggedValue(norm_result);
    }

Value* EshkolLLVMCodeGen::codegenOuterProduct(const eshkol_operations_t* op) {
        if (op->call_op.num_vars != 2) {
            eshkol_arity_error_current("outer requires exactly 2 arguments");
            return nullptr;
        }

        Value* v1_val = codegenAST(&op->call_op.variables[0]);
        Value* v2_val = codegenAST(&op->call_op.variables[1]);
        if (!v1_val || !v2_val) return nullptr;

        // Get vectors (assuming tensors for simplicity)
        Value* v1_ptr_int = unpackInt64FromTaggedValue(v1_val);
        Value* v1_ptr = builder->CreateIntToPtr(v1_ptr_int, builder->getPtrTy());
        Value* v2_ptr_int = unpackInt64FromTaggedValue(v2_val);
        Value* v2_ptr = builder->CreateIntToPtr(v2_ptr_int, builder->getPtrTy());

        // Get lengths
        Value* v1_total_field = builder->CreateStructGEP(tensor_type, v1_ptr, 3);
        Value* m = builder->CreateLoad(int64_type, v1_total_field);
        Value* v2_total_field = builder->CreateStructGEP(tensor_type, v2_ptr, 3);
        Value* n = builder->CreateLoad(int64_type, v2_total_field);

        // Get element pointers
        Value* v1_elems_field = builder->CreateStructGEP(tensor_type, v1_ptr, 2);
        Value* v1_elems = builder->CreateLoad(PointerType::getUnqual(*context), v1_elems_field);
        Value* v2_elems_field = builder->CreateStructGEP(tensor_type, v2_ptr, 2);
        Value* v2_elems = builder->CreateLoad(PointerType::getUnqual(*context), v2_elems_field);

        // Get arena for OALR-compliant allocation
        Value* arena_ptr = getArenaPtr();

        // Allocate result tensor via arena (OALR compliant - no malloc)
        Value* result_ptr = builder->CreateCall(mem->getArenaAllocateTensorWithHeader(), {arena_ptr});

        // Allocate dims (2 elements) via arena
        Value* dims_size = ConstantInt::get(int64_type, 2 * sizeof(uint64_t));
        Value* dims_ptr = builder->CreateCall(mem->getArenaAllocate(), {arena_ptr, dims_size});
        builder->CreateStore(m, dims_ptr);
        Value* dims_1 = builder->CreateGEP(int64_type, dims_ptr,
            ConstantInt::get(int64_type, 1));
        builder->CreateStore(n, dims_1);

        // Allocate elements (m*n doubles) via arena
        Value* total = builder->CreateMul(m, n);
        Value* elems_size = builder->CreateMul(total, ConstantInt::get(int64_type, sizeof(double)));
        Value* elems_ptr = builder->CreateCall(mem->getArenaAllocate(), {arena_ptr, elems_size});

        // Set tensor structure
        builder->CreateStore(dims_ptr, builder->CreateStructGEP(tensor_type, result_ptr, 0));
        builder->CreateStore(ConstantInt::get(int64_type, 2),
            builder->CreateStructGEP(tensor_type, result_ptr, 1));
        builder->CreateStore(elems_ptr, builder->CreateStructGEP(tensor_type, result_ptr, 2));
        builder->CreateStore(total, builder->CreateStructGEP(tensor_type, result_ptr, 3));

        // Compute outer product: result[i,j] = v1[i] * v2[j]
        Function* current_func = builder->GetInsertBlock()->getParent();
        BasicBlock* outer_i_cond = BasicBlock::Create(*context, "outer_i_cond", current_func);
        BasicBlock* outer_i_body = BasicBlock::Create(*context, "outer_i_body", current_func);
        BasicBlock* outer_j_cond = BasicBlock::Create(*context, "outer_j_cond", current_func);
        BasicBlock* outer_j_body = BasicBlock::Create(*context, "outer_j_body", current_func);
        BasicBlock* outer_j_exit = BasicBlock::Create(*context, "outer_j_exit", current_func);
        BasicBlock* outer_i_exit = BasicBlock::Create(*context, "outer_i_exit", current_func);

        Value* i_alloca = builder->CreateAlloca(int64_type, nullptr, "outer_i");
        builder->CreateStore(ConstantInt::get(int64_type, 0), i_alloca);
        builder->CreateBr(outer_i_cond);

        builder->SetInsertPoint(outer_i_cond);
        Value* i = builder->CreateLoad(int64_type, i_alloca);
        Value* i_cond = builder->CreateICmpULT(i, m);
        builder->CreateCondBr(i_cond, outer_i_body, outer_i_exit);

        builder->SetInsertPoint(outer_i_body);
        // Load v1[i]
        Value* v1_i_ptr = builder->CreateGEP(int64_type, v1_elems, i);
        Value* v1_i_bits = builder->CreateLoad(int64_type, v1_i_ptr);
        Value* v1_i = builder->CreateBitCast(v1_i_bits, double_type);

        Value* j_alloca = builder->CreateAlloca(int64_type, nullptr, "outer_j");
        builder->CreateStore(ConstantInt::get(int64_type, 0), j_alloca);
        builder->CreateBr(outer_j_cond);

        builder->SetInsertPoint(outer_j_cond);
        Value* j = builder->CreateLoad(int64_type, j_alloca);
        Value* j_cond = builder->CreateICmpULT(j, n);
        builder->CreateCondBr(j_cond, outer_j_body, outer_j_exit);

        builder->SetInsertPoint(outer_j_body);
        // Load v2[j]
        Value* v2_j_ptr = builder->CreateGEP(int64_type, v2_elems, j);
        Value* v2_j_bits = builder->CreateLoad(int64_type, v2_j_ptr);
        Value* v2_j = builder->CreateBitCast(v2_j_bits, double_type);

        // result[i*n + j] = v1[i] * v2[j]
        Value* prod = builder->CreateFMul(v1_i, v2_j);
        Value* prod_bits = builder->CreateBitCast(prod, int64_type);
        Value* idx = builder->CreateAdd(builder->CreateMul(i, n), j);
        Value* res_elem_ptr = builder->CreateGEP(int64_type, elems_ptr, idx);
        builder->CreateStore(prod_bits, res_elem_ptr);

        Value* next_j = builder->CreateAdd(j, ConstantInt::get(int64_type, 1));
        builder->CreateStore(next_j, j_alloca);
        builder->CreateBr(outer_j_cond);

        builder->SetInsertPoint(outer_j_exit);
        Value* next_i = builder->CreateAdd(i, ConstantInt::get(int64_type, 1));
        builder->CreateStore(next_i, i_alloca);
        builder->CreateBr(outer_i_cond);

        builder->SetInsertPoint(outer_i_exit);
        Value* result_int = builder->CreatePtrToInt(result_ptr, int64_type);
        return packPtrToTaggedValue(result_int, ESHKOL_VALUE_HEAP_PTR);
    }

Value* EshkolLLVMCodeGen::codegenDiff(const eshkol_operations_t* op) {
        if (!op->diff_op.expression || !op->diff_op.variable) {
            eshkol_error("Invalid diff operation");
            return nullptr;
        }

        // SW-06 (skipped-flaws ledger, .icc/silent-wrong-ledger.yaml):
        // `(diff 'expr 'x)` — a QUOTED s-expression, e.g. `(diff '(* x x)
        // 'x)` — used to reach buildSymbolicDerivative() with a top-level
        // ESHKOL_QUOTE_OP node. differentiateOperationSymbolic() has no rule
        // for it, so it fell through `op->op != ESHKOL_CALL_OP` and returned
        // the AST for the constant 0 — indistinguishable from a correct "this
        // expression doesn't depend on x" answer. Symbolic differentiation of
        // already-quoted DATA is not implemented (unlike an unquoted
        // expression literal, e.g. `(diff (* x x) x)`, which the rules below
        // DO handle correctly — this check does not touch that path). Raise
        // a real, guard-catchable Scheme exception instead of fabricating a
        // derivative, mirroring the non-exhaustive `match` diagnostic below.
        if (op->diff_op.expression->type == ESHKOL_OP &&
            op->diff_op.expression->operation.op == ESHKOL_QUOTE_OP) {
            Function* raise_func = module->getFunction("eshkol_raise");
            if (!raise_func) {
                FunctionType* raise_type = FunctionType::get(builder->getVoidTy(),
                    {builder->getPtrTy()}, false);
                raise_func = Function::Create(raise_type, Function::ExternalLinkage,
                    "eshkol_raise", module.get());
                raise_func->setDoesNotReturn();
            }
            Function* make_exc_func = module->getFunction("eshkol_make_exception_with_header");
            if (!make_exc_func) {
                FunctionType* make_type = FunctionType::get(builder->getPtrTy(),
                    {builder->getInt32Ty(), builder->getPtrTy()}, false);
                make_exc_func = Function::Create(make_type, Function::ExternalLinkage,
                    "eshkol_make_exception_with_header", module.get());
            }
            Value* error_msg = codegenString(
                "diff: symbolic differentiation of a quoted expression is not yet "
                "implemented (pass an unquoted expression, e.g. (diff (* x x) x), "
                "not (diff '(* x x) 'x))");
            Value* exc_type = ConstantInt::get(builder->getInt32Ty(), ESHKOL_EXCEPTION_ERROR);
            Value* exception = builder->CreateCall(make_exc_func, {exc_type, error_msg});
            builder->CreateCall(raise_func, {exception});
            builder->CreateUnreachable();
            // codegenAST callers keep emitting into the block this function
            // leaves the builder on (e.g. `guard`'s try-block epilogue
            // branches to its merge block right after this call returns).
            eshkol::continueAfterNoReturn(*builder, "diff_quote_unreachable");
            return packNullToTaggedValue();
        }

        const char* var = op->diff_op.variable;
        eshkol_info("Building symbolic derivative S-expression for %s", var);
        
        // STEP 1: Build symbolic derivative as AST (compile-time)
        eshkol_ast_t* symbolic_deriv_raw = buildSymbolicDerivative(
            op->diff_op.expression,
            var
        );

        if (!symbolic_deriv_raw) {
            eshkol_error("Failed to build symbolic derivative");
            return packInt64ToTaggedValue(ConstantInt::get(int64_type, 0), true);
        }

        // STEP 1b: Simplify the derivative expression
        // Symbolic AST nodes are arena-allocated (eshkol_alloc_symbolic_ast uses
        // get_global_arena()), so we must NEVER free() them — the arena owns
        // the lifetime. Previously we called free() which produced "pointer
        // being freed was not allocated" aborts for any non-trivial expression.
        eshkol_ast_t* symbolic_deriv = simplifySymbolicAST(symbolic_deriv_raw);

        // STEP 2: Generate runtime code that constructs the S-expression
        // For simple constants, return them directly (not as lists)
        if (symbolic_deriv->type == ESHKOL_INT64 || symbolic_deriv->type == ESHKOL_DOUBLE) {
            Value* result = codegenQuotedAST(symbolic_deriv);
            eshkol_info("Generated constant symbolic derivative");
            return result;
        }

        // For complex expressions, convert to S-expression list
        Value* result = codegenQuotedAST(symbolic_deriv);
        eshkol_info("Generated symbolic derivative S-expression");

        return result;
    }

bool EshkolLLVMCodeGen::isDoubleExpression(const eshkol_ast_t* expr) {
        if (!expr) return false;
        
        switch (expr->type) {
            case ESHKOL_DOUBLE:
                return true;
                
            case ESHKOL_INT64:
            case ESHKOL_VAR:
                return false;
                
            case ESHKOL_OP:
                // Check operation type
                if (expr->operation.op == ESHKOL_CALL_OP &&
                    expr->operation.call_op.func &&
                    expr->operation.call_op.func->type == ESHKOL_VAR) {
                    std::string func_name = expr->operation.call_op.func->variable.id;
                    
                    // Division always returns double
                    if (func_name == "/") return true;
                    
                    // Trig functions return double
                    if (func_name == "sin" || func_name == "cos" ||
                        func_name == "exp" || func_name == "log" ||
                        func_name == "sqrt" || func_name == "pow") {
                        return true;
                    }
                    
                    // For arithmetic ops, check if any operand is double
                    if (func_name == "+" || func_name == "-" || func_name == "*") {
                        for (uint64_t i = 0; i < expr->operation.call_op.num_vars; i++) {
                            if (isDoubleExpression(&expr->operation.call_op.variables[i])) {
                                return true;
                            }
                        }
                    }
                }
                return false;
                
            default:
                return false;
        }
    }

Value* EshkolLLVMCodeGen::createTypedMul(Value* a, Value* b, const eshkol_ast_t* reference_expr) {
        if (isDoubleExpression(reference_expr)) {
            // Convert both to double if needed
            if (a->getType()->isIntegerTy()) {
                a = builder->CreateSIToFP(a, double_type);
            }
            if (b->getType()->isIntegerTy()) {
                b = builder->CreateSIToFP(b, double_type);
            }
            return builder->CreateFMul(a, b);
        } else {
            // Integer multiplication
            if (a->getType()->isFloatingPointTy()) {
                a = builder->CreateFPToSI(a, int64_type);
            }
            if (b->getType()->isFloatingPointTy()) {
                b = builder->CreateFPToSI(b, int64_type);
            }
            return builder->CreateMul(a, b);
        }
    }

Value* EshkolLLVMCodeGen::createTypedAdd(Value* a, Value* b, const eshkol_ast_t* reference_expr) {
        if (isDoubleExpression(reference_expr)) {
            // Convert both to double if needed
            if (a->getType()->isIntegerTy()) {
                a = builder->CreateSIToFP(a, double_type);
            }
            if (b->getType()->isIntegerTy()) {
                b = builder->CreateSIToFP(b, double_type);
            }
            return builder->CreateFAdd(a, b);
        } else {
            // Integer addition
            if (a->getType()->isFloatingPointTy()) {
                a = builder->CreateFPToSI(a, int64_type);
            }
            if (b->getType()->isFloatingPointTy()) {
                b = builder->CreateFPToSI(b, int64_type);
            }
            return builder->CreateAdd(a, b);
        }
    }

Value* EshkolLLVMCodeGen::createTypedSub(Value* a, Value* b, const eshkol_ast_t* reference_expr) {
        if (isDoubleExpression(reference_expr)) {
            // Convert both to double if needed
            if (a->getType()->isIntegerTy()) {
                a = builder->CreateSIToFP(a, double_type);
            }
            if (b->getType()->isIntegerTy()) {
                b = builder->CreateSIToFP(b, double_type);
            }
            return builder->CreateFSub(a, b);
        } else {
            // Integer subtraction
            if (a->getType()->isFloatingPointTy()) {
                a = builder->CreateFPToSI(a, int64_type);
            }
            if (b->getType()->isFloatingPointTy()) {
                b = builder->CreateFPToSI(b, int64_type);
            }
            return builder->CreateSub(a, b);
        }
    }

Value* EshkolLLVMCodeGen::createTypedDiv(Value* a, Value* b, const eshkol_ast_t* reference_expr) {
        // Division always returns double
        if (a->getType()->isIntegerTy()) {
            a = builder->CreateSIToFP(a, double_type);
        }
        if (b->getType()->isIntegerTy()) {
            b = builder->CreateSIToFP(b, double_type);
        }
        return builder->CreateFDiv(a, b);
    }

bool EshkolLLVMCodeGen::isConstant(const eshkol_ast_t* ast) {
        return ast && (ast->type == ESHKOL_INT64 || ast->type == ESHKOL_DOUBLE);
    }

bool EshkolLLVMCodeGen::isVariable(const eshkol_ast_t* ast, const char* var_name) {
        return ast && ast->type == ESHKOL_VAR &&
               ast->variable.id && strcmp(ast->variable.id, var_name) == 0;
    }

bool EshkolLLVMCodeGen::isConstantValue(const eshkol_ast_t* ast, double value) {
        if (ast->type == ESHKOL_INT64) return (double)ast->int64_val == value;
        if (ast->type == ESHKOL_DOUBLE) return ast->double_val == value;
        return false;
    }

bool EshkolLLVMCodeGen::isConstantZero(const eshkol_ast_t* ast) {
        return isConstantValue(ast, 0.0);
    }

bool EshkolLLVMCodeGen::isConstantOne(const eshkol_ast_t* ast) {
        return isConstantValue(ast, 1.0);
    }

double EshkolLLVMCodeGen::getConstantValue(const eshkol_ast_t* ast) {
        if (ast->type == ESHKOL_INT64) return (double)ast->int64_val;
        if (ast->type == ESHKOL_DOUBLE) return ast->double_val;
        return 0.0;
    }

bool EshkolLLVMCodeGen::astEqual(const eshkol_ast_t* a, const eshkol_ast_t* b) {
        if (!a || !b) return a == b;
        if (a->type != b->type) return false;
        switch (a->type) {
            case ESHKOL_INT64: return a->int64_val == b->int64_val;
            case ESHKOL_DOUBLE: return a->double_val == b->double_val;
            case ESHKOL_VAR:
                return a->variable.id && b->variable.id &&
                       strcmp(a->variable.id, b->variable.id) == 0;
            case ESHKOL_OP:
                if (a->operation.op != ESHKOL_CALL_OP || b->operation.op != ESHKOL_CALL_OP)
                    return false;
                if (!a->operation.call_op.func || !b->operation.call_op.func)
                    return false;
                if (!astEqual(a->operation.call_op.func, b->operation.call_op.func))
                    return false;
                if (a->operation.call_op.num_vars != b->operation.call_op.num_vars)
                    return false;
                for (uint64_t i = 0; i < a->operation.call_op.num_vars; i++) {
                    if (!astEqual(&a->operation.call_op.variables[i],
                                  &b->operation.call_op.variables[i]))
                        return false;
                }
                return true;
            default: return false;
        }
    }

bool EshkolLLVMCodeGen::isCallTo(const eshkol_ast_t* ast, const char* func_name) {
        return ast && ast->type == ESHKOL_OP &&
               ast->operation.op == ESHKOL_CALL_OP &&
               ast->operation.call_op.func &&
               ast->operation.call_op.func->type == ESHKOL_VAR &&
               ast->operation.call_op.func->variable.id &&
               strcmp(ast->operation.call_op.func->variable.id, func_name) == 0;
    }

bool EshkolLLVMCodeGen::containsVariable(const eshkol_ast_t* ast, const char* var) {
        if (!ast || !var) return false;
        switch (ast->type) {
            case ESHKOL_VAR:
                return ast->variable.id && strcmp(ast->variable.id, var) == 0;
            case ESHKOL_OP:
                if (ast->operation.op == ESHKOL_CALL_OP) {
                    for (uint64_t i = 0; i < ast->operation.call_op.num_vars; i++) {
                        if (containsVariable(&ast->operation.call_op.variables[i], var))
                            return true;
                    }
                }
                return false;
            default: return false;
        }
    }

eshkol_ast_t* EshkolLLVMCodeGen::simplifySymbolicAST(eshkol_ast_t* ast) {
        if (!ast) return ast;

        // Base cases: constants and variables are already simplified
        if (ast->type != ESHKOL_OP) return ast;
        if (ast->operation.op != ESHKOL_CALL_OP) return ast;
        if (!ast->operation.call_op.func ||
            ast->operation.call_op.func->type != ESHKOL_VAR ||
            !ast->operation.call_op.func->variable.id) return ast;

        const char* fn = ast->operation.call_op.func->variable.id;
        uint64_t nargs = ast->operation.call_op.num_vars;

        // First, recursively simplify children.
        // Note: symbolic AST nodes use arena allocation (eshkol_alloc_symbolic_ast),
        // so we must not call free() on the returned pointers — the arena owns
        // them and will release the whole block when torn down. Previously the
        // free() on arena pointers aborted with "pointer being freed was not
        // allocated" for any expression with two+ operands.
        for (uint64_t i = 0; i < nargs; i++) {
            eshkol_ast_t* simplified = simplifySymbolicAST(
                eshkol_copy_ast(&ast->operation.call_op.variables[i]));
            if (simplified) {
                // Replace child with simplified version.
                // eshkol_ast_clean only clears heap str/tensor payloads;
                // symbolic nodes carry neither, so this is a no-op-but-safe.
                eshkol_ast_clean(&ast->operation.call_op.variables[i]);
                ast->operation.call_op.variables[i] = *simplified;
            }
        }

        // Re-read children after simplification
        eshkol_ast_t* a0 = (nargs >= 1) ? &ast->operation.call_op.variables[0] : nullptr;
        eshkol_ast_t* a1 = (nargs >= 2) ? &ast->operation.call_op.variables[1] : nullptr;

        // --- ADDITION SIMPLIFICATIONS ---
        if (strcmp(fn, "+") == 0 && nargs == 2) {
            // (+  0  x) → x
            if (isConstant(a0) && isConstantZero(a0)) return eshkol_copy_ast(a1);
            // (+  x  0) → x
            if (isConstant(a1) && isConstantZero(a1)) return eshkol_copy_ast(a0);
            // Constant folding: (+ c1 c2) → c1+c2
            if (isConstant(a0) && isConstant(a1)) {
                return eshkol_make_double_ast(getConstantValue(a0) + getConstantValue(a1));
            }
            // (+ x x) → (* 2 x)
            if (astEqual(a0, a1)) {
                return eshkol_make_binary_op_ast("*", eshkol_make_int_ast(2), eshkol_copy_ast(a0));
            }
            // (+ (- x) x) → 0 and (+ x (- x)) → 0
            if (isCallTo(a0, "-") && ast->operation.call_op.variables[0].operation.call_op.num_vars == 1) {
                if (astEqual(&ast->operation.call_op.variables[0].operation.call_op.variables[0], a1))
                    return eshkol_make_int_ast(0);
            }
            if (isCallTo(a1, "-") && ast->operation.call_op.variables[1].operation.call_op.num_vars == 1) {
                if (astEqual(a0, &ast->operation.call_op.variables[1].operation.call_op.variables[0]))
                    return eshkol_make_int_ast(0);
            }
        }

        // --- SUBTRACTION SIMPLIFICATIONS ---
        if (strcmp(fn, "-") == 0) {
            if (nargs == 2) {
                // (- x 0) → x
                if (isConstant(a1) && isConstantZero(a1)) return eshkol_copy_ast(a0);
                // (- 0 x) → (- x)
                if (isConstant(a0) && isConstantZero(a0))
                    return eshkol_make_unary_call_ast("-", eshkol_copy_ast(a1));
                // (- x x) → 0
                if (astEqual(a0, a1)) return eshkol_make_int_ast(0);
                // Constant folding: (- c1 c2) → c1-c2
                if (isConstant(a0) && isConstant(a1))
                    return eshkol_make_double_ast(getConstantValue(a0) - getConstantValue(a1));
            }
            if (nargs == 1) {
                // (- (- x)) → x (double negation)
                if (isCallTo(a0, "-") && a0->operation.call_op.num_vars == 1)
                    return eshkol_copy_ast(&a0->operation.call_op.variables[0]);
                // (- 0) → 0
                if (isConstant(a0) && isConstantZero(a0)) return eshkol_make_int_ast(0);
                // Constant folding: (- c) → -c
                if (isConstant(a0))
                    return eshkol_make_double_ast(-getConstantValue(a0));
            }
        }

        // --- MULTIPLICATION SIMPLIFICATIONS ---
        if (strcmp(fn, "*") == 0 && nargs == 2) {
            // (* 0 x) → 0  or  (* x 0) → 0
            if ((isConstant(a0) && isConstantZero(a0)) ||
                (isConstant(a1) && isConstantZero(a1)))
                return eshkol_make_int_ast(0);
            // (* 1 x) → x
            if (isConstant(a0) && isConstantOne(a0)) return eshkol_copy_ast(a1);
            // (* x 1) → x
            if (isConstant(a1) && isConstantOne(a1)) return eshkol_copy_ast(a0);
            // (* -1 x) → (- x)
            if (isConstant(a0) && isConstantValue(a0, -1.0))
                return eshkol_make_unary_call_ast("-", eshkol_copy_ast(a1));
            // (* x -1) → (- x)
            if (isConstant(a1) && isConstantValue(a1, -1.0))
                return eshkol_make_unary_call_ast("-", eshkol_copy_ast(a0));
            // Constant folding: (* c1 c2) → c1*c2
            if (isConstant(a0) && isConstant(a1))
                return eshkol_make_double_ast(getConstantValue(a0) * getConstantValue(a1));
            // (* (- x) (- y)) → (* x y)
            if (isCallTo(a0, "-") && a0->operation.call_op.num_vars == 1 &&
                isCallTo(a1, "-") && a1->operation.call_op.num_vars == 1) {
                return eshkol_make_binary_op_ast("*",
                    eshkol_copy_ast(&a0->operation.call_op.variables[0]),
                    eshkol_copy_ast(&a1->operation.call_op.variables[0]));
            }
        }

        // --- DIVISION SIMPLIFICATIONS ---
        if (strcmp(fn, "/") == 0 && nargs == 2) {
            // (/ 0 x) → 0
            if (isConstant(a0) && isConstantZero(a0)) return eshkol_make_int_ast(0);
            // (/ x 1) → x
            if (isConstant(a1) && isConstantOne(a1)) return eshkol_copy_ast(a0);
            // (/ x x) → 1
            if (astEqual(a0, a1)) return eshkol_make_int_ast(1);
            // Constant folding: (/ c1 c2) → c1/c2
            if (isConstant(a0) && isConstant(a1) && !isConstantZero(a1))
                return eshkol_make_double_ast(getConstantValue(a0) / getConstantValue(a1));
        }

        // --- POWER SIMPLIFICATIONS ---
        if ((strcmp(fn, "pow") == 0 || strcmp(fn, "expt") == 0) && nargs == 2) {
            // (pow x 0) → 1
            if (isConstant(a1) && isConstantZero(a1)) return eshkol_make_int_ast(1);
            // (pow x 1) → x
            if (isConstant(a1) && isConstantOne(a1)) return eshkol_copy_ast(a0);
            // (pow 0 n) → 0 (for n > 0)
            if (isConstant(a0) && isConstantZero(a0) && isConstant(a1) && getConstantValue(a1) > 0)
                return eshkol_make_int_ast(0);
            // (pow 1 n) → 1
            if (isConstant(a0) && isConstantOne(a0)) return eshkol_make_int_ast(1);
        }

        // --- LOG/EXP CANCELLATION ---
        // (log (exp x)) → x
        if (strcmp(fn, "log") == 0 && nargs == 1 && isCallTo(a0, "exp") &&
            a0->operation.call_op.num_vars == 1)
            return eshkol_copy_ast(&a0->operation.call_op.variables[0]);
        // (exp (log x)) → x
        if (strcmp(fn, "exp") == 0 && nargs == 1 && isCallTo(a0, "log") &&
            a0->operation.call_op.num_vars == 1)
            return eshkol_copy_ast(&a0->operation.call_op.variables[0]);

        // --- SQRT SIMPLIFICATIONS ---
        // (sqrt 0) → 0
        if (strcmp(fn, "sqrt") == 0 && nargs == 1 && isConstant(a0) && isConstantZero(a0))
            return eshkol_make_int_ast(0);
        // (sqrt 1) → 1
        if (strcmp(fn, "sqrt") == 0 && nargs == 1 && isConstant(a0) && isConstantOne(a0))
            return eshkol_make_int_ast(1);

        // No simplification applied — return copy of original
        return eshkol_copy_ast(ast);
    }

eshkol_ast_t* EshkolLLVMCodeGen::buildSymbolicDerivative(const eshkol_ast_t* expr, const char* var) {
        if (!expr || !var) return eshkol_make_int_ast(0);
        
        switch (expr->type) {
            case ESHKOL_INT64:
            case ESHKOL_DOUBLE:
                // d/dx(c) = 0
                return eshkol_make_int_ast(0);
                
            case ESHKOL_VAR:
                // d/dx(x) = 1, d/dx(y) = 0
                if (expr->variable.id && strcmp(expr->variable.id, var) == 0)
                    return eshkol_make_int_ast(1);
                else
                    return eshkol_make_int_ast(0);
                    
            case ESHKOL_OP:
                return differentiateOperationSymbolic(&expr->operation, var);
                
            default:
                return eshkol_make_int_ast(0);
        }
    }


#endif // ESHKOL_LLVM_BACKEND_ENABLED
