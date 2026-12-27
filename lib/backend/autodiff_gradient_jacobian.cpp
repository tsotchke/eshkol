// Extracted modular AutodiffCodegen translation unit (zero behavior change).
#include "autodiff_codegen_internal.h"

#ifdef ESHKOL_LLVM_BACKEND_ENABLED

namespace eshkol {

llvm::Value* AutodiffCodegen::gradientInPointShape(llvm::Value* result, llvm::Value* point) {
    if (!result || !point || result->getType() != ctx_.taggedValueType() ||
        point->getType() != ctx_.taggedValueType())
        return result;
    auto& b = ctx_.builder();
    llvm::Function* fn = b.GetInsertBlock()->getParent();
    llvm::IRBuilder<> entry(&fn->getEntryBlock(), fn->getEntryBlock().begin());
    llvm::Value* result_slot = entry.CreateAlloca(ctx_.taggedValueType(), nullptr, "grad_shape_in");
    llvm::Value* point_slot = entry.CreateAlloca(ctx_.taggedValueType(), nullptr, "grad_shape_point");
    llvm::Value* out_slot = entry.CreateAlloca(ctx_.taggedValueType(), nullptr, "grad_shape_out");
    b.CreateStore(result, result_slot);
    b.CreateStore(point, point_slot);
    llvm::FunctionCallee shape_fn = ctx_.module().getOrInsertFunction(
        "eshkol_gradient_in_point_shape",
        llvm::FunctionType::get(ctx_.voidType(),
            {ctx_.ptrType(), ctx_.ptrType(), ctx_.ptrType(), ctx_.ptrType()}, false));
    b.CreateCall(shape_fn, {ctx_.currentArena(), result_slot, point_slot, out_slot});
    return b.CreateLoad(ctx_.taggedValueType(), out_slot, "grad_in_point_shape");
}

/**
 * @brief Entry point for the `gradient` operator.
 *
 * ESH-0394: at an EXACT scalar point, `(gradient f x)` is `(derivative f x)` --
 * the reverse tape carries a raw double per node and cannot represent the
 * answer -- so it takes the exact tier's order-1 tower pass, agreeing with
 * `(derivative-n f x 1)` in value and in exactness. A vector point is declined
 * twice over: its body indexes the point (not tower-safe arithmetic) and the
 * runtime gate accepts only an exact NUMBER. Everything declined runs
 * gradientJetPath() -- the existing reverse-mode implementation, unchanged.
 */
llvm::Value* AutodiffCodegen::gradient(const eshkol_operations_t* op) {
    PassModeScope pass_scope(*this);   // ADR-0027: this operator is its own pass
    // SW-248: a rest-parameter differentiand always takes the runtime-closure
    // spread rule (gradientJetPath), never a static per-parameter route.
    if (op && op->gradient_op.function && op->gradient_op.point &&
        !differentiandIsVariadic(op->gradient_op.function)) {
        if (llvm::Value* exact = tryExactTowerRoute(
                op->gradient_op.function, op->gradient_op.point, /*order=*/1,
                [&]() { return gradientJetPath(op); }, "gradient"))
            return exact;
    }
    return gradientJetPath(op);
}

llvm::Value* AutodiffCodegen::gradientJetPath(const eshkol_operations_t* op) {
    using namespace llvm;
    if (!op->gradient_op.function) {
        eshkol_error("Invalid gradient operation - missing function");
        return nullptr;
    }

    // Higher-order form: (gradient f) returns a closure that computes gradients
    if (!op->gradient_op.point) {
        return gradientHigherOrder(op);
    }

    // Count the user-function evaluation once at the shared reverse-gradient
    // entry.  The old sites were inside the scalar/vector branch bodies, so a
    // tensor-valued point could execute an exact route without incrementing
    // the public counter even though one primal call occurred.
    ctx_.builder().CreateCall(ctx_.module().getOrInsertFunction(
        "eshkol_ad_count_primal",
        FunctionType::get(ctx_.voidType(), {}, false)), {});

    // SW-248: a rest-parameter differentiand takes one argument per point
    // element. Its compiled function has a fixed parameter list plus a rest
    // list, which the static path cannot fill, so it goes through the
    // runtime-closure gradient, whose spread rule gives a variadic callable
    // the point element-wise (the same rule, whether it is written inline,
    // named, or reached through a wrapper).
    if (differentiandIsVariadic(op->gradient_op.function)) {
        Value* closure_val = resolveDifferentiandClosure(op->gradient_op.function, "gradient");
        if (!closure_val) return nullptr;
        Value* point_val = codegen_ast_callback_(op->gradient_op.point, callback_context_);
        if (!point_val) return nullptr;
        if (point_val->getType() != ctx_.taggedValueType()) {
            if (point_val->getType()->isDoubleTy()) point_val = tagged_.packDouble(point_val);
            else if (point_val->getType()->isIntegerTy(64)) point_val = tagged_.packInt64(point_val, true);
        }
        return emitRuntimeClosureGradient(closure_val, point_val);
    }

    // Resolve function (lambda or function reference)
    Value* func = resolve_lambda_callback_(op->gradient_op.function, 0, callback_context_);

    // RUNTIME FUNCTION PARAMETER FIX: Handle functions passed as parameters
    // For gradient with runtime function parameters, we need to use a different approach
    // since gradient requires knowing the function structure at compile time.
    // For now, we'll check if the function AST is a variable and look it up.
    if (!func) {
        const eshkol_ast_t* func_ast = op->gradient_op.function;
        if (func_ast && func_ast->type == ESHKOL_VAR) {
            std::string func_name = func_ast->variable.id;
            eshkol_debug("gradient: checking runtime function parameter '%s'", func_name.c_str());

            // Check if this is a function parameter or captured value
            Value* var_value = nullptr;

            // NESTED FUNCTION FIX: First check if there's a GlobalVariable for this capture
            // This handles nested functions where captures are stored in GlobalVariables
            Function* current_func = ctx_.builder().GetInsertBlock()->getParent();
            std::string capture_key = current_func->getName().str() + "_capture_" + func_name;
            auto gv_it = global_symbol_table_->find(capture_key);
            if (gv_it != global_symbol_table_->end() && isa<GlobalVariable>(gv_it->second)) {
                var_value = gv_it->second;
            }

            // If not found as a capture, try regular symbol_table lookup
            if (!var_value) {
                auto local_it = symbol_table_->find(func_name);
                if (local_it != symbol_table_->end()) {
                    var_value = local_it->second;
                } else {
                    auto global_it = global_symbol_table_->find(func_name);
                    if (global_it != global_symbol_table_->end()) {
                        var_value = global_it->second;
                    }
                }
            }

            // REPL MODE: cross-evaluation symbol registry (functions defined in prior JIT modules)
            if (!var_value && repl_mode_enabled_ && *repl_mode_enabled_) {
                std::lock_guard<std::mutex> lock(*repl_mutex_);
                auto repl_it = repl_symbol_addresses_->find(func_name);
                if (repl_it != repl_symbol_addresses_->end()) {
                    GlobalVariable* gv = ctx_.module().getGlobalVariable(func_name);
                    if (!gv) {
                        gv = new GlobalVariable(ctx_.module(), ctx_.taggedValueType(), false,
                                                GlobalValue::ExternalLinkage, nullptr, func_name);
                    }
                    var_value = gv;
                }
            }

            // ═══════════════════════════════════════════════════════════════
            // UNIFIED RUNTIME GRADIENT PATH
            // Consolidates 3 duplicate paths (Argument, Pointer, GlobalVariable)
            // into a single resolution + shared forward-mode computation.
            // ═══════════════════════════════════════════════════════════════

            // Step 1: Resolve closure value from var_value
            Value* closure_val = nullptr;

            if (var_value && isa<Argument>(var_value) && !var_value->getType()->isPointerTy()) {
                // Direct Argument — may need capture resolution for nested functions
                Argument* arg = cast<Argument>(var_value);
                Function* arg_parent = arg->getParent();
                Function* current_func = ctx_.builder().GetInsertBlock()->getParent();

                if (arg_parent != current_func) {
                    // From different function — find in current function's captures
                    bool found_in_captures = false;
                    for (auto& curr_arg : current_func->args()) {
                        std::string arg_name = curr_arg.getName().str();
                        if (arg_name == "captured_" + func_name) {
                            if (curr_arg.getType()->isPointerTy()) {
                                closure_val = ctx_.builder().CreateLoad(ctx_.taggedValueType(), &curr_arg);
                            } else {
                                closure_val = &curr_arg;
                            }
                            found_in_captures = true;
                            break;
                        }
                    }
                    if (!found_in_captures) {
                        std::string capture_key = current_func->getName().str() + "_capture_" + func_name;
                        auto cap_it = global_symbol_table_->find(capture_key);
                        if (cap_it != global_symbol_table_->end() && isa<GlobalVariable>(cap_it->second)) {
                            closure_val = ctx_.builder().CreateLoad(ctx_.taggedValueType(), cap_it->second);
                            found_in_captures = true;
                        } else {
                            auto var_cap_it = global_symbol_table_->find(func_name);
                            if (var_cap_it != global_symbol_table_->end() && isa<GlobalVariable>(var_cap_it->second)) {
                                closure_val = ctx_.builder().CreateLoad(ctx_.taggedValueType(), var_cap_it->second);
                                found_in_captures = true;
                            }
                        }
                    }
                    if (!found_in_captures) {
                        eshkol_error("gradient: could not find capture for '%s'", func_name.c_str());
                        return nullptr;
                    }
                } else {
                    closure_val = var_value;
                }
            } else if (var_value && isa<Argument>(var_value) && var_value->getType()->isPointerTy()) {
                // Pointer-type captured Argument — load the tagged value
                closure_val = ctx_.builder().CreateLoad(ctx_.taggedValueType(), var_value);
            } else if (var_value && isa<GlobalVariable>(var_value)) {
                // GlobalVariable — may be from a different module (REPL mode), so ensure we
                // reference the symbol via the CURRENT module with ExternalLinkage if needed.
                GlobalVariable* gv = cast<GlobalVariable>(var_value);
                if (gv->getParent() != &ctx_.module()) {
                    GlobalVariable* cur_gv = ctx_.module().getGlobalVariable(gv->getName());
                    if (!cur_gv) {
                        cur_gv = new GlobalVariable(ctx_.module(), gv->getValueType(), false,
                                                    GlobalValue::ExternalLinkage, nullptr, gv->getName());
                    }
                    gv = cur_gv;
                }
                closure_val = ctx_.builder().CreateLoad(gv->getValueType(), gv);
            } else if (var_value && isa<AllocaInst>(var_value) && var_value->getType()->isPointerTy()) {
                AllocaInst* alloca = cast<AllocaInst>(var_value);
                if (alloca->getAllocatedType() == ctx_.taggedValueType()) {
                    closure_val = ctx_.builder().CreateLoad(ctx_.taggedValueType(), var_value);
                }
            } else if (var_value && isa<LoadInst>(var_value) && var_value->getType() == ctx_.taggedValueType()) {
                closure_val = var_value;
            }

            // A name with no storage binding of its own -- a named-let
            // procedure, which resolve_lambda_callback_ leaves to its closure
            // value -- evaluates through the ordinary expression codegen.
            if (!closure_val && !var_value) {
                closure_val = resolveDifferentiandClosure(func_ast, "gradient");
                if (!closure_val) return nullptr;
            }

            // Step 2: Shared forward-mode gradient computation
            if (closure_val) {
                Function* current_func = ctx_.builder().GetInsertBlock()->getParent();

                // Get the input point
                Value* point_val = codegen_ast_callback_(op->gradient_op.point, callback_context_);
                if (!point_val) {
                    eshkol_error("Failed to evaluate gradient point");
                    return nullptr;
                }

                // Ensure point is tagged
                if (point_val->getType() != ctx_.taggedValueType()) {
                    if (point_val->getType()->isIntegerTy(64)) {
                        if (op->gradient_op.point->type == ESHKOL_TENSOR) {
                            point_val = tagged_.packPtr(point_val, ESHKOL_VALUE_HEAP_PTR);
                        } else {
                            point_val = tagged_.packInt64(point_val, true);
                        }
                    } else if (point_val->getType()->isDoubleTy()) {
                        point_val = tagged_.packDouble(point_val);
                    }
                }

                // Note: current_func already defined above for capture lookup

                // Delegate to the shared exact-AD runtime-closure gradient so the
                // wrapped / callable-parameter form uses the identical machinery as
                // the higher-order closure body (no finite-difference anywhere).
                Value* rt_grad = emitRuntimeClosureGradient(closure_val, point_val);
                if (!rt_grad) return nullptr;
                return rt_grad;
            } // end if (closure_val)

        }
        eshkol_error("Failed to resolve function for gradient computation");
        return nullptr;
    }

    Function* func_ptr = dyn_cast<Function>(func);

    if (!func_ptr) {
        eshkol_error("Gradient operator requires actual function, got non-function value");
        return nullptr;
    }
    
    // Evaluate point to get input vector
    Value* vector_val_raw = codegen_ast_callback_(op->gradient_op.point, callback_context_);
    if (!vector_val_raw) {
        eshkol_error("Failed to evaluate gradient evaluation point");
        return nullptr;
    }
    
    // CRITICAL FIX: Ensure input is tagged_value (codegenAST can return raw types for literals)
    // Tensor/vector codegen returns raw ptr-as-int64, NOT tagged values.
    // We must detect the AST type to pack correctly (HEAP_PTR vs INT64).
    Value* vector_val;
    if (vector_val_raw->getType() == ctx_.taggedValueType()) {
        vector_val = vector_val_raw; // Already tagged
    } else if (vector_val_raw->getType()->isIntegerTy(64) &&
               op->gradient_op.point->type == ESHKOL_TENSOR) {
        // Tensor literal: codegenTensor returns ptr-as-int64; wrap as HEAP_PTR
        // so the input dispatch correctly detects the tensor subtype
        vector_val = tagged_.packPtr(vector_val_raw, ESHKOL_VALUE_HEAP_PTR);
    } else if (vector_val_raw->getType()->isIntegerTy(64)) {
        vector_val = tagged_.packInt64(vector_val_raw, true); // Pack int64
    } else if (vector_val_raw->getType()->isDoubleTy()) {
        vector_val = tagged_.packDouble(vector_val_raw); // Pack double
    } else {
        // direct packing
        vector_val = tagged_.packInt64(vector_val_raw, true); // Pack other types
    }

    // Every route below that produces the gradient early stores it here and
    // branches to grad_unified_exit, where it is given the point's shape.
    Function* grad_entry_fn = ctx_.builder().GetInsertBlock()->getParent();
    AllocaInst* grad_result_slot;
    {
        IRBuilder<> eb(&grad_entry_fn->getEntryBlock(), grad_entry_fn->getEntryBlock().begin());
        grad_result_slot = eb.CreateAlloca(ctx_.taggedValueType(), nullptr, "grad_fwd_result");
    }
    BasicBlock* grad_unified_exit = BasicBlock::Create(ctx_.context(), "grad_unified_exit", grad_entry_fn);

    // Whether any reverse pass encloses this one; decides the forward-column
    // retry below (ADR-0057).
    Value* grad_outermost_rev = ctx_.builder().CreateICmpEQ(
        ctx_.builder().CreateLoad(ctx_.ptrType(), ctx_.currentAdTape()),
        ConstantPointerNull::get(ctx_.ptrType()), "grad_outermost_reverse");

    // ── ADR-0057: a vector-point gradient inside a live pass ──────────────
    // The reverse tape stores one raw double per node, so neither an enclosing
    // forward perturbation nor a carrier inside the point has anywhere to live
    // on it. While a pass is live, or when the point carries a carrier, the
    // gradient is forward columns -- one pass per coordinate, each a level of
    // the enclosing passes -- the route jacobian and the nested hessian take.
    // A scalar point keeps the forward jet path below, which nests already.
    {
        BasicBlock* fc_bb = BasicBlock::Create(ctx_.context(), "grad_fwd_columns", grad_entry_fn);
        BasicBlock* fc_skip = BasicBlock::Create(ctx_.context(), "grad_not_live", grad_entry_fn);
        Value* fc_live = ctx_.builder().CreateAnd(emitPassLiveAt(vector_val),
            ctx_.builder().CreateNot(adPointIsScalar(vector_val)));
        ctx_.builder().CreateCondBr(fc_live, fc_bb, fc_skip);
        ctx_.builder().SetInsertPoint(fc_bb);
        Value* fc_res = emitForwardColumnGradient(func_ptr, nullptr, op->gradient_op.function,
                                                  adResolveValueArity(func_ptr, 0), vector_val);
        ctx_.builder().CreateStore(fc_res, grad_result_slot);
        ctx_.builder().CreateBr(grad_unified_exit);
        ctx_.builder().SetInsertPoint(fc_skip);
    }

    // Tensor-point reverse gradients cannot nest under a live reverse tape:
    // the inner f64 adjoints would silently erase the outer dependency. A
    // forward perturbation without a reverse tape is also unsupported here.
    // Reject those two boundaries before creating the inner tape; vector
    // points keep their established nested-gradient path.
    {
        Function* guard_fn = ctx_.builder().GetInsertBlock()->getParent();
        BasicBlock* guard_heap = BasicBlock::Create(ctx_.context(),
            "gradient_guard_heap", guard_fn);
        BasicBlock* guard_nonheap = BasicBlock::Create(ctx_.context(),
            "gradient_guard_nonheap", guard_fn);
        BasicBlock* guard_class = BasicBlock::Create(ctx_.context(),
            "gradient_guard_class", guard_fn);
        BasicBlock* guard_refuse = BasicBlock::Create(ctx_.context(),
            "gradient_refuse_forward_tensor", guard_fn);
        BasicBlock* guard_continue = BasicBlock::Create(ctx_.context(),
            "gradient_forward_tensor_continue", guard_fn);
        Value* guard_base = tagged_.getBaseType(tagged_.getType(vector_val));
        Value* guard_is_heap = ctx_.builder().CreateICmpEQ(guard_base,
            ConstantInt::get(ctx_.int8Type(), ESHKOL_VALUE_HEAP_PTR));
        ctx_.builder().CreateCondBr(guard_is_heap, guard_heap, guard_nonheap);
        ctx_.builder().SetInsertPoint(guard_heap);
        Value* guard_is_tensor = tagged_.checkHeapSubtype(
            vector_val, HEAP_SUBTYPE_TENSOR);
        ctx_.builder().CreateBr(guard_class);
        BasicBlock* guard_heap_exit = ctx_.builder().GetInsertBlock();
        ctx_.builder().SetInsertPoint(guard_nonheap);
        Value* guard_false = ConstantInt::getFalse(ctx_.context());
        ctx_.builder().CreateBr(guard_class);
        BasicBlock* guard_nonheap_exit = ctx_.builder().GetInsertBlock();
        ctx_.builder().SetInsertPoint(guard_class);
        PHINode* guard_tensor = ctx_.builder().CreatePHI(ctx_.int1Type(), 2,
            "gradient_guard_is_tensor");
        guard_tensor->addIncoming(guard_is_tensor, guard_heap_exit);
        guard_tensor->addIncoming(guard_false, guard_nonheap_exit);
        Value* guard_level = adPertLevelLoad();
        Value* guard_forward = ctx_.builder().CreateICmpUGT(guard_level,
            ConstantInt::get(ctx_.int64Type(), 0));
        Value* guard_tape = ctx_.builder().CreateLoad(ctx_.ptrType(), ctx_.currentAdTape());
        Value* guard_no_tape = ctx_.builder().CreateICmpEQ(guard_tape,
            ConstantPointerNull::get(ctx_.ptrType()));
        Value* guard_forward_without_tape = ctx_.builder().CreateAnd(
            guard_forward, guard_no_tape);
        Value* guard_has_outer_tape = ctx_.builder().CreateNot(guard_no_tape);
        Value* guard_unsupported = ctx_.builder().CreateAnd(guard_tensor,
            ctx_.builder().CreateOr(guard_forward_without_tape,
                                    guard_has_outer_tape));
        ctx_.builder().CreateCondBr(guard_unsupported,
            guard_refuse, guard_continue);
        // ADR-0057: inside the first primal of an outermost reverse pass that
        // armed its forward-column retry, a tensor-point reverse pass over its
        // tape defers instead: it answers a zero placeholder, which that pass
        // discards when it recomputes its derivative as forward columns.
        ctx_.builder().SetInsertPoint(guard_refuse);
        BasicBlock* guard_defer = BasicBlock::Create(ctx_.context(),
            "gradient_defer_to_forward_columns", guard_fn);
        BasicBlock* guard_refuse_now = BasicBlock::Create(ctx_.context(),
            "gradient_refuse_nested_reverse", guard_fn);
        Value* guard_armed = ctx_.builder().CreateICmpNE(
            ctx_.builder().CreateCall(ctx_.module().getOrInsertFunction("eshkol_ad_retry_armed",
                FunctionType::get(ctx_.int32Type(), {}, false)), {}),
            ConstantInt::get(ctx_.int32Type(), 0));
        ctx_.builder().CreateCondBr(ctx_.builder().CreateAnd(guard_has_outer_tape, guard_armed),
                                    guard_defer, guard_refuse_now);
        ctx_.builder().SetInsertPoint(guard_defer);
        {
            ctx_.builder().CreateCall(ctx_.module().getOrInsertFunction(
                "eshkol_ad_defer_to_forward_columns", FunctionType::get(ctx_.voidType(), {}, false)), {});
            AllocaInst* defer_pt;
            AllocaInst* defer_out;
            {
                IRBuilder<> eb(&guard_fn->getEntryBlock(), guard_fn->getEntryBlock().begin());
                defer_pt = eb.CreateAlloca(ctx_.taggedValueType(), nullptr, "defer_point");
                defer_out = eb.CreateAlloca(ctx_.taggedValueType(), nullptr, "defer_result");
            }
            ctx_.builder().CreateStore(vector_val, defer_pt);
            ctx_.builder().CreateCall(ctx_.module().getOrInsertFunction("eshkol_ad_zero_gradient",
                FunctionType::get(ctx_.voidType(), {ctx_.ptrType(), ctx_.ptrType(), ctx_.ptrType()}, false)),
                {getArenaPtr(), defer_pt, defer_out});
            ctx_.builder().CreateStore(ctx_.builder().CreateLoad(ctx_.taggedValueType(), defer_out),
                                       grad_result_slot);
            ctx_.builder().CreateBr(grad_unified_exit);
        }
        ctx_.builder().SetInsertPoint(guard_refuse_now);
        FunctionCallee refuse = ctx_.module().getOrInsertFunction(
            "eshkol_ad_refuse_perturbed_operand",
            FunctionType::get(ctx_.voidType(), {ctx_.ptrType()}, false));
        Value* refusal_op = ctx_.builder().CreateSelect(guard_no_tape,
            ctx_.builder().CreateGlobalString("gradient"),
            ctx_.builder().CreateGlobalString("reverse arithmetic"));
        ctx_.builder().CreateCall(refuse,
            {refusal_op});
        ctx_.builder().CreateUnreachable();
        ctx_.builder().SetInsertPoint(guard_continue);
    }
    
    // ════════════════════════════════════════════════════════════════════
    // ESH-0070: forward-mode jet fast path for SCALAR single-variable gradient.
    //
    // For an arity-1 function at a SCALAR (or dual, when nested) point, the
    // gradient IS the derivative, so we compute it with the exact forward-mode
    // 4-jet — the same machinery `derivative` uses — instead of the reverse-mode
    // tape + the degree/value-ratio "double backward" reconstruction further
    // below. That reconstruction is exact only for pure monomials; for anything
    // with +/- terms a NESTED gradient produced garbage that compounded with
    // each named-let iteration (the Noesis blow-up). Forward mode is exact for
    // 2-level nesting, allocates O(1) (no per-op tape node — fixes the per-call
    // leak), and the runtime perturbation level (seedForwardAndPush) makes the
    // nesting correct across the named-let / function-call boundary.
    //
    // A VECTOR point (arity-1 functions like (lambda (v) (dot v v)), or any
    // multi-parameter function) keeps the existing reverse-mode vector path.
    // The scalar-vs-vector decision is made at RUNTIME on the point's tag, so a
    // bare-variable point ((gradient log x) vs (gradient f vec)) is handled
    // correctly either way.
    // ════════════════════════════════════════════════════════════════════
    {
        uint64_t fwd_arity = 0;
        std::string fwd_key = func_ptr->getName().str();
        auto fwd_rv = fwd_key.rfind("__rv");
        if (fwd_rv != std::string::npos && fwd_rv + 4 < fwd_key.size() &&
            fwd_key.find_first_not_of("0123456789", fwd_rv + 4) == std::string::npos) {
            fwd_key.erase(fwd_rv);
        }
        auto fwd_ait = function_arity_table_->find(fwd_key);
        if (fwd_ait != function_arity_table_->end()) fwd_arity = fwd_ait->second;
        fwd_arity = adResolveValueArity(func_ptr, fwd_arity);

        // Only a SCALAR single-variable function takes the forward path. A body
        // that flows the input through a tensor op (batch-norm/layer-norm/…) has
        // no scalar forward-mode dual and must use the reverse-mode tape. Decided
        // from the SOURCE AST (not the emitted IR), so it is not confused by
        // tensor allocations an inline nested gradient's own machinery emits. A
        // vector-valued point is still handled at runtime below (reverse branch),
        // so this only needs to catch the scalar-point-through-tensor case.
        // ESH-0078: a NAMED function passed by var (e.g. (gradient L x)) has no
        // reachable source AST at the gradient op, so the original code fell back
        // to a coarse IR substring scan (adFunctionUsesTensors). That scan is
        // FALSE-POSITIVE for every scalar function: tagged +/-/*// arithmetic
        // unconditionally emits runtime tensor-dispatch helpers
        // (eshkol_tensor_operand_checked / arena_allocate_tensor_with_header /
        // eshkol_tensor_result_dtype_*), so a pure-scalar function like
        // (define (L w) (* w w w)) was wrongly forced onto the reverse-mode path
        // and a nested (gradient (lambda (y) (gradient L y)) x) returned 0.
        // Resolve the function's registered body AST and run the SAME
        // source-level analysis inline lambdas get; fall back to the IR scan only
        // when no source AST is available (cross-module / stdlib functions).
        bool fn_uses_tensors = adAstUsesTensorOps(op->gradient_op.function);
        if (!fn_uses_tensors && op->gradient_op.function->type == ESHKOL_VAR) {
            const eshkol_ast_t* body_ast = nullptr;
            if (function_body_ast_) {
                auto bit = function_body_ast_->find(fwd_key);
                if (bit == function_body_ast_->end())
                    bit = function_body_ast_->find(op->gradient_op.function->variable.id);
                if (bit != function_body_ast_->end()) body_ast = bit->second;
            }
            fn_uses_tensors = body_ast ? adAstUsesTensorOps(body_ast)
                                       : adFunctionUsesTensors(func_ptr);
        }
        if (fwd_arity == 1 && !fn_uses_tensors) {
            Function* cur_fn = ctx_.builder().GetInsertBlock()->getParent();
            BasicBlock* grad_fwd_jet = BasicBlock::Create(ctx_.context(), "grad_fwd_jet", cur_fn);
            BasicBlock* grad_reverse_entry = BasicBlock::Create(ctx_.context(), "grad_reverse_entry", cur_fn);

            // Use forward mode when the point is a scalar (DOUBLE/INT64), an
            // existing dual, or an enclosing Taylor carrier. The last case is
            // essential: the collection/tape path projects away its epoch
            // before the inner pass can attach the perturbation.
            Value* fwd_bt = tagged_.getBaseType(tagged_.getType(vector_val));
            Value* fwd_is_d = ctx_.builder().CreateICmpEQ(fwd_bt, ConstantInt::get(ctx_.int8Type(), ESHKOL_VALUE_DOUBLE));
            Value* fwd_is_i = ctx_.builder().CreateICmpEQ(fwd_bt, ConstantInt::get(ctx_.int8Type(), ESHKOL_VALUE_INT64));
            Value* fwd_is_dual = ctx_.builder().CreateICmpEQ(fwd_bt, ConstantInt::get(ctx_.int8Type(), ESHKOL_VALUE_DUAL_NUMBER));
            Value* fwd_is_taylor = adPointIsTaylor(vector_val);
            // An exact scalar point takes the order-1 tower pass: exact when
            // un-nested, and a level of the enclosing passes when a forward
            // pass, a tower or a tape is live (ADR-0027). The reverse tape
            // carries a raw double and would drop an enclosing jet.
            Value* fwd_exact_nested = ctx_.builder().CreateOr(
                fwd_is_i, adPointIsExactScalar(vector_val));
            Value* use_fwd = ctx_.builder().CreateOr(
                ctx_.builder().CreateOr(fwd_is_d, fwd_exact_nested),
                ctx_.builder().CreateOr(fwd_is_dual, fwd_is_taylor));
            ctx_.builder().CreateCondBr(use_fwd, grad_fwd_jet, grad_reverse_entry);

            // ---- forward-mode jet path ----
            ctx_.builder().SetInsertPoint(grad_fwd_jet);
            BasicBlock* grad_fwd_exact = BasicBlock::Create(
                ctx_.context(), "grad_fwd_exact_tower", cur_fn);
            BasicBlock* grad_fwd_plain = BasicBlock::Create(
                ctx_.context(), "grad_fwd_plain_jet", cur_fn);
            ctx_.builder().CreateCondBr(fwd_exact_nested,
                                        grad_fwd_exact, grad_fwd_plain);

            ctx_.builder().SetInsertPoint(grad_fwd_exact);
            {
                // The exact scalar gradient is an order-1 tower pass: seed and
                // extract through the one forward-pass protocol, so it runs as
                // a level when it is nested (ADR-0027) and as the classic exact
                // tower otherwise.
                TowerMode saved_mode = adTowerMode_;
                llvm::Value* saved_order = adTowerOrder_;
                adTowerMode_ = TowerMode::DERIV_N;
                adTowerOrder_ = ConstantInt::get(ctx_.int32Type(), 1);
                Value* exact_level = nullptr;
                Value* exact_seed = seedForwardAndPush(vector_val, &exact_level);
                std::vector<Value*> exact_args = {exact_seed};
                resolveGradientCaptures(func_ptr, exact_args, "fwd-exact-tower", op->gradient_op.function);
                Value* exact_call = ctx_.builder().CreateCall(func_ptr, exact_args);
                Value* exact_res = popAndExtractForward(exact_call, exact_level);
                adTowerMode_ = saved_mode;
                adTowerOrder_ = saved_order;
                ctx_.builder().CreateStore(exact_res, grad_result_slot);
            }
            ctx_.builder().CreateBr(grad_unified_exit);

            ctx_.builder().SetInsertPoint(grad_fwd_plain);
            Value* fwd_level = nullptr;
            Value* fwd_seed = seedForwardAndPush(vector_val, &fwd_level);
            std::vector<Value*> fwd_args = {fwd_seed};
            resolveGradientCaptures(func_ptr, fwd_args, "fwd-jet", op->gradient_op.function);
            Value* fwd_call = ctx_.builder().CreateCall(func_ptr, fwd_args);
            Value* fwd_res = popAndExtractForward(fwd_call, fwd_level);
            ctx_.builder().CreateStore(fwd_res, grad_result_slot);
            ctx_.builder().CreateBr(grad_unified_exit);

            // ---- reverse-mode vector path: the rest of this function ----
            ctx_.builder().SetInsertPoint(grad_reverse_entry);
        }
    }

    // Alloca for effective svec input (updated by tensor→svec conversion)
    Value* svec_input_ptr = ctx_.builder().CreateAlloca(ctx_.taggedValueType(), nullptr, "svec_input");
    ctx_.builder().CreateStore(vector_val, svec_input_ptr);

    // SCALAR→VECTOR AUTO-PROMOTION: Detect input type BEFORE tensor structure access
    // This prevents segfault when users pass scalars like 3.0 instead of vectors like #(3.0)

    // Get current function for basic blocks
    Function* current_func = ctx_.builder().GetInsertBlock()->getParent();

    // Get arena for OALR-compliant tensor allocation (used throughout gradient computation)
    Value* arena_ptr = ctx_.currentArena();

    // ESH-0235: decide, at compile time, whether a HEAP_SUBTYPE_VECTOR
    // ((vector …)-constructed) point must be seeded on the REVERSE-mode tensor
    // tape rather than the forward-mode dual scheme-vector path. A #(…) reader
    // literal and a (tensor …) value both lower to a TENSOR subtype and, for a
    // single-argument tensor-op function, take the reverse-mode `vector_input`
    // path (which seeds every element as an AD variable). A (vector …) point is
    // a genuine Scheme vector and would instead fall to the forward-mode dual
    // path, where a tensor op (tensor-dot/-mul/-sum/-matmul/…) reads ONLY the
    // primal double out of each dual-tagged element and silently drops the
    // tangent — a WRONG all-zero gradient. So when the differentiated function
    // flows the input through a tensor op, convert the Scheme vector to a 1-D
    // tensor and route it through the SAME reverse-mode seeding as the
    // #(…)/(tensor …) point. The forward-mode scheme-vector path is retained for
    // scalar / vector-ref bodies because it (and only it) carries the outer
    // perturbation of a NESTED gradient-of-gradient over a vector point
    // (ESH-0096); reverse-seeding those would drop the second-order term. Tensor
    // use is detected THROUGH one layer of named-function indirection so a
    // wrapper (lambda (z) (loss z)) over a named tensor loss is caught too.
    // Multi-argument (arity>1) vector points keep the forward / scheme-vector
    // path below (the inverse tensor→svec conversion handles the multi-param
    // case). Mirrors the arity>1 tensor→svec conversion.
    uint64_t grad_arity_early = 0;
    {
        std::string key = func_ptr->getName().str();
        auto rv = key.rfind("__rv");
        if (rv != std::string::npos && rv + 4 < key.size() &&
            key.find_first_not_of("0123456789", rv + 4) == std::string::npos) {
            key.erase(rv);
        }
        auto ait = function_arity_table_->find(key);
        if (ait != function_arity_table_->end()) grad_arity_early = ait->second;
    }
    std::unordered_set<std::string> grad_tensor_visited;
    bool grad_fn_uses_tensors =
        adAstUsesTensorOps(op->gradient_op.function, function_body_ast_, &grad_tensor_visited);
    if (!grad_fn_uses_tensors && op->gradient_op.function->type == ESHKOL_VAR) {
        const eshkol_ast_t* gbody = nullptr;
        std::string gkey = func_ptr->getName().str();
        auto grv = gkey.rfind("__rv");
        if (grv != std::string::npos && grv + 4 < gkey.size() &&
            gkey.find_first_not_of("0123456789", grv + 4) == std::string::npos) {
            gkey.erase(grv);
        }
        if (function_body_ast_) {
            auto bit = function_body_ast_->find(gkey);
            if (bit == function_body_ast_->end())
                bit = function_body_ast_->find(op->gradient_op.function->variable.id);
            if (bit != function_body_ast_->end()) gbody = bit->second;
        }
        grad_tensor_visited.clear();
        grad_fn_uses_tensors = gbody
            ? adAstUsesTensorOps(gbody, function_body_ast_, &grad_tensor_visited)
            : adFunctionUsesTensors(func_ptr);
    }
    // A whole-point tensor loss (arity-1 body that applies scalar arithmetic
    // directly to its whole-vector parameter, e.g. (define (loss x) (* x x)))
    // is NOT flagged by adAstUsesTensorOps — plain +,-,*,/ are not named tensor
    // builtins — yet it still returns a tensor and drops its tangent on the
    // forward-mode dual path. Route such a (vector …) point through the
    // reverse-mode tape as well, so its gradient is exact instead of a silent
    // all-zero vector.
    std::string grad_fallback_param_str;
    if (func_ptr && func_ptr->arg_size() >= 1)
        grad_fallback_param_str = func_ptr->arg_begin()->getName().str();
    const char* grad_fallback_param =
        grad_fallback_param_str.empty() ? nullptr : grad_fallback_param_str.c_str();
    std::string grad_body_key = func_ptr->getName().str();
    {
        auto rv = grad_body_key.rfind("__rv");
        if (rv != std::string::npos && rv + 4 < grad_body_key.size() &&
            grad_body_key.find_first_not_of("0123456789", rv + 4) == std::string::npos)
            grad_body_key.erase(rv);
    }
    bool grad_fn_arith_whole_point =
        (grad_arity_early <= 1) &&
        adArity1WholePointTensorBody(op->gradient_op.function, function_body_ast_,
                                     grad_body_key, grad_fallback_param);
    // #340: an arity-1 loss that routes tracked values through a cons cell drops
    // its tangent on the forward-mode dual scheme-vector path (a DUAL_NUMBER slot
    // is read back with an int/double accessor → silent-wrong gradient). The
    // reverse-mode tape carries AD nodes through cons cells intact, so route a
    // (vector …)/(list …) point through it as well — identical treatment to the
    // tensor-op / whole-point-arith cases above and to a #(…)/(tensor …) point
    // (which already succeeds because it lowers to the reverse path). Scanned on
    // the source AST, following one layer of named-function indirection, exactly
    // like grad_fn_uses_tensors below.
    std::unordered_set<std::string> grad_cons_visited;
    bool grad_fn_routes_cons =
        (grad_arity_early <= 1) &&
        adAstRoutesThroughCons(op->gradient_op.function, function_body_ast_, &grad_cons_visited);
    if (!grad_fn_routes_cons && (grad_arity_early <= 1) &&
        op->gradient_op.function->type == ESHKOL_VAR) {
        const eshkol_ast_t* cbody = nullptr;
        std::string ckey = func_ptr->getName().str();
        auto crv = ckey.rfind("__rv");
        if (crv != std::string::npos && crv + 4 < ckey.size() &&
            ckey.find_first_not_of("0123456789", crv + 4) == std::string::npos) {
            ckey.erase(crv);
        }
        if (function_body_ast_) {
            auto cit = function_body_ast_->find(ckey);
            if (cit == function_body_ast_->end())
                cit = function_body_ast_->find(op->gradient_op.function->variable.id);
            if (cit != function_body_ast_->end()) cbody = cit->second;
        }
        grad_cons_visited.clear();
        if (cbody)
            grad_fn_routes_cons =
                adAstRoutesThroughCons(cbody, function_body_ast_, &grad_cons_visited);
    }
    bool grad_vec_point_reverse =
        (grad_arity_early <= 1) &&
        (grad_fn_uses_tensors || grad_fn_arith_whole_point || grad_fn_routes_cons);
    // Top-level ordinary numeric Scheme vectors can use the existing
    // vector-to-tensor reverse bridge. Nested forward levels retain dual
    // vectors so their mixed coefficient remains available.
    Value* grad_top_level_vector = ctx_.builder().CreateAnd(
        ctx_.builder().CreateICmpEQ(adPertLevelLoad(),
            ConstantInt::get(ctx_.int64Type(), 0)),
        ctx_.builder().CreateICmpEQ(
            ctx_.builder().CreateLoad(ctx_.ptrType(), ctx_.currentAdTape()),
            ConstantPointerNull::get(ctx_.ptrType())));
    Value* grad_vec_reverse_runtime = ctx_.builder().CreateOr(
        grad_top_level_vector,
        ConstantInt::get(ctx_.int1Type(), grad_vec_point_reverse ? 1 : 0));

    // Extract type from input (may be DOUBLE, INT64, TENSOR_PTR, or AD_NODE_PTR for nested gradients)
    Value* input_type = tagged_.getType(vector_val);
    Value* input_base_type = tagged_.getBaseType(input_type);

    // DOUBLE BACKWARD: Check if input is an AD node (from outer gradient)
    // This happens in nested gradients like (gradient (lambda (y) (gradient f y)) x)
    Value* is_ad_node_input = ctx_.builder().CreateICmpEQ(input_base_type,
        ConstantInt::get(ctx_.int8Type(), ESHKOL_VALUE_CALLABLE));

    // Check if input is scalar (INT64 or DOUBLE)
    Value* is_int64 = ctx_.builder().CreateICmpEQ(input_base_type,
        ConstantInt::get(ctx_.int8Type(), ESHKOL_VALUE_INT64));
    Value* is_double = ctx_.builder().CreateICmpEQ(input_base_type,
        ConstantInt::get(ctx_.int8Type(), ESHKOL_VALUE_DOUBLE));
    // ESH-0393: an exact rational/bignum is a scalar point too, and it is
    // HEAP-tagged, so it failed the INT64|DOUBLE test and was routed into the
    // collection path (its object then read as [dims][rank][elems]). This
    // predicate feeds BOTH the entry branch below and the exit unwrap that
    // returns a bare scalar instead of a 1-element vector, so the two agree:
    // widening only the entry made (gradient f 1/3) answer #(0.666…) where
    // (gradient f 0.333…) answers 0.666…. Deliberately narrower than
    // adPointIsScalar (no DUAL_NUMBER), so nested AD keeps its own dispatch.
    Value* is_scalar = ctx_.builder().CreateOr(
        ctx_.builder().CreateOr(is_int64, is_double),
        ctx_.builder().CreateOr(adPointIsExactScalar(vector_val),
                                adPointIsTaylor(vector_val)));

    // M1 Migration: Check if input is Scheme vector (HEAP_PTR with HEAP_SUBTYPE_VECTOR) or legacy VECTOR_PTR
    // First check for HEAP_PTR (consolidated format)
    Value* is_heap_ptr = ctx_.builder().CreateICmpEQ(input_base_type,
        ConstantInt::get(ctx_.int8Type(), ESHKOL_VALUE_HEAP_PTR));
    // Legacy VECTOR_PTR check
    Value* is_legacy_vector = ctx_.builder().CreateICmpEQ(input_base_type,
        ConstantInt::get(ctx_.int8Type(), ESHKOL_VALUE_HEAP_PTR));

    // Branch: AD node input (nested), scalar input (promotion), scheme vector (convert), or tensor input (normal)
    BasicBlock* ad_node_input = BasicBlock::Create(ctx_.context(), "grad_ad_node_input", current_func);
    BasicBlock* scalar_input = BasicBlock::Create(ctx_.context(), "grad_scalar_input", current_func);
    BasicBlock* scheme_vector_input = BasicBlock::Create(ctx_.context(), "grad_scheme_vector_input", current_func);
    BasicBlock* vector_input = BasicBlock::Create(ctx_.context(), "grad_vector_input", current_func);
    // ESH-0235: svec→tensor bridge for a (vector …) point into the reverse path.
    BasicBlock* grad_vec_to_tensor = BasicBlock::Create(ctx_.context(), "grad_vec_to_tensor", current_func);
    BasicBlock* grad_merge_input = BasicBlock::Create(ctx_.context(), "grad_merge_input", current_func);
    // Create grad_done early so scheme_vector_input path can branch to it
    BasicBlock* grad_done = BasicBlock::Create(ctx_.context(), "grad_done", current_func);

    // First check if AD node (nested gradient)
    BasicBlock* check_scalar = BasicBlock::Create(ctx_.context(), "grad_check_scalar", current_func);
    ctx_.builder().CreateCondBr(is_ad_node_input, ad_node_input, check_scalar);

    // NESTED GRADIENT (AD_NODE_PTR input): Extract value and wrap in tensor for uniform handling
    ctx_.builder().SetInsertPoint(ad_node_input);
    eshkol_debug("Gradient: detected AD_NODE_PTR input (nested gradient)");

    // Extract the AD node pointer
    Value* outer_ad_node = tagged_.unpackPtr(vector_val);

    // DOUBLE BACKWARD: Store outer AD node in global for later use
    // This allows the backward pass to connect to outer computation graph
    ctx_.builder().CreateStore(outer_ad_node, ctx_.outerAdNodeStorage());

    // Extract the VALUE from the AD node (field 1)
    Value* ad_value_ptr = ctx_.builder().CreateStructGEP(ctx_.adNodeType(), outer_ad_node, 1);
    Value* ad_value = ctx_.builder().CreateLoad(ctx_.doubleType(), ad_value_ptr);

    // Create a 1D tensor containing this value via arena (OALR compliant - no malloc)
    Value* typed_ad_tensor = ctx_.builder().CreateCall(mem_.getArenaAllocateTensorWithHeader(), {arena_ptr});

    // Set up 1D tensor structure
    Value* nested_dims_size = ConstantInt::get(ctx_.int64Type(), sizeof(uint64_t));
    Value* nested_dims_ptr = ctx_.builder().CreateCall(mem_.getArenaAllocate(), {arena_ptr, nested_dims_size});
    Value* typed_ad_dims = ctx_.builder().CreatePointerCast(nested_dims_ptr, ctx_.builder().getPtrTy());
    ctx_.builder().CreateStore(ConstantInt::get(ctx_.int64Type(), 1), typed_ad_dims);

    ctx_.builder().CreateStore(typed_ad_dims,
        ctx_.builder().CreateStructGEP(ctx_.tensorType(), typed_ad_tensor, 0));
    ctx_.builder().CreateStore(ConstantInt::get(ctx_.int64Type(), 1),
        ctx_.builder().CreateStructGEP(ctx_.tensorType(), typed_ad_tensor, 1));
    ctx_.builder().CreateStore(ConstantInt::get(ctx_.int64Type(), 1),
        ctx_.builder().CreateStructGEP(ctx_.tensorType(), typed_ad_tensor, 3));

    Value* nested_elems_size = ConstantInt::get(ctx_.int64Type(), sizeof(int64_t));
    Value* nested_elems_ptr = ctx_.builder().CreateCall(mem_.getArenaAllocate(), {arena_ptr, nested_elems_size});
    Value* typed_nested_elems = ctx_.builder().CreatePointerCast(nested_elems_ptr, ctx_.builder().getPtrTy());
    Value* nested_value_as_int64 = ctx_.builder().CreateBitCast(ad_value, ctx_.int64Type());
    ctx_.builder().CreateStore(nested_value_as_int64, typed_nested_elems);
    ctx_.builder().CreateStore(typed_nested_elems,
        ctx_.builder().CreateStructGEP(ctx_.tensorType(), typed_ad_tensor, 2));

    Value* nested_tensor_int = ctx_.builder().CreatePtrToInt(typed_ad_tensor, ctx_.int64Type());
    Value* ad_promoted_tagged = tagged_.packPtr(nested_tensor_int, ESHKOL_VALUE_HEAP_PTR);
    ctx_.builder().CreateBr(grad_merge_input);
    BasicBlock* ad_node_exit = ctx_.builder().GetInsertBlock();

    // Check for scalar
    ctx_.builder().SetInsertPoint(check_scalar);

    // DOUBLE BACKWARD: Clear outer AD node storage for non-nested case
    ctx_.builder().CreateStore(ConstantPointerNull::get(PointerType::getUnqual(ctx_.context())),
        ctx_.outerAdNodeStorage());

    // Check: scalar → scalar_input, heap_ptr (check subtype) → maybe scheme_vector, else → vector_input (tensor)
    BasicBlock* check_heap_ptr = BasicBlock::Create(ctx_.context(), "grad_check_heap_ptr", current_func);
    ctx_.builder().CreateCondBr(is_scalar, scalar_input, check_heap_ptr);

    // M1 Migration: Check for HEAP_PTR and dispatch based on subtype
    ctx_.builder().SetInsertPoint(check_heap_ptr);
    BasicBlock* heap_ptr_dispatch = BasicBlock::Create(ctx_.context(), "grad_heap_dispatch", current_func);
    BasicBlock* check_legacy_vector = BasicBlock::Create(ctx_.context(), "grad_check_legacy_vec", current_func);
    ctx_.builder().CreateCondBr(is_heap_ptr, heap_ptr_dispatch, check_legacy_vector);

    // HEAP_PTR dispatch - read subtype from header
    ctx_.builder().SetInsertPoint(heap_ptr_dispatch);
    Value* grad_heap_ptr = tagged_.unpackPtr(vector_val);
    Value* grad_header_ptr = ctx_.builder().CreateGEP(ctx_.int8Type(), grad_heap_ptr, ConstantInt::get(ctx_.int64Type(), eshkol::CodegenContext::headerFieldOffset(eshkol::CodegenContext::ObjectHeaderField::Subtype)));
    Value* grad_subtype = ctx_.builder().CreateLoad(ctx_.int8Type(), grad_header_ptr);
    Value* is_vec_subtype_grad = ctx_.builder().CreateICmpEQ(grad_subtype, ConstantInt::get(ctx_.int8Type(), HEAP_SUBTYPE_VECTOR));
    Value* is_tensor_subtype_grad = ctx_.builder().CreateICmpEQ(grad_subtype, ConstantInt::get(ctx_.int8Type(), HEAP_SUBTYPE_TENSOR));
    Value* is_cons_subtype_grad = ctx_.builder().CreateICmpEQ(grad_subtype, ConstantInt::get(ctx_.int8Type(), HEAP_SUBTYPE_CONS));
    BasicBlock* grad_check_cons = BasicBlock::Create(ctx_.context(), "grad_check_cons", current_func);
    BasicBlock* grad_list_to_svec = BasicBlock::Create(ctx_.context(), "grad_list_to_svec", current_func);
    BasicBlock* grad_check_tensor = BasicBlock::Create(ctx_.context(), "grad_check_tensor", current_func);
    // ESH-0235: a single-arg tensor-op function must seed a (vector …) point on
    // the reverse-mode tape (via svec→tensor), identical to a #(…)/(tensor …)
    // point; otherwise the forward-mode dual path drops the tangent through the
    // tensor op and returns a silent all-zero gradient.
    BasicBlock* grad_vec_dispatch = BasicBlock::Create(ctx_.context(), "grad_vec_dispatch", current_func);
    ctx_.builder().CreateCondBr(is_vec_subtype_grad, grad_vec_dispatch, grad_check_cons);
    ctx_.builder().SetInsertPoint(grad_vec_dispatch);
    ctx_.builder().CreateCondBr(grad_vec_reverse_runtime, grad_vec_to_tensor, scheme_vector_input);

    // A (list …) input is a cons cell (HEAP_SUBTYPE_CONS): convert it to a
    // Scheme vector so it goes through the same path as a (vector …) input.
    // Without this, a multi-parameter gradient on a list crashed — the cons
    // cell fell through to the vector path and was misread as [length][elems].
    // An exact rational/bignum point never reaches this subtype chain: the
    // widened `is_scalar` above already routed it to scalar_input (ESH-0393).
    ctx_.builder().SetInsertPoint(grad_check_cons);
    ctx_.builder().CreateCondBr(is_cons_subtype_grad, grad_list_to_svec, grad_check_tensor);

    ctx_.builder().SetInsertPoint(grad_list_to_svec);
    {
        // Entry-block alloca for the list head so a gradient inside a runtime
        // loop doesn't re-allocate each iteration.
        llvm::IRBuilder<> entryB(&current_func->getEntryBlock(),
                                 current_func->getEntryBlock().begin());
        Value* list_slot = entryB.CreateAlloca(ctx_.taggedValueType(), nullptr, "grad_list_head");
        ctx_.builder().CreateStore(vector_val, list_slot);
        Value* l2s_arena = ctx_.currentArena();
        llvm::Function* l2s_fn = ctx_.module().getFunction("eshkol_list_to_svec");
        if (!l2s_fn) {
            llvm::FunctionType* l2s_ty = llvm::FunctionType::get(
                ctx_.builder().getPtrTy(),
                {ctx_.builder().getPtrTy(), ctx_.builder().getPtrTy()}, false);
            l2s_fn = llvm::Function::Create(l2s_ty, llvm::Function::ExternalLinkage,
                "eshkol_list_to_svec", &ctx_.module());
        }
        Value* svec_from_list = ctx_.builder().CreateCall(l2s_fn, {l2s_arena, list_slot});
        Value* svec_from_list_int = ctx_.builder().CreatePtrToInt(svec_from_list, ctx_.int64Type());
        Value* svec_from_list_tagged = tagged_.packPtr(svec_from_list_int, ESHKOL_VALUE_HEAP_PTR);
        ctx_.builder().CreateStore(svec_from_list_tagged, svec_input_ptr);
        // A (list …) point feeding a whole-point tensor loss must reach the
        // reverse-mode tape too (grad_vec_to_tensor reads the converted svec via
        // svec_input_ptr), so its gradient agrees with the equivalent (vector …)
        // point instead of silently zeroing on the forward-mode dual path.
        ctx_.builder().CreateBr(grad_vec_dispatch);
    }

    // Check for TENSOR subtype — convert to Scheme vector ONLY for multi-param functions.
    // For single-param functions, tensor input works correctly with reverse-mode AD.
    // For multi-param functions, forward-mode with dual numbers is needed because
    // reverse-mode passes AD nodes as CALLABLE tagged values which crash in function dispatch.
    ctx_.builder().SetInsertPoint(grad_check_tensor);
    uint64_t grad_func_arity = 0;
    {
        // REPL hot-reload appends "__rv<n>" to the LLVM symbol name (see
        // llvm_codegen.cpp:3264); the arity table is keyed on the
        // original user-facing name. Without stripping, arity lookup
        // fails for multi-arg functions and we fall into the single-arg
        // path — then resolveGradientCaptures sees the extra LLVM
        // parameters and misidentifies them as closure captures, emits
        // null-pointer args, and crashes verify. Keep this normalization
        // identical in every arity lookup below.
        std::string key = func_ptr->getName().str();
        auto rv_pos = key.rfind("__rv");
        if (rv_pos != std::string::npos &&
            rv_pos + 4 < key.size() &&
            key.find_first_not_of("0123456789", rv_pos + 4) == std::string::npos) {
            key.erase(rv_pos);
        }
        auto arity_it = function_arity_table_->find(key);
        if (arity_it != function_arity_table_->end()) {
            grad_func_arity = arity_it->second;
        }
    }
    if (grad_func_arity > 1) {
        BasicBlock* grad_tensor_to_svec = BasicBlock::Create(ctx_.context(), "grad_tensor_to_svec", current_func);
        ctx_.builder().CreateCondBr(is_tensor_subtype_grad, grad_tensor_to_svec, vector_input);

        // TENSOR→SVEC CONVERSION: Convert 8-byte tensor doubles to 16-byte tagged Scheme vector
        // so the forward-mode dual number path handles multi-parameter gradients correctly.
        ctx_.builder().SetInsertPoint(grad_tensor_to_svec);
        {
            Value* t_ptr = grad_heap_ptr;
            Value* t_dims_field = ctx_.builder().CreateStructGEP(ctx_.tensorType(), t_ptr, 0);
            Value* t_dims_ptr = ctx_.builder().CreateLoad(ctx_.builder().getPtrTy(), t_dims_field);
            Value* t_n = ctx_.builder().CreateLoad(ctx_.int64Type(), t_dims_ptr);
            Value* t_elems_field = ctx_.builder().CreateStructGEP(ctx_.tensorType(), t_ptr, 2);
            Value* t_elems_ptr = ctx_.builder().CreateLoad(ctx_.builder().getPtrTy(), t_elems_field);

            Value* t_arena = ctx_.currentArena();
            Value* t_svec = ctx_.builder().CreateCall(mem_.getArenaAllocateVectorWithHeader(), {t_arena, t_n});
            ctx_.builder().CreateStore(t_n, t_svec);
            Value* t_svec_elems_base = ctx_.builder().CreateGEP(ctx_.int8Type(), t_svec, ConstantInt::get(ctx_.int64Type(), 8));
            Value* t_svec_elems = ctx_.builder().CreatePointerCast(t_svec_elems_base, ctx_.ptrType());

            Value* t_conv_idx = ctx_.builder().CreateAlloca(ctx_.int64Type(), nullptr, "tensor_conv_idx");
            ctx_.builder().CreateStore(ConstantInt::get(ctx_.int64Type(), 0), t_conv_idx);

            BasicBlock* t_conv_cond = BasicBlock::Create(ctx_.context(), "tensor_conv_cond", current_func);
            BasicBlock* t_conv_body = BasicBlock::Create(ctx_.context(), "tensor_conv_body", current_func);
            BasicBlock* t_conv_exit = BasicBlock::Create(ctx_.context(), "tensor_conv_exit", current_func);

            ctx_.builder().CreateBr(t_conv_cond);

            ctx_.builder().SetInsertPoint(t_conv_cond);
            Value* t_idx = ctx_.builder().CreateLoad(ctx_.int64Type(), t_conv_idx);
            ctx_.builder().CreateCondBr(ctx_.builder().CreateICmpULT(t_idx, t_n), t_conv_body, t_conv_exit);

            ctx_.builder().SetInsertPoint(t_conv_body);
            Value* t_elem_ptr = ctx_.builder().CreateGEP(ctx_.int64Type(), t_elems_ptr, t_idx);
            Value* t_elem_i64 = ctx_.builder().CreateLoad(ctx_.int64Type(), t_elem_ptr);
            Value* t_elem_double = ctx_.builder().CreateBitCast(t_elem_i64, ctx_.doubleType());
            Value* t_elem_tagged = tagged_.packDouble(t_elem_double);
            Value* t_svec_elem_ptr = ctx_.builder().CreateGEP(ctx_.taggedValueType(), t_svec_elems, t_idx);
            ctx_.builder().CreateStore(t_elem_tagged, t_svec_elem_ptr);
            ctx_.builder().CreateStore(ctx_.builder().CreateAdd(t_idx, ConstantInt::get(ctx_.int64Type(), 1)), t_conv_idx);
            ctx_.builder().CreateBr(t_conv_cond);

            ctx_.builder().SetInsertPoint(t_conv_exit);
            Value* t_svec_int = ctx_.builder().CreatePtrToInt(t_svec, ctx_.int64Type());
            Value* t_converted_tagged = tagged_.packPtr(t_svec_int, ESHKOL_VALUE_HEAP_PTR);
            ctx_.builder().CreateStore(t_converted_tagged, svec_input_ptr);
        }
        ctx_.builder().CreateBr(scheme_vector_input);
    } else {
        // Single-param: tensor goes through reverse-mode (works for arity <= 1)
        ctx_.builder().CreateBr(vector_input);
    }

    // Legacy VECTOR_PTR fallback
    ctx_.builder().SetInsertPoint(check_legacy_vector);
    ctx_.builder().CreateCondBr(is_legacy_vector, scheme_vector_input, vector_input);

    // SCALAR INPUT: Auto-promote scalar to 1D tensor #(scalar_value)
    ctx_.builder().SetInsertPoint(scalar_input);
    eshkol_debug("Gradient: auto-promoting scalar input to 1D vector");
    
    // ESH-0393: the point's own tag decides. The predecessor selected between a
    // bitcast (DOUBLE) and SIToFP (assumed INT64) over the raw data field, so a
    // HEAP-tagged exact rational/bignum scalar point was promoted as its own
    // ADDRESS. adPointToDouble converts each numeric representation once.
    Value* scalar_double = adPointToDouble(vector_val, "gradient");

    // Allocate 1D tensor structure for promoted scalar via arena (OALR compliant - no malloc)
    Value* typed_promoted_tensor = ctx_.builder().CreateCall(mem_.getArenaAllocateTensorWithHeader(), {arena_ptr});

    // Set dimensions: [1] (1D tensor with single element)
    Value* promoted_dims_size = ConstantInt::get(ctx_.int64Type(), sizeof(uint64_t));
    Value* promoted_dims_ptr = ctx_.builder().CreateCall(mem_.getArenaAllocate(), {arena_ptr, promoted_dims_size});
    Value* typed_promoted_dims = ctx_.builder().CreatePointerCast(promoted_dims_ptr, ctx_.builder().getPtrTy());
    ctx_.builder().CreateStore(ConstantInt::get(ctx_.int64Type(), 1), typed_promoted_dims);

    // Set tensor metadata
    ctx_.builder().CreateStore(typed_promoted_dims,
        ctx_.builder().CreateStructGEP(ctx_.tensorType(), typed_promoted_tensor, 0));  // dimensions = [1]
    ctx_.builder().CreateStore(ConstantInt::get(ctx_.int64Type(), 1),
        ctx_.builder().CreateStructGEP(ctx_.tensorType(), typed_promoted_tensor, 1));  // num_dimensions = 1
    ctx_.builder().CreateStore(ConstantInt::get(ctx_.int64Type(), 1),
        ctx_.builder().CreateStructGEP(ctx_.tensorType(), typed_promoted_tensor, 3));  // total_elements = 1

    // Allocate and set elements: [scalar_value]
    Value* promoted_elems_size = ConstantInt::get(ctx_.int64Type(), sizeof(int64_t));
    Value* promoted_elems_ptr = ctx_.builder().CreateCall(mem_.getArenaAllocate(), {arena_ptr, promoted_elems_size});
    Value* typed_promoted_elems = ctx_.builder().CreatePointerCast(promoted_elems_ptr, ctx_.builder().getPtrTy());
    
    // Store scalar as bitcast int64 (preserves IEEE754 bits for doubles)
    Value* scalar_as_int64 = ctx_.builder().CreateBitCast(scalar_double, ctx_.int64Type());
    ctx_.builder().CreateStore(scalar_as_int64, typed_promoted_elems);
    
    ctx_.builder().CreateStore(typed_promoted_elems,
        ctx_.builder().CreateStructGEP(ctx_.tensorType(), typed_promoted_tensor, 2));  // elements
    
    // Pack promoted tensor as tagged_value with TENSOR_PTR type
    Value* promoted_tensor_int = ctx_.builder().CreatePtrToInt(typed_promoted_tensor, ctx_.int64Type());
    Value* promoted_vector_tagged = tagged_.packPtr(promoted_tensor_int, ESHKOL_VALUE_HEAP_PTR);
    
    ctx_.builder().CreateBr(grad_merge_input);
    BasicBlock* scalar_input_exit = ctx_.builder().GetInsertBlock();
    
    // SCHEME VECTOR INPUT: Use forward-mode AD with dual numbers (preserves Scheme vector format)
    // This allows functions that use vector-ref to work correctly with gradient
    // Handles both native Scheme vectors AND tensors converted via tensor→svec path above
    ctx_.builder().SetInsertPoint(scheme_vector_input);
    eshkol_debug("Gradient: using forward-mode AD for Scheme vector input");

    // Load effective input (may have been updated by tensor→svec conversion)
    Value* effective_svec_val = ctx_.builder().CreateLoad(ctx_.taggedValueType(), svec_input_ptr);
    // Get Scheme vector pointer and length
    Value* svec_ptr_int = tagged_.unpackInt64(effective_svec_val);
    Value* svec_ptr = ctx_.builder().CreateIntToPtr(svec_ptr_int, ctx_.builder().getPtrTy());
    Value* svec_n = ctx_.builder().CreateLoad(ctx_.int64Type(), svec_ptr);
    Value* svec_elems_base = ctx_.builder().CreateGEP(ctx_.int8Type(), svec_ptr, ConstantInt::get(ctx_.int64Type(), 8));
    Value* svec_elems = ctx_.builder().CreatePointerCast(svec_elems_base, ctx_.ptrType());

    // Allocate result tensor for gradient - use arena allocation with header for HEAP_PTR type
    Value* arena_for_svec = ctx_.currentArena();
    Value* svec_typed_result = ctx_.builder().CreateCall(mem_.getArenaAllocateTensorWithHeader(), {arena_for_svec});

    // Set result tensor dimensions - use arena allocation
    Value* svec_dims_size = ConstantInt::get(ctx_.int64Type(), sizeof(uint64_t));
    Value* svec_dims_ptr = ctx_.builder().CreateCall(mem_.getArenaAllocate(), {arena_for_svec, svec_dims_size});
    Value* svec_typed_dims = ctx_.builder().CreatePointerCast(svec_dims_ptr, ctx_.builder().getPtrTy());
    ctx_.builder().CreateStore(svec_n, svec_typed_dims);
    ctx_.builder().CreateStore(svec_typed_dims, ctx_.builder().CreateStructGEP(ctx_.tensorType(), svec_typed_result, 0));
    ctx_.builder().CreateStore(ConstantInt::get(ctx_.int64Type(), 1), ctx_.builder().CreateStructGEP(ctx_.tensorType(), svec_typed_result, 1));
    ctx_.builder().CreateStore(svec_n, ctx_.builder().CreateStructGEP(ctx_.tensorType(), svec_typed_result, 3));

    // Allocate result elements - use arena allocation
    Value* svec_result_elems_size = ctx_.builder().CreateMul(svec_n, ConstantInt::get(ctx_.int64Type(), sizeof(int64_t)));
    Value* svec_result_elems = ctx_.builder().CreateCall(mem_.getArenaAllocate(), {arena_for_svec, svec_result_elems_size});
    Value* svec_typed_result_elems = ctx_.builder().CreatePointerCast(svec_result_elems, ctx_.builder().getPtrTy());
    ctx_.builder().CreateStore(svec_typed_result_elems, ctx_.builder().CreateStructGEP(ctx_.tensorType(), svec_typed_result, 2));

    // ESH-0096: when this gradient runs NESTED inside another forward-mode
    // gradient over a vector (gradient-of-gradient), each component must be
    // returned as a DUAL carrying {value = ∂f/∂vⱼ (e2 slice), e1 = ∂²f/∂vᵢ∂vⱼ}
    // so the OUTER gradient can extract the second-order (mixed e1e2) term.
    // A plain-double tensor would drop that outer perturbation → the outer
    // gradient would see a constant and return 0. We build this parallel
    // Scheme vector of dual tagged values alongside the plain-double tensor and
    // select which to return based on the perturbation level (below).
    Value* svec_dual_result_vec = ctx_.builder().CreateCall(mem_.getArenaAllocateVectorWithHeader(),
        {arena_for_svec, svec_n});
    ctx_.builder().CreateStore(svec_n, svec_dual_result_vec);
    Value* svec_dual_result_elems8 = ctx_.builder().CreateGEP(ctx_.int8Type(), svec_dual_result_vec,
        ConstantInt::get(ctx_.int64Type(), 8));
    Value* svec_dual_result_elems = ctx_.builder().CreatePointerCast(svec_dual_result_elems8, ctx_.ptrType());

    // When this forward vector gradient runs under an outer reverse pass, the
    // mixed coefficient must be put back on that tape.  Keep a flag so the
    // level-0 return can select the vector carrying recorded AD nodes only when
    // at least one component actually depends on the published seed.
    llvm::AllocaInst* svec_mixed_recorded = nullptr;
    {
        llvm::IRBuilder<> entry_builder(&current_func->getEntryBlock(),
                                        current_func->getEntryBlock().begin());
        svec_mixed_recorded = entry_builder.CreateAlloca(ctx_.int1Type(), nullptr,
                                                          "svec_mixed_recorded");
    }
    ctx_.builder().CreateStore(ConstantInt::getFalse(ctx_.context()), svec_mixed_recorded);

    // Get arena for dual vector allocation
    Value* arena_svec = ctx_.currentArena();

    // ESH-0093: this forward-mode vector gradient participates in the runtime
    // perturbation-level protocol (ESH-0070). The active component is seeded
    // in THIS level's slot (e1 at level 0, e2 when nested), the level is
    // pushed around the call so an inner derivative/gradient seeds the NEXT
    // slot, and the extraction below reads this level's coefficient. Without
    // this, an inner `derivative` re-seeded e1 and its perturbation collided
    // with the component's (the mixed-mode composition bug: d/dp of an inner
    // dx-derivative returned e1-confused garbage).
    Value* svec_pert_level = adPertLevelLoad();
    Value* svec_lvl0 = ctx_.builder().CreateICmpEQ(svec_pert_level,
        ConstantInt::get(ctx_.int64Type(), 0));

    // Outer loop: for each dimension i, compute ∂f/∂xᵢ using forward-mode AD
    Value* svec_dim_i = ctx_.builder().CreateAlloca(ctx_.int64Type(), nullptr, "svec_dim_i");
    ctx_.builder().CreateStore(ConstantInt::get(ctx_.int64Type(), 0), svec_dim_i);

    BasicBlock* svec_dim_cond = BasicBlock::Create(ctx_.context(), "svec_dim_cond", current_func);
    BasicBlock* svec_dim_body = BasicBlock::Create(ctx_.context(), "svec_dim_body", current_func);
    BasicBlock* svec_dim_end = BasicBlock::Create(ctx_.context(), "svec_dim_end", current_func);

    ctx_.builder().CreateBr(svec_dim_cond);

    ctx_.builder().SetInsertPoint(svec_dim_cond);
    Value* svec_i = ctx_.builder().CreateLoad(ctx_.int64Type(), svec_dim_i);
    ctx_.builder().CreateCondBr(ctx_.builder().CreateICmpULT(svec_i, svec_n), svec_dim_body, svec_dim_end);

    ctx_.builder().SetInsertPoint(svec_dim_body);

    // M1 CONSOLIDATION: Allocate dual vector with header (Scheme vector of dual numbers)
    // arena_allocate_vector_with_header creates: [header(8)] + [length(8)] + [elements]
    // Header contains HEAP_SUBTYPE_VECTOR, returns pointer to length field
    Value* svec_dual_vec = ctx_.builder().CreateCall(mem_.getArenaAllocateVectorWithHeader(),
        {arena_svec, svec_n});
    ctx_.builder().CreateStore(svec_n, svec_dual_vec);
    Value* svec_dual_elems = ctx_.builder().CreateGEP(ctx_.int8Type(), svec_dual_vec, ConstantInt::get(ctx_.int64Type(), 8));
    Value* svec_dual_elems_typed = ctx_.builder().CreatePointerCast(svec_dual_elems, ctx_.ptrType());

    // Inner loop: create dual vector with tangent=1 at position i, 0 elsewhere
    Value* svec_inner_j = ctx_.builder().CreateAlloca(ctx_.int64Type(), nullptr, "svec_inner_j");
    ctx_.builder().CreateStore(ConstantInt::get(ctx_.int64Type(), 0), svec_inner_j);

    BasicBlock* svec_inner_cond = BasicBlock::Create(ctx_.context(), "svec_inner_cond", current_func);
    BasicBlock* svec_inner_body = BasicBlock::Create(ctx_.context(), "svec_inner_body", current_func);
    BasicBlock* svec_inner_end = BasicBlock::Create(ctx_.context(), "svec_inner_end", current_func);

    ctx_.builder().CreateBr(svec_inner_cond);

    ctx_.builder().SetInsertPoint(svec_inner_cond);
    Value* svec_j = ctx_.builder().CreateLoad(ctx_.int64Type(), svec_inner_j);
    ctx_.builder().CreateCondBr(ctx_.builder().CreateICmpULT(svec_j, svec_n), svec_inner_body, svec_inner_end);

    ctx_.builder().SetInsertPoint(svec_inner_body);
    // Load primal value from input
    Value* svec_in_ptr = ctx_.builder().CreateGEP(ctx_.taggedValueType(), svec_elems, svec_j);
    Value* svec_in_val = ctx_.builder().CreateLoad(ctx_.taggedValueType(), svec_in_ptr);
    // ESH-0096: preserve the incoming point's FULL jet so a nested gradient over
    // a vector keeps the OUTER perturbation. At level 0 the elements are plain
    // doubles → {p,0,0,0}; when nested (gradient-of-gradient over a vector) they
    // are duals carrying the outer tangent in e1 → {p,d1,0,0}. We seed only THIS
    // level's slot with the component tangent, keeping the other components
    // intact — the same discipline seedForwardAndPush uses for scalars.
    Value* svec_in_jet = safeUnpackDualFromTagged(svec_in_val); // {p,d1,d2,d12}
    Value* svec_primal  = dualField(ctx_, svec_in_jet, 0);
    Value* svec_in_e1   = dualField(ctx_, svec_in_jet, 1);
    Value* svec_in_e2   = dualField(ctx_, svec_in_jet, 2);
    Value* svec_in_e12  = dualField(ctx_, svec_in_jet, 3);
    // Tangent: 1.0 if j == i, else 0.0
    Value* svec_is_active = ctx_.builder().CreateICmpEQ(svec_j, svec_i);
    Value* svec_tangent = ctx_.builder().CreateSelect(svec_is_active,
        ConstantFP::get(ctx_.doubleType(), 1.0), ConstantFP::get(ctx_.doubleType(), 0.0));
    // ESH-0093: seed THIS level's slot (e1 at level 0, e2 when nested) so an
    // inner forward-mode derivative — which seeds the NEXT slot after the
    // level push below — cannot collide with the component's perturbation.
    // ESH-0096: at level 0 the e1 slot is a fresh seed; when nested keep the
    // incoming e1 (outer tangent) and put this component's tangent in e2.
    Value* svec_t_e1 = ctx_.builder().CreateSelect(svec_lvl0, svec_tangent, svec_in_e1);
    Value* svec_t_e2 = ctx_.builder().CreateSelect(svec_lvl0, svec_in_e2, svec_tangent);
    Value* svec_dual = makeDual4(ctx_, svec_primal, svec_t_e1, svec_t_e2, svec_in_e12);
    Value* svec_dual_tagged = packDualToTagged(svec_dual);
    Value* svec_dual_ptr = ctx_.builder().CreateGEP(ctx_.taggedValueType(), svec_dual_elems_typed, svec_j);
    ctx_.builder().CreateStore(svec_dual_tagged, svec_dual_ptr);
    ctx_.builder().CreateStore(ctx_.builder().CreateAdd(svec_j, ConstantInt::get(ctx_.int64Type(), 1)), svec_inner_j);
    ctx_.builder().CreateBr(svec_inner_cond);

    ctx_.builder().SetInsertPoint(svec_inner_end);

    // M1 CONSOLIDATION: Pack dual vector as HEAP_PTR (header contains HEAP_SUBTYPE_VECTOR)
    Value* svec_dual_tagged_vec = tagged_.packPtr(
        ctx_.builder().CreatePtrToInt(svec_dual_vec, ctx_.int64Type()), ESHKOL_VALUE_HEAP_PTR);

    // Call function with dual vector — dispatches through helper
    std::vector<Value*> svec_call_args;

    // MULTI-PARAMETER GRADIENT: Check function arity and unpack if needed
    // arity > 1: extract individual dual number elements as separate args
    // arity <= 1: pass whole dual vector (for vector-input functions like (lambda (v) ...))
    {
        uint64_t svec_func_arity = 0;
        // REPL hot-reload strips __rv<n> from LLVM name — see grad_func_arity note above.
        std::string key = func_ptr->getName().str();
        auto rv_pos = key.rfind("__rv");
        if (rv_pos != std::string::npos &&
            rv_pos + 4 < key.size() &&
            key.find_first_not_of("0123456789", rv_pos + 4) == std::string::npos) {
            key.erase(rv_pos);
        }
        auto svec_arity_it = function_arity_table_->find(key);
        if (svec_arity_it != function_arity_table_->end()) {
            svec_func_arity = svec_arity_it->second;
        }
        // Trust the resolved function signature over the (regeneration-fragile)
        // arity table so multi-param functions are not called with one arg.
        svec_func_arity = adResolveValueArity(func_ptr, svec_func_arity);
        if (svec_func_arity > 1) {
            // Multi-param: unpack dual vector elements as individual tagged value args
            for (uint64_t p = 0; p < svec_func_arity; p++) {
                Value* elem_ptr = ctx_.builder().CreateGEP(ctx_.taggedValueType(), svec_dual_elems_typed,
                    ConstantInt::get(ctx_.int64Type(), p));
                Value* elem = ctx_.builder().CreateLoad(ctx_.taggedValueType(), elem_ptr);
                svec_call_args.push_back(elem);
            }
        } else {
            svec_call_args.push_back(svec_dual_tagged_vec);
        }
    }

    // Resolve captures via unified helper
    resolveGradientCaptures(func_ptr, svec_call_args, "svec", op->gradient_op.function);

    // ESH-0093: push the perturbation level around the call (the callee body
    // runs one forward level deeper) and pop it right after — the same
    // discipline seedForwardAndPush/popAndExtractForward use.
    adPertLevelStore(ctx_.builder().CreateAdd(svec_pert_level,
        ConstantInt::get(ctx_.int64Type(), 1)));

    Value* svec_call_result = ctx_.builder().CreateCall(func_ptr, svec_call_args);

    adPertLevelStore(svec_pert_level);

    // CONSTANT RESULT FIX: Check if result is a dual number before unpacking
    Value* svec_result_type = tagged_.getType(svec_call_result);
    Value* svec_result_base = tagged_.getBaseType(svec_result_type);
    Value* svec_is_dual = ctx_.builder().CreateICmpEQ(svec_result_base,
        ConstantInt::get(ctx_.int8Type(), ESHKOL_VALUE_DUAL_NUMBER));

    BasicBlock* svec_dual_bb = BasicBlock::Create(ctx_.context(), "grad_svec_dual", current_func);
    BasicBlock* svec_const_bb = BasicBlock::Create(ctx_.context(), "grad_svec_const", current_func);
    BasicBlock* svec_merge_bb = BasicBlock::Create(ctx_.context(), "grad_svec_merge", current_func);

    ctx_.builder().CreateCondBr(svec_is_dual, svec_dual_bb, svec_const_bb);

    // Dual path: extract THIS level's coefficient (e1 at level 0, e2 nested).
    // ESH-0093: when the body contained an inner derivative, its
    // popAndExtractForward already returned the e2-slice {a2, a12} as a dual,
    // whose e1 coefficient is the mixed d/d(component) term — so the plain
    // field-1 read at level 0 composes correctly with inner forward passes.
    ctx_.builder().SetInsertPoint(svec_dual_bb);
    Value* svec_result_dual = unpackDualFromTagged(svec_call_result);
    Value* svec_dual_deriv = ctx_.builder().CreateSelect(svec_lvl0,
        dualField(ctx_, svec_result_dual, 1), dualField(ctx_, svec_result_dual, 2));
    // ESH-0096: the mixed e1e2 coefficient (a12) is the 2nd-order term
    // ∂²f/∂vᵢ∂vⱼ carried through when nested; used only by an outer gradient.
    Value* svec_dual_mixed = dualField(ctx_, svec_result_dual, 3);
    // The reverse seed companion uses the independent ep dimension.  Its
    // e1·ep coefficient is field 5 in the 8-jet and is the mixed partial that
    // must be recorded on an enclosing reverse tape.
    Value* svec_dual_reverse_mixed = dualField(ctx_, svec_result_dual, 5);
    ctx_.builder().CreateBr(svec_merge_bb);
    BasicBlock* svec_dual_exit = ctx_.builder().GetInsertBlock();

    // Constant path: derivative is 0.0
    ctx_.builder().SetInsertPoint(svec_const_bb);
    Value* svec_zero_deriv = ConstantFP::get(ctx_.doubleType(), 0.0);
    ctx_.builder().CreateBr(svec_merge_bb);
    BasicBlock* svec_const_exit = ctx_.builder().GetInsertBlock();

    // Merge paths
    ctx_.builder().SetInsertPoint(svec_merge_bb);
    PHINode* svec_deriv = ctx_.builder().CreatePHI(ctx_.doubleType(), 2, "grad_svec_deriv");
    svec_deriv->addIncoming(svec_dual_deriv, svec_dual_exit);
    svec_deriv->addIncoming(svec_zero_deriv, svec_const_exit);
    PHINode* svec_mixed = ctx_.builder().CreatePHI(ctx_.doubleType(), 2, "grad_svec_mixed");
    svec_mixed->addIncoming(svec_dual_mixed, svec_dual_exit);
    svec_mixed->addIncoming(svec_zero_deriv, svec_const_exit);
    PHINode* svec_reverse_mixed = ctx_.builder().CreatePHI(ctx_.doubleType(), 2,
        "grad_svec_reverse_mixed");
    svec_reverse_mixed->addIncoming(svec_dual_reverse_mixed, svec_dual_exit);
    svec_reverse_mixed->addIncoming(svec_zero_deriv, svec_const_exit);

    // Store derivative in result tensor (plain double — the level-0 result)
    Value* svec_result_ptr = ctx_.builder().CreateGEP(ctx_.int64Type(), svec_typed_result_elems, svec_i);
    Value* svec_deriv_bits = ctx_.builder().CreateBitCast(svec_deriv, ctx_.int64Type());
    ctx_.builder().CreateStore(svec_deriv_bits, svec_result_ptr);

    // ESH-0096: also store the {deriv, mixed} dual into the parallel Scheme
    // vector so a NESTED gradient-of-gradient can carry the 2nd-order term out.
    Value* svec_zero_c = ConstantFP::get(ctx_.doubleType(), 0.0);
    Value* svec_comp_dual = makeDual4(ctx_, svec_deriv, svec_mixed, svec_zero_c, svec_zero_c);
    Value* svec_comp_dual_tagged = packDualToTagged(svec_comp_dual);

    // Reverse-over-forward composition uses the same exact local
    // linearisation as scalar derivative extraction.  A null result means
    // there is no live outer seed or this component has zero dependence, so
    // retain the ordinary dual representation for that component.
    llvm::FunctionCallee svec_mixed_record = ctx_.module().getOrInsertFunction(
        "eshkol_ad_mixed_record",
        llvm::FunctionType::get(ctx_.ptrType(),
            {ctx_.ptrType(), ctx_.ptrType(), ctx_.doubleType(), ctx_.doubleType()}, false));
    // The svec gradient itself owns an inner tape while it is executing.  If
    // an enclosing reverse pass is live, the mixed result belongs on that
    // enclosing tape and must use its published seed; recording on the inner
    // tape disconnects the outer dependency and reads back as zero.
    llvm::FunctionCallee svec_outer_tape_fn = ctx_.module().getOrInsertFunction(
        "eshkol_ad_outer_tape",
        llvm::FunctionType::get(ctx_.ptrType(), {}, false));
    llvm::FunctionCallee svec_outer_seed_fn = ctx_.module().getOrInsertFunction(
        "eshkol_ad_outer_seed",
        llvm::FunctionType::get(ctx_.ptrType(), {}, false));
    llvm::FunctionCallee svec_seed_swap = ctx_.module().getOrInsertFunction(
        "eshkol_ad_seed_swap",
        llvm::FunctionType::get(ctx_.ptrType(), {ctx_.ptrType()}, false));
    Value* svec_tape = ctx_.builder().CreateCall(svec_outer_tape_fn, {});
    Value* svec_outer_seed = ctx_.builder().CreateCall(svec_outer_seed_fn, {});
    Value* svec_saved_seed = ctx_.builder().CreateCall(svec_seed_swap, {svec_outer_seed});
    Value* svec_reverse_live = ctx_.builder().CreateICmpNE(svec_tape,
        llvm::ConstantPointerNull::get(ctx_.ptrType()));
    Value* svec_record_dseed = ctx_.builder().CreateSelect(
        svec_reverse_live, svec_reverse_mixed, svec_mixed);
    Value* svec_mixed_node = ctx_.builder().CreateCall(svec_mixed_record,
        {getArenaPtr(), svec_tape, svec_deriv, svec_record_dseed});
    ctx_.builder().CreateCall(svec_seed_swap, {svec_saved_seed});
    Value* svec_node_ok = ctx_.builder().CreateICmpNE(svec_mixed_node,
        llvm::ConstantPointerNull::get(ctx_.ptrType()));
    Value* svec_mixed_tagged = tagged_.packCallable(svec_mixed_node);
    Value* svec_component_tagged = ctx_.builder().CreateSelect(
        svec_node_ok, svec_mixed_tagged, svec_comp_dual_tagged,
        "svec_mixed_component");
    Value* svec_recorded_before = ctx_.builder().CreateLoad(ctx_.int1Type(), svec_mixed_recorded);
    ctx_.builder().CreateStore(ctx_.builder().CreateOr(svec_recorded_before, svec_node_ok),
                               svec_mixed_recorded);
    Value* svec_dual_res_ptr = ctx_.builder().CreateGEP(ctx_.taggedValueType(),
        svec_dual_result_elems, svec_i);
    ctx_.builder().CreateStore(svec_component_tagged, svec_dual_res_ptr);

    ctx_.builder().CreateStore(ctx_.builder().CreateAdd(svec_i, ConstantInt::get(ctx_.int64Type(), 1)), svec_dim_i);
    ctx_.builder().CreateBr(svec_dim_cond);

    ctx_.builder().SetInsertPoint(svec_dim_end);
    // Return result tensor (level 0) or the dual-carrying Scheme vector (nested).
    // ESH-0096: at level 0 (outer gradient / top-level call) return the plain
    // double tensor — the historical representation every consumer expects.
    // When nested inside another forward-mode gradient, return the Scheme vector
    // of {∂f/∂vⱼ, ∂²f/∂vᵢ∂vⱼ} duals so the outer gradient can differentiate it.
    Value* svec_result_int = ctx_.builder().CreatePtrToInt(svec_typed_result, ctx_.int64Type());
    Value* svec_dual_vec_int = ctx_.builder().CreatePtrToInt(svec_dual_result_vec, ctx_.int64Type());
    // Select the pointer BEFORE packing (avoid a select over the tagged struct).
    Value* svec_has_mixed = ctx_.builder().CreateLoad(ctx_.int1Type(), svec_mixed_recorded);
    Value* svec_use_dual = ctx_.builder().CreateOr(
        ctx_.builder().CreateNot(svec_lvl0), svec_has_mixed);
    Value* svec_chosen_int = ctx_.builder().CreateSelect(svec_use_dual,
        svec_dual_vec_int, svec_result_int);
    Value* scheme_vector_tagged = tagged_.packPtr(svec_chosen_int, ESHKOL_VALUE_HEAP_PTR);
    ctx_.builder().CreateBr(grad_done);  // Skip reverse-mode AD, go directly to done
    BasicBlock* scheme_vector_exit = ctx_.builder().GetInsertBlock();

    // ESH-0235 VEC→TENSOR BRIDGE: a (vector …)-constructed point feeding a
    // single-arg tensor-op function is converted to a 1-D tensor here and fed
    // into the reverse-mode `vector_input` seeding via the merge PHI, so it is
    // taped identically to a #(…)/(tensor …) point (each element becomes an AD
    // variable). Reads the Scheme vector layout [len(8)][tagged elems] and
    // writes a plain-double tensor [dims|ndim=1|elems|total].
    ctx_.builder().SetInsertPoint(grad_vec_to_tensor);
    // ADR-0057: a Scheme-vector/list point routed onto the reverse-mode tensor
    // tape (grad_vec_point_reverse) cannot nest under a live outer reverse
    // tape — its inner f64 adjoints would silently erase the outer dependency,
    // identical to a HEAP_SUBTYPE_TENSOR point. When the enclosing outermost
    // reverse pass armed its forward-column retry, defer and return a zero
    // placeholder so the outer pass retries via forward columns.
    {
        Value* v2t_outer_tape = ctx_.builder().CreateLoad(ctx_.ptrType(), ctx_.currentAdTape());
        Value* v2t_has_outer = ctx_.builder().CreateICmpNE(
            v2t_outer_tape, ConstantPointerNull::get(ctx_.ptrType()));
        BasicBlock* v2t_nested_check = BasicBlock::Create(ctx_.context(), "v2t_nested_check", current_func);
        BasicBlock* v2t_defer = BasicBlock::Create(ctx_.context(), "v2t_defer_to_fwd_cols", current_func);
        BasicBlock* v2t_refuse = BasicBlock::Create(ctx_.context(), "v2t_refuse_nested_rev", current_func);
        BasicBlock* v2t_proceed = BasicBlock::Create(ctx_.context(), "v2t_proceed", current_func);
        ctx_.builder().CreateCondBr(v2t_has_outer, v2t_nested_check, v2t_proceed);

        ctx_.builder().SetInsertPoint(v2t_nested_check);
        Value* v2t_armed = ctx_.builder().CreateICmpNE(
            ctx_.builder().CreateCall(ctx_.module().getOrInsertFunction("eshkol_ad_retry_armed",
                FunctionType::get(ctx_.int32Type(), {}, false)), {}),
            ConstantInt::get(ctx_.int32Type(), 0));
        ctx_.builder().CreateCondBr(v2t_armed, v2t_defer, v2t_refuse);

        ctx_.builder().SetInsertPoint(v2t_defer);
        {
            ctx_.builder().CreateCall(ctx_.module().getOrInsertFunction(
                "eshkol_ad_defer_to_forward_columns", FunctionType::get(ctx_.voidType(), {}, false)), {});
            AllocaInst* defer_pt;
            AllocaInst* defer_out;
            {
                IRBuilder<> eb(&current_func->getEntryBlock(), current_func->getEntryBlock().begin());
                defer_pt = eb.CreateAlloca(ctx_.taggedValueType(), nullptr, "v2t_defer_point");
                defer_out = eb.CreateAlloca(ctx_.taggedValueType(), nullptr, "v2t_defer_result");
            }
            ctx_.builder().CreateStore(vector_val, defer_pt);
            ctx_.builder().CreateCall(ctx_.module().getOrInsertFunction("eshkol_ad_zero_gradient",
                FunctionType::get(ctx_.voidType(), {ctx_.ptrType(), ctx_.ptrType(), ctx_.ptrType()}, false)),
                {getArenaPtr(), defer_pt, defer_out});
            ctx_.builder().CreateStore(ctx_.builder().CreateLoad(ctx_.taggedValueType(), defer_out),
                                       grad_result_slot);
            ctx_.builder().CreateBr(grad_unified_exit);
        }

        ctx_.builder().SetInsertPoint(v2t_refuse);
        ctx_.builder().CreateCall(ctx_.module().getOrInsertFunction(
            "eshkol_ad_refuse_perturbed_operand",
            FunctionType::get(ctx_.voidType(), {ctx_.ptrType()}, false)),
            {ctx_.builder().CreateGlobalString("reverse arithmetic")});
        ctx_.builder().CreateUnreachable();

        ctx_.builder().SetInsertPoint(v2t_proceed);
    }
    // Read the EFFECTIVE Scheme vector (a (vector …) point stored unchanged, or
    // a (list …) point converted by grad_list_to_svec) so both reach the same
    // reverse-mode seeding.
    Value* v2t_eff = ctx_.builder().CreateLoad(ctx_.taggedValueType(), svec_input_ptr);
    Value* v2t_svec_ptr = tagged_.unpackPtr(v2t_eff);
    Value* v2t_n = ctx_.builder().CreateLoad(ctx_.int64Type(), v2t_svec_ptr);
    Value* v2t_elems_base = ctx_.builder().CreateGEP(ctx_.int8Type(), v2t_svec_ptr, ConstantInt::get(ctx_.int64Type(), 8));
    Value* v2t_elems = ctx_.builder().CreatePointerCast(v2t_elems_base, ctx_.ptrType());

    Value* v2t_tensor = ctx_.builder().CreateCall(mem_.getArenaAllocateTensorWithHeader(), {arena_ptr});
    Value* v2t_dims_ptr = ctx_.builder().CreateCall(mem_.getArenaAllocate(), {arena_ptr, ConstantInt::get(ctx_.int64Type(), sizeof(uint64_t))});
    Value* v2t_typed_dims = ctx_.builder().CreatePointerCast(v2t_dims_ptr, ctx_.builder().getPtrTy());
    ctx_.builder().CreateStore(v2t_n, v2t_typed_dims);
    ctx_.builder().CreateStore(v2t_typed_dims, ctx_.builder().CreateStructGEP(ctx_.tensorType(), v2t_tensor, 0));
    ctx_.builder().CreateStore(ConstantInt::get(ctx_.int64Type(), 1), ctx_.builder().CreateStructGEP(ctx_.tensorType(), v2t_tensor, 1));
    ctx_.builder().CreateStore(v2t_n, ctx_.builder().CreateStructGEP(ctx_.tensorType(), v2t_tensor, 3));

    Value* v2t_elems_size = ctx_.builder().CreateMul(v2t_n, ConstantInt::get(ctx_.int64Type(), sizeof(double)));
    Value* v2t_dst_ptr = ctx_.builder().CreateCall(mem_.getArenaAllocate(), {arena_ptr, v2t_elems_size});
    Value* v2t_dst = ctx_.builder().CreatePointerCast(v2t_dst_ptr, ctx_.builder().getPtrTy());
    ctx_.builder().CreateStore(v2t_dst, ctx_.builder().CreateStructGEP(ctx_.tensorType(), v2t_tensor, 2));

    Value* v2t_i = ctx_.builder().CreateAlloca(ctx_.int64Type(), nullptr, "v2t_i");
    ctx_.builder().CreateStore(ConstantInt::get(ctx_.int64Type(), 0), v2t_i);
    BasicBlock* v2t_cond = BasicBlock::Create(ctx_.context(), "v2t_cond", current_func);
    BasicBlock* v2t_body = BasicBlock::Create(ctx_.context(), "v2t_body", current_func);
    BasicBlock* v2t_end = BasicBlock::Create(ctx_.context(), "v2t_end", current_func);
    ctx_.builder().CreateBr(v2t_cond);
    ctx_.builder().SetInsertPoint(v2t_cond);
    Value* v2t_idx = ctx_.builder().CreateLoad(ctx_.int64Type(), v2t_i);
    ctx_.builder().CreateCondBr(ctx_.builder().CreateICmpULT(v2t_idx, v2t_n), v2t_body, v2t_end);
    ctx_.builder().SetInsertPoint(v2t_body);
    Value* v2t_src_ptr = ctx_.builder().CreateGEP(ctx_.taggedValueType(), v2t_elems, v2t_idx);
    Value* v2t_src_val = ctx_.builder().CreateLoad(ctx_.taggedValueType(), v2t_src_ptr);
    Value* v2t_dbl = adPointToDouble(v2t_src_val, "gradient");   // ESH-0393
    Value* v2t_bits = ctx_.builder().CreateBitCast(v2t_dbl, ctx_.int64Type());
    Value* v2t_dst_slot = ctx_.builder().CreateGEP(ctx_.int64Type(), v2t_dst, v2t_idx);
    ctx_.builder().CreateStore(v2t_bits, v2t_dst_slot);
    ctx_.builder().CreateStore(ctx_.builder().CreateAdd(v2t_idx, ConstantInt::get(ctx_.int64Type(), 1)), v2t_i);
    ctx_.builder().CreateBr(v2t_cond);
    ctx_.builder().SetInsertPoint(v2t_end);
    Value* v2t_tensor_int = ctx_.builder().CreatePtrToInt(v2t_tensor, ctx_.int64Type());
    Value* v2t_tensor_tagged = tagged_.packPtr(v2t_tensor_int, ESHKOL_VALUE_HEAP_PTR);
    ctx_.builder().CreateBr(grad_merge_input);
    BasicBlock* grad_vec_to_tensor_exit = ctx_.builder().GetInsertBlock();

    // VECTOR INPUT: Use original vector as-is (existing behavior - tensor format)
    ctx_.builder().SetInsertPoint(vector_input);
    ctx_.builder().CreateBr(grad_merge_input);
    BasicBlock* vector_input_exit = ctx_.builder().GetInsertBlock();

    // MERGE: PHI node selects AD node promoted, scalar promoted, or original tensor
    // NOTE: Scheme vector path now uses forward-mode AD and branches directly to grad_done
    ctx_.builder().SetInsertPoint(grad_merge_input);
    PHINode* actual_input = ctx_.builder().CreatePHI(ctx_.taggedValueType(), 4, "gradient_input");
    actual_input->addIncoming(ad_promoted_tagged, ad_node_exit);  // Nested gradient path
    actual_input->addIncoming(promoted_vector_tagged, scalar_input_exit);
    actual_input->addIncoming(vector_val, vector_input_exit);
    actual_input->addIncoming(v2t_tensor_tagged, grad_vec_to_tensor_exit);  // ESH-0235: (vector …) point

    PHINode* input_was_scalar_promoted = ctx_.builder().CreatePHI(ctx_.int1Type(), 4, "gradient_input_was_scalar");
    input_was_scalar_promoted->addIncoming(ConstantInt::get(ctx_.int1Type(), 1), ad_node_exit);
    input_was_scalar_promoted->addIncoming(ConstantInt::get(ctx_.int1Type(), 1), scalar_input_exit);
    input_was_scalar_promoted->addIncoming(ConstantInt::get(ctx_.int1Type(), 0), vector_input_exit);
    input_was_scalar_promoted->addIncoming(ConstantInt::get(ctx_.int1Type(), 0), grad_vec_to_tensor_exit);
    
    // Continue with gradient computation using merged input (guaranteed to be tensor!)
    Value* vector_ptr_int = tagged_.unpackInt64(actual_input);
    // Note: arena_ptr already defined at function start


    // Convert int64 pointer to typed tensor pointer
    Value* vector_ptr = ctx_.builder().CreateIntToPtr(vector_ptr_int, ctx_.builder().getPtrTy());

    // Extract ALL tensor properties (MUST access all fields correctly)
    Value* dims_field_ptr = ctx_.builder().CreateStructGEP(ctx_.tensorType(), vector_ptr, 0);
    Value* dims_ptr = ctx_.builder().CreateLoad(PointerType::getUnqual(ctx_.context()), dims_field_ptr);
    Value* typed_dims_ptr = ctx_.builder().CreatePointerCast(dims_ptr, ctx_.builder().getPtrTy());

    Value* num_dims_field_ptr = ctx_.builder().CreateStructGEP(ctx_.tensorType(), vector_ptr, 1);
    Value* input_num_dims = ctx_.builder().CreateLoad(ctx_.int64Type(), num_dims_field_ptr);

    Value* elements_field_ptr = ctx_.builder().CreateStructGEP(ctx_.tensorType(), vector_ptr, 2);
    Value* elements_ptr = ctx_.builder().CreateLoad(PointerType::getUnqual(ctx_.context()), elements_field_ptr);
    Value* typed_elements_ptr = ctx_.builder().CreatePointerCast(elements_ptr, ctx_.builder().getPtrTy());

    // Differentiate one scalar component per tensor element, not just dims[0].
    // The AD tensor passed to the user function still keeps the original shape.
    Value* total_elements_field_ptr = ctx_.builder().CreateStructGEP(ctx_.tensorType(), vector_ptr, 3);
    Value* n = ctx_.builder().CreateLoad(ctx_.int64Type(), total_elements_field_ptr);
    
    // VALIDATION: Check dimension > 0 (scalars already promoted to tensors, so type check not needed)
    Value* n_is_positive = ctx_.builder().CreateICmpUGT(n, ConstantInt::get(ctx_.int64Type(), 0));
    
    BasicBlock* dim_valid = BasicBlock::Create(ctx_.context(), "grad_dim_valid", current_func);
    BasicBlock* dim_invalid = BasicBlock::Create(ctx_.context(), "grad_dim_invalid", current_func);
    // grad_done already created earlier for scheme_vector_input forward-mode path

    // CRITICAL FIX: Create empty tensor BEFORE branching (for PHI node dominance)
    // This ensures null_tagged_grad is available in all paths
    // Allocate empty tensor via arena (OALR compliant - no malloc)
    Value* typed_empty_tensor = ctx_.builder().CreateCall(mem_.getArenaAllocateTensorWithHeader(), {arena_ptr});

    // Set dimensions array (size 1, value 0)
    Value* empty_dims_size = ConstantInt::get(ctx_.int64Type(), sizeof(uint64_t));
    Value* empty_dims_ptr = ctx_.builder().CreateCall(mem_.getArenaAllocate(), {arena_ptr, empty_dims_size});
    Value* typed_empty_dims = ctx_.builder().CreatePointerCast(empty_dims_ptr, ctx_.builder().getPtrTy());
    ctx_.builder().CreateStore(ConstantInt::get(ctx_.int64Type(), 0), typed_empty_dims);

    ctx_.builder().CreateStore(typed_empty_dims,
        ctx_.builder().CreateStructGEP(ctx_.tensorType(), typed_empty_tensor, 0));
    ctx_.builder().CreateStore(ConstantInt::get(ctx_.int64Type(), 1),
        ctx_.builder().CreateStructGEP(ctx_.tensorType(), typed_empty_tensor, 1));
    ctx_.builder().CreateStore(ConstantInt::get(ctx_.int64Type(), 0),
        ctx_.builder().CreateStructGEP(ctx_.tensorType(), typed_empty_tensor, 3));

    // Empty elements array
    Value* empty_elems_size = ConstantInt::get(ctx_.int64Type(), sizeof(double));
    Value* empty_elems_ptr = ctx_.builder().CreateCall(mem_.getArenaAllocate(), {arena_ptr, empty_elems_size});
    Value* typed_empty_elems = ctx_.builder().CreatePointerCast(empty_elems_ptr, ctx_.builder().getPtrTy());
    ctx_.builder().CreateStore(typed_empty_elems,
        ctx_.builder().CreateStructGEP(ctx_.tensorType(), typed_empty_tensor, 2));
    
    // Pack as tagged_value (TENSOR_PTR type) - available in all paths
    Value* empty_tensor_int = ctx_.builder().CreatePtrToInt(typed_empty_tensor, ctx_.int64Type());
    Value* null_tagged_grad = tagged_.packPtr(empty_tensor_int, ESHKOL_VALUE_HEAP_PTR);
    
    ctx_.builder().CreateCondBr(n_is_positive, dim_valid, dim_invalid);
    
    // Invalid input: return empty tensor
    ctx_.builder().SetInsertPoint(dim_invalid);
    eshkol_debug("Gradient: invalid input tensor (dimension must be > 0)");
    ctx_.builder().CreateBr(grad_done);
    
    // Valid dimension: compute gradient
    ctx_.builder().SetInsertPoint(dim_valid);
    
    // Allocate result gradient vector via arena (OALR compliant - no malloc)
    Value* typed_result_tensor_ptr = ctx_.builder().CreateCall(mem_.getArenaAllocateTensorWithHeader(), {arena_ptr});

    // Set result tensor dimension (1D vector of size n)
    Value* result_dims_size = ConstantInt::get(ctx_.int64Type(), sizeof(uint64_t));
    Value* result_dims_ptr = ctx_.builder().CreateCall(mem_.getArenaAllocate(), {arena_ptr, result_dims_size});
    Value* typed_result_dims_ptr = ctx_.builder().CreatePointerCast(result_dims_ptr, ctx_.builder().getPtrTy());
    ctx_.builder().CreateStore(n, typed_result_dims_ptr);

    // Store dimension in result tensor
    Value* result_dims_field_ptr = ctx_.builder().CreateStructGEP(ctx_.tensorType(), typed_result_tensor_ptr, 0);
    ctx_.builder().CreateStore(typed_result_dims_ptr, result_dims_field_ptr);

    // Store num_dimensions = 1
    Value* result_num_dims_field_ptr = ctx_.builder().CreateStructGEP(ctx_.tensorType(), typed_result_tensor_ptr, 1);
    ctx_.builder().CreateStore(ConstantInt::get(ctx_.int64Type(), 1), result_num_dims_field_ptr);

    // Store total_elements = n
    Value* result_total_field_ptr = ctx_.builder().CreateStructGEP(ctx_.tensorType(), typed_result_tensor_ptr, 3);
    ctx_.builder().CreateStore(n, result_total_field_ptr);

    // Allocate result elements array (n doubles for partial derivatives)
    Value* result_elements_size = ctx_.builder().CreateMul(n,
        ConstantInt::get(ctx_.int64Type(), sizeof(double)));
    Value* result_elements_ptr = ctx_.builder().CreateCall(mem_.getArenaAllocate(), {arena_ptr, result_elements_size});
    Value* typed_result_elements_ptr = ctx_.builder().CreatePointerCast(result_elements_ptr, ctx_.builder().getPtrTy());
    
    // Store elements pointer in result tensor
    Value* result_elements_field_ptr = ctx_.builder().CreateStructGEP(ctx_.tensorType(), typed_result_tensor_ptr, 2);
    ctx_.builder().CreateStore(typed_result_elements_ptr, result_elements_field_ptr);
    llvm::AllocaInst* scalar_gradient_tagged_slot;
    llvm::AllocaInst* gradient_point_tagged_slot;
    {
        llvm::IRBuilder<> entry_builder(&current_func->getEntryBlock(),
                                        current_func->getEntryBlock().begin());
        scalar_gradient_tagged_slot = entry_builder.CreateAlloca(
            ctx_.taggedValueType(), nullptr, "gradient_scalar_tagged");
        gradient_point_tagged_slot = entry_builder.CreateAlloca(
            ctx_.taggedValueType(), nullptr, "gradient_point_tagged");
    }
    ctx_.builder().CreateStore(tagged_.packDouble(
        ConstantFP::get(ctx_.doubleType(), 0.0)), scalar_gradient_tagged_slot);
    ctx_.builder().CreateStore(vector_val, gradient_point_tagged_slot);
    
    // ===== MAIN GRADIENT COMPUTATION LOOP =====
    // For each component i from 0 to n-1, compute ∂f/∂xᵢ
    
    BasicBlock* grad_loop_cond = BasicBlock::Create(ctx_.context(), "grad_loop_cond", current_func);
    BasicBlock* grad_loop_body = BasicBlock::Create(ctx_.context(), "grad_loop_body", current_func);
    BasicBlock* grad_loop_exit = BasicBlock::Create(ctx_.context(), "grad_loop_exit", current_func);
    
    // Allocate loop counter
    Value* component_idx = ctx_.builder().CreateAlloca(ctx_.int64Type(), nullptr, "component_idx");
    ctx_.builder().CreateStore(ConstantInt::get(ctx_.int64Type(), 0), component_idx);
    
    ctx_.builder().CreateBr(grad_loop_cond);
    
    // Loop condition: i < n
    ctx_.builder().SetInsertPoint(grad_loop_cond);
    Value* i = ctx_.builder().CreateLoad(ctx_.int64Type(), component_idx);
    Value* i_less_n = ctx_.builder().CreateICmpULT(i, n);
    ctx_.builder().CreateCondBr(i_less_n, grad_loop_body, grad_loop_exit);
    
    // Loop body: Compute ∂f/∂xᵢ using reverse-mode AD
    ctx_.builder().SetInsertPoint(grad_loop_body);

    // Step 1: Create tape for this partial derivative (arena_ptr defined at function start)
    Value* tape_capacity = ConstantInt::get(ctx_.int64Type(), 1024);
    Value* partial_tape = ctx_.builder().CreateCall(mem_.getArenaAllocateTape(),
        {arena_ptr, tape_capacity});
    Value* partial_tape_arena = ctx_.builder().CreateCall(mem_.getArenaTapeOwner(),
        {partial_tape});
    
    // Store tape as current (required by recordADNode* functions)
    Value* saved_tape = current_tape_ptr_;
    current_tape_ptr_ = partial_tape;
    
    // Step 2: Create n AD variable nodes (one per vector component)
    // Allocate array to hold variable node pointers via arena (OALR compliant - no malloc)
    Value* var_nodes_array_size = ctx_.builder().CreateMul(n,
        ConstantInt::get(ctx_.int64Type(), sizeof(void*)));
    Value* var_nodes_array = ctx_.builder().CreateCall(mem_.getArenaAllocate(), {partial_tape_arena, var_nodes_array_size});
    Value* typed_var_nodes = ctx_.builder().CreatePointerCast(var_nodes_array, ctx_.builder().getPtrTy());
    
    // Loop to create and initialize variable nodes
    BasicBlock* init_vars_cond = BasicBlock::Create(ctx_.context(), "init_vars_cond", current_func);
    BasicBlock* init_vars_body = BasicBlock::Create(ctx_.context(), "init_vars_body", current_func);
    BasicBlock* init_vars_exit = BasicBlock::Create(ctx_.context(), "init_vars_exit", current_func);
    
    Value* init_idx = ctx_.builder().CreateAlloca(ctx_.int64Type(), nullptr, "init_idx");
    ctx_.builder().CreateStore(ConstantInt::get(ctx_.int64Type(), 0), init_idx);
    ctx_.builder().CreateBr(init_vars_cond);
    
    ctx_.builder().SetInsertPoint(init_vars_cond);
    Value* j = ctx_.builder().CreateLoad(ctx_.int64Type(), init_idx);
    Value* j_less_n = ctx_.builder().CreateICmpULT(j, n);
    ctx_.builder().CreateCondBr(j_less_n, init_vars_body, init_vars_exit);
    
    ctx_.builder().SetInsertPoint(init_vars_body);

    // CRITICAL FIX: Tensor elements are stored as int64, load as int64 then convert to double
    Value* elem_ptr = ctx_.builder().CreateGEP(ctx_.int64Type(),
        typed_elements_ptr, j);
    Value* elem_val_int64 = ctx_.builder().CreateLoad(ctx_.int64Type(), elem_ptr);

    // NESTED GRADIENT FIX: Check if element might be an AD node pointer (from outer gradient)
    // Don't check tape depth - the element itself tells us if it's an AD node
    // When a gradient's input contains an AD node, we detect it and set up double backward
    BasicBlock* check_ad_ptr = BasicBlock::Create(ctx_.context(), "check_ad_ptr", current_func);
    BasicBlock* is_regular_double = BasicBlock::Create(ctx_.context(), "is_regular_double", current_func);
    BasicBlock* merge_elem = BasicBlock::Create(ctx_.context(), "merge_elem", current_func);

    // Check if the value could be a pointer (in valid heap address range)
    // On 64-bit systems:
    // - Heap pointers are typically 0x100000000 to 0x00007FFFFFFFFFFF (small as int64)
    // - Normal doubles like 2.0 = 0x4000000000000000, 12.0 = 0x4028... (LARGE as int64)
    // So a potential pointer is: non-zero AND less than typical double values
    // Use threshold 0x0001000000000000 (~281 trillion) - catches all user space addresses
    // but excludes normal positive doubles (which are >= 0x3FF0000000000000 for >= 1.0)
    Value* not_zero = ctx_.builder().CreateICmpNE(elem_val_int64,
        ConstantInt::get(ctx_.int64Type(), 0));
    Value* in_ptr_range = ctx_.builder().CreateICmpULT(elem_val_int64,
        ConstantInt::get(ctx_.int64Type(), 0x0001000000000000ULL));
    Value* could_be_ptr = ctx_.builder().CreateAnd(not_zero, in_ptr_range);
    ctx_.builder().CreateCondBr(could_be_ptr, check_ad_ptr, is_regular_double);

    // CHECK AD POINTER: validate it really is a live AD node before touching it.
    //
    // This used to IntToPtr the element and load node->type directly, guarded
    // only by the range test above. That inverts the dependency: the load is
    // what decides whether the address is valid, so a non-pointer in range
    // faults. Every SUBNORMAL double is such a non-pointer — zero exponent
    // field, bit pattern below the ceiling — so a differentiation point holding
    // e.g. 1e-309 (bits 0x0000b8157268fdaf) SIGSEGV'd at its own value.
    // eshkol_ad_node_probe establishes arena residency first and only then reads
    // the tag, so a double's bit pattern is rejected without any load through it.
    ctx_.builder().SetInsertPoint(check_ad_ptr);
    Value* ad_ptr_candidate = ctx_.builder().CreateIntToPtr(elem_val_int64, PointerType::getUnqual(ctx_.context()));
    // A variable node carries type AD_NODE_VARIABLE (1); that is what an outer
    // gradient leaves in its input tensor's element slots.
    Value* is_ad_var = emitAdNodeProbe(elem_val_int64, 1);

    BasicBlock* not_ad_node = BasicBlock::Create(ctx_.context(), "not_ad_node", current_func);
    BasicBlock* use_existing_ad = BasicBlock::Create(ctx_.context(), "use_existing_ad", current_func);
    ctx_.builder().CreateCondBr(is_ad_var, use_existing_ad, not_ad_node);

    // USE EXISTING AD NODE: This element is an AD node from outer gradient
    // CRITICAL FIX: Do NOT reuse the outer AD node directly!
    // The inner backward would write to its gradient field, contaminating it.
    // Instead, create a new AD variable with the same value and record the outer node.
    ctx_.builder().SetInsertPoint(use_existing_ad);
    Value* detected_outer_node = ad_ptr_candidate;
    // Store outer AD node for double backward connection
    ctx_.builder().CreateStore(detected_outer_node, ctx_.outerAdNodeStorage());
    // Extract the VALUE from outer AD node and create NEW variable for inner gradient
    Value* detected_outer_val_ptr = ctx_.builder().CreateStructGEP(ctx_.adNodeType(), detected_outer_node, 1);
    Value* detected_outer_val = ctx_.builder().CreateLoad(ctx_.doubleType(), detected_outer_val_ptr);
    Value* new_inner_var = createADVariableInArena(detected_outer_val, partial_tape_arena);
    ctx_.builder().CreateBr(merge_elem);
    BasicBlock* use_ad_exit = ctx_.builder().GetInsertBlock();

    // NOT AN AD NODE: Treat as double
    ctx_.builder().SetInsertPoint(not_ad_node);
    Value* elem_as_double2 = ctx_.builder().CreateBitCast(elem_val_int64, ctx_.doubleType());
    Value* new_var_node2 = createADVariableInArena(elem_as_double2, partial_tape_arena);
    ctx_.builder().CreateCall(ctx_.module().getOrInsertFunction(
        "eshkol_ad_node_set_exact_value",
        FunctionType::get(ctx_.voidType(),
            {ctx_.ptrType(), ctx_.ptrType(), ctx_.ptrType()}, false)),
        {arena_ptr, new_var_node2, gradient_point_tagged_slot});
    ctx_.builder().CreateBr(merge_elem);
    BasicBlock* not_ad_exit = ctx_.builder().GetInsertBlock();

    // REGULAR DOUBLE: Normal case - just treat as double
    ctx_.builder().SetInsertPoint(is_regular_double);
    Value* elem_val = ctx_.builder().CreateBitCast(elem_val_int64, ctx_.doubleType());
    Value* new_var_node = createADVariableInArena(elem_val, partial_tape_arena);
    ctx_.builder().CreateCall(ctx_.module().getOrInsertFunction(
        "eshkol_ad_node_set_exact_value",
        FunctionType::get(ctx_.voidType(),
            {ctx_.ptrType(), ctx_.ptrType(), ctx_.ptrType()}, false)),
        {arena_ptr, new_var_node, gradient_point_tagged_slot});
    ctx_.builder().CreateBr(merge_elem);
    BasicBlock* regular_double_exit = ctx_.builder().GetInsertBlock();

    // MERGE: PHI to select the right AD node
    ctx_.builder().SetInsertPoint(merge_elem);
    PHINode* var_node = ctx_.builder().CreatePHI(PointerType::getUnqual(ctx_.context()), 3, "var_node_phi");
    var_node->addIncoming(new_inner_var, use_ad_exit);
    var_node->addIncoming(new_var_node2, not_ad_exit);
    var_node->addIncoming(new_var_node, regular_double_exit);
    
    // Store node pointer in array
    Value* node_slot = ctx_.builder().CreateGEP(PointerType::getUnqual(ctx_.context()),
        typed_var_nodes, j);
    ctx_.builder().CreateStore(var_node, node_slot);
    
    // Increment init counter
    Value* next_j = ctx_.builder().CreateAdd(j, ConstantInt::get(ctx_.int64Type(), 1));
    ctx_.builder().CreateStore(next_j, init_idx);
    ctx_.builder().CreateBr(init_vars_cond);
    
    ctx_.builder().SetInsertPoint(init_vars_exit);
    
    // Step 3: Get active variable node (the one we're computing gradient for)
    Value* active_node_slot = ctx_.builder().CreateGEP(PointerType::getUnqual(ctx_.context()),
        typed_var_nodes, i);
    Value* active_var_node = ctx_.builder().CreateLoad(PointerType::getUnqual(ctx_.context()),
        active_node_slot);

    // AD Phase A — one-pass gradient support.
    //   (1) Populate the tape's (formerly dead) variables list so a single
    //       reverse sweep exposes every input's gradient for readback.
    //   (2) Snapshot the reverse-over-forward mixed-record counter BEFORE the
    //       primal runs. After backprop, an unchanged counter proves this pass
    //       was pure reverse-mode, so the single sweep's gradients for ALL
    //       components are valid and the per-component replay loop is skipped
    //       (fast path). A changed counter means an inner forward-mode
    //       derivative ran (per-component seed semantics are load-bearing), so
    //       the pass safely continues the original per-component replay.
    ctx_.builder().CreateCall(ctx_.module().getOrInsertFunction(
        "arena_tape_set_variables",
        FunctionType::get(ctx_.voidType(),
            {ctx_.ptrType(), ctx_.ptrType(), ctx_.int64Type()}, false)),
        {partial_tape, typed_var_nodes, n});
    FunctionCallee ad_mixed_count_fn = ctx_.module().getOrInsertFunction(
        "eshkol_ad_mixed_record_count",
        FunctionType::get(ctx_.int64Type(), {}, false));
    Value* mixed_before = ctx_.builder().CreateCall(ad_mixed_count_fn, {}, "mixed_before");

    // Step 4: Call function with variable nodes to build computational graph
    // CRITICAL: Function must operate on AD nodes, not raw doubles
    // This requires the function to use recordADNode* operations
    
    // Build tensor of AD node pointers to pass to function
    // M1 CONSOLIDATION: Use arena allocation with header for HEAP_PTR type
    Value* ad_arena_ptr = partial_tape_arena;
    Function* alloc_tensor_full = mem_.getArenaAllocateTensorFull();
    Value* typed_ad_tensor_ptr = ctx_.builder().CreateCall(alloc_tensor_full,
        {ad_arena_ptr, input_num_dims, n}, "ad_tensor");

    // Set AD tensor dimensions to match the input tensor shape.
    Value* ad_dims_ptr = ctx_.builder().CreateLoad(PointerType::getUnqual(ctx_.context()),
        ctx_.builder().CreateStructGEP(ctx_.tensorType(), typed_ad_tensor_ptr, 0));

    Value* copy_dim_idx = ctx_.builder().CreateAlloca(ctx_.int64Type(), nullptr, "grad_ad_dim_i");
    ctx_.builder().CreateStore(ConstantInt::get(ctx_.int64Type(), 0), copy_dim_idx);
    BasicBlock* copy_dims_cond = BasicBlock::Create(ctx_.context(), "grad_ad_dims_cond", current_func);
    BasicBlock* copy_dims_body = BasicBlock::Create(ctx_.context(), "grad_ad_dims_body", current_func);
    BasicBlock* copy_dims_exit = BasicBlock::Create(ctx_.context(), "grad_ad_dims_exit", current_func);
    ctx_.builder().CreateBr(copy_dims_cond);

    ctx_.builder().SetInsertPoint(copy_dims_cond);
    Value* dim_i = ctx_.builder().CreateLoad(ctx_.int64Type(), copy_dim_idx);
    Value* has_dim = ctx_.builder().CreateICmpULT(dim_i, input_num_dims);
    ctx_.builder().CreateCondBr(has_dim, copy_dims_body, copy_dims_exit);

    ctx_.builder().SetInsertPoint(copy_dims_body);
    Value* src_dim_ptr = ctx_.builder().CreateGEP(ctx_.int64Type(), typed_dims_ptr, dim_i);
    Value* dst_dim_ptr = ctx_.builder().CreateGEP(ctx_.int64Type(), ad_dims_ptr, dim_i);
    Value* dim_value = ctx_.builder().CreateLoad(ctx_.int64Type(), src_dim_ptr);
    ctx_.builder().CreateStore(dim_value, dst_dim_ptr);
    Value* next_dim_i = ctx_.builder().CreateAdd(dim_i, ConstantInt::get(ctx_.int64Type(), 1));
    ctx_.builder().CreateStore(next_dim_i, copy_dim_idx);
    ctx_.builder().CreateBr(copy_dims_cond);

    ctx_.builder().SetInsertPoint(copy_dims_exit);

    // Get elements array (already allocated by arena_allocate_tensor_full)
    Value* typed_ad_elems_ptr = ctx_.builder().CreateLoad(PointerType::getUnqual(ctx_.context()),
        ctx_.builder().CreateStructGEP(ctx_.tensorType(), typed_ad_tensor_ptr, 2));
    
    // Copy node pointers into AD tensor
    BasicBlock* copy_nodes_cond = BasicBlock::Create(ctx_.context(), "copy_nodes_cond", current_func);
    BasicBlock* copy_nodes_body = BasicBlock::Create(ctx_.context(), "copy_nodes_body", current_func);
    BasicBlock* copy_nodes_exit = BasicBlock::Create(ctx_.context(), "copy_nodes_exit", current_func);
    
    Value* copy_idx = ctx_.builder().CreateAlloca(ctx_.int64Type(), nullptr, "copy_idx");
    ctx_.builder().CreateStore(ConstantInt::get(ctx_.int64Type(), 0), copy_idx);
    ctx_.builder().CreateBr(copy_nodes_cond);
    
    ctx_.builder().SetInsertPoint(copy_nodes_cond);
    Value* k = ctx_.builder().CreateLoad(ctx_.int64Type(), copy_idx);
    Value* k_less_n = ctx_.builder().CreateICmpULT(k, n);
    ctx_.builder().CreateCondBr(k_less_n, copy_nodes_body, copy_nodes_exit);
    
    ctx_.builder().SetInsertPoint(copy_nodes_body);
    Value* src_node_slot = ctx_.builder().CreateGEP(PointerType::getUnqual(ctx_.context()),
        typed_var_nodes, k);
    Value* src_node_ptr = ctx_.builder().CreateLoad(PointerType::getUnqual(ctx_.context()), src_node_slot);
    Value* node_as_int64 = ctx_.builder().CreatePtrToInt(src_node_ptr, ctx_.int64Type());
    
    Value* dst_elem_slot = ctx_.builder().CreateGEP(ctx_.int64Type(),
        typed_ad_elems_ptr, k);
    ctx_.builder().CreateStore(node_as_int64, dst_elem_slot);
    
    Value* next_k = ctx_.builder().CreateAdd(k, ConstantInt::get(ctx_.int64Type(), 1));
    ctx_.builder().CreateStore(next_k, copy_idx);
    ctx_.builder().CreateBr(copy_nodes_cond);
    
    ctx_.builder().SetInsertPoint(copy_nodes_exit);
    
    // Step 5: Call function with AD node (scalar) or tensor (vector)
    // SCALAR FUNCTION FIX: For n=1, extract the single AD node and pass it directly!
    // This allows scalar functions like (lambda (x) (* x x)) to work


    Value* n_is_one = ctx_.builder().CreateICmpEQ(n, ConstantInt::get(ctx_.int64Type(), 1));
    Value* use_scalar_call = ctx_.builder().CreateAnd(n_is_one, input_was_scalar_promoted);
    
    BasicBlock* scalar_call = BasicBlock::Create(ctx_.context(), "grad_scalar_call", current_func);
    BasicBlock* vector_call = BasicBlock::Create(ctx_.context(), "grad_vector_call", current_func);
    BasicBlock* after_func_call = BasicBlock::Create(ctx_.context(), "grad_after_func_call", current_func);
    
    ctx_.builder().CreateCondBr(use_scalar_call, scalar_call, vector_call);
    
    // SCALAR: Extract single AD node and pass directly
    ctx_.builder().SetInsertPoint(scalar_call);
    Value* single_ad_node_slot = ctx_.builder().CreateGEP(PointerType::getUnqual(ctx_.context()),
        typed_var_nodes, ConstantInt::get(ctx_.int64Type(), 0));
    Value* single_ad_node = ctx_.builder().CreateLoad(PointerType::getUnqual(ctx_.context()), single_ad_node_slot);
    Value* scalar_ad_tagged = tagged_.packPtr(single_ad_node, ESHKOL_VALUE_CALLABLE);

    std::vector<Value*> scalar_args;

    // MULTI-PARAMETER: If function has more params than 1, unpack AD nodes
    {
        uint64_t scalar_func_arity = 0;
        // REPL hot-reload strips __rv<n> from LLVM name — see grad_func_arity note above.
        std::string key = func_ptr->getName().str();
        auto rv_pos = key.rfind("__rv");
        if (rv_pos != std::string::npos &&
            rv_pos + 4 < key.size() &&
            key.find_first_not_of("0123456789", rv_pos + 4) == std::string::npos) {
            key.erase(rv_pos);
        }
        auto scalar_arity_it = function_arity_table_->find(key);
        if (scalar_arity_it != function_arity_table_->end()) {
            scalar_func_arity = scalar_arity_it->second;
        }
        // Trust the resolved function signature over the (regeneration-fragile)
        // arity table so multi-param functions are not called with one arg.
        scalar_func_arity = adResolveValueArity(func_ptr, scalar_func_arity);
        if (scalar_func_arity > 1) {
            // Multi-param function on scalar path: pass all AD nodes as individual args
            for (uint64_t p = 0; p < scalar_func_arity; p++) {
                Value* node_slot = ctx_.builder().CreateGEP(PointerType::getUnqual(ctx_.context()),
                    typed_var_nodes, ConstantInt::get(ctx_.int64Type(), p));
                Value* node = ctx_.builder().CreateLoad(PointerType::getUnqual(ctx_.context()), node_slot);
                Value* node_tagged = tagged_.packPtr(node, ESHKOL_VALUE_CALLABLE);
                scalar_args.push_back(node_tagged);
            }
        } else {
            scalar_args.push_back(scalar_ad_tagged);
        }
    }

    // Resolve captures via unified helper
    resolveGradientCaptures(func_ptr, scalar_args, "scalar", op->gradient_op.function);

    // NESTED GRADIENT FIX: Save ctx_.outerAdNodeStorage() before calling function
    // Nested gradients will overwrite it, so we save and restore to support n-dimensional derivatives
    Value* saved_outer_ad_node_scalar = ctx_.builder().CreateLoad(PointerType::getUnqual(ctx_.context()), ctx_.outerAdNodeStorage());

    // NESTED GRADIENT FIX: Push tape context (saves outer gradient's tape if any)
    pushTapeContext(partial_tape);
    // ADR-0057: the first primal of an outermost pass may be retried as
    // forward columns, so an inner reverse pass that meets this tape defers.
    Value* grad_retry_saved = emitRetryArm(ctx_, ctx_.builder().CreateSelect(
        ctx_.builder().CreateAnd(grad_outermost_rev,
            ctx_.builder().CreateICmpEQ(i, ConstantInt::get(ctx_.int64Type(), 0))),
        partial_tape, ConstantPointerNull::get(ctx_.ptrType())));

    // M1 Migration FIX: Set AD mode flag so vref recognizes AD node pointers in tensors
    ctx_.builder().CreateStore(ConstantInt::get(ctx_.int1Type(), 1), ctx_.adModeActive());

    // ESH-0093: publish this pass's active variable node so an inner
    // forward-mode derivative can seed it (jet-lift) and record the mixed
    // partial back onto this tape. Save/restore for nested gradient passes.
    FunctionCallee seed_swap_scalar = ctx_.module().getOrInsertFunction(
        "eshkol_ad_seed_swap",
        FunctionType::get(ctx_.ptrType(), {ctx_.ptrType()}, false));
    Value* saved_seed_scalar = ctx_.builder().CreateCall(seed_swap_scalar, {active_var_node});

    Value* scalar_output = ctx_.builder().CreateCall(func_ptr, scalar_args);

    // ESH-0093: restore the previously active seed node
    ctx_.builder().CreateCall(seed_swap_scalar, {saved_seed_scalar});

    // M1 Migration FIX: Reset AD mode flag after function call
    ctx_.builder().CreateStore(ConstantInt::get(ctx_.int1Type(), 0), ctx_.adModeActive());

    // NESTED GRADIENT FIX: Pop tape context (restores outer gradient's tape if any)
    popTapeContext();
    emitRetryArm(ctx_, grad_retry_saved);

    // NESTED GRADIENT FIX: Restore ctx_.outerAdNodeStorage() after function returns
    ctx_.builder().CreateStore(saved_outer_ad_node_scalar, ctx_.outerAdNodeStorage());

    ctx_.builder().CreateBr(after_func_call);
    BasicBlock* scalar_call_exit = ctx_.builder().GetInsertBlock();
    
    // VECTOR: Pass AD nodes — either as single tensor or unpacked to individual params
    ctx_.builder().SetInsertPoint(vector_call);
    Value* ad_tensor_int = ctx_.builder().CreatePtrToInt(typed_ad_tensor_ptr, ctx_.int64Type());
    // M1 CONSOLIDATION: Use HEAP_PTR type - tensor has header with HEAP_SUBTYPE_TENSOR
    Value* ad_tensor_tagged = tagged_.packPtr(ad_tensor_int, ESHKOL_VALUE_HEAP_PTR);

    std::vector<Value*> grad_call_args;

    // MULTI-PARAMETER GRADIENT: Check if function has multiple parameters
    // If func has N params and N matches the gradient dimension, unpack AD nodes
    // as individual arguments instead of passing a single tensor.
    FunctionType* grad_func_type = func_ptr->getFunctionType();
    std::string func_name_str = func_ptr->getName().str();
    // REPL hot-reload strips __rv<n> from LLVM name — see grad_func_arity note above.
    std::string func_arity_key = func_name_str;
    {
        auto rv_pos = func_arity_key.rfind("__rv");
        if (rv_pos != std::string::npos &&
            rv_pos + 4 < func_arity_key.size() &&
            func_arity_key.find_first_not_of("0123456789", rv_pos + 4) == std::string::npos) {
            func_arity_key.erase(rv_pos);
        }
    }
    uint64_t func_arity = 0;
    auto arity_it = function_arity_table_->find(func_arity_key);
    if (arity_it != function_arity_table_->end()) {
        func_arity = arity_it->second;
    }
    // Trust the resolved function signature over the (regeneration-fragile)
    // arity table so multi-param functions are not called with one arg.
    func_arity = adResolveValueArity(func_ptr, func_arity);

    if (func_arity > 1) {
        // Multi-parameter function: unpack AD tensor elements as individual tagged args
        // Each element in the AD tensor is an AD node pointer (CALLABLE type)
        eshkol_debug("Gradient: unpacking %llu AD nodes for %llu-parameter function %s",
                     (unsigned long long)func_arity, (unsigned long long)func_arity, func_name_str.c_str());
        for (uint64_t p = 0; p < func_arity; p++) {
            // Load AD node pointer from tensor elements[p]
            Value* elem_ptr = ctx_.builder().CreateGEP(ctx_.int64Type(),
                ctx_.builder().CreateLoad(ctx_.builder().getPtrTy(),
                    ctx_.builder().CreateStructGEP(ctx_.tensorType(), typed_ad_tensor_ptr, 2)),
                ConstantInt::get(ctx_.int64Type(), p));
            Value* ad_node_int = ctx_.builder().CreateLoad(ctx_.int64Type(), elem_ptr);
            // Pack as CALLABLE tagged value (AD nodes are callable)
            Value* ad_node_tagged = tagged_.packPtr(ad_node_int, ESHKOL_VALUE_CALLABLE);
            grad_call_args.push_back(ad_node_tagged);
        }
    } else {
        // Single-parameter function: pass tensor as-is
        grad_call_args.push_back(ad_tensor_tagged);
    }

    // Supply the differentiand's captured variables (appendDifferentiandCaptures).
    if (grad_func_type->getNumParams() > grad_call_args.size() &&
        !appendDifferentiandCaptures(op->gradient_op.function, func_ptr,
                                     grad_call_args.size(), grad_call_args, "gradient")) {
        return nullptr;
    }

    // NESTED GRADIENT FIX: Save ctx_.outerAdNodeStorage() before calling function
    // Nested gradients will overwrite it, so we save and restore to support n-dimensional derivatives
    Value* saved_outer_ad_node_vector = ctx_.builder().CreateLoad(PointerType::getUnqual(ctx_.context()), ctx_.outerAdNodeStorage());

    // NESTED GRADIENT FIX: Push tape context (saves outer gradient's tape if any)
    pushTapeContext(partial_tape);
    // ADR-0057: the first primal of an outermost pass may be retried as
    // forward columns, so an inner reverse pass that meets this tape defers.
    Value* grad_retry_saved_v = emitRetryArm(ctx_, ctx_.builder().CreateSelect(
        ctx_.builder().CreateAnd(grad_outermost_rev,
            ctx_.builder().CreateICmpEQ(i, ConstantInt::get(ctx_.int64Type(), 0))),
        partial_tape, ConstantPointerNull::get(ctx_.ptrType())));

    // M1 Migration FIX: Set AD mode flag so vref recognizes AD node pointers in tensors
    ctx_.builder().CreateStore(ConstantInt::get(ctx_.int1Type(), 1), ctx_.adModeActive());

    // ESH-0093: publish this pass's active variable node so an inner
    // forward-mode derivative can seed it (jet-lift) and record the mixed
    // partial back onto this tape. Save/restore for nested gradient passes.
    FunctionCallee seed_swap_vector = ctx_.module().getOrInsertFunction(
        "eshkol_ad_seed_swap",
        FunctionType::get(ctx_.ptrType(), {ctx_.ptrType()}, false));
    Value* saved_seed_vector = ctx_.builder().CreateCall(seed_swap_vector, {active_var_node});

    Value* vector_output = ctx_.builder().CreateCall(func_ptr, grad_call_args);

    // ESH-0093: restore the previously active seed node
    ctx_.builder().CreateCall(seed_swap_vector, {saved_seed_vector});

    // M1 Migration FIX: Reset AD mode flag after function call
    ctx_.builder().CreateStore(ConstantInt::get(ctx_.int1Type(), 0), ctx_.adModeActive());

    // NESTED GRADIENT FIX: Pop tape context (restores outer gradient's tape if any)
    popTapeContext();
    emitRetryArm(ctx_, grad_retry_saved_v);

    // NESTED GRADIENT FIX: Restore ctx_.outerAdNodeStorage() after function returns
    ctx_.builder().CreateStore(saved_outer_ad_node_vector, ctx_.outerAdNodeStorage());

    ctx_.builder().CreateBr(after_func_call);
    BasicBlock* vector_call_exit = ctx_.builder().GetInsertBlock();
    
    // Merge scalar and vector outputs
    ctx_.builder().SetInsertPoint(after_func_call);
    PHINode* output_tagged = ctx_.builder().CreatePHI(ctx_.taggedValueType(), 2, "grad_func_output");
    output_tagged->addIncoming(scalar_output, scalar_call_exit);
    output_tagged->addIncoming(vector_output, vector_call_exit);
    
    // Unpack result back to int64
    Value* output_node_int = tagged_.unpackInt64(output_tagged);
    
    // Convert output to AD node pointer
    Value* output_node_ptr = ctx_.builder().CreateIntToPtr(output_node_int,
        PointerType::getUnqual(ctx_.context()));
    
    // CRITICAL FIX: Use type-based detection instead of pointer value heuristic
    // Check if output is actually an AD node by examining its type tag
    Value* output_type = tagged_.getType(output_tagged);
    Value* output_base_type = tagged_.getBaseType(output_type);
    Value* output_is_ad_node = ctx_.builder().CreateICmpEQ(output_base_type,
        ConstantInt::get(ctx_.int8Type(), ESHKOL_VALUE_CALLABLE));

    // WHOLE-POINT TENSOR LOSS: gradient is ℝⁿ→ℝ, so the output is normally a
    // single AD node (the scalar loss). A body that applies scalar arithmetic to
    // the WHOLE point (elementwise, e.g. (define (loss x) (* x x))) instead
    // returns a TENSOR of AD nodes: a 1-element tensor is the scalar case
    // (backprop from its sole element node → exact gradient), while a
    // multi-element tensor is a vector-valued function (ℝⁿ→ℝᵐ) whose gradient is
    // undefined — the Jacobian is the right object — so emit a clean diagnostic
    // rather than silently zeroing or dereferencing an unwritten gradient slot.
    Value* output_is_heap = ctx_.builder().CreateICmpEQ(output_base_type,
        ConstantInt::get(ctx_.int8Type(), ESHKOL_VALUE_HEAP_PTR));
    AllocaInst* effnode_slot = ctx_.builder().CreateAlloca(ctx_.ptrType(), nullptr, "grad_effnode");
    AllocaInst* scalar_valid_slot = ctx_.builder().CreateAlloca(ctx_.int1Type(), nullptr, "grad_scalar_valid");
    ctx_.builder().CreateStore(output_node_ptr, effnode_slot);
    ctx_.builder().CreateStore(output_is_ad_node, scalar_valid_slot);

    BasicBlock* out_tcheck = BasicBlock::Create(ctx_.context(), "grad_out_tcheck", current_func);
    BasicBlock* out_tlen = BasicBlock::Create(ctx_.context(), "grad_out_tlen", current_func);
    BasicBlock* out_vecval = BasicBlock::Create(ctx_.context(), "grad_out_vecval", current_func);
    BasicBlock* out_tscalar = BasicBlock::Create(ctx_.context(), "grad_out_tscalar", current_func);
    BasicBlock* out_decide = BasicBlock::Create(ctx_.context(), "grad_out_decide", current_func);

    // DENSE TENSOR AD NODE AS THE LOSS (ADR-0002 Position A).
    //
    // On the dense path a tensor op returns the AD NODE, tagged CALLABLE, so a
    // vector-valued body — `(gradient (lambda (x) (matmul x c)) x)` — now hands
    // back a CALLABLE whose tensor_value holds M*N elements, where it used to
    // hand back a HEAP_PTR tensor. The multi-element check below reads the
    // HEAP_PTR form and would not see it, and seeding a multi-element node with
    // all-ones would answer the gradient of the SUM of the outputs: a plausible
    // number in place of the clean "gradient is undefined for a vector-valued
    // function, the Jacobian is the right object" diagnostic. Same rule, same
    // message, applied to the node form.
    BasicBlock* out_adnode = BasicBlock::Create(ctx_.context(), "grad_out_adnode", current_func);
    BasicBlock* out_adnode_len = BasicBlock::Create(ctx_.context(), "grad_out_adnode_len", current_func);
    BasicBlock* out_adnode_vecval = BasicBlock::Create(ctx_.context(), "grad_out_adnode_vecval", current_func);
    BasicBlock* out_hp_entry = BasicBlock::Create(ctx_.context(), "grad_out_hp_entry", current_func);
    ctx_.builder().CreateCondBr(output_is_ad_node, out_adnode, out_hp_entry);

    ctx_.builder().SetInsertPoint(out_hp_entry);
    ctx_.builder().CreateCondBr(output_is_heap, out_tcheck, out_decide);

    ctx_.builder().SetInsertPoint(out_adnode);
    Value* out_ad_tv = ctx_.builder().CreateLoad(ctx_.ptrType(),
        ctx_.builder().CreateStructGEP(ctx_.adNodeType(), output_node_ptr,
                                       TypeSystem::AD_NODE_TENSOR_VALUE_IDX));
    ctx_.builder().CreateCondBr(
        ctx_.builder().CreateICmpNE(out_ad_tv,
            ConstantPointerNull::get(PointerType::getUnqual(ctx_.context()))),
        out_adnode_len, out_decide);

    ctx_.builder().SetInsertPoint(out_adnode_len);
    FunctionCallee out_ad_total_fn = ctx_.module().getOrInsertFunction(
        "eshkol_ad_node_total_elements",
        FunctionType::get(ctx_.int64Type(), {ctx_.ptrType()}, false));
    Value* out_ad_m = ctx_.builder().CreateCall(out_ad_total_fn, {output_node_ptr}, "grad_out_ad_m");
    ctx_.builder().CreateCondBr(
        ctx_.builder().CreateICmpUGT(out_ad_m, ConstantInt::get(ctx_.int64Type(), 1)),
        out_adnode_vecval, out_decide);

    ctx_.builder().SetInsertPoint(out_adnode_vecval);
    emitVectorValuedGradientError(out_ad_m);

    ctx_.builder().SetInsertPoint(out_tcheck);
    Value* out_hp = tagged_.unpackPtr(output_tagged);
    Value* out_sub = ctx_.builder().CreateLoad(ctx_.int8Type(),
        ctx_.builder().CreateGEP(ctx_.int8Type(), out_hp, ConstantInt::get(ctx_.int64Type(), eshkol::CodegenContext::headerFieldOffset(eshkol::CodegenContext::ObjectHeaderField::Subtype))));
    Value* out_is_ten = ctx_.builder().CreateICmpEQ(out_sub,
        ConstantInt::get(ctx_.int8Type(), HEAP_SUBTYPE_TENSOR));
    ctx_.builder().CreateCondBr(out_is_ten, out_tlen, out_decide);

    ctx_.builder().SetInsertPoint(out_tlen);
    Value* out_tptr = ctx_.builder().CreateIntToPtr(tagged_.unpackInt64(output_tagged), ctx_.ptrType());
    Value* out_m = ctx_.builder().CreateLoad(ctx_.int64Type(),
        ctx_.builder().CreateStructGEP(ctx_.tensorType(), out_tptr, 3));
    ctx_.builder().CreateCondBr(
        ctx_.builder().CreateICmpUGT(out_m, ConstantInt::get(ctx_.int64Type(), 1)),
        out_vecval, out_tscalar);

    // Multi-element tensor output → vector-valued → clean diagnostic.
    ctx_.builder().SetInsertPoint(out_vecval);
    emitVectorValuedGradientError(out_m);

    // 1-element tensor output → its sole element is the scalar loss node, BUT
    // only when the loss actually taped an AD graph through it (elementwise
    // +,-,*,/). A non-AD-aware whole-tensor op or a constant tensor stores a
    // plain double there; treating that bit-pattern as an AD-node pointer and
    // backpropagating from it is the SIGSEGV. Validate: non-zero, in pointer
    // range (excludes IEEE-754 doubles ≥ ~2.8e14 as int64), and a plausible AD
    // node type tag. If it fails, fall through with the defaults (no backprop →
    // zero gradient, the constant-loss answer), never a crash.
    ctx_.builder().SetInsertPoint(out_tscalar);
    Value* out_elems = ctx_.builder().CreateLoad(ctx_.ptrType(),
        ctx_.builder().CreateStructGEP(ctx_.tensorType(), out_tptr, 2));
    Value* out_e0 = ctx_.builder().CreateLoad(ctx_.int64Type(),
        ctx_.builder().CreateGEP(ctx_.int64Type(), out_elems, ConstantInt::get(ctx_.int64Type(), 0)));
    Value* out_e0_maybe = ctx_.builder().CreateAnd(
        ctx_.builder().CreateICmpNE(out_e0, ConstantInt::get(ctx_.int64Type(), 0)),
        ctx_.builder().CreateICmpULT(out_e0, ConstantInt::get(ctx_.int64Type(), 0x0001000000000000ULL)));
    BasicBlock* out_tvalidate = BasicBlock::Create(ctx_.context(), "grad_out_tvalidate", current_func);
    BasicBlock* out_tset = BasicBlock::Create(ctx_.context(), "grad_out_tset", current_func);
    ctx_.builder().CreateCondBr(out_e0_maybe, out_tvalidate, out_decide);

    ctx_.builder().SetInsertPoint(out_tvalidate);
    Value* out_e0_ptr = ctx_.builder().CreateIntToPtr(out_e0, ctx_.ptrType());
    // Residency-first probe, not a raw load of node->type: the range test above
    // admits every subnormal double, and loading the tag through one faults.
    Value* out_e0_valid = emitAdNodeProbe(out_e0, -1);
    ctx_.builder().CreateCondBr(out_e0_valid, out_tset, out_decide);

    ctx_.builder().SetInsertPoint(out_tset);
    ctx_.builder().CreateStore(out_e0_ptr, effnode_slot);
    ctx_.builder().CreateStore(ConstantInt::get(ctx_.int1Type(), 1), scalar_valid_slot);
    ctx_.builder().CreateBr(out_decide);

    ctx_.builder().SetInsertPoint(out_decide);
    Value* grad_scalar_valid = ctx_.builder().CreateLoad(ctx_.int1Type(), scalar_valid_slot);
    Value* effective_out_node = ctx_.builder().CreateLoad(ctx_.ptrType(), effnode_slot);

    BasicBlock* has_valid_output = BasicBlock::Create(ctx_.context(), "grad_valid_output", current_func);
    BasicBlock* invalid_output = BasicBlock::Create(ctx_.context(), "grad_invalid_output", current_func);
    BasicBlock* after_backward = BasicBlock::Create(ctx_.context(), "grad_after_backward", current_func);

    // Branch based on type check (robust detection)
    ctx_.builder().CreateCondBr(grad_scalar_valid, has_valid_output, invalid_output);

    // Step 6: Run backward pass through computational graph (only for valid AD nodes)
    ctx_.builder().SetInsertPoint(has_valid_output);

    // DOUBLE BACKWARD SETUP: Store the inner variable node and initialize degree counter
    // This enables degree tracking during backward for proper double backward expressions
    ctx_.builder().CreateStore(active_var_node, ctx_.innerVarNodePtr());
    ctx_.builder().CreateStore(ConstantInt::get(ctx_.int64Type(), 0), ctx_.gradientXDegree());

    backpropagate(partial_tape, effective_out_node);
    ctx_.builder().CreateBr(after_backward);
    
    // Skip backward pass if output is invalid (placeholder function returning scalar)
    ctx_.builder().SetInsertPoint(invalid_output);
    eshkol_debug("Gradient: Skipping backward pass - function returned non-AD value");
    ctx_.builder().CreateBr(after_backward);
    
    ctx_.builder().SetInsertPoint(after_backward);

    // AD Phase A — ONE-PASS decision. If the mixed-record counter is unchanged
    // across this primal+reverse pass, no inner forward-mode derivative ran, so
    // this single reverse sweep already holds the gradient for EVERY input
    // component. On the first iteration we then read them all and finish the loop
    // in one shot (one primal, one backprop). Otherwise (reverse-over-forward, or
    // a later replay iteration) we keep the exact per-component semantics.
    Value* mixed_after = ctx_.builder().CreateCall(ad_mixed_count_fn, {}, "mixed_after");
    Value* mixed_unchanged = ctx_.builder().CreateICmpEQ(mixed_after, mixed_before, "mixed_unchanged");
    Value* is_first_comp = ctx_.builder().CreateICmpEQ(i, ConstantInt::get(ctx_.int64Type(), 0));
    Value* fast_ok = ctx_.builder().CreateAnd(is_first_comp, mixed_unchanged, "grad_fast_ok");

    BasicBlock* readback_all_bb = BasicBlock::Create(ctx_.context(), "grad_readback_all", current_func);
    BasicBlock* single_read_bb  = BasicBlock::Create(ctx_.context(), "grad_single_read", current_func);
    BasicBlock* after_read_bb   = BasicBlock::Create(ctx_.context(), "grad_after_read", current_func);
    ctx_.builder().CreateCondBr(fast_ok, readback_all_bb, single_read_bb);

    // FAST PATH: read gradients for ALL n input variables from this one sweep.
    ctx_.builder().SetInsertPoint(readback_all_bb);
    {
        BasicBlock* rb_cond = BasicBlock::Create(ctx_.context(), "grad_rb_cond", current_func);
        BasicBlock* rb_body = BasicBlock::Create(ctx_.context(), "grad_rb_body", current_func);
        BasicBlock* rb_exit = BasicBlock::Create(ctx_.context(), "grad_rb_exit", current_func);
        Value* rb_idx = ctx_.builder().CreateAlloca(ctx_.int64Type(), nullptr, "grad_rb_idx");
        ctx_.builder().CreateStore(ConstantInt::get(ctx_.int64Type(), 0), rb_idx);
        ctx_.builder().CreateBr(rb_cond);

        ctx_.builder().SetInsertPoint(rb_cond);
        Value* rb_j = ctx_.builder().CreateLoad(ctx_.int64Type(), rb_idx);
        Value* rb_more = ctx_.builder().CreateICmpULT(rb_j, n);
        ctx_.builder().CreateCondBr(rb_more, rb_body, rb_exit);

        ctx_.builder().SetInsertPoint(rb_body);
        Value* rb_node_slot = ctx_.builder().CreateGEP(PointerType::getUnqual(ctx_.context()),
            typed_var_nodes, rb_j);
        Value* rb_node = ctx_.builder().CreateLoad(PointerType::getUnqual(ctx_.context()), rb_node_slot);
        Value* rb_grad_tagged = loadNodeGradientTagged(rb_node);
        ctx_.builder().CreateStore(rb_grad_tagged, scalar_gradient_tagged_slot);
        Value* rb_grad = adPointToDouble(rb_grad_tagged, "gradient");
        rb_grad = ctx_.builder().CreateSelect(grad_scalar_valid,
            rb_grad, ConstantFP::get(ctx_.doubleType(), 0.0));
        Value* rb_grad_i64 = ctx_.builder().CreateBitCast(rb_grad, ctx_.int64Type());
        Value* rb_res_ptr = ctx_.builder().CreateGEP(ctx_.int64Type(), typed_result_elements_ptr, rb_j);
        ctx_.builder().CreateStore(rb_grad_i64, rb_res_ptr);
        Value* rb_next = ctx_.builder().CreateAdd(rb_j, ConstantInt::get(ctx_.int64Type(), 1));
        ctx_.builder().CreateStore(rb_next, rb_idx);
        ctx_.builder().CreateBr(rb_cond);

        ctx_.builder().SetInsertPoint(rb_exit);
        ctx_.builder().CreateBr(after_read_bb);
    }

    // SLOW PATH: per-component replay — store only the active component (var[i]).
    ctx_.builder().SetInsertPoint(single_read_bb);
    Value* single_grad_tagged = loadNodeGradientTagged(active_var_node);
    ctx_.builder().CreateStore(single_grad_tagged, scalar_gradient_tagged_slot);
    Value* single_grad = adPointToDouble(single_grad_tagged, "gradient");
    single_grad = ctx_.builder().CreateSelect(grad_scalar_valid,
        single_grad, ConstantFP::get(ctx_.doubleType(), 0.0));
    Value* single_grad_i64 = ctx_.builder().CreateBitCast(single_grad, ctx_.int64Type());
    Value* single_res_ptr = ctx_.builder().CreateGEP(ctx_.int64Type(),
        typed_result_elements_ptr, i);
    ctx_.builder().CreateStore(single_grad_i64, single_res_ptr);
    ctx_.builder().CreateBr(after_read_bb);

    ctx_.builder().SetInsertPoint(after_read_bb);

    // Step 9: Reset tape for next iteration (MUST call to zero gradients)
    ctx_.builder().CreateCall(mem_.getArenaTapeReset(), {partial_tape});

    // The result gradient was copied out above. Release the dedicated tape
    // child now so resident gradient loops do not retain one arena per pass.
    // This cannot rewind user-visible allocations in the parent arena.
    ctx_.builder().CreateCall(mem_.getArenaTapeRelease(), {partial_tape});

    // Restore previous tape
    current_tape_ptr_ = saved_tape;

    // ADR-0057: an inner forward pass ran during the first primal (the
    // mixed-record counter moved). Its captures may be values this pass
    // computed from its variables, which the reverse tape can link back only
    // through the published seed itself. When no reverse pass encloses this
    // one, the gradient is therefore taken as forward columns instead of
    // per-component replay: each component is a forward pass, and the inner
    // pass nests in it as a level, so every capture carries its dependence.
    {
        Value* to_columns = ctx_.builder().CreateAnd(
            ctx_.builder().CreateAnd(is_first_comp, ctx_.builder().CreateNot(mixed_unchanged)),
            grad_outermost_rev);
        BasicBlock* columns_bb = BasicBlock::Create(ctx_.context(), "grad_mixed_fwd_columns", current_func);
        BasicBlock* advance_bb = BasicBlock::Create(ctx_.context(), "grad_advance", current_func);
        ctx_.builder().CreateCondBr(to_columns, columns_bb, advance_bb);
        ctx_.builder().SetInsertPoint(columns_bb);
        Value* columns = emitForwardColumnGradient(func_ptr, nullptr, op->gradient_op.function,
                                                   adResolveValueArity(func_ptr, 0), vector_val);
        ctx_.builder().CreateStore(columns, grad_result_slot);
        ctx_.builder().CreateBr(grad_unified_exit);
        ctx_.builder().SetInsertPoint(advance_bb);
    }

    // Advance: the fast path already produced every component, so jump the
    // counter to n (loop exits); otherwise step to the next component.
    Value* next_i = ctx_.builder().CreateSelect(fast_ok, n,
        ctx_.builder().CreateAdd(i, ConstantInt::get(ctx_.int64Type(), 1)));
    ctx_.builder().CreateStore(next_i, component_idx);
    ctx_.builder().CreateBr(grad_loop_cond);
    
    // Loop exit: Return result gradient vector
    ctx_.builder().SetInsertPoint(grad_loop_exit);

    eshkol_info("Gradient computation complete, returning vector of size n");

    // DOUBLE BACKWARD: Check if we have a stored outer AD node
    // If so, create result as AD node on outer tape for proper gradient propagation
    Value* stored_outer = ctx_.builder().CreateLoad(PointerType::getUnqual(ctx_.context()), ctx_.outerAdNodeStorage());
    Value* has_outer_node = ctx_.builder().CreateICmpNE(stored_outer,
        ConstantPointerNull::get(PointerType::getUnqual(ctx_.context())));

    // Also check if this is scalar case (n == 1)
    Value* is_scalar_grad = ctx_.builder().CreateICmpEQ(n, ConstantInt::get(ctx_.int64Type(), 1));
    Value* should_return_ad_node = ctx_.builder().CreateAnd(has_outer_node, is_scalar_grad);

    BasicBlock* return_ad_node = BasicBlock::Create(ctx_.context(), "grad_return_ad_node", current_func);
    BasicBlock* return_tensor = BasicBlock::Create(ctx_.context(), "grad_return_tensor", current_func);
    BasicBlock* grad_merge_result = BasicBlock::Create(ctx_.context(), "grad_merge_result", current_func);

    ctx_.builder().CreateCondBr(should_return_ad_node, return_ad_node, return_tensor);

    // DOUBLE BACKWARD PATH: Never use a monomial degree heuristic that silently
    // drops derivatives (returns 0.0) for transcendentals or general expressions.
    // Under ADR-0057, if an outermost reverse pass armed its forward-column retry,
    // defer to forward columns so the enclosing pass recomputes the exact higher
    // derivative via nested forward levels; otherwise refuse explicitly.
    ctx_.builder().SetInsertPoint(return_ad_node);

    // Get the scalar gradient value from result tensor
    Value* scalar_grad_ptr = ctx_.builder().CreateGEP(ctx_.int64Type(),
        typed_result_elements_ptr, ConstantInt::get(ctx_.int64Type(), 0));
    Value* scalar_grad_int = ctx_.builder().CreateLoad(ctx_.int64Type(), scalar_grad_ptr);
    Value* scalar_grad_val = ctx_.builder().CreateBitCast(scalar_grad_int, ctx_.doubleType());

    // Get current tape (which IS the outer tape after popTapeContext)
    Value* outer_tape_for_result = ctx_.builder().CreateLoad(PointerType::getUnqual(ctx_.context()), ctx_.currentAdTape());

    // Clear the outer AD node storage before deferring or refusing
    ctx_.builder().CreateStore(ConstantPointerNull::get(PointerType::getUnqual(ctx_.context())),
        ctx_.outerAdNodeStorage());

    BasicBlock* ad_defer_bb = BasicBlock::Create(ctx_.context(), "grad_ad_defer_to_fwd_cols", current_func);
    BasicBlock* ad_refuse_bb = BasicBlock::Create(ctx_.context(), "grad_ad_refuse_nested_rev", current_func);
    Value* ad_retry_armed = ctx_.builder().CreateICmpNE(
        ctx_.builder().CreateCall(ctx_.module().getOrInsertFunction("eshkol_ad_retry_armed",
            FunctionType::get(ctx_.int32Type(), {}, false)), {}),
        ConstantInt::get(ctx_.int32Type(), 0));
    ctx_.builder().CreateCondBr(ad_retry_armed, ad_defer_bb, ad_refuse_bb);

    // Armed outer reverse pass: signal forward-column retry and return a
    // placeholder constant AD node (discarded when the outer pass retries).
    ctx_.builder().SetInsertPoint(ad_defer_bb);
    ctx_.builder().CreateCall(ctx_.module().getOrInsertFunction(
        "eshkol_ad_defer_to_forward_columns", FunctionType::get(ctx_.voidType(), {}, false)), {});
    Value* placeholder_ad_node = createADConstantOnTape(outer_tape_for_result, scalar_grad_val);
    Value* ad_result_int = ctx_.builder().CreatePtrToInt(placeholder_ad_node, ctx_.int64Type());
    Value* ad_result_tagged = tagged_.packPtr(ad_result_int, ESHKOL_VALUE_CALLABLE);
    ctx_.builder().CreateBr(grad_merge_result);
    BasicBlock* ad_result_exit = ctx_.builder().GetInsertBlock();

    // Unarmed nested reverse pass: refuse instead of silently returning 0.0.
    ctx_.builder().SetInsertPoint(ad_refuse_bb);
    FunctionCallee refuse_nested_rev = ctx_.module().getOrInsertFunction(
        "eshkol_ad_refuse_perturbed_operand",
        FunctionType::get(ctx_.voidType(), {ctx_.ptrType()}, false));
    ctx_.builder().CreateCall(refuse_nested_rev,
        {ctx_.builder().CreateGlobalString("nested reverse gradient")});
    ctx_.builder().CreateUnreachable();

    // NORMAL PATH: Return tensor as before
    ctx_.builder().SetInsertPoint(return_tensor);
    Value* grad_result_int = ctx_.builder().CreatePtrToInt(typed_result_tensor_ptr, ctx_.int64Type());
    // Tag as TENSOR_PTR for proper display handling (packPtrToTaggedValue handles i64 directly)
    Value* grad_result = tagged_.packPtr(grad_result_int, ESHKOL_VALUE_HEAP_PTR);
    ctx_.builder().CreateBr(grad_merge_result);
    BasicBlock* tensor_result_exit = ctx_.builder().GetInsertBlock();

    // Merge paths
    ctx_.builder().SetInsertPoint(grad_merge_result);
    PHINode* final_result = ctx_.builder().CreatePHI(ctx_.taggedValueType(), 2, "grad_final_result");
    final_result->addIncoming(ad_result_tagged, ad_result_exit);
    final_result->addIncoming(grad_result, tensor_result_exit);

    ctx_.builder().CreateBr(grad_done);
    BasicBlock* dim_valid_exit = ctx_.builder().GetInsertBlock();
    
    // Merge valid, invalid, and scheme vector forward-mode paths
    ctx_.builder().SetInsertPoint(grad_done);
    PHINode* result_phi = ctx_.builder().CreatePHI(ctx_.taggedValueType(), 3, "grad_result_final");
    result_phi->addIncoming(null_tagged_grad, dim_invalid);
    result_phi->addIncoming(final_result, dim_valid_exit);  // Use merged result from double backward handling
    result_phi->addIncoming(scheme_vector_tagged, scheme_vector_exit);  // Forward-mode AD for Scheme vectors

    // SCALAR INPUT FIX: If input was a scalar, extract element 0 from result tensor
    // and return as a scalar double (not a 1-element tensor)
    BasicBlock* scalar_extract_bb = BasicBlock::Create(ctx_.context(), "grad_scalar_extract", current_func);
    BasicBlock* grad_final_bb = BasicBlock::Create(ctx_.context(), "grad_final", current_func);
    ctx_.builder().CreateCondBr(is_scalar, scalar_extract_bb, grad_final_bb);

    ctx_.builder().SetInsertPoint(scalar_extract_bb);
    // The authoritative scalar result is the tagged readback slot. The tensor
    // remains the collection result for non-scalar points.
    Value* scalar_result = ctx_.builder().CreateLoad(
        ctx_.taggedValueType(), scalar_gradient_tagged_slot,
        "gradient_scalar_tagged_result");
    BasicBlock* scalar_extract_exit = ctx_.builder().GetInsertBlock();
    ctx_.builder().CreateBr(grad_final_bb);

    ctx_.builder().SetInsertPoint(grad_final_bb);
    PHINode* final_phi = ctx_.builder().CreatePHI(ctx_.taggedValueType(), 2, "grad_final_result");
    final_phi->addIncoming(scalar_result, scalar_extract_exit);
    final_phi->addIncoming(result_phi, grad_done);

    // Merge the early routes (forward columns, the forward jet fast path)
    // with the reverse-mode vector result here.
    ctx_.builder().CreateStore(final_phi, grad_result_slot);
    ctx_.builder().CreateBr(grad_unified_exit);
    ctx_.builder().SetInsertPoint(grad_unified_exit);
    return gradientInPointShape(
        ctx_.builder().CreateLoad(ctx_.taggedValueType(), grad_result_slot),
        vector_val);
}


/**
 * @brief LE-12. Rewrite a `(list …)`-returning field's result into a Scheme
 *        vector, leaving every other result shape untouched.
 *
 * See the header for why this exists. The short version: the output dispatch
 * downstream is "VECTOR subtype, else tensor", so a cons cell was read as an
 * eshkol_tensor_t and its car/cdr words used as the dims/elements pointers.
 * docs/reference/ad/architecture.md already documents a list return as an
 * accepted field shape, so the fix is to accept it rather than to reject it.
 *
 * Uses eshkol_list_to_svec_raw (verbatim element copy), NOT the point-side
 * eshkol_list_to_svec (which forces every element to a double and would
 * silently replace each AD node with 0.0).
 *
 * @param out_tagged The field's result as a tagged value.
 * @param tag        Block-name prefix.
 * @return Tagged value guaranteed not to be a cons cell.
 */
llvm::Value* AutodiffCodegen::normalizeFieldOutputList(llvm::Value* out_tagged, const char* tag) {
    using namespace llvm;
    Function* fn = ctx_.builder().GetInsertBlock()->getParent();

    AllocaInst* slot;
    {
        IRBuilder<> eb(&fn->getEntryBlock(), fn->getEntryBlock().begin());
        slot = eb.CreateAlloca(ctx_.taggedValueType(), nullptr,
                               std::string(tag) + "_out_slot");
    }
    ctx_.builder().CreateStore(out_tagged, slot);

    BasicBlock* check_sub = BasicBlock::Create(ctx_.context(), std::string(tag) + "_out_check_sub", fn);
    BasicBlock* conv      = BasicBlock::Create(ctx_.context(), std::string(tag) + "_out_list_conv", fn);
    BasicBlock* done      = BasicBlock::Create(ctx_.context(), std::string(tag) + "_out_norm_done", fn);

    // Only a HEAP_PTR can carry a subtype header; anything else (CALLABLE AD
    // tensor, double, …) is already in a shape the callers handle.
    Value* base = tagged_.getBaseType(tagged_.getType(out_tagged));
    Value* is_heap = ctx_.builder().CreateICmpEQ(base,
        ConstantInt::get(ctx_.int8Type(), ESHKOL_VALUE_HEAP_PTR));
    ctx_.builder().CreateCondBr(is_heap, check_sub, done);

    ctx_.builder().SetInsertPoint(check_sub);
    Value* heap_ptr = tagged_.unpackPtr(out_tagged);
    Value* hdr = ctx_.builder().CreateGEP(ctx_.int8Type(), heap_ptr,
        ConstantInt::get(ctx_.int64Type(), eshkol::CodegenContext::headerFieldOffset(eshkol::CodegenContext::ObjectHeaderField::Subtype)));
    Value* subtype = ctx_.builder().CreateLoad(ctx_.int8Type(), hdr);
    Value* is_cons = ctx_.builder().CreateICmpEQ(subtype,
        ConstantInt::get(ctx_.int8Type(), HEAP_SUBTYPE_CONS));
    ctx_.builder().CreateCondBr(is_cons, conv, done);

    ctx_.builder().SetInsertPoint(conv);
    {
        Value* arena = ctx_.builder().CreateLoad(
            PointerType::getUnqual(ctx_.context()), ctx_.globalArena());
        Function* raw_fn = ctx_.module().getFunction("eshkol_list_to_svec_raw");
        if (!raw_fn) {
            FunctionType* ty = FunctionType::get(
                ctx_.builder().getPtrTy(),
                {ctx_.builder().getPtrTy(), ctx_.builder().getPtrTy()}, false);
            raw_fn = Function::Create(ty, Function::ExternalLinkage,
                "eshkol_list_to_svec_raw", &ctx_.module());
        }
        Value* svec = ctx_.builder().CreateCall(raw_fn, {arena, slot});
        Value* svec_int = ctx_.builder().CreatePtrToInt(svec, ctx_.int64Type());
        ctx_.builder().CreateStore(tagged_.packPtr(svec_int, ESHKOL_VALUE_HEAP_PTR), slot);
        ctx_.builder().CreateBr(done);
    }

    ctx_.builder().SetInsertPoint(done);
    return ctx_.builder().CreateLoad(ctx_.taggedValueType(), slot);
}


/**
 * @brief Compute the Jacobian matrix of a vector-valued function at a point,
 *        via reverse-mode AD.
 *
 * Resolves the target function (compile-time Function*, or a runtime closure
 * loaded from the symbol tables / REPL cross-module registry), then evaluates
 * the input point and normalizes it to tensor form (converting a Scheme
 * vector input by copying its tagged elements into a fresh tensor). The
 * function is called once with the raw (non-AD) point to determine the
 * output dimension m, validating that the output is a tensor, Scheme vector,
 * AD tensor, or CALLABLE (erroring otherwise). A `[m, n]` tensor is then
 * allocated for the Jacobian.
 *
 * For each output row i (0..m-1): a fresh AD tape (`jac_tape`, tracked via a
 * dedicated global pointer rather than the class's `current_tape_ptr_`, since
 * that member is compile-time C++ state and would be corrupted by a runtime
 * LLVM Value*) gets n freshly-initialized AD variable nodes wrapping the
 * input components, an AD tensor is built from them, and the function is
 * called with AD mode enabled to build the computational graph. The i-th
 * output component is extracted (handling both Scheme-vector and tensor
 * output layouts) and runtime-checked to see whether it is actually an AD
 * node (vs. a constant double, e.g. for a constant-output component) via a
 * heap-pointer/IEEE754-exponent heuristic. For each input j (0..n-1),
 * backpropagate() runs from that output node (skipped, defaulting to 0, if
 * the output element is not an AD node) and the gradient at variable j is
 * read off into `J[i, j] = ∂F_i/∂x_j`. The 2-D Jacobian tensor is returned
 * directly (bit-pattern-adjusted from double to the int64 tensor element
 * encoding).
 *
 * @param op The `jacobian` AST operation node (`op->jacobian_op.function` and
 *           `op->jacobian_op.point`).
 * @return Tagged 2-D tensor value (m x n Jacobian), or nullptr on failure
 *         (unresolved function, invalid point, or invalid/unrecognized output
 *         type from the function).
 */
llvm::Value* AutodiffCodegen::jacobian(const eshkol_operations_t* op) {
    PassModeScope pass_scope(*this);   // ADR-0027: this operator is its own pass
    using namespace llvm;
    if (!op->jacobian_op.function || !op->jacobian_op.point) {
        eshkol_error("Invalid jacobian operation - missing function or point");
        return nullptr;
    }
    
    // Use class member ctx_.tensorType() (shared by ALL tensor operations)
    // This prevents LLVM IR type conflicts from shadowing the class member
    
    eshkol_info("Computing Jacobian matrix using reverse-mode AD");
    
    // CRITICAL FIX: Must null-check before dyn_cast to avoid LLVM assertion
    Value* func = resolve_lambda_callback_(op->jacobian_op.function, 0, callback_context_);

    Function* func_ptr = func ? dyn_cast<Function>(func) : nullptr;

    // CLOSURE FALLBACK: if resolve_lambda_callback_ returned nullptr or a non-Function*
    // (e.g. the function is a top-level variable holding a runtime closure), load the
    // closure value from the symbol tables and call through closure_call_callback_.
    Value* closure_val = nullptr;
    if (!func_ptr) {
        const eshkol_ast_t* func_ast = op->jacobian_op.function;
        if (func_ast && func_ast->type == ESHKOL_VAR) {
            std::string func_name = func_ast->variable.id;
            Value* var_value = nullptr;

            // Try local symbol table first
            auto lit = symbol_table_->find(func_name);
            if (lit != symbol_table_->end() && lit->second) {
                var_value = lit->second;
            }
            // Try global symbol table (top-level defines)
            if (!var_value) {
                auto git = global_symbol_table_->find(func_name);
                if (git != global_symbol_table_->end() && git->second) {
                    var_value = git->second;
                }
            }
            // REPL MODE: look up in cross-evaluation symbol address registry
            if (!var_value && repl_mode_enabled_ && *repl_mode_enabled_) {
                std::lock_guard<std::mutex> lock(*repl_mutex_);
                auto repl_it = repl_symbol_addresses_->find(func_name);
                if (repl_it != repl_symbol_addresses_->end()) {
                    GlobalVariable* gv = ctx_.module().getGlobalVariable(func_name);
                    if (!gv) {
                        gv = new GlobalVariable(
                            ctx_.module(), ctx_.taggedValueType(), false,
                            GlobalValue::ExternalLinkage, nullptr, func_name);
                    }
                    var_value = gv;
                }
            }

            if (var_value) {
                if (isa<GlobalVariable>(var_value)) {
                    GlobalVariable* gv = cast<GlobalVariable>(var_value);
                    closure_val = ctx_.builder().CreateLoad(gv->getValueType(), gv);
                } else if (isa<AllocaInst>(var_value)) {
                    closure_val = ctx_.builder().CreateLoad(ctx_.taggedValueType(), var_value);
                } else if (isa<Argument>(var_value)) {
                    if (var_value->getType()->isPointerTy()) {
                        closure_val = ctx_.builder().CreateLoad(ctx_.taggedValueType(), var_value);
                    } else {
                        closure_val = var_value;
                    }
                } else if (var_value->getType() == ctx_.taggedValueType()) {
                    closure_val = var_value;
                }
            }
        }
        // A name with no storage binding of its own -- a named-let procedure,
        // which resolve_lambda_callback_ leaves to its closure value --
        // evaluates through the ordinary expression codegen.
        if (!closure_val && func_ast && func_ast->type == ESHKOL_VAR) {
            closure_val = resolveDifferentiandClosure(func_ast, "jacobian");
        }
        if (!closure_val) {
            eshkol_error("Failed to resolve function for Jacobian computation");
            return nullptr;
        }
    }
    
    llvm::Value* vector_val_raw = codegen_ast_callback_(op->jacobian_op.point, callback_context_);
    if (!vector_val_raw) {
        eshkol_error("Failed to evaluate Jacobian point");
        return nullptr;
    }

    // Get arena for OALR-compliant tensor allocation
    Value* arena_ptr = ctx_.currentArena();

    // CRITICAL FIX: Handle Scheme VECTOR_PTR - convert to tensor format
    // Get current function for basic blocks
    Function* current_func = ctx_.builder().GetInsertBlock()->getParent();

    // Convert TypedValue to tagged_value
    // Tensor literal fix: codegenTensor returns ptr-as-int64 which gets packed as INT64;
    // re-pack as HEAP_PTR so type dispatch correctly detects tensor subtype
    Value* vector_val = vector_val_raw;
    if (vector_val && vector_val->getType() != ctx_.taggedValueType()) {
        if (vector_val->getType()->isIntegerTy(64)) {
            if (op->jacobian_op.point->type == ESHKOL_TENSOR) {
                vector_val = tagged_.packPtr(vector_val, ESHKOL_VALUE_HEAP_PTR);
            } else {
                vector_val = tagged_.packInt64(vector_val, true);
            }
        } else if (vector_val->getType()->isDoubleTy()) {
            vector_val = tagged_.packDouble(vector_val);
        }
    }
    if (op->jacobian_op.point->type == ESHKOL_TENSOR) {
        Value* data_val = tagged_.unpackInt64(vector_val);
        vector_val = tagged_.packPtr(data_val, ESHKOL_VALUE_HEAP_PTR);
    }

    // ── ADR-0027: a jacobian nested in a live pass ───────────────────────
    // The reverse tape carries one raw double per node, so an enclosing
    // perturbation reaching the field (through the point or a capture) has
    // nowhere to live on it. While a forward pass is live, or when the point
    // carries a carrier, each column is a forward pass of its own through the
    // one seed/extract protocol (so it runs as a level when nested), and the
    // columns are assembled into a tensor of tagged numbers.
    BasicBlock* jac_final_bb = BasicBlock::Create(ctx_.context(), "jac_final", current_func);
    BasicBlock* jac_fwd_bb = BasicBlock::Create(ctx_.context(), "jac_fwd_columns", current_func);
    BasicBlock* jac_rev_bb = BasicBlock::Create(ctx_.context(), "jac_reverse", current_func);
    Value* jac_fwd_result = nullptr;
    BasicBlock* jac_fwd_exit = nullptr;
    {
        auto& fb = ctx_.builder();
        AllocaInst *jf_point, *jf_elem, *jf_arg, *jf_col, *jf_jac, *jf_idx;
        {
            IRBuilder<> eb(&current_func->getEntryBlock(), current_func->getEntryBlock().begin());
            jf_point = eb.CreateAlloca(ctx_.taggedValueType(), nullptr, "jacf_point");
            jf_elem  = eb.CreateAlloca(ctx_.taggedValueType(), nullptr, "jacf_elem");
            jf_arg   = eb.CreateAlloca(ctx_.taggedValueType(), nullptr, "jacf_arg");
            jf_col   = eb.CreateAlloca(ctx_.taggedValueType(), nullptr, "jacf_col");
            jf_jac   = eb.CreateAlloca(ctx_.taggedValueType(), nullptr, "jacf_jac");
            jf_idx   = eb.CreateAlloca(ctx_.int64Type(), nullptr, "jacf_idx");
        }
        fb.CreateStore(vector_val, jf_point);
        Value* live = fb.CreateCall(ctx_.module().getOrInsertFunction("eshkol_ad_point_has_carrier",
            FunctionType::get(ctx_.int32Type(), {ctx_.ptrType()}, false)), {jf_point});
        live = fb.CreateICmpNE(live, ConstantInt::get(ctx_.int32Type(), 0));
        if (GlobalVariable* gp = ctx_.adPertLevel())
            live = fb.CreateOr(live, fb.CreateICmpSGT(fb.CreateLoad(ctx_.int64Type(), gp),
                                                      ConstantInt::get(ctx_.int64Type(), 0)));
        if (GlobalVariable* gt = ctx_.adTowerActive())
            live = fb.CreateOr(live, fb.CreateICmpSGT(fb.CreateLoad(ctx_.int64Type(), gt),
                                                      ConstantInt::get(ctx_.int64Type(), 0)));
        fb.CreateCondBr(live, jac_fwd_bb, jac_rev_bb);

        fb.SetInsertPoint(jac_fwd_bb);
        Value* n = fb.CreateCall(ctx_.module().getOrInsertFunction("eshkol_ad_point_length",
            FunctionType::get(ctx_.int64Type(), {ctx_.ptrType()}, false)), {jf_point});
        fb.CreateStore(tagged_.packNull(), jf_jac);
        fb.CreateStore(ConstantInt::get(ctx_.int64Type(), 0), jf_idx);
        uint64_t fwd_arity = func_ptr ? adResolveValueArity(func_ptr, 0) : 1;
        BasicBlock* cond_bb = BasicBlock::Create(ctx_.context(), "jacf_cond", current_func);
        BasicBlock* body_bb = BasicBlock::Create(ctx_.context(), "jacf_body", current_func);
        BasicBlock* done_bb = BasicBlock::Create(ctx_.context(), "jacf_done", current_func);
        fb.CreateBr(cond_bb);
        fb.SetInsertPoint(cond_bb);
        Value* j = fb.CreateLoad(ctx_.int64Type(), jf_idx);
        fb.CreateCondBr(fb.CreateICmpSLT(j, n), body_bb, done_bb);
        fb.SetInsertPoint(body_bb);
        fb.CreateCall(ctx_.module().getOrInsertFunction("eshkol_ad_point_element",
            FunctionType::get(ctx_.voidType(), {ctx_.ptrType(), ctx_.int64Type(), ctx_.ptrType()}, false)),
            {jf_point, j, jf_elem});
        Value* jlevel = nullptr;
        Value* seeded = seedForwardAndPush(fb.CreateLoad(ctx_.taggedValueType(), jf_elem), &jlevel);
        fb.CreateStore(seeded, jf_elem);
        fb.CreateCall(ctx_.module().getOrInsertFunction("eshkol_ad_point_with",
            FunctionType::get(ctx_.voidType(),
                {ctx_.ptrType(), ctx_.ptrType(), ctx_.int64Type(), ctx_.ptrType(), ctx_.ptrType()}, false)),
            {getArenaPtr(), jf_point, j, jf_elem, jf_arg});
        Value* arg = fb.CreateLoad(ctx_.taggedValueType(), jf_arg);
        std::vector<Value*> args;
        if (fwd_arity > 1) {
            for (uint64_t p = 0; p < fwd_arity; p++) {
                fb.CreateCall(ctx_.module().getOrInsertFunction("eshkol_ad_point_element",
                    FunctionType::get(ctx_.voidType(), {ctx_.ptrType(), ctx_.int64Type(), ctx_.ptrType()}, false)),
                    {jf_arg, ConstantInt::get(ctx_.int64Type(), p), jf_col});
                args.push_back(fb.CreateLoad(ctx_.taggedValueType(), jf_col));
            }
        } else {
            args.push_back(arg);
        }
        Value* out;
        if (func_ptr) {
            resolveGradientCaptures(func_ptr, args, "jacobian-forward", op->jacobian_op.function);
            out = fb.CreateCall(func_ptr, args);
        } else {
            out = closure_call_callback_(closure_val, args, "jacobian-forward", callback_context_);
        }
        out = normalizeFieldOutputList(out, "jacf");
        Value* col = popAndExtractForward(out, jlevel);
        fb.CreateStore(col, jf_col);
        fb.CreateCall(ctx_.module().getOrInsertFunction("eshkol_ad_jacobian_store_column",
            FunctionType::get(ctx_.voidType(),
                {ctx_.ptrType(), ctx_.ptrType(), ctx_.int64Type(), ctx_.int64Type(), ctx_.ptrType()}, false)),
            {getArenaPtr(), jf_jac, n, fb.CreateLoad(ctx_.int64Type(), jf_idx), jf_col});
        fb.CreateStore(fb.CreateAdd(fb.CreateLoad(ctx_.int64Type(), jf_idx),
                                    ConstantInt::get(ctx_.int64Type(), 1)), jf_idx);
        fb.CreateBr(cond_bb);
        fb.SetInsertPoint(done_bb);
        jac_fwd_result = fb.CreateLoad(ctx_.taggedValueType(), jf_jac, "jacf_result");
        fb.CreateBr(jac_final_bb);
        jac_fwd_exit = fb.GetInsertBlock();
        fb.SetInsertPoint(jac_rev_bb);
    }
    // ADR-0057: what the reverse arm needs to decide, after its first entry,
    // whether an inner forward pass ran (the mixed-record counter moved) while
    // no other reverse pass encloses this one.
    FunctionCallee jac_mixed_count_fn = ctx_.module().getOrInsertFunction(
        "eshkol_ad_mixed_record_count", FunctionType::get(ctx_.int64Type(), {}, false));
    Value* jac_mixed_entry = ctx_.builder().CreateCall(jac_mixed_count_fn, {}, "jac_mixed_entry");
    Value* jac_outermost = ctx_.builder().CreateICmpEQ(
        ctx_.builder().CreateLoad(ctx_.ptrType(), ctx_.currentAdTape()),
        ConstantPointerNull::get(ctx_.ptrType()), "jac_outermost_reverse");

    Value* input_type = tagged_.getType(vector_val);
    Value* input_base_type = tagged_.getBaseType(input_type);

    // M1 CONSOLIDATION: Check for both HEAP_PTR (consolidated) and legacy VECTOR_PTR
    Value* is_heap_ptr = ctx_.builder().CreateICmpEQ(input_base_type,
        ConstantInt::get(ctx_.int8Type(), ESHKOL_VALUE_HEAP_PTR));
    Value* is_legacy_vector = ctx_.builder().CreateICmpEQ(input_base_type,
        ConstantInt::get(ctx_.int8Type(), ESHKOL_VALUE_HEAP_PTR));

    BasicBlock* jac_heap_dispatch = BasicBlock::Create(ctx_.context(), "jac_heap_dispatch", current_func);
    BasicBlock* jac_check_legacy = BasicBlock::Create(ctx_.context(), "jac_check_legacy", current_func);
    BasicBlock* jac_check_cons = BasicBlock::Create(ctx_.context(), "jac_check_cons", current_func);
    BasicBlock* jac_list_to_svec = BasicBlock::Create(ctx_.context(), "jac_list_to_svec", current_func);
    BasicBlock* jac_scheme_vector_input = BasicBlock::Create(ctx_.context(), "jac_scheme_vector", current_func);
    BasicBlock* jac_tensor_input = BasicBlock::Create(ctx_.context(), "jac_tensor_input", current_func);
    BasicBlock* jac_merge_input = BasicBlock::Create(ctx_.context(), "jac_merge_input", current_func);

    // ESH-0360: the scheme-vector path reads the point through this slot so a
    // (list …) point can be normalized to a Scheme vector before it (mirrors
    // gradient's grad_list_to_svec / hessian's hess_list_to_svec). The #343
    // cons→svec point normalization was applied to the scalar-output operators
    // (gradient/hessian) but NOT to the vector-field operators — a (list …) point
    // (HEAP_SUBTYPE_CONS) then fell through to the tensor path and its cons cell
    // was misread as [length][elems] → SIGSEGV (found by the P8 escape-closure
    // pillar; the identical point as #(…)/(vector …)/(tensor …)/VAR-bound worked).
    llvm::AllocaInst* jac_input_slot;
    {
        llvm::IRBuilder<> jb(&current_func->getEntryBlock(), current_func->getEntryBlock().begin());
        jac_input_slot = jb.CreateAlloca(ctx_.taggedValueType(), nullptr, "jac_input_pt");
    }
    ctx_.builder().CreateStore(vector_val, jac_input_slot);

    // First check for HEAP_PTR (consolidated format)
    ctx_.builder().CreateCondBr(is_heap_ptr, jac_heap_dispatch, jac_check_legacy);

    // HEAP_PTR dispatch - read subtype from header
    ctx_.builder().SetInsertPoint(jac_heap_dispatch);
    Value* jac_heap_ptr_val = tagged_.unpackPtr(vector_val);
    Value* jac_header_ptr = ctx_.builder().CreateGEP(ctx_.int8Type(), jac_heap_ptr_val, ConstantInt::get(ctx_.int64Type(), eshkol::CodegenContext::headerFieldOffset(eshkol::CodegenContext::ObjectHeaderField::Subtype)));
    Value* jac_subtype = ctx_.builder().CreateLoad(ctx_.int8Type(), jac_header_ptr);
    Value* jac_is_vec_subtype = ctx_.builder().CreateICmpEQ(jac_subtype, ConstantInt::get(ctx_.int8Type(), HEAP_SUBTYPE_VECTOR));
    ctx_.builder().CreateCondBr(jac_is_vec_subtype, jac_scheme_vector_input, jac_check_cons);

    // A (list …) point is a cons cell (HEAP_SUBTYPE_CONS): convert it to a Scheme
    // vector so it takes the same path as a (vector …) point, instead of being
    // misread as a tensor.
    ctx_.builder().SetInsertPoint(jac_check_cons);
    Value* jac_is_cons_subtype = ctx_.builder().CreateICmpEQ(jac_subtype, ConstantInt::get(ctx_.int8Type(), HEAP_SUBTYPE_CONS));
    ctx_.builder().CreateCondBr(jac_is_cons_subtype, jac_list_to_svec, jac_tensor_input);

    ctx_.builder().SetInsertPoint(jac_list_to_svec);
    {
        Value* l2s_arena = ctx_.currentArena();
        llvm::Function* l2s_fn = ctx_.module().getFunction("eshkol_list_to_svec");
        if (!l2s_fn) {
            llvm::FunctionType* l2s_ty = llvm::FunctionType::get(
                ctx_.builder().getPtrTy(),
                {ctx_.builder().getPtrTy(), ctx_.builder().getPtrTy()}, false);
            l2s_fn = llvm::Function::Create(l2s_ty, llvm::Function::ExternalLinkage,
                "eshkol_list_to_svec", &ctx_.module());
        }
        Value* jac_svec = ctx_.builder().CreateCall(l2s_fn, {l2s_arena, jac_input_slot});
        Value* jac_svec_int = ctx_.builder().CreatePtrToInt(jac_svec, ctx_.int64Type());
        Value* jac_svec_tagged = tagged_.packPtr(jac_svec_int, ESHKOL_VALUE_HEAP_PTR);
        ctx_.builder().CreateStore(jac_svec_tagged, jac_input_slot);
        ctx_.builder().CreateBr(jac_scheme_vector_input);
    }

    // Legacy VECTOR_PTR fallback
    ctx_.builder().SetInsertPoint(jac_check_legacy);
    ctx_.builder().CreateCondBr(is_legacy_vector, jac_scheme_vector_input, jac_tensor_input);

    // SCHEME VECTOR: Convert to tensor format
    ctx_.builder().SetInsertPoint(jac_scheme_vector_input);

    Value* jac_scheme_input_val = ctx_.builder().CreateLoad(ctx_.taggedValueType(), jac_input_slot);
    Value* jac_scheme_vec_ptr_int = tagged_.unpackInt64(jac_scheme_input_val);
    Value* jac_scheme_vec_ptr = ctx_.builder().CreateIntToPtr(jac_scheme_vec_ptr_int, ctx_.builder().getPtrTy());
    Value* jac_scheme_len_ptr = ctx_.builder().CreateBitCast(jac_scheme_vec_ptr, PointerType::getUnqual(ctx_.context()));
    Value* jac_scheme_len = ctx_.builder().CreateLoad(ctx_.int64Type(), jac_scheme_len_ptr);

    // Allocate tensor via arena (OALR compliant - no malloc)
    Value* jac_typed_scheme_tensor = ctx_.builder().CreateCall(mem_.getArenaAllocateTensorWithHeader(), {arena_ptr});

    // Set dimensions
    Value* jac_scheme_dims_size = ConstantInt::get(ctx_.int64Type(), sizeof(uint64_t));
    Value* jac_scheme_dims_ptr = ctx_.builder().CreateCall(mem_.getArenaAllocate(), {arena_ptr, jac_scheme_dims_size});
    Value* jac_typed_scheme_dims = ctx_.builder().CreatePointerCast(jac_scheme_dims_ptr, ctx_.builder().getPtrTy());
    ctx_.builder().CreateStore(jac_scheme_len, jac_typed_scheme_dims);

    ctx_.builder().CreateStore(jac_typed_scheme_dims, ctx_.builder().CreateStructGEP(ctx_.tensorType(), jac_typed_scheme_tensor, 0));
    ctx_.builder().CreateStore(ConstantInt::get(ctx_.int64Type(), 1),
        ctx_.builder().CreateStructGEP(ctx_.tensorType(), jac_typed_scheme_tensor, 1));
    ctx_.builder().CreateStore(jac_scheme_len, ctx_.builder().CreateStructGEP(ctx_.tensorType(), jac_typed_scheme_tensor, 3));

    // Allocate and copy elements
    Value* jac_scheme_elems_size = ctx_.builder().CreateMul(jac_scheme_len,
        ConstantInt::get(ctx_.int64Type(), sizeof(int64_t)));
    Value* jac_scheme_elems_ptr = ctx_.builder().CreateCall(mem_.getArenaAllocate(), {arena_ptr, jac_scheme_elems_size});
    Value* jac_typed_scheme_elems = ctx_.builder().CreatePointerCast(jac_scheme_elems_ptr, ctx_.builder().getPtrTy());
    ctx_.builder().CreateStore(jac_typed_scheme_elems, ctx_.builder().CreateStructGEP(ctx_.tensorType(), jac_typed_scheme_tensor, 2));

    // Copy elements loop
    Value* jac_scheme_elem_base = ctx_.builder().CreateGEP(ctx_.int8Type(), jac_scheme_vec_ptr,
        ConstantInt::get(ctx_.int64Type(), 8));
    Value* jac_scheme_elem_base_typed = ctx_.builder().CreateBitCast(jac_scheme_elem_base, PointerType::getUnqual(ctx_.context()));

    BasicBlock* jac_svec_copy_cond = BasicBlock::Create(ctx_.context(), "jac_svec_copy_cond", current_func);
    BasicBlock* jac_svec_copy_body = BasicBlock::Create(ctx_.context(), "jac_svec_copy_body", current_func);
    BasicBlock* jac_svec_copy_done = BasicBlock::Create(ctx_.context(), "jac_svec_copy_done", current_func);

    Value* jac_svec_copy_i = ctx_.builder().CreateAlloca(ctx_.int64Type(), nullptr, "jac_svec_copy_i");
    ctx_.builder().CreateStore(ConstantInt::get(ctx_.int64Type(), 0), jac_svec_copy_i);
    ctx_.builder().CreateBr(jac_svec_copy_cond);

    ctx_.builder().SetInsertPoint(jac_svec_copy_cond);
    Value* jac_svec_i = ctx_.builder().CreateLoad(ctx_.int64Type(), jac_svec_copy_i);
    Value* jac_svec_cond = ctx_.builder().CreateICmpULT(jac_svec_i, jac_scheme_len);
    ctx_.builder().CreateCondBr(jac_svec_cond, jac_svec_copy_body, jac_svec_copy_done);

    ctx_.builder().SetInsertPoint(jac_svec_copy_body);
    Value* jac_svec_src_ptr = ctx_.builder().CreateGEP(ctx_.taggedValueType(), jac_scheme_elem_base_typed, jac_svec_i);
    Value* jac_svec_tagged_elem = ctx_.builder().CreateLoad(ctx_.taggedValueType(), jac_svec_src_ptr);
    Value* jac_svec_double_val = adPointToDouble(jac_svec_tagged_elem, "jacobian");   // ESH-0393
    Value* jac_svec_as_int64 = ctx_.builder().CreateBitCast(jac_svec_double_val, ctx_.int64Type());
    Value* jac_svec_dst_ptr = ctx_.builder().CreateGEP(ctx_.int64Type(), jac_typed_scheme_elems, jac_svec_i);
    ctx_.builder().CreateStore(jac_svec_as_int64, jac_svec_dst_ptr);
    Value* jac_svec_next_i = ctx_.builder().CreateAdd(jac_svec_i, ConstantInt::get(ctx_.int64Type(), 1));
    ctx_.builder().CreateStore(jac_svec_next_i, jac_svec_copy_i);
    ctx_.builder().CreateBr(jac_svec_copy_cond);

    ctx_.builder().SetInsertPoint(jac_svec_copy_done);
    Value* jac_scheme_tensor_int = ctx_.builder().CreatePtrToInt(jac_typed_scheme_tensor, ctx_.int64Type());
    Value* jac_scheme_vector_tagged = tagged_.packPtr(jac_scheme_tensor_int, ESHKOL_VALUE_HEAP_PTR);
    ctx_.builder().CreateBr(jac_merge_input);
    BasicBlock* jac_scheme_exit = ctx_.builder().GetInsertBlock();

    // TENSOR INPUT: Use as-is
    ctx_.builder().SetInsertPoint(jac_tensor_input);
    ctx_.builder().CreateBr(jac_merge_input);
    BasicBlock* jac_tensor_exit = ctx_.builder().GetInsertBlock();

    // MERGE
    ctx_.builder().SetInsertPoint(jac_merge_input);
    PHINode* jac_actual_input = ctx_.builder().CreatePHI(ctx_.taggedValueType(), 2, "jac_input");
    jac_actual_input->addIncoming(jac_scheme_vector_tagged, jac_scheme_exit);
    jac_actual_input->addIncoming(vector_val, jac_tensor_exit);

    // Extract tensor pointer from merged input
    Value* vector_ptr_int = tagged_.unpackInt64(jac_actual_input);

    // Extract input dimension n from input vector
    Value* input_ptr = ctx_.builder().CreateIntToPtr(vector_ptr_int, ctx_.builder().getPtrTy());
    
    Value* input_dims_field = ctx_.builder().CreateStructGEP(ctx_.tensorType(), input_ptr, 0);
    Value* input_dims_ptr = ctx_.builder().CreateLoad(PointerType::getUnqual(ctx_.context()), input_dims_field);
    Value* typed_input_dims = ctx_.builder().CreatePointerCast(input_dims_ptr, ctx_.builder().getPtrTy());
    
    Value* input_elements_field = ctx_.builder().CreateStructGEP(ctx_.tensorType(), input_ptr, 2);
    Value* input_elements_ptr = ctx_.builder().CreateLoad(PointerType::getUnqual(ctx_.context()), input_elements_field);
    Value* typed_input_elements = ctx_.builder().CreatePointerCast(input_elements_ptr, ctx_.builder().getPtrTy());
    
    Value* n_ptr = ctx_.builder().CreateGEP(ctx_.int64Type(), typed_input_dims,
        ConstantInt::get(ctx_.int64Type(), 0));
    Value* n = ctx_.builder().CreateLoad(ctx_.int64Type(), n_ptr);

    // Call function once to determine output dimension m
    // CRITICAL FIX: Pack as TENSOR_PTR not INT64, so identity lambdas preserve type
    Value* vector_tagged = tagged_.packPtr(vector_ptr_int, ESHKOL_VALUE_HEAP_PTR);

    // ── LE-12: resolve the field's ARITY, exactly as gradient does ──────────
    //
    // The documented convention (docs/reference/ad/operators.md:30, and every
    // worked example in the doc set) is a ONE-argument field that unpacks the
    // point with `vref`: (lambda (v) (vector (vref v 1) ...)). That shape is
    // what this operator has always emitted — one argument, always.
    //
    // The VM, however, resolves the field's arity and ALSO accepts the N-arg
    // spread form (as native's own `gradient` already does; see PARITY.tsv
    // op:GRADIENT "arity-resolved (scalar / N-arg spread / arity-1
    // whole-vector)"). Passing the whole point to a 3-parameter field is not a
    // wrong ANSWER here, it is an unbuildable module: the LLVM verifier rejects
    // it with "Incorrect number of arguments passed to called function". So the
    // two engines disagreed on which programs exist at all, which is what kept
    // op:CURL out of the cross-engine differential.
    //
    // Resolving the arity here makes the rule identical on both engines and
    // makes the documented arity-1 form the unchanged default: arity <= 1 still
    // takes the whole point.
    uint64_t jac_func_arity = 0;
    if (func_ptr) {
        std::string jac_arity_key = func_ptr->getName().str();
        // REPL hot-reload strips __rv<n> from the LLVM name — same normalization
        // the gradient path applies before consulting the arity table.
        auto jac_rv = jac_arity_key.rfind("__rv");
        if (jac_rv != std::string::npos && jac_rv + 4 < jac_arity_key.size() &&
            jac_arity_key.find_first_not_of("0123456789", jac_rv + 4) == std::string::npos) {
            jac_arity_key.erase(jac_rv);
        }
        if (function_arity_table_) {
            auto jac_ait = function_arity_table_->find(jac_arity_key);
            if (jac_ait != function_arity_table_->end()) jac_func_arity = jac_ait->second;
        }
        // Trust the resolved signature over the (regeneration-fragile) table.
        jac_func_arity = adResolveValueArity(func_ptr, jac_func_arity);
    }

    Value* test_output_tagged;
    if (func_ptr) {
        // Compile-time resolved function: direct call with explicit captures
        std::vector<Value*> test_call_args;
        if (jac_func_arity > 1) {
            // N-arg spread: hand the field its components as separate scalars.
            // The merged input is in tensor form, so elements[p] is the int64
            // bit pattern of the p-th coordinate.
            for (uint64_t p = 0; p < jac_func_arity; p++) {
                Value* ep = ctx_.builder().CreateGEP(ctx_.int64Type(), typed_input_elements,
                    ConstantInt::get(ctx_.int64Type(), p));
                Value* bits = ctx_.builder().CreateLoad(ctx_.int64Type(), ep);
                test_call_args.push_back(
                    tagged_.packDouble(ctx_.builder().CreateBitCast(bits, ctx_.doubleType())));
            }
        } else {
            test_call_args.push_back(vector_tagged);
        }
        // The capture parameters follow however many user arguments the field
        // takes (one point, or a spread of coordinates).
        resolveGradientCaptures(func_ptr, test_call_args, "jacobian-test", op->jacobian_op.function);
        test_output_tagged = ctx_.builder().CreateCall(func_ptr, test_call_args);
    } else {
        // Runtime closure path — captures are embedded inside the closure struct.
        //
        // This path passes the point WHOLE, i.e. it implements the arity-1
        // convention only. That is the documented shape (operators.md:30) and
        // the one every doc example uses, so the documented program works when
        // the field arrives as a runtime closure; the N-arg SPREAD form does
        // not, because the closure's arity is only known at run time and
        // spreading it would need the compile-time arity switch the gradient
        // path has ("gradient: runtime-closure arity spread helper"). Recorded
        // rather than silently narrowed: a spread field reached through a
        // callable parameter is a known limitation of jacobian/divergence/curl,
        // not of the operator's contract.
        test_output_tagged = closure_call_callback_(closure_val, {vector_tagged}, "jacobian-test", callback_context_);
    }

    // LE-12: a field written (lambda (v) (list …)) returns a cons cell. Rewrite
    // it to a Scheme vector BEFORE the shape dispatch below, which would
    // otherwise fall through to the tensor arm and read the cons cell's car/cdr
    // words as the tensor's dims/elements pointers.
    test_output_tagged = normalizeFieldOutputList(test_output_tagged, "jac_test");
    // A dense reverse-mode tensor result is published as a CALLABLE AD node.
    // Resolve it to its tensor projection before inspecting the output shape;
    // treating the callable payload as a tensor struct here used to segfault
    // jacobian for functions returning matmul results (SW-187).
    test_output_tagged = tagged_.resolveDenseTensorNode(test_output_tagged);

    // ENHANCED TYPE CHECK: Accept tensors, AD tensors, AND Scheme vectors as valid outputs
    Value* output_type = tagged_.getType(test_output_tagged);
    Value* output_base_type = tagged_.getBaseType(output_type);

    // M1 CONSOLIDATION: Check for valid output types
    // For HEAP_PTR, we need to check the subtype to distinguish vector (2) from tensor (3)
    Value* output_is_heap_ptr = ctx_.builder().CreateICmpEQ(output_base_type,
        ConstantInt::get(ctx_.int8Type(), ESHKOL_VALUE_HEAP_PTR));
    Value* output_is_callable = ctx_.builder().CreateICmpEQ(output_base_type,
        ConstantInt::get(ctx_.int8Type(), ESHKOL_VALUE_CALLABLE));

    // Any HEAP_PTR or CALLABLE is a valid vector type (tensor or vector)
    Value* output_has_vector_type = ctx_.builder().CreateOr(output_is_heap_ptr, output_is_callable);

    // Create blocks for validation flow
    BasicBlock* output_valid_block = BasicBlock::Create(ctx_.context(), "jac_output_valid", current_func);
    BasicBlock* output_invalid_block = BasicBlock::Create(ctx_.context(), "jac_output_invalid", current_func);
    BasicBlock* jac_return_block = BasicBlock::Create(ctx_.context(), "jac_return", current_func);

    ctx_.builder().CreateCondBr(output_has_vector_type, output_valid_block, output_invalid_block);

    // Invalid output: raise. This block is only reached for genuinely invalid
    // types (NULL, INT64, DOUBLE, CONS_PTR), i.e. `jacobian` applied to a
    // function that is not vector-valued, and it cannot produce a Jacobian at
    // all — the output dimension m is read from the test call's result.
    //
    // The diagnostic used to be emitted only `if (printf_func_for_error)` after
    // ctx_.lookupFunction("printf"), which never resolves (printf is not in this
    // function table), so the block fell straight through to the PHI and
    // `(jacobian scalar-fn v)` returned the exact integer 0 with no message at
    // all — indistinguishable from a real result in downstream arithmetic. The
    // mirror-image case on the gradient side (a vector-valued function passed to
    // `gradient`) already reports and terminates, so this now does too, and
    // points at the operator that does accept this shape.
    ctx_.builder().SetInsertPoint(output_invalid_block);
    Value* jac_type_as_int = ctx_.builder().CreateZExt(output_base_type, ctx_.int64Type());
    ctx_.emitRaiseFmt(
        "jacobian: function returned a non-vector value (runtime type %lld); "
        "jacobian is defined for vector-valued functions (R^n -> R^m). "
        "Use gradient for scalar-valued functions.",
        {jac_type_as_int});

    // Valid output: Handle both tensor and Scheme vector formats
    ctx_.builder().SetInsertPoint(output_valid_block);


    // Branch based on whether output is Scheme vector or tensor
    // For HEAP_PTR, check subtype to distinguish vector (2) from tensor (3)
    BasicBlock* jac_output_check_subtype = BasicBlock::Create(ctx_.context(), "jac_output_check_subtype", current_func);
    BasicBlock* jac_output_scheme_vec = BasicBlock::Create(ctx_.context(), "jac_output_scheme_vec", current_func);
    BasicBlock* jac_output_tensor = BasicBlock::Create(ctx_.context(), "jac_output_tensor", current_func);
    BasicBlock* jac_output_merge = BasicBlock::Create(ctx_.context(), "jac_output_merge", current_func);

    // If HEAP_PTR, check subtype; otherwise go to tensor path (AD_TENSOR/CALLABLE)
    ctx_.builder().CreateCondBr(output_is_heap_ptr, jac_output_check_subtype, jac_output_tensor);

    // Check subtype in header to distinguish Scheme vector from tensor
    ctx_.builder().SetInsertPoint(jac_output_check_subtype);
    Value* test_out_ptr_int = tagged_.unpackInt64(test_output_tagged);
    Value* test_out_ptr = ctx_.builder().CreateIntToPtr(test_out_ptr_int, ctx_.builder().getPtrTy());
    Value* test_out_header_ptr = ctx_.builder().CreateGEP(ctx_.int8Type(), test_out_ptr, ConstantInt::get(ctx_.int64Type(), eshkol::CodegenContext::headerFieldOffset(eshkol::CodegenContext::ObjectHeaderField::Subtype)));
    Value* test_out_subtype = ctx_.builder().CreateLoad(ctx_.int8Type(), test_out_header_ptr);
    Value* test_out_is_svec = ctx_.builder().CreateICmpEQ(test_out_subtype, ConstantInt::get(ctx_.int8Type(), HEAP_SUBTYPE_VECTOR));
    ctx_.builder().CreateCondBr(test_out_is_svec, jac_output_scheme_vec, jac_output_tensor);

    // SCHEME VECTOR OUTPUT: Extract dimension directly from vector length
    ctx_.builder().SetInsertPoint(jac_output_scheme_vec);
    Value* jac_out_svec_ptr_int = tagged_.unpackInt64(test_output_tagged);
    Value* jac_out_svec_ptr = ctx_.builder().CreateIntToPtr(jac_out_svec_ptr_int, ctx_.builder().getPtrTy());
    Value* jac_out_svec_len_ptr = ctx_.builder().CreateBitCast(jac_out_svec_ptr, PointerType::getUnqual(ctx_.context()));
    Value* jac_out_svec_m = ctx_.builder().CreateLoad(ctx_.int64Type(), jac_out_svec_len_ptr);
    ctx_.builder().CreateBr(jac_output_merge);
    BasicBlock* jac_out_svec_exit = ctx_.builder().GetInsertBlock();

    // TENSOR OUTPUT: Extract dimension from tensor structure
    ctx_.builder().SetInsertPoint(jac_output_tensor);
    Value* test_output_int = tagged_.unpackInt64(test_output_tagged);
    Value* test_output_ptr = ctx_.builder().CreateIntToPtr(test_output_int, ctx_.builder().getPtrTy());

    Value* output_dims_field = ctx_.builder().CreateStructGEP(ctx_.tensorType(), test_output_ptr, 0);
    Value* output_dims_ptr = ctx_.builder().CreateLoad(PointerType::getUnqual(ctx_.context()), output_dims_field);

    Value* typed_output_dims = ctx_.builder().CreatePointerCast(output_dims_ptr, ctx_.builder().getPtrTy());

    Value* m_ptr = ctx_.builder().CreateGEP(ctx_.int64Type(), typed_output_dims,
        ConstantInt::get(ctx_.int64Type(), 0));

    Value* jac_out_tensor_m = ctx_.builder().CreateLoad(ctx_.int64Type(), m_ptr);
    ctx_.builder().CreateBr(jac_output_merge);
    BasicBlock* jac_out_tensor_exit = ctx_.builder().GetInsertBlock();

    // MERGE: Get m from whichever path we took
    ctx_.builder().SetInsertPoint(jac_output_merge);
    PHINode* m = ctx_.builder().CreatePHI(ctx_.int64Type(), 2, "jac_output_m");
    m->addIncoming(jac_out_svec_m, jac_out_svec_exit);
    m->addIncoming(jac_out_tensor_m, jac_out_tensor_exit);
    
    // Allocate Jacobian matrix via arena (OALR compliant - no malloc)
    Value* typed_jac_ptr = ctx_.builder().CreateCall(mem_.getArenaAllocateTensorWithHeader(), {arena_ptr});

    // Set dimensions [m, n]
    Value* jac_dims_size = ctx_.builder().CreateMul(
        ConstantInt::get(ctx_.int64Type(), 2),
        ConstantInt::get(ctx_.int64Type(), sizeof(uint64_t)));
    Value* jac_dims_ptr = ctx_.builder().CreateCall(mem_.getArenaAllocate(), {arena_ptr, jac_dims_size});
    Value* typed_jac_dims = ctx_.builder().CreatePointerCast(jac_dims_ptr, ctx_.builder().getPtrTy());

    ctx_.builder().CreateStore(m, typed_jac_dims);
    Value* jac_dim1_slot = ctx_.builder().CreateGEP(ctx_.int64Type(), typed_jac_dims,
        ConstantInt::get(ctx_.int64Type(), 1));
    ctx_.builder().CreateStore(n, jac_dim1_slot);

    // Store dimensions in tensor
    Value* jac_dims_field = ctx_.builder().CreateStructGEP(ctx_.tensorType(), typed_jac_ptr, 0);
    ctx_.builder().CreateStore(typed_jac_dims, jac_dims_field);

    // Set num_dimensions = 2
    Value* jac_num_dims_field = ctx_.builder().CreateStructGEP(ctx_.tensorType(), typed_jac_ptr, 1);
    ctx_.builder().CreateStore(ConstantInt::get(ctx_.int64Type(), 2), jac_num_dims_field);

    // Set total_elements = m * n
    Value* total_elems = ctx_.builder().CreateMul(m, n);
    Value* jac_total_field = ctx_.builder().CreateStructGEP(ctx_.tensorType(), typed_jac_ptr, 3);
    ctx_.builder().CreateStore(total_elems, jac_total_field);

    // Allocate elements array (m*n doubles)
    Value* jac_elems_size = ctx_.builder().CreateMul(total_elems,
        ConstantInt::get(ctx_.int64Type(), sizeof(double)));
    Value* jac_elems_ptr = ctx_.builder().CreateCall(mem_.getArenaAllocate(), {arena_ptr, jac_elems_size});
    Value* typed_jac_elems = ctx_.builder().CreatePointerCast(jac_elems_ptr, ctx_.builder().getPtrTy());
    
    Value* jac_elems_field = ctx_.builder().CreateStructGEP(ctx_.tensorType(), typed_jac_ptr, 2);
    ctx_.builder().CreateStore(typed_jac_elems, jac_elems_field);

    BasicBlock* outer_cond = BasicBlock::Create(ctx_.context(), "jac_outer_cond", current_func);
    BasicBlock* outer_body = BasicBlock::Create(ctx_.context(), "jac_outer_body", current_func);
    BasicBlock* inner_cond = BasicBlock::Create(ctx_.context(), "jac_inner_cond", current_func);
    BasicBlock* inner_body = BasicBlock::Create(ctx_.context(), "jac_inner_body", current_func);
    BasicBlock* inner_exit = BasicBlock::Create(ctx_.context(), "jac_inner_exit", current_func);
    BasicBlock* outer_exit = BasicBlock::Create(ctx_.context(), "jac_outer_exit", current_func);

    Value* out_idx = ctx_.builder().CreateAlloca(ctx_.int64Type(), nullptr, "out_idx");
    ctx_.builder().CreateStore(ConstantInt::get(ctx_.int64Type(), 0), out_idx);

    ctx_.builder().CreateBr(outer_cond);
    
    // Outer: i_out < m
    ctx_.builder().SetInsertPoint(outer_cond);
    Value* i_out = ctx_.builder().CreateLoad(ctx_.int64Type(), out_idx);
    Value* i_out_less_m = ctx_.builder().CreateICmpULT(i_out, m);
    ctx_.builder().CreateCondBr(i_out_less_m, outer_body, outer_exit);
    
    ctx_.builder().SetInsertPoint(outer_body);

    Value* in_idx = ctx_.builder().CreateAlloca(ctx_.int64Type(), nullptr, "in_idx");
    ctx_.builder().CreateStore(ConstantInt::get(ctx_.int64Type(), 0), in_idx);
    ctx_.builder().CreateBr(inner_cond);
    
    // Inner: j_in < n
    ctx_.builder().SetInsertPoint(inner_cond);
    Value* j_in = ctx_.builder().CreateLoad(ctx_.int64Type(), in_idx);
    Value* j_in_less_n = ctx_.builder().CreateICmpULT(j_in, n);
    ctx_.builder().CreateCondBr(j_in_less_n, inner_body, inner_exit);
    
    // Compute ∂Fᵢ/∂xⱼ
    ctx_.builder().SetInsertPoint(inner_body);

    // arena_ptr defined at function start
    Value* jac_tape = ctx_.builder().CreateCall(mem_.getArenaAllocateTape(),
        {arena_ptr, ConstantInt::get(ctx_.int64Type(), 1024)});
    Value* jac_tape_arena = ctx_.builder().CreateCall(mem_.getArenaTapeOwner(),
        {jac_tape});
    
    // CRITICAL FIX: Use global AD tape pointer, not member variable!
    // current_tape_ptr is compile-time C++ state, jac_tape is runtime LLVM Value*
    // Assigning Value* to member variable corrupts memory - use global instead
    ctx_.builder().CreateStore(jac_tape, ctx_.currentAdTape());
    
    // Create n AD variable nodes via arena (OALR compliant - no malloc)
    Value* jac_var_nodes_size = ctx_.builder().CreateMul(n,
        ConstantInt::get(ctx_.int64Type(), sizeof(void*)));
    Value* jac_var_nodes = ctx_.builder().CreateCall(mem_.getArenaAllocate(), {jac_tape_arena, jac_var_nodes_size});
    Value* typed_jac_var_nodes = ctx_.builder().CreatePointerCast(jac_var_nodes, ctx_.builder().getPtrTy());
    
    // Initialize all variable nodes with input values
    BasicBlock* jac_init_cond = BasicBlock::Create(ctx_.context(), "jac_init_cond", current_func);
    BasicBlock* jac_init_body = BasicBlock::Create(ctx_.context(), "jac_init_body", current_func);
    BasicBlock* jac_init_exit = BasicBlock::Create(ctx_.context(), "jac_init_exit", current_func);
    
    Value* jac_init_idx = ctx_.builder().CreateAlloca(ctx_.int64Type(), nullptr, "jac_init_idx");
    ctx_.builder().CreateStore(ConstantInt::get(ctx_.int64Type(), 0), jac_init_idx);

    ctx_.builder().CreateBr(jac_init_cond);
    
    ctx_.builder().SetInsertPoint(jac_init_cond);
    Value* jac_init_i = ctx_.builder().CreateLoad(ctx_.int64Type(), jac_init_idx);
    Value* jac_init_less = ctx_.builder().CreateICmpULT(jac_init_i, n);
    ctx_.builder().CreateCondBr(jac_init_less, jac_init_body, jac_init_exit);
    
    ctx_.builder().SetInsertPoint(jac_init_body);

    // CRITICAL FIX: Tensor elements stored as int64, load as int64 then convert
    Value* jac_elem_ptr = ctx_.builder().CreateGEP(ctx_.int64Type(),
        typed_input_elements, jac_init_i);
    Value* jac_elem_int64 = ctx_.builder().CreateLoad(ctx_.int64Type(), jac_elem_ptr);

    // FIX 1b: BitCast preserves IEEE754 bits, SIToFP corrupts them
    Value* jac_elem_val = ctx_.builder().CreateBitCast(jac_elem_int64, ctx_.doubleType());
    Value* jac_var_node = createADVariableInArena(jac_elem_val, jac_tape_arena);
    
    Value* jac_node_slot = ctx_.builder().CreateGEP(PointerType::getUnqual(ctx_.context()),
        typed_jac_var_nodes, jac_init_i);
    ctx_.builder().CreateStore(jac_var_node, jac_node_slot);
    
    Value* jac_next_init = ctx_.builder().CreateAdd(jac_init_i, ConstantInt::get(ctx_.int64Type(), 1));
    ctx_.builder().CreateStore(jac_next_init, jac_init_idx);
    ctx_.builder().CreateBr(jac_init_cond);
    
    ctx_.builder().SetInsertPoint(jac_init_exit);
    
    // Build AD tensor for function call via arena (OALR compliant - no malloc)
    Value* typed_jac_ad_tensor = ctx_.builder().CreateCall(mem_.getArenaAllocateTensorWithHeader(), {jac_tape_arena});

    // Set AD tensor structure
    Value* jac_ad_dims_size = ConstantInt::get(ctx_.int64Type(), sizeof(uint64_t));
    Value* jac_ad_dims_ptr = ctx_.builder().CreateCall(mem_.getArenaAllocate(), {jac_tape_arena, jac_ad_dims_size});
    Value* typed_jac_ad_dims = ctx_.builder().CreatePointerCast(jac_ad_dims_ptr, ctx_.builder().getPtrTy());

    ctx_.builder().CreateStore(n, typed_jac_ad_dims);

    // Set tensor fields directly
    ctx_.builder().CreateStore(typed_jac_ad_dims,
        ctx_.builder().CreateStructGEP(ctx_.tensorType(), typed_jac_ad_tensor, 0));
    ctx_.builder().CreateStore(ConstantInt::get(ctx_.int64Type(), 1),
        ctx_.builder().CreateStructGEP(ctx_.tensorType(), typed_jac_ad_tensor, 1));
    ctx_.builder().CreateStore(n,
        ctx_.builder().CreateStructGEP(ctx_.tensorType(), typed_jac_ad_tensor, 3));

    // Allocate elements via arena
    Value* jac_ad_elems_size = ctx_.builder().CreateMul(n,
        ConstantInt::get(ctx_.int64Type(), sizeof(uint64_t)));
    Value* jac_ad_elems_ptr = ctx_.builder().CreateCall(mem_.getArenaAllocate(), {jac_tape_arena, jac_ad_elems_size});
    Value* typed_jac_ad_elems = ctx_.builder().CreatePointerCast(jac_ad_elems_ptr, ctx_.builder().getPtrTy());
    
    ctx_.builder().CreateStore(typed_jac_ad_elems,
        ctx_.builder().CreateStructGEP(ctx_.tensorType(), typed_jac_ad_tensor, 2));

    // Copy nodes
    BasicBlock* jac_copy_cond = BasicBlock::Create(ctx_.context(), "jac_copy_cond", current_func);
    BasicBlock* jac_copy_body = BasicBlock::Create(ctx_.context(), "jac_copy_body", current_func);
    BasicBlock* jac_copy_exit = BasicBlock::Create(ctx_.context(), "jac_copy_exit", current_func);
    
    Value* jac_copy_idx = ctx_.builder().CreateAlloca(ctx_.int64Type(), nullptr, "jac_copy_idx");
    ctx_.builder().CreateStore(ConstantInt::get(ctx_.int64Type(), 0), jac_copy_idx);
    ctx_.builder().CreateBr(jac_copy_cond);
    
    ctx_.builder().SetInsertPoint(jac_copy_cond);
    Value* jac_copy_i = ctx_.builder().CreateLoad(ctx_.int64Type(), jac_copy_idx);
    Value* jac_copy_less = ctx_.builder().CreateICmpULT(jac_copy_i, n);
    ctx_.builder().CreateCondBr(jac_copy_less, jac_copy_body, jac_copy_exit);
    
    ctx_.builder().SetInsertPoint(jac_copy_body);

    Value* jac_src_slot = ctx_.builder().CreateGEP(PointerType::getUnqual(ctx_.context()),
        typed_jac_var_nodes, jac_copy_i);
    Value* jac_src_node = ctx_.builder().CreateLoad(PointerType::getUnqual(ctx_.context()), jac_src_slot);

    Value* jac_node_int = ctx_.builder().CreatePtrToInt(jac_src_node, ctx_.int64Type());

    Value* jac_dst_slot = ctx_.builder().CreateGEP(ctx_.int64Type(),
        typed_jac_ad_elems, jac_copy_i);
    ctx_.builder().CreateStore(jac_node_int, jac_dst_slot);
    
    Value* jac_next_copy = ctx_.builder().CreateAdd(jac_copy_i, ConstantInt::get(ctx_.int64Type(), 1));
    ctx_.builder().CreateStore(jac_next_copy, jac_copy_idx);
    ctx_.builder().CreateBr(jac_copy_cond);

    ctx_.builder().SetInsertPoint(jac_copy_exit);
    
    // Call function to get output
    Value* jac_ad_tensor_int = ctx_.builder().CreatePtrToInt(typed_jac_ad_tensor, ctx_.int64Type());
    // CRITICAL FIX: Pack as TENSOR_PTR not INT64, so identity lambdas preserve type
    Value* jac_ad_tensor_tagged = tagged_.packPtr(jac_ad_tensor_int, ESHKOL_VALUE_HEAP_PTR);

    // PHASE 1 FIX: Set AD mode flag to true before calling lambda
    ctx_.builder().CreateStore(ConstantInt::get(ctx_.int1Type(), 1), ctx_.adModeActive());

    // ESH-0120: forward-over-reverse. If F's body differentiates THROUGH an inner
    // forward-mode `derivative`/`gradient` whose integrand captures this column's
    // input variable (e.g. (jacobian (lambda (v) (vector (derivative (lambda (x)
    // (* (vref v 0) x x)) 2.0))) ...)), the inner forward pass must record its
    // dependence on x_j back onto THIS Jacobian tape — otherwise the inner
    // derivative materializes as a tape-disconnected constant and the outer
    // backprop reads a silent zero. Publish x_j as the active reverse seed so
    // maybeJetLiftTapeOperand seeds its ep slot and popAndExtractForward records
    // the exact mixed partial (eshkol_ad_mixed_record) — the SAME machinery the
    // reverse-mode `gradient` path uses (ESH-0093/0117). Harmless for ordinary
    // functions: with no live forward perturbation the seed is never read.
    Value* jac_seed_slot = ctx_.builder().CreateGEP(PointerType::getUnqual(ctx_.context()),
        typed_jac_var_nodes, j_in);
    Value* jac_seed_node = ctx_.builder().CreateLoad(PointerType::getUnqual(ctx_.context()), jac_seed_slot);
    FunctionCallee jac_seed_swap = ctx_.module().getOrInsertFunction(
        "eshkol_ad_seed_swap",
        FunctionType::get(ctx_.ptrType(), {ctx_.ptrType()}, false));
    Value* jac_saved_seed = ctx_.builder().CreateCall(jac_seed_swap, {jac_seed_node});
    // ADR-0057: the first entry of an outermost Jacobian may be retried as
    // forward columns, so an inner reverse pass that meets this tape defers.
    Value* jac_retry_saved = emitRetryArm(ctx_, ctx_.builder().CreateSelect(
        ctx_.builder().CreateAnd(jac_outermost, ctx_.builder().CreateAnd(
            ctx_.builder().CreateICmpEQ(i_out, ConstantInt::get(ctx_.int64Type(), 0)),
            ctx_.builder().CreateICmpEQ(j_in, ConstantInt::get(ctx_.int64Type(), 0)))),
        jac_tape, ConstantPointerNull::get(ctx_.ptrType())));

    Value* jac_output_tagged;
    if (func_ptr) {
        // Compile-time resolved function: direct call with explicit captures
        std::vector<Value*> jac_call_args;
        if (jac_func_arity > 1) {
            // LE-12: same arity rule as the test call above. Each element of the
            // AD tensor is an AD NODE pointer, so it is handed over tagged
            // CALLABLE — mirroring the reverse-mode gradient's spread path.
            for (uint64_t p = 0; p < jac_func_arity; p++) {
                Value* node_ptr = ctx_.builder().CreateGEP(ctx_.int64Type(),
                    ctx_.builder().CreateLoad(ctx_.builder().getPtrTy(),
                        ctx_.builder().CreateStructGEP(ctx_.tensorType(), typed_jac_ad_tensor, 2)),
                    ConstantInt::get(ctx_.int64Type(), p));
                Value* node_int = ctx_.builder().CreateLoad(ctx_.int64Type(), node_ptr);
                jac_call_args.push_back(tagged_.packPtr(node_int, ESHKOL_VALUE_CALLABLE));
            }
        } else {
            jac_call_args.push_back(jac_ad_tensor_tagged);
        }
        resolveGradientCaptures(func_ptr, jac_call_args, "jacobian-ad", op->jacobian_op.function);
        jac_output_tagged = ctx_.builder().CreateCall(func_ptr, jac_call_args);
    } else {
        // Runtime closure path — captures are embedded inside the closure struct
        jac_output_tagged = closure_call_callback_(closure_val, {jac_ad_tensor_tagged}, "jacobian-ad", callback_context_);
    }

    // ESH-0120: restore the previously active seed node.
    ctx_.builder().CreateCall(jac_seed_swap, {jac_saved_seed});
    emitRetryArm(ctx_, jac_retry_saved);

    // PHASE 1 FIX: Set AD mode flag back to false after lambda call
    ctx_.builder().CreateStore(ConstantInt::get(ctx_.int1Type(), 0), ctx_.adModeActive());

    // LE-12: normalize a (list …) return here too — under AD mode the elements
    // are AD nodes, and eshkol_list_to_svec_raw copies them verbatim so the
    // backpropagation below still finds them.
    jac_output_tagged = normalizeFieldOutputList(jac_output_tagged, "jac_ad");
    // The AD invocation can likewise return a dense CALLABLE node.  Project
    // it before the element loop so the reverse sweep sees tensor elements,
    // not the callable header (SW-187).
    jac_output_tagged = tagged_.resolveDenseTensorNode(jac_output_tagged);

    Value* jac_output_int = tagged_.unpackInt64(jac_output_tagged);
    Value* jac_output_ptr = ctx_.builder().CreateIntToPtr(jac_output_int, ctx_.builder().getPtrTy());

    // M1 CONSOLIDATION: Handle both tensor and Scheme vector output
    // For HEAP_PTR, read the header subtype to distinguish vector vs tensor
    Value* jac_loop_output_type = tagged_.getType(jac_output_tagged);
    Value* jac_loop_output_base = tagged_.getBaseType(jac_loop_output_type);
    Value* jac_loop_is_heap_ptr = ctx_.builder().CreateICmpEQ(jac_loop_output_base,
        ConstantInt::get(ctx_.int8Type(), ESHKOL_VALUE_HEAP_PTR));

    BasicBlock* jac_loop_svec_out = BasicBlock::Create(ctx_.context(), "jac_loop_svec_out", current_func);
    BasicBlock* jac_loop_tensor_out = BasicBlock::Create(ctx_.context(), "jac_loop_tensor_out", current_func);
    BasicBlock* jac_loop_merge_out = BasicBlock::Create(ctx_.context(), "jac_loop_merge_out", current_func);
    BasicBlock* jac_loop_check_subtype = BasicBlock::Create(ctx_.context(), "jac_loop_check_subtype", current_func);

    // First check if HEAP_PTR - if so, check subtype; otherwise go to tensor path
    ctx_.builder().CreateCondBr(jac_loop_is_heap_ptr, jac_loop_check_subtype, jac_loop_tensor_out);

    // Check subtype to distinguish Scheme vector (2) from tensor (3)
    ctx_.builder().SetInsertPoint(jac_loop_check_subtype);
    // Header is at ptr - 8 bytes
    Value* jac_loop_header_ptr = ctx_.builder().CreateGEP(ctx_.int8Type(), jac_output_ptr,
        ConstantInt::get(ctx_.int64Type(), eshkol::CodegenContext::headerFieldOffset(eshkol::CodegenContext::ObjectHeaderField::Subtype)));
    // Subtype is first byte of header
    Value* jac_loop_subtype = ctx_.builder().CreateLoad(ctx_.int8Type(), jac_loop_header_ptr);
    Value* jac_is_scheme_vec = ctx_.builder().CreateICmpEQ(jac_loop_subtype,
        ConstantInt::get(ctx_.int8Type(), HEAP_SUBTYPE_VECTOR));
    ctx_.builder().CreateCondBr(jac_is_scheme_vec, jac_loop_svec_out, jac_loop_tensor_out);

    // SCHEME VECTOR OUTPUT: Extract element from Scheme vector
    ctx_.builder().SetInsertPoint(jac_loop_svec_out);
    // Scheme vector layout: [len: i64][elem0: tagged_value][elem1: tagged_value]...
    Value* jac_svec_elem_base = ctx_.builder().CreateGEP(ctx_.int8Type(), jac_output_ptr,
        ConstantInt::get(ctx_.int64Type(), 8));  // Skip length field
    Value* jac_svec_elem_base_typed = ctx_.builder().CreateBitCast(jac_svec_elem_base, PointerType::getUnqual(ctx_.context()));
    Value* jac_svec_elem_ptr = ctx_.builder().CreateGEP(ctx_.taggedValueType(), jac_svec_elem_base_typed, i_out);
    Value* jac_svec_elem_tagged = ctx_.builder().CreateLoad(ctx_.taggedValueType(), jac_svec_elem_ptr);
    // Extract the int64 component from the tagged value (could be AD node ptr or double bits)
    Value* jac_svec_elem_int = tagged_.unpackInt64(jac_svec_elem_tagged);
    ctx_.builder().CreateBr(jac_loop_merge_out);
    BasicBlock* jac_svec_out_exit = ctx_.builder().GetInsertBlock();

    // TENSOR OUTPUT: Extract element from tensor structure
    ctx_.builder().SetInsertPoint(jac_loop_tensor_out);
    Value* out_elems_field = ctx_.builder().CreateStructGEP(ctx_.tensorType(), jac_output_ptr, 2);
    Value* out_elems_ptr = ctx_.builder().CreateLoad(PointerType::getUnqual(ctx_.context()), out_elems_field);
    Value* typed_out_elems = ctx_.builder().CreatePointerCast(out_elems_ptr, ctx_.builder().getPtrTy());
    Value* jac_tensor_elem_ptr = ctx_.builder().CreateGEP(ctx_.int64Type(), typed_out_elems, i_out);
    Value* jac_tensor_elem_int = ctx_.builder().CreateLoad(ctx_.int64Type(), jac_tensor_elem_ptr);
    ctx_.builder().CreateBr(jac_loop_merge_out);
    BasicBlock* jac_tensor_out_exit = ctx_.builder().GetInsertBlock();

    // MERGE: Get output component from whichever path
    ctx_.builder().SetInsertPoint(jac_loop_merge_out);
    PHINode* out_comp_int = ctx_.builder().CreatePHI(ctx_.int64Type(), 2, "jac_out_comp");
    out_comp_int->addIncoming(jac_svec_elem_int, jac_svec_out_exit);
    out_comp_int->addIncoming(jac_tensor_elem_int, jac_tensor_out_exit);
    
    // CRITICAL SAFETY CHECK: Detect if output element is AD node or regular value
    // AD nodes are allocated in heap (> 1000), doubles have IEEE754 exponent bits
    Value* is_small_value = ctx_.builder().CreateICmpULT(out_comp_int,
        ConstantInt::get(ctx_.int64Type(), 1000));
    
    // Check IEEE754 exponent for doubles (bit pattern detection). A zero
    // exponent field alone is NOT sufficient — every subnormal double has one —
    // so also treat anything at or above the pointer ceiling as a double,
    // matching the matmul/reduce AD paths.
    Value* exp_mask_jac = ConstantInt::get(ctx_.int64Type(), 0x7FF0000000000000ULL);
    Value* exp_bits_jac = ctx_.builder().CreateAnd(out_comp_int, exp_mask_jac);
    Value* has_exponent_jac = ctx_.builder().CreateICmpNE(exp_bits_jac,
        ConstantInt::get(ctx_.int64Type(), 0));
    Value* below_ptr_ceiling_jac = ctx_.builder().CreateICmpULT(out_comp_int,
        ConstantInt::get(ctx_.int64Type(), 0x0001000000000000ULL));
    Value* double_like_jac = ctx_.builder().CreateOr(has_exponent_jac,
        ctx_.builder().CreateNot(below_ptr_ceiling_jac));
    
    // If it looks like a double, it is not an AD node pointer
    Value* is_likely_double_jac = ctx_.builder().CreateAnd(double_like_jac,
        ctx_.builder().CreateNot(is_small_value));
    
    // Output is AD node only if: not small AND not double
    Value* elem_is_ad_node = ctx_.builder().CreateAnd(
        ctx_.builder().CreateNot(is_small_value),
        ctx_.builder().CreateNot(is_likely_double_jac));
    
    // Allocate storage for partial derivative result (accessible across blocks)
    Value* partial_deriv_storage = ctx_.builder().CreateAlloca(ctx_.doubleType(), nullptr, "jac_partial_storage");
    
    BasicBlock* run_jac_backward = BasicBlock::Create(ctx_.context(), "jac_run_backward", current_func);
    BasicBlock* skip_jac_backward = BasicBlock::Create(ctx_.context(), "jac_skip_backward", current_func);
    BasicBlock* after_jac_backward = BasicBlock::Create(ctx_.context(), "jac_after_backward", current_func);
    
    ctx_.builder().CreateCondBr(elem_is_ad_node, run_jac_backward, skip_jac_backward);
    
    // Run backward pass only if output element is AD node
    ctx_.builder().SetInsertPoint(run_jac_backward);

    Value* out_comp_node = ctx_.builder().CreateIntToPtr(out_comp_int, PointerType::getUnqual(ctx_.context()));
    backpropagate(jac_tape, out_comp_node);
    
    // Extract gradient from variable j_in
    Value* jac_grad_var_slot = ctx_.builder().CreateGEP(PointerType::getUnqual(ctx_.context()),
        typed_jac_var_nodes, j_in);
    Value* jac_grad_var_node = ctx_.builder().CreateLoad(PointerType::getUnqual(ctx_.context()), jac_grad_var_slot);
    Value* computed_partial_tagged = loadNodeGradientTagged(jac_grad_var_node);
    Value* computed_partial_deriv = adPointToDouble(computed_partial_tagged, "jacobian");
    ctx_.builder().CreateStore(computed_partial_deriv, partial_deriv_storage);
    ctx_.builder().CreateBr(after_jac_backward);
    
    // Skip backward pass if output is not AD node (constant function)
    ctx_.builder().SetInsertPoint(skip_jac_backward);

    Value* zero_deriv_jac = ConstantFP::get(ctx_.doubleType(), 0.0);
    ctx_.builder().CreateStore(zero_deriv_jac, partial_deriv_storage);
    ctx_.builder().CreateBr(after_jac_backward);
    
    // Merge paths - load result from storage
    ctx_.builder().SetInsertPoint(after_jac_backward);
    Value* partial_deriv = ctx_.builder().CreateLoad(ctx_.doubleType(), partial_deriv_storage);
    
    // Store J[i_out,j_in] at linear index: i_out*n + j_in
    Value* linear_idx = ctx_.builder().CreateMul(i_out, n);
    linear_idx = ctx_.builder().CreateAdd(linear_idx, j_in);
    
    Value* jac_result_elem_ptr = ctx_.builder().CreateGEP(ctx_.doubleType(),
        typed_jac_elems, linear_idx);
    ctx_.builder().CreateStore(partial_deriv, jac_result_elem_ptr);
    
    ctx_.builder().CreateCall(mem_.getArenaTapeReset(), {jac_tape});

    // The Jacobian entry has been copied to the result tensor. Reclaim this
    // row's tape child without touching the caller's allocations.
    ctx_.builder().CreateCall(mem_.getArenaTapeRelease(), {jac_tape});
    
    // CRITICAL FIX: Clear global tape pointer (like gradient does)
    ctx_.builder().CreateStore(ConstantPointerNull::get(PointerType::getUnqual(ctx_.context())), ctx_.currentAdTape());

    // ADR-0057: an inner forward pass ran during the first entry, so its
    // captures may be values computed from this pass's variables, which the
    // seeded reverse sweep links back only through the seed itself. With no
    // enclosing reverse pass, the Jacobian is forward columns instead.
    {
        Value* jac_first = ctx_.builder().CreateAnd(
            ctx_.builder().CreateICmpEQ(i_out, ConstantInt::get(ctx_.int64Type(), 0)),
            ctx_.builder().CreateICmpEQ(j_in, ConstantInt::get(ctx_.int64Type(), 0)));
        Value* jac_moved = ctx_.builder().CreateICmpNE(
            ctx_.builder().CreateCall(jac_mixed_count_fn, {}, "jac_mixed_now"), jac_mixed_entry);
        BasicBlock* jac_next_bb = BasicBlock::Create(ctx_.context(), "jac_inner_advance", current_func);
        ctx_.builder().CreateCondBr(
            ctx_.builder().CreateAnd(ctx_.builder().CreateAnd(jac_first, jac_moved), jac_outermost),
            jac_fwd_bb, jac_next_bb);
        ctx_.builder().SetInsertPoint(jac_next_bb);
    }

    Value* next_j_in = ctx_.builder().CreateAdd(j_in, ConstantInt::get(ctx_.int64Type(), 1));
    ctx_.builder().CreateStore(next_j_in, in_idx);
    ctx_.builder().CreateBr(inner_cond);
    
    ctx_.builder().SetInsertPoint(inner_exit);
    Value* next_i_out = ctx_.builder().CreateAdd(i_out, ConstantInt::get(ctx_.int64Type(), 1));
    ctx_.builder().CreateStore(next_i_out, out_idx);
    ctx_.builder().CreateBr(outer_cond);
    
    ctx_.builder().SetInsertPoint(outer_exit);

    // FIX: Return 2D tensor directly (like Hessian does) instead of converting to nested lists
    // The tensor display now handles N-dimensional tensors correctly
    // Tensor elements are stored as doubles (int64 bit representation)
    // We need to convert from double to int64 bit pattern for proper storage

    // The elements in typed_jac_elems were stored as double type - convert to int64 bit pattern
    BasicBlock* jac_convert_cond = BasicBlock::Create(ctx_.context(), "jac_convert_cond", current_func);
    BasicBlock* jac_convert_body = BasicBlock::Create(ctx_.context(), "jac_convert_body", current_func);
    BasicBlock* jac_convert_exit = BasicBlock::Create(ctx_.context(), "jac_convert_exit", current_func);

    Value* jac_convert_idx = ctx_.builder().CreateAlloca(ctx_.int64Type(), nullptr, "jac_convert_idx");
    ctx_.builder().CreateStore(ConstantInt::get(ctx_.int64Type(), 0), jac_convert_idx);
    ctx_.builder().CreateBr(jac_convert_cond);

    ctx_.builder().SetInsertPoint(jac_convert_cond);
    Value* jac_cvt_i = ctx_.builder().CreateLoad(ctx_.int64Type(), jac_convert_idx);
    Value* jac_cvt_less = ctx_.builder().CreateICmpULT(jac_cvt_i, total_elems);
    ctx_.builder().CreateCondBr(jac_cvt_less, jac_convert_body, jac_convert_exit);

    ctx_.builder().SetInsertPoint(jac_convert_body);
    // Load as double, convert to int64 bits, store back
    Value* jac_cvt_elem_ptr = ctx_.builder().CreateGEP(ctx_.doubleType(), typed_jac_elems, jac_cvt_i);
    Value* jac_cvt_elem_double = ctx_.builder().CreateLoad(ctx_.doubleType(), jac_cvt_elem_ptr);
    Value* jac_cvt_elem_bits = ctx_.builder().CreateBitCast(jac_cvt_elem_double, ctx_.int64Type());
    // Store as int64 (tensor elements are stored as int64 bit patterns)
    Value* jac_cvt_store_ptr = ctx_.builder().CreateGEP(ctx_.int64Type(), typed_jac_elems, jac_cvt_i);
    ctx_.builder().CreateStore(jac_cvt_elem_bits, jac_cvt_store_ptr);
    Value* jac_cvt_next = ctx_.builder().CreateAdd(jac_cvt_i, ConstantInt::get(ctx_.int64Type(), 1));
    ctx_.builder().CreateStore(jac_cvt_next, jac_convert_idx);
    ctx_.builder().CreateBr(jac_convert_cond);

    ctx_.builder().SetInsertPoint(jac_convert_exit);

    // Return the 2D Jacobian tensor directly
    Value* jac_result_int = ctx_.builder().CreatePtrToInt(typed_jac_ptr, ctx_.int64Type());
    Value* jac_result = tagged_.packPtr(jac_result_int, ESHKOL_VALUE_HEAP_PTR);
    ctx_.builder().CreateBr(jac_return_block);

    // Single surviving predecessor: the invalid-output block now raises instead
    // of merging a null result in here.
    ctx_.builder().SetInsertPoint(jac_return_block);
    PHINode* result_phi = ctx_.builder().CreatePHI(ctx_.taggedValueType(), 1, "jac_result");
    result_phi->addIncoming(jac_result, jac_convert_exit);
    ctx_.builder().CreateBr(jac_final_bb);
    BasicBlock* jac_rev_exit = ctx_.builder().GetInsertBlock();

    ctx_.builder().SetInsertPoint(jac_final_bb);
    PHINode* final_phi = ctx_.builder().CreatePHI(ctx_.taggedValueType(), 2, "jac_final_result");
    final_phi->addIncoming(result_phi, jac_rev_exit);
    final_phi->addIncoming(jac_fwd_result, jac_fwd_exit);
    return final_phi;
}


/**
 * @brief Entry point for the `derivative` operator: `(derivative f)` or
 *        `(derivative f x)`.
 *
 * With no point, delegates to the higher-order derivativeHigherOrder().
 * Otherwise first checks (via detectPureDerivChain()) whether this is part of
 * a nested `derivative` chain of depth >= 3 that is pure repeated univariate
 * differentiation threading a single variable — the 2-level forward-mode jet
 * used by the default path only supports up to a 2nd derivative and silently
 * returns 0 beyond that, so such chains are instead routed through the
 * arbitrary-order Taylor tower (derivative-n semantics): first attempting the
 * no-heap compile-time monomorphized path (tryMonomorphizedTaylor()), falling
 * back to the runtime heap tower (taylorApiCore()) with `order` fixed to the
 * chain depth.
 *
 * For the ordinary (depth <= 2) case, delegates to codegenDerivativeMonolith()
 * (the pre-extraction implementation kept for its handling of `f` being a
 * runtime function parameter / closure, which this file's newer split-out
 * fast path — formerly a disabled derivativeStaticOnly(), removed as dead
 * code since it predated codegenDerivativeMonolith() delegation — did not
 * cover).
 *
 * @param op The `derivative` AST operation node (`op->derivative_op.function`
 *           and `op->derivative_op.point`).
 * @return Tagged derivative value (or AD node / Taylor result), or nullptr /
 *         packed null on failure.
 */
llvm::Value* AutodiffCodegen::derivative(const eshkol_operations_t* op) {
    PassModeScope pass_scope(*this);   // ADR-0027: this operator is its own pass
    using namespace llvm;

    if (!op->derivative_op.function) {
        eshkol_error("Invalid derivative operation - missing function");
        return nullptr;
    }

    // Higher-order form: (derivative f) → create closure
    if (!op->derivative_op.point) {
        return derivativeHigherOrder(op);
    }

    // ESH-0186 / ESH-0118 closure: a nested `derivative` chain of depth >= 3 is
    // pure repeated univariate differentiation, which the 2-level jet returns 0
    // for. Detect the pure chain and route it through the arbitrary-order Taylor
    // tower (derivative-n of the innermost base at the outermost point). Depth
    // <= 2 falls through unchanged to the exact jet path below.
    {
        const eshkol_ast* inner_fn = nullptr;
        const eshkol_ast* outer_pt = nullptr;
        int depth = detectPureDerivChain(op, &inner_fn, &outer_pt);
        if (depth >= 3 && inner_fn && outer_pt) {
            eshkol_info("derivative: routing depth-%d nested chain through the Taylor tower (ESH-0118)", depth);
            // ESH-0187: the chain order (depth) is a compile-time constant, so
            // attempt no-heap monomorphization first; fall back to the runtime
            // tower when the innermost base is not a pure-arithmetic whitelist.
            if (llvm::Value* mono = tryMonomorphizedTaylor(inner_fn, outer_pt, depth, TowerMode::DERIV_N))
                return mono;
            llvm::Value* order = llvm::ConstantInt::get(ctx_.int32Type(), depth);
            return taylorApiCore(inner_fn, outer_pt, order, TowerMode::DERIV_N);
        }
    }

    // ESH-0394: exact tier. At an EXACT point (integer / bignum / rational) the
    // 8-jet cannot represent the answer -- it carries a raw double per
    // component -- so run the same order-1 tower pass `derivative-n` runs, which
    // does. `(derivative f x)` then equals `(derivative-n f x 1)` at an exact x
    // in value and in exactness. Declines (emitting nothing) unless the body and
    // the point are pure tower-safe arithmetic; an inexact point never reaches
    // the test.
    if (llvm::Value* exact = tryExactTowerRoute(
            op->derivative_op.function, op->derivative_op.point, /*order=*/1,
            [&]() { return codegenDerivativeMonolith(op); }, "derivative"))
        return exact;

    if (!resolve_lambda_callback_ || !codegen_ast_callback_) {
        eshkol_error("derivative: Required callbacks not set");
        return tagged_.packNull();
    }

    // AD-1 fix: when `f` is a function parameter (e.g. inside
    //   (define (newton-solve f x0 iters) ... (derivative f x) ...)
    //   (newton-solve (lambda (x) ...) 1.5 10))
    // resolve_lambda_callback_ returns nullptr because the AST node is a
    // VAR pointing at a runtime closure, not a directly-resolvable Function*.
    // The original `derivative()` body just returned nullptr in that case
    // ("falling back to main codegen") but no caller actually invokes a
    // fallback — the dispatcher at llvm_codegen.cpp ESHKOL_DERIVATIVE_OP
    // simply propagates the null, which the surrounding arithmetic then
    // turns into 0.0 / -inf.  Symptom: Newton-Raphson on
    //   (newton-solve (lambda (x) (- (pow x 2) 2)) 1.5 10)
    // returned 1.25872 instead of 1.41421 (when the AD tape was empty)
    // or -inf (when global init left residue).
    //
    // `codegenDerivativeMonolith` (the pre-extraction monolithic
    // implementation, kept around at line ~1747) has the full runtime-
    // function-parameter handling: it walks symbol_table_ /
    // global_symbol_table_ / repl_symbol_addresses_ and dispatches via
    // closure_call_callback_ when `f` resolves to a runtime closure.
    // Delegate to it.  v1.3 should re-extract this logic into a shared
    // helper rather than keeping two parallel implementations.
    //
    // The enclosing pass's tower mode was cleared by PassModeScope on entry,
    // so this is a first-order jet pass whatever encloses it; its composition
    // with an enclosing pass is decided at the seed site by the runtime route.
    return codegenDerivativeMonolith(op);
}

// === Arbitrary-order Taylor-tower AD entry points (ESH-0186, P1) ===
//
// (taylor f x k) and (derivative-n f x k) share codegenDerivativeMonolith's
// resolve/capture/call machinery; the only difference from the jet path is that
// seedForwardAndPush seeds a heap Taylor tower of order k (fresh perturbation
// epoch) and popAndExtractForward extracts from the returned tower. That
// re-pointing is gated on adTowerMode_, so the order-<=2 jet path is byte-for-
// byte unchanged whenever these entry points are not on the stack.
//
// taylor_op {function, point, order} overlaps derivative_op {function, point}
// field-for-field (same offsets), so the monolith reads function/point via the
// derivative_op alias unchanged.
// Shared implementation: build a synthetic derivative op referencing
// function_ast/point_ast (which alias derivative_op.function/.point that the
// monolith reads), set the tower mode + order, and run the monolith. The
// monolith's seedForwardAndPush/popAndExtractForward are re-pointed at the
// Taylor kernel while adTowerMode_ != NONE.
// ============================================================================
// ESH-0187 (P2): compile-time-K Taylor-tower monomorphization.
//
// When (derivative-n f x K) / (taylor f x K) has a LITERAL K and f is a
// single-parameter lambda (or a VAR naming a single-arg top-level define)
// whose body is a pure arithmetic expression tree over the primitives in
// taylor_recurrences.def, we bypass the generic tagged-dispatch/heap-tower
// path entirely and emit the whole tower as fully-unrolled, branch-free,
// HEAP-FREE straight-line SSA IR. Each recurrence is transliterated
// operation-for-operation from lib/core/runtime_taylor.c's tr_* kernels,
// using explicit llvm.fma.f64 in the SAME ascending-j reduction order and
// the SAME libm calls at c[0], so mono(K) == runtime(K) BIT-FOR-BIT
// (design sections 6/6a). The whitelist and the spelling->opcode dispatch
// are generated from taylor_recurrences.def -- the single source of truth
// shared with the runtime kernel (design section 5b).
// ============================================================================

} // namespace eshkol

#endif // ESHKOL_LLVM_BACKEND_ENABLED
