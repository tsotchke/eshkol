// Extracted modular LLVM codegen translation unit (zero behavior change).
#include "llvm_codegen_tu_prelude.h"

#ifdef ESHKOL_LLVM_BACKEND_ENABLED

Value* EshkolLLVMCodeGen::codegenGuard(const eshkol_operations_t* op) {
        // Get runtime functions
        Function* push_handler_func = module->getFunction("eshkol_push_exception_handler");
        Function* pop_handler_func = module->getFunction("eshkol_pop_exception_handler");
        Function* get_exception_func = module->getFunction("eshkol_get_current_exception");
        Function* clear_exception_func = module->getFunction("eshkol_clear_current_exception");
        Function* setjmp_func = getOrDeclareSetjmpFunc();

        // Declare functions if not already declared
        if (!push_handler_func) {
            FunctionType* push_type = FunctionType::get(builder->getVoidTy(), {builder->getPtrTy()}, false);
            push_handler_func = Function::Create(push_type, Function::ExternalLinkage, "eshkol_push_exception_handler", module.get());
        }
        if (!pop_handler_func) {
            FunctionType* pop_type = FunctionType::get(builder->getVoidTy(), {}, false);
            pop_handler_func = Function::Create(pop_type, Function::ExternalLinkage, "eshkol_pop_exception_handler", module.get());
        }
        if (!get_exception_func) {
            FunctionType* get_type = FunctionType::get(builder->getPtrTy(), {}, false);
            get_exception_func = Function::Create(get_type, Function::ExternalLinkage, "eshkol_get_current_exception", module.get());
        }
        if (!clear_exception_func) {
            FunctionType* clear_type = FunctionType::get(builder->getVoidTy(), {}, false);
            clear_exception_func = Function::Create(clear_type, Function::ExternalLinkage, "eshkol_clear_current_exception", module.get());
        }
        Function* current_func = builder->GetInsertBlock()->getParent();

        // ESH-0222: snapshot how many exception handlers are currently
        // "open" (pushed, not yet matched by a compile-time-emitted pop)
        // within the innermost active TCO loop, BEFORE this guard pushes its
        // own. codegenTailCallFromContext drains exactly this many pops
        // before branching back to a loop header from inside our body/handler
        // (see below); restoring to this exact baseline once our own push is
        // resolved — however it resolves — keeps sibling/enclosing guards'
        // bookkeeping correct regardless of nesting. A no-op when we're not
        // inside a TCO loop (binding_ still tracks it, just never consulted).
        unsigned guard_open_before = binding_ ? binding_->getTCOContext().open_guard_handlers : 0;

        // ── SW-58: how this guard interacts with the loop it may be carrying ──
        //
        // `replay_active` selects the exact lowering: the handler frame this
        // guard pushes is left standing by a back edge taken from its body, and
        // carries a snapshot of that activation's loop parameters, so a
        // re-raise finds the ENCLOSING activation's handler answering with the
        // ENCLOSING activation's values — what R7RS 7.3 requires and what
        // ESH-0222's unconditional drain destroyed.
        //
        // `guard_forbids_tco` is the residue the snapshot cannot cover: clauses
        // that read a binding the loop rebinds every iteration. A back edge
        // under such a guard declines TCO and stays a real call.
        eshkol::BindingCodegen::TailCallContext* guard_tco =
            binding_ ? &binding_->getTCOContext() : nullptr;
        const bool guard_in_tco_loop = guard_tco && guard_tco->enabled &&
                                       guard_tco->loop_header != nullptr;
        const bool replay_active = guard_in_tco_loop && guard_tco->guard_replay &&
                                   guard_tco->guard_replay_slots != nullptr;
        bool guard_forbids_tco = false;
        if (guard_in_tco_loop) {
            guard_forbids_tco =
                classifyGuardForLoop(op, guard_tco->func_name, tco_loop_bound_names_) ==
                GuardLoopClass::Forbid;
        }

        // Create basic blocks - IMPORTANT: setup_block is separate to avoid
        // corrupting the caller's block when we're nested inside another expression
        BasicBlock* setup_block = BasicBlock::Create(*context, "guard_setup", current_func);
        BasicBlock* try_block = BasicBlock::Create(*context, "guard_try", current_func);
        BasicBlock* handler_block = BasicBlock::Create(*context, "guard_handler", current_func);
        BasicBlock* done_block = BasicBlock::Create(*context, "guard_done", current_func);

        // Branch from entry to setup
        builder->CreateBr(setup_block);

        // Setup block: allocate jmp_buf, push handler, call setjmp
        builder->SetInsertPoint(setup_block);

        // Allocate a real platform-sized jmp_buf for the current host ABI.
        //
        // SW-58: in the replay lowering the handler frames this guard pushes
        // OUTLIVE their iteration — they are the enclosing activations'
        // handlers — while the back edge still reclaims the iteration's dynamic
        // stack with llvm.stackrestore. A jmp_buf allocated inside the loop
        // would therefore be reclaimed out from under a live frame, so it is
        // hoisted to the function's entry block instead. Every activation of a
        // TCO'd loop shares one native frame and one stack pointer at guard
        // entry (the back edge restores it), so one buffer per TEXTUAL guard
        // holds the identical context every iteration would have written.
        Value* jmp_buf_alloc = nullptr;
        if (replay_active || in_do_loop_codegen_) {
            IRBuilderBase::InsertPoint guard_saved_ip = builder->saveIP();
            BasicBlock& guard_entry_bb = current_func->getEntryBlock();
            builder->SetInsertPoint(&guard_entry_bb, guard_entry_bb.begin());
            jmp_buf_alloc = allocaJmpBuf("guard_jmp_buf");
            builder->restoreIP(guard_saved_ip);
        } else {
            jmp_buf_alloc = allocaJmpBuf("jmp_buf");
        }

        // Push exception handler
        builder->CreateCall(push_handler_func, {jmp_buf_alloc});
        if (binding_) {
            // ESH-0222: record that this push is now open, relative to
            // whatever was already open when we entered.
            binding_->getTCOContext().open_guard_handlers = guard_open_before + 1;
        }

        // Call setjmp - returns 0 on first call, non-zero when longjmp is called
        AdForwardSnapshot guard_ad_snapshot = snapshotAdForwardState();   // SW-229
        Value* guard_ad_snapshot_depth = snapshotRecursionDepth();
        Value* setjmp_result = builder->CreateCall(setjmp_func, makeSetjmpArgs(jmp_buf_alloc), "setjmp_result");
        Value* is_exception = builder->CreateICmpNE(setjmp_result, ConstantInt::get(builder->getInt32Ty(), 0));

        builder->CreateCondBr(is_exception, handler_block, try_block);
        restoreAdForwardStateAt(handler_block, guard_ad_snapshot);
        restoreRecursionDepthAt(handler_block, guard_ad_snapshot_depth);

        // Try block - evaluate body
        builder->SetInsertPoint(try_block);
        Value* body_result = nullptr;
        // SW-58: a back edge taken from inside this body cannot be replayed
        // (a clause reads a binding the loop rebinds), so suppress the loop
        // transform for it. The self-call stays a real call: R7RS's own stack
        // cost, and the guard nesting the reference implementation has.
        if (guard_forbids_tco && guard_tco) guard_tco->open_guard_forbid++;
        if (op->guard_op.body && op->guard_op.num_body_exprs > 0) {
            TypedValue body_typed = codegenTypedAST(&op->guard_op.body[0]);
            if (!eshkol::llvm_compat::terminatorOrNull(builder->GetInsertBlock())) {
                // Convert to tagged value to ensure consistent type for PHI node.
                body_result = typedValueToTaggedValue(body_typed);
            }
        }
        if (!body_result && !eshkol::llvm_compat::terminatorOrNull(builder->GetInsertBlock())) {
            body_result = packNullToTaggedValue();
        }

        if (guard_forbids_tco && guard_tco && guard_tco->open_guard_forbid > 0) {
            guard_tco->open_guard_forbid--;
        }

        // After evaluating the body, check where we ended up
        // The body might have changed the insert point (e.g., nested guard, error)
        BasicBlock* body_end_block = builder->GetInsertBlock();
        bool body_end_terminated = eshkol::llvm_compat::terminatorOrNull(body_end_block) != nullptr;

        BasicBlock* try_exit_block = nullptr;
        if (!body_end_terminated) {
            // Current block is not terminated - body completed normally
            // Continue from wherever we are (might be try_block or inner guard's done_block)
            builder->CreateCall(pop_handler_func, {});
            try_exit_block = builder->GetInsertBlock();
            builder->CreateBr(done_block);
        }
        // If body_end_block is terminated (e.g., by unreachable after error/raise),
        // control already diverged and we don't need to add anything

        // Handler block - exception was raised
        builder->SetInsertPoint(handler_block);

        // SW-58: this landing pad is shared by every activation of a replaying
        // loop. The frame that just fired tells us which one: an ordinary frame
        // means the raise came from the innermost activation, whose values the
        // loop's parameter storage already holds; a frame carrying a snapshot
        // means the raise walked out of an inner activation's clauses into THIS
        // activation's guard, so its values have to be put back before the
        // clauses read them. Asked BEFORE the pop below, because the pop is
        // what retires the frame.
        if (replay_active) {
            const size_t replay_arity = guard_tco->param_allocas.size();
            Value* took = builder->CreateCall(
                getGuardReplayFn(GuardReplayFn::Restore),
                {guard_tco->guard_replay_slots,
                 ConstantInt::get(int64_type, (uint64_t)replay_arity)},
                "guard_replay_took");
            Value* is_replay = builder->CreateICmpNE(
                took, ConstantInt::get(builder->getInt32Ty(), 0), "guard_is_replay");
            BasicBlock* replay_bb = BasicBlock::Create(*context, "guard_replay_restore", current_func);
            BasicBlock* replay_cont_bb = BasicBlock::Create(*context, "guard_replay_cont", current_func);
            builder->CreateCondBr(is_replay, replay_bb, replay_cont_bb);

            builder->SetInsertPoint(replay_bb);
            for (size_t i = 0; i < replay_arity; i++) {
                Value* slot = builder->CreateGEP(
                    tagged_value_type, guard_tco->guard_replay_slots,
                    ConstantInt::get(int64_type, (uint64_t)i), "guard_replay_slot");
                Value* v = builder->CreateLoad(tagged_value_type, slot, "guard_replay_val");
                builder->CreateStore(v, guard_tco->param_allocas[i]);
            }
            builder->CreateBr(replay_cont_bb);
            builder->SetInsertPoint(replay_cont_bb);
        }

        // Pop handler first
        builder->CreateCall(pop_handler_func, {});
        if (binding_) {
            // ESH-0222: this basic block is always constructed (whether or
            // not it's reached at runtime), so this is the single point,
            // covering every exit from this guard (normal completion, a
            // caught exception, an uncaught re-raise, AND a TCO tail-call
            // branch out of the protected body — which drained down to 0 and
            // skipped its own pop), where this guard's own push is
            // definitively resolved. Restore to the pre-push baseline so
            // handler-clause bodies (evaluated below, possibly containing
            // their own tail self-call back to an enclosing loop) see the
            // correct count of genuinely-still-open ancestor handlers.
            binding_->getTCOContext().open_guard_handlers = guard_open_before;
        }

        // R7RS: Get the original raised value (not the exception struct)
        Function* get_raised_func = module->getFunction("eshkol_get_raised_value");
        if (!get_raised_func) {
            FunctionType* get_raised_type = FunctionType::get(builder->getVoidTy(), {builder->getPtrTy()}, false);
            get_raised_func = Function::Create(get_raised_type, Function::ExternalLinkage, "eshkol_get_raised_value", module.get());
        }
        Function* guard_func = builder->GetInsertBlock()->getParent();
        IRBuilder<> guard_entry_builder(&guard_func->getEntryBlock(), guard_func->getEntryBlock().begin());
        AllocaInst* raised_alloca = guard_entry_builder.CreateAlloca(tagged_value_type, nullptr, "guard_raised_val");
        builder->CreateCall(get_raised_func, {raised_alloca});

        // Bind the raised value through entry-block storage while compiling the
        // clauses.  A load emitted in handler_block is an SSA value defined only
        // on the exception edge; putting that load directly in symbol_table lets
        // later clause/closure code use it from blocks that do not dominate the
        // load.  The alloca is function-scoped and therefore dominates every
        // clause block, and it also gives the guard variable the mutable binding
        // required by R7RS's let-based expansion.
        const char* var_name = op->guard_op.var_name;
        auto previous_binding = symbol_table.find(var_name ? var_name : "");
        const bool had_previous_binding = var_name && previous_binding != symbol_table.end();
        Value* previous_binding_value = had_previous_binding ? previous_binding->second : nullptr;
        auto restore_guard_binding = [&]() {
            if (!var_name) return;
            if (had_previous_binding) {
                symbol_table[var_name] = previous_binding_value;
            } else {
                symbol_table.erase(var_name);
            }
        };
        if (var_name) {
            symbol_table[var_name] = raised_alloca;
        }

        // Also get exception pointer for fallthrough/re-raise cases
        Value* exception_ptr = builder->CreateCall(get_exception_func, {}, "exception_ptr");

        // Evaluate guard clauses (similar to cond)
        BasicBlock* handler_exit_block = nullptr;

        if (op->guard_op.num_clauses > 0) {
            std::vector<std::pair<Value*, BasicBlock*>> phi_inputs;

            for (uint64_t i = 0; i < op->guard_op.num_clauses; i++) {
                const eshkol_ast_t* clause = &op->guard_op.clauses[i];

                if (clause->type != ESHKOL_OP || clause->operation.op != ESHKOL_CALL_OP) {
                    continue;
                }

                // Check if this is an 'else' clause
                bool is_else = false;
                if (clause->operation.call_op.func &&
                    clause->operation.call_op.func->type == ESHKOL_VAR &&
                    clause->operation.call_op.func->variable.id) {
                    is_else = (strcmp(clause->operation.call_op.func->variable.id, "else") == 0);
                }

                if (is_else) {
                    // Evaluate body expressions
                    Value* result = nullptr;
                    for (uint64_t j = 0; j < clause->operation.call_op.num_vars; j++) {
                        TypedValue typed = codegenTypedAST(&clause->operation.call_op.variables[j]);
                        // NORETURN SAFETY: If a body expression raised, stop
                        if (eshkol::llvm_compat::terminatorOrNull(builder->GetInsertBlock())) {
                            break;
                        }
                        // Convert to tagged value for consistent PHI node type
                        result = typedValueToTaggedValue(typed);
                        if (eshkol::llvm_compat::terminatorOrNull(builder->GetInsertBlock())) {
                            break;
                        }
                    }
                    if (!result && !eshkol::llvm_compat::terminatorOrNull(builder->GetInsertBlock())) {
                        result = packNullToTaggedValue();
                    }

                    // NORETURN SAFETY: If block terminated (body expression raised), skip cleanup/branch
                    if (eshkol::llvm_compat::terminatorOrNull(builder->GetInsertBlock())) {
                        break;
                    }

                    // Clear exception after handling
                    builder->CreateCall(clear_exception_func, {});

                    handler_exit_block = builder->GetInsertBlock();
                    phi_inputs.push_back({result, handler_exit_block});
                    builder->CreateBr(done_block);
                    break;
                } else {
                    // R7RS 4.2.7: a guard clause is a COND clause, so all three
                    // cond-clause shapes are legal here, not just (test body...):
                    //
                    //   (test body ...)   value is the last body expression
                    //   (test => recv)    value is (recv <the test's value>)
                    //   (test)            value is the TEST's OWN value
                    //
                    // Only the first was implemented. `=>` fell through to the
                    // body loop, which code-generated the literal identifier
                    // `=>` as a variable reference, and the test-only clause
                    // left `result` null and was silently replaced by '()
                    // below — a wrong answer with no diagnostic on either.
                    // Both are fixed here; the shape detection mirrors
                    // ControlFlowCodegen::codegenCond's `=>` handling so the
                    // two clause readers cannot drift apart.
                    // (Ledger: SW-78 arrow, SW-79 test-only.)
                    bool is_arrow = (clause->operation.call_op.num_vars == 2 &&
                        clause->operation.call_op.variables[0].type == ESHKOL_VAR &&
                        clause->operation.call_op.variables[0].variable.id &&
                        strcmp(clause->operation.call_op.variables[0].variable.id, "=>") == 0);
                    bool is_test_only = (clause->operation.call_op.num_vars == 0);

                    // Evaluate test
                    TypedValue test_typed = codegenTypedAST(clause->operation.call_op.func);
                    if (eshkol::llvm_compat::terminatorOrNull(builder->GetInsertBlock())) {
                        break;
                    }
                    Value* test = test_typed.llvm_value;
                    if (!test) continue;

                    // The tagged form of the test value is needed in the THEN
                    // block by both `=>` (as the receiver's argument) and the
                    // test-only clause (as the clause's value). Pack it here,
                    // in the block that computes the test, so it dominates.
                    Value* test_tagged = nullptr;
                    if (is_arrow || is_test_only) {
                        test_tagged = typedValueToTaggedValue(test_typed);
                    }

                    Value* is_true = flow_->isTruthy(test);
                    BasicBlock* then_block = BasicBlock::Create(*context, "guard_clause_then", current_func);
                    BasicBlock* next_block = BasicBlock::Create(*context, "guard_clause_next", current_func);

                    builder->CreateCondBr(is_true, then_block, next_block);

                    // Then block - evaluate body expressions
                    builder->SetInsertPoint(then_block);
                    Value* result = nullptr;
                    if (is_test_only) {
                        result = test_tagged;
                    } else if (is_arrow) {
                        TypedValue recv_typed =
                            codegenTypedAST(&clause->operation.call_op.variables[1]);
                        Value* receiver = typedValueToTaggedValue(recv_typed);
                        if (receiver && !eshkol::llvm_compat::terminatorOrNull(builder->GetInsertBlock())) {
                            std::vector<Value*> recv_args{test_tagged};
                            result = codegenClosureCall(receiver, recv_args, "guard-arrow");
                        }
                        if (!result && !eshkol::llvm_compat::terminatorOrNull(builder->GetInsertBlock())) {
                            eshkol_warn("guard `=>` requires a procedure receiver");
                            result = test_tagged;
                        }
                    } else {
                        for (uint64_t j = 0; j < clause->operation.call_op.num_vars; j++) {
                            TypedValue typed = codegenTypedAST(&clause->operation.call_op.variables[j]);
                            // NORETURN SAFETY: If a body expression raised, stop
                            if (eshkol::llvm_compat::terminatorOrNull(builder->GetInsertBlock())) {
                                break;
                            }
                            // Convert to tagged value for consistent PHI node type
                            result = typedValueToTaggedValue(typed);
                            if (eshkol::llvm_compat::terminatorOrNull(builder->GetInsertBlock())) {
                                break;
                            }
                        }
                    }
                    if (result && result->getType() != tagged_value_type) {
                        result = ensureTaggedValue(result);
                    }
                    if (!result && !eshkol::llvm_compat::terminatorOrNull(builder->GetInsertBlock())) {
                        result = packNullToTaggedValue();
                    }

                    // NORETURN SAFETY: If block terminated (body expression raised), skip cleanup/branch
                    if (!eshkol::llvm_compat::terminatorOrNull(builder->GetInsertBlock())) {
                        // Clear exception after handling
                        builder->CreateCall(clear_exception_func, {});

                        handler_exit_block = builder->GetInsertBlock();
                        phi_inputs.push_back({result, handler_exit_block});
                        builder->CreateBr(done_block);
                    }

                    // Continue to next clause
                    builder->SetInsertPoint(next_block);
                }
            }

            // If we fall through (no clause matched), re-raise per R7RS
            if (eshkol::llvm_compat::terminatorOrNull(builder->GetInsertBlock()) == nullptr) {
                // Get or declare eshkol_raise for re-raising
                Function* raise_func = module->getFunction("eshkol_raise");
                if (!raise_func) {
                    FunctionType* raise_type = FunctionType::get(builder->getVoidTy(), {builder->getPtrTy()}, false);
                    raise_func = Function::Create(raise_type, Function::ExternalLinkage, "eshkol_raise", module.get());
                    raise_func->setDoesNotReturn();
                }
                // R7RS 4.2.7: this re-raises THE SAME CONDITION, so the value an
                // enclosing guard binds must still be the object originally
                // raised — the very value `raised_tagged` above was bound to.
                //
                // Re-asserting it here is not redundant. eshkol_raise() only
                // keeps a caller-supplied payload when
                // g_raised_value_set_by_user is set, and it CLEARS that flag on
                // every raise (runtime_exceptions_hosted.cpp). The original
                // raise consumed the flag, so this second raise took the
                // fallback branch and overwrote g_raised_tagged_value with the
                // exception STRUCT pointer. The condition survived; its payload
                // did not, and an enclosing guard that looked at its variable
                // got the opaque `#<exception>` instead of what was raised —
                // silently, exit 0. (Ledger: SW-82.)
                Function* set_raised_fn = module->getFunction("eshkol_set_raised_value");
                if (!set_raised_fn) {
                    FunctionType* set_type = FunctionType::get(builder->getVoidTy(), {builder->getPtrTy()}, false);
                    set_raised_fn = Function::Create(set_type, Function::ExternalLinkage, "eshkol_set_raised_value", module.get());
                }
                builder->CreateCall(set_raised_fn, {raised_alloca});
                // Re-get exception pointer and re-raise it
                Value* fallthrough_exc = builder->CreateCall(get_exception_func, {}, "fallthrough_exception");
                builder->CreateCall(raise_func, {fallthrough_exc});
                builder->CreateUnreachable();
            }

            // Done block - merge results
            builder->SetInsertPoint(done_block);
            if (phi_inputs.size() == 1 && try_exit_block) {
                PHINode* phi = builder->CreatePHI(tagged_value_type, 2, "guard_result");
                phi->addIncoming(body_result, try_exit_block);
                phi->addIncoming(phi_inputs[0].first, phi_inputs[0].second);
                restore_guard_binding();
                return phi;
            } else if (phi_inputs.size() > 0) {
                // Calculate the number of incoming edges (with or without try_exit)
                size_t num_inputs = phi_inputs.size() + (try_exit_block ? 1 : 0);
                PHINode* phi = builder->CreatePHI(tagged_value_type, num_inputs, "guard_result");
                if (try_exit_block) {
                    phi->addIncoming(body_result, try_exit_block);
                }
                for (auto& [val, block] : phi_inputs) {
                    phi->addIncoming(val, block);
                }
                restore_guard_binding();
                return phi;
            } else if (try_exit_block) {
                // No handler inputs but we have a normal exit
                restore_guard_binding();
                return body_result;
            }
        } else {
            // No clauses - just return exception
            builder->CreateCall(clear_exception_func, {});
            // Pack as HEAP_PTR (consolidated format - subtype in header)
            Value* exc_tagged = packPtrToTaggedValue(exception_ptr, ESHKOL_VALUE_HEAP_PTR);
            BasicBlock* handler_exit = builder->GetInsertBlock();  // Capture current block
            builder->CreateBr(done_block);

            builder->SetInsertPoint(done_block);
            if (try_exit_block) {
                PHINode* phi = builder->CreatePHI(tagged_value_type, 2, "guard_result");
                phi->addIncoming(body_result, try_exit_block);
                phi->addIncoming(exc_tagged, handler_exit);  // Use captured block
                restore_guard_binding();
                return phi;
            } else {
                // Body always throws, just return exception value
                restore_guard_binding();
                return exc_tagged;
            }
        }

        restore_guard_binding();
        return packNullToTaggedValue();
    }

Value* EshkolLLVMCodeGen::codegenRaise(const eshkol_operations_t* op) {
        // Get or declare eshkol_raise function
        Function* raise_func = module->getFunction("eshkol_raise");
        if (!raise_func) {
            FunctionType* raise_type = FunctionType::get(builder->getVoidTy(), {builder->getPtrTy()}, false);
            raise_func = Function::Create(raise_type, Function::ExternalLinkage, "eshkol_raise", module.get());
            raise_func->setDoesNotReturn();
        }

        // Get or declare eshkol_make_exception_with_header function (uses consolidated HEAP_PTR type)
        Function* make_exc_func = module->getFunction("eshkol_make_exception_with_header");
        if (!make_exc_func) {
            FunctionType* make_type = FunctionType::get(builder->getPtrTy(),
                {builder->getInt32Ty(), builder->getPtrTy()}, false);
            make_exc_func = Function::Create(make_type, Function::ExternalLinkage, "eshkol_make_exception_with_header", module.get());
        }

        // Get or declare eshkol_set_raised_value (R7RS: store original value for handlers)
        Function* set_raised_func = module->getFunction("eshkol_set_raised_value");
        if (!set_raised_func) {
            FunctionType* set_type = FunctionType::get(builder->getVoidTy(), {builder->getPtrTy()}, false);
            set_raised_func = Function::Create(set_type, Function::ExternalLinkage, "eshkol_set_raised_value", module.get());
        }

        // R7RS: Store the original raised value for with-exception-handler/guard
        // Alloca must be in entry block; evaluate expression in current block
        Function* current_func = builder->GetInsertBlock()->getParent();
        IRBuilder<> entry_builder(&current_func->getEntryBlock(), current_func->getEntryBlock().begin());
        AllocaInst* raised_alloca = entry_builder.CreateAlloca(tagged_value_type, nullptr, "raise_val_store");

        Value* error_msg = nullptr;
        if (op->raise_op.exception) {
            if (op->raise_op.exception->type == ESHKOL_STRING) {
                // String literal: use internStringWithHeader so string? predicate works
                // (header at ptr-8 contains HEAP_SUBTYPE_STRING for guard handlers)
                error_msg = ctx_->internStringWithHeader(op->raise_op.exception->str_val.ptr, HEAP_SUBTYPE_STRING);
                Value* tagged = packPtrToTaggedValue(error_msg, ESHKOL_VALUE_HEAP_PTR);
                builder->CreateStore(tagged, raised_alloca);
                builder->CreateCall(set_raised_func, {raised_alloca});
            } else {
                // Non-string: evaluate expression as typed, convert to tagged value
                // codegenAST returns raw types (i64, double) - must use codegenTypedAST
                // to get proper tagged value for R7RS handler dispatch
                TypedValue raised_typed = codegenTypedAST(op->raise_op.exception);
                // NORETURN SAFETY: If the exception expression itself contained a raise,
                // the block is already terminated. Don't emit more instructions.
                if (eshkol::llvm_compat::terminatorOrNull(builder->GetInsertBlock())) {
                    return UndefValue::get(tagged_value_type);
                }
                Value* raised_tagged = typedValueToTaggedValue(raised_typed);
                if (raised_tagged) {
                    builder->CreateStore(raised_tagged, raised_alloca);
                    builder->CreateCall(set_raised_func, {raised_alloca});
                }
                error_msg = codegenString("user exception");
            }
        }
        if (!error_msg) {
            error_msg = codegenString("raised exception");
        }

        // Create the exception object
        Value* exc = builder->CreateCall(make_exc_func, {
            ConstantInt::get(builder->getInt32Ty(), ESHKOL_EXCEPTION_USER_DEFINED),
            error_msg
        }, "new_exception");

        // Call raise (which doesn't return)
        builder->CreateCall(raise_func, {exc});
        builder->CreateUnreachable();

        // `raise` does not return, and the caller that asked for this form
        // (a `display` lowering its argument, a call evaluating its operands,
        // a `let` initialiser) goes on emitting with the value returned
        // below. That IR is unreachable; it continues in its own block.
        eshkol::continueAfterNoReturn(*builder, "post_raise_dead");

        // Return undef - this code path is unreachable, so the value doesn't matter
        // IMPORTANT: Don't call packNullToTaggedValue() here as it creates instructions
        // after the unreachable terminator, which is invalid LLVM IR
        return UndefValue::get(tagged_value_type);
    }

bool EshkolLLVMCodeGen::callCCContinuationStaysLocal(const eshkol_operations_t* op) {
        const eshkol_ast_t* proc = op->call_cc_op.proc;
        if (!proc || proc->type != ESHKOL_OP) return false;
        const eshkol_operations_t* pop = &proc->operation;
        if (pop->op != ESHKOL_LAMBDA_OP) return false;
        if (pop->lambda_op.is_variadic || pop->lambda_op.num_params != 1) return false;
        const eshkol_ast_t* params = pop->lambda_op.parameters;
        if (!params || params[0].type != ESHKOL_VAR || !params[0].variable.id) return false;
        return continuationUseStaysLocal(pop->lambda_op.body, params[0].variable.id);
    }

bool EshkolLLVMCodeGen::astHasEscapingCallCC(const eshkol_ast_t* ast) {
        if (!ast) return false;
        if (ast->type == ESHKOL_CONS)
            return astHasEscapingCallCC(ast->cons_cell.car) ||
                   astHasEscapingCallCC(ast->cons_cell.cdr);
        if (ast->type != ESHKOL_OP) return false;
        const eshkol_operations_t* op = &ast->operation;
        {
            enum class AstRoute {
                CallCc, Sequence, Let, Lambda, Define, Call,
                Guard, WithRegion, OtherOperations
            };
            switch (eshkol::routeAstOperation(op->op,
                eshkol::AstRouteGroup<AstRoute::CallCc, ESHKOL_CALL_CC_OP>{},
                eshkol::AstRouteGroup<AstRoute::Sequence,
                    ESHKOL_SEQUENCE_OP, ESHKOL_AND_OP, ESHKOL_OR_OP
                >{},
                eshkol::AstRouteGroup<AstRoute::Let,
                    ESHKOL_LET_OP, ESHKOL_LET_STAR_OP, ESHKOL_LETREC_OP, ESHKOL_LETREC_STAR_OP
                >{},
                eshkol::AstRouteGroup<AstRoute::Lambda, ESHKOL_LAMBDA_OP>{},
                eshkol::AstRouteGroup<AstRoute::Define, ESHKOL_DEFINE_OP>{},
                eshkol::AstRouteGroup<AstRoute::Call,
                    ESHKOL_CALL_OP, ESHKOL_IF_OP, ESHKOL_COND_OP, ESHKOL_CASE_OP,
                    ESHKOL_DO_OP
                >{},
                eshkol::AstRouteGroup<AstRoute::Guard, ESHKOL_GUARD_OP>{},
                eshkol::AstRouteGroup<AstRoute::WithRegion, ESHKOL_WITH_REGION_OP>{},
                eshkol::AstRouteGroup<AstRoute::OtherOperations,
                    ESHKOL_INVALID_OP, ESHKOL_COMPOSE_OP, ESHKOL_ADD_OP, ESHKOL_SUB_OP,
                    ESHKOL_MUL_OP, ESHKOL_DIV_OP, ESHKOL_EXTERN_OP, ESHKOL_EXTERN_VAR_OP,
                    ESHKOL_MATCH_OP, ESHKOL_WHEN_OP, ESHKOL_UNLESS_OP, ESHKOL_QUOTE_OP,
                    ESHKOL_QUASIQUOTE_OP, ESHKOL_UNQUOTE_OP, ESHKOL_UNQUOTE_SPLICING_OP, ESHKOL_SET_OP,
                    ESHKOL_DEFINE_TYPE_OP, ESHKOL_HOTT_OP, ESHKOL_IMPORT_OP, ESHKOL_REQUIRE_OP, ESHKOL_PROVIDE_OP,
                    ESHKOL_OWNED_OP, ESHKOL_MOVE_OP, ESHKOL_BORROW_OP, ESHKOL_SHARED_OP,
                    ESHKOL_WEAK_REF_OP, ESHKOL_TENSOR_OP, ESHKOL_DIFF_OP, ESHKOL_DERIVATIVE_OP,
                    ESHKOL_GRADIENT_OP, ESHKOL_JACOBIAN_OP, ESHKOL_HESSIAN_OP, ESHKOL_DIVERGENCE_OP,
                    ESHKOL_CURL_OP, ESHKOL_LAPLACIAN_OP, ESHKOL_DIRECTIONAL_DERIV_OP, ESHKOL_TAYLOR_OP,
                    ESHKOL_DERIVATIVE_N_OP, ESHKOL_TYPE_ANNOTATION_OP, ESHKOL_FORALL_OP, ESHKOL_RAISE_OP,
                    ESHKOL_LET_VALUES_OP, ESHKOL_LET_STAR_VALUES_OP, ESHKOL_VALUES_OP, ESHKOL_CALL_WITH_VALUES_OP,
                    ESHKOL_DEFINE_SYNTAX_OP, ESHKOL_LET_SYNTAX_OP, ESHKOL_LETREC_SYNTAX_OP, ESHKOL_DYNAMIC_WIND_OP,
                    ESHKOL_LOGIC_VAR_OP, ESHKOL_UNIFY_OP, ESHKOL_MAKE_SUBST_OP, ESHKOL_WALK_OP,
                    ESHKOL_MAKE_FACT_OP, ESHKOL_MAKE_KB_OP, ESHKOL_KB_ASSERT_OP, ESHKOL_KB_QUERY_OP,
                    ESHKOL_MAKE_FACTOR_GRAPH_OP, ESHKOL_FG_ADD_FACTOR_OP, ESHKOL_FG_INFER_OP, ESHKOL_FREE_ENERGY_OP,
                    ESHKOL_EXPECTED_FREE_ENERGY_OP, ESHKOL_MAKE_WORKSPACE_OP, ESHKOL_WS_REGISTER_OP, ESHKOL_WS_STEP_OP,
                    ESHKOL_FG_UPDATE_CPT_OP, ESHKOL_FG_OBSERVE_OP, ESHKOL_LOGIC_VAR_PRED_OP, ESHKOL_SUBSTITUTION_PRED_OP,
                    ESHKOL_KB_PRED_OP, ESHKOL_FACT_PRED_OP, ESHKOL_FACTOR_GRAPH_PRED_OP, ESHKOL_WORKSPACE_PRED_OP,
                    ESHKOL_CASE_LAMBDA_OP, ESHKOL_DEFINE_RECORD_TYPE_OP, ESHKOL_PARAMETERIZE_OP, ESHKOL_MAKE_PARAMETER_OP,
                    ESHKOL_COND_EXPAND_OP, ESHKOL_INCLUDE_OP, ESHKOL_SYNTAX_ERROR_OP, ESHKOL_KB_QUERY_PREFIX_OP,
                    ESHKOL_DNC_MAKE_OP, ESHKOL_DNC_CONTENT_ADDR_OP, ESHKOL_DNC_LOC_ADDR_OP, ESHKOL_DNC_READ_OP,
                    ESHKOL_DNC_WRITE_OP, ESHKOL_DNC_ALLOC_WEIGHTS_OP, ESHKOL_DNC_READ_GRAD_OP, ESHKOL_DNC_PRED_OP,
                    ESHKOL_SDNC_PROGRAM_OP, ESHKOL_SDNC_RUN_OP, ESHKOL_SDNC_WEIGHT_GRAD_OP, ESHKOL_SDNC_PARAMS_OP,
                    ESHKOL_SDNC_SET_PARAMS_OP, ESHKOL_SDNC_IMPROVE_OP, ESHKOL_SDNC_PRED_OP, ESHKOL_THE_OP
                >{}
            )) {
            case AstRoute::CallCc:
                return !callCCContinuationStaysLocal(op) ||
                       astHasEscapingCallCC(op->call_cc_op.proc);
            case AstRoute::Sequence:
                for (uint64_t i = 0; i < op->sequence_op.num_expressions; i++)
                    if (astHasEscapingCallCC(&op->sequence_op.expressions[i])) return true;
                return false;
            case AstRoute::Let:
                for (uint64_t i = 0; i < op->let_op.num_bindings; i++)
                    if (astHasEscapingCallCC(&op->let_op.bindings[i])) return true;
                return astHasEscapingCallCC(op->let_op.body);
            case AstRoute::Lambda:
                return astHasEscapingCallCC(op->lambda_op.body);
            case AstRoute::Define:
                return astHasEscapingCallCC(op->define_op.value);
            case AstRoute::Call:
                if (astHasEscapingCallCC(op->call_op.func)) return true;
                for (uint64_t i = 0; i < op->call_op.num_vars; i++)
                    if (astHasEscapingCallCC(&op->call_op.variables[i])) return true;
                return false;
            case AstRoute::Guard:
                for (uint64_t i = 0; i < op->guard_op.num_clauses; i++)
                    if (astHasEscapingCallCC(&op->guard_op.clauses[i])) return true;
                for (uint64_t i = 0; i < op->guard_op.num_body_exprs; i++)
                    if (astHasEscapingCallCC(&op->guard_op.body[i])) return true;
                return false;
            case AstRoute::WithRegion:
                for (uint64_t i = 0; i < op->with_region_op.num_body_exprs; i++)
                    if (astHasEscapingCallCC(&op->with_region_op.body[i])) return true;
                return false;
            case AstRoute::OtherOperations:
                return false;
        }
        }
    }

Value* EshkolLLVMCodeGen::codegenCallCC(const eshkol_operations_t* op) {
        /* call/cc supplies exactly one argument to its procedure. A literal
         * procedure with another fixed arity must be rejected here rather
         * than relying on the general closure dispatcher, which pads missing
         * arguments for legacy dynamic calls. */
        const eshkol_ast_t* proc_ast = op ? op->call_cc_op.proc : nullptr;
        if (proc_ast && proc_ast->type == ESHKOL_OP &&
            proc_ast->operation.op == ESHKOL_LAMBDA_OP &&
            !proc_ast->operation.lambda_op.is_variadic &&
            proc_ast->operation.lambda_op.num_params != 1) {
            eshkol::llvm_codegen_detail::codegenErrorAt(proc_ast,
                "call/cc procedure must accept exactly one argument (got %llu)",
                (unsigned long long)proc_ast->operation.lambda_op.num_params);
            markFatalCodegenError();
            return nullptr;
        }
        if (proc_ast && proc_ast->type == ESHKOL_VAR && proc_ast->variable.id) {
            auto known = function_arity_table.find(proc_ast->variable.id);
            uint64_t fixed = 0;
            const bool variadic = lookupVariadicProcedure(proc_ast->variable.id, &fixed);
            if (known != function_arity_table.end() && !variadic &&
                known->second != 1) {
                eshkol::llvm_codegen_detail::codegenErrorAt(proc_ast,
                    "call/cc procedure must accept exactly one argument (got %llu)",
                    (unsigned long long)known->second);
                markFatalCodegenError();
                return nullptr;
            }
        }
        Function* current_func = builder->GetInsertBlock()->getParent();

        // Declare setjmp if needed
        Function* setjmp_func = getOrDeclareSetjmpFunc();

        // Declare continuation runtime functions.
        //
        // SW-74: the _flags form is what codegen emits, because codegen is the
        // only place that knows whether this particular capture can outlive its
        // frame. The 2-argument eshkol_make_continuation_state() still exists
        // for callers with no classification; it forwards with flags = 0.
        Function* make_state_func = module->getFunction("eshkol_make_continuation_state_flags");
        if (!make_state_func) {
            FunctionType* make_state_type = FunctionType::get(builder->getPtrTy(),
                {builder->getPtrTy(), builder->getPtrTy(), builder->getInt64Ty()}, false);
            make_state_func = Function::Create(make_state_type, Function::ExternalLinkage,
                "eshkol_make_continuation_state_flags", module.get());
        }

        Function* make_cont_func = module->getFunction("eshkol_make_continuation_closure");
        if (!make_cont_func) {
            FunctionType* make_cont_type = FunctionType::get(builder->getPtrTy(),
                {builder->getPtrTy(), builder->getPtrTy()}, false);
            make_cont_func = Function::Create(make_cont_type, Function::ExternalLinkage,
                "eshkol_make_continuation_closure", module.get());
        }

        // Create basic blocks
        BasicBlock* setup_bb = BasicBlock::Create(*context, "callcc_setup", current_func);
        BasicBlock* normal_bb = BasicBlock::Create(*context, "callcc_normal", current_func);
        BasicBlock* invoked_bb = BasicBlock::Create(*context, "callcc_invoked", current_func);
        BasicBlock* done_bb = BasicBlock::Create(*context, "callcc_done", current_func);

        builder->CreateBr(setup_bb);
        builder->SetInsertPoint(setup_bb);

        Value* jmp_buf_alloc = allocaJmpBuf("callcc_jmpbuf");

        const bool stays_local = callCCContinuationStaysLocal(op);

        // Get arena pointer
        Value* arena_ptr = getArenaPtr();

        // A continuation that may outlive its frame may also outlive the
        // region it was captured in. `with-region` redirects
        // eshkol_current_arena(), and an UNPINNED region reclaims that arena at
        // exit — native regions reclaim by escape-promoting the values that
        // leave, and the continuation's own state is not one of them. Putting
        // the continuation's state, closure or stack image there would leave
        // the resume path reading reclaimed memory; it happens to survive only
        // while the freed blocks are not yet reused, which is the
        // dangling-reference failure in its purest form. Allocate from the
        // process-wide shared arena instead, which outlives every region: the
        // failure direction becomes retention, never a dangle, matching the
        // anchor rule in ADR-0011 section 6.2 and what the bytecode VM already
        // does by pinning the region.
        //
        // Escape-only captures keep the current arena, and SW-74 is why that is
        // still right even though such a capture no longer pins: the
        // continuation cannot be invoked after the frame that created it
        // returns, and every enclosing `with-region`'s extent contains that
        // frame's, so its state dies with the region and is never read
        // afterwards. The one region that CAN close inside the capture's extent
        // — a handle-owned one, via `(region-close h)` — makes the runtime pin
        // after all (eshkol_region_any_handle_owned_open()), so the arena is
        // promoted and the state stays readable there too.
        Value* cont_arena = arena_ptr;
        if (!stays_local) {
            Function* shared_arena_func = module->getFunction("get_global_arena_shared");
            if (!shared_arena_func) {
                FunctionType* shared_arena_type =
                    FunctionType::get(builder->getPtrTy(), {}, false);
                shared_arena_func = Function::Create(shared_arena_type,
                    Function::ExternalLinkage, "get_global_arena_shared", module.get());
            }
            cont_arena = builder->CreateCall(shared_arena_func, {}, "cont_arena");
        }

        // Create continuation state on arena.
        //
        // SW-74: hand the runtime the same classification the arena choice above
        // was made with. It decides whether the capture pins the open regions.
        // An escape-only continuation cannot be invoked after its frame returns,
        // and every enclosing `with-region`'s dynamic extent contains that
        // frame's, so it can never read a closed region — pinning it retained
        // one whole region arena per capture for nothing, which is the leak
        // SW-74 records. Anything the classifier does not model reads as "may
        // escape" and pins exactly as before.
        Value* cont_flags = ConstantInt::get(builder->getInt64Ty(),
            stays_local ? ESHKOL_CONT_FLAG_ESCAPE_ONLY : 0);
        Value* state_ptr = builder->CreateCall(make_state_func,
            {cont_arena, jmp_buf_alloc, cont_flags}, "cont_state");

        // Create continuation closure
        Value* cont_closure_ptr = builder->CreateCall(make_cont_func, {cont_arena, state_ptr}, "cont_closure");

        // Package continuation as tagged value (CALLABLE type)
        Value* cont_tagged = packPtrToTaggedValue(cont_closure_ptr, ESHKOL_VALUE_CALLABLE);

        // Call setjmp — returns 0 first time, non-zero when continuation is invoked
        AdForwardSnapshot callcc_ad_snapshot = snapshotAdForwardState();  // SW-229
        Value* callcc_ad_snapshot_depth = snapshotRecursionDepth();
        Value* setjmp_result = builder->CreateCall(setjmp_func, makeSetjmpArgs(jmp_buf_alloc), "callcc_setjmp");
        Value* was_invoked = builder->CreateICmpNE(setjmp_result, ConstantInt::get(builder->getInt32Ty(), 0));

        builder->CreateCondBr(was_invoked, invoked_bb, normal_bb);
        restoreAdForwardStateAt(invoked_bb, callcc_ad_snapshot);
        restoreRecursionDepthAt(invoked_bb, callcc_ad_snapshot_depth);

        // Normal path: call proc with the continuation
        builder->SetInsertPoint(normal_bb);

        // Snapshot the live stack so this continuation stays invocable after
        // the frame capturing it has returned (SW-51). This must run here, on
        // the normal path, rather than in setup_bb: the image has to contain
        // the jmp_buf *after* setjmp wrote it, or resuming would jump through
        // a stale buffer. Failure inside the helper is non-fatal and leaves
        // the continuation escape-only, exactly as before.
        //
        // Skipped entirely when the continuation provably cannot outlive this
        // frame — the escape/early-return idiom — so that overwhelmingly
        // common use keeps the zero-overhead setjmp/longjmp path it has
        // always had. See continuationUseStaysLocal().
        if (!stays_local) {
            Function* capture_stack_func = module->getFunction("eshkol_continuation_capture_stack");
            if (!capture_stack_func) {
                FunctionType* capture_stack_type = FunctionType::get(builder->getVoidTy(),
                    {builder->getPtrTy(), builder->getPtrTy()}, false);
                capture_stack_func = Function::Create(capture_stack_type, Function::ExternalLinkage,
                    "eshkol_continuation_capture_stack", module.get());
            }
            builder->CreateCall(capture_stack_func, {cont_arena, state_ptr});
        }

        // The C stack image does not include the heap/TLS exception-handler
        // chain. Capture it after setjmp has initialized the jump buffer and
        // before the procedure can invoke the continuation or leave the
        // current dynamic extent.
        Function* capture_handlers_func = module->getFunction(
            "eshkol_continuation_capture_handlers");
        if (!capture_handlers_func) {
            FunctionType* capture_handlers_type = FunctionType::get(
                builder->getVoidTy(), {builder->getPtrTy()}, false);
            capture_handlers_func = Function::Create(
                capture_handlers_type, Function::ExternalLinkage,
                "eshkol_continuation_capture_handlers", module.get());
        }
        builder->CreateCall(capture_handlers_func, {state_ptr});

        // Evaluate the procedure argument
        Value* proc_val = codegenAST(op->call_cc_op.proc);

        // Call proc(continuation) via codegenClosureCall
        std::vector<Value*> proc_args = {cont_tagged};
        Value* normal_result = codegenClosureCall(proc_val, proc_args, "call/cc");

        BasicBlock* normal_exit_bb = builder->GetInsertBlock();
        // Check if the block is already terminated (e.g., by another call/cc or raise inside proc)
        if (!eshkol::llvm_compat::terminatorOrNull(normal_exit_bb)) {
            builder->CreateBr(done_bb);
        }

        // Invoked path: continuation was called, retrieve the stored value
        builder->SetInsertPoint(invoked_bb);

        // Load the value from state->value (offset 8 after jmp_buf_ptr)
        Value* value_ptr = builder->CreateGEP(int8_type, state_ptr,
            ConstantInt::get(int64_type, 8));
        Value* invoked_result = builder->CreateLoad(tagged_value_type, value_ptr, "cont_value");

        BasicBlock* invoked_exit_bb = builder->GetInsertBlock();
        builder->CreateBr(done_bb);

        // Merge
        builder->SetInsertPoint(done_bb);
        PHINode* phi = builder->CreatePHI(tagged_value_type, 2, "callcc_result");
        // Only add normal path if it branches to done
        if (eshkol::llvm_compat::terminatorOrNull(normal_exit_bb) &&
            eshkol::llvm_compat::terminatorOrNull(normal_exit_bb)->getNumSuccessors() > 0) {
            bool branches_to_done = false;
            for (unsigned i = 0; i < eshkol::llvm_compat::terminatorOrNull(normal_exit_bb)->getNumSuccessors(); i++) {
                if (eshkol::llvm_compat::terminatorOrNull(normal_exit_bb)->getSuccessor(i) == done_bb) {
                    branches_to_done = true;
                    break;
                }
            }
            if (branches_to_done) {
                phi->addIncoming(normal_result, normal_exit_bb);
            }
        }
        phi->addIncoming(invoked_result, invoked_exit_bb);

        return phi;
    }

void EshkolLLVMCodeGen::pushPortCleanupWind(Value* close_fp) {
        FunctionCallee push_fn = module->getOrInsertFunction(
            "eshkol_push_dynamic_wind_cleanup",
            FunctionType::get(builder->getVoidTy(),
                {builder->getPtrTy(), builder->getPtrTy(), builder->getPtrTy()}, false));
        FunctionCallee cleanup_fn = module->getOrInsertFunction(
            "eshkol_runtime_close_port_cleanup",
            FunctionType::get(builder->getVoidTy(), {builder->getPtrTy()}, false));
        builder->CreateCall(push_fn, {getArenaPtr(), cleanup_fn.getCallee(), close_fp});
    }

void EshkolLLVMCodeGen::popPortCleanupWindAndClose(Value* close_fp) {
        if (eshkol::llvm_compat::terminatorOrNull(builder->GetInsertBlock())) return;
        FunctionCallee pop_fn = module->getOrInsertFunction(
            "eshkol_pop_dynamic_wind", FunctionType::get(builder->getVoidTy(), {}, false));
        builder->CreateCall(pop_fn, {});
        FunctionCallee close_fn = module->getOrInsertFunction(
            "eshkol_runtime_close_port", FunctionType::get(builder->getInt32Ty(),
                {builder->getPtrTy()}, false));
        builder->CreateCall(close_fn, {close_fp});
    }

    // The procedure the runtime uses to enter a thunk of this module:
    //   void __eshkol_call_thunk(const tagged* thunk, tagged* result)
    // Its body is one ordinary closure call, so a thunk entered by the runtime
    // (a dynamic-wind before/after thunk run while a continuation or a raise
    // crosses the extent) follows the same call protocol as a thunk called
    // from generated code: any number of captured variables in either closure
    // layout, rest parameters, and the arity check. Only pointers cross the
    // C boundary.
Function* EshkolLLVMCodeGen::getOrCreateRuntimeThunkCaller() {
        static const char* const kName = "__eshkol_call_thunk";
        if (Function* existing = module->getFunction(kName)) return existing;
        FunctionType* caller_type = FunctionType::get(builder->getVoidTy(),
            {builder->getPtrTy(), builder->getPtrTy()}, false);
        Function* caller = Function::Create(caller_type, Function::InternalLinkage,
                                            kName, module.get());
        caller->getArg(0)->setName("thunk");
        caller->getArg(1)->setName("result");
        // The caller is emitted while another function is being generated:
        // the insertion point and the function the generator considers
        // current both move to the caller for its body and are put back.
        IRBuilderBase::InsertPoint saved = builder->saveIP();
        Function* prev_function = current_function;
        current_function = caller;
        builder->SetInsertPoint(BasicBlock::Create(*context, "entry", caller));
        Value* thunk = builder->CreateLoad(tagged_value_type, caller->getArg(0), "thunk_value");
        std::vector<Value*> no_args;
        Value* result = codegenClosureCall(thunk, no_args, "runtime-thunk");
        if (!eshkol::llvm_compat::terminatorOrNull(builder->GetInsertBlock())) {
            builder->CreateStore(ensureTaggedValue(result), caller->getArg(1));
            builder->CreateRetVoid();
        }
        current_function = prev_function;
        builder->restoreIP(saved);
        return caller;
    }

Value* EshkolLLVMCodeGen::codegenDynamicWind(const eshkol_operations_t* op) {
        // Evaluate the three thunks. Each operand goes through
        // ensureTaggedValue, the normalisation every other procedure operand
        // gets: before/after are stored into tagged slots for the wind stack,
        // so an operand that compiled to a raw scalar, or to no value at all
        // because it already reported a diagnostic, must be tagged first.
        Value* before_val = codegenAST(op->dynamic_wind_op.before);
        // NORETURN SAFETY: If the expression computing the before thunk raised,
        // the block is terminated. Don't emit more instructions.
        if (eshkol::llvm_compat::terminatorOrNull(builder->GetInsertBlock())) {
            return UndefValue::get(tagged_value_type);
        }
        Value* thunk_val = codegenAST(op->dynamic_wind_op.thunk);
        if (eshkol::llvm_compat::terminatorOrNull(builder->GetInsertBlock())) {
            return UndefValue::get(tagged_value_type);
        }
        Value* after_val = codegenAST(op->dynamic_wind_op.after);
        if (eshkol::llvm_compat::terminatorOrNull(builder->GetInsertBlock())) {
            return UndefValue::get(tagged_value_type);
        }
        before_val = ensureTaggedValue(before_val);
        thunk_val = ensureTaggedValue(thunk_val);
        after_val = ensureTaggedValue(after_val);

        // Push dynamic-wind entry onto the stack (stores before/after for unwinding)
        Function* push_wind_func = module->getFunction("eshkol_push_dynamic_wind");
        if (!push_wind_func) {
            FunctionType* push_type = FunctionType::get(builder->getVoidTy(),
                {builder->getPtrTy(), builder->getPtrTy(), builder->getPtrTy(),
                 builder->getPtrTy()}, false);
            push_wind_func = Function::Create(push_type, Function::ExternalLinkage,
                "eshkol_push_dynamic_wind", module.get());
        }
        Function* pop_wind_func = module->getFunction("eshkol_pop_dynamic_wind");
        if (!pop_wind_func) {
            FunctionType* pop_type = FunctionType::get(builder->getVoidTy(), {}, false);
            pop_wind_func = Function::Create(pop_type, Function::ExternalLinkage,
                "eshkol_pop_dynamic_wind", module.get());
        }

        // Alloca for before/after tagged values so we can pass ptrs to push
        Function* current_func = builder->GetInsertBlock()->getParent();
        IRBuilder<> entry_builder(&current_func->getEntryBlock(), current_func->getEntryBlock().begin());
        AllocaInst* before_alloca = entry_builder.CreateAlloca(tagged_value_type, nullptr, "dw_before");
        AllocaInst* after_alloca = entry_builder.CreateAlloca(tagged_value_type, nullptr, "dw_after");

        builder->CreateStore(before_val, before_alloca);
        builder->CreateStore(after_val, after_alloca);

        // Call before() — 0 args
        std::vector<Value*> no_args;
        codegenClosureCall(before_val, no_args, "dynamic-wind-before");

        // Push wind entry AFTER before() succeeds (R7RS: before is called on entry)
        Value* arena_ptr = getArenaPtr();
        builder->CreateCall(push_wind_func,
            {arena_ptr, before_alloca, after_alloca, getOrCreateRuntimeThunkCaller()});

        // Call thunk() — 0 args, capture result
        Value* result = codegenClosureCall(thunk_val, no_args, "dynamic-wind-thunk");

        // Pop wind entry
        builder->CreateCall(pop_wind_func, {});

        // Call after() — 0 args
        codegenClosureCall(after_val, no_args, "dynamic-wind-after");

        return result;
    }

Value* EshkolLLVMCodeGen::codegenWithExceptionHandler(const eshkol_operations_t* op) {
        // with-exception-handler is parsed as a regular CALL_OP with 2 args
        if (op->call_op.num_vars < 2) {
            eshkol_debug("with-exception-handler requires 2 arguments (handler thunk)");
            return packNullToTaggedValue();
        }

        // Evaluate handler and thunk expressions (these produce closure tagged values)
        Value* handler_val = codegenAST(&op->call_op.variables[0]);
        // NORETURN SAFETY: If the handler expression itself raised
        if (eshkol::llvm_compat::terminatorOrNull(builder->GetInsertBlock())) {
            return UndefValue::get(tagged_value_type);
        }
        Value* thunk_val = codegenAST(&op->call_op.variables[1]);
        // NORETURN SAFETY: If the thunk expression itself raised
        if (eshkol::llvm_compat::terminatorOrNull(builder->GetInsertBlock())) {
            return UndefValue::get(tagged_value_type);
        }

        if (!handler_val || !thunk_val) {
            return packNullToTaggedValue();
        }

        // Get runtime functions (reuse existing declarations from guard)
        Function* push_handler_func = module->getFunction("eshkol_push_exception_handler");
        Function* pop_handler_func = module->getFunction("eshkol_pop_exception_handler");
        Function* setjmp_func = getOrDeclareSetjmpFunc();
        Function* get_raised_func = module->getFunction("eshkol_get_raised_value");
        Function* get_exception_func = module->getFunction("eshkol_get_current_exception");
        Function* secondary_raise_func = module->getFunction("eshkol_raise_secondary_exception");

        if (!push_handler_func) {
            FunctionType* push_type = FunctionType::get(builder->getVoidTy(), {builder->getPtrTy()}, false);
            push_handler_func = Function::Create(push_type, Function::ExternalLinkage, "eshkol_push_exception_handler", module.get());
        }
        if (!pop_handler_func) {
            FunctionType* pop_type = FunctionType::get(builder->getVoidTy(), {}, false);
            pop_handler_func = Function::Create(pop_type, Function::ExternalLinkage, "eshkol_pop_exception_handler", module.get());
        }
        if (!get_raised_func) {
            FunctionType* get_raised_type = FunctionType::get(builder->getVoidTy(), {builder->getPtrTy()}, false);
            get_raised_func = Function::Create(get_raised_type, Function::ExternalLinkage, "eshkol_get_raised_value", module.get());
        }
        if (!get_exception_func) {
            FunctionType* get_exception_type = FunctionType::get(
                builder->getPtrTy(), {}, false);
            get_exception_func = Function::Create(
                get_exception_type, Function::ExternalLinkage,
                "eshkol_get_current_exception", module.get());
        }
        if (!secondary_raise_func) {
            FunctionType* secondary_raise_type = FunctionType::get(
                builder->getVoidTy(), {builder->getPtrTy()}, false);
            secondary_raise_func = Function::Create(
                secondary_raise_type, Function::ExternalLinkage,
                "eshkol_raise_secondary_exception", module.get());
            secondary_raise_func->setDoesNotReturn();
        }

        Function* current_func = builder->GetInsertBlock()->getParent();

        // Create basic blocks
        BasicBlock* setup_block = BasicBlock::Create(*context, "weh_setup", current_func);
        BasicBlock* try_block = BasicBlock::Create(*context, "weh_try", current_func);
        BasicBlock* handler_block = BasicBlock::Create(*context, "weh_handler", current_func);
        BasicBlock* done_block = BasicBlock::Create(*context, "weh_done", current_func);

        // Branch from current block to setup
        builder->CreateBr(setup_block);

        // Setup block: allocate jmp_buf, push handler, call setjmp
        builder->SetInsertPoint(setup_block);

        Value* jmp_buf_alloc = allocaJmpBuf("weh_jmp_buf");

        // Push exception handler
        builder->CreateCall(push_handler_func, {jmp_buf_alloc});

        // Record the handler procedure on the frame, for raise-continuable,
        // which calls it without unwinding to this frame.
        {
            Function* set_proc_func = module->getFunction("eshkol_set_exception_handler_procedure");
            if (!set_proc_func) {
                set_proc_func = Function::Create(
                    FunctionType::get(builder->getVoidTy(), {builder->getPtrTy()}, false),
                    Function::ExternalLinkage, "eshkol_set_exception_handler_procedure", module.get());
            }
            IRBuilder<> weh_entry(&current_func->getEntryBlock(), current_func->getEntryBlock().begin());
            AllocaInst* proc_slot = weh_entry.CreateAlloca(tagged_value_type, nullptr, "weh_handler_proc");
            builder->CreateStore(ensureTaggedValue(handler_val), proc_slot);
            builder->CreateCall(set_proc_func, {proc_slot});
        }

        // Call setjmp - returns 0 on first call, non-zero when longjmp fires
        AdForwardSnapshot weh_ad_snapshot = snapshotAdForwardState();    // SW-229
        Value* weh_ad_snapshot_depth = snapshotRecursionDepth();
        Value* setjmp_result = builder->CreateCall(setjmp_func, makeSetjmpArgs(jmp_buf_alloc), "weh_setjmp");
        Value* is_exception = builder->CreateICmpNE(setjmp_result, ConstantInt::get(builder->getInt32Ty(), 0));

        builder->CreateCondBr(is_exception, handler_block, try_block);
        restoreAdForwardStateAt(handler_block, weh_ad_snapshot);
        restoreRecursionDepthAt(handler_block, weh_ad_snapshot_depth);

        // Try block: call the thunk (0 args)
        builder->SetInsertPoint(try_block);
        std::vector<Value*> no_args;
        Value* thunk_result = codegenClosureCall(thunk_val, no_args, "with-exception-handler-thunk");

        // Pop handler after normal completion
        // Note: codegenClosureCall may have changed the insert block
        BasicBlock* try_end_block = builder->GetInsertBlock();
        bool try_terminated = eshkol::llvm_compat::terminatorOrNull(try_end_block) != nullptr;

        BasicBlock* try_exit_block = nullptr;
        if (!try_terminated) {
            builder->CreateCall(pop_handler_func, {});
            try_exit_block = builder->GetInsertBlock();
            builder->CreateBr(done_block);
        }

        // Handler block: pop handler, get raised value, call handler closure
        builder->SetInsertPoint(handler_block);
        builder->CreateCall(pop_handler_func, {});
        Value* original_exception = builder->CreateCall(
            get_exception_func, {}, "weh_original_exception");

        // Get the original raised value (R7RS-compliant)
        IRBuilder<> entry_builder(&current_func->getEntryBlock(), current_func->getEntryBlock().begin());
        AllocaInst* raised_alloca = entry_builder.CreateAlloca(tagged_value_type, nullptr, "weh_raised_val");
        builder->CreateCall(get_raised_func, {raised_alloca});
        Value* raised_val = builder->CreateLoad(tagged_value_type, raised_alloca, "weh_raised");

        // Call handler with the raised value
        std::vector<Value*> handler_args = {raised_val};
        Value* handler_result = codegenClosureCall(handler_val, handler_args, "with-exception-handler-handler");

        BasicBlock* handler_end_block = builder->GetInsertBlock();
        bool handler_terminated = eshkol::llvm_compat::terminatorOrNull(handler_end_block) != nullptr;

        BasicBlock* handler_exit_block = nullptr;
        if (!handler_terminated) {
            builder->CreateCall(secondary_raise_func, {original_exception});
            builder->CreateUnreachable();
        }

        // Done block: merge results with PHI
        builder->SetInsertPoint(done_block);

        if (try_exit_block && handler_exit_block) {
            PHINode* phi = builder->CreatePHI(tagged_value_type, 2, "weh_result");
            phi->addIncoming(thunk_result, try_exit_block);
            phi->addIncoming(handler_result, handler_exit_block);
            return phi;
        } else if (try_exit_block) {
            return thunk_result;
        } else if (handler_exit_block) {
            return handler_result;
        }

        return packNullToTaggedValue();
    }

Value* EshkolLLVMCodeGen::codegenRaiseContinuable(const eshkol_operations_t* op) {
        if (op->call_op.num_vars != 1) {
            eshkol_arity_error_current("raise-continuable requires exactly 1 argument");
            return nullptr;
        }
        TypedValue obj_tv = codegenTypedAST(&op->call_op.variables[0]);
        if (eshkol::llvm_compat::terminatorOrNull(builder->GetInsertBlock())) {
            return UndefValue::get(tagged_value_type);
        }
        if (!obj_tv.llvm_value) return nullptr;
        Value* obj = typedValueToTaggedValue(obj_tv);

        Function* begin_func = module->getFunction("eshkol_raise_continuable_begin");
        if (!begin_func) {
            begin_func = Function::Create(
                FunctionType::get(builder->getPtrTy(), {builder->getPtrTy(), builder->getPtrTy()}, false),
                Function::ExternalLinkage, "eshkol_raise_continuable_begin", module.get());
        }
        Function* end_func = module->getFunction("eshkol_raise_continuable_end");
        if (!end_func) {
            end_func = Function::Create(
                FunctionType::get(builder->getVoidTy(), {builder->getPtrTy()}, false),
                Function::ExternalLinkage, "eshkol_raise_continuable_end", module.get());
        }

        Function* cur = builder->GetInsertBlock()->getParent();
        IRBuilder<> entry_builder(&cur->getEntryBlock(), cur->getEntryBlock().begin());
        AllocaInst* obj_slot = entry_builder.CreateAlloca(tagged_value_type, nullptr, "rc_obj");
        AllocaInst* proc_slot = entry_builder.CreateAlloca(tagged_value_type, nullptr, "rc_handler");
        builder->CreateStore(obj, obj_slot);
        Value* frame = builder->CreateCall(begin_func, {obj_slot, proc_slot}, "rc_frame");
        Value* handler = builder->CreateLoad(tagged_value_type, proc_slot, "rc_handler_val");
        std::vector<Value*> args = {obj};
        Value* result = codegenClosureCall(handler, args, "raise-continuable-handler");
        if (!eshkol::llvm_compat::terminatorOrNull(builder->GetInsertBlock())) {
            builder->CreateCall(end_func, {frame});
        }
        return result;
    }

void EshkolLLVMCodeGen::emitMultipleValuesRaise(const char* message) {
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

Value* EshkolLLVMCodeGen::codegenValues(const eshkol_operations_t* op) {
        uint64_t num_values = op->values_op.num_values;

        // Special case: (values x) returns x directly (single value optimization)
        if (num_values == 1) {
            return codegenAST(&op->values_op.expressions[0]);
        }

        // Zero or multiple values: create an opaque multi-value object.  In
        // particular, `(values)` is NOT Scheme null: call-with-values must be
        // able to distinguish a zero-value result from one ordinary null value.
        // Structure: [count: size_t, val1: tagged, val2: tagged, ...]

        // Call arena_allocate_multi_value to allocate the multi-value object
        Function* alloc_func = module->getFunction("arena_allocate_multi_value");
        if (!alloc_func) {
            FunctionType* alloc_type = FunctionType::get(builder->getPtrTy(),
                {builder->getPtrTy(), int64_type}, false);
            alloc_func = Function::Create(alloc_type, Function::ExternalLinkage,
                "arena_allocate_multi_value", module.get());
        }

        // Get current arena
        Value* arena = getArenaPtr();

        // Allocate multi-value object
        Value* mv_ptr = builder->CreateCall(alloc_func,
            {arena, ConstantInt::get(int64_type, num_values)}, "multi_value");

        // Store each value into the multi-value object
        // Layout: size_t count at offset 0, then array of tagged values
        size_t offset = sizeof(size_t);  // Skip the count (already set by allocator)

        for (uint64_t i = 0; i < num_values; i++) {
            Value* val = codegenAST(&op->values_op.expressions[i]);
            if (!val) {
                eshkol_error("Failed to codegen value expression in 'values'");
                return packNullToTaggedValue();
            }

            // CRITICAL: codegenAST returns raw values for primitives (i64, double) but
            // tagged values for complex types. We need to ensure all values are tagged.
            Value* tagged_val = ensureTaggedValue(val);

            // Store value at offset
            Value* elem_ptr = builder->CreateGEP(builder->getInt8Ty(), mv_ptr,
                ConstantInt::get(int64_type, offset + i * sizeof(eshkol_tagged_value_t)), "mv_elem_ptr");
            Value* typed_ptr = builder->CreatePointerCast(elem_ptr,
                ptr_type);
            builder->CreateStore(tagged_val, typed_ptr);
        }

        // Return the multi-value object as a HEAP_PTR with MULTI_VALUE subtype
        // The subtype is stored in the object header by arena_allocate_multi_value
        // Note: HEAP_PTR (8) and STRING_PTR (8) are the same value in current type system
        return packPtrToTaggedValue(mv_ptr, ESHKOL_VALUE_HEAP_PTR);
    }

Value* EshkolLLVMCodeGen::codegenCallWithValues(const eshkol_operations_t* op) {
        // Evaluate producer thunk (a zero-argument function)
        Value* producer_val = codegenAST(op->call_with_values_op.producer);
        if (!producer_val) {
            eshkol_error("Failed to codegen producer in call-with-values");
            return packNullToTaggedValue();
        }

        // Call the producer thunk (zero arguments) to get the multi-value result
        std::vector<Value*> no_args;
        Value* produced = codegenClosureCall(producer_val, no_args, "call-with-values-producer");

        // Evaluate consumer function
        Value* consumer_val = codegenAST(op->call_with_values_op.consumer);
        if (!consumer_val) {
            eshkol_error("Failed to codegen consumer in call-with-values");
            return packNullToTaggedValue();
        }

        // Check the object subtype, not merely the HEAP_PTR tag.  Scheme
        // vectors, strings, cons cells, parameters, and many other ordinary
        // one-value objects share that outer tag and must never be unpacked.
        Value* is_multi_value = isHeapSubtype(produced, HEAP_SUBTYPE_MULTI_VALUE);

        // For single value, just call consumer with that value
        // For multi-value, unpack and call with all values

        // Create blocks for the check
        Function* current_func = builder->GetInsertBlock()->getParent();
        BasicBlock* multi_block = BasicBlock::Create(*context, "multi_value", current_func);
        BasicBlock* single_block = BasicBlock::Create(*context, "single_value", current_func);
        BasicBlock* merge_block = BasicBlock::Create(*context, "cwv_merge", current_func);

        builder->CreateCondBr(is_multi_value, multi_block, single_block);

        // Multi-value block: unpack values and call consumer with them
        builder->SetInsertPoint(multi_block);
        Value* mv_result = callConsumerWithMultiValue(consumer_val, produced);
        builder->CreateBr(merge_block);
        multi_block = builder->GetInsertBlock();

        // Single-value block: call consumer with single value
        builder->SetInsertPoint(single_block);
        Value* single_result = callConsumerWithSingleValue(consumer_val, produced);
        builder->CreateBr(merge_block);
        single_block = builder->GetInsertBlock();

        // Merge
        builder->SetInsertPoint(merge_block);
        PHINode* phi = builder->CreatePHI(tagged_value_type, 2, "cwv_result");
        phi->addIncoming(mv_result, multi_block);
        phi->addIncoming(single_result, single_block);

        return phi;
    }

Value* EshkolLLVMCodeGen::callConsumerWithMultiValue(Value* consumer, Value* multi_val) {
        // Extract the pointer from the tagged value
        Value* mv_ptr = unpackPtrFromTaggedValue(multi_val);

        // Read the count from the multi-value object
        Value* count_ptr = builder->CreatePointerCast(mv_ptr, ptr_type);
        Value* count = builder->CreateLoad(int64_type, count_ptr, "mv_count");

        constexpr int MAX_DYNAMIC_VALUES = 16;

        size_t offset = sizeof(size_t);

        // Create switch for different value counts (0..16).
        Function* current_func = builder->GetInsertBlock()->getParent();
        BasicBlock* merge_bb = BasicBlock::Create(*context, "mv_merge", current_func);
        BasicBlock* overflow_bb = BasicBlock::Create(*context, "mv_arity_overflow", current_func);

        SwitchInst* sw = builder->CreateSwitch(count, overflow_bb, MAX_DYNAMIC_VALUES + 1);

        std::vector<std::pair<BasicBlock*, Value*>> results;

        // Zero values call a genuinely zero-argument consumer.
        BasicBlock* zero_bb = BasicBlock::Create(*context, "mv_case_0", current_func);
        sw->addCase(ConstantInt::get(int64_type, 0), zero_bb);
        builder->SetInsertPoint(zero_bb);
        Value* zero_result = codegenClosureCall(consumer, {}, "call-with-values-zero");
        builder->CreateBr(merge_bb);
        results.push_back({builder->GetInsertBlock(), zero_result});

        // Generate case blocks for each arity
        for (int n = 1; n <= MAX_DYNAMIC_VALUES; n++) {
            BasicBlock* case_bb = BasicBlock::Create(*context, "mv_case_" + std::to_string(n), current_func);
            sw->addCase(ConstantInt::get(int64_type, n), case_bb);

            builder->SetInsertPoint(case_bb);
            // Load only the validated prefix in its matching case.  Hoisting
            // MAX_DYNAMIC_VALUES loads before the switch would read beyond a
            // zero/small packet even when those values are never selected.
            std::vector<Value*> case_args;
            case_args.reserve((size_t)n);
            for (int i = 0; i < n; i++) {
                Value* elem_ptr = builder->CreateGEP(builder->getInt8Ty(), mv_ptr,
                    ConstantInt::get(int64_type,
                        offset + i * sizeof(eshkol_tagged_value_t)), "mv_elem");
                Value* typed_ptr = builder->CreatePointerCast(elem_ptr, ptr_type);
                case_args.push_back(
                    builder->CreateLoad(tagged_value_type, typed_ptr, "mv_val"));
            }
            Value* result = codegenClosureCall(consumer, case_args, "call-with-values");
            builder->CreateBr(merge_bb);
            results.push_back({builder->GetInsertBlock(), result});
        }

        // The closure dispatcher has a deliberate 16-argument dynamic ceiling.
        // Exceeding it is a diagnosed capability error, never silent truncation.
        builder->SetInsertPoint(overflow_bb);
        emitMultipleValuesRaise(
            "call-with-values produced more than 16 values; dynamic closure dispatch limit exceeded");

        // Merge all results
        builder->SetInsertPoint(merge_bb);
        PHINode* phi = builder->CreatePHI(tagged_value_type, results.size(), "mv_result");
        for (auto& [bb, val] : results) {
            phi->addIncoming(val, bb);
        }

        return phi;
    }

Value* EshkolLLVMCodeGen::callClosureWithArgs(Value* closure, const std::vector<Value*>& args, Value* actual_count) {
        (void)actual_count;  // Not needed - codegenClosureCall handles arity
        // Delegate to codegenClosureCall which properly handles closures with captures
        return codegenClosureCall(closure, args, "call-with-values");
    }

Value* EshkolLLVMCodeGen::callConsumerWithSingleValue(Value* consumer, Value* val) {
        std::vector<Value*> args = {val};
        return callClosureWithArgs(consumer, args, ConstantInt::get(int64_type, 1));
    }

Value* EshkolLLVMCodeGen::codegenLetValues(const eshkol_operations_t* op) {
        bool is_star = (op->op == ESHKOL_LET_STAR_VALUES_OP);

        // Save the complete lexical environment.  Both forms introduce a
        // scope and must restore shadowed bindings exactly after the body.
        const std::unordered_map<std::string, Value*> saved_env = symbol_table;

        auto bind_produced_values = [&](Value* raw_produced, char** vars,
                                        uint64_t var_count) -> bool {
            if (!raw_produced) return false;
            Value* produced = ensureTaggedValue(raw_produced);
            Value* is_multi = isHeapSubtype(produced, HEAP_SUBTYPE_MULTI_VALUE);
            Function* current_func = builder->GetInsertBlock()->getParent();

            BasicBlock* multi_bb = BasicBlock::Create(*context, "lv_multi", current_func);
            BasicBlock* single_bb = BasicBlock::Create(*context, "lv_single", current_func);
            BasicBlock* multi_ok_bb = BasicBlock::Create(*context, "lv_multi_arity_ok", current_func);
            BasicBlock* single_ok_bb = var_count == 1
                ? BasicBlock::Create(*context, "lv_single_arity_ok", current_func)
                : nullptr;
            BasicBlock* error_bb = BasicBlock::Create(*context, "lv_arity_error", current_func);
            BasicBlock* merge_bb = BasicBlock::Create(*context, "lv_merge", current_func);

            builder->CreateCondBr(is_multi, multi_bb, single_bb);

            // Packet path: validate count before reading any element.
            builder->SetInsertPoint(multi_bb);
            Value* mv_ptr = unpackPtrFromTaggedValue(produced);
            Value* count_ptr = builder->CreatePointerCast(mv_ptr, ptr_type);
            Value* count = builder->CreateLoad(int64_type, count_ptr, "lv_count");
            Value* count_ok = builder->CreateICmpEQ(
                count, ConstantInt::get(int64_type, var_count));
            builder->CreateCondBr(count_ok, multi_ok_bb, error_bb);

            builder->SetInsertPoint(multi_ok_bb);
            std::vector<Value*> multi_vals;
            multi_vals.reserve((size_t)var_count);
            const size_t offset = sizeof(size_t);
            for (uint64_t j = 0; j < var_count; j++) {
                Value* elem_ptr = builder->CreateGEP(builder->getInt8Ty(), mv_ptr,
                    ConstantInt::get(int64_type,
                        offset + j * sizeof(eshkol_tagged_value_t)), "lv_elem");
                Value* typed_ptr = builder->CreatePointerCast(elem_ptr, ptr_type);
                multi_vals.push_back(
                    builder->CreateLoad(tagged_value_type, typed_ptr, "lv_val"));
            }
            builder->CreateBr(merge_bb);
            BasicBlock* multi_exit_bb = builder->GetInsertBlock();

            // An ordinary object is exactly one Scheme value, regardless of
            // its outer HEAP_PTR tag.  It is valid only for one formal.
            builder->SetInsertPoint(single_bb);
            if (single_ok_bb) {
                builder->CreateBr(single_ok_bb);
                builder->SetInsertPoint(single_ok_bb);
                builder->CreateBr(merge_bb);
            } else {
                builder->CreateBr(error_bb);
            }
            BasicBlock* single_exit_bb = single_ok_bb ? builder->GetInsertBlock() : nullptr;

            builder->SetInsertPoint(error_bb);
            std::string message = "let-values arity mismatch: expected " +
                std::to_string(var_count) + " value" +
                (var_count == 1 ? "" : "s");
            emitMultipleValuesRaise(message.c_str());

            builder->SetInsertPoint(merge_bb);
            for (uint64_t j = 0; j < var_count; j++) {
                PHINode* phi = builder->CreatePHI(tagged_value_type,
                    single_ok_bb ? 2 : 1, std::string("lv_") + vars[j]);
                phi->addIncoming(multi_vals[j], multi_exit_bb);
                if (single_ok_bb) phi->addIncoming(produced, single_exit_bb);
                const std::string var_name = vars[j] ? vars[j] : "";
                if (astSetsVar(op->let_values_op.body, var_name)) {
                    Value* storage = nullptr;
                    const bool durable = astHasEscapingCallCC(op->let_values_op.body);
                    const bool observed_after_mutation =
                        astMayBeObservedAfterMutation(op->let_values_op.body, var_name);
                    if (eshkol_mutation_may_be_observed_after_mutation(
                            true, observed_after_mutation, durable)) {
                        storage = builder->CreateCall(
                            getArenaAllocateFunc(), {getArenaPtr(), sizeConst(16)},
                            var_name + "_let_values_cell");
                    } else {
                        Function* fn = builder->GetInsertBlock()->getParent();
                        IRBuilderBase::InsertPoint saved_ip = builder->saveIP();
                        builder->SetInsertPoint(&fn->getEntryBlock(),
                                                fn->getEntryBlock().begin());
                        storage = builder->CreateAlloca(
                            tagged_value_type, nullptr, var_name + "_let_values");
                        builder->restoreIP(saved_ip);
                    }
                    builder->CreateStore(phi, storage);
                    symbol_table[var_name] = storage;
                } else {
                    symbol_table[var_name] = phi;
                }
            }
            return true;
        };

        if (!is_star) {
            // R7RS let-values evaluates every producer in the original outer
            // environment before installing any bindings.
            std::vector<Value*> produced_values;
            produced_values.reserve((size_t)op->let_values_op.num_bindings);
            for (uint64_t i = 0; i < op->let_values_op.num_bindings; i++) {
                Value* produced = codegenAST(&op->let_values_op.producers[i]);
                if (!produced) {
                    symbol_table = saved_env;
                    eshkol_error("Failed to codegen producer in let-values");
                    return packNullToTaggedValue();
                }
                produced_values.push_back(produced);
            }
            for (uint64_t i = 0; i < op->let_values_op.num_bindings; i++) {
                if (!bind_produced_values(produced_values[(size_t)i],
                        op->let_values_op.binding_vars[i],
                        op->let_values_op.binding_var_counts[i])) {
                    symbol_table = saved_env;
                    return packNullToTaggedValue();
                }
            }
        } else {
            // let*-values installs each clause before compiling the next
            // producer, so later clauses see the earlier bindings.
            for (uint64_t i = 0; i < op->let_values_op.num_bindings; i++) {
                Value* produced = codegenAST(&op->let_values_op.producers[i]);
                if (!produced || !bind_produced_values(produced,
                        op->let_values_op.binding_vars[i],
                        op->let_values_op.binding_var_counts[i])) {
                    symbol_table = saved_env;
                    eshkol_error("Failed to codegen producer in let*-values");
                    return packNullToTaggedValue();
                }
            }
        }

        // Evaluate body
        Value* result = codegenAST(op->let_values_op.body);

        symbol_table = saved_env;

        return result ? result : packNullToTaggedValue();
    }

Value* EshkolLLVMCodeGen::codegenQuasiquoteEscape(const eshkol_ast_t* escape) {
        if (!escape || escape->type != ESHKOL_OP ||
            (escape->operation.op != ESHKOL_UNQUOTE_OP &&
             escape->operation.op != ESHKOL_UNQUOTE_SPLICING_OP)) {
            return packNullToTaggedValue();
        }

        // Quasiquote lowers escapes internally instead of routing the escape
        // node through codegenAST().  Emit the same execution hook here so an
        // evaluated comma/comma-at earns evidence, while an escape in an
        // untaken branch still earns none.  The body itself is then compiled
        // normally and retains its own source evidence.
        emitLanguageCoverage(escape);
        if (escape->operation.call_op.num_vars > 0) {
            return codegenAST(&escape->operation.call_op.variables[0]);
        }
        return packNullToTaggedValue();
    }

Value* EshkolLLVMCodeGen::codegenQuasiquote(const eshkol_ast_t* ast) {
        if (!ast) return packNullToTaggedValue();

        // Inline unquote / unquote-splicing at the outer level: `(,expr) would
        // not reach here because it's wrapped by the parser as a list, but a
        // bare `,expr` at the very top of a quasiquote does.
        if (ast->type == ESHKOL_OP) {
            // Quasiquoted vector template: `#(1 ,(+ 2 2) 3). The parser emits a
            // 1-D TENSOR_OP whose elements are quasiquoted data (possibly
            // UNQUOTE / UNQUOTE_SPLICING). Materialise a list first — reusing
            // the exact unquote/splice machinery as the list path — then
            // vectorise it via eshkol_list_to_vector_sret. Result is a
            // heterogeneous Scheme vector, per R7RS.
            if (ast->operation.op == ESHKOL_TENSOR_OP) {
                uint64_t n = ast->operation.tensor_op.total_elements;
                const eshkol_ast_t* elems = ast->operation.tensor_op.elements;
                Value* acc = packNullToTaggedValue();
                for (int64_t i = (int64_t)n - 1; i >= 0; --i) {
                    const eshkol_ast_t* elem = &elems[i];
                    if (elem->type == ESHKOL_OP &&
                        elem->operation.op == ESHKOL_UNQUOTE_SPLICING_OP) {
                        Value* spliced = codegenQuasiquoteEscape(elem);
                        Value* spliced_tagged = ensureTaggedValue(spliced);
                        Value* acc_tagged = ensureTaggedValue(acc);
                        Value* out_slot = builder->CreateAlloca(tagged_value_type);
                        Value* lhs_slot = builder->CreateAlloca(tagged_value_type);
                        Value* rhs_slot = builder->CreateAlloca(tagged_value_type);
                        builder->CreateStore(spliced_tagged, lhs_slot);
                        builder->CreateStore(acc_tagged, rhs_slot);
                        llvm::FunctionCallee append_fn =
                            module->getOrInsertFunction("eshkol_append_tagged_sret",
                                FunctionType::get(Type::getVoidTy(*context),
                                    {PointerType::getUnqual(*context),
                                     PointerType::getUnqual(*context),
                                     PointerType::getUnqual(*context)}, false));
                        builder->CreateCall(append_fn, {out_slot, lhs_slot, rhs_slot});
                        acc = builder->CreateLoad(tagged_value_type, out_slot);
                    } else {
                        Value* elem_val = codegenQuasiquote(elem);
                        Value* cons_int =
                            codegenTaggedArenaConsCellFromTaggedValue(
                                ensureTaggedValue(elem_val),
                                ensureTaggedValue(acc));
                        acc = packPtrToTaggedValue(
                            builder->CreateIntToPtr(cons_int, builder->getPtrTy()),
                            ESHKOL_VALUE_HEAP_PTR);
                    }
                }
                // Convert the materialised list to a Scheme vector.
                Value* list_slot = builder->CreateAlloca(tagged_value_type);
                Value* vec_slot = builder->CreateAlloca(tagged_value_type);
                builder->CreateStore(ensureTaggedValue(acc), list_slot);
                llvm::FunctionCallee l2v_fn =
                    module->getOrInsertFunction("eshkol_list_to_vector_sret",
                        FunctionType::get(Type::getVoidTy(*context),
                            {PointerType::getUnqual(*context),
                             PointerType::getUnqual(*context)}, false));
                builder->CreateCall(l2v_fn, {vec_slot, list_slot});
                return builder->CreateLoad(tagged_value_type, vec_slot);
            }
            if (ast->operation.op == ESHKOL_UNQUOTE_OP) {
                return codegenQuasiquoteEscape(ast);
            }
            if (ast->operation.op == ESHKOL_UNQUOTE_SPLICING_OP) {
                // Bare splice at top-level — evaluate the body. Splicing into
                // an enclosing list is handled in the CALL_OP branch below.
                return codegenQuasiquoteEscape(ast);
            }

            // Dotted-pair tail from parser: `(a b . ,expr) becomes
            // CALL_OP(cons, car, cdr) where either arg may be UNQUOTE.
            // Evaluate both in quasiquote context and build a real cons cell.
            if (ast->operation.op == ESHKOL_CALL_OP &&
                ast->operation.call_op.func &&
                ast->operation.call_op.func->type == ESHKOL_VAR &&
                ast->operation.call_op.func->variable.id &&
                strcmp(ast->operation.call_op.func->variable.id, "cons") == 0 &&
                ast->operation.call_op.num_vars == 2) {
                Value* car_val = codegenQuasiquote(&ast->operation.call_op.variables[0]);
                Value* cdr_val = codegenQuasiquote(&ast->operation.call_op.variables[1]);
                Value* cons_int = codegenTaggedArenaConsCellFromTaggedValue(
                    ensureTaggedValue(car_val), ensureTaggedValue(cdr_val));
                return packPtrToTaggedValue(
                    builder->CreateIntToPtr(cons_int, builder->getPtrTy()),
                    ESHKOL_VALUE_HEAP_PTR);
            }

            // The parser encodes quasi-quoted lists as a CALL_OP whose func is
            // the symbol "list". Intercept that here so we evaluate each
            // element rather than treating the whole call as quoted data.
            if (ast->operation.op == ESHKOL_CALL_OP &&
                ast->operation.call_op.func &&
                ast->operation.call_op.func->type == ESHKOL_VAR &&
                ast->operation.call_op.func->variable.id &&
                strcmp(ast->operation.call_op.func->variable.id, "list") == 0) {

                uint64_t n = ast->operation.call_op.num_vars;

                // Build result right-to-left so splicing just appends the
                // spliced list in front of the running accumulator.
                Value* acc = packNullToTaggedValue();
                for (int64_t i = (int64_t)n - 1; i >= 0; --i) {
                    const eshkol_ast_t* elem = &ast->operation.call_op.variables[i];
                    if (elem->type == ESHKOL_OP &&
                        elem->operation.op == ESHKOL_UNQUOTE_SPLICING_OP) {
                        // Evaluate the splice body and append it to acc via
                        // the C runtime helper (avoids a large inline loop in
                        // IR for what is a rare path).
                        Value* spliced = codegenQuasiquoteEscape(elem);
                        Value* spliced_tagged = ensureTaggedValue(spliced);
                        Value* acc_tagged = ensureTaggedValue(acc);

                        // Allocate out slot + lhs slot + rhs slot on stack,
                        // call eshkol_append_tagged_sret(out, lhs, rhs).
                        Value* out_slot = builder->CreateAlloca(tagged_value_type);
                        Value* lhs_slot = builder->CreateAlloca(tagged_value_type);
                        Value* rhs_slot = builder->CreateAlloca(tagged_value_type);
                        builder->CreateStore(spliced_tagged, lhs_slot);
                        builder->CreateStore(acc_tagged, rhs_slot);

                        llvm::FunctionCallee append_fn =
                            module->getOrInsertFunction("eshkol_append_tagged_sret",
                                FunctionType::get(Type::getVoidTy(*context),
                                    {PointerType::getUnqual(*context),
                                     PointerType::getUnqual(*context),
                                     PointerType::getUnqual(*context)}, false));
                        builder->CreateCall(append_fn, {out_slot, lhs_slot, rhs_slot});

                        acc = builder->CreateLoad(tagged_value_type, out_slot);
                    } else {
                        Value* elem_val = codegenQuasiquote(elem);
                        Value* cons_int =
                            codegenTaggedArenaConsCellFromTaggedValue(
                                ensureTaggedValue(elem_val),
                                ensureTaggedValue(acc));
                        acc = packPtrToTaggedValue(
                            builder->CreateIntToPtr(cons_int, builder->getPtrTy()),
                            ESHKOL_VALUE_HEAP_PTR);
                    }
                }
                return acc;
            }

            // Any other ESHKOL_OP (including QUOTE_OP for nested (quote x) and
            // nested QUASIQUOTE_OP) falls through to codegenQuotedAST which
            // represents it as literal data.
        }

        // For cons cells, recursively process car and cdr (legacy path — the
        // parser now emits CALL_OP(list,...) instead of CONS trees, but a few
        // call sites still construct CONS ASTs directly).
        if (ast->type == ESHKOL_CONS) {
            Value* car_val = codegenQuasiquote(ast->cons_cell.car);
            Value* cdr_val = codegenQuasiquote(ast->cons_cell.cdr);

            if (ast->cons_cell.car && ast->cons_cell.car->type == ESHKOL_OP &&
                ast->cons_cell.car->operation.op == ESHKOL_UNQUOTE_SPLICING_OP) {
                // Splice into the tail list.
                Value* car_tagged = ensureTaggedValue(car_val);
                Value* cdr_tagged = ensureTaggedValue(cdr_val);
                Value* out_slot = builder->CreateAlloca(tagged_value_type);
                Value* lhs_slot = builder->CreateAlloca(tagged_value_type);
                Value* rhs_slot = builder->CreateAlloca(tagged_value_type);
                builder->CreateStore(car_tagged, lhs_slot);
                builder->CreateStore(cdr_tagged, rhs_slot);
                llvm::FunctionCallee append_fn =
                    module->getOrInsertFunction("eshkol_append_tagged_sret",
                        FunctionType::get(Type::getVoidTy(*context),
                            {PointerType::getUnqual(*context),
                             PointerType::getUnqual(*context),
                             PointerType::getUnqual(*context)}, false));
                builder->CreateCall(append_fn, {out_slot, lhs_slot, rhs_slot});
                return builder->CreateLoad(tagged_value_type, out_slot);
            }

            Value* cons_int = codegenTaggedArenaConsCellFromTaggedValue(car_val, cdr_val);
            return packPtrToTaggedValue(builder->CreateIntToPtr(cons_int, builder->getPtrTy()), ESHKOL_VALUE_HEAP_PTR);
        }

        // For other types (atoms, variables, literals), quote as-is.
        return codegenQuotedAST(ast);
    }

    // ===== END QUASIQUOTATION OPERATIONS =====

    // ===== PATTERN MATCHING OPERATIONS =====

    // A literal pattern matches a value equal to it. The runtime equal?
    // routine compares numbers, characters, booleans and symbols by eqv?
    // (exact and inexact stay distinct, flonums compare by representation,
    // heap numbers by value), and strings and quoted compound data by
    // structure. Returns an i1.
Value* EshkolLLVMCodeGen::matchCompareValues(Value* val1, Value* val2) {
        Function* func = builder->GetInsertBlock()->getParent();
        IRBuilder<> entry(&func->getEntryBlock(), func->getEntryBlock().begin());
        Value* arg1_ptr = entry.CreateAlloca(tagged_value_type, nullptr, "match_subject");
        Value* arg2_ptr = entry.CreateAlloca(tagged_value_type, nullptr, "match_literal");
        builder->CreateStore(val1, arg1_ptr);
        builder->CreateStore(val2, arg2_ptr);
        return builder->CreateCall(eshkol_deep_equal_func, {arg1_ptr, arg2_ptr}, "values_equal");
    }

Value* EshkolLLVMCodeGen::matchIsPair(Value* val) {
        Value* is_heap = builder->CreateICmpEQ(getBaseType(getTaggedValueType(val)),
            ConstantInt::get(int8_type, ESHKOL_VALUE_HEAP_PTR));
        Value* is_nonnull = builder->CreateICmpNE(unpackInt64FromTaggedValue(val),
            ConstantInt::get(int64_type, 0));
        Function* func = builder->GetInsertBlock()->getParent();
        BasicBlock* entry_bb = builder->GetInsertBlock();
        BasicBlock* subtype_bb = BasicBlock::Create(*context, "match_pair_subtype", func);
        BasicBlock* done_bb = BasicBlock::Create(*context, "match_pair_done", func);
        builder->CreateCondBr(builder->CreateAnd(is_heap, is_nonnull), subtype_bb, done_bb);
        builder->SetInsertPoint(subtype_bb);
        Value* is_cons = tagged_->isCons(val);
        BasicBlock* subtype_exit = builder->GetInsertBlock();
        builder->CreateBr(done_bb);
        builder->SetInsertPoint(done_bb);
        PHINode* result = builder->CreatePHI(int1_type, 2, "is_pair");
        result->addIncoming(ConstantInt::getFalse(*context), entry_bb);
        result->addIncoming(is_cons, subtype_exit);
        return result;
    }

Value* EshkolLLVMCodeGen::matchIsNull(Value* val) {
        Value* type = getTaggedValueType(val);
        return builder->CreateICmpEQ(type,
            ConstantInt::get(int8_type, ESHKOL_VALUE_NULL), "is_null");
    }

Value* EshkolLLVMCodeGen::matchGetCar(Value* val) {
        Value* ptr = unpackPtrFromTaggedValue(val);
        Value* car_ptr = builder->CreatePointerCast(ptr,
            ptr_type);
        return builder->CreateLoad(tagged_value_type, car_ptr, "car_val");
    }

Value* EshkolLLVMCodeGen::matchGetCdr(Value* val) {
        Value* ptr = unpackPtrFromTaggedValue(val);
        Value* cdr_ptr = builder->CreateGEP(builder->getInt8Ty(), ptr,
            ConstantInt::get(int64_type, sizeof(eshkol_tagged_value_t)), "cdr_addr");
        Value* typed_cdr_ptr = builder->CreatePointerCast(cdr_ptr,
            ptr_type);
        return builder->CreateLoad(tagged_value_type, typed_cdr_ptr, "cdr_val");
    }

    // Recursive pattern matching - returns i1 indicating if pattern matches
    // If match succeeds, binds pattern variables in symbol_table
    // fail_block: where to branch on match failure
    // continue_block: where to branch on match success (after bindings)
Value* EshkolLLVMCodeGen::compilePatternMatch(const eshkol_pattern_t* pattern, Value* val,
                               BasicBlock* fail_block,
                               std::vector<std::pair<std::string, Value*>>& bindings) {
        if (!pattern) {
            return ConstantInt::getTrue(*context);
        }
        if (codegen_depth_exceeded_) {
            return ConstantInt::getFalse(*context);
        }
        const size_t pattern_budget = eshkol_reader_max_pass_depth();
        if ((pattern_budget != 0 && codegen_ast_depth_ >= pattern_budget) ||
            !eshkol_stack_headroom_ok()) {
            codegen_depth_exceeded_ = true;
            char message[320];
            eshkol_reader_depth_message("compiling a match pattern",
                                        pattern_budget != 0 ? pattern_budget : codegen_ast_depth_,
                                        message, sizeof(message));
            eshkol_error("match pattern nesting too deep: %s", message);
            markFatalCodegenError();
            return ConstantInt::getFalse(*context);
        }
        struct ScopedPatternDepth {
            size_t& depth;
            explicit ScopedPatternDepth(size_t& d) : depth(d) { ++depth; }
            ~ScopedPatternDepth() { --depth; }
        } pattern_depth_guard(codegen_ast_depth_);

        Function* current_func = builder->GetInsertBlock()->getParent();

        switch (pattern->type) {
            case PATTERN_WILDCARD:
                // Wildcard always matches, no binding
                return ConstantInt::getTrue(*context);

            case PATTERN_VARIABLE: {
                // Variable always matches and binds the value
                if (pattern->variable.name) {
                    bindings.push_back({pattern->variable.name, val});
                }
                return ConstantInt::getTrue(*context);
            }

            case PATTERN_LITERAL: {
                if (!pattern->literal.value) {
                    return ConstantInt::getFalse(*context);
                }
                TypedValue lit_tv = codegenTypedAST(pattern->literal.value);
                if (!lit_tv.llvm_value) {
                    return ConstantInt::getFalse(*context);
                }
                Value* lit_val = typedValueToTaggedValue(lit_tv);
                return matchCompareValues(val, lit_val);
            }

            case PATTERN_CONS: {
                // Cons matches if value is a pair and car/cdr match sub-patterns
                Value* is_pair = matchIsPair(val);

                BasicBlock* match_pair = BasicBlock::Create(*context, "match_cons", current_func);
                BasicBlock* no_match = BasicBlock::Create(*context, "cons_fail", current_func);
                BasicBlock* after_cons = BasicBlock::Create(*context, "after_cons", current_func);

                builder->CreateCondBr(is_pair, match_pair, no_match);

                // Pair matched - check car and cdr
                builder->SetInsertPoint(match_pair);
                Value* car_val = matchGetCar(val);
                Value* cdr_val = matchGetCdr(val);

                // Match car pattern
                Value* car_match = compilePatternMatch(pattern->cons.car_pattern, car_val,
                                                        fail_block, bindings);

                BasicBlock* check_cdr = BasicBlock::Create(*context, "check_cdr", current_func);
                builder->CreateCondBr(car_match, check_cdr, no_match);

                // Match cdr pattern
                builder->SetInsertPoint(check_cdr);
                Value* cdr_match = compilePatternMatch(pattern->cons.cdr_pattern, cdr_val,
                                                        fail_block, bindings);

                builder->CreateCondBr(cdr_match, after_cons, no_match);

                // No match - jump to fail
                builder->SetInsertPoint(no_match);
                builder->CreateBr(fail_block);

                // After successful cons match
                builder->SetInsertPoint(after_cons);
                return ConstantInt::getTrue(*context);
            }

            case PATTERN_LIST: {
                // List pattern matches a proper list with exact number of elements
                uint64_t num_patterns = pattern->list.num_patterns;

                BasicBlock* match_success = BasicBlock::Create(*context, "list_match_ok", current_func);
                BasicBlock* match_fail = BasicBlock::Create(*context, "list_match_fail", current_func);

                Value* current_val = val;

                // Match each element
                for (uint64_t i = 0; i < num_patterns; i++) {
                    // Check if current is a pair
                    Value* is_pair = matchIsPair(current_val);

                    BasicBlock* elem_match = BasicBlock::Create(*context, "list_elem", current_func);
                    builder->CreateCondBr(is_pair, elem_match, match_fail);

                    builder->SetInsertPoint(elem_match);

                    // Get car and match with pattern
                    Value* car_val = matchGetCar(current_val);
                    Value* elem_match_result = compilePatternMatch(pattern->list.patterns[i],
                                                                    car_val, match_fail, bindings);

                    BasicBlock* next_elem = BasicBlock::Create(*context, "list_next", current_func);
                    builder->CreateCondBr(elem_match_result, next_elem, match_fail);

                    builder->SetInsertPoint(next_elem);

                    // Move to cdr for next iteration
                    current_val = matchGetCdr(current_val);
                }

                // After all elements, remaining must be null (proper list)
                Value* is_null = matchIsNull(current_val);
                builder->CreateCondBr(is_null, match_success, match_fail);

                // Fail block
                builder->SetInsertPoint(match_fail);
                builder->CreateBr(fail_block);

                // Success
                builder->SetInsertPoint(match_success);
                return ConstantInt::getTrue(*context);
            }

            case PATTERN_VECTOR: {
                val = tagged_->resolveDenseTensorNode(val);
                Value* vector = isHeapSubtype(val, HEAP_SUBTYPE_VECTOR);
                Value* tensor = isHeapSubtype(val, HEAP_SUBTYPE_TENSOR);
                BasicBlock* shape = BasicBlock::Create(*context, "vector_shape", current_func);
                builder->CreateCondBr(builder->CreateOr(vector, tensor), shape, fail_block);
                builder->SetInsertPoint(shape);
                Value* length = unpackInt64FromTaggedValue(coll_->vectorLengthValue(val, true));
                const uint64_t count = pattern->list.num_patterns;
                Value* matched = builder->CreateICmpEQ(length, builder->getInt64(count));
                for (uint64_t i = 0; i < count; ++i) {
                    BasicBlock* element = BasicBlock::Create(*context, "vector_element", current_func);
                    builder->CreateCondBr(matched, element, fail_block);
                    builder->SetInsertPoint(element);
                    Value* item = coll_->vectorRefValue(val, builder->getInt64(i));
                    matched = compilePatternMatch(pattern->list.patterns[i], item, fail_block, bindings);
                }
                return matched;
            }

            case PATTERN_PREDICATE: {
                // Predicate pattern: (? pred) matches if (pred val) is true.
                //
                // Two shapes for `pred`:
                //   (a) a bare symbol like `number?` — most R7RS predicates
                //       are codegen-inline builtins, not first-class closures,
                //       so looking them up as variables fails with
                //       "Undefined variable: number?". Instead we synthesise
                //       a call AST `(number? val)` and run it through the
                //       normal codegen dispatch, which handles builtins.
                //   (b) any other expression — evaluate it, expect a callable,
                //       and call with our value. This covers user lambdas and
                //       first-class procedures bound via (define pred ...).
                if (!pattern->predicate.predicate) {
                    return ConstantInt::getFalse(*context);
                }

                eshkol_ast_t* pred_ast = pattern->predicate.predicate;

                // Path (a): bare symbol → synthesise (symbol val) call.
                if (pred_ast->type == ESHKOL_VAR && pred_ast->variable.id) {
                    // Build a call AST whose func is the predicate symbol and
                    // whose single arg is a placeholder variable pointing at
                    // our already-computed `val`. We stash `val` in a scratch
                    // alloca and reference it through a gensym name.
                    Value* val_slot = builder->CreateAlloca(tagged_value_type, nullptr,
                                                           "pat_pred_arg");
                    builder->CreateStore(ensureTaggedValue(val), val_slot);
                    // Use a per-compilation counter (not the slot's heap
                    // address) to keep IR deterministic across runs.
                    std::string slot_name = std::string("__pat_pred_arg_") +
                                            std::to_string(name_uniquifier_++);
                    symbol_table[slot_name] = val_slot;

                    eshkol_ast_t arg_var;
                    arg_var.type = ESHKOL_VAR;
                    arg_var.variable.id = const_cast<char*>(slot_name.c_str());
                    arg_var.variable.data = nullptr;

                    eshkol_ast_t func_var;
                    func_var.type = ESHKOL_VAR;
                    func_var.variable.id = pred_ast->variable.id;
                    func_var.variable.data = nullptr;

                    eshkol_ast_t call_ast;
                    call_ast.type = ESHKOL_OP;
                    call_ast.operation.op = ESHKOL_CALL_OP;
                    call_ast.operation.call_op.func = &func_var;
                    call_ast.operation.call_op.num_vars = 1;
                    call_ast.operation.call_op.variables = &arg_var;

                    Value* result = codegenAST(&call_ast);
                    symbol_table.erase(slot_name);
                    if (!result) return ConstantInt::getFalse(*context);
                    Value* truth = flow_->isTruthy(result);
                    // Optional binding: (? pred name) binds val to `name`.
                    if (pattern->predicate.binding_name) {
                        bindings.push_back({pattern->predicate.binding_name, val});
                    }
                    return truth;
                }

                // Path (b): first-class callable — evaluate, call, test.
                TypedValue pred_tv = codegenTypedAST(pred_ast);
                if (!pred_tv.llvm_value) {
                    return ConstantInt::getFalse(*context);
                }
                Value* pred_val = typedValueToTaggedValue(pred_tv);

                Value* result = callClosureWithArgs(pred_val, {val},
                                                     ConstantInt::get(int64_type, 1));
                if (!result) {
                    return ConstantInt::getFalse(*context);
                }

                Value* truth = flow_->isTruthy(result);
                // Optional binding: (? pred name) binds val to `name`.
                if (pattern->predicate.binding_name) {
                    bindings.push_back({pattern->predicate.binding_name, val});
                }
                return truth;
            }

            case PATTERN_OR: {
                // Or pattern: (or p1 p2 ...) matches if any sub-pattern matches
                if (pattern->or_pat.num_patterns == 0) {
                    return ConstantInt::getFalse(*context);
                }

                BasicBlock* match_success = BasicBlock::Create(*context, "or_success", current_func);
                std::map<std::string, std::map<BasicBlock*, Value*>> alternatives;
                std::vector<BasicBlock*> exits;
                for (uint64_t i = 0; i < pattern->or_pat.num_patterns; ++i) {
                    BasicBlock* next = BasicBlock::Create(*context, "or_next", current_func);
                    auto local = bindings;
                    Value* matched = compilePatternMatch(pattern->or_pat.patterns[i], val, next, local);
                    BasicBlock* exit = builder->GetInsertBlock();
                    for (size_t j = bindings.size(); j < local.size(); ++j)
                        alternatives[local[j].first][exit] = local[j].second;
                    exits.push_back(exit);
                    builder->CreateCondBr(matched, match_success, next);
                    builder->SetInsertPoint(next);
                }
                builder->CreateBr(fail_block);
                builder->SetInsertPoint(match_success);
                for (const auto& [name, incoming] : alternatives) {
                    Value* fallback = Constant::getNullValue(tagged_value_type);
                    for (const auto& prior : bindings)
                        if (prior.first == name) fallback = prior.second;
                    auto* phi = builder->CreatePHI(tagged_value_type, exits.size(), name);
                    for (BasicBlock* exit : exits) {
                        auto it = incoming.find(exit);
                        phi->addIncoming(it == incoming.end() ? fallback : it->second, exit);
                    }
                    bindings.emplace_back(name, phi);
                }
                return ConstantInt::getTrue(*context);
            }

            default:
                eshkol_warn("Unknown pattern type: %d", pattern->type);
                return ConstantInt::getFalse(*context);
        }
    }

Value* EshkolLLVMCodeGen::codegenMatch(const eshkol_operations_t* op) {
        if (op->match_op.num_clauses == 0) {
            eshkol_warn("match requires at least one clause");
            return packNullToTaggedValue();
        }

        // Evaluate the expression to match against
        TypedValue expr_tv = codegenTypedAST(op->match_op.expr);
        if (!expr_tv.llvm_value) {
            eshkol_error("Failed to codegen match expression");
            return packNullToTaggedValue();
        }
        // NORETURN SAFETY: If the match expression itself raised
        if (eshkol::llvm_compat::terminatorOrNull(builder->GetInsertBlock())) {
            return UndefValue::get(tagged_value_type);
        }
        Value* match_value = typedValueToTaggedValue(expr_tv);

        Function* current_func = builder->GetInsertBlock()->getParent();
        BasicBlock* done_block = BasicBlock::Create(*context, "match_done", current_func);
        BasicBlock* no_match_block = BasicBlock::Create(*context, "match_error", current_func);

        std::vector<std::pair<Value*, BasicBlock*>> phi_inputs;

        // Process each clause
        for (uint64_t i = 0; i < op->match_op.num_clauses; i++) {
            const eshkol_match_clause_t* clause = &op->match_op.clauses[i];

            BasicBlock* try_clause = BasicBlock::Create(*context, "match_clause", current_func);
            BasicBlock* next_clause = BasicBlock::Create(*context, "match_next", current_func);

            builder->CreateBr(try_clause);
            builder->SetInsertPoint(try_clause);

            // Save current symbol table for this clause's scope
            std::unordered_map<std::string, Value*> saved_env = symbol_table;

            // Collect bindings from pattern matching
            std::vector<std::pair<std::string, Value*>> bindings;

            // Compile pattern match
            Value* pattern_match = compilePatternMatch(clause->pattern, match_value,
                                                        next_clause, bindings);

            BasicBlock* matched = BasicBlock::Create(*context, "match_bound", current_func);
            builder->CreateCondBr(pattern_match, matched, next_clause);
            builder->SetInsertPoint(matched);
            for (const auto& [name, value] : bindings) {
                Value* cell;
                if (astVarCapturedByNestedClosure(clause->body, name) ||
                    astVarCapturedByNestedClosure(clause->guard, name)) {
                    cell = builder->CreateCall(getArenaAllocateFunc(), {getArenaPtr(), sizeConst(16)}, name);
                } else {
                    IRBuilder<> entry(&current_func->getEntryBlock(), current_func->getEntryBlock().begin());
                    cell = entry.CreateAlloca(tagged_value_type, nullptr, name);
                }
                builder->CreateStore(value, cell);
                symbol_table[name] = cell;
            }

            if (clause->guard) {
                TypedValue guard_tv = codegenTypedAST(clause->guard);
                // NORETURN SAFETY: If the guard expression raised
                if (eshkol::llvm_compat::terminatorOrNull(builder->GetInsertBlock())) {
                    symbol_table = saved_env;
                    builder->SetInsertPoint(next_clause);
                    continue;
                }
                BasicBlock* body = BasicBlock::Create(*context, "match_body", current_func);
                Value* passed = guard_tv.llvm_value
                    ? flow_->isTruthy(typedValueToTaggedValue(guard_tv)) : builder->getFalse();
                builder->CreateCondBr(passed, body, next_clause);
                builder->SetInsertPoint(body);
            }

            TypedValue body_tv = codegenTypedAST(clause->body);
            if (!eshkol::llvm_compat::terminatorOrNull(builder->GetInsertBlock())) {
                Value* body_result = body_tv.llvm_value ? typedValueToTaggedValue(body_tv)
                                                        : packNullToTaggedValue();
                BasicBlock* after_body = builder->GetInsertBlock();
                builder->CreateBr(done_block);
                phi_inputs.push_back({body_result, after_body});
            }

            // Restore symbol table
            symbol_table = saved_env;

            // Next clause
            builder->SetInsertPoint(next_clause);
        }

        // No clause matched — check if match expression is exhaustive
        builder->CreateBr(no_match_block);

        builder->SetInsertPoint(no_match_block);

        // Detect if any clause is a catch-all (wildcard/variable without guard)
        bool has_catchall = false;
        for (uint64_t i = 0; i < op->match_op.num_clauses; i++) {
            const eshkol_match_clause_t* clause = &op->match_op.clauses[i];
            if (clause->pattern && !clause->guard &&
                (clause->pattern->type == PATTERN_WILDCARD ||
                 clause->pattern->type == PATTERN_VARIABLE)) {
                has_catchall = true;
                break;
            }
        }

        if (!has_catchall) {
            // Compile-time warning
            eshkol_warn("match expression has no catch-all clause (_ or else) — "
                        "will raise runtime error if no pattern matches");

            // Runtime error: raise exception via eshkol_raise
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
            Value* error_msg = codegenString("match: no clause matched — "
                                              "non-exhaustive pattern match");
            Value* exc_type = ConstantInt::get(builder->getInt32Ty(), ESHKOL_EXCEPTION_ERROR);
            Value* exception = builder->CreateCall(make_exc_func, {exc_type, error_msg});
            builder->CreateCall(raise_func, {exception});
            builder->CreateUnreachable();
        } else {
            // Has catch-all — no_match_block is unreachable in practice,
            // but provide a safe fallback
            phi_inputs.push_back({packNullToTaggedValue(), no_match_block});
            builder->CreateBr(done_block);
        }

        // Done block - merge all results
        builder->SetInsertPoint(done_block);

        if (phi_inputs.size() == 1) {
            return phi_inputs[0].first;
        }

        PHINode* result = builder->CreatePHI(tagged_value_type, phi_inputs.size(), "match_result");
        for (auto& [val, block] : phi_inputs) {
            result->addIncoming(val, block);
        }

        return result;
    }

Value* EshkolLLVMCodeGen::callBuiltinEqv(Value* arg1, Value* arg2) {
        // Get types
        Value* type1 = getTaggedValueType(arg1);
        Value* type2 = getTaggedValueType(arg2);
        Value* base_type1 = getBaseType(type1);
        Value* base_type2 = getBaseType(type2);

        // For eqv?, we check if types are "numeric compatible"
        Value* is_int1 = builder->CreateICmpEQ(base_type1,
            ConstantInt::get(int8_type, ESHKOL_VALUE_INT64));
        Value* is_int2 = builder->CreateICmpEQ(base_type2,
            ConstantInt::get(int8_type, ESHKOL_VALUE_INT64));
        Value* is_double1 = builder->CreateICmpEQ(base_type1,
            ConstantInt::get(int8_type, ESHKOL_VALUE_DOUBLE));
        Value* is_double2 = builder->CreateICmpEQ(base_type2,
            ConstantInt::get(int8_type, ESHKOL_VALUE_DOUBLE));
        Value* is_char1 = builder->CreateICmpEQ(base_type1,
            ConstantInt::get(int8_type, ESHKOL_VALUE_CHAR));
        Value* is_char2 = builder->CreateICmpEQ(base_type2,
            ConstantInt::get(int8_type, ESHKOL_VALUE_CHAR));

        // Both are numbers?
        Value* is_num1 = builder->CreateOr(is_int1, is_double1);
        Value* is_num2 = builder->CreateOr(is_int2, is_double2);
        Value* both_numbers = builder->CreateAnd(is_num1, is_num2);

        // Both are chars?
        Value* both_chars = builder->CreateAnd(is_char1, is_char2);

        // For same type comparison
        Value* types_match = builder->CreateICmpEQ(base_type1, base_type2);

        // For integers/chars, compare int values
        Value* data1 = unpackInt64FromTaggedValue(arg1);
        Value* data2 = unpackInt64FromTaggedValue(arg2);
        Value* int_equal = builder->CreateICmpEQ(data1, data2);

        // For doubles, use numeric equality
        Value* double1 = unpackDoubleFromTaggedValue(arg1);
        Value* double2 = unpackDoubleFromTaggedValue(arg2);
        Value* double_equal = builder->CreateFCmpOEQ(double1, double2);

        // Same-type number comparison
        Value* both_double = builder->CreateAnd(is_double1, is_double2);
        Value* same_type_num_equal = builder->CreateSelect(both_double, double_equal, int_equal);

        // eqv? for numbers: same type and equal value
        Value* num_result = builder->CreateAnd(types_match, same_type_num_equal);

        // eqv? for chars: compare char codes
        Value* char_result = builder->CreateAnd(both_chars, int_equal);

        // For non-numbers, fall back to eq? semantics (type + pointer/value equality)
        Value* non_num_result = builder->CreateAnd(types_match, int_equal);

        // Select based on whether we're comparing numbers or chars
        Value* result = builder->CreateSelect(both_numbers, num_result,
            builder->CreateSelect(both_chars, char_result, non_num_result));

        return result;
    }

Value* EshkolLLVMCodeGen::codegenCase(const eshkol_operations_t* op) {
        return flow_->codegenCase(op);
    }

bool EshkolLLVMCodeGen::doFormCapturesVar(const eshkol_operations_t* op,
                           const eshkol_ast_t* main_cons,
                           const std::string& var) {
        if (astVarCapturedByNestedClosure(main_cons, var)) return true;
        for (uint64_t i = 0; i < op->call_op.num_vars; i++) {
            if (astVarCapturedByNestedClosure(&op->call_op.variables[i], var)) return true;
        }
        return false;
    }

bool EshkolLLVMCodeGen::doFormSetsVar(const eshkol_operations_t* op,
                       const eshkol_ast_t* main_cons,
                       const std::string& var) {
        if (astSetsVar(main_cons, var)) return true;
        for (uint64_t i = 0; i < op->call_op.num_vars; i++)
            if (astSetsVar(&op->call_op.variables[i], var)) return true;
        return false;
    }

Value* EshkolLLVMCodeGen::codegenDo(const eshkol_operations_t* op) {
        if (!op->call_op.func || op->call_op.func->type != ESHKOL_CONS) {
            eshkol_warn("do requires properly formed structure");
            return nullptr;
        }

        const eshkol_ast_t* main_cons = op->call_op.func;
        const eshkol_ast_t* bindings_list = main_cons->cons_cell.car;
        const eshkol_ast_t* test_clause = main_cons->cons_cell.cdr;

        if (!bindings_list || !test_clause || test_clause->type != ESHKOL_CONS) {
            eshkol_warn("do: invalid bindings or test clause");
            return nullptr;
        }

        const eshkol_ast_t* test_ast = test_clause->cons_cell.car;
        const eshkol_ast_t* results_list = test_clause->cons_cell.cdr;
        bool do_has_escaping_callcc = astHasEscapingCallCC(main_cons);
        for (uint64_t i = 0; i < op->call_op.num_vars; i++)
            do_has_escaping_callcc = do_has_escaping_callcc ||
                astHasEscapingCallCC(&op->call_op.variables[i]);

        Function* current_func = builder->GetInsertBlock()->getParent();

        // Create basic blocks
        BasicBlock* loop_header = BasicBlock::Create(*context, "do_loop_header", current_func);
        BasicBlock* loop_body = BasicBlock::Create(*context, "do_loop_body", current_func);
        BasicBlock* loop_step = BasicBlock::Create(*context, "do_loop_step", current_func);
        BasicBlock* loop_exit = BasicBlock::Create(*context, "do_loop_exit", current_func);

        // Collect binding information
        std::vector<std::string> var_names;
        std::vector<Value*> var_allocas;
        std::vector<const eshkol_ast_t*> step_exprs;
        // R7RS 4.2.4: each iteration of `do` binds FRESH locations. A variable
        // that a closure captures therefore gets a new arena cell at the top of
        // every iteration, seeded from the value the previous step computed
        // (held in `iteration_values`), so a closure made in one iteration keeps
        // that iteration's variable instead of seeing every later step. Other
        // variables keep one cell for the whole loop.
        std::vector<Value*> iteration_values;
        // The fresh cell of each iteration is allocated in the iteration's own
        // arena scope when the loop has one (below), so a closure that does not
        // outlive the iteration takes its cell with it, and one that escapes
        // through a loop variable is carried out by the scope's promotion. The
        // iteration-scope analysis deliberately permits leaks through the
        // loop-carried values, so it cannot decide whether a fresh cell is
        // observable -- every captured variable gets one.

        // Initialize loop variables
        if (bindings_list->type == ESHKOL_OP && bindings_list->operation.op == ESHKOL_CALL_OP) {
            for (uint64_t i = 0; i < bindings_list->operation.call_op.num_vars; i++) {
                const eshkol_ast_t* binding = &bindings_list->operation.call_op.variables[i];
                if (binding->type != ESHKOL_CONS) continue;

                const eshkol_ast_t* var_ast = binding->cons_cell.car;
                const eshkol_ast_t* inner_cons = binding->cons_cell.cdr;
                if (!var_ast || !inner_cons || inner_cons->type != ESHKOL_CONS) continue;

                const eshkol_ast_t* init_ast = inner_cons->cons_cell.car;
                const eshkol_ast_t* step_ast = inner_cons->cons_cell.cdr;

                if (var_ast->type != ESHKOL_VAR || !var_ast->variable.id) continue;

                std::string var_name = var_ast->variable.id;
                var_names.push_back(var_name);
                step_exprs.push_back(step_ast);

                // ESH-0074c: choose the loop variable's STORAGE CLASS *before* any
                // of the loop is emitted.
                //
                // A `do` variable is read from three places emitted at three
                // different times — the header test (first), the body (second) and
                // the step expressions (third) — but codegenDo writes the step
                // result to the cell it cached here. The closure-capture machinery
                // (codegenLambda, "CLOSURE ESCAPE FIX") *rebinds* a captured stack
                // alloca to fresh arena storage mid-body and repoints symbol_table
                // at it, so a closure over a `do` variable used to split the
                // variable in two: the step read the arena cell and wrote the stack
                // alloca, while the header test kept reading the stale alloca it had
                // already been emitted against. `(= i 3)` then never became true —
                // an INFINITE LOOP whose every iteration allocated a fresh closure,
                // i.e. unbounded arena growth ending in SIGKILL (exit 137):
                //     (do ((i 0 (+ i 1)) (acc 0)) ((= i 3) acc)
                //         ((lambda () (set! acc (+ acc i)))))
                // Merely *reading* a loop variable from a body closure was enough;
                // mutation was not required.
                //
                // Deciding up front removes the ordering hazard entirely rather than
                // patching one of its three symptoms: when a closure in this form
                // captures the variable, the cell is arena storage from the start,
                // which is what the capture machinery would have converged on anyway
                // — and because arena storage is already a pointer-typed CallInst it
                // takes codegenLambda's "existing arena storage" branch, which
                // pointer-passes WITHOUT rebinding anything. Otherwise the variable
                // keeps its stack alloca and stays promotable by mem2reg, so
                // closure-free `do` loops are unchanged.
                const bool captured = doFormCapturesVar(op, main_cons, var_name);
                const bool mutated = doFormSetsVar(op, main_cons, var_name);
                const bool durable = do_has_escaping_callcc;
                const bool observed_after_mutation =
                    astMayBeObservedAfterMutation(main_cons, var_name) ||
                    [&]() {
                        for (uint64_t i = 0; i < op->call_op.num_vars; i++) {
                            if (astMayBeObservedAfterMutation(
                                    &op->call_op.variables[i], var_name)) return true;
                        }
                        return false;
                    }();
                const bool needs_shared_cell = captured ||
                    eshkol_mutation_may_be_observed_after_mutation(
                        mutated, observed_after_mutation, durable);

                Value* alloca = nullptr;
                Value* iteration_value = nullptr;
                if (needs_shared_cell) {
                    // R7RS 4.2.4: every `do` iteration binds fresh locations.
                    // Any loop variable captured by a closure or observed after
                    // mutation across an escaping continuation gets a fresh
                    // arena cell per iteration (allocated in loop_header).
                    BasicBlock& entry_bb = current_func->getEntryBlock();
                    IRBuilder<> entry_builder(&entry_bb, entry_bb.getFirstInsertionPt());
                    iteration_value = entry_builder.CreateAlloca(
                        tagged_value_type, nullptr, var_name + "_do_next");
                    alloca = iteration_value;
                } else {
                    alloca = builder->CreateAlloca(tagged_value_type, nullptr, var_name + "_do");
                }
                var_allocas.push_back(alloca);
                iteration_values.push_back(iteration_value);

                // Evaluate init expression and store
                TypedValue init_tv = codegenTypedAST(init_ast);
                if (!init_tv.llvm_value) {
                    eshkol_warn("do: failed to evaluate init expression");
                    continue;
                }
                // NORETURN SAFETY: If the init expression raised
                if (eshkol::llvm_compat::terminatorOrNull(builder->GetInsertBlock())) {
                    break;
                }
                Value* init_val = typedValueToTaggedValue(init_tv);
                builder->CreateStore(init_val, alloca);

                // Add to symbol table (a per-iteration variable is bound to its
                // cell in the loop header below).
                if (!iteration_value) symbol_table[var_name] = alloca;
            }
        }

        // NORETURN SAFETY: If an init expression raised, don't enter the loop
        if (eshkol::llvm_compat::terminatorOrNull(builder->GetInsertBlock())) {
            // Clean up unused blocks
            loop_header->eraseFromParent();
            loop_body->eraseFromParent();
            loop_step->eraseFromParent();
            loop_exit->eraseFromParent();
            return UndefValue::get(tagged_value_type);
        }

        // Analyze the expressions separately. The cons spine is syntax,
        // which the escape analysis would otherwise treat as quoted data.
        // Initializers have already run outside the iteration scope.
        std::vector<const eshkol_ast_t*> do_parts;
        do_parts.push_back(test_ast);
        for (uint64_t i = 0; i < op->call_op.num_vars; i++)
            do_parts.push_back(&op->call_op.variables[i]);
        for (size_t i = 0; i < step_exprs.size(); i++) do_parts.push_back(step_exprs[i]);
        if (results_list && results_list->type == ESHKOL_OP &&
            results_list->operation.op == ESHKOL_CALL_OP) {
            for (uint64_t i = 0; i < results_list->operation.call_op.num_vars; i++)
                do_parts.push_back(&results_list->operation.call_op.variables[i]);
        } else if (results_list) {
            do_parts.push_back(results_list);
        }
        bool do_needs_nursery = false;
        const bool do_iter_safe = !do_has_escaping_callcc &&
            doFormIterScopeSafe(do_parts, &do_needs_nursery);
        const bool do_iter_nursery = do_iter_safe && do_needs_nursery;
        const bool do_iter_arena_scope = do_iter_safe && !do_needs_nursery;
        eshkol::BindingCodegen::TailCallContext do_scope;
        if (do_iter_nursery) {
            emitIterNurseryOpen(do_scope);
        } else if (do_iter_arena_scope) {
            emitLoopScopeBegin();
        }

        // Branch to loop header
        builder->CreateBr(loop_header);

        // Loop header - test condition
        builder->SetInsertPoint(loop_header);

        // The arena-scope lowering marks the bump pointer at the top of every
        // iteration; the nursery lowering needs no per-iteration opening (its
        // region is reset on the back edge instead).
        if (do_iter_arena_scope) {
            Value* iter_arena_ptr = getArenaPtr();
            if (iter_arena_ptr) builder->CreateCall(getArenaPushScopeFunc(), {iter_arena_ptr});
        }


        // Fresh cell per iteration for every captured variable. The header
        // dominates the test, the body, the step and the exit, so all of them
        // read and write this iteration's cell.
        for (size_t i = 0; i < var_names.size() && i < iteration_values.size(); i++) {
            if (!iteration_values[i]) continue;
            Value* cell = builder->CreateCall(getArenaAllocateFunc(),
                                              {getArenaPtr(), sizeConst(16)},
                                              var_names[i] + "_do_cell");
            builder->CreateStore(
                builder->CreateLoad(tagged_value_type, iteration_values[i]), cell);
            var_allocas[i] = cell;
            symbol_table[var_names[i]] = cell;
        }

        TypedValue test_tv = codegenTypedAST(test_ast);
        if (!test_tv.llvm_value) {
            eshkol_warn("do: failed to evaluate test expression");
            return nullptr;
        }
        Value* test_val = typedValueToTaggedValue(test_tv);
        Value* is_done = isTruthy(test_val);

        builder->CreateCondBr(is_done, loop_exit, loop_body);

        // Loop body
        builder->SetInsertPoint(loop_body);

        // Execute body expressions
        const bool saved_in_do_loop_codegen = in_do_loop_codegen_;
        in_do_loop_codegen_ = true;
        for (uint64_t i = 0; i < op->call_op.num_vars; i++) {
            TypedValue body_tv = codegenTypedAST(&op->call_op.variables[i]);
            // NORETURN SAFETY: If a body expression raised, stop
            if (eshkol::llvm_compat::terminatorOrNull(builder->GetInsertBlock())) {
                break;
            }
        }
        in_do_loop_codegen_ = saved_in_do_loop_codegen;

        // NORETURN SAFETY: Only branch if block is not terminated
        if (!eshkol::llvm_compat::terminatorOrNull(builder->GetInsertBlock())) {
            builder->CreateBr(loop_step);
        }

        // Loop step - evaluate step expressions and update variables
        builder->SetInsertPoint(loop_step);

        // Evaluate all step expressions FIRST (before updating any variable)
        std::vector<Value*> new_values;
        for (size_t i = 0; i < var_names.size(); i++) {
            TypedValue step_tv = codegenTypedAST(step_exprs[i]);
            if (!step_tv.llvm_value) {
                eshkol_warn("do: failed to evaluate step expression");
                new_values.push_back(nullptr);
                continue;
            }
            // NORETURN SAFETY: If a step expression raised, stop evaluating steps
            if (eshkol::llvm_compat::terminatorOrNull(builder->GetInsertBlock())) {
                break;
            }
            Value* step_val = typedValueToTaggedValue(step_tv);
            new_values.push_back(step_val);
        }

        // ESH-0074c: INVARIANT — no loop variable may have been arena-moved while
        // the loop was being compiled.
        //
        // The arena move is the rebinding that splits the loop: it seeds the new
        // cell ONCE, in the pre-header, so a step that reads the moved cell and
        // writes the stack alloca the header test was compiled against never makes
        // the test true. The storage-class decision above is supposed to make that
        // move unnecessary by handing the capture machinery arena storage from the
        // start, so seeing one here means the capture analysis missed a form — and
        // the symptom would be an infinite loop that exhausts the arena, not a
        // wrong answer. Fail loudly at compile time instead.
        //
        // Deliberately narrow: a nested `(define (f) …)` capture legitimately
        // repoints the binding at module-level capture storage, and re-seeds it
        // from the loop's own cell on every iteration, so it does NOT split the
        // loop and is not flagged. The arena move is identified by its signature —
        // a pointer-typed CallInst that is not the cell we chose.
        for (size_t i = 0; i < var_names.size(); i++) {
            auto sym_it = symbol_table.find(var_names[i]);
            if (sym_it == symbol_table.end() || sym_it->second == var_allocas[i]) continue;
            if (isa<CallInst>(sym_it->second) && sym_it->second->getType()->isPointerTy()) {
                eshkol_error("do: loop variable '%s' was arena-moved while the loop "
                             "body was compiled; the loop test and the step update "
                             "no longer share a cell",
                             var_names[i].c_str());
                markFatalCodegenError();
            }
        }

        // NORETURN SAFETY: Only update variables and loop back if block is not terminated
        if (!eshkol::llvm_compat::terminatorOrNull(builder->GetInsertBlock())) {
            // Now update all variables simultaneously
            for (size_t i = 0; i < var_names.size(); i++) {
                if (i < new_values.size() && new_values[i]) {
                    Value* target = (i < iteration_values.size() && iteration_values[i])
                        ? iteration_values[i] : var_allocas[i];
                    builder->CreateStore(new_values[i], target);
                } else if (i < iteration_values.size() && iteration_values[i]) {
                    // No step: the next iteration's variable starts from this
                    // iteration's value, including any set! made to it.
                    builder->CreateStore(
                        builder->CreateLoad(tagged_value_type, var_allocas[i]),
                        iteration_values[i]);
                }
            }

            // Close this iteration: the loop variables' current values are the
            // only ones the next iteration may read, so they are promoted out
            // of the reclaimed storage and written back.
            if (do_iter_nursery || do_iter_arena_scope) {
                std::vector<Value*> carried;
                std::vector<Value*> cells;
                carried.reserve(var_names.size());
                for (size_t i = 0; i < var_names.size(); i++) {
                    Value* cell = (i < iteration_values.size() && iteration_values[i])
                        ? iteration_values[i] : var_allocas[i];
                    cells.push_back(cell);
                    carried.push_back(builder->CreateLoad(tagged_value_type, cell));
                }
                std::vector<Value*> promoted = do_iter_nursery
                    ? emitIterNurseryRecycle(carried, do_scope.nursery_region)
                    : emitIterScopeEnd(carried);
                for (size_t i = 0; i < cells.size() && i < promoted.size(); i++)
                    builder->CreateStore(promoted[i], cells[i]);
            }

            builder->CreateBr(loop_header);
        }

        // Loop exit - evaluate result expressions
        builder->SetInsertPoint(loop_exit);

        Value* result = packBoolToTaggedValue(ConstantInt::getFalse(*context));  // Default result

        if (results_list && results_list->type == ESHKOL_OP &&
            results_list->operation.op == ESHKOL_CALL_OP) {
            for (uint64_t i = 0; i < results_list->operation.call_op.num_vars; i++) {
                TypedValue result_tv = codegenTypedAST(&results_list->operation.call_op.variables[i]);
                if (result_tv.llvm_value) {
                    result = typedValueToTaggedValue(result_tv);
                }
            }
        }

        // The exit leaves the last iteration's storage live: reclaim it,
        // carrying the result out. The result expressions above ran inside it,
        // so this must follow them.
        if (!eshkol::llvm_compat::terminatorOrNull(builder->GetInsertBlock())) {
            if (do_iter_nursery)
                result = emitIterNurseryClose(result, do_scope.nursery_saved_arena);
            else if (do_iter_arena_scope)
                result = emitIterScopeFinish(result);
        }

        // Remove loop variables from symbol table
        for (const auto& var_name : var_names) {
            symbol_table.erase(var_name);
        }

        return result;
    }


#endif // ESHKOL_LLVM_BACKEND_ENABLED
