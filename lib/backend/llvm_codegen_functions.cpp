//
// Copyright (C) tsotchke
//
// SPDX-License-Identifier: MIT
//
// Function definitions, nested closures, set!, call-as-func, FFI pointer guards,
// and region-handle builtins for EshkolLLVMCodeGen (extracted from llvm_codegen.cpp).
//

#include "llvm_codegen_tu_prelude.h"

#ifdef ESHKOL_LLVM_BACKEND_ENABLED

static std::string source_symbol_name(const std::string& name) {
    if (!name.starts_with("__")) return name;
    const size_t separator = name.find("__", 2);
    if (separator == std::string::npos || separator + 2 >= name.size()) return name;
    return name.substr(separator + 2);
}

Value* EshkolLLVMCodeGen::codegenFunctionDefinition(const eshkol_ast_t* ast) {
        if (!ast || ast->type != ESHKOL_OP || ast->operation.op != ESHKOL_DEFINE_OP) {
            return nullptr;
        }

        const eshkol_operations_t* op = &ast->operation;
        const char* func_name = op->define_op.name;
        // The same ceiling a lambda expression gets, by the same check.
        if (!checkProcedureParameterCount(op->define_op.num_params, func_name)) {
            return nullptr;
        }
        Function* function = nullptr;
        auto declared_it = declared_functions_by_ast.find(ast);
        if (declared_it != declared_functions_by_ast.end()) {
            function = declared_it->second;
        } else {
            function = function_table[func_name];
        }

        if (!function) {
            // This is a nested function definition - generate it like a lambda with closure support
            eshkol_debug("Generating nested function %s as closure", func_name);
            return codegenNestedFunctionDefinition(op);
        }

        // Check if this is an external function (body comes from linked .o file)
        if (op->define_op.is_external) {
            eshkol_debug("External function %s - body from linked library, skipping codegen", func_name);
            // The function declaration already exists from createFunctionDeclaration
            // The actual code will be provided by the linked .o file
            return nullptr;
        }

        // Create basic block for function body
        BasicBlock* entry = BasicBlock::Create(*context, "entry", function);
        builder->SetInsertPoint(entry);

        // ESH-0101: a top-level `(define (f ...) ...)` is the ordinary shape of
        // user recursion and was the one function shape with no stack guard at
        // all. This is the entry the ESH-0101 repro recurses through.
        emitStackGuardCheck();

        // DWARF DEBUG INFO: this function is now a definition, so upgrade the
        // declaration subprogram createFunctionDeclaration attached into a real
        // definition subprogram. Must happen before any body instruction is
        // emitted, because codegenAST reads current_function->getSubprogram() to
        // build each instruction's DILocation scope, and a DILocation scope has
        // to be the definition node.
        if (emit_debug_info_ && di_builder_ && di_file_) {
            DISubprogram* existing = function->getSubprogram();
            if (!existing || !existing->isDefinition()) {
                bool is_variadic = op->define_op.is_variadic && op->define_op.rest_param;
                unsigned line_no = ast->line > 0 ? ast->line
                                                 : (existing ? existing->getLine() : 1);
                DISubprogram* def_sp = createDefineSubprogram(
                    function, func_name, line_no,
                    op->define_op.num_params, is_variadic,
                    /*is_definition=*/true);
                if (def_sp) {
                    function->setSubprogram(def_sp);
                    eshkol_debug("Upgraded %s to definition DISubprogram at line %u",
                                 func_name, line_no);
                }
            }
            // The entry scaffolding below (recursion-depth check, parameter
            // allocas, TCO setup) is emitted before the first codegenAST call,
            // so it needs a location of its own rather than whichever function
            // was emitted previously.
            anchorDebugLocationToCurrentFunction();
        }

        // Set current function
        Function* prev_function = current_function;
        bool prev_arch_hal = current_function_is_arch_hal_;
        bool prev_naked = current_function_is_naked_;
        current_function = function;
        current_function_is_arch_hal_ = (op->define_op.is_arch_hal != 0);
        current_function_is_naked_ = (op->define_op.is_naked != 0);
        
        // GLOBAL ARENA FIX: No per-function arena initialization needed
        // All functions share the global arena initialized in main
        
        // Add parameters to symbol table
        std::unordered_map<std::string, Value*> prev_symbols = symbol_table;
        auto arg_it = function->arg_begin();
        if (op->define_op.parameters) {
            for (uint64_t i = 0; i < op->define_op.num_params && arg_it != function->arg_end(); ++i, ++arg_it) {
                if (op->define_op.parameters[i].type == ESHKOL_VAR &&
                    op->define_op.parameters[i].variable.id) {
                    symbol_table[op->define_op.parameters[i].variable.id] = &(*arg_it);
                }
            }
        }

        // VARIADIC FIX: Add rest parameter to symbol table
        bool is_variadic = op->define_op.is_variadic && op->define_op.rest_param;
        if (is_variadic && arg_it != function->arg_end()) {
            symbol_table[op->define_op.rest_param] = &(*arg_it);
            eshkol_debug("Function %s uses rest parameter: %s", func_name, op->define_op.rest_param);
        }

        // FREESTANDING MACHINE SCALARS: a parameter annotated with a machine
        // integer or pointer type is read as that type inside the body, so
        // the machine-integer operators see its declared width/signedness
        // (see emitMachineIntegerOp).  Hosted code keeps gradual typing.
        std::unordered_map<std::string, eshkol::hott::TypeId> prev_symbol_hott_types =
            symbol_hott_types;
        if (freestanding_codegen_ && op->define_op.parameters && op->define_op.param_types) {
            for (uint64_t i = 0; i < op->define_op.num_params; ++i) {
                const eshkol_ast_t& param = op->define_op.parameters[i];
                if (param.type != ESHKOL_VAR || !param.variable.id ||
                    !op->define_op.param_types[i]) {
                    continue;
                }
                eshkol::hott::TypeId declared =
                    resolveDeclaredHottTypeId(op->define_op.param_types[i]);
                if (machineIntegerShape(declared) ||
                    declared == eshkol::hott::BuiltinTypes::Pointer) {
                    symbol_hott_types[param.variable.id] = declared;
                }
            }
        }

        // TCO SETUP: Check if this function is self-tail-recursive
        bool use_tco = false;
        BasicBlock* tco_loop_bb = nullptr;

        bool is_tail_rec = op->define_op.value && isSelfTailRecursive(op, func_name);
        // ESH-0214b (Bug 1): enable automatic per-iteration arena reclamation
        // for a self-tail-recursive define exactly as codegenNamedLet does for
        // named lets. Requires the branch-based TCO transform (is_tail_rec ==
        // all recursive calls in tail position) AND that the escape analysis
        // proves the body cannot leak an iteration-allocated value except
        // through the loop-carried args / return value. The define's own name
        // is the loop name, so its self-tail-calls are recognized as back
        // edges by the analysis (local_fns) and by codegenTailCallFromContext.
        bool define_iter_needs_nursery = false;  // ESH-0214e
        bool define_param_shadows_exit =
            op->define_op.is_variadic && op->define_op.rest_param &&
            std::strcmp(op->define_op.rest_param, "exit") == 0;
        bool define_param_shadows_tensor_dot =
            op->define_op.is_variadic && op->define_op.rest_param &&
            std::strcmp(op->define_op.rest_param, "tensor-dot") == 0;
        for (uint64_t i = 0; i < op->define_op.num_params && op->define_op.parameters; i++) {
            const eshkol_ast_t* param = &op->define_op.parameters[i];
            if (param->type == ESHKOL_VAR && param->variable.id &&
                std::strcmp(param->variable.id, "exit") == 0) {
                define_param_shadows_exit = true;
            }
            if (param->type == ESHKOL_VAR && param->variable.id &&
                std::strcmp(param->variable.id, "tensor-dot") == 0) {
                define_param_shadows_tensor_dot = true;
            }
        }
        bool define_iter_scope_safe = is_tail_rec &&
            loopBodyIterScopeSafe(op->define_op.value, func_name,
                                  &define_iter_needs_nursery, define_param_shadows_exit,
                                  define_param_shadows_tensor_dot);
        // ESH-0214e: mutating-but-safe define loops use the nursery-region path;
        // non-mutating ones keep the arena-scope path. Mutually exclusive.
        bool define_iter_nursery = define_iter_scope_safe && define_iter_needs_nursery;
        bool define_iter_arena_scope = define_iter_scope_safe && !define_iter_needs_nursery;
        // Held in locals (not just tco_ctx) because the base-case return paths
        // below run AFTER the "Clear TCO context" block zeroes the nursery fields.
        Value* define_nursery_region = nullptr;       // ESH-0214e
        Value* define_nursery_saved_arena = nullptr;  // ESH-0214e
        Value* define_guard_replay_mark = nullptr;    // SW-58 (same reason)
        if (is_tail_rec) {
            use_tco = true;
            eshkol_debug("TCO: Enabling tail call optimization for define %s", func_name);

            // Set up TCO context in binding module
            auto& tco_ctx = binding_->getTCOContext();
            tco_ctx.func_name = func_name;
            tco_ctx.enabled = true;
            // LE-23: a top-level/self-tail-recursive define knows its own LLVM
            // function up front, so claim ownership directly. Any nested lambda
            // created inside this body will see owner_function != itself and
            // resolve `func_name` through the normal call path instead of
            // calling itself.
            tco_ctx.owner_function = function;
            // ESH-0214b (Bug 1): per-iteration arena scoping now applies to the
            // define TCO path too, gated on the escape analysis above. When
            // unsafe this is false, so a define's back edges never inherit a
            // stale iter_scope from an enclosing context.
            tco_ctx.iter_scope = define_iter_arena_scope;
            tco_ctx.iter_nursery = define_iter_nursery;     // ESH-0214e
            tco_ctx.nursery_region = nullptr;               // ESH-0214e (set at open)
            tco_ctx.nursery_saved_arena = nullptr;          // ESH-0214e
            tco_ctx.param_allocas.clear();
            tco_ctx.param_names.clear();

            // Convert parameters to mutable cells. A cell is arena-backed when
            // an escaping continuation can re-enter this function after the
            // native frame has changed; otherwise the entry alloca is reused
            // by every TCO iteration (no per-iteration allocation).
            const bool params_need_durable_cells = astHasEscapingCallCC(op->define_op.value);
            arg_it = function->arg_begin();
            if (op->define_op.parameters) {
                for (uint64_t i = 0; i < op->define_op.num_params && arg_it != function->arg_end(); ++i, ++arg_it) {
                    if (op->define_op.parameters[i].type == ESHKOL_VAR &&
                        op->define_op.parameters[i].variable.id) {
                        std::string param_name = op->define_op.parameters[i].variable.id;

                        Value* param_alloca = nullptr;
                        if (params_need_durable_cells) {
                            param_alloca = builder->CreateCall(
                                getArenaAllocateFunc(), {getArenaPtr(), sizeConst(16)},
                                param_name + "_tco_cell");
                        } else {
                            param_alloca = builder->CreateAlloca(
                                tagged_value_type, nullptr, param_name + "_tco");
                        }

                        // Store initial argument value
                        builder->CreateStore(&(*arg_it), param_alloca);

                        tco_ctx.param_allocas.push_back(param_alloca);
                        tco_ctx.param_names.push_back(param_name);
                        symbol_table[param_name] = param_alloca;  // Override with alloca
                    }
                }
            }

            // ESH-0214e: open the loop's nursery region ONCE in the setup block
            // (before branching into the header) for a mutating-but-safe define
            // loop — same as codegenNamedLet. Records region + saved-arena into
            // tco_ctx (SSA values dominating the loop).
            if (define_iter_nursery) {
                emitIterNurseryOpen(tco_ctx);
                define_nursery_region = tco_ctx.nursery_region;
                define_nursery_saved_arena = tco_ctx.nursery_saved_arena;
            }

            // SW-58: decide the guard lowering for this loop and, when it is
            // the replay lowering, take the handler-chain mark ONCE here in the
            // setup block — before the header, so it records the depth the loop
            // started at rather than the depth some iteration reached.
            setupGuardReplayForLoop(tco_ctx, op->define_op.value, func_name);
            define_guard_replay_mark = tco_ctx.guard_replay_mark;
            // SW-164: open the LOOP scope for an arena-scope loop, in the same
            // setup block and for the same reason — once per loop activation,
            // dominating the header and every exit.
            if (define_iter_arena_scope) {
                emitLoopScopeBegin();
            }

            // Create loop header block
            tco_loop_bb = BasicBlock::Create(*context, "tco_loop", function);
            tco_ctx.loop_header = tco_loop_bb;

            // Branch to loop header
            builder->CreateBr(tco_loop_bb);
            builder->SetInsertPoint(tco_loop_bb);

            // ESH-0214b (Bug 1): open the per-iteration arena scope at the top
            // of the loop header, exactly like codegenNamedLet. Every path out
            // of the iteration -- each TCO back edge (codegenTailCallFromContext,
            // which ends the scope when tco_ctx.iter_scope is set) and the
            // define's base-case return below -- ends it with
            // eshkol_arena_iter_scope_end, so pushes and releases stay strictly
            // balanced (LIFO). (Nursery loops use the region path opened above.)
            if (define_iter_arena_scope) {
                Value* iter_arena_ptr = getArenaPtr();
                if (iter_arena_ptr) {
                    builder->CreateCall(getArenaPushScopeFunc(), {iter_arena_ptr});
                }
            }

            // ESH-0222: see TailCallContext::loop_stack_save /
            // open_guard_handlers (binding_codegen.h) for the full
            // rationale — this reclaims per-iteration dynamic stack
            // allocations (e.g. guard's jmp_buf) and resets the
            // per-iteration handler-push counter for this fresh loop.
            {
                Function* stacksave_fn = ESHKOL_GET_INTRINSIC(module.get(), Intrinsic::stacksave, {builder->getPtrTy()});
                tco_ctx.loop_stack_save = builder->CreateCall(stacksave_fn, {}, "tco_loop_sp");
            }
            tco_ctx.open_guard_handlers = 0;
        }

        // ASSIGNMENT CONVERSION (ESH-0074): box set!-mutated parameters.
        // Function parameters arrive as by-value Arguments. A parameter that is
        // set!-mutated needs a mutable cell (alloca) so that (a) set! has a
        // storage location to write to, and (b) any closures that capture it
        // share ONE cell — the existing let-bound-alloca capture machinery
        // (arena-move + multi-closure sharing) then applies automatically.
        // This generalizes PR #50 (named-let loopvar) to all captured,
        // set!-mutated bindings (make-counter, make-account sibling closures).
        // Skip when TCO already promoted parameters to *_tco allocas (the
        // self-recursive / named-let path keeps its own loopvar handling).
        if (!use_tco && op->define_op.value) {
            auto box_arg_it = function->arg_begin();
            if (op->define_op.parameters) {
                for (uint64_t i = 0; i < op->define_op.num_params && box_arg_it != function->arg_end(); ++i, ++box_arg_it) {
                    if (op->define_op.parameters[i].type == ESHKOL_VAR &&
                        op->define_op.parameters[i].variable.id) {
                        std::string pname = op->define_op.parameters[i].variable.id;
                        if (astSetsVar(op->define_op.value, pname)) {
                            // A cell that a nested closure (including one made
                            // inside a named let or a loop) captures is shared
                            // with that closure, which can outlive this frame:
                            // it lives in the arena from entry, so every later
                            // read and set! on either side uses the one cell.
                            Value* box = (astHasEscapingCallCC(op->define_op.value) ||
                                           astVarCapturedByNestedClosure(op->define_op.value, pname))
                                ? static_cast<Value*>(builder->CreateCall(getArenaAllocateFunc(),
                                    {getArenaPtr(), sizeConst(16)}, pname + "_cell"))
                                : static_cast<Value*>(builder->CreateAlloca(
                                    tagged_value_type, nullptr, pname));
                            builder->CreateStore(&(*box_arg_it), box);
                            symbol_table[pname] = box;
                            eshkol_debug("Assignment conversion: boxed set!-mutated param %s in %s",
                                         pname.c_str(), func_name);
                        }
                    }
                }
            }
            // ESH-0074b: the REST parameter is a binding exactly like a fixed one.
            // It arrives as the by-value Argument that follows the fixed params (the
            // symbol-table loop above walks the same order), so without a box a
            // nested closure capturing it copies the LIST VALUE into its environment
            // and the inner set! mutates a private copy that is discarded on return:
            //   (define (f . rest) ((lambda () (set! rest (cons 99 rest)))) (car rest))
            // answered 1 instead of 99, with exit 0 and no diagnostic. Boxing here
            // routes every later read/write through the same alloca, so the existing
            // capture machinery pointer-passes ONE cell.
            if (is_variadic && box_arg_it != function->arg_end() &&
                astSetsVar(op->define_op.value, op->define_op.rest_param)) {
                std::string pname = op->define_op.rest_param;
                Value* box = (astHasEscapingCallCC(op->define_op.value) ||
                                           astVarCapturedByNestedClosure(op->define_op.value, pname))
                    ? static_cast<Value*>(builder->CreateCall(getArenaAllocateFunc(),
                        {getArenaPtr(), sizeConst(16)}, pname + "_rest_cell"))
                    : static_cast<Value*>(builder->CreateAlloca(
                        tagged_value_type, nullptr, pname));
                builder->CreateStore(&(*box_arg_it), box);
                symbol_table[pname] = box;
                eshkol_debug("Assignment conversion: boxed set!-mutated rest param %s in %s",
                             pname.c_str(), func_name);
            }
        }

        // RECURSIVE SHADOWING FIX: Register _func key BEFORE generating body
        // This allows recursive calls to shadow builtins (e.g., user's flatten vs tensor flatten)
        // The shadowing check at line 8120-8166 looks for func_name + "_func" in symbol tables
        symbol_table[std::string(func_name) + "_func"] = function;
        global_symbol_table[std::string(func_name) + "_func"] = function;

        // Mutual TCO: collect non-self tail call sites for musttail optimization
        mutual_tail_call_sites_.clear();
        // A freestanding image has no tail-transfer driver (a hosted runtime
        // record), so mutual tail calls there are ordinary calls.
        if (op->define_op.value && !use_tco && !freestanding_codegen_) {
            // Only do mutual TCO when self-TCO is NOT active (self-TCO uses loop transformation)
            collectMutualTailCallSites(op->define_op.value, op->define_op.value, func_name);
        }

        // TAIL TRANSFER: this body is allowed to lower a mutual tail call that
        // `musttail` cannot take into a transfer (ADR-0006 §3). Saved and
        // restored because a nested define is generated inside this one.
        Function* prev_tt_home = tail_transfer_home_;
        bool prev_tt_emitted = tail_transfer_emitted_;
        tail_transfer_home_ = mutual_tail_call_sites_.empty() ? nullptr : function;
        tail_transfer_emitted_ = false;

        // Generate function body
        Value* body_result = nullptr;
        if (op->define_op.value) {
            body_result = codegenAST(op->define_op.value);
        }

        // Clear mutual TCO sites after body generation
        mutual_tail_call_sites_.clear();
        const bool tail_transfer_needs_driver = tail_transfer_emitted_;
        tail_transfer_home_ = prev_tt_home;
        tail_transfer_emitted_ = prev_tt_emitted;

        // Clear TCO context after body generation
        if (use_tco) {
            binding_->getTCOContext().enabled = false;
            binding_->getTCOContext().func_name = "";
            binding_->getTCOContext().owner_function = nullptr;  // LE-23
            binding_->getTCOContext().loop_header = nullptr;
            // ESH-0214b (Bug 1): clear iter_scope too so a later, non-tail
            // define's back edges never inherit this loop's stale flag.
            binding_->getTCOContext().iter_scope = false;
            // ESH-0214e: likewise clear the nursery flag/handles. The base-case
            // return paths below use the LOCAL define_nursery_* captured above,
            // so zeroing tco_ctx here is safe and prevents a later non-tail
            // define from inheriting a stale nursery region.
            binding_->getTCOContext().iter_nursery = false;
            binding_->getTCOContext().nursery_region = nullptr;
            binding_->getTCOContext().nursery_saved_arena = nullptr;
        }
        eshkol_debug("Function %s body_result: %p", func_name, body_result);

        // TCO FIX: Check if block is already terminated (tail call path)
        BasicBlock* current_bb = builder->GetInsertBlock();
        if (!current_bb) {
            eshkol_error("No insertion block in function %s", func_name);
            return nullptr;
        }

        // A tail call may have emitted its own terminator.  It still needs the
        // common post-body bookkeeping below: library mode registers every
        // public function for S-expression lookup, which keeps an otherwise
        // unreferenced linkonce_odr definition in the precompiled stdlib.
        if (eshkol::llvm_compat::terminatorOrNull(current_bb)) {
            eshkol_debug("Function %s: block already terminated by tail call", func_name);
        } else if (body_result) {
            // Return the result - pack to tagged_value since functions now return tagged_value
            // If body_result is already a tagged_value, return it directly
            if (body_result->getType() == tagged_value_type) {
                // CLOSURE FIX: Check if this is a closure/lambda and register it
                // The most recently created lambda is the one being returned
                if (!eshkol::llvm_codegen_detail::lastGeneratedLambdaName().empty()) {
                    functions_returning_lambda[func_name] = eshkol::llvm_codegen_detail::lastGeneratedLambdaName();
                    eshkol_debug("Function %s returns closure/lambda %s (tagged value)",
                                func_name, eshkol::llvm_codegen_detail::lastGeneratedLambdaName().c_str());
                }
                // ESH-0214b (Bug 1): the self-tail define loop exits here on
                // its base case -- release the final iteration's arena scope.
                // The result is the only datum flowing out; the runtime helper
                // pops (reclaims) unless it points into the iteration span, in
                // which case it commits (keeps the memory, balanced stack).
                if (use_tco && define_iter_arena_scope) {
                    body_result = emitIterScopeFinish(body_result);
                } else if (use_tco && define_iter_nursery && define_nursery_region) {
                    body_result = emitIterNurseryClose(body_result, define_nursery_saved_arena);
                }
                // SW-58: retire any guard frames this loop's back edges left
                // standing. Reached on every exit, including the common one
                // that leaves the loop WITHOUT re-entering the guard.
                emitGuardReplayUnwindAt(define_guard_replay_mark);
                builder->CreateRet(body_result);
            }
            // If body_result is a function (lambda), pack as function pointer
            // CRITICAL FIX: Check for null before isa<Function>
            else if (body_result && isa<Function>(body_result)) {
                Function* lambda_func = dyn_cast<Function>(body_result);
                eshkol_debug("Function %s returns lambda %s", func_name, lambda_func->getName().str().c_str());

                // CLOSURE FIX: Register that this function returns a lambda
                functions_returning_lambda[func_name] = lambda_func->getName().str();
                eshkol_debug("Registered %s as returning lambda %s", func_name, lambda_func->getName().str().c_str());

                // Pack function pointer to tagged_value
                Value* func_addr = builder->CreatePtrToInt(lambda_func, int64_type);
                Value* func_tagged = packPtrToTaggedValue(
                    builder->CreateIntToPtr(func_addr, builder->getPtrTy()),
                    ESHKOL_VALUE_CALLABLE);  // CRITICAL: Mark as LAMBDA_SEXPR, not CONS_PTR
                // ESH-0214b (Bug 1): balance the per-iteration scope on this
                // exit path too (see the tagged-value case above).
                if (use_tco && define_iter_arena_scope) {
                    func_tagged = emitIterScopeFinish(func_tagged);
                } else if (use_tco && define_iter_nursery && define_nursery_region) {
                    func_tagged = emitIterNurseryClose(func_tagged, define_nursery_saved_arena);
                }
                emitGuardReplayUnwindAt(define_guard_replay_mark);  // SW-58
                builder->CreateRet(func_tagged);
            }
            // Otherwise, detect type and pack to tagged_value
            else {
                TypedValue typed = detectValueType(body_result);
                Value* tagged = typedValueToTaggedValue(typed);
                // ESH-0214b (Bug 1): balance the per-iteration scope on this
                // exit path too (see the tagged-value case above).
                if (use_tco && define_iter_arena_scope) {
                    tagged = emitIterScopeFinish(tagged);
                } else if (use_tco && define_iter_nursery && define_nursery_region) {
                    tagged = emitIterNurseryClose(tagged, define_nursery_saved_arena);
                }
                emitGuardReplayUnwindAt(define_guard_replay_mark);  // SW-58
                builder->CreateRet(tagged);
            }
        } else {
            // Return null tagged value as default
            eshkol_debug("Function %s has no body result, returning null tagged value", func_name);
            Value* null_tagged = packInt64ToTaggedValue(
                ConstantInt::get(int64_type, 0), true);
            // ESH-0214b (Bug 1): balance the per-iteration scope on this exit
            // path too (see the tagged-value case above).
            if (use_tco && define_iter_arena_scope) {
                null_tagged = emitIterScopeFinish(null_tagged);
            } else if (use_tco && define_iter_nursery && define_nursery_region) {
                null_tagged = emitIterNurseryClose(null_tagged, define_nursery_saved_arena);
            }
            emitGuardReplayUnwindAt(define_guard_replay_mark);  // SW-58
            builder->CreateRet(null_tagged);
        }

        // TAIL TRANSFER: the body just emitted queues at least one transfer, so
        // it needs a driver above it. Move the body into <name>__eshkol_tail_body
        // and rebuild `function` -- same symbol, same type, same Function* -- as
        // the loop that runs the queued transfers. Ordinary callers are
        // unaffected; only the shape of what they call changes.
        if (tail_transfer_needs_driver) {
            splitFunctionForTailDriver(function);
        }

        // CRITICAL FIX (Bug #2): Register function reference for autodiff resolution FIRST
        // Must happen BEFORE symbol_table restoration to ensure it persists
        global_symbol_table[std::string(func_name) + "_func"] = function;
        eshkol_debug("Registered function reference for autodiff in global_symbol_table: %s_func", func_name);

        // Restore previous state - but preserve TOP-LEVEL _func entries added during body execution
        // NESTED FUNCTION SCOPING FIX: Do NOT preserve nested function references (like "helper_func")
        // because they should be local to the outer function. Only preserve:
        // 1. Scoped keys (containing "." like "foo.helper_func") - these are properly scoped
        // 2. Top-level function keys (whose base name is in function_table)
        std::unordered_map<std::string, Value*> func_refs_to_preserve;
        for (auto& entry : symbol_table) {
            // Check if this is a _func entry
            if (entry.first.length() > 5 &&
                entry.first.substr(entry.first.length() - 5) == "_func") {

                // Check if this is a scoped key (contains ".")
                bool is_scoped = entry.first.find('.') != std::string::npos;

                // Check if this is a top-level function (base name in function_table)
                std::string base_name = entry.first.substr(0, entry.first.length() - 5);
                bool is_top_level = function_table.find(base_name) != function_table.end();

                // Only preserve scoped keys or top-level function keys
                if (is_scoped || is_top_level) {
                    func_refs_to_preserve[entry.first] = entry.second;
                    eshkol_debug("Preserving function reference across scope restore: %s (scoped=%d, top_level=%d)",
                                entry.first.c_str(), is_scoped, is_top_level);
                } else {
                    eshkol_debug("NOT preserving nested function reference: %s (would break scoping)",
                                entry.first.c_str());
                }
            }
        }

        symbol_table = prev_symbols;
        symbol_hott_types = prev_symbol_hott_types;

        // Re-add preserved function references
        for (auto& entry : func_refs_to_preserve) {
            symbol_table[entry.first] = entry.second;
            global_symbol_table[entry.first] = entry.second;  // Also ensure in global
        }
        
        // Add this function's reference as well
        symbol_table[std::string(func_name) + "_func"] = function;
        
        current_function = prev_function;
        current_function_is_arch_hal_ = prev_arch_hal;
        current_function_is_naked_ = prev_naked;

        // Record the AST->name memoization unconditionally: it pins nothing
        // (a plain std::map used for AD/gradient name resolution) and must be
        // available even for targets that skip the homoiconic display registry.
        eshkol::llvm_codegen_detail::lambdaAstToName()[op] = std::string(func_name);  // MEMOIZATION FIX

        // Add named function to eshkol::llvm_codegen_detail::pendingLambdaSExprs() for S-expression generation and registry.
        // Freestanding and standalone-wasm objects do not include the hosted
        // homoiconic display registry: eagerly registering every function here
        // would ptrtoint each one from main(), pinning the whole stdlib against
        // the wasm dead-strip (internalize + globalDCE).
        if (homoiconicRegistryEnabled()) {
            eshkol::llvm_codegen_detail::pendingLambdaSExprs().push_back({op, std::string(func_name)});
            eshkol_debug("Added named function %s to eshkol::llvm_codegen_detail::pendingLambdaSExprs() for homoiconic display", func_name);
        }

        eshkol_debug("Generated function: %s", func_name);

        return function;
    }

bool EshkolLLVMCodeGen::isLocalCaptureStorage(Value* value) const {
        if (!value) return false;

        if (isa<Argument>(value) || isa<AllocaInst>(value) ||
            isa<IntToPtrInst>(value) || isa<CallInst>(value)) {
            return true;
        }

        return value->getType()->isPointerTy() && !isa<GlobalVariable>(value);
    }

bool EshkolLLVMCodeGen::shouldDropReplTopLevelCapture(const std::string& name) const {
        auto local_it = symbol_table.find(name);
        if (local_it != symbol_table.end() &&
            isLocalCaptureStorage(local_it->second)) {
            // Keep captures that have already been lowered to local storage in
            // an enclosing generated function. Named-let capture forwarding
            // uses pointer Arguments named like `x_cap`; dropping those just
            // because `x` is also a REPL top-level variable leaves nested
            // lambdas referring to an outer function's argument directly.
            return false;
        }

        return eshkol::llvm_codegen_detail::replUserFunctionNames().count(name) > 0 ||
               eshkol::llvm_codegen_detail::replUserVariableNames().count(name) > 0;
    }

void EshkolLLVMCodeGen::filterReplTopLevelCaptures(std::vector<std::string>& free_vars) {
        if (!eshkol::llvm_codegen_detail::replModeEnabled() || free_vars.empty()) {
            return;
        }

        std::lock_guard<std::mutex> lock(eshkol::llvm_codegen_detail::replMutex());
        free_vars.erase(
            std::remove_if(free_vars.begin(), free_vars.end(),
                [&](const std::string& v) {
                    return shouldDropReplTopLevelCapture(v);
                }),
            free_vars.end());
    }

Value* EshkolLLVMCodeGen::codegenNestedFunctionDefinition(const eshkol_operations_t* op) {
        // Generate unique name for this instance of the nested function
        static int nested_counter = 0;
        std::string orig_name = op->define_op.name;
        std::string func_name = orig_name + "_nested_" + std::to_string(nested_counter++);

        // Find free variables in the function body
        std::vector<std::string> free_vars;

        // NESTED CLOSURE FIX: Temporarily clear letrec exclusion set
        // The exclusion set prevents direct letrec-bound variable captures (they use GlobalVariables),
        // but nested functions INSIDE lambda bodies should still capture those variables.
        // Save and clear the set, then restore after finding free variables.
        std::set<std::string> saved_exclusions = letrec_excluded_capture_names;
        letrec_excluded_capture_names.clear();

        findFreeVariables(op->define_op.value, symbol_table,
                          op->define_op.parameters, op->define_op.num_params, free_vars);

        // Restore exclusion set
        letrec_excluded_capture_names = saved_exclusions;

        // RECURSIVE FUNCTION FIX: Remove the function's own name from free_vars
        // Recursive calls to the function should not be captured as free variables -
        // the function will be directly called, not passed as a closure capture.
        auto self_it = std::find(free_vars.begin(), free_vars.end(), orig_name);
        if (self_it != free_vars.end()) {
            free_vars.erase(self_it);
        }

        // REPL HOT RELOAD: top-level user bindings are looked up dynamically
        // through the host-owned slots, never captured. See codegenLambda for
        // the full rationale (R7RS section 4.1.4).
        filterReplTopLevelCaptures(free_vars);

        eshkol_debug("Nested function %s found %zu free variables", func_name.c_str(), free_vars.size());
        for (const std::string& var : free_vars) {
            eshkol_debug("  Free variable: %s", var.c_str());
        }

        // Store captured values in global variables (same as lambdas)
        for (const std::string& var_name : free_vars) {
            Value* var_value = nullptr;
            Value* captured_val = nullptr;

            // Try local symbol table first
            auto var_it = symbol_table.find(var_name);
            if (var_it != symbol_table.end() && var_it->second) {
                var_value = var_it->second;

                // Load actual value from storage location
                captured_val = var_value;
                if (isa<AllocaInst>(var_value)) {
                    captured_val = builder->CreateLoad(
                        dyn_cast<AllocaInst>(var_value)->getAllocatedType(), var_value);
                } else if (isa<GlobalVariable>(var_value)) {
                    captured_val = builder->CreateLoad(
                        dyn_cast<GlobalVariable>(var_value)->getValueType(), var_value);
                } else if (isa<Argument>(var_value)) {
                    // NESTED FUNCTION FIX: Check if the Argument belongs to the current function
                    Argument* arg = cast<Argument>(var_value);
                    Function* arg_parent = arg->getParent();
                    Function* current_func = builder->GetInsertBlock()->getParent();

                    if (arg_parent != current_func) {
                        // The Argument is from a different function (e.g., grandparent function)
                        // We need to find it in our function's capture parameters
                        bool found_in_captures = false;
                        for (auto& curr_arg : current_func->args()) {
                            std::string arg_name = curr_arg.getName().str();
                            if (arg_name == "captured_" + var_name) {
                                // Found the capture parameter in current function
                                if (curr_arg.getType()->isPointerTy()) {
                                    captured_val = builder->CreateLoad(tagged_value_type, &curr_arg);
                                } else {
                                    captured_val = &curr_arg;
                                }
                                found_in_captures = true;
                                eshkol_debug("Using current function's capture for %s (instead of outer arg)", var_name.c_str());
                                break;
                            }
                        }
                        if (!found_in_captures) {
                            // Check GlobalVariable captures
                            std::string capture_key = current_func->getName().str() + "_capture_" + var_name;
                            auto cap_it = global_symbol_table.find(capture_key);
                            if (cap_it != global_symbol_table.end() && isa<GlobalVariable>(cap_it->second)) {
                                captured_val = builder->CreateLoad(tagged_value_type, cap_it->second);
                                eshkol_debug("Using GlobalVariable capture for %s", var_name.c_str());
                            } else {
                                eshkol_warn("Cannot capture %s from outer function - not found in current function", var_name.c_str());
                                captured_val = nullptr;
                            }
                        }
                    } else if (var_value->getType()->isPointerTy()) {
                        // This is a pointer to a captured variable
                        captured_val = builder->CreateLoad(tagged_value_type, var_value);
                    } else {
                        // Function parameters are already loaded
                        captured_val = var_value;
                        eshkol_debug("Capturing function parameter: %s", var_name.c_str());
                    }
                }
            }

            if (!captured_val) {
                eshkol_warn("Could not capture variable %s for nested function %s", var_name.c_str(), func_name.c_str());
                continue;
            }

            // NESTED CAPTURE FIX: If the captured variable is already stored in a GlobalVariable
            // (from an outer function's capture), reuse that GlobalVariable instead of creating a new one.
            // This ensures that set! on the inner function modifies the same storage as the outer function.
            GlobalVariable* storage = nullptr;
            if (var_value && isa<GlobalVariable>(var_value)) {
                // The variable is already a GlobalVariable - reuse it directly
                storage = dyn_cast<GlobalVariable>(var_value);
                eshkol_debug("Reusing existing GlobalVariable for capture: %s -> %s",
                            var_name.c_str(), storage->getName().str().c_str());
                // Register in symbol tables under the capture key for lookup
                std::string capture_key = std::string(func_name) + "_capture_" + var_name;
                symbol_table[capture_key] = storage;
                global_symbol_table[capture_key] = storage;
            } else {
                // Ensure value is tagged_value
                if (captured_val->getType() != tagged_value_type) {
                    if (captured_val->getType()->isIntegerTy(64)) {
                        captured_val = packInt64ToTaggedValue(captured_val, true);
                    } else if (captured_val->getType()->isDoubleTy()) {
                        captured_val = packDoubleToTaggedValue(captured_val);
                    } else if (isa<Function>(captured_val)) {
                        Value* func_addr = builder->CreatePtrToInt(captured_val, int64_type);
                        captured_val = packInt64ToTaggedValue(func_addr, true);
                    } else {
                        TypedValue tv = detectValueType(captured_val);
                        captured_val = typedValueToTaggedValue(tv);
                    }
                }

                // Create GlobalVariable for persistent storage
                std::string capture_key = std::string(func_name) + "_capture_" + var_name;
                GlobalValue::LinkageTypes linkage = eshkol::llvm_codegen_detail::replModeEnabled() ?
                    GlobalValue::LinkOnceODRLinkage : GlobalValue::InternalLinkage;
                storage = new GlobalVariable(
                    *module,
                    tagged_value_type,
                    false, // not constant
                    linkage,
                    UndefValue::get(tagged_value_type),
                    capture_key
                );

                // Store captured value in global variable
                builder->CreateStore(captured_val, storage);

                // Register in symbol tables
                symbol_table[capture_key] = storage;
                global_symbol_table[capture_key] = storage;

                // SIBLING CAPTURE FIX: Also update the original variable name to point to this GlobalVariable
                // This ensures that sibling nested functions (defined later) will see and share
                // the same capture storage, rather than creating their own separate storage.
                symbol_table[var_name] = storage;
                eshkol_debug("Stored capture: %s -> %s", var_name.c_str(), capture_key.c_str());
            }
        }

        // Store capture names for later use
        nested_function_captures[func_name] = free_vars;

        // Create polymorphic function type with extra params for captures
        // MUTABLE CAPTURE FIX: Use pointer type for captures (same as codegenLambda)
        std::vector<Type*> param_types;
        for (uint64_t i = 0; i < op->define_op.num_params; i++) {
            param_types.push_back(tagged_value_type);
        }
        for (size_t i = 0; i < free_vars.size(); i++) {
            param_types.push_back(PointerType::getUnqual(*context));  // Pointer to tagged_value
        }

        FunctionType* func_type = FunctionType::get(
            tagged_value_type,
            param_types,
            false
        );

        Function* nested_func = Function::Create(
            func_type,
            Function::ExternalLinkage,
            func_name,
            module.get()
        );
        applyDefineFunctionAttributes(op->define_op, nested_func);

        // CRITICAL: Register the function BEFORE compiling body to support recursion
        function_table[func_name] = nested_func;
        nested_function_captures[func_name] = free_vars;

        // NESTED FUNCTION SCOPING FIX: Register under original name with proper scoping
        // to prevent name collisions between nested functions with the same name in
        // different outer functions (e.g., multiple functions with (define (helper ...)))
        std::string orig_func_key = std::string(orig_name) + "_func";

        // Add to local symbol_table for direct calls within this function
        symbol_table[orig_name] = nested_func;
        symbol_table[orig_func_key] = nested_func;

        // Add scoped version to allow lookup from nested lambda bodies
        if (current_function) {
            std::string scoped_key = current_function->getName().str() + "." + orig_func_key;
            symbol_table[scoped_key] = nested_func;
            // Only add scoped key to global, not unscoped (prevents collision)
            global_symbol_table[scoped_key] = nested_func;
            eshkol_debug("Pre-registered nested function %s (scoped: %s) for recursion support",
                        func_name.c_str(), scoped_key.c_str());
        } else {
            // Top-level nested function (shouldn't happen normally, but handle it)
            global_symbol_table[orig_func_key] = nested_func;
            eshkol_debug("Pre-registered top-level nested function %s (original: %s) for recursion support",
                        func_name.c_str(), orig_name.c_str());
        }

        // Set parameter names
        auto arg_it = nested_func->arg_begin();

        // Set names for original parameters
        if (op->define_op.parameters) {
            for (uint64_t i = 0; i < op->define_op.num_params && arg_it != nested_func->arg_end(); ++i, ++arg_it) {
                if (op->define_op.parameters[i].type == ESHKOL_VAR &&
                    op->define_op.parameters[i].variable.id) {
                    arg_it->setName(op->define_op.parameters[i].variable.id);
                }
            }
        }

        // Set names for captured parameters
        for (size_t i = 0; i < free_vars.size() && arg_it != nested_func->arg_end(); ++i, ++arg_it) {
            arg_it->setName("captured_" + free_vars[i]);
        }

        // Create basic block for function body
        BasicBlock* entry = BasicBlock::Create(*context, "entry", nested_func);
        IRBuilderBase::InsertPoint old_point = builder->saveIP();
        DebugLoc old_debug_loc = builder->getCurrentDebugLocation();

        builder->SetInsertPoint(entry);
        // nested_func carries no DISubprogram of its own, so the enclosing
        // function's location must not follow us in here.
        anchorDebugLocationToCurrentFunction();

        // ESH-0101: internal defines recurse exactly as top-level ones do.
        emitStackGuardCheck();

        // Save and set current function
        Function* prev_function = current_function;
        current_function = nested_func;
        std::unordered_map<std::string, Value*> prev_symbols = symbol_table;

        // CRITICAL: Clear symbol table to prevent referencing outer function's arguments
        // We only want the nested function's parameters and captures in scope
        symbol_table.clear();

        // Add global functions back (they should be accessible)
        for (auto& entry : function_table) {
            symbol_table[entry.first] = entry.second;
        }
        // Add global variables back
        for (auto& entry : global_symbol_table) {
            if (isa<GlobalVariable>(entry.second)) {
                symbol_table[entry.first] = entry.second;
            }
        }

        // RECURSIVE NESTED FIX: Re-register the nested function under its original name
        // This was cleared above but is needed for recursive calls to find the function
        symbol_table[orig_name] = nested_func;
        symbol_table[orig_name + "_func"] = nested_func;
        eshkol_debug("RECURSIVE FIX: Re-registered %s and %s_func in symbol_table",
                    orig_name.c_str(), orig_name.c_str());

        // Add parameters to symbol table
        arg_it = nested_func->arg_begin();
        if (op->define_op.parameters) {
            for (uint64_t i = 0; i < op->define_op.num_params && arg_it != nested_func->arg_end(); ++i, ++arg_it) {
                if (op->define_op.parameters[i].type == ESHKOL_VAR &&
                    op->define_op.parameters[i].variable.id) {
                    symbol_table[op->define_op.parameters[i].variable.id] = &(*arg_it);
                }
            }
        }

        // Add captured variables to symbol table
        // CLOSURE MUTATION FIX: Use the GlobalVariable storage directly so set! changes persist
        for (size_t i = 0; i < free_vars.size() && arg_it != nested_func->arg_end(); ++i, ++arg_it) {
            arg_it->setName("captured_" + free_vars[i]);

            // Look up the GlobalVariable storage that was created earlier
            std::string capture_key = std::string(func_name) + "_capture_" + free_vars[i];
            eshkol_debug("Looking for GlobalVariable: %s", capture_key.c_str());

            // Try direct lookup first
            GlobalVariable* capture_storage = module->getGlobalVariable(capture_key);

            // If not found, search by iterating (handles name mangling edge cases)
            if (!capture_storage) {
                for (GlobalVariable& gv : module->globals()) {
                    if (gv.getName().str() == capture_key) {
                        capture_storage = &gv;
                        eshkol_debug("Found global via iteration: %s", capture_key.c_str());
                        break;
                    }
                }
            }

            if (capture_storage) {
                // Use the GlobalVariable directly - this allows set! to modify the shared storage
                symbol_table[free_vars[i]] = capture_storage;
                eshkol_debug("Using global capture storage for %s: %s", free_vars[i].c_str(), capture_key.c_str());
            } else {
                // MUTABLE CAPTURE FIX: Use the passed pointer directly (same as codegenLambda)
                // The argument is a pointer to the capture storage, use it directly
                symbol_table[free_vars[i]] = &(*arg_it);
                eshkol_debug("Using passed pointer for capture %s (global not found)", free_vars[i].c_str());
            }
        }

        // CRITICAL: Add self-reference for recursive calls using original name
        symbol_table[orig_name] = nested_func;
        symbol_table[orig_name + "_func"] = nested_func;

        // Generate function body
        Value* body_result = nullptr;
        if (op->define_op.value) {
            body_result = codegenAST(op->define_op.value);
        }

        // Handle return
        if (body_result) {
            if (body_result->getType() == tagged_value_type) {
                builder->CreateRet(body_result);
            } else if (body_result->getType()->isIntegerTy(64)) {
                builder->CreateRet(packInt64ToTaggedValue(body_result, true));
            } else if (body_result->getType()->isDoubleTy()) {
                builder->CreateRet(packDoubleToTaggedValue(body_result));
            } else if (isa<Function>(body_result)) {
                Value* func_ptr = builder->CreatePtrToInt(body_result, int64_type);
                builder->CreateRet(packInt64ToTaggedValue(func_ptr, true));
            } else {
                TypedValue tv = detectValueType(body_result);
                builder->CreateRet(typedValueToTaggedValue(tv));
            }
        } else {
            builder->CreateRet(packNullToTaggedValue());
        }

        // Restore state
        symbol_table = prev_symbols;
        current_function = prev_function;
        builder->restoreIP(old_point);
        builder->SetCurrentDebugLocation(old_debug_loc);
        anchorDebugLocationToCurrentFunction();

        // CLOSURE MUTATION FIX: Update outer scope to use GlobalVariables for captured variables
        // This ensures that both the nested function and outer scope share the same storage
        for (const std::string& var_name : free_vars) {
            std::string capture_key = std::string(func_name) + "_capture_" + var_name;

            // Try direct lookup first
            GlobalVariable* capture_storage = module->getGlobalVariable(capture_key);

            // If not found, search by iterating (handles name mangling edge cases)
            if (!capture_storage) {
                for (GlobalVariable& gv : module->globals()) {
                    if (gv.getName().str() == capture_key) {
                        capture_storage = &gv;
                        break;
                    }
                }
            }

            if (capture_storage) {
                // Update outer scope to use the shared GlobalVariable
                symbol_table[var_name] = capture_storage;
                eshkol_debug("Updated outer scope %s to use global storage %s", var_name.c_str(), capture_key.c_str());
            }
        }

        // Register the function in function_table under the unique name (for closure handling)
        function_table[func_name] = nested_func;
        nested_function_captures[func_name] = free_vars;

        // Also register under original name so it can be referenced in code
        // Note: We register the Function* in symbol_table, not function_table
        // This way each call to the outer function creates a new instance
        symbol_table[orig_name] = nested_func;
        symbol_table[orig_name + "_func"] = nested_func;

        eshkol_debug("Generated nested function: %s (original: %s) with %zu captures",
                    func_name.c_str(), orig_name.c_str(), free_vars.size());

        return nested_func;
    }

Value* EshkolLLVMCodeGen::codegenSet(const eshkol_operations_t* op) {
        const char* var_name = op->set_op.name;
        if (!var_name) {
            eshkol_error("set! requires a variable name");
            return packNullToTaggedValue();
        }

        // Generate code for the new value
        if (!op->set_op.value) {
            eshkol_error("set! requires a value");
            return packNullToTaggedValue();
        }

        TypedValue typed = codegenTypedAST(op->set_op.value);
        Value* new_value = typed.llvm_value;
        if (!new_value) {
            eshkol_error("set!: failed to evaluate value");
            return packNullToTaggedValue();
        }

        // Look up the variable in symbol tables
        Value* var_ptr = nullptr;

        // LIBRARY MODE FIX: In library init, prefer global variables over local allocas
        // This fixes the forward declaration pattern where set! should store to the global,
        // not a local alloca created during the define processing
        if (library_mode) {
            // Check global symbol table first in library mode
            auto git = global_symbol_table.find(var_name);
            if (git != global_symbol_table.end()) {
                if (isa<GlobalVariable>(git->second)) {
                    var_ptr = git->second;
                }
            }
        }

        // Check local symbol table
        if (!var_ptr) {
            auto it = symbol_table.find(var_name);
            if (it != symbol_table.end()) {
                var_ptr = it->second;
            }
        }

        // Check global symbol table (fallback for non-library mode or if not found locally)
        if (!var_ptr) {
            auto git = global_symbol_table.find(var_name);
            if (git != global_symbol_table.end()) {
                var_ptr = git->second;
            }
        }

        // REPL MODE: Check if variable exists in REPL registries
        if (!var_ptr && eshkol::llvm_codegen_detail::replModeEnabled()) {
            std::lock_guard<std::mutex> lock(eshkol::llvm_codegen_detail::replMutex());
            auto repl_it = eshkol::llvm_codegen_detail::replSymbolAddresses().find(var_name);
            if (repl_it != eshkol::llvm_codegen_detail::replSymbolAddresses().end()) {
                // Variable exists in REPL context - create external global declaration
                std::string storage_name = eshkol::llvm_codegen_detail::replGlobalStorageSymbolNameLocked(var_name);
                GlobalVariable* global_var = module->getGlobalVariable(storage_name);
                if (!global_var) {
                    // Create external declaration for this global variable
                    global_var = new GlobalVariable(
                        *module,
                        tagged_value_type,
                        false,  // not constant
                        GlobalValue::ExternalLinkage,
                        nullptr,  // no initializer for external declaration
                        storage_name
                    );
                }
                var_ptr = global_var;
            }
        }

        if (!var_ptr) {
            eshkol_error("set!: undefined variable '%s'", var_name);
            return packNullToTaggedValue();
        }

        // OWNERSHIP ENFORCEMENT: Check if value is borrowed (immutable during borrow scope)
        if (isa<AllocaInst>(var_ptr) || isa<GlobalVariable>(var_ptr) || var_ptr->getType()->isPointerTy()) {
            Value* current_val = builder->CreateLoad(tagged_value_type, var_ptr, std::string(var_name) + ".borrow_check");
            emitBorrowMutationCheck(current_val, var_name);
        }

        // Determine if var_ptr is a pointer we can store to
        // MUTABLE CAPTURE FIX: Also accept any pointer type (for closure capture storage)
        // Valid storage types: GlobalVariable, AllocaInst, Argument pointer, or any pointer value
        // (e.g., IntToPtr result from unpacking an alloca pointer stored in closure env)
        bool is_valid_storage = isa<GlobalVariable>(var_ptr) || isa<AllocaInst>(var_ptr) ||
                                var_ptr->getType()->isPointerTy();

        if (is_valid_storage) {
            // Get the storage type
            Type* store_type = tagged_value_type;  // Default for Argument pointers
            if (GlobalVariable* gv = dyn_cast<GlobalVariable>(var_ptr)) {
                store_type = gv->getValueType();
            } else if (AllocaInst* ai = dyn_cast<AllocaInst>(var_ptr)) {
                store_type = ai->getAllocatedType();
            }
            // For Argument pointers (closure captures), assume tagged_value_type

            // Pack value to tagged_value if storage is tagged_value type
            Value* store_value = new_value;
            if (store_type == tagged_value_type && new_value->getType() != tagged_value_type) {
                // Use the TypedValue we already computed — it carries the correct
                // semantic type (BOOL, INT64, etc.) even for LLVM types like i1
                // that detectValueType would otherwise reduce to NULL.
                store_value = typedValueToTaggedValue(typed);
            } else if (store_type == int64_type && new_value->getType() != int64_type) {
                // Handle i64 storage (for function pointers, etc.)
                if (new_value->getType() == tagged_value_type) {
                    store_value = unpackInt64FromTaggedValue(new_value);
                } else if (new_value->getType()->isDoubleTy()) {
                    store_value = builder->CreateBitCast(new_value, int64_type);
                } else {
                    store_value = builder->CreateBitCast(new_value, int64_type);
                }
            }

            // ESH-0214c region write barrier: a set! that stores a region-
            // allocated value into a GLOBAL variable (which outlives every
            // region) would leave the global holding a dangling pointer after
            // region_pop. Deep-promote such a value into the global arena.
            // Restricted to GlobalVariable destinations: plain local allocas and
            // closure-capture pointers are conservatively NOT barriered here to
            // avoid over-promoting values that never actually cross a region
            // boundary (see runtime_regions.cpp / PR notes). Fast path (no active
            // region) is a single load+branch in the runtime helper.
            // A pointer-backed binding that is neither a global nor a stack
            // slot is an assignment cell: an arena cell allocated in the arena
            // current when the binding was made, shared with every closure
            // that captures it. Its address names its owning region exactly,
            // so the same barrier promotes a region value stored into a cell
            // that outlives the region (a captured variable, or a local
            // assigned from inside a with-region body; see astScanVar) and
            // leaves a store into a cell of the same region alone.
            if (ctx_ && store_type == tagged_value_type &&
                !isa<AllocaInst>(var_ptr) &&
                store_value->getType() == tagged_value_type) {
                store_value = ctx_->emitRegionWriteBarrier(
                    var_ptr, store_value,
                    isa<GlobalVariable>(var_ptr) ? "eshkol_region_write_barrier_into"
                                                 : "eshkol_region_cell_write_barrier_into");
            }

            builder->CreateStore(store_value, var_ptr);
            eshkol_debug("set! updated variable: %s", var_name);

            // ADR-0024: set! evaluates to the unspecified value.
            return tagged_->packUnspecified();
        } else {
            // Variable is not mutable (might be a function argument passed by value)
            eshkol_error("set!: variable '%s' is not mutable (not an alloca, global, or capture pointer)", var_name);
            return packNullToTaggedValue();
        }
    }

Value* EshkolLLVMCodeGen::codegenCallInlineLambda(const eshkol_operations_t* op) {
        // Generate the inline lambda
        Value* lambda = codegenLambda(&op->call_op.func->operation);
        if (!lambda) {
            eshkol_error("Failed to generate inline lambda in call expression");
            return nullptr;
        }

        // Generate arguments
        std::vector<Value*> call_args;
        for (uint64_t i = 0; i < op->call_op.num_vars; i++) {
            Value* arg = codegenAST(&op->call_op.variables[i]);
            if (!arg) {
                // If block is terminated (tail call/branch), call is unreachable
                if (eshkol::llvm_compat::terminatorOrNull(builder->GetInsertBlock())) return nullptr;
                // Otherwise use null tagged value to maintain correct arity
                arg = packNullToTaggedValue();
            }

            // Pack to tagged_value if needed (lambdas expect tagged_value)
            if (arg->getType() != tagged_value_type) {
                if (arg->getType()->isIntegerTy(64)) {
                    arg = packInt64ToTaggedValue(arg, true);
                } else if (arg->getType()->isDoubleTy()) {
                    arg = packDoubleToTaggedValue(arg);
                } else {
                    TypedValue tv = detectValueType(arg);
                    arg = typedValueToTaggedValue(tv);
                }
            }
            call_args.push_back(arg);
        }

        // CAPTURE FIX: Use codegenClosureCall to properly handle lambdas with captures.
        // codegenLambda returns a closure (tagged_value) that contains both the function
        // pointer and captured values. codegenClosureCall extracts these and builds
        // the correct argument list including captures.
        return codegenClosureCall(lambda, call_args, "inline-lambda", true, nullptr, nullptr,
                                  !op->call_op.func->operation.lambda_op.is_variadic);
    }

Value* EshkolLLVMCodeGen::codegenCallResultAsFunc(const eshkol_operations_t* op) {
        // Evaluate the inner call to get the function value
        Value* func_result = codegenAST(op->call_op.func);
        if (!func_result) {
            if (!codegen_depth_exceeded_) {
                eshkol_error("Failed to evaluate function expression");
            }
            return nullptr;
        }

        // Generate all normal arguments first
        std::vector<Value*> call_args;
        for (uint64_t i = 0; i < op->call_op.num_vars; i++) {
            Value* arg = codegenAST(&op->call_op.variables[i]);
            if (!arg) {
                if (eshkol::llvm_compat::terminatorOrNull(builder->GetInsertBlock())) return nullptr;
                arg = packNullToTaggedValue();
            }

            // Pack to tagged_value if needed
            if (arg->getType() != tagged_value_type) {
                if (arg->getType()->isIntegerTy(64)) {
                    arg = packInt64ToTaggedValue(arg, true);
                } else if (arg->getType()->isDoubleTy()) {
                    arg = packDoubleToTaggedValue(arg);
                } else {
                    TypedValue tv = detectValueType(arg);
                    arg = typedValueToTaggedValue(tv);
                }
            }
            call_args.push_back(arg);
        }

        // Call runtime closure dispatch helper
        return codegenClosureCall(func_result, call_args, "call-result-as-func");
    }

const char* EshkolLLVMCodeGen::describeLiteralOperator(const eshkol_ast_t* head) {
        switch (head ? head->type : ESHKOL_INVALID) {
            case ESHKOL_UINT8: case ESHKOL_UINT16: case ESHKOL_UINT32:
            case ESHKOL_UINT64: case ESHKOL_INT8: case ESHKOL_INT16:
            case ESHKOL_INT32: case ESHKOL_INT64: case ESHKOL_BIGNUM_LITERAL:
                return "an integer literal";
            case ESHKOL_DOUBLE: return "a real-number literal";
            case ESHKOL_STRING: return "a string literal";
            case ESHKOL_CHAR: return "a character literal";
            case ESHKOL_BOOL: return "a boolean literal";
            case ESHKOL_NULL: return "the empty list";
            case ESHKOL_SYMBOL: return "a symbol literal";
            case ESHKOL_CONS: return "a list literal";
            case ESHKOL_TENSOR: return "a vector literal";
            default: return "this expression";
        }
    }

Value* EshkolLLVMCodeGen::codegenCallOperationResultAsFunc(const eshkol_operations_t* op) {
        // Evaluate the operation to get the closure value
        Value* func_result = codegenAST(op->call_op.func);
        if (!func_result) {
            eshkol_error("Failed to evaluate function-returning operation");
            return nullptr;
        }

        // Generate all arguments
        std::vector<Value*> call_args;
        for (uint64_t i = 0; i < op->call_op.num_vars; i++) {
            Value* arg = codegenAST(&op->call_op.variables[i]);
            if (!arg) {
                if (eshkol::llvm_compat::terminatorOrNull(builder->GetInsertBlock())) return nullptr;
                arg = packNullToTaggedValue();
            }

            // Pack to tagged_value if needed
            if (arg->getType() != tagged_value_type) {
                if (arg->getType()->isIntegerTy(64)) {
                    arg = packInt64ToTaggedValue(arg, true);
                } else if (arg->getType()->isDoubleTy()) {
                    arg = packDoubleToTaggedValue(arg);
                } else {
                    TypedValue tv = detectValueType(arg);
                    arg = typedValueToTaggedValue(tv);
                }
            }
            call_args.push_back(arg);
        }

        // Call the returned closure with the arguments
        return codegenClosureCall(func_result, call_args, "op-result-as-func");
    }

Value* EshkolLLVMCodeGen::codegenFormatBuiltin(const eshkol_operations_t* op) {
        if (op->call_op.num_vars < 1) {
            return packBoolToTaggedValue(ConstantInt::get(int1_type, 0));
        }

        Value* fmt = ensureTaggedValue(codegenAST(&op->call_op.variables[0]));
        if (eshkol::llvm_compat::terminatorOrNull(builder->GetInsertBlock())) {
            return UndefValue::get(tagged_value_type);
        }
        if (!fmt) fmt = packNullToTaggedValue();

        Value* rest_list = packPtrToTaggedValue(
            ConstantInt::get(int64_type, 0), ESHKOL_VALUE_NULL);
        for (int64_t i = (int64_t)op->call_op.num_vars - 1; i >= 1; i--) {
            Value* arg = ensureTaggedValue(codegenAST(&op->call_op.variables[i]));
            if (eshkol::llvm_compat::terminatorOrNull(builder->GetInsertBlock())) {
                return UndefValue::get(tagged_value_type);
            }
            if (!arg) arg = packNullToTaggedValue();
            Value* cons_ptr_i64 = codegenTaggedArenaConsCellFromTaggedValue(arg, rest_list);
            rest_list = packPtrToTaggedValue(cons_ptr_i64, ESHKOL_VALUE_HEAP_PTR);
        }

        Function* f = module->getFunction("eshkol_builtin_format_list");
        if (!f) {
            FunctionType* ft = FunctionType::get(
                builder->getVoidTy(), {ptr_type, ptr_type, ptr_type}, false);
            f = Function::Create(ft, Function::ExternalLinkage,
                                 "eshkol_builtin_format_list", module.get());
        }

        Value* result_ptr = builder->CreateAlloca(tagged_value_type, nullptr, "format_out");
        Value* fmt_ptr = builder->CreateAlloca(tagged_value_type, nullptr, "format_fmt");
        Value* args_ptr = builder->CreateAlloca(tagged_value_type, nullptr, "format_args");
        builder->CreateStore(fmt, fmt_ptr);
        builder->CreateStore(rest_list, args_ptr);
        builder->CreateCall(f, {result_ptr, fmt_ptr, args_ptr});
        return builder->CreateLoad(tagged_value_type, result_ptr);
    }

int64_t EshkolLLVMCodeGen::replEnforceableArity(const std::string& func_name) {
        if (func_name.empty()) return -1;
        std::lock_guard<std::mutex> lock(eshkol::llvm_codegen_detail::replMutex());
        auto arity_it = eshkol::llvm_codegen_detail::replFunctionArities().find(func_name);
        if (arity_it == eshkol::llvm_codegen_detail::replFunctionArities().end()) {
            return -1;  // genuinely unknown / not yet defined: a real forward ref
        }
        auto var_it = eshkol::llvm_codegen_detail::replVariadicFunctions().find(func_name);
        if (var_it != eshkol::llvm_codegen_detail::replVariadicFunctions().end() && var_it->second.second) {
            return -1;  // rest slot: any count at or above `fixed` is legal
        }
        if (eshkol::llvm_codegen_detail::replLambdaCaptures().count(func_name)) {
            return -1;  // closure: signature carries capture slots
        }
        auto name_it = eshkol::llvm_codegen_detail::replLambdaNames().find(func_name);
        if (name_it != eshkol::llvm_codegen_detail::replLambdaNames().end() &&
            eshkol::llvm_codegen_detail::replLambdaCaptures().count(name_it->second)) {
            return -1;
        }
        return (int64_t)arity_it->second;
    }

bool EshkolLLVMCodeGen::replSlotArityMismatch(const std::string& func_name, uint64_t num_call_args) {
        int64_t expected = replEnforceableArity(func_name);
        if (expected < 0 || (uint64_t)expected == num_call_args) {
            return false;
        }
        eshkol_error_at(
            eshkol::llvm_codegen_detail::sourceFilepath().empty() ? nullptr : eshkol::llvm_codegen_detail::sourceFilepath().c_str(),
            current_source_line, current_source_column,
            eshkol::llvm_codegen_detail::sourceText().empty() ? nullptr : eshkol::llvm_codegen_detail::sourceText().c_str(),
            "Arity mismatch: %s requires exactly %llu argument%s but got %llu",
            source_symbol_name(func_name).c_str(), (unsigned long long)expected,
            expected == 1 ? "" : "s",
            (unsigned long long)num_call_args);
        markFatalCodegenError();
        return true;
    }

void EshkolLLVMCodeGen::emitFfiPointerArgGuard(Value* tagged_arg,
                                const std::string& extern_name,
                                const std::string& real_symbol,
                                uint64_t param_index,
                                const std::string& declared_type) {
        if (!ffiPointerArgGuardEnabled() || !tagged_arg) return;
        if (tagged_arg->getType() != tagged_value_type) return;
        BasicBlock* current_bb = builder->GetInsertBlock();
        if (!current_bb || eshkol::llvm_compat::terminatorOrNull(current_bb)) return;
        Function* current_fn = current_bb->getParent();
        if (!current_fn) return;

        Value* type_byte = getTaggedValueType(tagged_arg);
        Value* payload = unpackInt64FromTaggedValue(tagged_arg);

        // tags 1..7: INT64, DOUBLE, BOOL, CHAR, SYMBOL, DUAL_NUMBER, COMPLEX
        Value* immediate_span = builder->CreateICmpULE(
            builder->CreateSub(type_byte, ConstantInt::get(int8_type, 1)),
            ConstantInt::get(int8_type, ESHKOL_VALUE_COMPLEX - 1));
        Value* is_logic_var = builder->CreateICmpEQ(
            type_byte, ConstantInt::get(int8_type, ESHKOL_VALUE_LOGIC_VAR));
        Value* rejected = builder->CreateOr(immediate_span, is_logic_var);

        // …except #f, the canonical spelling of a NULL pointer argument.
        Value* is_false = builder->CreateAnd(
            builder->CreateICmpEQ(type_byte,
                                  ConstantInt::get(int8_type, ESHKOL_VALUE_BOOL)),
            builder->CreateICmpEQ(payload, ConstantInt::get(int64_type, 0)));
        rejected = builder->CreateAnd(rejected, builder->CreateNot(is_false));

        BasicBlock* ok_bb = BasicBlock::Create(*context, "ffi_ptr_arg_ok", current_fn);
        BasicBlock* err_bb = BasicBlock::Create(*context, "ffi_ptr_arg_type_error", current_fn);
        builder->CreateCondBr(rejected, err_bb, ok_bb);

        builder->SetInsertPoint(err_bb);

        // Source span, so the raised error carries "file:line:col:" like every
        // other v1.3 runtime type error.
        if (current_source_line > 0) {
            Function* set_loc_fn = module->getFunction("eshkol_set_error_location");
            if (!set_loc_fn) {
                FunctionType* set_loc_ft = FunctionType::get(
                    void_type,
                    {PointerType::getUnqual(*context), int32_type, int32_type},
                    false);
                set_loc_fn = Function::Create(set_loc_ft, Function::ExternalLinkage,
                                              "eshkol_set_error_location", module.get());
            }
            Value* file_val = eshkol::llvm_codegen_detail::sourceFilepath().empty()
                ? static_cast<Value*>(ConstantPointerNull::get(PointerType::getUnqual(*context)))
                : static_cast<Value*>(eshkol::llvm_compat::createGlobalString(*builder, eshkol::llvm_codegen_detail::sourceFilepath(),
                                                                     "ffi_ptr_arg_file"));
            builder->CreateCall(set_loc_fn, {
                file_val,
                ConstantInt::get(int32_type, current_source_line),
                ConstantInt::get(int32_type, current_source_column)});
        }

        Function* err_fn = module->getFunction("eshkol_ffi_pointer_arg_type_error");
        if (!err_fn) {
            FunctionType* err_ft = FunctionType::get(
                void_type,
                {PointerType::getUnqual(*context),   // extern name (Eshkol-visible)
                 PointerType::getUnqual(*context),   // real C symbol
                 int32_type,                          // 1-based argument position
                 PointerType::getUnqual(*context),   // declared type keyword
                 int8_type,                           // observed tagged type byte
                 int64_type},                         // observed payload bits
                false);
            err_fn = Function::Create(err_ft, Function::ExternalLinkage,
                                      "eshkol_ffi_pointer_arg_type_error", module.get());
            err_fn->setDoesNotReturn();
        }
        builder->CreateCall(err_fn, {
            eshkol::llvm_compat::createGlobalString(*builder, extern_name, "ffi_ptr_arg_fn"),
            eshkol::llvm_compat::createGlobalString(*builder, real_symbol, "ffi_ptr_arg_sym"),
            ConstantInt::get(int32_type, (uint32_t)(param_index + 1)),
            eshkol::llvm_compat::createGlobalString(*builder, declared_type, "ffi_ptr_arg_decl"),
            type_byte,
            payload});
        builder->CreateUnreachable();

        builder->SetInsertPoint(ok_bb);
    }

AllocaInst* EshkolLLVMCodeGen::entryTaggedAlloca(uint64_t count, const char* name) {
        Function* fn = builder->GetInsertBlock()->getParent();
        IRBuilderBase::InsertPoint saved_ip = builder->saveIP();
        if (fn && !fn->empty()) {
            BasicBlock& entry = fn->getEntryBlock();
            builder->SetInsertPoint(&entry, entry.begin());
        }
        AllocaInst* slot = builder->CreateAlloca(
            tagged_value_type,
            count > 1 ? ConstantInt::get(int64_type, count) : nullptr,
            name);
        builder->restoreIP(saved_ip);
        return slot;
    }

Value* EshkolLLVMCodeGen::codegenRegionHandleBuiltin(const eshkol_operations_t* op,
                                      const std::string& func_name) {
        const uint64_t nargs = op->call_op.num_vars;

        if (func_name == "region-open") {
            if (nargs > 2) {
                eshkol_error("region-open expects at most 2 arguments (name, size-hint), got %llu",
                             (unsigned long long)nargs);
                return packNullToTaggedValue();
            }
            AllocaInst* out = entryTaggedAlloca(1, "region_open_out");
            Value* null_ptr = ConstantPointerNull::get(PointerType::getUnqual(*context));
            Value* arg_ptrs[2] = {null_ptr, null_ptr};
            for (uint64_t i = 0; i < nargs && i < 2; i++) {
                Value* v = ensureTaggedValue(codegenAST(&op->call_op.variables[i]));
                if (eshkol::llvm_compat::terminatorOrNull(builder->GetInsertBlock())) {
                    return UndefValue::get(tagged_value_type);
                }
                if (!v) v = packNullToTaggedValue();
                AllocaInst* slot = entryTaggedAlloca(1, "region_open_arg");
                builder->CreateStore(v, slot);
                arg_ptrs[i] = slot;
            }
            FunctionType* ft = FunctionType::get(
                builder->getVoidTy(),
                {ptr_type, ptr_type, ptr_type, builder->getInt32Ty()}, false);
            FunctionCallee fn = module->getOrInsertFunction("eshkol_region_open_builtin", ft);
            // reclaim = 1: the native substrate has the region machinery and the
            // escape evacuator, so a close genuinely frees.
            builder->CreateCall(fn, {out, arg_ptrs[0], arg_ptrs[1],
                                     ConstantInt::get(builder->getInt32Ty(), 1)});
            return builder->CreateLoad(tagged_value_type, out);
        }

        if (func_name == "region-open?") {
            if (nargs != 1) {
                eshkol_error("region-open? expects exactly 1 argument, got %llu",
                             (unsigned long long)nargs);
                return packNullToTaggedValue();
            }
            Value* h = ensureTaggedValue(codegenAST(&op->call_op.variables[0]));
            if (eshkol::llvm_compat::terminatorOrNull(builder->GetInsertBlock())) {
                return UndefValue::get(tagged_value_type);
            }
            if (!h) h = packNullToTaggedValue();
            AllocaInst* handle_slot = entryTaggedAlloca(1, "region_openp_handle");
            AllocaInst* out = entryTaggedAlloca(1, "region_openp_out");
            builder->CreateStore(h, handle_slot);
            FunctionType* ft = FunctionType::get(
                builder->getVoidTy(), {ptr_type, ptr_type}, false);
            FunctionCallee fn = module->getOrInsertFunction("eshkol_region_open_p_builtin", ft);
            builder->CreateCall(fn, {out, handle_slot});
            return builder->CreateLoad(tagged_value_type, out);
        }

        // region-close
        if (nargs < 1) {
            eshkol_error("region-close expects at least 1 argument (the handle), got 0");
            return packNullToTaggedValue();
        }

        Value* handle = ensureTaggedValue(codegenAST(&op->call_op.variables[0]));
        if (eshkol::llvm_compat::terminatorOrNull(builder->GetInsertBlock())) {
            return UndefValue::get(tagged_value_type);
        }
        if (!handle) handle = packNullToTaggedValue();
        AllocaInst* handle_slot = entryTaggedAlloca(1, "region_close_handle");
        builder->CreateStore(handle, handle_slot);

        const uint64_t nkeep = nargs - 1;
        Value* keeps_ptr = ConstantPointerNull::get(PointerType::getUnqual(*context));
        if (nkeep > 0) {
            AllocaInst* keeps = entryTaggedAlloca(nkeep, "region_close_keeps");
            for (uint64_t i = 0; i < nkeep; i++) {
                Value* v = ensureTaggedValue(codegenAST(&op->call_op.variables[i + 1]));
                if (eshkol::llvm_compat::terminatorOrNull(builder->GetInsertBlock())) {
                    return UndefValue::get(tagged_value_type);
                }
                if (!v) v = packNullToTaggedValue();
                Value* slot = builder->CreateGEP(tagged_value_type, keeps,
                                                 ConstantInt::get(int64_type, i));
                builder->CreateStore(v, slot);
            }
            keeps_ptr = keeps;
        }

        AllocaInst* out = entryTaggedAlloca(1, "region_close_out");
        FunctionType* ft = FunctionType::get(
            builder->getVoidTy(), {ptr_type, ptr_type, ptr_type, int64_type}, false);
        FunctionCallee fn = module->getOrInsertFunction("eshkol_region_close_builtin", ft);
        builder->CreateCall(fn, {out, handle_slot, keeps_ptr,
                                 ConstantInt::get(int64_type, nkeep)});
        return builder->CreateLoad(tagged_value_type, out);
    }

void EshkolLLVMCodeGen::emitBoundsCheckRaise(Value* bad, const char* msg) {
        Function* func = builder->GetInsertBlock()->getParent();
        BasicBlock* ok_bb = BasicBlock::Create(*context, "bounds_ok", func);
        BasicBlock* fail_bb = BasicBlock::Create(*context, "bounds_fail", func);
        builder->CreateCondBr(bad, fail_bb, ok_bb);

        builder->SetInsertPoint(fail_bb);
        Function* raise_func = module->getFunction("eshkol_raise");
        if (!raise_func) {
            FunctionType* raise_type = FunctionType::get(void_type, {ptr_type}, false);
            raise_func = Function::Create(raise_type, Function::ExternalLinkage,
                                          "eshkol_raise", module.get());
            raise_func->setDoesNotReturn();
        }
        Function* make_exc_func = module->getFunction("eshkol_make_exception_with_header");
        if (!make_exc_func) {
            FunctionType* make_type =
                FunctionType::get(ptr_type, {int32_type, ptr_type}, false);
            make_exc_func = Function::Create(make_type, Function::ExternalLinkage,
                                            "eshkol_make_exception_with_header", module.get());
        }
        Value* msg_str = builder->CreateGlobalString(msg);
        Value* exc = builder->CreateCall(make_exc_func,
            {ConstantInt::get(int32_type, ESHKOL_EXCEPTION_ERROR), msg_str});
        builder->CreateCall(raise_func, {exc});
        builder->CreateUnreachable();

        builder->SetInsertPoint(ok_bb);
    }

std::string EshkolLLVMCodeGen::externDeclaredParamType(const std::string& eshkol_name,
                                        const std::string& real_symbol,
                                        uint64_t param_index) const {
        for (const std::string& key : {eshkol_name, real_symbol}) {
            if (key.empty()) continue;
            auto it = extern_param_type_names_.find(key);
            if (it == extern_param_type_names_.end()) continue;
            if (param_index >= it->second.size()) continue;
            return it->second[param_index];
        }
        return std::string();
    }

bool EshkolLLVMCodeGen::externTypeIsPointerLike(const std::string& declared) {
        return declared == "ptr" || declared == "string" || declared == "char*" ||
               declared == "void*";
    }

Value* EshkolLLVMCodeGen::emitCheckedByte(Value* value, const std::string& who) {
        Function* fn = builder->GetInsertBlock()->getParent();
        Value* base = getBaseType(getTaggedValueType(value));
        Value* is_fixnum = builder->CreateICmpEQ(base,
            ConstantInt::get(int8_type, ESHKOL_VALUE_INT64));
        Value* is_bignum = isHeapSubtype(value, HEAP_SUBTYPE_BIGNUM);
        Value* is_exact_integer = builder->CreateOr(is_fixnum, is_bignum);
        BasicBlock* type_ok = BasicBlock::Create(*context, "byte_type_ok", fn);
        BasicBlock* bad_type = BasicBlock::Create(*context, "byte_bad_type", fn);
        BasicBlock* fixnum = BasicBlock::Create(*context, "byte_fixnum", fn);
        BasicBlock* bignum = BasicBlock::Create(*context, "byte_bignum", fn);
        BasicBlock* range_ok = BasicBlock::Create(*context, "byte_range_ok", fn);
        BasicBlock* bad_range = BasicBlock::Create(*context, "byte_bad_range", fn);
        builder->CreateCondBr(is_exact_integer, type_ok, bad_type);
        builder->SetInsertPoint(bad_type);
        arith_->emitTypeError((who + ": expected exact integer in range 0..255").c_str());
        builder->SetInsertPoint(type_ok);
        builder->CreateCondBr(is_fixnum, fixnum, bignum);
        builder->SetInsertPoint(fixnum);
        Value* raw = unpackInt64FromTaggedValue(value);
        Value* fix_ok = builder->CreateAnd(
            builder->CreateICmpSGE(raw, ConstantInt::get(int64_type, 0)),
            builder->CreateICmpSLE(raw, ConstantInt::get(int64_type, 255)));
        builder->CreateCondBr(fix_ok, range_ok, bad_range);
        builder->SetInsertPoint(bignum);
        Value* zero = packInt64ToTaggedValue(ConstantInt::get(int64_type, 0), true);
        Value* max = packInt64ToTaggedValue(ConstantInt::get(int64_type, 255), true);
        Value* ge0 = arith_->emitBignumCompareCall(value, zero, 4);
        Value* le255 = arith_->emitBignumCompareCall(value, max, 3);
        Value* bn_ok = builder->CreateAnd(
            builder->CreateICmpNE(unpackInt64FromTaggedValue(ge0), ConstantInt::get(int64_type, 0)),
            builder->CreateICmpNE(unpackInt64FromTaggedValue(le255), ConstantInt::get(int64_type, 0)));
        builder->CreateCondBr(bn_ok, range_ok, bad_range);
        builder->SetInsertPoint(bad_range);
        arith_->emitTypeError((who + ": expected exact integer in range 0..255").c_str());
        builder->SetInsertPoint(range_ok);
        Value* safe_number = arith_->extractAsDouble(value);
        Value* safe_integer = builder->CreateFPToSI(safe_number, int64_type);
        return builder->CreateTrunc(safe_integer, int8_type);
    }

Value* EshkolLLVMCodeGen::codegenCall(const eshkol_operations_t* op) {
        return codegenCallTask(op).run();
    }

#endif // ESHKOL_LLVM_BACKEND_ENABLED
