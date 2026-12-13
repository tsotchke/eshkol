/*
 * Copyright (C) tsotchke
 *
 * SPDX-License-Identifier: MIT
 *
 * CallApplyCodegen implementation
 *
 * This module implements Scheme's apply and closure call operations.
 * Key optimizations:
 * - Direct dispatch for known function types (arithmetic, cons, etc.)
 * - Specialized code paths for common argument/capture counts
 * - Efficient list traversal using arena cons cells
 */

#include <eshkol/backend/call_apply_codegen.h>
#include <eshkol/backend/static_callee_binding.h>
#include <eshkol/eshkol.h>

#ifdef ESHKOL_LLVM_BACKEND_ENABLED

#include <eshkol/logger.h>

using namespace llvm;

namespace eshkol {

/**
 * @brief Construct a CallApplyCodegen bound to the shared codegen context.
 *
 * @param ctx Shared LLVM codegen context (module, builder, type helpers).
 * @param tagged Tagged-value packing/unpacking helper used throughout apply/call codegen.
 * @param arith Arithmetic codegen helper used by applyReduction() for add/sub/mul/div/min/max folds.
 */
CallApplyCodegen::CallApplyCodegen(CodegenContext& ctx, TaggedValueCodegen& tagged,
                                   ArithmeticCodegen& arith)
    : ctx_(ctx)
    , tagged_(tagged)
    , arith_(arith) {
    eshkol_debug("CallApplyCodegen initialized");
}

// === Internal Helpers ===

/**
 * @brief Extract the car of a cons cell as a tagged value, via the injected callback.
 *
 * Delegates to extract_cons_car_callback_, which the owning codegen wires up
 * to its cons-cell accessor logic.
 *
 * @param cons_ptr LLVM pointer value to a cons cell.
 * @return Tagged value of the cons cell's car, or a tagged null if the
 *         callback has not been set.
 */
Value* CallApplyCodegen::extractConsCarAsTaggedValue(Value* cons_ptr) {
    if (!extract_cons_car_callback_) {
        eshkol_error("extractConsCarAsTaggedValue callback not set");
        return tagged_.packNull();
    }
    return extract_cons_car_callback_(cons_ptr, callback_context_);
}

/**
 * @brief Fetch the runtime helper function for reading a cons cell's car/cdr by pointer.
 *
 * Delegates to get_cons_accessor_callback_. The returned function has
 * signature roughly `(ptr cons, i1 is_cdr) -> i64`, used throughout this
 * file to walk list arguments during apply/list extraction loops.
 *
 * @return The LLVM Function* for the cons accessor, or nullptr if the
 *         callback has not been set.
 */
Function* CallApplyCodegen::getTaggedConsGetPtrFunc() {
    if (!get_cons_accessor_callback_) {
        eshkol_error("getTaggedConsGetPtrFunc callback not set");
        return nullptr;
    }
    return get_cons_accessor_callback_(callback_context_);
}

// === Apply Operations ===

/**
 * @brief Generate code for `(apply proc arg1 ... argN final-list)`.
 *
 * Implements R7RS `apply` semantics: the last operand is a list, and any
 * intermediate operands (arg1..argN) are prepended onto it (in reverse, via
 * create_cons_callback_) to build the single effective argument list that
 * every downstream path operates on. The target procedure is then dispatched
 * in priority order:
 *  1. Variadic-reduction builtins (`+ - * /`, `min`, `max`) via applyReduction().
 *  2. `list` (returns the argument list itself) and `cons` via applyCons().
 *  3. Shape-only tensor-creation builtins (`rand`, `randn`, `zeros`, `ones`)
 *     by extracting up to MAX_APPLY_ARGS elements from the list into a stack
 *     array (via a generated extraction loop) and calling
 *     apply_builtin_callback_ with the materialized args + count. Tensor
 *     builtins whose arguments are not all dimensions (`reshape`, `tensor`,
 *     `linspace`, ...) are REFUSED here with a located diagnostic rather than
 *     silently reinterpreting an operand as a dimension.
 *  4. A named module Function (direct user function) via applyUserFunction().
 *  5. A `<name>_func` symbol-table alias for a capture-free function via applyUserFunction().
 *  6. A closure or captured-procedure variable: non-Function values are
 *     re-evaluated through codegen_ast_callback_ (so captures/allocas/globals
 *     resolve uniformly) and called via applyClosure(); Function* values with
 *     captures are loaded from their GlobalVariable/AllocaInst storage first.
 *  7. A cross-file/forward `function_table_` entry (e.g. `(load ...)` in REPL).
 *  8. A first-class wrapper for inline comparison/predicate builtins (`=`,
 *     `<`, `eq?`, etc.) via get_builtin_predicate_callback_.
 *  9. A REPL forward-reference indirect call via apply_forward_ref_callback_.
 *
 * If the first argument is a literal lambda or any other expression that
 * evaluates to a function/closure, it is codegen'd and dispatched through
 * applyClosure().
 *
 * @param op `apply` call operation AST node (variables[0] = procedure,
 *           variables[1..] = leading args + final list).
 * @return Tagged result of the call, or a tagged null / nullptr on error
 *         (too few arguments, unresolvable procedure, or a required
 *         callback not being set).
 */
void CallApplyCodegen::requireProperList(Value* list) {
    IRBuilder<>& b = ctx_.builder();
    Function* fn = b.GetInsertBlock()->getParent();
    BasicBlock* entry_bb = b.GetInsertBlock();
    BasicBlock* head_bb = BasicBlock::Create(ctx_.context(), "apply_list_check", fn);
    BasicBlock* pair_bb = BasicBlock::Create(ctx_.context(), "apply_list_pair", fn);
    BasicBlock* step_bb = BasicBlock::Create(ctx_.context(), "apply_list_step", fn);
    BasicBlock* bad_bb = BasicBlock::Create(ctx_.context(), "apply_list_improper", fn);
    BasicBlock* ok_bb = BasicBlock::Create(ctx_.context(), "apply_list_ok", fn);
    b.CreateBr(head_bb);

    // Floyd walk: `fast` visits every cell, `slow` every second one, so a
    // circular list is found by the two meeting on the same cell.
    b.SetInsertPoint(head_bb);
    PHINode* fast = b.CreatePHI(ctx_.taggedValueType(), 2, "apply_list_fast");
    PHINode* slow = b.CreatePHI(ctx_.taggedValueType(), 2, "apply_list_slow");
    PHINode* steps = b.CreatePHI(ctx_.int64Type(), 2, "apply_list_steps");
    fast->addIncoming(list, entry_bb);
    slow->addIncoming(list, entry_bb);
    steps->addIncoming(ConstantInt::get(ctx_.int64Type(), 0), entry_bb);
    BasicBlock* not_null_bb = BasicBlock::Create(ctx_.context(), "apply_list_not_null", fn);
    b.CreateCondBr(tagged_.isNull(fast), ok_bb, not_null_bb);

    b.SetInsertPoint(not_null_bb);
    // A list cell carries either tag: the consolidated heap pointer with a
    // CONS header, or the dedicated cons-pointer tag a region exit's
    // multi-value result is built with. Under either, a zero payload is the
    // end of the list -- reading an object header off it would fault -- while
    // an integer zero is not a list at all, so `(apply + 0)` still raises.
    Value* base = tagged_.getBaseType(tagged_.getType(fast));
    Value* is_cons_tag = b.CreateICmpEQ(base,
        ConstantInt::get(ctx_.int8Type(), ESHKOL_VALUE_CONS_PTR));
    Value* payload = tagged_.unpackInt64(fast);
    Value* payload_zero = b.CreateICmpEQ(payload, ConstantInt::get(ctx_.int64Type(), 0));
    BasicBlock* nonzero_bb = BasicBlock::Create(ctx_.context(), "apply_list_nonzero", fn);
    Value* empty_pointer = b.CreateAnd(
        b.CreateOr(tagged_.isHeapPtr(fast), is_cons_tag), payload_zero);
    b.CreateCondBr(empty_pointer, ok_bb, nonzero_bb);
    b.SetInsertPoint(nonzero_bb);
    b.CreateCondBr(b.CreateOr(is_cons_tag, tagged_.isCons(fast)), pair_bb, bad_bb);

    b.SetInsertPoint(pair_bb);
    Value* fast_cell = tagged_.unpackInt64(fast);
    Value* met = b.CreateAnd(
        b.CreateICmpNE(steps, ConstantInt::get(ctx_.int64Type(), 0)),
        b.CreateICmpEQ(fast_cell, tagged_.unpackInt64(slow)));
    b.CreateCondBr(met, bad_bb, step_bb);

    b.SetInsertPoint(step_bb);
    Value* next_fast = tagged_.loadConsSlot(fast_cell, true);
    Value* next_steps = b.CreateAdd(steps, ConstantInt::get(ctx_.int64Type(), 1));
    // slow is a pair whenever it moves: it only ever stands on cells fast
    // has already passed through the pair branch.
    BasicBlock* slow_move_bb = BasicBlock::Create(ctx_.context(), "apply_list_slow_move", fn);
    BasicBlock* latch_bb = BasicBlock::Create(ctx_.context(), "apply_list_latch", fn);
    BasicBlock* step_exit = b.GetInsertBlock();
    b.CreateCondBr(b.CreateICmpEQ(b.CreateAnd(next_steps, ConstantInt::get(ctx_.int64Type(), 1)),
                                  ConstantInt::get(ctx_.int64Type(), 0)),
                   slow_move_bb, latch_bb);
    b.SetInsertPoint(slow_move_bb);
    Value* next_slow_moved = tagged_.loadConsSlot(tagged_.unpackInt64(slow), true);
    BasicBlock* slow_move_exit = b.GetInsertBlock();
    b.CreateBr(latch_bb);
    b.SetInsertPoint(latch_bb);
    PHINode* next_slow = b.CreatePHI(ctx_.taggedValueType(), 2, "apply_list_slow_next");
    next_slow->addIncoming(slow, step_exit);
    next_slow->addIncoming(next_slow_moved, slow_move_exit);
    fast->addIncoming(next_fast, latch_bb);
    slow->addIncoming(next_slow, latch_bb);
    steps->addIncoming(next_steps, latch_bb);
    b.CreateBr(head_bb);

    b.SetInsertPoint(bad_bb);
    {
        Module& mod = ctx_.module();
        Function* raise_fn = mod.getFunction("eshkol_raise_improper_list");
        if (!raise_fn) {
            raise_fn = Function::Create(
                FunctionType::get(Type::getVoidTy(ctx_.context()), {ctx_.ptrType()}, false),
                Function::ExternalLinkage, "eshkol_raise_improper_list", &mod);
            raise_fn->setDoesNotReturn();
        }
        b.CreateCall(raise_fn, {b.CreateGlobalString("apply: final argument must be a proper list")});
        b.CreateUnreachable();
    }

    b.SetInsertPoint(ok_bb);
}

Value* CallApplyCodegen::apply(const eshkol_operations_t* op) {
    if (op->call_op.num_vars < 2) {
        eshkol_warn("apply requires at least 2 arguments: function and argument list");
        return nullptr;
    }

    // Get the function argument
    const eshkol_ast_t* func_arg = &op->call_op.variables[0];

    // Get the argument list
    if (!codegen_ast_callback_) {
        eshkol_error("apply: codegen_ast_callback not set");
        return nullptr;
    }

    // R7RS apply: (apply proc arg1 ... argN final-list). The LAST variadic
    // argument is the list; every intermediate arg (arg1..argN) is prepended
    // to that list. Historically this code assumed variables[1] was THE list
    // and ignored any leading args, which SIGSEGV'd on (apply + 1 2 '(3 4 5))
    // because it walked the integer `1` as a cons chain.
    //
    // Build the effective argument list here, once, by consing the leading
    // args (in reverse) onto the final list. Every downstream path (builtin
    // reductions, user functions, closures, captured procedures) then operates
    // on the fully-materialised list unchanged.
    const int num_vars = op->call_op.num_vars;
    const int final_list_idx = num_vars - 1;

    Value* arg_list = codegen_ast_callback_(&op->call_op.variables[final_list_idx],
                                            callback_context_);
    if (!arg_list) return nullptr;

    // R7RS 6.10: the last operand of apply is a list. Every dispatch below
    // walks it as a cons chain, so anything else (a number, a vector, an
    // improper or circular list) raises here instead of being read as one.
    requireProperList(tagged_.ensureTagged(arg_list));

    // Prepend any leading args (variables[1 .. num_vars-2]) onto the list, in
    // reverse order so the first leading arg ends up at the head.
    if (num_vars > 2) {
        if (!create_cons_callback_) {
            eshkol_error("apply: create_cons_callback not set (needed for leading args)");
            return nullptr;
        }
        // Ensure the tail is a proper tagged value for cons cdr storage.
        Value* current_list = tagged_.ensureTagged(arg_list);
        for (int i = final_list_idx - 1; i >= 1; i--) {
            Value* elem = codegen_ast_callback_(&op->call_op.variables[i], callback_context_);
            if (!elem) return nullptr;
            Value* elem_tagged = tagged_.ensureTagged(elem);
            Value* cons_int = create_cons_callback_(elem_tagged, current_list, callback_context_);
            current_list = tagged_.packHeapPtr(
                ctx_.builder().CreateIntToPtr(cons_int, ctx_.ptrType()));
        }
        arg_list = current_list;
    }

    // Safely extract i64 from possibly-tagged value
    Value* list_int = tagged_.safeExtractInt64(arg_list);

    // Specialize when either the callee's declaration or an unshadowed
    // list constructor establishes a small exact width. The argument list
    // has already been evaluated once and checked for proper termination.
    auto call_value = [&](Value* callable) -> Value* {
        constexpr uint64_t inline_width = 16;
        uint64_t width = inline_width + 1;
        const auto& tail = op->call_op.variables[final_list_idx];
        if (func_arg->type == ESHKOL_OP && func_arg->operation.op == ESHKOL_LAMBDA_OP &&
            !func_arg->operation.lambda_op.is_variadic) {
            width = func_arg->operation.lambda_op.num_params;
        } else if (tail.type == ESHKOL_OP && tail.operation.op == ESHKOL_CALL_OP) {
            const auto& call = tail.operation.call_op;
            if (call.func && call.func->type == ESHKOL_VAR && call.func->variable.id &&
                std::string(call.func->variable.id) == "list" &&
                !(symbol_table_ && symbol_table_->count("list")) &&
                !(global_symbol_table_ && global_symbol_table_->count("list")) &&
                !(is_top_level_callee_reassigned_callback_ &&
                  is_top_level_callee_reassigned_callback_("list", callback_context_)))
                width = call.num_vars + (num_vars - 2);
        }
        if (width > inline_width || !closure_call_callback_) return applyCallable(callable, list_int);
        Function* next = getTaggedConsGetPtrFunc();
        if (!next) return applyCallable(callable, list_int);
        emitApplyArityCheck(nullptr, list_int, width, false);
        std::vector<Value*> args;
        Value* cursor = list_int;
        for (uint64_t i = 0; i < width; ++i) {
            Value* cell = ctx_.builder().CreateIntToPtr(cursor, ctx_.ptrType());
            args.push_back(extractConsCarAsTaggedValue(cell));
            if (i + 1 < width)
                cursor = ctx_.builder().CreateCall(next, {cell, ConstantInt::getTrue(ctx_.context())});
        }
        return closureCall(callable, args);
    };

    // Check if function is a symbol (built-in or user-defined)
    if (func_arg->type == ESHKOL_VAR) {
        std::string func_name = func_arg->variable.id;
        const bool top_level_reassigned = is_top_level_callee_reassigned_callback_ &&
            is_top_level_callee_reassigned_callback_(func_name.c_str(), callback_context_);
        const bool dynamic_binding = eshkol::staticCalleeTopLevelBindingIsDynamic(
            symbol_table_, global_symbol_table_,
            ctx_.builder().GetInsertBlock()->getParent(), func_name, top_level_reassigned);

        // Variadic built-in reductions: arithmetic (+ - * /) and min/max.
        // All share the same fold-over-list machinery; applyReduction
        // dispatches on op name internally.
        if (!dynamic_binding && (func_name == "+" || func_name == "-" || func_name == "*" || func_name == "/" ||
            func_name == "min" || func_name == "max")) {
            return applyReduction(func_name, list_int);
        }

        // Handle list operation
        if (!dynamic_binding && func_name == "list") {
            // (apply list '(1 2 3)) returns the list itself
            return arg_list;
        }

        // Handle cons
        if (!dynamic_binding && func_name == "cons") {
            return applyCons(list_int);
        }

        // Shape-only tensor CREATION builtins, dispatched through
        // apply_builtin_callback_. That callback reads EVERY extracted
        // argument as a dimension and allocates a fresh tensor from them, so
        // it is correct for exactly the builtins whose whole argument list IS
        // the shape.
        //
        // The list used to also name `reshape`, `transpose`, `tensor`,
        // `make-tensor`, `arange`, `linspace`, `eye`, `diag`, `randint` and
        // `full` -- builtins whose arguments are NOT all dimensions. For those
        // the callback read a leading tensor operand (or a fill value, or a
        // start/stop/step triple) as a dimension: `(apply reshape t (list 2 3))`
        // built a rank-3 tensor whose first dimension was the OPERAND POINTER
        // (e.g. `(5370542728 2 3)`), silently discarding the data, with no
        // diagnostic until something walked the result. They are rejected
        // loudly below instead.
        const bool is_shape_only_creation =
            (func_name == "rand" || func_name == "randn" ||
             func_name == "zeros" || func_name == "ones");
        const bool is_unsupported_apply_builtin =
            (func_name == "randint" || func_name == "full" ||
             func_name == "arange" || func_name == "linspace" ||
             func_name == "eye" || func_name == "diag" ||
             func_name == "reshape" || func_name == "transpose" ||
             func_name == "tensor" || func_name == "make-tensor");

        if (!dynamic_binding && is_unsupported_apply_builtin && !ctx_.module().getFunction(func_name)) {
            eshkol_error_current(
                ("apply: `%s` cannot be called through `apply` -- its arguments are not all "
                 "dimensions, and the apply path can only materialise a shape. Call it "
                 "directly instead; `reshape` and `transpose` accept a shape LIST as a "
                 "single argument, so `(reshape t shape-list)` replaces "
                 "`(apply reshape t shape-list)`."), func_name.c_str());
            return nullptr;
        }

        if (!dynamic_binding && apply_builtin_callback_ && is_shape_only_creation) {

            Function* current_func = ctx_.builder().GetInsertBlock()->getParent();
            Function* cons_get_ptr = getTaggedConsGetPtrFunc();
            if (!cons_get_ptr) return tagged_.packNull();

            ArrayType* args_array_type = ArrayType::get(ctx_.taggedValueType(), MAX_APPLY_ARGS);
            IRBuilderBase::InsertPoint saved_ip = ctx_.builder().saveIP();
            BasicBlock& entry = current_func->getEntryBlock();
            ctx_.builder().SetInsertPoint(&entry, entry.begin());
            Value* args_array = ctx_.builder().CreateAlloca(args_array_type, nullptr, "builtin_args");
            Value* count_ptr = ctx_.builder().CreateAlloca(ctx_.int64Type(), nullptr, "builtin_count");
            ctx_.builder().restoreIP(saved_ip);

            ctx_.builder().CreateStore(ConstantInt::get(ctx_.int64Type(), 0), count_ptr);

            BasicBlock* extract_loop = BasicBlock::Create(ctx_.context(), "builtin_extract_loop", current_func);
            BasicBlock* extract_body = BasicBlock::Create(ctx_.context(), "builtin_extract_body", current_func);
            BasicBlock* extract_done = BasicBlock::Create(ctx_.context(), "builtin_extract_done", current_func);

            BasicBlock* pre_loop = ctx_.builder().GetInsertBlock();
            ctx_.builder().CreateBr(extract_loop);

            ctx_.builder().SetInsertPoint(extract_loop);
            PHINode* list_phi = ctx_.builder().CreatePHI(ctx_.int64Type(), 2, "builtin_list");
            list_phi->addIncoming(list_int, pre_loop);

            Value* count = ctx_.builder().CreateLoad(ctx_.int64Type(), count_ptr);
            Value* list_null = ctx_.builder().CreateICmpEQ(list_phi, ConstantInt::get(ctx_.int64Type(), 0));
            Value* max_reached = ctx_.builder().CreateICmpUGE(count, ConstantInt::get(ctx_.int64Type(), MAX_APPLY_ARGS));
            Value* done_cond = ctx_.builder().CreateOr(list_null, max_reached);
            ctx_.builder().CreateCondBr(done_cond, extract_done, extract_body);

            ctx_.builder().SetInsertPoint(extract_body);
            Value* cons_ptr = ctx_.builder().CreateIntToPtr(list_phi, ctx_.ptrType());
            Value* elem = extractConsCarAsTaggedValue(cons_ptr);

            Value* idx_gep = ctx_.builder().CreateGEP(args_array_type, args_array,
                {ConstantInt::get(ctx_.int64Type(), 0), count});
            ctx_.builder().CreateStore(elem, idx_gep);

            Value* new_count = ctx_.builder().CreateAdd(count, ConstantInt::get(ctx_.int64Type(), 1));
            ctx_.builder().CreateStore(new_count, count_ptr);

            Value* is_cdr = ConstantInt::get(ctx_.int1Type(), 1);
            Value* next_list = ctx_.builder().CreateCall(cons_get_ptr, {cons_ptr, is_cdr});

            BasicBlock* loop_back = ctx_.builder().GetInsertBlock();
            ctx_.builder().CreateBr(extract_loop);
            list_phi->addIncoming(next_list, loop_back);

            ctx_.builder().SetInsertPoint(extract_done);
            Value* final_count = ctx_.builder().CreateLoad(ctx_.int64Type(), count_ptr);

            std::vector<Value*> builtin_args;
            for (int i = 0; i < MAX_APPLY_ARGS; i++) {
                Value* arg_gep = ctx_.builder().CreateGEP(args_array_type, args_array,
                    {ConstantInt::get(ctx_.int64Type(), 0), ConstantInt::get(ctx_.int64Type(), i)});
                builtin_args.push_back(ctx_.builder().CreateLoad(ctx_.taggedValueType(), arg_gep));
            }

            Value* result = apply_builtin_callback_(func_name, builtin_args, final_count, callback_context_);
            if (result) {
                return result;
            }
        }

        // Try to find function by name in the module
        Function* named_func = dynamic_binding ? nullptr : ctx_.module().getFunction(func_name);
        // SW-230: a function of this name that does not speak the tagged-value
        // ABI is a raw C declaration (libm `atan`, `atan2`, ...), never the
        // Scheme procedure: calling it with tagged arguments was invalid IR.
        // The name is then evaluated as a value -- the first-class builtin --
        // and applied as a callable.
        auto raw_c = [&](Function* f) { return f && f->getReturnType() != ctx_.taggedValueType(); };
        auto apply_as_value = [&]() -> Value* {
            Value* resolved = codegen_ast_callback_ ? codegen_ast_callback_(func_arg, callback_context_) : nullptr;
            return resolved ? call_value(resolved) : nullptr;
        };
        if (raw_c(named_func)) {
            if (Value* v = apply_as_value()) return v;
            named_func = nullptr;
        }
        if (named_func) {
            return applyUserFunction(named_func, list_int);
        }

        // FIRST-CLASS FUNCTION FIX: Check for function pointer stored with _func suffix
        // MUTABLE CAPTURE FIX: Skip this path if function has capture parameters (ptr types)
        // because applyUserFunction doesn't handle captures - use closure path instead
        // A local runtime binding of this name hides any static alias of a
        // same-named binding elsewhere (static_callee_binding.h).
        const bool alias_hidden = dynamic_binding || eshkol::staticCalleeHiddenByRuntimeBinding(
            symbol_table_, global_symbol_table_,
            ctx_.builder().GetInsertBlock()->getParent(), func_name);
        if (symbol_table_ && !alias_hidden) {
            auto func_it = symbol_table_->find(func_name + "_func");
            if (func_it != symbol_table_->end()) {
                if (auto* stored_func = dyn_cast<Function>(func_it->second)) {
                    // Check if function has capture parameters (ptr type params after regular params)
                    bool has_captures = false;
                    for (auto& arg : stored_func->args()) {
                        if (arg.getType()->isPointerTy()) {
                            has_captures = true;
                            break;
                        }
                    }
                    if (!has_captures) {
                        return applyUserFunction(stored_func, list_int);
                    }
                    // Has captures - fall through to closure path below
                }
            }
        }

        // Check if the variable is in the symbol table (closure case)
        Value* func_value = nullptr;
        if (symbol_table_) {
            auto sym_it = symbol_table_->find(func_name);
            if (sym_it != symbol_table_->end()) {
                func_value = sym_it->second;
            }
        }
        if (!func_value && global_symbol_table_) {
            auto gsym_it = global_symbol_table_->find(func_name);
            if (gsym_it != global_symbol_table_->end()) {
                func_value = gsym_it->second;
            }
        }

        if (func_value) {
            // Check if it's a Function* directly
            // MUTABLE CAPTURE FIX: Only use applyUserFunction for functions without captures
            if (auto* direct_func = dyn_cast<Function>(func_value)) {
                bool has_captures = false;
                for (auto& arg : direct_func->args()) {
                    if (arg.getType()->isPointerTy()) {
                        has_captures = true;
                        break;
                    }
                }
                if (!has_captures) {
                    return applyUserFunction(direct_func, list_int);
                }
                // Has captures - fall through to closure path
            }

            // CAPTURED-PROCEDURE FIX: when the procedure is a plain variable
            // that is NOT an LLVM Function*, re-evaluate it through the normal
            // codegen path.  A closure captured into the enclosing lambda has
            // its symbol-table entry pointing at the *capture slot* (a ptr
            // parameter), not at a tagged value.  The old code only loaded
            // GlobalVariable / AllocaInst storage, so a captured procedure
            // arrived at applyClosure as a raw pointer, which was then read as
            // a tagged value → invalid function pointer → SIGBUS
            // (e.g. `(define (f g) (lambda (x y) (apply g (list x y))))`).
            // codegenVariable already resolves captures, allocas, and globals
            // uniformly into a proper tagged closure value.
            if (!isa<Function>(func_value)) {
                Value* resolved = codegen_ast_callback_(func_arg, callback_context_);
                if (resolved) {
                    return call_value(resolved);
                }
            }

            // Load from storage if needed (fallback: Function* with captures,
            // or callback resolution failed)
            if (isa<GlobalVariable>(func_value)) {
                func_value = ctx_.builder().CreateLoad(
                    cast<GlobalVariable>(func_value)->getValueType(), func_value);
            } else if (isa<AllocaInst>(func_value)) {
                func_value = ctx_.builder().CreateLoad(
                    cast<AllocaInst>(func_value)->getAllocatedType(), func_value);
            }

            // Treat as a closure/tagged value
            return call_value(func_value);
        }

        // Bug P (2026-04-23): cross-file user defines (e.g. (load
        // "file.esk") in REPL mode) register in the main codegen's
        // function_table but not always in symbol_table /
        // global_symbol_table, and ctx_.module().getFunction(name)
        // may miss when names are mangled or the function lives in
        // a different LLVM module loaded via the JIT. Consult
        // function_table_ directly first; direct calls already use
        // this table.
        if (function_table_ && !dynamic_binding) {
            auto ft_it = function_table_->find(func_name);
            if (ft_it != function_table_->end() && ft_it->second) {
                Function* tf = ft_it->second;
                if (raw_c(tf)) {                                     // SW-230
                    if (Value* v = apply_as_value()) return v;
                }
                bool has_captures = false;
                for (auto& arg : tf->args()) {
                    if (arg.getType()->isPointerTy()) { has_captures = true; break; }
                }
                if (!has_captures) {
                    return applyUserFunction(tf, list_int);
                }
                // With captures fall through to forward-ref / closure path.
            }
        }

        // Comparison / equality / unary-predicate builtins (=, <, >, <=, >=,
        // eq?, eqv?, equal?, even?, …). These are codegen-inline at direct
        // call sites and have no module function by their raw name, so apply
        // missed them and returned () (and, for =, the SICP metacircular
        // evaluator's (apply = …) silently took every base case). Resolve the
        // first-class wrapper Function* and apply it like any user function so
        // the result is a proper boolean.
        if (get_builtin_predicate_callback_) {
            if (llvm::Function* wrapper =
                    get_builtin_predicate_callback_(func_name, callback_context_)) {
                return applyUserFunction(wrapper, list_int);
            }
        }

        // Then ask the main codegen to emit a REPL forward-reference
        // indirect call (__repl_fwd_<name>). This is exactly what
        // direct calls do for cross-batch / cross-load functions —
        // apply now mirrors it.
        if (apply_forward_ref_callback_) {
            llvm::Value* fwd_result = apply_forward_ref_callback_(
                func_name, list_int, callback_context_);
            if (fwd_result) {
                return fwd_result;
            }
        }

        // LE-17: every case above is a hand-curated name list for ONE
        // specific value-materialization route (arithmetic reductions,
        // tensor constructors, comparison/predicate wrappers, ...) — the
        // same anti-pattern LE-16 closed for the general first-class-value
        // path. `(apply vector-copy (list v))` and `(apply car (list p))`
        // fell through every one of them and reached the warning below,
        // silently answering `()` instead of the vector or the car — a
        // SILENT-WRONG defect, not merely a missing diagnostic: apply
        // reports success (no error, no exception) with the wrong value.
        // `map`/`h1`/`h2`-style user higher-order calls do not have this
        // gap because they resolve an unmatched VAR through the ordinary
        // expression path (codegen_ast_callback_ -> codegenVariable),
        // which is the umbrella every first-class-value mechanism sits
        // under: codegenInlineBuiltinAsValue/lookupInlineBuiltin (LE-16),
        // the car/cdr/cons closure wrap, the arithmetic-operator wrappers,
        // and so on. apply lacked that same fallback. Route through it
        // here, as the LAST resort, so apply agrees with every other
        // value-position route by construction — one mechanism, not a
        // second per-callsite table — instead of requiring every future
        // builtin to be added to apply's list separately from lookupInlineBuiltin's.
        // A name that is genuinely undefined already gets a real
        // compile-time diagnostic from codegenVariable's own fallback
        // (codegen_error_at, which fails the whole compilation), so the
        // eshkol_warn immediately below is now reached only when that
        // diagnostic already fired — never as apply's own silent () path.
        if (codegen_ast_callback_) {
            llvm::Value* resolved = codegen_ast_callback_(func_arg, callback_context_);
            if (resolved) {
                // The built-in error wrapper consumes the entire rest list.
                // All lexical, named and forward-reference paths have already
                // returned. Pass the validated list intact instead of emitting
                // a module-wide dispatcher for a known unary ABI.
                if (func_name == "error" && !dynamic_binding) {
                    if (Function* error = ctx_.module().getFunction("builtin_error_varargs"))
                        return applyUserFunction(error, list_int);
                }
                return call_value(resolved);
            }
        }

        eshkol_warn("apply: Unknown function: %s", func_name.c_str());
        return tagged_.packNull();
    }

    // Handle lambda expression passed directly
    if (func_arg->type == ESHKOL_OP && func_arg->operation.op == ESHKOL_LAMBDA_OP) {
        Value* lambda_val = codegen_ast_callback_(func_arg, callback_context_);
        if (!lambda_val) {
            eshkol_warn("apply: Could not compile lambda");
            return tagged_.packNull();
        }
        return call_value(lambda_val);
    }

    // Handle any expression that returns a function/closure (e.g., function calls like (factory-fn))
    if (func_arg->type == ESHKOL_OP) {
        Value* func_val = codegen_ast_callback_(func_arg, callback_context_);
        if (!func_val) {
            eshkol_warn("apply: Could not evaluate function expression");
            return tagged_.packNull();
        }
        return call_value(func_val);
    }

    eshkol_warn("apply: First argument must be a function");
    return tagged_.packNull();
}

Value* CallApplyCodegen::applyCallable(Value* func_value, Value* list_int) {
    if (closure_list_callback_)
        return closure_list_callback_(func_value, list_int, callback_context_);
    return applyClosure(func_value, list_int);
}

/**
 * @brief Generate code for `(apply cons list_int)`: build a pair from the first two list elements.
 *
 * Emits a small CFG that: returns a tagged null if @p list_int is the empty
 * list; otherwise extracts the first element and its tail, returns a tagged
 * null if the tail is also empty; otherwise extracts the second element and
 * builds a new cons cell (via create_cons_callback_) from the first two
 * elements, packing the resulting heap pointer as a tagged value. All three
 * outcomes are merged through a PHI node.
 *
 * @param list_int Raw (untagged) i64 pointer to the head cons cell of the argument list.
 * @return Tagged cons-cell value (or tagged null on a too-short list),
 *         produced via a PHINode merging the error/success paths.
 */
Value* CallApplyCodegen::applyCons(Value* list_int) {
    Function* current_func = ctx_.builder().GetInsertBlock()->getParent();
    Function* cons_get_ptr = getTaggedConsGetPtrFunc();
    if (!cons_get_ptr) return tagged_.packNull();

    // Create all blocks upfront
    BasicBlock* valid_block = BasicBlock::Create(ctx_.context(), "apply_cons_valid", current_func);
    BasicBlock* error_block1 = BasicBlock::Create(ctx_.context(), "apply_cons_error1", current_func);
    BasicBlock* error_block2 = BasicBlock::Create(ctx_.context(), "apply_cons_error2", current_func);
    BasicBlock* has_second = BasicBlock::Create(ctx_.context(), "apply_cons_has_second", current_func);
    BasicBlock* continue_block = BasicBlock::Create(ctx_.context(), "apply_cons_continue", current_func);

    // Check if list is null
    Value* is_null = ctx_.builder().CreateICmpEQ(list_int, ConstantInt::get(ctx_.int64Type(), 0));
    ctx_.builder().CreateCondBr(is_null, error_block1, valid_block);

    // Error block 1: list is null
    ctx_.builder().SetInsertPoint(error_block1);
    Value* error_result1 = tagged_.packNull();
    BasicBlock* error_exit1 = ctx_.builder().GetInsertBlock();
    ctx_.builder().CreateBr(continue_block);

    // Valid: get first element
    ctx_.builder().SetInsertPoint(valid_block);
    Value* first_cons = ctx_.builder().CreateIntToPtr(list_int, ctx_.ptrType());
    Value* first_elem = extractConsCarAsTaggedValue(first_cons);
    Value* is_cdr = ConstantInt::get(ctx_.int1Type(), 1);
    Value* rest_int = ctx_.builder().CreateCall(cons_get_ptr, {first_cons, is_cdr});

    // Check if rest is null
    Value* rest_null = ctx_.builder().CreateICmpEQ(rest_int, ConstantInt::get(ctx_.int64Type(), 0));
    // Capture block after extractConsCarAsTaggedValue (it may create blocks)
    BasicBlock* valid_exit_block = ctx_.builder().GetInsertBlock();
    ctx_.builder().CreateCondBr(rest_null, error_block2, has_second);

    // Error block 2: rest is null
    ctx_.builder().SetInsertPoint(error_block2);
    Value* error_result2 = tagged_.packNull();
    BasicBlock* error_exit2 = ctx_.builder().GetInsertBlock();
    ctx_.builder().CreateBr(continue_block);

    // Has second element
    ctx_.builder().SetInsertPoint(has_second);
    Value* second_cons = ctx_.builder().CreateIntToPtr(rest_int, ctx_.ptrType());
    Value* second_elem = extractConsCarAsTaggedValue(second_cons);

    // Create cons cell using callback - returns i64 pointer with header (consolidated format)
    Value* result;
    if (create_cons_callback_) {
        Value* cons_ptr_int = create_cons_callback_(first_elem, second_elem, callback_context_);
        result = tagged_.packHeapPtr(
            ctx_.builder().CreateIntToPtr(cons_ptr_int, ctx_.ptrType()));
    } else {
        eshkol_error("applyCons: create_cons_callback not set");
        result = tagged_.packNull();
    }
    BasicBlock* valid_exit = ctx_.builder().GetInsertBlock();
    ctx_.builder().CreateBr(continue_block);

    // Continue: merge all paths
    ctx_.builder().SetInsertPoint(continue_block);
    PHINode* phi = ctx_.builder().CreatePHI(ctx_.taggedValueType(), 3, "apply_cons_result");
    phi->addIncoming(error_result1, error_exit1);
    phi->addIncoming(error_result2, error_exit2);
    phi->addIncoming(result, valid_exit);

    return phi;
}

/**
 * @brief Generate code for `(apply <op> list_int)` where `<op>` is a variadic fold (+, -, *, /, min, max).
 *
 * Emits a runtime loop over the argument list rather than unrolling per
 * arity: if the list is empty, returns the identity element for `+`/`-`
 * (tagged 0) or `*`/`/`  (tagged 1) — `min`/`max` have no identity, so an
 * empty list emits a type-error call via arith_.emitTypeError() (which is
 * itself unreachable-terminated). Otherwise the first element seeds an
 * accumulator alloca, and a generated loop walks the remaining cons cells,
 * folding each element into the accumulator via the corresponding
 * ArithmeticCodegen binary op (arith_.add/sub/mul/div/min/max, which handle
 * int/double/bignum promotion). The final accumulator (or the identity, for
 * the empty-list case) is returned through a PHI node.
 *
 * @param op Operator name: one of "+", "-", "*", "/", "min", "max".
 * @param list_int Raw (untagged) i64 pointer to the head cons cell of the argument list.
 * @return Tagged fold result, merged via PHINode across the empty/non-empty paths.
 */
Value* CallApplyCodegen::applyReduction(const std::string& op, Value* list_int) {
    Function* current_func = ctx_.builder().GetInsertBlock()->getParent();
    Function* cons_get_ptr = getTaggedConsGetPtrFunc();
    if (!cons_get_ptr) return tagged_.packNull();

    // R7RS 6.2.6: (+) is 0 and (*) is 1. `-`, `/`, `min` and `max` take at
    // least one argument, so applying them to an empty list is an error, and
    // a single argument to `-` or `/` is the additive or multiplicative
    // inverse -- (- x) is -x, (/ x) is 1/x -- not x.
    const bool has_identity = (op == "+" || op == "*");
    const bool unary_inverts = (op == "-" || op == "/");
    Value* identity = nullptr;
    if (has_identity) {
        identity = tagged_.packInt64(
            ConstantInt::get(ctx_.int64Type(), op == "+" ? 0 : 1), true);
    }

    Value* is_empty = ctx_.builder().CreateICmpEQ(list_int,
        ConstantInt::get(ctx_.int64Type(), 0));

    BasicBlock* empty_block = BasicBlock::Create(ctx_.context(), "apply_red_empty", current_func);
    BasicBlock* non_empty   = BasicBlock::Create(ctx_.context(), "apply_red_non_empty", current_func);
    BasicBlock* loop_cond   = BasicBlock::Create(ctx_.context(), "apply_red_cond", current_func);
    BasicBlock* loop_body   = BasicBlock::Create(ctx_.context(), "apply_red_body", current_func);
    BasicBlock* done_block  = BasicBlock::Create(ctx_.context(), "apply_red_done", current_func);
    BasicBlock* loop_exit   = BasicBlock::Create(ctx_.context(), "apply_red_exit", current_func);

    ctx_.builder().CreateCondBr(is_empty, empty_block, non_empty);

    // Empty list: return identity or raise for ops without one.
    ctx_.builder().SetInsertPoint(empty_block);
    if (has_identity) {
        ctx_.builder().CreateBr(loop_exit);
    } else {
        std::string msg = "(apply " + op + " '()): " + op +
            " requires at least one argument";
        arith_.emitTypeError(msg.c_str());
        // emitTypeError emits CreateUnreachable; guard with a sentinel branch
        // so the block remains well-formed for later PHI incoming edges.
    }

    // Non-empty list: first element as initial accumulator.
    ctx_.builder().SetInsertPoint(non_empty);
    Value* first_cons = ctx_.builder().CreateIntToPtr(list_int, ctx_.ptrType());
    Value* first_elem = extractConsCarAsTaggedValue(first_cons);
    Value* is_cdr = ConstantInt::get(ctx_.int1Type(), 1);
    Value* rest_list = ctx_.builder().CreateCall(cons_get_ptr, {first_cons, is_cdr});

    Value* accum_ptr = ctx_.builder().CreateAlloca(ctx_.taggedValueType(), nullptr, "apply_accum");
    ctx_.builder().CreateStore(first_elem, accum_ptr);
    Value* current_ptr = ctx_.builder().CreateAlloca(ctx_.int64Type(), nullptr, "apply_current");
    ctx_.builder().CreateStore(rest_list, current_ptr);

    if (unary_inverts) {
        // One element: the accumulator is its inverse and the (empty) tail
        // leaves the loop at once.
        BasicBlock* unary_block = BasicBlock::Create(ctx_.context(), "apply_red_unary", current_func);
        ctx_.builder().CreateCondBr(
            ctx_.builder().CreateICmpEQ(rest_list, ConstantInt::get(ctx_.int64Type(), 0)),
            unary_block, loop_cond);
        ctx_.builder().SetInsertPoint(unary_block);
        Value* inverse = (op == "-")
            ? arith_.sub(tagged_.packInt64(ConstantInt::get(ctx_.int64Type(), 0), true), first_elem)
            : arith_.div(tagged_.packInt64(ConstantInt::get(ctx_.int64Type(), 1), true), first_elem);
        ctx_.builder().CreateStore(inverse, accum_ptr);
    }
    ctx_.builder().CreateBr(loop_cond);

    ctx_.builder().SetInsertPoint(loop_cond);
    Value* current_val = ctx_.builder().CreateLoad(ctx_.int64Type(), current_ptr);
    Value* is_not_null = ctx_.builder().CreateICmpNE(current_val,
        ConstantInt::get(ctx_.int64Type(), 0));
    ctx_.builder().CreateCondBr(is_not_null, loop_body, done_block);

    ctx_.builder().SetInsertPoint(loop_body);
    Value* cons_ptr = ctx_.builder().CreateIntToPtr(current_val, ctx_.ptrType());
    Value* elem = extractConsCarAsTaggedValue(cons_ptr);
    Value* accum = ctx_.builder().CreateLoad(ctx_.taggedValueType(), accum_ptr);

    // Dispatch to the shared ArithmeticCodegen binary operation. All of these
    // (add/sub/mul/div/min/max) return a tagged_value with correct type
    // promotion (int → double, bignum, etc.).
    Value* new_accum;
    if      (op == "+")   new_accum = arith_.add(accum, elem);
    else if (op == "-")   new_accum = arith_.sub(accum, elem);
    else if (op == "*")   new_accum = arith_.mul(accum, elem);
    else if (op == "/")   new_accum = arith_.div(accum, elem);
    else if (op == "min") new_accum = arith_.min(accum, elem);
    else if (op == "max") new_accum = arith_.max(accum, elem);
    else {
        eshkol_error("applyReduction: unsupported operation '%s'", op.c_str());
        return tagged_.packNull();
    }

    ctx_.builder().CreateStore(new_accum, accum_ptr);

    Value* next_val = ctx_.builder().CreateCall(cons_get_ptr, {cons_ptr, is_cdr});
    ctx_.builder().CreateStore(next_val, current_ptr);
    ctx_.builder().CreateBr(loop_cond);

    ctx_.builder().SetInsertPoint(done_block);
    Value* final_accum = ctx_.builder().CreateLoad(ctx_.taggedValueType(), accum_ptr);
    ctx_.builder().CreateBr(loop_exit);

    ctx_.builder().SetInsertPoint(loop_exit);
    PHINode* result = ctx_.builder().CreatePHI(ctx_.taggedValueType(),
        has_identity ? 2 : 1, "apply_result");
    if (has_identity) result->addIncoming(identity, empty_block);
    result->addIncoming(final_accum, done_block);

    return result;
}

/**
 * @brief Generate code for `(apply f list_int)` where `f` is a known, direct (non-closure) LLVM function.
 *
 * Special-cases builtin-arithmetic wrapper functions (named
 * `builtin_+_2arg`-style, created when e.g. `(define my-add +)` aliases a
 * builtin) by redirecting to applyArithmetic() so all list elements are
 * folded rather than just the fixed 2-arg signature. Otherwise looks up
 * @p func's variadic info in variadic_function_info_ (trying both the
 * mangled REPL name and, if that misses, the name with any `__rv<N>`
 * hot-reload suffix stripped) to determine the fixed parameter count and
 * whether a rest-arg parameter is expected.
 *
 * Extracts exactly `fixed_params` (or `func->arg_size()` if non-variadic)
 * elements from the list via a generated per-argument extraction loop,
 * defaulting to a tagged null for any position past the end of a
 * shorter-than-expected list (merged via PHI nodes for both the arg value
 * and the list cursor). For variadic functions, the remaining (unconsumed)
 * list tail is packed as a HEAP_PTR tagged value and appended as the final
 * "rest" argument. Emits the direct call with the assembled argument list.
 *
 * @param func LLVM function to call.
 * @param list_int Raw (untagged) i64 pointer to the head cons cell of the argument list.
 * @return The call's tagged result, or a tagged null if the cons accessor
 *         callback is unavailable.
 */
void CallApplyCodegen::emitApplyArityCheck(Function* func, Value* list_int,
                                           uint64_t fixed_params, bool is_variadic) {
    // The count this check compares against is the procedure's declared
    // parameter count, which only the tagged-value ABI expresses: a callee
    // reached here can also be an `extern` C declaration or a typed function
    // with unboxed parameters, whose LLVM parameters say nothing about how
    // many Scheme arguments it takes. Leave those to the extraction below and
    // its own diagnostics rather than refuse every call to them.
    if (func && !is_variadic) {
        llvm::FunctionType* ft = func->getFunctionType();
        if (ft->isVarArg() || ft->getReturnType() != ctx_.taggedValueType()) return;
        bool all_tagged_prefix = ft->getNumParams() > 0;
        bool seen_pointer_tail = false;
        for (llvm::Type* t : ft->params()) {
            if (t == ctx_.taggedValueType()) {
                if (seen_pointer_tail) { all_tagged_prefix = false; break; }
            } else if (t->isPointerTy()) {
                seen_pointer_tail = true;   // capture storage
            } else {
                all_tagged_prefix = false;  // an unboxed or raw C parameter
                break;
            }
        }
        if (!all_tagged_prefix) return;
    }
    IRBuilder<>& b = ctx_.builder();
    Function* current_func = b.GetInsertBlock()->getParent();
    Function* cons_get_ptr = getTaggedConsGetPtrFunc();
    if (!cons_get_ptr) return;

    // Length of the argument list, counted once before anything is extracted.
    BasicBlock* count_bb = BasicBlock::Create(ctx_.context(), "apply_arity_count", current_func);
    BasicBlock* step_bb = BasicBlock::Create(ctx_.context(), "apply_arity_step", current_func);
    BasicBlock* done_bb = BasicBlock::Create(ctx_.context(), "apply_arity_done", current_func);
    BasicBlock* entry_bb = b.GetInsertBlock();
    b.CreateBr(count_bb);
    b.SetInsertPoint(count_bb);
    PHINode* cursor = b.CreatePHI(ctx_.int64Type(), 2, "apply_arity_cursor");
    PHINode* count = b.CreatePHI(ctx_.int64Type(), 2, "apply_arity_n");
    cursor->addIncoming(list_int, entry_bb);
    count->addIncoming(ConstantInt::get(ctx_.int64Type(), 0), entry_bb);
    b.CreateCondBr(b.CreateICmpEQ(cursor, ConstantInt::get(ctx_.int64Type(), 0)), done_bb, step_bb);
    b.SetInsertPoint(step_bb);
    Value* next = b.CreateCall(cons_get_ptr,
        {b.CreateIntToPtr(cursor, ctx_.ptrType()), ConstantInt::get(ctx_.int1Type(), 1)});
    Value* next_count = b.CreateAdd(count, ConstantInt::get(ctx_.int64Type(), 1));
    BasicBlock* step_exit = b.GetInsertBlock();
    b.CreateBr(count_bb);
    cursor->addIncoming(next, step_exit);
    count->addIncoming(next_count, step_exit);

    b.SetInsertPoint(done_bb);
    // Capture storage arrives as trailing POINTER parameters, so the
    // user-visible count is the leading run of tagged values.
    // A literal lambda supplies its source arity directly, with no LLVM
    // function declaration to inspect.
    uint64_t expected = fixed_params;
    if (func && !is_variadic) {
        expected = 0;
        for (llvm::Type* t : func->getFunctionType()->params()) {
            if (t != ctx_.taggedValueType()) break;
            ++expected;
        }
    }
    Value* expected_val = ConstantInt::get(ctx_.int64Type(), expected);
    Value* bad = is_variadic ? b.CreateICmpULT(count, expected_val)
                             : b.CreateICmpNE(count, expected_val);
    BasicBlock* bad_bb = BasicBlock::Create(ctx_.context(), "apply_arity_bad", current_func);
    BasicBlock* ok_bb = BasicBlock::Create(ctx_.context(), "apply_arity_ok", current_func);
    b.CreateCondBr(bad, bad_bb, ok_bb);

    b.SetInsertPoint(bad_bb);
    {
        // The same refusal the closure path raises, in the same words: this is
        // the call protocol, not an apply-specific rule.
        Module& mod = ctx_.module();
        Function* err = mod.getFunction("eshkol_procedure_call_error");
        if (!err) {
            err = Function::Create(
                FunctionType::get(Type::getVoidTy(ctx_.context()),
                                  {ctx_.ptrType(), ctx_.int64Type(), ctx_.int64Type(),
                                   ctx_.int64Type()}, false),
                Function::ExternalLinkage, "eshkol_procedure_call_error", &mod);
            err->setDoesNotReturn();
        }
        Value* slot = b.CreateAlloca(ctx_.taggedValueType(), nullptr, "apply_arity_callee");
        b.CreateStore(tagged_.packNull(), slot);
        b.CreateCall(err, {slot, expected_val, count,
                           ConstantInt::get(ctx_.int64Type(), is_variadic ? 1 : 0)});
        b.CreateUnreachable();
    }
    b.SetInsertPoint(ok_bb);
}

Value* CallApplyCodegen::applyUserFunction(Function* func, Value* list_int) {
    std::string func_name = func->getName().str();

    // VARIADIC ARITHMETIC FIX: Check if this is a builtin arithmetic function wrapper
    // These are created with names like "builtin_+_2arg" when (define my-add +) is used
    // We need to use applyArithmetic to handle all arguments, not just the fixed arity
    if (func_name.find("builtin_") == 0) {
        if (func_name.find("_+_") != std::string::npos) {
            return applyArithmetic("+", list_int);
        } else if (func_name.find("_-_") != std::string::npos) {
            return applyArithmetic("-", list_int);
        } else if (func_name.find("_*_") != std::string::npos) {
            return applyArithmetic("*", list_int);
        } else if (func_name.find("_/_") != std::string::npos) {
            return applyArithmetic("/", list_int);
        }
        // Genuine variadic builtin wrappers consume one tagged rest-list
        // argument.  They can arrive here as a raw Function* (aliases such as
        // `(define v vector)`), bypassing closure dispatch; extracting one
        // element would silently truncate apply to arity one.
        if (func_name.size() >= 8 && func_name.rfind("_varargs") == func_name.size() - 8) {
            Value* rest = tagged_.packHeapPtr(list_int);
            Value* empty = tagged_.packNull();
            rest = ctx_.builder().CreateSelect(
                ctx_.builder().CreateICmpEQ(list_int,
                    ConstantInt::get(ctx_.int64Type(), 0)), empty, rest, "apply_empty_rest");
            return ctx_.builder().CreateCall(func,
                {rest});
        }
    }

    Function* cons_get_ptr = getTaggedConsGetPtrFunc();
    if (!cons_get_ptr) return tagged_.packNull();

    // Check if this is a variadic function. Bug S (2026-04-23): in REPL
    // mode, top-level user defines get mangled to "<name>__rv<N>" for
    // hot-reload while variadic_function_info_ keys on the user-visible
    // unmangled name. Without stripping the "__rv<N>" suffix the lookup
    // misses, is_variadic stays false, and apply extracts the FIRST
    // element of the rest list as the lone fixed argument — so
    //   (apply f '(#t))  with  (define (f . opts) …)
    // gives f's "opts" param the value #t (a non-pair) instead of '(#t).
    // (car opts) then raises "argument is not a pair" mid-display.
    bool is_variadic = false;
    bool has_variadic_metadata = false;
    uint64_t fixed_params = func->arg_size();

    if (variadic_function_info_) {
        auto variadic_it = variadic_function_info_->find(func_name);
        if (variadic_it == variadic_function_info_->end()) {
            // Try the unmangled name (REPL hot-reload pattern).
            auto rv_pos = func_name.rfind("__rv");
            if (rv_pos != std::string::npos) {
                std::string unmangled = func_name.substr(0, rv_pos);
                variadic_it = variadic_function_info_->find(unmangled);
            }
        }
        if (variadic_it != variadic_function_info_->end()) {
            has_variadic_metadata = true;
            is_variadic = variadic_it->second.second;
            if (is_variadic) {
                fixed_params = variadic_it->second.first;
            }
        }
    }

    // In REPL/JIT batches, standard-library procedures live in the already
    // loaded stdlib module, so their variadic declaration is absent from this
    // module's AST-local table. The REPL registry carries the same metadata
    // used by codegenVariable to materialize their first-class closure shape.
    // Consult it before falling back to the function's physical LLVM arity;
    // otherwise `(apply append (list (list 1 2)))` passes the data list as
    // append's `lists` rest parameter and its `(car lists)` fails.
    if (!has_variadic_metadata && get_variadic_function_info_callback_) {
        uint64_t registered_fixed_params = 0;
        bool found = get_variadic_function_info_callback_(
            func_name.c_str(), &registered_fixed_params, variadic_function_info_context_);
        if (!found) {
            const auto rv_pos = func_name.rfind("__rv");
            if (rv_pos != std::string::npos) {
                const std::string unmangled = func_name.substr(0, rv_pos);
                found = get_variadic_function_info_callback_(
                    unmangled.c_str(), &registered_fixed_params,
                    variadic_function_info_context_);
            }
        }
        if (found) {
            is_variadic = true;
            fixed_params = registered_fixed_params;
        }
    }

    size_t num_params = func->arg_size();

    // The call protocol applies to apply as well: a procedure is entered only
    // with an argument count its declaration accepts. The extraction below
    // reads a missing element as tagged null and walks past a surplus one, so
    // without this check `(apply f '(0 1 2))` against a twenty-parameter `f`
    // entered it with seventeen nulls and answered.
    emitApplyArityCheck(func, list_int, fixed_params, is_variadic);

    // If function expects 0 arguments, just call it
    if (num_params == 0) {
        return ctx_.builder().CreateCall(func, {});
    }

    // Extract arguments from list
    std::vector<Value*> args;
    Value* current = list_int;

    size_t extract_count = is_variadic ? fixed_params : num_params;

    for (size_t i = 0; i < extract_count; i++) {
        Value* is_null = ctx_.builder().CreateICmpEQ(current, ConstantInt::get(ctx_.int64Type(), 0));

        Function* current_func = ctx_.builder().GetInsertBlock()->getParent();
        BasicBlock* has_elem = BasicBlock::Create(ctx_.context(), "apply_has_elem", current_func);
        BasicBlock* no_elem = BasicBlock::Create(ctx_.context(), "apply_no_elem", current_func);
        BasicBlock* continue_block = BasicBlock::Create(ctx_.context(), "apply_continue", current_func);

        ctx_.builder().CreateCondBr(is_null, no_elem, has_elem);

        // No element: use null as default
        ctx_.builder().SetInsertPoint(no_elem);
        Value* default_val = tagged_.packNull();
        ctx_.builder().CreateBr(continue_block);

        // Has element: extract it
        ctx_.builder().SetInsertPoint(has_elem);
        Value* cons_ptr = ctx_.builder().CreateIntToPtr(current, ctx_.ptrType());
        Value* elem = extractConsCarAsTaggedValue(cons_ptr);
        Value* is_cdr = ConstantInt::get(ctx_.int1Type(), 1);
        Value* next = ctx_.builder().CreateCall(cons_get_ptr, {cons_ptr, is_cdr});
        BasicBlock* has_elem_exit = ctx_.builder().GetInsertBlock();
        ctx_.builder().CreateBr(continue_block);

        // Continue: use PHI to merge
        ctx_.builder().SetInsertPoint(continue_block);
        PHINode* arg_phi = ctx_.builder().CreatePHI(ctx_.taggedValueType(), 2, "apply_arg");
        arg_phi->addIncoming(default_val, no_elem);
        arg_phi->addIncoming(elem, has_elem_exit);

        PHINode* next_phi = ctx_.builder().CreatePHI(ctx_.int64Type(), 2, "apply_next");
        next_phi->addIncoming(ConstantInt::get(ctx_.int64Type(), 0), no_elem);
        next_phi->addIncoming(next, has_elem_exit);

        args.push_back(arg_phi);
        current = next_phi;
    }

    // For variadic functions, pass remaining list as rest parameter
    if (is_variadic) {
        // Pack as HEAP_PTR tagged value (or NULL if empty) - consolidated format
        Value* rest_tagged = tagged_.packHeapPtr(current);
        args.push_back(rest_tagged);
    }

    return ctx_.builder().CreateCall(func, args);
}

/**
 * @brief Generate code for `(apply proc list_int)` where `proc` is a tagged closure/function value
 *        whose arity is not known at compile time.
 *
 * First extracts up to MAX_APPLY_ARGS elements from @p list_int into an
 * entry-block array via a generated extraction loop, counting them as it
 * goes. Then branches on the tagged type of @p func_value:
 *  - CALLABLE (closure) path: unpacks the closure pointer, loads its
 *    function pointer and environment pointer. If get_builtin_arithmetic_callback_
 *    is available, first checks whether the wrapped function pointer is one
 *    of the builtin `+ - * /` implementations and, if so, redirects to
 *    applyArithmetic() (so variadic arithmetic wrapped in a closure still
 *    folds all list elements correctly) instead of falling through to the
 *    fixed-arity dispatch below. Otherwise loads the capture count (clamped
 *    to MAX_APPLY_CAPTURES) and computes a dispatch index encoding both
 *    (extracted arg count, capture count); a generated switch with one case
 *    per (arg_count, capture_count) pair builds the call's argument list
 *    (tagged args from the array, followed by *pointers* to each capture
 *    slot — matching the closure calling convention where capture
 *    parameters are passed by pointer) and calls the function pointer with
 *    a synthesized FunctionType for that exact signature.
 *  - Direct path (function pointer without a captured environment):
 *    similarly checks for wrapped builtin arithmetic first, then dispatches
 *    via a switch solely on argument count, calling with just the tagged
 *    argument values (no capture pointers).
 *
 * All paths (arithmetic shortcuts, per-arity closure cases, per-arity
 * direct cases, and the two switches' default cases returning tagged null)
 * are merged through a single PHI node.
 *
 * @param func_value Tagged closure or direct-function value to call.
 * @param list_int Raw (untagged) i64 pointer to the head cons cell of the argument list.
 * @return The call's tagged result, merged via PHINode across every
 *         dispatch path; a tagged null if the cons accessor callback is
 *         unavailable or the arity/capture combination falls outside the
 *         supported dispatch table.
 */
Value* CallApplyCodegen::applyClosure(Value* func_value, Value* list_int) {
    Function* current_func = ctx_.builder().GetInsertBlock()->getParent();
    Function* cons_get_ptr = getTaggedConsGetPtrFunc();
    if (!cons_get_ptr) return tagged_.packNull();

    // Allocate arrays in function entry for proper SSA
    IRBuilderBase::InsertPoint saved_ip = ctx_.builder().saveIP();
    BasicBlock& entry = current_func->getEntryBlock();
    ctx_.builder().SetInsertPoint(&entry, entry.begin());

    ArrayType* args_array_type = ArrayType::get(ctx_.taggedValueType(), MAX_APPLY_ARGS);
    Value* args_array = ctx_.builder().CreateAlloca(args_array_type, nullptr, "apply_args");
    ctx_.builder().restoreIP(saved_ip);
    ctx_.builder().CreateStore(Constant::getNullValue(args_array_type), args_array);


    // Extract arguments from list into array and count them
    BasicBlock* extract_loop = BasicBlock::Create(ctx_.context(), "apply_extract_loop", current_func);
    BasicBlock* extract_done = BasicBlock::Create(ctx_.context(), "apply_extract_done", current_func);

    BasicBlock* pre_loop_block = ctx_.builder().GetInsertBlock();

    Value* init_count = ConstantInt::get(ctx_.int64Type(), 0);
    ctx_.builder().CreateBr(extract_loop);

    ctx_.builder().SetInsertPoint(extract_loop);
    PHINode* count_phi = ctx_.builder().CreatePHI(ctx_.int64Type(), 2, "arg_count");
    PHINode* list_phi = ctx_.builder().CreatePHI(ctx_.int64Type(), 2, "list_ptr");
    count_phi->addIncoming(init_count, pre_loop_block);
    list_phi->addIncoming(list_int, pre_loop_block);

    // Check if list is null or max args reached
    Value* list_null = ctx_.builder().CreateICmpEQ(list_phi, ConstantInt::get(ctx_.int64Type(), 0));
    Value* max_reached = ctx_.builder().CreateICmpUGE(count_phi,
        ConstantInt::get(ctx_.int64Type(), MAX_APPLY_ARGS));
    Value* done_cond = ctx_.builder().CreateOr(list_null, max_reached);

    BasicBlock* extract_body = BasicBlock::Create(ctx_.context(), "apply_extract_body", current_func);
    ctx_.builder().CreateCondBr(done_cond, extract_done, extract_body);

    ctx_.builder().SetInsertPoint(extract_body);
    Value* cons_ptr = ctx_.builder().CreateIntToPtr(list_phi, ctx_.ptrType());
    Value* elem = extractConsCarAsTaggedValue(cons_ptr);

    // Store in array
    Value* idx_gep = ctx_.builder().CreateGEP(args_array_type, args_array,
        {ConstantInt::get(ctx_.int64Type(), 0), count_phi});
    ctx_.builder().CreateStore(elem, idx_gep);

    // Get next list element
    Value* is_cdr = ConstantInt::get(ctx_.int1Type(), 1);
    Value* next_list = ctx_.builder().CreateCall(cons_get_ptr, {cons_ptr, is_cdr});
    Value* next_count = ctx_.builder().CreateAdd(count_phi, ConstantInt::get(ctx_.int64Type(), 1));

    BasicBlock* loop_back_block = ctx_.builder().GetInsertBlock();
    ctx_.builder().CreateBr(extract_loop);

    count_phi->addIncoming(next_count, loop_back_block);
    list_phi->addIncoming(next_list, loop_back_block);

    // Done extracting - now call closure
    ctx_.builder().SetInsertPoint(extract_done);
    Value* final_count = count_phi;

    // Get closure info
    // Use getBaseType() to properly handle legacy types (CLOSURE_PTR=38, etc.)
    // DO NOT use 0x0F mask - 38 & 0x0F = 6 which is WRONG!
    // M1 CONSOLIDATION COMPLETE: All callable objects use CALLABLE type (9)
    // Legacy CLOSURE_PTR (38) is no longer used
    Value* type_tag = tagged_.getType(func_value);
    Value* base_type = tagged_.getBaseType(type_tag);
    Value* is_closure = ctx_.builder().CreateICmpEQ(base_type,
        ConstantInt::get(ctx_.int8Type(), ESHKOL_VALUE_CALLABLE));

    BasicBlock* closure_path = BasicBlock::Create(ctx_.context(), "apply_closure", current_func);
    BasicBlock* direct_path = BasicBlock::Create(ctx_.context(), "apply_direct", current_func);
    BasicBlock* merge_bb = BasicBlock::Create(ctx_.context(), "apply_merge", current_func);

    // Declare closure_results early so we can add arithmetic results
    std::vector<std::pair<BasicBlock*, Value*>> closure_results;

    ctx_.builder().CreateCondBr(is_closure, closure_path, direct_path);

    // CLOSURE PATH
    ctx_.builder().SetInsertPoint(closure_path);
    Value* closure_ptr_i64 = tagged_.unpackInt64(func_value);
    Value* closure_ptr = ctx_.builder().CreateIntToPtr(closure_ptr_i64, ctx_.ptrType());

    // Load func_ptr from closure
    Value* func_ptr_i64 = ctx_.builder().CreateLoad(ctx_.int64Type(), closure_ptr);
    Value* actual_func_ptr = ctx_.builder().CreateIntToPtr(func_ptr_i64, ctx_.ptrType());

    // VARIADIC ARITHMETIC FIX: Check if closure wraps a builtin arithmetic function
    // If so, use applyArithmetic to handle all arguments correctly
    if (get_builtin_arithmetic_callback_) {
        Function* builtin_add = get_builtin_arithmetic_callback_("+", callback_context_);
        Function* builtin_sub = get_builtin_arithmetic_callback_("-", callback_context_);
        Function* builtin_mul = get_builtin_arithmetic_callback_("*", callback_context_);
        Function* builtin_div = get_builtin_arithmetic_callback_("/", callback_context_);

        BasicBlock* closure_add_block = BasicBlock::Create(ctx_.context(), "closure_builtin_add", current_func);
        BasicBlock* closure_sub_check = BasicBlock::Create(ctx_.context(), "closure_sub_check", current_func);
        BasicBlock* closure_sub_block = BasicBlock::Create(ctx_.context(), "closure_builtin_sub", current_func);
        BasicBlock* closure_mul_check = BasicBlock::Create(ctx_.context(), "closure_mul_check", current_func);
        BasicBlock* closure_mul_block = BasicBlock::Create(ctx_.context(), "closure_builtin_mul", current_func);
        BasicBlock* closure_div_check = BasicBlock::Create(ctx_.context(), "closure_div_check", current_func);
        BasicBlock* closure_div_block = BasicBlock::Create(ctx_.context(), "closure_builtin_div", current_func);
        BasicBlock* closure_regular = BasicBlock::Create(ctx_.context(), "closure_regular", current_func);

        // Check for builtin +
        Value* is_closure_add = ctx_.builder().CreateICmpEQ(actual_func_ptr, builtin_add);
        ctx_.builder().CreateCondBr(is_closure_add, closure_add_block, closure_sub_check);

        // Add block
        ctx_.builder().SetInsertPoint(closure_add_block);
        Value* closure_add_result = applyArithmetic("+", list_int);
        ctx_.builder().CreateBr(merge_bb);
        closure_results.push_back({ctx_.builder().GetInsertBlock(), closure_add_result});

        // Check for builtin -
        ctx_.builder().SetInsertPoint(closure_sub_check);
        Value* is_closure_sub = ctx_.builder().CreateICmpEQ(actual_func_ptr, builtin_sub);
        ctx_.builder().CreateCondBr(is_closure_sub, closure_sub_block, closure_mul_check);

        ctx_.builder().SetInsertPoint(closure_sub_block);
        Value* closure_sub_result = applyArithmetic("-", list_int);
        ctx_.builder().CreateBr(merge_bb);
        closure_results.push_back({ctx_.builder().GetInsertBlock(), closure_sub_result});

        // Check for builtin *
        ctx_.builder().SetInsertPoint(closure_mul_check);
        Value* is_closure_mul = ctx_.builder().CreateICmpEQ(actual_func_ptr, builtin_mul);
        ctx_.builder().CreateCondBr(is_closure_mul, closure_mul_block, closure_div_check);

        ctx_.builder().SetInsertPoint(closure_mul_block);
        Value* closure_mul_result = applyArithmetic("*", list_int);
        ctx_.builder().CreateBr(merge_bb);
        closure_results.push_back({ctx_.builder().GetInsertBlock(), closure_mul_result});

        // Check for builtin /
        ctx_.builder().SetInsertPoint(closure_div_check);
        Value* is_closure_div = ctx_.builder().CreateICmpEQ(actual_func_ptr, builtin_div);
        ctx_.builder().CreateCondBr(is_closure_div, closure_div_block, closure_regular);

        ctx_.builder().SetInsertPoint(closure_div_block);
        Value* closure_div_result = applyArithmetic("/", list_int);
        ctx_.builder().CreateBr(merge_bb);
        closure_results.push_back({ctx_.builder().GetInsertBlock(), closure_div_result});

        // Continue with regular closure handling
        ctx_.builder().SetInsertPoint(closure_regular);
    }

    // SW-173: the ABI a closure is called with is the closure dispatcher's
    // decision, not apply's. A variadic closure's entry point takes its fixed
    // parameters followed by ONE REST LIST; a fixed-arity closure takes its
    // arguments spread into separate parameters. apply hands the extracted
    // elements to codegenClosureSpreadCall, which reads CLOSURE_FLAG_VARIADIC
    // and the fixed-parameter count off the closure header and conses slots
    // [fixed_params, count) into the rest list itself — so
    // `(apply vector (list 1 2 3))` and `(apply string-append '("a" "b" "c"))`
    // reach the variadic entry point with a proper list rather than with the
    // first element alone. Duplicating that decision here would be a second,
    // half-tested implementation of the closure ABI.
    Value* closure_result = closure_spread_callback_(func_value, args_array,
        final_count, MAX_APPLY_ARGS, callback_context_);
    ctx_.builder().CreateBr(merge_bb);
    closure_results.push_back({ctx_.builder().GetInsertBlock(), closure_result});

    // DIRECT PATH (lambda without captures)
    ctx_.builder().SetInsertPoint(direct_path);
    Value* direct_func_ptr_i64 = tagged_.unpackInt64(func_value);
    Value* direct_func_ptr = ctx_.builder().CreateIntToPtr(direct_func_ptr_i64, ctx_.ptrType());

    std::vector<std::pair<BasicBlock*, Value*>> direct_results;

    // VARIADIC ARITHMETIC FIX: Check if function is a builtin arithmetic function
    // If so, use applyArithmetic which properly handles variadic arguments
    if (get_builtin_arithmetic_callback_) {
        // Get the builtin arithmetic functions
        Function* builtin_add = get_builtin_arithmetic_callback_("+", callback_context_);
        Function* builtin_sub = get_builtin_arithmetic_callback_("-", callback_context_);
        Function* builtin_mul = get_builtin_arithmetic_callback_("*", callback_context_);
        Function* builtin_div = get_builtin_arithmetic_callback_("/", callback_context_);

        // Create blocks for arithmetic dispatch
        BasicBlock* add_block = BasicBlock::Create(ctx_.context(), "apply_builtin_add", current_func);
        BasicBlock* sub_block = BasicBlock::Create(ctx_.context(), "apply_builtin_sub", current_func);
        BasicBlock* mul_block = BasicBlock::Create(ctx_.context(), "apply_builtin_mul", current_func);
        BasicBlock* div_block = BasicBlock::Create(ctx_.context(), "apply_builtin_div", current_func);
        BasicBlock* regular_dispatch = BasicBlock::Create(ctx_.context(), "apply_regular_dispatch", current_func);

        // Check if function matches builtin +
        Value* is_add = ctx_.builder().CreateICmpEQ(direct_func_ptr, builtin_add);
        ctx_.builder().CreateCondBr(is_add, add_block, sub_block);

        // Add block - call applyArithmetic for +
        ctx_.builder().SetInsertPoint(add_block);
        Value* add_result = applyArithmetic("+", list_int);
        ctx_.builder().CreateBr(merge_bb);
        direct_results.push_back({ctx_.builder().GetInsertBlock(), add_result});

        // Sub block - check for -
        ctx_.builder().SetInsertPoint(sub_block);
        Value* is_sub = ctx_.builder().CreateICmpEQ(direct_func_ptr, builtin_sub);
        BasicBlock* sub_do = BasicBlock::Create(ctx_.context(), "apply_do_sub", current_func);
        ctx_.builder().CreateCondBr(is_sub, sub_do, mul_block);

        ctx_.builder().SetInsertPoint(sub_do);
        Value* sub_result = applyArithmetic("-", list_int);
        ctx_.builder().CreateBr(merge_bb);
        direct_results.push_back({ctx_.builder().GetInsertBlock(), sub_result});

        // Mul block - check for *
        ctx_.builder().SetInsertPoint(mul_block);
        Value* is_mul = ctx_.builder().CreateICmpEQ(direct_func_ptr, builtin_mul);
        BasicBlock* mul_do = BasicBlock::Create(ctx_.context(), "apply_do_mul", current_func);
        ctx_.builder().CreateCondBr(is_mul, mul_do, div_block);

        ctx_.builder().SetInsertPoint(mul_do);
        Value* mul_result = applyArithmetic("*", list_int);
        ctx_.builder().CreateBr(merge_bb);
        direct_results.push_back({ctx_.builder().GetInsertBlock(), mul_result});

        // Div block - check for /
        ctx_.builder().SetInsertPoint(div_block);
        Value* is_div = ctx_.builder().CreateICmpEQ(direct_func_ptr, builtin_div);
        BasicBlock* div_do = BasicBlock::Create(ctx_.context(), "apply_do_div", current_func);
        ctx_.builder().CreateCondBr(is_div, div_do, regular_dispatch);

        ctx_.builder().SetInsertPoint(div_do);
        Value* div_result = applyArithmetic("/", list_int);
        ctx_.builder().CreateBr(merge_bb);
        direct_results.push_back({ctx_.builder().GetInsertBlock(), div_result});

        // Continue with regular dispatch
        ctx_.builder().SetInsertPoint(regular_dispatch);
    }

    Value* direct_result = closure_spread_callback_(func_value, args_array,
        final_count, MAX_APPLY_ARGS, callback_context_);
    ctx_.builder().CreateBr(merge_bb);
    direct_results.push_back({ctx_.builder().GetInsertBlock(), direct_result});

    // Merge all results
    ctx_.builder().SetInsertPoint(merge_bb);
    PHINode* result_phi = ctx_.builder().CreatePHI(ctx_.taggedValueType(),
        closure_results.size() + direct_results.size(), "apply_result");
    for (auto& [bb, val] : closure_results) {
        result_phi->addIncoming(val, bb);
    }
    for (auto& [bb, val] : direct_results) {
        result_phi->addIncoming(val, bb);
    }

    return result_phi;
}

/**
 * @brief Call a tagged closure value with a fixed, pre-evaluated argument list.
 *
 * Uses the canonical callable dispatcher for all capture counts, parameter
 * procedures, and variadic signatures.
 */
Value* CallApplyCodegen::closureCall(Value* closure, const std::vector<Value*>& args) {
    if (!closure) {
        eshkol_error("closureCall: null closure value");
        return tagged_.packNull();
    }
    return closure_call_callback_(closure, args, "call-apply", callback_context_);
}

} // namespace eshkol

#endif // ESHKOL_LLVM_BACKEND_ENABLED
