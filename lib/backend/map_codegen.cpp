/*
 * Copyright (C) tsotchke
 *
 * SPDX-License-Identifier: MIT
 *
 * MapCodegen implementation
 */

#include <eshkol/backend/map_codegen.h>
#include <eshkol/backend/closure_capture_scope.h>
#include <eshkol/backend/static_callee_binding.h>
#include <eshkol/backend/llvm_compat.h>

#ifdef ESHKOL_LLVM_BACKEND_ENABLED

#include <eshkol/logger.h>
#include <llvm/IR/Argument.h>
#include <llvm/IR/Constants.h>
#include <llvm/IR/IRBuilder.h>
#include <llvm/IR/BasicBlock.h>
#include <llvm/IR/Instructions.h>

using namespace llvm;

namespace eshkol {

/**
 * @brief Test whether a value is a named-let / TCO loop-variable alloca.
 *
 * Returns true when @p v is an AllocaInst whose name ends in the "_tco"
 * suffix used for named-let / tail-call-optimized loop variables. codegenLambda
 * captures such allocas BY VALUE (its is_let_alloca gate excludes the "_tco"
 * suffix), so map's capture setup must load the value rather than pack the
 * alloca address — see bug-RR.
 *
 * @param v Candidate LLVM value (may be null or a non-alloca).
 * @return true if @p v is an alloca whose name ends in "_tco", false otherwise.
 */
// True if `v` is a named-let / TCO loop-variable alloca (named "<name>_tco").
// codegenLambda captures such allocas BY VALUE (its is_let_alloca gate excludes
// the "_tco" suffix), so map's capture setup must load the value rather than
// pack the alloca address — see bug-RR.
static bool isTcoLoopAlloca(Value* v) {
    AllocaInst* a = dyn_cast_or_null<AllocaInst>(v);
    if (!a) return false;
    std::string name = a->getName().str();
    return name.size() >= 4 && name.compare(name.size() - 4, 4, "_tco") == 0;
}

/**
 * @brief Construct a MapCodegen bound to the shared codegen context and tagged-value helper.
 *
 * @param ctx Shared LLVM codegen context (IR builder, module, common types).
 * @param tagged Tagged-value pack/unpack helper (packNull, packHeapPtr, packInt64, etc.).
 */
MapCodegen::MapCodegen(CodegenContext& ctx, TaggedValueCodegen& tagged)
    : ctx_(ctx), tagged_(tagged) {}

/**
 * @brief Fetch the runtime function used to read a cons cell's car/cdr pointer.
 *
 * Delegates to the host-supplied get_cons_get_ptr_callback_ (set via
 * setGetConsGetPtrCallback), since MapCodegen does not own cons-cell layout
 * knowledge directly.
 *
 * @return The LLVM Function for the cons "get pointer" accessor, or nullptr
 *         if no callback has been registered.
 */
Function* MapCodegen::getConsGetPtrFunc() {
    if (get_cons_get_ptr_callback_) {
        return get_cons_get_ptr_callback_(callback_context_);
    }
    return nullptr;
}

/**
 * @brief Fetch the runtime function used to write a cons cell's car/cdr pointer.
 *
 * Delegates to the host-supplied get_cons_set_ptr_callback_ (set via
 * setGetConsSetPtrCallback).
 *
 * @return The LLVM Function for the cons "set pointer" accessor, or nullptr
 *         if no callback has been registered.
 */
Function* MapCodegen::getConsSetPtrFunc() {
    if (get_cons_set_ptr_callback_) {
        return get_cons_set_ptr_callback_(callback_context_);
    }
    return nullptr;
}

/**
 * @brief Top-level codegen entry point for `(map proc list1 list2 ...)`.
 *
 * Resolves the procedure operand to a callable form and dispatches to the
 * appropriate lowering strategy, in priority order:
 *  1. If the procedure variable is statically known (via global_symbol_table_
 *     and nested_function_captures_) to hold a closure with captures, load
 *     the closure value and delegate to mapWithClosure().
 *  2. Otherwise try resolve_lambda_callback_ to obtain a direct llvm::Function*
 *     for the procedure (builtin/known-arity fast path).
 *  3. If that fails and the procedure operand is itself a function parameter,
 *     a nested call expression, or an arbitrary variable, evaluate it as an
 *     AST expression and treat the result as a runtime closure via
 *     mapWithClosure().
 *  4. If a concrete llvm::Function* was resolved: for exactly one list
 *     argument, evaluate it and call mapSingleList(); for two or more list
 *     arguments, evaluate each and call mapMultiList().
 *
 * Function-context push/pop callbacks (push_function_context_ /
 * pop_function_context_), when set, bracket the whole call to isolate
 * codegen state for nested map invocations.
 *
 * @param op The `map` call's AST operation node; variables[0] is the
 *           procedure operand and variables[1..] are the list operands.
 * @return Tagged-value result list (a proper Scheme list), or nullptr on
 *         codegen failure (e.g. too few arguments, unresolved procedure,
 *         missing required callback).
 */
llvm::Value* MapCodegen::requireListArgument(llvm::Value* list, const char* who) {
    if (!list) return list;
    // The iterators below treat a cursor that is not a cons as "finished", so
    // a non-list argument would make the whole call a silent no-op. One
    // runtime check per list argument refuses it instead, naming the
    // procedure, as the bytecode engine does.
    llvm::IRBuilder<>& b = ctx_.builder();
    llvm::Value* tagged = tagged_.ensureTagged(list);
    llvm::Value* slot = b.CreateAlloca(ctx_.taggedValueType(), nullptr, "iter_list_arg");
    b.CreateStore(tagged, slot);
    llvm::Module& mod = ctx_.module();
    llvm::Function* check = mod.getFunction("eshkol_require_list_argument");
    if (!check) {
        check = llvm::Function::Create(
            llvm::FunctionType::get(llvm::Type::getVoidTy(ctx_.context()),
                                    {ctx_.ptrType(), ctx_.ptrType()}, false),
            llvm::Function::ExternalLinkage, "eshkol_require_list_argument", &mod);
    }
    b.CreateCall(check, {slot, b.CreateGlobalString(who ? who : "iteration")});
    return list;
}

Value* MapCodegen::map(const eshkol_operations_t* op) {
    if (op->call_op.num_vars < 2) {
        eshkol_warn("map requires at least 2 arguments: procedure and list");
        return nullptr;
    }

    // Add function context isolation
    if (push_function_context_) {
        push_function_context_(callback_context_);
    }

    // Calculate required arity for builtin functions (number of lists)
    size_t num_lists = op->call_op.num_vars - 1;

    // CLOSURE FIX: Check if the variable contains a closure (CLOSURE_PTR)
    // If so, we need to use mapWithClosure to properly extract captured values
    //
    // SHADOWING GUARD (ESH-0070 class): this branch identifies the mapped
    // procedure from the GLOBAL <name>_func entry, so a function parameter or
    // local binding that shadows a same-named capturing top-level lambda
    // would be silently replaced by the global. If the name is bound to a
    // runtime value in the current function (Argument or local alloca), skip
    // the compile-time global-closure detection entirely — the parameter /
    // runtime-closure fallbacks below dispatch on the local value, which is
    // the binding lexical scope selects. resolveLambdaFunction applies the
    // same guard, so the two static paths agree.
    const bool proc_locally_shadowed =
        op->call_op.variables[0].type == ESHKOL_VAR &&
        op->call_op.variables[0].variable.id && current_function_ &&
        eshkol::staticCalleeHiddenByRuntimeBinding(
            symbol_table_, global_symbol_table_, *current_function_,
            op->call_op.variables[0].variable.id);

    if (!proc_locally_shadowed &&
        op->call_op.variables[0].type == ESHKOL_VAR && global_symbol_table_ && nested_function_captures_) {
        std::string var_name = op->call_op.variables[0].variable.id;

        // Check if this variable is known to hold a closure at compile time
        std::string func_key = var_name + "_func";
        auto func_it = global_symbol_table_->find(func_key);
        if (func_it != global_symbol_table_->end() && isa<Function>(func_it->second)) {
            Function* lambda_func = cast<Function>(func_it->second);
            std::string lambda_name = lambda_func->getName().str();
            auto captures_it = nested_function_captures_->find(lambda_name);
            if (captures_it != nested_function_captures_->end() && !captures_it->second.empty()) {
                eshkol_debug("Map: variable '%s' holds closure '%s' with %zu captures, using closure dispatch",
                            var_name.c_str(), lambda_name.c_str(), captures_it->second.size());

                // Load the closure value from the variable
                Value* var_value = nullptr;
                auto git = global_symbol_table_->find(var_name);
                if (git != global_symbol_table_->end()) {
                    var_value = git->second;
                } else if (symbol_table_) {
                    auto lit = symbol_table_->find(var_name);
                    if (lit != symbol_table_->end()) {
                        var_value = lit->second;
                    }
                }

                if (var_value) {
                    Value* loaded_val = nullptr;
                    if (isa<GlobalVariable>(var_value)) {
                        GlobalVariable* gv = cast<GlobalVariable>(var_value);
                        if (gv->getValueType() == ctx_.taggedValueType()) {
                            loaded_val = ctx_.builder().CreateLoad(ctx_.taggedValueType(), var_value);
                        }
                    } else if (isa<AllocaInst>(var_value)) {
                        AllocaInst* ai = cast<AllocaInst>(var_value);
                        if (ai->getAllocatedType() == ctx_.taggedValueType()) {
                            loaded_val = ctx_.builder().CreateLoad(ctx_.taggedValueType(), var_value);
                        }
                    }

                    if (loaded_val && codegen_ast_callback_) {
                        std::vector<Value*> lists;
                        for (uint64_t i = 1; i < op->call_op.num_vars; i++) {
                            Value* list = requireListArgument(codegen_ast_callback_(&op->call_op.variables[i], callback_context_), "map");
                            if (!list) {
                                if (pop_function_context_) pop_function_context_(callback_context_);
                                return nullptr;
                            }
                            lists.push_back(list);
                        }
                        if (lists.empty()) {
                            if (pop_function_context_) pop_function_context_(callback_context_);
                            return nullptr;
                        }
                        Value* result = mapWithClosureN(loaded_val, lists);
                        if (pop_function_context_) pop_function_context_(callback_context_);
                        return result;
                    }
                }
            }
        }
    }

    // SW-226: the static fast path calls the procedure's LLVM function with
    // one argument per list. It is sound only when the procedure is known to
    // take exactly that many; otherwise the call goes through the runtime
    // closure dispatcher, whose call protocol refuses a wrong count with the
    // catchable arity error (as on the VM) instead of miscompiling.
    auto mapThroughClosure = [&]() -> Value* {
        if (!codegen_ast_callback_) return nullptr;
        Value* closure_val = codegen_ast_callback_(&op->call_op.variables[0], callback_context_);
        if (!closure_val) return nullptr;
        if (closure_val->getType()->isPointerTy() && !isa<Function>(closure_val)) {
            closure_val = ctx_.builder().CreateLoad(ctx_.taggedValueType(), closure_val, "map_proc_value");
        }
        std::vector<Value*> lists;
        for (uint64_t i = 1; i < op->call_op.num_vars; i++) {
            Value* list = requireListArgument(codegen_ast_callback_(&op->call_op.variables[i], callback_context_), "map");
            if (!list) return nullptr;
            lists.push_back(list);
        }
        return lists.empty() ? nullptr : mapWithClosureN(closure_val, lists);
    };
    {
        const eshkol_ast_t& proc_ast = op->call_op.variables[0];
        if (proc_ast.type == ESHKOL_OP && proc_ast.operation.op == ESHKOL_LAMBDA_OP &&
            (proc_ast.operation.lambda_op.is_variadic ||
             proc_ast.operation.lambda_op.num_params != num_lists)) {
            Value* result = mapThroughClosure();
            if (pop_function_context_) pop_function_context_(callback_context_);
            return result;
        }
    }

    // Resolve the procedure function
    Value* proc = nullptr;
    Function* proc_func = nullptr;

    // Maps the lists with an already evaluated procedure value, through the
    // runtime closure dispatcher.
    auto mapWithProcedureValue = [&](Value* closure_val) -> Value* {
        if (!codegen_ast_callback_) return nullptr;
        std::vector<Value*> lists;
        for (uint64_t i = 1; i < op->call_op.num_vars; i++) {
            Value* list = requireListArgument(codegen_ast_callback_(&op->call_op.variables[i], callback_context_), "map");
            if (!list) return nullptr;
            lists.push_back(list);
        }
        return lists.empty() ? nullptr : mapWithClosureN(closure_val, lists);
    };

    const bool proc_is_inline_lambda =
        op->call_op.variables[0].type == ESHKOL_OP &&
        op->call_op.variables[0].operation.op == ESHKOL_LAMBDA_OP;
    // Capture arguments of an inline lambda called directly: the addresses of
    // its closure's capture slots (see below).
    std::vector<Value*> inline_lambda_captures;
    if (proc_is_inline_lambda && codegen_ast_callback_) {
        // An inline lambda is compiled once, here. One with no free variables
        // yields its function and is called directly. One that closes over
        // variables yields its closure value, whose environment holds the
        // captures. Its arity is already known to match (checked above), so
        // when the body takes its capture slots as parameters within the
        // closure-call slot count, the loop calls the body directly and
        // passes the slot addresses read from that closure -- the arguments
        // the closure-call protocol itself would pass, without the per-call
        // dispatch. Any other shape is entered through the protocol.
        Value* lambda_value = codegen_ast_callback_(&op->call_op.variables[0], callback_context_);
        if (!lambda_value) {
            eshkol_error("Failed to resolve procedure for map");
            if (pop_function_context_) pop_function_context_(callback_context_);
            return nullptr;
        }
        if (isa<Function>(lambda_value)) {
            proc = lambda_value;
        } else {
            if (lambda_value->getType()->isPointerTy()) {
                lambda_value = ctx_.builder().CreateLoad(ctx_.taggedValueType(), lambda_value,
                                                         "map_proc_value");
            }
            Function* body = nullptr;
            if (last_generated_lambda_name_ && !last_generated_lambda_name_->empty()) {
                body = ctx_.module().getFunction(*last_generated_lambda_name_);
            }
            if (body && lambda_value->getType() == ctx_.taggedValueType() &&
                closureBodyTakesSlotsDirectly(body, num_lists, ctx_.taggedValueType())) {
                Value* closure_ptr = ctx_.builder().CreateIntToPtr(
                    tagged_.unpackInt64(lambda_value), ctx_.ptrType(), "map_lambda_closure");
                inline_lambda_captures = emitClosureCaptureArguments(
                    ctx_.builder(), ctx_.taggedValueType(), closure_ptr, body, num_lists);
                proc = body;
            } else {
                Value* result = mapWithProcedureValue(lambda_value);
                if (pop_function_context_) pop_function_context_(callback_context_);
                return result;
            }
        }
    } else if (resolve_lambda_callback_) {
        proc = resolve_lambda_callback_(&op->call_op.variables[0], num_lists, callback_context_);
    }

    if (!proc) {
        // Try to get procedure as a function parameter (higher-order function support)
        // CLOSURE FIX: Function parameters are runtime closures, not raw function pointers.
        // We need to use mapWithClosure to properly handle the closure's environment.
        if (op->call_op.variables[0].type == ESHKOL_VAR && current_function_ && *current_function_) {
            std::string func_name = op->call_op.variables[0].variable.id;
            for (auto& arg : (*current_function_)->args()) {
                if (arg.getName() == func_name) {
                    // Function parameter is a tagged_value containing a CLOSURE_PTR
                    // Use mapWithClosure for proper closure dispatch
                    eshkol_debug("Map: function parameter '%s' detected, using closure dispatch",
                                func_name.c_str());
                    if (codegen_ast_callback_) {
                        std::vector<Value*> lists;
                        for (uint64_t i = 1; i < op->call_op.num_vars; i++) {
                            Value* list = requireListArgument(codegen_ast_callback_(&op->call_op.variables[i], callback_context_), "map");
                            if (!list) {
                                if (pop_function_context_) pop_function_context_(callback_context_);
                                return nullptr;
                            }
                            lists.push_back(list);
                        }
                        if (lists.empty()) {
                            if (pop_function_context_) pop_function_context_(callback_context_);
                            return nullptr;
                        }
                        // The Argument itself IS the closure value (tagged_value)
                        Value* result = mapWithClosureN(&arg, lists);
                        if (pop_function_context_) pop_function_context_(callback_context_);
                        return result;
                    }
                    break;
                }
            }
        }

        // Handle call expressions that return closures (e.g., (compose f g))
        if (!proc && op->call_op.variables[0].type == ESHKOL_OP &&
            op->call_op.variables[0].operation.op == ESHKOL_CALL_OP) {
            eshkol_debug("Map: evaluating closure expression as procedure");
            if (codegen_ast_callback_) {
                Value* closure_val = codegen_ast_callback_(&op->call_op.variables[0], callback_context_);
                if (closure_val) {
                    std::vector<Value*> lists;
                    for (uint64_t i = 1; i < op->call_op.num_vars; i++) {
                        Value* list = requireListArgument(codegen_ast_callback_(&op->call_op.variables[i], callback_context_), "map");
                        if (!list) {
                            if (pop_function_context_) pop_function_context_(callback_context_);
                            return nullptr;
                        }
                        lists.push_back(list);
                    }
                    if (lists.empty()) {
                        if (pop_function_context_) pop_function_context_(callback_context_);
                        return nullptr;
                    }
                    Value* result = mapWithClosureN(closure_val, lists);
                    if (pop_function_context_) pop_function_context_(callback_context_);
                    return result;
                }
            }
        }

        // RUNTIME CLOSURE FIX: If we couldn't resolve at compile-time,
        // try evaluating the variable - it might be a runtime closure
        // (e.g., add10 = (make-adder 10) returns a closure at runtime)
        if (!proc && op->call_op.variables[0].type == ESHKOL_VAR && codegen_ast_callback_) {
            eshkol_debug("Map: trying runtime closure evaluation for variable '%s'",
                        op->call_op.variables[0].variable.id);
            Value* var_val = codegen_ast_callback_(&op->call_op.variables[0], callback_context_);
            if (var_val) {
                std::vector<Value*> lists;
                for (uint64_t i = 1; i < op->call_op.num_vars; i++) {
                    Value* list = requireListArgument(codegen_ast_callback_(&op->call_op.variables[i], callback_context_), "map");
                    if (!list) {
                        if (pop_function_context_) pop_function_context_(callback_context_);
                        return nullptr;
                    }
                    lists.push_back(list);
                }
                if (lists.empty()) {
                    if (pop_function_context_) pop_function_context_(callback_context_);
                    return nullptr;
                }
                Value* result = mapWithClosureN(var_val, lists);
                if (pop_function_context_) pop_function_context_(callback_context_);
                return result;
            }
        }

        if (!proc) {
            eshkol_error("Failed to resolve procedure for map");
            if (pop_function_context_) pop_function_context_(callback_context_);
            return nullptr;
        }
    } else {
        proc_func = dyn_cast<Function>(proc);
    }

    if (!proc_func) {
        eshkol_error("map procedure must be a function");
        if (pop_function_context_) pop_function_context_(callback_context_);
        return nullptr;
    }

    // SW-226, named procedures: count the parameters the procedure declares
    // (its LLVM parameters minus capture pointers and the indirect-call slot).
    if (op->call_op.variables[0].type == ESHKOL_VAR &&
        !proc_func->getName().starts_with("indirect_call_")) {
        size_t declared = 0;
        for (const Argument& arg : proc_func->args()) {
            StringRef n = arg.getName();
            if (n.starts_with("captured_") || n.ends_with("_cap")) continue;
            if (arg.getType() != ctx_.taggedValueType()) continue;
            declared++;
        }
        if (declared != num_lists) {
            Value* result = mapThroughClosure();
            if (pop_function_context_) pop_function_context_(callback_context_);
            return result;
        }
    }

    // A NAMED procedure that closes over variables: its captures are the
    // closure object's, read from its environment (closure_capture_scope.h).
    // Re-resolving the free variables by name at this call site finds
    // whatever those names mean HERE, which can be an argument of an
    // enclosing function or a binding that shadows the captured one.
    // Evaluated once, before the loop, so the slots dominate every iteration.
    std::vector<Value*> closure_captures;
    {
        const eshkol_ast_t& proc_ast = op->call_op.variables[0];
        size_t first_capture = num_lists;
        bool indirect = proc_func->getName().starts_with("indirect_call_");
        if (!indirect && proc_ast.type == ESHKOL_VAR && codegen_ast_callback_ &&
            proc_func->getFunctionType()->getNumParams() > first_capture &&
            functionHasCaptureParameters(proc_func)) {
            std::string first_name = proc_func->getArg(first_capture)->getName().str();
            if (first_name.rfind("captured_", 0) == 0) first_name = first_name.substr(9);
            const std::string cell_key =
                proc_func->getName().str() + "_capture_" + first_name;
            // A local define keeps its captures in module-level cells instead.
            bool module_cells = global_symbol_table_ && global_symbol_table_->count(cell_key);
            if (!module_cells) {
                Value* v = codegen_ast_callback_(&proc_ast, callback_context_);
                if (v && v->getType()->isPointerTy() && !isa<Function>(v)) {
                    v = ctx_.builder().CreateLoad(ctx_.taggedValueType(), v, "map_proc_value");
                }
                if (v && v->getType() == ctx_.taggedValueType()) {
                    Value* closure_ptr = ctx_.builder().CreateIntToPtr(
                        tagged_.unpackInt64(v), ctx_.ptrType(), "map_proc_closure");
                    closure_captures = emitClosureCaptureArguments(
                        ctx_.builder(), ctx_.taggedValueType(), closure_ptr, proc_func,
                        first_capture);
                }
            }
        }
    }

    if (!inline_lambda_captures.empty()) {
        closure_captures = std::move(inline_lambda_captures);
    }

    // Single-list map: (map proc list)
    if (op->call_op.num_vars == 2) {
        if (!codegen_ast_callback_) {
            if (pop_function_context_) pop_function_context_(callback_context_);
            return nullptr;
        }
        Value* list = codegen_ast_callback_(&op->call_op.variables[1], callback_context_);
        if (!list) {
            if (pop_function_context_) pop_function_context_(callback_context_);
            return nullptr;
        }
        list = requireListArgument(list, "map");
        Value* result = mapSingleList(proc_func, list, closure_captures);
        if (pop_function_context_) pop_function_context_(callback_context_);
        return result;
    }

    // Multi-list map: (map proc list1 list2 ...)
    std::vector<Value*> lists;
    for (uint64_t i = 1; i < op->call_op.num_vars; i++) {
        if (codegen_ast_callback_) {
            Value* list = requireListArgument(codegen_ast_callback_(&op->call_op.variables[i], callback_context_), "map");
            if (list) {
                lists.push_back(list);
            }
        }
    }

    if (lists.empty()) {
        eshkol_error("map requires at least one list argument");
        if (pop_function_context_) pop_function_context_(callback_context_);
        return nullptr;
    }

    Value* result = mapMultiList(proc_func, lists, closure_captures);
    if (pop_function_context_) pop_function_context_(callback_context_);
    return result;
}

/**
 * @brief Generate a single-list map loop that applies a runtime closure to each element.
 *
 * Used when the mapped procedure is not a statically-resolvable
 * llvm::Function* but a runtime closure value (tagged CLOSURE_PTR) — e.g. a
 * function parameter, the result of `(compose f g)`, or a variable bound to
 * a closure produced at runtime by another call.
 *
 * Emits a manual linked-list walk: three int64 allocas track the growing
 * result list's head/tail cons-cell addresses and the current input cons
 * cell, with loop_condition/loop_body/loop_exit basic blocks. Each iteration
 * extracts car via extract_car_callback_, invokes the closure via
 * closure_call_callback_, allocates a new cons cell for the mapped value via
 * create_cons_callback_, and appends it to the result list by either setting
 * the head (first element) or patching the previous tail's cdr slot in place
 * (raw GEP at byte offset 16, past the 16-byte tagged_value car) with a
 * HEAP_PTR-tagged value. The input cursor advances by loading the cdr's
 * tagged_value and unpacking its pointer payload.
 *
 * On empty input, result_head stays 0; the exit block selects packNull()
 * instead of packHeapPtr(IntToPtr(0)) to avoid producing a "zombie null"
 * tagged value (see Bug R note in mapSingleList/mapMultiList).
 *
 * @param closure_val Tagged closure value (CLOSURE_PTR) to invoke per element.
 * @param list Input list, either a tagged_value or a raw int64 cons-cell pointer.
 * @return Tagged-value result list, or nullptr/packNull() on missing
 *         arguments, unexpected list type, or a missing required callback.
 */
Value* MapCodegen::mapWithClosure(Value* closure_val, Value* list) {
    if (!list) return nullptr;
    return mapWithClosureN(closure_val, {list});
}

Value* MapCodegen::mapWithClosureN(
    Value* closure_val,
    const std::vector<Value*>& lists) {
    if (!closure_val || lists.empty()) return nullptr;

    Function* current_func = ctx_.builder().GetInsertBlock()->getParent();
    Function* cons_get_ptr = getConsGetPtrFunc();
    if (!cons_get_ptr) return tagged_.packNull();

    eshkol_debug("Map with closure dispatch starting for %zu lists", lists.size());

    std::vector<Value*> list_ptrs;
    list_ptrs.reserve(lists.size());
    for (Value* list : lists) {
        if (list->getType() == ctx_.taggedValueType()) {
            list_ptrs.push_back(tagged_.unpackInt64(list));
        } else if (list->getType()->isIntegerTy(64)) {
            list_ptrs.push_back(list);
        } else {
            eshkol_error("mapWithClosure: list argument has unexpected type");
            return nullptr;
        }
    }

    // Initialize result list
    Value* result_head = ctx_.builder().CreateAlloca(ctx_.int64Type(), nullptr, "map_closure_result_head");
    Value* result_tail = ctx_.builder().CreateAlloca(ctx_.int64Type(), nullptr, "map_closure_result_tail");
    std::vector<Value*> current_inputs;
    current_inputs.reserve(list_ptrs.size());
    for (size_t i = 0; i < list_ptrs.size(); i++) {
        current_inputs.push_back(ctx_.builder().CreateAlloca(
            ctx_.int64Type(), nullptr, "map_closure_current"));
    }

    ctx_.builder().CreateStore(ConstantInt::get(ctx_.int64Type(), 0), result_head);
    ctx_.builder().CreateStore(ConstantInt::get(ctx_.int64Type(), 0), result_tail);
    for (size_t i = 0; i < list_ptrs.size(); i++) {
        ctx_.builder().CreateStore(list_ptrs[i], current_inputs[i]);
    }

    // Create loop blocks
    BasicBlock* loop_condition = BasicBlock::Create(ctx_.context(), "map_closure_loop_cond", current_func);
    BasicBlock* loop_body = BasicBlock::Create(ctx_.context(), "map_closure_loop_body", current_func);
    BasicBlock* loop_exit = BasicBlock::Create(ctx_.context(), "map_closure_loop_exit", current_func);

    ctx_.builder().CreateBr(loop_condition);

    // Loop condition
    ctx_.builder().SetInsertPoint(loop_condition);
    Value* all_non_null = ConstantInt::getTrue(ctx_.context());
    for (Value* current_input : current_inputs) {
        Value* current_val = ctx_.builder().CreateLoad(ctx_.int64Type(), current_input);
        all_non_null = ctx_.builder().CreateAnd(
            all_non_null,
            ctx_.builder().CreateICmpNE(current_val, ConstantInt::get(ctx_.int64Type(), 0)));
    }
    ctx_.builder().CreateCondBr(all_non_null, loop_body, loop_exit);

    // Loop body: apply closure and build result
    ctx_.builder().SetInsertPoint(loop_body);

    // Extract car as tagged_value
    std::vector<Value*> call_args;
    for (Value* current_input : current_inputs) {
        Value* current_val = ctx_.builder().CreateLoad(ctx_.int64Type(), current_input);
        if (!extract_car_callback_) {
            eshkol_error("mapWithClosure: extract_car_callback not set");
            return tagged_.packNull();
        }
        call_args.push_back(extract_car_callback_(current_val, callback_context_));
    }
    if (call_args.empty()) {
        eshkol_error("mapWithClosure: extract_car_callback not set");
        return tagged_.packNull();
    }

    // Call closure using runtime dispatch
    Value* mapped_val = nullptr;
    if (closure_call_callback_) {
        mapped_val = closure_call_callback_(closure_val, call_args, callback_context_);
    } else {
        eshkol_error("mapWithClosure: closure_call_callback not set");
        return tagged_.packNull();
    }

    // NORETURN SAFETY: If the closure call somehow terminated the block, bail out
    if (eshkol::llvm_compat::terminatorOrNull(ctx_.builder().GetInsertBlock())) {
        return tagged_.packNull();
    }

    // Allocate new cons cell
    Value* null_tagged = tagged_.packNull();
    Value* new_cons_int = nullptr;
    if (create_cons_callback_) {
        new_cons_int = create_cons_callback_(mapped_val, null_tagged, callback_context_);
    } else {
        eshkol_error("mapWithClosure: create_cons_callback not set");
        return tagged_.packNull();
    }

    // Add to result list
    Value* curr_head = ctx_.builder().CreateLoad(ctx_.int64Type(), result_head);
    Value* is_first = ctx_.builder().CreateICmpEQ(curr_head, ConstantInt::get(ctx_.int64Type(), 0));

    BasicBlock* set_head_bb = BasicBlock::Create(ctx_.context(), "map_closure_set_head", current_func);
    BasicBlock* append_bb = BasicBlock::Create(ctx_.context(), "map_closure_append", current_func);
    BasicBlock* continue_bb = BasicBlock::Create(ctx_.context(), "map_closure_continue", current_func);

    ctx_.builder().CreateCondBr(is_first, set_head_bb, append_bb);

    ctx_.builder().SetInsertPoint(set_head_bb);
    ctx_.builder().CreateStore(new_cons_int, result_head);
    ctx_.builder().CreateStore(new_cons_int, result_tail);
    ctx_.builder().CreateBr(continue_bb);

    ctx_.builder().SetInsertPoint(append_bb);
    // Update tail's cdr to point to new cons cell
    Value* tail_ptr = ctx_.builder().CreateLoad(ctx_.int64Type(), result_tail);
    Value* tail_cons = ctx_.builder().CreateIntToPtr(tail_ptr, ctx_.ptrType());
    // Tagged cons cell has: car (16 bytes) then cdr (16 bytes for tagged_value)
    Value* tail_cdr_ptr = ctx_.builder().CreateGEP(ctx_.int8Type(), tail_cons,
        ConstantInt::get(ctx_.int64Type(), 16));
    // Store new_cons as cdr (pack as HEAP_PTR - consolidated pointer format)
    Value* new_cons_as_ptr = ctx_.builder().CreateIntToPtr(new_cons_int, ctx_.ptrType());
    Value* new_cons_tagged = tagged_.packHeapPtr(new_cons_as_ptr);
    ctx_.builder().CreateStore(new_cons_tagged, tail_cdr_ptr);
    ctx_.builder().CreateStore(new_cons_int, result_tail);
    ctx_.builder().CreateBr(continue_bb);

    ctx_.builder().SetInsertPoint(continue_bb);

    // Move to next element
    for (Value* current_input : current_inputs) {
        Value* current_val_reload = ctx_.builder().CreateLoad(ctx_.int64Type(), current_input);
        Value* cons_ptr = ctx_.builder().CreateIntToPtr(current_val_reload, ctx_.ptrType());

        // Cdr is at offset 16 (after 16-byte tagged_value car)
        Value* cdr_addr = ctx_.builder().CreateGEP(ctx_.int8Type(), cons_ptr,
            ConstantInt::get(ctx_.int64Type(), 16));
        Value* cdr_tagged = ctx_.builder().CreateLoad(ctx_.taggedValueType(), cdr_addr);
        ctx_.builder().CreateStore(tagged_.unpackInt64(cdr_tagged), current_input);
    }
    ctx_.builder().CreateBr(loop_condition);

    // Loop exit: return result
    ctx_.builder().SetInsertPoint(loop_exit);
    Value* final_head = ctx_.builder().CreateLoad(ctx_.int64Type(), result_head);
    Value* is_empty = ctx_.builder().CreateICmpEQ(final_head, ConstantInt::get(ctx_.int64Type(), 0));
    Value* null_val = tagged_.packNull();
    Value* list_val = tagged_.packHeapPtr(
        ctx_.builder().CreateIntToPtr(final_head, ctx_.ptrType()));
    return ctx_.builder().CreateSelect(is_empty, null_val, list_val);
}

/**
 * @brief Append captured-variable arguments to a mapped lambda's call-argument list.
 *
 * Lambdas passed to map/for-each/filter may close over outer variables;
 * those captures are compiled as extra trailing parameters on proc_func
 * (named "captured_<var>"), and this function resolves each one to an
 * llvm::Value and pushes it onto @p args in parameter order, so the
 * generated call site supplies the full argument list.
 *
 * For each capture parameter beyond @p first_capture_idx, the storage is
 * looked up by the key "<lambda_name>_capture_<var>" (first in
 * global_symbol_table_, then symbol_table_), falling back to a plain
 * lookup of the bare variable name in symbol_table_ if the keyed lookup
 * misses. Once storage is found, one of several capture ABIs is applied:
 *  - TCO loop-variable allocas (name suffix "_tco", per isTcoLoopAlloca):
 *    loaded and copied into a fresh entry-block alloca, since codegenLambda
 *    captures these by value rather than by address (bug-RR).
 *  - AllocaInst / GlobalVariable / other non-Argument pointer storage:
 *    the storage address is pointer-to-int'd, packed as a boxed tagged
 *    int64, and stored into a fresh entry-block alloca whose address is
 *    passed — giving the callee a pointer it can dereference for
 *    mutable/by-reference capture semantics.
 *  - Non-pointer llvm::Argument storage: copied into a fresh temp alloca
 *    so it can be passed uniformly by address.
 *  - Anything else: passed through unchanged.
 * If no storage can be found at all, a null pointer constant is pushed and
 * a warning is logged (capture silently becomes unavailable to the callee).
 *
 * @param proc_func The lambda/procedure function whose trailing parameters
 *                  (beyond the mapped element(s)) are captured variables.
 * @param func_name The lambda's LLVM symbol name, used to derive the
 *                  "<lambda>_capture_<var>" lookup key.
 * @param first_capture_idx Index of the first capture parameter in
 *                  proc_func's parameter list (i.e. how many leading
 *                  parameters are the mapped element(s)/indirect-call slot).
 * @param args [in,out] Call-argument vector being assembled; captured
 *                  values are appended in parameter order.
 */
void MapCodegen::loadCapturedValues(
    Function* proc_func,
    const std::string& func_name,
    size_t first_capture_idx,
    std::vector<Value*>& args,
    const std::vector<Value*>& closure_captures
) {
    FunctionType* proc_type = proc_func->getFunctionType();
    size_t expected_params = proc_type->getNumParams();

    if (expected_params <= first_capture_idx) return;

    std::string lambda_name = func_name;
    size_t num_captures = expected_params - first_capture_idx;

    for (size_t i = 0; i < num_captures; i++) {
        // Get variable name from parameter
        std::string var_name;
        auto arg_it = proc_func->arg_begin();
        std::advance(arg_it, i + first_capture_idx);
        if (arg_it != proc_func->arg_end()) {
            var_name = arg_it->getName().str();
            if (var_name.find("captured_") == 0) {
                var_name = var_name.substr(9);
            }
        }

        // Slot addresses read from the procedure's own closure are its
        // captures; nothing is looked up by name for them.
        if (i < closure_captures.size()) {
            args.push_back(closure_captures[i]);
            continue;
        }

        // Construct capture storage key
        std::string capture_key = lambda_name + "_capture_" + var_name;

        // Try capture-specific storage
        Value* storage = nullptr;
        bool found = false;

        if (global_symbol_table_) {
            auto it = global_symbol_table_->find(capture_key);
            if (it != global_symbol_table_->end()) {
                storage = it->second;
                found = true;
            }
        }
        if (!found && symbol_table_) {
            auto it = symbol_table_->find(capture_key);
            if (it != symbol_table_->end()) {
                storage = it->second;
                found = true;
            }
        }

        if (found && storage) {
            // MUTABLE CAPTURE FIX: For let-bound allocas, arena pointers, or GlobalVariables:
            // 1. Pack the storage address as an int64 in a tagged_value
            // 2. Store in temp storage and pass pointer to temp storage
            bool needs_ptr_packing = isa<AllocaInst>(storage) || isa<GlobalVariable>(storage) ||
                (storage->getType()->isPointerTy() && !isa<Argument>(storage));

            if (isTcoLoopAlloca(storage)) {
                // bug-RR: TCO loop-var allocas (named "<v>_tco") are captured BY VALUE by
                // codegenLambda (its is_let_alloca gate excludes "_tco" → single-load body).
                // Pack the *value*, not the alloca address — otherwise the lambda returns
                // the pointer (garbage). Mirrors the value-capture convention exactly.
                Function* current_func = ctx_.builder().GetInsertBlock()->getParent();
                IRBuilder<> entry_builder(&current_func->getEntryBlock(), current_func->getEntryBlock().begin());
                AllocaInst* temp_alloca = entry_builder.CreateAlloca(ctx_.taggedValueType(), nullptr, var_name + "_capture_storage");
                Value* loaded = ctx_.builder().CreateLoad(ctx_.taggedValueType(), storage, var_name + "_val");
                ctx_.builder().CreateStore(loaded, temp_alloca);
                args.push_back(temp_alloca);
                eshkol_debug("Map: value-captured TCO loop var '%s' for lambda '%s'",
                            var_name.c_str(), lambda_name.c_str());
            } else if (needs_ptr_packing) {
                Function* current_func = ctx_.builder().GetInsertBlock()->getParent();
                IRBuilder<> entry_builder(&current_func->getEntryBlock(), current_func->getEntryBlock().begin());
                AllocaInst* temp_alloca = entry_builder.CreateAlloca(ctx_.taggedValueType(), nullptr, var_name + "_capture_storage");

                // Pack the storage address as an int64 in a tagged_value
                Value* ptr_as_int = ctx_.builder().CreatePtrToInt(storage, ctx_.int64Type());
                Value* packed_ptr = tagged_.packInt64(ptr_as_int, true);
                ctx_.builder().CreateStore(packed_ptr, temp_alloca);

                args.push_back(temp_alloca);
                eshkol_debug("Map: created pointer-passing storage for capture '%s' for lambda '%s'",
                            var_name.c_str(), lambda_name.c_str());
            } else if (isa<Argument>(storage) && !storage->getType()->isPointerTy()) {
                // Create temp alloca for this value parameter
                Function* current_func = ctx_.builder().GetInsertBlock()->getParent();
                IRBuilder<> entry_builder(&current_func->getEntryBlock(), current_func->getEntryBlock().begin());
                AllocaInst* temp_alloca = entry_builder.CreateAlloca(ctx_.taggedValueType(), nullptr, var_name + "_temp_storage");
                ctx_.builder().CreateStore(storage, temp_alloca);
                args.push_back(temp_alloca);
                eshkol_debug("Map: created temp storage for Argument capture '%s' for lambda '%s'",
                            var_name.c_str(), lambda_name.c_str());
            } else {
                args.push_back(storage);
            }
        } else {
            // Fall back to looking up the original variable name in current scope
            Value* var_storage = nullptr;
            if (symbol_table_) {
                auto var_it = symbol_table_->find(var_name);
                if (var_it != symbol_table_->end() && var_it->second) {
                    var_storage = var_it->second;
                }
            }

            // Scope rule (closure_capture_scope.h): a name can still map to an
            // argument or instruction of an ENCLOSING function while a nested
            // body is emitted. The current function reaches such a variable
            // only through its own capture pointer; without one, report the
            // variable instead of emitting IR that refers to another function.
            Function* scope_fn = ctx_.builder().GetInsertBlock()->getParent();
            if (var_storage && !valueUsableInFunction(var_storage, scope_fn)) {
                Value* own = currentFunctionCapturePointer(scope_fn, var_name);
                if (!own) {
                    eshkol_error("map: captured variable '%s' of '%s' resolved to a value of "
                                 "function '%s' while emitting '%s'; it is not reachable "
                                 "from the function being emitted",
                                 var_name.c_str(), lambda_name.c_str(),
                                 valueOwnerName(var_storage).c_str(),
                                 scope_fn->getName().str().c_str());
                    ctx_.markFatalCodegenError();
                    args.push_back(ConstantPointerNull::get(ctx_.ptrType()));
                    continue;
                }
                args.push_back(own);
                continue;
            }

            if (var_storage) {
                // MUTABLE CAPTURE FIX: For let-bound allocas, arena pointers, or GlobalVariables:
                // 1. Pack the storage address as an int64
                // 2. Wrap that in a tagged_value
                // 3. Store in temp storage
                // 4. Pass pointer to temp storage
                bool needs_ptr_packing = isa<AllocaInst>(var_storage) || isa<GlobalVariable>(var_storage) ||
                    (var_storage->getType()->isPointerTy() && !isa<Argument>(var_storage));

                if (isTcoLoopAlloca(var_storage)) {
                    // bug-RR: TCO loop-var alloca captured BY VALUE by codegenLambda — load
                    // the value, don't pack the address (see found-path above).
                    Function* current_func = ctx_.builder().GetInsertBlock()->getParent();
                    IRBuilder<> entry_builder(&current_func->getEntryBlock(), current_func->getEntryBlock().begin());
                    AllocaInst* temp_alloca = entry_builder.CreateAlloca(ctx_.taggedValueType(), nullptr, var_name + "_capture_storage");
                    Value* loaded = ctx_.builder().CreateLoad(ctx_.taggedValueType(), var_storage, var_name + "_val");
                    ctx_.builder().CreateStore(loaded, temp_alloca);
                    args.push_back(temp_alloca);
                    eshkol_debug("Map: value-captured TCO loop var '%s' for lambda '%s'",
                                var_name.c_str(), lambda_name.c_str());
                } else if (needs_ptr_packing) {
                    Function* current_func = ctx_.builder().GetInsertBlock()->getParent();
                    IRBuilder<> entry_builder(&current_func->getEntryBlock(), current_func->getEntryBlock().begin());
                    AllocaInst* temp_alloca = entry_builder.CreateAlloca(ctx_.taggedValueType(), nullptr, var_name + "_capture_storage");

                    // Pack the storage address as an int64 in a tagged_value
                    Value* ptr_as_int = ctx_.builder().CreatePtrToInt(var_storage, ctx_.int64Type());
                    Value* packed_ptr = tagged_.packInt64(ptr_as_int, true);  // Use boxed int representation
                    ctx_.builder().CreateStore(packed_ptr, temp_alloca);

                    args.push_back(temp_alloca);
                    eshkol_debug("Map: created pointer-passing storage for '%s' for lambda '%s'",
                                var_name.c_str(), lambda_name.c_str());
                } else if (isa<Argument>(var_storage) && !var_storage->getType()->isPointerTy()) {
                    // Create temp alloca for this value parameter
                    Function* current_func = ctx_.builder().GetInsertBlock()->getParent();
                    IRBuilder<> entry_builder(&current_func->getEntryBlock(), current_func->getEntryBlock().begin());
                    AllocaInst* temp_alloca = entry_builder.CreateAlloca(ctx_.taggedValueType(), nullptr, var_name + "_temp_storage");
                    ctx_.builder().CreateStore(var_storage, temp_alloca);
                    args.push_back(temp_alloca);
                    eshkol_debug("Map: created temp storage for Argument var '%s' for lambda '%s'",
                                var_name.c_str(), lambda_name.c_str());
                } else {
                    args.push_back(var_storage);
                    eshkol_debug("Map: resolved capture '%s' from current scope for lambda '%s'",
                                var_name.c_str(), lambda_name.c_str());
                }
            } else {
                // A capture with no storage is a compile error: the callee
                // would dereference whatever cell it was handed.
                eshkol_error("map: captured variable '%s' of '%s' is not reachable "
                             "from the function being emitted",
                             var_name.c_str(), lambda_name.c_str());
                ctx_.markFatalCodegenError();
                args.push_back(ConstantPointerNull::get(ctx_.ptrType()));
            }
        }
    }
}

/**
 * @brief Generate a single-list `(map proc list)` loop for a statically-resolved procedure.
 *
 * Walks the input cons-cell chain with a manual loop (loop_condition/
 * loop_body/loop_exit basic blocks) using int64 allocas for the growing
 * result list's head/tail pointers and the current input cursor. Per
 * iteration: extracts car via extract_car_callback_, builds the call
 * argument list (prefixing the indirect-call function argument if
 * func_name starts with "indirect_call_", then the car, then any captured
 * variables via loadCapturedValues()), and calls proc_func directly —
 * unless func_name carries a REPL hot-reload `__rv<N>` version suffix, in
 * which case the call is redirected through a `__repl_fwd_<name>` global
 * function-pointer slot so the loop always invokes the latest redefinition
 * (per R7RS 4.1.4 free-reference semantics in the REPL).
 *
 * The call's result is boxed into a new cons cell via create_cons_callback_
 * and appended to the result list — either as the new head, or by patching
 * the previous tail's cdr through cons_set_ptr — while the input cursor
 * advances by calling cons_get_ptr for the cdr.
 *
 * On empty input the result_head alloca is still 0; the exit block selects
 * packNull() instead of packHeapPtr(IntToPtr(0)) (Bug R, 2026-04-23) so the
 * returned tagged value's type tag doesn't disagree with its NULL data,
 * which would otherwise crash downstream type predicates on a NULL-8 read.
 *
 * @param proc_func The resolved procedure to apply to each element.
 * @param list Input list, either a tagged_value or a raw int64 cons-cell pointer.
 * @return Tagged-value result list, or nullptr/packNull() on missing
 *         arguments, unexpected list type, or a missing required callback
 *         (cons_get_ptr/cons_set_ptr/create_cons_callback_/extract_car_callback_).
 */
Value* MapCodegen::mapSingleList(Function* proc_func, Value* list,
                                 const std::vector<Value*>& closure_captures) {
    if (!proc_func || !list) return nullptr;

    Function* current_func = ctx_.builder().GetInsertBlock()->getParent();
    Function* cons_get_ptr = getConsGetPtrFunc();
    Function* cons_set_ptr = getConsSetPtrFunc();
    if (!cons_get_ptr || !cons_set_ptr) return tagged_.packNull();

    eshkol_debug("Single-list map starting - no arena scoping to prevent memory corruption");

    // Handle tagged_value input
    Value* list_ptr;
    if (list->getType() == ctx_.taggedValueType()) {
        list_ptr = tagged_.unpackInt64(list);
    } else if (list->getType()->isIntegerTy(64)) {
        list_ptr = list;
    } else {
        eshkol_error("Map: list argument has unexpected type");
        return nullptr;
    }

    // Initialize result list
    Value* result_head = ctx_.builder().CreateAlloca(ctx_.int64Type(), nullptr, "map_result_head");
    Value* result_tail = ctx_.builder().CreateAlloca(ctx_.int64Type(), nullptr, "map_result_tail");
    Value* current_input = ctx_.builder().CreateAlloca(ctx_.int64Type(), nullptr, "map_current");

    ctx_.builder().CreateStore(ConstantInt::get(ctx_.int64Type(), 0), result_head);
    ctx_.builder().CreateStore(ConstantInt::get(ctx_.int64Type(), 0), result_tail);
    ctx_.builder().CreateStore(list_ptr, current_input);

    // Create loop blocks
    BasicBlock* loop_condition = BasicBlock::Create(ctx_.context(), "map_loop_cond", current_func);
    BasicBlock* loop_body = BasicBlock::Create(ctx_.context(), "map_loop_body", current_func);
    BasicBlock* loop_exit = BasicBlock::Create(ctx_.context(), "map_loop_exit", current_func);

    ctx_.builder().CreateBr(loop_condition);

    // Loop condition
    ctx_.builder().SetInsertPoint(loop_condition);
    Value* current_val = ctx_.builder().CreateLoad(ctx_.int64Type(), current_input);
    Value* is_not_null = ctx_.builder().CreateICmpNE(current_val, ConstantInt::get(ctx_.int64Type(), 0));
    ctx_.builder().CreateCondBr(is_not_null, loop_body, loop_exit);

    // Loop body
    ctx_.builder().SetInsertPoint(loop_body);

    // Extract car as tagged_value
    Value* car_tagged = nullptr;
    if (extract_car_callback_) {
        car_tagged = extract_car_callback_(current_val, callback_context_);
    } else {
        eshkol_error("mapSingleList: extract_car_callback not set");
        return tagged_.packNull();
    }

    // Build procedure arguments
    std::vector<Value*> proc_args;
    std::string func_name = proc_func->getName().str();

    // Check for indirect call wrapper
    bool is_indirect_call = func_name.find("indirect_call_") == 0;
    if (is_indirect_call && symbol_table_) {
        auto indirect_it = symbol_table_->find("__indirect_func_arg__");
        if (indirect_it != symbol_table_->end() && indirect_it->second) {
            proc_args.push_back(indirect_it->second);
        } else {
            eshkol_error("Map: indirect call wrapper missing function argument");
            return nullptr;
        }
    }

    proc_args.push_back(car_tagged);

    // Load captured values
    size_t first_capture_idx = is_indirect_call ? 2 : 1;
    loadCapturedValues(proc_func, func_name, first_capture_idx, proc_args,
                       is_indirect_call ? std::vector<Value*>{} : closure_captures);

    // REPL HOT RELOAD: when the procedure is a top-level user function in REPL
    // mode, its LLVM symbol carries a `__rv<N>` version suffix. Calling that
    // versioned symbol directly bakes the snapshot into the loop, so a future
    // (define (sq x) ...) redefinition would not affect this loop. Instead,
    // dispatch through the host-owned __repl_fwd_<unversioned> slot at every
    // iteration so the call always resolves to the latest definition — which
    // is what R7RS section 4.1.4 requires for free top-level references in
    // closure bodies.
    Value* proc_result = nullptr;
    {
        std::string user_name;
        auto rv_pos = func_name.rfind("__rv");
        if (rv_pos != std::string::npos && rv_pos > 0) {
            bool digits_only = true;
            for (size_t i = rv_pos + 4; i < func_name.size(); i++) {
                if (func_name[i] < '0' || func_name[i] > '9') { digits_only = false; break; }
            }
            if (digits_only && rv_pos + 4 < func_name.size()) {
                user_name = func_name.substr(0, rv_pos);
            }
        }
        if (!user_name.empty()) {
            std::string slot_name = std::string("__repl_fwd_") + user_name;
            auto& mod = ctx_.module();
            GlobalVariable* slot = mod.getNamedGlobal(slot_name);
            if (!slot) {
                slot = new GlobalVariable(
                    mod,
                    ctx_.ptrType(),
                    false,
                    GlobalValue::ExternalLinkage,
                    nullptr,
                    slot_name
                );
            }
            Value* loaded_fp = ctx_.builder().CreateLoad(ctx_.ptrType(), slot, user_name + "_dyn_fp");
            proc_result = ctx_.builder().CreateCall(
                proc_func->getFunctionType(), loaded_fp, proc_args);
        } else {
            proc_result = ctx_.builder().CreateCall(proc_func, proc_args);
        }
    }

    // Create new cons cell for result
    Value* cdr_null_tagged = tagged_.packNull();
    Value* new_result_cons = nullptr;
    if (create_cons_callback_) {
        new_result_cons = create_cons_callback_(proc_result, cdr_null_tagged, callback_context_);
    } else {
        eshkol_error("mapSingleList: create_cons_callback not set");
        return tagged_.packNull();
    }

    // Update result list
    Value* head_val = ctx_.builder().CreateLoad(ctx_.int64Type(), result_head);
    Value* head_is_empty = ctx_.builder().CreateICmpEQ(head_val, ConstantInt::get(ctx_.int64Type(), 0));

    BasicBlock* set_head = BasicBlock::Create(ctx_.context(), "map_set_head", current_func);
    BasicBlock* update_tail = BasicBlock::Create(ctx_.context(), "map_update_tail", current_func);
    BasicBlock* continue_map = BasicBlock::Create(ctx_.context(), "map_continue", current_func);

    ctx_.builder().CreateCondBr(head_is_empty, set_head, update_tail);

    // Set head
    ctx_.builder().SetInsertPoint(set_head);
    ctx_.builder().CreateStore(new_result_cons, result_head);
    ctx_.builder().CreateStore(new_result_cons, result_tail);
    ctx_.builder().CreateBr(continue_map);

    // Update tail
    ctx_.builder().SetInsertPoint(update_tail);
    Value* tail_val = ctx_.builder().CreateLoad(ctx_.int64Type(), result_tail);
    Value* tail_cons_ptr = ctx_.builder().CreateIntToPtr(tail_val, ctx_.ptrType());

    Value* is_cdr_set = ConstantInt::get(ctx_.int1Type(), 1);
    Value* ptr_type = ConstantInt::get(ctx_.int8Type(), ESHKOL_VALUE_HEAP_PTR);
    ctx_.builder().CreateCall(cons_set_ptr, {tail_cons_ptr, is_cdr_set, new_result_cons, ptr_type});
    ctx_.builder().CreateStore(new_result_cons, result_tail);
    ctx_.builder().CreateBr(continue_map);

    // Continue: move to next input element
    ctx_.builder().SetInsertPoint(continue_map);
    Value* input_cons_ptr = ctx_.builder().CreateIntToPtr(current_val, ctx_.ptrType());
    Value* is_cdr_get = ConstantInt::get(ctx_.int1Type(), 1);
    Value* input_cdr = ctx_.builder().CreateCall(cons_get_ptr, {input_cons_ptr, is_cdr_get});
    ctx_.builder().CreateStore(input_cdr, current_input);
    ctx_.builder().CreateBr(loop_condition);

    // Loop exit
    ctx_.builder().SetInsertPoint(loop_exit);
    Value* final_result = ctx_.builder().CreateLoad(ctx_.int64Type(), result_head);

    eshkol_debug("Single-list map completed - cons cells remain persistent in arena memory");

    /* Bug R (2026-04-23): on empty input, result_head is still 0.
     * Returning packHeapPtr(IntToPtr(0)) produces a tagged value that
     * CLAIMS to be HEAP_PTR but with data=0 — a "zombie null". Downstream
     * predicates like string?/symbol?/vector? then take the HEAP_PTR
     * branch, dereference NULL-8 (object header at ptr-8) and SIGSEGV.
     * Match the mapWithClosure pattern: select packNull() when empty so
     * the type tag agrees with the actual NULL-ness of the data. */
    Value* is_empty = ctx_.builder().CreateICmpEQ(final_result,
        ConstantInt::get(ctx_.int64Type(), 0));
    Value* null_val = tagged_.packNull();
    Value* list_val = tagged_.packHeapPtr(
        ctx_.builder().CreateIntToPtr(final_result, ctx_.ptrType()));
    return ctx_.builder().CreateSelect(is_empty, null_val, list_val);
}

/**
 * @brief Generate a multi-list `(map proc list1 list2 ...)` loop for a statically-resolved procedure.
 *
 * Like mapSingleList() but walks N input lists in lockstep: one int64
 * current-pointer alloca per list, and a loop condition that AND-reduces
 * "not null" across all of them so iteration stops as soon as the shortest
 * input list is exhausted (R7RS map semantics for unequal-length lists).
 *
 * Per iteration: extracts car from every list via extract_car_callback_ (in
 * list order) to build the base call arguments, appends any captured
 * variables via loadCapturedValues() (using lists.size() as the first
 * capture index, since that many leading parameters are the mapped
 * elements), and calls proc_func directly — unless func_name carries a
 * REPL hot-reload `__rv<N>` suffix, in which case the call is redirected
 * through a `__repl_fwd_<name>` global function-pointer slot (see
 * mapSingleList for the rationale). The call result is boxed into a new
 * cons cell via create_cons_callback_ and appended to the result list
 * (new head, or patched onto the previous tail via cons_set_ptr), and every
 * list's current pointer is then advanced via cons_get_ptr.
 *
 * On empty/exhausted input the result_head alloca is still 0; the exit
 * block selects packNull() instead of packHeapPtr(IntToPtr(0)) — the same
 * zombie-null fix as mapSingleList (Bug R, 2026-04-23).
 *
 * @param proc_func The resolved procedure to apply across corresponding elements.
 * @param lists Input lists (each a tagged_value or raw int64 cons-cell
 *              pointer); iteration length is the shortest list's length.
 * @return Tagged-value result list, or nullptr/packNull() on missing
 *         arguments, unexpected list type, or a missing required callback
 *         (cons_get_ptr/cons_set_ptr/create_cons_callback_/extract_car_callback_).
 */
Value* MapCodegen::mapMultiList(Function* proc_func, const std::vector<Value*>& lists,
                                const std::vector<Value*>& closure_captures) {
    if (!proc_func || lists.empty()) return nullptr;

    Function* current_func = ctx_.builder().GetInsertBlock()->getParent();
    Function* cons_get_ptr = getConsGetPtrFunc();
    Function* cons_set_ptr = getConsSetPtrFunc();
    if (!cons_get_ptr || !cons_set_ptr) return tagged_.packNull();

    eshkol_debug("Map operation starting - no arena scoping to prevent memory corruption");

    // Initialize result list
    Value* result_head = ctx_.builder().CreateAlloca(ctx_.int64Type(), nullptr, "multimap_result_head");
    Value* result_tail = ctx_.builder().CreateAlloca(ctx_.int64Type(), nullptr, "multimap_result_tail");

    ctx_.builder().CreateStore(ConstantInt::get(ctx_.int64Type(), 0), result_head);
    ctx_.builder().CreateStore(ConstantInt::get(ctx_.int64Type(), 0), result_tail);

    // Initialize current pointers for each input list
    std::vector<Value*> current_ptrs;
    for (size_t i = 0; i < lists.size(); i++) {
        Value* list_ptr;
        if (lists[i]->getType() == ctx_.taggedValueType()) {
            list_ptr = tagged_.unpackInt64(lists[i]);
        } else if (lists[i]->getType()->isIntegerTy(64)) {
            list_ptr = lists[i];
        } else {
            eshkol_error("MultiMap: list %zu has unexpected type", i);
            return nullptr;
        }

        Value* current_ptr = ctx_.builder().CreateAlloca(ctx_.int64Type(), nullptr,
            ("multimap_current_" + std::to_string(i)).c_str());
        ctx_.builder().CreateStore(list_ptr, current_ptr);
        current_ptrs.push_back(current_ptr);
    }

    // Create loop blocks
    BasicBlock* loop_condition = BasicBlock::Create(ctx_.context(), "multimap_loop_cond", current_func);
    BasicBlock* loop_body = BasicBlock::Create(ctx_.context(), "multimap_loop_body", current_func);
    BasicBlock* loop_exit = BasicBlock::Create(ctx_.context(), "multimap_loop_exit", current_func);

    ctx_.builder().CreateBr(loop_condition);

    // Loop condition: check if ALL lists still have elements
    ctx_.builder().SetInsertPoint(loop_condition);
    Value* all_not_null = ConstantInt::get(ctx_.int1Type(), 1);

    for (size_t i = 0; i < current_ptrs.size(); i++) {
        Value* current_val = ctx_.builder().CreateLoad(ctx_.int64Type(), current_ptrs[i]);
        Value* is_not_null = ctx_.builder().CreateICmpNE(current_val, ConstantInt::get(ctx_.int64Type(), 0));
        all_not_null = ctx_.builder().CreateAnd(all_not_null, is_not_null);
    }

    ctx_.builder().CreateCondBr(all_not_null, loop_body, loop_exit);

    // Loop body
    ctx_.builder().SetInsertPoint(loop_body);

    // Extract car from each list
    std::vector<Value*> proc_args;
    for (size_t i = 0; i < current_ptrs.size(); i++) {
        Value* current_val = ctx_.builder().CreateLoad(ctx_.int64Type(), current_ptrs[i]);
        Value* car_tagged = nullptr;
        if (extract_car_callback_) {
            car_tagged = extract_car_callback_(current_val, callback_context_);
        } else {
            eshkol_error("mapMultiList: extract_car_callback not set");
            return tagged_.packNull();
        }
        proc_args.push_back(car_tagged);
    }

    // Load captured values
    std::string func_name = proc_func->getName().str();
    loadCapturedValues(proc_func, func_name, lists.size(), proc_args, closure_captures);

    eshkol_debug("MultiMap: About to call %s function with %zu arguments",
                func_name.c_str(), proc_args.size());

    // REPL HOT RELOAD: see mapSingleList — version-suffixed user functions
    // dispatch through __repl_fwd_<unversioned> so the loop picks up the
    // latest definition on every iteration.
    Value* proc_result = nullptr;
    {
        std::string user_name;
        auto rv_pos = func_name.rfind("__rv");
        if (rv_pos != std::string::npos && rv_pos > 0) {
            bool digits_only = true;
            for (size_t i = rv_pos + 4; i < func_name.size(); i++) {
                if (func_name[i] < '0' || func_name[i] > '9') { digits_only = false; break; }
            }
            if (digits_only && rv_pos + 4 < func_name.size()) {
                user_name = func_name.substr(0, rv_pos);
            }
        }
        if (!user_name.empty()) {
            std::string slot_name = std::string("__repl_fwd_") + user_name;
            auto& mod = ctx_.module();
            GlobalVariable* slot = mod.getNamedGlobal(slot_name);
            if (!slot) {
                slot = new GlobalVariable(
                    mod,
                    ctx_.ptrType(),
                    false,
                    GlobalValue::ExternalLinkage,
                    nullptr,
                    slot_name
                );
            }
            Value* loaded_fp = ctx_.builder().CreateLoad(ctx_.ptrType(), slot, user_name + "_dyn_fp");
            proc_result = ctx_.builder().CreateCall(
                proc_func->getFunctionType(), loaded_fp, proc_args);
        } else {
            proc_result = ctx_.builder().CreateCall(proc_func, proc_args);
        }
    }

    // Create new cons cell for result
    Value* cdr_null_tagged = tagged_.packNull();
    Value* new_result_cons = nullptr;
    if (create_cons_callback_) {
        new_result_cons = create_cons_callback_(proc_result, cdr_null_tagged, callback_context_);
    } else {
        eshkol_error("mapMultiList: create_cons_callback not set");
        return tagged_.packNull();
    }

    // Update result list
    Value* head_val = ctx_.builder().CreateLoad(ctx_.int64Type(), result_head);
    Value* head_is_empty = ctx_.builder().CreateICmpEQ(head_val, ConstantInt::get(ctx_.int64Type(), 0));

    BasicBlock* set_head = BasicBlock::Create(ctx_.context(), "multimap_set_head", current_func);
    BasicBlock* update_tail = BasicBlock::Create(ctx_.context(), "multimap_update_tail", current_func);
    BasicBlock* continue_multimap = BasicBlock::Create(ctx_.context(), "multimap_continue", current_func);

    ctx_.builder().CreateCondBr(head_is_empty, set_head, update_tail);

    // Set head
    ctx_.builder().SetInsertPoint(set_head);
    ctx_.builder().CreateStore(new_result_cons, result_head);
    ctx_.builder().CreateStore(new_result_cons, result_tail);
    ctx_.builder().CreateBr(continue_multimap);

    // Update tail
    ctx_.builder().SetInsertPoint(update_tail);
    Value* tail_val = ctx_.builder().CreateLoad(ctx_.int64Type(), result_tail);
    Value* tail_cons_ptr = ctx_.builder().CreateIntToPtr(tail_val, ctx_.ptrType());

    Value* is_cdr_set = ConstantInt::get(ctx_.int1Type(), 1);
    Value* ptr_type = ConstantInt::get(ctx_.int8Type(), ESHKOL_VALUE_HEAP_PTR);
    ctx_.builder().CreateCall(cons_set_ptr, {tail_cons_ptr, is_cdr_set, new_result_cons, ptr_type});
    ctx_.builder().CreateStore(new_result_cons, result_tail);
    ctx_.builder().CreateBr(continue_multimap);

    // Continue: advance all list pointers
    ctx_.builder().SetInsertPoint(continue_multimap);
    for (size_t i = 0; i < current_ptrs.size(); i++) {
        Value* current_val = ctx_.builder().CreateLoad(ctx_.int64Type(), current_ptrs[i]);
        Value* cons_ptr = ctx_.builder().CreateIntToPtr(current_val, ctx_.ptrType());

        Value* is_cdr_get = ConstantInt::get(ctx_.int1Type(), 1);
        Value* cdr_val = ctx_.builder().CreateCall(cons_get_ptr, {cons_ptr, is_cdr_get});
        ctx_.builder().CreateStore(cdr_val, current_ptrs[i]);
    }

    ctx_.builder().CreateBr(loop_condition);

    // Loop exit
    ctx_.builder().SetInsertPoint(loop_exit);
    Value* final_result = ctx_.builder().CreateLoad(ctx_.int64Type(), result_head);

    eshkol_debug("Multi-list map completed - cons cells remain persistent in arena memory");

    /* Bug R (2026-04-23): same zombie-null fix as mapSingleList — see
     * the comment there. Empty input must return a true NULL tagged
     * value, not packHeapPtr(IntToPtr(0)). */
    Value* is_empty = ctx_.builder().CreateICmpEQ(final_result,
        ConstantInt::get(ctx_.int64Type(), 0));
    Value* null_val = tagged_.packNull();
    Value* list_val = tagged_.packHeapPtr(
        ctx_.builder().CreateIntToPtr(final_result, ctx_.ptrType()));
    return ctx_.builder().CreateSelect(is_empty, null_val, list_val);
}

} // namespace eshkol

#endif // ESHKOL_LLVM_BACKEND_ENABLED
