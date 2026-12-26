// Extracted modular LLVM codegen call-dispatch TU (zero behavior change).
#include "llvm_codegen_tu_prelude.h"

#ifdef ESHKOL_LLVM_BACKEND_ENABLED

static bool isLambdaName(const std::string& name) {
    if (name.find("_lambda_") != std::string::npos) return true;
    return name.rfind("lambda_", 0) == 0;
}

static std::string source_symbol_name(const std::string& name) {
    std::string cleaned = eshkol_syntax_source_name(name.c_str());
    if (!cleaned.starts_with("__")) return cleaned;
    const size_t separator = cleaned.find("__", 2);
    if (separator == std::string::npos || separator + 2 >= cleaned.size()) return cleaned;
    return cleaned.substr(separator + 2);
}

ContinuationTask<Value*> EshkolLLVMCodeGen::codegenCallTask(const eshkol_operations_t* op) {
        if (!op->call_op.func) {
            co_return nullptr;
        }

        // The shared ceiling on how many arguments one call may spell out.
        // Refused here, once, for every shape of call: the staging array, the
        // bytecode operands and the engines' argument counts are all sized in
        // sixteen bits, and a call above the ceiling would otherwise be
        // compiled into something no engine can describe.
        if (op->call_op.num_vars > (uint64_t)ESHKOL_MAX_CALL_ARGUMENTS) {
            eshkol_error_at(
                eshkol::llvm_codegen_detail::sourceFilepath().empty() ? nullptr : eshkol::llvm_codegen_detail::sourceFilepath().c_str(),
                current_source_line, current_source_column,
                eshkol::llvm_codegen_detail::sourceText().empty() ? nullptr : eshkol::llvm_codegen_detail::sourceText().c_str(),
                "A call takes at most %d arguments; this one passes %llu",
                ESHKOL_MAX_CALL_ARGUMENTS, (unsigned long long)op->call_op.num_vars);
            markFatalCodegenError();
            co_return nullptr;
        }

        // ((lambda (x) body) arg) — inline lambda head
        if (op->call_op.func->type == ESHKOL_OP &&
            op->call_op.func->operation.op == ESHKOL_LAMBDA_OP) {
            co_return codegenCallInlineLambda(op);
        }

        // ((f x) y) — head is itself a call
        if (op->call_op.func->type == ESHKOL_OP &&
            op->call_op.func->operation.op == ESHKOL_CALL_OP) {
            co_return codegenCallResultAsFunc(op);
        }

        // ((derivative f) x), ((and #t f) x), ((case k ((1) f)) x), ... —
        // any other operator expression. R7RS evaluates the operator position
        // like every other operand and applies the resulting value, so every
        // remaining operation head takes the one general path: evaluate it,
        // then call the value through the runtime closure dispatcher, which
        // raises a catchable condition when the value is not a procedure.
        if (op->call_op.func->type == ESHKOL_OP) {
            co_return codegenCallOperationResultAsFunc(op);
        }

        // A self-evaluating literal in operator position can never be a
        // procedure. Report it at the literal's source position; the usual
        // cause is a list written as data without a quote, e.g. an element
        // `(1 2 3)` inside `#(...)` or a shape `(2 2)` passed to `tensor`.
        if (op->call_op.func->type != ESHKOL_VAR || !op->call_op.func->variable.id) {
            eshkol::llvm_codegen_detail::codegenErrorAt(op->call_op.func,
                "Cannot call %s: the operator of a call must be a procedure "
                "(to write a list as data, quote it or build it with `list`)",
                describeLiteralOperator(op->call_op.func));
            markFatalCodegenError();
            co_return nullptr;
        }

        std::string func_name = op->call_op.func->variable.id;

        // A letrec sibling called in tail position: transfer, do not call.
        if (closure_tail_home_ && closure_tail_sites_.count(op)) {
            if (Value* transferred = emitClosureTailTransfer(op)) {
                co_return transferred;
            }
        }

        // Compiler-private calls to the separately compiled Eshkol runtime.
        // Identity, not source spelling or the caller's lexical environment,
        // selects these internal-ABI entry points.
        if (op->call_op.func->node_id == eshkol::frontend::incremental_state_gateway_node ||
            op->call_op.func->node_id == eshkol::frontend::incremental_check_gateway_node) {
            const bool state = op->call_op.func->node_id == eshkol::frontend::incremental_state_gateway_node;
            const unsigned arity = state ? 2 : 1;
            if (op->call_op.num_vars != arity) {
                eshkol::llvm_codegen_detail::codegenErrorAt(op->call_op.func, "invalid incremental runtime gateway");
                markFatalCodegenError(); co_return nullptr;
            }
            std::vector<Value*> arguments;
            for (unsigned i = 0; i < arity; ++i) {
                auto* value = co_await codegenASTTask(&op->call_op.variables[i]);
                if (!value) co_return nullptr;
                arguments.push_back(ensureTaggedValue(value));
            }
            auto* type = FunctionType::get(tagged_value_type, std::vector<Type*>(arity, tagged_value_type), false);
            const std::string runtime_name = state ? "__eshkol_compiler_incremental_state" : "__eshkol_compiler_incremental_check";
            if (auto* owner = module->getNamedValue(runtime_name)) {
                auto* function = dyn_cast<Function>(owner);
                if (!function || !function->hasFnAttribute("eshkol.compiler-runtime"))
                    owner->setName(runtime_name + "__source");
            }
            auto function = module->getOrInsertFunction(runtime_name, type);
            cast<Function>(function.getCallee())->addFnAttr("eshkol.compiler-runtime");
            co_return builder->CreateCall(function, arguments);
        }

        // Compiler graph extraction follows macro expansion and shared binding
        // resolution. No caller expression is evaluated before admission.
        if (op->call_op.func->node_id == eshkol::frontend::differentiation_gateway_node ||
            op->call_op.func->node_id == eshkol::frontend::differentiation_incremental_gateway_node) {
            if (op->call_op.num_vars < 2) {
                eshkol::llvm_codegen_detail::codegenErrorAt(op->call_op.func, "invalid differentiation compiler gateway");
                markFatalCodegenError(); co_return nullptr;
            }
            auto primitive = [&](const eshkol_ast_t& reference) {
                if (reference.type != ESHKOL_VAR || !reference.variable.id) return false;
                const std::string name = reference.variable.id;
                eshkol_binding_info_t info{};
                const auto id = eshkol_binding_id_for_node(reference.node_id);
                if (eshkol_binding_info(id, &info) && info.kind != ESHKOL_BINDING_BUILTIN) return false;
                // Some enclosing AST owners (e.g. guard) are intentionally not
                // walked by BindingResolver yet. Check the authoritative native
                // call scope too, using the same visible-name keys as codegenCall.
                if (symbol_table.count(name) || symbol_table.count(name + "_func") ||
                    global_symbol_table.count(name) || global_symbol_table.count(name + "_func")) return false;
                if (eshkol::llvm_codegen_detail::replModeEnabled()) {
                    std::lock_guard<std::mutex> lock(eshkol::llvm_codegen_detail::replMutex());
                    if (eshkol::llvm_codegen_detail::replUserFunctionNames().count(name) || eshkol::llvm_codegen_detail::replUserVariableNames().count(name)) return false;
                }
                return true;
            };
            for (uint64_t i = 2; i < op->call_op.num_vars; ++i) {
                if (!primitive(op->call_op.variables[i])) {
                    eshkol::llvm_codegen_detail::codegenErrorAt(&op->call_op.variables[i], "differentiation compiler helper '%s' is shadowed",
                                     op->call_op.variables[i].variable.id);
                    markFatalCodegenError(); co_return nullptr;
                }
            }
            try {
                const auto& function = op->call_op.variables[0];
                const auto graph = eshkol::frontend::DifferentiationGraph::build(function,
                    [&](const eshkol_ast_t& call) {
                        return call.operation.call_op.func && primitive(*call.operation.call_op.func);
                    });
                const auto source = op->call_op.func->node_id == eshkol::frontend::differentiation_gateway_node
                    ? graph.numeric_source() : eshkol::frontend::IncrementalizePass::source(graph);
                differentiation_asts_.push_back(std::make_unique<eshkol_ast_t>(
                    eshkol::frontend::parse_generated_differentiation(source,
                    eshkol::frontend::DifferentiationOrigin{function.node_id, function.source_file_id, function.line, function.column})));
                auto* wrapper = differentiation_asts_.back().get();
                if (wrapper->type == ESHKOL_INVALID) {
                    markFatalCodegenError(); co_return nullptr;
                }
                eshkol_ast_t call{};
                call.type = ESHKOL_OP; call.operation.op = ESHKOL_CALL_OP;
                call.operation.call_op.func = wrapper;
                call.operation.call_op.variables = &op->call_op.variables[1];
                call.operation.call_op.num_vars = 1;
                co_return (co_await codegenASTTask(&call));
            } catch (const eshkol::frontend::DifferentiationError& error) {
                eshkol_ast_t location{};
                location.node_id = error.origin.node_id; location.source_file_id = error.origin.file_id;
                location.line = error.origin.line; location.column = error.origin.column;
                eshkol::llvm_codegen_detail::codegenErrorAt(&location, "%s", error.what());
                markFatalCodegenError(); co_return nullptr;
            } catch (const std::exception& error) {
                eshkol::llvm_codegen_detail::codegenErrorAt(&op->call_op.variables[0], "scalar compiler pass failed: %s", error.what());
                markFatalCodegenError(); co_return nullptr;
            }
        }

        // Parser-private parameter helpers.  They are intentionally lowered
        // here instead of exposed as Scheme-library procedures: this keeps the
        // opaque eshkol_param_t handle inside the native object path while the
        // parser can still build ordinary dynamic-wind closures for unwind
        // safety.
        if (func_name == "__eshkol_parameter_convert") {
            if (op->call_op.num_vars != 2) {
                eshkol_error("internal parameter conversion requires a parameter and a value");
                co_return packNullToTaggedValue();
            }
            Value* parameter = ensureTaggedValue((co_await codegenASTTask(&op->call_op.variables[0])));
            if (eshkol::llvm_compat::terminatorOrNull(builder->GetInsertBlock())) co_return UndefValue::get(tagged_value_type);
            Value* value = ensureTaggedValue((co_await codegenASTTask(&op->call_op.variables[1])));
            if (eshkol::llvm_compat::terminatorOrNull(builder->GetInsertBlock())) co_return UndefValue::get(tagged_value_type);
            Value* parameter_bits = unpackInt64FromTaggedValue(parameter);
            Value* parameter_ptr = builder->CreateIntToPtr(parameter_bits, ptr_type,
                                                           "parameter_convert_handle");
            co_return codegenParameterConverterFor(parameter_ptr, value,
                                                "parameterize-converter");
        }
        if (func_name == "__eshkol_parameter_push") {
            if (op->call_op.num_vars != 2) {
                eshkol_error("internal parameter push requires a parameter and a converted value");
                co_return packNullToTaggedValue();
            }
            Value* parameter = ensureTaggedValue((co_await codegenASTTask(&op->call_op.variables[0])));
            if (eshkol::llvm_compat::terminatorOrNull(builder->GetInsertBlock())) co_return UndefValue::get(tagged_value_type);
            Value* value = ensureTaggedValue((co_await codegenASTTask(&op->call_op.variables[1])));
            if (eshkol::llvm_compat::terminatorOrNull(builder->GetInsertBlock())) co_return UndefValue::get(tagged_value_type);
            co_return codegenParameterPush(parameter, value);
        }
        if (func_name == "__eshkol_parameter_pop") {
            if (op->call_op.num_vars != 1) {
                eshkol_error("internal parameter pop requires a parameter");
                co_return packNullToTaggedValue();
            }
            Value* parameter = ensureTaggedValue((co_await codegenASTTask(&op->call_op.variables[0])));
            if (eshkol::llvm_compat::terminatorOrNull(builder->GetInsertBlock())) co_return UndefValue::get(tagged_value_type);
            co_return codegenParameterPop(parameter);
        }

        // TCO CHECK: If TCO is active and this is a self-recursive call, use tail call jump
        // Check the binding module's TCO context (set by letrec during lambda generation)
        if (binding_ && binding_->isTCOActive(func_name)) {
            auto& tco_ctx = binding_->getTCOContext();
            Value* tco_result = codegenTailCallFromContext(op, tco_ctx);
            if (tco_result) {
                co_return tco_result;  // Tail call generated as jump
            }
            // If codegenTailCall returns nullptr, fall through to normal call
        }

        // Local letrec/letrec* lambda bindings are represented by per-activation
        // closure cells. While generating the lambda body, a self-recursive call
        // cannot load that outer cell directly because it belongs to the parent
        // function. If TCO declined this call (for example a recursive call in
        // argument/non-tail position), call the current LLVM function directly
        // and forward any capture pointer parameters already passed to it.
        //
        // LE-23: this is sound ONLY while the function being emitted really is
        // the recursive binding's own function. The body of a local recursive
        // binding routinely creates NESTED lambdas -- `(for-each (lambda (x)
        // (dfs (+ c 1))) lst)`, a `map` callback, a lambda stashed in a vector
        // -- and those lambdas are emitted with the same TCO context still
        // naming `dfs`. Redirecting their `(dfs ...)` call to
        // `current_function` made the nested lambda call ITSELF: the recursive
        // binding's body never ran again, its loop variable never advanced, and
        // every such program diverged with "Stack overflow (recursion too
        // deep)" (the bytecode VM, which resolves the name properly, printed
        // the right answer). `owner_function` is what distinguishes the two
        // cases; when it does not match we fall through to the ordinary call
        // path, which resolves the loop procedure through function_table and
        // forwards its capture pointers (#224).
        if (binding_) {
            auto& recursive_ctx = binding_->getTCOContext();
            if (!recursive_ctx.func_name.empty() &&
                recursive_ctx.func_name == func_name &&
                current_function &&
                recursive_ctx.owner_function == current_function) {
                FunctionType* self_type = current_function->getFunctionType();
                uint64_t supplied_args = op->call_op.num_vars;
                unsigned leading_value_params = 0;
                for (unsigned i = 0; i < self_type->getNumParams(); i++) {
                    if (self_type->getParamType(i) != tagged_value_type) {
                        break;
                    }
                    leading_value_params++;
                }
                if (self_type->getReturnType() == tagged_value_type &&
                    self_type->getNumParams() >= supplied_args &&
                    supplied_args == leading_value_params) {
                    std::vector<Value*> self_args;
                    self_args.reserve(self_type->getNumParams());

                    for (uint64_t i = 0; i < supplied_args; i++) {
                        Value* arg = (co_await codegenASTTask(&op->call_op.variables[i]));
                        if (eshkol::llvm_compat::terminatorOrNull(builder->GetInsertBlock())) {
                            co_return UndefValue::get(tagged_value_type);
                        }
                        if (!arg) {
                            arg = packNullToTaggedValue();
                        }

                        Type* expected_type = self_type->getParamType((unsigned)i);
                        if (expected_type == tagged_value_type && arg->getType() != tagged_value_type) {
                            if (arg->getType()->isIntegerTy(64)) {
                                TypedValue tv = detectValueType(arg);
                                arg = typedValueToTaggedValue(tv);
                            } else if (arg->getType()->isDoubleTy()) {
                                arg = packDoubleToTaggedValue(arg);
                            } else if (arg->getType()->isPointerTy()) {
                                if (isa<Function>(arg)) {
                                    arg = packPtrToTaggedValue(arg, ESHKOL_VALUE_CALLABLE);
                                } else {
                                    arg = packPtrToTaggedValue(arg, ESHKOL_VALUE_HEAP_PTR);
                                }
                            } else {
                                TypedValue tv = detectValueType(arg);
                                arg = typedValueToTaggedValue(tv);
                            }
                        }
                        self_args.push_back(arg);
                    }

                    unsigned param_index = 0;
                    for (auto& self_arg : current_function->args()) {
                        if (param_index++ < supplied_args) {
                            continue;
                        }
                        if (self_args.size() >= self_type->getNumParams()) {
                            break;
                        }
                        self_args.push_back(&self_arg);
                    }

                    if (self_args.size() == self_type->getNumParams()) {
                        eshkol_debug("Local letrec self-call to %s via current function %s",
                                     func_name.c_str(),
                                     current_function->getName().str().c_str());
                        KnownCallableTarget target{self_type, current_function};
                        co_return codegenClosureCall(nullptr, self_args, func_name.c_str(),
                                                  true, nullptr, &target);
                    }
                }
            }
        }

        // USER-DEFINED FUNCTION SHADOWING: Check if this function name is user-defined
        // before checking builtins. User-defined functions should shadow builtins.
        // Check: symbol_table (for _func entries AND closure variables),
        //        global_symbol_table (for direct definitions)
        {
            std::string func_key = func_name + "_func";
            bool is_user_defined = false;

            // Check scoped key first (for nested functions)
            if (current_function) {
                std::string scoped_key = current_function->getName().str() + "." + func_key;
                if (symbol_table.find(scoped_key) != symbol_table.end()) {
                    is_user_defined = true;
                }
            }

            // Check unscoped _func key
            if (!is_user_defined && symbol_table.find(func_key) != symbol_table.end()) {
                is_user_defined = true;
            }

            // CLOSURE VARIABLE SHADOWING FIX: Also check for the variable name directly
            // (without _func suffix). This handles cases like (define outer (make-nested))
            // where 'outer' is a closure stored in a variable, not a direct function definition.
            // The closure should shadow any builtin function with the same name.
            if (!is_user_defined && symbol_table.find(func_name) != symbol_table.end()) {
                is_user_defined = true;
                eshkol_debug("Variable '%s' shadows builtin (found in symbol_table)", func_name.c_str());
            }

            // NOTE: Do NOT check function_table here! function_table contains both
            // user-defined functions AND C library functions (sin, cos, exp, etc.).
            // Checking function_table would incorrectly treat math functions as user-defined,
            // bypassing polymorphic dispatch (e.g., dual number support for autodiff).
            // Only check _func keys which are exclusively for user-defined functions.

            // Check global symbol table for _func key
            if (!is_user_defined && global_symbol_table.find(func_key) != global_symbol_table.end()) {
                is_user_defined = true;
            }

            // Check global symbol table for variable name (closure variable)
            if (!is_user_defined && global_symbol_table.find(func_name) != global_symbol_table.end()) {
                is_user_defined = true;
                eshkol_debug("Variable '%s' shadows builtin (found in global_symbol_table)", func_name.c_str());
            }

            // REPL CROSS-BATCH SHADOWING (Noesis residual audit v3 BUG C):
            // In REPL mode each `-e` expression compiles to its own module, so
            // a `(define (outer …))` made in batch 1 leaves no entry in this
            // batch's symbol_table or global_symbol_table — only in the
            // process-wide REPL function registry. Without consulting that
            // registry the next-batch call to `(outer …)` falls through into
            // the builtin dispatch table below and matches a hard-coded
            // `if (func_name == "outer") return codegenOuterProduct(op);`,
            // which then asserts arity 2 and rejects the user's 1-arg call
            // with "outer requires exactly 2 arguments". Promote any name
            // bound as a REPL user function to "user-defined" here so the
            // shadowing path is taken — matching the same-batch behaviour
            // and the user's intuition that their define wins over builtins.
            if (!is_user_defined && eshkol::llvm_codegen_detail::replModeEnabled()) {
                std::lock_guard<std::mutex> lock(eshkol::llvm_codegen_detail::replMutex());
                if (eshkol::llvm_codegen_detail::replUserFunctionNames().count(func_name) > 0) {
                    is_user_defined = true;
                    eshkol_debug("REPL user function '%s' shadows builtin", func_name.c_str());
                }
            }

            // If user-defined, skip all builtin checks and go directly to user function handling
            if (is_user_defined) {
                goto user_defined_function_call;
            }
        }

        // THE ARITY NUMBER COMES FROM ONE TABLE. THIS SITE ONLY SAYS WHERE
        // TO APPLY IT.
        //
        // PR-03 gave this dispatch a `fixed_arity` map so direct builtin
        // lowering would refuse a wrong-arity call the way the first-class
        // builtin closure and the VM preamble do: several unary predicates and
        // the comparison/collection fast paths indexed variables[0] with no
        // check at all. That map ALSO transcribed each builtin's arity — a
        // second, hand-maintained copy of a fact that already lives in
        // BUILTINS[] (lib/backend/eshkol_vm.c), which is what the VM enforces
        // and what scripts/gen_language_surface.py turns into the documented
        // language surface. Two copies of one number, kept in step by nothing
        // but vigilance.
        //
        // The numbers are gone. eshkol_builtin_min_arity() reads the same row
        // vm_builtin_arity_at_index() reads, with the same interpretation of
        // min_arity and the same -1 for a row that makes no claim, so the two
        // engines cannot disagree about how many arguments a builtin needs.
        // scripts/check_builtin_min_arity.py fails the build if a name listed
        // below stops being backed by that table.
        //
        // WHY THIS IS A NAMED SUBSET RATHER THAN EVERY BUILTIN. The table's
        // `arity` is the OPCODE'S OPERAND COUNT, not the caller's obligation,
        // and the VM's own refusal is scoped accordingly: a name the VM
        // compiler special-cases (`make-vector`, `round`, `string->utf8`) or
        // that the Scheme prelude rebinds (`append`) never reaches the raw op,
        // so the VM never applies the row to it. Applying the row to every
        // name here would refuse `(make-vector 3)`, `(substring s 1)` and
        // `(append)` on native — all legal, all accepted by the VM — i.e. it
        // would MANUFACTURE divergence rather than remove it. The subset is
        // exactly the builtins whose lowering has no arity guard of its own
        // and whose row is the public procedure. Widening it means giving the
        // table a real caller-minimum column first (tracked build item), not
        // deleting these lines.
        {
            // R7RS 6.2.6 makes the order predicates VARIADIC with a minimum of
            // two: `(<= 1 2 2 3 3)` is legal and codegenComparison lowers it as
            // the chain `(and (<= x1 x2) (<= x2 x3) …)`. Enforcing the operand
            // count as an exact arity made that lowering unreachable and
            // refused a documented-legal call at compile time. A minimum is a
            // different obligation from a fixed operand count.
            static const std::unordered_set<std::string> minimum_arity_builtins = {
                "<", ">", "<=", ">=", "=",
            };
            static const std::unordered_set<std::string> fixed_arity_builtins = {
                "bytevector-length", "bytevector-u8-ref",
                "bytevector-u8-set!", "bytevector?",
                "hash-values", "hash-keys",
                "hash-table-clear!", "hash-table-keys",
                "hash-table-values", "rational?",
                "number?", "integer?", "real?",
                "exact?", "inexact?",
                "boolean?", "char?", "string?",
                "symbol?", "pair?", "list?",
                "vector?", "procedure?", "null?",
                "finite?", "infinite?", "nan?",
                "zero?", "positive?", "negative?",
                "even?", "odd?", "not",
                // square's lowering reads operand 0 unguarded; with none it
                // answered 0 (p8 square::warity).
                "square",
            };
            const bool is_minimum = minimum_arity_builtins.count(func_name) != 0;
            const bool is_fixed = fixed_arity_builtins.count(func_name) != 0;
            if (is_minimum || is_fixed) {
                // Every name above has a BUILTINS[] row —
                // scripts/check_builtin_min_arity.py fails the build if one
                // stops having it, so a -1 here cannot go unnoticed. A
                // native-only builtin with no row (exact-integer?) guards
                // itself at its own lowering, with the same canonical wording.
                const int shared_arity = eshkol_builtin_min_arity(func_name.c_str());
                const long long got = (long long)op->call_op.num_vars;
                const bool too_short = shared_arity > 0 && got < (long long)shared_arity;
                const bool wrong_count =
                    is_fixed && shared_arity > 0 && got != (long long)shared_arity;
                if (too_short || wrong_count) {
                    // The canonical wording — the same sentence the VM
                    // compiler renders for the same refusal, from the same
                    // formatter in <eshkol/core/arity_contract.h>. The span is
                    // already published by
                    // CodegenContext::setCurrentSourceLocation().
                    eshkol_arity_error_named(func_name.c_str(), shared_arity, got);
                    markFatalCodegenError();
                    co_return nullptr;
                }
            }
        }

        // Freestanding profiles: integer operators are native machine arithmetic.
        if (const char* machine_op = freestandingMachineIntegerCall(func_name)) {
            TypedValue machine_result =
                (co_await codegenMachineIntegerOpTask(op, machine_op, func_name.c_str()));
            co_return machine_result.llvm_value ? typedValueToTaggedValue(machine_result) : nullptr;
        }

        // Handle arithmetic operations
        if (func_name == "+") co_return (co_await codegenArithmeticTask(op, "add"));
        if (func_name == "-") co_return (co_await codegenArithmeticTask(op, "sub"));
        if (func_name == "*") co_return (co_await codegenArithmeticTask(op, "mul"));
        if (func_name == "/") co_return (co_await codegenArithmeticTask(op, "div"));

        // O(1) table-driven comparison dispatch
        static const std::unordered_map<std::string_view, const char*> kComparisonDispatch = {
            {"<", "lt"}, {">", "gt"}, {"=", "eq"}, {"<=", "le"}, {">=", "ge"},
        };
        if (auto it = kComparisonDispatch.find(func_name); it != kComparisonDispatch.end()) {
            co_return codegenComparison(op, it->second);
        }

        // Scalar activations share the numeric dispatch with the tensor names.
        // In particular, a Taylor carrier must not be handed to the tensor
        // implementation, which only understands tensor layout.
        if (func_name == "relu") co_return codegenActivationFamily(op, *findActivation("relu"));
        if (func_name == "sigmoid") co_return codegenActivationFamily(op, *findActivation("sigmoid"));

        // Special-case 2-arg atan, atan2, polymorphic abs, and round
        if (func_name == "atan") {
            // R7RS: (atan y) is unary, (atan y x) calls atan2
            if (op->call_op.num_vars == 2) {
                co_return codegenBinaryMathFunction(op, "atan2");
            }
            co_return codegenMathFunction(op, "atan");
        }
        if (func_name == "atan2") co_return codegenBinaryMathFunction(op, "atan2");
        if (func_name == "abs") co_return codegenAbs(op);  // Polymorphic abs preserves int type
        if (func_name == "round") co_return codegenRound(op);

        // O(1) table-driven unary math dispatch (dual/AD-node/Taylor/complex aware)
        static const std::unordered_map<std::string_view, const char*> kUnaryMathDispatch = {
            {"sin", "sin"}, {"cos", "cos"}, {"exp", "exp"}, {"exp2", "exp2"}, {"log", "log"},
            {"tan", "tan"}, {"asin", "asin"}, {"acos", "acos"},
            {"sinh", "sinh"}, {"cosh", "cosh"}, {"tanh", "tanh"},
            {"asinh", "asinh"}, {"acosh", "acosh"}, {"atanh", "atanh"},
            {"log10", "log10"}, {"log2", "log2"}, {"sqrt", "sqrt"},
            {"fabs", "fabs"}, {"floor", "floor"}, {"ceiling", "ceil"}, {"ceil", "ceil"},
            {"truncate", "trunc"}, {"trunc", "trunc"}, {"cbrt", "cbrt"},
        };
        if (auto it = kUnaryMathDispatch.find(func_name); it != kUnaryMathDispatch.end()) {
            co_return codegenMathFunction(op, it->second);
        }

        // Directed rounding (certified enclosures): fl-next-up / fl-next-down
        // are deliberately NOT routed through codegenMathFunction — that
        // helper's dual/AD-node/tower/tensor/complex fast paths exist because
        // sin/exp/sqrt/... are differentiable and vector-mappable. Directed
        // rounding is neither (nextafter's derivative is undefined at every
        // representable float and meaningless as an AD primitive), so a
        // deliberately narrow real-scalar-only path avoids silently minting
        // an AD node or tensor map for an operation with no sound derivative.
        // O(1) hash-table dispatch (9 builtins, zero precedence change)
        using DispatchFnExt31 = Value* (*)(EshkolLLVMCodeGen*, const eshkol_operations_t*);
        static const std::unordered_map<std::string_view, DispatchFnExt31> kBuiltinTableExt31Dispatch = {
            {"fl-next-up", [](EshkolLLVMCodeGen* self, const eshkol_operations_t* op) -> Value* { return self->codegenNextafter(op, true); }},
            {"fl-next-down", [](EshkolLLVMCodeGen* self, const eshkol_operations_t* op) -> Value* { return self->codegenNextafter(op, false); }},
            {"stop-gradient", [](EshkolLLVMCodeGen* self, const eshkol_operations_t* op) -> Value* { return self->codegenStopGradient(op); }},
            {"modulo", [](EshkolLLVMCodeGen* self, const eshkol_operations_t* op) -> Value* { return self->codegenModulo(op); }},
            {"mod", [](EshkolLLVMCodeGen* self, const eshkol_operations_t* op) -> Value* { return self->codegenModulo(op); }},
            {"%", [](EshkolLLVMCodeGen* self, const eshkol_operations_t* op) -> Value* { return self->codegenModulo(op); }},
            {"remainder", [](EshkolLLVMCodeGen* self, const eshkol_operations_t* op) -> Value* { return self->codegenRemainder(op); }},
            {"quotient", [](EshkolLLVMCodeGen* self, const eshkol_operations_t* op) -> Value* { return self->codegenQuotient(op); }},
            {"format", [](EshkolLLVMCodeGen* self, const eshkol_operations_t* op) -> Value* { return self->codegenFormatBuiltin(op); }},
        };
        if (auto it = kBuiltinTableExt31Dispatch.find(func_name); it != kBuiltinTableExt31Dispatch.end()) {
            co_return it->second(this, op);
        }

        // #341: user-reachable region handles — non-lexical scoped reclamation.
        if (func_name == "region-open" || func_name == "region-close" ||
            func_name == "region-open?") {
            co_return codegenRegionHandleBuiltin(op, func_name);
        }
        // R7RS truncate-quotient/truncate-remainder: same as quotient/remainder
        if (func_name == "truncate-quotient") co_return codegenQuotient(op);
        if (func_name == "truncate-remainder") co_return codegenRemainder(op);
        // R7RS truncate/: returns (values quotient remainder)
        if (func_name == "truncate/") {
            Value* q = codegenQuotient(op);
            Value* r = codegenRemainder(op);
            if (!q || !r) co_return nullptr;
            // Pack as multi-value return
            Value* arena_ptr = getArenaPtr();
            llvm::FunctionCallee alloc_mv = module->getOrInsertFunction("arena_allocate_multi_value",
                FunctionType::get(PointerType::getUnqual(*context),
                    {PointerType::getUnqual(*context), int64_type}, false));
            Value* mv = builder->CreateCall(alloc_mv, {arena_ptr, ConstantInt::get(int64_type, 2)});
            // P1: multi-value layout is [count@0][val0@8][val1@24] (see codegenValues).
            // The old code stored val0 at offset 0 (clobbering count) and val1 at
            // offset 16 (mid-slot), corrupting the result and arity dispatch.
            Value* mv_v0 = builder->CreateGEP(builder->getInt8Ty(), mv,
                ConstantInt::get(int64_type, sizeof(size_t)));
            builder->CreateStore(ensureTaggedValue(q), builder->CreatePointerCast(mv_v0, ptr_type));
            Value* mv_v1 = builder->CreateGEP(builder->getInt8Ty(), mv,
                ConstantInt::get(int64_type, sizeof(size_t) + sizeof(eshkol_tagged_value_t)));
            builder->CreateStore(ensureTaggedValue(r), builder->CreatePointerCast(mv_v1, ptr_type));
            // Return as MULTI_VALUE heap ptr
            co_return packPtrToTaggedValue(mv, ESHKOL_VALUE_HEAP_PTR);
        }
        // R7RS 6.2.6 floor-quotient: floor(n1/n2).
        //
        // This family used to be int64-ONLY: each of floor-quotient /
        // floor-remainder / floor/ extracted both operands with
        // safeExtractInt64 and did its own SDiv/SRem. That silently disagreed
        // with the R7RS synonyms it is *defined* to equal — R7RS 6.2.6 states
        // that `modulo` IS `floor-remainder` — because `modulo` dispatches on
        // bignum and flonum representations and these did not:
        //   (floor-quotient  (expt 2 100) 3)  gave 1745178066
        //   (floor-remainder 7.0 2.0)         gave 7881299347898368
        // Both are now expressed with the polymorphic tagged-value primitives,
        // so exact-integer, bignum and flonum operands all behave, and there is
        // exactly ONE floored-remainder implementation in the compiler.
        //
        // floor-quotient is derived rather than re-implemented:
        //     (a - (modulo a b)) / b
        // The numerator is an exact multiple of b by construction, so the
        // exact-division path returns an integer (never a rational), and the
        // formula is representation-agnostic. A zero divisor now raises (R7RS:
        // "it is an error if n2 is zero") instead of being sanitized to 1 and
        // quietly answering the dividend.
        if (func_name == "floor-quotient") {
            if (op->call_op.num_vars != 2) { eshkol_error("floor-quotient requires 2 arguments"); co_return nullptr; }  // P2: avoid host OOB on variables[1]
            TypedValue a_tv = (co_await codegenTypedASTTask(&op->call_op.variables[0]));
            TypedValue b_tv = (co_await codegenTypedASTTask(&op->call_op.variables[1]));
            if (!a_tv.llvm_value || !b_tv.llvm_value) co_return nullptr;
            Value* a = typedValueToTaggedValue(a_tv);
            Value* b = typedValueToTaggedValue(b_tv);
            co_return emitFloorQuotient(a, b);
        }
        // R7RS 6.2.6: (floor-remainder n1 n2) IS (modulo n1 n2). One
        // implementation, no second copy to drift out of sync.
        if (func_name == "floor-remainder") co_return codegenModulo(op);
        // R7RS floor/: returns (values floor-quotient floor-remainder)
        if (func_name == "floor/") {
            if (op->call_op.num_vars != 2) { eshkol_error("floor/ requires 2 arguments"); co_return nullptr; }  // P2: avoid host OOB on variables[1]
            // Compute both quotient and remainder
            TypedValue a_tv = (co_await codegenTypedASTTask(&op->call_op.variables[0]));
            TypedValue b_tv = (co_await codegenTypedASTTask(&op->call_op.variables[1]));
            if (!a_tv.llvm_value || !b_tv.llvm_value) co_return nullptr;
            Value* a = typedValueToTaggedValue(a_tv);
            Value* b = typedValueToTaggedValue(b_tv);
            Value* tr = arith_->mod(a, b);
            Value* tq = arith_->div(arith_->sub(a, tr), b);
            // Pack as multi-value
            Value* arena_ptr = getArenaPtr();
            llvm::FunctionCallee alloc_mv = module->getOrInsertFunction("arena_allocate_multi_value",
                FunctionType::get(PointerType::getUnqual(*context),
                    {PointerType::getUnqual(*context), int64_type}, false));
            Value* mv = builder->CreateCall(alloc_mv, {arena_ptr, ConstantInt::get(int64_type, 2)});
            // P1: same multi-value layout fix as truncate/ — [count@0][val0@8][val1@24].
            Value* mv_v0 = builder->CreateGEP(builder->getInt8Ty(), mv,
                ConstantInt::get(int64_type, sizeof(size_t)));
            builder->CreateStore(ensureTaggedValue(tq), builder->CreatePointerCast(mv_v0, ptr_type));
            Value* mv_v1 = builder->CreateGEP(builder->getInt8Ty(), mv,
                ConstantInt::get(int64_type, sizeof(size_t) + sizeof(eshkol_tagged_value_t)));
            builder->CreateStore(ensureTaggedValue(tr), builder->CreatePointerCast(mv_v1, ptr_type));
            co_return packPtrToTaggedValue(mv, ESHKOL_VALUE_HEAP_PTR);
        }
        // O(1) hash-table dispatch (4 builtins, zero precedence change)
        using DispatchFnExt30 = Value* (*)(EshkolLLVMCodeGen*, const eshkol_operations_t*);
        static const std::unordered_map<std::string_view, DispatchFnExt30> kBuiltinTableExt30Dispatch = {
            {"gcd", [](EshkolLLVMCodeGen* self, const eshkol_operations_t* op) -> Value* { return self->codegenGCD(op); }},
            {"lcm", [](EshkolLLVMCodeGen* self, const eshkol_operations_t* op) -> Value* { return self->codegenLCM(op); }},
            {"min", [](EshkolLLVMCodeGen* self, const eshkol_operations_t* op) -> Value* { return self->codegenMinMax(op, true); }},
            {"max", [](EshkolLLVMCodeGen* self, const eshkol_operations_t* op) -> Value* { return self->codegenMinMax(op, false); }},
        };
        if (auto it = kBuiltinTableExt30Dispatch.find(func_name); it != kBuiltinTableExt30Dispatch.end()) {
            co_return it->second(this, op);
        }

        // Power function with dual number support for autodiff
        if (func_name == "pow" || func_name == "expt") {
            if (op->call_op.num_vars != 2) {
                eshkol_arity_error_current("pow/expt requires exactly 2 arguments");
                co_return nullptr;
            }
            // Use codegenTypedAST and convert to tagged_value like other arithmetic ops
            TypedValue tv_base = (co_await codegenTypedASTTask(&op->call_op.variables[0]));
            TypedValue tv_exp = (co_await codegenTypedASTTask(&op->call_op.variables[1]));
            if (!tv_base.llvm_value || !tv_exp.llvm_value) co_return nullptr;
            Value* base = typedValueToTaggedValue(tv_base);
            Value* exp_val = typedValueToTaggedValue(tv_exp);

            // Complex operands are handled inside ArithmeticCodegen::pow,
            // alongside complex +/-/*//. Task #113: the hand-rolled block that
            // used to live here tested only the BASE for ESHKOL_VALUE_COMPLEX
            // and then read the exponent with extractDoubleFromTagged, so a
            // complex exponent had its heap pointer reinterpreted —
            // `(expt i i)` returned 1 instead of e^(-pi/2) = 0.2078795763...
            co_return arith_->pow(base, exp_val);
        }

        // Logical operators (short-circuit)
        // O(1) hash-table dispatch (5 builtins, zero precedence change)
        using DispatchFnExt29 = Value* (*)(EshkolLLVMCodeGen*, const eshkol_operations_t*);
        static const std::unordered_map<std::string_view, DispatchFnExt29> kBuiltinTableExt29Dispatch = {
            {"and", [](EshkolLLVMCodeGen* self, const eshkol_operations_t* op) -> Value* { return self->codegenAnd(op); }},
            {"or", [](EshkolLLVMCodeGen* self, const eshkol_operations_t* op) -> Value* { return self->codegenOr(op); }},
            {"not", [](EshkolLLVMCodeGen* self, const eshkol_operations_t* op) -> Value* { return self->codegenNot(op); }},
            {"when", [](EshkolLLVMCodeGen* self, const eshkol_operations_t* op) -> Value* { return self->codegenWhen(op); }},
            {"unless", [](EshkolLLVMCodeGen* self, const eshkol_operations_t* op) -> Value* { return self->codegenUnless(op); }},
        };
        if (auto it = kBuiltinTableExt29Dispatch.find(func_name); it != kBuiltinTableExt29Dispatch.end()) {
            co_return it->second(this, op);
        }

        // Type predicates
        if (func_name == "number?") {
            // R7RS: number? is true for int64, double, bignum, rational, complex, or AD node
            TypedValue tv = (co_await codegenTypedASTTask(&op->call_op.variables[0]));
            if (!tv.llvm_value) co_return nullptr;
            Value* arg = typedValueToTaggedValue(tv);
            Value* type = getTaggedValueType(arg);
            Value* base_type = getBaseType(type);
            Value* is_int = builder->CreateICmpEQ(base_type, ConstantInt::get(int8_type, ESHKOL_VALUE_INT64));
            Value* is_double = builder->CreateICmpEQ(base_type, ConstantInt::get(int8_type, ESHKOL_VALUE_DOUBLE));
            Value* is_complex = builder->CreateICmpEQ(base_type, ConstantInt::get(int8_type, ESHKOL_VALUE_COMPLEX));
            Value* is_bignum = isHeapSubtype(arg, HEAP_SUBTYPE_BIGNUM);
            Value* is_rational = isHeapSubtype(arg, HEAP_SUBTYPE_RATIONAL);
            Value* is_ad = isCallableSubtype(arg, CALLABLE_SUBTYPE_AD_NODE);
            Value* result = builder->CreateOr(is_int, is_double);
            result = builder->CreateOr(result, is_complex);
            result = builder->CreateOr(result, is_bignum);
            result = builder->CreateOr(result, is_rational);
            result = builder->CreateOr(result, is_ad);
            co_return packBoolToTaggedValue(result);
        }
        if (func_name == "integer?") {
            // R7RS: integer? returns #t for int64, bignum, or whole-valued doubles
            TypedValue tv = (co_await codegenTypedASTTask(&op->call_op.variables[0]));
            if (!tv.llvm_value) co_return nullptr;
            Value* arg = typedValueToTaggedValue(tv);
            Value* type = getTaggedValueType(arg);
            Value* base_type = getBaseType(type);
            Value* is_int = builder->CreateICmpEQ(base_type, ConstantInt::get(int8_type, ESHKOL_VALUE_INT64));
            Value* is_bignum = isHeapSubtype(arg, HEAP_SUBTYPE_BIGNUM);
            // Check for whole-valued doubles: floor(x) == x
            Value* is_double = builder->CreateICmpEQ(base_type, ConstantInt::get(int8_type, ESHKOL_VALUE_DOUBLE));
            Value* dbl_val = unpackDoubleFromTaggedValue(arg);
            Function* floor_fn = ESHKOL_GET_INTRINSIC(module.get(), Intrinsic::floor, {double_type});
            Value* floored = builder->CreateCall(floor_fn, {dbl_val});
            Value* is_whole = builder->CreateFCmpOEQ(dbl_val, floored);
            Value* is_whole_double = builder->CreateAnd(is_double, is_whole);
            co_return packBoolToTaggedValue(builder->CreateOr(builder->CreateOr(is_int, is_bignum), is_whole_double));
        }
        if (func_name == "real?") {
            // R7RS: real? is true for int64, double, bignum, rational, or AD node
            TypedValue tv = (co_await codegenTypedASTTask(&op->call_op.variables[0]));
            if (!tv.llvm_value) co_return nullptr;
            Value* arg = typedValueToTaggedValue(tv);
            Value* type = getTaggedValueType(arg);
            Value* base_type = getBaseType(type);
            Value* is_int = builder->CreateICmpEQ(base_type, ConstantInt::get(int8_type, ESHKOL_VALUE_INT64));
            Value* is_double = builder->CreateICmpEQ(base_type, ConstantInt::get(int8_type, ESHKOL_VALUE_DOUBLE));
            Value* is_bignum = isHeapSubtype(arg, HEAP_SUBTYPE_BIGNUM);
            Value* is_rational = isHeapSubtype(arg, HEAP_SUBTYPE_RATIONAL);
            Value* is_ad = isCallableSubtype(arg, CALLABLE_SUBTYPE_AD_NODE);
            Value* result = builder->CreateOr(is_int, is_double);
            result = builder->CreateOr(result, is_bignum);
            result = builder->CreateOr(result, is_rational);
            result = builder->CreateOr(result, is_ad);
            co_return packBoolToTaggedValue(result);
        }
        if (func_name == "exact?") {
            // R7RS: exact numbers are int64, bignum, or rational (not double)
            TypedValue tv = (co_await codegenTypedASTTask(&op->call_op.variables[0]));
            if (!tv.llvm_value) co_return nullptr;
            Value* arg = typedValueToTaggedValue(tv);
            Value* type = getTaggedValueType(arg);
            Value* base_type = getBaseType(type);
            Value* is_int = builder->CreateICmpEQ(base_type, ConstantInt::get(int8_type, ESHKOL_VALUE_INT64));
            Value* is_bignum = isHeapSubtype(arg, HEAP_SUBTYPE_BIGNUM);
            Value* is_rational = isHeapSubtype(arg, HEAP_SUBTYPE_RATIONAL);
            co_return packBoolToTaggedValue(builder->CreateOr(builder->CreateOr(is_int, is_bignum), is_rational));
        }
        if (func_name == "inexact?") {
            // Inexact numbers are doubles or AD nodes (wraps doubles)
            TypedValue tv = (co_await codegenTypedASTTask(&op->call_op.variables[0]));
            if (!tv.llvm_value) co_return nullptr;
            Value* arg = typedValueToTaggedValue(tv);
            Value* type = getTaggedValueType(arg);
            Value* base_type = getBaseType(type);
            Value* is_double = builder->CreateICmpEQ(base_type, ConstantInt::get(int8_type, ESHKOL_VALUE_DOUBLE));
            Value* is_ad = isCallableSubtype(arg, CALLABLE_SUBTYPE_AD_NODE);
            co_return packBoolToTaggedValue(builder->CreateOr(is_double, is_ad));
        }
        if (func_name == "volatile-load") {
            if (op->call_op.num_vars != 2) {
                eshkol_arity_error_current("volatile-load requires exactly 2 arguments");
                co_return nullptr;
            }

            auto type_info = resolveMemoryAccessTypeInfo(&op->call_op.variables[0], "volatile-load");
            if (!type_info) co_return nullptr;

            TypedValue ptr_tv = (co_await codegenTypedASTTask(&op->call_op.variables[1]));
            if (!ptr_tv.llvm_value) co_return nullptr;

            const LowLevelValueTypeInfo pointer_info{
                eshkol::hott::BuiltinTypes::Pointer, ptr_type, false, true, false};
            Value* raw_ptr = coerceValueToLowLevelScalar(ptr_tv, pointer_info, "volatile-load");
            if (!raw_ptr) co_return nullptr;

            auto* load = builder->CreateLoad(type_info->llvm_type, raw_ptr, "volatile_load");
            load->setVolatile(true);

            if (type_info->is_pointer) {
                co_return load;
            }

            if (!load->getType()->isIntegerTy(64)) {
                co_return builder->CreateIntCast(load, int64_type, type_info->is_signed_integer,
                                              "volatile_load_value");
            }
            co_return load;
        }
        if (func_name == "volatile-store!") {
            if (op->call_op.num_vars != 3) {
                eshkol_arity_error_current("volatile-store! requires exactly 3 arguments");
                co_return packNullToTaggedValue();
            }

            auto type_info = resolveMemoryAccessTypeInfo(&op->call_op.variables[0], "volatile-store!");
            if (!type_info) co_return packNullToTaggedValue();

            TypedValue ptr_tv = (co_await codegenTypedASTTask(&op->call_op.variables[1]));
            TypedValue value_tv = (co_await codegenTypedASTTask(&op->call_op.variables[2]));
            if (!ptr_tv.llvm_value || !value_tv.llvm_value) co_return packNullToTaggedValue();

            const LowLevelValueTypeInfo pointer_info{
                eshkol::hott::BuiltinTypes::Pointer, ptr_type, false, true, false};
            Value* raw_ptr = coerceValueToLowLevelScalar(ptr_tv, pointer_info, "volatile-store!");
            if (!raw_ptr) co_return packNullToTaggedValue();

            Value* store_value =
                coerceValueToLowLevelScalar(value_tv, *type_info, "volatile-store!");
            if (!store_value) co_return packNullToTaggedValue();

            auto* store = builder->CreateStore(store_value, raw_ptr);
            store->setVolatile(true);
            co_return packNullToTaggedValue();
        }
        if (func_name == "atomic-load") {
            if (op->call_op.num_vars != 3) {
                eshkol_arity_error_current("atomic-load requires exactly 3 arguments");
                co_return nullptr;
            }

            auto type_info = resolveMemoryAccessTypeInfo(&op->call_op.variables[0], "atomic-load");
            auto ordering = resolveAtomicOrdering(&op->call_op.variables[2], "atomic-load",
                                                  false);
            if (!type_info || !ordering) co_return nullptr;

            TypedValue ptr_tv = (co_await codegenTypedASTTask(&op->call_op.variables[1]));
            if (!ptr_tv.llvm_value) co_return nullptr;

            const LowLevelValueTypeInfo pointer_info{
                eshkol::hott::BuiltinTypes::Pointer, ptr_type, false, true, false};
            Value* raw_ptr = coerceValueToLowLevelScalar(ptr_tv, pointer_info, "atomic-load");
            if (!raw_ptr) co_return nullptr;

            auto* load = builder->CreateLoad(type_info->llvm_type, raw_ptr, "atomic_load");
            load->setAtomic(*ordering);
            load->setAlignment(lowLevelABIAlignment(type_info->llvm_type));

            if (type_info->is_pointer) {
                co_return load;
            }

            if (!load->getType()->isIntegerTy(64)) {
                co_return builder->CreateIntCast(load, int64_type, type_info->is_signed_integer,
                                              "atomic_load_value");
            }
            co_return load;
        }
        if (func_name == "atomic-store!") {
            if (op->call_op.num_vars != 4) {
                eshkol_arity_error_current("atomic-store! requires exactly 4 arguments");
                co_return packNullToTaggedValue();
            }

            auto type_info = resolveMemoryAccessTypeInfo(&op->call_op.variables[0], "atomic-store!");
            auto ordering = resolveAtomicOrdering(&op->call_op.variables[3], "atomic-store!",
                                                  true);
            if (!type_info || !ordering) co_return packNullToTaggedValue();

            TypedValue ptr_tv = (co_await codegenTypedASTTask(&op->call_op.variables[1]));
            TypedValue value_tv = (co_await codegenTypedASTTask(&op->call_op.variables[2]));
            if (!ptr_tv.llvm_value || !value_tv.llvm_value) co_return packNullToTaggedValue();

            const LowLevelValueTypeInfo pointer_info{
                eshkol::hott::BuiltinTypes::Pointer, ptr_type, false, true, false};
            Value* raw_ptr = coerceValueToLowLevelScalar(ptr_tv, pointer_info, "atomic-store!");
            if (!raw_ptr) co_return packNullToTaggedValue();

            Value* store_value =
                coerceValueToLowLevelScalar(value_tv, *type_info, "atomic-store!");
            if (!store_value) co_return packNullToTaggedValue();

            auto* store = builder->CreateStore(store_value, raw_ptr);
            store->setAtomic(*ordering);
            store->setAlignment(lowLevelABIAlignment(type_info->llvm_type));
            co_return packNullToTaggedValue();
        }
        if (func_name == "atomic-exchange!") {
            if (op->call_op.num_vars != 4) {
                eshkol_arity_error_current("atomic-exchange! requires exactly 4 arguments");
                co_return nullptr;
            }

            auto type_info = resolveMemoryAccessTypeInfo(&op->call_op.variables[0],
                                                         "atomic-exchange!");
            auto ordering = resolveAtomicRMWOrdering(&op->call_op.variables[3],
                                                     "atomic-exchange!");
            if (!type_info || !ordering) co_return nullptr;

            TypedValue ptr_tv = (co_await codegenTypedASTTask(&op->call_op.variables[1]));
            TypedValue value_tv = (co_await codegenTypedASTTask(&op->call_op.variables[2]));
            if (!ptr_tv.llvm_value || !value_tv.llvm_value) co_return nullptr;

            const LowLevelValueTypeInfo pointer_info{
                eshkol::hott::BuiltinTypes::Pointer, ptr_type, false, true, false};
            Value* raw_ptr = coerceValueToLowLevelScalar(ptr_tv, pointer_info,
                                                         "atomic-exchange!");
            if (!raw_ptr) co_return nullptr;

            Value* exchange_value =
                coerceValueToLowLevelScalar(value_tv, *type_info, "atomic-exchange!");
            if (!exchange_value) co_return nullptr;

            auto* rmw = builder->CreateAtomicRMW(AtomicRMWInst::Xchg, raw_ptr,
                                                 exchange_value,
                                                 lowLevelABIAlignment(type_info->llvm_type),
                                                 *ordering);
            rmw->setName("atomic_exchange");
            co_return rmw;
        }
        if (func_name == "atomic-compare-exchange!") {
            if (op->call_op.num_vars != 6) {
                eshkol_arity_error_current("atomic-compare-exchange! requires exactly 6 arguments");
                co_return nullptr;
            }

            auto type_info = resolveMemoryAccessTypeInfo(&op->call_op.variables[0],
                                                         "atomic-compare-exchange!");
            auto success_ordering = resolveAtomicRMWOrdering(&op->call_op.variables[4],
                                                             "atomic-compare-exchange!");
            auto failure_ordering = resolveAtomicCmpXchgFailureOrdering(
                &op->call_op.variables[5], "atomic-compare-exchange!");
            if (!type_info || !success_ordering || !failure_ordering) co_return nullptr;

            if (!isAtomicCmpXchgFailureOrderingAllowed(*success_ordering,
                                                       *failure_ordering)) {
                eshkol_error(
                    "atomic-compare-exchange! failure ordering cannot be stronger than success ordering");
                co_return nullptr;
            }

            TypedValue ptr_tv = (co_await codegenTypedASTTask(&op->call_op.variables[1]));
            TypedValue expected_tv = (co_await codegenTypedASTTask(&op->call_op.variables[2]));
            TypedValue desired_tv = (co_await codegenTypedASTTask(&op->call_op.variables[3]));
            if (!ptr_tv.llvm_value || !expected_tv.llvm_value || !desired_tv.llvm_value) {
                co_return nullptr;
            }

            const LowLevelValueTypeInfo pointer_info{
                eshkol::hott::BuiltinTypes::Pointer, ptr_type, false, true, false};
            Value* raw_ptr = coerceValueToLowLevelScalar(ptr_tv, pointer_info,
                                                         "atomic-compare-exchange!");
            if (!raw_ptr) co_return nullptr;

            Value* expected_value = coerceValueToLowLevelScalar(
                expected_tv, *type_info, "atomic-compare-exchange!");
            Value* desired_value = coerceValueToLowLevelScalar(
                desired_tv, *type_info, "atomic-compare-exchange!");
            if (!expected_value || !desired_value) co_return nullptr;

            auto* cmpxchg = builder->CreateAtomicCmpXchg(
                raw_ptr, expected_value, desired_value,
                lowLevelABIAlignment(type_info->llvm_type),
                *success_ordering, *failure_ordering);
            cmpxchg->setName("atomic_compare_exchange");
            co_return builder->CreateExtractValue(
                cmpxchg, 0, "atomic_compare_exchange_value");
        }
        if (func_name == "atomic-fetch-add!" || func_name == "atomic-fetch-sub!" ||
            func_name == "atomic-fetch-and!" || func_name == "atomic-fetch-or!" ||
            func_name == "atomic-fetch-xor!") {
            if (op->call_op.num_vars != 4) {
                eshkol_arity_error_current("%s requires exactly 4 arguments", func_name.c_str());
                co_return nullptr;
            }

            auto type_info = resolveMemoryAccessTypeInfo(&op->call_op.variables[0],
                                                         func_name.c_str());
            auto ordering = resolveAtomicRMWOrdering(&op->call_op.variables[3],
                                                     func_name.c_str());
            if (!type_info || !ordering) co_return nullptr;
            if (type_info->is_pointer) {
                eshkol_error("%s requires an integer machine type", func_name.c_str());
                co_return nullptr;
            }

            TypedValue ptr_tv = (co_await codegenTypedASTTask(&op->call_op.variables[1]));
            TypedValue value_tv = (co_await codegenTypedASTTask(&op->call_op.variables[2]));
            if (!ptr_tv.llvm_value || !value_tv.llvm_value) co_return nullptr;

            const LowLevelValueTypeInfo pointer_info{
                eshkol::hott::BuiltinTypes::Pointer, ptr_type, false, true, false};
            Value* raw_ptr = coerceValueToLowLevelScalar(ptr_tv, pointer_info,
                                                         func_name.c_str());
            if (!raw_ptr) co_return nullptr;

            Value* delta_value =
                coerceValueToLowLevelScalar(value_tv, *type_info, func_name.c_str());
            if (!delta_value) co_return nullptr;

            AtomicRMWInst::BinOp op_kind = AtomicRMWInst::Add;
            const char* result_name = "atomic_fetch_add";
            if (func_name == "atomic-fetch-sub!") {
                op_kind = AtomicRMWInst::Sub;
                result_name = "atomic_fetch_sub";
            } else if (func_name == "atomic-fetch-and!") {
                op_kind = AtomicRMWInst::And;
                result_name = "atomic_fetch_and";
            } else if (func_name == "atomic-fetch-or!") {
                op_kind = AtomicRMWInst::Or;
                result_name = "atomic_fetch_or";
            } else if (func_name == "atomic-fetch-xor!") {
                op_kind = AtomicRMWInst::Xor;
                result_name = "atomic_fetch_xor";
            }
            auto* rmw = builder->CreateAtomicRMW(op_kind, raw_ptr, delta_value,
                                                 lowLevelABIAlignment(type_info->llvm_type),
                                                 *ordering);
            rmw->setName(result_name);
            co_return rmw;
        }
        if (func_name == "target-intrinsic" || func_name == "unsafe-asm") {
            const bool is_unsafe_asm = (func_name == "unsafe-asm");
            auto intrinsic_info = is_unsafe_asm
                ? resolveUnsafeAsmCall(op, "unsafe-asm")
                : resolveTargetIntrinsicCall(op, "target-intrinsic");
            if (!intrinsic_info) {
                co_return nullptr;
            }

            const size_t first_arg_val_idx = is_unsafe_asm ? 4 : 3;
            SmallVector<Value*, 8> call_args;
            SmallVector<Type*, 8> call_arg_types;
            for (size_t i = 0; i < intrinsic_info->arg_types.size(); ++i) {
                TypedValue arg_tv = (co_await codegenTypedASTTask(&op->call_op.variables[first_arg_val_idx + (i * 2)]));
                if (!arg_tv.llvm_value) {
                    co_return intrinsic_info->return_type.is_null ? packNullToTaggedValue() : nullptr;
                }

                Value* raw_arg = coerceValueToLowLevelScalar(
                    arg_tv, intrinsic_info->arg_types[i], func_name.c_str());
                if (!raw_arg) {
                    co_return intrinsic_info->return_type.is_null ? packNullToTaggedValue() : nullptr;
                }
                call_args.push_back(raw_arg);
                call_arg_types.push_back(intrinsic_info->arg_types[i].llvm_type);
            }

            CallInst* call = nullptr;
            if (intrinsic_info->is_inline_asm) {
                call = emitLowLevelInlineAsmCall(
                    *intrinsic_info, call_arg_types, call_args,
                    intrinsic_info->return_type.is_null ? "" : (is_unsafe_asm ? "unsafe_asm" : "cpu_intrinsic"));
            } else {
                call = builder->CreateCall(
                    intrinsic_info->declaration, call_args,
                    intrinsic_info->return_type.is_null ? "" : "target_intrinsic");
            }

            if (intrinsic_info->return_type.is_null) {
                co_return packNullToTaggedValue();
            }
            if (intrinsic_info->return_type.is_pointer) {
                co_return call;
            }
            if (!call->getType()->isIntegerTy(64)) {
                co_return builder->CreateIntCast(
                    call, int64_type, intrinsic_info->return_type.is_signed_integer,
                    is_unsafe_asm ? "unsafe_asm_value" : "target_intrinsic_value");
            }
            co_return call;
        }
        if (func_name == "define-layout") {
            registerHardwareLayout(op);
            co_return packNullToTaggedValue();
        }
        if (func_name == "static-assert") {
            evaluateStaticAssert(op);
            co_return packNullToTaggedValue();
        }
        if (func_name == "sizeof" || func_name == "alignof" ||
            func_name == "offsetof" || func_name == "bit-offset") {
            if (func_name == "sizeof" || func_name == "alignof") {
                if (op->call_op.num_vars != 1) {
                    eshkol_error("%s requires 1 type/layout argument", func_name.c_str());
                    markFatalCodegenError();
                    co_return nullptr;
                }
                uint64_t sz = 0, al = 1;
                if (!resolveLayoutTypeMetrics(&op->call_op.variables[0], sz, al, func_name.c_str())) {
                    markFatalCodegenError();
                    co_return nullptr;
                }
                co_return ConstantInt::get(int64_type, func_name == "sizeof" ? sz : al);
            }
            if (op->call_op.num_vars != 2) {
                eshkol_error("%s requires (<layout> <field>)", func_name.c_str());
                markFatalCodegenError();
                co_return nullptr;
            }
            const HardwareLayoutDef* layout = nullptr;
            const HardwareLayoutField* field = lookupLayoutField(
                &op->call_op.variables[0], &op->call_op.variables[1], &layout, func_name.c_str());
            if (!field) co_return nullptr;
            co_return ConstantInt::get(
                int64_type, func_name == "offsetof" ? field->byte_offset : field->bit_offset);
        }
        if (func_name == "field-addr") {
            co_return emitLayoutFieldAccess(op, false, false, true, "field-addr");
        }
        if (func_name == "field-ref") {
            co_return emitLayoutFieldAccess(op, false, false, false, "field-ref");
        }
        if (func_name == "field-set!") {
            co_return emitLayoutFieldAccess(op, true, false, false, "field-set!");
        }
        if (func_name == "volatile-field-ref") {
            co_return emitLayoutFieldAccess(op, false, true, false, "volatile-field-ref");
        }
        if (func_name == "volatile-field-set!") {
            co_return emitLayoutFieldAccess(op, true, true, false, "volatile-field-set!");
        }
        if (func_name == "compiler-fence") {
            if (op->call_op.num_vars != 1) {
                eshkol_arity_error_current("compiler-fence requires exactly 1 ordering argument");
                co_return packNullToTaggedValue();
            }

            auto ordering = resolveFenceOrdering(&op->call_op.variables[0], "compiler-fence");
            if (!ordering) co_return packNullToTaggedValue();

            builder->CreateFence(*ordering, SyncScope::SingleThread);
            co_return packNullToTaggedValue();
        }
        if (func_name == "memory-fence") {
            if (op->call_op.num_vars != 1) {
                eshkol_arity_error_current("memory-fence requires exactly 1 ordering argument");
                co_return packNullToTaggedValue();
            }

            auto ordering = resolveFenceOrdering(&op->call_op.variables[0], "memory-fence");
            if (!ordering) co_return packNullToTaggedValue();

            builder->CreateFence(*ordering);
            co_return packNullToTaggedValue();
        }
        if (func_name == "addr-of") {
            if (op->call_op.num_vars != 1) {
                eshkol_arity_error_current("addr-of requires exactly 1 argument");
                co_return nullptr;
            }

            const eshkol_ast_t* target_ast = &op->call_op.variables[0];
            if (target_ast->type != ESHKOL_VAR || !target_ast->variable.id) {
                eshkol_error("addr-of requires a variable reference");
                co_return nullptr;
            }

            std::string target_name = target_ast->variable.id;
            auto lookupAddressableStorage = [&](const std::string& name) -> Value* {
                auto local_it = symbol_table.find(name);
                if (local_it != symbol_table.end() && local_it->second) {
                    Value* storage = local_it->second;
                    if (isa<AllocaInst>(storage) || isa<GlobalVariable>(storage)) {
                        return storage;
                    }
                    if (isa<Argument>(storage) && storage->getType()->isPointerTy()) {
                        Argument* arg = cast<Argument>(storage);
                        if (!current_function || arg->getParent() == current_function) {
                            return storage;
                        }
                    }
                    if (isa<IntToPtrInst>(storage)) {
                        return storage;
                    }
                    if (isa<CallInst>(storage) && storage->getType()->isPointerTy()) {
                        return storage;
                    }
                }

                auto global_it = global_symbol_table.find(name);
                if (global_it != global_symbol_table.end() && global_it->second) {
                    Value* storage = global_it->second;
                    if (isa<GlobalVariable>(storage)) {
                        return storage;
                    }
                }

                return nullptr;
            };

            Value* storage = lookupAddressableStorage(target_name);
            if (!storage) {
                eshkol_error("addr-of target '%s' is not addressable in the current context",
                             target_name.c_str());
                co_return nullptr;
            }

            if (!storage->getType()->isPointerTy()) {
                eshkol_error("addr-of target '%s' does not have addressable storage",
                             target_name.c_str());
                co_return nullptr;
            }

            co_return storage;
        }
        if (func_name == "null-ptr") {
            if (op->call_op.num_vars != 0) {
                eshkol_error("null-ptr takes no arguments");
                co_return nullptr;
            }
            co_return ConstantPointerNull::get(cast<PointerType>(ptr_type));
        }
        if (func_name == "ptr->usize") {
            if (op->call_op.num_vars != 1) {
                eshkol_arity_error_current("ptr->usize requires exactly 1 argument");
                co_return nullptr;
            }

            TypedValue ptr_tv = (co_await codegenTypedASTTask(&op->call_op.variables[0]));
            if (!ptr_tv.llvm_value) co_return nullptr;

            Value* raw_ptr = ptr_tv.llvm_value;
            if (raw_ptr->getType() == tagged_value_type) {
                Value* ptr_bits = unpackInt64FromTaggedValue(raw_ptr);
                raw_ptr = builder->CreateIntToPtr(
                    toIntPtr(ptr_bits), cast<PointerType>(ptr_type), "ptr_from_tagged");
            } else if (raw_ptr->getType()->isIntegerTy()) {
                raw_ptr = builder->CreateIntToPtr(
                    toIntPtr(raw_ptr), cast<PointerType>(ptr_type), "ptr_from_int");
            } else if (!raw_ptr->getType()->isPointerTy()) {
                eshkol_error("ptr->usize received a non-pointer value");
                co_return nullptr;
            }

            Value* ptr_bits = builder->CreatePtrToInt(raw_ptr, intptr_type, "ptr_bits");
            Value* bits64 = builder->CreateIntCast(ptr_bits, int64_type, false, "ptr_to_usize");
            if (isa<PtrToIntInst>(bits64)) {
                bits64 = builder->CreateAdd(
                    bits64, ConstantInt::get(int64_type, 0), "ptr_to_usize");
            }
            co_return bits64;
        }
        if (func_name == "usize->ptr") {
            if (op->call_op.num_vars != 1) {
                eshkol_arity_error_current("usize->ptr requires exactly 1 argument");
                co_return nullptr;
            }

            TypedValue addr_tv = (co_await codegenTypedASTTask(&op->call_op.variables[0]));
            if (!addr_tv.llvm_value) co_return nullptr;

            Value* addr = addr_tv.llvm_value;
            if (addr->getType() == tagged_value_type) {
                addr = unpackInt64FromTaggedValue(addr);
            } else if (!addr->getType()->isIntegerTy()) {
                eshkol_error("usize->ptr requires an integer address value");
                co_return nullptr;
            }

            co_return builder->CreateIntToPtr(
                toIntPtr(addr), cast<PointerType>(ptr_type), "usize_to_ptr");
        }
        if (func_name == "ptr-add") {
            if (op->call_op.num_vars != 2) {
                eshkol_arity_error_current("ptr-add requires exactly 2 arguments");
                co_return nullptr;
            }

            TypedValue base_tv = (co_await codegenTypedASTTask(&op->call_op.variables[0]));
            TypedValue offset_tv = (co_await codegenTypedASTTask(&op->call_op.variables[1]));
            if (!base_tv.llvm_value || !offset_tv.llvm_value) co_return nullptr;

            const LowLevelValueTypeInfo pointer_info{
                eshkol::hott::BuiltinTypes::Pointer, ptr_type, false, true, false};
            Value* raw_ptr = coerceValueToLowLevelScalar(base_tv, pointer_info, "ptr-add");
            if (!raw_ptr) co_return nullptr;

            Value* offset = offset_tv.llvm_value;
            if (offset->getType() == tagged_value_type) {
                offset = unpackInt64FromTaggedValue(offset);
            } else if (offset->getType()->isPointerTy()) {
                eshkol_error("ptr-add requires an integer byte offset");
                co_return nullptr;
            } else if (!offset->getType()->isIntegerTy()) {
                eshkol_error("ptr-add requires an integer byte offset");
                co_return nullptr;
            }

            co_return builder->CreateGEP(int8_type, raw_ptr, toIntPtr(offset), "ptr_add");
        }
        // R7RS exact->inexact / inexact (convert exact to inexact)
        if (func_name == "exact->inexact" || func_name == "inexact") {
            // P8 axis-3 parity: this handler indexed variables[0] unconditionally,
            // so a 0-argument call read whatever garbage sat in the unused slot
            // and silently returned a bogus tagged value instead of failing the
            // build — the same fail-open class ESH-0362 closed for user-defined
            // closures and codegenMathFunction's math intrinsics, just not here.
            if (op->call_op.num_vars != 1) {
                eshkol_arity_error_current("%s requires exactly 1 argument", func_name.c_str());
                co_return nullptr;
            }
            TypedValue tv = (co_await codegenTypedASTTask(&op->call_op.variables[0]));
            if (!tv.llvm_value) co_return nullptr;
            Value* arg = typedValueToTaggedValue(tv);
            Value* type = getTaggedValueType(arg);
            Value* base_type = getBaseType(type);
            // If already double, return as-is
            Value* is_double = builder->CreateICmpEQ(base_type, ConstantInt::get(int8_type, ESHKOL_VALUE_DOUBLE));
            BasicBlock* cur_block = builder->GetInsertBlock();
            Function* cur_func = cur_block->getParent();
            BasicBlock* check_carrier = BasicBlock::Create(*context, "e2i_check_carrier", cur_func);
            BasicBlock* carrier_bb = BasicBlock::Create(*context, "e2i_carrier", cur_func);
            BasicBlock* convert_bb = BasicBlock::Create(*context, "e2i_convert", cur_func);
            BasicBlock* merge_bb = BasicBlock::Create(*context, "merge_inexact", cur_func);
            builder->CreateCondBr(is_double, merge_bb, check_carrier);
            // SW-212: a derivative carrier or a complex value is converted by
            // R7RS contagion through its own multiplication by an inexact 1,
            // which keeps the derivative (d inexact(x)/dx = 1) and demotes an
            // exact tower's coefficients. Reading it as a double dropped it.
            builder->SetInsertPoint(check_carrier);
            Value* is_cpx = builder->CreateICmpEQ(base_type, ConstantInt::get(int8_type, ESHKOL_VALUE_COMPLEX));
            builder->CreateCondBr(builder->CreateOr(is_cpx, arith_->isDerivativeCarrier(arg)),
                                  carrier_bb, convert_bb);
            builder->SetInsertPoint(carrier_bb);
            Value* carried = arith_->mul(arg, packDoubleToTaggedValue(ConstantFP::get(double_type, 1.0)));
            BasicBlock* carrier_end = builder->GetInsertBlock();
            builder->CreateBr(merge_bb);
            // Convert any exact type (int64, bignum, rational) to double
            builder->SetInsertPoint(convert_bb);
            Value* dbl_val = arith_->extractAsDouble(arg);
            Value* converted = packDoubleToTaggedValue(dbl_val);
            BasicBlock* convert_end = builder->GetInsertBlock();
            builder->CreateBr(merge_bb);
            // Merge
            builder->SetInsertPoint(merge_bb);
            PHINode* phi = builder->CreatePHI(tagged_value_type, 3);
            phi->addIncoming(arg, cur_block);
            phi->addIncoming(carried, carrier_end);
            phi->addIncoming(converted, convert_end);
            co_return phi;
        }
        // R7RS inexact->exact / exact (convert inexact to exact)
        if (func_name == "inexact->exact" || func_name == "exact") {
            // P8 axis-3 parity: the exact->inexact/inexact handler below was
            // given this guard when the fail-open class was first closed, but
            // its mirror image here was missed and still read variables[0]
            // unconditionally — `(inexact->exact)` built clean and returned 0
            // while the VM refused the same call.
            if (op->call_op.num_vars != 1) {
                eshkol_arity_error_current("%s requires exactly 1 argument", func_name.c_str());
                co_return nullptr;
            }
            TypedValue tv = (co_await codegenTypedASTTask(&op->call_op.variables[0]));
            if (!tv.llvm_value) co_return nullptr;
            Value* arg = typedValueToTaggedValue(tv);
            Value* type = getTaggedValueType(arg);
            Value* base_type = getBaseType(type);
            // If already exact (int64, bignum, or rational), return as-is.
            // A Taylor tower is a heap object too, but it is a derivative
            // carrier like a dual number or an AD node: all three convert
            // their primal below, and the exact result carries no derivative
            // (exact is piecewise constant, as round and floor are).
            Value* is_int = builder->CreateICmpEQ(base_type, ConstantInt::get(int8_type, ESHKOL_VALUE_INT64));
            Value* is_heap = builder->CreateICmpEQ(base_type, ConstantInt::get(int8_type, ESHKOL_VALUE_HEAP_PTR));
            Value* is_tower = isHeapSubtype(arg, HEAP_SUBTYPE_TAYLOR);
            Value* already_exact = builder->CreateOr(
                is_int, builder->CreateAnd(is_heap, builder->CreateNot(is_tower)));
            BasicBlock* cur_block = builder->GetInsertBlock();
            Function* cur_func = cur_block->getParent();
            BasicBlock* convert_bb = BasicBlock::Create(*context, "inexact_to_exact", cur_func);
            BasicBlock* merge_bb = BasicBlock::Create(*context, "merge_exact", cur_func);
            builder->CreateCondBr(already_exact, merge_bb, convert_bb);
            // Convert the double to its EXACT value in the runtime.
            //
            // This branch used to decide the result shape itself:
            //
            //     is_whole ? fptosi(d) : eshkol_double_to_rational(arena, d)
            //
            // Both arms were wrong. `fptosi` is undefined once |d| >= 2^63, so
            // `(inexact->exact 1e300)` returned the garbage 4347791012 instead
            // of an exact bignum integer; and the rational arm called a
            // conversion that capped its denominator at 2^52, so
            // `(inexact->exact 0.1)` returned 450359962737049/4503599627370496
            // — the exact value of a DIFFERENT double — where the documented
            // answer is 3602879701896397/36028797018963968. Both engines now
            // call one runtime entry point that reads the operand's actual
            // mantissa and exponent and picks int64 / bignum / rational there.
            builder->SetInsertPoint(convert_bb);
            // The operand's real value: a flonum's own bits, or the primal of
            // a dual number, AD node or Taylor tower. Reading a carrier's
            // payload as a double would convert its heap address instead.
            Value* dbl_val = arith_->extractAsDouble(arg);
            Value* exact_slot = builder->CreateAlloca(tagged_value_type, nullptr, "i2e_slot");
            FunctionType* d2e_ft = FunctionType::get(
                void_type,
                {PointerType::getUnqual(*context), double_type,
                 PointerType::getUnqual(*context)}, false);
            FunctionCallee d2e_fn = module->getOrInsertFunction(
                "eshkol_double_to_exact_tagged", d2e_ft);
            Value* arena_ptr = getArenaPtr();
            builder->CreateCall(d2e_fn, {arena_ptr, dbl_val, exact_slot});
            Value* converted_exact = builder->CreateLoad(tagged_value_type, exact_slot, "i2e_result");
            builder->CreateBr(merge_bb);
            BasicBlock* convert_end = builder->GetInsertBlock();
            // Merge
            builder->SetInsertPoint(merge_bb);
            PHINode* phi = builder->CreatePHI(tagged_value_type, 2);
            phi->addIncoming(arg, cur_block);
            phi->addIncoming(converted_exact, convert_end);
            co_return phi;
        }
        // R7RS exact-integer?: true if exact and integer (int64 or bignum)
        if (func_name == "exact-integer?") {
            // Guarded here rather than by the shared-table check above:
            // exact-integer? is a NATIVE-ONLY predicate with no BUILTINS[]
            // row (the language surface records it with backends
            // ["native_llvm"] and arity None), so eshkol_builtin_min_arity()
            // rightly makes no claim about it and there is no second engine to
            // agree with. The refusal still carries the canonical wording.
            if (op->call_op.num_vars != 1) {
                eshkol_arity_error_named(func_name.c_str(), 1,
                                         (long long)op->call_op.num_vars);
                markFatalCodegenError();
                co_return nullptr;
            }
            TypedValue tv = (co_await codegenTypedASTTask(&op->call_op.variables[0]));
            if (!tv.llvm_value) co_return nullptr;
            Value* arg = typedValueToTaggedValue(tv);
            Value* type = getTaggedValueType(arg);
            Value* base_type = getBaseType(type);
            Value* is_int = builder->CreateICmpEQ(base_type, ConstantInt::get(int8_type, ESHKOL_VALUE_INT64));
            Value* is_bignum = isHeapSubtype(arg, HEAP_SUBTYPE_BIGNUM);
            co_return packBoolToTaggedValue(builder->CreateOr(is_int, is_bignum));
        }
        // R7RS square: (* x x) — with AD dispatch (op 43)
        if (func_name == "square") {
            TypedValue tv = (co_await codegenTypedASTTask(&op->call_op.variables[0]));
            if (!tv.llvm_value) co_return nullptr;
            Value* arg = typedValueToTaggedValue(tv);
            // ESH-0093: freeze reverse-tape operands to jets inside forward-mode AD
            arg = autodiff_->maybeJetLiftTapeOperand(arg);
            // SW-212: everything but a tape node is the polymorphic product,
            // which owns every numeric kind and every carrier. The inline
            // flonum/fixnum arms this replaced multiplied a jet's or a tower's
            // pointer bits (derivative 0) and a rational's too.
            co_return arith_->withADUnaryDispatch(arg, 43 /*AD_NODE_SQUARE*/, [&]() -> llvm::Value* {
                return arith_->mul(arg, arg);
            });
        }
        // O(1) hash-table dispatch (6 builtins, zero precedence change)
        using DispatchFnExt28 = Value* (*)(EshkolLLVMCodeGen*, const eshkol_operations_t*);
        static const std::unordered_map<std::string_view, DispatchFnExt28> kBuiltinTableExt28Dispatch = {
            {"list?", [](EshkolLLVMCodeGen* self, const eshkol_operations_t* op) -> Value* { return self->codegenListPredicate(op); }},
            {"string?", [](EshkolLLVMCodeGen* self, const eshkol_operations_t* op) -> Value* { return self->codegenHeapSubtypePredicate(op, HEAP_SUBTYPE_STRING); }},
            {"boolean?", [](EshkolLLVMCodeGen* self, const eshkol_operations_t* op) -> Value* { return self->codegenBooleanPredicate(op); }},
            {"symbol?", [](EshkolLLVMCodeGen* self, const eshkol_operations_t* op) -> Value* { return self->codegenHeapSubtypePredicate(op, HEAP_SUBTYPE_SYMBOL); }},
            {"procedure?", [](EshkolLLVMCodeGen* self, const eshkol_operations_t* op) -> Value* { return self->codegenProcedurePredicate(op); }},
            {"procedure-arity", [](EshkolLLVMCodeGen* self, const eshkol_operations_t* op) -> Value* { return self->codegenProcedureArity(op); }},
        };
        if (auto it = kBuiltinTableExt28Dispatch.find(func_name); it != kBuiltinTableExt28Dispatch.end()) {
            co_return it->second(this, op);
        }
        // procedure-name and procedure-variadic? deferred — the closure-name
        // codegen path doesn't reliably populate closure->name for top-level
        // (define …) forms (only anonymous lambda alloc passes name correctly).
        // Will surface once the closure-allocation path is unified.

        // HoTT TYPE INTROSPECTION: type-of returns the type tag as an integer
        if (func_name == "type-of") {
            TypedValue tv = (co_await codegenTypedASTTask(&op->call_op.variables[0]));
            if (!tv.llvm_value) co_return nullptr;
            Value* arg = typedValueToTaggedValue(tv);
            co_return tagged_->typeOf(arg);
        }

        // type-name returns the value's type as an interned symbol
        // ('integer, 'real, 'string, 'pair, 'tensor, 'closure, ...). The
        // spelling comes from the runtime's one type-name vocabulary
        // (lib/core/value_type_names.h), shared with the bytecode VM and the
        // REPL's machine-mode value_type field.
        if (func_name == "type-name") {
            if (op->call_op.num_vars != 1) {
                eshkol_arity_error_current("type-name requires exactly 1 argument");
                co_return nullptr;
            }
            TypedValue tv = (co_await codegenTypedASTTask(&op->call_op.variables[0]));
            if (!tv.llvm_value) co_return nullptr;
            co_return emitTypeNameTagged(typedValueToTaggedValue(tv));
        }

        // String functions (dispatched to StringIOCodegen)
        // O(1) hash-table dispatch (23 builtins, zero precedence change)
        using DispatchFn1 = Value* (*)(EshkolLLVMCodeGen*, const eshkol_operations_t*);
        static const std::unordered_map<std::string_view, DispatchFn1> kBuiltinTable1Dispatch = {
            {"string-length", [](EshkolLLVMCodeGen* self, const eshkol_operations_t* op) -> Value* { return self->strio_->stringLength(op); }},
            {"string-byte-length", [](EshkolLLVMCodeGen* self, const eshkol_operations_t* op) -> Value* { return self->strio_->stringByteLength(op); }},
            {"string-ref", [](EshkolLLVMCodeGen* self, const eshkol_operations_t* op) -> Value* { return self->strio_->stringRef(op); }},
            {"string-append", [](EshkolLLVMCodeGen* self, const eshkol_operations_t* op) -> Value* { return self->strio_->stringAppend(op); }},
            {"substring", [](EshkolLLVMCodeGen* self, const eshkol_operations_t* op) -> Value* { return self->strio_->substring(op); }},
            {"string=?", [](EshkolLLVMCodeGen* self, const eshkol_operations_t* op) -> Value* { return self->strio_->stringCompare(op, "eq"); }},
            {"string<?", [](EshkolLLVMCodeGen* self, const eshkol_operations_t* op) -> Value* { return self->strio_->stringCompare(op, "lt"); }},
            {"string>?", [](EshkolLLVMCodeGen* self, const eshkol_operations_t* op) -> Value* { return self->strio_->stringCompare(op, "gt"); }},
            {"string<=?", [](EshkolLLVMCodeGen* self, const eshkol_operations_t* op) -> Value* { return self->strio_->stringCompare(op, "le"); }},
            {"string>=?", [](EshkolLLVMCodeGen* self, const eshkol_operations_t* op) -> Value* { return self->strio_->stringCompare(op, "ge"); }},
            {"string-ci=?", [](EshkolLLVMCodeGen* self, const eshkol_operations_t* op) -> Value* { return self->strio_->stringCiCompare(op, "eq"); }},
            {"string-ci<?", [](EshkolLLVMCodeGen* self, const eshkol_operations_t* op) -> Value* { return self->strio_->stringCiCompare(op, "lt"); }},
            {"string-ci>?", [](EshkolLLVMCodeGen* self, const eshkol_operations_t* op) -> Value* { return self->strio_->stringCiCompare(op, "gt"); }},
            {"string-ci<=?", [](EshkolLLVMCodeGen* self, const eshkol_operations_t* op) -> Value* { return self->strio_->stringCiCompare(op, "le"); }},
            {"string-ci>=?", [](EshkolLLVMCodeGen* self, const eshkol_operations_t* op) -> Value* { return self->strio_->stringCiCompare(op, "ge"); }},
            {"number->string", [](EshkolLLVMCodeGen* self, const eshkol_operations_t* op) -> Value* { return self->strio_->numberToString(op); }},
            {"string->number", [](EshkolLLVMCodeGen* self, const eshkol_operations_t* op) -> Value* { return self->strio_->stringToNumber(op); }},
            {"symbol->string", [](EshkolLLVMCodeGen* self, const eshkol_operations_t* op) -> Value* { return self->codegenSymbolToString(op); }},
            {"string->symbol", [](EshkolLLVMCodeGen* self, const eshkol_operations_t* op) -> Value* { return self->codegenStringToSymbol(op); }},
            {"gensym", [](EshkolLLVMCodeGen* self, const eshkol_operations_t* op) -> Value* { return self->codegenGensym(op); }},
            {"ptr->string", [](EshkolLLVMCodeGen* self, const eshkol_operations_t* op) -> Value* { return self->codegenPtrToString(op); }},
            {"ptr->string-n", [](EshkolLLVMCodeGen* self, const eshkol_operations_t* op) -> Value* { return self->codegenPtrToStringN(op); }},
            {"make-string", [](EshkolLLVMCodeGen* self, const eshkol_operations_t* op) -> Value* { return self->strio_->makeString(op); }},
        };
        if (auto it = kBuiltinTable1Dispatch.find(func_name); it != kBuiltinTable1Dispatch.end()) {
            co_return it->second(this, op);
        }
        if (func_name == "string" && op->call_op.num_vars > 0) {
            // (string ch ch ...) — Quirk 15. Each char is a Unicode codepoint
            // (i64). Pre-fix: codegen truncated to int8 with CreateTrunc,
            // mangling every non-ASCII char (U+2588 `█` → 0x88, an invalid
            // UTF-8 lead byte). Now: gather codepoints into a stack array
            // and call the runtime UTF-8 encoder so multi-byte chars round-
            // trip correctly through display / write / string-append.
            uint64_t n = op->call_op.num_vars;

            // Stack-allocate the codepoint array.
            Value* cp_array = builder->CreateAlloca(int64_type,
                ConstantInt::get(int64_type, n), "string_codepoints");

            for (uint64_t i = 0; i < n; i++) {
                TypedValue tv = (co_await codegenTypedASTTask(&op->call_op.variables[i]));
                if (!tv.llvm_value) co_return nullptr;
                Value* arg = typedValueToTaggedValue(tv);
                Value* ch_i64 = unpackInt64FromTaggedValue(arg);
                Value* slot = builder->CreateGEP(int64_type, cp_array,
                    ConstantInt::get(int64_type, i));
                builder->CreateStore(ch_i64, slot);
            }

            Value* arena = getArenaPtr();
            FunctionType* enc_ft = FunctionType::get(
                PointerType::getUnqual(*context),
                {PointerType::getUnqual(*context),
                 PointerType::getUnqual(*context),
                 int64_type},
                false);
            FunctionCallee enc_fn = module->getOrInsertFunction(
                "eshkol_string_from_codepoints", enc_ft);
            Value* str_ptr = builder->CreateCall(enc_fn,
                {arena, cp_array, ConstantInt::get(int64_type, n)});

            co_return packPtrToTaggedValue(str_ptr, ESHKOL_VALUE_HEAP_PTR);
        }
        // O(1) hash-table dispatch (4 builtins, zero precedence change)
        using DispatchFnExt27 = Value* (*)(EshkolLLVMCodeGen*, const eshkol_operations_t*);
        static const std::unordered_map<std::string_view, DispatchFnExt27> kBuiltinTableExt27Dispatch = {
            {"string-set!", [](EshkolLLVMCodeGen* self, const eshkol_operations_t* op) -> Value* { return self->strio_->stringSet(op); }},
            {"string-fill!", [](EshkolLLVMCodeGen* self, const eshkol_operations_t* op) -> Value* { return self->strio_->stringFill(op); }},
            {"string->list", [](EshkolLLVMCodeGen* self, const eshkol_operations_t* op) -> Value* { return self->strio_->stringToList(op); }},
            {"list->string", [](EshkolLLVMCodeGen* self, const eshkol_operations_t* op) -> Value* { return self->strio_->listToString(op); }},
        };
        if (auto it = kBuiltinTableExt27Dispatch.find(func_name); it != kBuiltinTableExt27Dispatch.end()) {
            co_return it->second(this, op);
        }
        // R7RS string-copy: copy a string (optionally with start/end)
        if (func_name == "string-copy") {
            // R7RS (string-copy s [start [end]]): the 1- and 2-arg forms
            // default the missing bounds, unlike substring (exactly 3).
            co_return strio_->stringCopy(op);
        }
        // R7RS string-copy!: copy characters between strings
        if (func_name == "string-copy!") {
            // (string-copy! to at from) or (string-copy! to at from start end)
            // Native strings are raw char* aliases. The runtime helper performs
            // codepoint-to-byte translation, overlap-safe copying, and rejects
            // width-changing replacements that this ABI cannot resize safely.
            if (op->call_op.num_vars < 3 || op->call_op.num_vars > 5) {
                eshkol_warn("string-copy! requires 3 to 5 arguments");
                co_return nullptr;
            }
            TypedValue to_tv = (co_await codegenTypedASTTask(&op->call_op.variables[0]));
            TypedValue at_tv = (co_await codegenTypedASTTask(&op->call_op.variables[1]));
            TypedValue from_tv = (co_await codegenTypedASTTask(&op->call_op.variables[2]));
            if (!to_tv.llvm_value || !at_tv.llvm_value || !from_tv.llvm_value) co_return nullptr;
            Value* to_val = typedValueToTaggedValue(to_tv);
            Value* at_val = typedValueToTaggedValue(at_tv);
            Value* from_val = typedValueToTaggedValue(from_tv);
            // Extract string pointers. R7RS indices are Unicode character
            // indices, never UTF-8 byte offsets.
            Value* to_ptr = builder->CreateIntToPtr(
                builder->CreateExtractValue(to_val, {4}), PointerType::getUnqual(*context));
            Value* from_ptr = builder->CreateIntToPtr(
                builder->CreateExtractValue(from_val, {4}), PointerType::getUnqual(*context));
            Value* at_idx = safeExtractInt64(at_val);
            FunctionCallee copy_fn = module->getOrInsertFunction("eshkol_utf8_copy_bang",
                FunctionType::get(builder->getInt32Ty(),
                    {PointerType::getUnqual(*context), int64_type,
                     PointerType::getUnqual(*context), int64_type,
                     builder->getInt32Ty(), int64_type}, false));
            Value* start = ConstantInt::get(int64_type, 0);
            Value* has_end = ConstantInt::get(builder->getInt32Ty(), 0);
            Value* end = ConstantInt::get(int64_type, 0);
            if (op->call_op.num_vars >= 4) {
                TypedValue start_tv = (co_await codegenTypedASTTask(&op->call_op.variables[3]));
                if (start_tv.llvm_value) {
                    start = safeExtractInt64(typedValueToTaggedValue(start_tv));
                }
            }
            if (op->call_op.num_vars >= 5) {
                TypedValue end_tv = (co_await codegenTypedASTTask(&op->call_op.variables[4]));
                if (!end_tv.llvm_value) co_return nullptr;
                end = safeExtractInt64(typedValueToTaggedValue(end_tv));
                has_end = ConstantInt::get(builder->getInt32Ty(), 1);
            }
            builder->CreateCall(copy_fn, {to_ptr, at_idx, from_ptr, start, has_end, end});
            co_return packNullToTaggedValue();
        }
        // Extended string functions (dispatched to StringIOCodegen)
        // O(1) hash-table dispatch (6 builtins, zero precedence change)
        using DispatchFnExt26 = Value* (*)(EshkolLLVMCodeGen*, const eshkol_operations_t*);
        static const std::unordered_map<std::string_view, DispatchFnExt26> kBuiltinTableExt26Dispatch = {
            {"string-split", [](EshkolLLVMCodeGen* self, const eshkol_operations_t* op) -> Value* { return self->strio_->stringSplit(op); }},
            {"string-contains?", [](EshkolLLVMCodeGen* self, const eshkol_operations_t* op) -> Value* { return self->strio_->stringContains(op); }},
            {"string-index", [](EshkolLLVMCodeGen* self, const eshkol_operations_t* op) -> Value* { return self->strio_->stringIndex(op); }},
            {"string-upcase", [](EshkolLLVMCodeGen* self, const eshkol_operations_t* op) -> Value* { return self->strio_->stringUpcase(op); }},
            {"string-downcase", [](EshkolLLVMCodeGen* self, const eshkol_operations_t* op) -> Value* { return self->strio_->stringDowncase(op); }},
            {"string-foldcase", [](EshkolLLVMCodeGen* self, const eshkol_operations_t* op) -> Value* { return self->strio_->stringFoldcase(op); }},
        };
        if (auto it = kBuiltinTableExt26Dispatch.find(func_name); it != kBuiltinTableExt26Dispatch.end()) {
            co_return it->second(this, op);
        }

        // R7RS string-for-each: (string-for-each proc string)
        // Uses alloca pattern (not PHI) because codegenClosureCall creates 15+ basic blocks
        if (func_name == "string-for-each") {
            Value* func_val = (co_await codegenASTTask(&op->call_op.variables[0]));
            if (!func_val) co_return nullptr;
            func_val = ensureTaggedValue(func_val);
            Value* str_arg = (co_await codegenASTTask(&op->call_op.variables[1]));
            if (!str_arg) co_return nullptr;
            str_arg = ensureTaggedValue(str_arg);
            // Validate before unpacking the payload as a C string pointer.
            // Without this boundary, `(string-for-each f 5)` turns the integer
            // payload into address 0x5 and reaches strlen, producing a native
            // SIGSEGV instead of the required catchable type error.
            tagged_->requireContainer(str_arg,
                tagged_->containerBit(HEAP_SUBTYPE_STRING),
                "string-for-each", "string");
            Value* ptr_int = unpackInt64FromTaggedValue(str_arg);
            Value* str_ptr = builder->CreateIntToPtr(ptr_int, PointerType::getUnqual(*context));
            llvm::FunctionCallee strlen_fn = module->getOrInsertFunction("strlen",
                FunctionType::get(size_type, {PointerType::getUnqual(*context)}, false));
            Value* str_len_size = builder->CreateCall(strlen_fn, {str_ptr});
            Value* str_len = str_len_size->getType() == int64_type
                ? str_len_size : builder->CreateZExt(str_len_size, int64_type);
            // Alloca for loop index — immune to codegenClosureCall's block changes
            Value* idx_ptr = builder->CreateAlloca(int64_type, nullptr, "sfe_idx");
            builder->CreateStore(ConstantInt::get(int64_type, 0), idx_ptr);
            Function* cur_func = builder->GetInsertBlock()->getParent();
            BasicBlock* loop_cond = BasicBlock::Create(*context, "sfe_cond", cur_func);
            BasicBlock* loop_body = BasicBlock::Create(*context, "sfe_body", cur_func);
            BasicBlock* loop_exit = BasicBlock::Create(*context, "sfe_exit", cur_func);
            builder->CreateBr(loop_cond);
            builder->SetInsertPoint(loop_cond);
            Value* idx = builder->CreateLoad(int64_type, idx_ptr);
            Value* done = builder->CreateICmpUGE(idx, str_len);
            builder->CreateCondBr(done, loop_exit, loop_body);
            builder->SetInsertPoint(loop_body);
            Value* cur_idx = builder->CreateLoad(int64_type, idx_ptr);
            Value* ch = builder->CreateLoad(int8_type, builder->CreateGEP(int8_type, str_ptr, cur_idx));
            Value* ch_tagged = packCharToTaggedValue(builder->CreateZExt(ch, int64_type));
            codegenClosureCall(func_val, {ch_tagged}, "string-for-each");
            // After closure call, builder is at merge_bb — alloca store works from any block
            Value* next_idx = builder->CreateAdd(cur_idx, ConstantInt::get(int64_type, 1));
            builder->CreateStore(next_idx, idx_ptr);
            builder->CreateBr(loop_cond);
            builder->SetInsertPoint(loop_exit);
            co_return packNullToTaggedValue();
        }
        // R7RS string-map: (string-map proc string) → string
        // Uses alloca pattern (not PHI) because codegenClosureCall creates 15+ basic blocks
        if (func_name == "string-map") {
            Value* func_val = (co_await codegenASTTask(&op->call_op.variables[0]));
            if (!func_val) co_return nullptr;
            func_val = ensureTaggedValue(func_val);
            Value* str_arg = (co_await codegenASTTask(&op->call_op.variables[1]));
            if (!str_arg) co_return nullptr;
            Value* ptr_int = unpackInt64FromTaggedValue(str_arg);
            Value* str_ptr = builder->CreateIntToPtr(ptr_int, PointerType::getUnqual(*context));
            llvm::FunctionCallee strlen_fn = module->getOrInsertFunction("strlen",
                FunctionType::get(size_type, {PointerType::getUnqual(*context)}, false));
            Value* str_len_size = builder->CreateCall(strlen_fn, {str_ptr});
            Value* str_len = str_len_size->getType() == int64_type
                ? str_len_size : builder->CreateZExt(str_len_size, int64_type);
            Value* arena_ptr = getArenaPtr();
            llvm::FunctionCallee alloc_fn = module->getOrInsertFunction("arena_allocate_string_with_header",
                FunctionType::get(PointerType::getUnqual(*context),
                    {PointerType::getUnqual(*context), int64_type}, false));
            Value* new_str = builder->CreateCall(alloc_fn, {arena_ptr, str_len});
            // Alloca for loop index — immune to codegenClosureCall's block changes
            Value* idx_ptr = builder->CreateAlloca(int64_type, nullptr, "sm_idx");
            builder->CreateStore(ConstantInt::get(int64_type, 0), idx_ptr);
            Function* cur_func = builder->GetInsertBlock()->getParent();
            BasicBlock* loop_cond = BasicBlock::Create(*context, "sm_cond", cur_func);
            BasicBlock* loop_body = BasicBlock::Create(*context, "sm_body", cur_func);
            BasicBlock* loop_exit = BasicBlock::Create(*context, "sm_exit", cur_func);
            builder->CreateBr(loop_cond);
            builder->SetInsertPoint(loop_cond);
            Value* idx = builder->CreateLoad(int64_type, idx_ptr);
            Value* done = builder->CreateICmpUGE(idx, str_len);
            builder->CreateCondBr(done, loop_exit, loop_body);
            builder->SetInsertPoint(loop_body);
            Value* cur_idx = builder->CreateLoad(int64_type, idx_ptr);
            Value* ch = builder->CreateLoad(int8_type, builder->CreateGEP(int8_type, str_ptr, cur_idx));
            Value* ch_tagged = packCharToTaggedValue(builder->CreateZExt(ch, int64_type));
            Value* result_tagged = codegenClosureCall(func_val, {ch_tagged}, "string-map");
            Value* result_char = builder->CreateTrunc(unpackInt64FromTaggedValue(result_tagged), int8_type);
            builder->CreateStore(result_char, builder->CreateGEP(int8_type, new_str, cur_idx));
            Value* next_idx = builder->CreateAdd(cur_idx, ConstantInt::get(int64_type, 1));
            builder->CreateStore(next_idx, idx_ptr);
            builder->CreateBr(loop_cond);
            builder->SetInsertPoint(loop_exit);
            // Null-terminate
            builder->CreateStore(ConstantInt::get(int8_type, 0),
                builder->CreateGEP(int8_type, new_str, str_len));
            co_return packPtrToTaggedValue(new_str, ESHKOL_VALUE_HEAP_PTR);
        }

        // Character functions
        // O(1) hash-table dispatch (13 builtins, zero precedence change)
        using DispatchFn2 = Value* (*)(EshkolLLVMCodeGen*, const eshkol_operations_t*);
        static const std::unordered_map<std::string_view, DispatchFn2> kBuiltinTable2Dispatch = {
            {"char?", [](EshkolLLVMCodeGen* self, const eshkol_operations_t* op) -> Value* { return self->codegenTypePredicate(op, ESHKOL_VALUE_CHAR); }},
            {"char->integer", [](EshkolLLVMCodeGen* self, const eshkol_operations_t* op) -> Value* { return self->strio_->charToInteger(op); }},
            {"integer->char", [](EshkolLLVMCodeGen* self, const eshkol_operations_t* op) -> Value* { return self->strio_->integerToChar(op); }},
            {"char=?", [](EshkolLLVMCodeGen* self, const eshkol_operations_t* op) -> Value* { return self->strio_->charCompare(op, "eq"); }},
            {"char<?", [](EshkolLLVMCodeGen* self, const eshkol_operations_t* op) -> Value* { return self->strio_->charCompare(op, "lt"); }},
            {"char>?", [](EshkolLLVMCodeGen* self, const eshkol_operations_t* op) -> Value* { return self->strio_->charCompare(op, "gt"); }},
            {"char<=?", [](EshkolLLVMCodeGen* self, const eshkol_operations_t* op) -> Value* { return self->strio_->charCompare(op, "le"); }},
            {"char>=?", [](EshkolLLVMCodeGen* self, const eshkol_operations_t* op) -> Value* { return self->strio_->charCompare(op, "ge"); }},
            {"char-ci=?", [](EshkolLLVMCodeGen* self, const eshkol_operations_t* op) -> Value* { return self->strio_->charCiCompare(op, "eq"); }},
            {"char-ci<?", [](EshkolLLVMCodeGen* self, const eshkol_operations_t* op) -> Value* { return self->strio_->charCiCompare(op, "lt"); }},
            {"char-ci>?", [](EshkolLLVMCodeGen* self, const eshkol_operations_t* op) -> Value* { return self->strio_->charCiCompare(op, "gt"); }},
            {"char-ci<=?", [](EshkolLLVMCodeGen* self, const eshkol_operations_t* op) -> Value* { return self->strio_->charCiCompare(op, "le"); }},
            {"char-ci>=?", [](EshkolLLVMCodeGen* self, const eshkol_operations_t* op) -> Value* { return self->strio_->charCiCompare(op, "ge"); }},
        };
        if (auto it = kBuiltinTable2Dispatch.find(func_name); it != kBuiltinTable2Dispatch.end()) {
            co_return it->second(this, op);
        }
        if (func_name == "char-upcase" || func_name == "char-downcase") {
            TypedValue tv = (co_await codegenTypedASTTask(&op->call_op.variables[0]));
            if (!tv.llvm_value) co_return nullptr;
            Value* arg = typedValueToTaggedValue(tv);
            Value* char_val = unpackInt64FromTaggedValue(arg);
            Value* ch = builder->CreateTrunc(char_val, int8_type);
            Value* result;
            if (func_name == "char-upcase") {
                // If ch >= 'a' && ch <= 'z' then ch - 32 else ch
                Value* ge_a = builder->CreateICmpUGE(ch, ConstantInt::get(int8_type, 'a'));
                Value* le_z = builder->CreateICmpULE(ch, ConstantInt::get(int8_type, 'z'));
                Value* is_lower = builder->CreateAnd(ge_a, le_z);
                Value* upped = builder->CreateSub(ch, ConstantInt::get(int8_type, 32));
                result = builder->CreateSelect(is_lower, upped, ch);
            } else {
                // If ch >= 'A' && ch <= 'Z' then ch + 32 else ch
                Value* ge_A = builder->CreateICmpUGE(ch, ConstantInt::get(int8_type, 'A'));
                Value* le_Z = builder->CreateICmpULE(ch, ConstantInt::get(int8_type, 'Z'));
                Value* is_upper = builder->CreateAnd(ge_A, le_Z);
                Value* downed = builder->CreateAdd(ch, ConstantInt::get(int8_type, 32));
                result = builder->CreateSelect(is_upper, downed, ch);
            }
            Value* result_i64 = builder->CreateZExt(result, int64_type);
            co_return packCharToTaggedValue(result_i64);
        }
        // R7RS char-foldcase: shared Unicode simple fold mapping.
        if (func_name == "char-foldcase") {
            TypedValue tv = (co_await codegenTypedASTTask(&op->call_op.variables[0]));
            if (!tv.llvm_value) co_return nullptr;
            Value* arg = typedValueToTaggedValue(tv);
            Value* char_val = unpackInt64FromTaggedValue(arg);
            FunctionType* fold_type = FunctionType::get(int32_type, {int32_type}, false);
            FunctionCallee fold_fn = module->getOrInsertFunction(
                "eshkol_unicode_simple_foldcase", fold_type);
            Value* folded = builder->CreateCall(
                fold_fn, {builder->CreateTrunc(char_val, int32_type)});
            co_return packCharToTaggedValue(builder->CreateZExt(folded, int64_type));
        }
        // Case-insensitive character comparison (R7RS)
        if (func_name == "char-ci=?" || func_name == "char-ci<?" ||
            func_name == "char-ci>?" || func_name == "char-ci<=?" ||
            func_name == "char-ci>=?") {
            TypedValue tv1 = (co_await codegenTypedASTTask(&op->call_op.variables[0]));
            TypedValue tv2 = (co_await codegenTypedASTTask(&op->call_op.variables[1]));
            if (!tv1.llvm_value || !tv2.llvm_value) co_return nullptr;
            Value* arg1 = typedValueToTaggedValue(tv1);
            Value* arg2 = typedValueToTaggedValue(tv2);
            Value* c1 = unpackInt64FromTaggedValue(arg1);
            Value* c2 = unpackInt64FromTaggedValue(arg2);
            FunctionType* fold_type = FunctionType::get(int32_type, {int32_type}, false);
            FunctionCallee fold_fn = module->getOrInsertFunction(
                "eshkol_unicode_simple_foldcase", fold_type);
            Value* lo1 = builder->CreateZExt(builder->CreateCall(
                fold_fn, {builder->CreateTrunc(c1, int32_type)}), int64_type);
            Value* lo2 = builder->CreateZExt(builder->CreateCall(
                fold_fn, {builder->CreateTrunc(c2, int32_type)}), int64_type);
            Value* result;
            if (func_name == "char-ci=?") result = builder->CreateICmpEQ(lo1, lo2);
            else if (func_name == "char-ci<?") result = builder->CreateICmpULT(lo1, lo2);
            else if (func_name == "char-ci>?") result = builder->CreateICmpUGT(lo1, lo2);
            else if (func_name == "char-ci<=?") result = builder->CreateICmpULE(lo1, lo2);
            else result = builder->CreateICmpUGE(lo1, lo2);
            co_return packBoolToTaggedValue(result);
        }
        // Character classification predicates (R7RS)
        if (func_name == "char-alphabetic?" || func_name == "char-numeric?" ||
            func_name == "char-whitespace?" || func_name == "char-upper-case?" ||
            func_name == "char-lower-case?") {
            TypedValue tv = (co_await codegenTypedASTTask(&op->call_op.variables[0]));
            if (!tv.llvm_value) co_return nullptr;
            Value* arg = typedValueToTaggedValue(tv);
            Value* char_val = unpackInt64FromTaggedValue(arg);
            // SW-86: one shared R7RS Unicode classifier across native/VM/WASM.
            // The ASCII range checks this replaced disagreed with the VM for
            // every codepoint above 0x7F, and a truncation to i8 also aliased
            // high codepoints onto ASCII answers.
            const char* predicate_name = nullptr;
            if (func_name == "char-alphabetic?") predicate_name = "eshkol_unicode_is_alphabetic";
            else if (func_name == "char-numeric?") predicate_name = "eshkol_unicode_is_numeric";
            else if (func_name == "char-whitespace?") predicate_name = "eshkol_unicode_is_whitespace";
            else if (func_name == "char-upper-case?") predicate_name = "eshkol_unicode_is_uppercase";
            else predicate_name = "eshkol_unicode_is_lowercase";

            llvm::Function* predicate = builder->GetInsertBlock()->getModule()->getFunction(predicate_name);
            if (!predicate) {
                llvm::FunctionType* predicate_type = llvm::FunctionType::get(
                    builder->getInt32Ty(), {int64_type}, false);
                predicate = llvm::Function::Create(
                    predicate_type, llvm::Function::ExternalLinkage,
                    predicate_name, builder->GetInsertBlock()->getModule());
            }
            Value* classified = builder->CreateCall(predicate, {char_val});
            Value* result = builder->CreateICmpNE(
                classified, ConstantInt::get(builder->getInt32Ty(), 0));
            co_return packBoolToTaggedValue(result);
        }
        // R7RS digit-value: char → int (0-9) or #f
        if (func_name == "digit-value") {
            TypedValue tv = (co_await codegenTypedASTTask(&op->call_op.variables[0]));
            if (!tv.llvm_value) co_return nullptr;
            Value* arg = typedValueToTaggedValue(tv);
            Value* char_val = unpackInt64FromTaggedValue(arg);
            FunctionType* digit_type = FunctionType::get(int32_type, {int64_type}, false);
            FunctionCallee digit_fn = module->getOrInsertFunction(
                "eshkol_unicode_decimal_value", digit_type);
            Value* digit_i32 = builder->CreateCall(digit_fn, {char_val});
            Value* is_digit = builder->CreateICmpSGE(
                digit_i32, ConstantInt::get(int32_type, 0));
            Value* digit_i64 = builder->CreateZExt(digit_i32, int64_type);
            Value* int_result = packInt64ToTaggedValue(digit_i64);
            Value* false_result = packBoolToTaggedValue(ConstantInt::get(int1_type, 0));
            Function* cur_func = builder->GetInsertBlock()->getParent();
            BasicBlock* digit_bb = BasicBlock::Create(*context, "is_digit", cur_func);
            BasicBlock* not_digit_bb = BasicBlock::Create(*context, "not_digit", cur_func);
            BasicBlock* merge_bb = BasicBlock::Create(*context, "digit_merge", cur_func);
            builder->CreateCondBr(is_digit, digit_bb, not_digit_bb);
            builder->SetInsertPoint(digit_bb);
            builder->CreateBr(merge_bb);
            builder->SetInsertPoint(not_digit_bb);
            builder->CreateBr(merge_bb);
            builder->SetInsertPoint(merge_bb);
            PHINode* phi = builder->CreatePHI(tagged_value_type, 2);
            phi->addIncoming(int_result, digit_bb);
            phi->addIncoming(false_result, not_digit_bb);
            co_return phi;
        }

        // Numeric predicates
        // O(1) hash-table dispatch (11 builtins, zero precedence change)
        using DispatchFn3 = Value* (*)(EshkolLLVMCodeGen*, const eshkol_operations_t*);
        static const std::unordered_map<std::string_view, DispatchFn3> kBuiltinTable3Dispatch = {
            {"positive?", [](EshkolLLVMCodeGen* self, const eshkol_operations_t* op) -> Value* { return self->codegenNumericPredicate(op, "positive?"); }},
            {"negative?", [](EshkolLLVMCodeGen* self, const eshkol_operations_t* op) -> Value* { return self->codegenNumericPredicate(op, "negative?"); }},
            {"zero?", [](EshkolLLVMCodeGen* self, const eshkol_operations_t* op) -> Value* { return self->codegenNumericPredicate(op, "zero?"); }},
            {"even?", [](EshkolLLVMCodeGen* self, const eshkol_operations_t* op) -> Value* { return self->codegenNumericPredicate(op, "even?"); }},
            {"odd?", [](EshkolLLVMCodeGen* self, const eshkol_operations_t* op) -> Value* { return self->codegenNumericPredicate(op, "odd?"); }},
            {"nan?", [](EshkolLLVMCodeGen* self, const eshkol_operations_t* op) -> Value* { return self->codegenNumericPredicate(op, "nan?"); }},
            {"infinite?", [](EshkolLLVMCodeGen* self, const eshkol_operations_t* op) -> Value* { return self->codegenNumericPredicate(op, "infinite?"); }},
            {"finite?", [](EshkolLLVMCodeGen* self, const eshkol_operations_t* op) -> Value* { return self->codegenNumericPredicate(op, "finite?"); }},
            {"eq?", [](EshkolLLVMCodeGen* self, const eshkol_operations_t* op) -> Value* { return self->codegenEq(op); }},
            {"eqv?", [](EshkolLLVMCodeGen* self, const eshkol_operations_t* op) -> Value* { return self->codegenEqv(op); }},
            {"equal?", [](EshkolLLVMCodeGen* self, const eshkol_operations_t* op) -> Value* { return self->codegenEqual(op); }},
        };
        if (auto it = kBuiltinTable3Dispatch.find(func_name); it != kBuiltinTable3Dispatch.end()) {
            co_return it->second(this, op);
        }
        if (func_name == "boolean=?") {
            TypedValue tv1 = (co_await codegenTypedASTTask(&op->call_op.variables[0]));
            TypedValue tv2 = (co_await codegenTypedASTTask(&op->call_op.variables[1]));
            if (!tv1.llvm_value || !tv2.llvm_value) co_return nullptr;
            Value* a = typedValueToTaggedValue(tv1);
            Value* b = typedValueToTaggedValue(tv2);
            Value* d1 = unpackInt64FromTaggedValue(a);
            Value* d2 = unpackInt64FromTaggedValue(b);
            co_return packBoolToTaggedValue(builder->CreateICmpEQ(d1, d2));
        }
        // R7RS: symbol=? — compare two symbols (interned, so pointer equality)
        if (func_name == "symbol=?") {
            TypedValue tv1 = (co_await codegenTypedASTTask(&op->call_op.variables[0]));
            TypedValue tv2 = (co_await codegenTypedASTTask(&op->call_op.variables[1]));
            if (!tv1.llvm_value || !tv2.llvm_value) co_return nullptr;
            Value* a = typedValueToTaggedValue(tv1);
            Value* b = typedValueToTaggedValue(tv2);
            Value* d1 = unpackInt64FromTaggedValue(a);
            Value* d2 = unpackInt64FromTaggedValue(b);
            co_return packBoolToTaggedValue(builder->CreateICmpEQ(d1, d2));
        }

        // Handle display/newline/error operations (delegated to StringIOCodegen)
        if (func_name == "display") co_return strio_->display(op);
        if (func_name == "newline") co_return strio_->newline(op);

        // R7RS write / write-shared / write-simple
        if (func_name == "write" || func_name == "write-shared" || func_name == "write-simple") {
            Value* arg = (co_await codegenASTTask(&op->call_op.variables[0]));
            Value* tagged = ensureTaggedValue(arg);
            // Store tagged value on stack for runtime call
            Value* arg_ptr = builder->CreateAlloca(tagged_value_type, nullptr, "write_arg");
            builder->CreateStore(tagged, arg_ptr);
            if (op->call_op.num_vars >= 2) {
                // write to port: (write obj port)
                Value* port_arg = (co_await codegenASTTask(&op->call_op.variables[1]));
                Value* port_tagged = ensureTaggedValue(port_arg);
                Value* fp = strio_->portFile(port_tagged, ESHKOL_PORT_OUTPUT_FLAG, func_name.c_str());
                llvm::FunctionCallee write_func = module->getOrInsertFunction(
                    "eshkol_write_value_to_port",
                    FunctionType::get(Type::getVoidTy(*context),
                        {PointerType::getUnqual(*context), PointerType::getUnqual(*context)}, false));
                builder->CreateCall(write_func, {arg_ptr, fp});
            } else {
                // write to stdout: (write obj)
                llvm::FunctionCallee write_func = module->getOrInsertFunction(
                    "eshkol_write_value",
                    FunctionType::get(Type::getVoidTy(*context),
                        {PointerType::getUnqual(*context)}, false));
                builder->CreateCall(write_func, {arg_ptr});
            }
            co_return packUnspecifiedToTaggedValue();  // ADR-0024
        }

        // R7RS read: parse S-expression from port (or stdin)
        if (func_name == "read") {
            Value* arena_ptr = getArenaPtr();
            Value* fp;
            if (op->call_op.num_vars >= 1) {
                Value* port_arg = (co_await codegenASTTask(&op->call_op.variables[0]));
                Value* port_tagged = ensureTaggedValue(port_arg);
                fp = strio_->portFile(port_tagged, ESHKOL_PORT_INPUT_FLAG, "read");
            } else {
                // No port: the current input port (R7RS 6.13.2), which
                // `parameterize` may have rebound -- as read-char and
                // read-line already do. A null FILE* read stdin instead.
                FunctionCallee current_in = module->getOrInsertFunction(
                    "eshkol_runtime_current_input_fp",
                    FunctionType::get(PointerType::getUnqual(*context), {}, false));
                fp = builder->CreateCall(current_in, {});
            }
            Value* result_ptr = builder->CreateAlloca(tagged_value_type, nullptr, "read_result");
            llvm::FunctionCallee read_func = module->getOrInsertFunction("eshkol_read_sexpr",
                FunctionType::get(Type::getVoidTy(*context),
                    {PointerType::getUnqual(*context), PointerType::getUnqual(*context),
                     PointerType::getUnqual(*context)}, false));
            builder->CreateCall(read_func, {arena_ptr, fp, result_ptr});
            co_return builder->CreateLoad(tagged_value_type, result_ptr, "read_val");
        }

        // O(1) hash-table dispatch (10 builtins, zero precedence change)
        using DispatchFnExt25 = Value* (*)(EshkolLLVMCodeGen*, const eshkol_operations_t*);
        static const std::unordered_map<std::string_view, DispatchFnExt25> kBuiltinTableExt25Dispatch = {
            {"error", [](EshkolLLVMCodeGen* self, const eshkol_operations_t* op) -> Value* { return self->codegenError(op); }},
            {"error-object?", [](EshkolLLVMCodeGen* self, const eshkol_operations_t* op) -> Value* { return self->codegenErrorObjectPredicate(op); }},
            {"error-object-message", [](EshkolLLVMCodeGen* self, const eshkol_operations_t* op) -> Value* { return self->codegenErrorObjectAccessor(op, "eshkol_error_object_message", "error-object-message"); }},
            {"error-object-irritants", [](EshkolLLVMCodeGen* self, const eshkol_operations_t* op) -> Value* { return self->codegenErrorObjectAccessor(op, "eshkol_error_object_irritants", "error-object-irritants"); }},
            {"with-exception-handler", [](EshkolLLVMCodeGen* self, const eshkol_operations_t* op) -> Value* { return self->codegenWithExceptionHandler(op); }},
            {"raise-continuable", [](EshkolLLVMCodeGen* self, const eshkol_operations_t* op) -> Value* { return self->codegenRaiseContinuable(op); }},
            {"open-input-file", [](EshkolLLVMCodeGen* self, const eshkol_operations_t* op) -> Value* { return self->strio_->openInputFile(op); }},
            {"read-line", [](EshkolLLVMCodeGen* self, const eshkol_operations_t* op) -> Value* { return self->strio_->readLine(op); }},
            {"read-string", [](EshkolLLVMCodeGen* self, const eshkol_operations_t* op) -> Value* { return self->strio_->readString(op); }},
            {"close-port", [](EshkolLLVMCodeGen* self, const eshkol_operations_t* op) -> Value* { return self->strio_->closePort(op); }},
        };
        if (auto it = kBuiltinTableExt25Dispatch.find(func_name); it != kBuiltinTableExt25Dispatch.end()) {
            co_return it->second(this, op);
        }
        if (func_name == "close-input-port") co_return strio_->closePort(op);   // R7RS alias
        if (func_name == "close-output-port") co_return strio_->closePort(op);  // R7RS alias
        if (func_name == "eof-object?") co_return strio_->eofObject(op);
        // R7RS eof-object: returns the EOF sentinel value
        if (func_name == "eof-object") {
            Value* eof = llvm::ConstantAggregateZero::get(tagged_value_type);
            co_return builder->CreateInsertValue(eof,
                ConstantInt::get(int8_type, 0xFF), {0}, "eof_object");
        }
        // R7RS textual-port?: a port without the binary flag.
        if (func_name == "textual-port?") {
            TypedValue tv = (co_await codegenTypedASTTask(&op->call_op.variables[0]));
            if (!tv.llvm_value) co_return nullptr;
            Value* arg = typedValueToTaggedValue(tv);
            Value* type_tag = getTaggedValueType(arg);
            Value* port_flags = builder->CreateAnd(type_tag,
                ConstantInt::get(int8_type, ESHKOL_PORT_ANY_FLAG));
            Value* is_port = builder->CreateICmpNE(port_flags,
                ConstantInt::get(int8_type, 0));
            Value* binary_flag = builder->CreateAnd(type_tag,
                ConstantInt::get(int8_type, ESHKOL_PORT_BINARY_FLAG));
            Value* is_textual = builder->CreateAnd(is_port,
                builder->CreateICmpEQ(binary_flag, ConstantInt::get(int8_type, 0)));
            co_return packBoolToTaggedValue(is_textual);
        }
        // R7RS binary-port?: check port flag bits (0x50) AND binary flag (0x04)
        if (func_name == "binary-port?") {
            TypedValue tv = (co_await codegenTypedASTTask(&op->call_op.variables[0]));
            if (!tv.llvm_value) co_return nullptr;
            Value* arg = typedValueToTaggedValue(tv);
            Value* type_tag = getTaggedValueType(arg);
            // Must be a port (has 0x10 or 0x40 set)
            Value* port_flags = builder->CreateAnd(type_tag,
                ConstantInt::get(int8_type, ESHKOL_PORT_ANY_FLAG));
            Value* is_port = builder->CreateICmpNE(port_flags,
                ConstantInt::get(int8_type, 0));
            // Must have binary flag (0x04)
            Value* binary_flag = builder->CreateAnd(type_tag,
                ConstantInt::get(int8_type, ESHKOL_PORT_BINARY_FLAG));
            Value* has_binary = builder->CreateICmpNE(binary_flag,
                ConstantInt::get(int8_type, 0));
            Value* is_binary_port = builder->CreateAnd(is_port, has_binary);
            co_return packBoolToTaggedValue(is_binary_port);
        }
        // Binary I/O operations
        // O(1) hash-table dispatch (7 builtins, zero precedence change)
        using DispatchFnExt24 = Value* (*)(EshkolLLVMCodeGen*, const eshkol_operations_t*);
        static const std::unordered_map<std::string_view, DispatchFnExt24> kBuiltinTableExt24Dispatch = {
            {"open-binary-input-file", [](EshkolLLVMCodeGen* self, const eshkol_operations_t* op) -> Value* { return self->strio_->openBinaryInputFile(op); }},
            {"open-binary-output-file", [](EshkolLLVMCodeGen* self, const eshkol_operations_t* op) -> Value* { return self->strio_->openBinaryOutputFile(op); }},
            {"read-u8", [](EshkolLLVMCodeGen* self, const eshkol_operations_t* op) -> Value* { return self->strio_->readU8(op); }},
            {"peek-u8", [](EshkolLLVMCodeGen* self, const eshkol_operations_t* op) -> Value* { return self->strio_->peekU8(op); }},
            {"write-u8", [](EshkolLLVMCodeGen* self, const eshkol_operations_t* op) -> Value* { return self->strio_->writeU8(op); }},
            {"read-bytevector", [](EshkolLLVMCodeGen* self, const eshkol_operations_t* op) -> Value* { return self->strio_->readBytevector(op); }},
            {"write-bytevector", [](EshkolLLVMCodeGen* self, const eshkol_operations_t* op) -> Value* { return self->strio_->writeBytevector(op); }},
        };
        if (auto it = kBuiltinTableExt24Dispatch.find(func_name); it != kBuiltinTableExt24Dispatch.end()) {
            co_return it->second(this, op);
        }
        if (func_name == "u8-ready?") {
            // Like char-ready?, always return #t for file ports
            co_return packBoolToTaggedValue(ConstantInt::get(int1_type, 1));
        }
        // O(1) hash-table dispatch (9 builtins, zero precedence change)
        using DispatchFnExt23 = Value* (*)(EshkolLLVMCodeGen*, const eshkol_operations_t*);
        static const std::unordered_map<std::string_view, DispatchFnExt23> kBuiltinTableExt23Dispatch = {
            {"open-output-file", [](EshkolLLVMCodeGen* self, const eshkol_operations_t* op) -> Value* { return self->strio_->openOutputFile(op); }},
            {"open-output-file-append", [](EshkolLLVMCodeGen* self, const eshkol_operations_t* op) -> Value* { return self->strio_->openOutputFileAppend(op); }},
            {"write-string", [](EshkolLLVMCodeGen* self, const eshkol_operations_t* op) -> Value* { return self->strio_->writeString(op); }},
            {"write-line", [](EshkolLLVMCodeGen* self, const eshkol_operations_t* op) -> Value* { return self->strio_->writeLine(op); }},
            {"write-char", [](EshkolLLVMCodeGen* self, const eshkol_operations_t* op) -> Value* { return self->strio_->writeChar(op); }},
            {"flush-output-port", [](EshkolLLVMCodeGen* self, const eshkol_operations_t* op) -> Value* { return self->strio_->flushOutputPort(op); }},
            {"read-char", [](EshkolLLVMCodeGen* self, const eshkol_operations_t* op) -> Value* { return self->strio_->readChar(op); }},
            {"peek-char", [](EshkolLLVMCodeGen* self, const eshkol_operations_t* op) -> Value* { return self->strio_->peekChar(op); }},
            {"char-ready?", [](EshkolLLVMCodeGen* self, const eshkol_operations_t* op) -> Value* { return self->strio_->charReady(op); }},
        };
        if (auto it = kBuiltinTableExt23Dispatch.find(func_name); it != kBuiltinTableExt23Dispatch.end()) {
            co_return it->second(this, op);
        }

        // String port operations
        if (func_name == "open-input-string") {
            Value* arg = (co_await codegenASTTask(&op->call_op.variables[0]));
            Value* tagged = ensureTaggedValue(arg);
            // Extract string pointer from tagged value
            Value* str_ptr = builder->CreateIntToPtr(
                builder->CreateExtractValue(tagged, {4}), PointerType::getUnqual(*context));
            // Get string length via strlen
            llvm::FunctionCallee strlen_func = module->getOrInsertFunction("strlen",
                FunctionType::get(size_type, {PointerType::getUnqual(*context)}, false));
            Value* str_len_size = builder->CreateCall(strlen_func, {str_ptr});
            Value* str_len = str_len_size->getType() == int64_type
                ? str_len_size : builder->CreateZExt(str_len_size, int64_type);
            // Call runtime: eshkol_open_input_string(arena, str, len) -> FILE*
            llvm::FunctionCallee open_func = module->getOrInsertFunction("eshkol_open_input_string",
                FunctionType::get(PointerType::getUnqual(*context),
                    {PointerType::getUnqual(*context), PointerType::getUnqual(*context), int64_type}, false));
            Value* arena_ptr = getArenaPtr();
            Value* fp = builder->CreateCall(open_func, {arena_ptr, str_ptr, str_len});
            // Pack as input port tagged value. Start from ConstantAggregateZero
            // (not undef) so the i32 padding at field {3} is zero-initialised
            // along with the other scalars; leaving any field undef lets the
            // LLVM optimiser propagate garbage into downstream reads that
            // compare whole 16-byte tagged_value structs.
            Value* fp_int = builder->CreatePtrToInt(fp, int64_type);
            Value* result = llvm::ConstantAggregateZero::get(tagged_value_type);
            result = builder->CreateInsertValue(result,
                ConstantInt::get(int8_type, ESHKOL_VALUE_HEAP_PTR | 0x10), {0});
            result = builder->CreateInsertValue(result, fp_int, {4});
            co_return result;
        }
        if (func_name == "open-output-string") {
            // Call runtime: eshkol_open_output_string() -> FILE*
            llvm::FunctionCallee open_func = module->getOrInsertFunction("eshkol_open_output_string",
                FunctionType::get(PointerType::getUnqual(*context), {}, false));
            Value* fp = builder->CreateCall(open_func, {});
            // Pack as output port tagged value (ConstantAggregateZero base so
            // all non-explicitly-set fields including i32 padding are zero).
            Value* fp_int = builder->CreatePtrToInt(fp, int64_type);
            Value* result = llvm::ConstantAggregateZero::get(tagged_value_type);
            result = builder->CreateInsertValue(result,
                ConstantInt::get(int8_type, ESHKOL_VALUE_HEAP_PTR | 0x40), {0});
            result = builder->CreateInsertValue(result, fp_int, {4});
            co_return result;
        }
        if (func_name == "get-output-string") {
            Value* arg = (co_await codegenASTTask(&op->call_op.variables[0]));
            Value* tagged = ensureTaggedValue(arg);
            // Extract FILE* from port
            Value* fp_int = builder->CreateExtractValue(tagged, {4});
            Value* fp = builder->CreateIntToPtr(fp_int, PointerType::getUnqual(*context));
            // Call runtime: eshkol_get_output_string(arena, fp) -> string ptr
            llvm::FunctionCallee get_func = module->getOrInsertFunction("eshkol_get_output_string",
                FunctionType::get(PointerType::getUnqual(*context),
                    {PointerType::getUnqual(*context), PointerType::getUnqual(*context)}, false));
            Value* arena_ptr = getArenaPtr();
            Value* str_ptr = builder->CreateCall(get_func, {arena_ptr, fp});
            // Pack as string HEAP_PTR tagged value (zero-init all fields).
            Value* str_int = builder->CreatePtrToInt(str_ptr, int64_type);
            Value* result = llvm::ConstantAggregateZero::get(tagged_value_type);
            result = builder->CreateInsertValue(result,
                ConstantInt::get(int8_type, ESHKOL_VALUE_HEAP_PTR), {0});
            result = builder->CreateInsertValue(result, str_int, {4});
            co_return result;
        }
        if (func_name == "string-port?" || func_name == "input-port-open?" ||
            func_name == "output-port-open?") {
            Value* arg = (co_await codegenASTTask(&op->call_op.variables[0]));
            Value* tagged = ensureTaggedValue(arg);
            Value* type_tag = builder->CreateExtractValue(tagged, {0});
            Value* fp_int = builder->CreateExtractValue(tagged, {4});
            Value* fp = builder->CreateIntToPtr(fp_int, PointerType::getUnqual(*context));
            if (func_name == "string-port?") {
                FunctionCallee predicate = module->getOrInsertFunction(
                    "eshkol_runtime_port_is_string",
                    FunctionType::get(int32_type,
                        {PointerType::getUnqual(*context)}, false));
                Value* runtime_result = builder->CreateCall(predicate, {fp});
                co_return tagged_->packBool(builder->CreateICmpNE(runtime_result,
                    ConstantInt::get(int32_type, 0)));
            }

            const uint8_t direction = func_name == "input-port-open?" ? 0x10 : 0x40;
            Value* has_direction = builder->CreateICmpNE(
                builder->CreateAnd(type_tag, ConstantInt::get(int8_type, direction)),
                ConstantInt::get(int8_type, 0));
            FunctionCallee predicate = module->getOrInsertFunction(
                "eshkol_runtime_port_is_open",
                FunctionType::get(int32_type,
                    {PointerType::getUnqual(*context), int8_type}, false));
            Value* runtime_result = builder->CreateCall(predicate, {
                fp, ConstantInt::get(int8_type, direction)});
            Value* is_open = builder->CreateICmpNE(runtime_result,
                ConstantInt::get(int32_type, 0));
            co_return tagged_->packBool(builder->CreateAnd(has_direction, is_open));
        }

        // R7RS default port procedures (current-input/output/error-port).
        // The 0-arg form reads the runtime cell that backs the parameter
        // object. The 1-arg form is the SET path used by `parameterize`:
        // unwrap the supplied port's FILE* and write it into the cell.
        // Without the setter, `parameterize ((current-output-port p)) …`
        // was silently a no-op and `display` always wrote to stdout.
        if (func_name == "current-input-port" || func_name == "current-output-port" ||
            func_name == "current-error-port") {
            uint8_t port_type_tag = (func_name == "current-input-port")
                ? (uint8_t)(ESHKOL_VALUE_HEAP_PTR | 0x10)
                : (uint8_t)(ESHKOL_VALUE_HEAP_PTR | 0x40);

            const char* getter_name;
            const char* setter_name;
            if (func_name == "current-input-port") {
                getter_name = "eshkol_runtime_current_input_fp";
                setter_name = "eshkol_runtime_set_current_input_fp";
            } else if (func_name == "current-output-port") {
                getter_name = "eshkol_runtime_current_output_fp";
                setter_name = "eshkol_runtime_set_current_output_fp";
            } else {
                getter_name = "eshkol_runtime_current_error_fp";
                setter_name = "eshkol_runtime_set_current_error_fp";
            }

            // SETTER form: (current-output-port val) — used by parameterize
            if (op->call_op.num_vars >= 1) {
                TypedValue arg_tv = (co_await codegenTypedASTTask(&op->call_op.variables[0]));
                if (!arg_tv.llvm_value) co_return nullptr;
                Value* arg_tagged = typedValueToTaggedValue(arg_tv);
                // Unpack FILE* from the port's data field (offset {4}).
                Value* fp_int = builder->CreateExtractValue(arg_tagged, {4});
                Value* fp_ptr = builder->CreateIntToPtr(fp_int, builder->getPtrTy());

                FunctionType* setter_ft = FunctionType::get(
                    Type::getVoidTy(*context),
                    {PointerType::getUnqual(*context)}, false);
                FunctionCallee setter_fn = module->getOrInsertFunction(setter_name, setter_ft);
                builder->CreateCall(setter_fn, {fp_ptr});
                co_return packNullToTaggedValue();
            }

            // GETTER form: (current-output-port) — return current cell as port.
            FunctionType* getter_ft = FunctionType::get(
                PointerType::getUnqual(*context), {}, false);
            FunctionCallee getter_fn = module->getOrInsertFunction(getter_name, getter_ft);
            Value* file_ptr = builder->CreateCall(getter_fn, {});
            Value* file_int = builder->CreatePtrToInt(file_ptr, int64_type);

            Value* result = llvm::ConstantAggregateZero::get(tagged_value_type);
            result = builder->CreateInsertValue(result,
                ConstantInt::get(int8_type, port_type_tag), {0});
            result = builder->CreateInsertValue(result, file_int, {4});
            co_return result;
        }

        // R7RS port predicates
        if (func_name == "input-port?" || func_name == "output-port?" || func_name == "port?") {
            TypedValue tv = (co_await codegenTypedASTTask(&op->call_op.variables[0]));
            if (!tv.llvm_value) co_return nullptr;
            Value* arg = typedValueToTaggedValue(tv);
            Value* type_tag = builder->CreateExtractValue(arg, {0});
            Value* result;
            if (func_name == "input-port?") {
                result = builder->CreateICmpEQ(type_tag,
                    ConstantInt::get(int8_type, ESHKOL_VALUE_HEAP_PTR | 0x10));
            } else if (func_name == "output-port?") {
                result = builder->CreateICmpEQ(type_tag,
                    ConstantInt::get(int8_type, ESHKOL_VALUE_HEAP_PTR | 0x40));
            } else {
                // port? — true for both input and output ports
                Value* is_input = builder->CreateICmpEQ(type_tag,
                    ConstantInt::get(int8_type, ESHKOL_VALUE_HEAP_PTR | 0x10));
                Value* is_output = builder->CreateICmpEQ(type_tag,
                    ConstantInt::get(int8_type, ESHKOL_VALUE_HEAP_PTR | 0x40));
                result = builder->CreateOr(is_input, is_output);
            }
            co_return packBoolToTaggedValue(result);
        }

        // =========================================================================
        // R7RS FILE PORT WRAPPERS
        // =========================================================================
        // call-with-port: (call-with-port port proc) → call proc with port, close after
        if (func_name == "call-with-port") {
            Value* port_val = (co_await codegenASTTask(&op->call_op.variables[0]));
            if (!port_val) co_return nullptr;
            port_val = ensureTaggedValue(port_val);
            Value* proc_val = (co_await codegenASTTask(&op->call_op.variables[1]));
            if (!proc_val) co_return nullptr;
            proc_val = ensureTaggedValue(proc_val);
            Value* close_fp_int = builder->CreateExtractValue(port_val, {4});
            Value* close_fp = builder->CreateIntToPtr(close_fp_int, PointerType::getUnqual(*context));
            pushPortCleanupWind(close_fp);
            Value* result = codegenClosureCall(proc_val, {port_val}, "call-with-port");
            popPortCleanupWindAndClose(close_fp);
            co_return ensureTaggedValue(result);
        }
        // call-with-input-file: (call-with-input-file filename proc)
        if (func_name == "call-with-input-file") {
            Value* filename = (co_await codegenASTTask(&op->call_op.variables[0]));
            if (!filename) co_return nullptr;
            Value* filename_tagged = ensureTaggedValue(filename);
            // Open file
            Value* port_val = strio_->openInputFile(op, true);
            if (!port_val) co_return nullptr;
            // Call proc with port
            Value* proc_val = (co_await codegenASTTask(&op->call_op.variables[1]));
            if (!proc_val) co_return nullptr;
            proc_val = ensureTaggedValue(proc_val);
            Value* close_fp_int = builder->CreateExtractValue(port_val, {4});
            Value* close_fp = builder->CreateIntToPtr(close_fp_int, PointerType::getUnqual(*context));
            pushPortCleanupWind(close_fp);
            Value* result = codegenClosureCall(proc_val, {port_val}, "call-with-input-file");
            popPortCleanupWindAndClose(close_fp);
            co_return ensureTaggedValue(result);
        }
        // call-with-output-file: (call-with-output-file filename proc)
        if (func_name == "call-with-output-file") {
            Value* filename = (co_await codegenASTTask(&op->call_op.variables[0]));
            if (!filename) co_return nullptr;
            Value* filename_tagged = ensureTaggedValue(filename);
            Value* port_val = strio_->openOutputFile(op, true);
            if (!port_val) co_return nullptr;
            Value* proc_val = (co_await codegenASTTask(&op->call_op.variables[1]));
            if (!proc_val) co_return nullptr;
            proc_val = ensureTaggedValue(proc_val);
            Value* close_fp_int = builder->CreateExtractValue(port_val, {4});
            Value* close_fp = builder->CreateIntToPtr(close_fp_int, PointerType::getUnqual(*context));
            pushPortCleanupWind(close_fp);
            Value* result = codegenClosureCall(proc_val, {port_val}, "call-with-output-file");
            popPortCleanupWindAndClose(close_fp);
            co_return ensureTaggedValue(result);
        }
        // with-input-from-file: (with-input-from-file filename thunk)
        // Opens file, temporarily rebinds current-input-port, calls thunk,
        // restores the previous current port, closes, and returns the result.
        if (func_name == "with-input-from-file") {
            Value* port_val = strio_->openInputFile(op, true);
            if (!port_val) co_return nullptr;
            Value* thunk_val = (co_await codegenASTTask(&op->call_op.variables[1]));
            if (!thunk_val) co_return nullptr;
            thunk_val = ensureTaggedValue(thunk_val);
            Value* fp_int = builder->CreateExtractValue(port_val, {4});
            Value* fp = builder->CreateIntToPtr(fp_int, PointerType::getUnqual(*context));
            FunctionType* getter_type = FunctionType::get(
                PointerType::getUnqual(*context), {}, false);
            FunctionType* setter_type = FunctionType::get(Type::getVoidTy(*context),
                {PointerType::getUnqual(*context)}, false);
            FunctionCallee getter = module->getOrInsertFunction(
                "eshkol_runtime_current_input_fp", getter_type);
            FunctionCallee setter = module->getOrInsertFunction(
                "eshkol_runtime_set_current_input_fp", setter_type);
            Value* previous = builder->CreateCall(getter, {}, "previous_input_port");
            builder->CreateCall(setter, {fp});
            Value* result = codegenClosureCall(thunk_val, {}, "with-input-from-file");
            builder->CreateCall(setter, {previous});
            FunctionCallee close_fn = module->getOrInsertFunction(
                "eshkol_runtime_close_port", FunctionType::get(int32_type,
                    {PointerType::getUnqual(*context)}, false));
            builder->CreateCall(close_fn, {fp});
            co_return ensureTaggedValue(result);
        }
        // with-output-to-file: (with-output-to-file filename thunk)
        if (func_name == "with-output-to-file") {
            Value* port_val = strio_->openOutputFile(op, true);
            if (!port_val) co_return nullptr;
            Value* thunk_val = (co_await codegenASTTask(&op->call_op.variables[1]));
            if (!thunk_val) co_return nullptr;
            thunk_val = ensureTaggedValue(thunk_val);
            Value* fp_int = builder->CreateExtractValue(port_val, {4});
            Value* fp = builder->CreateIntToPtr(fp_int, PointerType::getUnqual(*context));
            FunctionType* getter_type = FunctionType::get(
                PointerType::getUnqual(*context), {}, false);
            FunctionType* setter_type = FunctionType::get(Type::getVoidTy(*context),
                {PointerType::getUnqual(*context)}, false);
            FunctionCallee getter = module->getOrInsertFunction(
                "eshkol_runtime_current_output_fp", getter_type);
            FunctionCallee setter = module->getOrInsertFunction(
                "eshkol_runtime_set_current_output_fp", setter_type);
            Value* previous = builder->CreateCall(getter, {}, "previous_output_port");
            builder->CreateCall(setter, {fp});
            Value* result = codegenClosureCall(thunk_val, {}, "with-output-to-file");
            builder->CreateCall(setter, {previous});
            FunctionCallee close_fn = module->getOrInsertFunction(
                "eshkol_runtime_close_port", FunctionType::get(int32_type,
                    {PointerType::getUnqual(*context)}, false));
            builder->CreateCall(close_fn, {fp});
            co_return ensureTaggedValue(result);
        }

        // =========================================================================
        // SYSTEM & ENVIRONMENT OPERATIONS (delegated to SystemCodegen)
        // =========================================================================
        if (func_name == "getenv") co_return system_->getenv(op);
        if (func_name == "get-environment-variable") co_return system_->getenv(op);  // R7RS alias
        // O(1) hash-table dispatch (7 builtins, zero precedence change)
        using DispatchFnExt22 = Value* (*)(EshkolLLVMCodeGen*, const eshkol_operations_t*);
        static const std::unordered_map<std::string_view, DispatchFnExt22> kBuiltinTableExt22Dispatch = {
            {"setenv", [](EshkolLLVMCodeGen* self, const eshkol_operations_t* op) -> Value* { return self->system_->setenv(op); }},
            {"unsetenv", [](EshkolLLVMCodeGen* self, const eshkol_operations_t* op) -> Value* { return self->system_->unsetenv(op); }},
            {"system", [](EshkolLLVMCodeGen* self, const eshkol_operations_t* op) -> Value* { return self->system_->systemCall(op); }},
            {"sleep", [](EshkolLLVMCodeGen* self, const eshkol_operations_t* op) -> Value* { return self->system_->sleep(op); }},
            {"current-seconds", [](EshkolLLVMCodeGen* self, const eshkol_operations_t* op) -> Value* { return self->system_->currentSeconds(op); }},
            {"current-time", [](EshkolLLVMCodeGen* self, const eshkol_operations_t* op) -> Value* { return self->system_->currentTime(op); }},
            {"current-time-ms", [](EshkolLLVMCodeGen* self, const eshkol_operations_t* op) -> Value* { return self->system_->currentTimeMs(op); }},
        };
        if (auto it = kBuiltinTableExt22Dispatch.find(func_name); it != kBuiltinTableExt22Dispatch.end()) {
            co_return it->second(this, op);
        }
        // Algebraic effects (ADR-0045): the handler context is thread dynamic
        // state held by the runtime (runtime_continuations.cpp), read and
        // written through an entry-block slot.
        if (func_name == "%effect-context" && op->call_op.num_vars == 0) {
            Value* slot = createEntryBlockTaggedSlot("effect_context");
            builder->CreateStore(Constant::getNullValue(tagged_value_type), slot);
            FunctionCallee get = module->getOrInsertFunction("eshkol_effect_context_get",
                FunctionType::get(Type::getVoidTy(*context), {PointerType::getUnqual(*context)}, false));
            builder->CreateCall(get, {slot});
            co_return builder->CreateLoad(tagged_value_type, slot, "effect_context_value");
        }
        if (func_name == "%effect-context-set!" && op->call_op.num_vars == 1) {
            Value* v = (co_await codegenASTTask(&op->call_op.variables[0]));
            if (!v) co_return nullptr;
            v = ensureTaggedValue(v);
            Value* slot = createEntryBlockTaggedSlot("effect_context_new");
            builder->CreateStore(v, slot);
            FunctionCallee set = module->getOrInsertFunction("eshkol_effect_context_set",
                FunctionType::get(Type::getVoidTy(*context), {PointerType::getUnqual(*context)}, false));
            builder->CreateCall(set, {slot});
            co_return v;
        }
        if (func_name == "current-time-ns") co_return system_->currentTimeNs(op);
        if (func_name == "exit") co_return system_->exitProgram(op);
        if (func_name == "command-line") co_return system_->commandLine(op);
        // R7RS current-second: returns inexact TAI seconds
        if (func_name == "current-second") {
            Value* result = system_->currentSeconds(op);
            if (!result) co_return nullptr;
            // Convert integer seconds to inexact (double)
            Value* int_val = safeExtractInt64(result);
            Value* dbl_val = builder->CreateSIToFP(int_val, double_type);
            co_return packDoubleToTaggedValue(dbl_val);
        }
        // R7RS current-jiffy: high-resolution monotonic clock as exact integer
        if (func_name == "current-jiffy") co_return system_->currentTimeNs(op);

        // (time expr) — measure wall-clock elapsed time of a single sub-form,
        // print it to stderr, and return expr's value. This is a special form
        // (not a closure) because we need to compile expr AT the call site so
        // its side effects and timing are directly measured — not after a
        // closure thunk is built.
        //
        // Implementation: wrap the sub-expression with current-jiffy reads
        // before and after, format the delta as milliseconds, print it, and
        // return the original expr value. The delta is an i64 nanoseconds,
        // cast to double and divided by 1e6 for the ms display. Output goes
        // to stderr via the existing eshkol_display_* runtime helpers — this
        // keeps the measurement out-of-band from the program's stdout.
        if (func_name == "time" && op->call_op.num_vars == 1) {
            // Capture start time.
            Value* start_tagged = system_->currentTimeNs(op);
            if (!start_tagged) co_return nullptr;
            Value* start_ns = safeExtractInt64(start_tagged);

            // Compile the inner expression.
            TypedValue tv = (co_await codegenTypedASTTask(&op->call_op.variables[0]));
            if (!tv.llvm_value) co_return nullptr;
            Value* result = typedValueToTaggedValue(tv);

            // Capture end time.
            Value* end_tagged = system_->currentTimeNs(op);
            if (!end_tagged) co_return nullptr;
            Value* end_ns = safeExtractInt64(end_tagged);

            // elapsed_ms_f = (end - start) / 1e6   (as double)
            Value* elapsed_ns = builder->CreateSub(end_ns, start_ns, "time_elapsed_ns");
            Value* elapsed_ns_f = builder->CreateSIToFP(elapsed_ns, double_type);
            Value* ms_divisor = ConstantFP::get(double_type, 1e6);
            Value* elapsed_ms = builder->CreateFDiv(elapsed_ns_f, ms_divisor, "time_elapsed_ms");

            // Emit printf("time: %g ms\n", elapsed_ms) — stdout so the
            // timing is visible in the default JIT session without having
            // to resolve the macOS `__stderrp` vs Linux `stderr` ABI
            // variation at module-load time.
            PointerType* ptr_ty = PointerType::getUnqual(*context);
            Value* fmt = eshkol::llvm_compat::createGlobalString(*builder,
                "time: %g ms\n", "time_fmt");
            FunctionType* printf_ty = FunctionType::get(
                int32_type, {ptr_ty}, true /* varargs */);
            FunctionCallee printf_fn =
                module->getOrInsertFunction("printf", printf_ty);
            builder->CreateCall(printf_fn, {fmt, elapsed_ms});

            co_return result;
        }
        // R7RS jiffies-per-second: 1000000000 (nanosecond resolution)
        if (func_name == "jiffies-per-second") {
            co_return packInt64ToTaggedValue(ConstantInt::get(int64_type, 1000000000LL));
        }
        // R7RS emergency-exit: immediate termination without cleanup
        if (func_name == "emergency-exit") {
            if (op->call_op.num_vars > 1) {
                eshkol_arity_error_current("emergency-exit accepts at most one status");
                co_return nullptr;
            }
            Value* exit_code = ConstantInt::get(int32_type, 0);
            if (op->call_op.num_vars == 1) {
                TypedValue tv = (co_await codegenTypedASTTask(&op->call_op.variables[0]));
                if (!tv.llvm_value) co_return nullptr;
                exit_code = system_->unpackExitCode(typedValueToTaggedValue(tv));
                if (!exit_code) co_return nullptr;
            }
            if (canEmitCoverageHooks(builder->GetInsertBlock()->getParent())) {
                // _exit bypasses C++ destructors, so buffered coverage records
                // must be flushed here. The exec-call hook used to do this on
                // every execution of the call site; it is now guarded to run
                // once per site, which would miss a site that is reached again
                // after its first execution did not terminate the process.
                llvm::FunctionCallee flush_func = module->getOrInsertFunction(
                    "eshkol_language_coverage_flush",
                    FunctionType::get(void_type, {}, false));
                builder->CreateCall(flush_func, {});
            }
            llvm::FunctionCallee exit_func = module->getOrInsertFunction("_exit",
                FunctionType::get(void_type, {int32_type}, false));
            builder->CreateCall(exit_func, {exit_code});
            builder->CreateUnreachable();
            eshkol::continueAfterNoReturn(*builder, "post_exit");
            co_return packNullToTaggedValue();
        }

        // =========================================================================
        // FILE SYSTEM OPERATIONS (delegated to SystemCodegen)
        // =========================================================================
        // O(1) hash-table dispatch (131 builtins, zero precedence change)
        using DispatchFn4 = Value* (*)(EshkolLLVMCodeGen*, const eshkol_operations_t*);
        static const std::unordered_map<std::string_view, DispatchFn4> kBuiltinTable4Dispatch = {
            {"file-exists?", [](EshkolLLVMCodeGen* self, const eshkol_operations_t* op) -> Value* { return self->system_->fileExists(op); }},
            {"file-readable?", [](EshkolLLVMCodeGen* self, const eshkol_operations_t* op) -> Value* { return self->system_->fileReadable(op); }},
            {"file-writable?", [](EshkolLLVMCodeGen* self, const eshkol_operations_t* op) -> Value* { return self->system_->fileWritable(op); }},
            {"file-delete", [](EshkolLLVMCodeGen* self, const eshkol_operations_t* op) -> Value* { return self->system_->fileDelete(op); }},
            {"delete-file", [](EshkolLLVMCodeGen* self, const eshkol_operations_t* op) -> Value* { return self->system_->fileDelete(op); }},
            {"file-rename", [](EshkolLLVMCodeGen* self, const eshkol_operations_t* op) -> Value* { return self->system_->fileRename(op); }},
            {"file-size", [](EshkolLLVMCodeGen* self, const eshkol_operations_t* op) -> Value* { return self->system_->fileSize(op); }},
            {"directory-exists?", [](EshkolLLVMCodeGen* self, const eshkol_operations_t* op) -> Value* { return self->system_->directoryExists(op); }},
            {"make-directory", [](EshkolLLVMCodeGen* self, const eshkol_operations_t* op) -> Value* { return self->system_->makeDirectory(op); }},
            {"delete-directory", [](EshkolLLVMCodeGen* self, const eshkol_operations_t* op) -> Value* { return self->system_->deleteDirectory(op); }},
            {"directory-list", [](EshkolLLVMCodeGen* self, const eshkol_operations_t* op) -> Value* { return self->system_->directoryList(op); }},
            {"current-directory", [](EshkolLLVMCodeGen* self, const eshkol_operations_t* op) -> Value* { return self->system_->currentDirectory(op); }},
            {"set-current-directory!", [](EshkolLLVMCodeGen* self, const eshkol_operations_t* op) -> Value* { return self->system_->setCurrentDirectory(op); }},
            {"read-file", [](EshkolLLVMCodeGen* self, const eshkol_operations_t* op) -> Value* { return self->system_->readFile(op); }},
            {"write-file", [](EshkolLLVMCodeGen* self, const eshkol_operations_t* op) -> Value* { return self->system_->writeFile(op); }},
            {"append-file", [](EshkolLLVMCodeGen* self, const eshkol_operations_t* op) -> Value* { return self->system_->appendFile(op); }},
            {"os-type", [](EshkolLLVMCodeGen* self, const eshkol_operations_t* op) -> Value* { return self->system_->osType(op); }},
            {"os-arch", [](EshkolLLVMCodeGen* self, const eshkol_operations_t* op) -> Value* { return self->system_->osArch(op); }},
            {"hostname", [](EshkolLLVMCodeGen* self, const eshkol_operations_t* op) -> Value* { return self->system_->hostnameBuiltin(op); }},
            {"username", [](EshkolLLVMCodeGen* self, const eshkol_operations_t* op) -> Value* { return self->system_->usernameBuiltin(op); }},
            {"cpu-count", [](EshkolLLVMCodeGen* self, const eshkol_operations_t* op) -> Value* { return self->system_->cpuCount(op); }},
            {"getpid", [](EshkolLLVMCodeGen* self, const eshkol_operations_t* op) -> Value* { return self->system_->getpidBuiltin(op); }},
            {"home-directory", [](EshkolLLVMCodeGen* self, const eshkol_operations_t* op) -> Value* { return self->system_->homeDirectory(op); }},
            {"current-timestamp", [](EshkolLLVMCodeGen* self, const eshkol_operations_t* op) -> Value* { return self->system_->currentTimestamp(op); }},
            {"format-iso8601", [](EshkolLLVMCodeGen* self, const eshkol_operations_t* op) -> Value* { return self->system_->formatIso8601(op); }},
            {"parse-iso8601", [](EshkolLLVMCodeGen* self, const eshkol_operations_t* op) -> Value* { return self->system_->parseIso8601(op); }},
            {"format-relative", [](EshkolLLVMCodeGen* self, const eshkol_operations_t* op) -> Value* { return self->system_->formatRelative(op); }},
            {"local-timezone-offset", [](EshkolLLVMCodeGen* self, const eshkol_operations_t* op) -> Value* { return self->system_->localTimezoneOffset(op); }},
            {"sleep-ms", [](EshkolLLVMCodeGen* self, const eshkol_operations_t* op) -> Value* { return self->system_->sleepMs(op); }},
            {"executable-exists?", [](EshkolLLVMCodeGen* self, const eshkol_operations_t* op) -> Value* { return self->system_->executableExists(op); }},
            {"executable-path", [](EshkolLLVMCodeGen* self, const eshkol_operations_t* op) -> Value* { return self->system_->executablePath(op); }},
            {"monotonic-time-ms", [](EshkolLLVMCodeGen* self, const eshkol_operations_t* op) -> Value* { return self->system_->monotonicTimeMs(op); }},
            {"__arena-used", [](EshkolLLVMCodeGen* self, const eshkol_operations_t* op) -> Value* { return self->system_->arenaUsed(op); }},
            {"ad-reset-counters!", [](EshkolLLVMCodeGen* self, const eshkol_operations_t* op) -> Value* { return self->system_->adResetCounters(op); }},
            {"ad-primal-calls", [](EshkolLLVMCodeGen* self, const eshkol_operations_t* op) -> Value* { return self->system_->adPrimalCalls(op); }},
            {"ad-reverse-passes", [](EshkolLLVMCodeGen* self, const eshkol_operations_t* op) -> Value* { return self->system_->adReversePasses(op); }},
            {"ad-tape-allocations", [](EshkolLLVMCodeGen* self, const eshkol_operations_t* op) -> Value* { return self->system_->adTapeAllocations(op); }},
            {"ad-scalar-ad-nodes", [](EshkolLLVMCodeGen* self, const eshkol_operations_t* op) -> Value* { return self->system_->adScalarAdNodes(op); }},
            {"ad-tensor-ad-nodes", [](EshkolLLVMCodeGen* self, const eshkol_operations_t* op) -> Value* { return self->system_->adTensorAdNodes(op); }},
            {"ad-finite-difference-evals", [](EshkolLLVMCodeGen* self, const eshkol_operations_t* op) -> Value* { return self->system_->adFiniteDifferenceEvals(op); }},
            {"ad-note-finite-difference!", [](EshkolLLVMCodeGen* self, const eshkol_operations_t* op) -> Value* { return self->system_->adNoteFiniteDifference(op); }},
            {"ad-counters", [](EshkolLLVMCodeGen* self, const eshkol_operations_t* op) -> Value* { return self->system_->adCounters(op); }},
            {"temp-directory", [](EshkolLLVMCodeGen* self, const eshkol_operations_t* op) -> Value* { return self->system_->tempDirectory(op); }},
            {"prevent-sleep", [](EshkolLLVMCodeGen* self, const eshkol_operations_t* op) -> Value* { return self->system_->preventSleep(op); }},
            {"allow-sleep", [](EshkolLLVMCodeGen* self, const eshkol_operations_t* op) -> Value* { return self->system_->allowSleep(op); }},
            {"path-join", [](EshkolLLVMCodeGen* self, const eshkol_operations_t* op) -> Value* { return self->system_->pathJoin(op); }},
            {"path-dirname", [](EshkolLLVMCodeGen* self, const eshkol_operations_t* op) -> Value* { return self->system_->pathDirname(op); }},
            {"path-basename", [](EshkolLLVMCodeGen* self, const eshkol_operations_t* op) -> Value* { return self->system_->pathBasename(op); }},
            {"path-extname", [](EshkolLLVMCodeGen* self, const eshkol_operations_t* op) -> Value* { return self->system_->pathExtname(op); }},
            {"path-is-absolute?", [](EshkolLLVMCodeGen* self, const eshkol_operations_t* op) -> Value* { return self->system_->pathIsAbsolute(op); }},
            {"path-normalize", [](EshkolLLVMCodeGen* self, const eshkol_operations_t* op) -> Value* { return self->system_->pathNormalize(op); }},
            {"realpath", [](EshkolLLVMCodeGen* self, const eshkol_operations_t* op) -> Value* { return self->system_->realpathBuiltin(op); }},
            {"file-stat", [](EshkolLLVMCodeGen* self, const eshkol_operations_t* op) -> Value* { return self->system_->fileStat(op); }},
            {"file-copy", [](EshkolLLVMCodeGen* self, const eshkol_operations_t* op) -> Value* { return self->system_->fileCopy(op); }},
            {"mkdir-recursive", [](EshkolLLVMCodeGen* self, const eshkol_operations_t* op) -> Value* { return self->system_->mkdirRecursive(op); }},
            {"mkdtemp", [](EshkolLLVMCodeGen* self, const eshkol_operations_t* op) -> Value* { return self->system_->mkdtempBuiltin(op); }},
            {"make-temp-file", [](EshkolLLVMCodeGen* self, const eshkol_operations_t* op) -> Value* { return self->system_->makeTempFile(op); }},
            {"make-temp-dir", [](EshkolLLVMCodeGen* self, const eshkol_operations_t* op) -> Value* { return self->system_->makeTempDir(op); }},
            {"directory-delete-recursive", [](EshkolLLVMCodeGen* self, const eshkol_operations_t* op) -> Value* { return self->system_->directoryDeleteRecursive(op); }},
            {"shell-quote", [](EshkolLLVMCodeGen* self, const eshkol_operations_t* op) -> Value* { return self->system_->shellQuote(op); }},
            {"fork", [](EshkolLLVMCodeGen* self, const eshkol_operations_t* op) -> Value* { return self->system_->forkBuiltin(op); }},
            {"execv", [](EshkolLLVMCodeGen* self, const eshkol_operations_t* op) -> Value* { return self->system_->execvBuiltin(op); }},
            {"process-spawn", [](EshkolLLVMCodeGen* self, const eshkol_operations_t* op) -> Value* { return self->system_->processSpawn(op); }},
            {"process-wait", [](EshkolLLVMCodeGen* self, const eshkol_operations_t* op) -> Value* { return self->system_->processWait(op); }},
            {"poll-fd", [](EshkolLLVMCodeGen* self, const eshkol_operations_t* op) -> Value* { return self->system_->pollFd(op); }},
            {"file-chmod", [](EshkolLLVMCodeGen* self, const eshkol_operations_t* op) -> Value* { return self->system_->fileChmod(op); }},
            {"symlink-create", [](EshkolLLVMCodeGen* self, const eshkol_operations_t* op) -> Value* { return self->system_->symlinkCreate(op); }},
            {"symlink-read", [](EshkolLLVMCodeGen* self, const eshkol_operations_t* op) -> Value* { return self->system_->symlinkRead(op); }},
            {"directory-walk", [](EshkolLLVMCodeGen* self, const eshkol_operations_t* op) -> Value* { return self->system_->directoryWalk(op); }},
            {"mkstemp", [](EshkolLLVMCodeGen* self, const eshkol_operations_t* op) -> Value* { return self->system_->mkstempBuiltin(op); }},
            {"process-kill", [](EshkolLLVMCodeGen* self, const eshkol_operations_t* op) -> Value* { return self->system_->processKill(op); }},
            {"file-mtime", [](EshkolLLVMCodeGen* self, const eshkol_operations_t* op) -> Value* { return self->system_->fileMtime(op); }},
            {"file-atime", [](EshkolLLVMCodeGen* self, const eshkol_operations_t* op) -> Value* { return self->system_->fileAtime(op); }},
            {"file-lock", [](EshkolLLVMCodeGen* self, const eshkol_operations_t* op) -> Value* { return self->system_->fileLock(op); }},
            {"file-unlock", [](EshkolLLVMCodeGen* self, const eshkol_operations_t* op) -> Value* { return self->system_->fileUnlock(op); }},
            {"path-relative", [](EshkolLLVMCodeGen* self, const eshkol_operations_t* op) -> Value* { return self->system_->pathRelative(op); }},
            {"path-resolve", [](EshkolLLVMCodeGen* self, const eshkol_operations_t* op) -> Value* { return self->system_->pathResolve(op); }},
            {"glob-expand", [](EshkolLLVMCodeGen* self, const eshkol_operations_t* op) -> Value* { return self->system_->globExpand(op); }},
            {"glob-match", [](EshkolLLVMCodeGen* self, const eshkol_operations_t* op) -> Value* { return self->system_->globMatch(op); }},
            {"process-setpgid", [](EshkolLLVMCodeGen* self, const eshkol_operations_t* op) -> Value* { return self->system_->processSetpgid(op); }},
            {"process-kill-tree", [](EshkolLLVMCodeGen* self, const eshkol_operations_t* op) -> Value* { return self->system_->processKillTree(op); }},
            {"process-spawn-pty", [](EshkolLLVMCodeGen* self, const eshkol_operations_t* op) -> Value* { return self->system_->processSpawnPty(op); }},
            {"process-read-nonblocking", [](EshkolLLVMCodeGen* self, const eshkol_operations_t* op) -> Value* { return self->system_->processReadNonblocking(op); }},
            {"process-pid", [](EshkolLLVMCodeGen* self, const eshkol_operations_t* op) -> Value* { return self->system_->processPid(op); }},
            {"file-mmap", [](EshkolLLVMCodeGen* self, const eshkol_operations_t* op) -> Value* { return self->system_->fileMmap(op); }},
            {"file-munmap", [](EshkolLLVMCodeGen* self, const eshkol_operations_t* op) -> Value* { return self->system_->fileMunmap(op); }},
            {"unix-socket-connect", [](EshkolLLVMCodeGen* self, const eshkol_operations_t* op) -> Value* { return self->system_->unixSocketConnect(op); }},
            {"socket-send", [](EshkolLLVMCodeGen* self, const eshkol_operations_t* op) -> Value* { return self->system_->socketSend(op); }},
            {"socket-recv", [](EshkolLLVMCodeGen* self, const eshkol_operations_t* op) -> Value* { return self->system_->socketRecv(op); }},
            {"socket-close", [](EshkolLLVMCodeGen* self, const eshkol_operations_t* op) -> Value* { return self->system_->socketClose(op); }},
            {"term-set-scroll-region", [](EshkolLLVMCodeGen* self, const eshkol_operations_t* op) -> Value* { return self->system_->termSetScrollRegion(op); }},
            {"term-reset-scroll-region", [](EshkolLLVMCodeGen* self, const eshkol_operations_t* op) -> Value* { return self->system_->termResetScrollRegion(op); }},
            {"term-enable-mouse", [](EshkolLLVMCodeGen* self, const eshkol_operations_t* op) -> Value* { return self->system_->termEnableMouse(op); }},
            {"term-disable-mouse", [](EshkolLLVMCodeGen* self, const eshkol_operations_t* op) -> Value* { return self->system_->termDisableMouse(op); }},
            {"term-read-mouse-event", [](EshkolLLVMCodeGen* self, const eshkol_operations_t* op) -> Value* { return self->system_->termReadMouseEvent(op); }},
            {"term-enable-alternate-screen", [](EshkolLLVMCodeGen* self, const eshkol_operations_t* op) -> Value* { return self->system_->termEnableAlternateScreen(op); }},
            {"term-disable-alternate-screen", [](EshkolLLVMCodeGen* self, const eshkol_operations_t* op) -> Value* { return self->system_->termDisableAlternateScreen(op); }},
            {"term-clipboard-write", [](EshkolLLVMCodeGen* self, const eshkol_operations_t* op) -> Value* { return self->system_->termClipboardWrite(op); }},
            {"term-clipboard-read", [](EshkolLLVMCodeGen* self, const eshkol_operations_t* op) -> Value* { return self->system_->termClipboardRead(op); }},
            {"term-hyperlink", [](EshkolLLVMCodeGen* self, const eshkol_operations_t* op) -> Value* { return self->system_->termHyperlink(op); }},
            {"term-detect-capabilities", [](EshkolLLVMCodeGen* self, const eshkol_operations_t* op) -> Value* { return self->system_->termDetectCapabilities(op); }},
            {"term-bell", [](EshkolLLVMCodeGen* self, const eshkol_operations_t* op) -> Value* { return self->system_->termBell(op); }},
            {"fs-watch-native", [](EshkolLLVMCodeGen* self, const eshkol_operations_t* op) -> Value* { return self->system_->fsWatchNative(op); }},
            {"fs-watch-recursive", [](EshkolLLVMCodeGen* self, const eshkol_operations_t* op) -> Value* { return self->system_->fsWatchRecursive(op); }},
            {"fs-watch-poll", [](EshkolLLVMCodeGen* self, const eshkol_operations_t* op) -> Value* { return self->system_->fsWatchPoll(op); }},
            {"fs-unwatch", [](EshkolLLVMCodeGen* self, const eshkol_operations_t* op) -> Value* { return self->system_->fsUnwatch(op); }},
            {"ansi-strip", [](EshkolLLVMCodeGen* self, const eshkol_operations_t* op) -> Value* { return self->system_->ansiStrip(op); }},
            {"string-display-width", [](EshkolLLVMCodeGen* self, const eshkol_operations_t* op) -> Value* { return self->system_->stringDisplayWidth(op); }},
            {"string-truncate-display", [](EshkolLLVMCodeGen* self, const eshkol_operations_t* op) -> Value* { return self->system_->stringTruncateDisplay(op); }},
            {"url-encode", [](EshkolLLVMCodeGen* self, const eshkol_operations_t* op) -> Value* { return self->system_->urlEncode(op); }},
            {"url-decode", [](EshkolLLVMCodeGen* self, const eshkol_operations_t* op) -> Value* { return self->system_->urlDecode(op); }},
            {"url-parse", [](EshkolLLVMCodeGen* self, const eshkol_operations_t* op) -> Value* { return self->system_->urlParse(op); }},
            {"base64-encode-string", [](EshkolLLVMCodeGen* self, const eshkol_operations_t* op) -> Value* { return self->system_->base64EncodeString(op); }},
            {"base64-decode-string", [](EshkolLLVMCodeGen* self, const eshkol_operations_t* op) -> Value* { return self->system_->base64DecodeString(op); }},
            {"base64url-encode", [](EshkolLLVMCodeGen* self, const eshkol_operations_t* op) -> Value* { return self->system_->base64urlEncode(op); }},
            {"base64url-decode", [](EshkolLLVMCodeGen* self, const eshkol_operations_t* op) -> Value* { return self->system_->base64urlDecode(op); }},
            {"uuid-v4", [](EshkolLLVMCodeGen* self, const eshkol_operations_t* op) -> Value* { return self->system_->uuidV4(op); }},
            {"constant-time-equal?", [](EshkolLLVMCodeGen* self, const eshkol_operations_t* op) -> Value* { return self->system_->constantTimeEqual(op); }},
            {"sha256-file", [](EshkolLLVMCodeGen* self, const eshkol_operations_t* op) -> Value* { return self->system_->sha256File(op); }},
            {"regex-compile", [](EshkolLLVMCodeGen* self, const eshkol_operations_t* op) -> Value* { return self->system_->regexCompile(op); }},
            {"regex-free", [](EshkolLLVMCodeGen* self, const eshkol_operations_t* op) -> Value* { return self->system_->regexFree(op); }},
            {"regex-match", [](EshkolLLVMCodeGen* self, const eshkol_operations_t* op) -> Value* { return self->system_->regexMatch(op); }},
            {"regex-match?", [](EshkolLLVMCodeGen* self, const eshkol_operations_t* op) -> Value* { return self->system_->regexMatchPredicate(op); }},
            {"regex-match-groups", [](EshkolLLVMCodeGen* self, const eshkol_operations_t* op) -> Value* { return self->system_->regexMatchGroups(op); }},
            {"regex-split", [](EshkolLLVMCodeGen* self, const eshkol_operations_t* op) -> Value* { return self->system_->regexSplit(op); }},
            {"diff-lines", [](EshkolLLVMCodeGen* self, const eshkol_operations_t* op) -> Value* { return self->system_->diffLines(op); }},
            {"fuzzy-match", [](EshkolLLVMCodeGen* self, const eshkol_operations_t* op) -> Value* { return self->system_->fuzzyMatch(op); }},
            {"semver-parse", [](EshkolLLVMCodeGen* self, const eshkol_operations_t* op) -> Value* { return self->system_->semverParse(op); }},
            {"semver-compare", [](EshkolLLVMCodeGen* self, const eshkol_operations_t* op) -> Value* { return self->system_->semverCompare(op); }},
            {"semver-satisfies?", [](EshkolLLVMCodeGen* self, const eshkol_operations_t* op) -> Value* { return self->system_->semverSatisfies(op); }},
            {"make-pipe", [](EshkolLLVMCodeGen* self, const eshkol_operations_t* op) -> Value* { return self->system_->makePipe(op); }},
        };
        if (auto it = kBuiltinTable4Dispatch.find(func_name); it != kBuiltinTable4Dispatch.end()) {
            co_return it->second(this, op);
        }
        /* ESH-0011 portable event loop. */
        // O(1) hash-table dispatch (6 builtins, zero precedence change)
        using DispatchFnExt21 = Value* (*)(EshkolLLVMCodeGen*, const eshkol_operations_t*);
        static const std::unordered_map<std::string_view, DispatchFnExt21> kBuiltinTableExt21Dispatch = {
            {"make-event-loop", [](EshkolLLVMCodeGen* self, const eshkol_operations_t* op) -> Value* { return self->system_->makeEventLoop(op); }},
            {"event-loop-add-fd!", [](EshkolLLVMCodeGen* self, const eshkol_operations_t* op) -> Value* { return self->system_->eventLoopAddFd(op); }},
            {"event-loop-remove-fd!", [](EshkolLLVMCodeGen* self, const eshkol_operations_t* op) -> Value* { return self->system_->eventLoopRemoveFd(op); }},
            {"event-loop-poll", [](EshkolLLVMCodeGen* self, const eshkol_operations_t* op) -> Value* { return self->system_->eventLoopPoll(op); }},
            {"event-loop-close", [](EshkolLLVMCodeGen* self, const eshkol_operations_t* op) -> Value* { return self->system_->eventLoopClose(op); }},
            {"event-loop-backend", [](EshkolLLVMCodeGen* self, const eshkol_operations_t* op) -> Value* { return self->system_->eventLoopBackend(op); }},
        };
        if (auto it = kBuiltinTableExt21Dispatch.find(func_name); it != kBuiltinTableExt21Dispatch.end()) {
            co_return it->second(this, op);
        }
        /* Stackful coroutines (inc/eshkol/core/coroutine.h). */
        // O(1) hash-table dispatch (105 builtins, zero precedence change)
        using DispatchFn5 = Value* (*)(EshkolLLVMCodeGen*, const eshkol_operations_t*);
        static const std::unordered_map<std::string_view, DispatchFn5> kBuiltinTable5Dispatch = {
            {"make-coroutine", [](EshkolLLVMCodeGen* self, const eshkol_operations_t* op) -> Value* { return self->system_->makeCoroutine(op); }},
            {"coroutine-resume", [](EshkolLLVMCodeGen* self, const eshkol_operations_t* op) -> Value* { return self->system_->coroutineResume(op); }},
            {"coroutine-raise", [](EshkolLLVMCodeGen* self, const eshkol_operations_t* op) -> Value* { return self->system_->coroutineRaise(op); }},
            {"coroutine-yield", [](EshkolLLVMCodeGen* self, const eshkol_operations_t* op) -> Value* { return self->system_->coroutineYield(op); }},
            {"coroutine-status", [](EshkolLLVMCodeGen* self, const eshkol_operations_t* op) -> Value* { return self->system_->coroutineStatus(op); }},
            {"coroutine-release!", [](EshkolLLVMCodeGen* self, const eshkol_operations_t* op) -> Value* { return self->system_->coroutineRelease(op); }},
            {"current-coroutine", [](EshkolLLVMCodeGen* self, const eshkol_operations_t* op) -> Value* { return self->system_->currentCoroutine(op); }},
            {"coroutine?", [](EshkolLLVMCodeGen* self, const eshkol_operations_t* op) -> Value* { return self->system_->coroutinePredicate(op); }},
            {"coroutine-stats", [](EshkolLLVMCodeGen* self, const eshkol_operations_t* op) -> Value* { return self->system_->coroutineStats(op); }},
            {"fd-write", [](EshkolLLVMCodeGen* self, const eshkol_operations_t* op) -> Value* { return self->system_->fdWrite(op); }},
            {"make-line-reader", [](EshkolLLVMCodeGen* self, const eshkol_operations_t* op) -> Value* { return self->system_->makeLineReader(op); }},
            {"line-reader-poll", [](EshkolLLVMCodeGen* self, const eshkol_operations_t* op) -> Value* { return self->system_->lineReaderPoll(op); }},
            {"line-reader-close", [](EshkolLLVMCodeGen* self, const eshkol_operations_t* op) -> Value* { return self->system_->lineReaderClose(op); }},
            {"fd-close", [](EshkolLLVMCodeGen* self, const eshkol_operations_t* op) -> Value* { return self->system_->fdClose(op); }},
            {"make-lru-cache", [](EshkolLLVMCodeGen* self, const eshkol_operations_t* op) -> Value* { return self->system_->makeLruCache(op); }},
            {"lru-get", [](EshkolLLVMCodeGen* self, const eshkol_operations_t* op) -> Value* { return self->system_->lruGet(op); }},
            {"lru-set!", [](EshkolLLVMCodeGen* self, const eshkol_operations_t* op) -> Value* { return self->system_->lruSet(op); }},
            {"lru-has?", [](EshkolLLVMCodeGen* self, const eshkol_operations_t* op) -> Value* { return self->system_->lruHas(op); }},
            {"lru-delete!", [](EshkolLLVMCodeGen* self, const eshkol_operations_t* op) -> Value* { return self->system_->lruDelete(op); }},
            {"lru-clear!", [](EshkolLLVMCodeGen* self, const eshkol_operations_t* op) -> Value* { return self->system_->lruClear(op); }},
            {"lru-size", [](EshkolLLVMCodeGen* self, const eshkol_operations_t* op) -> Value* { return self->system_->lruSize(op); }},
            {"_format-list", [](EshkolLLVMCodeGen* self, const eshkol_operations_t* op) -> Value* { return self->system_->formatList(op); }},
            {"http-server-create", [](EshkolLLVMCodeGen* self, const eshkol_operations_t* op) -> Value* { return self->system_->httpServerCreate(op); }},
            {"http-server-port", [](EshkolLLVMCodeGen* self, const eshkol_operations_t* op) -> Value* { return self->system_->httpServerPort(op); }},
            {"http-server-accept", [](EshkolLLVMCodeGen* self, const eshkol_operations_t* op) -> Value* { return self->system_->httpServerAccept(op); }},
            {"http-server-respond", [](EshkolLLVMCodeGen* self, const eshkol_operations_t* op) -> Value* { return self->system_->httpServerRespond(op); }},
            {"http-server-close", [](EshkolLLVMCodeGen* self, const eshkol_operations_t* op) -> Value* { return self->system_->httpServerClose(op); }},
            {"http-request", [](EshkolLLVMCodeGen* self, const eshkol_operations_t* op) -> Value* { return self->system_->httpRequest(op); }},
            {"websocket-connect", [](EshkolLLVMCodeGen* self, const eshkol_operations_t* op) -> Value* { return self->system_->websocketConnect(op); }},
            {"websocket-send", [](EshkolLLVMCodeGen* self, const eshkol_operations_t* op) -> Value* { return self->system_->websocketSend(op); }},
            {"websocket-send-binary", [](EshkolLLVMCodeGen* self, const eshkol_operations_t* op) -> Value* { return self->system_->websocketSendBinary(op); }},
            {"websocket-receive", [](EshkolLLVMCodeGen* self, const eshkol_operations_t* op) -> Value* { return self->system_->websocketReceive(op); }},
            {"websocket-close", [](EshkolLLVMCodeGen* self, const eshkol_operations_t* op) -> Value* { return self->system_->websocketClose(op); }},
            {"compression-available", [](EshkolLLVMCodeGen* self, const eshkol_operations_t* op) -> Value* { return self->system_->compressionAvailable(op); }},
            {"deflate", [](EshkolLLVMCodeGen* self, const eshkol_operations_t* op) -> Value* { return self->system_->deflateBuiltin(op); }},
            {"inflate", [](EshkolLLVMCodeGen* self, const eshkol_operations_t* op) -> Value* { return self->system_->inflateBuiltin(op); }},
            {"gzip", [](EshkolLLVMCodeGen* self, const eshkol_operations_t* op) -> Value* { return self->system_->gzipBuiltin(op); }},
            {"gunzip", [](EshkolLLVMCodeGen* self, const eshkol_operations_t* op) -> Value* { return self->system_->gunzipBuiltin(op); }},
            {"yoga-node-create", [](EshkolLLVMCodeGen* self, const eshkol_operations_t* op) -> Value* { return self->system_->yogaNodeCreate(op); }},
            {"yoga-node-set!", [](EshkolLLVMCodeGen* self, const eshkol_operations_t* op) -> Value* { return self->system_->yogaNodeSet(op); }},
            {"yoga-node-add-child!", [](EshkolLLVMCodeGen* self, const eshkol_operations_t* op) -> Value* { return self->system_->yogaNodeAddChild(op); }},
            {"yoga-node-calculate!", [](EshkolLLVMCodeGen* self, const eshkol_operations_t* op) -> Value* { return self->system_->yogaNodeCalculate(op); }},
            {"yoga-node-get-computed", [](EshkolLLVMCodeGen* self, const eshkol_operations_t* op) -> Value* { return self->system_->yogaNodeGetComputed(op); }},
            {"yoga-node-free!", [](EshkolLLVMCodeGen* self, const eshkol_operations_t* op) -> Value* { return self->system_->yogaNodeFree(op); }},
            {"ts-parser-new", [](EshkolLLVMCodeGen* self, const eshkol_operations_t* op) -> Value* { return self->system_->tsParserNew(op); }},
            {"ts-parser-free", [](EshkolLLVMCodeGen* self, const eshkol_operations_t* op) -> Value* { return self->system_->tsParserFree(op); }},
            {"ts-parse", [](EshkolLLVMCodeGen* self, const eshkol_operations_t* op) -> Value* { return self->system_->tsParse(op); }},
            {"ts-tree-free", [](EshkolLLVMCodeGen* self, const eshkol_operations_t* op) -> Value* { return self->system_->tsTreeFree(op); }},
            {"ts-node-type", [](EshkolLLVMCodeGen* self, const eshkol_operations_t* op) -> Value* { return self->system_->tsNodeType(op); }},
            {"ts-node-text", [](EshkolLLVMCodeGen* self, const eshkol_operations_t* op) -> Value* { return self->system_->tsNodeText(op); }},
            {"ts-node-children", [](EshkolLLVMCodeGen* self, const eshkol_operations_t* op) -> Value* { return self->system_->tsNodeChildren(op); }},
            {"ts-query-new", [](EshkolLLVMCodeGen* self, const eshkol_operations_t* op) -> Value* { return self->system_->tsQueryNew(op); }},
            {"ts-query-matches", [](EshkolLLVMCodeGen* self, const eshkol_operations_t* op) -> Value* { return self->system_->tsQueryMatches(op); }},
            {"ts-query-free", [](EshkolLLVMCodeGen* self, const eshkol_operations_t* op) -> Value* { return self->system_->tsQueryFree(op); }},
            {"ts-available", [](EshkolLLVMCodeGen* self, const eshkol_operations_t* op) -> Value* { return self->system_->tsAvailable(op); }},
            {"ts-tree-root", [](EshkolLLVMCodeGen* self, const eshkol_operations_t* op) -> Value* { return self->system_->tsTreeRoot(op); }},
            {"http-set-proxy", [](EshkolLLVMCodeGen* self, const eshkol_operations_t* op) -> Value* { return self->system_->httpSetProxy(op); }},
            {"http-set-tls-client-cert", [](EshkolLLVMCodeGen* self, const eshkol_operations_t* op) -> Value* { return self->system_->httpSetTlsClientCert(op); }},
            {"display-error", [](EshkolLLVMCodeGen* self, const eshkol_operations_t* op) -> Value* { return self->system_->displayError(op); }},
            {"string-ends-with?", [](EshkolLLVMCodeGen* self, const eshkol_operations_t* op) -> Value* { return self->system_->stringEndsWith(op); }},
            {"string-index-of", [](EshkolLLVMCodeGen* self, const eshkol_operations_t* op) -> Value* { return self->system_->stringIndexOf(op); }},
            {"string-pad-left", [](EshkolLLVMCodeGen* self, const eshkol_operations_t* op) -> Value* { return self->system_->stringPadLeft(op); }},
            {"string-pad-right", [](EshkolLLVMCodeGen* self, const eshkol_operations_t* op) -> Value* { return self->system_->stringPadRight(op); }},
            {"kb-save", [](EshkolLLVMCodeGen* self, const eshkol_operations_t* op) -> Value* { return self->system_->kbSave(op); }},
            {"kb-load", [](EshkolLLVMCodeGen* self, const eshkol_operations_t* op) -> Value* { return self->system_->kbLoad(op); }},
            {"tensor-token-estimate", [](EshkolLLVMCodeGen* self, const eshkol_operations_t* op) -> Value* { return self->system_->tensorTokenEstimate(op); }},
            {"fg-marginal", [](EshkolLLVMCodeGen* self, const eshkol_operations_t* op) -> Value* { return self->system_->fgMarginal(op); }},
            {"fg-entropy", [](EshkolLLVMCodeGen* self, const eshkol_operations_t* op) -> Value* { return self->system_->fgEntropy(op); }},
            {"free-energy-bethe", [](EshkolLLVMCodeGen* self, const eshkol_operations_t* op) -> Value* { return self->system_->freeEnergyBethe(op); }},
            {"kb-retract!", [](EshkolLLVMCodeGen* self, const eshkol_operations_t* op) -> Value* { return self->system_->kbRetract(op); }},
            {"make-substitution", [](EshkolLLVMCodeGen* self, const eshkol_operations_t* op) -> Value* { return self->system_->makeSubstitution(op); }},
            {"unify", [](EshkolLLVMCodeGen* self, const eshkol_operations_t* op) -> Value* { return self->system_->unifyBuiltin(op); }},
            {"walk", [](EshkolLLVMCodeGen* self, const eshkol_operations_t* op) -> Value* { return self->system_->walkBuiltin(op); }},
            {"make-fact", [](EshkolLLVMCodeGen* self, const eshkol_operations_t* op) -> Value* { return self->system_->makeFactBuiltin(op); }},
            {"make-kb", [](EshkolLLVMCodeGen* self, const eshkol_operations_t* op) -> Value* { return self->system_->makeKbBuiltin(op); }},
            {"kb-assert!", [](EshkolLLVMCodeGen* self, const eshkol_operations_t* op) -> Value* { return self->system_->kbAssertBuiltin(op); }},
            {"kb-query", [](EshkolLLVMCodeGen* self, const eshkol_operations_t* op) -> Value* { return self->system_->kbQueryBuiltin(op); }},
            {"make-factor-graph", [](EshkolLLVMCodeGen* self, const eshkol_operations_t* op) -> Value* { return self->system_->makeFactorGraphBuiltin(op); }},
            {"fg-add-factor!", [](EshkolLLVMCodeGen* self, const eshkol_operations_t* op) -> Value* { return self->system_->fgAddFactorBuiltin(op); }},
            {"fg-infer!", [](EshkolLLVMCodeGen* self, const eshkol_operations_t* op) -> Value* { return self->system_->fgInferBuiltin(op); }},
            {"free-energy", [](EshkolLLVMCodeGen* self, const eshkol_operations_t* op) -> Value* { return self->system_->freeEnergyBuiltin(op); }},
            {"expected-free-energy", [](EshkolLLVMCodeGen* self, const eshkol_operations_t* op) -> Value* { return self->system_->expectedFreeEnergyBuiltin(op); }},
            {"make-workspace", [](EshkolLLVMCodeGen* self, const eshkol_operations_t* op) -> Value* { return self->system_->makeWorkspaceBuiltin(op); }},
            {"ws-register!", [](EshkolLLVMCodeGen* self, const eshkol_operations_t* op) -> Value* { return self->system_->wsRegisterBuiltin(op); }},
            {"ws-step!", [](EshkolLLVMCodeGen* self, const eshkol_operations_t* op) -> Value* { return self->system_->wsStepBuiltin(op); }},
            {"ad-tape-new", [](EshkolLLVMCodeGen* self, const eshkol_operations_t* op) -> Value* { return self->system_->adTapeNew(op); }},
            {"ad-tape-release", [](EshkolLLVMCodeGen* self, const eshkol_operations_t* op) -> Value* { return self->system_->adTapeRelease(op); }},
            {"ad-const", [](EshkolLLVMCodeGen* self, const eshkol_operations_t* op) -> Value* { return self->system_->adConst(op); }},
            {"ad-var", [](EshkolLLVMCodeGen* self, const eshkol_operations_t* op) -> Value* { return self->system_->adVar(op); }},
            {"ad-add", [](EshkolLLVMCodeGen* self, const eshkol_operations_t* op) -> Value* { return self->system_->adBinaryOp(op, "eshkol_ad_add_sret"); }},
            {"ad-sub", [](EshkolLLVMCodeGen* self, const eshkol_operations_t* op) -> Value* { return self->system_->adBinaryOp(op, "eshkol_ad_sub_sret"); }},
            {"ad-mul", [](EshkolLLVMCodeGen* self, const eshkol_operations_t* op) -> Value* { return self->system_->adBinaryOp(op, "eshkol_ad_mul_sret"); }},
            {"ad-div", [](EshkolLLVMCodeGen* self, const eshkol_operations_t* op) -> Value* { return self->system_->adBinaryOp(op, "eshkol_ad_div_sret"); }},
            {"ad-pow", [](EshkolLLVMCodeGen* self, const eshkol_operations_t* op) -> Value* { return self->system_->adBinaryOp(op, "eshkol_ad_pow_sret"); }},
            {"ad-sin", [](EshkolLLVMCodeGen* self, const eshkol_operations_t* op) -> Value* { return self->system_->adUnaryOp(op, "eshkol_ad_sin_sret"); }},
            {"ad-cos", [](EshkolLLVMCodeGen* self, const eshkol_operations_t* op) -> Value* { return self->system_->adUnaryOp(op, "eshkol_ad_cos_sret"); }},
            {"ad-exp", [](EshkolLLVMCodeGen* self, const eshkol_operations_t* op) -> Value* { return self->system_->adUnaryOp(op, "eshkol_ad_exp_sret"); }},
            {"ad-log", [](EshkolLLVMCodeGen* self, const eshkol_operations_t* op) -> Value* { return self->system_->adUnaryOp(op, "eshkol_ad_log_sret"); }},
            {"ad-sqrt", [](EshkolLLVMCodeGen* self, const eshkol_operations_t* op) -> Value* { return self->system_->adUnaryOp(op, "eshkol_ad_sqrt_sret"); }},
            {"ad-neg", [](EshkolLLVMCodeGen* self, const eshkol_operations_t* op) -> Value* { return self->system_->adUnaryOp(op, "eshkol_ad_neg_sret"); }},
            {"ad-abs", [](EshkolLLVMCodeGen* self, const eshkol_operations_t* op) -> Value* { return self->system_->adUnaryOp(op, "eshkol_ad_abs_sret"); }},
            {"ad-relu", [](EshkolLLVMCodeGen* self, const eshkol_operations_t* op) -> Value* { return self->system_->adUnaryOp(op, "eshkol_ad_relu_sret"); }},
            {"ad-sigmoid", [](EshkolLLVMCodeGen* self, const eshkol_operations_t* op) -> Value* { return self->system_->adUnaryOp(op, "eshkol_ad_sigmoid_sret"); }},
            {"ad-tanh", [](EshkolLLVMCodeGen* self, const eshkol_operations_t* op) -> Value* { return self->system_->adUnaryOp(op, "eshkol_ad_tanh_sret"); }},
            {"ad-backward", [](EshkolLLVMCodeGen* self, const eshkol_operations_t* op) -> Value* { return self->system_->adBackward(op); }},
        };
        if (auto it = kBuiltinTable5Dispatch.find(func_name); it != kBuiltinTable5Dispatch.end()) {
            co_return it->second(this, op);
        }
        if (func_name == "ad-gradient" || func_name == "ad-gradient-of")
            co_return system_->adGradient(op);
        if (func_name == "ad-node-value" || func_name == "ad-value" ||
            func_name == "ad-value-of")
            co_return system_->adNodeValue(op);
        // O(1) hash-table dispatch (19 builtins, zero precedence change)
        using DispatchFn6 = Value* (*)(EshkolLLVMCodeGen*, const eshkol_operations_t*);
        static const std::unordered_map<std::string_view, DispatchFn6> kBuiltinTable6Dispatch = {
            {"ad-tape-length", [](EshkolLLVMCodeGen* self, const eshkol_operations_t* op) -> Value* { return self->system_->adTapeLength(op); }},
            {"onnx-export-tensor", [](EshkolLLVMCodeGen* self, const eshkol_operations_t* op) -> Value* { return self->system_->onnxExportTensor(op); }},
            {"logic-var?", [](EshkolLLVMCodeGen* self, const eshkol_operations_t* op) -> Value* { return self->system_->logicVarPred(op); }},
            {"substitution?", [](EshkolLLVMCodeGen* self, const eshkol_operations_t* op) -> Value* { return self->system_->substitutionPred(op); }},
            {"fact?", [](EshkolLLVMCodeGen* self, const eshkol_operations_t* op) -> Value* { return self->system_->factPred(op); }},
            {"kb?", [](EshkolLLVMCodeGen* self, const eshkol_operations_t* op) -> Value* { return self->system_->kbPred(op); }},
            {"factor-graph?", [](EshkolLLVMCodeGen* self, const eshkol_operations_t* op) -> Value* { return self->system_->factorGraphPred(op); }},
            {"workspace?", [](EshkolLLVMCodeGen* self, const eshkol_operations_t* op) -> Value* { return self->system_->workspacePred(op); }},
            {"tensor?", [](EshkolLLVMCodeGen* self, const eshkol_operations_t* op) -> Value* { return self->system_->tensorPred(op); }},
            {"dual?", [](EshkolLLVMCodeGen* self, const eshkol_operations_t* op) -> Value* { return self->system_->dualPred(op); }},
            {"fg-update-cpt!", [](EshkolLLVMCodeGen* self, const eshkol_operations_t* op) -> Value* { return self->system_->fgUpdateCpt(op); }},
            {"kb-count", [](EshkolLLVMCodeGen* self, const eshkol_operations_t* op) -> Value* { return self->system_->kbCount(op); }},
            {"image-read", [](EshkolLLVMCodeGen* self, const eshkol_operations_t* op) -> Value* { return self->system_->imageRead(op); }},
            {"image-write", [](EshkolLLVMCodeGen* self, const eshkol_operations_t* op) -> Value* { return self->system_->imageWrite(op); }},
            {"image-to-grayscale", [](EshkolLLVMCodeGen* self, const eshkol_operations_t* op) -> Value* { return self->system_->imageGrayscale(op); }},
            {"null-environment", [](EshkolLLVMCodeGen* self, const eshkol_operations_t* op) -> Value* { return self->codegenNullEnvironment(op); }},
            {"scheme-report-environment", [](EshkolLLVMCodeGen* self, const eshkol_operations_t* op) -> Value* { return self->codegenSchemeReportEnvironment(op); }},
            {"interaction-environment", [](EshkolLLVMCodeGen* self, const eshkol_operations_t* op) -> Value* { return self->codegenInteractionEnvironment(op); }},
            {"current-environment", [](EshkolLLVMCodeGen* self, const eshkol_operations_t* op) -> Value* { return self->codegenInteractionEnvironment(op); }},
        };
        if (auto it = kBuiltinTable6Dispatch.find(func_name); it != kBuiltinTable6Dispatch.end()) {
            co_return it->second(this, op);
        }
        if (func_name == "features") {
            static const std::vector<std::string> feature_ids = {
                "r7rs", "eshkol", "rationals", "exact-complex",
                "ieee-float", "full-unicode", "posix",
#ifdef __APPLE__
                "macosx", "darwin",
#elif defined(__linux__)
                "linux",
#endif
#if defined(__x86_64__) || defined(_M_X64)
                "x86-64",
#elif defined(__aarch64__) || defined(_M_ARM64)
                "arm64",
#endif
                "big-endian",  // tagged values are big-endian-like
                "eshkol-1.1",
            };
            Value* result = packNullToTaggedValue();
            for (auto it = feature_ids.rbegin(); it != feature_ids.rend(); ++it) {
                Value* sym = packPtrToTaggedValue(
                    ctx_->internStringWithHeader(it->c_str(), HEAP_SUBTYPE_SYMBOL),
                    ESHKOL_VALUE_HEAP_PTR);
                Value* cons_i64 = codegenTaggedArenaConsCellFromTaggedValue(sym, result);
                result = packPtrToTaggedValue(cons_i64, ESHKOL_VALUE_HEAP_PTR);
            }
            co_return result;
        }

        // =========================================================================
        // HASH TABLE OPERATIONS (delegated to HashCodegen)
        // =========================================================================
        // O(1) hash-table dispatch (11 builtins, zero precedence change)
        using DispatchFn7 = Value* (*)(EshkolLLVMCodeGen*, const eshkol_operations_t*);
        static const std::unordered_map<std::string_view, DispatchFn7> kBuiltinTable7Dispatch = {
            {"make-hash-table", [](EshkolLLVMCodeGen* self, const eshkol_operations_t* op) -> Value* { return self->hash_->makeHashTable(op); }},
            {"hash-table?", [](EshkolLLVMCodeGen* self, const eshkol_operations_t* op) -> Value* { return self->hash_->isHashTable(op); }},
            {"hash-ref", [](EshkolLLVMCodeGen* self, const eshkol_operations_t* op) -> Value* { return self->hash_->hashRef(op); }},
            {"hash-set!", [](EshkolLLVMCodeGen* self, const eshkol_operations_t* op) -> Value* { return self->hash_->hashSet(op); }},
            {"hash-has-key?", [](EshkolLLVMCodeGen* self, const eshkol_operations_t* op) -> Value* { return self->hash_->hashHasKey(op); }},
            {"hash-remove!", [](EshkolLLVMCodeGen* self, const eshkol_operations_t* op) -> Value* { return self->hash_->hashRemove(op); }},
            {"hash-delete!", [](EshkolLLVMCodeGen* self, const eshkol_operations_t* op) -> Value* { return self->hash_->hashRemove(op); }},
            {"hash-keys", [](EshkolLLVMCodeGen* self, const eshkol_operations_t* op) -> Value* { return self->hash_->hashKeys(op); }},
            {"hash-values", [](EshkolLLVMCodeGen* self, const eshkol_operations_t* op) -> Value* { return self->hash_->hashValues(op); }},
            {"hash-count", [](EshkolLLVMCodeGen* self, const eshkol_operations_t* op) -> Value* { return self->hash_->hashCount(op); }},
            {"hash-clear!", [](EshkolLLVMCodeGen* self, const eshkol_operations_t* op) -> Value* { return self->hash_->hashClear(op); }},
        };
        if (auto it = kBuiltinTable7Dispatch.find(func_name); it != kBuiltinTable7Dispatch.end()) {
            co_return it->second(this, op);
        }
        if (func_name == "hash-table-ref") {
            co_return hash_->hashRef(op, [this](Value* fallback) -> Value* {
                Value* callable = builder->CreateICmpEQ(getBaseType(getTaggedValueType(fallback)),
                    ConstantInt::get(int8_type, ESHKOL_VALUE_CALLABLE));
                BasicBlock* missing = builder->GetInsertBlock();
                Function* function = missing->getParent();
                BasicBlock* invoke = BasicBlock::Create(*context, "hash_failure_thunk", function);
                BasicBlock* done = BasicBlock::Create(*context, "hash_failure_value", function);
                builder->CreateCondBr(callable, invoke, done);
                builder->SetInsertPoint(invoke);
                Value* result = codegenClosureCall(fallback, {}, "hash-table-ref");
                if (!result) return nullptr;
                result = ensureTaggedValue(result);
                BasicBlock* returned = builder->GetInsertBlock();
                builder->CreateBr(done);
                builder->SetInsertPoint(done);
                PHINode* value = builder->CreatePHI(tagged_value_type, 2);
                value->addIncoming(fallback, missing);
                value->addIncoming(result, returned);
                return value;
            });
        }
        // O(1) hash-table dispatch (10 builtins, zero precedence change)
        using DispatchFn8 = Value* (*)(EshkolLLVMCodeGen*, const eshkol_operations_t*);
        static const std::unordered_map<std::string_view, DispatchFn8> kBuiltinTable8Dispatch = {
            {"hash-table-ref/default", [](EshkolLLVMCodeGen* self, const eshkol_operations_t* op) -> Value* { return self->hash_->hashRef(op); }},
            {"hash-table-set!", [](EshkolLLVMCodeGen* self, const eshkol_operations_t* op) -> Value* { return self->hash_->hashSet(op); }},
            {"hash-table-contains?", [](EshkolLLVMCodeGen* self, const eshkol_operations_t* op) -> Value* { return self->hash_->hashHasKey(op); }},
            {"hash-table-exists?", [](EshkolLLVMCodeGen* self, const eshkol_operations_t* op) -> Value* { return self->hash_->hashHasKey(op); }},
            {"hash-table-delete!", [](EshkolLLVMCodeGen* self, const eshkol_operations_t* op) -> Value* { return self->hash_->hashRemove(op); }},
            {"hash-table-keys", [](EshkolLLVMCodeGen* self, const eshkol_operations_t* op) -> Value* { return self->hash_->hashKeys(op); }},
            {"hash-table-values", [](EshkolLLVMCodeGen* self, const eshkol_operations_t* op) -> Value* { return self->hash_->hashValues(op); }},
            {"hash-table-size", [](EshkolLLVMCodeGen* self, const eshkol_operations_t* op) -> Value* { return self->hash_->hashCount(op); }},
            {"hash-table/count", [](EshkolLLVMCodeGen* self, const eshkol_operations_t* op) -> Value* { return self->hash_->hashCount(op); }},
            {"hash-table-clear!", [](EshkolLLVMCodeGen* self, const eshkol_operations_t* op) -> Value* { return self->hash_->hashClear(op); }},
        };
        if (auto it = kBuiltinTable8Dispatch.find(func_name); it != kBuiltinTable8Dispatch.end()) {
            co_return it->second(this, op);
        }
        if (func_name == "void" && op->call_op.num_vars == 0)
            co_return packUnspecifiedToTaggedValue();  // ADR-0024

        // Handle if conditional
        // O(1) hash-table dispatch (49 builtins, zero precedence change)
        using DispatchFn9 = Value* (*)(EshkolLLVMCodeGen*, const eshkol_operations_t*);
        static const std::unordered_map<std::string_view, DispatchFn9> kBuiltinTable9Dispatch = {
            {"if", [](EshkolLLVMCodeGen* self, const eshkol_operations_t* op) -> Value* { return self->codegenIfCall(op); }},
            {"begin", [](EshkolLLVMCodeGen* self, const eshkol_operations_t* op) -> Value* { return self->codegenBegin(op); }},
            {"cons", [](EshkolLLVMCodeGen* self, const eshkol_operations_t* op) -> Value* { return self->coll_->cons(op); }},
            {"car", [](EshkolLLVMCodeGen* self, const eshkol_operations_t* op) -> Value* { return self->coll_->car(op); }},
            {"cdr", [](EshkolLLVMCodeGen* self, const eshkol_operations_t* op) -> Value* { return self->coll_->cdr(op); }},
            {"list", [](EshkolLLVMCodeGen* self, const eshkol_operations_t* op) -> Value* { return self->coll_->list(op); }},
            {"null?", [](EshkolLLVMCodeGen* self, const eshkol_operations_t* op) -> Value* { return self->coll_->isNull(op); }},
            {"pair?", [](EshkolLLVMCodeGen* self, const eshkol_operations_t* op) -> Value* { return self->coll_->isPair(op); }},
            {"cadr", [](EshkolLLVMCodeGen* self, const eshkol_operations_t* op) -> Value* { return self->codegenCompoundCarCdr(op, "ad"); }},
            {"caddr", [](EshkolLLVMCodeGen* self, const eshkol_operations_t* op) -> Value* { return self->codegenCompoundCarCdr(op, "add"); }},
            {"cadddr", [](EshkolLLVMCodeGen* self, const eshkol_operations_t* op) -> Value* { return self->codegenCompoundCarCdr(op, "addd"); }},
            {"caar", [](EshkolLLVMCodeGen* self, const eshkol_operations_t* op) -> Value* { return self->codegenCompoundCarCdr(op, "aa"); }},
            {"cdar", [](EshkolLLVMCodeGen* self, const eshkol_operations_t* op) -> Value* { return self->codegenCompoundCarCdr(op, "da"); }},
            {"cddr", [](EshkolLLVMCodeGen* self, const eshkol_operations_t* op) -> Value* { return self->codegenCompoundCarCdr(op, "dd"); }},
            {"caaar", [](EshkolLLVMCodeGen* self, const eshkol_operations_t* op) -> Value* { return self->codegenCompoundCarCdr(op, "aaa"); }},
            {"caadr", [](EshkolLLVMCodeGen* self, const eshkol_operations_t* op) -> Value* { return self->codegenCompoundCarCdr(op, "aad"); }},
            {"cadar", [](EshkolLLVMCodeGen* self, const eshkol_operations_t* op) -> Value* { return self->codegenCompoundCarCdr(op, "ada"); }},
            {"cdaar", [](EshkolLLVMCodeGen* self, const eshkol_operations_t* op) -> Value* { return self->codegenCompoundCarCdr(op, "daa"); }},
            {"cdadr", [](EshkolLLVMCodeGen* self, const eshkol_operations_t* op) -> Value* { return self->codegenCompoundCarCdr(op, "dad"); }},
            {"cddar", [](EshkolLLVMCodeGen* self, const eshkol_operations_t* op) -> Value* { return self->codegenCompoundCarCdr(op, "dda"); }},
            {"cdddr", [](EshkolLLVMCodeGen* self, const eshkol_operations_t* op) -> Value* { return self->codegenCompoundCarCdr(op, "ddd"); }},
            {"set-car!", [](EshkolLLVMCodeGen* self, const eshkol_operations_t* op) -> Value* { return self->codegenSetCar(op); }},
            {"set-cdr!", [](EshkolLLVMCodeGen* self, const eshkol_operations_t* op) -> Value* { return self->codegenSetCdr(op); }},
            {"map", [](EshkolLLVMCodeGen* self, const eshkol_operations_t* op) -> Value* { return self->codegenMap(op); }},
            {"apply", [](EshkolLLVMCodeGen* self, const eshkol_operations_t* op) -> Value* { return self->codegenApply(op); }},
            {"eval", [](EshkolLLVMCodeGen* self, const eshkol_operations_t* op) -> Value* { return self->codegenEval(op); }},
            {"list*", [](EshkolLLVMCodeGen* self, const eshkol_operations_t* op) -> Value* { return self->codegenListStar(op); }},
            {"acons", [](EshkolLLVMCodeGen* self, const eshkol_operations_t* op) -> Value* { return self->codegenAcons(op); }},
            {"split-at", [](EshkolLLVMCodeGen* self, const eshkol_operations_t* op) -> Value* { return self->codegenSplitAt(op); }},
            {"reduce", [](EshkolLLVMCodeGen* self, const eshkol_operations_t* op) -> Value* { return self->codegenReduce(op); }},
            {"random", [](EshkolLLVMCodeGen* self, const eshkol_operations_t* op) -> Value* { return self->codegenRandom(op); }},
            {"srand48", [](EshkolLLVMCodeGen* self, const eshkol_operations_t* op) -> Value* { return self->codegenSetRandomSeed(op); }},
            {"set-random-seed!", [](EshkolLLVMCodeGen* self, const eshkol_operations_t* op) -> Value* { return self->codegenSetRandomSeed(op); }},
            {"make-prng", [](EshkolLLVMCodeGen* self, const eshkol_operations_t* op) -> Value* { return self->codegenMakePrng(op); }},
            {"prng?", [](EshkolLLVMCodeGen* self, const eshkol_operations_t* op) -> Value* { return self->codegenPrngP(op); }},
            {"prng-random", [](EshkolLLVMCodeGen* self, const eshkol_operations_t* op) -> Value* { return self->codegenPrngRandom(op); }},
            {"prng-random-integer", [](EshkolLLVMCodeGen* self, const eshkol_operations_t* op) -> Value* { return self->codegenPrngRandomInteger(op); }},
            {"quantum-random", [](EshkolLLVMCodeGen* self, const eshkol_operations_t* op) -> Value* { return self->codegenQuantumRandom(op); }},
            {"quantum-random-int", [](EshkolLLVMCodeGen* self, const eshkol_operations_t* op) -> Value* { return self->codegenQuantumRandomInt(op); }},
            {"quantum-random-range", [](EshkolLLVMCodeGen* self, const eshkol_operations_t* op) -> Value* { return self->codegenQuantumRandomRange(op); }},
            {"vqe-energy-primitive", [](EshkolLLVMCodeGen* self, const eshkol_operations_t* op) -> Value* { return self->codegenVqeEnergyPrimitive(op); }},
            {"parallel-map", [](EshkolLLVMCodeGen* self, const eshkol_operations_t* op) -> Value* { return self->parallel_ ? self->parallel_->parallelMap(op) : self->unavailableParallelBuiltin("parallel-map"); }},
            {"parallel-fold", [](EshkolLLVMCodeGen* self, const eshkol_operations_t* op) -> Value* { return self->parallel_ ? self->parallel_->parallelFold(op) : self->unavailableParallelBuiltin("parallel-fold"); }},
            {"parallel-filter", [](EshkolLLVMCodeGen* self, const eshkol_operations_t* op) -> Value* { return self->parallel_ ? self->parallel_->parallelFilter(op) : self->unavailableParallelBuiltin("parallel-filter"); }},
            {"parallel-for-each", [](EshkolLLVMCodeGen* self, const eshkol_operations_t* op) -> Value* { return self->parallel_ ? self->parallel_->parallelForEach(op) : self->unavailableParallelBuiltin("parallel-for-each"); }},
            {"parallel-execute", [](EshkolLLVMCodeGen* self, const eshkol_operations_t* op) -> Value* { return self->parallel_ ? self->parallel_->parallelExecute(op) : self->unavailableParallelBuiltin("parallel-execute"); }},
            {"thread-pool-info", [](EshkolLLVMCodeGen* self, const eshkol_operations_t* op) -> Value* { return self->parallel_ ? self->parallel_->threadPoolInfo(op) : self->unavailableParallelBuiltin("thread-pool-info"); }},
            {"thread-pool-size", [](EshkolLLVMCodeGen* self, const eshkol_operations_t* op) -> Value* { return self->parallel_ ? self->parallel_->threadPoolInfo(op) : self->unavailableParallelBuiltin("thread-pool-size"); }},
            {"thread-pool-stats", [](EshkolLLVMCodeGen* self, const eshkol_operations_t* op) -> Value* { return self->parallel_ ? self->parallel_->threadPoolStats(op) : self->unavailableParallelBuiltin("thread-pool-stats"); }},
        };
        if (auto it = kBuiltinTable9Dispatch.find(func_name); it != kBuiltinTable9Dispatch.end()) {
            co_return it->second(this, op);
        }
        if (func_name == "%make-lazy-promise" || func_name == "%make-lazy-promise-force") {
            // Argument is a thunk (lambda () expr)
            TypedValue thunk_tv = (co_await codegenTypedASTTask(&op->call_op.variables[0]));
            if (!thunk_tv.llvm_value) co_return nullptr;
            Value* thunk = typedValueToTaggedValue(thunk_tv);

            // Allocate promise: [forced(i64) | thunk(tagged) | cached(tagged)] = 40 bytes
            Value* arena_ptr = getArenaPtr();
            Value* promise_ptr = builder->CreateCall(
                mem->getArenaAllocateWithHeader(),
                {arena_ptr, ConstantInt::get(int64_type, 40),
                 ConstantInt::get(int8_type, HEAP_SUBTYPE_PROMISE),
                 ConstantInt::get(int8_type, 0)});

            // Promise state:
            //   0 = ordinary delay (force exactly this promise)
            //   1 = forced (cached value is authoritative)
            //   2 = delay-force (iteratively force the produced promise)
            //   3 = evaluating ordinary, 4 = evaluating delay-force
            //       (cycle/re-entrancy guards with rollback provenance)
            const uint64_t initial_state =
                func_name == "%make-lazy-promise-force" ? 2 : 0;
            builder->CreateStore(ConstantInt::get(int64_type, initial_state), promise_ptr);

            // Store thunk at offset 8
            Value* thunk_slot = builder->CreateGEP(int8_type, promise_ptr,
                ConstantInt::get(int64_type, 8));
            Value* thunk_slot_typed = builder->CreatePointerCast(thunk_slot, PointerType::getUnqual(*context));
            builder->CreateStore(thunk, thunk_slot_typed);

            // Store cached = null at offset 24
            Value* cached_slot = builder->CreateGEP(int8_type, promise_ptr,
                ConstantInt::get(int64_type, 24));
            Value* cached_slot_typed = builder->CreatePointerCast(cached_slot, PointerType::getUnqual(*context));
            builder->CreateStore(packNullToTaggedValue(), cached_slot_typed);

            co_return packPtrToTaggedValue(promise_ptr, ESHKOL_VALUE_HEAP_PTR);
        }

        if (func_name == "make-promise") {
            // (make-promise val) — create already-forced promise
            TypedValue val_tv = (co_await codegenTypedASTTask(&op->call_op.variables[0]));
            if (!val_tv.llvm_value) co_return nullptr;
            Value* val = typedValueToTaggedValue(val_tv);

            Value* existing = emitPromisePredicate(val);
            BasicBlock* original = builder->GetInsertBlock();
            Function* function = original->getParent();
            BasicBlock* allocate = BasicBlock::Create(*context, "promise_wrap", function);
            BasicBlock* merge = BasicBlock::Create(*context, "promise_done", function);
            builder->CreateCondBr(existing, merge, allocate);
            builder->SetInsertPoint(allocate);
            Value* arena_ptr = getArenaPtr();
            Value* promise_ptr = builder->CreateCall(
                mem->getArenaAllocateWithHeader(),
                {arena_ptr, ConstantInt::get(int64_type, 40),
                 ConstantInt::get(int8_type, HEAP_SUBTYPE_PROMISE),
                 ConstantInt::get(int8_type, 0)});

            // forced = 1
            builder->CreateStore(ConstantInt::get(int64_type, 1), promise_ptr);

            // thunk = null (not needed)
            Value* thunk_slot = builder->CreateGEP(int8_type, promise_ptr,
                ConstantInt::get(int64_type, 8));
            Value* thunk_slot_typed = builder->CreatePointerCast(thunk_slot, PointerType::getUnqual(*context));
            builder->CreateStore(packNullToTaggedValue(), thunk_slot_typed);

            // cached = val
            Value* cached_slot = builder->CreateGEP(int8_type, promise_ptr,
                ConstantInt::get(int64_type, 24));
            Value* cached_slot_typed = builder->CreatePointerCast(cached_slot, PointerType::getUnqual(*context));
            builder->CreateStore(val, cached_slot_typed);

            Value* wrapped = packPtrToTaggedValue(promise_ptr, ESHKOL_VALUE_HEAP_PTR);
            BasicBlock* wrapped_end = builder->GetInsertBlock();
            builder->CreateBr(merge);
            builder->SetInsertPoint(merge);
            PHINode* result = builder->CreatePHI(val->getType(), 2);
            result->addIncoming(val, original);
            result->addIncoming(wrapped, wrapped_end);
            co_return result;
        }

        if (func_name == "promise?") {
            TypedValue tv = (co_await codegenTypedASTTask(&op->call_op.variables[0]));
            if (!tv.llvm_value) co_return nullptr;
            Value* arg = typedValueToTaggedValue(tv);

            co_return packBoolToTaggedValue(emitPromisePredicate(arg));
        }

        // Handle future primitives - DELEGATED to ParallelCodegen
        if (func_name == "future") co_return parallel_ ? parallel_->future(op) : unavailableParallelBuiltin(func_name);
        if (func_name == "future-ready?") co_return parallel_ ? parallel_->futureReady(op) : unavailableParallelBuiltin(func_name);

        // force: handles R7RS promises and falls through to parallel futures
        if (func_name == "force") {
            TypedValue tv = (co_await codegenTypedASTTask(&op->call_op.variables[0]));
            if (!tv.llvm_value) co_return nullptr;
            Value* arg = typedValueToTaggedValue(tv);
            Function* current_func = builder->GetInsertBlock()->getParent();

            // Explicit loop state. LLVM's mem2reg pass promotes these entry
            // allocas to SSA, while code generation remains robust when the
            // dynamic closure dispatcher introduces additional basic blocks.
            IRBuilderBase::InsertPoint saved_ip = builder->saveIP();
            BasicBlock& entry = current_func->getEntryBlock();
            builder->SetInsertPoint(&entry, entry.begin());
            AllocaInst* force_current_slot = builder->CreateAlloca(
                tagged_value_type, nullptr, "force.current");
            AllocaInst* force_mark_slot = builder->CreateAlloca(
                builder->getPtrTy(), nullptr, "force.mark");
            AllocaInst* force_result_slot = builder->CreateAlloca(
                tagged_value_type, nullptr, "force.result");
            builder->restoreIP(saved_ip);
            builder->CreateStore(arg, force_current_slot);

            auto declare_promise_runtime = [&](const char* name,
                                               llvm::Type* return_type,
                                               std::vector<llvm::Type*> args) {
                if (Function* existing = module->getFunction(name)) {
                    return existing;
                }
                return Function::Create(
                    FunctionType::get(return_type, args, false),
                    Function::ExternalLinkage, name, module.get());
            };
            Function* promise_mark_func = declare_promise_runtime(
                "eshkol_promise_eval_mark", builder->getPtrTy(), {});
            Function* promise_begin_func = declare_promise_runtime(
                "eshkol_promise_eval_begin", builder->getVoidTy(),
                {builder->getPtrTy(), int64_type});
            Function* promise_commit_one_func = declare_promise_runtime(
                "eshkol_promise_eval_commit_one", builder->getVoidTy(),
                {builder->getPtrTy(), builder->getPtrTy()});
            Function* promise_commit_to_func = declare_promise_runtime(
                "eshkol_promise_eval_commit_to", builder->getVoidTy(),
                {builder->getPtrTy(), builder->getPtrTy()});
            builder->CreateStore(
                builder->CreateCall(promise_mark_func, {}), force_mark_slot);

            // Two heap-resident things support force:
            //   - Promises (delay/force, R7RS): allocated via the arena
            //     with HEAP_SUBTYPE_PROMISE in the heap header at ptr-8.
            //     Layout: [forced:i64][thunk:tagged_value][cached:tagged_value]
            //   - Lazy futures (future/force, parallel): allocated via
            //     `new eshkol_lazy_future` in lib/backend/thread_pool.cpp.
            //     NO HEAP HEADER (raw new, not arena_allocate_with_header).
            //     The future-codegen flags this by stamping FUTURE_MARKER
            //     into the tagged-value FLAGS slot {1}.  Forcing a
            //     future calls the eshkol_lazy_future_* C runtime helpers.
            //
            // Pre-fix #222: only the promise path existed.  A force on
            // a future fell through to "not_promise → return as-is",
            // so the thunk never ran.
            constexpr uint8_t FUTURE_FLAG = 10;

            BasicBlock* dispatch_bb = BasicBlock::Create(
                *context, "force_dispatch", current_func);
            BasicBlock* unwind_bb = BasicBlock::Create(
                *context, "force_unwind", current_func);
            BasicBlock* done_bb = BasicBlock::Create(
                *context, "force_done", current_func);
            builder->CreateBr(dispatch_bb);
            builder->SetInsertPoint(dispatch_bb);

            Value* current = builder->CreateLoad(
                tagged_value_type, force_current_slot, "force_current");
            Value* type_tag = builder->CreateExtractValue(current, {0});
            Value* arg_flags = builder->CreateExtractValue(current, {1});
            Value* is_heap = builder->CreateICmpEQ(type_tag,
                ConstantInt::get(int8_type, ESHKOL_VALUE_HEAP_PTR));
            Value* is_future_flagged = builder->CreateICmpEQ(arg_flags,
                ConstantInt::get(int8_type, FUTURE_FLAG));
            Value* is_future = builder->CreateAnd(is_heap, is_future_flagged);

            BasicBlock* future_bb = BasicBlock::Create(*context, "force_future", current_func);
            BasicBlock* check_promise_bb = BasicBlock::Create(*context, "force_check_promise", current_func);
            BasicBlock* check_sub_bb = BasicBlock::Create(*context, "force_check_sub", current_func);
            BasicBlock* promise_bb = BasicBlock::Create(*context, "force_promise", current_func);
            BasicBlock* not_promise_bb = BasicBlock::Create(*context, "force_not_promise", current_func);

            // Future first — its "ptr - 8" is undefined memory, so we
            // MUST NOT fall into the heap-header check for futures.
            builder->CreateCondBr(is_future, future_bb, check_promise_bb);

            // ── FUTURE PATH (lazy_future runtime helpers) ───────────────
            builder->SetInsertPoint(future_bb);
            Value* future_current = builder->CreateLoad(
                tagged_value_type, force_current_slot);
            Value* future_ptr_raw = builder->CreateExtractValue(future_current, {4});
            Value* future_ptr = builder->CreateIntToPtr(future_ptr_raw,
                PointerType::getUnqual(*context));

            auto declare_lf = [&](const char* name, llvm::Type* ret_ty,
                                  std::vector<llvm::Type*> args) -> Function* {
                if (Function* f = module->getFunction(name)) return f;
                FunctionType* ft = FunctionType::get(ret_ty, args, false);
                return Function::Create(ft, Function::ExternalLinkage, name, module.get());
            };
            Function* lf_is_ready  = declare_lf("eshkol_lazy_future_is_ready",
                                                int8_type, {builder->getPtrTy()});
            // is_async + join_async — re-enabled now that #224 has landed.
            // is_async returns 1 when the future was submitted to the pool
            // eagerly; join_async blocks until the worker writes its result
            // and merges it into the future's cached slots.  For purely
            // lazy futures (workers not yet registered, or plain values)
            // is_async returns 0 and we fall through to the lazy path.
            Function* lf_is_async  = declare_lf("eshkol_lazy_future_is_async",
                                                int8_type, {builder->getPtrTy()});
            Function* lf_join_async = declare_lf("eshkol_lazy_future_join_async",
                                                builder->getVoidTy(), {builder->getPtrTy()});
            Function* lf_get_tp    = declare_lf("eshkol_lazy_future_get_thunk_ptr",
                                                int64_type, {builder->getPtrTy()});
            Function* lf_get_tt    = declare_lf("eshkol_lazy_future_get_thunk_type",
                                                int8_type, {builder->getPtrTy()});
            Function* lf_get_tf    = declare_lf("eshkol_lazy_future_get_thunk_flags",
                                                int8_type, {builder->getPtrTy()});
            Function* lf_get_rp    = declare_lf("eshkol_lazy_future_get_result_ptr",
                                                int64_type, {builder->getPtrTy()});
            Function* lf_get_rt    = declare_lf("eshkol_lazy_future_get_result_type",
                                                int8_type, {builder->getPtrTy()});
            Function* lf_get_rf    = declare_lf("eshkol_lazy_future_get_result_flags",
                                                int8_type, {builder->getPtrTy()});
            Function* lf_set_res   = declare_lf("eshkol_lazy_future_set_result_ptr",
                                                builder->getVoidTy(),
                                                {builder->getPtrTy(), int64_type, int8_type, int8_type});

            // If the future was submitted eagerly to the pool (#223), join
            // the pool task now (blocking until the worker writes the
            // result).  is_async returns 0 for purely-lazy futures
            // (workers not yet registered or plain-value futures), so
            // join_async is a cheap no-op in those cases — followed
            // by the lazy-eval path below if not yet forced.
            Value* fut_async = builder->CreateCall(lf_is_async, {future_ptr});
            Value* fut_async_set = builder->CreateICmpNE(fut_async,
                ConstantInt::get(int8_type, 0));
            BasicBlock* join_async_bb = BasicBlock::Create(*context, "future_join_async", current_func);
            BasicBlock* check_ready_bb = BasicBlock::Create(*context, "future_check_ready", current_func);
            builder->CreateCondBr(fut_async_set, join_async_bb, check_ready_bb);
            builder->SetInsertPoint(join_async_bb);
            builder->CreateCall(lf_join_async, {future_ptr});
            builder->CreateBr(check_ready_bb);
            builder->SetInsertPoint(check_ready_bb);

            BasicBlock* fut_cached_bb = BasicBlock::Create(*context, "future_cached", current_func);
            BasicBlock* fut_eval_bb   = BasicBlock::Create(*context, "future_eval",   current_func);
            BasicBlock* fut_done_bb   = BasicBlock::Create(*context, "future_done",   current_func);

            Value* fut_ready = builder->CreateCall(lf_is_ready, {future_ptr});
            Value* fut_already = builder->CreateICmpNE(fut_ready,
                ConstantInt::get(int8_type, 0));
            builder->CreateCondBr(fut_already, fut_cached_bb, fut_eval_bb);

            // Eval: reconstruct thunk tagged value, call via standard
            // closure dispatcher (handles captures + arity), store back.
            builder->SetInsertPoint(fut_eval_bb);
            Value* fut_thunk_ptr = builder->CreateCall(lf_get_tp, {future_ptr});
            Value* fut_thunk_type = builder->CreateCall(lf_get_tt, {future_ptr});
            Value* fut_thunk_flags = builder->CreateCall(lf_get_tf, {future_ptr});
            Value* fut_thunk = UndefValue::get(tagged_value_type);
            fut_thunk = builder->CreateInsertValue(fut_thunk, fut_thunk_type, {0});
            fut_thunk = builder->CreateInsertValue(fut_thunk, fut_thunk_flags, {1});
            fut_thunk = builder->CreateInsertValue(fut_thunk,
                ConstantInt::get(builder->getInt16Ty(), 0), {2});
            fut_thunk = builder->CreateInsertValue(fut_thunk,
                ConstantInt::get(builder->getInt32Ty(), 0), {3});
            fut_thunk = builder->CreateInsertValue(fut_thunk, fut_thunk_ptr, {4});
            Value* fut_eval_result = codegenClosureCall(fut_thunk, {}, "future_thunk");
            BasicBlock* fut_eval_exit = builder->GetInsertBlock();
            // Persist cached result components.
            Value* fut_eval_rp = builder->CreateExtractValue(fut_eval_result, {4});
            Value* fut_eval_rt = builder->CreateExtractValue(fut_eval_result, {0});
            Value* fut_eval_rf = builder->CreateExtractValue(fut_eval_result, {1});
            builder->CreateCall(lf_set_res, {future_ptr, fut_eval_rp, fut_eval_rt, fut_eval_rf});
            builder->CreateBr(fut_done_bb);

            // Cached: reconstruct tagged value from stored components.
            builder->SetInsertPoint(fut_cached_bb);
            Value* fut_cached_rp = builder->CreateCall(lf_get_rp, {future_ptr});
            Value* fut_cached_rt = builder->CreateCall(lf_get_rt, {future_ptr});
            Value* fut_cached_rf = builder->CreateCall(lf_get_rf, {future_ptr});
            Value* fut_cached_val = UndefValue::get(tagged_value_type);
            fut_cached_val = builder->CreateInsertValue(fut_cached_val, fut_cached_rt, {0});
            fut_cached_val = builder->CreateInsertValue(fut_cached_val, fut_cached_rf, {1});
            fut_cached_val = builder->CreateInsertValue(fut_cached_val,
                ConstantInt::get(builder->getInt16Ty(), 0), {2});
            fut_cached_val = builder->CreateInsertValue(fut_cached_val,
                ConstantInt::get(builder->getInt32Ty(), 0), {3});
            fut_cached_val = builder->CreateInsertValue(fut_cached_val, fut_cached_rp, {4});
            builder->CreateBr(fut_done_bb);

            builder->SetInsertPoint(fut_done_bb);
            PHINode* fut_phi = builder->CreatePHI(tagged_value_type, 2, "future_val");
            fut_phi->addIncoming(fut_eval_result, fut_eval_exit);
            fut_phi->addIncoming(fut_cached_val, fut_cached_bb);
            builder->CreateStore(fut_phi, force_result_slot);
            builder->CreateBr(unwind_bb);

            // ── PROMISE PATH (existing) ─────────────────────────────────
            builder->SetInsertPoint(check_promise_bb);
            builder->CreateCondBr(is_heap, check_sub_bb, not_promise_bb);

            // Check subtype header
            builder->SetInsertPoint(check_sub_bb);
            Value* promise_current = builder->CreateLoad(
                tagged_value_type, force_current_slot);
            Value* ptr = builder->CreateIntToPtr(
                builder->CreateExtractValue(promise_current, {4}),
                PointerType::getUnqual(*context));
            Value* header = builder->CreateLoad(int8_type,
                builder->CreateGEP(int8_type, ptr, ConstantInt::get(int64_type, eshkol::CodegenContext::headerFieldOffset(eshkol::CodegenContext::ObjectHeaderField::Subtype))));
            Value* is_promise = builder->CreateICmpEQ(header,
                ConstantInt::get(int8_type, HEAP_SUBTYPE_PROMISE));
            builder->CreateCondBr(is_promise, promise_bb, not_promise_bb);

            // Promise state machine:
            //   0 ordinary delay, 1 forced, 2 delay-force,
            //   3 evaluating ordinary, 4 evaluating delay-force.
            // A delay-force node uses its cached slot as an intrusive parent
            // link while evaluating, then the unwind loop path-compresses the
            // entire chain to the final value. This is O(n) time, O(1)
            // auxiliary memory, and adds no generated-code stack frame per
            // promise link.
            builder->SetInsertPoint(promise_bb);
            Value* promise_state = builder->CreateLoad(
                int64_type, ptr, "promise_state");
            BasicBlock* cached_bb = BasicBlock::Create(
                *context, "promise_cached", current_func);
            BasicBlock* ordinary_bb = BasicBlock::Create(
                *context, "promise_ordinary", current_func);
            BasicBlock* lazy_bb = BasicBlock::Create(
                *context, "promise_delay_force", current_func);
            BasicBlock* eval_bb = BasicBlock::Create(
                *context, "promise_eval", current_func);
            BasicBlock* eval_ordinary_bb = BasicBlock::Create(
                *context, "promise_eval_ordinary", current_func);
            BasicBlock* eval_lazy_bb = BasicBlock::Create(
                *context, "promise_eval_delay_force", current_func);
            BasicBlock* reentrant_bb = BasicBlock::Create(
                *context, "promise_reentrant", current_func);
            BasicBlock* bad_state_bb = BasicBlock::Create(
                *context, "promise_bad_state", current_func);
            SwitchInst* state_switch = builder->CreateSwitch(
                promise_state, bad_state_bb, 5);
            state_switch->addCase(
                ConstantInt::get(int64_type, 0), ordinary_bb);
            state_switch->addCase(
                ConstantInt::get(int64_type, 1), cached_bb);
            state_switch->addCase(
                ConstantInt::get(int64_type, 2), lazy_bb);
            state_switch->addCase(
                ConstantInt::get(int64_type, 3), reentrant_bb);
            state_switch->addCase(
                ConstantInt::get(int64_type, 4), reentrant_bb);

            builder->SetInsertPoint(cached_bb);
            Value* cached_slot = builder->CreateGEP(int8_type, ptr,
                ConstantInt::get(int64_type, 24));
            Value* cached_typed = builder->CreatePointerCast(cached_slot,
                PointerType::getUnqual(*context));
            Value* cached_val = builder->CreateLoad(
                tagged_value_type, cached_typed, "promise_cached_value");
            builder->CreateStore(cached_val, force_result_slot);
            builder->CreateBr(unwind_bb);

            // Mark evaluation before invoking the thunk so self-recursive or
            // cyclic promise graphs fail deterministically rather than
            // overflowing the native stack.
            builder->SetInsertPoint(ordinary_bb);
            builder->CreateCall(promise_begin_func,
                {ptr, ConstantInt::get(int64_type, 0)});
            builder->CreateBr(eval_bb);

            builder->SetInsertPoint(lazy_bb);
            builder->CreateCall(promise_begin_func,
                {ptr, ConstantInt::get(int64_type, 2)});
            builder->CreateBr(eval_bb);

            builder->SetInsertPoint(eval_bb);
            PHINode* flatten = builder->CreatePHI(
                builder->getInt1Ty(), 2, "promise_flatten");
            flatten->addIncoming(ConstantInt::getFalse(*context), ordinary_bb);
            flatten->addIncoming(ConstantInt::getTrue(*context), lazy_bb);
            Value* thunk_slot = builder->CreateGEP(int8_type, ptr,
                ConstantInt::get(int64_type, 8));
            Value* thunk_typed = builder->CreatePointerCast(thunk_slot,
                PointerType::getUnqual(*context));
            Value* thunk = builder->CreateLoad(
                tagged_value_type, thunk_typed, "promise_thunk");
            Value* evaluated = codegenClosureCall(thunk, {}, "force_thunk");
            builder->CreateCondBr(flatten, eval_lazy_bb, eval_ordinary_bb);

            // Ordinary delay memoizes exactly its thunk result, even if that
            // result is itself a promise. delay-force is the flattening form.
            builder->SetInsertPoint(eval_ordinary_bb);
            Value* ordinary_current = builder->CreateLoad(
                tagged_value_type, force_current_slot);
            Value* ordinary_ptr = builder->CreateIntToPtr(
                builder->CreateExtractValue(ordinary_current, {4}),
                PointerType::getUnqual(*context));
            builder->CreateStore(evaluated, force_result_slot);
            builder->CreateCall(promise_commit_one_func,
                {ordinary_ptr, force_result_slot});
            builder->CreateBr(unwind_bb);

            // Continue through the shared dispatch so a delay-force result can
            // itself be a promise, a future, or an ordinary value.
            builder->SetInsertPoint(eval_lazy_bb);
            builder->CreateStore(evaluated, force_current_slot);
            builder->CreateBr(dispatch_bb);

            auto emit_promise_error = [&](const char* message) {
                Function* raise_func = module->getFunction("eshkol_raise");
                if (!raise_func) {
                    FunctionType* raise_type = FunctionType::get(
                        builder->getVoidTy(), {builder->getPtrTy()}, false);
                    raise_func = Function::Create(raise_type,
                        Function::ExternalLinkage, "eshkol_raise", module.get());
                    raise_func->setDoesNotReturn();
                }
                Function* make_exc_func =
                    module->getFunction("eshkol_make_exception_with_header");
                if (!make_exc_func) {
                    FunctionType* make_type = FunctionType::get(
                        builder->getPtrTy(),
                        {builder->getInt32Ty(), builder->getPtrTy()}, false);
                    make_exc_func = Function::Create(make_type,
                        Function::ExternalLinkage,
                        "eshkol_make_exception_with_header", module.get());
                }
                Value* error_msg = codegenString(message);
                Value* exc_type = ConstantInt::get(
                    builder->getInt32Ty(), ESHKOL_EXCEPTION_ERROR);
                Value* exception = builder->CreateCall(
                    make_exc_func, {exc_type, error_msg});
                builder->CreateCall(raise_func, {exception});
                builder->CreateUnreachable();
            };

            builder->SetInsertPoint(reentrant_bb);
            emit_promise_error(
                "force: promise evaluation is re-entrant or cyclic");

            builder->SetInsertPoint(bad_state_bb);
            emit_promise_error("force: corrupt promise state");

            // Non-promises are fixed points of force.
            builder->SetInsertPoint(not_promise_bb);
            Value* resolved_current = builder->CreateLoad(
                tagged_value_type, force_current_slot);
            builder->CreateStore(resolved_current, force_result_slot);
            builder->CreateBr(unwind_bb);

            // Path-compress every delay-force node opened by this force call.
            // The runtime uses the promises' cached slots as an intrusive
            // evaluation chain, so this remains O(1) auxiliary memory and is
            // also unwindable across exceptions and continuation escapes.
            builder->SetInsertPoint(unwind_bb);
            Value* force_mark = builder->CreateLoad(
                builder->getPtrTy(), force_mark_slot, "force_mark");
            builder->CreateCall(promise_commit_to_func,
                {force_mark, force_result_slot});
            builder->CreateBr(done_bb);

            builder->SetInsertPoint(done_bb);
            co_return builder->CreateLoad(
                tagged_value_type, force_result_slot, "force_value");
        }

        // Handle complex number operations
        // O(1) hash-table dispatch (29 builtins, zero precedence change)
        using DispatchFnExt20 = Value* (*)(EshkolLLVMCodeGen*, const eshkol_operations_t*);
        static const std::unordered_map<std::string_view, DispatchFnExt20> kBuiltinTableExt20Dispatch = {
            {"make-rectangular", [](EshkolLLVMCodeGen* self, const eshkol_operations_t* op) -> Value* { return self->codegenMakeRectangular(op); }},
            {"make-polar", [](EshkolLLVMCodeGen* self, const eshkol_operations_t* op) -> Value* { return self->codegenMakePolar(op); }},
            {"real-part", [](EshkolLLVMCodeGen* self, const eshkol_operations_t* op) -> Value* { return self->codegenRealPart(op); }},
            {"imag-part", [](EshkolLLVMCodeGen* self, const eshkol_operations_t* op) -> Value* { return self->codegenImagPart(op); }},
            {"magnitude", [](EshkolLLVMCodeGen* self, const eshkol_operations_t* op) -> Value* { return self->codegenMagnitude(op); }},
            {"angle", [](EshkolLLVMCodeGen* self, const eshkol_operations_t* op) -> Value* { return self->codegenAngle(op); }},
            {"complex?", [](EshkolLLVMCodeGen* self, const eshkol_operations_t* op) -> Value* { return self->codegenComplexPredicate(op); }},
            {"conjugate", [](EshkolLLVMCodeGen* self, const eshkol_operations_t* op) -> Value* { return self->codegenConjugate(op); }},
            {"i128", [](EshkolLLVMCodeGen* self, const eshkol_operations_t* op) -> Value* { return self->codegenI128Runtime(op, "eshkol_i128_from_int_tagged", 1, true, false, 0); }},
            {"int->i128", [](EshkolLLVMCodeGen* self, const eshkol_operations_t* op) -> Value* { return self->codegenI128Runtime(op, "eshkol_i128_from_int_tagged", 1, true, false, 0); }},
            {"string->i128", [](EshkolLLVMCodeGen* self, const eshkol_operations_t* op) -> Value* { return self->codegenI128Runtime(op, "eshkol_i128_from_string_tagged", 1, true, false, 0); }},
            {"i128?", [](EshkolLLVMCodeGen* self, const eshkol_operations_t* op) -> Value* { return self->codegenI128Runtime(op, "eshkol_i128_predicate_tagged", 1, false, false, 0); }},
            {"i128-add", [](EshkolLLVMCodeGen* self, const eshkol_operations_t* op) -> Value* { return self->codegenI128Runtime(op, "eshkol_i128_binary_tagged", 2, true, true, 0); }},
            {"i128-sub", [](EshkolLLVMCodeGen* self, const eshkol_operations_t* op) -> Value* { return self->codegenI128Runtime(op, "eshkol_i128_binary_tagged", 2, true, true, 1); }},
            {"i128-mul", [](EshkolLLVMCodeGen* self, const eshkol_operations_t* op) -> Value* { return self->codegenI128Runtime(op, "eshkol_i128_binary_tagged", 2, true, true, 2); }},
            {"i128-quotient", [](EshkolLLVMCodeGen* self, const eshkol_operations_t* op) -> Value* { return self->codegenI128Runtime(op, "eshkol_i128_binary_tagged", 2, true, true, 3); }},
            {"i128-remainder", [](EshkolLLVMCodeGen* self, const eshkol_operations_t* op) -> Value* { return self->codegenI128Runtime(op, "eshkol_i128_binary_tagged", 2, true, true, 4); }},
            {"i128-floor-remainder", [](EshkolLLVMCodeGen* self, const eshkol_operations_t* op) -> Value* { return self->codegenI128Runtime(op, "eshkol_i128_binary_tagged", 2, true, true, 6); }},
            {"i128-neg", [](EshkolLLVMCodeGen* self, const eshkol_operations_t* op) -> Value* { return self->codegenI128Runtime(op, "eshkol_i128_neg_tagged", 1, true, false, 0); }},
            {"i128-shl", [](EshkolLLVMCodeGen* self, const eshkol_operations_t* op) -> Value* { return self->codegenI128Runtime(op, "eshkol_i128_shift_tagged", 2, true, true, 0); }},
            {"i128-ashr", [](EshkolLLVMCodeGen* self, const eshkol_operations_t* op) -> Value* { return self->codegenI128Runtime(op, "eshkol_i128_shift_tagged", 2, true, true, 1); }},
            {"i128-lshr", [](EshkolLLVMCodeGen* self, const eshkol_operations_t* op) -> Value* { return self->codegenI128Runtime(op, "eshkol_i128_shift_tagged", 2, true, true, 2); }},
            {"i128=?", [](EshkolLLVMCodeGen* self, const eshkol_operations_t* op) -> Value* { return self->codegenI128Runtime(op, "eshkol_i128_compare_tagged", 2, false, true, 0); }},
            {"i128<?", [](EshkolLLVMCodeGen* self, const eshkol_operations_t* op) -> Value* { return self->codegenI128Runtime(op, "eshkol_i128_compare_tagged", 2, false, true, 1); }},
            {"i128>?", [](EshkolLLVMCodeGen* self, const eshkol_operations_t* op) -> Value* { return self->codegenI128Runtime(op, "eshkol_i128_compare_tagged", 2, false, true, 2); }},
            {"i128<=?", [](EshkolLLVMCodeGen* self, const eshkol_operations_t* op) -> Value* { return self->codegenI128Runtime(op, "eshkol_i128_compare_tagged", 2, false, true, 3); }},
            {"i128>=?", [](EshkolLLVMCodeGen* self, const eshkol_operations_t* op) -> Value* { return self->codegenI128Runtime(op, "eshkol_i128_compare_tagged", 2, false, true, 4); }},
            {"i128->string", [](EshkolLLVMCodeGen* self, const eshkol_operations_t* op) -> Value* { return self->codegenI128Runtime(op, "eshkol_i128_to_string_tagged", 1, true, false, 0); }},
            {"i128->int", [](EshkolLLVMCodeGen* self, const eshkol_operations_t* op) -> Value* { return self->codegenI128Runtime(op, "eshkol_i128_to_int_tagged", 1, false, false, 0); }},
        };
        if (auto it = kBuiltinTableExt20Dispatch.find(func_name); it != kBuiltinTableExt20Dispatch.end()) {
            co_return it->second(this, op);
        }

        // Handle HoTT sum type operations (discriminated unions)
        // O(1) hash-table dispatch (13 builtins, zero precedence change)
        using DispatchFn10 = Value* (*)(EshkolLLVMCodeGen*, const eshkol_operations_t*);
        static const std::unordered_map<std::string_view, DispatchFn10> kBuiltinTable10Dispatch = {
            {"inject-left", [](EshkolLLVMCodeGen* self, const eshkol_operations_t* op) -> Value* { return self->codegenSumInject(op, 0); }},
            {"inject-right", [](EshkolLLVMCodeGen* self, const eshkol_operations_t* op) -> Value* { return self->codegenSumInject(op, 1); }},
            {"sum-tag", [](EshkolLLVMCodeGen* self, const eshkol_operations_t* op) -> Value* { return self->codegenSumTag(op); }},
            {"sum-value", [](EshkolLLVMCodeGen* self, const eshkol_operations_t* op) -> Value* { return self->codegenSumValue(op); }},
            {"left?", [](EshkolLLVMCodeGen* self, const eshkol_operations_t* op) -> Value* { return self->codegenSumPredicate(op, 0); }},
            {"right?", [](EshkolLLVMCodeGen* self, const eshkol_operations_t* op) -> Value* { return self->codegenSumPredicate(op, 1); }},
            {"fft", [](EshkolLLVMCodeGen* self, const eshkol_operations_t* op) -> Value* { return self->codegenFFT(op, false); }},
            {"ifft", [](EshkolLLVMCodeGen* self, const eshkol_operations_t* op) -> Value* { return self->codegenFFT(op, true); }},
            {"remove", [](EshkolLLVMCodeGen* self, const eshkol_operations_t* op) -> Value* { return self->codegenRemove(op, "equal"); }},
            {"remq", [](EshkolLLVMCodeGen* self, const eshkol_operations_t* op) -> Value* { return self->codegenRemove(op, "eq"); }},
            {"remv", [](EshkolLLVMCodeGen* self, const eshkol_operations_t* op) -> Value* { return self->codegenRemove(op, "eqv"); }},
            {"last", [](EshkolLLVMCodeGen* self, const eshkol_operations_t* op) -> Value* { return self->codegenLast(op); }},
            {"last-pair", [](EshkolLLVMCodeGen* self, const eshkol_operations_t* op) -> Value* { return self->codegenLastPair(op); }},
        };
        if (auto it = kBuiltinTable10Dispatch.find(func_name); it != kBuiltinTable10Dispatch.end()) {
            co_return it->second(this, op);
        }
        if (func_name == "rational?" || func_name == "exact-rational?") {
            // Exact rationals: fixnum, bignum, or a heap RATIONAL. `rational?`
            // additionally covers the *inexact* rationals, because R7RS §6.2.5
            // requires the tower to nest — integer? ⊆ rational? ⊆ real? — and
            // every finite flonum is a rational number (only +inf.0, -inf.0 and
            // +nan.0 are real-but-not-rational). Excluding flonums here made the
            // tower self-contradictory: `(integer? 3.0)` answered #t while
            // `(rational? 3.0)` answered #f. `exact-rational?` keeps the
            // exact-only meaning — that is what the separate name is for.
            const bool exact_only = (func_name == "exact-rational?");

            TypedValue tv = (co_await codegenTypedASTTask(&op->call_op.variables[0]));
            if (!tv.llvm_value) co_return nullptr;
            Value* arg = typedValueToTaggedValue(tv);

            Value* base_type = getBaseType(getTaggedValueType(arg));
            Value* is_int = builder->CreateICmpEQ(base_type,
                ConstantInt::get(int8_type, ESHKOL_VALUE_INT64));
            Value* is_bignum = isHeapSubtype(arg, HEAP_SUBTYPE_BIGNUM);
            Value* is_ratio = isHeapSubtype(arg, HEAP_SUBTYPE_RATIONAL);

            Value* result = builder->CreateOr(builder->CreateOr(is_int, is_bignum), is_ratio);

            if (!exact_only) {
                Value* is_double = builder->CreateICmpEQ(base_type,
                    ConstantInt::get(int8_type, ESHKOL_VALUE_DOUBLE));
                Value* dbl_val = unpackDoubleFromTaggedValue(arg);
                Function* fabs_fn = ESHKOL_GET_INTRINSIC(module.get(), Intrinsic::fabs, {double_type});
                Value* magnitude = builder->CreateCall(fabs_fn, {dbl_val});
                // Ordered compare: false for NaN as well as for the infinities.
                Value* is_finite = builder->CreateFCmpOLT(magnitude,
                    ConstantFP::getInfinity(double_type));
                result = builder->CreateOr(result,
                    builder->CreateAnd(is_double, is_finite));
            }

            co_return packBoolToTaggedValue(result);
        }

        // (numerator x) / (denominator x): route through the runtime so
        // bignum-magnitude rationals report their true (possibly bignum)
        // numerator/denominator (ESH-0105), not a truncated int64 field read.
        if (func_name == "numerator" || func_name == "denominator") {
            // P8 axis-3 parity: see the identical fail-open note on
            // exact->inexact/inexact above — this handler had the same
            // unconditional variables[0] read for a 0-argument call.
            if (op->call_op.num_vars != 1) {
                eshkol_arity_error_current("%s requires exactly 1 argument", func_name.c_str());
                co_return nullptr;
            }
            TypedValue tv = (co_await codegenTypedASTTask(&op->call_op.variables[0]));
            if (!tv.llvm_value) co_return nullptr;
            Value* arg = typedValueToTaggedValue(tv);

            auto* tvTy = tagged_value_type;
            auto* ptrTy = PointerType::getUnqual(*context);
            Value* arg_alloca = builder->CreateAlloca(tvTy, nullptr, "nd_arg");
            Value* res_alloca = builder->CreateAlloca(tvTy, nullptr, "nd_res");
            builder->CreateStore(arg, arg_alloca);

            const char* rt_name = (func_name == "numerator")
                ? "eshkol_rational_numerator_tagged"
                : "eshkol_rational_denominator_tagged";
            Function* nd_fn = module->getFunction(rt_name);
            if (!nd_fn) {
                FunctionType* ft = FunctionType::get(Type::getVoidTy(*context),
                    {ptrTy, ptrTy, ptrTy}, false);
                nd_fn = Function::Create(ft, Function::ExternalLinkage,
                    rt_name, module.get());
            }
            // SW-164: the CURRENT allocation arena, not the __global_arena
            // slot. These allocate a result, and a result allocated straight
            // into the global slot is outside the loop's reclamation domain
            // (see getArenaPtr / OALR Phase A, ADR-0001).
            Value* arena_ptr = getArenaPtr();
            builder->CreateCall(nd_fn, {arena_ptr, arg_alloca, res_alloca});
            co_return builder->CreateLoad(tvTy, res_alloca,
                func_name == "numerator" ? "numerator_result" : "denominator_result");
        }

        // (make-rational num denom) — explicit rational constructor.
        // Operands are passed as tagged values (INT64 or bignum HEAP_PTR) so
        // bignum-magnitude numerator/denominator stay exact (ESH-0123).
        if (func_name == "make-rational" || func_name == "/rational") {
            // SW-164: a rational LITERAL is a constant, and is materialized once.
            //
            // The reader desugars `1/2` into `(make-rational 1 2)`
            // (lib/frontend/parser.cpp), so what reaches here for a literal is
            // an ordinary call — and an ordinary call allocated a fresh
            // eshkol_rational_t every time it was evaluated. In straight-line
            // code that is invisible; in a loop it is a heap object per
            // iteration for a value that never changes, which is why an
            // expression with a rational literal in it grew memory while the
            // same expression over computed operands stayed flat
            // (.scratch/math-stream-repros/r2_*.esk).
            //
            // When both operands are integer literals the value is a compile-
            // time constant, so it is built once into a module-level slot. The
            // constant is allocated from eshkol_literal_arena(), which is
            // never scoped and never reset: the slot is filled lazily on the
            // first evaluation, which for a literal inside a loop is inside
            // that loop's iteration scope, so anything reclaimable would be
            // reclaimed by the first rewind and the cache would then point at
            // memory handed out to the next allocation.
            //
            // Two threads racing to fill the same slot both write the same
            // immutable value; the only word that can differ is the payload
            // pointer, and either names an equal, fully constructed rational.
            // R7RS does not promise `eq?` on two exact rationals of equal
            // value, so nothing observable depends on which one wins.
            const bool literal_rational =
                op->call_op.num_vars == 2 &&
                op->call_op.variables[0].type == ESHKOL_INT64 &&
                op->call_op.variables[1].type == ESHKOL_INT64;
            if (literal_rational) {
                const int64_t lit_num = op->call_op.variables[0].int64_val;
                const int64_t lit_den = op->call_op.variables[1].int64_val;
                std::string slot_name = "eshkol_rat_lit_" +
                    std::to_string(lit_num) + "_over_" + std::to_string(lit_den);
                for (char& c : slot_name) if (c == '-') c = 'n';

                GlobalVariable* slot = module->getNamedGlobal(slot_name);
                if (!slot) {
                    slot = new GlobalVariable(
                        *module, tagged_value_type, /*isConstant=*/false,
                        GlobalValue::InternalLinkage,
                        Constant::getNullValue(tagged_value_type), slot_name);
                }

                Function* fn = builder->GetInsertBlock()->getParent();
                BasicBlock* init_bb = BasicBlock::Create(*context, "rat_lit_init", fn);
                BasicBlock* done_bb = BasicBlock::Create(*context, "rat_lit_done", fn);

                // The slot starts zeroed, so a null payload pointer means "not
                // built yet"; a rational's payload pointer is never null.
                Value* cached = builder->CreateLoad(tagged_value_type, slot, "rat_lit_cached");
                Value* cached_ptr = builder->CreateExtractValue(cached, {4}, "rat_lit_ptr");
                Value* uninit = builder->CreateICmpEQ(
                    cached_ptr, ConstantInt::get(int64_type, 0), "rat_lit_uninit");
                builder->CreateCondBr(uninit, init_bb, done_bb);

                builder->SetInsertPoint(init_bb);
                {
                    auto* ptrTy2 = PointerType::getUnqual(*context);
                    Value* n_alloca = builder->CreateAlloca(tagged_value_type, nullptr, "ratlit_num");
                    Value* d_alloca = builder->CreateAlloca(tagged_value_type, nullptr, "ratlit_den");
                    Value* r_alloca = builder->CreateAlloca(tagged_value_type, nullptr, "ratlit_res");
                    builder->CreateStore(
                        packInt64ToTaggedValue(ConstantInt::get(int64_type, lit_num), true), n_alloca);
                    builder->CreateStore(
                        packInt64ToTaggedValue(ConstantInt::get(int64_type, lit_den), true), d_alloca);
                    Function* mk_fn2 = module->getFunction("eshkol_rational_make_tagged");
                    if (!mk_fn2) {
                        FunctionType* ft = FunctionType::get(Type::getVoidTy(*context),
                            {ptrTy2, ptrTy2, ptrTy2, ptrTy2}, false);
                        mk_fn2 = Function::Create(ft, Function::ExternalLinkage,
                            "eshkol_rational_make_tagged", module.get());
                    }
                    FunctionCallee lit_arena_fn = module->getOrInsertFunction(
                        "eshkol_literal_arena",
                        FunctionType::get(ptrTy2, {}, false));
                    Value* larena = builder->CreateCall(lit_arena_fn, {}, "literal_arena");
                    builder->CreateCall(mk_fn2, {larena, n_alloca, d_alloca, r_alloca});
                    builder->CreateStore(
                        builder->CreateLoad(tagged_value_type, r_alloca), slot);
                    builder->CreateBr(done_bb);
                }

                builder->SetInsertPoint(done_bb);
                co_return builder->CreateLoad(tagged_value_type, slot, "rat_lit");
            }

            TypedValue num_tv = (co_await codegenTypedASTTask(&op->call_op.variables[0]));
            TypedValue den_tv = (co_await codegenTypedASTTask(&op->call_op.variables[1]));
            if (!num_tv.llvm_value || !den_tv.llvm_value) co_return nullptr;
            Value* num_tagged = typedValueToTaggedValue(num_tv);
            Value* den_tagged = typedValueToTaggedValue(den_tv);

            auto* tvTy = tagged_value_type;
            auto* ptrTy = PointerType::getUnqual(*context);
            Value* num_alloca = builder->CreateAlloca(tvTy, nullptr, "mkrat_num");
            Value* den_alloca = builder->CreateAlloca(tvTy, nullptr, "mkrat_den");
            Value* result_alloca = builder->CreateAlloca(tvTy, nullptr, "mkrat_res");
            builder->CreateStore(num_tagged, num_alloca);
            builder->CreateStore(den_tagged, den_alloca);

            Function* mk_fn = module->getFunction("eshkol_rational_make_tagged");
            if (!mk_fn) {
                FunctionType* ft = FunctionType::get(Type::getVoidTy(*context),
                    {ptrTy, ptrTy, ptrTy, ptrTy}, false);
                mk_fn = Function::Create(ft, Function::ExternalLinkage,
                    "eshkol_rational_make_tagged", module.get());
            }
            // SW-164: current allocation arena, so a rational built inside a
            // loop or a region is reclaimed with it (see getArenaPtr).
            Value* arena_ptr = getArenaPtr();
            builder->CreateCall(mk_fn, {arena_ptr, num_alloca, den_alloca, result_alloca});
            co_return builder->CreateLoad(tvTy, result_alloca, "make_rational_result");
        }

        // (rationalize x epsilon) — R7RS: simplest rational within epsilon of x
        if (func_name == "rationalize") {
            if (op->call_op.num_vars != 2) {
                eshkol_arity_error_current("rationalize requires exactly 2 arguments");
                co_return nullptr;
            }
            TypedValue x_tv = (co_await codegenTypedASTTask(&op->call_op.variables[0]));
            TypedValue eps_tv = (co_await codegenTypedASTTask(&op->call_op.variables[1]));
            if (!x_tv.llvm_value || !eps_tv.llvm_value) co_return nullptr;
            Value* x_tagged = typedValueToTaggedValue(x_tv);
            Value* eps_tagged = typedValueToTaggedValue(eps_tv);

            // Allocate stack space for args and result
            auto* tvTy = tagged_value_type;
            Value* x_alloca = builder->CreateAlloca(tvTy, nullptr, "rat_x");
            Value* eps_alloca = builder->CreateAlloca(tvTy, nullptr, "rat_eps");
            Value* result_alloca = builder->CreateAlloca(tvTy, nullptr, "rat_result");
            builder->CreateStore(x_tagged, x_alloca);
            builder->CreateStore(eps_tagged, eps_alloca);

            // Declare runtime function
            Function* rat_fn = module->getFunction("eshkol_rationalize_tagged");
            if (!rat_fn) {
                auto* ptrTy = PointerType::getUnqual(*context);
                FunctionType* ft = FunctionType::get(Type::getVoidTy(*context),
                    {ptrTy, ptrTy, ptrTy, ptrTy}, false);
                rat_fn = Function::Create(ft, Function::ExternalLinkage,
                    "eshkol_rationalize_tagged", module.get());
            }
            Value* arena_ptr = getArenaPtr();  // SW-164: see getArenaPtr()
            builder->CreateCall(rat_fn, {arena_ptr, x_alloca, eps_alloca, result_alloca});
            co_return builder->CreateLoad(tvTy, result_alloca, "rationalize_result");
        }

        // =========================================================================
        // R7RS BYTEVECTORS
        // =========================================================================
        // R7RS Parameter Objects
        // =========================================================================
        if (func_name == "make-parameter") {
            // Preserve the direct CALL_OP route used by eval/JIT and FFI ASTs:
            // it must share the same converter-aware object construction as
            // the parser-recognized special form.
            co_return codegenMakeParameter(op);
        }

        if (func_name == "parameter?") {
            // (parameter? obj) — heap-subtype check for HEAP_SUBTYPE_PARAMETER.
            if (op->call_op.num_vars != 1) {
                eshkol_arity_error_current("parameter? requires exactly 1 argument");
                co_return packBoolToTaggedValue(ConstantInt::getFalse(*context));
            }
            TypedValue tv = (co_await codegenTypedASTTask(&op->call_op.variables[0]));
            if (!tv.llvm_value) co_return nullptr;
            Value* tagged = ensureTaggedValue(tv.llvm_value);
            Value* matches = isHeapSubtype(tagged, HEAP_SUBTYPE_PARAMETER);
            co_return packBoolToTaggedValue(matches);
        }

        // =========================================================================
        // R7RS Bytevector Operations
        // Layout: [header(-8) | length(i64,+0) | data(uint8[],+8)]
        // =========================================================================
        if (func_name == "make-bytevector") {
            // (make-bytevector k) or (make-bytevector k byte)
            TypedValue len_tv = (co_await codegenTypedASTTask(&op->call_op.variables[0]));
            if (!len_tv.llvm_value) co_return nullptr;
            Value* len_tagged = typedValueToTaggedValue(len_tv);
            Value* length = unpackInt64FromTaggedValue(len_tagged);

            Value* fill_byte = ConstantInt::get(int8_type, 0);
            if (op->call_op.num_vars >= 2) {
                TypedValue fill_tv = (co_await codegenTypedASTTask(&op->call_op.variables[1]));
                if (!fill_tv.llvm_value) co_return nullptr;
                Value* fill_tagged = typedValueToTaggedValue(fill_tv);
                Value* fill_i64 = unpackInt64FromTaggedValue(fill_tagged);
                fill_byte = builder->CreateTrunc(fill_i64, int8_type);
            }

            // Allocate: 8 (length) + k (data)
            Value* data_size = builder->CreateAdd(length, ConstantInt::get(int64_type, 8));
            Value* arena_ptr = getArenaPtr();
            Value* bv_ptr = builder->CreateCall(mem->getArenaAllocateWithHeader(),
                {arena_ptr, data_size,
                 ConstantInt::get(int8_type, HEAP_SUBTYPE_BYTEVECTOR),
                 ConstantInt::get(int8_type, 0)});

            // Store length
            builder->CreateStore(length, bv_ptr);

            // Memset data to fill_byte
            Value* data_ptr = builder->CreateGEP(int8_type, bv_ptr,
                ConstantInt::get(int64_type, 8));
            builder->CreateMemSet(data_ptr, fill_byte, length, llvm::MaybeAlign(1));

            co_return packPtrToTaggedValue(bv_ptr, ESHKOL_VALUE_HEAP_PTR);
        }

        if (func_name == "bytevector") {
            // (bytevector byte ...)
            uint64_t n = op->call_op.num_vars;
            // Evaluate every operand before validating any byte. Scheme's
            // operand effects therefore remain observable when an early
            // value is invalid.
            std::vector<Value*> values;
            values.reserve(n);
            for (uint64_t i = 0; i < n; ++i) {
                TypedValue tv = (co_await codegenTypedASTTask(&op->call_op.variables[i]));
                if (!tv.llvm_value) co_return nullptr;
                values.push_back(typedValueToTaggedValue(tv));
            }
            std::vector<Value*> bytes;
            bytes.reserve(n);
            for (Value* value : values) bytes.push_back(emitCheckedByte(value, "bytevector"));

            Value* data_size = ConstantInt::get(int64_type, n + 8);
            Value* arena_ptr = getArenaPtr();
            Value* bv_ptr = builder->CreateCall(mem->getArenaAllocateWithHeader(),
                {arena_ptr, data_size,
                 ConstantInt::get(int8_type, HEAP_SUBTYPE_BYTEVECTOR),
                 ConstantInt::get(int8_type, 0)});
            ctx_->emitConstructorAllocationCheck(bv_ptr);

            builder->CreateStore(ConstantInt::get(int64_type, n), bv_ptr);
            Value* data_ptr = builder->CreateGEP(int8_type, bv_ptr,
                ConstantInt::get(int64_type, 8));

            for (uint64_t i = 0; i < n; i++) {
                Value* dest = builder->CreateGEP(int8_type, data_ptr,
                    ConstantInt::get(int64_type, i));
                builder->CreateStore(bytes[i], dest);
            }

            co_return packPtrToTaggedValue(bv_ptr, ESHKOL_VALUE_HEAP_PTR);
        }

        if (func_name == "bytevector-length") {
            // P8 axis-3 parity: same unconditional variables[0] read as the
            // conversion intrinsics above; `(bytevector-length)` returned 0.
            if (op->call_op.num_vars != 1) {
                eshkol_arity_error_current("bytevector-length requires exactly 1 argument");
                co_return nullptr;
            }
            TypedValue tv = (co_await codegenTypedASTTask(&op->call_op.variables[0]));
            if (!tv.llvm_value) co_return nullptr;
            Value* arg = typedValueToTaggedValue(tv);
            tagged_->requireContainer(arg, eshkol::TaggedValueCodegen::containerBit(HEAP_SUBTYPE_BYTEVECTOR), "bytevector-length", "bytevector");  // SW-221
            Value* ptr = builder->CreateIntToPtr(
                builder->CreateExtractValue(arg, {4}), PointerType::getUnqual(*context));
            Value* len = builder->CreateLoad(int64_type, ptr, "bv_len");
            co_return packInt64ToTaggedValue(len);
        }

        if (func_name == "bytevector-u8-ref") {
            TypedValue bv_tv = (co_await codegenTypedASTTask(&op->call_op.variables[0]));
            TypedValue idx_tv = (co_await codegenTypedASTTask(&op->call_op.variables[1]));
            if (!bv_tv.llvm_value || !idx_tv.llvm_value) co_return nullptr;
            Value* bv = typedValueToTaggedValue(bv_tv);
            tagged_->requireContainer(bv, eshkol::TaggedValueCodegen::containerBit(HEAP_SUBTYPE_BYTEVECTOR), "bytevector-u8-ref", "bytevector");  // SW-221
            Value* idx = typedValueToTaggedValue(idx_tv);
            Value* ptr = builder->CreateIntToPtr(
                builder->CreateExtractValue(bv, {4}), PointerType::getUnqual(*context));
            Value* idx_i64 = unpackInt64FromTaggedValue(idx);
            // R7RS 6.9: an out-of-range index is an error. Without this guard
            // the load below silently read adjacent heap memory.
            Value* bv_len = builder->CreateLoad(int64_type, ptr, "bv_len");
            emitBoundsCheckRaise(
                builder->CreateOr(
                    builder->CreateICmpSLT(idx_i64, ConstantInt::get(int64_type, 0)),
                    builder->CreateICmpSGE(idx_i64, bv_len)),
                "bytevector-u8-ref: index out of bounds");
            Value* data_ptr = builder->CreateGEP(int8_type, ptr,
                ConstantInt::get(int64_type, 8));
            Value* byte_ptr = builder->CreateGEP(int8_type, data_ptr, idx_i64);
            Value* byte_val = builder->CreateLoad(int8_type, byte_ptr, "bv_byte");
            Value* byte_i64 = builder->CreateZExt(byte_val, int64_type);
            co_return packInt64ToTaggedValue(byte_i64);
        }

        if (func_name == "bytevector-u8-set!") {
            TypedValue bv_tv = (co_await codegenTypedASTTask(&op->call_op.variables[0]));
            TypedValue idx_tv = (co_await codegenTypedASTTask(&op->call_op.variables[1]));
            TypedValue val_tv = (co_await codegenTypedASTTask(&op->call_op.variables[2]));
            if (!bv_tv.llvm_value || !idx_tv.llvm_value || !val_tv.llvm_value) co_return nullptr;
            Value* bv = typedValueToTaggedValue(bv_tv);
            tagged_->requireContainer(bv, eshkol::TaggedValueCodegen::containerBit(HEAP_SUBTYPE_BYTEVECTOR), "bytevector-u8-set!", "bytevector");  // SW-221
            Value* idx = typedValueToTaggedValue(idx_tv);
            Value* val = typedValueToTaggedValue(val_tv);
            Value* ptr = builder->CreateIntToPtr(
                builder->CreateExtractValue(bv, {4}), PointerType::getUnqual(*context));
            Value* idx_i64 = unpackInt64FromTaggedValue(idx);
            Value* val_i64 = unpackInt64FromTaggedValue(val);
            // R7RS 6.9: an out-of-range index is an error, and the stored
            // value must be a byte in [0, 255]. Without these guards the
            // store below silently corrupted adjacent heap memory and
            // out-of-range values were truncated mod 256.
            Value* bv_len = builder->CreateLoad(int64_type, ptr, "bv_len");
            emitBoundsCheckRaise(
                builder->CreateOr(
                    builder->CreateICmpSLT(idx_i64, ConstantInt::get(int64_type, 0)),
                    builder->CreateICmpSGE(idx_i64, bv_len)),
                "bytevector-u8-set!: index out of bounds");
            emitBoundsCheckRaise(
                builder->CreateOr(
                    builder->CreateICmpSLT(val_i64, ConstantInt::get(int64_type, 0)),
                    builder->CreateICmpSGT(val_i64, ConstantInt::get(int64_type, 255))),
                "bytevector-u8-set!: byte value out of range");
            Value* data_ptr = builder->CreateGEP(int8_type, ptr,
                ConstantInt::get(int64_type, 8));
            Value* byte_ptr = builder->CreateGEP(int8_type, data_ptr, idx_i64);
            Value* byte_val = builder->CreateTrunc(val_i64, int8_type);
            builder->CreateStore(byte_val, byte_ptr);
            co_return packNullToTaggedValue();
        }

        if (func_name == "dequant-q4_0" || func_name == "dequant-q8_0") {
            // (dequant-q4_0 bytevector n) / (dequant-q8_0 bytevector n)
            // Dequantize n weights of GGUF q4_0/q8_0 blocks (held in a
            // bytevector) into a 1-D f64 tensor — lets Eshkol consume Kimi's
            // quantized weights directly, feeding the f16 GemmEx path.
            if (op->call_op.num_vars != 2) {
                eshkol_error("%s requires (bytevector count)", func_name.c_str());
                co_return nullptr;
            }
            TypedValue bv_tv = (co_await codegenTypedASTTask(&op->call_op.variables[0]));
            TypedValue n_tv  = (co_await codegenTypedASTTask(&op->call_op.variables[1]));
            if (!bv_tv.llvm_value || !n_tv.llvm_value) co_return nullptr;
            Value* bv = typedValueToTaggedValue(bv_tv);
            Value* n  = unpackInt64FromTaggedValue(typedValueToTaggedValue(n_tv));
            Value* bv_ptr = builder->CreateIntToPtr(
                builder->CreateExtractValue(bv, {4}), PointerType::getUnqual(*context));
            // Bytevector data lives after the 8-byte length header.
            Value* blocks = builder->CreateGEP(int8_type, bv_ptr,
                ConstantInt::get(int64_type, 8));

            Value* arena_ptr = getArenaPtr();
            Value* tensor = builder->CreateCall(mem->getArenaAllocateTensorWithHeader(), {arena_ptr});
            // 1-D dims = [n]
            Value* dims = builder->CreateCall(mem->getArenaAllocate(),
                {arena_ptr, ConstantInt::get(int64_type, sizeof(uint64_t))});
            builder->CreateStore(n, dims);
            builder->CreateStore(dims, builder->CreateStructGEP(tensor_type, tensor, 0));
            builder->CreateStore(ConstantInt::get(int64_type, 1),
                builder->CreateStructGEP(tensor_type, tensor, 1));
            builder->CreateStore(n, builder->CreateStructGEP(tensor_type, tensor, 3));
            // elements: n int64 (double bit patterns)
            Value* elems_size = builder->CreateMul(n, ConstantInt::get(int64_type, sizeof(int64_t)));
            Value* elems = builder->CreateCall(mem->getArenaAllocate(), {arena_ptr, elems_size});
            builder->CreateStore(elems, builder->CreateStructGEP(tensor_type, tensor, 2));
            // void eshkol_dequant_q4_0/q8_0(const uint8_t* blocks, int64_t* out, int64_t n)
            const char* rt = (func_name == "dequant-q4_0") ? "eshkol_dequant_q4_0"
                                                           : "eshkol_dequant_q8_0";
            Function* deq = module->getFunction(rt);
            if (!deq) {
                FunctionType* ft = FunctionType::get(builder->getVoidTy(),
                    {PointerType::getUnqual(*context), PointerType::getUnqual(*context), int64_type}, false);
                deq = Function::Create(ft, Function::ExternalLinkage, rt, module.get());
            }
            builder->CreateCall(deq, {blocks, elems, n});
            Value* t_int = builder->CreatePtrToInt(tensor, int64_type);
            co_return packPtrToTaggedValue(t_int, ESHKOL_VALUE_HEAP_PTR);
        }

        if (func_name == "bytevector?") {
            TypedValue tv = (co_await codegenTypedASTTask(&op->call_op.variables[0]));
            if (!tv.llvm_value) co_return nullptr;
            Value* arg = typedValueToTaggedValue(tv);
            Value* type_tag = builder->CreateExtractValue(arg, {0});
            Value* is_heap = builder->CreateICmpEQ(type_tag,
                ConstantInt::get(int8_type, ESHKOL_VALUE_HEAP_PTR));

            Function* current_func = builder->GetInsertBlock()->getParent();
            BasicBlock* check_bb = BasicBlock::Create(*context, "bv_check", current_func);
            BasicBlock* false_bb = BasicBlock::Create(*context, "bv_false", current_func);
            BasicBlock* merge_bb = BasicBlock::Create(*context, "bv_merge", current_func);
            builder->CreateCondBr(is_heap, check_bb, false_bb);

            builder->SetInsertPoint(check_bb);
            Value* ptr = builder->CreateIntToPtr(
                builder->CreateExtractValue(arg, {4}), PointerType::getUnqual(*context));
            Value* header = builder->CreateLoad(int8_type,
                builder->CreateGEP(int8_type, ptr, ConstantInt::get(int64_type, eshkol::CodegenContext::headerFieldOffset(eshkol::CodegenContext::ObjectHeaderField::Subtype))));
            Value* is_bv = builder->CreateICmpEQ(header,
                ConstantInt::get(int8_type, HEAP_SUBTYPE_BYTEVECTOR));
            builder->CreateBr(merge_bb);

            builder->SetInsertPoint(false_bb);
            builder->CreateBr(merge_bb);

            builder->SetInsertPoint(merge_bb);
            PHINode* phi = builder->CreatePHI(Type::getInt1Ty(*context), 2);
            phi->addIncoming(is_bv, check_bb);
            phi->addIncoming(ConstantInt::getFalse(*context), false_bb);
            co_return packBoolToTaggedValue(phi);
        }

        if (func_name == "bytevector-copy") {
            // (bytevector-copy bv [start [end]]) — returns new bytevector
            TypedValue bv_tv = (co_await codegenTypedASTTask(&op->call_op.variables[0]));
            if (!bv_tv.llvm_value) co_return nullptr;
            Value* src = typedValueToTaggedValue(bv_tv);
            Value* src_ptr = builder->CreateIntToPtr(
                builder->CreateExtractValue(src, {4}), PointerType::getUnqual(*context));
            Value* src_len = builder->CreateLoad(int64_type, src_ptr, "bv_src_len");

            Value* start = ConstantInt::get(int64_type, 0);
            Value* end = src_len;
            if (op->call_op.num_vars >= 2) {
                TypedValue s_tv = (co_await codegenTypedASTTask(&op->call_op.variables[1]));
                if (!s_tv.llvm_value) co_return nullptr;
                start = unpackInt64FromTaggedValue(typedValueToTaggedValue(s_tv));
            }
            if (op->call_op.num_vars >= 3) {
                TypedValue e_tv = (co_await codegenTypedASTTask(&op->call_op.variables[2]));
                if (!e_tv.llvm_value) co_return nullptr;
                end = unpackInt64FromTaggedValue(typedValueToTaggedValue(e_tv));
            }
            // R7RS 6.9: 0 <= start <= end <= (bytevector-length bv). Without
            // this guard an out-of-range `end` produced a bytevector whose
            // payload was copied out of adjacent heap memory.
            Value* zero64 = ConstantInt::get(int64_type, 0);
            emitBoundsCheckRaise(
                builder->CreateOr(
                    builder->CreateOr(
                        builder->CreateICmpSLT(start, zero64),
                        builder->CreateICmpSLT(end, start)),
                    builder->CreateICmpSGT(end, src_len)),
                "bytevector-copy: index out of bounds");
            Value* new_len = builder->CreateSub(end, start);

            // Allocate new bytevector
            Value* data_size = builder->CreateAdd(new_len, ConstantInt::get(int64_type, 8));
            Value* arena_ptr = getArenaPtr();
            Value* new_bv = builder->CreateCall(mem->getArenaAllocateWithHeader(),
                {arena_ptr, data_size,
                 ConstantInt::get(int8_type, HEAP_SUBTYPE_BYTEVECTOR),
                 ConstantInt::get(int8_type, 0)});
            builder->CreateStore(new_len, new_bv);

            Value* new_data = builder->CreateGEP(int8_type, new_bv,
                ConstantInt::get(int64_type, 8));
            Value* src_data = builder->CreateGEP(int8_type, src_ptr,
                builder->CreateAdd(ConstantInt::get(int64_type, 8), start));
            builder->CreateMemCpy(new_data, llvm::MaybeAlign(1),
                src_data, llvm::MaybeAlign(1), new_len);

            co_return packPtrToTaggedValue(new_bv, ESHKOL_VALUE_HEAP_PTR);
        }

        if (func_name == "bytevector-copy!") {
            // (bytevector-copy! to at from [start [end]])
            TypedValue to_tv = (co_await codegenTypedASTTask(&op->call_op.variables[0]));
            TypedValue at_tv = (co_await codegenTypedASTTask(&op->call_op.variables[1]));
            TypedValue from_tv = (co_await codegenTypedASTTask(&op->call_op.variables[2]));
            if (!to_tv.llvm_value || !at_tv.llvm_value || !from_tv.llvm_value) co_return nullptr;

            Value* to_ptr = builder->CreateIntToPtr(
                builder->CreateExtractValue(typedValueToTaggedValue(to_tv), {4}),
                PointerType::getUnqual(*context));
            Value* at_idx = unpackInt64FromTaggedValue(typedValueToTaggedValue(at_tv));
            Value* from_ptr = builder->CreateIntToPtr(
                builder->CreateExtractValue(typedValueToTaggedValue(from_tv), {4}),
                PointerType::getUnqual(*context));
            Value* from_len = builder->CreateLoad(int64_type, from_ptr, "bv_from_len");

            Value* start = ConstantInt::get(int64_type, 0);
            Value* end = from_len;
            if (op->call_op.num_vars >= 4) {
                TypedValue s_tv = (co_await codegenTypedASTTask(&op->call_op.variables[3]));
                if (!s_tv.llvm_value) co_return nullptr;
                start = unpackInt64FromTaggedValue(typedValueToTaggedValue(s_tv));
            }
            if (op->call_op.num_vars >= 5) {
                TypedValue e_tv = (co_await codegenTypedASTTask(&op->call_op.variables[4]));
                if (!e_tv.llvm_value) co_return nullptr;
                end = unpackInt64FromTaggedValue(typedValueToTaggedValue(e_tv));
            }
            Value* count = builder->CreateSub(end, start);

            // R7RS 6.9: 0 <= start <= end <= (bytevector-length from) and the
            // (end - start) bytes must fit in `to` at `at`. Without this guard
            // the memmove below silently ran off either bytevector.
            Value* to_len = builder->CreateLoad(int64_type, to_ptr, "bv_to_len");
            Value* zero64 = ConstantInt::get(int64_type, 0);
            emitBoundsCheckRaise(
                builder->CreateOr(
                    builder->CreateOr(
                        builder->CreateOr(
                            builder->CreateICmpSLT(start, zero64),
                            builder->CreateICmpSLT(end, start)),
                        builder->CreateICmpSGT(end, from_len)),
                    builder->CreateOr(
                        builder->CreateICmpSLT(at_idx, zero64),
                        builder->CreateICmpSGT(builder->CreateAdd(at_idx, count), to_len))),
                "bytevector-copy!: index out of bounds");

            Value* dest = builder->CreateGEP(int8_type, to_ptr,
                builder->CreateAdd(ConstantInt::get(int64_type, 8), at_idx));
            Value* src_start = builder->CreateGEP(int8_type, from_ptr,
                builder->CreateAdd(ConstantInt::get(int64_type, 8), start));
            builder->CreateMemMove(dest, llvm::MaybeAlign(1),
                src_start, llvm::MaybeAlign(1), count);

            co_return packNullToTaggedValue();
        }

        if (func_name == "bytevector-append") {
            // (bytevector-append bv ...)
            uint64_t n = op->call_op.num_vars;
            if (n == 0) {
                Value* arena_ptr = getArenaPtr();
                Value* bv = builder->CreateCall(mem->getArenaAllocateWithHeader(),
                    {arena_ptr, ConstantInt::get(int64_type, 8),
                     ConstantInt::get(int8_type, HEAP_SUBTYPE_BYTEVECTOR),
                     ConstantInt::get(int8_type, 0)});
                builder->CreateStore(ConstantInt::get(int64_type, 0), bv);
                co_return packPtrToTaggedValue(bv, ESHKOL_VALUE_HEAP_PTR);
            }

            std::vector<Value*> ptrs, lens;
            for (uint64_t i = 0; i < n; i++) {
                TypedValue tv = (co_await codegenTypedASTTask(&op->call_op.variables[i]));
                if (!tv.llvm_value) co_return nullptr;
                Value* tagged = typedValueToTaggedValue(tv);
                Value* ptr = builder->CreateIntToPtr(
                    builder->CreateExtractValue(tagged, {4}), PointerType::getUnqual(*context));
                Value* len = builder->CreateLoad(int64_type, ptr);
                ptrs.push_back(ptr);
                lens.push_back(len);
            }

            Value* total = lens[0];
            for (uint64_t i = 1; i < n; i++) {
                total = builder->CreateAdd(total, lens[i]);
            }

            Value* data_size = builder->CreateAdd(total, ConstantInt::get(int64_type, 8));
            Value* arena_ptr = getArenaPtr();
            Value* new_bv = builder->CreateCall(mem->getArenaAllocateWithHeader(),
                {arena_ptr, data_size,
                 ConstantInt::get(int8_type, HEAP_SUBTYPE_BYTEVECTOR),
                 ConstantInt::get(int8_type, 0)});
            builder->CreateStore(total, new_bv);

            Value* new_data = builder->CreateGEP(int8_type, new_bv,
                ConstantInt::get(int64_type, 8));
            Value* offset = ConstantInt::get(int64_type, 0);
            for (uint64_t i = 0; i < n; i++) {
                Value* src_data = builder->CreateGEP(int8_type, ptrs[i],
                    ConstantInt::get(int64_type, 8));
                Value* dest = builder->CreateGEP(int8_type, new_data, offset);
                builder->CreateMemCpy(dest, llvm::MaybeAlign(1),
                    src_data, llvm::MaybeAlign(1), lens[i]);
                offset = builder->CreateAdd(offset, lens[i]);
            }

            co_return packPtrToTaggedValue(new_bv, ESHKOL_VALUE_HEAP_PTR);
        }

        if (func_name == "utf8->string") {
            // (utf8->string bv [start [end]]) — bytevector slice to validated UTF-8 string
            if (op->call_op.num_vars < 1 || op->call_op.num_vars > 3) {
                eshkol_arity_error_current("utf8->string requires 1 to 3 arguments");
                co_return nullptr;
            }
            TypedValue bv_tv = (co_await codegenTypedASTTask(&op->call_op.variables[0]));
            if (!bv_tv.llvm_value) co_return nullptr;
            Value* bv = typedValueToTaggedValue(bv_tv);
            tagged_->requireContainer(
                bv, eshkol::TaggedValueCodegen::containerBit(HEAP_SUBTYPE_BYTEVECTOR),
                "utf8->string", "bytevector");
            Value* bv_ptr = builder->CreateIntToPtr(
                builder->CreateExtractValue(bv, {4}), PointerType::getUnqual(*context));
            Value* bv_len = builder->CreateLoad(int64_type, bv_ptr);

            Value* start = ConstantInt::get(int64_type, 0);
            Value* end = bv_len;
            if (op->call_op.num_vars >= 2) {
                TypedValue s_tv = (co_await codegenTypedASTTask(&op->call_op.variables[1]));
                if (!s_tv.llvm_value) co_return nullptr;
                Value* s_val = typedValueToTaggedValue(s_tv);
                emitBoundsCheckRaise(builder->CreateNot(tagged_->isInt64(s_val)),
                                     "utf8->string: expected exact integer index");
                start = unpackInt64FromTaggedValue(s_val);
            }
            if (op->call_op.num_vars >= 3) {
                TypedValue e_tv = (co_await codegenTypedASTTask(&op->call_op.variables[2]));
                if (!e_tv.llvm_value) co_return nullptr;
                Value* e_val = typedValueToTaggedValue(e_tv);
                emitBoundsCheckRaise(builder->CreateNot(tagged_->isInt64(e_val)),
                                     "utf8->string: expected exact integer index");
                end = unpackInt64FromTaggedValue(e_val);
            }
            emitBoundsCheckRaise(
                builder->CreateOr(
                    builder->CreateICmpSLT(start, ConstantInt::get(int64_type, 0)),
                    builder->CreateOr(
                        builder->CreateICmpSLT(end, start),
                        builder->CreateICmpSGT(end, bv_len))),
                "utf8->string: index out of bounds");

            Value* str_len = builder->CreateSub(end, start);
            Value* bv_data = builder->CreateGEP(int8_type, bv_ptr,
                builder->CreateAdd(ConstantInt::get(int64_type, 8), start));

            FunctionCallee utf8_valid_fn = module->getOrInsertFunction(
                "eshkol_utf8_is_valid",
                FunctionType::get(int32_type, {ptr_type, int64_type}, false));
            Value* is_valid_utf8 = builder->CreateCall(utf8_valid_fn, {bv_data, str_len});
            emitBoundsCheckRaise(
                builder->CreateICmpEQ(is_valid_utf8, ConstantInt::get(int32_type, 0)),
                "utf8->string: invalid UTF-8 sequence");

            // Allocate string with header: str_len + 1 (null terminator)
            Value* str_alloc_size = builder->CreateAdd(str_len, ConstantInt::get(int64_type, 1));
            Value* arena_ptr = getArenaPtr();
            Value* str_ptr = builder->CreateCall(mem->getArenaAllocateWithHeader(),
                {arena_ptr, str_alloc_size,
                 ConstantInt::get(int8_type, HEAP_SUBTYPE_STRING),
                 ConstantInt::get(int8_type, 0)});

            // Copy validated bytes
            builder->CreateMemCpy(str_ptr, llvm::MaybeAlign(1),
                bv_data, llvm::MaybeAlign(1), str_len);

            // Null-terminate
            Value* null_pos = builder->CreateGEP(int8_type, str_ptr, str_len);
            builder->CreateStore(ConstantInt::get(int8_type, 0), null_pos);

            co_return packPtrToTaggedValue(str_ptr, ESHKOL_VALUE_HEAP_PTR);
        }

        if (func_name == "string->utf8") {
            // R7RS 6.9: optional bounds select CHARACTERS, not UTF-8 bytes.
            if (op->call_op.num_vars < 1 || op->call_op.num_vars > 3) {
                eshkol_arity_error_current("string->utf8 requires 1 to 3 arguments");
                co_return nullptr;
            }
            TypedValue str_tv = (co_await codegenTypedASTTask(&op->call_op.variables[0]));
            if (!str_tv.llvm_value) co_return nullptr;
            Value* str = typedValueToTaggedValue(str_tv);
            emitBoundsCheckRaise(builder->CreateNot(tagged_->isString(str)),
                                 "string->utf8: expected string");
            Value* str_ptr = builder->CreateIntToPtr(
                builder->CreateExtractValue(str, {4}), ptr_type);
            Value* arena_ptr = getArenaPtr();
            if (op->call_op.num_vars >= 2) {
                FunctionCallee char_length = module->getOrInsertFunction(
                    "eshkol_utf8_strlen", FunctionType::get(int64_type, {ptr_type}, false));
                Value* full_chars = builder->CreateCall(char_length, {str_ptr});
                Value* bounds[2] = {nullptr, full_chars};
                for (uint32_t i = 1; i < op->call_op.num_vars; ++i) {
                    TypedValue index_tv = (co_await codegenTypedASTTask(&op->call_op.variables[i]));
                    if (!index_tv.llvm_value) co_return nullptr;
                    Value* index = typedValueToTaggedValue(index_tv);
                    emitBoundsCheckRaise(builder->CreateNot(tagged_->isInt64(index)),
                                         "string->utf8: expected exact integer index");
                    bounds[i - 1] = unpackInt64FromTaggedValue(index);
                }
                emitBoundsCheckRaise(builder->CreateOr(
                    builder->CreateICmpSLT(bounds[0], ConstantInt::get(int64_type, 0)),
                    builder->CreateOr(builder->CreateICmpSLT(bounds[1], bounds[0]),
                                      builder->CreateICmpSGT(bounds[1], full_chars))),
                    "string->utf8: index out of bounds");
                FunctionCallee substring = module->getOrInsertFunction(
                    "eshkol_utf8_substring",
                    FunctionType::get(ptr_type, {ptr_type, int64_type, int64_type, ptr_type}, false));
                str_ptr = builder->CreateCall(substring, {str_ptr, bounds[0], bounds[1], arena_ptr});
            }
            // Header length preserves embedded NULs, unlike strlen.
            FunctionCallee byte_length = module->getOrInsertFunction(
                "eshkol_string_byte_length", FunctionType::get(int64_type, {ptr_type}, false));
            Value* bv_len = builder->CreateCall(byte_length, {str_ptr});
            Value* data_size = builder->CreateAdd(bv_len, ConstantInt::get(int64_type, 8));
            Value* bv_ptr = builder->CreateCall(mem->getArenaAllocateWithHeader(),
                {arena_ptr, data_size,
                 ConstantInt::get(int8_type, HEAP_SUBTYPE_BYTEVECTOR),
                 ConstantInt::get(int8_type, 0)});
            builder->CreateStore(bv_len, bv_ptr);
            Value* bv_data = builder->CreateGEP(int8_type, bv_ptr,
                ConstantInt::get(int64_type, 8));
            builder->CreateMemCpy(bv_data, llvm::MaybeAlign(1),
                str_ptr, llvm::MaybeAlign(1), bv_len);
            co_return packPtrToTaggedValue(bv_ptr, ESHKOL_VALUE_HEAP_PTR);
        }

        // Handle tensor operations (numerical arrays) - MIGRATED to TensorCodegen
        if (func_name == "tensor-get") co_return tensor_->tensorGet(op);
        if (func_name == "vref") co_return codegenTensorVectorRef(op);  // Tensor 1D access (AD-aware)
        if (func_name == "tensor-ref") {
            // tensor-ref: 2 args → 1D scalar vref (AD-aware); 3+ → multi-dim tensorGet.
            // The 2-arg vref path ALSO transparently handles `(tensor-ref t (list i))`
            // — the NumPy/JAX-style list-wrapped index that Sigma's fit.esk uses —
            // via a runtime CONS_PTR check that extracts the car before indexing.
            if (op->call_op.num_vars >= 3) co_return tensor_->tensorGet(op);
            co_return codegenTensorVectorRef(op);
        }
        if (func_name == "tensor-set" || func_name == "tensor-set!") co_return tensor_->tensorSet(op);
        // O(1) hash-table dispatch (15 builtins, zero precedence change)
        using DispatchFn11 = Value* (*)(EshkolLLVMCodeGen*, const eshkol_operations_t*);
        static const std::unordered_map<std::string_view, DispatchFn11> kBuiltinTable11Dispatch = {
            {"tensor-rect-fill!", [](EshkolLLVMCodeGen* self, const eshkol_operations_t* op) -> Value* { return self->tensor_->tensorRectFill(op); }},
            {"tensor-disk-fill!", [](EshkolLLVMCodeGen* self, const eshkol_operations_t* op) -> Value* { return self->tensor_->tensorDiskFill(op); }},
            {"tensor", [](EshkolLLVMCodeGen* self, const eshkol_operations_t* op) -> Value* { return self->tensor_->makeTensor(op); }},
            {"vector?", [](EshkolLLVMCodeGen* self, const eshkol_operations_t* op) -> Value* { return self->codegenVectorPredicate(op); }},
            {"make-vector", [](EshkolLLVMCodeGen* self, const eshkol_operations_t* op) -> Value* { return self->coll_->makeVector(op); }},
            {"vector", [](EshkolLLVMCodeGen* self, const eshkol_operations_t* op) -> Value* { return self->coll_->vector(op); }},
            {"vector-ref", [](EshkolLLVMCodeGen* self, const eshkol_operations_t* op) -> Value* { return self->coll_->vectorRef(op); }},
            {"vector-set!", [](EshkolLLVMCodeGen* self, const eshkol_operations_t* op) -> Value* { return self->coll_->vectorSet(op); }},
            {"vector-length", [](EshkolLLVMCodeGen* self, const eshkol_operations_t* op) -> Value* { return self->coll_->vectorLength(op); }},
            {"vector-copy!", [](EshkolLLVMCodeGen* self, const eshkol_operations_t* op) -> Value* { return self->coll_->vectorCopy(op); }},
            {"vector-copy", [](EshkolLLVMCodeGen* self, const eshkol_operations_t* op) -> Value* { return self->coll_->vectorCopyNew(op); }},
            {"vector-append", [](EshkolLLVMCodeGen* self, const eshkol_operations_t* op) -> Value* { return self->coll_->vectorAppend(op); }},
            {"vector-fill!", [](EshkolLLVMCodeGen* self, const eshkol_operations_t* op) -> Value* { return self->coll_->vectorFill(op); }},
            {"vector->list", [](EshkolLLVMCodeGen* self, const eshkol_operations_t* op) -> Value* { return self->coll_->vectorToList(op); }},
            {"list->vector", [](EshkolLLVMCodeGen* self, const eshkol_operations_t* op) -> Value* { return self->coll_->listToVector(op); }},
        };
        if (auto it = kBuiltinTable11Dispatch.find(func_name); it != kBuiltinTable11Dispatch.end()) {
            co_return it->second(this, op);
        }
        if (func_name == "vector-for-each") {
            // R7RS: (vector-for-each proc vec1 vec2 ...) — variadic over N
            // vectors, applying proc to corresponding elements up to the
            // SHORTEST length. Accepts both Scheme vectors (16-byte tagged
            // elems) and tensors (8-byte doubles), per-arg. alloca loop
            // counter (not PHI) because codegenClosureCall creates many blocks.
            if (op->call_op.num_vars < 2) {
                eshkol_error("vector-for-each requires a procedure and at least one vector");
                co_return nullptr;
            }
            Value* func_val = (co_await codegenASTTask(&op->call_op.variables[0]));
            if (!func_val) co_return nullptr;
            func_val = ensureTaggedValue(func_val);
            Function* cur_func = builder->GetInsertBlock()->getParent();
            int n_vecs = op->call_op.num_vars - 1;


            std::vector<Value*> is_tensors(n_vecs), elems_ptrs(n_vecs),
                                base_ptrs(n_vecs), lengths(n_vecs), tagged_slots(n_vecs);
            Value* nullp = ConstantPointerNull::get(PointerType::getUnqual(*context));
            for (int a = 0; a < n_vecs; a++) {
                Value* va = (co_await codegenASTTask(&op->call_op.variables[a + 1]));
                if (!va) co_return nullptr;
                va = ensureTaggedValue(va);
                va = tagged_->resolveSequenceOperand(va, "vector-for-each");  // SW-221
                Value* vpi = unpackInt64FromTaggedValue(va);
                Value* vp = builder->CreateIntToPtr(vpi, PointerType::getUnqual(*context));
                Value* hdr = builder->CreateGEP(int8_type, vp, ConstantInt::get(int64_type, eshkol::CodegenContext::headerFieldOffset(eshkol::CodegenContext::ObjectHeaderField::Subtype)));
                Value* st = builder->CreateLoad(int8_type, hdr);
                Value* is_t = builder->CreateICmpEQ(st, ConstantInt::get(int8_type, HEAP_SUBTYPE_TENSOR));
                BasicBlock* tb = BasicBlock::Create(*context, "vfe_at", cur_func);
                BasicBlock* vb = BasicBlock::Create(*context, "vfe_av", cur_func);
                BasicBlock* mb = BasicBlock::Create(*context, "vfe_am", cur_func);
                builder->CreateCondBr(is_t, tb, vb);
                builder->SetInsertPoint(tb);
                Value* tlen = builder->CreateLoad(int64_type, builder->CreateStructGEP(tensor_type, vp, 3));
                Value* telems = builder->CreateLoad(PointerType::getUnqual(*context), builder->CreateStructGEP(tensor_type, vp, 2));
                // ADR-0020: a promoted (boxed) carrier's slots are tagged values.
                Value* tdtype = builder->CreateLoad(int64_type, builder->CreateStructGEP(tensor_type, vp, 4));
                Value* t_tagged = ctx_->emitDtypeHasTaggedSlots(tdtype);
                builder->CreateBr(mb);
                BasicBlock* tb_exit = builder->GetInsertBlock();
                builder->SetInsertPoint(vb);
                Value* vlen = builder->CreateLoad(int64_type, vp);
                Value* vbase = builder->CreateGEP(int8_type, vp, ConstantInt::get(int64_type, 8));
                builder->CreateBr(mb);
                BasicBlock* vb_exit = builder->GetInsertBlock();
                builder->SetInsertPoint(mb);
                PHINode* len_phi = builder->CreatePHI(int64_type, 2);
                len_phi->addIncoming(tlen, tb_exit); len_phi->addIncoming(vlen, vb_exit);
                PHINode* elems_phi = builder->CreatePHI(PointerType::getUnqual(*context), 2);
                elems_phi->addIncoming(telems, tb_exit); elems_phi->addIncoming(nullp, vb_exit);
                PHINode* base_phi = builder->CreatePHI(PointerType::getUnqual(*context), 2);
                base_phi->addIncoming(nullp, tb_exit); base_phi->addIncoming(vbase, vb_exit);
                PHINode* tagged_phi = builder->CreatePHI(builder->getInt1Ty(), 2);
                tagged_phi->addIncoming(t_tagged, tb_exit);
                tagged_phi->addIncoming(builder->getFalse(), vb_exit);
                is_tensors[a] = is_t; lengths[a] = len_phi;
                elems_ptrs[a] = elems_phi; base_ptrs[a] = base_phi;
                tagged_slots[a] = tagged_phi;
            }

            // Iterate to the shortest length.
            Value* min_len = lengths[0];
            for (int a = 1; a < n_vecs; a++) {
                Value* lt = builder->CreateICmpULT(lengths[a], min_len);
                min_len = builder->CreateSelect(lt, lengths[a], min_len);
            }

            Value* idx_ptr = builder->CreateAlloca(int64_type, nullptr, "vfe_idx");
            builder->CreateStore(ConstantInt::get(int64_type, 0), idx_ptr);
            BasicBlock* cond_bb = BasicBlock::Create(*context, "vfe_cond", cur_func);
            BasicBlock* body_bb = BasicBlock::Create(*context, "vfe_body", cur_func);
            BasicBlock* done_bb = BasicBlock::Create(*context, "vfe_done", cur_func);
            builder->CreateBr(cond_bb);
            builder->SetInsertPoint(cond_bb);
            Value* i = builder->CreateLoad(int64_type, idx_ptr);
            builder->CreateCondBr(builder->CreateICmpUGE(i, min_len), done_bb, body_bb);
            builder->SetInsertPoint(body_bb);
            Value* ci = builder->CreateLoad(int64_type, idx_ptr);
            std::vector<Value*> call_args;
            for (int a = 0; a < n_vecs; a++)
                call_args.push_back(loadSequenceElement(is_tensors[a], tagged_slots[a], elems_ptrs[a], base_ptrs[a], ci));
            codegenClosureCall(func_val, call_args, "vector-for-each");
            // Reload the counter — the element load and the closure call create blocks.
            Value* ci2 = builder->CreateLoad(int64_type, idx_ptr);
            builder->CreateStore(builder->CreateAdd(ci2, ConstantInt::get(int64_type, 1)), idx_ptr);
            builder->CreateBr(cond_bb);
            builder->SetInsertPoint(done_bb);
            co_return packUnspecifiedToTaggedValue();  // ADR-0024
        }
        // R7RS vector-map: (vector-map proc vector) → vector
        // Handles both Scheme vectors (16-byte tagged elements) and tensors (8-byte doubles)
        // Always returns a Scheme vector (tagged elements)
        // Uses alloca pattern (not PHI) because codegenClosureCall creates 15+ basic blocks
        if (func_name == "vector-map") {
            // R7RS: (vector-map proc vec1 vec2 ...) — variadic over N vectors,
            // applying proc to corresponding elements up to the SHORTEST length;
            // returns a fresh Scheme vector (tagged elements). Accepts both
            // Scheme vectors and tensors per-arg. alloca loop counter (not PHI).
            if (op->call_op.num_vars < 2) {
                eshkol_error("vector-map requires a procedure and at least one vector");
                co_return nullptr;
            }
            Value* func_val = (co_await codegenASTTask(&op->call_op.variables[0]));
            if (!func_val) co_return nullptr;
            func_val = ensureTaggedValue(func_val);
            Function* cur_func = builder->GetInsertBlock()->getParent();
            int n_vecs = op->call_op.num_vars - 1;


            std::vector<Value*> is_tensors(n_vecs), elems_ptrs(n_vecs),
                                base_ptrs(n_vecs), lengths(n_vecs), tagged_slots(n_vecs);
            Value* nullp = ConstantPointerNull::get(PointerType::getUnqual(*context));
            for (int a = 0; a < n_vecs; a++) {
                Value* va = (co_await codegenASTTask(&op->call_op.variables[a + 1]));
                if (!va) co_return nullptr;
                va = ensureTaggedValue(va);
                va = tagged_->resolveSequenceOperand(va, "vector-map");  // SW-221
                Value* vpi = unpackInt64FromTaggedValue(va);
                Value* vp = builder->CreateIntToPtr(vpi, PointerType::getUnqual(*context));
                Value* hdr = builder->CreateGEP(int8_type, vp, ConstantInt::get(int64_type, eshkol::CodegenContext::headerFieldOffset(eshkol::CodegenContext::ObjectHeaderField::Subtype)));
                Value* st = builder->CreateLoad(int8_type, hdr);
                Value* is_t = builder->CreateICmpEQ(st, ConstantInt::get(int8_type, HEAP_SUBTYPE_TENSOR));
                BasicBlock* tb = BasicBlock::Create(*context, "vm_at", cur_func);
                BasicBlock* vb = BasicBlock::Create(*context, "vm_av", cur_func);
                BasicBlock* mb = BasicBlock::Create(*context, "vm_am", cur_func);
                builder->CreateCondBr(is_t, tb, vb);
                builder->SetInsertPoint(tb);
                Value* tlen = builder->CreateLoad(int64_type, builder->CreateStructGEP(tensor_type, vp, 3));
                Value* telems = builder->CreateLoad(PointerType::getUnqual(*context), builder->CreateStructGEP(tensor_type, vp, 2));
                // ADR-0020: a promoted (boxed) carrier's slots are tagged values.
                Value* tdtype = builder->CreateLoad(int64_type, builder->CreateStructGEP(tensor_type, vp, 4));
                Value* t_tagged = ctx_->emitDtypeHasTaggedSlots(tdtype);
                builder->CreateBr(mb);
                BasicBlock* tb_exit = builder->GetInsertBlock();
                builder->SetInsertPoint(vb);
                Value* vlen = builder->CreateLoad(int64_type, vp);
                Value* vbase = builder->CreateGEP(int8_type, vp, ConstantInt::get(int64_type, 8));
                builder->CreateBr(mb);
                BasicBlock* vb_exit = builder->GetInsertBlock();
                builder->SetInsertPoint(mb);
                PHINode* len_phi = builder->CreatePHI(int64_type, 2);
                len_phi->addIncoming(tlen, tb_exit); len_phi->addIncoming(vlen, vb_exit);
                PHINode* elems_phi = builder->CreatePHI(PointerType::getUnqual(*context), 2);
                elems_phi->addIncoming(telems, tb_exit); elems_phi->addIncoming(nullp, vb_exit);
                PHINode* base_phi = builder->CreatePHI(PointerType::getUnqual(*context), 2);
                base_phi->addIncoming(nullp, tb_exit); base_phi->addIncoming(vbase, vb_exit);
                PHINode* tagged_phi = builder->CreatePHI(builder->getInt1Ty(), 2);
                tagged_phi->addIncoming(t_tagged, tb_exit);
                tagged_phi->addIncoming(builder->getFalse(), vb_exit);
                is_tensors[a] = is_t; lengths[a] = len_phi;
                elems_ptrs[a] = elems_phi; base_ptrs[a] = base_phi;
                tagged_slots[a] = tagged_phi;
            }

            // Result length is the shortest of the inputs.
            Value* vec_len = lengths[0];
            for (int a = 1; a < n_vecs; a++) {
                Value* lt = builder->CreateICmpULT(lengths[a], vec_len);
                vec_len = builder->CreateSelect(lt, lengths[a], vec_len);
            }

            // Allocate result vector (always Scheme vector).
            Value* elem_size = builder->CreateMul(vec_len, ConstantInt::get(int64_type, 16));
            Value* alloc_size = builder->CreateAdd(elem_size, ConstantInt::get(int64_type, 8));
            Value* arena_ptr = getArenaPtr();
            llvm::FunctionCallee alloc_fn = module->getOrInsertFunction("arena_allocate_with_header",
                FunctionType::get(PointerType::getUnqual(*context),
                    {PointerType::getUnqual(*context), int64_type, int64_type, int64_type}, false));
            Value* new_vec = builder->CreateCall(alloc_fn, {arena_ptr, alloc_size,
                ConstantInt::get(int64_type, HEAP_SUBTYPE_VECTOR),
                ConstantInt::get(int64_type, 0)});
            builder->CreateStore(vec_len, new_vec);
            Value* new_elem_base = builder->CreateGEP(int8_type, new_vec, ConstantInt::get(int64_type, 8));

            Value* idx_ptr = builder->CreateAlloca(int64_type, nullptr, "vm_idx");
            builder->CreateStore(ConstantInt::get(int64_type, 0), idx_ptr);
            BasicBlock* cond_bb = BasicBlock::Create(*context, "vm_cond", cur_func);
            BasicBlock* body_bb = BasicBlock::Create(*context, "vm_body", cur_func);
            BasicBlock* done_bb = BasicBlock::Create(*context, "vm_done", cur_func);
            builder->CreateBr(cond_bb);
            builder->SetInsertPoint(cond_bb);
            Value* i = builder->CreateLoad(int64_type, idx_ptr);
            builder->CreateCondBr(builder->CreateICmpUGE(i, vec_len), done_bb, body_bb);
            builder->SetInsertPoint(body_bb);
            Value* ci = builder->CreateLoad(int64_type, idx_ptr);
            std::vector<Value*> call_args;
            for (int a = 0; a < n_vecs; a++)
                call_args.push_back(loadSequenceElement(is_tensors[a], tagged_slots[a], elems_ptrs[a], base_ptrs[a], ci));
            Value* result = codegenClosureCall(func_val, call_args, "vector-map");
            Value* result_tagged = ensureTaggedValue(result);
            // Reload the counter — the element load and the closure call create blocks.
            Value* ci2 = builder->CreateLoad(int64_type, idx_ptr);
            Value* new_elem_ptr = builder->CreateGEP(tagged_value_type, new_elem_base, ci2);
            builder->CreateStore(result_tagged, new_elem_ptr);
            builder->CreateStore(builder->CreateAdd(ci2, ConstantInt::get(int64_type, 1)), idx_ptr);
            builder->CreateBr(cond_bb);
            builder->SetInsertPoint(done_bb);
            co_return packPtrToTaggedValue(new_vec, ESHKOL_VALUE_HEAP_PTR);
        }
        if (func_name == "gpu-matmul") co_return codegenMatmul(op);
        if (func_name == "gpu-softmax") co_return tensor_->tensorSoftmax(op);
        if (func_name == "gpu-transpose") co_return tensor_->transpose(op);
        if (func_name == "gpu-elementwise") {
            if (op->call_op.num_vars != 3 || op->call_op.variables[0].type != ESHKOL_VAR ||
                !op->call_op.variables[0].variable.id) {
                eshkol_error("gpu-elementwise requires (gpu-elementwise <+|-|*|/> A B)");
                co_return nullptr;
            }
            const std::string gpu_op = op->call_op.variables[0].variable.id;
            std::string tensor_op;
            if (gpu_op == "+" || gpu_op == "add" || gpu_op == "add2" || gpu_op == "tensor-add") tensor_op = "add";
            else if (gpu_op == "-" || gpu_op == "sub" || gpu_op == "sub2" || gpu_op == "tensor-sub") tensor_op = "sub";
            else if (gpu_op == "*" || gpu_op == "mul" || gpu_op == "mul2" || gpu_op == "tensor-mul") tensor_op = "mul";
            else if (gpu_op == "/" || gpu_op == "div" || gpu_op == "div2" || gpu_op == "tensor-div") tensor_op = "div";
            else {
                eshkol_error("gpu-elementwise supports +, -, *, and /");
                co_return nullptr;
            }
            Value* left = (co_await codegenASTTask(&op->call_op.variables[1]));
            Value* right = (co_await codegenASTTask(&op->call_op.variables[2]));
            if (!left || !right) co_return nullptr;
            co_return tensor_->tensorArithmeticInternal(left, right, tensor_op);
        }
        if (func_name == "gpu-reduce") {
            if (op->call_op.num_vars != 2 || op->call_op.variables[0].type != ESHKOL_VAR ||
                !op->call_op.variables[0].variable.id) {
                eshkol_error("gpu-reduce requires (gpu-reduce <+|mean|max|min> tensor)");
                co_return nullptr;
            }
            const std::string reduce_op = op->call_op.variables[0].variable.id;
            int64_t op_code = -1;
            if (reduce_op == "+" || reduce_op == "sum" || reduce_op == "tensor-sum") op_code = 0;
            else if (reduce_op == "mean" || reduce_op == "tensor-mean") op_code = 1;
            else if (reduce_op == "max" || reduce_op == "tensor-max") op_code = 2;
            else if (reduce_op == "min" || reduce_op == "tensor-min") op_code = 3;
            else {
                eshkol_error("gpu-reduce supports +, mean, max, and min");
                co_return nullptr;
            }
            // gpu-reduce is a FULL reduction to a scalar. Routing it through
            // emitAxisReduce(axis = -1) returned a reduced-RANK tensor (rank-0
            // for a 1-D input) that displays as #() rather than the scalar
            // result. Route to the whole-tensor reduction functions instead,
            // which return a proper scalar.
            eshkol_operations_t reduce_sub = *op;
            reduce_sub.call_op.num_vars = 1;
            reduce_sub.call_op.variables = &op->call_op.variables[1];
            switch (op_code) {
                case 0: co_return tensor_->tensorSum(&reduce_sub);
                case 1: co_return tensor_->tensorMean(&reduce_sub);
                case 2: co_return tensor_->tensorMax(&reduce_sub);
                case 3: co_return tensor_->tensorMin(&reduce_sub);
                default: break;
            }
            eshkol_error("gpu-reduce supports +, mean, max, and min");
            co_return nullptr;
        }

        // MIGRATED: Tensor arithmetic - now delegated to TensorCodegen
        // O(1) hash-table dispatch (27 builtins, zero precedence change)
        using DispatchFn12 = Value* (*)(EshkolLLVMCodeGen*, const eshkol_operations_t*);
        static const std::unordered_map<std::string_view, DispatchFn12> kBuiltinTable12Dispatch = {
            {"tensor-add", [](EshkolLLVMCodeGen* self, const eshkol_operations_t* op) -> Value* { return self->tensor_->tensorArithmetic(op, "add"); }},
            {"tensor-sub", [](EshkolLLVMCodeGen* self, const eshkol_operations_t* op) -> Value* { return self->tensor_->tensorArithmetic(op, "sub"); }},
            {"tensor-mul", [](EshkolLLVMCodeGen* self, const eshkol_operations_t* op) -> Value* { return self->tensor_->tensorArithmetic(op, "mul"); }},
            {"tensor-div", [](EshkolLLVMCodeGen* self, const eshkol_operations_t* op) -> Value* { return self->tensor_->tensorArithmetic(op, "div"); }},
            {"tensor-dot", [](EshkolLLVMCodeGen* self, const eshkol_operations_t* op) -> Value* { return self->tensor_->tensorDot(op); }},
            {"tensor-neg", [](EshkolLLVMCodeGen* self, const eshkol_operations_t* op) -> Value* { return self->tensor_->tensorNeg(op); }},
            {"tensor-abs", [](EshkolLLVMCodeGen* self, const eshkol_operations_t* op) -> Value* { return self->tensor_->tensorAbs(op); }},
            {"tensor-sqrt", [](EshkolLLVMCodeGen* self, const eshkol_operations_t* op) -> Value* { return self->tensor_->tensorSqrt(op); }},
            {"tensor-exp", [](EshkolLLVMCodeGen* self, const eshkol_operations_t* op) -> Value* { return self->tensor_->tensorExp(op); }},
            {"tensor-log", [](EshkolLLVMCodeGen* self, const eshkol_operations_t* op) -> Value* { return self->tensor_->tensorLog(op); }},
            {"tensor-sin", [](EshkolLLVMCodeGen* self, const eshkol_operations_t* op) -> Value* { return self->tensor_->tensorSin(op); }},
            {"tensor-cos", [](EshkolLLVMCodeGen* self, const eshkol_operations_t* op) -> Value* { return self->tensor_->tensorCos(op); }},
            {"tensor-pow", [](EshkolLLVMCodeGen* self, const eshkol_operations_t* op) -> Value* { return self->tensor_->tensorPow(op); }},
            {"tensor-maximum", [](EshkolLLVMCodeGen* self, const eshkol_operations_t* op) -> Value* { return self->tensor_->tensorMaximum(op); }},
            {"tensor-minimum", [](EshkolLLVMCodeGen* self, const eshkol_operations_t* op) -> Value* { return self->tensor_->tensorMinimum(op); }},
            {"tensor-scale", [](EshkolLLVMCodeGen* self, const eshkol_operations_t* op) -> Value* { return self->tensor_->tensorScale(op); }},
            {"batch-matmul", [](EshkolLLVMCodeGen* self, const eshkol_operations_t* op) -> Value* { return self->tensor_->batchMatmul(op); }},
            {"tensor-transpose", [](EshkolLLVMCodeGen* self, const eshkol_operations_t* op) -> Value* { return self->tensor_->transpose(op); }},
            {"tensor-shape", [](EshkolLLVMCodeGen* self, const eshkol_operations_t* op) -> Value* { return self->tensor_->tensorShape(op); }},
            {"tensor-length", [](EshkolLLVMCodeGen* self, const eshkol_operations_t* op) -> Value* { return self->tensor_->tensorLength(op); }},
            {"tensor-dtype", [](EshkolLLVMCodeGen* self, const eshkol_operations_t* op) -> Value* { return self->tensor_->tensorDtype(op); }},
            {"tensor-cast", [](EshkolLLVMCodeGen* self, const eshkol_operations_t* op) -> Value* { return self->tensor_->tensorCast(op); }},
            {"tensor-save", [](EshkolLLVMCodeGen* self, const eshkol_operations_t* op) -> Value* { return self->logic_workspace_->codegenTensorSave(op); }},
            {"tensor-load", [](EshkolLLVMCodeGen* self, const eshkol_operations_t* op) -> Value* { return self->logic_workspace_->codegenTensorLoad(op); }},
            {"model-save", [](EshkolLLVMCodeGen* self, const eshkol_operations_t* op) -> Value* { return self->logic_workspace_->codegenModelSave(op); }},
            {"model-load", [](EshkolLLVMCodeGen* self, const eshkol_operations_t* op) -> Value* { return self->logic_workspace_->codegenModelLoad(op); }},
            {"tensor-apply", [](EshkolLLVMCodeGen* self, const eshkol_operations_t* op) -> Value* { return self->tensor_->tensorApply(op); }},
        };
        if (auto it = kBuiltinTable12Dispatch.find(func_name); it != kBuiltinTable12Dispatch.end()) {
            co_return it->second(this, op);
        }
        if (func_name == "tensor-reduce") {
            // Support both 3-arg (reduce all) and 4-arg (reduce with dimension) versions
            if (op->call_op.num_vars == 3) {
                co_return tensor_->tensorReduceAll(op);
            } else {
                co_return tensor_->tensorReduceWithDim(op);
            }
        }
        // O(1) hash-table dispatch (102 builtins, zero precedence change)
        using DispatchFn13 = Value* (*)(EshkolLLVMCodeGen*, const eshkol_operations_t*);
        static const std::unordered_map<std::string_view, DispatchFn13> kBuiltinTable13Dispatch = {
            {"tensor-reduce-all", [](EshkolLLVMCodeGen* self, const eshkol_operations_t* op) -> Value* { return self->tensor_->tensorReduceAll(op); }},
            {"make-tensor", [](EshkolLLVMCodeGen* self, const eshkol_operations_t* op) -> Value* { return self->tensor_->makeTensor(op); }},
            {"zeros", [](EshkolLLVMCodeGen* self, const eshkol_operations_t* op) -> Value* { return self->tensor_->zeros(op); }},
            {"ones", [](EshkolLLVMCodeGen* self, const eshkol_operations_t* op) -> Value* { return self->tensor_->ones(op); }},
            {"eye", [](EshkolLLVMCodeGen* self, const eshkol_operations_t* op) -> Value* { return self->tensor_->eye(op); }},
            {"arange", [](EshkolLLVMCodeGen* self, const eshkol_operations_t* op) -> Value* { return self->tensor_->arange(op); }},
            {"linspace", [](EshkolLLVMCodeGen* self, const eshkol_operations_t* op) -> Value* { return self->tensor_->linspace(op); }},
            {"reshape", [](EshkolLLVMCodeGen* self, const eshkol_operations_t* op) -> Value* { return self->tensor_->reshape(op); }},
            {"tensor-reshape", [](EshkolLLVMCodeGen* self, const eshkol_operations_t* op) -> Value* { return self->tensor_->reshape(op); }},
            {"transpose", [](EshkolLLVMCodeGen* self, const eshkol_operations_t* op) -> Value* { return self->tensor_->transpose(op); }},
            {"flatten", [](EshkolLLVMCodeGen* self, const eshkol_operations_t* op) -> Value* { return self->tensor_->flatten(op); }},
            {"squeeze", [](EshkolLLVMCodeGen* self, const eshkol_operations_t* op) -> Value* { return self->tensor_->squeeze(op); }},
            {"unsqueeze", [](EshkolLLVMCodeGen* self, const eshkol_operations_t* op) -> Value* { return self->tensor_->unsqueeze(op); }},
            {"concatenate", [](EshkolLLVMCodeGen* self, const eshkol_operations_t* op) -> Value* { return self->tensor_->concatenate(op); }},
            {"stack", [](EshkolLLVMCodeGen* self, const eshkol_operations_t* op) -> Value* { return self->tensor_->stack(op); }},
            {"split", [](EshkolLLVMCodeGen* self, const eshkol_operations_t* op) -> Value* { return self->tensor_->split(op); }},
            {"slice", [](EshkolLLVMCodeGen* self, const eshkol_operations_t* op) -> Value* { return self->tensor_->slice(op); }},
            {"matmul", [](EshkolLLVMCodeGen* self, const eshkol_operations_t* op) -> Value* { return self->codegenMatmul(op); }},
            {"tensor-matmul", [](EshkolLLVMCodeGen* self, const eshkol_operations_t* op) -> Value* { return self->codegenMatmul(op); }},
            {"trace", [](EshkolLLVMCodeGen* self, const eshkol_operations_t* op) -> Value* { return self->codegenTrace(op); }},
            {"norm", [](EshkolLLVMCodeGen* self, const eshkol_operations_t* op) -> Value* { return self->codegenNorm(op); }},
            {"outer", [](EshkolLLVMCodeGen* self, const eshkol_operations_t* op) -> Value* { return self->codegenOuterProduct(op); }},
            {"tensor-sum", [](EshkolLLVMCodeGen* self, const eshkol_operations_t* op) -> Value* { return self->tensor_->tensorSum(op); }},
            {"tensor-mean", [](EshkolLLVMCodeGen* self, const eshkol_operations_t* op) -> Value* { return self->tensor_->tensorMean(op); }},
            {"vector->tensor", [](EshkolLLVMCodeGen* self, const eshkol_operations_t* op) -> Value* { return self->tensor_->vectorToTensor(op); }},
            {"tensor->vector", [](EshkolLLVMCodeGen* self, const eshkol_operations_t* op) -> Value* { return self->tensor_->tensorToVector(op); }},
            {"tensor-data", [](EshkolLLVMCodeGen* self, const eshkol_operations_t* op) -> Value* { return self->tensor_->tensorToVector(op); }},
            {"gelu", [](EshkolLLVMCodeGen* self, const eshkol_operations_t* op) -> Value* { return self->codegenActivationFamily(op, *self->findActivation("gelu")); }},
            {"leaky-relu", [](EshkolLLVMCodeGen* self, const eshkol_operations_t* op) -> Value* { return self->codegenActivationFamily(op, *self->findActivation("leaky-relu")); }},
            {"silu", [](EshkolLLVMCodeGen* self, const eshkol_operations_t* op) -> Value* { return self->codegenActivationFamily(op, *self->findActivation("silu")); }},
            {"swish", [](EshkolLLVMCodeGen* self, const eshkol_operations_t* op) -> Value* { return self->codegenActivationFamily(op, *self->findActivation("swish")); }},
            {"elu", [](EshkolLLVMCodeGen* self, const eshkol_operations_t* op) -> Value* { return self->codegenActivationFamily(op, *self->findActivation("elu")); }},
            {"selu", [](EshkolLLVMCodeGen* self, const eshkol_operations_t* op) -> Value* { return self->codegenActivationFamily(op, *self->findActivation("selu")); }},
            {"mish", [](EshkolLLVMCodeGen* self, const eshkol_operations_t* op) -> Value* { return self->codegenActivationFamily(op, *self->findActivation("mish")); }},
            {"hard-swish", [](EshkolLLVMCodeGen* self, const eshkol_operations_t* op) -> Value* { return self->codegenActivationFamily(op, *self->findActivation("hard-swish")); }},
            {"hard-sigmoid", [](EshkolLLVMCodeGen* self, const eshkol_operations_t* op) -> Value* { return self->codegenActivationFamily(op, *self->findActivation("hard-sigmoid")); }},
            {"softplus", [](EshkolLLVMCodeGen* self, const eshkol_operations_t* op) -> Value* { return self->codegenActivationFamily(op, *self->findActivation("softplus")); }},
            {"celu", [](EshkolLLVMCodeGen* self, const eshkol_operations_t* op) -> Value* { return self->codegenActivationFamily(op, *self->findActivation("celu")); }},
            {"softmax", [](EshkolLLVMCodeGen* self, const eshkol_operations_t* op) -> Value* { return self->tensor_->tensorSoftmax(op); }},
            {"dropout", [](EshkolLLVMCodeGen* self, const eshkol_operations_t* op) -> Value* { return self->tensor_->tensorDropout(op); }},
            {"tensor-var", [](EshkolLLVMCodeGen* self, const eshkol_operations_t* op) -> Value* { return self->tensor_->tensorVar(op); }},
            {"tensor-std", [](EshkolLLVMCodeGen* self, const eshkol_operations_t* op) -> Value* { return self->tensor_->tensorStd(op); }},
            {"rand", [](EshkolLLVMCodeGen* self, const eshkol_operations_t* op) -> Value* { return self->tensor_->tensorRand(op); }},
            {"randn", [](EshkolLLVMCodeGen* self, const eshkol_operations_t* op) -> Value* { return self->tensor_->tensorRandn(op); }},
            {"randint", [](EshkolLLVMCodeGen* self, const eshkol_operations_t* op) -> Value* { return self->tensor_->tensorRandint(op); }},
            {"tile", [](EshkolLLVMCodeGen* self, const eshkol_operations_t* op) -> Value* { return self->tensor_->tile(op); }},
            {"pad", [](EshkolLLVMCodeGen* self, const eshkol_operations_t* op) -> Value* { return self->tensor_->pad(op); }},
            {"tensor-min", [](EshkolLLVMCodeGen* self, const eshkol_operations_t* op) -> Value* { return self->tensor_->tensorMin(op); }},
            {"tensor-max", [](EshkolLLVMCodeGen* self, const eshkol_operations_t* op) -> Value* { return self->tensor_->tensorMax(op); }},
            {"tensor-argmin", [](EshkolLLVMCodeGen* self, const eshkol_operations_t* op) -> Value* { return self->tensor_->tensorArgmin(op); }},
            {"tensor-argmax", [](EshkolLLVMCodeGen* self, const eshkol_operations_t* op) -> Value* { return self->tensor_->tensorArgmax(op); }},
            {"tensor-cov", [](EshkolLLVMCodeGen* self, const eshkol_operations_t* op) -> Value* { return self->tensor_->tensorCov(op); }},
            {"tensor-corrcoef", [](EshkolLLVMCodeGen* self, const eshkol_operations_t* op) -> Value* { return self->tensor_->tensorCorrcoef(op); }},
            {"max-pool2d", [](EshkolLLVMCodeGen* self, const eshkol_operations_t* op) -> Value* { return self->tensor_->maxPool2d(op); }},
            {"avg-pool2d", [](EshkolLLVMCodeGen* self, const eshkol_operations_t* op) -> Value* { return self->tensor_->avgPool2d(op); }},
            {"conv1d", [](EshkolLLVMCodeGen* self, const eshkol_operations_t* op) -> Value* { return self->tensor_->conv1d(op); }},
            {"conv2d", [](EshkolLLVMCodeGen* self, const eshkol_operations_t* op) -> Value* { return self->tensor_->conv2d(op); }},
            {"conv3d", [](EshkolLLVMCodeGen* self, const eshkol_operations_t* op) -> Value* { return self->tensor_->conv3d(op); }},
            {"batch-norm", [](EshkolLLVMCodeGen* self, const eshkol_operations_t* op) -> Value* { return self->tensor_->batchNorm(op); }},
            {"layer-norm", [](EshkolLLVMCodeGen* self, const eshkol_operations_t* op) -> Value* { return self->tensor_->layerNorm(op); }},
            {"mse-loss", [](EshkolLLVMCodeGen* self, const eshkol_operations_t* op) -> Value* { return self->tensor_->mseLoss(op); }},
            {"mae-loss", [](EshkolLLVMCodeGen* self, const eshkol_operations_t* op) -> Value* { return self->tensor_->maeLoss(op); }},
            {"cross-entropy-loss", [](EshkolLLVMCodeGen* self, const eshkol_operations_t* op) -> Value* { return self->tensor_->crossEntropyLoss(op); }},
            {"bce-loss", [](EshkolLLVMCodeGen* self, const eshkol_operations_t* op) -> Value* { return self->tensor_->bceLoss(op); }},
            {"binary-cross-entropy-loss", [](EshkolLLVMCodeGen* self, const eshkol_operations_t* op) -> Value* { return self->tensor_->binaryCrossEntropyLoss(op); }},
            {"huber-loss", [](EshkolLLVMCodeGen* self, const eshkol_operations_t* op) -> Value* { return self->tensor_->huberLoss(op); }},
            {"kl-div-loss", [](EshkolLLVMCodeGen* self, const eshkol_operations_t* op) -> Value* { return self->tensor_->klDivLoss(op); }},
            {"hinge-loss", [](EshkolLLVMCodeGen* self, const eshkol_operations_t* op) -> Value* { return self->tensor_->hingeLoss(op); }},
            {"smooth-l1-loss", [](EshkolLLVMCodeGen* self, const eshkol_operations_t* op) -> Value* { return self->tensor_->smoothL1Loss(op); }},
            {"focal-loss", [](EshkolLLVMCodeGen* self, const eshkol_operations_t* op) -> Value* { return self->tensor_->focalLoss(op); }},
            {"triplet-loss", [](EshkolLLVMCodeGen* self, const eshkol_operations_t* op) -> Value* { return self->tensor_->tripletLoss(op); }},
            {"contrastive-loss", [](EshkolLLVMCodeGen* self, const eshkol_operations_t* op) -> Value* { return self->tensor_->contrastiveLoss(op); }},
            {"label-smoothing-loss", [](EshkolLLVMCodeGen* self, const eshkol_operations_t* op) -> Value* { return self->tensor_->labelSmoothingLoss(op); }},
            {"cosine-embedding-loss", [](EshkolLLVMCodeGen* self, const eshkol_operations_t* op) -> Value* { return self->tensor_->cosineEmbeddingLoss(op); }},
            {"sgd-step", [](EshkolLLVMCodeGen* self, const eshkol_operations_t* op) -> Value* { return self->tensor_->sgdStep(op); }},
            {"adam-step", [](EshkolLLVMCodeGen* self, const eshkol_operations_t* op) -> Value* { return self->tensor_->adamStep(op); }},
            {"adamw-step", [](EshkolLLVMCodeGen* self, const eshkol_operations_t* op) -> Value* { return self->tensor_->adamwStep(op); }},
            {"rmsprop-step", [](EshkolLLVMCodeGen* self, const eshkol_operations_t* op) -> Value* { return self->tensor_->rmspropStep(op); }},
            {"adagrad-step", [](EshkolLLVMCodeGen* self, const eshkol_operations_t* op) -> Value* { return self->tensor_->adagradStep(op); }},
            {"zero-grad!", [](EshkolLLVMCodeGen* self, const eshkol_operations_t* op) -> Value* { return self->tensor_->zeroGrad(op); }},
            {"clip-grad-norm!", [](EshkolLLVMCodeGen* self, const eshkol_operations_t* op) -> Value* { return self->tensor_->clipGradNorm(op); }},
            {"check-grad-health", [](EshkolLLVMCodeGen* self, const eshkol_operations_t* op) -> Value* { return self->tensor_->checkGradHealth(op); }},
            {"xavier-uniform!", [](EshkolLLVMCodeGen* self, const eshkol_operations_t* op) -> Value* { return self->tensor_->xavierUniform(op); }},
            {"xavier-normal!", [](EshkolLLVMCodeGen* self, const eshkol_operations_t* op) -> Value* { return self->tensor_->xavierNormal(op); }},
            {"kaiming-uniform!", [](EshkolLLVMCodeGen* self, const eshkol_operations_t* op) -> Value* { return self->tensor_->kaimingUniform(op); }},
            {"kaiming-normal!", [](EshkolLLVMCodeGen* self, const eshkol_operations_t* op) -> Value* { return self->tensor_->kaimingNormal(op); }},
            {"lecun-normal!", [](EshkolLLVMCodeGen* self, const eshkol_operations_t* op) -> Value* { return self->tensor_->lecunNormal(op); }},
            {"cosine-annealing-lr", [](EshkolLLVMCodeGen* self, const eshkol_operations_t* op) -> Value* { return self->tensor_->cosineAnnealingLR(op); }},
            {"step-decay-lr", [](EshkolLLVMCodeGen* self, const eshkol_operations_t* op) -> Value* { return self->tensor_->stepDecayLR(op); }},
            {"linear-warmup-lr", [](EshkolLLVMCodeGen* self, const eshkol_operations_t* op) -> Value* { return self->tensor_->linearWarmupLR(op); }},
            {"exponential-decay-lr", [](EshkolLLVMCodeGen* self, const eshkol_operations_t* op) -> Value* { return self->tensor_->exponentialDecayLR(op); }},
            {"tensor-lu", [](EshkolLLVMCodeGen* self, const eshkol_operations_t* op) -> Value* { return self->tensor_->tensorLU(op); }},
            {"tensor-det", [](EshkolLLVMCodeGen* self, const eshkol_operations_t* op) -> Value* { return self->tensor_->tensorDet(op); }},
            {"tensor-inverse", [](EshkolLLVMCodeGen* self, const eshkol_operations_t* op) -> Value* { return self->tensor_->tensorInverse(op); }},
            {"tensor-solve", [](EshkolLLVMCodeGen* self, const eshkol_operations_t* op) -> Value* { return self->tensor_->tensorSolve(op); }},
            {"linear-solve", [](EshkolLLVMCodeGen* self, const eshkol_operations_t* op) -> Value* { return self->tensor_->tensorLinearSolve(op); }},
            {"tensor-cholesky", [](EshkolLLVMCodeGen* self, const eshkol_operations_t* op) -> Value* { return self->tensor_->tensorCholesky(op); }},
            {"tensor-qr", [](EshkolLLVMCodeGen* self, const eshkol_operations_t* op) -> Value* { return self->tensor_->tensorQR(op); }},
            {"tensor-svd", [](EshkolLLVMCodeGen* self, const eshkol_operations_t* op) -> Value* { return self->tensor_->tensorSVD(op); }},
            {"einsum", [](EshkolLLVMCodeGen* self, const eshkol_operations_t* op) -> Value* { return self->tensor_->tensorEinsum(op); }},
            {"make-dataloader", [](EshkolLLVMCodeGen* self, const eshkol_operations_t* op) -> Value* { return self->tensor_->makeDataloader(op); }},
            {"dataloader-next", [](EshkolLLVMCodeGen* self, const eshkol_operations_t* op) -> Value* { return self->tensor_->dataloaderNext(op); }},
        };
        if (auto it = kBuiltinTable13Dispatch.find(func_name); it != kBuiltinTable13Dispatch.end()) {
            co_return it->second(this, op);
        }
        if (func_name == "dataloader-reset" || func_name == "dataloader-reset!") co_return tensor_->dataloaderReset(op);
        if (func_name == "dataloader-length") co_return tensor_->dataloaderLength(op);
        // "dataloader-has-next?" is canonical (Scheme predicate convention;
        // it is what the docs, PARITY.tsv's justification and the
        // implementation's own error messages in tensor_dataloader_codegen.cpp
        // all use). The bare "dataloader-has-next" spelling is kept as an
        // alias so programs written against the pre-BI-7 dispatch keep working.
        if (func_name == "dataloader-has-next?" || func_name == "dataloader-has-next") co_return tensor_->dataloaderHasNext(op);
        // O(1) hash-table dispatch (17 builtins, zero precedence change)
        using DispatchFn14 = Value* (*)(EshkolLLVMCodeGen*, const eshkol_operations_t*);
        static const std::unordered_map<std::string_view, DispatchFn14> kBuiltinTable14Dispatch = {
            {"train-test-split", [](EshkolLLVMCodeGen* self, const eshkol_operations_t* op) -> Value* { return self->tensor_->trainTestSplit(op); }},
            {"scaled-dot-attention", [](EshkolLLVMCodeGen* self, const eshkol_operations_t* op) -> Value* { return self->tensor_->scaledDotProductAttention(op); }},
            {"multi-head-attention", [](EshkolLLVMCodeGen* self, const eshkol_operations_t* op) -> Value* { return self->tensor_->multiHeadAttention(op); }},
            {"positional-encoding", [](EshkolLLVMCodeGen* self, const eshkol_operations_t* op) -> Value* { return self->tensor_->positionalEncoding(op); }},
            {"rotary-embedding", [](EshkolLLVMCodeGen* self, const eshkol_operations_t* op) -> Value* { return self->tensor_->rotaryEmbedding(op); }},
            {"causal-mask", [](EshkolLLVMCodeGen* self, const eshkol_operations_t* op) -> Value* { return self->tensor_->causalMask(op); }},
            {"padding-mask", [](EshkolLLVMCodeGen* self, const eshkol_operations_t* op) -> Value* { return self->tensor_->paddingMask(op); }},
            {"feed-forward", [](EshkolLLVMCodeGen* self, const eshkol_operations_t* op) -> Value* { return self->tensor_->feedForward(op); }},
            {"dropout", [](EshkolLLVMCodeGen* self, const eshkol_operations_t* op) -> Value* { return self->tensor_->dropout(op); }},
            {"embedding", [](EshkolLLVMCodeGen* self, const eshkol_operations_t* op) -> Value* { return self->tensor_->embedding(op); }},
            {"bitwise-and", [](EshkolLLVMCodeGen* self, const eshkol_operations_t* op) -> Value* { return self->codegenBitwiseAnd(op); }},
            {"bitwise-or", [](EshkolLLVMCodeGen* self, const eshkol_operations_t* op) -> Value* { return self->codegenBitwiseOr(op); }},
            {"bitwise-xor", [](EshkolLLVMCodeGen* self, const eshkol_operations_t* op) -> Value* { return self->codegenBitwiseXor(op); }},
            {"bitwise-not", [](EshkolLLVMCodeGen* self, const eshkol_operations_t* op) -> Value* { return self->codegenBitwiseNot(op); }},
            {"arithmetic-shift", [](EshkolLLVMCodeGen* self, const eshkol_operations_t* op) -> Value* { return self->codegenArithmeticShift(op); }},
            {"bit-shift-left", [](EshkolLLVMCodeGen* self, const eshkol_operations_t* op) -> Value* { return self->codegenBitShift(op, false); }},
            {"bit-shift-right", [](EshkolLLVMCodeGen* self, const eshkol_operations_t* op) -> Value* { return self->codegenBitShift(op, true); }},
        };
        if (auto it = kBuiltinTable14Dispatch.find(func_name); it != kBuiltinTable14Dispatch.end()) {
            co_return it->second(this, op);
        }
        if (func_name == "popcount" || func_name == "bit-count")
            co_return codegenPopcount(op);

        // Handle tensor-to-string conversions
        if (func_name == "vector-to-string") co_return codegenVectorToString(op);
        if (func_name == "matrix-to-string") co_return codegenMatrixToString(op);

    user_defined_function_call:
        // AOT SCOPING BUG FIX: Check if the shadowed variable is actually callable
        // This prevents segfaults when non-callable values (integers, strings, etc.)
        // are used in function call position
        {
            Value* var_check = nullptr;
            auto local_check = symbol_table.find(func_name);
            if (local_check != symbol_table.end()) {
                var_check = local_check->second;
            } else {
                auto global_check = global_symbol_table.find(func_name);
                if (global_check != global_symbol_table.end()) {
                    var_check = global_check->second;
                }
            }

            if (var_check) {
                auto loadCallableForPrecheckFromCurrentCapture = [&]() -> Value* {
                    Function* active_function = builder->GetInsertBlock()
                        ? builder->GetInsertBlock()->getParent()
                        : current_function;
                    if (!active_function) {
                        return nullptr;
                    }

                    const std::string closure_capture_name = "captured_" + func_name;
                    for (auto& arg : active_function->args()) {
                        if (arg.getName() != closure_capture_name || !arg.getType()->isPointerTy()) {
                            continue;
                        }

                        Value* slot_value = builder->CreateLoad(
                            tagged_value_type, &arg, func_name + ".precheck_capture_slot");
                        Value* storage_int = unpackInt64FromTaggedValue(slot_value);
                        Value* storage = builder->CreateIntToPtr(
                            storage_int, PointerType::getUnqual(*context),
                            func_name + ".precheck_capture_storage");
                        return builder->CreateLoad(
                            tagged_value_type, storage, func_name + ".precheck_capture");
                    }

                    return nullptr;
                };

                // Load the actual value to check its type
                Value* actual_value = nullptr;
                bool var_check_is_stale_instruction = false;
                if (Instruction* inst = dyn_cast<Instruction>(var_check)) {
                    Function* owner = inst->getFunction();
                    Function* active_function = builder->GetInsertBlock()
                        ? builder->GetInsertBlock()->getParent()
                        : current_function;
                    var_check_is_stale_instruction = active_function && owner && owner != active_function;
                    if (var_check_is_stale_instruction) {
                        actual_value = loadCallableForPrecheckFromCurrentCapture();
                    }
                }

                if (!actual_value && var_check_is_stale_instruction) {
                    eshkol_debug("Skipping callable precheck for stale storage %s from an outer function",
                                 func_name.c_str());
                } else if (isa<GlobalVariable>(var_check)) {
                    GlobalVariable* gv = cast<GlobalVariable>(var_check);
                    actual_value = builder->CreateLoad(gv->getValueType(), var_check);
                } else if (isa<AllocaInst>(var_check)) {
                    AllocaInst* ai = cast<AllocaInst>(var_check);
                    actual_value = builder->CreateLoad(ai->getAllocatedType(), var_check);
                } else if (isa<LoadInst>(var_check) && var_check->getType() == tagged_value_type) {
                    actual_value = var_check;
                } else if (isa<Argument>(var_check) && var_check->getType() == tagged_value_type) {
                    actual_value = var_check;
                }

                // Check if it's a tagged_value with a non-callable type
                if (actual_value && actual_value->getType() == tagged_value_type) {
                    Value* type_tag = getTaggedValueType(actual_value);
                    Value* base_type = getBaseType(type_tag);

                    // Check for non-callable primitive types
                    Value* is_int64 = builder->CreateICmpEQ(base_type,
                        ConstantInt::get(int8_type, ESHKOL_VALUE_INT64));
                    Value* is_double = builder->CreateICmpEQ(base_type,
                        ConstantInt::get(int8_type, ESHKOL_VALUE_DOUBLE));
                    Value* is_bool = builder->CreateICmpEQ(base_type,
                        ConstantInt::get(int8_type, ESHKOL_VALUE_BOOL));
                    Value* is_char = builder->CreateICmpEQ(base_type,
                        ConstantInt::get(int8_type, ESHKOL_VALUE_CHAR));
                    Value* is_null = builder->CreateICmpEQ(base_type,
                        ConstantInt::get(int8_type, ESHKOL_VALUE_NULL));

                    Value* is_non_callable = builder->CreateOr(is_int64,
                        builder->CreateOr(is_double,
                        builder->CreateOr(is_bool,
                        builder->CreateOr(is_char, is_null))));

                    Function* current_func = builder->GetInsertBlock()->getParent();
                    BasicBlock* error_block = BasicBlock::Create(*context, "non_callable_error", current_func);
                    BasicBlock* callable_block = BasicBlock::Create(*context, "is_callable", current_func);

                    builder->CreateCondBr(is_non_callable, error_block, callable_block);

                    // Error block: print error and exit
                    builder->SetInsertPoint(error_block);
                    Function* printf_func = function_table["printf"];
                    Function* exit_func = function_table["exit"];
                    if (printf_func && exit_func) {
                        std::string error_msg = "Error: variable '" + func_name +
                            "' is not a procedure; cannot be used in function call position\n";
                        Value* error_str = builder->CreateGlobalString(error_msg);
                        builder->CreateCall(printf_func, {error_str});
                        builder->CreateCall(exit_func, {ConstantInt::get(Type::getInt32Ty(*context), 1)});
                    }
                    builder->CreateUnreachable();

                    // Continue with callable path
                    builder->SetInsertPoint(callable_block);
                }
            }
        }

        // Handle function calls - check local bindings FIRST for proper shadowing
        // LOCAL SHADOWING FIX: Check local symbol_table before function_table
        // This ensures letrec/let bindings shadow global functions (e.g., local 'partition'
        // shadows global 'partition' from stdlib)
        Function* callee = nullptr;
        bool local_callable_storage_shadows_global = false;
        auto local_callable_it = symbol_table.find(func_name);
        if (local_callable_it != symbol_table.end() && local_callable_it->second &&
            !isa<Function>(local_callable_it->second)) {
            local_callable_storage_shadows_global = true;
        }
        const bool top_level_binding_is_dynamic =
            eshkol::staticCalleeTopLevelBindingIsDynamic(
                &symbol_table, &global_symbol_table, current_function, func_name,
                isReassignedTopLevelName(func_name.c_str()));
        if (top_level_binding_is_dynamic) {
            eshkol_debug("Static callee resolution deferred for top-level mutable binding %s",
                         func_name.c_str());
        }

        // Step 1: Check LOCAL symbol table first (for letrec/let bindings with _func)
        // SCOPED LOOKUP FIX: First try scoped version (current_func.name_func) to handle
        // nested functions with the same name in different outer functions.
        std::string func_key = func_name + "_func";
        if (!top_level_binding_is_dynamic && !local_callable_storage_shadows_global && current_function) {
            std::string scoped_key = current_function->getName().str() + "." + func_key;
            auto scoped_it = symbol_table.find(scoped_key);
            if (scoped_it != symbol_table.end() && scoped_it->second && isa<Function>(scoped_it->second)) {
                callee = cast<Function>(scoped_it->second);
                eshkol_debug("Resolved %s using scoped key %s from symbol_table", func_name.c_str(), scoped_key.c_str());
            }
        }

        // If not found with scoped key, try unscoped
        if (!top_level_binding_is_dynamic && !local_callable_storage_shadows_global && !callee) {
            auto func_it = symbol_table.find(func_key);
            eshkol_debug("Looking for %s in symbol_table: %s",
                        func_key.c_str(),
                        func_it != symbol_table.end() ? "found" : "not found");
            if (func_it != symbol_table.end() && func_it->second && isa<Function>(func_it->second)) {
                callee = cast<Function>(func_it->second);
                eshkol_debug("Resolved %s to Function* from local symbol_table (shadows globals)", func_name.c_str());
            }
        }

        // Step 1b: LETREC SHADOWING FIX: If no _func entry but there IS a letrec
        // GlobalVariable binding, we need to use closure call to shadow any global
        // function with the same name. This handles the case where letrec creates
        // the GlobalVariable in Phase 1, but _func isn't registered until Phase 3.
        // IMPORTANT: Only apply to letrec GlobalVariables (with InternalLinkage).
        // Don't apply to AllocaInst (let bindings) or regular GlobalVariables - those
        // should have _func entries already registered.
        if (!callee) {
            auto var_it = symbol_table.find(func_name);
            if (var_it != symbol_table.end() && var_it->second) {
                Value* var_value = var_it->second;

                // Check for letrec GlobalVariable (identified by InternalLinkage and
                // name starting with "letrec_")
                if (GlobalVariable* gv = dyn_cast<GlobalVariable>(var_value)) {
                    if (gv->hasInternalLinkage() &&
                        gv->getName().str().find("letrec_") == 0) {
                        eshkol_debug("Found letrec GlobalVariable binding for %s - using closure call to shadow globals", func_name.c_str());

                        // Load the closure value
                        Value* closure_val = builder->CreateLoad(tagged_value_type, var_value, func_name + ".closure");

                        // Generate all arguments
                        std::vector<Value*> call_args;
                        for (uint64_t i = 0; i < op->call_op.num_vars; i++) {
                            Value* arg = (co_await codegenASTTask(&op->call_op.variables[i]));
                            if (!arg) {
                    if (eshkol::llvm_compat::terminatorOrNull(builder->GetInsertBlock())) co_return nullptr;
                    arg = packNullToTaggedValue();
                }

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

                        // Use closure call which properly handles the function pointer extraction
                        co_return codegenClosureCall(closure_val, call_args, "alloca-lookup");
                    }
                }
            }
        }

        // A module-private function may also be present in function_table
        // after its defining module was loaded. Refuse it before any global
        // or function-table lookup can turn that implementation detail into
        // an importer-visible binding. The defining module is compiled before
        // it registers its private names, so its own references remain valid.
        if (eshkol::llvm_codegen_detail::replModeEnabled()) {
            std::lock_guard<std::mutex> lock(eshkol::llvm_codegen_detail::replMutex());
            if (eshkol::llvm_codegen_detail::replPrivateSymbols().count(func_name) > 0 ||
                eshkol::llvm_codegen_detail::replPrivateSymbols().count(func_key) > 0) {
                eshkol_error("Function '%s' is private (not exported from its module)",
                             func_name.c_str());
                markFatalCodegenError();
                co_return nullptr;
            }
        }

        // Step 2: Check global function_table if not found locally. A local
        // variable binding in call position must shadow any same-named global
        // helper; otherwise local letrec closures such as `mul` can briefly
        // resolve to the global arithmetic helper before the closure-call
        // fallback gets a chance to load the activation-local cell.
        if (!callee && !top_level_binding_is_dynamic && !local_callable_storage_shadows_global) {
            auto ft_it = function_table.find(func_name);
            if (ft_it != function_table.end()) {
                callee = ft_it->second;
            }
        }

        // REPL HOT RELOAD: For cross-module calls to a previously-defined REPL
        // user function, ALWAYS go through the __repl_fwd_<name> slot. The slot
        // is updated each time the function is redefined, so the call picks up
        // the latest version. Same-module calls use direct call via function_table
        // above (function pointers within one module are stable for that module).
        //
        // If `func_name` was redefined as a *variable* (e.g. (define f 42) after
        // (define (f x) ...)), the function namespace no longer owns the name —
        // fall through and let the closure-call path on the variable's storage
        // produce a runtime error if the user actually tries to invoke a non-
        // procedure value.
        if (!callee && !local_callable_storage_shadows_global && eshkol::llvm_codegen_detail::replModeEnabled()) {
            bool is_repl_user_func;
            bool is_repl_user_var;
            bool repl_is_variadic = false;
            uint64_t repl_fixed_params = 0;
            {
                std::lock_guard<std::mutex> lock(eshkol::llvm_codegen_detail::replMutex());
                is_repl_user_func = eshkol::llvm_codegen_detail::replUserFunctionNames().count(func_name) > 0;
                is_repl_user_var  = eshkol::llvm_codegen_detail::replUserVariableNames().count(func_name) > 0;
                // Cross-batch variadic: `(define (f . a) a)` in one -e expression
                // and `(f 1 2 3)` in the next lands here because the callee is
                // not in this module's local tables. The unmodified path below
                // builds a slot type with N positional tagged_value params, so
                // the first caller-arg lands in `rest_param` and the rest
                // silently vanish (R7RS §4.1.4: the rest list degrades to its
                // first element). Pre-check the REPL variadic registry —
                // populated when the define's createFunctionDeclaration ran in
                // the previous batch — so we can emit the correct ABI shape
                // (fixed_params + 1) and cons up a Scheme list for the tail.
                auto vit = eshkol::llvm_codegen_detail::replVariadicFunctions().find(func_name);
                if (vit != eshkol::llvm_codegen_detail::replVariadicFunctions().end() && vit->second.second) {
                    repl_is_variadic = true;
                    repl_fixed_params = vit->second.first;
                }
            }
            if (is_repl_user_func && !is_repl_user_var) {
                size_t num_call_args = op->call_op.num_vars;
                // ESH-0362: the slot type below is built from num_call_args, so a
                // wrong count silently becomes an ABI mismatch instead of an
                // error. Check the registered arity first.
                if (replSlotArityMismatch(func_name, num_call_args)) {
                    co_return nullptr;
                }
                size_t slot_arity = repl_is_variadic ? (repl_fixed_params + 1) : num_call_args;

                // Get-or-create the external __repl_fwd_<func_name> slot in this module.
                std::string global_ptr_name = "__repl_fwd_" + func_name;
                GlobalVariable* func_ptr_global = module->getGlobalVariable(global_ptr_name);
                if (!func_ptr_global) {
                    func_ptr_global = new GlobalVariable(
                        *module,
                        ptr_type,
                        false,                            // not constant — slot value can change
                        GlobalValue::ExternalLinkage,
                        nullptr,                          // external — resolved by JIT host
                        global_ptr_name
                    );
                }

                // Track arity in the REPL registry so subsequent compilations
                // know the declared ABI shape (for variadic: fixed + 1 rest).
                {
                    std::lock_guard<std::mutex> lock(eshkol::llvm_codegen_detail::replMutex());
                    eshkol::llvm_codegen_detail::replFunctionArities()[func_name] = slot_arity;
                }

                // Generate arguments.
                std::vector<Type*> param_types(slot_arity, tagged_value_type);
                FunctionType* func_type = FunctionType::get(tagged_value_type, param_types, false);

                std::vector<Value*> call_args;
                size_t fixed_end = repl_is_variadic
                    ? std::min<size_t>(repl_fixed_params, num_call_args)
                    : num_call_args;

                for (size_t i = 0; i < fixed_end; i++) {
                    Value* arg = (co_await codegenASTTask(&op->call_op.variables[i]));
                    if (eshkol::llvm_compat::terminatorOrNull(builder->GetInsertBlock())) {
                        co_return UndefValue::get(tagged_value_type);
                    }
                    if (!arg) {
                        if (eshkol::llvm_compat::terminatorOrNull(builder->GetInsertBlock())) co_return nullptr;
                        arg = packNullToTaggedValue();
                    }
                    if (arg->getType() != tagged_value_type) {
                        if (arg->getType()->isIntegerTy(64)) {
                            arg = packInt64ToTaggedValue(arg, true);
                        } else if (arg->getType()->isDoubleTy()) {
                            arg = packDoubleToTaggedValue(arg);
                        } else {
                            TypedValue tv = detectValueType(arg);
                            arg = typedValueToTaggedValue(tv);
                        }
                        if (eshkol::llvm_compat::terminatorOrNull(builder->GetInsertBlock())) {
                            co_return UndefValue::get(tagged_value_type);
                        }
                    }
                    call_args.push_back(arg);
                }

                if (repl_is_variadic) {
                    // Cons the tail into a Scheme list (right-to-left, null
                    // terminator) — same shape as the in-module variadic path.
                    Value* rest_list = packPtrToTaggedValue(
                        ConstantInt::get(int64_type, 0), ESHKOL_VALUE_NULL);
                    for (int64_t i = (int64_t)num_call_args - 1;
                         i >= (int64_t)repl_fixed_params; i--) {
                        Value* arg = (co_await codegenASTTask(&op->call_op.variables[i]));
                        if (eshkol::llvm_compat::terminatorOrNull(builder->GetInsertBlock())) {
                            co_return UndefValue::get(tagged_value_type);
                        }
                        if (!arg) {
                            if (eshkol::llvm_compat::terminatorOrNull(builder->GetInsertBlock())) co_return nullptr;
                            arg = packNullToTaggedValue();
                        }
                        Value* arg_tagged;
                        if (arg->getType() == tagged_value_type) {
                            arg_tagged = arg;
                        } else if (arg->getType()->isIntegerTy(64)) {
                            TypedValue tv = detectValueType(arg);
                            arg_tagged = typedValueToTaggedValue(tv);
                        } else if (arg->getType()->isDoubleTy()) {
                            arg_tagged = packDoubleToTaggedValue(arg);
                        } else if (arg->getType()->isPointerTy()) {
                            if (isa<Function>(arg)) {
                                arg_tagged = packPtrToTaggedValue(arg, ESHKOL_VALUE_CALLABLE);
                            } else {
                                arg_tagged = packPtrToTaggedValue(arg, ESHKOL_VALUE_HEAP_PTR);
                            }
                        } else {
                            TypedValue tv = detectValueType(arg);
                            arg_tagged = typedValueToTaggedValue(tv);
                        }
                        if (eshkol::llvm_compat::terminatorOrNull(builder->GetInsertBlock())) {
                            co_return UndefValue::get(tagged_value_type);
                        }
                        Value* cons_ptr_i64 = codegenTaggedArenaConsCellFromTaggedValue(arg_tagged, rest_list);
                        rest_list = packPtrToTaggedValue(cons_ptr_i64, ESHKOL_VALUE_HEAP_PTR);
                    }
                    call_args.push_back(rest_list);
                }

                // Load the latest function pointer from the slot and indirect-call.
                Value* func_ptr_raw = builder->CreateLoad(ptr_type, func_ptr_global, func_name + "_ptr");

                // Bug W: guard the indirect call with a named-error check.
                // If the slot still holds the unresolved-forward-ref stub,
                // raise a clear "called undefined function 'X'" error instead
                // of the anonymous "called a forward-referenced function".
                // Two i8* arg + name string + i8* return.
                FunctionType* check_ft = FunctionType::get(
                    ptr_type, {ptr_type, ptr_type, ptr_type}, false);
                FunctionCallee check_fn = module->getOrInsertFunction(
                    "eshkol_check_forward_ref", check_ft);

                FunctionType* stub_addr_ft = FunctionType::get(ptr_type, {}, false);
                FunctionCallee stub_addr_fn = module->getOrInsertFunction(
                    "eshkol_repl_forward_ref_stub_addr", stub_addr_ft);
                Value* stub_addr = builder->CreateCall(stub_addr_fn, {});

                Value* name_str = eshkol::llvm_compat::createGlobalString(*builder,
                    func_name, "fwd_ref_name_" + func_name);

                Value* func_ptr = builder->CreateCall(
                    check_fn, {func_ptr_raw, stub_addr, name_str},
                    func_name + "_checked");

                if (eshkol::llvm_compat::terminatorOrNull(builder->GetInsertBlock())) {
                    co_return UndefValue::get(tagged_value_type);
                }
                KnownCallableTarget target{func_type, func_ptr};
                Value* result = codegenClosureCall(nullptr, call_args, func_name.c_str(),
                                                   true, nullptr, &target);

                eshkol_debug("REPL hot-reload: %s indirect call to user function %s via %s (fixed=%zu, args=%zu)",
                             repl_is_variadic ? "variadic" : "fixed",
                             func_name.c_str(), global_ptr_name.c_str(),
                             repl_is_variadic ? repl_fixed_params : num_call_args,
                             num_call_args);
                co_return result;
            }
        }

        // A module-private function is still present in global_symbol_table so
        // its defining module can call it. Check the REPL visibility registry
        // before consulting that table, otherwise an importer can bypass the
        // private-symbol guard simply because the function was already JITed.
        if (!callee && eshkol::llvm_codegen_detail::replModeEnabled()) {
            std::lock_guard<std::mutex> lock(eshkol::llvm_codegen_detail::replMutex());
            if (eshkol::llvm_codegen_detail::replPrivateSymbols().count(func_name) > 0 ||
                eshkol::llvm_codegen_detail::replPrivateSymbols().count(func_key) > 0) {
                eshkol_error("Function '%s' is private (not exported from its module)",
                             func_name.c_str());
                markFatalCodegenError();
                co_return nullptr;
            }
        }

        // Step 3: Check global symbol table and REPL context if still not found
        if (!callee) {
            if (!local_callable_storage_shadows_global) {
                auto global_func_it = global_symbol_table.find(func_key);
                if (global_func_it != global_symbol_table.end() && global_func_it->second && isa<Function>(global_func_it->second)) {
                    callee = cast<Function>(global_func_it->second);
                }
            }

            // REPL MODE: Try resolving from global REPL context
            if (!callee && !local_callable_storage_shadows_global) {
                callee = tryResolveReplFunction(func_name);
            }
            if (!callee && !local_callable_storage_shadows_global) {
                callee = tryResolveReplFunction(func_key);

                // CRITICAL FIX: Only do variable fallback if we STILL haven't found the function
                if (!callee) {
                    // Fall back to the variable lookup
                    auto var_it = symbol_table.find(func_name);
                    if (var_it != symbol_table.end()) {
                        Value* lambda_ptr = var_it->second;
                        
                        // Check if it's a local variable containing function pointer
                        if (isa<AllocaInst>(lambda_ptr)) {
                            Type* stored_type = dyn_cast<AllocaInst>(lambda_ptr)->getAllocatedType();
                            if (stored_type && stored_type->isIntegerTy(64)) {
                                // Find the corresponding lambda function by searching function table
                                for (auto& func_pair : function_table) {
                                    if (isLambdaName(func_pair.first)) {
                                        Function* lambda_func = func_pair.second;
                                        
                                        // Check if this lambda matches the expected signature
                                        if (lambda_func->arg_size() == op->call_op.num_vars) {
                                            callee = lambda_func;
                                            eshkol_debug("Resolved lambda function %s for variable %s",
                                                       func_pair.first.c_str(), func_name.c_str());
                                            break;
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
        
        if (!callee) {
            // If we can't find the function directly, check if it's a variable containing a function pointer
            // Check local symbols first, then global symbols
            Value* var_value = nullptr;
            auto local_it = symbol_table.find(func_name);
            if (local_it != symbol_table.end()) {
                var_value = local_it->second;
            } else {
                auto global_it = global_symbol_table.find(func_name);
                if (global_it != global_symbol_table.end()) {
                    var_value = global_it->second;
                }
            }

            // FIRST-CLASS FUNCTION FIX: Check if this is a captured function parameter FIRST
            // Before trying to match lambdas by arity, check if we need an indirect call
            if (var_value) {
                Value* func_val = var_value;

                auto loadCallableFromCurrentCapture = [&]() -> Value* {
                    Function* active_function = builder->GetInsertBlock()
                        ? builder->GetInsertBlock()->getParent()
                        : current_function;
                    if (!active_function) {
                        return nullptr;
                    }

                    const std::string named_let_capture_name = func_name + "_cap";
                    for (auto& arg : active_function->args()) {
                        if (arg.getName() == named_let_capture_name && arg.getType()->isPointerTy()) {
                            return builder->CreateLoad(tagged_value_type, &arg, func_name + ".named_let_callable");
                        }
                    }

                    const std::string closure_capture_name = "captured_" + func_name;
                    for (auto& arg : active_function->args()) {
                        if (arg.getName() != closure_capture_name || !arg.getType()->isPointerTy()) {
                            continue;
                        }

                        Value* slot_value = builder->CreateLoad(
                            tagged_value_type, &arg, func_name + ".captured_callable_slot");
                        Value* storage_int = unpackInt64FromTaggedValue(slot_value);
                        Value* storage = builder->CreateIntToPtr(
                            storage_int, PointerType::getUnqual(*context),
                            func_name + ".captured_callable_storage");
                        return builder->CreateLoad(
                            tagged_value_type, storage, func_name + ".captured_callable");
                    }

                    return nullptr;
                };

                if (Instruction* inst = dyn_cast<Instruction>(func_val)) {
                    Function* owner = inst->getFunction();
                    Function* active_function = builder->GetInsertBlock()
                        ? builder->GetInsertBlock()->getParent()
                        : current_function;
                    if (active_function && owner && owner != active_function) {
                        if (Value* captured_callable = loadCallableFromCurrentCapture()) {
                            func_val = captured_callable;
                            eshkol_debug("codegenCall: resolved stale callable storage for %s through current captures",
                                         func_name.c_str());
                        } else {
                            eshkol_debug("codegenCall: stale callable storage for %s from function %s has no current capture",
                                         func_name.c_str(), owner->getName().str().c_str());
                        }
                    }
                }

                // CLOSURE FIX: Handle LoadInst - this is a loaded captured value from closure environment
                // The captured value is a CLOSURE_PTR tagged_value, so use codegenClosureCall to handle it properly
                if (isa<LoadInst>(func_val) && func_val->getType() == tagged_value_type) {

                    // Generate all arguments first
                    std::vector<Value*> call_args;
                    for (uint64_t i = 0; i < op->call_op.num_vars; i++) {
                        Value* arg = (co_await codegenASTTask(&op->call_op.variables[i]));
                        if (!arg) {
                    if (eshkol::llvm_compat::terminatorOrNull(builder->GetInsertBlock())) co_return nullptr;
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

                    // CAPTURED FUNCTION FIX: Use codegenClosureCall which properly handles
                    // loading and passing captured values from the closure's environment
                    co_return codegenClosureCall(func_val, call_args, "LoadInst-captured");
                }
                // For closures, the captured variable might be stored in an alloca, not passed as argument
                // In this case, we need to load the function pointer from the alloca
                if (isa<AllocaInst>(func_val) && func_val->getType() == PointerType::getUnqual(*context)) {
                    AllocaInst* alloca = cast<AllocaInst>(func_val);
                    if (alloca->getAllocatedType() == tagged_value_type) {
                        // Load the closure from the alloca
                        Value* loaded_val = builder->CreateLoad(tagged_value_type, func_val);

                        // Generate all arguments first
                        std::vector<Value*> call_args;
                        for (uint64_t i = 0; i < op->call_op.num_vars; i++) {
                            Value* arg = (co_await codegenASTTask(&op->call_op.variables[i]));
                            if (eshkol::llvm_compat::terminatorOrNull(builder->GetInsertBlock())) {
                                co_return UndefValue::get(tagged_value_type);
                            }
                            if (!arg) {
                                if (eshkol::llvm_compat::terminatorOrNull(builder->GetInsertBlock())) co_return nullptr;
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
                                if (eshkol::llvm_compat::terminatorOrNull(builder->GetInsertBlock())) {
                                    co_return UndefValue::get(tagged_value_type);
                                }
                            }
                            call_args.push_back(arg);
                        }

                        // CAPTURED FUNCTION FIX: Use codegenClosureCall which properly handles
                        // loading and passing captured values from the closure's environment
                        co_return codegenClosureCall(loaded_val, call_args, "AllocaInst-load");
                    }
                }
                // CAPTURED FUNCTION FIX: Handle function parameter (Argument) which is a closure
                if (isa<Argument>(func_val) && func_val->getType() == tagged_value_type) {
                    // Generate all arguments first
                    std::vector<Value*> call_args;
                    for (uint64_t i = 0; i < op->call_op.num_vars; i++) {
                        Value* arg = (co_await codegenASTTask(&op->call_op.variables[i]));
                        if (!arg) {
                    if (eshkol::llvm_compat::terminatorOrNull(builder->GetInsertBlock())) co_return nullptr;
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

                    // Use codegenClosureCall which properly handles captured values
                    co_return codegenClosureCall(func_val, call_args, "Argument-tagged");
                }
                // MUTABLE CAPTURE FIX: Handle function parameter (Argument) which is a pointer to closure
                // This happens when a function is captured in a closure using the pointer-passing scheme
                if (isa<Argument>(func_val) && func_val->getType()->isPointerTy()) {
                    // Load the closure value from the pointer
                    Value* loaded_val = builder->CreateLoad(tagged_value_type, func_val);

                    // Generate all arguments first
                    std::vector<Value*> call_args;
                    for (uint64_t i = 0; i < op->call_op.num_vars; i++) {
                        Value* arg = (co_await codegenASTTask(&op->call_op.variables[i]));
                        if (!arg) {
                    if (eshkol::llvm_compat::terminatorOrNull(builder->GetInsertBlock())) co_return nullptr;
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

                    // Use codegenClosureCall which properly handles captured values
                    co_return codegenClosureCall(loaded_val, call_args, "Argument-ptr");
                }
                // LETREC CAPTURE FIX: Handle GlobalVariable containing a captured function
                // This is used when a letrec lambda captures a function from outer scope
                // (e.g., merge capturing less? in sort's internal define)
                if (isa<GlobalVariable>(func_val)) {
                    GlobalVariable* global = dyn_cast<GlobalVariable>(func_val);
                    // Load the closure from the GlobalVariable
                    Value* loaded_val = builder->CreateLoad(global->getValueType(), func_val);

                    // Generate all arguments first
                    std::vector<Value*> call_args;
                    for (uint64_t i = 0; i < op->call_op.num_vars; i++) {
                        Value* arg = (co_await codegenASTTask(&op->call_op.variables[i]));
                        if (!arg) {
                    if (eshkol::llvm_compat::terminatorOrNull(builder->GetInsertBlock())) co_return nullptr;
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

                    // Use codegenClosureCall which properly handles captured values
                    co_return codegenClosureCall(loaded_val, call_args, "GlobalVariable");
                }
                // MUTABLE CAPTURE FIX: Handle IntToPtrInst - this is a pointer to the outer scope's alloca
                // Created by the pointer-passing scheme for captured let-bound variables
                // The pointer points to an alloca containing a tagged_value (closure)
                if (isa<IntToPtrInst>(func_val) ||
                    (func_val->getType()->isPointerTy() && !isa<AllocaInst>(func_val) &&
                     !isa<GlobalVariable>(func_val) && !isa<Argument>(func_val))) {
                    // Load the closure from the pointed-to location
                    Value* loaded_val = builder->CreateLoad(tagged_value_type, func_val, "load_captured_func");

                    // Generate all arguments first
                    std::vector<Value*> call_args;
                    for (uint64_t i = 0; i < op->call_op.num_vars; i++) {
                        Value* arg = (co_await codegenASTTask(&op->call_op.variables[i]));
                        if (!arg) {
                    if (eshkol::llvm_compat::terminatorOrNull(builder->GetInsertBlock())) co_return nullptr;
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

                    eshkol_debug("Calling captured function from pointer (IntToPtrInst): %s", func_name.c_str());
                    // Use codegenClosureCall which properly handles captured values
                    co_return codegenClosureCall(loaded_val, call_args, "IntToPtrInst");
                }
            }

            if (var_value) {
                eshkol_debug("Found variable %s, attempting dynamic function call", func_name.c_str());

                // Try to find associated lambda function
                // FIX: Avoid iterator comparison UB by using separate variables
                Value* func_entry = nullptr;
                auto func_local_it = symbol_table.find(std::string(func_name) + "_func");
                if (func_local_it != symbol_table.end()) {
                    func_entry = func_local_it->second;
                } else {
                    auto func_global_it = global_symbol_table.find(std::string(func_name) + "_func");
                    if (func_global_it != global_symbol_table.end()) {
                        func_entry = func_global_it->second;
                    }
                }

                if (func_entry && isa<Function>(func_entry) &&
                    !isShadowedByLocalRuntimeBinding(func_name)) {
                    callee = dyn_cast<Function>(func_entry);
                    eshkol_debug("Resolved closure function for %s", func_name.c_str());
                } else {
                    // Try to find lambda by inspecting function table for matching signatures
                    // CRITICAL FIX: Only match lambdas that actually have captured parameters
                    // (parameter names starting with "captured_"), not just any lambda with the right arg count
                    for (auto& func_pair : function_table) {
                        if (isLambdaName(func_pair.first)) {
                            Function* lambda_func = func_pair.second;
                            // For closures, the lambda has original params + captured params
                            if (lambda_func->arg_size() == op->call_op.num_vars + 1) {
                                // Verify this lambda actually has captured parameters
                                bool has_captures = false;
                                for (auto& arg : lambda_func->args()) {
                                    if (arg.getName().str().find("captured_") == 0) {
                                        has_captures = true;
                                        break;
                                    }
                                }
                                if (has_captures) {
                                    callee = lambda_func;
                                    eshkol_debug("Matched closure lambda %s for %s (args: %zu + 1 captured)",
                                               func_pair.first.c_str(), func_name.c_str(), op->call_op.num_vars);
                                    break;
                                }
                            }
                        }
                    }
                }
                
                // Also try matching lambdas without captures (plain functions)
                if (!callee) {
                    for (auto& func_pair : function_table) {
                        if (isLambdaName(func_pair.first)) {
                            Function* lambda_func = func_pair.second;
                            // Match lambda with exact argument count (no captures)
                            if (lambda_func->arg_size() == op->call_op.num_vars) {
                                // Verify this lambda has NO captured parameters
                                bool has_captures = false;
                                for (auto& arg : lambda_func->args()) {
                                    if (arg.getName().str().find("captured_") == 0) {
                                        has_captures = true;
                                        break;
                                    }
                                }
                                if (!has_captures) {
                                    callee = lambda_func;
                                    eshkol_debug("Matched plain lambda %s for %s (args: %zu)",
                                               func_pair.first.c_str(), func_name.c_str(), op->call_op.num_vars);
                                    break;
                                }
                            }
                        }
                    }
                }

                if (!callee) {
                    // Could not resolve closure - generate runtime error
                    eshkol_error("Could not resolve closure function for: %s", func_name.c_str());

                    Function* printf_func = function_table["printf"];
                    Function* exit_func = function_table["exit"];
                    if (printf_func && exit_func) {
                        std::string error_msg = "Error: Could not resolve function '" + func_name + "'\n";
                        Value* error_str = builder->CreateGlobalString(error_msg, "unresolved_func_error");
                        builder->CreateCall(printf_func, {error_str});
                        builder->CreateCall(exit_func, {ConstantInt::get(Type::getInt32Ty(*context), 1)});
                        builder->CreateUnreachable();
                        eshkol::continueAfterNoReturn(*builder, "unreachable_continue");
                    }
                    co_return packNullToTaggedValue();
                }
            } else {
                // REPL: Check if symbol exists in REPL registry (from previous evaluation)
                if (eshkol::llvm_codegen_detail::replModeEnabled()) {
                    std::string storage_name;
                    bool found_repl_sym = false;
                    {
                        std::lock_guard<std::mutex> lock(eshkol::llvm_codegen_detail::replMutex());
                        if (eshkol::llvm_codegen_detail::replSymbolAddresses().find(func_name) != eshkol::llvm_codegen_detail::replSymbolAddresses().end()) {
                            storage_name = eshkol::llvm_codegen_detail::replGlobalStorageSymbolNameLocked(func_name);
                            found_repl_sym = true;
                        }
                    }
                    if (found_repl_sym) {
                        // Symbol exists in JIT from previous evaluation
                        // Create an external GlobalVariable reference and load the closure
                        GlobalVariable* ext_var = module->getNamedGlobal(storage_name);
                        if (!ext_var) {
                            ext_var = new GlobalVariable(
                                *module,
                                tagged_value_type,
                                false, // not constant
                                GlobalValue::ExternalLinkage,
                                nullptr, // external - no initializer
                                storage_name
                            );
                            eshkol_debug("REPL: Created external reference for %s", func_name.c_str());
                        }

                        // Load the closure value from the external global
                        Value* loaded_val = builder->CreateLoad(tagged_value_type, ext_var);

                        // Generate all arguments
                        std::vector<Value*> call_args;
                        for (uint64_t i = 0; i < op->call_op.num_vars; i++) {
                            Value* arg = (co_await codegenASTTask(&op->call_op.variables[i]));
                            if (!arg) {
                    if (eshkol::llvm_compat::terminatorOrNull(builder->GetInsertBlock())) co_return nullptr;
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

                        eshkol_debug("REPL: Calling closure from external variable: %s", func_name.c_str());
                        co_return codegenClosureCall(loaded_val, call_args, "REPL-external");
                    }
                }

                // REPL FORWARD REFERENCE FIX: In REPL mode, use indirect calls through
                // global function pointers for unknown functions. This allows forward references
                // to work across REPL evaluations.
                if (eshkol::llvm_codegen_detail::replModeEnabled()) {
                    // VARIADIC FORWARD REFERENCE: a cross-batch call to a
                    // variadic user-defined function (e.g. `(define (f . a) a)`
                    // in one -e expression and `(f 1 2 3)` in the next) lands
                    // here because the callee is not in this module's
                    // symbol_table. The unmodified path below builds a function
                    // type with N tagged_value parameters and passes every arg
                    // positionally — but the real function was declared with
                    // (fixed_params + 1) params where the trailing slot is a
                    // pre-built list of rest args. Without this branch, the
                    // first caller-arg lands in `rest_param` (R7RS §4.1.4 broke:
                    // `(my-list 1 2 3)` → 1 instead of (1 2 3)).
                    bool fwd_is_variadic = false;
                    uint64_t fwd_fixed_params = 0;
                    {
                        std::lock_guard<std::mutex> lock(eshkol::llvm_codegen_detail::replMutex());
                        auto it = eshkol::llvm_codegen_detail::replVariadicFunctions().find(func_name);
                        if (it != eshkol::llvm_codegen_detail::replVariadicFunctions().end() && it->second.second) {
                            fwd_is_variadic = true;
                            fwd_fixed_params = it->second.first;
                        }
                    }

                    size_t arity = op->call_op.num_vars;
                    // ESH-0362: same synthesised-signature hazard as the
                    // is_repl_user_func slot path above — a wrong argument count
                    // here produces an indirect call whose shape disagrees with
                    // the callee, not a diagnostic. Reject it when the callee's
                    // arity is actually known (a true forward reference is not,
                    // and stays permitted).
                    if (replSlotArityMismatch(func_name, arity)) {
                        co_return nullptr;
                    }
                    size_t fn_param_count = fwd_is_variadic ? (fwd_fixed_params + 1) : arity;

                    // Create function type for the indirect call
                    std::vector<Type*> param_types(fn_param_count, tagged_value_type);
                    FunctionType* func_type = FunctionType::get(tagged_value_type, param_types, false);
                    Type* func_ptr_type = ptr_type;

                    // Create or get the global function pointer variable
                    std::string global_ptr_name = "__repl_fwd_" + func_name;
                    GlobalVariable* func_ptr_global = module->getGlobalVariable(global_ptr_name);
                    if (!func_ptr_global) {
                        // Create external global variable for the function pointer
                        func_ptr_global = new GlobalVariable(
                            *module,
                            func_ptr_type,
                            false,  // not constant
                            GlobalValue::ExternalLinkage,
                            nullptr,  // no initializer (external)
                            global_ptr_name
                        );
                    }

                    // Register this pending forward reference in REPL context.
                    // For variadic functions we record the declared ABI arity
                    // (fixed_params + 1) so the runtime slot is linked to a
                    // function of matching shape.
                    {
                        std::lock_guard<std::mutex> lock(eshkol::llvm_codegen_detail::replMutex());
                        eshkol::llvm_codegen_detail::replFunctionArities()[func_name] = fn_param_count;
                    }

                    if (!fwd_is_variadic) {
                        std::vector<Value*> all_args;
                        all_args.reserve(arity);
                        for (uint64_t i = 0; i < arity; i++) {
                            Value* arg = (co_await codegenASTTask(&op->call_op.variables[i]));
                            if (eshkol::llvm_compat::terminatorOrNull(builder->GetInsertBlock())) {
                                co_return UndefValue::get(tagged_value_type);
                            }
                            if (!arg) {
                                if (eshkol::llvm_compat::terminatorOrNull(builder->GetInsertBlock())) co_return nullptr;
                                arg = packNullToTaggedValue();
                            }
                            if (arg->getType() != tagged_value_type) {
                                if (arg->getType()->isIntegerTy(64)) {
                                    TypedValue tv = detectValueType(arg);
                                    arg = typedValueToTaggedValue(tv);
                                } else if (arg->getType()->isDoubleTy()) {
                                    arg = packDoubleToTaggedValue(arg);
                                } else if (arg->getType()->isPointerTy()) {
                                    if (isa<Function>(arg)) {
                                        arg = packPtrToTaggedValue(arg, ESHKOL_VALUE_CALLABLE);
                                    } else {
                                        arg = packPtrToTaggedValue(arg, ESHKOL_VALUE_HEAP_PTR);
                                    }
                                } else {
                                    TypedValue tv = detectValueType(arg);
                                    arg = typedValueToTaggedValue(tv);
                                }
                                if (eshkol::llvm_compat::terminatorOrNull(builder->GetInsertBlock())) {
                                    co_return UndefValue::get(tagged_value_type);
                                }
                            }
                            all_args.push_back(arg);
                        }

                        Value* func_ptr_raw = builder->CreateLoad(func_ptr_type, func_ptr_global, func_name + "_ptr");

                        FunctionType* check_ft = FunctionType::get(
                            ptr_type, {ptr_type, ptr_type, ptr_type}, false);
                        FunctionCallee check_fn = module->getOrInsertFunction(
                            "eshkol_check_forward_ref", check_ft);
                        FunctionType* stub_addr_ft = FunctionType::get(ptr_type, {}, false);
                        FunctionCallee stub_addr_fn = module->getOrInsertFunction(
                            "eshkol_repl_forward_ref_stub_addr", stub_addr_ft);
                        Value* stub_addr = builder->CreateCall(stub_addr_fn, {});
                        Value* name_str = eshkol::llvm_compat::createGlobalString(*builder,
                            func_name, "fwd_ref_name_" + func_name);
                        Value* func_ptr = builder->CreateCall(
                            check_fn, {func_ptr_raw, stub_addr, name_str},
                            func_name + "_checked");

                        FunctionType* variadic_query_ft = FunctionType::get(
                            int64_type, {ptr_type}, false);
                        FunctionCallee variadic_query_fn = module->getOrInsertFunction(
                            "eshkol_repl_variadic_fixed_params", variadic_query_ft);
                        Value* runtime_fixed = builder->CreateCall(
                            variadic_query_fn, {name_str}, func_name + "_variadic_fixed");
                        Value* runtime_variadic = builder->CreateICmpSGE(
                            runtime_fixed, ConstantInt::get(int64_type, 0));

                        Function* parent = builder->GetInsertBlock()->getParent();
                        BasicBlock* dyn_fixed_bb = BasicBlock::Create(*context, "fwd_fixed_call", parent);
                        BasicBlock* dyn_variadic_bb = BasicBlock::Create(*context, "fwd_variadic_dispatch", parent);
                        BasicBlock* dyn_done_bb = BasicBlock::Create(*context, "fwd_dynamic_done", parent);

                        builder->CreateCondBr(runtime_variadic, dyn_variadic_bb, dyn_fixed_bb);

                        builder->SetInsertPoint(dyn_fixed_bb);
                        FunctionType* fixed_type = FunctionType::get(
                            tagged_value_type,
                            std::vector<Type*>(arity, tagged_value_type),
                            false);
                        KnownCallableTarget fixed_target{fixed_type, func_ptr};
                        Value* fixed_result = codegenClosureCall(nullptr, all_args,
                            func_name.c_str(), true, nullptr, &fixed_target);
                        builder->CreateBr(dyn_done_bb);
                        BasicBlock* fixed_exit = builder->GetInsertBlock();

                        builder->SetInsertPoint(dyn_variadic_bb);
                        SwitchInst* fixed_switch = builder->CreateSwitch(
                            runtime_fixed, dyn_fixed_bb, static_cast<unsigned>(arity + 1));

                        std::vector<std::pair<BasicBlock*, Value*>> variadic_results;
                        variadic_results.reserve(arity + 1);
                        for (uint64_t fixed = 0; fixed <= arity; fixed++) {
                            BasicBlock* case_bb = BasicBlock::Create(
                                *context,
                                "fwd_variadic_" + std::to_string(fixed),
                                parent);
                            fixed_switch->addCase(
                                ConstantInt::get(int64_type, fixed), case_bb);

                            builder->SetInsertPoint(case_bb);
                            std::vector<Value*> variadic_args;
                            variadic_args.reserve(fixed + 1);
                            for (uint64_t i = 0; i < fixed; i++) {
                                variadic_args.push_back(all_args[i]);
                            }

                            Value* rest_list = packPtrToTaggedValue(
                                ConstantInt::get(int64_type, 0), ESHKOL_VALUE_NULL);
                            for (int64_t i = (int64_t)arity - 1; i >= (int64_t)fixed; i--) {
                                Value* cons_ptr_i64 = codegenTaggedArenaConsCellFromTaggedValue(
                                    all_args[(size_t)i], rest_list);
                                rest_list = packPtrToTaggedValue(cons_ptr_i64, ESHKOL_VALUE_HEAP_PTR);
                            }
                            variadic_args.push_back(rest_list);

                            FunctionType* variadic_type = FunctionType::get(
                                tagged_value_type,
                                std::vector<Type*>(fixed + 1, tagged_value_type),
                                false);
                            KnownCallableTarget variadic_target{variadic_type, func_ptr};
                            Value* variadic_result = codegenClosureCall(nullptr, variadic_args,
                                func_name.c_str(), true, nullptr, &variadic_target);
                            builder->CreateBr(dyn_done_bb);
                            variadic_results.push_back({builder->GetInsertBlock(), variadic_result});
                        }

                        builder->SetInsertPoint(dyn_done_bb);
                        PHINode* result_phi = builder->CreatePHI(
                            tagged_value_type,
                            static_cast<unsigned>(variadic_results.size() + 1),
                            func_name + "_dynamic_result");
                        result_phi->addIncoming(fixed_result, fixed_exit);
                        for (const auto& entry : variadic_results) {
                            result_phi->addIncoming(entry.second, entry.first);
                        }

                        eshkol_debug("REPL: Created runtime-adaptive forward reference call for %s (arity=%zu)",
                                     func_name.c_str(), arity);
                        co_return result_phi;
                    }

                    // Generate arguments. For variadic calls, the first
                    // fwd_fixed_params go through positionally and the rest
                    // are consed into a Scheme list that becomes the final
                    // parameter — matching the non-forward-ref variadic path
                    // further down and matching the function's declared ABI.
                    // For non-variadic forward refs, fixed_end == arity so
                    // the single loop emits every arg.
                    std::vector<Value*> call_args;

                    uint64_t fixed_end = fwd_is_variadic ? std::min<uint64_t>(fwd_fixed_params, arity) : arity;
                    for (uint64_t i = 0; i < fixed_end; i++) {
                        Value* arg = (co_await codegenASTTask(&op->call_op.variables[i]));
                        if (eshkol::llvm_compat::terminatorOrNull(builder->GetInsertBlock())) {
                            co_return UndefValue::get(tagged_value_type);
                        }
                        if (!arg) {
                            if (eshkol::llvm_compat::terminatorOrNull(builder->GetInsertBlock())) co_return nullptr;
                            arg = packNullToTaggedValue();
                        }
                        if (arg->getType() != tagged_value_type) {
                            TypedValue tv = detectValueType(arg);
                            arg = typedValueToTaggedValue(tv);
                            if (eshkol::llvm_compat::terminatorOrNull(builder->GetInsertBlock())) {
                                co_return UndefValue::get(tagged_value_type);
                            }
                        }
                        call_args.push_back(arg);
                    }

                    if (fwd_is_variadic) {
                        // Build the rest list from the tail arguments.
                        // Empty list (ESHKOL_VALUE_NULL) when caller supplied
                        // exactly fwd_fixed_params args — same convention as
                        // the in-module variadic path.
                        Value* rest_list = packPtrToTaggedValue(
                            ConstantInt::get(int64_type, 0), ESHKOL_VALUE_NULL);
                        for (int64_t i = (int64_t)arity - 1; i >= (int64_t)fwd_fixed_params; i--) {
                            Value* arg = (co_await codegenASTTask(&op->call_op.variables[i]));
                            if (eshkol::llvm_compat::terminatorOrNull(builder->GetInsertBlock())) {
                                co_return UndefValue::get(tagged_value_type);
                            }
                            if (!arg) {
                                if (eshkol::llvm_compat::terminatorOrNull(builder->GetInsertBlock())) co_return nullptr;
                                arg = packNullToTaggedValue();
                            }
                            Value* arg_tagged;
                            if (arg->getType() == tagged_value_type) {
                                arg_tagged = arg;
                            } else if (arg->getType()->isIntegerTy(64)) {
                                TypedValue tv = detectValueType(arg);
                                arg_tagged = typedValueToTaggedValue(tv);
                            } else if (arg->getType()->isDoubleTy()) {
                                arg_tagged = packDoubleToTaggedValue(arg);
                            } else if (arg->getType()->isPointerTy()) {
                                if (isa<Function>(arg)) {
                                    arg_tagged = packPtrToTaggedValue(arg, ESHKOL_VALUE_CALLABLE);
                                } else {
                                    arg_tagged = packPtrToTaggedValue(arg, ESHKOL_VALUE_HEAP_PTR);
                                }
                            } else {
                                TypedValue tv = detectValueType(arg);
                                arg_tagged = typedValueToTaggedValue(tv);
                            }
                            if (eshkol::llvm_compat::terminatorOrNull(builder->GetInsertBlock())) {
                                co_return UndefValue::get(tagged_value_type);
                            }
                            Value* cons_ptr_i64 = codegenTaggedArenaConsCellFromTaggedValue(arg_tagged, rest_list);
                            rest_list = packPtrToTaggedValue(cons_ptr_i64, ESHKOL_VALUE_HEAP_PTR);
                        }
                        call_args.push_back(rest_list);
                    }

                    // Load the function pointer from the global
                    Value* func_ptr_raw = builder->CreateLoad(func_ptr_type, func_ptr_global, func_name + "_ptr");

                    // Bug W: name-the-undefined-call guard. If the slot still
                    // points at the unresolved-forward-ref stub at call time,
                    // raise a clear "called undefined function 'X'" error
                    // (with X = func_name) instead of the anonymous default.
                    FunctionType* check_ft = FunctionType::get(
                        ptr_type, {ptr_type, ptr_type, ptr_type}, false);
                    FunctionCallee check_fn = module->getOrInsertFunction(
                        "eshkol_check_forward_ref", check_ft);
                    FunctionType* stub_addr_ft = FunctionType::get(ptr_type, {}, false);
                    FunctionCallee stub_addr_fn = module->getOrInsertFunction(
                        "eshkol_repl_forward_ref_stub_addr", stub_addr_ft);
                    Value* stub_addr = builder->CreateCall(stub_addr_fn, {});
                    Value* name_str = eshkol::llvm_compat::createGlobalString(*builder,
                        func_name, "fwd_ref_name_" + func_name);
                    Value* func_ptr = builder->CreateCall(
                        check_fn, {func_ptr_raw, stub_addr, name_str},
                        func_name + "_checked");

                    // Generate indirect call
                    KnownCallableTarget target{func_type, func_ptr};
                Value* result = codegenClosureCall(nullptr, call_args, func_name.c_str(),
                                                   true, nullptr, &target);

                    eshkol_debug("REPL: Created %s indirect call for forward reference %s (fixed=%zu, arity=%zu)",
                                fwd_is_variadic ? "variadic" : "fixed",
                                func_name.c_str(), fwd_is_variadic ? fwd_fixed_params : arity, arity);

                    co_return result;
                } else {
                    // Not in symbol_table at all - truly unknown function
                    eshkol_error_at(
                        eshkol::llvm_codegen_detail::sourceFilepath().empty() ? nullptr : eshkol::llvm_codegen_detail::sourceFilepath().c_str(),
                        current_source_line, current_source_column,
                        eshkol::llvm_codegen_detail::sourceText().empty() ? nullptr : eshkol::llvm_codegen_detail::sourceText().c_str(),
                        "Unknown function: %s", func_name.c_str());
                    markFatalCodegenError();
                    co_return nullptr;
                }
            }
        }

        // VARIADIC FUNCTION HANDLING: Check if this is a variadic function call.
        // Both registries (variadic_function_info, eshkol::llvm_codegen_detail::replVariadicFunctions()) are
        // keyed by the user-visible name ("my-list"), NOT by the mangled LLVM
        // symbol that REPL hot-reload produces ("my-list__rv0"). Checking
        // callee->getName() first misses every variadic user define in
        // cross-batch `-e` invocations (R7RS §4.1.4 regression: the rest list
        // silently degrades to the first argument). Try the user name first;
        // fall back to the mangled form only if that misses, for paths that
        // go straight to an already-mangled callee without a user name
        // available.
        std::string callee_name = callee->getName().str();
        bool is_variadic_call = false;
        uint64_t fixed_params = 0;

        auto check_variadic = [&](const std::string& key) -> bool {
            auto it = variadic_function_info.find(key);
            if (it != variadic_function_info.end() && it->second.second) {
                is_variadic_call = true;
                fixed_params = it->second.first;
                return true;
            }
            if (eshkol::llvm_codegen_detail::replModeEnabled()) {
                std::lock_guard<std::mutex> lock(eshkol::llvm_codegen_detail::replMutex());
                auto rit = eshkol::llvm_codegen_detail::replVariadicFunctions().find(key);
                if (rit != eshkol::llvm_codegen_detail::replVariadicFunctions().end() && rit->second.second) {
                    is_variadic_call = true;
                    fixed_params = rit->second.first;
                    return true;
                }
            }
            return false;
        };

        if (!check_variadic(func_name)) {
            check_variadic(callee_name);
        }

        if (is_variadic_call) {
            // This is a variadic function call

            eshkol_debug("Variadic call to %s with %zu fixed params, %zu args provided",
                        callee_name.c_str(), fixed_params, op->call_op.num_vars);

            std::vector<Value*> call_args;

            // Process fixed parameters first
            for (uint64_t i = 0; i < fixed_params && i < op->call_op.num_vars; i++) {
                Value* arg = (co_await codegenASTTask(&op->call_op.variables[i]));
                if (eshkol::llvm_compat::terminatorOrNull(builder->GetInsertBlock())) {
                    co_return UndefValue::get(tagged_value_type);
                }
                if (!arg) {
                    if (eshkol::llvm_compat::terminatorOrNull(builder->GetInsertBlock())) co_return nullptr;
                    arg = packNullToTaggedValue();
                }

                // Pack to tagged_value if needed
                if (arg->getType() != tagged_value_type) {
                    if (arg->getType()->isIntegerTy(64)) {
                        // CRITICAL FIX: Use detectValueType to correctly identify CONS_PTR from PtrToInt
                        TypedValue tv = detectValueType(arg);
                        arg = typedValueToTaggedValue(tv);
                    } else if (arg->getType()->isDoubleTy()) {
                        arg = packDoubleToTaggedValue(arg);
                    } else if (arg->getType()->isPointerTy()) {
                        // Check if this is a Function* (first-class function being passed)
                        if (isa<Function>(arg)) {
                            arg = packPtrToTaggedValue(arg, ESHKOL_VALUE_CALLABLE);
                        } else {
                            arg = packPtrToTaggedValue(arg, ESHKOL_VALUE_HEAP_PTR);
                        }
                    } else {
                        TypedValue tv = detectValueType(arg);
                        arg = typedValueToTaggedValue(tv);
                    }
                    if (eshkol::llvm_compat::terminatorOrNull(builder->GetInsertBlock())) {
                        co_return UndefValue::get(tagged_value_type);
                    }
                }
                call_args.push_back(arg);
            }

            // Build rest parameter list from remaining arguments (in reverse order)
            // List is built from last element to first: (1 . (2 . (3 . null))) for args 1 2 3
            // Start with null (empty list) as a tagged_value
            Value* rest_list_tagged = packPtrToTaggedValue(
                ConstantInt::get(int64_type, 0), ESHKOL_VALUE_NULL);

            // Build list from right to left (last arg first)
            for (int64_t i = op->call_op.num_vars - 1; i >= (int64_t)fixed_params; i--) {
                Value* arg = (co_await codegenASTTask(&op->call_op.variables[i]));
                if (eshkol::llvm_compat::terminatorOrNull(builder->GetInsertBlock())) {
                    co_return UndefValue::get(tagged_value_type);
                }
                if (!arg) {
                    if (eshkol::llvm_compat::terminatorOrNull(builder->GetInsertBlock())) co_return nullptr;
                    arg = packNullToTaggedValue();
                }

                // Pack to tagged_value if needed
                Value* arg_tagged;
                if (arg->getType() == tagged_value_type) {
                    arg_tagged = arg;
                } else if (arg->getType()->isIntegerTy(64)) {
                    // CRITICAL FIX: Use detectValueType to correctly identify CONS_PTR from PtrToInt
                    TypedValue tv = detectValueType(arg);
                    arg_tagged = typedValueToTaggedValue(tv);
                } else if (arg->getType()->isDoubleTy()) {
                    arg_tagged = packDoubleToTaggedValue(arg);
                } else if (arg->getType()->isPointerTy()) {
                    // Check if this is a Function* (first-class function being passed)
                    if (isa<Function>(arg)) {
                        arg_tagged = packPtrToTaggedValue(arg, ESHKOL_VALUE_CALLABLE);
                    } else {
                        arg_tagged = packPtrToTaggedValue(arg, ESHKOL_VALUE_HEAP_PTR);
                    }
                } else {
                    TypedValue tv = detectValueType(arg);
                    arg_tagged = typedValueToTaggedValue(tv);
                }
                if (eshkol::llvm_compat::terminatorOrNull(builder->GetInsertBlock())) {
                    co_return UndefValue::get(tagged_value_type);
                }

                // Create cons cell: (arg . rest_list) - returns i64 pointer
                Value* cons_ptr_i64 = codegenTaggedArenaConsCellFromTaggedValue(arg_tagged, rest_list_tagged);
                // Pack as CONS_PTR tagged_value for next iteration
                rest_list_tagged = packPtrToTaggedValue(cons_ptr_i64, ESHKOL_VALUE_HEAP_PTR);
            }

            // Add rest list as the final parameter (already a tagged_value)
            call_args.push_back(rest_list_tagged);

            eshkol_debug("Variadic call: %zu fixed args + rest list", call_args.size() - 1);

            // VARIADIC CLOSURE FIX: Check if this function has captures
            // For variadic functions, the signature is (fixed_params..., rest_list, captures...)
            // If func has more params than fixed_params + 1 (rest list), it has captures
            size_t expected_params_without_captures = fixed_params + 1;  // fixed params + rest list
            FunctionType* vfunc_type = callee->getFunctionType();
            if (vfunc_type->getNumParams() > expected_params_without_captures) {
                // This is a variadic closure - need to go through codegenClosureCall
                // First, find the closure value for this function
                std::string func_name = op->call_op.func->variable.id;
                Value* closure_val = nullptr;

                // Try symbol_table first
                auto sit = symbol_table.find(func_name);
                if (sit != symbol_table.end()) {
                    Value* val = sit->second;
                    if (isa<AllocaInst>(val)) {
                        closure_val = builder->CreateLoad(tagged_value_type, val);
                    } else if (val->getType() == tagged_value_type) {
                        closure_val = val;
                    }
                }

                // Try global_symbol_table
                if (!closure_val) {
                    auto git = global_symbol_table.find(func_name);
                    if (git != global_symbol_table.end()) {
                        Value* val = git->second;
                        if (isa<GlobalVariable>(val)) {
                            closure_val = builder->CreateLoad(tagged_value_type, val);
                        } else if (val->getType() == tagged_value_type) {
                            closure_val = val;
                        }
                    }
                }

                if (closure_val) {
                    eshkol_debug("Variadic closure call to %s - routing through codegenClosureCall",
                                callee_name.c_str());
                    co_return codegenClosureCall(closure_val, call_args, "variadic-closure");
                }
            }

            // Make the call (no captures) — verify arity first.
            //
            // ESH-0362: this used to WARN and then pad the shortfall with null
            // tagged values (or truncate the excess) and emit the call anyway.
            // That is the fail-open arity class: the caller keeps running with
            // a null where a real argument belonged, so the first thing that
            // dereferences it faults far from the actual mistake (a null
            // process handle reaching a C shim → SIGSEGV at 0x0). An arity
            // mismatch is a program error, not a recoverable condition: report
            // it and fail the compilation. Found during FFI-boundary hardening.
            {
                FunctionType* ft = callee->getFunctionType();
                size_t expected = ft->getNumParams();
                size_t actual = call_args.size();
                if (actual != expected && !ft->isVarArg()) {
                    eshkol_error_at(
                        eshkol::llvm_codegen_detail::sourceFilepath().empty() ? nullptr : eshkol::llvm_codegen_detail::sourceFilepath().c_str(),
                        current_source_line, current_source_column,
                        eshkol::llvm_codegen_detail::sourceText().empty() ? nullptr : eshkol::llvm_codegen_detail::sourceText().c_str(),
                        "Arity mismatch in no-capture call to %s: expected %zu, got %zu",
                        callee->getName().str().c_str(), expected, actual);
                    markFatalCodegenError();
                    co_return nullptr;
                }
            }
            if (eshkol::llvm_compat::terminatorOrNull(builder->GetInsertBlock())) {
                co_return UndefValue::get(tagged_value_type);
            }
            co_return builder->CreateCall(callee, call_args);
        }

        // Generate arguments with type conversion
        std::vector<Value*> args;
        FunctionType* func_type = callee->getFunctionType();

        // NAMED-LET CAPTURE FORWARDING (#224): named-let loop functions take
        // extra ptr params for their captures, but those are NOT closure
        // captures — they're direct pointers from the surrounding scope.
        // Subtract them from the closure-call detection so the regular
        // arg-building path runs, then append capture pointers below before
        // the final CreateCall.
        size_t named_let_extra_params = 0;
        {
            auto nlc_it = named_let_captures.find(callee);
            if (nlc_it != named_let_captures.end()) {
                named_let_extra_params = nlc_it->second.size();
            }
        }

        // Check if this is a closure call (more parameters expected than provided)
        bool is_closure_call = ((func_type->getNumParams() - named_let_extra_params)
                                > op->call_op.num_vars);

        // Add explicit arguments first
        for (uint64_t i = 0; i < op->call_op.num_vars; i++) {
            Value* arg = (co_await codegenASTTask(&op->call_op.variables[i]));
            if (eshkol::llvm_compat::terminatorOrNull(builder->GetInsertBlock())) {
                co_return UndefValue::get(tagged_value_type);
            }
            if (!arg) {
                // If block terminated (tail call/branch), call is unreachable
                if (eshkol::llvm_compat::terminatorOrNull(builder->GetInsertBlock())) co_return nullptr;
                // Use null tagged value to maintain correct arity
                arg = packNullToTaggedValue();
            }
            if (i < func_type->getNumParams()) {
                Type* expected_type = func_type->getParamType(i);
                Type* actual_type = arg->getType();

                // If function expects tagged_value, pack the argument
                if (expected_type == tagged_value_type) {
                    if (actual_type == tagged_value_type) {
                        // Already tagged - use as-is
                        // Do nothing, arg is already correct type
                    } else if (actual_type->isIntegerTy(64)) {
                        // CRITICAL FIX: Use detectValueType to correctly identify CONS_PTR from PtrToInt
                        TypedValue tv = detectValueType(arg);
                        arg = typedValueToTaggedValue(tv);
                        if (eshkol::llvm_compat::terminatorOrNull(builder->GetInsertBlock())) {
                            co_return UndefValue::get(tagged_value_type);
                        }
                    } else if (actual_type->isDoubleTy()) {
                        arg = packDoubleToTaggedValue(arg);
                    } else if (actual_type->isPointerTy()) {
                        // Check if this is a Function* (first-class function being passed)
                        if (isa<Function>(arg)) {
                            // Pack function pointers as LAMBDA_SEXPR for homoiconic display
                            arg = packPtrToTaggedValue(arg, ESHKOL_VALUE_CALLABLE);
                        } else {
                            arg = packPtrToTaggedValue(arg, ESHKOL_VALUE_HEAP_PTR);
                        }
                    } else if (actual_type->isIntegerTy()) {
                        // Convert other integer types to i64 first
                        Value* as_i64 = builder->CreateSExtOrTrunc(arg, int64_type);
                        arg = packInt64ToTaggedValue(as_i64, true);
                    } else {
                        // Fallback: pack as null
                        arg = packInt64ToTaggedValue(ConstantInt::get(int64_type, 0), true);
                    }
                }
                // If we have a tagged_value but function expects a C type, unpack it.
                // CRITICAL: tagged_value may contain DOUBLE (from i32 FFI packing)
                // or INT64 (from i64 handles). Must check type tag to convert correctly.
                // Without this, raw IEEE 754 bits get truncated to i32 → garbage.
                else if (actual_type == tagged_value_type && expected_type != tagged_value_type) {
                    Value* original_tagged = arg;
                    if (expected_type->isPointerTy()) {
                        // ESH-0363: validate BEFORE the IntToPtr. Only externs
                        // are guarded — the declared keyword lookup is what
                        // distinguishes an FFI `ptr`/`string`/`char*` parameter
                        // from an internal pointer parameter (closure env,
                        // named-let capture slot), which the LLVM type alone
                        // cannot.
                        std::string declared = externDeclaredParamType(
                            func_name, callee->getName().str(), i);
                        if (externTypeIsPointerLike(declared)) {
                            emitFfiPointerArgGuard(original_tagged, func_name,
                                                   callee->getName().str(), i, declared);
                            if (eshkol::llvm_compat::terminatorOrNull(builder->GetInsertBlock())) {
                                co_return UndefValue::get(tagged_value_type);
                            }
                        }
                        Value* data_i64 = unpackInt64FromTaggedValue(original_tagged);
                        arg = builder->CreateIntToPtr(data_i64, expected_type);
                    } else if (expected_type->isDoubleTy()) {
                        arg = unpackDoubleFromTaggedValue(original_tagged);
                    } else if (expected_type->isFloatTy()) {
                        Value* as_double = unpackDoubleFromTaggedValue(original_tagged);
                        arg = builder->CreateFPTrunc(as_double, expected_type);
                    } else if (expected_type->isIntegerTy()) {
                        // Could be DOUBLE (from i32→double packing) or INT64 (handle).
                        // Check type tag at runtime to choose correct conversion.
                        Value* type_tag = getTaggedValueType(original_tagged);
                        Value* base_type = getBaseType(type_tag);
                        Value* is_double = builder->CreateICmpEQ(base_type,
                            ConstantInt::get(int8_type, ESHKOL_VALUE_DOUBLE));

                        Function* cur_fn = builder->GetInsertBlock()->getParent();
                        BasicBlock* dbl_bb = BasicBlock::Create(*context, "ffi_unpack_dbl", cur_fn);
                        BasicBlock* int_bb = BasicBlock::Create(*context, "ffi_unpack_int", cur_fn);
                        BasicBlock* merge_bb = BasicBlock::Create(*context, "ffi_unpack_merge", cur_fn);

                        builder->CreateCondBr(is_double, dbl_bb, int_bb);

                        // Double path: FPToSI (correct for i32 tokens from i32→double packing)
                        builder->SetInsertPoint(dbl_bb);
                        Value* as_dbl = unpackDoubleFromTaggedValue(original_tagged);
                        Value* from_dbl = builder->CreateFPToSI(as_dbl, expected_type);
                        builder->CreateBr(merge_bb);
                        BasicBlock* dbl_exit = builder->GetInsertBlock();

                        // Int path: truncate raw bits (correct for i64 handles)
                        builder->SetInsertPoint(int_bb);
                        Value* raw_i64 = unpackInt64FromTaggedValue(original_tagged);
                        Value* from_int = (expected_type->isIntegerTy(64))
                            ? raw_i64
                            : builder->CreateTrunc(raw_i64, expected_type);
                        builder->CreateBr(merge_bb);
                        BasicBlock* int_exit = builder->GetInsertBlock();

                        // Merge
                        builder->SetInsertPoint(merge_bb);
                        PHINode* phi = builder->CreatePHI(expected_type, 2);
                        phi->addIncoming(from_dbl, dbl_exit);
                        phi->addIncoming(from_int, int_exit);
                        arg = phi;
                    }
                }
                // Perform type conversion if necessary
                else if (actual_type != expected_type) {
                    // ESH-0363, static half. A literal number reaches this
                    // branch as a RAW i64/double rather than a tagged value, so
                    // the runtime guard above never sees it. Previously nothing
                    // here handled int→pointer and the mistake surfaced as
                    //   LLVM module verification failed: Call parameter type does
                    //   not match function signature! i64 5000 ptr
                    // — fail-closed, but a compiler-internals message that says
                    // nothing about the user's `(c-getenv 5000)`. When the
                    // parameter belongs to an `extern` and was declared
                    // pointer-like, the mismatch is statically decidable, so
                    // report it as a proper diagnostic and fail the compilation.
                    // `0` is exempt: it is a legitimate spelling of NULL.
                    bool ffi_null_literal_converted = false;
                    if (expected_type->isPointerTy() && !actual_type->isPointerTy()) {
                        std::string declared = externDeclaredParamType(
                            func_name, callee->getName().str(), i);
                        auto* const_int = dyn_cast<ConstantInt>(arg);
                        const bool is_null_literal = const_int && const_int->isZero();
                        if (externTypeIsPointerLike(declared) && !is_null_literal) {
                            std::string got = "a number";
                            if (const_int) {
                                got = "the integer " +
                                      std::to_string(const_int->getSExtValue());
                            } else if (auto* const_fp = dyn_cast<ConstantFP>(arg)) {
                                got = "the number " +
                                      std::to_string(
                                          const_fp->getValueAPF().convertToDouble());
                            }
                            eshkol_error_at(
                                eshkol::llvm_codegen_detail::sourceFilepath().empty() ? nullptr : eshkol::llvm_codegen_detail::sourceFilepath().c_str(),
                                current_source_line, current_source_column,
                                eshkol::llvm_codegen_detail::sourceText().empty() ? nullptr : eshkol::llvm_codegen_detail::sourceText().c_str(),
                                "FFI type error in %s: argument %llu is declared `%s` "
                                "and requires a string or pointer handle, but got %s",
                                func_name.c_str(), (unsigned long long)(i + 1),
                                declared.c_str(), got.c_str());
                            markFatalCodegenError();
                            co_return nullptr;
                        }
                        if (is_null_literal) {
                            arg = builder->CreateIntToPtr(arg, expected_type);
                            ffi_null_literal_converted = true;
                        }
                    }
                    if (ffi_null_literal_converted) {
                        // already the right type; skip the numeric conversions
                    } else if (actual_type->isIntegerTy() && expected_type->isIntegerTy()) {
                        // Integer to integer conversion
                        if (actual_type->getIntegerBitWidth() > expected_type->getIntegerBitWidth()) {
                            arg = builder->CreateTrunc(arg, expected_type);
                        } else if (actual_type->getIntegerBitWidth() < expected_type->getIntegerBitWidth()) {
                            arg = builder->CreateSExt(arg, expected_type);
                        }
                    } else if (actual_type->isFloatingPointTy() && expected_type->isFloatingPointTy()) {
                        // Float to float conversion
                        if (actual_type->isDoubleTy() && expected_type->isFloatTy()) {
                            arg = builder->CreateFPTrunc(arg, expected_type);
                        } else if (actual_type->isFloatTy() && expected_type->isDoubleTy()) {
                            arg = builder->CreateFPExt(arg, expected_type);
                        }
                    } else if (actual_type->isIntegerTy() && expected_type->isFloatingPointTy()) {
                        // Integer to float conversion
                        arg = builder->CreateSIToFP(arg, expected_type);
                    } else if (actual_type->isFloatingPointTy() && expected_type->isIntegerTy()) {
                        // Float to integer conversion
                        arg = builder->CreateFPToSI(arg, expected_type);
                    } else if (auto* global_value = dyn_cast<GlobalValue>(arg)) {
                        arg = builder->CreateLoad(global_value->getValueType(), global_value);
                    }
                }

                args.push_back(arg);
            } else if (arg && func_type->isVarArg()) {
                // For varargs C functions (like printf), unpack tagged values to native types
                if (arg->getType() == tagged_value_type) {
                    // Get the type from the tagged value
                    Value* type_byte = getTaggedValueType(arg);
                    Value* base_type = getBaseType(type_byte);

                    // Check type and unpack appropriately
                    Value* is_double = builder->CreateICmpEQ(base_type,
                        ConstantInt::get(int8_type, ESHKOL_VALUE_DOUBLE));

                    // Extract the raw data field
                    Value* data_i64 = unpackInt64FromTaggedValue(arg);

                    // For the first arg position (format string in printf-like calls)
                    // or if it's a string type, convert to pointer
                    if (i == 0) {
                        // First arg is format string - must be pointer
                        arg = builder->CreateIntToPtr(data_i64, PointerType::getUnqual(*context));
                    } else {
                        // For other args, we need to handle based on type
                        // Use select to choose between double and int64
                        Value* as_double = unpackDoubleFromTaggedValue(arg);
                        // For printf, double args are passed as double, int args as int64
                        // We'll let the C varargs mechanism handle this
                        // Push as int64 for ints, double for doubles
                        arg = builder->CreateSelect(is_double,
                            builder->CreateBitCast(as_double, int64_type),
                            data_i64);
                    }
                }
                args.push_back(arg);
            } else {
                // ESH-0362: too many arguments. This `else` did not exist — the
                // surplus argument was simply never pushed, so the call was
                // emitted with the callee's parameter count and the extra
                // arguments VANISHED. `(f a b c)` against a two-parameter `f`
                // ran as `(f a b)` and exited 0; the only trace was a gradual
                // "Type warning: function 'f' expects 2 arguments, got 3" from
                // the HoTT checker, which by design never fails the build. The
                // arity check further down could not catch it either, because
                // dropping the surplus here made args.size() match exactly.
                // Silently discarding an argument the programmer wrote is the
                // same fail-open class as padding a missing one with null.
                // Found during FFI-boundary hardening.
                eshkol_error_at(
                    eshkol::llvm_codegen_detail::sourceFilepath().empty() ? nullptr : eshkol::llvm_codegen_detail::sourceFilepath().c_str(),
                    current_source_line, current_source_column,
                    eshkol::llvm_codegen_detail::sourceText().empty() ? nullptr : eshkol::llvm_codegen_detail::sourceText().c_str(),
                    "Arity mismatch: %s expects %u arguments but got %llu",
                    source_symbol_name(func_name).c_str(), func_type->getNumParams(),
                    (unsigned long long)op->call_op.num_vars);
                markFatalCodegenError();
                co_return nullptr;
            }
        }

        // Add captured arguments for closure calls
        if (is_closure_call) {
            // ARITY FIX: Use actual capture count from nested_function_captures, not the difference
            // The old code `func_type->getNumParams() - op->call_op.num_vars` is wrong when
            // a function is called with fewer arguments than expected (arity mismatch)
            size_t actual_captures = 0;
            auto captures_it = nested_function_captures.find(func_name);
            if (captures_it != nested_function_captures.end()) {
                actual_captures = captures_it->second.size();
            } else {
                // LETREC FIX: For letrec bindings, func_name is "process" but captures
                // are registered under the actual lambda name (callee->getName()).
                // Try looking up by the lambda function's actual name.
                std::string lambda_name = callee->getName().str();
                captures_it = nested_function_captures.find(lambda_name);
                if (captures_it != nested_function_captures.end()) {
                    actual_captures = captures_it->second.size();
                    eshkol_debug("Found captures for %s under lambda name %s",
                                func_name.c_str(), lambda_name.c_str());
                }
            }

            // Calculate expected regular parameters (total params - captures)
            size_t expected_params = func_type->getNumParams() - actual_captures;

            // Check for arity mismatch (allow variadic: caller can pass fewer args)
            //
            // ESH-0362: both branches diagnosed the mismatch and returned
            // nullptr WITHOUT marking the codegen fatal. A nullptr from
            // codegenAST() is indistinguishable from "this form produced no
            // value", so the enclosing (define …) simply bound the name to a
            // null tagged value and compilation continued — the program ran
            // with a POISONED HANDLE. Concretely, `(define h (f a))` against a
            // two-parameter `f` printed the named diagnostic, bound `h` to
            // null, and the next `(g h)` handed NULL to a C shim → SIGSEGV at
            // 0x0, far from the real mistake, with a zero exit status from the
            // compile step. markFatalCodegenError() makes generateLLVMIR()
            // return no module, which the AOT driver and the JIT batch path
            // both already turn into a nonzero exit. The diagnostic text is
            // unchanged — it is the named contract consumers key on.
            bool is_var = variadic_function_info.count(func_name) > 0 &&
                          variadic_function_info[func_name].second;
            size_t min_params = is_var ? variadic_function_info[func_name].first : expected_params;
            if (!is_var && op->call_op.num_vars != expected_params) {
                eshkol_error_at(
                    eshkol::llvm_codegen_detail::sourceFilepath().empty() ? nullptr : eshkol::llvm_codegen_detail::sourceFilepath().c_str(),
                    current_source_line, current_source_column,
                    eshkol::llvm_codegen_detail::sourceText().empty() ? nullptr : eshkol::llvm_codegen_detail::sourceText().c_str(),
                    "Arity mismatch: %s expects %zu arguments but got %llu",
                    source_symbol_name(func_name).c_str(), expected_params,
                    (unsigned long long)op->call_op.num_vars);
                markFatalCodegenError();
                co_return nullptr;
            }
            if (is_var && op->call_op.num_vars < min_params) {
                eshkol_error_at(
                    eshkol::llvm_codegen_detail::sourceFilepath().empty() ? nullptr : eshkol::llvm_codegen_detail::sourceFilepath().c_str(),
                    current_source_line, current_source_column,
                    eshkol::llvm_codegen_detail::sourceText().empty() ? nullptr : eshkol::llvm_codegen_detail::sourceText().c_str(),
                    "Arity mismatch: %s requires at least %zu arguments but got %llu",
                    source_symbol_name(func_name).c_str(), min_params,
                    (unsigned long long)op->call_op.num_vars);
                markFatalCodegenError();
                co_return nullptr;
            }

            size_t num_captures = actual_captures;

            eshkol_debug("Closure call to %s needs %zu captured arguments",
                        func_name.c_str(), num_captures);

            // CLOSURE FIX: Load captures from the closure object, not from globals
            // The closure is stored in the variable we're calling (func_name)
            Value* closure_var = nullptr;
            auto var_it = symbol_table.find(func_name);
            if (var_it != symbol_table.end()) {
                closure_var = var_it->second;
            } else {
                auto global_it = global_symbol_table.find(func_name);
                if (global_it != global_symbol_table.end()) {
                    closure_var = global_it->second;
                }
            }

            if (closure_var) {
                // Load the closure tagged value (or use directly if Argument)
                Value* closure_tagged = nullptr;
                auto loadClosureTaggedFromCurrentCapture = [&]() -> Value* {
                    Function* active_function = builder->GetInsertBlock()
                        ? builder->GetInsertBlock()->getParent()
                        : current_function;
                    if (!active_function) {
                        return nullptr;
                    }

                    const std::string named_let_capture_name = func_name + "_cap";
                    for (auto& arg : active_function->args()) {
                        if (arg.getName() == named_let_capture_name && arg.getType()->isPointerTy()) {
                            return builder->CreateLoad(tagged_value_type, &arg, func_name + ".named_let_closure");
                        }
                    }

                    const std::string closure_capture_name = "captured_" + func_name;
                    for (auto& arg : active_function->args()) {
                        if (arg.getName() != closure_capture_name || !arg.getType()->isPointerTy()) {
                            continue;
                        }
                        Value* slot_value = builder->CreateLoad(
                            tagged_value_type, &arg, func_name + ".captured_closure_slot");
                        Value* storage_int = unpackInt64FromTaggedValue(slot_value);
                        Value* storage = builder->CreateIntToPtr(
                            storage_int, PointerType::getUnqual(*context),
                            func_name + ".captured_closure_storage");
                        return builder->CreateLoad(
                            tagged_value_type, storage, func_name + ".captured_closure");
                    }

                    return nullptr;
                };

                if (Instruction* inst = dyn_cast<Instruction>(closure_var)) {
                    Function* owner = inst->getFunction();
                    Function* active_function = builder->GetInsertBlock()
                        ? builder->GetInsertBlock()->getParent()
                        : current_function;
                    if (active_function && owner && owner != active_function) {
                        closure_tagged = loadClosureTaggedFromCurrentCapture();
                        if (closure_tagged) {
                            eshkol_debug("Closure call to %s: loaded stale closure storage through current captures",
                                         func_name.c_str());
                        }
                    }
                }

                if (!closure_tagged && isa<AllocaInst>(closure_var)) {
                    closure_tagged = builder->CreateLoad(
                        dyn_cast<AllocaInst>(closure_var)->getAllocatedType(), closure_var);
                } else if (isa<GlobalVariable>(closure_var)) {
                    closure_tagged = builder->CreateLoad(
                        dyn_cast<GlobalVariable>(closure_var)->getValueType(), closure_var);
                } else if (isa<Argument>(closure_var)) {
                    // MUTABLE CAPTURE FIX: Handle Argument which may be pointer to closure or direct value
                    if (closure_var->getType()->isPointerTy()) {
                        // This is a pointer to a captured closure (from mutable capture fix)
                        // Load the tagged value from the pointer
                        closure_tagged = builder->CreateLoad(tagged_value_type, closure_var);
                    } else {
                        // Function parameters (captures) are already loaded values
                        closure_tagged = closure_var;
                    }
                } else if (isa<IntToPtrInst>(closure_var)) {
                    // MUTABLE CAPTURE FIX: IntToPtrInst means this is a captured closure pointer
                    // from the lambda's closure environment. Load the tagged value from it.
                    closure_tagged = builder->CreateLoad(tagged_value_type, closure_var);
                    eshkol_debug("Loading closure from IntToPtrInst for %s", func_name.c_str());
                } else if (isa<Function>(closure_var)) {
                    // This is a nested function definition - load captures from global variables
                    // Captures are stored with naming convention: lambda_name + "_capture_" + var_name
                    std::string lambda_name = dyn_cast<Function>(closure_var)->getName().str();
                    auto captures_it = nested_function_captures.find(lambda_name);
                    if (captures_it != nested_function_captures.end()) {
                        const std::vector<std::string>& capture_names = captures_it->second;
                        // MUTABLE CAPTURE FIX: Pass pointers to capture storage instead of values
                        for (const std::string& cap_name : capture_names) {
                            std::string capture_key = lambda_name + "_capture_" + cap_name;
                            auto cap_it = global_symbol_table.find(capture_key);
                            if (cap_it != global_symbol_table.end() && cap_it->second) {
                                // Pass pointer to storage, not the loaded value
                                args.push_back(cap_it->second);
                                eshkol_debug("Passing nested function capture pointer %s from global %s",
                                           cap_name.c_str(), capture_key.c_str());
                            } else {
                                // A capture is never passed as null.
                                eshkol_error("call to '%s': captured variable '%s' has no storage (%s)",
                                             func_name.c_str(), cap_name.c_str(), capture_key.c_str());
                                markFatalCodegenError();
                                args.push_back(ConstantPointerNull::get(PointerType::getUnqual(*context)));
                            }
                        }
                        // Successfully handled captures for nested function - skip all fallback paths
                        closure_tagged = (Value*)-1;  // Non-null sentinel to skip fallback
                    } else {
                        // The function takes capture parameters but has no capture
                        // list to fill them from: a compile error, never null cells.
                        eshkol_error("call to '%s': %zu capture argument(s) expected, but no "
                                     "captures are recorded for '%s'",
                                     func_name.c_str(), (size_t)num_captures, lambda_name.c_str());
                        markFatalCodegenError();
                        for (size_t i = 0; i < num_captures; i++) {
                            args.push_back(ConstantPointerNull::get(PointerType::getUnqual(*context)));
                        }
                        closure_tagged = (Value*)-1;  // Non-null sentinel to skip fallback
                    }
                }

                if (closure_tagged && closure_tagged != (Value*)-1 && closure_tagged->getType() == tagged_value_type) {
                    // Check at compile time if this is a known closure variable
                    // by looking up the _func entry
                    std::string func_key = func_name + "_func";
                    bool has_func_entry = (symbol_table.find(func_key) != symbol_table.end() ||
                                          global_symbol_table.find(func_key) != global_symbol_table.end());

                    if (has_func_entry) {
                        std::vector<Value*> user_args;
                        user_args.reserve(op->call_op.num_vars);
                        for (Value* value : args) user_args.push_back(ensureTaggedValue(value));
                        co_return codegenClosureCall(closure_tagged, user_args, func_name.c_str());
                    } else {
                        // The callee takes capture parameters this call site cannot
                        // supply: a compile error, never null cells.
                        eshkol_error("call to '%s': %zu capture argument(s) expected and no "
                                     "closure supplies them",
                                     func_name.c_str(), (size_t)num_captures);
                        markFatalCodegenError();
                        for (size_t i = 0; i < num_captures; i++) {
                            args.push_back(ConstantPointerNull::get(PointerType::getUnqual(*context)));
                        }
                    }
                } else if (closure_tagged != (Value*)-1) {
                    // No closure value to read the captures from: a compile error,
                    // never null cells.
                    eshkol_error("call to '%s': could not obtain its closure to supply %zu "
                                 "capture argument(s)",
                                 func_name.c_str(), (size_t)num_captures);
                    markFatalCodegenError();
                    for (size_t i = 0; i < num_captures; i++) {
                        args.push_back(ConstantPointerNull::get(PointerType::getUnqual(*context)));
                    }
                }
            } else {
                // Fallback to old behavior for non-closure calls
                // MUTABLE CAPTURE FIX: Pass storage pointers, not values
                std::string lambda_name = callee->getName().str();
                for (size_t i = 0; i < num_captures; i++) {
                    std::string capture_key = lambda_name + "_capture_" + std::to_string(i);
                    auto it = global_symbol_table.find(capture_key);
                    if (it != global_symbol_table.end() && it->second) {
                        // Pass pointer to storage
                        args.push_back(it->second);
                    } else {
                        eshkol_error("Missing capture: %s", capture_key.c_str());
                        markFatalCodegenError();
                        args.push_back(ConstantPointerNull::get(PointerType::getUnqual(*context)));
                    }
                }
            }
        }

        // Dereference global variables before passing them
        // MUTABLE CAPTURE FIX: Skip capture arguments - they're already pointers that should be passed as-is
        // Regular args are the first op->call_op.num_vars arguments; captures (if any) come after
        size_t regular_arg_count = op->call_op.num_vars;
        for (size_t i = 0; i < regular_arg_count && i < args.size(); ++i) {
            if (args[i]->getType()->isPointerTy()) {
                Value *pointed_value = args[i];
                if (auto* global_value = dyn_cast<GlobalValue>(pointed_value)) {
                    if (global_value->getLinkage() == GlobalValue::ExternalLinkage ||
                        global_value->getLinkage() == GlobalValue::WeakAnyLinkage) {
                        args[i] = builder->CreateLoad(
                            global_value->getValueType(),
                            global_value
                        );
                    }
                } else if (auto* local_value = dyn_cast<AllocaInst>(pointed_value)) {
                    args[i] = builder->CreateLoad(
                        local_value->getAllocatedType(),
                        local_value
                    );
                }
            }
        }
        // Note: Capture arguments (last num_captures args) are NOT dereferenced - they're storage pointers

        // NAMED-LET CAPTURE FORWARDING (#224): If the callee is a named-let
        // loop function, append the capture pointers from the current scope's
        // symbol_table.  Must run BEFORE the mutual-TCO emit below, because
        // mutual TCO emits the call directly without going through the
        // arity-fix block further down.
        // TCO recursive calls to the loop_header don't reach this point —
        // they're intercepted earlier and turned into a `br loop_header`
        // by codegenTailCallFromContext.
        if (!appendNamedLetCaptureArguments(callee, args, func_name.c_str())) {
            co_return nullptr;
        }

        // MUTUAL TCO: If this call is in tail position AND has a compatible signature
        // with the current function, use musttail to enable tail call optimization.
        // This handles mutual recursion (e.g., even?/odd?) without stack growth.
        if (!mutual_tail_call_sites_.empty() && mutual_tail_call_sites_.count(op)) {
            Function* current_func = builder->GetInsertBlock()->getParent();
            FunctionType* caller_type = current_func->getFunctionType();
            FunctionType* callee_type = callee->getFunctionType();

            // musttail requires identical signatures (same return type, same param
            // count/types) AND a matching calling convention.
            bool musttail_ok = (caller_type->getReturnType() == callee_type->getReturnType()) &&
                               (caller_type->getNumParams() == callee_type->getNumParams()) &&
                               (current_func->getCallingConv() == callee->getCallingConv()) &&
                               !callee_type->isVarArg() && !caller_type->isVarArg() &&
                               args.size() == callee_type->getNumParams();
            if (musttail_ok) {
                for (unsigned i = 0; i < caller_type->getNumParams() && musttail_ok; ++i) {
                    if (caller_type->getParamType(i) != callee_type->getParamType(i))
                        musttail_ok = false;
                }
            }

            // `musttail` is ILLEGAL when any argument points into the caller's stack
            // frame (an alloca): that frame is torn down before the callee runs. This is
            // what makes LLVM reject stdlib wrappers whose tail call forwards a freshly
            // built closure/capture slot (e.g. none?->all? passing (negate pred), or the
            // named-let capture-forwarding allocas assembled above). Plain data mutual
            // recursion (ping/pong, even?/odd?, state machines) passes tagged values by
            // value, so it is safe. When a pointer arg is present, fall through to an
            // ordinary (bounded) call rather than emit an illegal musttail.
            if (musttail_ok) {
                for (Value* a : args) {
                    if (a && a->getType()->isPointerTy()) { musttail_ok = false; break; }
                }
            }

            // R7RS proper tail calls REQUIRE constant stack for mutual recursion, so
            // this must be a REAL `musttail`: TCK_Tail is only a hint the backend may
            // ignore (that is why mutual recursion still overflowed the stack before this
            // fix). But `musttail` with an AGGREGATE (struct) return — which every Eshkol
            // function has (the by-value tagged value) — is only lowerable by some
            // backends. Verified with `llc -mtriple=… -filetype=obj` on LLVM 21:
            //   AArch64 (aarch64 / aarch64_be / arm64_32)  -> OK
            //   x86_64 / i386 / arm (32) / riscv64          -> "failed to perform tail
            //                                                   call elimination on a call
            //                                                   site marked musttail"
            // (scalar i64/i128 returns lower fine everywhere; it is the struct return the
            // x86/arm/riscv backends refuse). So on the AArch64 family we emit the real
            // musttail and get O(1)-stack mutual recursion.
            //
            // ESH-0171 UPDATE: elsewhere the site no longer degrades to a bounded
            // `tail` HINT. It takes the tail-transfer dispatcher, which returns
            // through the ordinary aggregate return and therefore never needs the
            // lowering those backends refuse. x86-64, arm32 and riscv64 now get
            // the same O(1) guarantee AArch64 gets, without the i128 internal ABI
            // ESH-0171 was opened for. That ABI is still the faster answer — a
            // transfer costs a record write plus a driver bounce per hop, where a
            // musttail costs a branch — but it is now a performance item, not a
            // correctness one.
            const llvm::Triple mod_triple = eshkolGetModuleTargetTriple(*module);
            const llvm::Triple::ArchType arch = mod_triple.getArch();
            // TEST HOOK. Setting ESHKOL_TAIL_TRANSFER_ONLY=1 makes an AArch64 host
            // lower mutual tail calls exactly as a non-AArch64 target does, so the
            // depth harness can MEASURE the non-AArch64 guarantee instead of
            // arguing it from the IR. It only ever moves a site from the musttail
            // lowering to the transfer lowering; both are O(1), so the flag cannot
            // manufacture a pass.
            static const bool force_transfer_only = [] {
                const char* e = std::getenv("ESHKOL_TAIL_TRANSFER_ONLY");
                return e && e[0] == '1';
            }();
            const bool aggregate_musttail_ok =
                !force_transfer_only &&
                (arch == llvm::Triple::aarch64 ||
                 arch == llvm::Triple::aarch64_be ||
                 arch == llvm::Triple::aarch64_32);

            // Both lowerings below require this function to end up with a driver,
            // so both are confined to the function the define is emitting. The
            // walker never offers a site from anywhere else; if that ever changed,
            // the site falls through to the ordinary bounded call rather than to
            // a musttail whose queued transfer nobody would run.
            const bool tail_lowering_allowed =
                tail_transfer_home_ && builder->GetInsertBlock() &&
                builder->GetInsertBlock()->getParent() == tail_transfer_home_;

            if (tail_lowering_allowed && musttail_ok && aggregate_musttail_ok) {
                // `musttail` targets the callee's BODY symbol, never its public
                // entry. A callee that contains transfer sites has a driver loop
                // in front of its body; musttail-ing into that driver would keep
                // its frame live for the remainder of the chain — one frame every
                // two hops, which is precisely the growth this mechanism removes.
                // finalizeTailTransferThunks() defines the symbol for callees that
                // turn out not to be split, as a musttail forward that costs
                // nothing. See splitFunctionForTailDriver().
                Function* target = getOrDeclareTailBody(callee);
                if (target) {
                    eshkol_debug("Mutual TCO: emitting musttail call to %s",
                                 target->getName().str().c_str());
                    CallInst* call = builder->CreateCall(target, args);
                    call->setTailCallKind(CallInst::TCK_MustTail);
                    builder->CreateRet(call);
                    // This function now needs a driver even though it queues no
                    // transfer of its own. `musttail` REPLACES this frame with the
                    // callee's body, and that body may queue a transfer; the flag
                    // it raises has to find a driver on the way out, and the
                    // nearest frame that can hold one is this function's public
                    // entry. Without this the pending transfer would ride out
                    // through an ordinary return and the caller would receive the
                    // placeholder value instead of the chain's real result — a
                    // silent wrong answer, found by taylor_models_runtime_smoke
                    // ("car: argument is not a pair") when interval-add
                    // musttail-ed into a split iv-make.
                    tail_transfer_emitted_ = true;
                    co_return UndefValue::get(tagged_value_type);
                }
            }

            // TAIL TRANSFER (ADR-0006 §3). The two shapes `musttail` refused now
            // take the dispatcher instead of an ordinary, stack-consuming call:
            //
            //   * DIFFERING ARITIES between the two procedures — the transfer
            //     record carries an argument vector and the callee's uniform
            //     entry supplies its own parameters from it, so the two
            //     signatures never have to agree;
            //   * NON-AArch64 TARGETS — the dispatcher returns through the
            //     ordinary aggregate return and never needs the
            //     aggregate-return musttail those backends refuse, which is the
            //     whole of ESH-0171 for the mutual-tail case.
            //
            // Two shapes are still NOT transferred, and each is loud rather than
            // wrong:
            //
            //   * a call whose arguments include a POINTER into this frame (a
            //     capture slot; in this tree, always an `extern` FFI
            //     declaration). The transfer copies argument VALUES into a
            //     record the driver owns, so a pointer to a dying alloca would
            //     be carried across the return that kills it — ADR-0006 §6
            //     principle 8. emitTailTransfer() declines those and the
            //     ordinary path below keeps its diagnostics.
            //   * anything under a `guard`, which the walker does not offer at
            //     all. Not a limitation of the dispatcher: R7RS 7.3 keeps the
            //     handler installed for the body's whole dynamic extent, so the
            //     call is not in a tail context and optimizing it changes which
            //     handler answers. See collectMutualTailCallSites()'s GUARD_OP
            //     note for the reference differential that established that.
            if (tail_lowering_allowed) {
                if (Value* transferred = emitTailTransfer(callee, args)) {
                    eshkol_debug("Mutual TCO: emitting tail transfer to %s", func_name.c_str());
                    co_return transferred;
                }
            }
        }

        // Verify arity before creating the call.
        //
        // ESH-0362: same fail-open arity class as the no-capture variadic site
        // above. This branch is where "too many arguments" landed: the excess
        // was silently RESIZED AWAY and the call emitted, so `(f a b c)` against
        // a two-parameter `f` dropped `c` with only a warning and ran. Padding
        // the other direction injected nulls into positions the callee will
        // dereference. Both are program errors; fail the compilation instead.
        // Found during FFI-boundary hardening.
        {
            FunctionType* ft = callee->getFunctionType();
            size_t expected = ft->getNumParams();
            size_t actual = args.size();
            if (actual != expected && !ft->isVarArg()) {
                eshkol_error_at(
                    eshkol::llvm_codegen_detail::sourceFilepath().empty() ? nullptr : eshkol::llvm_codegen_detail::sourceFilepath().c_str(),
                    current_source_line, current_source_column,
                    eshkol::llvm_codegen_detail::sourceText().empty() ? nullptr : eshkol::llvm_codegen_detail::sourceText().c_str(),
                    "Arity mismatch in general call to %s: expected %zu, got %zu",
                    callee->getName().str().c_str(), expected, actual);
                markFatalCodegenError();
                co_return nullptr;
            }
        }
        if (eshkol::llvm_compat::terminatorOrNull(builder->GetInsertBlock())) {
            co_return UndefValue::get(tagged_value_type);
        }
        Value* result = builder->CreateCall(callee, args);

        /* ── FFI return value packing ──
         * When an extern C function returns a raw type (i32, i64, f32, f64, ptr),
         * pack it into tagged_value so Eshkol builtins (=, >, <, display) work.
         * Without this, (= (extern-fn ...) 0) fails because = expects tagged_value.
         *
         * Only applies to extern functions — internal Eshkol functions already
         * return tagged_value. We detect externs by checking if the return type
         * differs from tagged_value_type. */
        Type* ret_type = result->getType();
        if (ret_type != tagged_value_type && !ret_type->isVoidTy()) {
            if (ret_type->isIntegerTy(32)) {
                /* i32 → sign-extend → pack as an exact integer. A C int
                 * (an errno, a status, a count) is an exact integer, so it
                 * is eqv?/equal? to the exact literal it is compared with. */
                Value* wide = builder->CreateSExt(result, int64_type);
                co_return packInt64ToTaggedValue(wide, true);
            } else if (ret_type->isIntegerTy(64)) {
                /* i64 stays as tagged int — used for opaque handles passed
                 * between extern calls, not typically compared with = > <. */
                co_return packInt64ToTaggedValue(result, true);
            } else if (ret_type->isFloatTy()) {
                /* f32 → FPExt to f64 → pack as tagged double */
                Value* ext = builder->CreateFPExt(result, double_type);
                co_return packDoubleToTaggedValue(ext);
            } else if (ret_type->isDoubleTy()) {
                co_return packDoubleToTaggedValue(result);
            } else if (ret_type->isPointerTy()) {
                /* ptr → PtrToInt → pack as tagged heap ptr */
                Value* as_int = builder->CreatePtrToInt(result, int64_type);
                co_return packPtrToTaggedValue(
                    builder->CreateIntToPtr(as_int, builder->getPtrTy()),
                    ESHKOL_VALUE_HEAP_PTR);
            }
        }

        co_return result;
    }



#endif // ESHKOL_LLVM_BACKEND_ENABLED
