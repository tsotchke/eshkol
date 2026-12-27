//
// Copyright (C) tsotchke
//
// SPDX-License-Identifier: MIT
//
// TypedValue AST lowering, tagged-value packing/unpacking, parameter cells,
// HoTT/low-level type helpers, and polymorphic arithmetic dispatch wrappers
// for EshkolLLVMCodeGen (extracted from llvm_codegen.cpp).
//

#include "llvm_codegen_tu_prelude.h"

#ifdef ESHKOL_LLVM_BACKEND_ENABLED

static bool isLambdaName(const std::string& name) {
    if (name.find("_lambda_") != std::string::npos) return true;
    return name.rfind("lambda_", 0) == 0;
}

TypedValue EshkolLLVMCodeGen::promoteInt64ToDouble(const TypedValue& int64_val) {
        if (!int64_val.isInt64()) return int64_val;
        
        Value* double_val = builder->CreateSIToFP(int64_val.llvm_value, double_type);
        return TypedValue(double_val, ESHKOL_VALUE_DOUBLE, false); // Promoted values are inexact
    }

std::pair<TypedValue, TypedValue> EshkolLLVMCodeGen::promoteToCommonType(const TypedValue& left, const TypedValue& right) {
        // Handle NULL types - treat as int64(0)
        if (left.isNull() && right.isNull()) {
            TypedValue zero_left(ConstantInt::get(int64_type, 0), ESHKOL_VALUE_INT64, true);
            TypedValue zero_right(ConstantInt::get(int64_type, 0), ESHKOL_VALUE_INT64, true);
            return {zero_left, zero_right};
        }
        if (left.isNull()) {
            TypedValue zero_left(ConstantInt::get(int64_type, 0), ESHKOL_VALUE_INT64, true);
            return {zero_left, right};
        }
        if (right.isNull()) {
            TypedValue zero_right(ConstantInt::get(int64_type, 0), ESHKOL_VALUE_INT64, true);
            return {left, zero_right};
        }
        
        // Both int64: no promotion needed
        if (left.isInt64() && right.isInt64()) {
            return {left, right};
        }
        
        // Both double: no promotion needed
        if (left.isDouble() && right.isDouble()) {
            return {left, right};
        }
        
        // Mixed types: promote to double
        if (left.isInt64() && right.isDouble()) {
            return {promoteInt64ToDouble(left), right};
        }
        
        if (left.isDouble() && right.isInt64()) {
            return {left, promoteInt64ToDouble(right)};
        }
        
        // Error case: unsupported type combination
        eshkol_error("Unsupported type combination in arithmetic: %d and %d", left.type, right.type);
        return {left, right};
    }

eshkol::hott::TypeId EshkolLLVMCodeGen::inferredHottType(const eshkol_ast_t* ast) const {
        if (ast && ast->inferred_hott_type != 0) {
            return eshkol::hott::TypeId::unpack(ast->inferred_hott_type);
        }
        return eshkol::hott::BuiltinTypes::Value;
    }

eshkol::hott::TypeId EshkolLLVMCodeGen::inferredElementTypeOf(const eshkol_ast_t* coll_ast) const {
        if (coll_ast && coll_ast->type == ESHKOL_OP &&
            coll_ast->operation.op == ESHKOL_CALL_OP &&
            coll_ast->operation.call_op.func &&
            coll_ast->operation.call_op.func->type == ESHKOL_VAR &&
            coll_ast->operation.call_op.func->variable.id) {
            std::string fn = coll_ast->operation.call_op.func->variable.id;
            if (fn == "list" || fn == "vector" || fn == "cons") {
                uint64_t n = coll_ast->operation.call_op.num_vars;
                uint64_t take = (fn == "cons" && n > 0) ? 1 : n;
                std::vector<eshkol::hott::TypeId> element_types;
                for (uint64_t i = 0; i < take; i++) {
                    element_types.push_back(
                        inferredHottType(&coll_ast->operation.call_op.variables[i]));
                }
                if (!element_types.empty()) {
                    return ctx_->hottTypes().inferListElementType(element_types);
                }
            }
        }
        return eshkol::hott::BuiltinTypes::Value;
    }

TypedValue EshkolLLVMCodeGen::codegenTypedAST(const eshkol_ast_t* ast) {
        return codegenTypedASTTask(ast).run();
    }

ContinuationTask<TypedValue> EshkolLLVMCodeGen::codegenTypedASTTask(const eshkol_ast_t* ast) {
        if (!ast || codegen_depth_exceeded_) co_return TypedValue();

        const bool new_depth_level = (ast != codegen_depth_ast_);
        const size_t pass_depth_budget = eshkol_reader_max_pass_depth();
        if (new_depth_level && pass_depth_budget != 0 &&
            codegen_ast_depth_ >= pass_depth_budget) {
            codegen_depth_exceeded_ = true;
            char message[320];
            eshkol_reader_depth_message("generating code for a nested expression",
                                        pass_depth_budget, message, sizeof(message));
            eshkol_error("expression nesting too deep: %s", message);
            markFatalCodegenError();
            co_return TypedValue();
        }
        struct ScopedTypedDepth {
            size_t& depth;
            const eshkol_ast_t*& current;
            const eshkol_ast_t* prev;
            bool counted;
            ScopedTypedDepth(size_t& d, const eshkol_ast_t*& c, const eshkol_ast_t* n, bool b)
                : depth(d), current(c), prev(c), counted(b) {
                if (counted) ++depth;
                current = n;
            }
            ~ScopedTypedDepth() {
                current = prev;
                if (counted) --depth;
            }
        } typed_depth_guard(codegen_ast_depth_, codegen_depth_ast_, ast, new_depth_level);
        
        switch (ast->type) {
            case ESHKOL_INT64:
                co_return TypedValue(
                    ConstantInt::get(int64_type, ast->int64_val),
                    ESHKOL_VALUE_INT64,
                    eshkol::hott::BuiltinTypes::Int64,  // HoTT type
                    true  // Integer literals are exact
                );

            case ESHKOL_DOUBLE:
                co_return TypedValue(
                    ConstantFP::get(double_type, ast->double_val),
                    ESHKOL_VALUE_DOUBLE,
                    eshkol::hott::BuiltinTypes::Float64,  // HoTT type
                    false  // Double literals are inexact
                );

            case ESHKOL_CHAR:
                co_return TypedValue(
                    ConstantInt::get(int64_type, ast->int64_val),
                    ESHKOL_VALUE_CHAR,
                    eshkol::hott::BuiltinTypes::Char,  // HoTT type
                    true  // Character literals are exact
                );

            case ESHKOL_BOOL:
                // Boolean literals #t and #f - return as i1 boolean with ESHKOL_VALUE_BOOL type
                // The i1 value will be extended to int64 when packed into a tagged_value
                co_return TypedValue(
                    ast->int64_val ? ConstantInt::getTrue(*context) : ConstantInt::getFalse(*context),
                    ESHKOL_VALUE_BOOL,
                    eshkol::hott::BuiltinTypes::Boolean,  // HoTT type
                    true  // Boolean literals are exact
                );

            case ESHKOL_OP: {
                // OALR FIX: Handle ownership operations by propagating type from inner expression
                if (ast->operation.op == ESHKOL_OWNED_OP && ast->operation.owned_op.value) {
                    // Evaluate once through the typed route, then apply the
                    // ownership effect to that already evaluated value.
                    TypedValue inner = (co_await codegenTypedASTTask(ast->operation.owned_op.value));
                    if (!inner.llvm_value) co_return TypedValue();
                    Value* tagged = typedValueToTaggedValue(inner);
                    Value* val = codegenOwnedValue(tagged);
                    if (!val) co_return TypedValue();
                    co_return TypedValue(val, inner.type, inner.hott_type,
                                         inner.is_exact);
                }
                const bool move_is_shadowed =
                    ast->operation.op == ESHKOL_MOVE_OP &&
                    (symbol_table.count("move") || global_symbol_table.count("move") ||
                     function_table.count("move") ||
                     (eshkol::llvm_codegen_detail::replModeEnabled() &&
                      (eshkol::llvm_codegen_detail::replFunctionAddresses().count("move") ||
                       eshkol::llvm_codegen_detail::replSymbolAddresses().count("move"))));
                if (ast->operation.op == ESHKOL_MOVE_OP && ast->operation.move_op.value && !move_is_shadowed) {
                    // (move expr) - keep the variable binding side effects while
                    // applying the wrapper to the typed value evaluated once.
                    const eshkol_ast_t* inner = ast->operation.move_op.value;

                    // For variables, check if they're stored in a tagged_value GlobalVariable
                    if (inner->type == ESHKOL_VAR && inner->variable.id) {
                        std::string var_name = inner->variable.id;
                        // The binding the name denotes here: the local scope
                        // first, then the module scope. Each table is searched
                        // with its own iterator and compared against its own
                        // end(); a name bound in neither yields no storage and
                        // takes the general route below, where the variable
                        // reference itself is resolved or reported.
                        Value* var_ptr = nullptr;
                        if (auto local_it = symbol_table.find(var_name);
                            local_it != symbol_table.end()) {
                            var_ptr = local_it->second;
                        } else if (auto global_it = global_symbol_table.find(var_name);
                                   global_it != global_symbol_table.end()) {
                            var_ptr = global_it->second;
                        }
                        if (var_ptr) {
                            if (GlobalVariable* gv = dyn_cast<GlobalVariable>(var_ptr)) {
                                // If stored as tagged_value, load it and return with preserved type
                                if (gv->getValueType() == tagged_value_type) {
                                    TypedValue inner_typed = (co_await codegenTypedASTTask(inner));
                                    if (!inner_typed.llvm_value) co_return TypedValue();
                                    Value* val = codegenMoveValue(&ast->operation,
                                        typedValueToTaggedValue(inner_typed));
                                    if (!val) co_return TypedValue();
                                    // Return the tagged_value directly - type info is inside
                                    // Use CONS_PTR so codegenVariableDefinition stores properly
                                    co_return TypedValue(val, ESHKOL_VALUE_HEAP_PTR, true);
                                }
                            }
                        }
                    }

                    // For other variables and expressions, preserve inferred
                    // type/exactness while applying move to one evaluation.
                    TypedValue inner_typed = (co_await codegenTypedASTTask(inner));
                    if (!inner_typed.llvm_value) co_return TypedValue();
                    Value* val = codegenMoveValue(&ast->operation,
                        typedValueToTaggedValue(inner_typed));
                    if (!val) co_return TypedValue();
                    co_return TypedValue(val, inner_typed.type,
                                         inner_typed.hott_type,
                                         inner_typed.is_exact);
                }
                if (ast->operation.op == ESHKOL_BORROW_OP && ast->operation.borrow_op.body) {
                    // (borrow val body...) - type is from last body expression
                    Value* val = (co_await codegenASTTask(ast));
                    if (!val) co_return TypedValue();
                    // Detect type from result
                    co_return detectValueType(val);
                }
                if (ast->operation.op == ESHKOL_SHARED_OP && ast->operation.shared_op.value) {
                    emitLanguageCoverage(ast);
                    // Evaluate once and apply shared ownership to that value.
                    TypedValue inner = (co_await codegenTypedASTTask(ast->operation.shared_op.value));
                    if (!inner.llvm_value) co_return TypedValue();
                    Value* val = codegenSharedValue(
                        typedValueToTaggedValue(inner));
                    if (!val) co_return TypedValue();
                    co_return TypedValue(val, inner.type, inner.hott_type,
                                         inner.is_exact);
                }

                // GRADIENT FIX: Handle LAMBDA_OP specially to preserve CLOSURE_PTR type
                // This is critical for (define f (lambda ...)) inside functions to work with gradient
                if (ast->operation.op == ESHKOL_LAMBDA_OP) {
                    Value* val = (co_await codegenASTTask(ast));
                    if (!val) co_return TypedValue();
                    // Lambda returns a closure (even with 0 captures for S-expression support)
                    co_return TypedValue(val, ESHKOL_VALUE_CALLABLE, true);
                }

                // Check if this is an operation that returns a typed pointer
                if (ast->operation.op == ESHKOL_CALL_OP && ast->operation.call_op.func &&
                    ast->operation.call_op.func->type == ESHKOL_VAR && ast->operation.call_op.func->variable.id) {
                    std::string func_name = ast->operation.call_op.func->variable.id;

                    // Freestanding machine-integer operators keep their
                    // width and signedness as the result's HoTT type.
                    if (const char* machine_op = freestandingMachineIntegerCall(func_name)) {
                        co_return (co_await codegenMachineIntegerOpTask(
                            &ast->operation, machine_op, func_name.c_str()));
                    }

                    // HoTT TYPE TRACKING: Look up return type for builtin functions
                    eshkol::hott::TypeId return_hott_type = eshkol::hott::BuiltinTypes::Value;
                    auto return_type_it = function_return_types.find(func_name);
                    if (return_type_it != function_return_types.end()) {
                        return_hott_type = return_type_it->second;
                    }

                    // Operations that return cons pointers (or null for empty list)
                    // HoTT PARAMETERIZED TYPES: Track element types for List<T>
                    if (func_name == "list") {
                        // Infer element type from list arguments.
                        // SINGLE-EVAL FIX (ESH-0098): read pre-computed types, do NOT
                        // re-generate operands here (codegenAST below builds them once).
                        std::vector<eshkol::hott::TypeId> element_types;
                        for (uint64_t i = 0; i < ast->operation.call_op.num_vars; i++) {
                            element_types.push_back(
                                inferredHottType(&ast->operation.call_op.variables[i]));
                        }
                        eshkol::hott::TypeId elem_type = ctx_->hottTypes().inferListElementType(element_types);
                        auto list_type = ctx_->hottTypes().makeListType(elem_type);

                        Value* val = (co_await codegenASTTask(ast));
                        if (!val) co_return TypedValue();
                        if (ConstantInt* ci = dyn_cast<ConstantInt>(val)) {
                            if (ci->isZero()) {
                                co_return TypedValue(val, ESHKOL_VALUE_NULL,
                                                 eshkol::hott::BuiltinTypes::Null, true);
                            }
                        }
                        co_return TypedValue(val, ESHKOL_VALUE_HEAP_PTR,
                                         eshkol::hott::BuiltinTypes::List, list_type, true);
                    }

                    if (func_name == "cons") {
                        // For cons, first arg determines element type.
                        // SINGLE-EVAL FIX (ESH-0098): read pre-computed type, do NOT
                        // re-generate the operand here (codegenAST below builds it once).
                        eshkol::hott::TypeId elem_type = eshkol::hott::BuiltinTypes::Value;
                        if (ast->operation.call_op.num_vars > 0) {
                            elem_type = inferredHottType(&ast->operation.call_op.variables[0]);
                        }
                        auto list_type = ctx_->hottTypes().makeListType(elem_type);

                        Value* val = (co_await codegenASTTask(ast));
                        if (!val) co_return TypedValue();
                        if (ConstantInt* ci = dyn_cast<ConstantInt>(val)) {
                            if (ci->isZero()) {
                                co_return TypedValue(val, ESHKOL_VALUE_NULL,
                                                 eshkol::hott::BuiltinTypes::Null, true);
                            }
                        }
                        co_return TypedValue(val, ESHKOL_VALUE_HEAP_PTR,
                                         eshkol::hott::BuiltinTypes::List, list_type, true);
                    }

                    if (func_name == "cdr") {
                        // Preserve element type from the input list.
                        // SINGLE-EVAL FIX (ESH-0098): recover element type without
                        // re-generating the list operand (codegenAST builds it once).
                        eshkol::hott::TypeId elem_type = eshkol::hott::BuiltinTypes::Value;
                        if (ast->operation.call_op.num_vars > 0) {
                            elem_type = inferredElementTypeOf(&ast->operation.call_op.variables[0]);
                        }
                        auto list_type = ctx_->hottTypes().makeListType(elem_type);

                        Value* val = (co_await codegenASTTask(ast));
                        if (!val) co_return TypedValue();
                        if (ConstantInt* ci = dyn_cast<ConstantInt>(val)) {
                            if (ci->isZero()) {
                                co_return TypedValue(val, ESHKOL_VALUE_NULL,
                                                 eshkol::hott::BuiltinTypes::Null, true);
                            }
                        }
                        co_return TypedValue(val, ESHKOL_VALUE_HEAP_PTR,
                                         eshkol::hott::BuiltinTypes::List, list_type, true);
                    }

                    if (func_name == "car") {
                        // car returns the element type from the list.
                        // SINGLE-EVAL FIX (ESH-0098): recover element type without
                        // re-generating the list operand (codegenAST builds it once).
                        eshkol::hott::TypeId elem_type = eshkol::hott::BuiltinTypes::Value;
                        if (ast->operation.call_op.num_vars > 0) {
                            elem_type = inferredElementTypeOf(&ast->operation.call_op.variables[0]);
                        }
                        Value* val = (co_await codegenASTTask(ast));
                        if (!val) co_return TypedValue();
                        // Return the element type (could be any type)
                        // For unknown element type, default to tagged_value type
                        eshkol_value_type_t runtime_type = static_cast<eshkol_value_type_t>(ctx_->hottTypes().toRuntimeType(elem_type));
                        co_return TypedValue(val, runtime_type, elem_type, true);
                    }

                    // Operations that return scheme vector pointers
                    // HoTT PARAMETERIZED TYPES: Track element types for Vector<T>
                    if (func_name == "vector") {
                        // Infer element type from vector arguments.
                        // SINGLE-EVAL FIX (ESH-0098): read pre-computed types, do NOT
                        // re-generate operands here (codegenAST below builds them once).
                        std::vector<eshkol::hott::TypeId> element_types;
                        for (uint64_t i = 0; i < ast->operation.call_op.num_vars; i++) {
                            element_types.push_back(
                                inferredHottType(&ast->operation.call_op.variables[i]));
                        }
                        eshkol::hott::TypeId elem_type = ctx_->hottTypes().inferListElementType(element_types);
                        auto vec_type = ctx_->hottTypes().makeVectorType(elem_type);

                        Value* val = (co_await codegenASTTask(ast));
                        if (!val) co_return TypedValue();
                        co_return TypedValue(val, ESHKOL_VALUE_HEAP_PTR,
                                         eshkol::hott::BuiltinTypes::Vector, vec_type, true);
                    }

                    if (func_name == "make-vector") {
                        Value* val = (co_await codegenASTTask(ast));
                        if (!val) co_return TypedValue();
                        co_return TypedValue(val, ESHKOL_VALUE_HEAP_PTR,
                                         eshkol::hott::BuiltinTypes::Vector, true);
                    }

                    if (func_name == "vector-ref") {
                        // vector-ref returns the element type from the vector.
                        // SINGLE-EVAL FIX (ESH-0098): recover element type without
                        // re-generating the vector operand (codegenAST builds it once).
                        eshkol::hott::TypeId elem_type = eshkol::hott::BuiltinTypes::Value;
                        if (ast->operation.call_op.num_vars > 0) {
                            elem_type = inferredElementTypeOf(&ast->operation.call_op.variables[0]);
                        }
                        Value* val = (co_await codegenASTTask(ast));
                        if (!val) co_return TypedValue();
                        eshkol_value_type_t runtime_type = static_cast<eshkol_value_type_t>(ctx_->hottTypes().toRuntimeType(elem_type));
                        co_return TypedValue(val, runtime_type, elem_type, true);
                    }

                    // Operations that return tensor pointers
                    if (func_name == "gradient" || func_name == "jacobian") {
                        Value* val = (co_await codegenASTTask(ast));
                        if (!val) co_return TypedValue();
                        co_return TypedValue(val, ESHKOL_VALUE_HEAP_PTR,
                                         eshkol::hott::BuiltinTypes::Tensor, true);
                    }

                    // Comparison functions return Boolean
                    if (func_name == "<" || func_name == ">" || func_name == "<=" ||
                        func_name == ">=" || func_name == "=" || func_name == "null?" ||
                        func_name == "pair?" || func_name == "list?" || func_name == "number?" ||
                        func_name == "zero?" || func_name == "positive?" || func_name == "negative?" ||
                        func_name == "even?" || func_name == "odd?" || func_name == "eq?" || func_name == "equal?" ||
                        func_name == "nan?" || func_name == "infinite?" || func_name == "finite?") {
                        Value* val = (co_await codegenASTTask(ast));
                        if (!val) co_return TypedValue();
                        co_return TypedValue(val, ESHKOL_VALUE_BOOL,
                                         eshkol::hott::BuiltinTypes::Boolean, true);
                    }

                    // Math functions return Float64
                    if (func_name == "sin" || func_name == "cos" || func_name == "tan" ||
                        func_name == "exp" || func_name == "log" || func_name == "sqrt" ||
                        func_name == "fabs") {
                        Value* val = (co_await codegenASTTask(ast));
                        if (!val) co_return TypedValue();
                        co_return TypedValue(val, ESHKOL_VALUE_DOUBLE,
                                         eshkol::hott::BuiltinTypes::Float64, false);
                    }

                    // Length returns Int64
                    if (func_name == "length" || func_name == "vector-length") {
                        Value* val = (co_await codegenASTTask(ast));
                        if (!val) co_return TypedValue();
                        co_return TypedValue(val, ESHKOL_VALUE_INT64,
                                         eshkol::hott::BuiltinTypes::Int64, true);
                    }

                    // Low-level pointer conversions
                    if (func_name == "compiler-fence" || func_name == "memory-fence") {
                        Value* val = (co_await codegenASTTask(ast));
                        if (!val) co_return TypedValue();
                        co_return TypedValue(val, ESHKOL_VALUE_NULL,
                                         eshkol::hott::BuiltinTypes::Null, true);
                    }
                    if (func_name == "volatile-load") {
                        if (ast->operation.call_op.num_vars < 1) {
                            co_return TypedValue();
                        }

                        auto type_info = resolveMemoryAccessTypeInfo(
                            &ast->operation.call_op.variables[0], "volatile-load");
                        Value* val = (co_await codegenASTTask(ast));
                        if (!val || !type_info) co_return TypedValue();
                        co_return makeLowLevelTypedValue(val, *type_info);
                    }
                    if (func_name == "volatile-store!") {
                        Value* val = (co_await codegenASTTask(ast));
                        if (!val) co_return TypedValue();
                        co_return TypedValue(val, ESHKOL_VALUE_NULL,
                                         eshkol::hott::BuiltinTypes::Null, true);
                    }
                    if (func_name == "atomic-load") {
                        if (ast->operation.call_op.num_vars < 1) {
                            co_return TypedValue();
                        }

                        auto type_info = resolveMemoryAccessTypeInfo(
                            &ast->operation.call_op.variables[0], "atomic-load");
                        Value* val = (co_await codegenASTTask(ast));
                        if (!val || !type_info) co_return TypedValue();
                        co_return makeLowLevelTypedValue(val, *type_info);
                    }
                    if (func_name == "atomic-store!") {
                        Value* val = (co_await codegenASTTask(ast));
                        if (!val) co_return TypedValue();
                        co_return TypedValue(val, ESHKOL_VALUE_NULL,
                                         eshkol::hott::BuiltinTypes::Null, true);
                    }
                    if (func_name == "atomic-exchange!" ||
                        func_name == "atomic-compare-exchange!" ||
                        func_name == "atomic-fetch-add!" ||
                        func_name == "atomic-fetch-sub!" ||
                        func_name == "atomic-fetch-and!" ||
                        func_name == "atomic-fetch-or!" ||
                        func_name == "atomic-fetch-xor!") {
                        if (ast->operation.call_op.num_vars < 1) {
                            co_return TypedValue();
                        }

                        auto type_info = resolveMemoryAccessTypeInfo(
                            &ast->operation.call_op.variables[0], func_name.c_str());
                        Value* val = (co_await codegenASTTask(ast));
                        if (!val || !type_info) co_return TypedValue();
                        co_return makeLowLevelTypedValue(val, *type_info);
                    }
                    if (func_name == "target-intrinsic") {
                        auto intrinsic_info = resolveTargetIntrinsicCall(
                            &ast->operation, "target-intrinsic");
                        if (!intrinsic_info) {
                            co_return TypedValue();
                        }

                        Value* val = (co_await codegenASTTask(ast));
                        if (!val) co_return TypedValue();
                        co_return makeLowLevelTypedValue(val, intrinsic_info->return_type);
                    }
                    if (func_name == "unsafe-asm") {
                        auto asm_info = resolveUnsafeAsmCall(
                            &ast->operation, "unsafe-asm");
                        if (!asm_info) {
                            co_return TypedValue();
                        }

                        Value* val = (co_await codegenASTTask(ast));
                        if (!val) co_return TypedValue();
                        co_return makeLowLevelTypedValue(val, asm_info->return_type);
                    }
                    if (func_name == "sizeof" || func_name == "alignof" ||
                        func_name == "offsetof" || func_name == "bit-offset") {
                        Value* val = (co_await codegenASTTask(ast));
                        if (!val) co_return TypedValue();
                        co_return TypedValue(val, ESHKOL_VALUE_INT64,
                                         eshkol::hott::BuiltinTypes::USize, true);
                    }
                    if (func_name == "field-addr") {
                        Value* val = (co_await codegenASTTask(ast));
                        if (!val) co_return TypedValue();
                        co_return TypedValue(val, ESHKOL_VALUE_HEAP_PTR,
                                         eshkol::hott::BuiltinTypes::Pointer, true);
                    }
                    if (func_name == "field-ref" || func_name == "volatile-field-ref") {
                        if (ast->operation.call_op.num_vars < 3) {
                            co_return TypedValue();
                        }
                        const HardwareLayoutDef* layout = nullptr;
                        const HardwareLayoutField* field = lookupLayoutField(
                            &ast->operation.call_op.variables[0],
                            &ast->operation.call_op.variables[2],
                            &layout, func_name.c_str());
                        Value* val = (co_await codegenASTTask(ast));
                        if (!val || !field) co_return TypedValue();
                        co_return makeLowLevelTypedValue(val, field->scalar_info);
                    }
                    if (func_name == "addr-of") {
                        // SINGLE-EVAL FIX (ESH-0098): recover pointee type without
                        // re-generating the operand (codegenAST builds it once).
                        eshkol::hott::TypeId pointee_type = eshkol::hott::BuiltinTypes::Value;
                        if (ast->operation.call_op.num_vars == 1) {
                            pointee_type = inferredHottType(&ast->operation.call_op.variables[0]);
                        }
                        auto ptr_type_info = ctx_->hottTypes().makePointerType(pointee_type);

                        Value* val = (co_await codegenASTTask(ast));
                        if (!val) co_return TypedValue();
                        co_return TypedValue(val, ESHKOL_VALUE_HEAP_PTR,
                                         eshkol::hott::BuiltinTypes::Pointer, ptr_type_info, true);
                    }
                    if (func_name == "null-ptr") {
                        Value* val = (co_await codegenASTTask(ast));
                        if (!val) co_return TypedValue();
                        co_return TypedValue(val, ESHKOL_VALUE_HEAP_PTR,
                                         eshkol::hott::BuiltinTypes::Pointer, true);
                    }
                    if (func_name == "ptr->usize") {
                        Value* val = (co_await codegenASTTask(ast));
                        if (!val) co_return TypedValue();
                        co_return TypedValue(val, ESHKOL_VALUE_INT64,
                                         eshkol::hott::BuiltinTypes::USize, true);
                    }
                    if (func_name == "usize->ptr") {
                        Value* val = (co_await codegenASTTask(ast));
                        if (!val) co_return TypedValue();
                        co_return TypedValue(val, ESHKOL_VALUE_HEAP_PTR,
                                         eshkol::hott::BuiltinTypes::Pointer, true);
                    }
                    if (func_name == "ptr-add") {
                        Value* val = (co_await codegenASTTask(ast));
                        if (!val) co_return TypedValue();
                        co_return TypedValue(val, ESHKOL_VALUE_HEAP_PTR,
                                         eshkol::hott::BuiltinTypes::Pointer, true);
                    }

                    // CLOSURE FIX: Check if callee returns a lambda
                    // Case 1: Lambda calling lambda (make-adder pattern)
                    auto callee_it = global_symbol_table.find(func_name + "_func");
                    if (callee_it != global_symbol_table.end() && callee_it->second &&
                        isa<Function>(callee_it->second) &&
                        !isShadowedByLocalRuntimeBinding(func_name)) {
                        Function* callee_func = cast<Function>(callee_it->second);
                        if (callee_func) {
                            std::string callee_lambda_name = callee_func->getName().str();
                            if (isLambdaName(callee_lambda_name)) {
                                // This callee is a lambda - check if it returns another lambda
                                // by looking for lambda_N+1 in function_table
                                std::string num_str = callee_lambda_name.substr(7);
                                try {
                                    int callee_num = std::stoi(num_str);
                                    std::string inner_lambda_name = "lambda_" + std::to_string(callee_num + 1);
                                    if (function_table.find(inner_lambda_name) != function_table.end()) {
                                        // Callee returns a lambda - mark the result appropriately
                                        Value* val = (co_await codegenASTTask(ast));
                                        if (!val) co_return TypedValue();
                                        co_return TypedValue(val, ESHKOL_VALUE_CALLABLE, true);
                                    }
                                } catch (...) {}
                            }
                        }
                    }

                    // Case 2: Named function that is registered as returning a lambda
                    auto lambda_it = functions_returning_lambda.find(func_name);
                    if (lambda_it != functions_returning_lambda.end()) {
                        std::string lambda_name = lambda_it->second;
                        // Check if the lambda has captures (making it a closure)
                        auto captures_it = nested_function_captures.find(lambda_name);
                        bool has_captures = (captures_it != nested_function_captures.end() && !captures_it->second.empty());

                        eshkol_debug("Function %s returns lambda %s (has_captures=%d)",
                                    func_name.c_str(), lambda_name.c_str(), has_captures);
                        Value* val = (co_await codegenASTTask(ast));
                        if (!val) co_return TypedValue();

                        // Return CLOSURE_PTR if the lambda has captures, LAMBDA_SEXPR otherwise
                        co_return TypedValue(val, has_captures ? ESHKOL_VALUE_CALLABLE : ESHKOL_VALUE_CALLABLE, true);
                    }

                    // Case 3: Named function that contains a nested lambda (e.g., make-adder)
                    // Check if any lambda was created inside this function
                    auto func_it = function_table.find(func_name);
                    if (func_it != function_table.end()) {
                        // Look for lambdas or nested functions associated with this function
                        for (auto& entry : function_table) {
                            // Check for nested functions: func_name_nested_N
                            if (entry.first.find(func_name + "_nested_") == 0) {
                                Value* val = (co_await codegenASTTask(ast));
                                if (!val) co_return TypedValue();
                                co_return TypedValue(val, ESHKOL_VALUE_CALLABLE, true);
                            }
                        }
                    }
                }

                // Fall through to default handling for other operations
                [[fallthrough]];
            }

            case ESHKOL_VAR:
            default: {
                // For variables and operations, generate LLVM value and detect type
                Value* val = (co_await codegenASTTask(ast));
                if (eshkol::llvm_compat::terminatorOrNull(builder->GetInsertBlock())) {
                    co_return TypedValue(UndefValue::get(tagged_value_type),
                                      ESHKOL_VALUE_NULL,
                                      eshkol::hott::BuiltinTypes::Null,
                                      true);
                }
                if (!val) co_return TypedValue();

                // HoTT TYPE TRACKING: Look up compile-time type for variables
                eshkol::hott::TypeId hott_type = eshkol::hott::BuiltinTypes::Value;  // Default to unknown
                std::optional<eshkol::hott::ParameterizedType> param_type = std::nullopt;
                if (ast->type == ESHKOL_VAR && ast->variable.id) {
                    std::string var_name = ast->variable.id;

                    // Look up HoTT type from symbol tables
                    auto hott_it = symbol_hott_types.find(var_name);
                    if (hott_it != symbol_hott_types.end()) {
                        hott_type = hott_it->second;
                    } else {
                        auto global_hott_it = global_symbol_hott_types.find(var_name);
                        if (global_hott_it != global_symbol_hott_types.end()) {
                            hott_type = global_hott_it->second;
                        }
                    }

                    // Look up parameterized type (List<T>, Vector<T>) from symbol tables
                    auto param_it = symbol_param_types.find(var_name);
                    if (param_it != symbol_param_types.end()) {
                        param_type = param_it->second;
                    } else {
                        auto global_param_it = global_symbol_param_types.find(var_name);
                        if (global_param_it != global_symbol_param_types.end()) {
                            param_type = global_param_it->second;
                        }
                    }

                    // HOMOICONIC FIX: Check if this is a lambda variable by looking for _func entry
                    std::string func_key = var_name + "_func";
                    bool found_in_symbol_table = (symbol_table.find(func_key) != symbol_table.end());
                    bool found_in_global = (global_symbol_table.find(func_key) != global_symbol_table.end());
                    if ((found_in_symbol_table || found_in_global) &&
                        !isShadowedByLocalRuntimeBinding(var_name)) {
                        // This variable is a lambda - return with LAMBDA_SEXPR type
                        co_return TypedValue(val, ESHKOL_VALUE_CALLABLE,
                                         eshkol::hott::BuiltinTypes::Function, true);
                    }
                }

                // Detect type from LLVM Value type
                Type* llvm_type = val->getType();

                // Special handling for tagged_value: extract raw value based on HoTT type
                // This is critical for operations like string-ref that need raw integer indices
                if (llvm_type == tagged_value_type) {
                    // Use HoTT type from symbol table to determine how to extract value
                    using namespace eshkol::hott;

                    // For immediate integer-like types, extract raw integer.
                    if (isImmediateIntegerHottType(hott_type)) {
                        // Extract raw int64 from tagged value
                        Value* raw_int = unpackInt64FromTaggedValue(val);
                        if (param_type.has_value()) {
                            co_return TypedValue(raw_int, ESHKOL_VALUE_INT64, hott_type, *param_type, true);
                        }
                        co_return TypedValue(raw_int, ESHKOL_VALUE_INT64, hott_type, true);
                    }

                    // For Float64 types, extract raw double
                    if (hott_type == BuiltinTypes::Float64 || hott_type == BuiltinTypes::Real) {
                        Value* raw_double = unpackDoubleFromTaggedValue(val);
                        co_return TypedValue(raw_double, ESHKOL_VALUE_DOUBLE, hott_type, false);
                    }

                    // For Boolean types, extract raw boolean
                    if (hott_type == BuiltinTypes::Boolean) {
                        Value* raw_int = unpackInt64FromTaggedValue(val);
                        Value* raw_bool = builder->CreateTrunc(raw_int, int1_type);
                        co_return TypedValue(raw_bool, ESHKOL_VALUE_BOOL, hott_type, true);
                    }

                    if (hott_type == BuiltinTypes::Pointer) {
                        Value* raw_int = unpackInt64FromTaggedValue(val);
                        Value* raw_ptr = builder->CreateIntToPtr(
                            toIntPtr(raw_int), cast<PointerType>(ptr_type), "ptr_unbox");
                        co_return TypedValue(raw_ptr, ESHKOL_VALUE_HEAP_PTR, hott_type, true);
                    }

                    // For unknown types, return tagged value as-is
                    // Callers that need raw values must handle extraction themselves
                    if (param_type.has_value()) {
                        co_return TypedValue(val, ESHKOL_VALUE_INT64, hott_type, *param_type, true);
                    }
                    co_return TypedValue(val, ESHKOL_VALUE_INT64, hott_type, true);
                } else if (llvm_type->isIntegerTy(64)) {
                    // Use tracked HoTT type if known, otherwise Int64
                    if (hott_type == eshkol::hott::BuiltinTypes::Value) {
                        hott_type = eshkol::hott::BuiltinTypes::Int64;
                    }
                    if (param_type.has_value()) {
                        co_return TypedValue(val, ESHKOL_VALUE_INT64, hott_type, *param_type, true);
                    }
                    co_return TypedValue(val, ESHKOL_VALUE_INT64, hott_type, true);
                } else if (llvm_type->isDoubleTy()) {
                    if (hott_type == eshkol::hott::BuiltinTypes::Value) {
                        hott_type = eshkol::hott::BuiltinTypes::Float64;
                    }
                    co_return TypedValue(val, ESHKOL_VALUE_DOUBLE, hott_type, false);
                } else if (llvm_type->isPointerTy()) {
                    if (hott_type == eshkol::hott::BuiltinTypes::Pointer) {
                        co_return TypedValue(val, ESHKOL_VALUE_HEAP_PTR, hott_type, true);
                    }
                    // HOMOICONIC FIX: Handle Function* (lambdas) properly
                    if (isa<Function>(val)) {
                        Value* as_int = builder->CreatePtrToInt(val, int64_type);
                        co_return TypedValue(as_int, ESHKOL_VALUE_CALLABLE,
                                         eshkol::hott::BuiltinTypes::Function, true);
                    }
                    // Other pointer types - convert to CONS_PTR
                    Value* as_int = builder->CreatePtrToInt(val, int64_type);
                    if (hott_type == eshkol::hott::BuiltinTypes::Value) {
                        hott_type = eshkol::hott::BuiltinTypes::List;
                    }
                    // Include parameterized type if available
                    if (param_type.has_value()) {
                        co_return TypedValue(as_int, ESHKOL_VALUE_HEAP_PTR, hott_type, *param_type, true);
                    }
                    co_return TypedValue(as_int, ESHKOL_VALUE_HEAP_PTR, hott_type, true);
                } else {
                    // Non-numeric type (unknown)
                    co_return TypedValue(val, ESHKOL_VALUE_NULL, hott_type, true);
                }
            }
        }
    }

void EshkolLLVMCodeGen::pushFunctionContext() {
        FunctionContext ctx;
        function_contexts.push(ctx);
        eshkol_debug("Pushed function context (depth: %zu)", function_contexts.size());
    }

void EshkolLLVMCodeGen::popFunctionContext() {
        if (function_contexts.empty()) {
            eshkol_warn("Attempted to pop function context with no active context");
            return;
        }
        
        FunctionContext& ctx = function_contexts.top();
        
        // Clean up functions created in this context if needed
        for (const std::string& func_name : ctx.created_functions) {
            eshkol_debug("Context cleanup: function %s", func_name.c_str());
            // Note: Don't actually erase from function_table as functions may be reused
            // Just track for debugging purposes
        }
        
        function_contexts.pop();
        eshkol_debug("Popped function context (depth: %zu)", function_contexts.size());
    }

void EshkolLLVMCodeGen::registerContextFunction(const std::string& name, Function* func) {
        if (!function_contexts.empty()) {
            function_contexts.top().created_functions.push_back(name);
        }
        function_table[name] = func;

        // Only top-level externally visible REPL functions need cross-module
        // forward-ref slots. Local helper functions (for example builtin_* wrappers
        // on Windows) are resolved within the same module and cannot be looked up
        // by name after JIT insertion.
        if (eshkol::llvm_codegen_detail::replModeEnabled() && !func->hasLocalLinkage()) {
            std::string global_ptr_name = "__repl_fwd_" + name;
            Type* func_ptr_type = ptr_type;

            // Create or update the global function pointer
            GlobalVariable* func_ptr_global = module->getGlobalVariable(global_ptr_name);
            if (!func_ptr_global) {
                // Create new global with the function pointer as initializer
                // Use WeakODRLinkage to allow duplicate definitions across REPL modules
                func_ptr_global = new GlobalVariable(
                    *module,
                    func_ptr_type,
                    false,  // not constant
                    GlobalValue::WeakODRLinkage,
                    func,   // initialize with function pointer
                    global_ptr_name
                );
            }
            eshkol_debug("REPL: Created forward reference pointer %s for function %s",
                        global_ptr_name.c_str(), name.c_str());
        }
    }

Function* EshkolLLVMCodeGen::resolveFunctionByLogicalName(const std::string& name) {
        auto it = function_table.find(name);
        if (it != function_table.end() && it->second) {
            return it->second;
        }
        return module->getFunction(name);
    }

Value* EshkolLLVMCodeGen::codegenArenaConsCell(Value* car_val, Value* cdr_val) {
        Value* arena_ptr = getArenaPtr();
        if (!arena_ptr) {
            eshkol_error("Arena not initialized for cons cell allocation");
            return nullptr;
        }
        
        // Allocate cons cell using arena
        Value* cons_ptr = builder->CreateCall(getArenaAllocateConsCellFunc(), {arena_ptr});
        ctx_->emitConstructorAllocationCheck(cons_ptr);
        
        // Store car value - arena_cons_cell_t has car at offset 0
        Value* car_ptr = builder->CreateStructGEP(
            StructType::get(int64_type, int64_type), 
            cons_ptr, 0
        );
        builder->CreateStore(car_val, car_ptr);
        
        // Store cdr value - arena_cons_cell_t has cdr at offset 1
        Value* cdr_ptr = builder->CreateStructGEP(
            StructType::get(int64_type, int64_type), 
            cons_ptr, 1
        );
        builder->CreateStore(cdr_val, cdr_ptr);
        
        // Return pointer to cons cell as int64
        return builder->CreatePtrToInt(cons_ptr, int64_type);
    }

Value* EshkolLLVMCodeGen::codegenTaggedArenaConsCell(const TypedValue& car_val, const TypedValue& cdr_val) {
        Value* result = codegenTaggedArenaConsCellCopying(typedValueToTaggedValue(car_val),
                                                          typedValueToTaggedValue(cdr_val));
        eshkol_debug("Created tagged cons cell (Phase 3B): car_type=%d, cdr_type=%d", car_val.type, cdr_val.type);
        return result;
    }

Value* EshkolLLVMCodeGen::codegenTaggedArenaConsCellCopying(Value* car_tagged, Value* cdr_tagged) {
        Value* arena_ptr = getArenaPtr();
        if (!arena_ptr) {
            eshkol_error("Arena not initialized for tagged cons cell allocation");
            return nullptr;
        }

        // Allocate tagged cons cell with object header (consolidated pointer format)
        Value* cons_ptr = builder->CreateCall(getArenaAllocateConsWithHeaderFunc(), {arena_ptr});
        ctx_->emitConstructorAllocationCheck(cons_ptr);

        // Store COMPLETE tagged_value structs directly using Phase 3B helpers!
        Value* is_car = ConstantInt::get(int1_type, 0);
        Value* is_cdr = ConstantInt::get(int1_type, 1);
        
        // Phase 3B FIX: Create allocas at function entry to ensure dominance
        IRBuilderBase::InsertPoint saved_ip = builder->saveIP();
        Function* func = builder->GetInsertBlock()->getParent();
        if (func && !func->empty()) {
            BasicBlock& entry = func->getEntryBlock();
            builder->SetInsertPoint(&entry, entry.begin());
        }
        
        // Create pointers to tagged values for passing by reference
        Value* car_ptr = builder->CreateAlloca(tagged_value_type, nullptr, "car_tagged_ptr");
        Value* cdr_ptr = builder->CreateAlloca(tagged_value_type, nullptr, "cdr_tagged_ptr");
        
        // Restore insertion point for stores and calls
        builder->restoreIP(saved_ip);
        
        builder->CreateStore(car_tagged, car_ptr);
        builder->CreateStore(cdr_tagged, cdr_ptr);
        
        // Direct struct copy - this is the key optimization of Phase 3B!
        builder->CreateCall(getTaggedConsSetTaggedValueFunc(), {cons_ptr, is_car, car_ptr});
        builder->CreateCall(getTaggedConsSetTaggedValueFunc(), {cons_ptr, is_cdr, cdr_ptr});

        // Return pointer to cons cell as int64
        return builder->CreatePtrToInt(cons_ptr, int64_type);
    }
Value* EshkolLLVMCodeGen::codegenTaggedArenaConsCellFromTaggedValue(Value* car_tagged, Value* cdr_tagged) {
        if (!car_tagged || !cdr_tagged ||
            car_tagged->getType() != tagged_value_type ||
            cdr_tagged->getType() != tagged_value_type) {
            eshkol_error("cons cell construction requires two tagged values");
            return nullptr;
        }

        if (eshkol::llvm_codegen_detail::outliningMetadataCons()) {
            const char* name = "__eshkol_metadata_cons";
            auto* helper_type = FunctionType::get(int64_type,
                {tagged_value_type, tagged_value_type}, false);
            // A source procedure can legitimately have the helper's spelling.
            // Cache its compiler identity in module metadata, independently of
            // the user-visible symbol namespace. LLVM uniquifies its name.
            auto* helper_cache = module->getOrInsertNamedMetadata("eshkol.metadata.cons");
            Function* helper = nullptr;
            for (auto* entry : helper_cache->operands()) {
                if (entry->getNumOperands() != 1) continue;
                auto* value = dyn_cast<ValueAsMetadata>(entry->getOperand(0));
                auto* candidate = value ? dyn_cast<Function>(value->getValue()) : nullptr;
                if (candidate && candidate->getParent() == module.get() &&
                    candidate->getFunctionType() == helper_type &&
                    candidate->hasFnAttribute("eshkol.metadata.cons") &&
                    !candidate->isDeclaration()) {
                    helper = candidate;
                    break;
                }
            }
            if (!helper) {
                helper = Function::Create(helper_type, Function::InternalLinkage,
                                          name, module.get());
                helper->addFnAttr(Attribute::NoInline);
                helper->addFnAttr("eshkol.metadata.cons");
                auto saved_ip = builder->saveIP();
                auto saved_loc = builder->getCurrentDebugLocation();
                Function* saved_function = current_function;
                builder->SetInsertPoint(BasicBlock::Create(*context, "entry", helper));
                builder->SetCurrentDebugLocation(DebugLoc());
                current_function = helper;
                Value* cell = builder->CreateCall(getArenaAllocateConsWithHeaderFunc(),
                                                {getArenaPtr()});
                ctx_->emitConstructorAllocationCheck(cell);
                tagged_->storeConsSlot(cell, false, helper->getArg(0));
                tagged_->storeConsSlot(cell, true, helper->getArg(1));
                builder->CreateRet(builder->CreatePtrToInt(cell, int64_type));
                helper_cache->addOperand(MDNode::get(*context,
                    {ValueAsMetadata::get(helper)}));
                current_function = saved_function;
                builder->restoreIP(saved_ip);
                builder->SetCurrentDebugLocation(saved_loc);
            }
            return builder->CreateCall(helper, {car_tagged, cdr_tagged});
        }

        Value* arena_ptr = getArenaPtr();
        if (!arena_ptr) {
            eshkol_error("Arena not initialized for tagged cons cell allocation");
            return nullptr;
        }

        // Allocate tagged cons cell with object header (consolidated pointer format)
        Value* cons_ptr = builder->CreateCall(getArenaAllocateConsWithHeaderFunc(), {arena_ptr});
        ctx_->emitConstructorAllocationCheck(cons_ptr);

        // Both slots are stored whole (SW-183); see TaggedValueCodegen::storeConsSlot.
        tagged_->storeConsSlot(cons_ptr, false, car_tagged);
        tagged_->storeConsSlot(cons_ptr, true, cdr_tagged);

        // Return cons cell pointer as int64
        return builder->CreatePtrToInt(cons_ptr, int64_type);
    }

Value* EshkolLLVMCodeGen::packInt64ToTaggedValue(Value* int64_val, bool is_exact) {
        return tagged_->packInt64(int64_val, is_exact);
    }

Value* EshkolLLVMCodeGen::packBoolToTaggedValue(Value* bool_val) {
        return tagged_->packBool(bool_val);
    }

Value* EshkolLLVMCodeGen::packDoubleToTaggedValue(Value* double_val) {
        return tagged_->packDouble(double_val);
    }

Value* EshkolLLVMCodeGen::packPtrToTaggedValue(Value* ptr_val, eshkol_value_type_t type, uint8_t flags) {
        return tagged_->packPtr(ptr_val, type, flags);
    }

Value* EshkolLLVMCodeGen::packPtrToTaggedValueWithFlags(Value* ptr_val, Value* type_val, Value* flags_val) {
        return tagged_->packPtrWithFlags(ptr_val, type_val, flags_val);
    }

Value* EshkolLLVMCodeGen::packNullToTaggedValue() {
        return tagged_->packNull();
    }

Value* EshkolLLVMCodeGen::packUnspecifiedToTaggedValue() {
        return tagged_->packUnspecified();
    }

Value* EshkolLLVMCodeGen::ensureTaggedValue(Value* val) {
        if (!val) return packNullToTaggedValue();

        Type* val_type = val->getType();

        // Already a tagged value struct?
        if (val_type == tagged_value_type) {
            return val;
        }

        // Raw integer (i64) - pack as INT64
        if (val_type->isIntegerTy(64)) {
            return packInt64ToTaggedValue(val, true);
        }

        // Raw double - pack as DOUBLE
        if (val_type->isDoubleTy()) {
            return packDoubleToTaggedValue(val);
        }

        // Raw pointer - pack as HEAP_PTR (assume it has a header)
        if (val_type->isPointerTy()) {
            return packPtrToTaggedValue(val, ESHKOL_VALUE_HEAP_PTR);
        }

        // For other types, assume it's already tagged or return null
        eshkol_debug("ensureTaggedValue: unexpected type, assuming tagged");
        return val;
    }

Value* EshkolLLVMCodeGen::codegenOptionalParameterConverter(Value* converter, Value* value,
                                             const char* context_name) {
        Value* converter_tagged = ensureTaggedValue(converter);
        Value* candidate = ensureTaggedValue(value);
        Value* converter_type = getBaseType(getTaggedValueType(converter_tagged));
        Value* has_converter = builder->CreateICmpNE(
            converter_type, ConstantInt::get(int8_type, ESHKOL_VALUE_NULL));

        Function* current_func = builder->GetInsertBlock()->getParent();
        BasicBlock* call_converter_bb = BasicBlock::Create(*context,
            "parameter_converter_call", current_func);
        BasicBlock* identity_bb = BasicBlock::Create(*context,
            "parameter_converter_identity", current_func);
        BasicBlock* merge_bb = BasicBlock::Create(*context,
            "parameter_converter_merge", current_func);
        builder->CreateCondBr(has_converter, call_converter_bb, identity_bb);

        builder->SetInsertPoint(identity_bb);
        builder->CreateBr(merge_bb);
        BasicBlock* identity_exit = builder->GetInsertBlock();

        builder->SetInsertPoint(call_converter_bb);
        // Do not recursively emit the parameter-object dispatch while
        // compiling the converter invocation itself.  A converter is required
        // to be a procedure, and re-entering that dispatch here would make
        // every ordinary closure call instantiate an unbounded tree of
        // hypothetical parameter-set converter calls at compile time.
        Value* converted = codegenClosureCall(converter_tagged, {candidate},
                                              context_name, false);
        builder->CreateBr(merge_bb);
        BasicBlock* converter_exit = builder->GetInsertBlock();

        builder->SetInsertPoint(merge_bb);
        PHINode* result = builder->CreatePHI(tagged_value_type, 2,
                                              "parameter_converted");
        result->addIncoming(candidate, identity_exit);
        result->addIncoming(ensureTaggedValue(converted), converter_exit);
        return result;
    }

Value* EshkolLLVMCodeGen::codegenParameterConverterFor(Value* param_ptr, Value* value,
                                        const char* context_name) {
        Value* converter_slot = builder->CreateAlloca(tagged_value_type, nullptr,
                                                      "parameter_converter");
        FunctionCallee converter_ref = module->getOrInsertFunction(
            "eshkol_parameter_converter_ref_ptr",
            FunctionType::get(builder->getVoidTy(), {ptr_type, ptr_type}, false));
        builder->CreateCall(converter_ref, {param_ptr, converter_slot});
        Value* converter = builder->CreateLoad(tagged_value_type, converter_slot);
        return codegenOptionalParameterConverter(converter, value, context_name);
    }

Value* EshkolLLVMCodeGen::codegenParameterRef(Value* param_ptr) {
        Value* result_slot = builder->CreateAlloca(tagged_value_type, nullptr,
                                                   "parameter_ref");
        FunctionCallee ref = module->getOrInsertFunction(
            "eshkol_parameter_ref_ptr",
            FunctionType::get(builder->getVoidTy(), {ptr_type, ptr_type}, false));
        builder->CreateCall(ref, {param_ptr, result_slot});
        return builder->CreateLoad(tagged_value_type, result_slot);
    }

Value* EshkolLLVMCodeGen::codegenParameterSet(Value* param_ptr, Value* value) {
        Value* value_slot = builder->CreateAlloca(tagged_value_type, nullptr,
                                                  "parameter_set_value");
        Value* tagged_value = ensureTaggedValue(value);
        builder->CreateStore(tagged_value, value_slot);
        FunctionCallee set = module->getOrInsertFunction(
            "eshkol_parameter_set_ptr",
            FunctionType::get(builder->getVoidTy(), {ptr_type, ptr_type}, false));
        builder->CreateCall(set, {param_ptr, value_slot});
        return tagged_value;
    }

Value* EshkolLLVMCodeGen::codegenParameterPush(Value* parameter, Value* value) {
        Value* parameter_tagged = ensureTaggedValue(parameter);
        Value* param_bits = unpackInt64FromTaggedValue(parameter_tagged);
        Value* param_ptr = builder->CreateIntToPtr(param_bits, ptr_type,
                                                   "parameter_push_handle");
        Value* value_slot = builder->CreateAlloca(tagged_value_type, nullptr,
                                                  "parameter_push_value");
        Value* tagged_value = ensureTaggedValue(value);
        builder->CreateStore(tagged_value, value_slot);
        FunctionCallee push = module->getOrInsertFunction(
            "eshkol_parameter_push_ptr",
            FunctionType::get(builder->getVoidTy(), {ptr_type, ptr_type}, false));
        builder->CreateCall(push, {param_ptr, value_slot});
        return tagged_value;
    }

Value* EshkolLLVMCodeGen::codegenParameterPop(Value* parameter) {
        Value* parameter_tagged = ensureTaggedValue(parameter);
        Value* param_bits = unpackInt64FromTaggedValue(parameter_tagged);
        Value* param_ptr = builder->CreateIntToPtr(param_bits, ptr_type,
                                                   "parameter_pop_handle");
        FunctionCallee pop = module->getOrInsertFunction(
            "eshkol_parameter_pop",
            FunctionType::get(builder->getVoidTy(), {ptr_type}, false));
        builder->CreateCall(pop, {param_ptr});
        return packNullToTaggedValue();
    }

Value* EshkolLLVMCodeGen::codegenMakeParameter(const eshkol_operations_t* op) {
        if (op->call_op.num_vars < 1 || op->call_op.num_vars > 2) {
            eshkol_error("make-parameter requires an initial value and an optional converter");
            return packNullToTaggedValue();
        }

        Value* initial = ensureTaggedValue(codegenAST(&op->call_op.variables[0]));
        if (eshkol::llvm_compat::terminatorOrNull(builder->GetInsertBlock())) {
            return UndefValue::get(tagged_value_type);
        }
        Value* converter = packNullToTaggedValue();
        if (op->call_op.num_vars == 2) {
            converter = ensureTaggedValue(codegenAST(&op->call_op.variables[1]));
            if (eshkol::llvm_compat::terminatorOrNull(builder->GetInsertBlock())) {
                return UndefValue::get(tagged_value_type);
            }
            initial = codegenOptionalParameterConverter(converter, initial,
                                                        "make-parameter-converter");
        }

        Value* initial_slot = builder->CreateAlloca(tagged_value_type, nullptr,
                                                    "parameter_default");
        builder->CreateStore(initial, initial_slot);
        Value* arena_ptr = getArenaPtr();
        FunctionCallee make = module->getOrInsertFunction(
            "eshkol_make_parameter_ptr",
            FunctionType::get(ptr_type, {ptr_type, ptr_type}, false));
        Value* param_ptr = builder->CreateCall(make, {arena_ptr, initial_slot},
                                               "parameter_handle");

        Value* converter_slot = builder->CreateAlloca(tagged_value_type, nullptr,
                                                      "parameter_converter_value");
        builder->CreateStore(converter, converter_slot);
        FunctionCallee set_converter = module->getOrInsertFunction(
            "eshkol_parameter_set_converter_ptr",
            FunctionType::get(builder->getVoidTy(), {ptr_type, ptr_type}, false));
        builder->CreateCall(set_converter, {param_ptr, converter_slot});
        return packPtrToTaggedValue(param_ptr, ESHKOL_VALUE_HEAP_PTR);
    }

// Closure call, variadic/apply/spread dispatchers moved to lib/backend/llvm_codegen_closure_call.cpp

Value* EshkolLLVMCodeGen::getTaggedValueType(Value* tagged_val) {
        return tagged_->getType(tagged_val);
    }

Value* EshkolLLVMCodeGen::getBaseType(Value* type_tag) {
        // type >= 8 ? type : (type & 0x0F)
        Value* is_not_immediate = builder->CreateICmpUGE(type_tag,
            ConstantInt::get(int8_type, 8));
        Value* masked = builder->CreateAnd(type_tag,
            ConstantInt::get(int8_type, 0x0F));
        return builder->CreateSelect(is_not_immediate, type_tag, masked);
    }

Value* EshkolLLVMCodeGen::unpackInt64FromTaggedValue(Value* tagged_val) {
        return tagged_->unpackInt64(tagged_val);
    }

Value* EshkolLLVMCodeGen::unpackDoubleFromTaggedValue(Value* tagged_val) {
        return tagged_->unpackDouble(tagged_val);
    }

Value* EshkolLLVMCodeGen::unpackPtrFromTaggedValue(Value* tagged_val) {
        return tagged_->unpackPtr(tagged_val);
    }

Value* EshkolLLVMCodeGen::getObjectSubtype(Value* ptr_val) {
        // Ensure we have a pointer
        Value* ptr;
        if (ptr_val->getType()->isIntegerTy()) {
            ptr = builder->CreateIntToPtr(ptr_val, builder->getPtrTy());
        } else {
            ptr = ptr_val;
        }
        // Header is at ptr - 8, subtype is the first byte
        Value* header_ptr = builder->CreateGEP(int8_type, ptr,
            ConstantInt::get(int64_type, eshkol::CodegenContext::headerFieldOffset(eshkol::CodegenContext::ObjectHeaderField::Subtype)));
        return builder->CreateLoad(int8_type, header_ptr);
    }

Value* EshkolLLVMCodeGen::isHeapSubtype(Value* tagged_val, uint8_t expected_subtype) {
        Value* type = getTaggedValueType(tagged_val);
        Value* base_type = getBaseType(type);
        Value* is_heap = builder->CreateICmpEQ(base_type,
            ConstantInt::get(int8_type, ESHKOL_VALUE_HEAP_PTR));

        // Get current function from builder
        Function* func = builder->GetInsertBlock()->getParent();

        // If not HEAP_PTR, return false
        BasicBlock* current_bb = builder->GetInsertBlock();
        BasicBlock* check_subtype = BasicBlock::Create(*context, "check_heap_subtype", func);
        BasicBlock* done = BasicBlock::Create(*context, "done_heap_check", func);

        builder->CreateCondBr(is_heap, check_subtype, done);

        builder->SetInsertPoint(check_subtype);
        Value* ptr_val = unpackInt64FromTaggedValue(tagged_val);
        Value* subtype = getObjectSubtype(ptr_val);
        Value* matches = builder->CreateICmpEQ(subtype,
            ConstantInt::get(int8_type, expected_subtype));
        builder->CreateBr(done);
        BasicBlock* subtype_exit = builder->GetInsertBlock();

        builder->SetInsertPoint(done);
        PHINode* result = builder->CreatePHI(int1_type, 2);
        result->addIncoming(ConstantInt::getFalse(*context), current_bb);
        result->addIncoming(matches, subtype_exit);

        return result;
    }

Value* EshkolLLVMCodeGen::isCallableSubtype(Value* tagged_val, uint8_t expected_subtype) {
        Value* type = getTaggedValueType(tagged_val);
        Value* base_type = getBaseType(type);
        Value* is_callable = builder->CreateICmpEQ(base_type,
            ConstantInt::get(int8_type, ESHKOL_VALUE_CALLABLE));

        // Get current function from builder
        Function* func = builder->GetInsertBlock()->getParent();

        // If not CALLABLE, return false
        BasicBlock* current_bb = builder->GetInsertBlock();
        BasicBlock* check_subtype = BasicBlock::Create(*context, "check_callable_subtype", func);
        BasicBlock* done = BasicBlock::Create(*context, "done_callable_check", func);

        builder->CreateCondBr(is_callable, check_subtype, done);

        builder->SetInsertPoint(check_subtype);
        Value* ptr_val = unpackInt64FromTaggedValue(tagged_val);
        Value* subtype = getObjectSubtype(ptr_val);
        Value* matches = builder->CreateICmpEQ(subtype,
            ConstantInt::get(int8_type, expected_subtype));
        builder->CreateBr(done);
        BasicBlock* subtype_exit = builder->GetInsertBlock();

        builder->SetInsertPoint(done);
        PHINode* result = builder->CreatePHI(int1_type, 2);
        result->addIncoming(ConstantInt::getFalse(*context), current_bb);
        result->addIncoming(matches, subtype_exit);

        return result;
    }

Value* EshkolLLVMCodeGen::extractCarAsTaggedValue(Value* cons_ptr_int) {
        // The slot is loaded whole (SW-183); see TaggedValueCodegen::loadConsSlot.
        return tagged_->loadConsSlot(safeExtractInt64(cons_ptr_int), false);
    }

Value* EshkolLLVMCodeGen::extractCdrAsTaggedValue(Value* cons_ptr_int) {
        // The slot is loaded whole (SW-183); see TaggedValueCodegen::loadConsSlot.
        return tagged_->loadConsSlot(safeExtractInt64(cons_ptr_int), true);
    }

Value* EshkolLLVMCodeGen::safeExtractInt64(Value* val) {
        return tagged_->safeExtractInt64(val);
    }

Value* EshkolLLVMCodeGen::emitFloorQuotient(Value* a, Value* b) {
        // i128 has its own fixed-width division domain. Dispatch it directly
        // so floor-quotient cannot accidentally re-enter a generic quotient
        // path before the modulo-adjusted numerator is formed.
        Value* any_i128 = arith_->emitIsI128Check(a, b);
        Function* func = builder->GetInsertBlock()->getParent();
        BasicBlock* i128_bb = BasicBlock::Create(*context, "floor_quot_i128", func);
        BasicBlock* normal_bb = BasicBlock::Create(*context, "floor_quot_normal", func);
        BasicBlock* merge_bb = BasicBlock::Create(*context, "floor_quot_merge", func);
        builder->CreateCondBr(any_i128, i128_bb, normal_bb);

        builder->SetInsertPoint(i128_bb);
        Value* i128_q = arith_->emitI128BinaryCall(a, b, 5);
        BasicBlock* i128_exit = builder->GetInsertBlock();
        builder->CreateBr(merge_bb);

        builder->SetInsertPoint(normal_bb);
        Value* m = arith_->mod(a, b);
        Value* normal_q = arith_->div(arith_->sub(a, m), b);
        BasicBlock* normal_exit = builder->GetInsertBlock();
        builder->CreateBr(merge_bb);

        builder->SetInsertPoint(merge_bb);
        PHINode* result = builder->CreatePHI(tagged_value_type, 2, "floor_quotient_result");
        result->addIncoming(i128_q, i128_exit);
        result->addIncoming(normal_q, normal_exit);
        return result;
    }

Value* EshkolLLVMCodeGen::extractConsCarAsTaggedValue(Value* cons_ptr) {
        // The pointer-typed spelling of extractCarAsTaggedValue. It used to carry
        // its own copy of the closed representation list, and the three copies had
        // drifted apart: the car reader knew bool and char, the cdr reader bool
        // only, and this one char only. There is one slot loader now.
        if (!cons_ptr) return nullptr;
        Value* cons_ptr_int = cons_ptr->getType()->isPointerTy()
            ? builder->CreatePtrToInt(cons_ptr, int64_type)
            : cons_ptr;
        return extractCarAsTaggedValue(cons_ptr_int);
    }

Value* EshkolLLVMCodeGen::createErasedPlaceholder() {
        // Create a null tagged_value as a unit placeholder
        // This is for cases where the type system requires a value but the proof is erased
        return tagged_->packNull();
    }

bool EshkolLLVMCodeGen::isImmediateIntegerHottType(eshkol::hott::TypeId type_id) const {
        using namespace eshkol::hott;
        return type_id == BuiltinTypes::Int8 ||
               type_id == BuiltinTypes::Int16 ||
               type_id == BuiltinTypes::Int32 ||
               type_id == BuiltinTypes::Int64 ||
               type_id == BuiltinTypes::ISize ||
               type_id == BuiltinTypes::Natural ||
               type_id == BuiltinTypes::UInt8 ||
               type_id == BuiltinTypes::UInt16 ||
               type_id == BuiltinTypes::UInt32 ||
               type_id == BuiltinTypes::UInt64 ||
               type_id == BuiltinTypes::USize ||
               type_id == BuiltinTypes::Char;
    }

std::optional<EshkolLLVMCodeGen::LowLevelValueTypeInfo> EshkolLLVMCodeGen::resolveLowLevelTypeInfo(const eshkol_ast_t* type_ast,
                                                                 const char* builtin_name,
                                                                 const char* role,
                                                                 bool allow_null) const {
        using namespace eshkol::hott;

        if (!type_ast || type_ast->type != ESHKOL_VAR || !type_ast->variable.id) {
            eshkol_error("%s expects a %s type name", builtin_name, role);
            return std::nullopt;
        }

        auto type_id = ctx_->hottTypes().lookupType(type_ast->variable.id);
        if (!type_id) {
            eshkol_error("%s received unknown %s type '%s'",
                         builtin_name, role, type_ast->variable.id);
            return std::nullopt;
        }

        switch (type_id->id) {
            case BuiltinTypes::Int8.id:
                return LowLevelValueTypeInfo{*type_id, int8_type, true, false, false};
            case BuiltinTypes::Int16.id:
                return LowLevelValueTypeInfo{*type_id, int16_type, true, false, false};
            case BuiltinTypes::Int32.id:
                return LowLevelValueTypeInfo{*type_id, int32_type, true, false, false};
            case BuiltinTypes::Int64.id:
                return LowLevelValueTypeInfo{*type_id, int64_type, true, false, false};
            case BuiltinTypes::ISize.id:
                return LowLevelValueTypeInfo{*type_id, intptr_type, true, false, false};
            case BuiltinTypes::UInt8.id:
                return LowLevelValueTypeInfo{*type_id, int8_type, false, false, false};
            case BuiltinTypes::UInt16.id:
                return LowLevelValueTypeInfo{*type_id, int16_type, false, false, false};
            case BuiltinTypes::UInt32.id:
                return LowLevelValueTypeInfo{*type_id, int32_type, false, false, false};
            case BuiltinTypes::UInt64.id:
                return LowLevelValueTypeInfo{*type_id, int64_type, false, false, false};
            case BuiltinTypes::USize.id:
                return LowLevelValueTypeInfo{*type_id, intptr_type, false, false, false};
            case BuiltinTypes::Pointer.id:
                return LowLevelValueTypeInfo{*type_id, ptr_type, false, true, false};
            case BuiltinTypes::Null.id:
                if (allow_null) {
                    return LowLevelValueTypeInfo{
                        *type_id, Type::getVoidTy(*context), false, false, true};
                }
                [[fallthrough]];
            default:
                eshkol_error("%s does not support %s type '%s'",
                             builtin_name, role, type_ast->variable.id);
                return std::nullopt;
        }
    }

std::optional<EshkolLLVMCodeGen::LowLevelValueTypeInfo> EshkolLLVMCodeGen::resolveMemoryAccessTypeInfo(
        const eshkol_ast_t* type_ast, const char* builtin_name) const {
        return resolveLowLevelTypeInfo(type_ast, builtin_name, "machine", false);
    }

TypedValue EshkolLLVMCodeGen::makeLowLevelTypedValue(Value* raw_value, const LowLevelValueTypeInfo& type_info) {
        using namespace eshkol::hott;

        if (!raw_value) return TypedValue();

        if (type_info.is_null) {
            return TypedValue(raw_value, ESHKOL_VALUE_NULL, BuiltinTypes::Null, true);
        }

        if (type_info.is_pointer) {
            auto ptr_type_info = ctx_->hottTypes().makePointerType(BuiltinTypes::Value);
            return TypedValue(raw_value, ESHKOL_VALUE_HEAP_PTR,
                             BuiltinTypes::Pointer, ptr_type_info, true);
        }

        Value* widened = raw_value;
        if (!widened->getType()->isIntegerTy(64)) {
            widened = builder->CreateIntCast(widened, int64_type, type_info.is_signed_integer,
                                             "low_level_value_cast");
        }
        return TypedValue(widened, ESHKOL_VALUE_INT64, type_info.hott_type, true);
    }

Value* EshkolLLVMCodeGen::coerceValueToLowLevelScalar(const TypedValue& tv,
                                       const LowLevelValueTypeInfo& type_info,
                                       const char* builtin_name) {
        if (!tv.llvm_value) {
            eshkol_error("%s received an empty value", builtin_name);
            return nullptr;
        }

        Value* raw_value = tv.llvm_value;
        Type* raw_type = raw_value->getType();

        if (type_info.is_pointer) {
            if (raw_type == tagged_value_type) {
                Value* ptr_bits = unpackInt64FromTaggedValue(raw_value);
                return builder->CreateIntToPtr(
                    toIntPtr(ptr_bits), cast<PointerType>(ptr_type), "low_level_ptr_from_tagged");
            }
            if (raw_type->isIntegerTy()) {
                return builder->CreateIntToPtr(
                    toIntPtr(raw_value), cast<PointerType>(ptr_type), "low_level_ptr_from_int");
            }
            if (raw_type->isPointerTy()) {
                return builder->CreatePointerCast(raw_value, cast<PointerType>(ptr_type),
                                                  "low_level_ptr_cast");
            }

            eshkol_error("%s expects a pointer-compatible value", builtin_name);
            return nullptr;
        }

        if (type_info.is_null) {
            eshkol_error("%s does not accept Null operands", builtin_name);
            return nullptr;
        }

        if (raw_type == tagged_value_type) {
            raw_value = unpackInt64FromTaggedValue(raw_value);
            raw_type = raw_value->getType();
        } else if (raw_type->isPointerTy()) {
            eshkol_error("%s expects an integer-compatible value", builtin_name);
            return nullptr;
        } else if (!raw_type->isIntegerTy()) {
            eshkol_error("%s expects an integer-compatible value", builtin_name);
            return nullptr;
        }

        if (raw_type != type_info.llvm_type) {
            raw_value = builder->CreateIntCast(raw_value, type_info.llvm_type,
                                               type_info.is_signed_integer, "low_level_scalar_cast");
        }
        return raw_value;
    }

// Hardware layout, target intrinsic, inline-asm & atomic ABI lowering moved to lib/backend/llvm_codegen_hardware_abi.cpp

// ascriptionTags lives in llvm_codegen.cpp where ESHKOL_THE_OP uses it.

eshkol::hott::TypeId EshkolLLVMCodeGen::resolveDeclaredHottTypeId(const hott_type_expr_t* type_expr) const {
        using namespace eshkol::hott;

        if (!type_expr) {
            return BuiltinTypes::Value;
        }

        switch (type_expr->kind) {
            case HOTT_TYPE_INTEGER:
                return BuiltinTypes::Int64;
            case HOTT_TYPE_REAL:
                return BuiltinTypes::Float64;
            case HOTT_TYPE_NUMBER:
                return BuiltinTypes::Number;
            case HOTT_TYPE_BOOLEAN:
                return BuiltinTypes::Boolean;
            case HOTT_TYPE_STRING:
                return BuiltinTypes::String;
            case HOTT_TYPE_CHAR:
                return BuiltinTypes::Char;
            case HOTT_TYPE_SYMBOL:
                return BuiltinTypes::Symbol;
            case HOTT_TYPE_NULL:
                return BuiltinTypes::Null;
            case HOTT_TYPE_ANY:
                return BuiltinTypes::Value;
            case HOTT_TYPE_NOTHING:
                return BuiltinTypes::Invalid;
            case HOTT_TYPE_LIST:
                return BuiltinTypes::List;
            case HOTT_TYPE_VECTOR:
                return BuiltinTypes::Vector;
            case HOTT_TYPE_TENSOR:
                return BuiltinTypes::Tensor;
            case HOTT_TYPE_POINTER:
                return BuiltinTypes::Pointer;
            case HOTT_TYPE_PAIR:
            case HOTT_TYPE_PRODUCT:
            case HOTT_TYPE_SUM:
                return BuiltinTypes::Pair;
            case HOTT_TYPE_ARROW:
                return BuiltinTypes::Function;
            case HOTT_TYPE_FORALL:
                return type_expr->forall.body ? resolveDeclaredHottTypeId(type_expr->forall.body)
                                              : BuiltinTypes::Value;
            case HOTT_TYPE_REFINE:  // erased to its base (ADR-0044)
                return type_expr->refine.base ? resolveDeclaredHottTypeId(type_expr->refine.base)
                                              : BuiltinTypes::Value;
            // The dependent type language erases to the runtime types its
            // values have (ADR-0042): a Pi is a procedure, a Sigma a pair, a
            // length-indexed vector a vector.
            case HOTT_TYPE_DEPENDENT:
                return BuiltinTypes::Function;
            case HOTT_TYPE_SIGMA:
                return BuiltinTypes::Pair;
            case HOTT_TYPE_APP:
                if (type_expr->app.head && std::string(type_expr->app.head) == "vector") {
                    return BuiltinTypes::Vector;
                }
                return BuiltinTypes::Value;
            case HOTT_TYPE_VAR:
                if (type_expr->var_name) {
                    auto builtin = ctx_->hottTypes().lookupType(type_expr->var_name);
                    if (builtin) {
                        return *builtin;
                    }
                }
                return BuiltinTypes::Value;
            default:
                return BuiltinTypes::Value;
        }
    }

uint8_t EshkolLLVMCodeGen::closureReturnCategoryForHottType(eshkol::hott::TypeId hott_type) const {
        using namespace eshkol::hott;

        if (hott_type == BuiltinTypes::Boolean) {
            return CLOSURE_RETURN_BOOL;
        }
        if (hott_type == BuiltinTypes::String) {
            return CLOSURE_RETURN_STRING;
        }
        if (hott_type == BuiltinTypes::Null || hott_type == BuiltinTypes::Invalid) {
            return CLOSURE_RETURN_VOID;
        }
        if (ctx_->hottTypes().isFunctionType(hott_type) || hott_type == BuiltinTypes::Function) {
            return CLOSURE_RETURN_FUNCTION;
        }
        if (hott_type == BuiltinTypes::Vector || hott_type == BuiltinTypes::Tensor) {
            return CLOSURE_RETURN_VECTOR;
        }
        if (hott_type == BuiltinTypes::List || hott_type == BuiltinTypes::Pair) {
            return CLOSURE_RETURN_LIST;
        }
        if (hott_type == BuiltinTypes::Value || hott_type == BuiltinTypes::Symbol) {
            return CLOSURE_RETURN_UNKNOWN;
        }
        if (ctx_->hottTypes().isSubtype(hott_type, BuiltinTypes::Integer) ||
            ctx_->hottTypes().isSubtype(hott_type, BuiltinTypes::Real) ||
            hott_type == BuiltinTypes::Number ||
            hott_type == BuiltinTypes::Char) {
            return CLOSURE_RETURN_SCALAR;
        }
        return CLOSURE_RETURN_UNKNOWN;
    }

TypedValue EshkolLLVMCodeGen::detectValueType(Value* llvm_val) {
        if (!llvm_val) return TypedValue();
        
        if (llvm_val->getType() == tagged_value_type) {
            // Extract type tag from tagged_value
            Value* type_tag = getTaggedValueType(llvm_val);
            Value* base_type = getBaseType(type_tag);

            // Check if it's a double
            Value* is_double = builder->CreateICmpEQ(base_type,
                ConstantInt::get(int8_type, ESHKOL_VALUE_DOUBLE));
            
            // Branch to unpack the correct type
            Function* current_func = builder->GetInsertBlock()->getParent();
            BasicBlock* double_block = BasicBlock::Create(*context, "detect_double", current_func);
            BasicBlock* int_block = BasicBlock::Create(*context, "detect_int", current_func);
            BasicBlock* merge_block = BasicBlock::Create(*context, "detect_merge", current_func);
            
            builder->CreateCondBr(is_double, double_block, int_block);
            
            // Unpack as double and create TypedValue
            builder->SetInsertPoint(double_block);
            Value* double_val = unpackDoubleFromTaggedValue(llvm_val);
            // Bitcast to int64 for storage BEFORE branching (must be in same block)
            Value* double_as_int = builder->CreateBitCast(double_val, int64_type);
            builder->CreateBr(merge_block);
            BasicBlock* double_exit = builder->GetInsertBlock();

            // Unpack as int64 and create TypedValue
            builder->SetInsertPoint(int_block);
            Value* int_val = unpackInt64FromTaggedValue(llvm_val);
            builder->CreateBr(merge_block);
            BasicBlock* int_exit = builder->GetInsertBlock();

            // Return TypedValue with int64 value
            // The type will be determined by the cons cell storage
            builder->SetInsertPoint(merge_block);
            // PHI nodes must be at the top of the basic block
            PHINode* value_phi = builder->CreatePHI(int64_type, 2);
            value_phi->addIncoming(double_as_int, double_exit);
            value_phi->addIncoming(int_val, int_exit);

            // Create type PHI to track whether it's int or double
            PHINode* type_phi = builder->CreatePHI(int8_type, 2);
            type_phi->addIncoming(ConstantInt::get(int8_type, ESHKOL_VALUE_DOUBLE), double_exit);
            type_phi->addIncoming(ConstantInt::get(int8_type, ESHKOL_VALUE_INT64), int_exit);
            
            // Return TypedValue with runtime type - but we can't do this statically
            // For now, assume int64 and let the caller handle conversion
            return TypedValue(value_phi, ESHKOL_VALUE_INT64, true);
        }
        
        Type* val_type = llvm_val->getType();
        if (val_type->isIntegerTy(64)) {
            // CRITICAL FIX: Check if i64 came from PtrToInt (tensor/cons pointers)
            // Distinguish tensor pointers from cons cell pointers using name heuristics
            if (isa<PtrToIntInst>(llvm_val)) {
                PtrToIntInst* ptoi = dyn_cast<PtrToIntInst>(llvm_val);
                if (ptoi) {
                    // Heuristic: tensor operations have specific naming patterns
                    std::string name = ptoi->getName().str();
                    if (name.find("ptr_to_usize") != std::string::npos ||
                        name.find("ptr_bits") != std::string::npos) {
                        eshkol_debug("detectValueType: pointer conversion bits (%s), treating as INT64", name.c_str());
                        return TypedValue(llvm_val, ESHKOL_VALUE_INT64,
                                          eshkol::hott::BuiltinTypes::USize, true);
                    }
                    if (name.find("tensor") != std::string::npos ||
                        name.find("vector") != std::string::npos ||
                        name.find("gradient") != std::string::npos ||
                        name.find("jacobian") != std::string::npos ||
                        name.find("hessian") != std::string::npos) {
                        eshkol_debug("detectValueType: i64 from tensor PtrToInt (%s)", name.c_str());
                        return TypedValue(llvm_val, ESHKOL_VALUE_HEAP_PTR, true);
                    }
                }
                eshkol_debug("detectValueType: i64 from PtrToInt, treating as CONS_PTR");
                return TypedValue(llvm_val, ESHKOL_VALUE_HEAP_PTR, true);
            }
            return TypedValue(llvm_val, ESHKOL_VALUE_INT64, true);
        } else if (val_type->isIntegerTy(1)) {
            // LLVM i1 is Eshkol boolean — must tag explicitly, otherwise
            // the default-case NULL below would discard the value.
            return TypedValue(llvm_val, ESHKOL_VALUE_BOOL, true);
        } else if (val_type->isDoubleTy()) {
            return TypedValue(llvm_val, ESHKOL_VALUE_DOUBLE, false);
        } else if (val_type->isPointerTy()) {
            Value* as_int = builder->CreatePtrToInt(llvm_val, int64_type);
            // HOMOICONIC FIX: Check if this is a Function* (lambda)
            if (isa<Function>(llvm_val)) {
                // Return FUNCTION POINTER (for execution) with LAMBDA_SEXPR type (for display lookup)
                // Display code will use var_sexpr alias to find the S-expression
                eshkol_debug("detectValueType: Function* detected, tagging as LAMBDA_SEXPR");
                return TypedValue(as_int, ESHKOL_VALUE_CALLABLE, true);
            }
            return TypedValue(as_int, ESHKOL_VALUE_HEAP_PTR, true);
        }
        
        return TypedValue(
            ConstantInt::get(int64_type, 0),
            ESHKOL_VALUE_NULL,
            true
        );
    }

Value* EshkolLLVMCodeGen::typedValueToTaggedValue(const TypedValue& tv) {
        // HoTT PROOF ERASURE: If this is a proof type, return null (proofs have no runtime representation)
        if (tv.shouldErase()) {
            eshkol_debug("typedValueToTaggedValue: erasing proof type (HoTT TypeId %u)", tv.hott_type.id);
            return packNullToTaggedValue();
        }

        if (!tv.llvm_value) {
            return packNullToTaggedValue();
        }

        Type* llvm_type = tv.llvm_value->getType();

        // CRITICAL: If already a tagged_value, return as-is (don't double-pack!)
        if (llvm_type == tagged_value_type) {
            return tv.llvm_value;
        }

        // CRITICAL FIX: Check LLVM type for doubles FIRST
        // This handles cases where TypedValue type is mismatched (e.g., loaded from variable)
        if (llvm_type->isDoubleTy()) {
            return packDoubleToTaggedValue(tv.llvm_value);
        }

        if (tv.hott_type == eshkol::hott::BuiltinTypes::Pointer) {
            Value* ptr_bits = tv.llvm_value;
            if (llvm_type->isPointerTy()) {
                ptr_bits = builder->CreatePtrToInt(tv.llvm_value, int64_type, "ptr_bits");
            } else if (llvm_type->isIntegerTy() && llvm_type != int64_type) {
                ptr_bits = builder->CreateIntCast(tv.llvm_value, int64_type, false, "ptr_bits");
            }
            return packInt64ToTaggedValue(ptr_bits, true);
        }

        // For other types, use TypedValue semantic type
        if (tv.isInt64()) {
            return packInt64ToTaggedValue(tv.llvm_value, tv.is_exact);
        } else if (tv.isDouble()) {
            // Shouldn't reach here (caught above), but handle anyway
            return packDoubleToTaggedValue(tv.llvm_value);
        } else if (tv.type == ESHKOL_VALUE_CHAR) {
            return packCharToTaggedValue(tv.llvm_value);
        } else if (tv.type == ESHKOL_VALUE_HEAP_PTR) {
            // Legacy CONS_PTR - pack as HEAP_PTR (consolidated format)
            return packPtrToTaggedValue(tv.llvm_value, ESHKOL_VALUE_HEAP_PTR);
        } else if (tv.type == ESHKOL_VALUE_HEAP_PTR) {
            // Consolidated heap pointer (cons, string, vector, etc. with header)
            return packPtrToTaggedValue(tv.llvm_value, ESHKOL_VALUE_HEAP_PTR);
        } else if (tv.type == ESHKOL_VALUE_CALLABLE) {
            // Consolidated callable (closure, lambda, etc. with header)
            return packPtrToTaggedValue(tv.llvm_value, ESHKOL_VALUE_CALLABLE);
        // MIGRATION: Legacy types now output as consolidated HEAP_PTR (subtype in header)
        } else if (tv.type == ESHKOL_VALUE_HEAP_PTR) {
            return packPtrToTaggedValue(tv.llvm_value, ESHKOL_VALUE_HEAP_PTR);
        } else if (tv.type == ESHKOL_VALUE_HEAP_PTR) {
            return packPtrToTaggedValue(tv.llvm_value, ESHKOL_VALUE_HEAP_PTR);
        } else if (tv.type == ESHKOL_VALUE_HEAP_PTR) {
            return packPtrToTaggedValue(tv.llvm_value, ESHKOL_VALUE_HEAP_PTR);
        // MIGRATION: Legacy callable types now output as consolidated CALLABLE (subtype in header)
        } else if (tv.type == ESHKOL_VALUE_CALLABLE) {
            return packPtrToTaggedValue(tv.llvm_value, ESHKOL_VALUE_CALLABLE, tv.flags);
        } else if (tv.type == ESHKOL_VALUE_BOOL) {
            // BOOL FIX: Handle boolean values for list storage
            return packBoolToTaggedValue(tv.llvm_value);
        } else if (tv.type == ESHKOL_VALUE_CALLABLE) {
            return packPtrToTaggedValue(tv.llvm_value, ESHKOL_VALUE_CALLABLE);
        } else if (tv.isNull()) {
            return packNullToTaggedValue();
        }

        // Fallback: null tagged value
        return packNullToTaggedValue();
    }

Value* EshkolLLVMCodeGen::polymorphicAdd(Value* left_tagged, Value* right_tagged) {
        return arith_->add(left_tagged, right_tagged);
    }

Value* EshkolLLVMCodeGen::polymorphicSub(Value* left_tagged, Value* right_tagged) {
        return arith_->sub(left_tagged, right_tagged);
    }

Value* EshkolLLVMCodeGen::polymorphicUnaryNeg(Value* operand) {
        // IEEE-754 signed-zero preservation: (- 0.0) must emit fneg (-0.0),
        // not 0.0 - 0.0 (+0.0). Non-double operands delegate to
        // polymorphicSub(0, operand) so exact integers (including INT64_MIN
        // bignum promotion), i128, bignums, rationals, complex, dual, AD nodes,
        // Taylor towers, vectors, and tensors keep full numeric-tower dispatch.
        Value* type_tag = tagged_->getType(operand);
        Value* base_type = tagged_->getBaseType(type_tag);
        Value* is_double = builder->CreateICmpEQ(
            base_type, ConstantInt::get(int8_type, ESHKOL_VALUE_DOUBLE));

        Function* func = builder->GetInsertBlock()->getParent();
        BasicBlock* dbl_bb = BasicBlock::Create(*context, "unary_neg_double", func);
        BasicBlock* other_bb = BasicBlock::Create(*context, "unary_neg_other", func);
        BasicBlock* merge_bb = BasicBlock::Create(*context, "unary_neg_merge", func);

        builder->CreateCondBr(is_double, dbl_bb, other_bb);

        builder->SetInsertPoint(dbl_bb);
        Value* dbl_val = tagged_->unpackDouble(operand);
        Value* neg_dbl = builder->CreateFNeg(dbl_val, "fneg");
        Value* dbl_res = tagged_->packDouble(neg_dbl);
        BasicBlock* dbl_exit = builder->GetInsertBlock();
        builder->CreateBr(merge_bb);

        builder->SetInsertPoint(other_bb);
        Value* zero = packInt64ToTaggedValue(ConstantInt::get(int64_type, 0), true);
        Value* other_res = polymorphicSub(zero, operand);
        BasicBlock* other_exit = builder->GetInsertBlock();
        builder->CreateBr(merge_bb);

        builder->SetInsertPoint(merge_bb);
        PHINode* phi = builder->CreatePHI(tagged_value_type, 2, "unary_neg_res");
        phi->addIncoming(dbl_res, dbl_exit);
        phi->addIncoming(other_res, other_exit);
        return phi;
    }

Value* EshkolLLVMCodeGen::polymorphicMul(Value* left_tagged, Value* right_tagged) {
        return arith_->mul(left_tagged, right_tagged);
    }

Value* EshkolLLVMCodeGen::polymorphicDiv(Value* left_tagged, Value* right_tagged) {
        return arith_->div(left_tagged, right_tagged);
    }

Value* EshkolLLVMCodeGen::polymorphicCompare(Value* left_tagged, Value* right_tagged,
                             const std::string& operation) {
        return arith_->compare(left_tagged, right_tagged, operation);
    }

Function* EshkolLLVMCodeGen::polymorphicAdd() {
        std::string func_name = "polymorphic_add_2arg";
        
        // Check if already created
        auto it = function_table.find(func_name);
        if (it != function_table.end()) {
            return it->second;
        }
        
        // Create function type: (tagged_value, tagged_value) -> tagged_value
        std::vector<Type*> param_types = {tagged_value_type, tagged_value_type};
        FunctionType* func_type = FunctionType::get(tagged_value_type, param_types, false);
        
        Function* func = Function::Create(func_type, Function::ExternalLinkage, func_name, module.get());
        
        // Save current insertion point
        IRBuilderBase::InsertPoint old_point = builder->saveIP();
        
        // Create function body
        BasicBlock* entry = BasicBlock::Create(*context, "entry", func);
        builder->SetInsertPoint(entry);
        
        auto arg_it = func->arg_begin();
        Value* left = &*arg_it++;
        Value* right = &*arg_it;
        
        // Call polymorphic add helper
        Value* result = polymorphicAdd(left, right);
        builder->CreateRet(result);
        
        // Restore insertion point
        builder->restoreIP(old_point);
        
        function_table[func_name] = func;
        return func;
    }

Function* EshkolLLVMCodeGen::polymorphicSub() {
        std::string func_name = "polymorphic_sub_2arg";
        
        auto it = function_table.find(func_name);
        if (it != function_table.end()) {
            return it->second;
        }
        
        std::vector<Type*> param_types = {tagged_value_type, tagged_value_type};
        FunctionType* func_type = FunctionType::get(tagged_value_type, param_types, false);
        
        Function* func = Function::Create(func_type, Function::ExternalLinkage, func_name, module.get());
        
        IRBuilderBase::InsertPoint old_point = builder->saveIP();
        
        BasicBlock* entry = BasicBlock::Create(*context, "entry", func);
        builder->SetInsertPoint(entry);
        
        auto arg_it = func->arg_begin();
        Value* left = &*arg_it++;
        Value* right = &*arg_it;
        
        Value* result = polymorphicSub(left, right);
        builder->CreateRet(result);
        
        builder->restoreIP(old_point);
        
        function_table[func_name] = func;
        return func;
    }

Function* EshkolLLVMCodeGen::polymorphicMul() {
        std::string func_name = "polymorphic_mul_2arg";
        
        auto it = function_table.find(func_name);
        if (it != function_table.end()) {
            return it->second;
        }
        
        std::vector<Type*> param_types = {tagged_value_type, tagged_value_type};
        FunctionType* func_type = FunctionType::get(tagged_value_type, param_types, false);
        
        Function* func = Function::Create(func_type, Function::ExternalLinkage, func_name, module.get());
        
        IRBuilderBase::InsertPoint old_point = builder->saveIP();
        
        BasicBlock* entry = BasicBlock::Create(*context, "entry", func);
        builder->SetInsertPoint(entry);
        
        auto arg_it = func->arg_begin();
        Value* left = &*arg_it++;
        Value* right = &*arg_it;
        
        Value* result = polymorphicMul(left, right);
        builder->CreateRet(result);
        
        builder->restoreIP(old_point);
        
        function_table[func_name] = func;
        return func;
    }

Function* EshkolLLVMCodeGen::polymorphicDiv() {
        std::string func_name = "polymorphic_div_2arg";
        
        auto it = function_table.find(func_name);
        if (it != function_table.end()) {
            return it->second;
        }
        
        std::vector<Type*> param_types = {tagged_value_type, tagged_value_type};
        FunctionType* func_type = FunctionType::get(tagged_value_type, param_types, false);
        
        Function* func = Function::Create(func_type, Function::ExternalLinkage, func_name, module.get());
        
        IRBuilderBase::InsertPoint old_point = builder->saveIP();
        
        BasicBlock* entry = BasicBlock::Create(*context, "entry", func);
        builder->SetInsertPoint(entry);
        
        auto arg_it = func->arg_begin();
        Value* left = &*arg_it++;
        Value* right = &*arg_it;
        
        Value* result = polymorphicDiv(left, right);
        builder->CreateRet(result);
        
        builder->restoreIP(old_point);
        
        function_table[func_name] = func;
        return func;
    }


#endif // ESHKOL_LLVM_BACKEND_ENABLED
