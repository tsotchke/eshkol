// Extracted modular LLVM codegen translation unit (zero behavior change).
#include "llvm_codegen_tu_prelude.h"

#ifdef ESHKOL_LLVM_BACKEND_ENABLED

const char* EshkolLLVMCodeGen::freestandingMachineIntegerOp(const std::string& name) {
        static const std::unordered_map<std::string, const char*> ops = {
            {"+", "add"}, {"-", "sub"}, {"*", "mul"},
            {"quotient", "quotient"}, {"remainder", "remainder"},
            {"modulo", "modulo"}, {"mod", "modulo"},
            {"<", "lt"}, {">", "gt"}, {"<=", "le"}, {">=", "ge"}, {"=", "eq"},
            {"bitwise-and", "and"}, {"bitwise-or", "or"}, {"bitwise-xor", "xor"},
            {"bitwise-not", "not"},
            {"bit-shift-left", "shl"}, {"bit-shift-right", "shr"},
            {"arithmetic-shift", "ash"},
        };
        auto it = ops.find(name);
        return it == ops.end() ? nullptr : it->second;
    }

std::optional<EshkolLLVMCodeGen::MachineIntegerShape> EshkolLLVMCodeGen::machineIntegerShape(eshkol::hott::TypeId t) const {
        using namespace eshkol::hott;
        const unsigned ptr_bits = module->getDataLayout().getPointerSizeInBits();
        switch (t.id) {
            case BuiltinTypes::Int8.id:   return MachineIntegerShape{t, 8, true};
            case BuiltinTypes::Int16.id:  return MachineIntegerShape{t, 16, true};
            case BuiltinTypes::Int32.id:  return MachineIntegerShape{t, 32, true};
            case BuiltinTypes::Int64.id:  return MachineIntegerShape{t, 64, true};
            case BuiltinTypes::ISize.id:  return MachineIntegerShape{t, ptr_bits, true};
            case BuiltinTypes::UInt8.id:  return MachineIntegerShape{t, 8, false};
            case BuiltinTypes::UInt16.id: return MachineIntegerShape{t, 16, false};
            case BuiltinTypes::UInt32.id: return MachineIntegerShape{t, 32, false};
            case BuiltinTypes::UInt64.id: return MachineIntegerShape{t, 64, false};
            case BuiltinTypes::USize.id:  return MachineIntegerShape{t, ptr_bits, false};
            default: return std::nullopt;
        }
    }

Value* EshkolLLVMCodeGen::machineIntegerPayload(const TypedValue& tv) {
        Value* v = tv.llvm_value;
        if (!v) return nullptr;
        Type* t = v->getType();
        if (t == tagged_value_type) return unpackInt64FromTaggedValue(v);
        if (t->isIntegerTy()) return v;
        return nullptr;
    }

void EshkolLLVMCodeGen::emitTrapUnless(Value* ok, const char* label) {
        Function* fn = builder->GetInsertBlock()->getParent();
        BasicBlock* trap_bb = BasicBlock::Create(*context, std::string(label) + "_trap", fn);
        BasicBlock* cont_bb = BasicBlock::Create(*context, std::string(label) + "_ok", fn);
        builder->CreateCondBr(ok, cont_bb, trap_bb);
        builder->SetInsertPoint(trap_bb);
        builder->CreateCall(ESHKOL_GET_INTRINSIC(module.get(), Intrinsic::trap, {}));
        builder->CreateUnreachable();
        builder->SetInsertPoint(cont_bb);
    }

TypedValue EshkolLLVMCodeGen::emitMachineIntegerOp(const char* operation, const char* source_name,
                                    const std::vector<TypedValue>& operands,
                                    const std::vector<bool>& is_literal) {
        using namespace eshkol::hott;
        const std::string opname(operation);
        const bool is_compare = opname == "lt" || opname == "gt" || opname == "le" ||
                                opname == "ge" || opname == "eq";

        // Width/signedness from the declared machine-typed operands.
        std::optional<MachineIntegerShape> shape;
        for (size_t i = 0; i < operands.size(); ++i) {
            if (is_literal[i]) continue;
            auto s = machineIntegerShape(operands[i].hott_type);
            if (!s) continue;
            if (!shape || s->bits > shape->bits ||
                (s->bits == shape->bits && !s->is_signed && shape->is_signed)) {
                shape = s;
            }
        }
        if (!shape) shape = MachineIntegerShape{BuiltinTypes::Int64, 64, true};
        IntegerType* ty = IntegerType::get(*context, shape->bits);

        std::vector<Value*> vals;
        vals.reserve(operands.size());
        for (const auto& tv : operands) {
            Value* payload = machineIntegerPayload(tv);
            if (!payload) {
                eshkol_error_current(
                    "%s: freestanding profiles support machine-integer operands only "
                    "(the numeric tower for reals and exact rationals is hosted)",
                    source_name);
                markFatalCodegenError();
                return TypedValue();
            }
            vals.push_back(builder->CreateIntCast(payload, ty, shape->is_signed, "mint_operand"));
        }

        auto widen = [&](Value* v) -> TypedValue {
            Value* wide = builder->CreateIntCast(v, int64_type, shape->is_signed, "mint_result");
            return TypedValue(wide, ESHKOL_VALUE_INT64, shape->type, true);
        };

        if (is_compare) {
            if (vals.size() < 2) {
                eshkol_arity_error_current("%s requires at least 2 arguments", source_name);
                return TypedValue();
            }
            CmpInst::Predicate pred;
            if (opname == "eq") pred = CmpInst::ICMP_EQ;
            else if (opname == "lt") pred = shape->is_signed ? CmpInst::ICMP_SLT : CmpInst::ICMP_ULT;
            else if (opname == "gt") pred = shape->is_signed ? CmpInst::ICMP_SGT : CmpInst::ICMP_UGT;
            else if (opname == "le") pred = shape->is_signed ? CmpInst::ICMP_SLE : CmpInst::ICMP_ULE;
            else pred = shape->is_signed ? CmpInst::ICMP_SGE : CmpInst::ICMP_UGE;
            // Chained comparison: (op a b c) = (and (op a b) (op b c)); the
            // operands are already evaluated exactly once.
            Value* result = nullptr;
            for (size_t i = 0; i + 1 < vals.size(); ++i) {
                Value* c = builder->CreateICmp(pred, vals[i], vals[i + 1], "mint_cmp");
                result = result ? builder->CreateAnd(result, c) : c;
            }
            return TypedValue(result, ESHKOL_VALUE_BOOL, BuiltinTypes::Boolean, true);
        }

        if (opname == "not") {
            if (vals.size() != 1) {
                eshkol_arity_error_current("%s requires exactly 1 argument", source_name);
                return TypedValue();
            }
            return widen(builder->CreateNot(vals[0], "mint_not"));
        }

        // Identity elements and unary forms of the folding operators.
        if (vals.empty()) {
            if (opname == "add" || opname == "or" || opname == "xor") return widen(ConstantInt::get(ty, 0));
            if (opname == "mul") return widen(ConstantInt::get(ty, 1));
            if (opname == "and") return widen(ConstantInt::getAllOnesValue(ty));
            eshkol_arity_error_current("%s requires at least 1 argument", source_name);
            return TypedValue();
        }
        if (vals.size() == 1) {
            if (opname == "sub") return widen(builder->CreateNeg(vals[0], "mint_neg"));
            if (opname == "add" || opname == "mul" || opname == "and" ||
                opname == "or" || opname == "xor") {
                return widen(vals[0]);
            }
            eshkol_arity_error_current("%s requires at least 2 arguments", source_name);
            return TypedValue();
        }

        const bool binary_only = opname == "quotient" || opname == "remainder" ||
                                 opname == "modulo" || opname == "shl" ||
                                 opname == "shr" || opname == "ash";
        if (binary_only && vals.size() != 2) {
            eshkol_arity_error_current("%s requires exactly 2 arguments", source_name);
            return TypedValue();
        }

        Value* acc = vals[0];
        for (size_t i = 1; i < vals.size(); ++i) {
            Value* rhs = vals[i];
            if (opname == "add") acc = builder->CreateAdd(acc, rhs, "mint_add");
            else if (opname == "sub") acc = builder->CreateSub(acc, rhs, "mint_sub");
            else if (opname == "mul") acc = builder->CreateMul(acc, rhs, "mint_mul");
            else if (opname == "and") acc = builder->CreateAnd(acc, rhs, "mint_and");
            else if (opname == "or") acc = builder->CreateOr(acc, rhs, "mint_or");
            else if (opname == "xor") acc = builder->CreateXor(acc, rhs, "mint_xor");
            else if (opname == "quotient" || opname == "remainder" || opname == "modulo") {
                emitTrapUnless(builder->CreateICmpNE(rhs, ConstantInt::get(ty, 0)), "mint_div");
                if (opname == "quotient") {
                    acc = shape->is_signed ? builder->CreateSDiv(acc, rhs, "mint_quot")
                                           : builder->CreateUDiv(acc, rhs, "mint_quot");
                } else if (!shape->is_signed) {
                    acc = builder->CreateURem(acc, rhs, "mint_rem");
                } else {
                    Value* r = builder->CreateSRem(acc, rhs, "mint_rem");
                    if (opname == "modulo") {
                        // modulo takes the divisor's sign: adjust a nonzero
                        // remainder whose sign differs from the divisor's.
                        Value* nonzero = builder->CreateICmpNE(r, ConstantInt::get(ty, 0));
                        Value* sign_differs = builder->CreateICmpSLT(
                            builder->CreateXor(r, rhs), ConstantInt::get(ty, 0));
                        Value* adjust = builder->CreateAnd(nonzero, sign_differs);
                        r = builder->CreateSelect(adjust, builder->CreateAdd(r, rhs), r, "mint_mod");
                    }
                    acc = r;
                }
            } else {
                // Shifts: amounts at or beyond the width give 0 (or the sign
                // fill for a signed right shift), never an undefined shift.
                Value* width = ConstantInt::get(ty, shape->bits);
                Value* max_shift = ConstantInt::get(ty, shape->bits - 1);
                auto shift_left = [&](Value* v, Value* n) {
                    Value* in_range = builder->CreateICmpULT(n, width);
                    Value* s = builder->CreateShl(v, builder->CreateSelect(in_range, n, max_shift));
                    return builder->CreateSelect(in_range, s, ConstantInt::get(ty, 0), "mint_shl");
                };
                auto shift_right = [&](Value* v, Value* n) {
                    Value* in_range = builder->CreateICmpULT(n, width);
                    Value* clamped = builder->CreateSelect(in_range, n, max_shift);
                    if (shape->is_signed) return builder->CreateAShr(v, clamped, "mint_shr");
                    Value* s = builder->CreateLShr(v, clamped);
                    return builder->CreateSelect(in_range, s, ConstantInt::get(ty, 0), "mint_shr");
                };
                if (opname == "shl") acc = shift_left(acc, rhs);
                else if (opname == "shr") acc = shift_right(acc, rhs);
                else {
                    // arithmetic-shift: positive count shifts left, negative right.
                    Value* negative = builder->CreateICmpSLT(rhs, ConstantInt::get(ty, 0));
                    Value* left = shift_left(acc, rhs);
                    Value* right = shift_right(acc, builder->CreateNeg(rhs));
                    acc = builder->CreateSelect(negative, right, left, "mint_ash");
                }
            }
        }
        return widen(acc);
    }

ContinuationTask<TypedValue> EshkolLLVMCodeGen::codegenMachineIntegerOpTask(const eshkol_operations_t* op,
                                                             const char* operation,
                                                             const char* source_name) {
        std::vector<TypedValue> operands;
        std::vector<bool> is_literal;
        for (uint64_t i = 0; i < op->call_op.num_vars; ++i) {
            const eshkol_ast_t* arg = &op->call_op.variables[i];
            TypedValue tv = (co_await codegenTypedASTTask(arg));
            if (!tv.llvm_value) co_return TypedValue();
            operands.push_back(tv);
            is_literal.push_back(arg->type == ESHKOL_INT64);
        }
        co_return emitMachineIntegerOp(operation, source_name, operands, is_literal);
    }

const char* EshkolLLVMCodeGen::freestandingMachineIntegerCall(const std::string& func_name) {
        if (!freestanding_codegen_) return nullptr;
        const char* operation = freestandingMachineIntegerOp(func_name);
        if (!operation) return nullptr;
        if (isShadowedByLocalRuntimeBinding(func_name) ||
            global_symbol_table.count(func_name + "_func") ||
            symbol_table.count(func_name + "_func")) {
            return nullptr;
        }
        return operation;
    }

Value* EshkolLLVMCodeGen::hottOptimizedBinaryArith(const TypedValue& left, const TypedValue& right,
                                     const std::string& operation) {
        using namespace eshkol::hott;

        // Both operands must have known HoTT types
        if (!left.hasKnownType() || !right.hasKnownType()) {
            return nullptr;
        }

        // SAFETY CHECK: Don't optimize if values are tagged_value structs
        // These require runtime dispatch to extract the actual value
        if (left.llvm_value->getType() == tagged_value_type ||
            right.llvm_value->getType() == tagged_value_type) {
            return nullptr;  // Fall back to polymorphic
        }

        // Use HoTT type system for promotion
        TypeId result_type = ctx_->hottTypes().promoteForArithmetic(
            left.hott_type, right.hott_type);

        // Only optimize for known numeric types
        if (result_type != BuiltinTypes::Int64 &&
            result_type != BuiltinTypes::Float64) {
            return nullptr;
        }

        Value* left_val = left.llvm_value;
        Value* right_val = right.llvm_value;

        // Result is Int64: both operands are integers
        if (result_type == BuiltinTypes::Int64) {
            // Ensure we have i64 values (handle bool, char)
            if (left_val->getType() != int64_type) {
                left_val = builder->CreateSExt(left_val, int64_type, "sext_left");
            }
            if (right_val->getType() != int64_type) {
                right_val = builder->CreateSExt(right_val, int64_type, "sext_right");
            }

            if (operation == "div") {
                // Division by zero check - use polymorphic path which has exception handling
                return nullptr;
            }

            // Step 2a: Compile-time constant overflow detection with __int128
            if (auto* left_ci = dyn_cast<ConstantInt>(left_val)) {
                if (auto* right_ci = dyn_cast<ConstantInt>(right_val)) {
                    __int128 l = left_ci->getSExtValue();
                    __int128 r = right_ci->getSExtValue();
                    __int128 wide_result;
                    if (operation == "add") wide_result = l + r;
                    else if (operation == "sub") wide_result = l - r;
                    else if (operation == "mul") wide_result = l * r;
                    else return nullptr;

                    if (wide_result > INT64_MAX || wide_result < INT64_MIN) {
                        // Overflow — fall to polymorphic path which handles bignum promotion
                        return nullptr;
                    }
                    return packInt64ToTaggedValue(
                        ConstantInt::get(int64_type, (int64_t)wide_result), true);
                }
            }

            // Step 2b: Runtime overflow detection with LLVM intrinsics
            int op_code;
            llvm::Intrinsic::ID intrinsic_id;
            if (operation == "add") {
                op_code = 0;
                intrinsic_id = llvm::Intrinsic::sadd_with_overflow;
            } else if (operation == "sub") {
                op_code = 1;
                intrinsic_id = llvm::Intrinsic::ssub_with_overflow;
            } else if (operation == "mul") {
                op_code = 2;
                intrinsic_id = llvm::Intrinsic::smul_with_overflow;
            } else {
                return nullptr;
            }

            Function* ovf_fn = ESHKOL_GET_INTRINSIC(
                module.get(), intrinsic_id, {int64_type});
            Value* ovf_result = builder->CreateCall(ovf_fn, {left_val, right_val});
            Value* result_val = builder->CreateExtractValue(ovf_result, 0);
            Value* overflowed = builder->CreateExtractValue(ovf_result, 1);

            Function* func = builder->GetInsertBlock()->getParent();
            BasicBlock* no_ovf_bb = BasicBlock::Create(*context, "hott_no_ovf", func);
            BasicBlock* ovf_bb = BasicBlock::Create(*context, "hott_ovf", func);
            BasicBlock* merge_bb = BasicBlock::Create(*context, "hott_merge", func);

            builder->CreateCondBr(overflowed, ovf_bb, no_ovf_bb);

            // No overflow: pack as int64
            builder->SetInsertPoint(no_ovf_bb);
            Value* int_result = packInt64ToTaggedValue(result_val, true);
            builder->CreateBr(merge_bb);
            no_ovf_bb = builder->GetInsertBlock();  // may have been split

            // Overflow: promote to bignum via eshkol_bignum_from_overflow
            builder->SetInsertPoint(ovf_bb);
            Value* arena_ptr = getArenaPtr();
            // Declare eshkol_bignum_from_overflow
            auto* bn_ovf_type = FunctionType::get(
                PointerType::getUnqual(*context),
                {PointerType::getUnqual(*context), int64_type, int64_type,
                 Type::getInt32Ty(*context)}, false);
            auto* bn_ovf_fn = module->getOrInsertFunction(
                "eshkol_bignum_from_overflow", bn_ovf_type).getCallee();
            Value* bignum_ptr = builder->CreateCall(
                bn_ovf_type, bn_ovf_fn,
                {arena_ptr, left_val, right_val,
                 ConstantInt::get(Type::getInt32Ty(*context), op_code)},
                "hott_bignum");
            Value* bignum_result = packPtrToTaggedValue(bignum_ptr, ESHKOL_VALUE_HEAP_PTR);
            builder->CreateBr(merge_bb);
            ovf_bb = builder->GetInsertBlock();

            // Merge
            builder->SetInsertPoint(merge_bb);
            PHINode* phi = builder->CreatePHI(tagged_value_type, 2, "hott_arith_result");
            phi->addIncoming(int_result, no_ovf_bb);
            phi->addIncoming(bignum_result, ovf_bb);
            return phi;
        }

        // Result is Float64: at least one operand is float, or mixed int/float
        if (result_type == BuiltinTypes::Float64) {
            // Convert operands to double if needed
            Value* left_d = left_val;
            Value* right_d = right_val;

            if (isImmediateIntegerHottType(left.hott_type) ||
                left.hott_type == BuiltinTypes::Integer) {
                if (left_val->getType() != int64_type) {
                    left_val = builder->CreateSExt(left_val, int64_type);
                }
                left_d = builder->CreateSIToFP(left_val, double_type, "hott_itof_l");
            } else if (left_val->getType() != double_type) {
                left_d = builder->CreateFPExt(left_val, double_type);
            }

            if (isImmediateIntegerHottType(right.hott_type) ||
                right.hott_type == BuiltinTypes::Integer) {
                if (right_val->getType() != int64_type) {
                    right_val = builder->CreateSExt(right_val, int64_type);
                }
                right_d = builder->CreateSIToFP(right_val, double_type, "hott_itof_r");
            } else if (right_val->getType() != double_type) {
                right_d = builder->CreateFPExt(right_val, double_type);
            }

            Value* result;
            if (operation == "add") {
                result = builder->CreateFAdd(left_d, right_d, "hott_fadd");
            } else if (operation == "sub") {
                result = builder->CreateFSub(left_d, right_d, "hott_fsub");
            } else if (operation == "mul") {
                result = builder->CreateFMul(left_d, right_d, "hott_fmul");
            } else if (operation == "div") {
                // Division by zero check - use polymorphic path which has exception handling
                return nullptr;
            } else {
                return nullptr;
            }
            return packDoubleToTaggedValue(result);
        }

        return nullptr;
    }

Value* EshkolLLVMCodeGen::codegenArithmetic(const eshkol_operations_t* op, const std::string& operation) {
        return codegenArithmeticTask(op, operation).run();
    }

ContinuationTask<Value*> EshkolLLVMCodeGen::codegenArithmeticTask(const eshkol_operations_t* op, const std::string& operation) {
        // Handle unary minus: (- x) => negation
        if (op->call_op.num_vars == 1 && operation == "sub") {
            TypedValue tv = (co_await codegenTypedASTTask(&op->call_op.variables[0]));
            if (!tv.llvm_value) co_return nullptr;
            Value* tagged = typedValueToTaggedValue(tv);
            co_return polymorphicUnaryNeg(tagged);
        }

        // Handle unary plus: (+ x) => identity
        if (op->call_op.num_vars == 1 && operation == "add") {
            TypedValue tv = (co_await codegenTypedASTTask(&op->call_op.variables[0]));
            if (!tv.llvm_value) co_return nullptr;
            co_return typedValueToTaggedValue(tv);
        }

        // R7RS §6.2.6: (* z) => z (multiplicative identity)
        if (op->call_op.num_vars == 1 && operation == "mul") {
            TypedValue tv = (co_await codegenTypedASTTask(&op->call_op.variables[0]));
            if (!tv.llvm_value) co_return nullptr;
            co_return typedValueToTaggedValue(tv);
        }

        // R7RS §6.2.6: (/ z) => 1/z (multiplicative inverse)
        // Use exact integer 1 to preserve exactness through polymorphicDiv
        if (op->call_op.num_vars == 1 && operation == "div") {
            TypedValue tv = (co_await codegenTypedASTTask(&op->call_op.variables[0]));
            if (!tv.llvm_value) co_return nullptr;
            Value* tagged = typedValueToTaggedValue(tv);
            Value* one = packInt64ToTaggedValue(ConstantInt::get(int64_type, 1), true);
            co_return polymorphicDiv(one, tagged);
        }

        // R7RS §6.2.6: (+) => 0, (*) => 1 (identity elements)
        if (op->call_op.num_vars == 0) {
            if (operation == "add") co_return packInt64ToTaggedValue(ConstantInt::get(int64_type, 0), true);
            if (operation == "mul") co_return packInt64ToTaggedValue(ConstantInt::get(int64_type, 1), true);
            eshkol_warn("(-) and (/) require at least one argument");
            co_return nullptr;
        }

        if (op->call_op.num_vars < 2) {
            eshkol_warn("Arithmetic operation requires at least 2 arguments");
            co_return nullptr;
        }

        // Collect all operands with their HoTT types
        std::vector<TypedValue> typed_operands;
        for (uint64_t i = 0; i < op->call_op.num_vars; i++) {
            TypedValue tv = (co_await codegenTypedASTTask(&op->call_op.variables[i]));
            if (!tv.llvm_value) continue;
            typed_operands.push_back(tv);
        }

        if (typed_operands.empty()) co_return nullptr;

        // Check if ALL operands have known HoTT types - if so, use optimized path
        bool all_known = true;
        for (const auto& tv : typed_operands) {
            if (!tv.hasKnownType()) {
                all_known = false;
                break;
            }
        }

        if (all_known && typed_operands.size() >= 2) {
            // HoTT-optimized path: all types known at compile time
            TypedValue result = typed_operands[0];
            for (size_t i = 1; i < typed_operands.size(); i++) {
                Value* opt_result = hottOptimizedBinaryArith(result, typed_operands[i], operation);
                if (opt_result) {
                    // Update result with new HoTT type
                    eshkol::hott::TypeId new_type = ctx_->hottTypes().promoteForArithmetic(
                        result.hott_type, typed_operands[i].hott_type);
                    eshkol_value_type_t rt = (new_type == eshkol::hott::BuiltinTypes::Int64)
                        ? ESHKOL_VALUE_INT64 : ESHKOL_VALUE_DOUBLE;
                    result = TypedValue(opt_result, rt, new_type,
                                        new_type == eshkol::hott::BuiltinTypes::Int64);
                } else {
                    // Fall back to polymorphic path for this pair
                    all_known = false;
                    break;
                }
            }
            if (all_known) {
                co_return result.llvm_value;
            }
        }

        // Polymorphic fallback: convert to tagged values and use runtime dispatch
        std::vector<Value*> tagged_operands;
        for (const auto& tv : typed_operands) {
            tagged_operands.push_back(typedValueToTaggedValue(tv));
        }

        Value* result = tagged_operands[0];
        for (size_t i = 1; i < tagged_operands.size(); i++) {
            if (operation == "add") {
                result = polymorphicAdd(result, tagged_operands[i]);
            } else if (operation == "sub") {
                result = polymorphicSub(result, tagged_operands[i]);
            } else if (operation == "mul") {
                result = polymorphicMul(result, tagged_operands[i]);
            } else if (operation == "div") {
                result = polymorphicDiv(result, tagged_operands[i]);
            }
        }

        // Phase 3B: Keep result as tagged_value to preserve type information!
        // Don't unpack - variables will store tagged_value directly
        co_return result;
    }

Value* EshkolLLVMCodeGen::codegenComparison(const eshkol_operations_t* op, const std::string& operation) {
        if (op->call_op.num_vars < 2) {
            eshkol_warn("Comparison operation requires at least 2 arguments");
            return nullptr;
        }

        // 2-arg path: HoTT optimization + polymorphic fallback (existing fast path)
        if (op->call_op.num_vars == 2) {
            TypedValue left_tv = codegenTypedAST(&op->call_op.variables[0]);
            TypedValue right_tv = codegenTypedAST(&op->call_op.variables[1]);

            if (!left_tv.llvm_value || !right_tv.llvm_value) return nullptr;

            // HoTT TYPE-DIRECTED OPTIMIZATION: If both operands have known types,
            // use direct LLVM compare instructions instead of runtime dispatch
            Value* hott_result = hottOptimizedComparison(left_tv, right_tv, operation);
            if (hott_result) {
                return hott_result;
            }

            Value* left_tagged = typedValueToTaggedValue(left_tv);
            Value* right_tagged = typedValueToTaggedValue(right_tv);
            return polymorphicCompare(left_tagged, right_tagged, operation);
        }

        // R7RS §6.2.6: N-arg chained comparison
        // (op x₁ x₂ ... xₙ) ≡ (and (op x₁ x₂) (op x₂ x₃) ... (op xₙ₋₁ xₙ))
        // Each operand evaluated exactly once; short-circuit on first false.

        // Phase 1: Pre-evaluate all operands into tagged values
        std::vector<Value*> operands;
        for (uint64_t i = 0; i < op->call_op.num_vars; i++) {
            TypedValue tv = codegenTypedAST(&op->call_op.variables[i]);
            if (!tv.llvm_value) return nullptr;
            operands.push_back(typedValueToTaggedValue(tv));
        }

        Function* cur_func = builder->GetInsertBlock()->getParent();
        BasicBlock* true_bb = BasicBlock::Create(*context, "chain_true", cur_func);
        BasicBlock* false_bb = BasicBlock::Create(*context, "chain_false", cur_func);
        BasicBlock* merge_bb = BasicBlock::Create(*context, "chain_merge", cur_func);

        // Phase 2: Compile-time unrolled comparison chain with short-circuit
        for (uint64_t i = 0; i < operands.size() - 1; i++) {
            Value* cmp = polymorphicCompare(operands[i], operands[i + 1], operation);
            Value* cmp_data = safeExtractInt64(cmp);
            Value* is_false = builder->CreateICmpEQ(cmp_data,
                ConstantInt::get(int64_type, 0));

            BasicBlock* next_cmp = (i < operands.size() - 2)
                ? BasicBlock::Create(*context, "chain_next", cur_func)
                : true_bb;
            builder->CreateCondBr(is_false, false_bb, next_cmp);
            builder->SetInsertPoint(next_cmp);
        }

        // true_bb: all comparisons passed
        builder->SetInsertPoint(true_bb);
        Value* true_val = packBoolToTaggedValue(ConstantInt::get(int1_type, 1));
        builder->CreateBr(merge_bb);
        BasicBlock* true_exit = builder->GetInsertBlock();

        // false_bb: at least one comparison failed (short-circuited)
        builder->SetInsertPoint(false_bb);
        Value* false_val = packBoolToTaggedValue(ConstantInt::get(int1_type, 0));
        builder->CreateBr(merge_bb);
        BasicBlock* false_exit = builder->GetInsertBlock();

        // merge with PHI
        builder->SetInsertPoint(merge_bb);
        PHINode* result = builder->CreatePHI(tagged_value_type, 2, "chain_cmp");
        result->addIncoming(true_val, true_exit);
        result->addIncoming(false_val, false_exit);
        return result;
    }

Value* EshkolLLVMCodeGen::hottOptimizedComparison(const TypedValue& left, const TypedValue& right,
                                    const std::string& operation) {
        using namespace eshkol::hott;

        // Only optimize if both types are known
        if (!left.hasKnownType() || !right.hasKnownType()) {
            return nullptr;
        }

        // Only optimize NUMERIC comparisons. If either operand has a known
        // non-numeric type (string, char, symbol, …), the fast int/float path
        // below would coerce its raw value (e.g. a string pointer's bits) into
        // a number and silently return a wrong #f. Fall through to the
        // polymorphic path so compare() raises a proper type error instead.
        if (!isNumericType(ctx_->hottTypes(), left.hott_type) ||
            !isNumericType(ctx_->hottTypes(), right.hott_type)) {
            return nullptr;
        }

        // SAFETY CHECK: Don't optimize if values are tagged_value structs
        // These require runtime dispatch to extract the actual value
        if (left.llvm_value->getType() == tagged_value_type ||
            right.llvm_value->getType() == tagged_value_type) {
            return nullptr;  // Fall back to polymorphic
        }

        // Get promoted type for comparison
        TypeId result_type = ctx_->hottTypes().promoteForArithmetic(
            left.hott_type, right.hott_type);

        Value* left_val = left.llvm_value;
        Value* right_val = right.llvm_value;

        // Integer comparison path
        if (result_type == BuiltinTypes::Int64 || result_type == BuiltinTypes::Integer ||
            result_type == BuiltinTypes::Natural) {
            // Ensure both are i64
            if (!left_val->getType()->isIntegerTy(64)) {
                if (left_val->getType()->isDoubleTy()) {
                    left_val = builder->CreateFPToSI(left_val, int64_type, "hott_ftoi_l");
                } else {
                    return nullptr;  // Can't convert this type
                }
            }
            if (!right_val->getType()->isIntegerTy(64)) {
                if (right_val->getType()->isDoubleTy()) {
                    right_val = builder->CreateFPToSI(right_val, int64_type, "hott_ftoi_r");
                } else {
                    return nullptr;  // Can't convert this type
                }
            }

            Value* cmp_result = nullptr;
            if (operation == "lt") {
                cmp_result = builder->CreateICmpSLT(left_val, right_val, "hott_icmp_lt");
            } else if (operation == "gt") {
                cmp_result = builder->CreateICmpSGT(left_val, right_val, "hott_icmp_gt");
            } else if (operation == "le") {
                cmp_result = builder->CreateICmpSLE(left_val, right_val, "hott_icmp_le");
            } else if (operation == "ge") {
                cmp_result = builder->CreateICmpSGE(left_val, right_val, "hott_icmp_ge");
            } else if (operation == "eq") {
                cmp_result = builder->CreateICmpEQ(left_val, right_val, "hott_icmp_eq");
            }

            if (cmp_result) {
                // Pack boolean result into tagged_value
                return packBoolToTaggedValue(cmp_result);
            }
        }

        // Float comparison path
        if (result_type == BuiltinTypes::Float64 || result_type == BuiltinTypes::Real) {
            // Promote both to double
            Value* left_d = left_val;
            Value* right_d = right_val;
            if (left_d->getType()->isIntegerTy()) {
                left_d = builder->CreateSIToFP(left_d, double_type, "hott_itof_l");
            } else if (!left_d->getType()->isDoubleTy()) {
                return nullptr;  // Can't convert this type
            }
            if (right_d->getType()->isIntegerTy()) {
                right_d = builder->CreateSIToFP(right_d, double_type, "hott_itof_r");
            } else if (!right_d->getType()->isDoubleTy()) {
                return nullptr;  // Can't convert this type
            }

            Value* cmp_result = nullptr;
            if (operation == "lt") {
                cmp_result = builder->CreateFCmpOLT(left_d, right_d, "hott_fcmp_lt");
            } else if (operation == "gt") {
                cmp_result = builder->CreateFCmpOGT(left_d, right_d, "hott_fcmp_gt");
            } else if (operation == "le") {
                cmp_result = builder->CreateFCmpOLE(left_d, right_d, "hott_fcmp_le");
            } else if (operation == "ge") {
                cmp_result = builder->CreateFCmpOGE(left_d, right_d, "hott_fcmp_ge");
            } else if (operation == "eq") {
                cmp_result = builder->CreateFCmpOEQ(left_d, right_d, "hott_fcmp_eq");
            }

            if (cmp_result) {
                // Pack boolean result into tagged_value
                return packBoolToTaggedValue(cmp_result);
            }
        }

        // Unknown type combination, fall back to polymorphic
        return nullptr;
    }

std::string EshkolLLVMCodeGen::publicCalleeName(const eshkol_operations_t* op,
                                        const std::string& lowering_name) {
        if (op && op->call_op.func && op->call_op.func->type == ESHKOL_VAR &&
            op->call_op.func->variable.id && *op->call_op.func->variable.id) {
            return std::string(op->call_op.func->variable.id);
        }
        return lowering_name;
    }

Value* EshkolLLVMCodeGen::codegenStopGradient(const eshkol_operations_t* op) {
        if (op->call_op.num_vars != 1) {
            eshkol_arity_error_current("stop-gradient requires exactly 1 argument");
            return nullptr;
        }
        Value* arg = codegenAST(&op->call_op.variables[0]);
        if (!arg) return nullptr;
        Value* arg_tagged = ensureTaggedValue(arg);
        // Entry-block slots: a call inside a loop body must not grow the stack
        // once per iteration.
        Function* cur_fn = builder->GetInsertBlock()->getParent();
        IRBuilderBase::InsertPoint saved_ip = builder->saveIP();
        if (cur_fn && !cur_fn->empty()) {
            BasicBlock& entry = cur_fn->getEntryBlock();
            builder->SetInsertPoint(&entry, entry.begin());
        }
        AllocaInst* in_slot = builder->CreateAlloca(tagged_value_type, nullptr, "stop_gradient_in");
        AllocaInst* out_slot = builder->CreateAlloca(tagged_value_type, nullptr, "stop_gradient_out");
        builder->restoreIP(saved_ip);
        builder->CreateStore(arg_tagged, in_slot);
        FunctionType* ft = FunctionType::get(builder->getVoidTy(), {ptr_type, ptr_type}, false);
        FunctionCallee fn = module->getOrInsertFunction("eshkol_stop_gradient_tagged", ft);
        builder->CreateCall(fn, {in_slot, out_slot});
        return builder->CreateLoad(tagged_value_type, out_slot, "stop_gradient");
    }

Value* EshkolLLVMCodeGen::codegenNextafter(const eshkol_operations_t* op, bool up) {
        const char* fn = up ? "fl-next-up" : "fl-next-down";
        if (op->call_op.num_vars != 1) {
            eshkol_arity_error_current("%s requires exactly 1 argument", fn);
            return nullptr;
        }
        Value* arg_tv = codegenAST(&op->call_op.variables[0]);
        if (!arg_tv) return nullptr;
        Value* arg_tagged = arg_tv;

        // Reject exactly the representations extractAsDouble is unsafe or
        // meaningless for (mirrors codegenMathFunction's complex/tower/
        // tensor exclusions, plus dual/AD-node -- see the call-site
        // comment): everything else (int64, flonum, and HEAP_PTR-backed
        // exact bignum/rational) already flows safely through
        // extractAsDouble elsewhere in this file (e.g. sqrt/exp of a
        // rational), so it is allowed through unchanged.
        Value* arg_type = getTaggedValueType(arg_tagged);
        Value* arg_base_type = getBaseType(arg_type);
        Value* is_complex = builder->CreateICmpEQ(arg_base_type,
            ConstantInt::get(int8_type, ESHKOL_VALUE_COMPLEX));
        Value* is_dual = builder->CreateICmpEQ(arg_base_type,
            ConstantInt::get(int8_type, ESHKOL_VALUE_DUAL_NUMBER));
        Value* is_callable = builder->CreateICmpEQ(arg_base_type,
            ConstantInt::get(int8_type, ESHKOL_VALUE_CALLABLE));
        Value* is_tensor = isHeapSubtype(arg_tagged, HEAP_SUBTYPE_TENSOR);
        Value* is_taylor = isHeapSubtype(arg_tagged, HEAP_SUBTYPE_TAYLOR);
        Value* is_bad = builder->CreateOr(builder->CreateOr(is_complex, is_dual),
            builder->CreateOr(is_callable, builder->CreateOr(is_tensor, is_taylor)));
        Value* is_real_scalar = builder->CreateNot(is_bad);

        Function* current_func = builder->GetInsertBlock()->getParent();
        BasicBlock* ok_bb = BasicBlock::Create(*context, (std::string(fn) + "_ok").c_str(), current_func);
        BasicBlock* bad_bb = BasicBlock::Create(*context, (std::string(fn) + "_bad").c_str(), current_func);
        builder->CreateCondBr(is_real_scalar, ok_bb, bad_bb);

        builder->SetInsertPoint(bad_bb);
        ctx_->emitRaise((std::string(fn) +
            ": argument must be a real number (int, flonum, exact rational, "
            "or bignum) -- not a complex number, tensor, dual/AD-node, or "
            "Taylor tower (directed rounding is not a differentiable or "
            "vector-mapped operation)").c_str());

        builder->SetInsertPoint(ok_bb);
        Value* val = extractDoubleFromTagged(arg_tagged);
        Value* dir = ConstantFP::getInfinity(double_type, /*Negative=*/!up);
        Value* result = builder->CreateCall(mathFunc("nextafter"), {val, dir}, fn);
        return packDoubleToTaggedValue(result);
    }

Function* EshkolLLVMCodeGen::mathFunc(const std::string& name) {
        static const std::set<std::string> binary_math = {
            "pow", "atan2", "fmod", "remainder", "fmin", "fmax",
            "nextafter", "copysign", "hypot"
        };
        const bool is_binary = binary_math.count(name) != 0;
        std::vector<Type*> params(is_binary ? 2u : 1u, double_type);
        FunctionType* wanted = FunctionType::get(double_type, params, false);

        auto it = function_table.find(name);
        if (it != function_table.end() && it->second &&
            it->second->getFunctionType() == wanted) {
            return it->second;
        }

        Function* fn = is_binary
            ? eshkol::libm_codegen::binary(*module, name, double_type)
            : eshkol::libm_codegen::unary(*module, name, double_type);
        function_table[name] = fn;
        return fn;
    }

Value* EshkolLLVMCodeGen::codegenMathFunction(const eshkol_operations_t* op, const std::string& func_name) {
        if (op->call_op.num_vars != 1) {
            // Name the procedure, not the intrinsic: `(ceiling)` must say
            // "ceiling", the same word the bytecode VM's refusal uses, or the
            // two engines' diagnostics cannot be read as the same verdict.
            eshkol_arity_error_named(publicCalleeName(op, func_name).c_str(), 1,
                                     (long long)op->call_op.num_vars);
            return nullptr;
        }

        // Get argument with type information
        TypedValue arg_tv = codegenTypedAST(&op->call_op.variables[0]);
        if (!arg_tv.llvm_value) return nullptr;

        // Convert to tagged_value for runtime type detection
        Value* arg_tagged = typedValueToTaggedValue(arg_tv);
        return codegenMathFunctionOnTagged(arg_tagged, func_name);
    }

Value* EshkolLLVMCodeGen::codegenMathFunctionOnTagged(Value* arg_tagged, const std::string& func_name,
                                       bool operand_is_real) {

        // ESH-0093: while a forward-mode derivative is live, reverse-tape AD
        // nodes are frozen to jets (active gradient seed in e2) instead of
        // being mis-recorded on the tape. No-op otherwise.
        arg_tagged = autodiff_->maybeJetLiftTapeOperand(arg_tagged);

        // Extract type tag
        Value* arg_type = getTaggedValueType(arg_tagged);
        Value* arg_base_type = getBaseType(arg_type);

        // Check if argument is a dual number
        Value* arg_is_dual = builder->CreateICmpEQ(arg_base_type,
            ConstantInt::get(int8_type, ESHKOL_VALUE_DUAL_NUMBER));

        // REVERSE-MODE AD FIX: Check if argument is an AD node (for gradient/jacobian)
        Value* arg_is_ad_node = builder->CreateICmpEQ(arg_base_type,
            ConstantInt::get(int8_type, ESHKOL_VALUE_CALLABLE));

        Function* current_func = builder->GetInsertBlock()->getParent();
        BasicBlock* dual_path = BasicBlock::Create(*context, (func_name + "_dual_path").c_str(), current_func);
        BasicBlock* ad_node_path = BasicBlock::Create(*context, (func_name + "_ad_node_path").c_str(), current_func);
        BasicBlock* check_dual = BasicBlock::Create(*context, (func_name + "_check_dual").c_str(), current_func);
        BasicBlock* regular_path = BasicBlock::Create(*context, (func_name + "_regular_path").c_str(), current_func);
        BasicBlock* merge = BasicBlock::Create(*context, (func_name + "_merge").c_str(), current_func);

        // TASK #113 — COMPLEX OPERAND PATH (memory-safety class kill).
        //
        // A complex tagged value carries a HEAP POINTER in its payload. Every
        // scalar path below ends in either `extractAsDouble` or an
        // `SIToFP(unpackInt64(...))`, both of which would read that pointer's
        // bits as an IEEE double: `(sqrt (make-rectangular -1.0 0.0))` used to
        // print 73278.56614317723 and `(exp (make-rectangular 0.0 3.14159))`
        // printed +inf.0 — a different garbage value on every run, and an
        // address leak to boot. This branch is emitted FIRST, before anything
        // touches the payload, and it has exactly two outcomes:
        //
        //   * the builtin has a principal-branch complex extension: dispatch to
        //     the shared runtime core (`<eshkol/core/complex_math.h>`, the same
        //     code the VM compiles in) and return a complex;
        //   * it does not (the real-domain-only `floor`/`ceiling`/`truncate`/
        //     `round`/`fabs`/`cbrt`): raise a catchable, typed error naming the
        //     procedure.
        //
        // There is no third outcome. The pointer is never reinterpreted.
        const char* mf_cpx_suffix = eshkol::ComplexCodegen::complexRuntimeSuffix(func_name);
        BasicBlock* mf_cpx_done = BasicBlock::Create(*context, (func_name + "_cpx_done").c_str(), current_func);
        // The slot lives in the ENTRY block: this dispatch is emitted for every
        // math builtin, so a math call inside a loop body would otherwise
        // re-adjust the stack pointer on every iteration (the hazard
        // CodegenContext::emitRaiseFmt documents for its own buffer, and the
        // one the flat-RSS AOT gate watches).
        Value* mf_cpx_slot = nullptr;
        {
            IRBuilderBase::InsertPoint mf_cpx_ip = builder->saveIP();
            BasicBlock& mf_entry = current_func->getEntryBlock();
            builder->SetInsertPoint(&mf_entry, mf_entry.begin());
            mf_cpx_slot = builder->CreateAlloca(tagged_value_type, nullptr, (func_name + "_cpx_slot").c_str());
            builder->restoreIP(mf_cpx_ip);
        }
        if (!operand_is_real) {
            BasicBlock* cpx_path = BasicBlock::Create(*context, (func_name + "_cpx_path").c_str(), current_func);
            BasicBlock* cpx_cont = BasicBlock::Create(*context, (func_name + "_cpx_cont").c_str(), current_func);
            Value* arg_is_complex = builder->CreateICmpEQ(arg_base_type,
                ConstantInt::get(int8_type, ESHKOL_VALUE_COMPLEX));
            builder->CreateCondBr(arg_is_complex, cpx_path, cpx_cont);

            builder->SetInsertPoint(cpx_path);
            // ADR-0025: a complex value that carries a derivative is computed
            // by its component formula. A procedure with no formula raises; the
            // runtime kernels below read the primal and would answer with a
            // derivative of 0.
            {
                BasicBlock* cpx_carrier = BasicBlock::Create(*context, (func_name + "_cpx_carrier").c_str(), current_func);
                BasicBlock* cpx_plain = BasicBlock::Create(*context, (func_name + "_cpx_plain").c_str(), current_func);
                builder->CreateCondBr(complex_->isCarrierComplex(arg_tagged), cpx_carrier, cpx_plain);
                builder->SetInsertPoint(cpx_carrier);
                if (Value* carrier_res = complexCarrierMath(arg_tagged, func_name)) {
                    builder->CreateStore(carrier_res, mf_cpx_slot);
                    builder->CreateBr(mf_cpx_done);
                } else {
                    ctx_->emitRaise((func_name +
                        ": not differentiable through a complex argument (no derivative rule "
                        "for this procedure on complex numbers)").c_str());
                }
                builder->SetInsertPoint(cpx_plain);
            }
            if (mf_cpx_suffix) {
                Value* cpx_in = complex_->unpackComplexFromTagged(arg_tagged);
                Value* cpx_res = complex_->complexUnaryRuntime(cpx_in, mf_cpx_suffix);
                builder->CreateStore(complex_->packComplexToTagged(cpx_res), mf_cpx_slot);
                builder->CreateBr(mf_cpx_done);
            } else {
                // emitRaise() closes the block with `unreachable`, so this path
                // never reaches the merge and never needs a PHI incoming.
                ctx_->emitRaise((func_name +
                    ": argument is a complex number and this procedure is defined "
                    "on the reals only (use real-part, magnitude or angle first)").c_str());
            }
            builder->SetInsertPoint(cpx_cont);
        }

        // ESH-0186: Taylor-tower operand — route to the arbitrary-order kernel
        // before any scalar/tensor handling. Wraps the rest of the function so a
        // tower `sin`/`cos`/`exp`/`log`/... returns a tower, not a misread double.
        //
        // SW-210: the op-code comes from taylor_recurrences.def, the table the
        // runtime kernel is built from, never from a list kept here. A builtin
        // without a row used to skip this branch and answer a tower operand
        // with its primal (derivative 0); every builtin lowered through this
        // function now has one, and the route guard test keeps it that way.
        int twr_uop = eshkol_taylor_unary_opcode(func_name.c_str());
        BasicBlock* mf_twr_done = nullptr;
        Value* mf_twr_slot = nullptr;
        if (twr_uop >= 0) {
            mf_twr_done = BasicBlock::Create(*context, (func_name + "_twr_done").c_str(), current_func);
            mf_twr_slot = builder->CreateAlloca(tagged_value_type, nullptr, (func_name + "_twr_slot").c_str());
            BasicBlock* twr_path = BasicBlock::Create(*context, (func_name + "_twr_path").c_str(), current_func);
            BasicBlock* twr_cont = BasicBlock::Create(*context, (func_name + "_twr_cont").c_str(), current_func);
            Value* is_twr = isHeapSubtype(arg_tagged, HEAP_SUBTYPE_TAYLOR);
            builder->CreateCondBr(is_twr, twr_path, twr_cont);
            builder->SetInsertPoint(twr_path);
            Value* twr_res = arith_->emitTaylorUnaryCall(arg_tagged, twr_uop);
            builder->CreateStore(twr_res, mf_twr_slot);
            builder->CreateBr(mf_twr_done);
            builder->SetInsertPoint(twr_cont);
        }

        // TENSOR OPERAND PATH: a scalar math builtin applied to a *tensor* must
        // map elementwise and return a tensor. The scalar machinery below would
        // otherwise reinterpret the tensor pointer's bits as a double and return
        // a silently-wrong scalar (e.g. `(tanh (tensor 0.0 1.0))` => 1). Dispatch
        // on the operand's runtime type to the elementwise libm kernel.
        int32_t tensor_op_code = -1;
        if      (func_name == "sin")   tensor_op_code = 0;
        else if (func_name == "cos")   tensor_op_code = 1;
        else if (func_name == "tan")   tensor_op_code = 2;
        else if (func_name == "asin")  tensor_op_code = 3;
        else if (func_name == "acos")  tensor_op_code = 4;
        else if (func_name == "atan")  tensor_op_code = 5;
        else if (func_name == "sinh")  tensor_op_code = 6;
        else if (func_name == "cosh")  tensor_op_code = 7;
        else if (func_name == "tanh")  tensor_op_code = 8;
        else if (func_name == "asinh") tensor_op_code = 9;
        else if (func_name == "acosh") tensor_op_code = 10;
        else if (func_name == "atanh") tensor_op_code = 11;
        else if (func_name == "exp")   tensor_op_code = 12;
        else if (func_name == "exp2")  tensor_op_code = 13;
        else if (func_name == "log")   tensor_op_code = 14;
        else if (func_name == "log2")  tensor_op_code = 15;
        else if (func_name == "log10") tensor_op_code = 16;
        else if (func_name == "sqrt")  tensor_op_code = 17;
        else if (func_name == "cbrt")  tensor_op_code = 18;
        else if (func_name == "fabs")  tensor_op_code = 19;
        else if (func_name == "floor") tensor_op_code = 20;
        else if (func_name == "ceil")  tensor_op_code = 21;
        else if (func_name == "trunc") tensor_op_code = 22;
        else if (func_name == "round") tensor_op_code = 23;

        BasicBlock* math_done = nullptr;
        Value* math_result_slot = nullptr;
        if (tensor_op_code >= 0) {
            BasicBlock* math_tensor_path = BasicBlock::Create(*context, (func_name + "_tensor_path").c_str(), current_func);
            BasicBlock* math_scalar_entry = BasicBlock::Create(*context, (func_name + "_scalar_entry").c_str(), current_func);
            math_done = BasicBlock::Create(*context, (func_name + "_tensor_done").c_str(), current_func);
            math_result_slot = builder->CreateAlloca(tagged_value_type, nullptr, (func_name + "_tensor_result").c_str());

            Value* arg_is_tensor = isHeapSubtype(arg_tagged, HEAP_SUBTYPE_TENSOR);
            builder->CreateCondBr(arg_is_tensor, math_tensor_path, math_scalar_entry);

            builder->SetInsertPoint(math_tensor_path);
            Value* arg_slot = builder->CreateAlloca(tagged_value_type, nullptr, (func_name + "_tensor_arg").c_str());
            builder->CreateStore(arg_tagged, arg_slot);
            Value* arena_ptr_t = getArenaPtr();
            FunctionType* map_ft = FunctionType::get(ptr_type, {ptr_type, ptr_type, int32_type}, false);
            FunctionCallee map_fn = module->getOrInsertFunction("eshkol_tensor_map_libm", map_ft);
            Value* mapped = builder->CreateCall(map_fn, {arena_ptr_t, arg_slot,
                ConstantInt::get(int32_type, tensor_op_code)});
            builder->CreateStore(packPtrToTaggedValue(mapped, ESHKOL_VALUE_HEAP_PTR), math_result_slot);
            builder->CreateBr(math_done);

            builder->SetInsertPoint(math_scalar_entry);
        }

        // First check for AD node (reverse-mode AD)
        builder->CreateCondBr(arg_is_ad_node, ad_node_path, check_dual);

        // AD NODE PATH: Create new AD node for the unary operation
        builder->SetInsertPoint(ad_node_path);
        Value* ad_node_ptr_int = unpackInt64FromTaggedValue(arg_tagged);
        Value* ad_node_ptr = builder->CreateIntToPtr(ad_node_ptr_int, PointerType::getUnqual(*context));

        // Get the AD node operation type for this function
        // Every differentiable math function must have a mapping here
        uint32_t ad_op_type = 0;  // 0 = not differentiable (floor/ceil/trunc/round)
        if (func_name == "sin") ad_op_type = 6;        // AD_NODE_SIN
        else if (func_name == "cos") ad_op_type = 7;   // AD_NODE_COS
        else if (func_name == "exp") ad_op_type = 8;   // AD_NODE_EXP
        else if (func_name == "log") ad_op_type = 9;   // AD_NODE_LOG
        else if (func_name == "fabs") ad_op_type = 42;  // AD_NODE_ABS
        else if (func_name == "sqrt") ad_op_type = 41;  // AD_NODE_SQRT
        else if (func_name == "tanh") ad_op_type = 15;  // AD_NODE_TANH
        else if (func_name == "tan") ad_op_type = 54;   // AD_NODE_TAN
        else if (func_name == "asin") ad_op_type = 55;  // AD_NODE_ASIN
        else if (func_name == "acos") ad_op_type = 56;  // AD_NODE_ACOS
        else if (func_name == "atan") ad_op_type = 57;  // AD_NODE_ATAN
        else if (func_name == "sinh") ad_op_type = 58;  // AD_NODE_SINH
        else if (func_name == "cosh") ad_op_type = 59;  // AD_NODE_COSH
        else if (func_name == "asinh") ad_op_type = 60; // AD_NODE_ASINH
        else if (func_name == "acosh") ad_op_type = 61; // AD_NODE_ACOSH
        else if (func_name == "atanh") ad_op_type = 62; // AD_NODE_ATANH
        else if (func_name == "log10") ad_op_type = 63; // AD_NODE_LOG10
        else if (func_name == "log2") ad_op_type = 64;  // AD_NODE_LOG2
        else if (func_name == "exp2") ad_op_type = 65;  // AD_NODE_EXP2
        else if (func_name == "cbrt") ad_op_type = 66;  // AD_NODE_CBRT
        // floor/ceil/trunc/round have derivative 0 a.e. — not differentiable
        // neg is type 11, mapped via separate codegen path

        Value* tagged_ad_result = nullptr;
        BasicBlock* ad_node_exit = nullptr;

        if (ad_op_type != 0) {
            // Supported function: record AD node with correct operation type
            Value* ad_result_node = recordADNodeUnary(ad_op_type, ad_node_ptr);
            Value* ad_result_int = builder->CreatePtrToInt(ad_result_node, int64_type);
            tagged_ad_result = packPtrToTaggedValue(ad_result_int, ESHKOL_VALUE_CALLABLE);
            builder->CreateBr(merge);
            ad_node_exit = builder->GetInsertBlock();
        } else {
            // Unsupported function in reverse-mode AD context.
            // floor/ceil/trunc/round are non-differentiable (derivative is 0
            // almost everywhere) but they appear in perfectly normal scalar
            // code — e.g. `core/plot.esk` uses (floor ...) for terminal-bar
            // sizing, and stdlib compilation would spam the warning below for
            // every one of those calls even though they never actually touch
            // an AD node. Drop the warning to debug level; the runtime abort
            // path below still fires with a clear message if a user does in
            // fact send an AD node into one of these functions, which is the
            // right place for the diagnostic.
            eshkol_debug("function '%s' is not supported in reverse-mode AD "
                         "(gradient/jacobian) — will abort at runtime if this "
                         "code path is reached during backward pass",
                         func_name.c_str());
            // At runtime: print diagnostic and abort
            FunctionType* fprintf_type = FunctionType::get(int32_type, {ptr_type, ptr_type}, true);
            FunctionCallee fprintf_fn = module->getOrInsertFunction("fprintf", fprintf_type);
#ifdef _WIN32
            FunctionType* stream_ft = FunctionType::get(ptr_type, {}, false);
            FunctionCallee stderr_fn = module->getOrInsertFunction(eshkol::runtime::stderr_stream_symbol, stream_ft);
            Value* stderr_val = builder->CreateCall(stderr_fn, {});
#else
#ifdef __APPLE__
            const char* stderr_sym = "__stderrp";
#else
            const char* stderr_sym = "stderr";
#endif
            GlobalVariable* stderr_var = module->getGlobalVariable(stderr_sym);
            if (!stderr_var) {
                stderr_var = new GlobalVariable(*module, ptr_type, false,
                    GlobalValue::ExternalLinkage, nullptr, stderr_sym);
            }
            Value* stderr_val = builder->CreateLoad(ptr_type, stderr_var);
#endif
            Value* fmt_str = builder->CreateGlobalString(
                "Error: function '%s' does not support reverse-mode AD — cannot compute gradient\n");
            Value* fname_str = builder->CreateGlobalString(func_name);
            builder->CreateCall(fprintf_fn, {stderr_val, fmt_str, fname_str});
            FunctionType* abort_type = FunctionType::get(void_type, {}, false);
            FunctionCallee abort_fn = module->getOrInsertFunction("abort", abort_type);
            builder->CreateCall(abort_fn, {});
            builder->CreateUnreachable();
            // Block is terminated — no branch to merge, no PHI incoming from here
            // ad_node_exit remains nullptr, tagged_ad_result unused
        }

        // Check for dual number path
        builder->SetInsertPoint(check_dual);
        builder->CreateCondBr(arg_is_dual, dual_path, regular_path);
        
        // PHASE 2: Dual number path - use dual math functions
        builder->SetInsertPoint(dual_path);
        Value* arg_dual = unpackDualFromTaggedValue(arg_tagged);
        Value* dual_result = nullptr;
        if (func_name == "sin") {
            dual_result = dualSin(arg_dual);
        } else if (func_name == "cos") {
            dual_result = dualCos(arg_dual);
        } else if (func_name == "exp") {
            dual_result = dualExp(arg_dual);
        } else if (func_name == "log") {
            dual_result = dualLog(arg_dual);
        } else if (func_name == "tan") {
            dual_result = dualTan(arg_dual);
        } else if (func_name == "tanh") {
            dual_result = dualTanh(arg_dual);
        } else if (func_name == "sinh") {
            dual_result = dualSinh(arg_dual);
        } else if (func_name == "cosh") {
            dual_result = dualCosh(arg_dual);
        } else if (func_name == "fabs") {
            dual_result = dualAbs(arg_dual);
        } else if (func_name == "sqrt") {
            dual_result = dualSqrt(arg_dual);
        } else if (func_name == "asin") {
            dual_result = dualAsin(arg_dual);
        } else if (func_name == "acos") {
            dual_result = dualAcos(arg_dual);
        } else if (func_name == "atan") {
            dual_result = dualAtan(arg_dual);
        } else if (func_name == "asinh") {
            dual_result = dualAsinh(arg_dual);
        } else if (func_name == "acosh") {
            dual_result = dualAcosh(arg_dual);
        } else if (func_name == "atanh") {
            dual_result = dualAtanh(arg_dual);
        } else if (func_name == "log10") {
            dual_result = dualLog10(arg_dual);
        } else if (func_name == "log2") {
            dual_result = dualLog2(arg_dual);
        } else if (func_name == "exp2") {
            dual_result = dualExp2(arg_dual);
        } else if (func_name == "cbrt") {
            dual_result = dualCbrt(arg_dual);
        } else {
            // Non-differentiable functions (floor, ceil, trunc, round):
            // Derivative is 0 almost everywhere — this is mathematically correct
            auto [a, a_prime] = unpackDualNumber(arg_dual);
            Value* value = builder->CreateCall(mathFunc(func_name), {a});
            dual_result = packDualNumber(value, ConstantFP::get(double_type, 0.0));
        }
        Value* tagged_dual_result = packDualToTaggedValue(dual_result);
        builder->CreateBr(merge);
        
        // Regular path: unpack argument and call regular function
        builder->SetInsertPoint(regular_path);

        // For floor/ceil/trunc/round: integers and bignums are identity
        bool is_rounding_func = (func_name == "floor" || func_name == "ceil" ||
                                 func_name == "trunc" || func_name == "round");
        Value* tagged_regular_result;
        if (is_rounding_func) {
            Value* arg_is_int = builder->CreateICmpEQ(arg_base_type,
                ConstantInt::get(int8_type, ESHKOL_VALUE_INT64));
            Value* arg_is_bignum = isHeapSubtype(arg_tagged, HEAP_SUBTYPE_BIGNUM);
            Value* is_exact_int = builder->CreateOr(arg_is_int, arg_is_bignum);

            Function* rfunc = builder->GetInsertBlock()->getParent();
            BasicBlock* exact_path = BasicBlock::Create(*context, (func_name + "_exact_identity").c_str(), rfunc);
            BasicBlock* check_rational_path = BasicBlock::Create(*context, (func_name + "_check_rational").c_str(), rfunc);
            BasicBlock* rational_path = BasicBlock::Create(*context, (func_name + "_rational").c_str(), rfunc);
            BasicBlock* float_path = BasicBlock::Create(*context, (func_name + "_float_compute").c_str(), rfunc);
            BasicBlock* regular_merge = BasicBlock::Create(*context, (func_name + "_regular_merge").c_str(), rfunc);

            builder->CreateCondBr(is_exact_int, exact_path, check_rational_path);

            builder->SetInsertPoint(exact_path);
            // Return unchanged for exact integers
            builder->CreateBr(regular_merge);

            // Check for rational
            builder->SetInsertPoint(check_rational_path);
            Value* arg_is_rational = isHeapSubtype(arg_tagged, HEAP_SUBTYPE_RATIONAL);
            builder->CreateCondBr(arg_is_rational, rational_path, float_path);

            // Rational path: call eshkol_rational_floor/ceil/truncate/round
            builder->SetInsertPoint(rational_path);
            {
                // SW-29: call the TAGGED rounding entry point, not the
                // int64-returning one. The int64 variants read a rational's
                // numerator/denominator fields directly, which on the bignum
                // path are the inert 0/1 shadow — so `(floor (/ (expt 2 100) 3))`
                // returned 0 with exit 0 and no diagnostic. The exact result can
                // exceed int64, so it cannot be carried by an int64 return at
                // all; the tagged form answers with an INT64 or a bignum as the
                // value requires.
                std::string rt_name = "eshkol_rational_" +
                    (func_name == "trunc" ? std::string("truncate") : func_name) +
                    "_tagged";
                auto* rndPtrTy = PointerType::getUnqual(*context);
                Function* rat_func = module->getFunction(rt_name);
                if (!rat_func) {
                    FunctionType* rat_ft = FunctionType::get(Type::getVoidTy(*context),
                        {rndPtrTy, rndPtrTy, rndPtrTy}, false);
                    rat_func = Function::Create(rat_ft, Function::ExternalLinkage, rt_name, module.get());
                }
                // Extract rational pointer from tagged value
                Value* rat_ptr_int = unpackInt64FromTaggedValue(arg_tagged);
                Value* rat_ptr = builder->CreateIntToPtr(rat_ptr_int, rndPtrTy);
                Value* rnd_res_alloca = builder->CreateAlloca(tagged_value_type, nullptr, "rat_round_res");
                Value* rnd_arena = getArenaPtr();
                builder->CreateCall(rat_func, {rnd_arena, rat_ptr, rnd_res_alloca});
                tagged_regular_result = builder->CreateLoad(tagged_value_type, rnd_res_alloca,
                                                            "rat_round_tagged");
            }
            builder->CreateBr(regular_merge);
            BasicBlock* rational_exit = builder->GetInsertBlock();

            builder->SetInsertPoint(float_path);
            Value* arg_double = extractDoubleFromTagged(arg_tagged);
            Value* result_double;
            if (func_name == "round") {
                // R7RS: banker's rounding (round half to even) via llvm.roundeven
                Function* roundeven_fn = ESHKOL_GET_INTRINSIC(module.get(), Intrinsic::roundeven, {double_type});
                result_double = builder->CreateCall(roundeven_fn, {arg_double});
            } else {
                result_double = builder->CreateCall(mathFunc(func_name), {arg_double});
            }
            Value* float_result = packDoubleToTaggedValue(result_double);
            builder->CreateBr(regular_merge);
            BasicBlock* float_exit = builder->GetInsertBlock();

            builder->SetInsertPoint(regular_merge);
            PHINode* reg_phi = builder->CreatePHI(tagged_value_type, 3);
            reg_phi->addIncoming(arg_tagged, exact_path);
            reg_phi->addIncoming(tagged_regular_result, rational_exit);
            reg_phi->addIncoming(float_result, float_exit);
            tagged_regular_result = reg_phi;
        } else if (func_name == "sqrt" || func_name == "log") {
            // R7RS 6.2.6 numeric-tower promotion: the square root (and natural
            // log) of a NEGATIVE EXACT real is not a real number — it promotes
            // into the complex domain instead of producing an IEEE NaN:
            //     (sqrt -4) => +2.0i        (log -1) => 0+pi i
            // Promotion is exactness-aware: an inexact (double) negative keeps
            // IEEE semantics (NaN / -inf) so the documented floating-point
            // behaviour and the infinity/NaN regression suite are preserved.
            // This is the single architectural site where the real->complex
            // domain boundary lives for these unary functions.
            Value* arg_is_int = builder->CreateICmpEQ(arg_base_type,
                ConstantInt::get(int8_type, ESHKOL_VALUE_INT64));
            Value* arg_is_heap = builder->CreateICmpEQ(arg_base_type,
                ConstantInt::get(int8_type, ESHKOL_VALUE_HEAP_PTR));
            Value* arg_is_exact = builder->CreateOr(arg_is_int, arg_is_heap);
            // extractAsDouble handles int64 / double / bignum / rational and
            // may create internal blocks — call it before branching.
            Value* arg_double = arith_->extractAsDouble(arg_tagged);
            Value* is_negative = builder->CreateFCmpOLT(arg_double,
                ConstantFP::get(double_type, 0.0));
            Value* promote = builder->CreateAnd(arg_is_exact, is_negative);

            Function* mf = builder->GetInsertBlock()->getParent();
            BasicBlock* promote_bb = BasicBlock::Create(*context, (func_name + "_promote_complex").c_str(), mf);
            BasicBlock* real_bb = BasicBlock::Create(*context, (func_name + "_real_domain").c_str(), mf);
            BasicBlock* promo_merge = BasicBlock::Create(*context, (func_name + "_promo_merge").c_str(), mf);
            builder->CreateCondBr(promote, promote_bb, real_bb);

            // Complex-promotion path: x < 0, so |x| = -x.
            builder->SetInsertPoint(promote_bb);
            Value* abs_arg = builder->CreateFNeg(arg_double, "abs_arg");
            Value* cx_re;
            Value* cx_im;
            if (func_name == "sqrt") {
                // sqrt(-|x|) = 0 + sqrt(|x|) i
                cx_re = ConstantFP::get(double_type, 0.0);
                cx_im = builder->CreateCall(mathFunc("sqrt"), {abs_arg}, "promote_sqrt");
            } else {
                // log(-|x|) = log(|x|) + pi i  (principal branch)
                cx_re = builder->CreateCall(mathFunc("log"), {abs_arg}, "promote_log");
                cx_im = ConstantFP::get(double_type, 3.14159265358979323846);
            }
            Value* promoted_complex = createComplexNumber(cx_re, cx_im);
            Value* promoted_tagged = packComplexToTagged(promoted_complex);
            builder->CreateBr(promo_merge);
            BasicBlock* promote_exit = builder->GetInsertBlock();

            // Real-domain path: ordinary libm computation (non-negative input,
            // or an inexact double which keeps IEEE NaN/inf behaviour).
            builder->SetInsertPoint(real_bb);
            Value* real_tagged;
            BasicBlock* real_exit;
            if (func_name == "sqrt") {
                // MS-05 / SW-167: R7RS 6.2.6 — the square root of an exact
                // number whose root is exact must itself be exact
                // ((sqrt 16) => 4, not 4.0; (sqrt 1/4) => 1/2). `arg_is_exact`
                // is already known non-negative here (the negative-exact case
                // was carved off into promote_bb above), so this is the one
                // remaining case libm sqrt() alone cannot answer correctly.
                // eshkol_exact_sqrt_tagged owns the numerator/denominator
                // n-th-root arithmetic and falls back to the already-computed
                // double sqrt whenever the radicand is not a perfect square
                // (or perfect-square ratio) — this call never *loses*
                // information, it only *adds* exactness when available.
                Function* sf = builder->GetInsertBlock()->getParent();
                BasicBlock* exact_sqrt_bb = BasicBlock::Create(*context, "sqrt_exact_tower", sf);
                BasicBlock* double_sqrt_bb = BasicBlock::Create(*context, "sqrt_double", sf);
                BasicBlock* real_merge_bb = BasicBlock::Create(*context, "sqrt_real_merge", sf);
                builder->CreateCondBr(arg_is_exact, exact_sqrt_bb, double_sqrt_bb);

                builder->SetInsertPoint(exact_sqrt_bb);
                Value* dbl_fallback = builder->CreateCall(mathFunc("sqrt"), {arg_double}, "sqrt_dbl_fallback");
                Value* arena = getArenaPtr();
                Value* in_alloca = builder->CreateAlloca(tagged_value_type, nullptr, "sqrt_exact_in");
                Value* out_alloca = builder->CreateAlloca(tagged_value_type, nullptr, "sqrt_exact_out");
                builder->CreateStore(arg_tagged, in_alloca);
                FunctionType* exact_sqrt_ft = FunctionType::get(builder->getVoidTy(),
                    {ptr_type, ptr_type, double_type, ptr_type}, false);
                FunctionCallee exact_sqrt_fn = module->getOrInsertFunction(
                    "eshkol_exact_sqrt_tagged", exact_sqrt_ft);
                builder->CreateCall(exact_sqrt_fn, {arena, in_alloca, dbl_fallback, out_alloca});
                Value* exact_sqrt_result = builder->CreateLoad(tagged_value_type, out_alloca, "sqrt_exact_result");
                builder->CreateBr(real_merge_bb);
                BasicBlock* exact_sqrt_exit = builder->GetInsertBlock();

                // Independent libm call: arg_double dominates both edges,
                // but dbl_fallback above does not (it is only defined on the
                // exact_sqrt_bb edge), so this branch recomputes it directly
                // rather than reusing a sibling branch's SSA value.
                builder->SetInsertPoint(double_sqrt_bb);
                Value* plain_sqrt = builder->CreateCall(mathFunc("sqrt"), {arg_double}, "sqrt_plain");
                Value* double_sqrt_result = packDoubleToTaggedValue(plain_sqrt);
                builder->CreateBr(real_merge_bb);
                BasicBlock* double_sqrt_exit = builder->GetInsertBlock();

                builder->SetInsertPoint(real_merge_bb);
                PHINode* real_merge_phi = builder->CreatePHI(tagged_value_type, 2, "sqrt_real_result");
                real_merge_phi->addIncoming(exact_sqrt_result, exact_sqrt_exit);
                real_merge_phi->addIncoming(double_sqrt_result, double_sqrt_exit);
                real_tagged = real_merge_phi;
                real_exit = real_merge_bb;
            } else {
                Value* real_result = builder->CreateCall(mathFunc(func_name), {arg_double}, (func_name + "_real").c_str());
                real_tagged = packDoubleToTaggedValue(real_result);
                real_exit = builder->GetInsertBlock();
            }
            builder->CreateBr(promo_merge);
            real_exit = builder->GetInsertBlock();

            builder->SetInsertPoint(promo_merge);
            PHINode* promo_phi = builder->CreatePHI(tagged_value_type, 2, (func_name + "_promo_result").c_str());
            promo_phi->addIncoming(promoted_tagged, promote_exit);
            promo_phi->addIncoming(real_tagged, real_exit);
            tagged_regular_result = promo_phi;
        } else {
            // Non-rounding functions: always compute on double.
            //
            // Task #113 — the two-way `select(is_double, unpackDouble,
            // SIToFP(unpackInt64))` this replaces treated EVERY non-double tag
            // as an int64, so a rational or bignum operand had its heap pointer
            // sign-converted into a double: `(sin (/ 1 2))` returned
            // 0.9241426121154859 (sin of an address) instead of sin(0.5).
            // extractAsDouble dispatches on the real tag — int64, double,
            // bignum, rational, Taylor primal — and yields 0.0 for anything
            // non-numeric rather than reinterpreting a pointer. Complex is
            // already handled by the dedicated branch at the top of this
            // function and can never reach here.
            Value* arg_double = arith_->extractAsDouble(arg_tagged);
            Value* result_double = builder->CreateCall(mathFunc(func_name), {arg_double});
            tagged_regular_result = packDoubleToTaggedValue(result_double);
        }
        builder->CreateBr(merge);
        BasicBlock* regular_exit = builder->GetInsertBlock();  // captures actual exit (regular_merge for rounding, or current for non-rounding)

        // Merge paths
        builder->SetInsertPoint(merge);
        unsigned phi_count = (ad_node_exit ? 3 : 2);
        PHINode* result_phi = builder->CreatePHI(tagged_value_type, phi_count, (func_name + "_result").c_str());
        if (ad_node_exit) {
            result_phi->addIncoming(tagged_ad_result, ad_node_exit);  // AD node path (reverse-mode AD)
        }
        result_phi->addIncoming(tagged_dual_result, dual_path);   // Dual number path (forward-mode AD)
        result_phi->addIncoming(tagged_regular_result, regular_exit);  // Regular computation

        // If a tensor-operand fast path was emitted, merge the scalar result
        // with the elementwise-tensor result through math_done.
        Value* mf_final;
        if (math_done) {
            builder->CreateStore(result_phi, math_result_slot);
            builder->CreateBr(math_done);
            builder->SetInsertPoint(math_done);
            mf_final = builder->CreateLoad(tagged_value_type, math_result_slot);
        } else {
            mf_final = result_phi;
        }
        // ESH-0186: merge the tower early-path (if emitted) with the scalar tail.
        if (mf_twr_done) {
            builder->CreateStore(mf_final, mf_twr_slot);
            builder->CreateBr(mf_twr_done);
            builder->SetInsertPoint(mf_twr_done);
            mf_final = builder->CreateLoad(tagged_value_type, mf_twr_slot);
        }
        // Task #113: merge the complex early-path (always emitted) last, so it
        // is the outermost of the three operand-shape dispatches.
        builder->CreateStore(mf_final, mf_cpx_slot);
        builder->CreateBr(mf_cpx_done);
        builder->SetInsertPoint(mf_cpx_done);
        return builder->CreateLoad(tagged_value_type, mf_cpx_slot);
    }

Value* EshkolLLVMCodeGen::codegenActivationFunction(const eshkol_operations_t* op, bool relu) {
        if (op->call_op.num_vars != 1) {
            eshkol_warn("%s requires exactly 1 argument", relu ? "relu" : "sigmoid");
            return nullptr;
        }
        /* The scalar polymorphic path below is entered before the tensor
         * dispatch table and would reinterpret a tensor handle as a double.
         * Use the type-checker's annotation while it is available so tensor
         * activations retain their tensor result and AD representation. */
        const auto arg_type = inferredHottType(&op->call_op.variables[0]);
        if (arg_type == eshkol::hott::BuiltinTypes::Tensor) {
            return relu ? tensor_->tensorRelu(op) : tensor_->tensorSigmoid(op);
        }
        /* Preserve the runtime carrier (tensor/AD node/scalar). The typed
         * helper may narrow an unannotated lambda parameter before the runtime
         * subtype check, turning a tensor handle into a scalar. */
        Value* arg = codegenAST(&op->call_op.variables[0]);
        if (!arg) return nullptr;
        arg = autodiff_->maybeJetLiftTapeOperand(arg);
        Value* base = getBaseType(getTaggedValueType(arg));
        Function* fn = builder->GetInsertBlock()->getParent();
        BasicBlock* tensor_bb = BasicBlock::Create(*context, relu ? "relu_tensor" : "sigmoid_tensor", fn);
        BasicBlock* scalar_bb = BasicBlock::Create(*context, relu ? "relu_scalar" : "sigmoid_scalar", fn);
        BasicBlock* merge_bb = BasicBlock::Create(*context, relu ? "relu_merge" : "sigmoid_merge", fn);
        BasicBlock* callable_check_bb = BasicBlock::Create(*context, "activation_callable_check", fn);
        BasicBlock* ad_check_bb = BasicBlock::Create(*context, "activation_ad_check", fn);
        Value* is_tensor = isHeapSubtype(arg, HEAP_SUBTYPE_TENSOR);
        Value* activation_is_callable = builder->CreateICmpEQ(base, ConstantInt::get(int8_type, ESHKOL_VALUE_CALLABLE));
        builder->CreateCondBr(is_tensor, tensor_bb, callable_check_bb);
        builder->SetInsertPoint(callable_check_bb);
        builder->CreateCondBr(activation_is_callable, ad_check_bb, scalar_bb);
        builder->SetInsertPoint(ad_check_bb);
        BasicBlock* ad_tensor_check_bb = BasicBlock::Create(*context, "activation_ad_tensor_check", fn);
        Value* activation_is_ad = tagged_->checkCallableSubtype(arg, CALLABLE_SUBTYPE_AD_NODE);
        builder->CreateCondBr(activation_is_ad, ad_tensor_check_bb, scalar_bb);
        builder->SetInsertPoint(ad_tensor_check_bb);
        PointerType* activation_ptr_type = PointerType::getUnqual(*context);
        Value* ad_payload = builder->CreateIntToPtr(unpackInt64FromTaggedValue(arg), activation_ptr_type);
        Value* ad_tensor_value = builder->CreateLoad(activation_ptr_type,
            builder->CreateStructGEP(ad_node_type, ad_payload, 6));
        Value* is_tensor_ad = builder->CreateICmpNE(ad_tensor_value, ConstantPointerNull::get(activation_ptr_type));
        builder->CreateCondBr(is_tensor_ad, tensor_bb, scalar_bb);
        builder->SetInsertPoint(tensor_bb);
        /* TensorCodegen owns the tensor layout and AD carrier lowering. The
         * argument is a variable in the affected gradient path; re-emitting
         * that pure lookup here avoids sending its handle through scalar
         * extractAsDouble(). */
        Value* tensor_result = relu ? tensor_->tensorRelu(op) : tensor_->tensorSigmoid(op);
        builder->CreateBr(merge_bb);
        BasicBlock* tensor_exit = builder->GetInsertBlock();
        builder->SetInsertPoint(scalar_bb);
        BasicBlock* twr_bb = BasicBlock::Create(*context, relu ? "relu_taylor" : "sigmoid_taylor", fn);
        BasicBlock* check_callable = BasicBlock::Create(*context, relu ? "relu_check_callable" : "sigmoid_check_callable", fn);
        BasicBlock* check_ad = BasicBlock::Create(*context, relu ? "relu_check_ad" : "sigmoid_check_ad", fn);
        BasicBlock* ad_bb = BasicBlock::Create(*context, relu ? "relu_ad" : "sigmoid_ad", fn);
        BasicBlock* dual_check = BasicBlock::Create(*context, relu ? "relu_dual_check" : "sigmoid_dual_check", fn);
        BasicBlock* dual_bb = BasicBlock::Create(*context, relu ? "relu_dual" : "sigmoid_dual", fn);
        BasicBlock* regular_bb = BasicBlock::Create(*context, relu ? "relu_regular" : "sigmoid_regular", fn);
        Value* is_twr = isHeapSubtype(arg, HEAP_SUBTYPE_TAYLOR);
        Value* scalar_is_callable = builder->CreateICmpEQ(base, ConstantInt::get(int8_type, ESHKOL_VALUE_CALLABLE));
        Value* is_dual = builder->CreateICmpEQ(base, ConstantInt::get(int8_type, ESHKOL_VALUE_DUAL_NUMBER));
        builder->CreateCondBr(is_twr, twr_bb, check_callable);

        builder->SetInsertPoint(twr_bb);
        Value* twr_result = arith_->emitTaylorUnaryCall(arg,
            eshkol_taylor_unary_opcode(relu ? "relu" : "sigmoid"));
        builder->CreateBr(merge_bb);
        BasicBlock* twr_exit = builder->GetInsertBlock();

        builder->SetInsertPoint(check_callable);
        builder->CreateCondBr(scalar_is_callable, check_ad, dual_check);
        builder->SetInsertPoint(check_ad);
        Value* scalar_is_ad = tagged_->checkCallableSubtype(arg, CALLABLE_SUBTYPE_AD_NODE);
        builder->CreateCondBr(scalar_is_ad, ad_bb, dual_check);
        builder->SetInsertPoint(ad_bb);
        Value* ad_ptr = builder->CreateIntToPtr(unpackInt64FromTaggedValue(arg), PointerType::getUnqual(*context));
        Value* ad_node = recordADNodeUnary(relu ? 12 : 13, ad_ptr);
        Value* ad_result = packPtrToTaggedValue(builder->CreatePtrToInt(ad_node, int64_type), ESHKOL_VALUE_CALLABLE);
        builder->CreateBr(merge_bb);
        BasicBlock* ad_exit = builder->GetInsertBlock();

        BasicBlock* scalar_shape_bb = BasicBlock::Create(
            *context, relu ? "relu_scalar_shape" : "sigmoid_scalar_shape", fn);
        builder->SetInsertPoint(dual_check);
        builder->CreateCondBr(is_dual, dual_bb, scalar_shape_bb);

        // The double path below is only defined for a scalar NUMBER:
        // extractAsDouble reads the payload word, so a vector, string, cons or
        // any other heap shape would be reinterpreted as a double instead of
        // being rejected. Operand validation for the activation family belongs
        // to TensorCodegen — unpackTensorOperandChecked coerces a homogeneous
        // numeric vector to a 1-D tensor and raises a CATCHABLE type error for
        // everything it cannot (ESH-0069, tests/ml/tensor_type_guard_test.esk).
        // So anything that is not a scalar number goes to the tensor path, the
        // way it did before the activation family grew its own scalar dispatch.
        builder->SetInsertPoint(scalar_shape_bb);
        Value* is_scalar_number = builder->CreateOr(
            tagged_->isNumeric(arg),
            builder->CreateOr(isHeapSubtype(arg, HEAP_SUBTYPE_BIGNUM),
                              isHeapSubtype(arg, HEAP_SUBTYPE_RATIONAL)));
        builder->CreateCondBr(is_scalar_number, regular_bb, tensor_bb);

        builder->SetInsertPoint(dual_bb);
        Value* dual_result = relu
            ? autodiff_->dualRelu(unpackDualFromTaggedValue(arg))
            : autodiff_->dualSigmoid(unpackDualFromTaggedValue(arg));
        Value* tagged_dual = packDualToTaggedValue(dual_result);
        builder->CreateBr(merge_bb);
        BasicBlock* dual_exit = builder->GetInsertBlock();

        builder->SetInsertPoint(regular_bb);
        Value* value = arith_->extractAsDouble(arg);
        Value* regular_result;
        if (relu) {
            Value* active = builder->CreateFCmpOGT(value, ConstantFP::get(double_type, 0.0));
            regular_result = packDoubleToTaggedValue(builder->CreateSelect(active, value, ConstantFP::get(double_type, 0.0)));
        } else {
            Function* exp_fn = eshkol::libm_codegen::unary(*module, "exp", double_type);
            Value* denominator = builder->CreateFAdd(ConstantFP::get(double_type, 1.0),
                builder->CreateCall(exp_fn, {builder->CreateFNeg(value)}));
            regular_result = packDoubleToTaggedValue(builder->CreateFDiv(ConstantFP::get(double_type, 1.0), denominator));
        }
        builder->CreateBr(merge_bb);
        BasicBlock* regular_exit = builder->GetInsertBlock();

        builder->SetInsertPoint(merge_bb);
        PHINode* result = builder->CreatePHI(tagged_value_type, 5, relu ? "relu_result" : "sigmoid_result");
        result->addIncoming(tensor_result, tensor_exit);
        result->addIncoming(twr_result, twr_exit);
        result->addIncoming(ad_result, ad_exit);
        result->addIncoming(tagged_dual, dual_exit);
        result->addIncoming(regular_result, regular_exit);
        return result;
    }

eshkol_ast_t* EshkolLLVMCodeGen::actCall(const char* fn, std::initializer_list<eshkol_ast_t*> args) {
        eshkol_ast_t* ast = eshkol_alloc_symbolic_ast();
        ast->type = ESHKOL_OP;
        ast->operation.op = ESHKOL_CALL_OP;
        ast->operation.call_op.func = eshkol_make_var_ast(fn);
        ast->operation.call_op.num_vars = args.size();
        ast->operation.call_op.variables = eshkol_ast_construct_array(
            arena_allocate(get_global_arena(), args.size() * sizeof(eshkol_ast_t)), args.size());
        size_t i = 0;
        for (eshkol_ast_t* a : args) ast->operation.call_op.variables[i++] = *a;
        return ast;
    }

eshkol_ast_t* EshkolLLVMCodeGen::actNum(double v) { return eshkol_make_double_ast(v); }

const EshkolLLVMCodeGen::ActivationSpec* EshkolLLVMCodeGen::findActivation(const std::string& name) {
        // Formulas mirror lib/backend/tensor_activation_codegen.cpp exactly.
        static const ActivationSpec table[] = {
            {"relu", 1, 1, 0.0, &eshkol::TensorCodegen::tensorRelu, nullptr, nullptr},
            {"sigmoid", 1, 1, 0.0, &eshkol::TensorCodegen::tensorSigmoid, nullptr, nullptr},
            // (1/beta) * log(1 + exp(beta*x)), or x when beta*x > 20
            {"softplus", 1, 2, 1.0, &eshkol::TensorCodegen::tensorSoftplus,
             [](eshkol_ast_t* x, eshkol_ast_t* p) {
                 eshkol_ast_t* bx = actCall("*", {p, x});
                 return actCall("if", {actCall(">", {bx, actNum(20.0)}), x,
                     actCall("*", {actCall("/", {actNum(1.0), p}),
                                   actCall("log", {actCall("+", {actNum(1.0), actCall("exp", {bx})})})})});
             }, nullptr},
            // 0.5*x*(1 + tanh(sqrt(2/pi)*(x + 0.044715*x^3)))
            {"gelu", 1, 1, 0.0, &eshkol::TensorCodegen::tensorGelu,
             [](eshkol_ast_t* x, eshkol_ast_t*) {
                 eshkol_ast_t* x3 = actCall("*", {actCall("*", {x, x}), x});
                 eshkol_ast_t* inner = actCall("+", {x, actCall("*", {actNum(0.044715), x3})});
                 eshkol_ast_t* t = actCall("tanh", {actCall("*", {actNum(0.7978845608028654), inner})});
                 return actCall("*", {actCall("*", {actNum(0.5), x}), actCall("+", {actNum(1.0), t})});
             }, nullptr},
            // x if x > 0, else alpha*x (alpha 0.01)
            {"leaky-relu", 1, 2, 0.01, &eshkol::TensorCodegen::tensorLeakyRelu,
             [](eshkol_ast_t* x, eshkol_ast_t* p) {
                 return actCall("if", {actCall(">", {x, actNum(0.0)}), x, actCall("*", {p, x})});
             }, nullptr},
            // x * sigmoid(x)
            {"silu", 1, 1, 0.0, &eshkol::TensorCodegen::tensorSilu,
             [](eshkol_ast_t* x, eshkol_ast_t*) { return actCall("*", {x, actCall("sigmoid", {x})}); },
             nullptr},
            // Swish: x * sigmoid(beta*x); beta 1 is SiLU
            {"swish", 1, 2, 1.0, &eshkol::TensorCodegen::tensorSilu,
             [](eshkol_ast_t* x, eshkol_ast_t* p) {
                 return actCall("*", {x, actCall("sigmoid", {actCall("*", {p, x})})});
             },
             [](eshkol_ast_t* x, eshkol_ast_t* p) {
                 eshkol_ast_t* beta = actCall("make-tensor", {actCall("list", {eshkol_make_int_ast(1)}), p});
                 return actCall("tensor-mul", {x, actCall("sigmoid", {actCall("tensor-mul", {x, beta})})});
             }},
            // x if x > 0, else alpha*(exp(x) - 1) (alpha 1)
            {"elu", 1, 2, 1.0, &eshkol::TensorCodegen::tensorElu,
             [](eshkol_ast_t* x, eshkol_ast_t* p) {
                 return actCall("if", {actCall(">", {x, actNum(0.0)}), x,
                     actCall("*", {p, actCall("-", {actCall("exp", {x}), actNum(1.0)})})});
             }, nullptr},
            // lambda * (x if x > 0, else alpha*(exp(x) - 1))
            {"selu", 1, 1, 0.0, &eshkol::TensorCodegen::tensorSelu,
             [](eshkol_ast_t* x, eshkol_ast_t*) {
                 return actCall("*", {actNum(1.0507009873554804934193349852946),
                     actCall("if", {actCall(">", {x, actNum(0.0)}), x,
                         actCall("*", {actNum(1.6732632423543772848170429916717),
                                       actCall("-", {actCall("exp", {x}), actNum(1.0)})})})});
             }, nullptr},
            // x * tanh(log(1 + exp(x))), or x * tanh(x) when x > 20
            {"mish", 1, 1, 0.0, &eshkol::TensorCodegen::tensorMish,
             [](eshkol_ast_t* x, eshkol_ast_t*) {
                 return actCall("if", {actCall(">", {x, actNum(20.0)}),
                     actCall("*", {x, actCall("tanh", {x})}),
                     actCall("*", {x, actCall("tanh", {actCall("log", {actCall("+", {actNum(1.0), actCall("exp", {x})})})})})});
             }, nullptr},
            // x * min(max(x + 3, 0), 6) / 6
            {"hard-swish", 1, 1, 0.0, &eshkol::TensorCodegen::tensorHardSwish,
             [](eshkol_ast_t* x, eshkol_ast_t*) {
                 eshkol_ast_t* clamped = actCall("min", {actCall("max", {actCall("+", {x, actNum(3.0)}), actNum(0.0)}), actNum(6.0)});
                 return actCall("/", {actCall("*", {x, clamped}), actNum(6.0)});
             }, nullptr},
            // min(max((x + 3) / 6, 0), 1)
            {"hard-sigmoid", 1, 1, 0.0, &eshkol::TensorCodegen::tensorHardSigmoid,
             [](eshkol_ast_t* x, eshkol_ast_t*) {
                 return actCall("min", {actCall("max", {actCall("/", {actCall("+", {x, actNum(3.0)}), actNum(6.0)}), actNum(0.0)}), actNum(1.0)});
             }, nullptr},
            // max(0, x) + min(0, alpha*(exp(x/alpha) - 1)) (alpha 1)
            {"celu", 1, 2, 1.0, &eshkol::TensorCodegen::tensorCelu,
             [](eshkol_ast_t* x, eshkol_ast_t* p) {
                 return actCall("+", {actCall("max", {actNum(0.0), x}),
                     actCall("min", {actNum(0.0), actCall("*", {p,
                         actCall("-", {actCall("exp", {actCall("/", {x, p})}), actNum(1.0)})})})});
             }, nullptr},
        };
        for (const ActivationSpec& spec : table) {
            if (name == spec.name) return &spec;
        }
        return nullptr;
    }

Value* EshkolLLVMCodeGen::emitActivationOperandIsScalar(Value* arg) {
        Function* fn = builder->GetInsertBlock()->getParent();
        BasicBlock* callable_bb = BasicBlock::Create(*context, "act_callable_check", fn);
        BasicBlock* ad_bb = BasicBlock::Create(*context, "act_ad_scalar_check", fn);
        BasicBlock* done_bb = BasicBlock::Create(*context, "act_classified", fn);
        Value* base = getBaseType(getTaggedValueType(arg));
        Value* number_like = builder->CreateOr(tagged_->isNumeric(arg),
            builder->CreateOr(
                builder->CreateICmpEQ(base, ConstantInt::get(int8_type, ESHKOL_VALUE_DUAL_NUMBER)),
                builder->CreateOr(isHeapSubtype(arg, HEAP_SUBTYPE_BIGNUM),
                    builder->CreateOr(isHeapSubtype(arg, HEAP_SUBTYPE_RATIONAL),
                                      isHeapSubtype(arg, HEAP_SUBTYPE_TAYLOR)))));
        Value* is_callable = builder->CreateICmpEQ(base, ConstantInt::get(int8_type, ESHKOL_VALUE_CALLABLE));
        // The subtype probes above may have split the block, and the callable
        // subtype probe below dereferences the payload, so it may only run once
        // the value is known to be a callable.
        BasicBlock* entry_bb = builder->GetInsertBlock();
        builder->CreateCondBr(is_callable, callable_bb, done_bb);

        builder->SetInsertPoint(callable_bb);
        Value* is_ad = tagged_->checkCallableSubtype(arg, CALLABLE_SUBTYPE_AD_NODE);
        BasicBlock* callable_exit = builder->GetInsertBlock();
        builder->CreateCondBr(is_ad, ad_bb, done_bb);

        // A reverse-mode node is scalar exactly when it carries no tensor.
        builder->SetInsertPoint(ad_bb);
        PointerType* ptr_ty = PointerType::getUnqual(*context);
        Value* node = builder->CreateIntToPtr(unpackInt64FromTaggedValue(arg), ptr_ty);
        Value* tensor_value = builder->CreateLoad(ptr_ty, builder->CreateStructGEP(ad_node_type, node, 6));
        Value* scalar_ad = builder->CreateICmpEQ(tensor_value, ConstantPointerNull::get(ptr_ty));
        BasicBlock* ad_exit = builder->GetInsertBlock();
        builder->CreateBr(done_bb);

        builder->SetInsertPoint(done_bb);
        PHINode* result = builder->CreatePHI(builder->getInt1Ty(), 3, "act_is_scalar");
        result->addIncoming(number_like, entry_bb);
        result->addIncoming(ConstantInt::getFalse(*context), callable_exit);
        result->addIncoming(scalar_ad, ad_exit);
        return result;
    }

Value* EshkolLLVMCodeGen::codegenActivationFamily(const eshkol_operations_t* op, const ActivationSpec& spec) {
        const uint64_t n = op->call_op.num_vars;
        if (n < spec.min_args || n > spec.max_args) {
            if (spec.min_args == spec.max_args) {
                eshkol_arity_error_current("%s requires exactly %llu argument%s", spec.name,
                    static_cast<unsigned long long>(spec.min_args), spec.min_args == 1 ? "" : "s");
            } else {
                eshkol_arity_error_current("%s requires %llu to %llu arguments", spec.name,
                    static_cast<unsigned long long>(spec.min_args),
                    static_cast<unsigned long long>(spec.max_args));
            }
            return nullptr;
        }
        if (!spec.scalar) {
            // relu / sigmoid: dedicated scalar lowering.
            return codegenActivationFunction(op, std::string(spec.name) == "relu");
        }
        // The operand is classified at run time, never from its static type:
        // the type checker narrows an unannotated parameter to Tensor, and
        // trusting that reads a double's bit pattern as a tensor pointer.

        // Evaluate every argument once and bind it to a generated name; both
        // branches read the bindings, so no argument is evaluated twice.
        Function* fn = builder->GetInsertBlock()->getParent();
        std::vector<std::string> names;
        names.reserve(n);  // vars[i].variable.id points into these strings
        std::vector<eshkol_ast_t> vars(n);
        for (uint64_t i = 0; i < n; ++i) {
            Value* v = codegenAST(&op->call_op.variables[i]);
            if (!v) return nullptr;
            v = ensureTaggedValue(v);
            IRBuilderBase::InsertPoint saved = builder->saveIP();
            builder->SetInsertPoint(&fn->getEntryBlock(), fn->getEntryBlock().begin());
            AllocaInst* slot = builder->CreateAlloca(tagged_value_type, nullptr, "act_arg");
            builder->restoreIP(saved);
            builder->CreateStore(v, slot);
            names.push_back(std::string("__act_arg_") + std::to_string(name_uniquifier_++));
            symbol_table[names.back()] = slot;
            vars[i].type = ESHKOL_VAR;
            vars[i].variable.id = const_cast<char*>(names.back().c_str());
            vars[i].variable.data = nullptr;
        }
        struct Unbind {
            std::unordered_map<std::string, Value*>& table;
            std::vector<std::string>& names;
            ~Unbind() { for (auto& nm : names) table.erase(nm); }
        } unbind{symbol_table, names};

        Value* arg = builder->CreateLoad(tagged_value_type, symbol_table[names[0]]);
        Value* is_scalar = emitActivationOperandIsScalar(arg);
        BasicBlock* scalar_bb = BasicBlock::Create(*context, std::string(spec.name) + "_scalar", fn);
        BasicBlock* tensor_bb = BasicBlock::Create(*context, std::string(spec.name) + "_tensor", fn);
        BasicBlock* merge_bb = BasicBlock::Create(*context, std::string(spec.name) + "_merge", fn);
        builder->CreateCondBr(is_scalar, scalar_bb, tensor_bb);

        eshkol_ast_t* x = eshkol_make_var_ast(names[0].c_str());
        eshkol_ast_t* p = n > 1 ? eshkol_make_var_ast(names[1].c_str()) : actNum(spec.param_default);

        builder->SetInsertPoint(tensor_bb);
        Value* tensor_result;
        if (n > 1 && spec.tensor_with_param) {
            tensor_result = codegenAST(spec.tensor_with_param(x, p));
        } else {
            eshkol_operations_t bound = *op;
            bound.call_op.variables = vars.data();
            tensor_result = (tensor_.get()->*spec.tensor_fn)(&bound);
        }
        if (!tensor_result) return nullptr;
        tensor_result = ensureTaggedValue(tensor_result);
        builder->CreateBr(merge_bb);
        BasicBlock* tensor_exit = builder->GetInsertBlock();

        builder->SetInsertPoint(scalar_bb);
        // An activation's value is inexact, as every tensor element and the
        // relu/sigmoid scalar lowering are: (softplus 30) is 30.0, not the exact
        // operand its threshold branch returns. Multiplying by 1.0 keeps every
        // differentiation carrier intact.
        Value* scalar_result = codegenAST(actCall("*", {actNum(1.0), spec.scalar(x, p)}));
        if (!scalar_result) return nullptr;
        scalar_result = ensureTaggedValue(scalar_result);
        builder->CreateBr(merge_bb);
        BasicBlock* scalar_exit = builder->GetInsertBlock();

        builder->SetInsertPoint(merge_bb);
        PHINode* result = builder->CreatePHI(tagged_value_type, 2, std::string(spec.name) + "_result");
        result->addIncoming(tensor_result, tensor_exit);
        result->addIncoming(scalar_result, scalar_exit);
        return result;
    }

Value* EshkolLLVMCodeGen::loadSequenceElement(Value* is_tensor, Value* tagged_slots,
                               Value* elems, Value* base, Value* idx) {
        Function* f = builder->GetInsertBlock()->getParent();
        BasicBlock* tb = BasicBlock::Create(*context, "velt_t", f);
        BasicBlock* boxed_bb = BasicBlock::Create(*context, "velt_boxed", f);
        BasicBlock* numeric_bb = BasicBlock::Create(*context, "velt_numeric", f);
        BasicBlock* vb = BasicBlock::Create(*context, "velt_v", f);
        BasicBlock* mb = BasicBlock::Create(*context, "velt_m", f);
        builder->CreateCondBr(is_tensor, tb, vb);

        builder->SetInsertPoint(tb);
        builder->CreateCondBr(tagged_slots, boxed_bb, numeric_bb);

        builder->SetInsertPoint(boxed_bb);
        Value* boxed = builder->CreateLoad(tagged_value_type,
            builder->CreateGEP(tagged_value_type, elems, idx));
        builder->CreateBr(mb);
        BasicBlock* boxed_exit = builder->GetInsertBlock();

        builder->SetInsertPoint(numeric_bb);
        Value* ei = builder->CreateLoad(int64_type, builder->CreateGEP(int64_type, elems, idx));
        Value* et = packDoubleToTaggedValue(builder->CreateBitCast(ei, double_type));
        builder->CreateBr(mb);
        BasicBlock* numeric_exit = builder->GetInsertBlock();

        builder->SetInsertPoint(vb);
        Value* ev = builder->CreateLoad(tagged_value_type,
            builder->CreateGEP(tagged_value_type, base, idx));
        builder->CreateBr(mb);
        BasicBlock* vb_exit = builder->GetInsertBlock();

        builder->SetInsertPoint(mb);
        PHINode* phi = builder->CreatePHI(tagged_value_type, 3);
        phi->addIncoming(boxed, boxed_exit);
        phi->addIncoming(et, numeric_exit);
        phi->addIncoming(ev, vb_exit);
        return phi;
    }

Value* EshkolLLVMCodeGen::codegenAbs(const eshkol_operations_t* op) {
        if (op->call_op.num_vars != 1) {
            eshkol_arity_error_current("abs requires exactly 1 argument");
            return nullptr;
        }

        // Get argument with type information
        TypedValue arg_tv = codegenTypedAST(&op->call_op.variables[0]);
        if (!arg_tv.llvm_value) return nullptr;

        // Convert to tagged_value for runtime type detection
        Value* arg_tagged = typedValueToTaggedValue(arg_tv);

        // ESH-0093: while a forward-mode derivative is live, reverse-tape AD
        // nodes are frozen to jets (active gradient seed in e2) instead of
        // being mis-recorded on the tape. No-op otherwise.
        arg_tagged = autodiff_->maybeJetLiftTapeOperand(arg_tagged);

        // Extract type tag
        Value* arg_type = getTaggedValueType(arg_tagged);
        Value* arg_base_type = getBaseType(arg_type);

        // Check for AD types
        Value* arg_is_dual = builder->CreateICmpEQ(arg_base_type,
            ConstantInt::get(int8_type, ESHKOL_VALUE_DUAL_NUMBER));
        Value* arg_is_ad_node = builder->CreateICmpEQ(arg_base_type,
            ConstantInt::get(int8_type, ESHKOL_VALUE_CALLABLE));

        Function* current_func = builder->GetInsertBlock()->getParent();
        BasicBlock* ad_node_path = BasicBlock::Create(*context, "abs_ad_node", current_func);
        BasicBlock* check_taylor = BasicBlock::Create(*context, "abs_check_taylor", current_func);
        BasicBlock* taylor_path = BasicBlock::Create(*context, "abs_taylor", current_func);
        BasicBlock* check_dual = BasicBlock::Create(*context, "abs_check_dual", current_func);
        BasicBlock* dual_path = BasicBlock::Create(*context, "abs_dual", current_func);
        BasicBlock* numeric_path = BasicBlock::Create(*context, "abs_numeric", current_func);
        BasicBlock* merge = BasicBlock::Create(*context, "abs_merge", current_func);

        // SW-158 / Taylor towers must stay intact: `abs` is the R7RS entry
        // point and used to be a SEPARATE dispatch from `fabs` (which already
        // special-cases Taylor towers in codegenMathFunction's twr_uop table
        // below). The ordinary numeric abs dispatcher sees only a heap pointer,
        // and its `is_heap` branch assumes every HEAP_PTR is a bignum, so a
        // tower operand had the bignum compare/negate runtime called on its raw
        // struct bits. Peel the carrier off FIRST and route it through the same
        // eshkol_taylor_unary_tagged kernel `fabs` uses (op code 7), which
        // propagates the |x| kink (d|x|/dx = sign(x)) through every coefficient.
        builder->CreateCondBr(arith_->emitIsTaylorSingle(arg_tagged),
                              taylor_path, check_taylor);

        builder->SetInsertPoint(taylor_path);
        Value* taylor_result = arith_->emitTaylorUnaryCall(arg_tagged,
            eshkol_taylor_unary_opcode("abs"));
        builder->CreateBr(merge);
        BasicBlock* taylor_exit = builder->GetInsertBlock();

        builder->SetInsertPoint(check_taylor);
        // First check for AD node
        builder->CreateCondBr(arg_is_ad_node, ad_node_path, check_dual);

        // AD NODE PATH
        builder->SetInsertPoint(ad_node_path);
        Value* ad_node_ptr_int = unpackInt64FromTaggedValue(arg_tagged);
        Value* ad_node_ptr = builder->CreateIntToPtr(ad_node_ptr_int, PointerType::getUnqual(*context));
        Value* new_ad_node = recordADNodeUnary(42, ad_node_ptr);  // 42 = AD_NODE_ABS
        Value* new_ad_node_int = builder->CreatePtrToInt(new_ad_node, int64_type);
        Value* ad_result = packPtrToTaggedValue(new_ad_node_int, ESHKOL_VALUE_CALLABLE);
        builder->CreateBr(merge);
        BasicBlock* ad_node_exit = builder->GetInsertBlock();

        // Check for dual number
        builder->SetInsertPoint(check_dual);
        builder->CreateCondBr(arg_is_dual, dual_path, numeric_path);

        // DUAL PATH
        builder->SetInsertPoint(dual_path);
        Value* arg_dual = unpackDualFromTaggedValue(arg_tagged);
        Value* dual_result = dualAbs(arg_dual);
        Value* tagged_dual_result = packDualToTaggedValue(dual_result);
        builder->CreateBr(merge);
        BasicBlock* dual_exit = builder->GetInsertBlock();

        // NUMERIC PATH: delegate to ArithmeticCodegen::abs (handles int, double, bignum)
        builder->SetInsertPoint(numeric_path);
        Value* numeric_result = arith_->abs(arg_tagged);
        builder->CreateBr(merge);
        BasicBlock* numeric_exit = builder->GetInsertBlock();

        // Merge paths
        builder->SetInsertPoint(merge);
        PHINode* result_phi = builder->CreatePHI(tagged_value_type, 4, "abs_result");
        result_phi->addIncoming(ad_result, ad_node_exit);
        result_phi->addIncoming(tagged_dual_result, dual_exit);
        result_phi->addIncoming(taylor_result, taylor_exit);
        result_phi->addIncoming(numeric_result, numeric_exit);

        return result_phi;
    }

Value* EshkolLLVMCodeGen::codegenRound(const eshkol_operations_t* op) {
        if (op->call_op.num_vars < 1 || op->call_op.num_vars > 2) {
            // P8 axis-3 parity: this guard is as old as the handler, but
            // eshkol_warn() leaves the build succeeding and the swallowed
            // nullptr surfaces as 0 — `(round)` printed 0 rather than failing.
            // Only the diagnostic changes here; the accepted arities do not.
            eshkol_arity_error_current("round requires 1 or 2 arguments");
            return nullptr;
        }

        // Single-arg round: dispatch through codegenMathFunction for rational support
        if (op->call_op.num_vars == 1) {
            return codegenMathFunction(op, "round");
        }

        // 2-arg round with precision: always uses double arithmetic
        Value* arg = codegenAST(&op->call_op.variables[0]);
        if (!arg) return nullptr;
        Value* val = extractDoubleFromTagged(arg);

        Value* precision_arg = codegenAST(&op->call_op.variables[1]);
        if (!precision_arg) return nullptr;
        Value* precision = extractDoubleFromTagged(precision_arg);

        Value* scaled = builder->CreateFDiv(val, precision);
        // R7RS: banker's rounding (round half to even) via llvm.roundeven
        Function* roundeven_fn = ESHKOL_GET_INTRINSIC(module.get(), Intrinsic::roundeven, {double_type});
        Value* rounded = builder->CreateCall(roundeven_fn, {scaled});
        Value* result = builder->CreateFMul(rounded, precision);
        return packDoubleToTaggedValue(result);
    }

Value* EshkolLLVMCodeGen::codegenBinaryMathFunction(const eshkol_operations_t* op, const std::string& func_name) {
        if (op->call_op.num_vars != 2) {
            eshkol_arity_error_current("%s requires exactly 2 arguments", func_name.c_str());
            return nullptr;
        }

        // Get both arguments. atan2 needs typed lowering so tensor element
        // references preserve AD-node tags for reverse-mode gradients.
        Value* arg1 = nullptr;
        Value* arg2 = nullptr;
        if (func_name == "atan2") {
            TypedValue arg1_tv = codegenTypedAST(&op->call_op.variables[0]);
            TypedValue arg2_tv = codegenTypedAST(&op->call_op.variables[1]);
            if (!arg1_tv.llvm_value || !arg2_tv.llvm_value) return nullptr;
            arg1 = typedValueToTaggedValue(arg1_tv);
            arg2 = typedValueToTaggedValue(arg2_tv);
        } else {
            arg1 = codegenAST(&op->call_op.variables[0]);
            arg2 = codegenAST(&op->call_op.variables[1]);
        }
        if (!arg1 || !arg2) return nullptr;
        return codegenBinaryMathFunctionOnTagged(arg1, arg2, func_name);
    }

Value* EshkolLLVMCodeGen::codegenBinaryMathFunctionOnTagged(Value* arg1, Value* arg2, const std::string& func_name) {

        // atan2 of a derivative carrier. A Taylor carrier (a tower or a level)
        // or a forward jet in either argument takes the carrier ring's atan2
        // in the runtime kernel (SW-210): sigma*atan(y/x or x/y) + const, the
        // atan recurrence on the better-conditioned quotient, in the full
        // algebra of each carrier. The first-order dual branch this replaced
        // read one tangent: a tower lost its higher coefficients and a nested
        // `derivative` its mixed term, both answering 0.
        if (func_name == "atan2") {
            Function* twr_fn = builder->GetInsertBlock()->getParent();
            BasicBlock* twr_bb = BasicBlock::Create(*context, "atan2_taylor", twr_fn);
            BasicBlock* twr_cont = BasicBlock::Create(*context, "atan2_not_taylor", twr_fn);
            BasicBlock* twr_join = BasicBlock::Create(*context, "atan2_join", twr_fn);
            Value* a1_base = getBaseType(getTaggedValueType(arg1));
            Value* a2_base = getBaseType(getTaggedValueType(arg2));
            auto base_is = [&](Value* base, int tag) {
                return builder->CreateICmpEQ(base, ConstantInt::get(int8_type, tag));
            };
            Value* any_jet = builder->CreateOr(base_is(a1_base, ESHKOL_VALUE_DUAL_NUMBER),
                                               base_is(a2_base, ESHKOL_VALUE_DUAL_NUMBER));
            Value* any_tape = builder->CreateOr(base_is(a1_base, ESHKOL_VALUE_CALLABLE),
                                                base_is(a2_base, ESHKOL_VALUE_CALLABLE));
            Value* to_kernel = builder->CreateOr(arith_->emitIsTaylorCheck(arg1, arg2),
                builder->CreateAnd(any_jet, builder->CreateNot(any_tape)));
            builder->CreateCondBr(to_kernel, twr_bb, twr_cont);
            builder->SetInsertPoint(twr_bb);
            Value* twr_res = arith_->emitTaylorBinaryCall(arg1, arg2,
                eshkol_taylor_binary_opcode("atan2"));
            BasicBlock* twr_exit = builder->GetInsertBlock();
            builder->CreateBr(twr_join);
            builder->SetInsertPoint(twr_cont);
            Value* plain_res = codegenAtan2NonTaylor(arg1, arg2);
            BasicBlock* plain_exit = builder->GetInsertBlock();
            builder->CreateBr(twr_join);
            builder->SetInsertPoint(twr_join);
            PHINode* twr_phi = builder->CreatePHI(tagged_value_type, 2, "atan2_value");
            twr_phi->addIncoming(twr_res, twr_exit);
            twr_phi->addIncoming(plain_res, plain_exit);
            return twr_phi;
        }

        // Convert to double
        Value* val1 = extractDoubleFromTagged(arg1);
        Value* val2 = extractDoubleFromTagged(arg2);

        // Call the function
        Value* result = builder->CreateCall(mathFunc(func_name), {val1, val2});
        return packDoubleToTaggedValue(result);
    }

Value* EshkolLLVMCodeGen::codegenAtan2NonTaylor(Value* arg1, Value* arg2) {
        const std::string func_name = "atan2";
        {
            Value* arg1_base = getBaseType(getTaggedValueType(arg1));
            Value* arg2_base = getBaseType(getTaggedValueType(arg2));
            Value* arg1_is_ad = builder->CreateICmpEQ(arg1_base,
                ConstantInt::get(int8_type, ESHKOL_VALUE_CALLABLE));
            Value* arg2_is_ad = builder->CreateICmpEQ(arg2_base,
                ConstantInt::get(int8_type, ESHKOL_VALUE_CALLABLE));
            Value* any_ad = builder->CreateOr(arg1_is_ad, arg2_is_ad);

            Function* outer_func = builder->GetInsertBlock()->getParent();
            BasicBlock* ad_bb = BasicBlock::Create(*context, "atan2_ad", outer_func);
            BasicBlock* check_dual_bb = BasicBlock::Create(*context, "atan2_check_dual", outer_func);
            BasicBlock* normal_bb = BasicBlock::Create(*context, "atan2_normal", outer_func);
            BasicBlock* merge_bb = BasicBlock::Create(*context, "atan2_merge", outer_func);
            builder->CreateCondBr(any_ad, ad_bb, check_dual_bb);

            auto as_ad_node = [&](Value* tagged, Value* base, const std::string& prefix) -> Value* {
                Function* func = builder->GetInsertBlock()->getParent();
                BasicBlock* callable_bb = BasicBlock::Create(*context, prefix + "_callable", func);
                BasicBlock* numeric_bb = BasicBlock::Create(*context, prefix + "_numeric", func);
                BasicBlock* node_merge = BasicBlock::Create(*context, prefix + "_merge", func);
                Value* is_callable = builder->CreateICmpEQ(base,
                    ConstantInt::get(int8_type, ESHKOL_VALUE_CALLABLE));
                builder->CreateCondBr(is_callable, callable_bb, numeric_bb);

                builder->SetInsertPoint(callable_bb);
                Value* ptr_int = unpackInt64FromTaggedValue(tagged);
                Value* node_ptr = builder->CreateIntToPtr(ptr_int, PointerType::getUnqual(*context));
                builder->CreateBr(node_merge);
                BasicBlock* callable_exit = builder->GetInsertBlock();

                builder->SetInsertPoint(numeric_bb);
                Value* numeric = extractDoubleFromTagged(tagged);
                Value* const_node = autodiff_->createADConstant(numeric);
                builder->CreateBr(node_merge);
                BasicBlock* numeric_exit = builder->GetInsertBlock();

                builder->SetInsertPoint(node_merge);
                PHINode* phi = builder->CreatePHI(ptr_type, 2, prefix + "_node");
                phi->addIncoming(node_ptr, callable_exit);
                phi->addIncoming(const_node, numeric_exit);
                return phi;
            };

            builder->SetInsertPoint(ad_bb);
            Value* y_node = as_ad_node(arg1, arg1_base, "atan2_y_ad");
            Value* x_node = as_ad_node(arg2, arg2_base, "atan2_x_ad");
            Value* ad_result_node = autodiff_->recordADNodeBinary(AD_NODE_ATAN2, y_node, x_node);
            Value* ad_result_int = builder->CreatePtrToInt(ad_result_node, int64_type);
            Value* ad_tagged = packPtrToTaggedValue(ad_result_int, ESHKOL_VALUE_CALLABLE);
            BasicBlock* ad_exit = builder->GetInsertBlock();
            builder->CreateBr(merge_bb);

            builder->SetInsertPoint(check_dual_bb);
            builder->CreateBr(normal_bb);

            builder->SetInsertPoint(normal_bb);
            Value* val1 = extractDoubleFromTagged(arg1);
            Value* val2 = extractDoubleFromTagged(arg2);
            Value* result = builder->CreateCall(mathFunc(func_name), {val1, val2});
            Value* normal_tagged = packDoubleToTaggedValue(result);
            BasicBlock* normal_exit = builder->GetInsertBlock();
            builder->CreateBr(merge_bb);

            builder->SetInsertPoint(merge_bb);
            PHINode* phi = builder->CreatePHI(tagged_value_type, 2, "atan2_result");
            phi->addIncoming(ad_tagged, ad_exit);
            phi->addIncoming(normal_tagged, normal_exit);
            return phi;
        }

        // Convert to double
        Value* val1 = extractDoubleFromTagged(arg1);
        Value* val2 = extractDoubleFromTagged(arg2);

        // Call the function
        Value* result = builder->CreateCall(mathFunc(func_name), {val1, val2});
        return packDoubleToTaggedValue(result);
    }

Value* EshkolLLVMCodeGen::codegenModulo(const eshkol_operations_t* op) {
        if (op->call_op.num_vars != 2) {
            eshkol_arity_error_current("modulo requires exactly 2 arguments");
            return nullptr;
        }

        TypedValue tv1 = codegenTypedAST(&op->call_op.variables[0]);
        TypedValue tv2 = codegenTypedAST(&op->call_op.variables[1]);
        if (!tv1.llvm_value || !tv2.llvm_value) return nullptr;

        Value* arg1 = typedValueToTaggedValue(tv1);
        Value* arg2 = typedValueToTaggedValue(tv2);

        // DUAL NUMBER FAST PATH (forward-mode AD): if either operand is a
        // dual, route through fmod on the primals and keep the left's
        // tangent. Modulo is piecewise linear with slope 1 in x between
        // discontinuities, so d/dx (mod x c) = 1 almost everywhere.
        // Without this branch, unpackInt64FromTaggedValue below would
        // read the dual's heap-pointer data field as a raw int and SRem
        // garbage / crash downstream consumers expecting a dual result.
        Value* arg1_base = tagged_->getBaseType(tagged_->getType(arg1));
        Value* arg2_base = tagged_->getBaseType(tagged_->getType(arg2));
        Value* arg1_is_dual = builder->CreateICmpEQ(arg1_base,
            ConstantInt::get(int8_type, ESHKOL_VALUE_DUAL_NUMBER));
        Value* arg2_is_dual = builder->CreateICmpEQ(arg2_base,
            ConstantInt::get(int8_type, ESHKOL_VALUE_DUAL_NUMBER));
        Value* any_dual_mod = builder->CreateOr(arg1_is_dual, arg2_is_dual);

        Function* mod_outer = builder->GetInsertBlock()->getParent();
        BasicBlock* dual_mod_bb       = BasicBlock::Create(*context, "mod_dual",       mod_outer);
        BasicBlock* normal_mod_bb     = BasicBlock::Create(*context, "mod_normal",     mod_outer);
        BasicBlock* mod_outer_merge   = BasicBlock::Create(*context, "mod_outer_merge", mod_outer);
        builder->CreateCondBr(any_dual_mod, dual_mod_bb, normal_mod_bb);

        // Dual path — compute primals, fmod, repack with left's tangent.
        builder->SetInsertPoint(dual_mod_bb);
        Value* l_primal = arith_->extractAsDouble(arg1);
        Value* r_primal = arith_->extractAsDouble(arg2);
        Value* mod_primal = builder->CreateFRem(l_primal, r_primal, "mod_dual_primal");
        Value* l_dbl_for_dual = builder->CreateICmpEQ(arg1_base,
            ConstantInt::get(int8_type, ESHKOL_VALUE_DOUBLE));
        Value* l_dual = arith_->convertToDual(arg1, arg1_is_dual, l_dbl_for_dual);
        Value* l_tangent = builder->CreateExtractValue(l_dual, {1}, "mod_l_tangent");
        Value* result_dual = ConstantAggregateZero::get(ctx_->dualNumberType()) /* ESH-0117: zero-fills fields 4-7 */;
        Value* mod_dzero = ConstantFP::get(double_type, 0.0);
        result_dual = builder->CreateInsertValue(result_dual, mod_primal, {0});
        result_dual = builder->CreateInsertValue(result_dual, l_tangent, {1});
        // 2nd-order dual: zero e2 / e1e2 slots (avoid poison).
        result_dual = builder->CreateInsertValue(result_dual, mod_dzero, {2});
        result_dual = builder->CreateInsertValue(result_dual, mod_dzero, {3});
        Value* mod_dual_tagged = autodiff_->packDualToTagged(result_dual);
        BasicBlock* dual_exit_mod = builder->GetInsertBlock();
        builder->CreateBr(mod_outer_merge);

        // Normal path: continue with the original codegen below.
        builder->SetInsertPoint(normal_mod_bb);

        Value* zero = ConstantInt::get(int64_type, 0);
        Function* func = builder->GetInsertBlock()->getParent();
        BasicBlock* zero_bb = BasicBlock::Create(*context, "mod_zero", func);
        BasicBlock* safe_bb = BasicBlock::Create(*context, "mod_safe", func);
        // The divide-by-zero test is per-representation and is now emitted on
        // the int64 and flonum paths individually: a DOUBLE tagged value's
        // raw int64 storage field is its BIT PATTERN, not its numeric value,
        // so a single shared integer comparison cannot serve both (it also
        // sent every flonum operand into the int64 SRem path, which is what
        // made (modulo 5.5 2.0) return garbage). Enter the dispatch here and
        // let each representation raise for itself.
        builder->CreateBr(safe_bb);

        // Division by zero path - raise exception
        builder->SetInsertPoint(zero_bb);
        {
            // Get or declare eshkol_raise function
            Function* raise_func = module->getFunction("eshkol_raise");
            if (!raise_func) {
                FunctionType* raise_type = FunctionType::get(builder->getVoidTy(), {builder->getPtrTy()}, false);
                raise_func = Function::Create(raise_type, Function::ExternalLinkage, "eshkol_raise", module.get());
                raise_func->setDoesNotReturn();
            }
            // Get or declare eshkol_make_exception_with_header function
            Function* make_exc_func = module->getFunction("eshkol_make_exception_with_header");
            if (!make_exc_func) {
                FunctionType* make_type = FunctionType::get(builder->getPtrTy(),
                    {builder->getInt32Ty(), builder->getPtrTy()}, false);
                make_exc_func = Function::Create(make_type, Function::ExternalLinkage,
                    "eshkol_make_exception_with_header", module.get());
            }
            // Create error message and exception
            Value* error_msg = codegenString("division by zero");
            Value* exc_type = ConstantInt::get(builder->getInt32Ty(), ESHKOL_EXCEPTION_DIVIDE_BY_ZERO);
            Value* exception = builder->CreateCall(make_exc_func, {exc_type, error_msg});
            builder->CreateCall(raise_func, {exception});
        }
        builder->CreateUnreachable();

        // Safe path — first check for bignum operands and dispatch through
        // the C runtime, then fall through to the int64 SRem fast path.
        //
        // BIGNUM DISPATCH (#221 root cause): without this, both operands go
        // through unpackInt64FromTaggedValue, which for a HEAP_PTR bignum
        // returns the raw pointer / int64 storage field (NOT the actual
        // numeric value).  SRem on those bits silently produces garbage —
        // commonly a small multiple of the input pattern — so user code like
        //   (modulo (* big-int 2) (expt 2 64))
        // returned ~32-bit truncated values, breaking any 64-bit modular
        // arithmetic (FNV-1a hash, CRT solvers, ...).
        builder->SetInsertPoint(safe_bb);

        Value* any_bignum = arith_->emitIsBignumCheck(arg1, arg2);
        BasicBlock* bn_bb  = BasicBlock::Create(*context, "mod_bignum",   func);
        BasicBlock* i128_bb = BasicBlock::Create(*context, "mod_i128",     func);
        BasicBlock* chk_bb = BasicBlock::Create(*context, "mod_check_dbl", func);
        BasicBlock* dbl_bb = BasicBlock::Create(*context, "mod_double",   func);
        BasicBlock* int_bb = BasicBlock::Create(*context, "mod_int",      func);
        BasicBlock* mrg_bb = BasicBlock::Create(*context, "mod_merge",    func);
        Value* any_i128 = arith_->emitIsI128Check(arg1, arg2);
        BasicBlock* check_i128_bb = BasicBlock::Create(*context, "mod_check_i128", func);
        builder->CreateCondBr(any_i128, i128_bb, check_i128_bb);

        builder->SetInsertPoint(i128_bb);
        Value* i128_result = arith_->emitI128BinaryCall(arg1, arg2, 6);
        BasicBlock* i128_exit = builder->GetInsertBlock();
        builder->CreateBr(mrg_bb);

        builder->SetInsertPoint(check_i128_bb);
        builder->CreateCondBr(any_bignum, bn_bb, chk_bb);

        // Bignum path: eshkol_bignum_binary_tagged op=4 → mod
        builder->SetInsertPoint(bn_bb);
        Value* bn_result = arith_->emitBignumBinaryCall(arg1, arg2, 4);
        BasicBlock* bn_exit = builder->GetInsertBlock();
        builder->CreateBr(mrg_bb);

        // FLONUM DISPATCH: an inexact operand makes the result inexact (R7RS
        // exactness contagion), so `modulo` on a flonum must be the FLOORED
        // remainder computed in double precision. Previously there was NO
        // flonum path at all: both operands went through
        // unpackInt64FromTaggedValue, so (modulo 5.5 2.0) took the SRem of two
        // IEEE-754 bit patterns and returned a huge meaningless integer.
        // R7RS 6.2.6 defines modulo/floor-remainder on integers, and an
        // integral flonum IS an integer ((integer? 3.0) is #t), so this path
        // is required for conformance, not just for the non-integral case.
        builder->SetInsertPoint(chk_bb);
        Value* mod_l_is_dbl = builder->CreateICmpEQ(arg1_base,
            ConstantInt::get(int8_type, ESHKOL_VALUE_DOUBLE));
        Value* mod_r_is_dbl = builder->CreateICmpEQ(arg2_base,
            ConstantInt::get(int8_type, ESHKOL_VALUE_DOUBLE));
        Value* mod_any_dbl = builder->CreateOr(mod_l_is_dbl, mod_r_is_dbl, "mod_any_double");
        builder->CreateCondBr(mod_any_dbl, dbl_bb, int_bb);

        // Flonum path — floored remainder: frem is C's fmod (TRUNCATED, sign
        // of the dividend); fold it into the divisor's sign so the result
        // matches R7RS `modulo` / `floor-remainder`.
        builder->SetInsertPoint(dbl_bb);
        Value* mod_a_dbl = arith_->extractAsDouble(arg1);
        Value* mod_b_dbl = arith_->extractAsDouble(arg2);
        Value* dzero = ConstantFP::get(double_type, 0.0);
        // R7RS 6.2.6: it is an error if the divisor is zero. Raise, exactly as
        // the int64 path does (and as the bytecode VM does), rather than
        // quietly answering +nan.0.
        BasicBlock* dbl_safe_bb = BasicBlock::Create(*context, "mod_double_safe", func);
        builder->CreateCondBr(builder->CreateFCmpOEQ(mod_b_dbl, dzero, "mod_dbl_zero_check"),
                              zero_bb, dbl_safe_bb);
        builder->SetInsertPoint(dbl_safe_bb);
        Value* dbl_rem = builder->CreateFRem(mod_a_dbl, mod_b_dbl, "mod_fmod");
        Value* dbl_rem_neg = builder->CreateFCmpOLT(dbl_rem, dzero, "mod_dbl_rem_neg");
        Value* dbl_div_neg = builder->CreateFCmpOLT(mod_b_dbl, dzero, "mod_dbl_div_neg");
        Value* dbl_signs_differ = builder->CreateXor(dbl_rem_neg, dbl_div_neg,
                                                     "mod_dbl_signs_differ");
        Value* dbl_rem_nonzero = builder->CreateFCmpONE(dbl_rem, dzero, "mod_dbl_rem_nonzero");
        Value* dbl_need_adjust = builder->CreateAnd(dbl_signs_differ, dbl_rem_nonzero,
                                                    "mod_dbl_need_adjust");
        Value* dbl_adjusted = builder->CreateFAdd(dbl_rem, mod_b_dbl, "mod_dbl_adjusted");
        Value* dbl_mod = builder->CreateSelect(dbl_need_adjust, dbl_adjusted, dbl_rem,
                                               "mod_dbl_result");
        Value* dbl_mod_tagged = packDoubleToTaggedValue(dbl_mod);
        BasicBlock* dbl_exit = builder->GetInsertBlock();
        builder->CreateBr(mrg_bb);

        // Int64 fast path — Scheme's modulo: result has same sign as divisor.
        builder->SetInsertPoint(int_bb);
        Value* int_val1 = unpackInt64FromTaggedValue(arg1);
        Value* int_val2 = unpackInt64FromTaggedValue(arg2);
        BasicBlock* int_safe_bb = BasicBlock::Create(*context, "mod_int_safe", func);
        builder->CreateCondBr(builder->CreateICmpEQ(int_val2, zero, "mod_zero_check"),
                              zero_bb, int_safe_bb);
        builder->SetInsertPoint(int_safe_bb);
        // Audit M4 (P0), mirroring remainder()/quotient(): SRem of INT64_MIN by
        // -1 is undefined behavior in LLVM (SIGFPE on x86). The mathematical
        // result is 0 and SRem(x, 1) == 0, so sanitize the divisor to 1 in
        // exactly that case; no other input changes.
        {
            Value* mod_is_min = builder->CreateICmpEQ(int_val1,
                ConstantInt::get(int64_type, INT64_MIN));
            Value* mod_is_neg1 = builder->CreateICmpEQ(int_val2,
                ConstantInt::get(int64_type, -1));
            int_val2 = builder->CreateSelect(
                builder->CreateAnd(mod_is_min, mod_is_neg1),
                ConstantInt::get(int64_type, 1), int_val2);
        }
        Value* rem = builder->CreateSRem(int_val1, int_val2, "remainder");
        Value* rem_neg = builder->CreateICmpSLT(rem, zero, "rem_neg");
        Value* div_neg = builder->CreateICmpSLT(int_val2, zero, "div_neg");
        Value* signs_differ = builder->CreateXor(rem_neg, div_neg, "signs_differ");
        Value* rem_nonzero = builder->CreateICmpNE(rem, zero, "rem_nonzero");
        Value* need_adjust = builder->CreateAnd(signs_differ, rem_nonzero, "need_adjust");
        Value* adjusted = builder->CreateAdd(rem, int_val2, "adjusted");
        Value* int_rem = builder->CreateSelect(need_adjust, adjusted, rem, "modulo_result");
        Value* int_tagged = packInt64ToTaggedValue(int_rem, true);
        BasicBlock* int_exit = builder->GetInsertBlock();
        builder->CreateBr(mrg_bb);

        // Merge (bn vs flonum vs int paths).
        builder->SetInsertPoint(mrg_bb);
        PHINode* result_phi = builder->CreatePHI(tagged_value_type, 4, "modulo_phi");
        result_phi->addIncoming(i128_result, i128_exit);
        result_phi->addIncoming(bn_result, bn_exit);
        result_phi->addIncoming(dbl_mod_tagged, dbl_exit);
        result_phi->addIncoming(int_tagged, int_exit);
        BasicBlock* normal_exit_mod = builder->GetInsertBlock();
        builder->CreateBr(mod_outer_merge);

        // Outer merge (dual vs normal).
        builder->SetInsertPoint(mod_outer_merge);
        PHINode* outer_phi = builder->CreatePHI(tagged_value_type, 2, "modulo_outer_phi");
        outer_phi->addIncoming(mod_dual_tagged, dual_exit_mod);
        outer_phi->addIncoming(result_phi, normal_exit_mod);
        return outer_phi;
    }

Value* EshkolLLVMCodeGen::codegenRemainder(const eshkol_operations_t* op) {
        if (op->call_op.num_vars != 2) {
            eshkol_arity_error_current("remainder requires exactly 2 arguments");
            return nullptr;
        }

        // Use ArithmeticCodegen which has division-by-zero checks
        TypedValue tv1 = codegenTypedAST(&op->call_op.variables[0]);
        TypedValue tv2 = codegenTypedAST(&op->call_op.variables[1]);
        if (!tv1.llvm_value || !tv2.llvm_value) return nullptr;

        Value* arg1 = typedValueToTaggedValue(tv1);
        Value* arg2 = typedValueToTaggedValue(tv2);

        return arith_->remainder(arg1, arg2);
    }

Value* EshkolLLVMCodeGen::codegenQuotient(const eshkol_operations_t* op) {
        if (op->call_op.num_vars != 2) {
            eshkol_arity_error_current("quotient requires exactly 2 arguments");
            return nullptr;
        }

        // Use ArithmeticCodegen which has division-by-zero checks
        TypedValue tv1 = codegenTypedAST(&op->call_op.variables[0]);
        TypedValue tv2 = codegenTypedAST(&op->call_op.variables[1]);
        if (!tv1.llvm_value || !tv2.llvm_value) return nullptr;

        Value* arg1 = typedValueToTaggedValue(tv1);
        Value* arg2 = typedValueToTaggedValue(tv2);

        return arith_->quotient(arg1, arg2);
    }

Value* EshkolLLVMCodeGen::toAbsInt64(Value* val) {
        if (val->getType()->isDoubleTy()) {
            val = builder->CreateFPToSI(val, int64_type);
        } else if (val->getType() == tagged_value_type) {
            Value* extracted = extractDoubleFromTagged(val);
            val = builder->CreateFPToSI(extracted, int64_type);
        }
        Value* zero = ConstantInt::get(int64_type, 0);
        Value* is_neg = builder->CreateICmpSLT(val, zero);
        return builder->CreateSelect(is_neg, builder->CreateNeg(val), val);
    }

Value* EshkolLLVMCodeGen::emitGCDPair(Value* a, Value* b) {
        Value* zero = ConstantInt::get(int64_type, 0);
        Function* current_func = builder->GetInsertBlock()->getParent();
        BasicBlock* entry_bb = builder->GetInsertBlock();
        BasicBlock* loop_bb = BasicBlock::Create(*context, "gcd_loop", current_func);
        BasicBlock* exit_bb = BasicBlock::Create(*context, "gcd_exit", current_func);

        builder->CreateBr(loop_bb);
        builder->SetInsertPoint(loop_bb);

        PHINode* a_phi = builder->CreatePHI(int64_type, 2, "gcd_a");
        PHINode* b_phi = builder->CreatePHI(int64_type, 2, "gcd_b");
        a_phi->addIncoming(a, entry_bb);
        b_phi->addIncoming(b, entry_bb);

        Value* b_is_zero = builder->CreateICmpEQ(b_phi, zero);
        BasicBlock* continue_bb = BasicBlock::Create(*context, "gcd_continue", current_func);
        builder->CreateCondBr(b_is_zero, exit_bb, continue_bb);

        builder->SetInsertPoint(continue_bb);
        Value* new_a = b_phi;
        Value* new_b = builder->CreateSRem(a_phi, b_phi);
        a_phi->addIncoming(new_a, continue_bb);
        b_phi->addIncoming(new_b, continue_bb);
        builder->CreateBr(loop_bb);

        builder->SetInsertPoint(exit_bb);
        return a_phi;
    }

Value* EshkolLLVMCodeGen::codegenGCD(const eshkol_operations_t* op) {
        // (gcd) → 0
        if (op->call_op.num_vars == 0) {
            return ConstantInt::get(int64_type, 0);
        }

        std::vector<TypedValue> args;
        args.reserve(op->call_op.num_vars);
        bool has_tagged_operand = false;
        for (uint64_t i = 0; i < op->call_op.num_vars; i++) {
            TypedValue tv = codegenTypedAST(&op->call_op.variables[i]);
            if (!tv.llvm_value) return nullptr;
            has_tagged_operand = has_tagged_operand ||
                                 tv.llvm_value->getType() == tagged_value_type;
            args.push_back(tv);
        }

        // GCD has no meaningful continuous derivative. If any operand is
        // dual, compute gcd on truncated primals and return a dual with a
        // zero tangent so downstream AD code keeps receiving a dual value.
        if (has_tagged_operand) {
            std::vector<Value*> tagged_args;
            tagged_args.reserve(args.size());
            Value* any_dual_gcd = ConstantInt::get(int1_type, 0);
            for (const TypedValue& arg : args) {
                Value* tagged_arg = (arg.llvm_value->getType() == tagged_value_type)
                                    ? arg.llvm_value
                                    : typedValueToTaggedValue(arg);
                tagged_args.push_back(tagged_arg);
                Value* arg_is_dual = builder->CreateICmpEQ(
                    getBaseType(getTaggedValueType(tagged_arg)),
                    ConstantInt::get(int8_type, ESHKOL_VALUE_DUAL_NUMBER));
                any_dual_gcd = builder->CreateOr(any_dual_gcd, arg_is_dual);
            }

            Function* gcd_func = builder->GetInsertBlock()->getParent();
            BasicBlock* dual_gcd_bb = BasicBlock::Create(*context, "gcd_dual", gcd_func);
            BasicBlock* normal_gcd_bb = BasicBlock::Create(*context, "gcd_normal", gcd_func);
            BasicBlock* gcd_outer_merge = BasicBlock::Create(*context, "gcd_outer_merge", gcd_func);
            builder->CreateCondBr(any_dual_gcd, dual_gcd_bb, normal_gcd_bb);

            // Dual path: extract primals, fold gcd over truncated abs ints,
            // pack {gcd_primal_as_double, 0.0} as a dual.
            builder->SetInsertPoint(dual_gcd_bb);
            auto extract_abs_int = [&](Value* tagged) {
                Value* d = arith_->extractAsDouble(tagged);
                Value* i = builder->CreateFPToSI(d, int64_type);
                Value* z = ConstantInt::get(int64_type, 0);
                Value* neg = builder->CreateICmpSLT(i, z);
                return builder->CreateSelect(neg, builder->CreateNeg(i), i);
            };
            Value* dual_result = extract_abs_int(tagged_args[0]);
            for (uint64_t i = 1; i < tagged_args.size(); i++) {
                Value* arg_int = extract_abs_int(tagged_args[i]);
                dual_result = emitGCDPair(dual_result, arg_int);
            }
            Value* dual_result_dbl = builder->CreateSIToFP(dual_result, double_type);
            Value* dual_struct = ConstantAggregateZero::get(ctx_->dualNumberType()) /* ESH-0117: zero-fills fields 4-7 */;
            dual_struct = builder->CreateInsertValue(dual_struct, dual_result_dbl, {0});
            dual_struct = builder->CreateInsertValue(dual_struct, ConstantFP::get(double_type, 0.0), {1});
            // 2nd-order dual: zero e2 / e1e2 slots (avoid poison).
            dual_struct = builder->CreateInsertValue(dual_struct, ConstantFP::get(double_type, 0.0), {2});
            dual_struct = builder->CreateInsertValue(dual_struct, ConstantFP::get(double_type, 0.0), {3});
            Value* dual_tagged = autodiff_->packDualToTagged(dual_struct);
            BasicBlock* dual_gcd_exit = builder->GetInsertBlock();
            builder->CreateBr(gcd_outer_merge);

            // Normal path: exact fold via the GCD runtime kernel so bignum
            // operands stay exact (ESH-0124). Operands that are plain int64
            // are handled by the same kernel without bignum overhead.
            builder->SetInsertPoint(normal_gcd_bb);
            Value* normal_tagged = tagged_args[0];
            for (uint64_t i = 1; i < tagged_args.size(); i++) {
                normal_tagged = arith_->emitGcdTaggedCall(normal_tagged, tagged_args[i]);
            }
            // A single-operand gcd must return |n|; fold above leaves it as-is,
            // so normalise the lone-operand case through the kernel with 0.
            if (tagged_args.size() == 1) {
                Value* zero_tagged = packInt64ToTaggedValue(
                    ConstantInt::get(int64_type, 0), true);
                normal_tagged = arith_->emitGcdTaggedCall(normal_tagged, zero_tagged);
            }
            BasicBlock* normal_gcd_exit = builder->GetInsertBlock();
            builder->CreateBr(gcd_outer_merge);

            // Outer merge.
            builder->SetInsertPoint(gcd_outer_merge);
            PHINode* outer_phi = builder->CreatePHI(tagged_value_type, 2, "gcd_outer");
            outer_phi->addIncoming(dual_tagged, dual_gcd_exit);
            outer_phi->addIncoming(normal_tagged, normal_gcd_exit);
            return outer_phi;
        }

        // Original raw-int64 path (preserved for non-tagged callers).
        Value* result = toAbsInt64(args[0].llvm_value);

        // (gcd n) → |n|
        if (op->call_op.num_vars == 1) {
            return result;
        }

        // Fold: result = gcd(result, |arg[i]|) for each subsequent arg
        for (uint64_t i = 1; i < args.size(); i++) {
            Value* arg = toAbsInt64(args[i].llvm_value);
            result = emitGCDPair(result, arg);
        }

        return result;  // Raw int64 (caller wraps in tagged)
    }

Value* EshkolLLVMCodeGen::emitLCMPair(Value* abs_a, Value* abs_b) {
        Value* zero = ConstantInt::get(int64_type, 0);
        Function* current_func = builder->GetInsertBlock()->getParent();
        BasicBlock* entry_bb = builder->GetInsertBlock();

        // Short-circuit: if either is 0, lcm is 0
        Value* a_is_zero = builder->CreateICmpEQ(abs_a, zero);
        Value* b_is_zero = builder->CreateICmpEQ(abs_b, zero);
        Value* either_zero = builder->CreateOr(a_is_zero, b_is_zero);

        BasicBlock* compute_bb = BasicBlock::Create(*context, "lcm_compute", current_func);
        BasicBlock* done_bb = BasicBlock::Create(*context, "lcm_done", current_func);

        builder->CreateCondBr(either_zero, done_bb, compute_bb);

        builder->SetInsertPoint(compute_bb);
        Value* gcd_result = emitGCDPair(abs_a, abs_b);

        // lcm = |a| * (|b| / gcd) — divide first to avoid overflow
        Value* b_div_gcd = builder->CreateSDiv(abs_b, gcd_result);
        Value* lcm_result = builder->CreateMul(abs_a, b_div_gcd);
        BasicBlock* lcm_exit = builder->GetInsertBlock();  // Capture after emitGCDPair blocks
        builder->CreateBr(done_bb);

        builder->SetInsertPoint(done_bb);
        PHINode* result = builder->CreatePHI(int64_type, 2, "lcm_result");
        result->addIncoming(zero, entry_bb);
        result->addIncoming(lcm_result, lcm_exit);

        return result;
    }

Value* EshkolLLVMCodeGen::codegenLCM(const eshkol_operations_t* op) {
        // (lcm) → 1
        if (op->call_op.num_vars == 0) {
            return ConstantInt::get(int64_type, 1);
        }

        std::vector<TypedValue> args;
        args.reserve(op->call_op.num_vars);
        bool has_tagged_operand = false;
        for (uint64_t i = 0; i < op->call_op.num_vars; i++) {
            TypedValue tv = codegenTypedAST(&op->call_op.variables[i]);
            if (!tv.llvm_value) return nullptr;
            has_tagged_operand = has_tagged_operand ||
                                 tv.llvm_value->getType() == tagged_value_type;
            args.push_back(tv);
        }

        // LCM is also integer-valued and piecewise constant. Preserve AD
        // shape by returning a zero-tangent dual whenever any operand is
        // dual, independent of operand order.
        if (has_tagged_operand) {
            std::vector<Value*> tagged_args;
            tagged_args.reserve(args.size());
            Value* any_dual_lcm = ConstantInt::get(int1_type, 0);
            for (const TypedValue& arg : args) {
                Value* tagged_arg = (arg.llvm_value->getType() == tagged_value_type)
                                    ? arg.llvm_value
                                    : typedValueToTaggedValue(arg);
                tagged_args.push_back(tagged_arg);
                Value* arg_is_dual = builder->CreateICmpEQ(
                    getBaseType(getTaggedValueType(tagged_arg)),
                    ConstantInt::get(int8_type, ESHKOL_VALUE_DUAL_NUMBER));
                any_dual_lcm = builder->CreateOr(any_dual_lcm, arg_is_dual);
            }

            Function* lcm_func = builder->GetInsertBlock()->getParent();
            BasicBlock* dual_lcm_bb = BasicBlock::Create(*context, "lcm_dual", lcm_func);
            BasicBlock* normal_lcm_bb = BasicBlock::Create(*context, "lcm_normal", lcm_func);
            BasicBlock* lcm_outer_merge = BasicBlock::Create(*context, "lcm_outer_merge", lcm_func);
            builder->CreateCondBr(any_dual_lcm, dual_lcm_bb, normal_lcm_bb);

            builder->SetInsertPoint(dual_lcm_bb);
            auto extract_abs_int = [&](Value* tagged) {
                Value* d = arith_->extractAsDouble(tagged);
                Value* i = builder->CreateFPToSI(d, int64_type);
                Value* z = ConstantInt::get(int64_type, 0);
                Value* neg = builder->CreateICmpSLT(i, z);
                return builder->CreateSelect(neg, builder->CreateNeg(i), i);
            };
            Value* dual_result = extract_abs_int(tagged_args[0]);
            for (uint64_t i = 1; i < tagged_args.size(); i++) {
                Value* arg_int = extract_abs_int(tagged_args[i]);
                dual_result = emitLCMPair(dual_result, arg_int);
            }
            Value* dual_result_dbl = builder->CreateSIToFP(dual_result, double_type);
            Value* dual_struct = ConstantAggregateZero::get(ctx_->dualNumberType()) /* ESH-0117: zero-fills fields 4-7 */;
            dual_struct = builder->CreateInsertValue(dual_struct, dual_result_dbl, {0});
            dual_struct = builder->CreateInsertValue(dual_struct, ConstantFP::get(double_type, 0.0), {1});
            // 2nd-order dual: zero e2 / e1e2 slots (avoid poison).
            dual_struct = builder->CreateInsertValue(dual_struct, ConstantFP::get(double_type, 0.0), {2});
            dual_struct = builder->CreateInsertValue(dual_struct, ConstantFP::get(double_type, 0.0), {3});
            Value* dual_tagged = autodiff_->packDualToTagged(dual_struct);
            BasicBlock* dual_lcm_exit = builder->GetInsertBlock();
            builder->CreateBr(lcm_outer_merge);

            builder->SetInsertPoint(normal_lcm_bb);
            Value* result = toAbsInt64(args[0].llvm_value);
            for (uint64_t i = 1; i < args.size(); i++) {
                Value* arg = toAbsInt64(args[i].llvm_value);
                result = emitLCMPair(result, arg);
            }
            Value* normal_tagged = packInt64ToTaggedValue(result, true);
            BasicBlock* normal_lcm_exit = builder->GetInsertBlock();
            builder->CreateBr(lcm_outer_merge);

            builder->SetInsertPoint(lcm_outer_merge);
            PHINode* outer_phi = builder->CreatePHI(tagged_value_type, 2, "lcm_outer");
            outer_phi->addIncoming(dual_tagged, dual_lcm_exit);
            outer_phi->addIncoming(normal_tagged, normal_lcm_exit);
            return outer_phi;
        }

        // Original raw-int64 path (preserved for non-tagged callers).
        Value* result = toAbsInt64(args[0].llvm_value);

        // (lcm n) → |n|
        if (op->call_op.num_vars == 1) {
            return result;
        }

        // Fold: result = lcm(result, |arg[i]|) for each subsequent arg
        for (uint64_t i = 1; i < args.size(); i++) {
            Value* arg = toAbsInt64(args[i].llvm_value);
            result = emitLCMPair(result, arg);
        }

        return result;  // Raw int64 (caller wraps in tagged)
    }

Value* EshkolLLVMCodeGen::toDouble(Value* val) {
        return arith_->extractAsDouble(val);
    }

Value* EshkolLLVMCodeGen::codegenMinMax(const eshkol_operations_t* op, bool is_min) {
        if (op->call_op.num_vars < 1) {
            eshkol_warn("%s requires at least 1 argument", is_min ? "min" : "max");
            return nullptr;
        }

        // Start with first argument as tagged value
        Value* result = codegenAST(&op->call_op.variables[0]);
        if (!result) return nullptr;
        result = ensureTaggedValue(result);

        // R7RS inexactness CONTAGION: "if any argument is inexact, then the
        // result will also be inexact" (R7RS 6.2.6, max/min note). min/max
        // SELECT one of their operands rather than computing a new value, so a
        // chosen exact operand must still be coerced to inexact when *any*
        // argument was inexact. Track inexactness across the whole reduction.
        Value* any_inexact = isInexactTagged(result);

        // Fold min/max across all arguments using polymorphic arithmetic
        for (uint64_t i = 1; i < op->call_op.num_vars; i++) {
            Value* arg = codegenAST(&op->call_op.variables[i]);
            if (!arg) return nullptr;
            arg = ensureTaggedValue(arg);

            any_inexact = builder->CreateOr(any_inexact, isInexactTagged(arg));

            if (is_min) {
                result = arith_->min(result, arg);
            } else {
                result = arith_->max(result, arg);
            }
        }

        // A Taylor tower is a first-class series, not a scalar min/max result.
        // R7RS scalar contagion must not flatten a selected exact tower to its
        // rounded c[0] (which can be zero for a positive subnormal rational)
        // or discard its derivative coefficients. Preserve the selected tower
        // intact; scalar results retain the ordinary contagion rule.
        Value* selected_taylor = arith_->emitIsTaylorSingle(result);
        Value* coerced = coerceToInexactIf(result, any_inexact);
        return builder->CreateSelect(selected_taylor, result, coerced,
                                     "minmax_contagion_result");
    }

Value* EshkolLLVMCodeGen::isInexactTagged(Value* tagged) {
        Value* base = getBaseType(getTaggedValueType(tagged));
        Value* is_double = builder->CreateICmpEQ(base,
            ConstantInt::get(int8_type, ESHKOL_VALUE_DOUBLE));
        Value* is_complex = builder->CreateICmpEQ(base,
            ConstantInt::get(int8_type, ESHKOL_VALUE_COMPLEX));
        return builder->CreateOr(is_double, is_complex);
    }

Value* EshkolLLVMCodeGen::coerceToInexactIf(Value* result, Value* cond) {
        // Restrict contagion to exact results; duals/doubles/complex pass through.
        Value* base = getBaseType(getTaggedValueType(result));
        Value* is_int = builder->CreateICmpEQ(base,
            ConstantInt::get(int8_type, ESHKOL_VALUE_INT64));
        Value* is_heap = builder->CreateICmpEQ(base,
            ConstantInt::get(int8_type, ESHKOL_VALUE_HEAP_PTR));
        Value* result_is_exact = builder->CreateOr(is_int, is_heap);
        Value* do_coerce = builder->CreateAnd(cond, result_is_exact);

        Function* mf = builder->GetInsertBlock()->getParent();
        BasicBlock* coerce_bb = BasicBlock::Create(*context, "contagion_coerce", mf);
        BasicBlock* keep_bb = BasicBlock::Create(*context, "contagion_keep", mf);
        BasicBlock* merge_bb = BasicBlock::Create(*context, "contagion_merge", mf);
        builder->CreateCondBr(do_coerce, coerce_bb, keep_bb);

        builder->SetInsertPoint(coerce_bb);
        // extractAsDouble is an identity for doubles and a faithful conversion
        // for int64/bignum/rational — exactly the exact->inexact coercion.
        Value* as_double = arith_->extractAsDouble(result);
        Value* coerced = packDoubleToTaggedValue(as_double);
        builder->CreateBr(merge_bb);
        BasicBlock* coerce_exit = builder->GetInsertBlock();

        builder->SetInsertPoint(keep_bb);
        builder->CreateBr(merge_bb);
        BasicBlock* keep_exit = builder->GetInsertBlock();

        builder->SetInsertPoint(merge_bb);
        PHINode* phi = builder->CreatePHI(tagged_value_type, 2, "contagion_result");
        phi->addIncoming(coerced, coerce_exit);
        phi->addIncoming(result, keep_exit);
        return phi;
    }

Value* EshkolLLVMCodeGen::extractDoubleFromTagged(Value* tagged) {
        return arith_->extractAsDouble(tagged);
    }

Value* EshkolLLVMCodeGen::isTruthy(Value* val) {
        return flow_->isTruthy(val);
    }

Value* EshkolLLVMCodeGen::codegenAnd(const eshkol_operations_t* op) {
        return flow_->codegenAnd(op);
    }

Value* EshkolLLVMCodeGen::codegenOr(const eshkol_operations_t* op) {
        return flow_->codegenOr(op);
    }

Value* EshkolLLVMCodeGen::codegenCond(const eshkol_operations_t* op) {
        return flow_->codegenCond(op);
    }

EshkolLLVMCodeGen::AdForwardSnapshot EshkolLLVMCodeGen::snapshotAdForwardState() {
        AdForwardSnapshot snap;
        Function* fn = builder->GetInsertBlock()->getParent();
        for (GlobalVariable* g : {ctx_->adPertLevel(), ctx_->adTowerActive(), ctx_->adTowerOrder()}) {
            if (!g) continue;
            IRBuilderBase::InsertPoint ip = builder->saveIP();
            BasicBlock& entry = fn->getEntryBlock();
            builder->SetInsertPoint(&entry, entry.begin());
            Value* slot = builder->CreateAlloca(g->getValueType(), nullptr, "ad_fwd_snapshot");
            builder->restoreIP(ip);
            builder->CreateStore(builder->CreateLoad(g->getValueType(), g), slot);
            snap.push_back({g, slot});
        }
        return snap;
    }

void EshkolLLVMCodeGen::restoreAdForwardStateAt(BasicBlock* landing, const AdForwardSnapshot& snap) {
        IRBuilderBase::InsertPoint ip = builder->saveIP();
        builder->SetInsertPoint(landing);
        for (const auto& gs : snap)
            builder->CreateStore(builder->CreateLoad(gs.first->getValueType(), gs.second), gs.first);
        builder->restoreIP(ip);
    }

Value* EshkolLLVMCodeGen::createEntryBlockTaggedSlot(const char* name) {
        Function* fn = builder->GetInsertBlock()->getParent();
        IRBuilderBase::InsertPoint ip = builder->saveIP();
        BasicBlock& entry = fn->getEntryBlock();
        builder->SetInsertPoint(&entry, entry.begin());
        Value* slot = builder->CreateAlloca(tagged_value_type, nullptr, name);
        builder->restoreIP(ip);
        return slot;
    }

Value* EshkolLLVMCodeGen::snapshotRecursionDepth() {
        Function* save = module->getFunction("eshkol_save_recursion_depth");
        if (!save) {
            save = Function::Create(FunctionType::get(builder->getVoidTy(), {builder->getPtrTy()}, false),
                                    Function::ExternalLinkage, "eshkol_save_recursion_depth", module.get());
        }
        Function* fn = builder->GetInsertBlock()->getParent();
        IRBuilderBase::InsertPoint ip = builder->saveIP();
        BasicBlock& entry = fn->getEntryBlock();
        builder->SetInsertPoint(&entry, entry.begin());
        Value* slot = builder->CreateAlloca(builder->getInt64Ty(), nullptr, "recursion_depth_snapshot");
        builder->restoreIP(ip);
        builder->CreateCall(save, {slot});
        return slot;
    }

void EshkolLLVMCodeGen::restoreRecursionDepthAt(BasicBlock* landing, Value* slot) {
        Function* restore = module->getFunction("eshkol_restore_recursion_depth");
        if (!restore) {
            restore = Function::Create(FunctionType::get(builder->getVoidTy(), {builder->getPtrTy()}, false),
                                       Function::ExternalLinkage, "eshkol_restore_recursion_depth", module.get());
        }
        // The same landing pad drops any tail transfer the abandoned frames had
        // queued: a driver reached later must not run a transfer, or honour a
        // hand-off, recorded by a chain this jump just discarded.
        Function* tt_reset = module->getFunction("eshkol_tail_transfer_reset");
        if (!tt_reset) {
            tt_reset = Function::Create(FunctionType::get(builder->getVoidTy(), {}, false),
                                        Function::ExternalLinkage, "eshkol_tail_transfer_reset",
                                        module.get());
        }
        IRBuilderBase::InsertPoint ip = builder->saveIP();
        builder->SetInsertPoint(landing, landing->getFirstInsertionPt());
        builder->CreateCall(restore, {slot});
        builder->CreateCall(tt_reset, {});
        builder->restoreIP(ip);
    }


#endif // ESHKOL_LLVM_BACKEND_ENABLED
