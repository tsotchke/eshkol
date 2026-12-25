// Copyright (C) tsotchke
// SPDX-License-Identifier: MIT
#include "llvm_codegen_tu_prelude.h"
#define g_repl_mode_enabled (::eshkol::llvm_codegen_detail::replModeEnabled())
#define g_repl_mutex (::eshkol::llvm_codegen_detail::replMutex())
#define g_repl_function_addresses (::eshkol::llvm_codegen_detail::replFunctionAddresses())
#define g_repl_function_arities (::eshkol::llvm_codegen_detail::replFunctionArities())
#define g_repl_lambda_names (::eshkol::llvm_codegen_detail::replLambdaNames())
#define g_repl_private_symbols (::eshkol::llvm_codegen_detail::replPrivateSymbols())
#define g_repl_native_c_functions (::eshkol::llvm_codegen_detail::replNativeCFunctions())
#define g_repl_lambda_captures (::eshkol::llvm_codegen_detail::replLambdaCaptures())
#define g_repl_symbol_addresses (::eshkol::llvm_codegen_detail::replSymbolAddresses())
#define g_repl_variadic_functions (::eshkol::llvm_codegen_detail::replVariadicFunctions())
#define g_repl_user_variable_names (::eshkol::llvm_codegen_detail::replUserVariableNames())
#define g_repl_user_function_names (::eshkol::llvm_codegen_detail::replUserFunctionNames())
#define g_repl_define_counter (::eshkol::llvm_codegen_detail::replDefineCounter())
#define userGlobalStorageName ::eshkol::llvm_codegen_detail::userGlobalStorageName

#ifdef ESHKOL_LLVM_BACKEND_ENABLED
using namespace llvm;
using namespace eshkol;
namespace {
using eshkol::llvm_codegen_detail::coerceCallArgIntegerTypes;
using eshkol::llvm_codegen_detail::coerceIntegerBinaryOperandTypes;
using eshkol::llvm_codegen_detail::normalizeDebugLocations;
using eshkol::llvm_codegen_detail::isLambdaName;
using eshkol::llvm_codegen_detail::publicDefinitionLinkage;
using eshkol::llvm_codegen_detail::mangleSchemeFunctionLinkerName;
using eshkol::llvm_codegen_detail::sexprGlobalLinkage;
using eshkol::llvm_codegen_detail::optimizeModule;
using eshkol::llvm_codegen_detail::deadStripWasmModule;
using eshkol::llvm_codegen_detail::getCodeGenOptLevel;
}
#define g_debug_source_filename (::eshkol::llvm_codegen_detail::debugSourceFilename())
#define g_debug_source_directory (::eshkol::llvm_codegen_detail::debugSourceDirectory())
#define g_source_filepath (::eshkol::llvm_codegen_detail::sourceFilepath())
#define g_source_text (::eshkol::llvm_codegen_detail::sourceText())
#define g_source_hostpath (::eshkol::llvm_codegen_detail::sourceHostpath())
#define g_emit_debug_info (::eshkol::llvm_codegen_detail::emitDebugInfo())
#define g_uses_stdlib (::eshkol::llvm_codegen_detail::usesStdlib())
#define g_optimization_level (::eshkol::llvm_codegen_detail::optimizationLevel())
#define pending_lambda_sexprs (::eshkol::llvm_codegen_detail::pendingLambdaSExprs())
#define lambda_sexpr_map (::eshkol::llvm_codegen_detail::lambdaSExprMap())
#define lambda_ast_to_name (::eshkol::llvm_codegen_detail::lambdaAstToName())
#define codegen_error_at ::eshkol::llvm_codegen_detail::codegenErrorAt
#define getModuleTargetTriple eshkolGetModuleTargetTriple

void EshkolLLVMCodeGen::createDisplayTensorRecursiveFunction() {
        // Recursive helper function for displaying tensors with proper dimensional nesting
        // Signature: void displayTensorRecursive(double* elements, uint64_t* dims, uint64_t num_dims, uint64_t current_dim, uint64_t offset)
        
        
        std::vector<Type*> params;
        params.push_back(PointerType::getUnqual(*context));  // double* elements
        params.push_back(PointerType::getUnqual(*context));  // uint64_t* dims
        params.push_back(int64_type);        // uint64_t num_dims
        params.push_back(int64_type);        // uint64_t current_dim
        params.push_back(int64_type);        // uint64_t offset
        
        FunctionType* func_type = FunctionType::get(
            void_type,
            params,
            false  // not varargs
        );
        
        display_tensor_recursive_func = Function::Create(
            func_type,
            Function::InternalLinkage,
            "displayTensorRecursive",
            module.get()
        );
        
        // Create function body
        BasicBlock* entry = BasicBlock::Create(*context, "entry", display_tensor_recursive_func);
        
        // Save old insertion point
        IRBuilderBase::InsertPoint old_ip = builder->saveIP();
        DebugLoc old_debug_loc = builder->getCurrentDebugLocation();
        builder->SetInsertPoint(entry);
        // Runtime helper with no DISubprogram; drop any inherited location.
        anchorDebugLocationToCurrentFunction();

        // Get parameters
        auto arg_it = display_tensor_recursive_func->arg_begin();
        Value* elements = &*arg_it++;
        elements->setName("elements");
        Value* dims = &*arg_it++;
        dims->setName("dims");
        Value* num_dims = &*arg_it++;
        num_dims->setName("num_dims");
        Value* current_dim = &*arg_it++;
        current_dim->setName("current_dim");
        Value* offset = &*arg_it;
        offset->setName("offset");
        
        Function* printf_func = function_table["printf"];
        
        // Check: current_dim == num_dims - 1? (base case)
        Value* num_dims_minus_1 = builder->CreateSub(num_dims, ConstantInt::get(int64_type, 1));
        Value* is_base_case = builder->CreateICmpEQ(current_dim, num_dims_minus_1);
        
        BasicBlock* base_case = BasicBlock::Create(*context, "base_case", display_tensor_recursive_func);
        BasicBlock* recursive_case = BasicBlock::Create(*context, "recursive_case", display_tensor_recursive_func);
        BasicBlock* func_exit = BasicBlock::Create(*context, "exit", display_tensor_recursive_func);
        
        builder->CreateCondBr(is_base_case, base_case, recursive_case);
        
        // === BASE CASE: Print innermost dimension ===
        builder->SetInsertPoint(base_case);
        builder->CreateCall(printf_func, {codegenString("(")});
        
        // Get dimension size at current_dim
        Value* dim_size_ptr = builder->CreateGEP(int64_type, dims, current_dim);
        Value* dim_size = builder->CreateLoad(int64_type, dim_size_ptr);
        
        // Loop: print elements
        BasicBlock* base_loop_cond = BasicBlock::Create(*context, "base_loop_cond", display_tensor_recursive_func);
        BasicBlock* base_loop_body = BasicBlock::Create(*context, "base_loop_body", display_tensor_recursive_func);
        BasicBlock* base_loop_exit = BasicBlock::Create(*context, "base_loop_exit", display_tensor_recursive_func);
        
        Value* base_i = builder->CreateAlloca(int64_type, nullptr, "base_i");
        builder->CreateStore(ConstantInt::get(int64_type, 0), base_i);
        builder->CreateBr(base_loop_cond);
        
        builder->SetInsertPoint(base_loop_cond);
        Value* i_val = builder->CreateLoad(int64_type, base_i);
        Value* i_less = builder->CreateICmpULT(i_val, dim_size);
        builder->CreateCondBr(i_less, base_loop_body, base_loop_exit);
        
        builder->SetInsertPoint(base_loop_body);
        // Add space before non-first elements
        Value* i_is_zero = builder->CreateICmpEQ(i_val, ConstantInt::get(int64_type, 0));
        BasicBlock* skip_space = BasicBlock::Create(*context, "skip_space", display_tensor_recursive_func);
        BasicBlock* print_space = BasicBlock::Create(*context, "print_space", display_tensor_recursive_func);
        BasicBlock* print_elem = BasicBlock::Create(*context, "print_elem", display_tensor_recursive_func);
        
        builder->CreateCondBr(i_is_zero, skip_space, print_space);
        
        builder->SetInsertPoint(print_space);
        builder->CreateCall(printf_func, {codegenString(" ")});
        builder->CreateBr(print_elem);
        
        builder->SetInsertPoint(skip_space);
        builder->CreateBr(print_elem);
        
        builder->SetInsertPoint(print_elem);
        // Print element at offset + i
        // Elements are stored as int64 (bit representation of doubles), need to bitcast
        Value* elem_idx = builder->CreateAdd(offset, i_val);
        Value* elem_ptr = builder->CreateGEP(int64_type, elements, elem_idx);
        Value* elem_bits = builder->CreateLoad(int64_type, elem_ptr);
        Value* elem_val = builder->CreateBitCast(elem_bits, double_type);
        builder->CreateCall(printf_func, {codegenString("%g"), elem_val});
        
        // Increment i
        Value* i_next = builder->CreateAdd(i_val, ConstantInt::get(int64_type, 1));
        builder->CreateStore(i_next, base_i);
        builder->CreateBr(base_loop_cond);
        
        builder->SetInsertPoint(base_loop_exit);
        builder->CreateCall(printf_func, {codegenString(")")});
        builder->CreateBr(func_exit);
        
        // === RECURSIVE CASE: Process outer dimension ===
        builder->SetInsertPoint(recursive_case);
        builder->CreateCall(printf_func, {codegenString("(")});
        
        // Calculate stride = product of dims[current_dim+1..num_dims-1]
        Value* stride = builder->CreateAlloca(int64_type, nullptr, "stride");
        builder->CreateStore(ConstantInt::get(int64_type, 1), stride);
        
        // Compute stride using loop
        Value* next_dim = builder->CreateAdd(current_dim, ConstantInt::get(int64_type, 1));
        
        BasicBlock* stride_loop_cond = BasicBlock::Create(*context, "stride_cond", display_tensor_recursive_func);
        BasicBlock* stride_loop_body = BasicBlock::Create(*context, "stride_body", display_tensor_recursive_func);
        BasicBlock* stride_loop_exit = BasicBlock::Create(*context, "stride_exit", display_tensor_recursive_func);
        
        Value* k = builder->CreateAlloca(int64_type, nullptr, "k");
        builder->CreateStore(next_dim, k);
        builder->CreateBr(stride_loop_cond);
        
        builder->SetInsertPoint(stride_loop_cond);
        Value* k_val = builder->CreateLoad(int64_type, k);
        Value* k_less = builder->CreateICmpULT(k_val, num_dims);
        builder->CreateCondBr(k_less, stride_loop_body, stride_loop_exit);
        
        builder->SetInsertPoint(stride_loop_body);
        Value* dim_k_ptr = builder->CreateGEP(int64_type, dims, k_val);
        Value* dim_k = builder->CreateLoad(int64_type, dim_k_ptr);
        Value* current_stride = builder->CreateLoad(int64_type, stride);
        Value* new_stride = builder->CreateMul(current_stride, dim_k);
        builder->CreateStore(new_stride, stride);
        Value* k_next = builder->CreateAdd(k_val, ConstantInt::get(int64_type, 1));
        builder->CreateStore(k_next, k);
        builder->CreateBr(stride_loop_cond);
        
        builder->SetInsertPoint(stride_loop_exit);
        Value* final_stride = builder->CreateLoad(int64_type, stride);
        
        // Get current dimension size
        Value* curr_dim_ptr = builder->CreateGEP(int64_type, dims, current_dim);
        Value* curr_dim_size = builder->CreateLoad(int64_type, curr_dim_ptr);
        
        // Loop over current dimension, recursing for each slice
        BasicBlock* rec_loop_cond = BasicBlock::Create(*context, "rec_loop_cond", display_tensor_recursive_func);
        BasicBlock* rec_loop_body = BasicBlock::Create(*context, "rec_loop_body", display_tensor_recursive_func);
        BasicBlock* rec_loop_exit = BasicBlock::Create(*context, "rec_loop_exit", display_tensor_recursive_func);
        
        Value* rec_i = builder->CreateAlloca(int64_type, nullptr, "rec_i");
        builder->CreateStore(ConstantInt::get(int64_type, 0), rec_i);
        builder->CreateBr(rec_loop_cond);
        
        builder->SetInsertPoint(rec_loop_cond);
        Value* i_val_rec = builder->CreateLoad(int64_type, rec_i);
        Value* i_less_rec = builder->CreateICmpULT(i_val_rec, curr_dim_size);
        builder->CreateCondBr(i_less_rec, rec_loop_body, rec_loop_exit);
        
        builder->SetInsertPoint(rec_loop_body);
        // Add space before non-first slices
        Value* i_is_zero_rec = builder->CreateICmpEQ(i_val_rec, ConstantInt::get(int64_type, 0));
        BasicBlock* skip_space_rec = BasicBlock::Create(*context, "skip_space_rec", display_tensor_recursive_func);
        BasicBlock* print_space_rec = BasicBlock::Create(*context, "print_space_rec", display_tensor_recursive_func);
        BasicBlock* make_recursive_call = BasicBlock::Create(*context, "recursive_call", display_tensor_recursive_func);
        
        builder->CreateCondBr(i_is_zero_rec, skip_space_rec, print_space_rec);
        
        builder->SetInsertPoint(print_space_rec);
        builder->CreateCall(printf_func, {codegenString(" ")});
        builder->CreateBr(make_recursive_call);
        
        builder->SetInsertPoint(skip_space_rec);
        builder->CreateBr(make_recursive_call);
        
        builder->SetInsertPoint(make_recursive_call);
        // RECURSIVE CALL: Process next dimension at offset + i*stride
        Value* new_offset = builder->CreateAdd(offset, builder->CreateMul(i_val_rec, final_stride));
        builder->CreateCall(display_tensor_recursive_func, {
            elements,
            dims,
            num_dims,
            next_dim,
            new_offset
        });
        
        // Increment i
        Value* i_next_rec = builder->CreateAdd(i_val_rec, ConstantInt::get(int64_type, 1));
        builder->CreateStore(i_next_rec, rec_i);
        builder->CreateBr(rec_loop_cond);
        
        builder->SetInsertPoint(rec_loop_exit);
        builder->CreateCall(printf_func, {codegenString(")")});
        builder->CreateBr(func_exit);
        
        // Exit point
        builder->SetInsertPoint(func_exit);
        builder->CreateRetVoid();
        
        // Restore insertion point
        builder->restoreIP(old_ip);
        builder->SetCurrentDebugLocation(old_debug_loc);
        anchorDebugLocationToCurrentFunction();

        function_table["displayTensorRecursive"] = display_tensor_recursive_func;
        eshkol_debug("Created recursive N-dimensional tensor display helper function");
    }

void EshkolLLVMCodeGen::collectRedefinedTopLevelNames(const eshkol_ast_t* asts, size_t num_asts) {
        redefined_toplevel_names.clear();
        toplevel_callee_names.clear();
        toplevel_asts_for_reassignment = asts;
        num_toplevel_asts_for_reassignment = asts ? num_asts : 0;
        reassigned_toplevel_memo.clear();
        if (!asts) return;

        std::unordered_map<std::string, unsigned> counts;
        for (size_t i = 0; i < num_asts; i++) {
            if (asts[i].type != ESHKOL_OP) continue;
            if (asts[i].operation.op != ESHKOL_DEFINE_OP) continue;
            if (asts[i].operation.define_op.is_external) continue;
            const char* name = asts[i].operation.define_op.name;
            if (!name || !name[0]) continue;
            const auto& def = asts[i].operation.define_op;
            if (def.is_function ||
                (def.value && def.value->type == ESHKOL_OP &&
                 def.value->operation.op == ESHKOL_LAMBDA_OP)) {
                toplevel_callee_names.insert(name);
            }
            counts[name]++;
        }

        for (const auto& entry : counts) {
            if (entry.second > 1) {
                redefined_toplevel_names.insert(entry.first);
                eshkol_debug("R7RS 5.3.1: '%s' is defined %u times at top level - "
                             "binding through a single mutable location",
                             entry.first.c_str(), entry.second);
            }
        }

        // Compute call-target mutation facts while the complete expanded AST
        // is still intact. Later codegen mutates some AST nodes; repeatedly
        // walking the unit from a fast path both did needless work and let a
        // query observe a partially lowered tree. astSetsVar already carries
        // the compiler's lexical-shadowing rules, so this caches only its
        // answers and introduces no second binding-name analysis.
        for (const std::string& name : toplevel_callee_names) {
            bool reassigned = isRedefinedTopLevelName(name.c_str());
            for (size_t i = 0; i < num_toplevel_asts_for_reassignment && !reassigned; ++i) {
                reassigned = astSetsVar(&toplevel_asts_for_reassignment[i], name);
            }
            reassigned_toplevel_memo.emplace(name, reassigned);
        }
    }

bool EshkolLLVMCodeGen::isRedefinedTopLevelName(const char* name) const {
        return name && name[0] &&
               redefined_toplevel_names.find(name) != redefined_toplevel_names.end();
    }

bool EshkolLLVMCodeGen::isReassignedTopLevelName(const char* name) {
        if (!name || !name[0]) return false;
        if (!g_repl_mode_enabled && toplevel_callee_names.count(name) == 0) return false;
        if (isRedefinedTopLevelName(name)) return true;
        auto memo_it = reassigned_toplevel_memo.find(name);
        if (memo_it != reassigned_toplevel_memo.end()) return memo_it->second;
        if (!g_repl_mode_enabled) return false;
        bool reassigned = false;
        const std::string var(name);
        for (size_t i = 0; i < num_toplevel_asts_for_reassignment && !reassigned; i++) {
            reassigned = astSetsVar(&toplevel_asts_for_reassignment[i], var);
        }
        reassigned_toplevel_memo.emplace(var, reassigned);
        return reassigned;
    }

bool EshkolLLVMCodeGen::lookupVariadicProcedure(const std::string& name,
                                 uint64_t* fixed_params_out) {
        auto it = variadic_function_info.find(name);
        if (it != variadic_function_info.end() && it->second.second) {
            if (fixed_params_out) *fixed_params_out = it->second.first;
            return true;
        }
        if (g_repl_mode_enabled) {
            std::lock_guard<std::mutex> lock(g_repl_mutex);
            auto rit = g_repl_variadic_functions.find(name);
            if (rit != g_repl_variadic_functions.end() && rit->second.second) {
                if (fixed_params_out) *fixed_params_out = rit->second.first;
                return true;
            }
        }
        return false;
    }

Value* EshkolLLVMCodeGen::emitFunctionAsCallableValue(Function* func, uint64_t num_params,
                                       bool is_variadic,
                                       uint64_t fixed_params,
                                       uint8_t return_category) {
        if (!func) return nullptr;

        Value* func_ptr_int = builder->CreatePtrToInt(func, intptr_type);
        Value* arena_ptr = getArenaPtr();

        // Pack closure info: no captures (bits 0-31), arity (bits 32-47),
        // variadic (bit 63). For a variadic procedure the arity slot carries
        // the FIXED parameter count, which is what the dispatcher unpacks.
        uint64_t arity_field = is_variadic ? fixed_params : num_params;
        uint64_t packed_info = (arity_field & 0xFFFF) << 32;
        if (is_variadic) packed_info |= (uint64_t)1 << 63;
        Value* packed_info_val = ConstantInt::get(int64_type, packed_info);

        Value* sexpr_ptr = intPtrConst(0);
        uint64_t return_type_info_val =
            ESHKOL_CLOSURE_RETURN_TYPE_INFO(return_category, arity_field, 0);
        Value* return_type_info = intPtrConst(return_type_info_val);
        Value* closure_name = ConstantPointerNull::get(PointerType::getUnqual(*context));

        Value* closure_ptr = builder->CreateCall(getArenaAllocateClosureWithHeaderFunc(),
                                                 {arena_ptr, func_ptr_int, packed_info_val,
                                                  sexpr_ptr, return_type_info, closure_name});
        ctx_->emitConstructorAllocationCheck(closure_ptr);
        return packPtrToTaggedValue(closure_ptr, ESHKOL_VALUE_CALLABLE);
    }

Value* EshkolLLVMCodeGen::emitNamedFunctionAsCallableValue(Function* func,
                                            const std::string& user_name,
                                            uint64_t num_params) {
        uint64_t fixed_params = 0;
        bool is_variadic = lookupVariadicProcedure(user_name, &fixed_params);
        if (!is_variadic && func) {
            is_variadic = lookupVariadicProcedure(func->getName().str(), &fixed_params);
        }
        if (!func) return nullptr;
        const uint64_t arity = is_variadic ? fixed_params : num_params;
        if (user_name.empty()) return emitFunctionAsCallableValue(func, num_params, is_variadic, fixed_params);

        // A reference to a declared function denotes one procedure object. Its
        // environment is empty, so its header and descriptor can live with the
        // module. Fresh lambda expressions still allocate through the arena.
        const std::string key = "__eshkol_named_procedure." + func->getName().str() +
            "." + std::to_string(arity) + (is_variadic ? ".rest" : ".fixed");
        GlobalVariable* object = module->getNamedGlobal(key);
        if (!object) {
            const DataLayout& layout = module->getDataLayout();
            Constant* address = ConstantExpr::getPtrToInt(func, intptr_type);
            if (layout.getPointerSizeInBits() == 32) {
                // The C descriptor stores a uint64_t function address even on
                // wasm32. Use a pointer-width relocation and a zero high word.
                Constant* zero = ConstantInt::get(int32_type, 0);
                Constant* words[] = {address, zero};
                if (layout.isBigEndian()) std::swap(words[0], words[1]);
                address = ConstantArray::get(ArrayType::get(int32_type, 2), words);
            }
            auto* pointer = PointerType::getUnqual(*context);
            auto* null_pointer = ConstantPointerNull::get(pointer);
            auto* payload_type = StructType::get(*context, {address->getType(), pointer, int64_type,
                pointer, int8_type, int8_type, int8_type, int8_type, int32_type});
            auto* payload = ConstantStruct::get(payload_type, {
                address, null_pointer, ConstantInt::get(int64_type, 0), null_pointer,
                ConstantInt::get(int8_type, CLOSURE_RETURN_UNKNOWN), ConstantInt::get(int8_type, arity),
                ConstantInt::get(int8_type, is_variadic ? CLOSURE_FLAG_VARIADIC : 0),
                ConstantInt::get(int8_type, 0), ConstantInt::get(int32_type, arity >> 8)});
            const uint32_t payload_bytes =
                static_cast<uint32_t>(layout.getTypeAllocSize(payload_type).getFixedValue());
#if ESHKOL_MEMORY_ABI_ACTIVE == ESHKOL_MEMORY_ABI_V2
            // ABI v2 32-byte header (must match eshkol_object_header_v2_t on native & wasm32):
            // { u32 payload_size, u16 layout_id, u8 subtype, u8 flags, u64 object_id, u64 home, u64 aux }
            auto* header_type = StructType::get(*context, {
                int32_type, Type::getInt16Ty(*context), int8_type, int8_type,
                int64_type, int64_type, int64_type}, /*isPacked=*/true);
            auto* header = ConstantStruct::get(header_type, {
                ConstantInt::get(int32_type, payload_bytes),
                ConstantInt::get(Type::getInt16Ty(*context),
                                 eshkol_layout_id_for_callable_subtype_inline(CALLABLE_SUBTYPE_LAMBDA_SEXPR)),
                ConstantInt::get(int8_type, CALLABLE_SUBTYPE_LAMBDA_SEXPR),
                ConstantInt::get(int8_type, 0),
                ConstantInt::get(int64_type, 0),
                ConstantInt::get(int64_type, 0),
                ConstantInt::get(int64_type, 0)});
            auto* object_type = StructType::get(*context, {header_type, payload_type}, /*isPacked=*/true);
#else
            auto* header_type = StructType::get(*context, {int8_type, int8_type, Type::getInt16Ty(*context), int32_type});
            auto* header = ConstantStruct::get(header_type, {
                ConstantInt::get(int8_type, CALLABLE_SUBTYPE_LAMBDA_SEXPR), ConstantInt::get(int8_type, 0),
                ConstantInt::get(Type::getInt16Ty(*context), 0),
                ConstantInt::get(int32_type, payload_bytes)});
            auto* object_type = StructType::get(*context, {header_type, payload_type});
#endif
            auto linkage = func->hasLocalLinkage() ? GlobalValue::InternalLinkage : GlobalValue::LinkOnceODRLinkage;
            object = new GlobalVariable(*module, object_type, false, linkage,
                                        ConstantStruct::get(object_type, {header, payload}), key);
            object->setAlignment(Align(ESHKOL_OBJECT_PAYLOAD_ALIGN));
        }
        return packPtrToTaggedValue(builder->CreateStructGEP(object->getValueType(), object, 1),
                                    ESHKOL_VALUE_CALLABLE);
    }

void EshkolLLVMCodeGen::emitMutableProcedureStoreForFunctionDefine(const eshkol_ast_t* ast) {
        if (!ast || ast->type != ESHKOL_OP ||
            ast->operation.op != ESHKOL_DEFINE_OP ||
            !ast->operation.define_op.is_function ||
            ast->operation.define_op.is_external) {
            return;
        }

        const char* name = ast->operation.define_op.name;
        if (library_mode || !isReassignedTopLevelName(name)) return;

        auto declared_it = declared_functions_by_ast.find(ast);
        if (declared_it == declared_functions_by_ast.end() || !declared_it->second) {
            eshkol_debug("Mutable procedure binding: no declared function for '%s' - "
                         "skipping location store", name);
            return;
        }

        std::string storage_name =
            userGlobalStorageName(name, g_repl_mode_enabled, library_mode);
        GlobalVariable* location = module->getNamedGlobal(storage_name);
        if (!location) {
            eshkol_debug("Mutable procedure binding: no location global for '%s' (%s)",
                         name, storage_name.c_str());
            return;
        }

        // SW-27: a redefined name bound to a REST-ARG procedure is stored
        // through this location as a value, so it needs the variadic shape
        // for the same reason any other function-as-value reference does.
        uint64_t arity = ast->operation.define_op.num_params;
        Value* callable = ast->operation.define_op.is_variadic
            ? emitFunctionAsCallableValue(declared_it->second, arity,
                                          /*is_variadic=*/true, arity)
            : emitNamedFunctionAsCallableValue(declared_it->second,
                                               name ? name : "", arity);
        if (!callable) return;

        builder->CreateStore(callable, location);
        // The location is the binding: keep both symbol tables pointing at it so
        // every later reference (call or value read) loads from it.
        symbol_table[name] = location;
        global_symbol_table[name] = location;
        function_arity_table[name] = arity;
        eshkol_debug("Mutable procedure binding: stored '%s' (arity=%llu) into "
                     "binding location %s", name,
                     (unsigned long long)arity, storage_name.c_str());
    }

DISubprogram* EshkolLLVMCodeGen::createDefineSubprogram(Function* function,
                                        const char* func_name,
                                        unsigned line_no,
                                        uint64_t num_params,
                                        bool is_variadic,
                                        bool is_definition) {
        if (!emit_debug_info_ || !di_builder_ || !di_file_ || !function || !func_name) {
            return nullptr;
        }

        // Subroutine type: return + parameters, all left unspecified (Eshkol
        // values are dynamically tagged, so there is no single DWARF type).
        SmallVector<Metadata*, 8> di_param_types;
        di_param_types.push_back(nullptr);            // return type
        for (uint64_t i = 0; i < num_params; ++i) {
            di_param_types.push_back(nullptr);        // parameter types
        }
        if (is_variadic) {
            di_param_types.push_back(nullptr);        // rest parameter
        }
        DISubroutineType* di_func_type = di_builder_->createSubroutineType(
            di_builder_->getOrCreateTypeArray(di_param_types));

        // The linkage name must match the LLVM symbol or the verifier rejects the
        // attachment ("!dbg attachment points at wrong subprogram for function").
        // In REPL mode the symbol is the versioned `f__rvN` name.
        return di_builder_->createFunction(
            di_file_,                    // Scope (file)
            func_name,                   // Source-level name
            function->getName(),         // Linkage name
            di_file_,                    // File
            line_no,                     // Line number
            di_func_type,                // Type
            line_no,                     // Scope line
            DINode::FlagPrototyped,
            is_definition ? DISubprogram::SPFlagDefinition
                          : DISubprogram::SPFlagZero);
    }

void EshkolLLVMCodeGen::anchorDebugLocation(unsigned line, unsigned column) {
        if (!emit_debug_info_) return;
        BasicBlock* bb = builder->GetInsertBlock();
        if (!bb) return;
        Function* fn = bb->getParent();
        DISubprogram* sp = fn ? fn->getSubprogram() : nullptr;
        if (!sp) {
            // Synthetic helper with no debug info of its own (__lambda_init__,
            // display thunks, worker trampolines). It must not inherit a
            // location scoped to a real function's subprogram.
            if (builder->getCurrentDebugLocation()) {
                builder->SetCurrentDebugLocation(DebugLoc());
            }
            return;
        }

        DebugLoc cur = builder->getCurrentDebugLocation();
        bool scope_ok = false;
        if (cur) {
            if (auto* local = dyn_cast_or_null<DILocalScope>(cur->getScope())) {
                scope_ok = (local->getSubprogram() == sp);
            }
        }

        unsigned l = line;
        if (l == 0) {
            if (scope_ok) return;            // already valid here; leave it alone
            l = sp->getScopeLine();
            if (l == 0) l = sp->getLine();
            if (l == 0) l = 1;
        }
        if (scope_ok && cur.getLine() == l && cur.getCol() == column) return;
        builder->SetCurrentDebugLocation(DILocation::get(*context, l, column, sp));
    }

void EshkolLLVMCodeGen::anchorDebugLocationToCurrentFunction() { anchorDebugLocation(0, 0); }

void EshkolLLVMCodeGen::createFunctionDeclaration(const eshkol_ast_t* ast) {
        if (ast->type != ESHKOL_OP || ast->operation.op != ESHKOL_DEFINE_OP ||
            !ast->operation.define_op.is_function) {
            return;
        }

        const char* func_name = ast->operation.define_op.name;
        uint64_t num_params = ast->operation.define_op.num_params;
        bool is_variadic = ast->operation.define_op.is_variadic && ast->operation.define_op.rest_param;

        // Create polymorphic function type - all parameters and return type are tagged_value
        std::vector<Type*> param_types(num_params, tagged_value_type);

        // VARIADIC FIX: Add extra parameter for rest list
        if (is_variadic) {
            param_types.push_back(tagged_value_type);  // rest parameter (list of remaining args)
        }

        FunctionType* func_type = FunctionType::get(
            tagged_value_type, // return tagged_value
            param_types,
            false // not varargs - we handle variadics by passing a list
        );

        // REPL HOT RELOAD: In REPL mode, give each top-level function definition
        // a unique LLVM symbol name (e.g. "f__rv0", "f__rv1") so the JIT does not
        // collapse redefinitions via linkonce/weak "first def wins". Calls reach
        // the latest version through the __repl_fwd_<name> slot indirection that
        // registerContextFunction sets up below. Use ExternalLinkage on the
        // versioned name (each version is a unique JIT symbol).
        //
        // The function/variable namespaces are mutually exclusive — defining
        // `f` as a function clears any prior variable registration so reads
        // and calls of `f` see a function, not a stale value or closure.
        const auto& def_op = ast->operation.define_op;
        const bool explicit_c_export =
            def_op.export_symbol || def_op.export_name != nullptr || def_op.is_weak;
        std::string llvm_func_name = explicit_c_export
            ? std::string(func_name)
            : mangleSchemeFunctionLinkerName(func_name);
        GlobalValue::LinkageTypes link = publicDefinitionLinkage(library_mode);
        if (g_repl_mode_enabled) {
            int v = g_repl_define_counter.fetch_add(1, std::memory_order_relaxed);
            llvm_func_name = std::string(func_name) + "__rv" + std::to_string(v);
            link = GlobalValue::ExternalLinkage;
            std::lock_guard<std::mutex> lock(g_repl_mutex);
            g_repl_user_function_names.insert(func_name);
            g_repl_user_variable_names.erase(func_name);
            g_repl_symbol_addresses.erase(func_name);
        } else if (!library_mode && !def_op.is_external && !explicit_c_export &&
                   llvm_func_name != "main" && llvm_func_name != "scheme_main" &&
                   llvm_func_name != "_start") {
            // Standalone executable definitions stay internal to the module so
            // user-defined Scheme procedures never interpose on libc/POSIX or
            // runtime symbols during linking.
            link = GlobalValue::InternalLinkage;
        }

        Function* function = Function::Create(
            func_type,
            link,
            llvm_func_name,
            module.get()
        );
        applyDefineFunctionAttributes(ast->operation.define_op, function);

        // Set parameter names
        auto arg_it = function->arg_begin();
        if (ast->operation.define_op.parameters) {
            for (uint64_t i = 0; i < num_params && arg_it != function->arg_end(); ++i, ++arg_it) {
                if (ast->operation.define_op.parameters[i].type == ESHKOL_VAR &&
                    ast->operation.define_op.parameters[i].variable.id) {
                    arg_it->setName(ast->operation.define_op.parameters[i].variable.id);
                }
            }
        }
        // Set name for rest parameter
        if (is_variadic && arg_it != function->arg_end()) {
            arg_it->setName(ast->operation.define_op.rest_param);
        }

        // VARIADIC FIX: Register variadic function info
        //
        // REDEFINE-SHADOW FIX: When a user redefines a stdlib function with a
        // different (variadic vs fixed-arity) signature, the call sites
        // dispatch through `variadic_function_info` (line ~14233), not the
        // fresh signature on the LLVM Function we just created.  If we
        // *don't* update or clear this map, the second `(define …)` keeps
        // the stdlib's variadic entry — the codegen lowers calls with
        // stdlib's calling convention, the linker resolves to the user's
        // strong external (after ce4ec65), and we get a no-capture arity
        // mismatch warning at compile and a runtime "Type error in =" or
        // crash.  Reproducer: tests/features/ultimate_math_stress.esk
        // before its workaround commit defining `gradient-descent` (4
        // fixed args) on top of stdlib's `(gradient-descent f x0 . opts)`
        // (variadic 2+rest).
        //
        // Always overwrite or erase so the latest define wins:
        if (is_variadic) {
            variadic_function_info[func_name] = std::make_pair(num_params, true);
            // REPL MODE: Also register in global REPL context for cross-evaluation calls
            if (g_repl_mode_enabled) {
                eshkol_repl_register_variadic_function(func_name, num_params, true);
            }
            // Persist variadic-ness in the LLVM function attribute so a
            // consumer reading stdlib.bc (e.g. the REPL's ReplJITContext
            // discovering stdlib.o symbols) can re-populate its variadic
            // registry. Without this, `(make-list 3 'x)` crossing from a
            // user REPL expression into a precompiled stdlib function has
            // no way to know it should cons args into a list first — it
            // emits fixed-arity IR and the stdlib body reads garbage for
            // `(cdr args)`.
            function->addFnAttr("eshkol-variadic",
                                std::to_string(num_params));
            eshkol_debug("Registered variadic function %s with %llu fixed params",
                        func_name, (unsigned long long)num_params);
        } else {
            // The new definition is fixed-arity.  Drop any leftover
            // variadic entry from a prior define (the redefine-shadow
            // case) so call-site dispatch uses the new signature.
            auto stale_var = variadic_function_info.find(func_name);
            if (stale_var != variadic_function_info.end()) {
                eshkol_debug("Clearing stale variadic entry for redefined function %s",
                             func_name);
                variadic_function_info.erase(stale_var);
            }
            if (g_repl_mode_enabled) {
                eshkol_repl_register_variadic_function(func_name, num_params, false);
            }
        }

        // FUNCTION-AS-VALUE FIX: Record arity for closure wrapping when function is used as value
        function_arity_table[func_name] = num_params;

        // ESH-0078: Record the function's source body AST so an AD operator
        // applied to this function by name (e.g. (gradient L x)) can run the
        // same source-level tensor-flow analysis inline lambdas get.
        if (ast->operation.define_op.value) {
            function_body_ast[func_name] = ast->operation.define_op.value;
        }
        // ESH-0187: record the full define node (params + body) for P2 mono.
        function_def_ast[func_name] = ast;

        // DWARF DEBUG INFO: attach a *declaration* subprogram. This function has
        // no body yet, and may never get one (`:external` defines resolve to the
        // pre-linked stdlib object). codegenFunctionDefinition upgrades this to a
        // definition subprogram at the moment it creates the entry block -- see
        // createDefineSubprogram for why the flavour must track the body.
        if (emit_debug_info_ && di_builder_ && di_file_) {
            unsigned line_no = ast->line > 0 ? ast->line : 1;
            DISubprogram* di_sp = createDefineSubprogram(
                function, func_name, line_no, num_params, is_variadic,
                /*is_definition=*/false);
            if (di_sp) {
                function->setSubprogram(di_sp);
                eshkol_debug("Attached declaration DISubprogram to %s at line %u",
                             func_name, line_no);
            }
        }

        registerContextFunction(func_name, function);
        declared_functions_by_ast[ast] = function;
        eshkol_debug("Created polymorphic function declaration: %s with %llu tagged_value parameters%s",
                    func_name, (unsigned long long)num_params, is_variadic ? " (variadic)" : "");
    }

void EshkolLLVMCodeGen::preGenerateTopLevelLambdas(const eshkol_ast_t* asts, size_t num_asts) {
        // Create a temporary init function to use as insertion point for any capture loads
        FunctionType* init_type = FunctionType::get(void_type, false);
        Function* init_func = Function::Create(init_type, Function::InternalLinkage,
                                                "__lambda_init__", module.get());
        BasicBlock* init_entry = BasicBlock::Create(*context, "entry", init_func);
        bool generated_any = false;

        IRBuilderBase::InsertPoint saved_point = builder->saveIP();
        Function* saved_function = current_function;

        builder->SetInsertPoint(init_entry);
        current_function = init_func;
        // __lambda_init__ has no DISubprogram; drop any inherited location.
        anchorDebugLocationToCurrentFunction();

        for (size_t i = 0; i < num_asts; i++) {
            // Look for (define var (lambda ...)) patterns
            if (asts[i].type == ESHKOL_OP &&
                asts[i].operation.op == ESHKOL_DEFINE_OP &&
                !asts[i].operation.define_op.is_external &&
                !asts[i].operation.define_op.is_function) {

                const char* var_name = asts[i].operation.define_op.name;
                const eshkol_ast_t* value = asts[i].operation.define_op.value;

                // Check if value is a lambda expression
                if (value && value->type == ESHKOL_OP &&
                    value->operation.op == ESHKOL_LAMBDA_OP) {

                    eshkol_debug("Pre-generating lambda for top-level define: %s", var_name);
                    generated_any = true;

                    // Generate the lambda function
                    Value* lambda_func = codegenLambda(&value->operation);

                    // A reassigned name gets no static alias and no source
                    // alias: neither describes the binding after the
                    // assignment (static_callee_binding.h).
                    if (lambda_func && isa<Function>(lambda_func) &&
                        !isReassignedTopLevelName(var_name)) {
                        Function* actual_func = cast<Function>(lambda_func);
                        // Store the function reference for gradient/derivative resolution
                        symbol_table[std::string(var_name) + "_func"] = actual_func;
                        global_symbol_table[std::string(var_name) + "_func"] = actual_func;
                        eshkol_debug("Pre-generated lambda stored as %s_func", var_name);

                        // HOMOICONIC FIX: Pre-create the var_sexpr global so display code can find it
                        // The actual S-expression value will be copied later during variable definition
                        std::string lambda_name = actual_func->getName().str();
                        std::string lambda_sexpr_key = lambda_name + "_sexpr";
                        std::string var_sexpr_key = std::string(var_name) + "_sexpr";

                        GlobalVariable* lambda_sexpr_global = module->getNamedGlobal(lambda_sexpr_key);
                        if (lambda_sexpr_global && !module->getNamedGlobal(var_sexpr_key)) {
                            // Create var_sexpr global (initial value will be set later)
                            new GlobalVariable(
                                *module, int64_type, false,
                                sexprGlobalLinkage(library_mode, GlobalValue::ExternalLinkage),
                                ConstantInt::get(int64_type, 0),
                                var_sexpr_key
                            );
                            eshkol_debug("Pre-created S-expression alias global: %s for %s",
                                        var_sexpr_key.c_str(), lambda_sexpr_key.c_str());
                        }
                    }
                }
            }
        }

        if (generated_any) {
            builder->CreateRetVoid();
        }

        // Restore state
        builder->restoreIP(saved_point);
        current_function = saved_function;

        if (!generated_any) {
            init_func->eraseFromParent();
        }
    }

void EshkolLLVMCodeGen::declareNestedFunctions(const eshkol_ast_t* ast) {
        if (!ast) return;
        thread_local size_t declare_depth = 0;
        if (declare_depth >= eshkol_reader_max_pass_depth()) return;
        struct DeclareDepthGuard {
            size_t& d;
            explicit DeclareDepthGuard(size_t& depth) : d(depth) { ++d; }
            ~DeclareDepthGuard() { --d; }
        } depth_guard(declare_depth);

        // Check if this is a function definition - just recurse, don't declare
        // (nested functions are handled at codegen time by codegenNestedFunctionDefinition)
        if (ast->type == ESHKOL_OP && ast->operation.op == ESHKOL_DEFINE_OP &&
            ast->operation.define_op.is_function) {
            // Recurse into the function body to find deeper nested functions
            if (ast->operation.define_op.value) {
                declareNestedFunctions(ast->operation.define_op.value);
            }
        }

        // Recurse into operation operands
        if (ast->type == ESHKOL_OP) {
            {
                enum class AstRoute { Define, Sequence, Let, Call, Lambda, OtherOperations };
                switch (eshkol::routeAstOperation(ast->operation.op,
                    eshkol::AstRouteGroup<AstRoute::Define, ESHKOL_DEFINE_OP>{},
                    eshkol::AstRouteGroup<AstRoute::Sequence, ESHKOL_SEQUENCE_OP>{},
                    eshkol::AstRouteGroup<AstRoute::Let,
                        ESHKOL_LET_OP, ESHKOL_LET_STAR_OP, ESHKOL_LETREC_OP, ESHKOL_LETREC_STAR_OP
                    >{},
                    eshkol::AstRouteGroup<AstRoute::Call, ESHKOL_CALL_OP>{},
                    eshkol::AstRouteGroup<AstRoute::Lambda, ESHKOL_LAMBDA_OP>{},
                    eshkol::AstRouteGroup<AstRoute::OtherOperations,
                        ESHKOL_INVALID_OP, ESHKOL_COMPOSE_OP, ESHKOL_IF_OP, ESHKOL_ADD_OP,
                        ESHKOL_SUB_OP, ESHKOL_MUL_OP, ESHKOL_DIV_OP, ESHKOL_EXTERN_OP,
                        ESHKOL_EXTERN_VAR_OP, ESHKOL_AND_OP, ESHKOL_OR_OP, ESHKOL_COND_OP,
                        ESHKOL_CASE_OP, ESHKOL_MATCH_OP, ESHKOL_DO_OP, ESHKOL_WHEN_OP,
                        ESHKOL_UNLESS_OP, ESHKOL_QUOTE_OP, ESHKOL_QUASIQUOTE_OP, ESHKOL_UNQUOTE_OP,
                        ESHKOL_UNQUOTE_SPLICING_OP, ESHKOL_SET_OP, ESHKOL_DEFINE_TYPE_OP, ESHKOL_HOTT_OP, ESHKOL_IMPORT_OP,
                        ESHKOL_REQUIRE_OP, ESHKOL_PROVIDE_OP, ESHKOL_WITH_REGION_OP, ESHKOL_OWNED_OP,
                        ESHKOL_MOVE_OP, ESHKOL_BORROW_OP, ESHKOL_SHARED_OP, ESHKOL_WEAK_REF_OP,
                        ESHKOL_TENSOR_OP, ESHKOL_DIFF_OP, ESHKOL_DERIVATIVE_OP, ESHKOL_GRADIENT_OP,
                        ESHKOL_JACOBIAN_OP, ESHKOL_HESSIAN_OP, ESHKOL_DIVERGENCE_OP, ESHKOL_CURL_OP,
                        ESHKOL_LAPLACIAN_OP, ESHKOL_DIRECTIONAL_DERIV_OP, ESHKOL_TAYLOR_OP, ESHKOL_DERIVATIVE_N_OP,
                        ESHKOL_TYPE_ANNOTATION_OP, ESHKOL_FORALL_OP, ESHKOL_GUARD_OP, ESHKOL_RAISE_OP,
                        ESHKOL_LET_VALUES_OP, ESHKOL_LET_STAR_VALUES_OP, ESHKOL_VALUES_OP, ESHKOL_CALL_WITH_VALUES_OP,
                        ESHKOL_DEFINE_SYNTAX_OP, ESHKOL_LET_SYNTAX_OP, ESHKOL_LETREC_SYNTAX_OP, ESHKOL_CALL_CC_OP,
                        ESHKOL_DYNAMIC_WIND_OP, ESHKOL_LOGIC_VAR_OP, ESHKOL_UNIFY_OP, ESHKOL_MAKE_SUBST_OP,
                        ESHKOL_WALK_OP, ESHKOL_MAKE_FACT_OP, ESHKOL_MAKE_KB_OP, ESHKOL_KB_ASSERT_OP,
                        ESHKOL_KB_QUERY_OP, ESHKOL_MAKE_FACTOR_GRAPH_OP, ESHKOL_FG_ADD_FACTOR_OP, ESHKOL_FG_INFER_OP,
                        ESHKOL_FREE_ENERGY_OP, ESHKOL_EXPECTED_FREE_ENERGY_OP, ESHKOL_MAKE_WORKSPACE_OP, ESHKOL_WS_REGISTER_OP,
                        ESHKOL_WS_STEP_OP, ESHKOL_FG_UPDATE_CPT_OP, ESHKOL_FG_OBSERVE_OP, ESHKOL_LOGIC_VAR_PRED_OP,
                        ESHKOL_SUBSTITUTION_PRED_OP, ESHKOL_KB_PRED_OP, ESHKOL_FACT_PRED_OP, ESHKOL_FACTOR_GRAPH_PRED_OP,
                        ESHKOL_WORKSPACE_PRED_OP, ESHKOL_CASE_LAMBDA_OP, ESHKOL_DEFINE_RECORD_TYPE_OP, ESHKOL_PARAMETERIZE_OP,
                        ESHKOL_MAKE_PARAMETER_OP, ESHKOL_COND_EXPAND_OP, ESHKOL_INCLUDE_OP, ESHKOL_SYNTAX_ERROR_OP,
                        ESHKOL_KB_QUERY_PREFIX_OP, ESHKOL_DNC_MAKE_OP, ESHKOL_DNC_CONTENT_ADDR_OP, ESHKOL_DNC_LOC_ADDR_OP,
                        ESHKOL_DNC_READ_OP, ESHKOL_DNC_WRITE_OP, ESHKOL_DNC_ALLOC_WEIGHTS_OP, ESHKOL_DNC_READ_GRAD_OP,
                        ESHKOL_DNC_PRED_OP, ESHKOL_SDNC_PROGRAM_OP, ESHKOL_SDNC_RUN_OP, ESHKOL_SDNC_WEIGHT_GRAD_OP,
                        ESHKOL_SDNC_PARAMS_OP, ESHKOL_SDNC_SET_PARAMS_OP, ESHKOL_SDNC_IMPROVE_OP, ESHKOL_SDNC_PRED_OP,
                        ESHKOL_THE_OP
                    >{}
                )) {
                case AstRoute::Define:
                    if (ast->operation.define_op.value) {
                        declareNestedFunctions(ast->operation.define_op.value);
                    }
                    break;
                case AstRoute::Sequence:
                    for (uint64_t i = 0; i < ast->operation.sequence_op.num_expressions; i++) {
                        declareNestedFunctions(&ast->operation.sequence_op.expressions[i]);
                    }
                    break;
                case AstRoute::Let:
                    // Check bindings for function definitions (bindings are cons cells: (var . value))
                    for (uint64_t i = 0; i < ast->operation.let_op.num_bindings; i++) {
                        const eshkol_ast_t* binding = &ast->operation.let_op.bindings[i];
                        if (binding->type == ESHKOL_CONS && binding->cons_cell.cdr) {
                            declareNestedFunctions(binding->cons_cell.cdr);
                        }
                    }
                    // Check body
                    if (ast->operation.let_op.body) {
                        declareNestedFunctions(ast->operation.let_op.body);
                    }
                    break;
                case AstRoute::Call:
                    if (ast->operation.call_op.func) {
                        declareNestedFunctions(ast->operation.call_op.func);
                    }
                    for (uint64_t i = 0; i < ast->operation.call_op.num_vars; i++) {
                        declareNestedFunctions(&ast->operation.call_op.variables[i]);
                    }
                    break;
                case AstRoute::Lambda:
                    if (ast->operation.lambda_op.body) {
                        declareNestedFunctions(ast->operation.lambda_op.body);
                    }
                    break;
                case AstRoute::OtherOperations:
                    break;
            }
            }
        }
        // Also handle cons cells (for list structures)
        else if (ast->type == ESHKOL_CONS) {
            if (ast->cons_cell.car) declareNestedFunctions(ast->cons_cell.car);
            if (ast->cons_cell.cdr) declareNestedFunctions(ast->cons_cell.cdr);
        }
    }

bool EshkolLLVMCodeGen::isLibraryInitAST(const eshkol_ast_t& ast) const {
        if (ast.type != ESHKOL_OP) {
            return false;
        }
        if (ast.operation.op == ESHKOL_DEFINE_OP) {
            return !ast.operation.define_op.is_function;
        }
        return ast.operation.op == ESHKOL_SET_OP;
    }

void EshkolLLVMCodeGen::codegenLibraryInitAST(const eshkol_ast_t& ast) {
        codegenAST(&ast);
        if (ast.operation.op == ESHKOL_DEFINE_OP) {
            eshkol_debug("Library init: initialized global variable: %s",
                         ast.operation.define_op.name);
        } else if (ast.operation.op == ESHKOL_SET_OP) {
            eshkol_debug("Library init: executed set! for: %s",
                         ast.operation.set_op.name ? ast.operation.set_op.name : "(unknown)");
        }
    }

Function* EshkolLLVMCodeGen::createLibraryInitChunkFunction(
        FunctionType* init_type,
        size_t chunk_index,
        const eshkol_ast_t* asts,
        const std::vector<size_t>& init_indices,
        size_t begin_index,
        size_t end_index
) {
        std::string chunk_name = "__eshkol_lib_init_chunk_" + std::to_string(chunk_index);
        Function* chunk_func = Function::Create(init_type, Function::InternalLinkage,
                                                chunk_name, module.get());
        chunk_func->addFnAttr(Attribute::NoInline);

        BasicBlock* entry = BasicBlock::Create(*context, "entry", chunk_func);
        IRBuilderBase::InsertPoint saved_point = builder->saveIP();
        Function* saved_function = current_function;

        builder->SetInsertPoint(entry);
        current_function = chunk_func;

        Value* arena_param = chunk_func->arg_begin();
        arena_param->setName("arena");

        for (size_t i = begin_index; i < end_index; i++) {
            codegenLibraryInitAST(asts[init_indices[i]]);
        }

        if (builder->GetInsertBlock() && !eshkol::llvm_compat::terminatorOrNull(builder->GetInsertBlock())) {
            builder->CreateRetVoid();
        }

        builder->restoreIP(saved_point);
        current_function = saved_function;
        return chunk_func;
    }

void EshkolLLVMCodeGen::emitLambdaSExprRegistration(const LambdaSExprMetadata& meta) {
        Value* sexpr_ptr = codegenLambdaToSExpr(meta.lambda_ast);
        std::string sexpr_key = meta.lambda_name + "_sexpr";
        GlobalVariable* sexpr_global = module->getNamedGlobal(sexpr_key);
        if (!sexpr_global) {
            sexpr_global = new GlobalVariable(
                *module, int64_type, false,
                sexprGlobalLinkage(library_mode),
                ConstantInt::get(int64_type, 0),
                sexpr_key
            );
        }
        builder->CreateStore(sexpr_ptr, sexpr_global);
        global_symbol_table[sexpr_key] = sexpr_global;

        // Register this lambda in the registry for homoiconic display
        Function* lambda_func = resolveFunctionByLogicalName(meta.lambda_name);
        if (lambda_func) {
            Value* func_ptr_int = builder->CreatePtrToInt(lambda_func, intptr_type);
            Value* name_str = builder->CreateGlobalString(meta.lambda_name);
            builder->CreateCall(eshkol_lambda_registry_add_func,
                {func_ptr_int, toIntPtr(sexpr_ptr), name_str});
            eshkol_debug("Library init: registered lambda '%s' in homoiconic registry",
                         meta.lambda_name.c_str());
        }
    }

Function* EshkolLLVMCodeGen::createLibraryLambdaSExprChunkFunction(
        FunctionType* init_type,
        size_t chunk_index,
        size_t begin_index,
        size_t end_index
) {
        std::string chunk_name = "__eshkol_lib_init_sexpr_chunk_" + std::to_string(chunk_index);
        Function* chunk_func = Function::Create(init_type, Function::InternalLinkage,
                                                chunk_name, module.get());
        chunk_func->addFnAttr(Attribute::NoInline);

        BasicBlock* entry = BasicBlock::Create(*context, "entry", chunk_func);
        IRBuilderBase::InsertPointGuard insertion_guard(*builder);
        Function* saved_function = current_function;

        builder->SetInsertPoint(entry);
        builder->SetCurrentDebugLocation(DebugLoc());
        current_function = chunk_func;

        Value* arena_param = chunk_func->arg_begin();
        arena_param->setName("arena");

        for (size_t i = begin_index; i < end_index; i++) {
            emitLambdaSExprRegistration(pending_lambda_sexprs[i]);
        }

        builder->CreateRetVoid();
        current_function = saved_function;
        return chunk_func;
    }

void EshkolLLVMCodeGen::finalizeLibrarySymbols(const eshkol_ast_t* asts, size_t num_asts) {
        // Make named functions external linkage for library export
        // Keep lambda functions as internal to avoid conflicts with user code
        for (auto& pair : function_table) {
            if (pair.second && pair.first != "__lambda_init__") {
                if (pair.second->isDeclaration()) {
                    continue;
                }
                // Skip runtime functions that need external linkage (they're declarations, not definitions)
                if (pair.first.find("eshkol_") == 0 || pair.first.find("arena_") == 0) {
                    // Keep external linkage for runtime function declarations
                    continue;
                }
                // Only export user-defined named functions, not lambdas.
                //
                // Library mode wants WEAK linkage so user code can override
                // a stdlib symbol with their own definition without a
                // duplicate-symbol link error.  publicDefinitionLinkage(true)
                // returns LinkOnceODRLinkage on macOS/Linux and
                // WeakAnyLinkage on Windows (COFF treats linkonce_odr as a
                // strict ODR contract that's too strict for user override).
                //
                // Hardcoding ExternalLinkage here (the previous non-Windows
                // path) defeated the override; for example
                // tests/features/ultimate_math_stress.esk defining its own
                // vec-scale collided with lib/math/ode.esk's helper
                // vec-scale because both were strong external.
                if (!isLambdaName(pair.first)) {
                    bool has_explicit_linkage = false;
                    for (size_t i = 0; i < num_asts; ++i) {
                        if (asts[i].type == ESHKOL_OP &&
                            asts[i].operation.op == ESHKOL_DEFINE_OP &&
                            asts[i].operation.define_op.is_function &&
                            asts[i].operation.define_op.name &&
                            pair.first == asts[i].operation.define_op.name) {
                            has_explicit_linkage =
                                asts[i].operation.define_op.export_symbol ||
                                asts[i].operation.define_op.is_weak;
                            break;
                        }
                    }
                    if (!has_explicit_linkage) {
                        pair.second->setLinkage(publicDefinitionLinkage(true));
                    }
                } else {
                    pair.second->setLinkage(GlobalValue::InternalLinkage);
                }
            }
        }
        // Also make lambda sexpr globals internal
        for (auto& G : module->globals()) {
            std::string name = G.getName().str();
            if (isLambdaName(name) && name.find("_sexpr") != std::string::npos) {
                G.setLinkage(GlobalValue::InternalLinkage);
            }
        }

        // Resolve tail-transfer forwarders before shared-library or freestanding
        // export wrappers rename top-level definitions to internal ABI symbols.
        finalizeTailTransferThunks();
        finalizeWideVariadicDispatcher();
        emitSharedLibraryExportWrappers(asts, num_asts);
        emitFreestandingScalarExportWrappers(asts, num_asts);
    }

EshkolLLVMCodeGen::SharedLibraryExportAbi EshkolLLVMCodeGen::sharedLibraryExportAbi() const {
        const llvm::Triple triple = getModuleTargetTriple(*module);
        if (!triple.isArch64Bit()) {
            // 16-byte aggregates return via memory on i386/ARM32/wasm32 but
            // their arguments are passed by value on the stack, so neither
            // coercion above models the C ABI.
            return SharedLibraryExportAbi::Unsupported;
        }
        if (triple.isOSWindows() && triple.getArch() == llvm::Triple::x86_64) {
            return SharedLibraryExportAbi::MemorySret;
        }
        switch (triple.getArch()) {
            case llvm::Triple::aarch64:
            case llvm::Triple::aarch64_be:
            case llvm::Triple::x86_64:
            case llvm::Triple::riscv64:   // LP64D: two integer eightbytes -> a0:a1
            case llvm::Triple::ppc64le:   // ELFv2 -> r3:r4 (NOT ELFv1, which is memory)
            case llvm::Triple::loongarch64:
                return SharedLibraryExportAbi::RegisterPair;
            default:
                return SharedLibraryExportAbi::Unsupported;
        }
    }


#endif // ESHKOL_LLVM_BACKEND_ENABLED
