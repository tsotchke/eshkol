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
            auto* header_type = StructType::get(*context, {int8_type, int8_type, Type::getInt16Ty(*context), int32_type});
            auto* header = ConstantStruct::get(header_type, {
                ConstantInt::get(int8_type, CALLABLE_SUBTYPE_LAMBDA_SEXPR), ConstantInt::get(int8_type, 0),
                ConstantInt::get(Type::getInt16Ty(*context), 0),
                ConstantInt::get(int32_type, layout.getTypeAllocSize(payload_type).getFixedValue())});
            auto* object_type = StructType::get(*context, {header_type, payload_type});
            auto linkage = func->hasLocalLinkage() ? GlobalValue::InternalLinkage : GlobalValue::LinkOnceODRLinkage;
            object = new GlobalVariable(*module, object_type, false, linkage,
                                        ConstantStruct::get(object_type, {header, payload}), key);
            object->setAlignment(Align(8));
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

std::string EshkolLLVMCodeGen::sharedLibraryImplSymbolName(const std::string& name) {
        return name + "__eshkol_internal_abi";
    }

Type* EshkolLLVMCodeGen::freestandingExportScalarType(eshkol::hott::TypeId t, bool allow_void) {
        if (auto shape = machineIntegerShape(t)) {
            return IntegerType::get(*context, shape->bits);
        }
        if (t == eshkol::hott::BuiltinTypes::Pointer) return ptr_type;
        if (allow_void && t == eshkol::hott::BuiltinTypes::Null) return void_type;
        return nullptr;
    }

void EshkolLLVMCodeGen::emitFreestandingScalarExportWrappers(const eshkol_ast_t* asts, size_t num_asts) {
        if (!freestanding_codegen_ || g_repl_mode_enabled) return;

        for (size_t i = 0; i < num_asts; ++i) {
            if (asts[i].type != ESHKOL_OP || asts[i].operation.op != ESHKOL_DEFINE_OP) continue;
            const auto& def = asts[i].operation.define_op;
            if (!def.is_function || !def.export_symbol || !def.name || def.is_variadic) continue;

            const std::string symbol = def.export_name ? def.export_name : def.name;
            Function* impl = module->getFunction(symbol);
            if (!impl || impl->isDeclaration()) continue;
            FunctionType* impl_type = impl->getFunctionType();
            if (impl_type->isVarArg() || impl_type->getReturnType() != tagged_value_type ||
                impl_type->getNumParams() != def.num_params) {
                continue;
            }

            // Every parameter and the return must carry a machine annotation.
            std::vector<Type*> native_params;
            std::vector<eshkol::hott::TypeId> param_hott;
            bool scalar_signature = def.return_type != nullptr;
            for (uint64_t p = 0; scalar_signature && p < def.num_params; ++p) {
                if (!def.param_types || !def.param_types[p]) { scalar_signature = false; break; }
                eshkol::hott::TypeId t = resolveDeclaredHottTypeId(def.param_types[p]);
                Type* native = freestandingExportScalarType(t, false);
                if (!native) { scalar_signature = false; break; }
                native_params.push_back(native);
                param_hott.push_back(t);
            }
            eshkol::hott::TypeId ret_hott = eshkol::hott::BuiltinTypes::Value;
            Type* native_ret = nullptr;
            if (scalar_signature) {
                ret_hott = resolveDeclaredHottTypeId(def.return_type);
                native_ret = freestandingExportScalarType(ret_hott, true);
                scalar_signature = native_ret != nullptr;
            }
            if (!scalar_signature) {
                eshkol_warn("freestanding export '%s' keeps Eshkol's internal calling "
                            "convention; annotate every parameter and the return with a "
                            "machine type (u8..u64, i8..i64, usize, isize, ptr, null) to "
                            "export it with the C ABI",
                            symbol.c_str());
                continue;
            }

            impl->setName(symbol + ".eshkol");
            impl->setLinkage(GlobalValue::InternalLinkage);
            impl->setSection("");

            Function* thunk = Function::Create(
                FunctionType::get(native_ret, native_params, false),
                def.is_weak ? GlobalValue::WeakAnyLinkage : GlobalValue::ExternalLinkage,
                symbol, module.get());
            if (thunk->getName() != symbol) {
                eshkol_error("freestanding export name '%s' is already taken", symbol.c_str());
                thunk->eraseFromParent();
                markFatalCodegenError();
                return;
            }
            if (def.link_section) thunk->setSection(def.link_section);
            if (def.has_alignment) thunk->setAlignment(Align(def.alignment));
            if (def.is_no_return) thunk->addFnAttr(Attribute::NoReturn);
            if (def.is_used) markGlobalValueUsed(thunk);
            thunk->addFnAttr(Attribute::NoUnwind);

            if (def.is_no_alloc) {
                thunk->addFnAttr("eshkol.no-alloc", "true");
                no_alloc_functions_.insert(thunk);
            }
            if (def.is_arch_hal) {
                thunk->addFnAttr("eshkol.arch-hal", "true");
                arch_hal_functions_.insert(thunk);
            }
            if (def.is_fpu_safe) {
                thunk->addFnAttr("eshkol.fpu-safe", "true");
                fpu_safe_functions_.insert(thunk);
            }

            if (def.is_naked) {
                if (def.num_params != 0 || !native_ret->isVoidTy()) {
                    eshkol_error("freestanding :naked export '%s' must take 0 parameters and return null",
                                 symbol.c_str());
                    thunk->eraseFromParent();
                    markFatalCodegenError();
                    return;
                }
                thunk->addFnAttr(Attribute::Naked);
                thunk->addFnAttr(Attribute::NoRedZone);
                thunk->addFnAttr(Attribute::NoImplicitFloat);
                naked_functions_.insert(thunk);
                if (def.is_no_alloc || freestanding_kernel_codegen_) {
                    no_alloc_functions_.insert(thunk);
                }

                IRBuilderBase::InsertPoint saved_point = builder->saveIP();
                DebugLoc saved_loc = builder->getCurrentDebugLocation();
                builder->SetCurrentDebugLocation(DebugLoc());
                builder->SetInsertPoint(BasicBlock::Create(*context, "entry", thunk));

                bool has_asm = false;
                for (BasicBlock& bb : *impl) {
                    for (Instruction& inst : bb) {
                        if (auto* cb = dyn_cast<CallBase>(&inst)) {
                            if (cb->isInlineAsm() && cb->arg_size() == 0 && cb->getType()->isVoidTy()) {
                                builder->CreateCall(cb->getFunctionType(), cb->getCalledOperand());
                                has_asm = true;
                                continue;
                            }
                            eshkol_error(":naked function '%s' may only contain 0-arg void unsafe-asm or target-intrinsic instructions",
                                         symbol.c_str());
                            markFatalCodegenError();
                            builder->restoreIP(saved_point);
                            builder->SetCurrentDebugLocation(saved_loc);
                            return;
                        }
                    }
                }
                if (!has_asm) {
                    eshkol_error(":naked function '%s' must emit at least one unsafe-asm or target-intrinsic instruction",
                                 symbol.c_str());
                    markFatalCodegenError();
                }
                if (def.is_no_return) {
                    builder->CreateUnreachable();
                } else {
                    builder->CreateRetVoid();
                }
                builder->restoreIP(saved_point);
                builder->SetCurrentDebugLocation(saved_loc);
                impl->eraseFromParent();
                continue;
            }

            if (def.is_interrupt) {
                thunk->addFnAttr(Attribute::NoRedZone);
                thunk->addFnAttr(Attribute::NoImplicitFloat);
                thunk->addFnAttr("eshkol.interrupt", "true");
                impl->addFnAttr(Attribute::NoRedZone);
                impl->addFnAttr(Attribute::NoImplicitFloat);
                impl->addFnAttr(Attribute::AlwaysInline);
                interrupt_functions_.insert(thunk);
                no_alloc_functions_.insert(thunk);
                const Triple triple(module->getTargetTriple());
                if (triple.isX86() && native_ret->isVoidTy() &&
                    def.num_params == 1 && native_params[0]->isPointerTy()) {
                    thunk->setCallingConv(CallingConv::X86_INTR);
                    StructType* frame_ty = StructType::get(
                        *context, {int64_type, int64_type, int64_type, int64_type, int64_type});
                    thunk->addParamAttr(0, Attribute::getWithByValType(*context, frame_ty));
                } else if (triple.isRISCV() && native_ret->isVoidTy() && def.num_params == 0) {
                    thunk->addFnAttr("interrupt", "machine");
                }
            }

            IRBuilderBase::InsertPoint saved_point = builder->saveIP();
            DebugLoc saved_loc = builder->getCurrentDebugLocation();
            builder->SetCurrentDebugLocation(DebugLoc());
            builder->SetInsertPoint(BasicBlock::Create(*context, "entry", thunk));

            std::vector<Value*> args;
            for (uint64_t p = 0; p < def.num_params; ++p) {
                Value* raw = thunk->getArg(p);
                Value* bits = raw->getType()->isPointerTy()
                    ? builder->CreatePtrToInt(raw, int64_type)
                    : builder->CreateIntCast(raw, int64_type,
                                             machineIntegerShape(param_hott[p])->is_signed);
                args.push_back(packInt64ToTaggedValue(bits, true));
            }
            Value* result = builder->CreateCall(impl, args);
            if (native_ret->isVoidTy()) {
                builder->CreateRetVoid();
            } else {
                Value* bits = unpackInt64FromTaggedValue(result);
                if (native_ret->isPointerTy()) {
                    builder->CreateRet(builder->CreateIntToPtr(toIntPtr(bits), ptr_type));
                } else {
                    builder->CreateRet(builder->CreateTrunc(bits, native_ret));
                }
            }

            builder->restoreIP(saved_point);
            builder->SetCurrentDebugLocation(saved_loc);
        }
    }

void EshkolLLVMCodeGen::emitSharedLibraryExportWrappers(const eshkol_ast_t* asts, size_t num_asts) {
        if (!shared_library_exports_) return;

        const SharedLibraryExportAbi abi = sharedLibraryExportAbi();
        if (abi == SharedLibraryExportAbi::Unsupported) {
            eshkol_error(
                "--shared-lib cannot export the C ABI for tagged values on "
                "target '%s': a 16-byte aggregate does not travel in two "
                "general-purpose registers there. Build a relocatable object "
                "instead (--shared-lib -c) or target a 64-bit platform.",
                getModuleTargetTriple(*module).str().c_str());
            fatal_codegen_error_ = true;
            return;
        }

        // Collect the export set from the AST so only genuine top-level
        // `(define (f …) …)` functions are wrapped — never lambdas, helper
        // thunks, or runtime declarations.
        std::vector<std::string> export_names;
        std::unordered_set<std::string> seen;
        for (size_t i = 0; i < num_asts; ++i) {
            if (asts[i].type != ESHKOL_OP ||
                asts[i].operation.op != ESHKOL_DEFINE_OP ||
                !asts[i].operation.define_op.is_function ||
                !asts[i].operation.define_op.name) {
                continue;
            }
            std::string name = asts[i].operation.define_op.name;
            if (seen.insert(name).second) {
                export_names.push_back(std::move(name));
            }
        }

        ArrayType* pair_type = ArrayType::get(int64_type, 2);
        const Align tagged_align(8);
        unsigned wrapped = 0;

        for (const std::string& name : export_names) {
            Function* impl = module->getFunction(name);
            if (!impl || impl->isDeclaration() || impl->hasLocalLinkage()) {
                continue;
            }
            FunctionType* impl_type = impl->getFunctionType();
            bool all_tagged = !impl_type->isVarArg() &&
                              impl_type->getReturnType() == tagged_value_type;
            for (Type* param : impl_type->params()) {
                if (param != tagged_value_type) {
                    all_tagged = false;
                    break;
                }
            }
            if (!all_tagged) {
                // A signature of plain scalars already speaks an ABI C can
                // call directly — LLVM's convention for an i64 or a double IS
                // the platform's — so there is nothing to coerce and nothing to
                // say.  But ANY aggregate left in a signature this pass did not
                // wrap (a partially-tagged specialization, a dual number, a
                // varargs export) has the same flatten-per-field problem the
                // pass exists to fix, and the pass does not know its C spelling,
                // so say so rather than export a convention we cannot vouch for.
                bool has_unknown_aggregate =
                    impl_type->getReturnType()->isAggregateType();
                for (Type* param : impl_type->params()) {
                    has_unknown_aggregate |= param->isAggregateType();
                }
                if (has_unknown_aggregate || impl_type->isVarArg()) {
                    eshkol_warn(
                        "--shared-lib: exported function '%s' has a signature "
                        "this compiler cannot map to the platform C ABI; it is "
                        "exported with Eshkol's internal convention and is not "
                        "safe to call from C",
                        name.c_str());
                }
                continue;
            }

            const unsigned arity = impl_type->getNumParams();

            // Move the body to the decorated symbol. Renaming an LLVM Function
            // rewrites the SYMBOL only — every existing use is by pointer, so
            // all in-module Eshkol call sites and every function-as-value
            // closure keep pointing at the real body with the internal
            // convention intact.
            impl->setName(sharedLibraryImplSymbolName(name));

            FunctionType* thunk_type = nullptr;
            if (abi == SharedLibraryExportAbi::RegisterPair) {
                std::vector<Type*> params(arity, pair_type);
                thunk_type = FunctionType::get(pair_type, params, false);
            } else {
                std::vector<Type*> params(arity + 1, ptr_type);
                thunk_type = FunctionType::get(void_type, params, false);
            }

            // The exported name must be a STRONG definition: it is the symbol
            // a host dlsym()s, and a weak one could be preempted by an
            // identically named weak definition elsewhere in the link.
            Function* thunk = Function::Create(thunk_type,
                                               GlobalValue::ExternalLinkage,
                                               name, module.get());
            if (thunk->getName() != name) {
                // Something already owns the exported name; do not silently
                // export a mangled alias.
                eshkol_error("--shared-lib: export name '%s' is already taken "
                             "by another symbol; cannot emit its C ABI thunk",
                             name.c_str());
                thunk->eraseFromParent();
                impl->setName(name);
                fatal_codegen_error_ = true;
                return;
            }
            // The thunk is emitted after the main codegen walk, so it must not
            // disturb the builder's insertion point or debug location.
            BasicBlock* saved_block = builder->GetInsertBlock();
            BasicBlock::iterator saved_point =
                saved_block ? builder->GetInsertPoint() : BasicBlock::iterator();
            DebugLoc saved_loc = builder->getCurrentDebugLocation();
            builder->SetCurrentDebugLocation(DebugLoc());

            BasicBlock* entry = BasicBlock::Create(*context, "entry", thunk);
            builder->SetInsertPoint(entry);

            std::vector<Value*> call_args;
            call_args.reserve(arity);

            if (abi == SharedLibraryExportAbi::RegisterPair) {
                // Inbound: [2 x i64] register pair -> struct, through memory.
                // Clang lowers the C-side coercion exactly this way, so the
                // two agree bit-for-bit including the padding bytes.
                for (unsigned i = 0; i < arity; ++i) {
                    AllocaInst* slot = builder->CreateAlloca(
                        tagged_value_type, nullptr,
                        "export_arg" + std::to_string(i) + "_slot");
                    slot->setAlignment(tagged_align);
                    builder->CreateAlignedStore(thunk->getArg(i), slot,
                                                tagged_align);
                    call_args.push_back(builder->CreateAlignedLoad(
                        tagged_value_type, slot, tagged_align,
                        "export_arg" + std::to_string(i)));
                }
            } else {
                // Windows x64: argument 0 is the sret pointer; each tagged
                // argument arrives as a pointer to the caller's temporary.
                thunk->addParamAttr(0, Attribute::getWithStructRetType(
                                           *context, tagged_value_type));
                thunk->addParamAttr(0, Attribute::NoAlias);
                thunk->addParamAttr(0, Attribute::getWithAlignment(
                                           *context, tagged_align));
                for (unsigned i = 0; i < arity; ++i) {
                    call_args.push_back(builder->CreateAlignedLoad(
                        tagged_value_type, thunk->getArg(i + 1), tagged_align,
                        "export_arg" + std::to_string(i)));
                }
            }

            CallInst* result = builder->CreateCall(impl_type, impl, call_args,
                                                   "export_result");
            result->setCallingConv(impl->getCallingConv());

            if (abi == SharedLibraryExportAbi::RegisterPair) {
                AllocaInst* ret_slot = builder->CreateAlloca(
                    tagged_value_type, nullptr, "export_ret_slot");
                ret_slot->setAlignment(tagged_align);
                builder->CreateAlignedStore(result, ret_slot, tagged_align);
                builder->CreateRet(builder->CreateAlignedLoad(
                    pair_type, ret_slot, tagged_align, "export_ret_pair"));
            } else {
                builder->CreateAlignedStore(result, thunk->getArg(0),
                                            tagged_align);
                builder->CreateRetVoid();
            }

            if (saved_block) {
                builder->SetInsertPoint(saved_block, saved_point);
            } else {
                builder->ClearInsertionPoint();
            }
            builder->SetCurrentDebugLocation(saved_loc);

            // The body keeps whatever linkage finalizeLibrarySymbols chose for
            // it (linkonce_odr / weak, so a user definition can still override
            // a stdlib one); the thunk owns the strong exported name.
            //
            // Pin the body's symbol. The thunk is its only caller, so once the
            // inliner folds the body in, a discardable linkonce_odr definition
            // with no remaining references is exactly what GlobalDCE deletes --
            // and `<name>__eshkol_internal_abi` is a documented entry point
            // (tooling, debuggers, and the ABI test's negative control all name
            // it). `llvm.used` keeps the symbol without blocking the inlining.
            markGlobalValueUsed(impl);
            wrapped++;
        }

        eshkol_info("Shared-library exports: wrapped %u function(s) in the "
                    "platform C ABI (%s)",
                    wrapped,
                    abi == SharedLibraryExportAbi::RegisterPair
                        ? "register pair"
                        : "sret/by-pointer");
    }

void EshkolLLVMCodeGen::markFreestandingNoUnwind() {
        if (!freestanding_codegen_) return;
        for (Function& function : *module) {
            if (function.isDeclaration()) continue;
            function.addFnAttr(Attribute::NoUnwind);
            if (freestanding_kernel_codegen_) {
                function.addFnAttr(Attribute::NoRedZone);
                function.addFnAttr(Attribute::NoImplicitFloat);
            }
        }
    }

void EshkolLLVMCodeGen::verifyFreestandingKernelSafety() {
        if (!freestanding_codegen_ && no_alloc_functions_.empty() && interrupt_functions_.empty()) {
            return;
        }

        auto isForbiddenOalrOrHostedAllocator = [](StringRef name) -> bool {
            return name == "eshkol_os_alloc_pages" ||
                   name == "eshkol_os_free_pages" ||
                   name == "eshkol_os_install_page_hooks" ||
                   name.starts_with("eshkol_os_oalr_") ||
                   name.starts_with("arena_") ||
                   name.starts_with("region_") ||
                   name.starts_with("eshkol_region_") ||
                   name == "malloc" || name == "calloc" ||
                   name == "realloc" || name == "free";
        };

        auto isAllowedNoAllocExternal = [&](const Function* callee) -> bool {
            if (!callee) return false;
            const StringRef name = callee->getName();
            if (isForbiddenOalrOrHostedAllocator(name)) return false;
            if (no_alloc_functions_.count(const_cast<Function*>(callee))) return true;
            if (callee->hasFnAttribute("eshkol.no-alloc")) return true;
            if (name.starts_with("llvm.")) return true;
            if (name.starts_with("eshkol_board_")) return true;
            if (name == "memcpy" || name == "memmove" || name == "memset" || name == "memcmp") {
                return true;
            }
            return false;
        };

        auto isFloatingPointInstruction = [](const Instruction& inst) -> bool {
            switch (inst.getOpcode()) {
                case Instruction::FAdd:
                case Instruction::FSub:
                case Instruction::FMul:
                case Instruction::FDiv:
                case Instruction::FRem:
                case Instruction::FNeg:
                case Instruction::FCmp:
                case Instruction::SIToFP:
                case Instruction::UIToFP:
                case Instruction::FPToSI:
                case Instruction::FPToUI:
                case Instruction::FPExt:
                case Instruction::FPTrunc:
                    return true;
                default:
                    return inst.getType() && inst.getType()->isFPOrFPVectorTy();
            }
        };

        for (Function& function : *module) {
            if (function.isDeclaration()) continue;
            const bool is_isr = interrupt_functions_.count(&function) != 0;
            const bool is_no_alloc = freestanding_kernel_codegen_ || is_isr ||
                                     no_alloc_functions_.count(&function) != 0;
            if (!is_no_alloc) continue;

            const bool is_fpu_safe = fpu_safe_functions_.count(&function) != 0;
            const bool require_no_fpu = (freestanding_kernel_codegen_ || is_isr) && !is_fpu_safe;
            const bool is_hal = arch_hal_functions_.count(&function) != 0;
            const std::string fn_name = function.getName().str();

            for (BasicBlock& bb : function) {
                for (Instruction& inst : bb) {
                    if (require_no_fpu && isFloatingPointInstruction(inst)) {
                        eshkol_error("kernel/interrupt function '%s' uses floating-point operation '%s' without :fpu-safe",
                                     fn_name.c_str(), inst.getOpcodeName());
                        markFatalCodegenError();
                    }

                    auto* cb = dyn_cast<CallBase>(&inst);
                    if (!cb) continue;
                    if (cb->isInlineAsm()) continue;

                    Function* callee = cb->getCalledFunction();
                    if (!callee) {
                        if (!is_hal) {
                            eshkol_error("NoAlloc/interrupt function '%s' performs unverified indirect call (only permitted in :arch-hal)",
                                         fn_name.c_str());
                            markFatalCodegenError();
                        }
                        continue;
                    }

                    if (callee->getName().starts_with("llvm.")) {
                        if (require_no_fpu) {
                            bool touches_fp = callee->getReturnType()->isFPOrFPVectorTy();
                            for (const Value* arg : cb->args()) {
                                if (arg->getType()->isFPOrFPVectorTy()) touches_fp = true;
                            }
                            if (touches_fp) {
                                eshkol_error("kernel/interrupt function '%s' calls floating-point intrinsic '%s' without :fpu-safe",
                                             fn_name.c_str(), callee->getName().str().c_str());
                                markFatalCodegenError();
                            }
                        }
                        continue;
                    }

                    if (callee->isDeclaration()) {
                        if (isForbiddenOalrOrHostedAllocator(callee->getName())) {
                            eshkol_error("NoAlloc/interrupt function '%s' calls forbidden allocating or unverified external symbol '%s' (OALR/page-allocator absolute region isolation)",
                                         fn_name.c_str(), callee->getName().str().c_str());
                            markFatalCodegenError();
                            continue;
                        }
                        if (!isAllowedNoAllocExternal(callee)) {
                            eshkol_error("NoAlloc/interrupt function '%s' calls forbidden allocating or unverified external symbol '%s'",
                                         fn_name.c_str(), callee->getName().str().c_str());
                            markFatalCodegenError();
                        }
                        continue;
                    }

                    const bool callee_no_alloc =
                        freestanding_kernel_codegen_ ||
                        no_alloc_functions_.count(callee) != 0 ||
                        interrupt_functions_.count(callee) != 0;
                    if (!callee_no_alloc) {
                        eshkol_error("NoAlloc/interrupt function '%s' calls non-NoAlloc function '%s'",
                                     fn_name.c_str(), callee->getName().str().c_str());
                        markFatalCodegenError();
                    }
                    if (is_isr && !is_fpu_safe && fpu_safe_functions_.count(callee) != 0) {
                        eshkol_error("interrupt function '%s' calls :fpu-safe function '%s' without :fpu-safe",
                                     fn_name.c_str(), callee->getName().str().c_str());
                        markFatalCodegenError();
                    }
                }
            }
        }
    }

void EshkolLLVMCodeGen::pruneUnusedFreestandingDeclarations() {
        if (!freestanding_codegen_) return;

        unsigned removed_functions = 0;
        unsigned removed_globals = 0;
        bool changed = true;
        while (changed) {
            changed = false;

            std::vector<Function*> functions_to_remove;
            for (Function& function : *module) {
                if (function.getName().starts_with("llvm.")) continue;
                if (!function.use_empty()) continue;
                if (function.isDeclaration() || function.hasLocalLinkage()) {
                    functions_to_remove.push_back(&function);
                }
            }
            for (Function* function : functions_to_remove) {
                function->eraseFromParent();
                removed_functions++;
                changed = true;
            }

            std::vector<GlobalVariable*> globals_to_remove;
            for (GlobalVariable& global : module->globals()) {
                if (global.getName().starts_with("llvm.")) continue;
                if (!global.use_empty()) continue;
                if (global.isDeclaration() || global.hasLocalLinkage()) {
                    globals_to_remove.push_back(&global);
                }
            }
            for (GlobalVariable* global : globals_to_remove) {
                global->eraseFromParent();
                removed_globals++;
                changed = true;
            }
        }

        if (removed_functions || removed_globals) {
            eshkol_debug("Freestanding cleanup removed %u unused functions and %u unused globals",
                         removed_functions, removed_globals);
        }
    }

void EshkolLLVMCodeGen::emitStackGuardCheck() {
        if (freestanding_codegen_ || module->getTargetTriple().isWasm()) {
            return;
        }
        Function* guard_func = module->getFunction("eshkol_stack_guard_check");
        if (!guard_func) {
            FunctionType* guard_type = FunctionType::get(void_type, false);
            guard_func = Function::Create(guard_type, Function::ExternalLinkage,
                "eshkol_stack_guard_check", module.get());
        }
        builder->CreateCall(guard_func);
    }

void EshkolLLVMCodeGen::emitRuntimeShutdownBeforeMainReturn() {
        if (g_repl_mode_enabled || module->getTargetTriple().isWasm()) {
            return;
        }
        FunctionType* runtime_shutdown_type = FunctionType::get(
            void_type, {builder->getInt32Ty()}, false);
        Function* runtime_shutdown_func = module->getFunction("eshkol_runtime_shutdown");
        if (!runtime_shutdown_func) {
            runtime_shutdown_func = Function::Create(
                runtime_shutdown_type, Function::ExternalLinkage,
                "eshkol_runtime_shutdown", module.get());
        }
        // ESHKOL_SHUTDOWN_NONE == 0 (inc/eshkol/core/runtime.h): this is the
        // program's own normal-completion exit, not an error/timeout/signal
        // path (eshkol_runtime_shutdown() is idempotent, so a SIGTERM/SIGINT
        // shutdown that already ran via FFI before main() returns is a
        // harmless no-op here).
        builder->CreateCall(runtime_shutdown_func,
            {ConstantInt::get(builder->getInt32Ty(), 0)});
    }

void EshkolLLVMCodeGen::createMainWrapper() {
        auto emitWasmAbiCheck = [this]() {
            llvm::Function* check = mem ? mem->getWasmAbiCheck() : nullptr;
            if (!check) return;
            llvm::IntegerType* i32 = types->getInt32Type();
            const uint64_t pointer_width =
                types->getIntPtrType()->getIntegerBitWidth() / 8;
            const uint64_t geometry[] = {
                ESHKOL_OBJECT_ABI_VERSION,
                pointer_width,
                ESHKOL_OBJECT_ABI_HEADER_SIZE,
                ESHKOL_OBJECT_ABI_HEADER_ALIGN,
                ESHKOL_OBJECT_ABI_PAYLOAD_ALIGN,
                ESHKOL_OBJECT_ABI_SUBTYPE_OFF,
                ESHKOL_OBJECT_ABI_FLAGS_OFF,
                ESHKOL_OBJECT_ABI_REFCOUNT_OFF,
                ESHKOL_OBJECT_ABI_SIZE_OFF,
                ESHKOL_OBJECT_ABI_LAYOUT_ID_OFF,
                ESHKOL_OBJECT_ABI_OBJECT_ID_OFF,
                ESHKOL_OBJECT_ABI_HOME_OFF,
                ESHKOL_OBJECT_ABI_AUX_OFF,
                sizeof(eshkol_tagged_value_t),
                alignof(eshkol_tagged_value_t),
                offsetof(eshkol_tagged_value_t, type),
                offsetof(eshkol_tagged_value_t, flags),
                offsetof(eshkol_tagged_value_t, reserved),
                offsetof(eshkol_tagged_value_t, data),
                4
            };
            std::vector<Value*> args;
            args.reserve(sizeof(geometry) / sizeof(geometry[0]));
            for (uint64_t value : geometry) {
                args.push_back(ConstantInt::get(i32, value));
            }
            builder->CreateCall(check, args);
            // Separate extension: old objects retain the 20-field object guard.
            // These values describe the target's pointer width, not the host's.
            const uint64_t numeric_geometry[] = {
                sizeof(eshkol_bignum_t), offsetof(eshkol_bignum_t, sign),
                offsetof(eshkol_bignum_t, num_limbs), sizeof(eshkol_bignum_t),
                24 + 2 * pointer_width,
                offsetof(eshkol_rational_t, numerator),
                offsetof(eshkol_rational_t, denominator),
                offsetof(eshkol_rational_t, is_big),
                offsetof(eshkol_rational_t, reserved),
                offsetof(eshkol_rational_t, big_num), 24 + pointer_width
            };
            std::vector<llvm::Type*> numeric_types(11, i32);
            auto numeric_check = module->getOrInsertFunction(
                "eshkol_wasm_numeric_abi_check",
                FunctionType::get(types->getVoidType(), numeric_types, false));
            args.clear();
            for (uint64_t value : numeric_geometry)
                args.push_back(ConstantInt::get(i32, value));
            builder->CreateCall(numeric_check, args);
        };

        // Check if main function exists
        Function* main_func = function_table["main"];
        if (main_func) {
            // Rename the Scheme main function first to avoid name conflict
            main_func->setName("scheme_main");

            // Create C-style main function with argc, argv
            std::vector<Type*> main_args = {int32_type, PointerType::getUnqual(*context)};
            FunctionType* c_main_type = FunctionType::get(int32_type, main_args, false);
            Function* c_main = Function::Create(c_main_type, Function::ExternalLinkage, "main", module.get());

            // Name the arguments
            auto arg_it = c_main->arg_begin();
            Value* argc_val = arg_it++;
            argc_val->setName("argc");
            Value* argv_val = arg_it;
            argv_val->setName("argv");

            // DWARF DEBUG INFO: Attach DISubprogram to main function
            if (emit_debug_info_ && di_builder_ && di_file_) {
                SmallVector<Metadata*, 4> main_di_params;
                main_di_params.push_back(di_builder_->createBasicType("int", 32, dwarf::DW_ATE_signed));
                main_di_params.push_back(di_builder_->createBasicType("int", 32, dwarf::DW_ATE_signed));
                main_di_params.push_back(nullptr); // char** as unspecified
                DISubroutineType* main_di_type = di_builder_->createSubroutineType(
                    di_builder_->getOrCreateTypeArray(main_di_params));
                DISubprogram* main_sp = di_builder_->createFunction(
                    di_file_, "main", "main", di_file_,
                    1, main_di_type, 1,
                    DINode::FlagPrototyped,
                    DISubprogram::SPFlagDefinition);
                c_main->setSubprogram(main_sp);
            }

            main_entry = BasicBlock::Create(*context, "entry", c_main);
            builder->SetInsertPoint(main_entry);
            emitWasmAbiCheck();

            // DWARF DEBUG INFO: Set default debug location for C main wrapper
            if (emit_debug_info_ && c_main->getSubprogram()) {
                builder->SetCurrentDebugLocation(
                    DILocation::get(*context, 1, 0, c_main->getSubprogram()));
            }

            // Initialize stack size for deep recursion support
            {
                FunctionType* init_stack_type = FunctionType::get(void_type, false);
                Function* init_stack_func = module->getFunction("eshkol_init_stack_size");
                if (!init_stack_func) {
                    init_stack_func = Function::Create(
                        init_stack_type, Function::ExternalLinkage,
                        "eshkol_init_stack_size", module.get());
                }
                builder->CreateCall(init_stack_func);
            }

            if (!g_repl_mode_enabled) {
                FunctionType* runtime_init_type = FunctionType::get(builder->getInt32Ty(), false);
                Function* runtime_init_func = module->getFunction("eshkol_runtime_init");
                if (!runtime_init_func) {
                    runtime_init_func = Function::Create(
                        runtime_init_type, Function::ExternalLinkage,
                        "eshkol_runtime_init", module.get());
                }
                builder->CreateCall(runtime_init_func, {}, "runtime_init");
            }

            // Store argc and argv to globals for (command-line)
            GlobalVariable* g_argc = module->getGlobalVariable("__eshkol_argc");
            GlobalVariable* g_argv = module->getGlobalVariable("__eshkol_argv");
            if (g_argc && g_argv) {
                builder->CreateStore(argc_val, g_argc);
                builder->CreateStore(argv_val, g_argv);
            }

            // OPTION 3: Generate S-expressions for all lambdas BEFORE any code runs
            // This ensures S-expressions are available when lambdas are displayed
            if (!pending_lambda_sexprs.empty()) {
                // Start at entry block, initialize arena
                builder->SetInsertPoint(main_entry);

                // REPL MODE FIX: Use shared arena instead of creating new one
                Value* arena_ptr;
                if (g_repl_mode_enabled) {
                    // Load the shared arena pointer from external symbol (single load)
                    GlobalVariable* shared_arena_ref = new GlobalVariable(
                        *module,
                        PointerType::getUnqual(*context),
                        false,  // not constant
                        GlobalValue::ExternalLinkage,
                        nullptr,  // no initializer (external)
                        "__repl_shared_arena"
                    );
                    arena_ptr = builder->CreateLoad(PointerType::getUnqual(*context), shared_arena_ref);
                    eshkol_debug("Loaded shared REPL arena");
                } else {
                    // Normal mode: use the runtime-owned thread-safe global arena.
                    arena_ptr = builder->CreateCall(getGlobalArenaFunc(), {});

                    // Also store in __repl_shared_arena for runtime functions
                    GlobalVariable* shared_arena_ref = new GlobalVariable(
                        *module,
                        PointerType::getUnqual(*context),
                        false,
                        GlobalValue::ExternalLinkage,
                        nullptr,
                        "__repl_shared_arena"
                    );
                    builder->CreateStore(arena_ptr, shared_arena_ref);
                    eshkol_debug("Loaded thread-safe global arena in main wrapper");
                }

                // Initialize lambda registry for homoiconic display
                builder->CreateCall(eshkol_lambda_registry_init_func);
                eshkol_debug("Initialized lambda registry for homoiconic display");

                emitPendingLambdaRegistrations(arena_ptr);

                // CRITICAL: Create S-expression aliases for variable-bound lambdas
                // Scan symbol_table for lambda function references (var_func) and create var_sexpr aliases
                eshkol_debug("Checking for S-expression aliases, global_symbol_table has %zu entries",
                            global_symbol_table.size());
                for (const auto& entry : global_symbol_table) {
                    if (entry.first.length() > 5 &&
                        entry.first.substr(entry.first.length() - 5) == "_func") {
                        eshkol_debug("  Found _func entry: %s, value=%p, isFunction=%d",
                                    entry.first.c_str(), (void*)entry.second,
                                    entry.second ? isa<Function>(entry.second) : 0);
                    }
                    if (entry.first.length() > 5 &&
                        entry.first.substr(entry.first.length() - 5) == "_func" &&
                        entry.second && isa<Function>(entry.second)) {

                        Function* func = cast<Function>(entry.second);
                        std::string func_name = func->getName().str();

                        // Extract variable name from "varname_func"
                        std::string var_name = entry.first.substr(0, entry.first.length() - 5);

                        // Look for lambda S-expression: lambda_N_sexpr
                        std::string lambda_sexpr_key = func_name + "_sexpr";
                        eshkol_debug("  Looking for %s in global_symbol_table", lambda_sexpr_key.c_str());
                        auto lambda_sexpr_it = global_symbol_table.find(lambda_sexpr_key);
                        
                        if (lambda_sexpr_it != global_symbol_table.end()) {
                            // Create or get alias global variable
                            std::string var_sexpr_key = var_name + "_sexpr";
                            GlobalVariable* var_sexpr_global = module->getNamedGlobal(var_sexpr_key);
                            if (!var_sexpr_global) {
                                var_sexpr_global = new GlobalVariable(
                                    *module, int64_type, false,
                                    sexprGlobalLinkage(library_mode),
                                    ConstantInt::get(int64_type, 0),
                                    var_sexpr_key
                                );
                            }

                            // CRITICAL: Initialize alias with lambda S-expression value AT RUNTIME
                            Value* lambda_sexpr_val = builder->CreateLoad(int64_type,
                                                                          lambda_sexpr_it->second);
                            builder->CreateStore(lambda_sexpr_val, var_sexpr_global);
                            
                            global_symbol_table[var_sexpr_key] = var_sexpr_global;
                            eshkol_debug("Initialized S-expression alias: %s = value from %s",
                                        var_sexpr_key.c_str(), lambda_sexpr_key.c_str());
                        }
                    }
                }
            } else {
                // No lambdas - just initialize arena at entry
                builder->SetInsertPoint(main_entry);

                // REPL MODE FIX: Use shared arena instead of creating new one
                Value* arena_ptr;
                if (g_repl_mode_enabled) {
                    // Load the shared arena pointer from external symbol (single load)
                    GlobalVariable* shared_arena_ref = new GlobalVariable(
                        *module,
                        PointerType::getUnqual(*context),
                        false,  // not constant
                        GlobalValue::ExternalLinkage,
                        nullptr,  // no initializer (external)
                        "__repl_shared_arena"
                    );
                    arena_ptr = builder->CreateLoad(PointerType::getUnqual(*context), shared_arena_ref);
                    eshkol_debug("Loaded shared REPL arena (no lambdas case)");
                } else {
                    // Normal mode: use the runtime-owned thread-safe global arena.
                    arena_ptr = builder->CreateCall(getGlobalArenaFunc(), {});

                    // Also store in __repl_shared_arena for runtime functions
                    GlobalVariable* shared_arena_ref = new GlobalVariable(
                        *module,
                        PointerType::getUnqual(*context),
                        false,
                        GlobalValue::ExternalLinkage,
                        nullptr,
                        "__repl_shared_arena"
                    );
                    builder->CreateStore(arena_ptr, shared_arena_ref);
                    eshkol_debug("Loaded thread-safe global arena in main wrapper");
                }

                // Initialize lambda registry for homoiconic display
                builder->CreateCall(eshkol_lambda_registry_init_func);
                eshkol_debug("Initialized lambda registry (no lambdas case)");
            }

            // Call scheme_main
            Value* result = builder->CreateCall(main_func);
            
            // CRITICAL FIX: scheme_main returns tagged_value, need to unpack to int64 first
            Value* result_int64 = unpackInt64FromTaggedValue(result);

            // The runtime owns the global arena returned by get_global_arena().
            // Do not destroy it here: workers and runtime helpers may share it,
            // and process/runtime teardown owns its lifetime.
            if (!g_repl_mode_enabled) {
                eshkol_debug("Skipped runtime-owned global arena cleanup before main return");
            } else {
                eshkol_debug("Skipped arena cleanup in REPL mode to preserve s-expressions");
            }

            // ESH-0216: pair eshkol_runtime_init() with a matching
            // eshkol_runtime_shutdown() before main returns.
            emitRuntimeShutdownBeforeMainReturn();

            // Convert result to int32 and return
            Value* int32_result = builder->CreateTrunc(result_int64, int32_type);
            builder->CreateRet(int32_result);

            function_table["main"] = c_main;
        } else {
            eshkol_debug("No main function found, creating main for top-level expressions");
            // Create main function for top-level expressions with argc, argv
            std::vector<Type*> main_args = {int32_type, PointerType::getUnqual(*context)};
            FunctionType* main_type = FunctionType::get(int32_type, main_args, false);
            main_func = Function::Create(main_type, Function::ExternalLinkage, "main", module.get());

            // Name the arguments
            auto arg_it = main_func->arg_begin();
            Value* argc_val = arg_it++;
            argc_val->setName("argc");
            Value* argv_val = arg_it;
            argv_val->setName("argv");

            // DWARF DEBUG INFO: Attach DISubprogram to top-level main function
            if (emit_debug_info_ && di_builder_ && di_file_) {
                SmallVector<Metadata*, 4> main_di_params;
                main_di_params.push_back(di_builder_->createBasicType("int", 32, dwarf::DW_ATE_signed));
                main_di_params.push_back(di_builder_->createBasicType("int", 32, dwarf::DW_ATE_signed));
                main_di_params.push_back(nullptr);
                DISubroutineType* main_di_type = di_builder_->createSubroutineType(
                    di_builder_->getOrCreateTypeArray(main_di_params));
                DISubprogram* main_sp = di_builder_->createFunction(
                    di_file_, "main", "main", di_file_,
                    1, main_di_type, 1,
                    DINode::FlagPrototyped,
                    DISubprogram::SPFlagDefinition);
                main_func->setSubprogram(main_sp);
            }

            main_entry = BasicBlock::Create(*context, "entry", main_func);
            // Don't set terminator yet - we'll add expressions and then terminate

            function_table["main"] = main_func;

            // REPL MODE FIX: Use shared arena instead of creating new one
            builder->SetInsertPoint(main_entry);
            emitWasmAbiCheck();

            // DWARF DEBUG INFO: Set default debug location for top-level main
            if (emit_debug_info_ && main_func->getSubprogram()) {
                builder->SetCurrentDebugLocation(
                    DILocation::get(*context, 1, 0, main_func->getSubprogram()));
            }

            // Initialize stack size for deep recursion support (before any user code)
            {
                FunctionType* init_stack_type = FunctionType::get(void_type, false);
                Function* init_stack_func = module->getFunction("eshkol_init_stack_size");
                if (!init_stack_func) {
                    init_stack_func = Function::Create(
                        init_stack_type, Function::ExternalLinkage,
                        "eshkol_init_stack_size", module.get());
                }
                builder->CreateCall(init_stack_func);
            }

            if (!g_repl_mode_enabled) {
                FunctionType* runtime_init_type = FunctionType::get(builder->getInt32Ty(), false);
                Function* runtime_init_func = module->getFunction("eshkol_runtime_init");
                if (!runtime_init_func) {
                    runtime_init_func = Function::Create(
                        runtime_init_type, Function::ExternalLinkage,
                        "eshkol_runtime_init", module.get());
                }
                builder->CreateCall(runtime_init_func, {}, "runtime_init");
            }

            // Store argc and argv to globals for (command-line)
            GlobalVariable* g_argc = module->getGlobalVariable("__eshkol_argc");
            GlobalVariable* g_argv = module->getGlobalVariable("__eshkol_argv");
            if (g_argc && g_argv) {
                builder->CreateStore(argc_val, g_argc);
                builder->CreateStore(argv_val, g_argv);
            }
            Value* arena_ptr;
            if (g_repl_mode_enabled) {
                // Load the shared arena pointer from external symbol (single load)
                GlobalVariable* shared_arena_ref = new GlobalVariable(
                    *module,
                    PointerType::getUnqual(*context),
                    false,  // not constant
                    GlobalValue::ExternalLinkage,
                    nullptr,  // no initializer (external)
                    "__repl_shared_arena"
                );
                arena_ptr = builder->CreateLoad(PointerType::getUnqual(*context), shared_arena_ref);
                eshkol_debug("Loaded shared REPL arena (top-level expressions case)");
            } else {
                // Normal mode: use the runtime-owned thread-safe global arena.
                arena_ptr = builder->CreateCall(getGlobalArenaFunc(), {});

                // Also store in __repl_shared_arena for runtime functions
                GlobalVariable* shared_arena_ref2 = new GlobalVariable(
                    *module,
                    PointerType::getUnqual(*context),
                    false,
                    GlobalValue::ExternalLinkage,
                    nullptr,
                    "__repl_shared_arena"
                );
                builder->CreateStore(arena_ptr, shared_arena_ref2);
                eshkol_debug("Loaded thread-safe global arena in main (top-level expressions case)");
            }

            // Initialize lambda registry for homoiconic display
            builder->CreateCall(eshkol_lambda_registry_init_func);
            eshkol_debug("Initialized lambda registry (top-level expressions case)");

            // Call library init function if program uses stdlib (linked with stdlib.o)
            // This registers library functions in the lambda registry for homoiconic display
            if (g_uses_stdlib) {
                // Declare and call __eshkol_lib_init__ - will be linked from stdlib.o
                Function* lib_init_func = module->getFunction("__eshkol_lib_init__");
                if (!lib_init_func) {
                    std::vector<Type*> lib_init_args = { PointerType::getUnqual(*context) };
                    FunctionType* lib_init_type = FunctionType::get(void_type, lib_init_args, false);
                    lib_init_func = Function::Create(lib_init_type, Function::ExternalLinkage,
                                                     "__eshkol_lib_init__", module.get());
                }
                Value* arena_for_lib = getArenaPtr();
                builder->CreateCall(lib_init_func, {arena_for_lib});
                eshkol_debug("Called library init function for stdlib");
            }

            emitPendingLambdaRegistrations(arena_ptr);
            main_entry = builder->GetInsertBlock();
        }
    }

void EshkolLLVMCodeGen::initializeArena() {
        // DEPRECATED: Arena initialization is now handled globally in createMainWrapper()
        // This function is kept for compatibility but does nothing
        // All functions now share the global arena automatically
        if (!global_arena) {
            eshkol_error("initializeArena() called but global_arena is null — "
                         "createMainWrapper() must be called first to initialize the arena");
            return;
        }
        eshkol_debug("initializeArena() called but using global arena (no-op)");
    }

Value* EshkolLLVMCodeGen::getArenaPtr() {
        // OALR Phase A (ADR-0001): route the current-allocation-arena read through
        // the eshkol_current_arena() accessor instead of loading the shared
        // __global_arena global directly. This makes allocation routing a
        // thread-local memory-context property: `with-region` redirects the
        // calling thread's allocation domain rather than writing a process-shared
        // slot. The accessor still defers to __global_arena while a work-stealing
        // construct is active, so this is in exact agreement with the #217
        // parallel-scope guard and with any allocation site still reading
        // __global_arena directly (both resolve to the same arena in every
        // context). The global_arena GlobalVariable is retained as the base /
        // immortal current-arena slot (still written at program/library init and
        // still read by not-yet-migrated backend modules).
        if (!global_arena) {
            eshkol_error("Global arena not initialized!");
            return nullptr;
        }
        FunctionCallee current_arena_fn = module->getOrInsertFunction(
            "eshkol_current_arena",
            FunctionType::get(PointerType::getUnqual(*context), {}, false));
        Value* current_arena = builder->CreateCall(current_arena_fn, {}, "cur_arena");
        FunctionCallee home_arena_fn = module->getOrInsertFunction(
            "eshkol_ad_home_arena",
            FunctionType::get(PointerType::getUnqual(*context),
                              {PointerType::getUnqual(*context)}, false));
        return builder->CreateCall(home_arena_fn, {current_arena}, "ad_home_arena");
    }

// TypedValue lowering, tagged packing/unpacking, and polymorphic wrappers moved to lib/backend/llvm_codegen_typed_values.cpp

