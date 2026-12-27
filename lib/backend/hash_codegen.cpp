/*
 * Copyright (C) tsotchke
 *
 * SPDX-License-Identifier: MIT
 *
 * HashCodegen - Hash table code generation implementation
 */

#include <eshkol/backend/hash_codegen.h>
#include <eshkol/eshkol.h>
#include <eshkol/logger.h>

#ifdef ESHKOL_LLVM_BACKEND_ENABLED

#include <llvm/IR/IRBuilder.h>
#include <llvm/IR/Constants.h>

namespace eshkol {

/**
 * @brief Construct a HashCodegen, wiring in shared codegen infrastructure.
 *
 * Declares the hash-table runtime function prototypes into the LLVM module
 * immediately, via initRuntimeFunctions().
 *
 * @param ctx Shared codegen context (LLVM context/module/builder, common types).
 * @param tagged Codegen helper for packing/unpacking tagged Scheme values.
 * @param mem Codegen helper for arena/memory allocation operations.
 * @param func_table Shared name->llvm::Function* table used to register the
 *        declared hash-table runtime functions for lookup elsewhere in codegen.
 */
HashCodegen::HashCodegen(CodegenContext& ctx, TaggedValueCodegen& tagged, MemoryCodegen& mem,
                         std::unordered_map<std::string, llvm::Function*>& func_table,
                         ArithmeticCodegen& arith)
    : ctx_(ctx), tagged_(tagged), mem_(mem), function_table_(func_table), arith_(arith),
      codegen_ast_cb_(nullptr), codegen_typed_ast_cb_(nullptr), callback_context_(nullptr),
      hash_table_create_func_(nullptr), hash_table_set_func_(nullptr),
      hash_table_get_func_(nullptr), hash_table_has_key_func_(nullptr),
      hash_table_remove_func_(nullptr), hash_table_keys_func_(nullptr),
      hash_table_values_func_(nullptr), hash_table_count_func_(nullptr),
      hash_table_clear_func_(nullptr)
{
    initRuntimeFunctions();
}

/**
 * @brief Install the callbacks used to recursively codegen argument AST nodes.
 *
 * @param ast_cb Callback invoked to generate code for an untyped AST node.
 * @param typed_cb Callback invoked to generate code for a typed AST node.
 * @param ctx Opaque context pointer passed through to both callbacks.
 */
void HashCodegen::setCodegenCallbacks(CodegenASTCallback ast_cb, CodegenTypedASTCallback typed_cb, void* ctx) {
    codegen_ast_cb_ = ast_cb;
    codegen_typed_ast_cb_ = typed_cb;
    callback_context_ = ctx;
}

/**
 * @brief Generate code for an AST node via the configured AST callback.
 *
 * @param ast Opaque pointer to the AST node to generate code for.
 * @return The generated LLVM value, or nullptr if no callback is configured
 *         or the callback itself fails.
 */
llvm::Value* HashCodegen::codegenAST(const void* ast) {
    if (!codegen_ast_cb_ || !callback_context_) {
        eshkol_error("HashCodegen: No AST callback configured");
        return nullptr;
    }
    return codegen_ast_cb_(ast, callback_context_);
}

/**
 * @brief Declare the external hash-table runtime C functions in the module.
 *
 * Creates LLVM function declarations (external linkage) for
 * arena_hash_table_create, hash_table_set, hash_table_get,
 * hash_table_has_key, hash_table_remove, hash_table_keys, hash_table_values,
 * hash_table_count, and hash_table_clear, caching each llvm::Function* in
 * the corresponding member field and registering it in the shared function
 * table.
 */
void HashCodegen::initRuntimeFunctions() {
    auto& context = ctx_.context();
    auto& module = ctx_.module();
    auto& builder = ctx_.builder();

    llvm::Type* ptr_type = llvm::PointerType::get(context, 0);
    llvm::Type* i64_type = llvm::Type::getInt64Ty(context);
    llvm::Type* i1_type = llvm::Type::getInt1Ty(context);

    // arena_hash_table_create(arena_t* arena) -> eshkol_hash_table_t*
    {
        llvm::FunctionType* ft = llvm::FunctionType::get(ptr_type, {ptr_type}, false);
        hash_table_create_func_ = llvm::Function::Create(
            ft, llvm::Function::ExternalLinkage, "arena_hash_table_create", module);
        function_table_["arena_hash_table_create"] = hash_table_create_func_;
    }

    // hash_table_set(arena_t*, eshkol_hash_table_t*, key*, value*) -> bool
    {
        llvm::FunctionType* ft = llvm::FunctionType::get(
            i1_type, {ptr_type, ptr_type, ptr_type, ptr_type}, false);
        hash_table_set_func_ = llvm::Function::Create(
            ft, llvm::Function::ExternalLinkage, "hash_table_set", module);
        function_table_["hash_table_set"] = hash_table_set_func_;
    }

    // hash_table_get(eshkol_hash_table_t*, key*, out_value*) -> bool
    {
        llvm::FunctionType* ft = llvm::FunctionType::get(
            i1_type, {ptr_type, ptr_type, ptr_type}, false);
        hash_table_get_func_ = llvm::Function::Create(
            ft, llvm::Function::ExternalLinkage, "hash_table_get", module);
        function_table_["hash_table_get"] = hash_table_get_func_;
    }

    // hash_table_has_key(eshkol_hash_table_t*, key*) -> bool
    {
        llvm::FunctionType* ft = llvm::FunctionType::get(i1_type, {ptr_type, ptr_type}, false);
        hash_table_has_key_func_ = llvm::Function::Create(
            ft, llvm::Function::ExternalLinkage, "hash_table_has_key", module);
        function_table_["hash_table_has_key"] = hash_table_has_key_func_;
    }

    // hash_table_remove(eshkol_hash_table_t*, key*) -> bool
    {
        llvm::FunctionType* ft = llvm::FunctionType::get(i1_type, {ptr_type, ptr_type}, false);
        hash_table_remove_func_ = llvm::Function::Create(
            ft, llvm::Function::ExternalLinkage, "hash_table_remove", module);
        function_table_["hash_table_remove"] = hash_table_remove_func_;
    }

    // hash_table_keys(arena_t*, eshkol_hash_table_t*) -> arena_tagged_cons_cell_t*
    {
        llvm::FunctionType* ft = llvm::FunctionType::get(ptr_type, {ptr_type, ptr_type}, false);
        hash_table_keys_func_ = llvm::Function::Create(
            ft, llvm::Function::ExternalLinkage, "hash_table_keys", module);
        function_table_["hash_table_keys"] = hash_table_keys_func_;
    }

    // hash_table_values(arena_t*, eshkol_hash_table_t*) -> arena_tagged_cons_cell_t*
    {
        llvm::FunctionType* ft = llvm::FunctionType::get(ptr_type, {ptr_type, ptr_type}, false);
        hash_table_values_func_ = llvm::Function::Create(
            ft, llvm::Function::ExternalLinkage, "hash_table_values", module);
        function_table_["hash_table_values"] = hash_table_values_func_;
    }

    // hash_table_count(eshkol_hash_table_t*) -> size_t
    {
        llvm::FunctionType* ft = llvm::FunctionType::get(i64_type, {ptr_type}, false);
        hash_table_count_func_ = llvm::Function::Create(
            ft, llvm::Function::ExternalLinkage, "hash_table_count", module);
        function_table_["hash_table_count"] = hash_table_count_func_;
    }

    // hash_table_clear(eshkol_hash_table_t*) -> void
    {
        llvm::Type* void_type = llvm::Type::getVoidTy(context);
        llvm::FunctionType* ft = llvm::FunctionType::get(void_type, {ptr_type}, false);
        hash_table_clear_func_ = llvm::Function::Create(
            ft, llvm::Function::ExternalLinkage, "hash_table_clear", module);
        function_table_["hash_table_clear"] = hash_table_clear_func_;
    }

    eshkol_debug("HashCodegen: Initialized runtime function declarations");
}

/**
 * @brief Coerce a raw LLVM value into the tagged-value representation.
 *
 * If @p val is already a tagged_value struct it is returned unchanged;
 * otherwise it is packed based on its LLVM type (i64 as an exact integer,
 * double, i1 as a boolean, pointer as a consolidated HEAP_PTR, or any other
 * integer/float type after widening to i64/double respectively).
 *
 * @param val LLVM value to coerce, either already tagged or a raw scalar/pointer.
 * @param name Debug name used only in the warning logged for unhandled types.
 * @return The tagged-value representation of @p val.
 */
llvm::Value* HashCodegen::ensureTaggedValue(llvm::Value* val, const std::string& name) {
    auto& builder = ctx_.builder();
    auto& context = ctx_.context();

    // If already a tagged value struct, return as-is
    if (val->getType() == ctx_.taggedValueType()) {
        return val;
    }

    // If it's a raw i64 (integer literal), pack it as INT64
    if (val->getType()->isIntegerTy(64)) {
        return tagged_.packInt64(val, true);  // exact integer
    }

    // If it's a raw double (float literal), pack it as DOUBLE
    if (val->getType()->isDoubleTy()) {
        return tagged_.packDouble(val);
    }

    // If it's a raw i1 (boolean), pack it as BOOL
    if (val->getType()->isIntegerTy(1)) {
        return tagged_.packBool(val);
    }

    // If it's a pointer (e.g., string), it should already be tagged
    // but just in case, pack it as a heap pointer (consolidated format)
    if (val->getType()->isPointerTy()) {
        return tagged_.packHeapPtr(val);  // use consolidated HEAP_PTR format
    }

    // For any other integer types, extend to i64 and pack
    if (val->getType()->isIntegerTy()) {
        llvm::Value* extended = builder.CreateSExtOrTrunc(val, ctx_.int64Type());
        return tagged_.packInt64(extended, true);
    }

    // If it's a float, convert to double and pack
    if (val->getType()->isFloatTy()) {
        llvm::Value* as_double = builder.CreateFPExt(val, ctx_.doubleType());
        return tagged_.packDouble(as_double);
    }

    eshkol_warn("HashCodegen::ensureTaggedValue: unhandled type for %s", name.c_str());
    return val;
}

/**
 * @brief Materialize a tagged value on the stack and return a pointer to it.
 *
 * Ensures @p tagged_val is in tagged-value form (see ensureTaggedValue()),
 * allocates stack space for it, stores it, and returns the alloca — used to
 * pass key/value arguments by pointer to the hash-table runtime functions.
 *
 * @param tagged_val Value to store, tagged or raw.
 * @param name Base name used for the generated alloca instruction.
 * @return Pointer (alloca) to the stored tagged value.
 */
llvm::Value* HashCodegen::extractTaggedValuePtr(llvm::Value* tagged_val, const std::string& name) {
    auto& builder = ctx_.builder();
    auto& context = ctx_.context();

    // First ensure the value is a tagged value struct
    llvm::Value* ensured_val = ensureTaggedValue(tagged_val, name);

    // Allocate space for the tagged value on the stack
    llvm::Value* alloca = builder.CreateAlloca(ctx_.taggedValueType(), nullptr, name + "_alloca");

    // Store the tagged value
    builder.CreateStore(ensured_val, alloca);

    return alloca;
}

// make-hash-table: Create a new hash table
// (make-hash-table) => hash-table
llvm::Value* HashCodegen::makeHashTable(const eshkol_operations_t* op) {
    auto& builder = ctx_.builder();
    auto& context = ctx_.context();

    // Get arena pointer
    llvm::Value* arena_ptr = ctx_.currentArena();

    // Call arena_hash_table_create_with_header(arena) for consolidated HEAP_PTR type
    llvm::Function* create_with_header = mem_.getArenaHashTableCreateWithHeader();
    llvm::Value* table_ptr = builder.CreateCall(create_with_header, {arena_ptr}, "hash_table");

    // Pack as HEAP_PTR tagged value (subtype HEAP_SUBTYPE_HASH is in header)
    return tagged_.packHeapPtr(table_ptr);
}

// hash-table?: Type predicate for hash tables
// Handles both legacy HASH_PTR and consolidated HEAP_PTR+HEAP_SUBTYPE_HASH
llvm::Value* HashCodegen::isHashTable(const eshkol_operations_t* op) {
    if (op->call_op.num_vars != 1) {
        eshkol_warn("hash-table? requires exactly 1 argument");
        return nullptr;
    }

    auto& builder = ctx_.builder();
    auto& context = ctx_.context();

    llvm::Value* arg = codegenAST(&op->call_op.variables[0]);
    if (!arg) return nullptr;

    arg = ensureTaggedValue(arg, "hash_table_arg");

    llvm::Value* type_tag = tagged_.getType(arg);
    llvm::Value* base_type = tagged_.getBaseType(type_tag);
    llvm::Value* ptr_val = tagged_.unpackInt64(arg);

    // M1 CONSOLIDATION: Check for legacy HASH_PTR (36) OR consolidated HEAP_PTR (8) with subtype
    llvm::Value* is_hash_legacy = builder.CreateICmpEQ(base_type,
        llvm::ConstantInt::get(ctx_.int8Type(), ESHKOL_VALUE_HASH_PTR));  // Legacy type 36
    llvm::Value* is_heap_ptr = builder.CreateICmpEQ(base_type,
        llvm::ConstantInt::get(ctx_.int8Type(), ESHKOL_VALUE_HEAP_PTR));  // Consolidated type 8
    llvm::Value* is_non_null = builder.CreateICmpNE(ptr_val,
        llvm::ConstantInt::get(ctx_.int64Type(), 0));
    llvm::Value* check_heap = builder.CreateAnd(is_heap_ptr, is_non_null);

    llvm::Function* current_func = builder.GetInsertBlock()->getParent();
    llvm::BasicBlock* legacy_true = llvm::BasicBlock::Create(context, "hash_legacy_true", current_func);
    llvm::BasicBlock* check_heap_block = llvm::BasicBlock::Create(context, "check_heap_hash", current_func);
    llvm::BasicBlock* check_subtype = llvm::BasicBlock::Create(context, "check_hash_subtype", current_func);
    llvm::BasicBlock* false_block = llvm::BasicBlock::Create(context, "hash_false", current_func);
    llvm::BasicBlock* merge = llvm::BasicBlock::Create(context, "hash_check_merge", current_func);

    builder.CreateCondBr(is_hash_legacy, legacy_true, check_heap_block);

    builder.SetInsertPoint(legacy_true);
    builder.CreateBr(merge);

    builder.SetInsertPoint(check_heap_block);
    builder.CreateCondBr(check_heap, check_subtype, false_block);

    builder.SetInsertPoint(check_subtype);
    llvm::Value* obj_ptr = builder.CreateIntToPtr(ptr_val, ctx_.ptrType());
    llvm::Value* header_ptr = builder.CreateGEP(ctx_.int8Type(), obj_ptr,
        llvm::ConstantInt::get(ctx_.int64Type(), eshkol::CodegenContext::headerFieldOffset(eshkol::CodegenContext::ObjectHeaderField::Subtype)), "header_ptr");
    llvm::Value* subtype = builder.CreateLoad(ctx_.int8Type(), header_ptr, "subtype");
    llvm::Value* is_hash_subtype = builder.CreateICmpEQ(subtype,
        llvm::ConstantInt::get(ctx_.int8Type(), HEAP_SUBTYPE_HASH));
    builder.CreateBr(merge);
    llvm::BasicBlock* subtype_exit = builder.GetInsertBlock();

    builder.SetInsertPoint(false_block);
    builder.CreateBr(merge);

    builder.SetInsertPoint(merge);
    llvm::PHINode* phi = builder.CreatePHI(ctx_.int1Type(), 3, "is_hash");
    phi->addIncoming(llvm::ConstantInt::getTrue(context), legacy_true);
    phi->addIncoming(is_hash_subtype, subtype_exit);
    phi->addIncoming(llvm::ConstantInt::getFalse(context), false_block);

    return tagged_.packBool(phi);
}

// Raises a catchable type error (via arith_.emitTypeError) unless `arg` is a
// hash table: legacy HASH_PTR (36), or consolidated HEAP_PTR (8) whose
// object header carries HEAP_SUBTYPE_HASH. Mirrors isHashTable()'s check.
// On success, control falls through into a fresh "<func>_type_ok" block that
// becomes the caller's active insert point; on failure, emitTypeError raises
// and terminates with `unreachable`.
void HashCodegen::requireHashTable(llvm::Value* arg, const char* func_name) {
    auto& builder = ctx_.builder();
    auto& context = ctx_.context();

    llvm::Value* type_tag = tagged_.getType(arg);
    llvm::Value* base_type = tagged_.getBaseType(type_tag);
    llvm::Value* ptr_val = tagged_.unpackInt64(arg);

    llvm::Value* is_hash_legacy = builder.CreateICmpEQ(base_type,
        llvm::ConstantInt::get(ctx_.int8Type(), ESHKOL_VALUE_HASH_PTR));
    llvm::Value* is_heap_ptr = builder.CreateICmpEQ(base_type,
        llvm::ConstantInt::get(ctx_.int8Type(), ESHKOL_VALUE_HEAP_PTR));
    llvm::Value* is_non_null = builder.CreateICmpNE(ptr_val,
        llvm::ConstantInt::get(ctx_.int64Type(), 0));
    llvm::Value* check_heap = builder.CreateAnd(is_heap_ptr, is_non_null);

    llvm::Function* current_func = builder.GetInsertBlock()->getParent();
    llvm::BasicBlock* check_heap_block = llvm::BasicBlock::Create(context, "req_hash_check_heap", current_func);
    llvm::BasicBlock* check_subtype = llvm::BasicBlock::Create(context, "req_hash_check_subtype", current_func);
    llvm::BasicBlock* error_block = llvm::BasicBlock::Create(context, "req_hash_error", current_func);
    llvm::BasicBlock* ok_block = llvm::BasicBlock::Create(context,
        std::string(func_name) + "_type_ok", current_func);

    builder.CreateCondBr(is_hash_legacy, ok_block, check_heap_block);

    builder.SetInsertPoint(check_heap_block);
    builder.CreateCondBr(check_heap, check_subtype, error_block);

    builder.SetInsertPoint(check_subtype);
    llvm::Value* obj_ptr = builder.CreateIntToPtr(ptr_val, ctx_.ptrType());
    llvm::Value* header_ptr = builder.CreateGEP(ctx_.int8Type(), obj_ptr,
        llvm::ConstantInt::get(ctx_.int64Type(), eshkol::CodegenContext::headerFieldOffset(eshkol::CodegenContext::ObjectHeaderField::Subtype)), "req_hash_header_ptr");
    llvm::Value* subtype = builder.CreateLoad(ctx_.int8Type(), header_ptr, "req_hash_subtype");
    llvm::Value* is_hash_subtype = builder.CreateICmpEQ(subtype,
        llvm::ConstantInt::get(ctx_.int8Type(), HEAP_SUBTYPE_HASH));
    builder.CreateCondBr(is_hash_subtype, ok_block, error_block);

    builder.SetInsertPoint(error_block);
    std::string msg = std::string(func_name) + ": expected a hash table";
    arith_.emitTypeError(msg.c_str());
    // emitTypeError terminates with `unreachable`; error_block needs no br.

    builder.SetInsertPoint(ok_block);
}

// hash-set!: Set a key-value pair in the hash table
// (hash-set! table key value) => table
llvm::Value* HashCodegen::hashSet(const eshkol_operations_t* op) {
    if (op->call_op.num_vars != 3) {
        // Parsed source calls are rejected in the frontend.  This guard is
        // still required for macro/synthetic ASTs that bypass that check:
        // an invalid operation must be an error and must stop the owning
        // module, never return a null value that later gets packed as null.
        eshkol_error_at(
            ctx_.currentSourceFile().empty() ? nullptr : ctx_.currentSourceFile().c_str(),
            ctx_.currentSourceLine(), ctx_.currentSourceColumn(), nullptr,
            "hash-set! requires exactly 3 arguments (table key value); got %llu",
            (unsigned long long)op->call_op.num_vars);
        ctx_.markFatalCodegenError();
        return nullptr;
    }

    auto& builder = ctx_.builder();
    auto& context = ctx_.context();

    // Get arguments
    llvm::Value* table_arg = codegenAST(&op->call_op.variables[0]);
    llvm::Value* key_arg = codegenAST(&op->call_op.variables[1]);
    llvm::Value* value_arg = codegenAST(&op->call_op.variables[2]);
    if (!table_arg || !key_arg || !value_arg) return nullptr;

    // Extract table pointer
    llvm::Value* table_ptr = tagged_.unpackPtr(table_arg);

    // ESH-0214c region write barrier: the table's backing arrays live in the
    // table's home_arena (which may be an OUTER arena while a region is active).
    // Deep-promote any region-allocated key/value subgraph into that home arena
    // so it survives region_pop. Fast path (no region) is a single load+branch.
    if (key_arg->getType() == ctx_.taggedValueType())
        key_arg = ctx_.emitRegionWriteBarrier(table_ptr, key_arg);
    if (value_arg->getType() == ctx_.taggedValueType())
        value_arg = ctx_.emitRegionWriteBarrier(table_ptr, value_arg);

    // Get arena pointer
    llvm::Value* arena_ptr = ctx_.currentArena();

    // Store key and value tagged values on stack for passing pointers
    llvm::Value* key_ptr = extractTaggedValuePtr(key_arg, "hash_key");
    llvm::Value* value_ptr = extractTaggedValuePtr(value_arg, "hash_value");

    // Call hash_table_set(arena, table, &key, &value)
    builder.CreateCall(hash_table_set_func_, {arena_ptr, table_ptr, key_ptr, value_ptr});

    // Return the table (for chaining)
    return tagged_.packUnspecified();  // ADR-0024
}

// hash-ref: Get value by key
// (hash-ref table key) => value or #f if not found
// (hash-ref table key default) => value or default if not found
llvm::Value* HashCodegen::hashRef(const eshkol_operations_t* op,
                                  const std::function<llvm::Value*(llvm::Value*)>& on_miss) {
    if (op->call_op.num_vars < 2 || op->call_op.num_vars > 3) {
        eshkol_warn("hash-ref requires 2 or 3 arguments (table key [default])");
        return nullptr;
    }

    auto& builder = ctx_.builder();
    auto& context = ctx_.context();

    // Get arguments
    llvm::Value* table_arg = codegenAST(&op->call_op.variables[0]);
    llvm::Value* key_arg = codegenAST(&op->call_op.variables[1]);
    if (!table_arg || !key_arg) return nullptr;

    // Scheme evaluates every argument before entering the lookup, including
    // the optional default on a hit. Keep this in the current block so effects
    // also happen before hash_table_get examines the table.
    llvm::Value* default_val;
    if (op->call_op.num_vars == 3) {
        llvm::Value* default_raw = codegenAST(&op->call_op.variables[2]);
        if (!default_raw) {
            default_val = tagged_.packBool(llvm::ConstantInt::getFalse(context));
        } else {
            default_val = ensureTaggedValue(default_raw, "hash_ref_default");
        }
    } else {
        default_val = tagged_.packBool(llvm::ConstantInt::getFalse(context));
    }

    // Extract table pointer
    llvm::Value* table_ptr = tagged_.unpackPtr(table_arg);

    // Store key on stack
    llvm::Value* key_ptr = extractTaggedValuePtr(key_arg, "hash_ref_key");

    // Allocate space for output value
    llvm::Value* out_value_ptr = builder.CreateAlloca(ctx_.taggedValueType(), nullptr, "hash_ref_out");

    // Call hash_table_get(table, &key, &out_value)
    llvm::Value* found = builder.CreateCall(hash_table_get_func_, {table_ptr, key_ptr, out_value_ptr});

    // Create basic blocks for branching
    llvm::Function* current_func = builder.GetInsertBlock()->getParent();
    llvm::BasicBlock* found_block = llvm::BasicBlock::Create(context, "hash_found", current_func);
    llvm::BasicBlock* not_found_block = llvm::BasicBlock::Create(context, "hash_not_found", current_func);
    llvm::BasicBlock* merge_block = llvm::BasicBlock::Create(context, "hash_merge", current_func);

    builder.CreateCondBr(found, found_block, not_found_block);

    // Found case: return the value
    builder.SetInsertPoint(found_block);
    llvm::Value* found_val = builder.CreateLoad(ctx_.taggedValueType(), out_value_ptr);
    builder.CreateBr(merge_block);

    // Not found case: return default or #f
    builder.SetInsertPoint(not_found_block);
    llvm::Value* not_found_val = on_miss && op->call_op.num_vars == 3 ? on_miss(default_val) : default_val;
    if (!not_found_val) return nullptr;
    builder.CreateBr(merge_block);
    llvm::BasicBlock* not_found_exit = builder.GetInsertBlock();

    // Merge
    builder.SetInsertPoint(merge_block);
    llvm::PHINode* phi = builder.CreatePHI(ctx_.taggedValueType(), 2);
    phi->addIncoming(found_val, found_block);
    phi->addIncoming(not_found_val, not_found_exit);

    return phi;
}

// hash-has-key?: Check if key exists
// (hash-has-key? table key) => #t or #f
llvm::Value* HashCodegen::hashHasKey(const eshkol_operations_t* op) {
    if (op->call_op.num_vars != 2) {
        eshkol_warn("hash-has-key? requires exactly 2 arguments (table key)");
        return nullptr;
    }

    auto& builder = ctx_.builder();
    auto& context = ctx_.context();

    // Get arguments
    llvm::Value* table_arg = codegenAST(&op->call_op.variables[0]);
    llvm::Value* key_arg = codegenAST(&op->call_op.variables[1]);
    if (!table_arg || !key_arg) return nullptr;

    // Extract table pointer
    llvm::Value* table_ptr = tagged_.unpackPtr(table_arg);

    // Store key on stack
    llvm::Value* key_ptr = extractTaggedValuePtr(key_arg, "hash_has_key");

    // Call hash_table_has_key(table, &key)
    llvm::Value* has_key = builder.CreateCall(hash_table_has_key_func_, {table_ptr, key_ptr});

    return tagged_.packBool(has_key);
}

// hash-remove!: Remove a key from the hash table
// (hash-remove! table key) => #t if removed, #f if not found
llvm::Value* HashCodegen::hashRemove(const eshkol_operations_t* op) {
    if (op->call_op.num_vars != 2) {
        eshkol_warn("hash-remove! requires exactly 2 arguments (table key)");
        return nullptr;
    }

    auto& builder = ctx_.builder();
    auto& context = ctx_.context();

    // Get arguments
    llvm::Value* table_arg = codegenAST(&op->call_op.variables[0]);
    llvm::Value* key_arg = codegenAST(&op->call_op.variables[1]);
    if (!table_arg || !key_arg) return nullptr;

    // Extract table pointer
    llvm::Value* table_ptr = tagged_.unpackPtr(table_arg);

    // Store key on stack
    llvm::Value* key_ptr = extractTaggedValuePtr(key_arg, "hash_remove_key");

    // Call hash_table_remove(table, &key)
    llvm::Value* removed = builder.CreateCall(hash_table_remove_func_, {table_ptr, key_ptr});

    return tagged_.packBool(removed);
}

// hash-keys: Get all keys as a list
// (hash-keys table) => '(key1 key2 ...)
llvm::Value* HashCodegen::hashKeys(const eshkol_operations_t* op) {
    if (op->call_op.num_vars != 1) {
        eshkol_warn("hash-keys requires exactly 1 argument (table)");
        return nullptr;
    }

    auto& builder = ctx_.builder();
    auto& context = ctx_.context();

    // Get table argument
    llvm::Value* table_arg = codegenAST(&op->call_op.variables[0]);
    if (!table_arg) return nullptr;
    table_arg = ensureTaggedValue(table_arg, "hash_keys_arg");

    // Reject non-hash-table operands before touching their bits (ESH:
    // unpackPtr on an arbitrary tagged value, e.g. a boxed int, previously
    // handed garbage to hash_table_keys and crashed the process).
    requireHashTable(table_arg, "hash-keys");

    // Extract table pointer
    llvm::Value* table_ptr = tagged_.unpackPtr(table_arg);

    // Get arena pointer
    llvm::Value* arena_ptr = ctx_.currentArena();

    // Call hash_table_keys(arena, table)
    llvm::Value* keys_ptr = builder.CreateCall(hash_table_keys_func_, {arena_ptr, table_ptr});

    // Check if null (empty)
    llvm::Value* is_null = builder.CreateICmpEQ(keys_ptr,
        llvm::ConstantPointerNull::get(llvm::PointerType::get(context, 0)));

    llvm::Function* current_func = builder.GetInsertBlock()->getParent();
    llvm::BasicBlock* null_block = llvm::BasicBlock::Create(context, "keys_null", current_func);
    llvm::BasicBlock* valid_block = llvm::BasicBlock::Create(context, "keys_valid", current_func);
    llvm::BasicBlock* merge_block = llvm::BasicBlock::Create(context, "keys_merge", current_func);

    builder.CreateCondBr(is_null, null_block, valid_block);

    // Null case: return null (empty list)
    builder.SetInsertPoint(null_block);
    llvm::Value* null_val = tagged_.packNull();
    builder.CreateBr(merge_block);

    // Valid case: pack as HEAP_PTR (consolidated format)
    builder.SetInsertPoint(valid_block);
    llvm::Value* list_val = tagged_.packHeapPtr(keys_ptr);
    builder.CreateBr(merge_block);

    // Merge
    builder.SetInsertPoint(merge_block);
    llvm::PHINode* phi = builder.CreatePHI(ctx_.taggedValueType(), 2);
    phi->addIncoming(null_val, null_block);
    phi->addIncoming(list_val, valid_block);

    return phi;
}

// hash-values: Get all values as a list
// (hash-values table) => '(value1 value2 ...)
llvm::Value* HashCodegen::hashValues(const eshkol_operations_t* op) {
    if (op->call_op.num_vars != 1) {
        eshkol_warn("hash-values requires exactly 1 argument (table)");
        return nullptr;
    }

    auto& builder = ctx_.builder();
    auto& context = ctx_.context();

    // Get table argument
    llvm::Value* table_arg = codegenAST(&op->call_op.variables[0]);
    if (!table_arg) return nullptr;
    table_arg = ensureTaggedValue(table_arg, "hash_values_arg");

    // Reject non-hash-table operands before touching their bits (see
    // hashKeys() above for the crash this guards against).
    requireHashTable(table_arg, "hash-values");

    // Extract table pointer
    llvm::Value* table_ptr = tagged_.unpackPtr(table_arg);

    // Get arena pointer
    llvm::Value* arena_ptr = ctx_.currentArena();

    // Call hash_table_values(arena, table)
    llvm::Value* values_ptr = builder.CreateCall(hash_table_values_func_, {arena_ptr, table_ptr});

    // Check if null (empty)
    llvm::Value* is_null = builder.CreateICmpEQ(values_ptr,
        llvm::ConstantPointerNull::get(llvm::PointerType::get(context, 0)));

    llvm::Function* current_func = builder.GetInsertBlock()->getParent();
    llvm::BasicBlock* null_block = llvm::BasicBlock::Create(context, "values_null", current_func);
    llvm::BasicBlock* valid_block = llvm::BasicBlock::Create(context, "values_valid", current_func);
    llvm::BasicBlock* merge_block = llvm::BasicBlock::Create(context, "values_merge", current_func);

    builder.CreateCondBr(is_null, null_block, valid_block);

    // Null case: return null (empty list)
    builder.SetInsertPoint(null_block);
    llvm::Value* null_val = tagged_.packNull();
    builder.CreateBr(merge_block);

    // Valid case: pack as HEAP_PTR (consolidated format)
    builder.SetInsertPoint(valid_block);
    llvm::Value* list_val = tagged_.packHeapPtr(values_ptr);
    builder.CreateBr(merge_block);

    // Merge
    builder.SetInsertPoint(merge_block);
    llvm::PHINode* phi = builder.CreatePHI(ctx_.taggedValueType(), 2);
    phi->addIncoming(null_val, null_block);
    phi->addIncoming(list_val, valid_block);

    return phi;
}

// hash-count: Get number of entries
// (hash-count table) => integer
llvm::Value* HashCodegen::hashCount(const eshkol_operations_t* op) {
    if (op->call_op.num_vars != 1) {
        // P8 axis-3 parity: warning and returning nullptr leaves the build
        // succeeding, and the swallowed value surfaces as 0 — so `(hash-count)`
        // printed 0 while the VM refused it. Serves hash-table-size and
        // hash-table/count, which dispatch to this same handler.
        eshkol_arity_error_current("hash-count requires exactly 1 argument (table)");
        return nullptr;
    }

    auto& builder = ctx_.builder();
    auto& context = ctx_.context();

    // Get table argument
    llvm::Value* table_arg = codegenAST(&op->call_op.variables[0]);
    if (!table_arg) return nullptr;

    // Extract table pointer
    llvm::Value* table_ptr = tagged_.unpackPtr(table_arg);

    // Call hash_table_count(table)
    llvm::Value* count = builder.CreateCall(hash_table_count_func_, {table_ptr});

    return tagged_.packInt64(count, true);
}

// hash-clear!: Clear all entries
// (hash-clear! table) => table
llvm::Value* HashCodegen::hashClear(const eshkol_operations_t* op) {
    if (op->call_op.num_vars != 1) {
        eshkol_warn("hash-clear! requires exactly 1 argument (table)");
        return nullptr;
    }

    auto& builder = ctx_.builder();
    auto& context = ctx_.context();

    // Get table argument
    llvm::Value* table_arg = codegenAST(&op->call_op.variables[0]);
    if (!table_arg) return nullptr;

    // Extract table pointer
    llvm::Value* table_ptr = tagged_.unpackPtr(table_arg);

    // Call hash_table_clear(table)
    builder.CreateCall(hash_table_clear_func_, {table_ptr});

    // Return the table
    return table_arg;
}

} // namespace eshkol

#endif // ESHKOL_LLVM_BACKEND_ENABLED
