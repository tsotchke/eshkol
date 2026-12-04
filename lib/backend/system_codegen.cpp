/*
 * Copyright (C) tsotchke
 *
 * SPDX-License-Identifier: MIT
 *
 * SystemCodegen implementation
 *
 * This module implements system, environment, and file operations.
 */

#include <eshkol/backend/system_codegen.h>
#include <eshkol/backend/llvm_compat.h>

#ifdef ESHKOL_LLVM_BACKEND_ENABLED

#include <eshkol/logger.h>
#include <llvm/IR/Intrinsics.h>

#if LLVM_VERSION_MAJOR >= 21
#define SYS_GET_INTRINSIC(mod, id, types) llvm::Intrinsic::getOrInsertDeclaration(mod, id, types)
#else
#define SYS_GET_INTRINSIC(mod, id, types) llvm::Intrinsic::getDeclaration(mod, id, types)
#endif
#include <llvm/IR/Constants.h>
#include <llvm/IR/Function.h>

namespace eshkol {

llvm::Function* getOrDeclareRuntimeFuncAllPtr(CodegenContext& ctx, llvm::Module* mod,
                                               const std::string& name, int nargs);
static llvm::Value* callPtrRuntime(CodegenContext& ctx, llvm::Function* f,
                                   llvm::ArrayRef<llvm::Value*> args);

/**
 * @brief Emit a runtime call checking whether @p capability is permitted
 *        under the current capability/sandboxing policy.
 * @return i1 SSA value: true if the runtime capability check allows it.
 */
static llvm::Value* runtimeCapabilityAllowed(CodegenContext& ctx, const char* capability) {
    llvm::FunctionType* fn_type = llvm::FunctionType::get(
        ctx.int32Type(), {ctx.ptrType()}, false);
    llvm::FunctionCallee callee = ctx.module().getOrInsertFunction(
        "eshkol_capability_runtime_allows", fn_type);
    llvm::Value* capability_name = eshkol::llvm_compat::createGlobalString(ctx.builder(), capability);
    llvm::Value* allowed = ctx.builder().CreateCall(callee, {capability_name});
    return ctx.builder().CreateICmpNE(
        allowed, llvm::ConstantInt::get(ctx.int32Type(), 0));
}

/**
 * @brief Emit a runtime call that raises a capability-denied error for
 *        @p capability (used when a sandboxed program attempts a disallowed
 *        system operation).
 */
static void runtimeCapabilityDeny(CodegenContext& ctx, const char* capability) {
    llvm::FunctionType* fn_type = llvm::FunctionType::get(
        ctx.voidType(), {ctx.ptrType()}, false);
    llvm::FunctionCallee callee = ctx.module().getOrInsertFunction(
        "eshkol_capability_runtime_deny", fn_type);
    llvm::Value* capability_name = eshkol::llvm_compat::createGlobalString(ctx.builder(), capability);
    ctx.builder().CreateCall(callee, {capability_name});
}

/** @brief Construct the system-operations codegen helper bound to the shared codegen context, tagged-value helper, memory codegen, and function table. */
SystemCodegen::SystemCodegen(CodegenContext& ctx, TaggedValueCodegen& tagged, MemoryCodegen& mem,
                             std::unordered_map<std::string, llvm::Function*>& function_table)
    : ctx_(ctx)
    , tagged_(tagged)
    , mem_(mem)
    , function_table_(function_table) {
    eshkol_debug("SystemCodegen initialized");
}

/** @brief Unpack a tagged string/pointer value's raw data field into an LLVM pointer. */
llvm::Value* SystemCodegen::extractStringPtr(llvm::Value* tagged_val) {
    llvm::Value* ptr_int = tagged_.unpackInt64(tagged_val);
    return ctx_.builder().CreateIntToPtr(ptr_int, ctx_.ptrType());
}

// =========================================================================
// ENVIRONMENT OPERATIONS
// =========================================================================

llvm::Value* SystemCodegen::getenv(const eshkol_operations_t* op) {
    if (op->call_op.num_vars != 1) {
        eshkol_arity_error_current("getenv requires exactly 1 argument");
        return nullptr;
    }

    llvm::Function* getenv_func = function_table_["getenv"];
    if (!getenv_func) return tagged_.packNull();

    if (!codegen_ast_callback_) {
        eshkol_warn("SystemCodegen::getenv - callback not set");
        return tagged_.packNull();
    }

    // Get name argument
    llvm::Value* name_arg = codegen_ast_callback_(&op->call_op.variables[0], callback_context_);
    if (!name_arg) return nullptr;

    // Extract string pointer
    llvm::Value* name_ptr = extractStringPtr(name_arg);

    llvm::Function* current_func = ctx_.builder().GetInsertBlock()->getParent();
    llvm::BasicBlock* denied_block = llvm::BasicBlock::Create(
        ctx_.context(), "getenv_capability_denied", current_func);
    llvm::BasicBlock* call_block = llvm::BasicBlock::Create(
        ctx_.context(), "getenv_capability_allowed", current_func);
    llvm::BasicBlock* final_merge_block = llvm::BasicBlock::Create(
        ctx_.context(), "getenv_capability_merge", current_func);

    llvm::Value* capability_ok = runtimeCapabilityAllowed(ctx_, "env-read");
    ctx_.builder().CreateCondBr(capability_ok, call_block, denied_block);

    ctx_.builder().SetInsertPoint(denied_block);
    runtimeCapabilityDeny(ctx_, "env-read");
    llvm::Value* denied_val = tagged_.packBool(
        llvm::ConstantInt::getFalse(ctx_.context()));
    ctx_.builder().CreateBr(final_merge_block);
    llvm::BasicBlock* denied_exit = ctx_.builder().GetInsertBlock();

    ctx_.builder().SetInsertPoint(call_block);

    // Call getenv
    llvm::Value* result = ctx_.builder().CreateCall(getenv_func, {name_ptr});

    // Check if result is NULL (variable not set)
    llvm::Value* is_null = ctx_.builder().CreateICmpEQ(result,
        llvm::ConstantPointerNull::get(ctx_.ptrType()));

    llvm::BasicBlock* null_block = llvm::BasicBlock::Create(ctx_.context(), "getenv_null", current_func);
    llvm::BasicBlock* valid_block = llvm::BasicBlock::Create(ctx_.context(), "getenv_valid", current_func);
    llvm::BasicBlock* merge_block = llvm::BasicBlock::Create(ctx_.context(), "getenv_merge", current_func);

    ctx_.builder().CreateCondBr(is_null, null_block, valid_block);

    // NULL case: return #f
    ctx_.builder().SetInsertPoint(null_block);
    llvm::Value* false_val = tagged_.packBool(llvm::ConstantInt::getFalse(ctx_.context()));
    ctx_.builder().CreateBr(merge_block);

    // Valid case: copy libc string into an arena-allocated Scheme string
    // (Bug GG, 2026-05-06). Previously this packed `result` directly as a
    // HEAP_PTR — but `result` points into libc's environ block, which
    // doesn't carry the 8-byte ESHKOL_OBJECT_HEADER our predicates check.
    // `string?` reads the subtype byte at ptr-8 and got garbage from the
    // page above environ, returning #f for legitimately-set vars. The
    // bytes were valid (string-length walked them correctly), but every
    // type-tested code path went down the wrong branch.
    //
    // Copy into arena_allocate_string_with_header(arena, len) so the
    // returned pointer carries HEAP_SUBTYPE_STRING and string? returns #t.
    ctx_.builder().SetInsertPoint(valid_block);
    llvm::Function* getenv_strlen_func = function_table_["strlen"];
    // strcpy isn't always pre-declared in function_table_ (only readFile et al
    // currently force it), so declare on-demand. Declaration is module-scoped
    // and idempotent — getOrInsertFunction reuses an existing decl.
    auto* strcpy_ty = llvm::FunctionType::get(
        ctx_.ptrType(), {ctx_.ptrType(), ctx_.ptrType()}, false);
    llvm::FunctionCallee strcpy_callee =
        ctx_.module().getOrInsertFunction("strcpy", strcpy_ty);
    llvm::Value* string_val;
    if (getenv_strlen_func) {
        llvm::Value* env_len = ctx_.builder().CreateCall(getenv_strlen_func, {result});
        llvm::Value* arena_ptr = ctx_.currentArena();
        llvm::Value* env_buf = ctx_.builder().CreateCall(
            mem_.getArenaAllocateStringWithHeader(), {arena_ptr, env_len});
        ctx_.builder().CreateCall(strcpy_callee, {env_buf, result});
        string_val = tagged_.packPtr(env_buf, ESHKOL_VALUE_HEAP_PTR);
    } else {
        // strlen unavailable — fall back to raw pack so string-length / etc.
        // still work via byte walk; only string? will continue to lie.
        string_val = tagged_.packPtr(result, ESHKOL_VALUE_HEAP_PTR);
    }
    llvm::BasicBlock* valid_exit = ctx_.builder().GetInsertBlock();
    ctx_.builder().CreateBr(merge_block);

    // Merge. valid_exit is captured AFTER the strlen+alloc+strcpy block
    // because those calls created intermediate basic blocks (each
    // arena helper / strlen call may insert blocks for OOM checks etc.),
    // shifting the builder away from the original valid_block.
    ctx_.builder().SetInsertPoint(merge_block);
    llvm::PHINode* phi = ctx_.builder().CreatePHI(ctx_.taggedValueType(), 2);
    phi->addIncoming(false_val, null_block);
    phi->addIncoming(string_val, valid_exit);

    ctx_.builder().CreateBr(final_merge_block);
    llvm::BasicBlock* getenv_exit = ctx_.builder().GetInsertBlock();

    ctx_.builder().SetInsertPoint(final_merge_block);
    llvm::PHINode* final_phi = ctx_.builder().CreatePHI(ctx_.taggedValueType(), 2);
    final_phi->addIncoming(denied_val, denied_exit);
    final_phi->addIncoming(phi, getenv_exit);

    return final_phi;
}

/**
 * @brief Codegen for `(setenv name value)`: gates on the "env-write"
 *        capability, then calls libc `setenv(name, value, 1)` and packs
 *        whether it succeeded.
 */
llvm::Value* SystemCodegen::setenv(const eshkol_operations_t* op) {
    if (op->call_op.num_vars != 2) {
        eshkol_arity_error_current("setenv requires exactly 2 arguments (name value)");
        return nullptr;
    }

    llvm::Function* setenv_func = function_table_["setenv"];
    if (!setenv_func) return tagged_.packBool(llvm::ConstantInt::getFalse(ctx_.context()));

    if (!codegen_ast_callback_) {
        eshkol_warn("SystemCodegen::setenv - callback not set");
        return tagged_.packNull();
    }

    // Get name and value arguments
    llvm::Value* name_arg = codegen_ast_callback_(&op->call_op.variables[0], callback_context_);
    llvm::Value* value_arg = codegen_ast_callback_(&op->call_op.variables[1], callback_context_);
    if (!name_arg || !value_arg) return nullptr;

    // Extract string pointers
    llvm::Value* name_ptr = extractStringPtr(name_arg);
    llvm::Value* value_ptr = extractStringPtr(value_arg);

    llvm::Function* current_func = ctx_.builder().GetInsertBlock()->getParent();
    llvm::BasicBlock* denied_block = llvm::BasicBlock::Create(
        ctx_.context(), "setenv_capability_denied", current_func);
    llvm::BasicBlock* call_block = llvm::BasicBlock::Create(
        ctx_.context(), "setenv_capability_allowed", current_func);
    llvm::BasicBlock* merge_block = llvm::BasicBlock::Create(
        ctx_.context(), "setenv_capability_merge", current_func);

    llvm::Value* capability_ok = runtimeCapabilityAllowed(ctx_, "env-write");
    ctx_.builder().CreateCondBr(capability_ok, call_block, denied_block);

    ctx_.builder().SetInsertPoint(denied_block);
    runtimeCapabilityDeny(ctx_, "env-write");
    llvm::Value* denied_val = tagged_.packBool(
        llvm::ConstantInt::getFalse(ctx_.context()));
    ctx_.builder().CreateBr(merge_block);
    llvm::BasicBlock* denied_exit = ctx_.builder().GetInsertBlock();

    ctx_.builder().SetInsertPoint(call_block);

    // Call setenv(name, value, 1) - overwrite=1
    llvm::Value* result = ctx_.builder().CreateCall(setenv_func, {
        name_ptr, value_ptr, llvm::ConstantInt::get(ctx_.int32Type(), 1)
    });

    // Return #t if result == 0, #f otherwise
    llvm::Value* success = ctx_.builder().CreateICmpEQ(result, llvm::ConstantInt::get(ctx_.int32Type(), 0));
    llvm::Value* success_val = tagged_.packBool(success);
    ctx_.builder().CreateBr(merge_block);
    llvm::BasicBlock* call_exit = ctx_.builder().GetInsertBlock();

    ctx_.builder().SetInsertPoint(merge_block);
    llvm::PHINode* phi = ctx_.builder().CreatePHI(ctx_.taggedValueType(), 2);
    phi->addIncoming(denied_val, denied_exit);
    phi->addIncoming(success_val, call_exit);
    return phi;
}

/**
 * @brief Codegen for `(unsetenv name)`: gates on the "env-write" capability,
 *        then calls libc `unsetenv(name)` and packs whether it succeeded.
 */
llvm::Value* SystemCodegen::unsetenv(const eshkol_operations_t* op) {
    if (op->call_op.num_vars != 1) {
        eshkol_arity_error_current("unsetenv requires exactly 1 argument");
        return nullptr;
    }

    llvm::Function* unsetenv_func = function_table_["unsetenv"];
    if (!unsetenv_func) return tagged_.packBool(llvm::ConstantInt::getFalse(ctx_.context()));

    if (!codegen_ast_callback_) {
        eshkol_warn("SystemCodegen::unsetenv - callback not set");
        return tagged_.packNull();
    }

    // Get name argument
    llvm::Value* name_arg = codegen_ast_callback_(&op->call_op.variables[0], callback_context_);
    if (!name_arg) return nullptr;

    // Extract string pointer
    llvm::Value* name_ptr = extractStringPtr(name_arg);

    llvm::Function* current_func = ctx_.builder().GetInsertBlock()->getParent();
    llvm::BasicBlock* denied_block = llvm::BasicBlock::Create(
        ctx_.context(), "unsetenv_capability_denied", current_func);
    llvm::BasicBlock* call_block = llvm::BasicBlock::Create(
        ctx_.context(), "unsetenv_capability_allowed", current_func);
    llvm::BasicBlock* merge_block = llvm::BasicBlock::Create(
        ctx_.context(), "unsetenv_capability_merge", current_func);

    llvm::Value* capability_ok = runtimeCapabilityAllowed(ctx_, "env-write");
    ctx_.builder().CreateCondBr(capability_ok, call_block, denied_block);

    ctx_.builder().SetInsertPoint(denied_block);
    runtimeCapabilityDeny(ctx_, "env-write");
    llvm::Value* denied_val = tagged_.packBool(
        llvm::ConstantInt::getFalse(ctx_.context()));
    ctx_.builder().CreateBr(merge_block);
    llvm::BasicBlock* denied_exit = ctx_.builder().GetInsertBlock();

    ctx_.builder().SetInsertPoint(call_block);

    // Call unsetenv
    llvm::Value* result = ctx_.builder().CreateCall(unsetenv_func, {name_ptr});

    // Return #t if result == 0, #f otherwise
    llvm::Value* success = ctx_.builder().CreateICmpEQ(result, llvm::ConstantInt::get(ctx_.int32Type(), 0));
    llvm::Value* success_val = tagged_.packBool(success);
    ctx_.builder().CreateBr(merge_block);
    llvm::BasicBlock* call_exit = ctx_.builder().GetInsertBlock();

    ctx_.builder().SetInsertPoint(merge_block);
    llvm::PHINode* phi = ctx_.builder().CreatePHI(ctx_.taggedValueType(), 2);
    phi->addIncoming(denied_val, denied_exit);
    phi->addIncoming(success_val, call_exit);
    return phi;
}

// =========================================================================
// SYSTEM OPERATIONS
// =========================================================================

llvm::Value* SystemCodegen::systemCall(const eshkol_operations_t* op) {
    if (op->call_op.num_vars != 1) {
        eshkol_arity_error_current("system requires exactly 1 argument");
        return nullptr;
    }

    llvm::Function* system_func = function_table_["system"];
    if (!system_func) return tagged_.packInt64(llvm::ConstantInt::get(ctx_.int64Type(), -1), true);

    if (!codegen_ast_callback_) {
        eshkol_warn("SystemCodegen::systemCall - callback not set");
        return tagged_.packNull();
    }

    // Get command argument
    llvm::Value* cmd_arg = codegen_ast_callback_(&op->call_op.variables[0], callback_context_);
    if (!cmd_arg) return nullptr;

    // Extract string pointer
    llvm::Value* cmd_ptr = extractStringPtr(cmd_arg);

    // Call system
    llvm::Value* result = ctx_.builder().CreateCall(system_func, {cmd_ptr});

    // Extend to int64 and return
    llvm::Value* result_i64 = ctx_.builder().CreateSExt(result, ctx_.int64Type());
    return tagged_.packInt64(result_i64, true);
}

/**
 * @brief Codegen for `(sleep seconds)`: converts the (possibly fractional)
 *        second count to microseconds, clamps to the valid int32 range, and
 *        calls libc `usleep`.
 */
llvm::Value* SystemCodegen::sleep(const eshkol_operations_t* op) {
    if (op->call_op.num_vars != 1) {
        eshkol_arity_error_current("sleep requires exactly 1 argument");
        return nullptr;
    }

    llvm::Function* usleep_func = function_table_["usleep"];
    if (!usleep_func) return tagged_.packNull();

    if (!codegen_typed_ast_callback_) {
        eshkol_warn("SystemCodegen::sleep - callback not set");
        return tagged_.packNull();
    }

    // Get seconds argument via typed AST
    void* seconds_tv_ptr = codegen_typed_ast_callback_(&op->call_op.variables[0], callback_context_);
    if (!seconds_tv_ptr) return nullptr;

    // Extract raw LLVM value from TypedValue
    llvm::Value* seconds_raw = *reinterpret_cast<llvm::Value**>(seconds_tv_ptr);
    if (!seconds_raw) return nullptr;

    // Computed arguments may still be boxed. Preserve the numeric tag when
    // converting integer seconds, and reject non-numbers before calling the host.
    if (seconds_raw->getType()->isIntegerTy() && !seconds_raw->getType()->isIntegerTy(1))
        seconds_raw = ctx_.builder().CreateSExtOrTrunc(seconds_raw, ctx_.int64Type());
    llvm::Value* seconds = tagged_.ensureTagged(seconds_raw);
    llvm::Value* type = tagged_.getBaseType(tagged_.getType(seconds));
    llvm::Value* is_int = ctx_.builder().CreateICmpEQ(type,
        llvm::ConstantInt::get(ctx_.int8Type(), ESHKOL_VALUE_INT64));
    llvm::Value* is_double = ctx_.builder().CreateICmpEQ(type,
        llvm::ConstantInt::get(ctx_.int8Type(), ESHKOL_VALUE_DOUBLE));
    llvm::Function* function = ctx_.builder().GetInsertBlock()->getParent();
    llvm::BasicBlock* numeric = llvm::BasicBlock::Create(ctx_.context(), "sleep_numeric", function);
    llvm::BasicBlock* invalid = llvm::BasicBlock::Create(ctx_.context(), "sleep_invalid", function);
    ctx_.builder().CreateCondBr(ctx_.builder().CreateOr(is_int, is_double), numeric, invalid);
    ctx_.builder().SetInsertPoint(invalid);
    llvm::FunctionCallee type_error = ctx_.module().getOrInsertFunction(
        "eshkol_type_error", llvm::FunctionType::get(ctx_.voidType(), {ctx_.ptrType(), ctx_.ptrType()}, false));
    ctx_.builder().CreateCall(type_error, {ctx_.builder().CreateGlobalString("sleep"),
                                            ctx_.builder().CreateGlobalString("number")});
    ctx_.builder().CreateUnreachable();
    ctx_.builder().SetInsertPoint(numeric);
    llvm::Value* seconds_double = ctx_.builder().CreateSelect(is_int,
        ctx_.builder().CreateSIToFP(ctx_.builder().CreateExtractValue(seconds, {4}), ctx_.doubleType()),
        tagged_.unpackDouble(seconds));

    // Convert seconds to microseconds
    llvm::Value* usec_double = ctx_.builder().CreateFMul(seconds_double,
        llvm::ConstantFP::get(ctx_.builder().getDoubleTy(), 1000000.0));
    // Clamp to valid int32 range before conversion to prevent UB
    llvm::Value* clamped = ctx_.builder().CreateCall(
        SYS_GET_INTRINSIC(&ctx_.module(),
            llvm::Intrinsic::minnum, {ctx_.doubleType()}),
        {usec_double, llvm::ConstantFP::get(ctx_.doubleType(), 2147483647.0)});
    clamped = ctx_.builder().CreateCall(
        SYS_GET_INTRINSIC(&ctx_.module(),
            llvm::Intrinsic::maxnum, {ctx_.doubleType()}),
        {clamped, llvm::ConstantFP::get(ctx_.doubleType(), 0.0)});
    llvm::Value* usec_i64 = ctx_.builder().CreateFPToSI(clamped, ctx_.int64Type());
    llvm::Value* usec = ctx_.builder().CreateTrunc(usec_i64, ctx_.int32Type());

    // Call usleep
    ctx_.builder().CreateCall(usleep_func, {usec});

    return tagged_.packNull();
}

/** @brief Codegen for `(current-seconds)`: calls libc `time(NULL)` and packs the result as an exact integer. */
llvm::Value* SystemCodegen::currentSeconds(const eshkol_operations_t* op) {
    llvm::Function* time_func = function_table_["time"];
    if (!time_func) return tagged_.packInt64(llvm::ConstantInt::get(ctx_.int64Type(), 0), true);

    // Call time(NULL)
    llvm::Value* null_ptr = llvm::ConstantPointerNull::get(ctx_.ptrType());
    llvm::Value* result = ctx_.builder().CreateCall(time_func, {null_ptr});

    return tagged_.packInt64(result, true);
}

/**
 * @brief Codegen for `(current-time)`: returns Unix time as a fractional
 *        double, computed via `gettimeofday` (tv_sec + tv_usec/1e6), or
 *        falling back to whole-second `time(NULL)` if unavailable.
 */
llvm::Value* SystemCodegen::currentTime(const eshkol_operations_t* op) {
    (void)op;

    llvm::Function* gettimeofday_func = function_table_["gettimeofday"];
    if (!gettimeofday_func) {
        // Fallback: integer seconds
        llvm::Function* time_func = function_table_["time"];
        if (time_func) {
            llvm::Value* null_ptr = llvm::ConstantPointerNull::get(ctx_.ptrType());
            llvm::Value* secs = ctx_.builder().CreateCall(time_func, {null_ptr});
            llvm::Value* secs_dbl = ctx_.builder().CreateSIToFP(secs, ctx_.doubleType());
            return tagged_.packDouble(secs_dbl);
        }
        return tagged_.packDouble(llvm::ConstantFP::get(ctx_.doubleType(), 0.0));
    }

    // struct timeval { int64 tv_sec; int32 tv_usec; int32 padding; }
    llvm::StructType* timeval_type = llvm::StructType::get(
        ctx_.context(), {ctx_.int64Type(), ctx_.int32Type(), ctx_.int32Type()});

    llvm::Value* tv_alloca = ctx_.builder().CreateAlloca(timeval_type, nullptr, "timeval");
    llvm::Value* null_tz = llvm::ConstantPointerNull::get(ctx_.ptrType());
    ctx_.builder().CreateCall(gettimeofday_func, {tv_alloca, null_tz});

    llvm::Value* sec_ptr = ctx_.builder().CreateStructGEP(timeval_type, tv_alloca, 0);
    llvm::Value* usec_ptr = ctx_.builder().CreateStructGEP(timeval_type, tv_alloca, 1);
    llvm::Value* tv_sec = ctx_.builder().CreateLoad(ctx_.int64Type(), sec_ptr);
    llvm::Value* tv_usec_32 = ctx_.builder().CreateLoad(ctx_.int32Type(), usec_ptr);
    llvm::Value* tv_usec = ctx_.builder().CreateSExt(tv_usec_32, ctx_.int64Type());

    // seconds = tv_sec + tv_usec / 1000000.0
    llvm::Value* sec_dbl = ctx_.builder().CreateSIToFP(tv_sec, ctx_.doubleType());
    llvm::Value* usec_dbl = ctx_.builder().CreateSIToFP(tv_usec, ctx_.doubleType());
    llvm::Value* frac = ctx_.builder().CreateFDiv(usec_dbl,
        llvm::ConstantFP::get(ctx_.doubleType(), 1000000.0));
    llvm::Value* result = ctx_.builder().CreateFAdd(sec_dbl, frac);

    return tagged_.packDouble(result);
}

/**
 * @brief Codegen for `(current-time-ms)`: milliseconds since epoch, computed
 *        via `gettimeofday` (tv_sec*1000 + tv_usec/1000), falling back to
 *        `time(NULL)*1000` if `gettimeofday` is unavailable.
 */
llvm::Value* SystemCodegen::currentTimeMs(const eshkol_operations_t* op) {
    (void)op;  // No arguments needed

    llvm::Function* gettimeofday_func = function_table_["gettimeofday"];
    if (!gettimeofday_func) {
        // Fallback: return current seconds * 1000
        llvm::Function* time_func = function_table_["time"];
        if (time_func) {
            llvm::Value* null_ptr = llvm::ConstantPointerNull::get(ctx_.ptrType());
            llvm::Value* secs = ctx_.builder().CreateCall(time_func, {null_ptr});
            llvm::Value* ms = ctx_.builder().CreateMul(secs, llvm::ConstantInt::get(ctx_.int64Type(), 1000));
            llvm::Value* ms_double = ctx_.builder().CreateSIToFP(ms, ctx_.doubleType());
            return tagged_.packDouble(ms_double);
        }
        return tagged_.packDouble(llvm::ConstantFP::get(ctx_.doubleType(), 0.0));
    }

    // Create struct timeval { int64 tv_sec; int32 tv_usec; int32 padding; }
    // On macOS/Darwin: time_t is long (64-bit), suseconds_t is int32_t
    llvm::StructType* timeval_type = llvm::StructType::get(
        ctx_.context(), {ctx_.int64Type(), ctx_.int32Type(), ctx_.int32Type()});

    // Allocate timeval on stack
    llvm::Value* tv_alloca = ctx_.builder().CreateAlloca(timeval_type, nullptr, "timeval");

    // Call gettimeofday(tv, NULL)
    llvm::Value* null_tz = llvm::ConstantPointerNull::get(ctx_.ptrType());
    ctx_.builder().CreateCall(gettimeofday_func, {tv_alloca, null_tz});

    // Load tv_sec (index 0) and tv_usec (index 1)
    llvm::Value* sec_ptr = ctx_.builder().CreateStructGEP(timeval_type, tv_alloca, 0, "tv_sec_ptr");
    llvm::Value* usec_ptr = ctx_.builder().CreateStructGEP(timeval_type, tv_alloca, 1, "tv_usec_ptr");
    llvm::Value* tv_sec = ctx_.builder().CreateLoad(ctx_.int64Type(), sec_ptr, "tv_sec");
    llvm::Value* tv_usec_32 = ctx_.builder().CreateLoad(ctx_.int32Type(), usec_ptr, "tv_usec_32");
    // Sign-extend to int64 for arithmetic
    llvm::Value* tv_usec = ctx_.builder().CreateSExt(tv_usec_32, ctx_.int64Type(), "tv_usec");

    // Compute milliseconds: tv_sec * 1000 + tv_usec / 1000
    llvm::Value* sec_ms = ctx_.builder().CreateMul(tv_sec,
        llvm::ConstantInt::get(ctx_.int64Type(), 1000), "sec_ms");
    llvm::Value* usec_ms = ctx_.builder().CreateSDiv(tv_usec,
        llvm::ConstantInt::get(ctx_.int64Type(), 1000), "usec_ms");
    llvm::Value* total_ms = ctx_.builder().CreateAdd(sec_ms, usec_ms, "total_ms");

    // Convert to double for return
    llvm::Value* result = ctx_.builder().CreateSIToFP(total_ms, ctx_.doubleType(), "ms_double");

    return tagged_.packDouble(result);
}

/**
 * @brief Codegen for `(current-time-ns)`: nanoseconds since epoch via
 *        `clock_gettime(CLOCK_REALTIME, ...)` (tv_sec*1e9 + tv_nsec).
 */
llvm::Value* SystemCodegen::currentTimeNs(const eshkol_operations_t* op) {
    (void)op;  // No arguments needed

    // Use clock_gettime for nanosecond precision
    // struct timespec { time_t tv_sec; long tv_nsec; }
    // On macOS arm64: time_t is long (8 bytes), tv_nsec is long (8 bytes)
    llvm::StructType* timespec_type = llvm::StructType::get(
        ctx_.context(), {ctx_.int64Type(), ctx_.int64Type()});

    // Get or declare clock_gettime
    llvm::Function* clock_gettime_func = ctx_.module().getFunction("clock_gettime");
    if (!clock_gettime_func) {
        llvm::FunctionType* cgt_type = llvm::FunctionType::get(
            ctx_.int32Type(),
            {ctx_.int32Type(), ctx_.ptrType()},
            false);
        clock_gettime_func = llvm::Function::Create(
            cgt_type, llvm::Function::ExternalLinkage, "clock_gettime", &ctx_.module());
    }

    llvm::Value* ts_alloca = ctx_.builder().CreateAlloca(timespec_type, nullptr, "timespec");

    // CLOCK_REALTIME = 0 on both macOS and Linux - Unix time
    llvm::Value* clock_id = llvm::ConstantInt::get(ctx_.int32Type(), 0);  // CLOCK_REALTIME

    ctx_.builder().CreateCall(clock_gettime_func, {clock_id, ts_alloca});

    llvm::Value* sec_ptr = ctx_.builder().CreateStructGEP(timespec_type, ts_alloca, 0, "ts_sec_ptr");
    llvm::Value* nsec_ptr = ctx_.builder().CreateStructGEP(timespec_type, ts_alloca, 1, "ts_nsec_ptr");
    llvm::Value* tv_sec = ctx_.builder().CreateLoad(ctx_.int64Type(), sec_ptr, "tv_sec");
    llvm::Value* tv_nsec = ctx_.builder().CreateLoad(ctx_.int64Type(), nsec_ptr, "tv_nsec");

    // Compute nanoseconds: tv_sec * 1000000000 + tv_nsec
    llvm::Value* sec_ns = ctx_.builder().CreateMul(tv_sec,
        llvm::ConstantInt::get(ctx_.int64Type(), 1000000000LL), "sec_ns");
    llvm::Value* total_ns = ctx_.builder().CreateAdd(sec_ns, tv_nsec, "total_ns");

    // R7RS `current-jiffy` is an exact integer.  `current-time-ns` shares this
    // implementation, so preserve the full i64 payload instead of rounding a
    // nanosecond timestamp through IEEE-754 double (which also incorrectly
    // cleared the exactness flag).
    return tagged_.packInt64(total_ns, true);
}

/**
 * @brief Clamp a raw (unboxed) double to the valid exit-code range [0, 255]
 *        and convert to i32.
 */
llvm::Value* SystemCodegen::doubleToExitCodeI32(llvm::Value* dbl) {
    llvm::Value* clamped_code = ctx_.builder().CreateCall(
        SYS_GET_INTRINSIC(&ctx_.module(),
            llvm::Intrinsic::minnum, {ctx_.doubleType()}),
        {dbl, llvm::ConstantFP::get(ctx_.doubleType(), 255.0)});
    clamped_code = ctx_.builder().CreateCall(
        SYS_GET_INTRINSIC(&ctx_.module(),
            llvm::Intrinsic::maxnum, {ctx_.doubleType()}),
        {clamped_code, llvm::ConstantFP::get(ctx_.doubleType(), 0.0)});
    return ctx_.builder().CreateFPToSI(clamped_code, ctx_.int32Type());
}

/**
 * @brief R7RS 6.11 `exit`: #t denotes successful termination (0), #f
 *        denotes unsuccessful termination (1).
 */
llvm::Value* SystemCodegen::boolToExitCodeI32(llvm::Value* b) {
    return ctx_.builder().CreateSelect(b,
        llvm::ConstantInt::get(ctx_.int32Type(), 0),
        llvm::ConstantInt::get(ctx_.int32Type(), 1),
        "exit_code_from_bool");
}

/**
 * @brief Coerce a codegen'd `exit` argument to a plain i32 process status.
 *
 * codegenTypedAST() (the typed-AST fast path `exitProgram` reads its
 * argument through) only produces a raw, unboxed LLVM value for operands it
 * can type statically at compile time: a `double` for a flonum literal, a
 * plain `i64` for an integer literal, a plain `i1` for a boolean literal.
 * Anything computed at runtime falls through that fast path's generic call
 * arm, whose native representation is the full boxed `eshkol_tagged_value_t`
 * struct (e.g. CollectionCodegen::vectorLength always returns
 * `tagged_.packInt64(...)`). The struct was previously passed straight
 * through to libc `exit`'s `i32` parameter regardless of its actual LLVM
 * type, producing an ill-typed `call` instruction that failed LLVM module
 * verification for any non-constant exit code (LE-21) — `(exit 3)` worked
 * only because a literal already arrives unboxed.
 *
 * This dispatches on the tagged value's runtime type tag exactly like every
 * other polymorphic numeric builtin (see ArithmeticCodegen::abs): a double
 * is clamped to [0, 255] and truncated, an int64 is truncated, and a
 * boolean follows R7RS 6.11. Any other runtime type (a pointer, a
 * character, ...) raises a catchable runtime error instead of feeding an
 * arbitrary bit pattern to the process exit status.
 */
llvm::Value* SystemCodegen::unpackExitCode(llvm::Value* code) {
    // Fast paths: codegenTypedAST already produced a raw, unboxed value.
    if (code->getType()->isDoubleTy()) {
        return doubleToExitCodeI32(code);
    }
    if (code->getType()->isIntegerTy(64)) {
        return ctx_.builder().CreateTrunc(code, ctx_.int32Type());
    }
    if (code->getType()->isIntegerTy(1)) {
        return boolToExitCodeI32(code);
    }
    if (code->getType()->isIntegerTy(32)) {
        return code;
    }

    if (code->getType() != ctx_.taggedValueType()) {
        eshkol_warn("exit: unexpected LLVM representation for the exit code argument");
        return nullptr;
    }

    // Computed argument: still boxed. Dispatch on the runtime type tag.
    llvm::Value* type_tag = tagged_.getType(code);
    llvm::Value* base_type = tagged_.getBaseType(type_tag);

    llvm::Function* func = ctx_.builder().GetInsertBlock()->getParent();
    llvm::BasicBlock* double_bb      = llvm::BasicBlock::Create(ctx_.context(), "exit_double", func);
    llvm::BasicBlock* check_int_bb   = llvm::BasicBlock::Create(ctx_.context(), "exit_check_int", func);
    llvm::BasicBlock* int_bb         = llvm::BasicBlock::Create(ctx_.context(), "exit_int", func);
    llvm::BasicBlock* check_bool_bb  = llvm::BasicBlock::Create(ctx_.context(), "exit_check_bool", func);
    llvm::BasicBlock* bool_bb        = llvm::BasicBlock::Create(ctx_.context(), "exit_bool", func);
    llvm::BasicBlock* bad_type_bb    = llvm::BasicBlock::Create(ctx_.context(), "exit_bad_type", func);
    llvm::BasicBlock* merge_bb       = llvm::BasicBlock::Create(ctx_.context(), "exit_code_merge", func);

    llvm::Value* is_double = ctx_.builder().CreateICmpEQ(base_type,
        llvm::ConstantInt::get(ctx_.int8Type(), ESHKOL_VALUE_DOUBLE));
    ctx_.builder().CreateCondBr(is_double, double_bb, check_int_bb);

    ctx_.builder().SetInsertPoint(double_bb);
    llvm::Value* dbl_result = doubleToExitCodeI32(tagged_.unpackDouble(code));
    ctx_.builder().CreateBr(merge_bb);
    llvm::BasicBlock* double_exit = ctx_.builder().GetInsertBlock();

    ctx_.builder().SetInsertPoint(check_int_bb);
    llvm::Value* is_int = ctx_.builder().CreateICmpEQ(base_type,
        llvm::ConstantInt::get(ctx_.int8Type(), ESHKOL_VALUE_INT64));
    ctx_.builder().CreateCondBr(is_int, int_bb, check_bool_bb);

    ctx_.builder().SetInsertPoint(int_bb);
    llvm::Value* int_result = ctx_.builder().CreateTrunc(tagged_.unpackInt64(code), ctx_.int32Type());
    ctx_.builder().CreateBr(merge_bb);
    llvm::BasicBlock* int_exit = ctx_.builder().GetInsertBlock();

    ctx_.builder().SetInsertPoint(check_bool_bb);
    llvm::Value* is_bool = ctx_.builder().CreateICmpEQ(base_type,
        llvm::ConstantInt::get(ctx_.int8Type(), ESHKOL_VALUE_BOOL));
    ctx_.builder().CreateCondBr(is_bool, bool_bb, bad_type_bb);

    ctx_.builder().SetInsertPoint(bool_bb);
    llvm::Value* bool_result = boolToExitCodeI32(tagged_.unpackBool(code));
    ctx_.builder().CreateBr(merge_bb);
    llvm::BasicBlock* bool_exit = ctx_.builder().GetInsertBlock();

    ctx_.builder().SetInsertPoint(bad_type_bb);
    ctx_.emitRaise("exit: exit code must be an integer, flonum, or boolean");
    // emitRaise() terminates bad_type_bb (unreachable); it never reaches merge_bb.

    ctx_.builder().SetInsertPoint(merge_bb);
    llvm::PHINode* phi = ctx_.builder().CreatePHI(ctx_.int32Type(), 3, "exit_code");
    phi->addIncoming(dbl_result, double_exit);
    phi->addIncoming(int_result, int_exit);
    phi->addIncoming(bool_result, bool_exit);
    return phi;
}

/**
 * @brief Codegen for `(exit code)`: coerces the exit code — literal or
 *        computed, integer, flonum, or boolean — to an i32 process status
 *        (see unpackExitCode()) and calls libc `exit`.
 */
llvm::Value* SystemCodegen::exitProgram(const eshkol_operations_t* op) {
    if (op->call_op.num_vars != 1) {
        eshkol_arity_error_current("exit requires exactly 1 argument (exit code)");
        return nullptr;
    }

    llvm::Function* exit_func = function_table_["exit"];
    if (!exit_func) return nullptr;

    if (!codegen_typed_ast_callback_) {
        eshkol_warn("SystemCodegen::exitProgram - callback not set");
        return nullptr;
    }

    // Get exit code argument via typed AST
    void* code_tv_ptr = codegen_typed_ast_callback_(&op->call_op.variables[0], callback_context_);
    if (!code_tv_ptr) return nullptr;

    // Extract raw LLVM value from TypedValue
    llvm::Value* code = *reinterpret_cast<llvm::Value**>(code_tv_ptr);
    if (!code) return nullptr;

    llvm::Value* code_i32 = unpackExitCode(code);
    if (!code_i32) return nullptr;

    // Finish a loop's active iteration and loop scopes only after argument
    // evaluation and validation succeeded. If any of the earlier checks
    // returns, the loop still owns its scopes and may continue normally.
    if (before_exit_callback_) before_exit_callback_(callback_context_);

    // Call exit(code)
    ctx_.builder().CreateCall(exit_func, {code_i32});

    // exit() doesn't return, but we need something for the compiler
    ctx_.builder().CreateUnreachable();

    // Callers go on to emit cleanup or capture IR; it continues in its own
    // unreachable block.
    ctx_.continueAfterNoReturn("post_exit_dead");
    return nullptr;
}

/**
 * @brief Codegen for `(command-line)`.
 *
 * Declares (or reuses) the `__eshkol_argc`/`__eshkol_argv` externs backed by
 * the host process/JIT (see ADD_DATA_SYMBOL in repl_jit.cpp), then emits an
 * IR loop that walks argv in reverse, copies each arg into an arena-header
 * string, and conses it onto the result so the final list is in original
 * argv order.
 */
llvm::Value* SystemCodegen::commandLine(const eshkol_operations_t* op) {
    // The argc/argv globals are owned by the host process and exposed to
    // JIT via ADD_DATA_SYMBOL (lib/repl/repl_jit.cpp:558-559). The
    // top-level main-emitting path declares them, but each REPL `-e`
    // expression is its own module — so on a bare `(command-line)` from
    // the REPL we have to declare the externs ourselves. Without this,
    // commandLine returned NULL and the user saw an empty list even when
    // argc was clearly non-zero.
    llvm::Module* module = ctx_.builder().GetInsertBlock()->getParent()->getParent();

    llvm::GlobalVariable* g_argc = module->getGlobalVariable("__eshkol_argc");
    if (!g_argc) {
        g_argc = new llvm::GlobalVariable(
            *module, ctx_.int32Type(), false,
            llvm::GlobalValue::ExternalLinkage, nullptr,
            "__eshkol_argc");
    }
    llvm::GlobalVariable* g_argv = module->getGlobalVariable("__eshkol_argv");
    if (!g_argv) {
        g_argv = new llvm::GlobalVariable(
            *module, ctx_.ptrType(), false,
            llvm::GlobalValue::ExternalLinkage, nullptr,
            "__eshkol_argv");
    }

    llvm::Function* strlen_func = function_table_["strlen"];
    llvm::Function* strcpy_func = ctx_.funcs().getStrcpy();
    if (!strlen_func || !strcpy_func) {
        return tagged_.packNull();
    }

    llvm::Function* current_func = ctx_.builder().GetInsertBlock()->getParent();

    // Load argc and argv
    llvm::Value* argc = ctx_.builder().CreateLoad(ctx_.int32Type(), g_argc);
    llvm::Value* argv = ctx_.builder().CreateLoad(ctx_.ptrType(), g_argv);

    // Create allocas at function entry
    llvm::IRBuilderBase::InsertPoint saved_ip = ctx_.builder().saveIP();
    llvm::BasicBlock& entry = current_func->getEntryBlock();
    ctx_.builder().SetInsertPoint(&entry, entry.begin());
    llvm::Value* result_ptr = ctx_.builder().CreateAlloca(ctx_.taggedValueType(), nullptr, "cmdline_result");
    llvm::Value* idx_ptr = ctx_.builder().CreateAlloca(ctx_.int32Type(), nullptr, "cmdline_idx");
    ctx_.builder().restoreIP(saved_ip);

    // Initialize result to null (empty list), idx to argc-1 (build in reverse)
    ctx_.builder().CreateStore(tagged_.packNull(), result_ptr);
    llvm::Value* start_idx = ctx_.builder().CreateSub(argc, llvm::ConstantInt::get(ctx_.int32Type(), 1));
    ctx_.builder().CreateStore(start_idx, idx_ptr);

    // Create loop blocks
    llvm::BasicBlock* loop_block = llvm::BasicBlock::Create(ctx_.context(), "cmdline_loop", current_func);
    llvm::BasicBlock* body_block = llvm::BasicBlock::Create(ctx_.context(), "cmdline_body", current_func);
    llvm::BasicBlock* done_block = llvm::BasicBlock::Create(ctx_.context(), "cmdline_done", current_func);

    ctx_.builder().CreateBr(loop_block);

    // Loop condition: while (idx >= 0)
    ctx_.builder().SetInsertPoint(loop_block);
    llvm::Value* idx = ctx_.builder().CreateLoad(ctx_.int32Type(), idx_ptr);
    llvm::Value* cond = ctx_.builder().CreateICmpSGE(idx, llvm::ConstantInt::get(ctx_.int32Type(), 0));
    ctx_.builder().CreateCondBr(cond, body_block, done_block);

    // Loop body: cons argv[idx] onto result
    ctx_.builder().SetInsertPoint(body_block);
    llvm::Value* current_idx = ctx_.builder().CreateLoad(ctx_.int32Type(), idx_ptr);

    // Get argv[idx]
    llvm::Value* idx_64 = ctx_.builder().CreateSExt(current_idx, ctx_.int64Type());
    llvm::Value* arg_ptr_ptr = ctx_.builder().CreateGEP(ctx_.ptrType(), argv, idx_64);
    llvm::Value* arg_ptr = ctx_.builder().CreateLoad(ctx_.ptrType(), arg_ptr_ptr);

    // Copy argv[idx] into an arena-allocated Scheme string. Must use
    // `arena_allocate_string_with_header` (NOT raw `arena_allocate`) so
    // the string carries the 8-byte ESHKOL_OBJECT_HEADER that
    // (display), (string-length), (string-ref), and the rest of the
    // string toolkit rely on. Without the header the user sees garbage
    // (`#<unknown>`) when displaying argv. The allocator reserves the
    // +1 NUL byte itself, so we pass the bare strlen.
    llvm::Value* arg_len = ctx_.builder().CreateCall(strlen_func, {arg_ptr});
    llvm::Value* arena_ptr = ctx_.currentArena();
    llvm::Value* new_str = ctx_.builder().CreateCall(
        mem_.getArenaAllocateStringWithHeader(), {arena_ptr, arg_len});
    ctx_.builder().CreateCall(strcpy_func, {new_str, arg_ptr});

    // Pack string and cons onto list
    llvm::Value* str_tagged = tagged_.packPtr(new_str, ESHKOL_VALUE_HEAP_PTR);
    llvm::Value* current_list = ctx_.builder().CreateLoad(ctx_.taggedValueType(), result_ptr);

    // Allocate cons cell with object header (consolidated pointer format)
    llvm::Value* cons = ctx_.builder().CreateCall(mem_.getArenaAllocateConsWithHeader(), {arena_ptr});

    // Set car to string, cdr to current list
    // Note: is_cdr parameter is i1 (bool), not i32
    llvm::Value* is_car = llvm::ConstantInt::getFalse(ctx_.context());  // false = car
    llvm::Value* is_cdr = llvm::ConstantInt::getTrue(ctx_.context());   // true = cdr

    llvm::Value* str_ptr_alloca = ctx_.builder().CreateAlloca(ctx_.taggedValueType());
    llvm::Value* list_ptr_alloca = ctx_.builder().CreateAlloca(ctx_.taggedValueType());
    ctx_.builder().CreateStore(str_tagged, str_ptr_alloca);
    ctx_.builder().CreateStore(current_list, list_ptr_alloca);

    ctx_.builder().CreateCall(mem_.getTaggedConsSetTaggedValue(), {cons, is_car, str_ptr_alloca});
    ctx_.builder().CreateCall(mem_.getTaggedConsSetTaggedValue(), {cons, is_cdr, list_ptr_alloca});

    // Update result (HEAP_PTR - consolidated pointer format)
    llvm::Value* new_list = tagged_.packHeapPtr(cons);
    ctx_.builder().CreateStore(new_list, result_ptr);

    // Decrement index
    llvm::Value* new_idx = ctx_.builder().CreateSub(current_idx, llvm::ConstantInt::get(ctx_.int32Type(), 1));
    ctx_.builder().CreateStore(new_idx, idx_ptr);
    ctx_.builder().CreateBr(loop_block);

    // Done
    ctx_.builder().SetInsertPoint(done_block);
    return ctx_.builder().CreateLoad(ctx_.taggedValueType(), result_ptr);
}

// =========================================================================
// FILE OPERATIONS
// =========================================================================

llvm::Value* SystemCodegen::fileExists(const eshkol_operations_t* op) {
    if (op->call_op.num_vars != 1) {
        eshkol_arity_error_current("file-exists? requires exactly 1 argument");
        return nullptr;
    }

    llvm::Function* access_func = function_table_["access"];
    if (!access_func) return tagged_.packBool(llvm::ConstantInt::getFalse(ctx_.context()));

    if (!codegen_ast_callback_) {
        eshkol_warn("SystemCodegen::fileExists - callback not set");
        return tagged_.packNull();
    }

    // Get path argument
    llvm::Value* path_arg = codegen_ast_callback_(&op->call_op.variables[0], callback_context_);
    if (!path_arg) return nullptr;

    // Extract string pointer
    llvm::Value* path_ptr = extractStringPtr(path_arg);

    // Call access(path, F_OK) - F_OK = 0
    llvm::Value* result = ctx_.builder().CreateCall(access_func, {
        path_ptr, llvm::ConstantInt::get(ctx_.int32Type(), 0)  // F_OK
    });

    // Return #t if result == 0
    llvm::Value* exists = ctx_.builder().CreateICmpEQ(result, llvm::ConstantInt::get(ctx_.int32Type(), 0));
    return tagged_.packBool(exists);
}

/** @brief Codegen for `(file-readable? path)`: calls libc `access(path, R_OK)`. */
llvm::Value* SystemCodegen::fileReadable(const eshkol_operations_t* op) {
    if (op->call_op.num_vars != 1) {
        eshkol_arity_error_current("file-readable? requires exactly 1 argument");
        return nullptr;
    }

    llvm::Function* access_func = function_table_["access"];
    if (!access_func) return tagged_.packBool(llvm::ConstantInt::getFalse(ctx_.context()));

    if (!codegen_ast_callback_) return tagged_.packNull();

    llvm::Value* path_arg = codegen_ast_callback_(&op->call_op.variables[0], callback_context_);
    if (!path_arg) return nullptr;

    llvm::Value* path_ptr = extractStringPtr(path_arg);

    // Call access(path, R_OK) - R_OK = 4
    llvm::Value* result = ctx_.builder().CreateCall(access_func, {
        path_ptr, llvm::ConstantInt::get(ctx_.int32Type(), 4)  // R_OK
    });

    llvm::Value* readable = ctx_.builder().CreateICmpEQ(result, llvm::ConstantInt::get(ctx_.int32Type(), 0));
    return tagged_.packBool(readable);
}

/** @brief Codegen for `(file-writable? path)`: calls libc `access(path, W_OK)`. */
llvm::Value* SystemCodegen::fileWritable(const eshkol_operations_t* op) {
    if (op->call_op.num_vars != 1) {
        eshkol_arity_error_current("file-writable? requires exactly 1 argument");
        return nullptr;
    }

    llvm::Function* access_func = function_table_["access"];
    if (!access_func) return tagged_.packBool(llvm::ConstantInt::getFalse(ctx_.context()));

    if (!codegen_ast_callback_) return tagged_.packNull();

    llvm::Value* path_arg = codegen_ast_callback_(&op->call_op.variables[0], callback_context_);
    if (!path_arg) return nullptr;

    llvm::Value* path_ptr = extractStringPtr(path_arg);

    // Call access(path, W_OK) - W_OK = 2
    llvm::Value* result = ctx_.builder().CreateCall(access_func, {
        path_ptr, llvm::ConstantInt::get(ctx_.int32Type(), 2)  // W_OK
    });

    llvm::Value* writable = ctx_.builder().CreateICmpEQ(result, llvm::ConstantInt::get(ctx_.int32Type(), 0));
    return tagged_.packBool(writable);
}

/** @brief Codegen for `(file-delete path)`: calls libc `remove(path)`. */
llvm::Value* SystemCodegen::fileDelete(const eshkol_operations_t* op) {
    if (op->call_op.num_vars != 1) {
        eshkol_arity_error_current("file-delete requires exactly 1 argument");
        return nullptr;
    }

    llvm::Function* remove_func = function_table_["remove"];
    if (!remove_func) return tagged_.packBool(llvm::ConstantInt::getFalse(ctx_.context()));

    if (!codegen_ast_callback_) return tagged_.packNull();

    llvm::Value* path_arg = codegen_ast_callback_(&op->call_op.variables[0], callback_context_);
    if (!path_arg) return nullptr;

    llvm::Value* path_ptr = extractStringPtr(path_arg);

    // Call remove(path)
    llvm::Value* result = ctx_.builder().CreateCall(remove_func, {path_ptr});

    llvm::Value* success = ctx_.builder().CreateICmpEQ(result, llvm::ConstantInt::get(ctx_.int32Type(), 0));
    return tagged_.packBool(success);
}

/** @brief Codegen for `(file-rename old new)`: delegates to the `eshkol_builtin_file_rename` C runtime helper via callPtrRuntime(). */
llvm::Value* SystemCodegen::fileRename(const eshkol_operations_t* op) {
    if (op->call_op.num_vars != 2) {
        eshkol_arity_error_current("file-rename requires exactly 2 arguments");
        return nullptr;
    }

    if (!codegen_ast_callback_) return tagged_.packNull();

    llvm::Value* old_arg = codegen_ast_callback_(&op->call_op.variables[0], callback_context_);
    llvm::Value* new_arg = codegen_ast_callback_(&op->call_op.variables[1], callback_context_);
    if (!old_arg || !new_arg) return nullptr;

    llvm::Module* mod = ctx_.builder().GetInsertBlock()->getParent()->getParent();
    llvm::Function* rename_func = getOrDeclareRuntimeFuncAllPtr(ctx_, mod, "eshkol_builtin_file_rename", 2);
    return callPtrRuntime(ctx_, rename_func, {old_arg, new_arg});
}

/**
 * @brief Codegen for `(file-size path)`: opens the file with `fopen`,
 *        seeks to the end via `fseek`/`ftell` to get the byte size, then
 *        closes it. Returns #f if the file could not be opened.
 */
llvm::Value* SystemCodegen::fileSize(const eshkol_operations_t* op) {
    if (op->call_op.num_vars != 1) {
        eshkol_arity_error_current("file-size requires exactly 1 argument");
        return nullptr;
    }

    llvm::Function* fopen_func = function_table_["fopen"];
    llvm::Function* fseek_func = function_table_["fseek"];
    llvm::Function* ftell_func = function_table_["ftell"];
    llvm::Function* fclose_func = function_table_["fclose"];
    if (!fopen_func || !fseek_func || !ftell_func || !fclose_func) {
        return tagged_.packBool(llvm::ConstantInt::getFalse(ctx_.context()));
    }

    if (!codegen_ast_callback_) return tagged_.packNull();

    llvm::Value* path_arg = codegen_ast_callback_(&op->call_op.variables[0], callback_context_);
    if (!path_arg) return nullptr;

    llvm::Value* path_ptr = extractStringPtr(path_arg);

    // Open file in read mode
    llvm::GlobalVariable* mode_str = ctx_.internString("rb");
    llvm::Value* mode = ctx_.builder().CreatePointerCast(mode_str, ctx_.ptrType());
    llvm::Value* file = ctx_.builder().CreateCall(fopen_func, {path_ptr, mode});

    // Check if open succeeded
    llvm::Value* is_null = ctx_.builder().CreateICmpEQ(file,
        llvm::ConstantPointerNull::get(ctx_.ptrType()));

    llvm::Function* current_func = ctx_.builder().GetInsertBlock()->getParent();
    llvm::BasicBlock* error_block = llvm::BasicBlock::Create(ctx_.context(), "size_error", current_func);
    llvm::BasicBlock* success_block = llvm::BasicBlock::Create(ctx_.context(), "size_success", current_func);
    llvm::BasicBlock* merge_block = llvm::BasicBlock::Create(ctx_.context(), "size_merge", current_func);

    ctx_.builder().CreateCondBr(is_null, error_block, success_block);

    // Error case: return #f
    ctx_.builder().SetInsertPoint(error_block);
    llvm::Value* error_val = tagged_.packBool(llvm::ConstantInt::getFalse(ctx_.context()));
    ctx_.builder().CreateBr(merge_block);

    // Success case: seek to end, get position, close
    ctx_.builder().SetInsertPoint(success_block);
    // fseek(file, 0, SEEK_END) - SEEK_END = 2
    ctx_.builder().CreateCall(fseek_func, {
        file, llvm::ConstantInt::get(ctx_.int64Type(), 0), llvm::ConstantInt::get(ctx_.int32Type(), 2)
    });
    llvm::Value* size = ctx_.builder().CreateCall(ftell_func, {file});
    ctx_.builder().CreateCall(fclose_func, {file});
    llvm::Value* size_val = tagged_.packInt64(size, true);
    ctx_.builder().CreateBr(merge_block);

    // Merge
    ctx_.builder().SetInsertPoint(merge_block);
    llvm::PHINode* phi = ctx_.builder().CreatePHI(ctx_.taggedValueType(), 2);
    phi->addIncoming(error_val, error_block);
    phi->addIncoming(size_val, success_block);

    return phi;
}

/**
 * @brief Codegen for `(read-file path)`: opens the file in "rb" mode, seeks
 *        to determine its size, allocates a header-tagged string buffer of
 *        that size, reads the whole file into it via `fread`, and
 *        NUL-terminates it. Returns #f if the file could not be opened.
 */
llvm::Value* SystemCodegen::readFile(const eshkol_operations_t* op) {
    if (op->call_op.num_vars != 1) {
        eshkol_arity_error_current("read-file requires exactly 1 argument");
        return nullptr;
    }

    llvm::Function* fopen_func = function_table_["fopen"];
    llvm::Function* fseek_func = function_table_["fseek"];
    llvm::Function* ftell_func = function_table_["ftell"];
    llvm::Function* fread_func = function_table_["fread"];
    llvm::Function* fclose_func = function_table_["fclose"];
    if (!fopen_func || !fseek_func || !ftell_func || !fread_func || !fclose_func) {
        return tagged_.packBool(llvm::ConstantInt::getFalse(ctx_.context()));
    }

    if (!codegen_ast_callback_) return tagged_.packNull();

    llvm::Value* path_arg = codegen_ast_callback_(&op->call_op.variables[0], callback_context_);
    if (!path_arg) return nullptr;

    llvm::Value* path_ptr = extractStringPtr(path_arg);

    // Open file
    llvm::GlobalVariable* mode_str = ctx_.internString("rb");
    llvm::Value* mode = ctx_.builder().CreatePointerCast(mode_str, ctx_.ptrType());
    llvm::Value* file = ctx_.builder().CreateCall(fopen_func, {path_ptr, mode});

    // Check if NULL
    llvm::Value* is_null = ctx_.builder().CreateICmpEQ(file,
        llvm::ConstantPointerNull::get(ctx_.ptrType()));

    llvm::Function* current_func = ctx_.builder().GetInsertBlock()->getParent();
    llvm::BasicBlock* error_block = llvm::BasicBlock::Create(ctx_.context(), "readfile_error", current_func);
    llvm::BasicBlock* read_block = llvm::BasicBlock::Create(ctx_.context(), "readfile_read", current_func);
    llvm::BasicBlock* merge_block = llvm::BasicBlock::Create(ctx_.context(), "readfile_merge", current_func);

    ctx_.builder().CreateCondBr(is_null, error_block, read_block);

    // Error case
    ctx_.builder().SetInsertPoint(error_block);
    llvm::Value* error_val = tagged_.packBool(llvm::ConstantInt::getFalse(ctx_.context()));
    ctx_.builder().CreateBr(merge_block);

    // Read file
    ctx_.builder().SetInsertPoint(read_block);
    // Seek to end to get size
    ctx_.builder().CreateCall(fseek_func, {
        file, llvm::ConstantInt::get(ctx_.int64Type(), 0), llvm::ConstantInt::get(ctx_.int32Type(), 2)
    });
    llvm::Value* size = ctx_.builder().CreateCall(ftell_func, {file});
    // Seek back to beginning
    ctx_.builder().CreateCall(fseek_func, {
        file, llvm::ConstantInt::get(ctx_.int64Type(), 0), llvm::ConstantInt::get(ctx_.int32Type(), 0)
    });

    // Allocate buffer with HEAP_SUBTYPE_STRING header so `string?` /
    // `string-length` / `substring` recognise the result.  Previously this
    // used raw `arena_allocate`, leaving the bytes at offset -8 as
    // arbitrary memory; the (string? (read-file …)) check then returned
    // #f because the subtype byte was garbage, and the agent project
    // worked around it via `(run-argv-capture (cat path))`.
    // arena_allocate_string_with_header(arena, size) reserves size+1
    // bytes for the trailing NUL and stamps header.size = size+1.
    llvm::Value* arena_ptr = ctx_.currentArena();
    llvm::Value* buf = ctx_.builder().CreateCall(
        mem_.getArenaAllocateStringWithHeader(), {arena_ptr, size});

    // Read entire file
    ctx_.builder().CreateCall(fread_func, {
        buf, llvm::ConstantInt::get(ctx_.int64Type(), 1), size, file
    });

    // Null terminate at offset `size` (the allocator reserved +1 for it).
    llvm::Value* term_ptr = ctx_.builder().CreateGEP(ctx_.int8Type(), buf, size);
    ctx_.builder().CreateStore(llvm::ConstantInt::get(ctx_.int8Type(), 0), term_ptr);

    // Close file
    ctx_.builder().CreateCall(fclose_func, {file});

    // Return string
    llvm::Value* success_val = tagged_.packPtr(buf, ESHKOL_VALUE_HEAP_PTR);
    ctx_.builder().CreateBr(merge_block);

    // Merge
    ctx_.builder().SetInsertPoint(merge_block);
    llvm::PHINode* phi = ctx_.builder().CreatePHI(ctx_.taggedValueType(), 2);
    phi->addIncoming(error_val, error_block);
    phi->addIncoming(success_val, read_block);

    return phi;
}

/**
 * @brief Codegen for `(write-file path content)`: opens the file in "wb"
 *        (truncating) mode and writes the whole content string via `fwrite`.
 */
llvm::Value* SystemCodegen::writeFile(const eshkol_operations_t* op) {
    if (op->call_op.num_vars != 2) {
        eshkol_arity_error_current("write-file requires exactly 2 arguments");
        return nullptr;
    }

    llvm::Function* fopen_func = function_table_["fopen"];
    llvm::Function* fwrite_func = function_table_["fwrite"];
    llvm::Function* fclose_func = function_table_["fclose"];
    llvm::Function* strlen_func = function_table_["strlen"];
    if (!fopen_func || !fwrite_func || !fclose_func || !strlen_func) {
        return tagged_.packBool(llvm::ConstantInt::getFalse(ctx_.context()));
    }

    if (!codegen_ast_callback_) return tagged_.packNull();

    llvm::Value* path_arg = codegen_ast_callback_(&op->call_op.variables[0], callback_context_);
    llvm::Value* content_arg = codegen_ast_callback_(&op->call_op.variables[1], callback_context_);
    if (!path_arg || !content_arg) return nullptr;

    llvm::Value* path_ptr = extractStringPtr(path_arg);
    llvm::Value* content_ptr = extractStringPtr(content_arg);

    // Open file for writing
    llvm::GlobalVariable* mode_str = ctx_.internString("wb");
    llvm::Value* mode = ctx_.builder().CreatePointerCast(mode_str, ctx_.ptrType());
    llvm::Value* file = ctx_.builder().CreateCall(fopen_func, {path_ptr, mode});

    // Check if NULL
    llvm::Value* is_null = ctx_.builder().CreateICmpEQ(file,
        llvm::ConstantPointerNull::get(ctx_.ptrType()));

    llvm::Function* current_func = ctx_.builder().GetInsertBlock()->getParent();
    llvm::BasicBlock* error_block = llvm::BasicBlock::Create(ctx_.context(), "writefile_error", current_func);
    llvm::BasicBlock* write_block = llvm::BasicBlock::Create(ctx_.context(), "writefile_write", current_func);
    llvm::BasicBlock* merge_block = llvm::BasicBlock::Create(ctx_.context(), "writefile_merge", current_func);

    ctx_.builder().CreateCondBr(is_null, error_block, write_block);

    // Error case
    ctx_.builder().SetInsertPoint(error_block);
    llvm::Value* false_val = tagged_.packBool(llvm::ConstantInt::getFalse(ctx_.context()));
    ctx_.builder().CreateBr(merge_block);

    // Write case
    ctx_.builder().SetInsertPoint(write_block);
    llvm::Value* content_len = ctx_.builder().CreateCall(strlen_func, {content_ptr});
    ctx_.builder().CreateCall(fwrite_func, {
        content_ptr, llvm::ConstantInt::get(ctx_.int64Type(), 1), content_len, file
    });
    ctx_.builder().CreateCall(fclose_func, {file});
    llvm::Value* true_val = tagged_.packBool(llvm::ConstantInt::getTrue(ctx_.context()));
    ctx_.builder().CreateBr(merge_block);

    // Merge
    ctx_.builder().SetInsertPoint(merge_block);
    llvm::PHINode* phi = ctx_.builder().CreatePHI(ctx_.taggedValueType(), 2);
    phi->addIncoming(false_val, error_block);
    phi->addIncoming(true_val, write_block);

    return phi;
}

/**
 * @brief Codegen for `(append-file path content)`: like writeFile() but
 *        opens in "ab" (append) mode.
 */
llvm::Value* SystemCodegen::appendFile(const eshkol_operations_t* op) {
    if (op->call_op.num_vars != 2) {
        eshkol_arity_error_current("append-file requires exactly 2 arguments");
        return nullptr;
    }

    llvm::Function* fopen_func = function_table_["fopen"];
    llvm::Function* fwrite_func = function_table_["fwrite"];
    llvm::Function* fclose_func = function_table_["fclose"];
    llvm::Function* strlen_func = function_table_["strlen"];
    if (!fopen_func || !fwrite_func || !fclose_func || !strlen_func) {
        return tagged_.packBool(llvm::ConstantInt::getFalse(ctx_.context()));
    }

    if (!codegen_ast_callback_) return tagged_.packNull();

    llvm::Value* path_arg = codegen_ast_callback_(&op->call_op.variables[0], callback_context_);
    llvm::Value* content_arg = codegen_ast_callback_(&op->call_op.variables[1], callback_context_);
    if (!path_arg || !content_arg) return nullptr;

    llvm::Value* path_ptr = extractStringPtr(path_arg);
    llvm::Value* content_ptr = extractStringPtr(content_arg);

    // Open file for appending
    llvm::GlobalVariable* mode_str = ctx_.internString("ab");
    llvm::Value* mode = ctx_.builder().CreatePointerCast(mode_str, ctx_.ptrType());
    llvm::Value* file = ctx_.builder().CreateCall(fopen_func, {path_ptr, mode});

    // Check if NULL
    llvm::Value* is_null = ctx_.builder().CreateICmpEQ(file,
        llvm::ConstantPointerNull::get(ctx_.ptrType()));

    llvm::Function* current_func = ctx_.builder().GetInsertBlock()->getParent();
    llvm::BasicBlock* error_block = llvm::BasicBlock::Create(ctx_.context(), "appendfile_error", current_func);
    llvm::BasicBlock* write_block = llvm::BasicBlock::Create(ctx_.context(), "appendfile_write", current_func);
    llvm::BasicBlock* merge_block = llvm::BasicBlock::Create(ctx_.context(), "appendfile_merge", current_func);

    ctx_.builder().CreateCondBr(is_null, error_block, write_block);

    // Error case
    ctx_.builder().SetInsertPoint(error_block);
    llvm::Value* false_val = tagged_.packBool(llvm::ConstantInt::getFalse(ctx_.context()));
    ctx_.builder().CreateBr(merge_block);

    // Write case
    ctx_.builder().SetInsertPoint(write_block);
    llvm::Value* content_len = ctx_.builder().CreateCall(strlen_func, {content_ptr});
    ctx_.builder().CreateCall(fwrite_func, {
        content_ptr, llvm::ConstantInt::get(ctx_.int64Type(), 1), content_len, file
    });
    ctx_.builder().CreateCall(fclose_func, {file});
    llvm::Value* true_val = tagged_.packBool(llvm::ConstantInt::getTrue(ctx_.context()));
    ctx_.builder().CreateBr(merge_block);

    // Merge
    ctx_.builder().SetInsertPoint(merge_block);
    llvm::PHINode* phi = ctx_.builder().CreatePHI(ctx_.taggedValueType(), 2);
    phi->addIncoming(false_val, error_block);
    phi->addIncoming(true_val, write_block);

    return phi;
}

// =========================================================================
// DIRECTORY OPERATIONS
// =========================================================================

llvm::Value* SystemCodegen::directoryExists(const eshkol_operations_t* op) {
    if (op->call_op.num_vars != 1) {
        eshkol_arity_error_current("directory-exists? requires exactly 1 argument");
        return nullptr;
    }

    llvm::Function* opendir_func = function_table_["opendir"];
    llvm::Function* closedir_func = function_table_["closedir"];
    if (!opendir_func || !closedir_func) {
        return tagged_.packBool(llvm::ConstantInt::getFalse(ctx_.context()));
    }

    if (!codegen_ast_callback_) return tagged_.packNull();

    llvm::Value* path_arg = codegen_ast_callback_(&op->call_op.variables[0], callback_context_);
    if (!path_arg) return nullptr;

    llvm::Value* path_ptr = extractStringPtr(path_arg);

    // Try to open as directory
    llvm::Value* dir = ctx_.builder().CreateCall(opendir_func, {path_ptr});

    // Check if NULL
    llvm::Value* is_null = ctx_.builder().CreateICmpEQ(dir,
        llvm::ConstantPointerNull::get(ctx_.ptrType()));

    llvm::Function* current_func = ctx_.builder().GetInsertBlock()->getParent();
    llvm::BasicBlock* not_dir_block = llvm::BasicBlock::Create(ctx_.context(), "not_dir", current_func);
    llvm::BasicBlock* is_dir_block = llvm::BasicBlock::Create(ctx_.context(), "is_dir", current_func);
    llvm::BasicBlock* merge_block = llvm::BasicBlock::Create(ctx_.context(), "dir_merge", current_func);

    ctx_.builder().CreateCondBr(is_null, not_dir_block, is_dir_block);

    // Not a directory
    ctx_.builder().SetInsertPoint(not_dir_block);
    llvm::Value* false_val = tagged_.packBool(llvm::ConstantInt::getFalse(ctx_.context()));
    ctx_.builder().CreateBr(merge_block);

    // Is a directory - close it first
    ctx_.builder().SetInsertPoint(is_dir_block);
    ctx_.builder().CreateCall(closedir_func, {dir});
    llvm::Value* true_val = tagged_.packBool(llvm::ConstantInt::getTrue(ctx_.context()));
    ctx_.builder().CreateBr(merge_block);

    // Merge
    ctx_.builder().SetInsertPoint(merge_block);
    llvm::PHINode* phi = ctx_.builder().CreatePHI(ctx_.taggedValueType(), 2);
    phi->addIncoming(false_val, not_dir_block);
    phi->addIncoming(true_val, is_dir_block);

    return phi;
}

/** @brief Codegen for `(make-directory path)`: calls libc `mkdir(path, 0755)`. */
llvm::Value* SystemCodegen::makeDirectory(const eshkol_operations_t* op) {
    if (op->call_op.num_vars != 1) {
        eshkol_arity_error_current("make-directory requires exactly 1 argument");
        return nullptr;
    }

    llvm::Function* mkdir_func = function_table_["mkdir"];
    if (!mkdir_func) return tagged_.packBool(llvm::ConstantInt::getFalse(ctx_.context()));

    if (!codegen_ast_callback_) return tagged_.packNull();

    llvm::Value* path_arg = codegen_ast_callback_(&op->call_op.variables[0], callback_context_);
    if (!path_arg) return nullptr;

    llvm::Value* path_ptr = extractStringPtr(path_arg);

    // Call mkdir(path, 0755)
    llvm::Value* result = ctx_.builder().CreateCall(mkdir_func, {
        path_ptr, llvm::ConstantInt::get(ctx_.int32Type(), 0755)
    });

    llvm::Value* success = ctx_.builder().CreateICmpEQ(result, llvm::ConstantInt::get(ctx_.int32Type(), 0));
    return tagged_.packBool(success);
}

/** @brief Codegen for `(delete-directory path)`: calls libc `rmdir(path)`. */
llvm::Value* SystemCodegen::deleteDirectory(const eshkol_operations_t* op) {
    if (op->call_op.num_vars != 1) {
        eshkol_arity_error_current("delete-directory requires exactly 1 argument");
        return nullptr;
    }

    llvm::Function* rmdir_func = function_table_["rmdir"];
    if (!rmdir_func) return tagged_.packBool(llvm::ConstantInt::getFalse(ctx_.context()));

    if (!codegen_ast_callback_) return tagged_.packNull();

    llvm::Value* path_arg = codegen_ast_callback_(&op->call_op.variables[0], callback_context_);
    if (!path_arg) return nullptr;

    llvm::Value* path_ptr = extractStringPtr(path_arg);

    // Call rmdir(path)
    llvm::Value* result = ctx_.builder().CreateCall(rmdir_func, {path_ptr});

    llvm::Value* success = ctx_.builder().CreateICmpEQ(result, llvm::ConstantInt::get(ctx_.int32Type(), 0));
    return tagged_.packBool(success);
}

/**
 * @brief Codegen for `(directory-list path)`: opens the directory with
 *        `opendir`, loops over `readdir` entries (reading the platform's
 *        `d_name` field at a fixed offset), copies each entry name into an
 *        arena-allocated string, conses it onto a result list, and closes
 *        the directory on EOF.
 */
llvm::Value* SystemCodegen::directoryList(const eshkol_operations_t* op) {
    if (op->call_op.num_vars != 1) {
        eshkol_arity_error_current("directory-list requires exactly 1 argument");
        return nullptr;
    }

    llvm::Function* opendir_func = function_table_["opendir"];
    llvm::Function* readdir_func = function_table_["readdir"];
    llvm::Function* closedir_func = function_table_["closedir"];
    llvm::Function* strlen_func = function_table_["strlen"];
    if (!opendir_func || !readdir_func || !closedir_func || !strlen_func) {
        return tagged_.packNull();
    }

    if (!codegen_ast_callback_) return tagged_.packNull();

    llvm::Value* path_arg = codegen_ast_callback_(&op->call_op.variables[0], callback_context_);
    if (!path_arg) return nullptr;

    llvm::Value* path_ptr = extractStringPtr(path_arg);

    // Open directory
    llvm::Value* dir = ctx_.builder().CreateCall(opendir_func, {path_ptr});

    // Check if NULL
    llvm::Value* is_null = ctx_.builder().CreateICmpEQ(dir,
        llvm::ConstantPointerNull::get(ctx_.ptrType()));

    llvm::Function* current_func = ctx_.builder().GetInsertBlock()->getParent();
    llvm::BasicBlock* error_block = llvm::BasicBlock::Create(ctx_.context(), "dirlist_error", current_func);
    llvm::BasicBlock* loop_block = llvm::BasicBlock::Create(ctx_.context(), "dirlist_loop", current_func);
    llvm::BasicBlock* check_block = llvm::BasicBlock::Create(ctx_.context(), "dirlist_check", current_func);
    llvm::BasicBlock* add_block = llvm::BasicBlock::Create(ctx_.context(), "dirlist_add", current_func);
    llvm::BasicBlock* done_block = llvm::BasicBlock::Create(ctx_.context(), "dirlist_done", current_func);

    // Create allocas at function entry
    llvm::IRBuilderBase::InsertPoint saved_ip = ctx_.builder().saveIP();
    llvm::BasicBlock& entry = current_func->getEntryBlock();
    ctx_.builder().SetInsertPoint(&entry, entry.begin());
    llvm::Value* result_ptr = ctx_.builder().CreateAlloca(ctx_.taggedValueType(), nullptr, "dirlist_result");
    ctx_.builder().restoreIP(saved_ip);

    // Initialize result to null (empty list)
    ctx_.builder().CreateStore(tagged_.packNull(), result_ptr);

    ctx_.builder().CreateCondBr(is_null, error_block, loop_block);

    // Error case
    ctx_.builder().SetInsertPoint(error_block);
    ctx_.builder().CreateBr(done_block);

    // Loop: read entries
    ctx_.builder().SetInsertPoint(loop_block);
    llvm::Value* entry_ptr = ctx_.builder().CreateCall(readdir_func, {dir});
    llvm::Value* entry_null = ctx_.builder().CreateICmpEQ(entry_ptr,
        llvm::ConstantPointerNull::get(ctx_.ptrType()));
    ctx_.builder().CreateCondBr(entry_null, check_block, add_block);

    // Check and close
    ctx_.builder().SetInsertPoint(check_block);
    ctx_.builder().CreateCall(closedir_func, {dir});
    ctx_.builder().CreateBr(done_block);

    // Add entry to list
    ctx_.builder().SetInsertPoint(add_block);
    // Get d_name field - offset 21 on macOS
    llvm::Value* name_ptr = ctx_.builder().CreateGEP(ctx_.int8Type(), entry_ptr,
        llvm::ConstantInt::get(ctx_.int64Type(), 21));

    // Copy the name to arena-allocated string
    llvm::Value* name_len = ctx_.builder().CreateCall(strlen_func, {name_ptr});
    llvm::Value* alloc_len = ctx_.builder().CreateAdd(name_len, llvm::ConstantInt::get(ctx_.int64Type(), 1));

    llvm::Value* arena_ptr = ctx_.currentArena();
    llvm::Value* new_str = ctx_.builder().CreateCall(mem_.getArenaAllocate(), {arena_ptr, alloc_len});

    llvm::Function* strcpy_func = ctx_.funcs().getStrcpy();
    ctx_.builder().CreateCall(strcpy_func, {new_str, name_ptr});

    // Pack string and cons onto list
    llvm::Value* str_tagged = tagged_.packPtr(new_str, ESHKOL_VALUE_HEAP_PTR);
    llvm::Value* current_list = ctx_.builder().CreateLoad(ctx_.taggedValueType(), result_ptr);

    // Allocate cons cell with object header (consolidated pointer format)
    llvm::Value* cons = ctx_.builder().CreateCall(mem_.getArenaAllocateConsWithHeader(), {arena_ptr});
    // Set car to string (is_cdr = false for car, true for cdr)
    llvm::Value* is_car = llvm::ConstantInt::getFalse(ctx_.context());
    llvm::Value* is_cdr = llvm::ConstantInt::getTrue(ctx_.context());

    // Create alloca for tagged values
    llvm::Value* str_ptr = ctx_.builder().CreateAlloca(ctx_.taggedValueType());
    llvm::Value* list_ptr = ctx_.builder().CreateAlloca(ctx_.taggedValueType());
    ctx_.builder().CreateStore(str_tagged, str_ptr);
    ctx_.builder().CreateStore(current_list, list_ptr);

    ctx_.builder().CreateCall(mem_.getTaggedConsSetTaggedValue(), {cons, is_car, str_ptr});
    ctx_.builder().CreateCall(mem_.getTaggedConsSetTaggedValue(), {cons, is_cdr, list_ptr});

    // Update result (HEAP_PTR - consolidated pointer format)
    llvm::Value* new_list = tagged_.packHeapPtr(cons);
    ctx_.builder().CreateStore(new_list, result_ptr);

    ctx_.builder().CreateBr(loop_block);

    // Done
    ctx_.builder().SetInsertPoint(done_block);
    return ctx_.builder().CreateLoad(ctx_.taggedValueType(), result_ptr);
}

/** @brief Codegen for `(current-directory)`: calls libc `getcwd` into a 4096-byte arena buffer. */
llvm::Value* SystemCodegen::currentDirectory(const eshkol_operations_t* op) {
    llvm::Function* getcwd_func = function_table_["getcwd"];
    if (!getcwd_func) return tagged_.packBool(llvm::ConstantInt::getFalse(ctx_.context()));

    // Allocate buffer for path (PATH_MAX is typically 4096)
    llvm::Value* arena_ptr = ctx_.currentArena();
    llvm::Value* buf = ctx_.builder().CreateCall(mem_.getArenaAllocate(), {
        arena_ptr, llvm::ConstantInt::get(ctx_.sizeType(), 4096)
    });

    // Call getcwd(buf, 4096)
    llvm::Value* result = ctx_.builder().CreateCall(getcwd_func, {
        buf, llvm::ConstantInt::get(ctx_.sizeType(), 4096)
    });

    // Check if NULL (error)
    llvm::Value* is_null = ctx_.builder().CreateICmpEQ(result,
        llvm::ConstantPointerNull::get(ctx_.ptrType()));

    llvm::Function* current_func = ctx_.builder().GetInsertBlock()->getParent();
    llvm::BasicBlock* error_block = llvm::BasicBlock::Create(ctx_.context(), "cwd_error", current_func);
    llvm::BasicBlock* success_block = llvm::BasicBlock::Create(ctx_.context(), "cwd_success", current_func);
    llvm::BasicBlock* merge_block = llvm::BasicBlock::Create(ctx_.context(), "cwd_merge", current_func);

    ctx_.builder().CreateCondBr(is_null, error_block, success_block);

    ctx_.builder().SetInsertPoint(error_block);
    llvm::Value* error_val = tagged_.packBool(llvm::ConstantInt::getFalse(ctx_.context()));
    ctx_.builder().CreateBr(merge_block);

    ctx_.builder().SetInsertPoint(success_block);
    llvm::Value* success_val = tagged_.packPtr(result, ESHKOL_VALUE_HEAP_PTR);
    ctx_.builder().CreateBr(merge_block);

    ctx_.builder().SetInsertPoint(merge_block);
    llvm::PHINode* phi = ctx_.builder().CreatePHI(ctx_.taggedValueType(), 2);
    phi->addIncoming(error_val, error_block);
    phi->addIncoming(success_val, success_block);

    return phi;
}

/** @brief Codegen for `(set-current-directory! path)`: calls libc `chdir(path)`. */
llvm::Value* SystemCodegen::setCurrentDirectory(const eshkol_operations_t* op) {
    if (op->call_op.num_vars != 1) {
        eshkol_arity_error_current("set-current-directory! requires exactly 1 argument");
        return nullptr;
    }

    llvm::Function* chdir_func = function_table_["chdir"];
    if (!chdir_func) return tagged_.packBool(llvm::ConstantInt::getFalse(ctx_.context()));

    if (!codegen_ast_callback_) return tagged_.packNull();

    llvm::Value* path_arg = codegen_ast_callback_(&op->call_op.variables[0], callback_context_);
    if (!path_arg) return nullptr;

    llvm::Value* path_ptr = extractStringPtr(path_arg);

    // Call chdir(path)
    llvm::Value* result = ctx_.builder().CreateCall(chdir_func, {path_ptr});

    llvm::Value* success = ctx_.builder().CreateICmpEQ(result, llvm::ConstantInt::get(ctx_.int32Type(), 0));
    return tagged_.packBool(success);
}

/* ═══════════════════════════════════════════════════════════════════════════
 * v1.2 System Builtins — delegate to C runtime (system_builtins.c)
 *
 * These functions are declared extern "C" in system_builtins.c and return
 * eshkol_sysbuiltin_value_t which is layout-identical to eshkol_tagged_value_t.
 * We declare them as returning the LLVM tagged value type and call directly.
 * ═══════════════════════════════════════════════════════════════════════════ */

/* All-pointer calling convention for C runtime builtins.
 * Both the result and all arguments are passed through pointers to avoid
 * ALL struct passing ABI mismatches between LLVM IR and C on ARM64/etc.
 * Signature: void c_func(tagged_value_t* out, tagged_value_t* arg1, ...) */
llvm::Function* getOrDeclareRuntimeFuncAllPtr(CodegenContext& ctx, llvm::Module* mod,
                                               const std::string& name, int nargs) {
    llvm::Function* f = mod->getFunction(name);
    if (f) return f;
    std::vector<llvm::Type*> arg_types(1 + nargs, ctx.ptrType());
    llvm::FunctionType* ft = llvm::FunctionType::get(
        llvm::Type::getVoidTy(ctx.context()), arg_types, false);
    f = llvm::Function::Create(ft, llvm::Function::ExternalLinkage, name, mod);
    return f;
}

/* Store tagged value to alloca, call C function with pointers, load result.
 *
 * Architectural note: the AST callback may return a raw LLVM value (double,
 * i64, i1, or pointer) rather than a tagged_value struct. Storing a raw
 * scalar directly into the 16-byte tagged_value slot would leave the upper
 * bytes uninitialized, which the sret callee then reads as garbage type/data
 * fields. ensureTagged normalises every argument into a full tagged_value
 * before the store, eliminating that whole class of ABI corruption. */
static llvm::Value* callPtrRuntime(CodegenContext& ctx, llvm::Function* f,
                                    llvm::ArrayRef<llvm::Value*> args) {
    llvm::IRBuilder<>& builder = ctx.builder();
    TaggedValueCodegen tagged(ctx);
    llvm::Value* result_ptr = builder.CreateAlloca(ctx.taggedValueType(), nullptr, "rt_out");
    std::vector<llvm::Value*> call_args;
    call_args.push_back(result_ptr);
    for (auto* a : args) {
        llvm::Value* tagged_arg = tagged.ensureTagged(a);
        llvm::Value* slot = builder.CreateAlloca(ctx.taggedValueType(), nullptr, "rt_arg");
        builder.CreateStore(tagged_arg, slot);
        call_args.push_back(slot);
    }
    builder.CreateCall(f, call_args);
    return builder.CreateLoad(ctx.taggedValueType(), result_ptr);
}

/* Zero-arg builtin */
#define ZERO_ARG_BUILTIN(method_name, c_func_name) \
llvm::Value* SystemCodegen::method_name(const eshkol_operations_t* op) { \
    (void)op; \
    llvm::Module* mod = ctx_.builder().GetInsertBlock()->getParent()->getParent(); \
    llvm::Function* f = getOrDeclareRuntimeFuncAllPtr(ctx_, mod, c_func_name, 0); \
    return callPtrRuntime(ctx_, f, {}); \
}

/* One-arg builtin */
#define ONE_ARG_BUILTIN(method_name, c_func_name) \
llvm::Value* SystemCodegen::method_name(const eshkol_operations_t* op) { \
    if (op->call_op.num_vars != 1) return tagged_.packNull(); \
    if (!codegen_ast_callback_) return tagged_.packNull(); \
    llvm::Value* arg = codegen_ast_callback_(&op->call_op.variables[0], callback_context_); \
    if (!arg) return tagged_.packNull(); \
    llvm::Module* mod = ctx_.builder().GetInsertBlock()->getParent()->getParent(); \
    llvm::Function* f = getOrDeclareRuntimeFuncAllPtr(ctx_, mod, c_func_name, 1); \
    return callPtrRuntime(ctx_, f, {arg}); \
}

/* Two-arg builtin */
#define TWO_ARG_BUILTIN(method_name, c_func_name) \
llvm::Value* SystemCodegen::method_name(const eshkol_operations_t* op) { \
    if (op->call_op.num_vars != 2) return tagged_.packNull(); \
    if (!codegen_ast_callback_) return tagged_.packNull(); \
    llvm::Value* a = codegen_ast_callback_(&op->call_op.variables[0], callback_context_); \
    llvm::Value* b = codegen_ast_callback_(&op->call_op.variables[1], callback_context_); \
    if (!a || !b) return tagged_.packNull(); \
    llvm::Module* mod = ctx_.builder().GetInsertBlock()->getParent()->getParent(); \
    llvm::Function* f = getOrDeclareRuntimeFuncAllPtr(ctx_, mod, c_func_name, 2); \
    return callPtrRuntime(ctx_, f, {a, b}); \
}

/* System info */
ZERO_ARG_BUILTIN(osType, "eshkol_builtin_os_type")
ZERO_ARG_BUILTIN(osArch, "eshkol_builtin_os_arch")
ZERO_ARG_BUILTIN(hostnameBuiltin, "eshkol_builtin_hostname")
ZERO_ARG_BUILTIN(usernameBuiltin, "eshkol_builtin_username")
ZERO_ARG_BUILTIN(cpuCount, "eshkol_builtin_cpu_count")
ZERO_ARG_BUILTIN(getpidBuiltin, "eshkol_builtin_getpid")
ZERO_ARG_BUILTIN(homeDirectory, "eshkol_builtin_home_directory")
/* Time API (#168) */
ZERO_ARG_BUILTIN(currentTimestamp, "eshkol_builtin_current_timestamp")
ONE_ARG_BUILTIN(formatIso8601, "eshkol_builtin_format_iso8601")
ONE_ARG_BUILTIN(parseIso8601, "eshkol_builtin_parse_iso8601")
ONE_ARG_BUILTIN(formatRelative, "eshkol_builtin_format_relative")
ZERO_ARG_BUILTIN(localTimezoneOffset, "eshkol_builtin_local_timezone_offset")

/* System ops with args */
ONE_ARG_BUILTIN(sleepMs, "eshkol_builtin_sleep_ms")
ONE_ARG_BUILTIN(executableExists, "eshkol_builtin_executable_exists")
ONE_ARG_BUILTIN(executablePath, "eshkol_builtin_executable_path")
ZERO_ARG_BUILTIN(monotonicTimeMs, "eshkol_builtin_monotonic_time_ms")
ZERO_ARG_BUILTIN(arenaUsed, "eshkol_builtin_arena_used")
/* AD Phase A instrumentation counters */
ZERO_ARG_BUILTIN(adResetCounters, "eshkol_builtin_ad_reset_counters")
ZERO_ARG_BUILTIN(adPrimalCalls, "eshkol_builtin_ad_primal_calls")
ZERO_ARG_BUILTIN(adReversePasses, "eshkol_builtin_ad_reverse_passes")
ZERO_ARG_BUILTIN(adTapeAllocations, "eshkol_builtin_ad_tape_allocations")
ZERO_ARG_BUILTIN(adScalarAdNodes, "eshkol_builtin_ad_scalar_ad_nodes")
ZERO_ARG_BUILTIN(adTensorAdNodes, "eshkol_builtin_ad_tensor_ad_nodes")
ZERO_ARG_BUILTIN(adFiniteDifferenceEvals, "eshkol_builtin_ad_finite_difference_evals")
ZERO_ARG_BUILTIN(adNoteFiniteDifference, "eshkol_builtin_ad_note_finite_difference")
ZERO_ARG_BUILTIN(adCounters, "eshkol_builtin_ad_counters")
ZERO_ARG_BUILTIN(tempDirectory, "eshkol_builtin_temp_directory")
ONE_ARG_BUILTIN(preventSleep, "eshkol_builtin_prevent_sleep")
ONE_ARG_BUILTIN(allowSleep, "eshkol_builtin_allow_sleep")

/* Path manipulation */
TWO_ARG_BUILTIN(pathJoin, "eshkol_builtin_path_join")
ONE_ARG_BUILTIN(pathDirname, "eshkol_builtin_path_dirname")
ONE_ARG_BUILTIN(pathBasename, "eshkol_builtin_path_basename")
ONE_ARG_BUILTIN(pathExtname, "eshkol_builtin_path_extname")
ONE_ARG_BUILTIN(pathIsAbsolute, "eshkol_builtin_path_is_absolute")
ONE_ARG_BUILTIN(pathNormalize, "eshkol_builtin_path_normalize")
ONE_ARG_BUILTIN(realpathBuiltin, "eshkol_builtin_realpath")

/* Filesystem */
ONE_ARG_BUILTIN(fileStat, "eshkol_builtin_file_stat")
TWO_ARG_BUILTIN(fileCopy, "eshkol_builtin_file_copy")
ONE_ARG_BUILTIN(mkdirRecursive, "eshkol_builtin_mkdir_recursive")
ONE_ARG_BUILTIN(mkdtempBuiltin, "eshkol_builtin_mkdtemp")
TWO_ARG_BUILTIN(makeTempDir, "eshkol_builtin_make_temp_dir")
ONE_ARG_BUILTIN(directoryDeleteRecursive, "eshkol_builtin_directory_delete_recursive")

/* Shell */
ONE_ARG_BUILTIN(shellQuote, "eshkol_builtin_shell_quote")

/* Process */
ZERO_ARG_BUILTIN(forkBuiltin, "eshkol_builtin_fork")
TWO_ARG_BUILTIN(execvBuiltin, "eshkol_builtin_execv")
TWO_ARG_BUILTIN(processSpawn, "eshkol_builtin_process_spawn")
ONE_ARG_BUILTIN(processWait, "eshkol_builtin_process_wait")

/* IO multiplexing */
TWO_ARG_BUILTIN(pollFd, "eshkol_builtin_poll_fd")

/* v1.2 batch 2: VM-parity + new builtins */
TWO_ARG_BUILTIN(fileChmod, "eshkol_builtin_file_chmod")
TWO_ARG_BUILTIN(symlinkCreate, "eshkol_builtin_symlink_create")
ONE_ARG_BUILTIN(symlinkRead, "eshkol_builtin_symlink_read")
ONE_ARG_BUILTIN(directoryWalk, "eshkol_builtin_directory_walk")
ONE_ARG_BUILTIN(mkstempBuiltin, "eshkol_builtin_mkstemp")
TWO_ARG_BUILTIN(processKill, "eshkol_builtin_process_kill")
ONE_ARG_BUILTIN(fileMtime, "eshkol_builtin_file_mtime")
ONE_ARG_BUILTIN(fileAtime, "eshkol_builtin_file_atime")
ONE_ARG_BUILTIN(fileLock, "eshkol_builtin_file_lock")
ONE_ARG_BUILTIN(fileUnlock, "eshkol_builtin_file_unlock")
TWO_ARG_BUILTIN(pathRelative, "eshkol_builtin_path_relative")
TWO_ARG_BUILTIN(pathResolve, "eshkol_builtin_path_resolve")
ONE_ARG_BUILTIN(globExpand, "eshkol_builtin_glob_expand")
TWO_ARG_BUILTIN(globMatch, "eshkol_builtin_glob_match")

/* v1.2 batch 3: advanced process management */
TWO_ARG_BUILTIN(processSetpgid, "eshkol_builtin_process_setpgid")
TWO_ARG_BUILTIN(processKillTree, "eshkol_builtin_process_kill_tree")
ONE_ARG_BUILTIN(processSpawnPty, "eshkol_builtin_process_spawn_pty")
TWO_ARG_BUILTIN(processReadNonblocking, "eshkol_builtin_process_read_nonblocking")

/* Three-arg builtin */
#define THREE_ARG_BUILTIN(method_name, c_func_name) \
llvm::Value* SystemCodegen::method_name(const eshkol_operations_t* op) { \
    if (op->call_op.num_vars != 3) return tagged_.packNull(); \
    if (!codegen_ast_callback_) return tagged_.packNull(); \
    llvm::Value* a = codegen_ast_callback_(&op->call_op.variables[0], callback_context_); \
    llvm::Value* b = codegen_ast_callback_(&op->call_op.variables[1], callback_context_); \
    llvm::Value* c = codegen_ast_callback_(&op->call_op.variables[2], callback_context_); \
    if (!a || !b || !c) return tagged_.packNull(); \
    llvm::Module* mod = ctx_.builder().GetInsertBlock()->getParent()->getParent(); \
    llvm::Function* f = getOrDeclareRuntimeFuncAllPtr(ctx_, mod, c_func_name, 3); \
    return callPtrRuntime(ctx_, f, {a, b, c}); \
}

/** @brief Defines a 4-argument SystemCodegen method delegating to the all-pointer C runtime builtin @p c_func_name. */
#define FOUR_ARG_BUILTIN(method_name, c_func_name) \
llvm::Value* SystemCodegen::method_name(const eshkol_operations_t* op) { \
    if (op->call_op.num_vars != 4) return tagged_.packNull(); \
    if (!codegen_ast_callback_) return tagged_.packNull(); \
    llvm::Value* a = codegen_ast_callback_(&op->call_op.variables[0], callback_context_); \
    llvm::Value* b = codegen_ast_callback_(&op->call_op.variables[1], callback_context_); \
    llvm::Value* c = codegen_ast_callback_(&op->call_op.variables[2], callback_context_); \
    llvm::Value* d = codegen_ast_callback_(&op->call_op.variables[3], callback_context_); \
    if (!a || !b || !c || !d) return tagged_.packNull(); \
    llvm::Module* mod = ctx_.builder().GetInsertBlock()->getParent()->getParent(); \
    llvm::Function* f = getOrDeclareRuntimeFuncAllPtr(ctx_, mod, c_func_name, 4); \
    return callPtrRuntime(ctx_, f, {a, b, c, d}); \
}

/** @brief Defines a 5-argument SystemCodegen method delegating to the all-pointer C runtime builtin @p c_func_name. */
#define FIVE_ARG_BUILTIN(method_name, c_func_name) \
llvm::Value* SystemCodegen::method_name(const eshkol_operations_t* op) { \
    if (op->call_op.num_vars != 5) return tagged_.packNull(); \
    if (!codegen_ast_callback_) return tagged_.packNull(); \
    llvm::Value* a = codegen_ast_callback_(&op->call_op.variables[0], callback_context_); \
    llvm::Value* b = codegen_ast_callback_(&op->call_op.variables[1], callback_context_); \
    llvm::Value* c = codegen_ast_callback_(&op->call_op.variables[2], callback_context_); \
    llvm::Value* d = codegen_ast_callback_(&op->call_op.variables[3], callback_context_); \
    llvm::Value* e = codegen_ast_callback_(&op->call_op.variables[4], callback_context_); \
    if (!a || !b || !c || !d || !e) return tagged_.packNull(); \
    llvm::Module* mod = ctx_.builder().GetInsertBlock()->getParent()->getParent(); \
    llvm::Function* f = getOrDeclareRuntimeFuncAllPtr(ctx_, mod, c_func_name, 5); \
    return callPtrRuntime(ctx_, f, {a, b, c, d, e}); \
}

THREE_ARG_BUILTIN(makeTempFile, "eshkol_builtin_make_temp_file")
ONE_ARG_BUILTIN(httpServerCreate, "eshkol_builtin_http_server_create")
ONE_ARG_BUILTIN(httpServerPort, "eshkol_builtin_http_server_port")
THREE_ARG_BUILTIN(httpServerAccept, "eshkol_builtin_http_server_accept")
FOUR_ARG_BUILTIN(httpServerRespond, "eshkol_builtin_http_server_respond")
ONE_ARG_BUILTIN(httpServerClose, "eshkol_builtin_http_server_close")
FIVE_ARG_BUILTIN(httpRequest, "eshkol_builtin_http_request")
TWO_ARG_BUILTIN(websocketConnect, "eshkol_builtin_websocket_connect")
TWO_ARG_BUILTIN(websocketSend, "eshkol_builtin_websocket_send")
TWO_ARG_BUILTIN(websocketSendBinary, "eshkol_builtin_websocket_send_binary")
TWO_ARG_BUILTIN(websocketReceive, "eshkol_builtin_websocket_receive")
ONE_ARG_BUILTIN(websocketClose, "eshkol_builtin_websocket_close")
ZERO_ARG_BUILTIN(compressionAvailable, "eshkol_builtin_compression_available")
ONE_ARG_BUILTIN(deflateBuiltin, "eshkol_builtin_deflate")
ONE_ARG_BUILTIN(inflateBuiltin, "eshkol_builtin_inflate")
ONE_ARG_BUILTIN(gzipBuiltin, "eshkol_builtin_gzip")
ONE_ARG_BUILTIN(gunzipBuiltin, "eshkol_builtin_gunzip")
ZERO_ARG_BUILTIN(yogaNodeCreate, "eshkol_builtin_yoga_node_create")
THREE_ARG_BUILTIN(yogaNodeSet, "eshkol_builtin_yoga_node_set")
TWO_ARG_BUILTIN(yogaNodeAddChild, "eshkol_builtin_yoga_node_add_child")
THREE_ARG_BUILTIN(yogaNodeCalculate, "eshkol_builtin_yoga_node_calculate")
TWO_ARG_BUILTIN(yogaNodeGetComputed, "eshkol_builtin_yoga_node_get_computed")
ONE_ARG_BUILTIN(yogaNodeFree, "eshkol_builtin_yoga_node_free")
ONE_ARG_BUILTIN(tsParserNew, "eshkol_builtin_ts_parser_new")
ONE_ARG_BUILTIN(tsParserFree, "eshkol_builtin_ts_parser_free")
TWO_ARG_BUILTIN(tsParse, "eshkol_builtin_ts_parse")
ONE_ARG_BUILTIN(tsTreeFree, "eshkol_builtin_ts_tree_free")
ONE_ARG_BUILTIN(tsNodeType, "eshkol_builtin_ts_node_type")
TWO_ARG_BUILTIN(tsNodeText, "eshkol_builtin_ts_node_text")
ONE_ARG_BUILTIN(tsNodeChildren, "eshkol_builtin_ts_node_children")
TWO_ARG_BUILTIN(tsQueryNew, "eshkol_builtin_ts_query_new")
THREE_ARG_BUILTIN(tsQueryMatches, "eshkol_builtin_ts_query_matches")
ONE_ARG_BUILTIN(tsQueryFree, "eshkol_builtin_ts_query_free")
ZERO_ARG_BUILTIN(tsAvailable, "eshkol_builtin_ts_available")
ONE_ARG_BUILTIN(tsTreeRoot, "eshkol_builtin_ts_tree_root")
ONE_ARG_BUILTIN(httpSetProxy, "eshkol_builtin_http_set_proxy")
THREE_ARG_BUILTIN(httpSetTlsClientCert, "eshkol_builtin_http_set_tls_client_cert")
ONE_ARG_BUILTIN(displayError, "eshkol_builtin_display_error")

/* Noesis requirements */
TWO_ARG_BUILTIN(fgMarginal, "eshkol_builtin_fg_marginal")
TWO_ARG_BUILTIN(fgEntropy, "eshkol_builtin_fg_entropy")
TWO_ARG_BUILTIN(kbRetract, "eshkol_builtin_kb_retract")
TWO_ARG_BUILTIN(freeEnergyBethe, "eshkol_builtin_free_energy_bethe")

/* Consciousness engine — uses existing tagged functions from logic.cpp/inference.cpp/workspace.cpp.
 * These have signature: void func(arena_t* arena, const tv* arg1, ..., tv* result)
 * Arena comes first, result comes last. Custom dispatch needed. */

/* Helper: call arena-first tagged function with N args */
static llvm::Value* callArenaTaggedFunc(CodegenContext& ctx, TaggedValueCodegen& tagged,
                                         const std::string& name, int nargs,
                                         llvm::ArrayRef<llvm::Value*> args) {
    llvm::Module* mod = ctx.builder().GetInsertBlock()->getParent()->getParent();
    llvm::Function* f = mod->getFunction(name);
    if (!f) {
        /* Signature: void func(ptr arena, [ptr arg1, ..., ptr argN,] ptr result) */
        std::vector<llvm::Type*> param_types(2 + nargs, ctx.ptrType());
        llvm::FunctionType* ft = llvm::FunctionType::get(
            llvm::Type::getVoidTy(ctx.context()), param_types, false);
        f = llvm::Function::Create(ft, llvm::Function::ExternalLinkage, name, mod);
    }

    llvm::IRBuilder<>& builder = ctx.builder();
    llvm::Value* result_ptr = builder.CreateAlloca(ctx.taggedValueType(), nullptr, "ce_result");
    llvm::Value* arena = ctx.currentArena();

    std::vector<llvm::Value*> call_args;
    call_args.push_back(arena);
    for (auto* a : args) {
        // CRITICAL: ensure each argument is a tagged value before storing into a
        // tagged-value slot. Literal ints/doubles come back from the codegen
        // callback as raw i64/double; storing those untagged would scribble the
        // value's low byte into the tagged_value type field (observed as
        // make-dnc-memory seeing N=0/W=0 from literal args). Mirrors how
        // codegenMakeWorkspace wraps every arg with ensureTagged().
        llvm::Value* tv = tagged.ensureTagged(a);
        llvm::Value* slot = builder.CreateAlloca(ctx.taggedValueType());
        builder.CreateStore(tv, slot);
        call_args.push_back(slot);
    }
    call_args.push_back(result_ptr);

    builder.CreateCall(f, call_args);
    return builder.CreateLoad(ctx.taggedValueType(), result_ptr);
}

/** @brief Defines a 0-argument SystemCodegen method delegating to the arena-first tagged consciousness-engine builtin @p c_func_name (via callArenaTaggedFunc()). */
#define CE_ZERO_ARG(method_name, c_func_name) \
llvm::Value* SystemCodegen::method_name(const eshkol_operations_t* op) { \
    (void)op; \
    return callArenaTaggedFunc(ctx_, tagged_, c_func_name, 0, {}); \
}

/** @brief Defines a 2-argument SystemCodegen method delegating to an arena-first tagged consciousness-engine builtin @p c_func_name. */
#define CE_TWO_ARG(method_name, c_func_name) \
llvm::Value* SystemCodegen::method_name(const eshkol_operations_t* op) { \
    if (op->call_op.num_vars != 2) return tagged_.packNull(); \
    if (!codegen_ast_callback_) return tagged_.packNull(); \
    llvm::Value* a = codegen_ast_callback_(&op->call_op.variables[0], callback_context_); \
    llvm::Value* b = codegen_ast_callback_(&op->call_op.variables[1], callback_context_); \
    if (!a || !b) return tagged_.packNull(); \
    return callArenaTaggedFunc(ctx_, tagged_, c_func_name, 2, {a, b}); \
}

/** @brief Defines a 3-argument SystemCodegen method delegating to an arena-first tagged consciousness-engine builtin @p c_func_name. */
#define CE_THREE_ARG(method_name, c_func_name) \
llvm::Value* SystemCodegen::method_name(const eshkol_operations_t* op) { \
    if (op->call_op.num_vars != 3) return tagged_.packNull(); \
    if (!codegen_ast_callback_) return tagged_.packNull(); \
    llvm::Value* a = codegen_ast_callback_(&op->call_op.variables[0], callback_context_); \
    llvm::Value* b = codegen_ast_callback_(&op->call_op.variables[1], callback_context_); \
    llvm::Value* c = codegen_ast_callback_(&op->call_op.variables[2], callback_context_); \
    if (!a || !b || !c) return tagged_.packNull(); \
    return callArenaTaggedFunc(ctx_, tagged_, c_func_name, 3, {a, b, c}); \
}

/** @brief Defines a 1-argument SystemCodegen method delegating to an arena-first tagged consciousness-engine builtin @p c_func_name. */
#define CE_ONE_ARG(method_name, c_func_name) \
llvm::Value* SystemCodegen::method_name(const eshkol_operations_t* op) { \
    if (op->call_op.num_vars != 1) return tagged_.packNull(); \
    if (!codegen_ast_callback_) return tagged_.packNull(); \
    llvm::Value* a = codegen_ast_callback_(&op->call_op.variables[0], callback_context_); \
    if (!a) return tagged_.packNull(); \
    return callArenaTaggedFunc(ctx_, tagged_, c_func_name, 1, {a}); \
}

/** @brief Defines a 4-argument SystemCodegen method delegating to an arena-first tagged consciousness-engine builtin @p c_func_name. */
#define CE_FOUR_ARG(method_name, c_func_name) \
llvm::Value* SystemCodegen::method_name(const eshkol_operations_t* op) { \
    if (op->call_op.num_vars != 4) return tagged_.packNull(); \
    if (!codegen_ast_callback_) return tagged_.packNull(); \
    llvm::Value* a = codegen_ast_callback_(&op->call_op.variables[0], callback_context_); \
    llvm::Value* b = codegen_ast_callback_(&op->call_op.variables[1], callback_context_); \
    llvm::Value* c = codegen_ast_callback_(&op->call_op.variables[2], callback_context_); \
    llvm::Value* d = codegen_ast_callback_(&op->call_op.variables[3], callback_context_); \
    if (!a || !b || !c || !d) return tagged_.packNull(); \
    return callArenaTaggedFunc(ctx_, tagged_, c_func_name, 4, {a, b, c, d}); \
}

/* Logic engine */
CE_ZERO_ARG(makeSubstitution, "eshkol_make_substitution_tagged")
CE_ZERO_ARG(makeKbBuiltin, "eshkol_make_kb_tagged")
CE_THREE_ARG(unifyBuiltin, "eshkol_unify_tagged")
CE_TWO_ARG(walkBuiltin, "eshkol_walk_tagged")
CE_TWO_ARG(makeFactBuiltin, "eshkol_make_fact_tagged")
CE_TWO_ARG(kbAssertBuiltin, "eshkol_kb_assert_tagged")
CE_TWO_ARG(kbQueryBuiltin, "eshkol_kb_query_tagged")

/* Inference engine */
CE_TWO_ARG(makeFactorGraphBuiltin, "eshkol_make_factor_graph_tagged")
CE_THREE_ARG(fgAddFactorBuiltin, "eshkol_fg_add_factor_tagged")
CE_THREE_ARG(fgInferBuiltin, "eshkol_fg_infer_tagged")
CE_TWO_ARG(freeEnergyBuiltin, "eshkol_free_energy_tagged")
CE_THREE_ARG(expectedFreeEnergyBuiltin, "eshkol_efe_tagged")

/* Workspace */
CE_TWO_ARG(makeWorkspaceBuiltin, "eshkol_make_workspace_tagged")
CE_THREE_ARG(wsRegisterBuiltin, "eshkol_ws_register_tagged")
CE_ONE_ARG(wsStepBuiltin, "eshkol_ws_step_tagged")

/* Differentiable external memory (core.dnc) */
CE_TWO_ARG(dncMakeBuiltin, "eshkol_dnc_make_tagged")
CE_THREE_ARG(dncContentAddressBuiltin, "eshkol_dnc_content_address_tagged")
CE_THREE_ARG(dncLocAddressBuiltin, "eshkol_dnc_loc_address_tagged")
CE_TWO_ARG(dncReadBuiltin, "eshkol_dnc_read_tagged")
CE_FOUR_ARG(dncWriteBuiltin, "eshkol_dnc_write_tagged")
CE_TWO_ARG(dncAllocWeightsBuiltin, "eshkol_dnc_alloc_weights_tagged")
CE_FOUR_ARG(dncReadGradBuiltin, "eshkol_dnc_read_grad_tagged")
CE_ONE_ARG(dncPredBuiltin, "eshkol_dnc_pred_tagged")

/* SDNC weight-program (core.sdnc) */
CE_ONE_ARG(sdncProgramBuiltin, "eshkol_sdnc_program_tagged")
CE_TWO_ARG(sdncRunBuiltin, "eshkol_sdnc_run_tagged")
/* (sdnc-weight-grad θ input target [smoothing]): the optional fourth argument
 * selects the backward smoothing (lib/core/sdnc_core.h SdncBackwardSmoothing). */
llvm::Value* SystemCodegen::sdncWeightGradBuiltin(const eshkol_operations_t* op) {
    const uint64_t n = op->call_op.num_vars;
    if (n != 3 && n != 4) return tagged_.packNull();
    if (!codegen_ast_callback_) return tagged_.packNull();
    std::vector<llvm::Value*> args;
    for (uint64_t i = 0; i < n; i++) {
        llvm::Value* v = codegen_ast_callback_(&op->call_op.variables[i], callback_context_);
        if (!v) return tagged_.packNull();
        args.push_back(v);
    }
    if (n == 3)
        return callArenaTaggedFunc(ctx_, tagged_, "eshkol_sdnc_weight_grad_tagged", 3,
                                   {args[0], args[1], args[2]});
    return callArenaTaggedFunc(ctx_, tagged_, "eshkol_sdnc_weight_grad_smoothed_tagged", 4,
                               {args[0], args[1], args[2], args[3]});
}
CE_ONE_ARG(sdncParamsBuiltin, "eshkol_sdnc_params_tagged")
CE_TWO_ARG(sdncSetParamsBuiltin, "eshkol_sdnc_set_params_tagged")
CE_FOUR_ARG(sdncImproveBuiltin, "eshkol_sdnc_improve_tagged")
CE_ONE_ARG(sdncPredBuiltin, "eshkol_sdnc_pred_tagged")

#undef CE_ZERO_ARG
#undef CE_ONE_ARG
#undef CE_TWO_ARG
#undef CE_FOUR_ARG
#undef CE_THREE_ARG

/* Reverse-mode AD tape — all use sret pattern from system_builtins */
ZERO_ARG_BUILTIN(adTapeNew, "eshkol_ad_tape_new_sret")
/* Bug I (2026-04-20): release the tape's owned sub-arena so iterative
 * fit loops don't leak. One-arg: the tape to release. */
ONE_ARG_BUILTIN(adTapeRelease, "eshkol_ad_tape_release_sret")
/* (ad-tape-length tape) -> node count.  One-arg: the tape to measure. */
ONE_ARG_BUILTIN(adTapeLength, "eshkol_ad_tape_length_sret")
TWO_ARG_BUILTIN(adConst, "eshkol_ad_const_sret")
TWO_ARG_BUILTIN(adVar, "eshkol_ad_var_sret")

/**
 * @brief Shared codegen for reverse-mode AD tape binary node builders
 *        (`(tape left right)` shape). Delegates to the all-pointer C runtime
 *        function named @p func_name via callPtrRuntime().
 */
llvm::Value* SystemCodegen::adBinaryOp(const eshkol_operations_t* op, const char* func_name) {
    if (op->call_op.num_vars != 3) return tagged_.packNull();
    if (!codegen_ast_callback_) return tagged_.packNull();
    llvm::Value* tape = codegen_ast_callback_(&op->call_op.variables[0], callback_context_);
    llvm::Value* left = codegen_ast_callback_(&op->call_op.variables[1], callback_context_);
    llvm::Value* right = codegen_ast_callback_(&op->call_op.variables[2], callback_context_);
    if (!tape || !left || !right) return tagged_.packNull();
    llvm::Module* mod = ctx_.builder().GetInsertBlock()->getParent()->getParent();
    llvm::Function* f = getOrDeclareRuntimeFuncAllPtr(ctx_, mod, func_name, 3);
    return callPtrRuntime(ctx_, f, {tape, left, right});
}

/**
 * @brief Shared codegen for reverse-mode AD tape unary node builders
 *        (`(tape node)` shape). Delegates to the all-pointer C runtime
 *        function named @p func_name via callPtrRuntime().
 */
llvm::Value* SystemCodegen::adUnaryOp(const eshkol_operations_t* op, const char* func_name) {
    if (op->call_op.num_vars != 2) return tagged_.packNull();
    if (!codegen_ast_callback_) return tagged_.packNull();
    llvm::Value* tape = codegen_ast_callback_(&op->call_op.variables[0], callback_context_);
    llvm::Value* node = codegen_ast_callback_(&op->call_op.variables[1], callback_context_);
    if (!tape || !node) return tagged_.packNull();
    llvm::Module* mod = ctx_.builder().GetInsertBlock()->getParent()->getParent();
    llvm::Function* f = getOrDeclareRuntimeFuncAllPtr(ctx_, mod, func_name, 2);
    return callPtrRuntime(ctx_, f, {tape, node});
}

TWO_ARG_BUILTIN(adBackward, "eshkol_ad_backward_sret")
TWO_ARG_BUILTIN(adGradient, "eshkol_ad_gradient_sret")
TWO_ARG_BUILTIN(adNodeValue, "eshkol_ad_node_value_sret")
TWO_ARG_BUILTIN(onnxExportTensor, "eshkol_builtin_onnx_export_tensor")

/* Type predicates */
ONE_ARG_BUILTIN(logicVarPred, "eshkol_builtin_logic_var_p")
ONE_ARG_BUILTIN(substitutionPred, "eshkol_builtin_substitution_p")
ONE_ARG_BUILTIN(factPred, "eshkol_builtin_fact_p")
ONE_ARG_BUILTIN(kbPred, "eshkol_builtin_kb_p")
ONE_ARG_BUILTIN(factorGraphPred, "eshkol_builtin_factor_graph_p")
ONE_ARG_BUILTIN(workspacePred, "eshkol_builtin_workspace_p")
ONE_ARG_BUILTIN(tensorPred, "eshkol_builtin_tensor_p")
ONE_ARG_BUILTIN(dualPred, "eshkol_builtin_dual_p")
THREE_ARG_BUILTIN(fgUpdateCpt, "eshkol_builtin_fg_update_cpt")
ONE_ARG_BUILTIN(kbCount, "eshkol_builtin_kb_count")

/* Image I/O */
ONE_ARG_BUILTIN(imageRead, "eshkol_builtin_image_read_sret")
THREE_ARG_BUILTIN(imageWrite, "eshkol_builtin_image_write_sret")
ONE_ARG_BUILTIN(imageGrayscale, "eshkol_builtin_image_grayscale_sret")

/* v1.2 batch 4 */
ZERO_ARG_BUILTIN(processPid, "eshkol_builtin_process_pid")
ONE_ARG_BUILTIN(fileMmap, "eshkol_builtin_file_mmap")
ONE_ARG_BUILTIN(fileMunmap, "eshkol_builtin_file_munmap")
ONE_ARG_BUILTIN(unixSocketConnect, "eshkol_builtin_unix_socket_connect")
TWO_ARG_BUILTIN(socketSend, "eshkol_builtin_socket_send")
TWO_ARG_BUILTIN(socketRecv, "eshkol_builtin_socket_recv")
ONE_ARG_BUILTIN(socketClose, "eshkol_builtin_socket_close")
TWO_ARG_BUILTIN(termSetScrollRegion, "eshkol_builtin_term_set_scroll_region")
ZERO_ARG_BUILTIN(termResetScrollRegion, "eshkol_builtin_term_reset_scroll_region")
ZERO_ARG_BUILTIN(termEnableMouse, "eshkol_builtin_term_enable_mouse")
ZERO_ARG_BUILTIN(termDisableMouse, "eshkol_builtin_term_disable_mouse")
ONE_ARG_BUILTIN(termReadMouseEvent, "eshkol_builtin_term_read_mouse_event")
ZERO_ARG_BUILTIN(termEnableAlternateScreen, "eshkol_builtin_term_enable_alternate_screen")
ZERO_ARG_BUILTIN(termDisableAlternateScreen, "eshkol_builtin_term_disable_alternate_screen")
ONE_ARG_BUILTIN(termClipboardWrite, "eshkol_builtin_term_clipboard_write")
ZERO_ARG_BUILTIN(termClipboardRead, "eshkol_builtin_term_clipboard_read")
TWO_ARG_BUILTIN(termHyperlink, "eshkol_builtin_term_hyperlink")
ZERO_ARG_BUILTIN(termDetectCapabilities, "eshkol_builtin_term_detect_capabilities")
ZERO_ARG_BUILTIN(termBell, "eshkol_builtin_term_bell")
TWO_ARG_BUILTIN(fsWatchNative, "eshkol_builtin_fs_watch_native")
TWO_ARG_BUILTIN(fsWatchRecursive, "eshkol_builtin_fs_watch_recursive")
ONE_ARG_BUILTIN(fsWatchPoll, "eshkol_builtin_fs_watch_poll")
ONE_ARG_BUILTIN(fsUnwatch, "eshkol_builtin_fs_unwatch")
ONE_ARG_BUILTIN(ansiStrip, "eshkol_builtin_ansi_strip")
ONE_ARG_BUILTIN(stringDisplayWidth, "eshkol_builtin_string_display_width")
THREE_ARG_BUILTIN(stringTruncateDisplay, "eshkol_builtin_string_truncate_display")
ONE_ARG_BUILTIN(urlEncode, "eshkol_builtin_url_encode")
ONE_ARG_BUILTIN(urlDecode, "eshkol_builtin_url_decode")
ONE_ARG_BUILTIN(urlParse, "eshkol_builtin_url_parse")
ONE_ARG_BUILTIN(base64EncodeString, "eshkol_builtin_base64_encode_string")
ONE_ARG_BUILTIN(base64DecodeString, "eshkol_builtin_base64_decode_string")
ONE_ARG_BUILTIN(base64urlEncode, "eshkol_builtin_base64url_encode")
ONE_ARG_BUILTIN(base64urlDecode, "eshkol_builtin_base64url_decode")
ZERO_ARG_BUILTIN(uuidV4, "eshkol_builtin_uuid_v4")
TWO_ARG_BUILTIN(constantTimeEqual, "eshkol_builtin_constant_time_equal")
ONE_ARG_BUILTIN(sha256File, "eshkol_builtin_sha256_file")
ONE_ARG_BUILTIN(regexCompile, "eshkol_builtin_regex_compile")
ONE_ARG_BUILTIN(regexFree, "eshkol_builtin_regex_free")
TWO_ARG_BUILTIN(regexMatch, "eshkol_builtin_regex_match")
TWO_ARG_BUILTIN(regexMatchPredicate, "eshkol_builtin_regex_match_p")
TWO_ARG_BUILTIN(regexMatchGroups, "eshkol_builtin_regex_match_groups")
TWO_ARG_BUILTIN(regexSplit, "eshkol_builtin_regex_split")
TWO_ARG_BUILTIN(diffLines, "eshkol_builtin_diff_lines")
FOUR_ARG_BUILTIN(fuzzyMatch, "eshkol_builtin_fuzzy_match")
ONE_ARG_BUILTIN(semverParse, "eshkol_builtin_semver_parse")
TWO_ARG_BUILTIN(semverCompare, "eshkol_builtin_semver_compare")
TWO_ARG_BUILTIN(semverSatisfies, "eshkol_builtin_semver_satisfies")
ZERO_ARG_BUILTIN(makePipe, "eshkol_builtin_make_pipe")

/* ESH-0011 portable event loop (kqueue / epoll / IOCP). */
ONE_ARG_BUILTIN(makeEventLoop, "eshkol_builtin_make_event_loop")
THREE_ARG_BUILTIN(eventLoopAddFd, "eshkol_builtin_event_loop_add_fd")
TWO_ARG_BUILTIN(eventLoopRemoveFd, "eshkol_builtin_event_loop_remove_fd")
TWO_ARG_BUILTIN(eventLoopPoll, "eshkol_builtin_event_loop_poll")
ONE_ARG_BUILTIN(eventLoopClose, "eshkol_builtin_event_loop_close")
ZERO_ARG_BUILTIN(eventLoopBackend, "eshkol_builtin_event_loop_backend")

/* Stackful coroutines (lib/core/runtime_coroutines_hosted.cpp). */
ONE_ARG_BUILTIN(makeCoroutine, "eshkol_builtin_make_coroutine")
TWO_ARG_BUILTIN(coroutineRaise, "eshkol_builtin_coroutine_raise")
ONE_ARG_BUILTIN(coroutineStatus, "eshkol_builtin_coroutine_status")
ONE_ARG_BUILTIN(coroutineRelease, "eshkol_builtin_coroutine_release")
ZERO_ARG_BUILTIN(currentCoroutine, "eshkol_builtin_current_coroutine")
ONE_ARG_BUILTIN(coroutinePredicate, "eshkol_builtin_coroutine_p")
ZERO_ARG_BUILTIN(coroutineStats, "eshkol_builtin_coroutine_stats")

/* The transferred value is optional on both ends of a switch; an omitted one
 * is passed as the empty value, so the C entry point has one arity. */
llvm::Value* SystemCodegen::coroutineResume(const eshkol_operations_t* op) {
    if (op->call_op.num_vars < 1 || op->call_op.num_vars > 2) return tagged_.packNull();
    if (!codegen_ast_callback_) return tagged_.packNull();
    llvm::Value* co = codegen_ast_callback_(&op->call_op.variables[0], callback_context_);
    if (!co) return tagged_.packNull();
    llvm::Value* value = tagged_.packNull();
    if (op->call_op.num_vars == 2) {
        value = codegen_ast_callback_(&op->call_op.variables[1], callback_context_);
        if (!value) return tagged_.packNull();
    }
    llvm::Module* mod = ctx_.builder().GetInsertBlock()->getParent()->getParent();
    llvm::Function* f = getOrDeclareRuntimeFuncAllPtr(ctx_, mod, "eshkol_builtin_coroutine_resume", 2);
    return callPtrRuntime(ctx_, f, {co, value});
}

llvm::Value* SystemCodegen::coroutineYield(const eshkol_operations_t* op) {
    if (op->call_op.num_vars > 1) return tagged_.packNull();
    llvm::Value* value = tagged_.packNull();
    if (op->call_op.num_vars == 1) {
        if (!codegen_ast_callback_) return tagged_.packNull();
        value = codegen_ast_callback_(&op->call_op.variables[0], callback_context_);
        if (!value) return tagged_.packNull();
    }
    llvm::Module* mod = ctx_.builder().GetInsertBlock()->getParent()->getParent();
    llvm::Function* f = getOrDeclareRuntimeFuncAllPtr(ctx_, mod, "eshkol_builtin_coroutine_yield", 1);
    return callPtrRuntime(ctx_, f, {value});
}

TWO_ARG_BUILTIN(fdWrite, "eshkol_builtin_fd_write")
TWO_ARG_BUILTIN(makeLineReader, "eshkol_builtin_make_line_reader")
ONE_ARG_BUILTIN(lineReaderPoll, "eshkol_builtin_line_reader_poll")
ONE_ARG_BUILTIN(lineReaderClose, "eshkol_builtin_line_reader_close")
ONE_ARG_BUILTIN(fdClose, "eshkol_builtin_fd_close")
ONE_ARG_BUILTIN(makeLruCache, "eshkol_builtin_make_lru_cache")
TWO_ARG_BUILTIN(lruGet, "eshkol_builtin_lru_get")
THREE_ARG_BUILTIN(lruSet, "eshkol_builtin_lru_set")
TWO_ARG_BUILTIN(lruHas, "eshkol_builtin_lru_has")
TWO_ARG_BUILTIN(lruDelete, "eshkol_builtin_lru_delete")
ONE_ARG_BUILTIN(lruClear, "eshkol_builtin_lru_clear")
ONE_ARG_BUILTIN(lruSize, "eshkol_builtin_lru_size")
TWO_ARG_BUILTIN(formatList, "eshkol_builtin_format_list")
TWO_ARG_BUILTIN(stringEndsWith, "eshkol_builtin_string_ends_with")
THREE_ARG_BUILTIN(stringIndexOf, "eshkol_builtin_string_index_of")
THREE_ARG_BUILTIN(stringPadLeft, "eshkol_builtin_string_pad_left")
THREE_ARG_BUILTIN(stringPadRight, "eshkol_builtin_string_pad_right")
TWO_ARG_BUILTIN(kbSave, "eshkol_builtin_kb_save")
ONE_ARG_BUILTIN(kbLoad, "eshkol_builtin_kb_load")
ONE_ARG_BUILTIN(tensorTokenEstimate, "eshkol_builtin_tensor_token_estimate")

#undef ZERO_ARG_BUILTIN
#undef ONE_ARG_BUILTIN
#undef TWO_ARG_BUILTIN
#undef THREE_ARG_BUILTIN
#undef FOUR_ARG_BUILTIN
#undef FIVE_ARG_BUILTIN

} // namespace eshkol

#endif // ESHKOL_LLVM_BACKEND_ENABLED
