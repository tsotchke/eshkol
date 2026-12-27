/*
 * Copyright (C) tsotchke
 *
 * SPDX-License-Identifier: MIT
 *
 * CodegenContext implementation - Shared state management
 */

#include <eshkol/backend/codegen_context.h>
#include <eshkol/backend/noreturn_blocks.h>
#include <eshkol/backend/llvm_compat.h>
#include <eshkol/eshkol.h>  // HEAP_SUBTYPE_SYMBOL, etc.
#include "../core/arena_memory.h"  // eshkol_slot_store_status_t, tensor dtypes

#ifdef ESHKOL_LLVM_BACKEND_ENABLED

#include <llvm/IR/Constants.h>
#include <llvm/IR/Function.h>
#include <cstdint>

namespace eshkol {

// ESH-0214c: emit the region write barrier around a store of a tagged value
// into a longer-lived destination. Spills value + result to entry-block allocas
// (so the pattern is safe inside loop bodies) and calls the runtime helper.
llvm::Value* CodegenContext::emitRegionWriteBarrier(llvm::Value* dst_ptr,
                                                    llvm::Value* tagged_value,
                                                    const char* runtime_fn) {
    if (!tagged_value || tagged_value->getType() != taggedValueType()) {
        // Only tagged values can carry a heap pointer that might dangle.
        return tagged_value;
    }

    llvm::Type* tv_ty = taggedValueType();
    llvm::PointerType* ptr_ty = ptrType();

    // Hoist the spill/result slots to the function entry block: an alloca in a
    // loop body re-adjusts the stack pointer every iteration and is only
    // reclaimed at function return.
    llvm::Function* fn = builder_.GetInsertBlock()->getParent();
    llvm::IRBuilderBase::InsertPoint saved_ip = builder_.saveIP();
    if (fn && !fn->empty()) {
        llvm::BasicBlock& entry = fn->getEntryBlock();
        builder_.SetInsertPoint(&entry, entry.begin());
    }
    llvm::AllocaInst* val_slot = builder_.CreateAlloca(tv_ty, nullptr, "wb_val_slot");
    llvm::AllocaInst* out_slot = builder_.CreateAlloca(tv_ty, nullptr, "wb_out_slot");
    builder_.restoreIP(saved_ip);

    builder_.CreateStore(tagged_value, val_slot);

    llvm::Function* wb = module_.getFunction(runtime_fn);
    if (!wb) {
        llvm::FunctionType* wb_ty = llvm::FunctionType::get(
            voidType(), {ptr_ty, ptr_ty, ptr_ty}, false);
        wb = llvm::Function::Create(wb_ty, llvm::GlobalValue::ExternalLinkage,
                                    runtime_fn, &module_);
    }

    llvm::Value* dst_cast = dst_ptr;
    if (dst_ptr && dst_ptr->getType() != ptr_ty) {
        dst_cast = builder_.CreateBitCast(dst_ptr, ptr_ty);
    } else if (!dst_ptr) {
        dst_cast = llvm::ConstantPointerNull::get(ptr_ty);
    }

    builder_.CreateCall(wb, {out_slot, dst_cast, val_slot});
    return builder_.CreateLoad(tv_ty, out_slot, "wb_result");
}

llvm::Value* CodegenContext::emitRegionWriteBarrierSlot(llvm::Value* dst_ptr,
                                                        llvm::Value* slot_ptr,
                                                        llvm::Value* tagged_value) {
    if (!tagged_value || tagged_value->getType() != taggedValueType()) {
        return tagged_value;
    }
    llvm::Type* tv_ty = taggedValueType();
    llvm::PointerType* ptr_ty = ptrType();

    llvm::Function* fn = builder_.GetInsertBlock()->getParent();
    llvm::IRBuilderBase::InsertPoint saved_ip = builder_.saveIP();
    if (fn && !fn->empty()) {
        llvm::BasicBlock& entry = fn->getEntryBlock();
        builder_.SetInsertPoint(&entry, entry.begin());
    }
    llvm::AllocaInst* val_slot = builder_.CreateAlloca(tv_ty, nullptr, "wbs_val_slot");
    llvm::AllocaInst* out_slot = builder_.CreateAlloca(tv_ty, nullptr, "wbs_out_slot");
    builder_.restoreIP(saved_ip);

    builder_.CreateStore(tagged_value, val_slot);

    llvm::Function* wb = module_.getFunction("eshkol_region_write_barrier_slot_into");
    if (!wb) {
        llvm::FunctionType* wb_ty = llvm::FunctionType::get(
            voidType(), {ptr_ty, ptr_ty, ptr_ty, ptr_ty}, false);
        wb = llvm::Function::Create(wb_ty, llvm::GlobalValue::ExternalLinkage,
                                    "eshkol_region_write_barrier_slot_into", &module_);
    }
    auto as_ptr = [&](llvm::Value* p) -> llvm::Value* {
        if (!p) return llvm::ConstantPointerNull::get(ptr_ty);
        return p->getType() == ptr_ty ? p : builder_.CreateBitCast(p, ptr_ty);
    };
    builder_.CreateCall(wb, {out_slot, as_ptr(dst_ptr), as_ptr(slot_ptr), val_slot});
    return builder_.CreateLoad(tv_ty, out_slot, "wbs_result");
}

// === Container Slot Store Boundary (ADR-0020) ===

llvm::Value* CodegenContext::spillTaggedToEntrySlot(llvm::Value* tagged_value,
                                                    const char* name) {
    // Entry-block alloca: a store sits inside loop bodies, and an alloca there
    // re-adjusts the stack pointer on every iteration.
    llvm::Function* fn = builder_.GetInsertBlock()->getParent();
    llvm::IRBuilderBase::InsertPoint saved_ip = builder_.saveIP();
    if (fn && !fn->empty()) {
        llvm::BasicBlock& entry = fn->getEntryBlock();
        builder_.SetInsertPoint(&entry, entry.begin());
    }
    llvm::AllocaInst* slot = builder_.CreateAlloca(taggedValueType(), nullptr, name);
    builder_.restoreIP(saved_ip);
    builder_.CreateStore(tagged_value, slot);
    return slot;
}

void CodegenContext::emitSlotStoreStatusCheck(llvm::Value* status, const char* who) {
    llvm::Function* fn = builder_.GetInsertBlock()->getParent();
    llvm::BasicBlock* ok_bb = llvm::BasicBlock::Create(context_, "slot_store_ok", fn);
    llvm::BasicBlock* fail_bb = llvm::BasicBlock::Create(context_, "slot_store_fail", fn);
    builder_.CreateCondBr(
        builder_.CreateICmpEQ(status,
            llvm::ConstantInt::get(int32Type(), ESHKOL_SLOT_STORE_OK)),
        ok_bb, fail_bb);

    builder_.SetInsertPoint(fail_bb);
    const std::string name = who ? who : "vector-set!";
    llvm::Value* bounds_msg = builder_.CreateGlobalString(name + ": index out of bounds");
    llvm::Value* value_msg = builder_.CreateGlobalString(
        name + ": value has no representation in a numeric tensor slot "
               "(a tensor-backed vector holds real numbers only)");
    llvm::Value* container_msg = builder_.CreateGlobalString(
        name + ": operand is not a vector or tensor");
    llvm::Value* inexact_msg = builder_.CreateGlobalString(
        name + ": an exact tensor holds exact numbers only, and this value is inexact; "
               "store an exact value, or convert the tensor with (tensor-cast t 'f64)");
    llvm::Value* is_bounds = builder_.CreateICmpEQ(status,
        llvm::ConstantInt::get(int32Type(), ESHKOL_SLOT_STORE_BOUNDS));
    llvm::Value* is_value = builder_.CreateICmpEQ(status,
        llvm::ConstantInt::get(int32Type(), ESHKOL_SLOT_STORE_VALUE));
    llvm::Value* is_inexact = builder_.CreateICmpEQ(status,
        llvm::ConstantInt::get(int32Type(), ESHKOL_SLOT_STORE_INEXACT));
    llvm::Value* message = builder_.CreateSelect(is_bounds, bounds_msg,
        builder_.CreateSelect(is_value, value_msg,
            builder_.CreateSelect(is_inexact, inexact_msg, container_msg)));
    emitRaiseWithMessagePtr(message);

    builder_.SetInsertPoint(ok_bb);
}

void CodegenContext::emitSequenceSlotStore(llvm::Value* sequence_tagged,
                                           llvm::Value* index,
                                           llvm::Value* tagged_value,
                                           const char* who) {
    llvm::Value* seq_slot = spillTaggedToEntrySlot(sequence_tagged, "slot_store_seq");
    llvm::Value* val_slot = spillTaggedToEntrySlot(tagged_value, "slot_store_val");
    llvm::FunctionCallee store = module_.getOrInsertFunction(
        "eshkol_sequence_slot_store",
        llvm::FunctionType::get(int32Type(), {ptrType(), int64Type(), ptrType()}, false));
    llvm::Value* status = builder_.CreateCall(store, {seq_slot, index, val_slot},
                                              "slot_store_status");
    emitSlotStoreStatusCheck(status, who);
}

void CodegenContext::emitTensorFill(llvm::Value* tensor_ptr, llvm::Value* tagged_value,
                                    const char* who) {
    llvm::Value* val_slot = spillTaggedToEntrySlot(tagged_value, "tfill_val");
    llvm::FunctionCallee fill = module_.getOrInsertFunction(
        "eshkol_tensor_fill_slots",
        llvm::FunctionType::get(int32Type(), {ptrType(), ptrType()}, false));
    emitSlotStoreStatusCheck(builder_.CreateCall(fill, {tensor_ptr, val_slot}, "tfill_status"), who);
}

llvm::Value* CodegenContext::emitDtypeHasTaggedSlots(llvm::Value* dtype) {
    auto is = [&](uint64_t code) {
        return builder_.CreateICmpEQ(dtype, llvm::ConstantInt::get(int64Type(), code));
    };
    return builder_.CreateOr(
        builder_.CreateOr(is(ESHKOL_TENSOR_DTYPE_DUAL), is(ESHKOL_TENSOR_DTYPE_BOXED)),
        is(ESHKOL_TENSOR_DTYPE_EXACT), "dtype_tagged_slots");
}

llvm::Value* CodegenContext::emitDtypeIsTaggedNumeric(llvm::Value* dtype) {
    auto is = [&](uint64_t code) {
        return builder_.CreateICmpEQ(dtype, llvm::ConstantInt::get(int64Type(), code));
    };
    return builder_.CreateOr(is(ESHKOL_TENSOR_DTYPE_DUAL), is(ESHKOL_TENSOR_DTYPE_EXACT),
                             "dtype_tagged_numeric");
}

llvm::Value* CodegenContext::emitTensorHasTaggedSlots(llvm::Value* tensor_ptr) {
    return emitDtypeHasTaggedSlots(builder_.CreateLoad(int64Type(),
        builder_.CreateStructGEP(tensorType(), tensor_ptr, 4), "tensor_dtype"));
}

llvm::Value* CodegenContext::emitTensorIsTaggedNumeric(llvm::Value* tensor_ptr) {
    return emitDtypeIsTaggedNumeric(builder_.CreateLoad(int64Type(),
        builder_.CreateStructGEP(tensorType(), tensor_ptr, 4), "tensor_dtype"));
}

void CodegenContext::emitTensorSlotStore(llvm::Value* tensor_ptr, llvm::Value* index,
                                         llvm::Value* tagged_value, const char* who,
                                         bool promote_on_non_numeric) {
    llvm::Function* fn = builder_.GetInsertBlock()->getParent();
    llvm::BasicBlock* inline_bb = llvm::BasicBlock::Create(context_, "tslot_inline", fn);
    llvm::BasicBlock* runtime_bb = llvm::BasicBlock::Create(context_, "tslot_runtime", fn);
    llvm::BasicBlock* done_bb = llvm::BasicBlock::Create(context_, "tslot_done", fn);

    // Proven representation: a DOUBLE going into an f64 slot. Only the exact
    // DOUBLE type byte qualifies; every other spelling of a number is decided
    // by the runtime encoder, which applies the full base-type rule.
    llvm::Value* type_byte = builder_.CreateExtractValue(tagged_value, {0});
    llvm::Value* is_double = builder_.CreateICmpEQ(
        type_byte, llvm::ConstantInt::get(int8Type(), ESHKOL_VALUE_DOUBLE));
    llvm::Value* dtype = builder_.CreateLoad(int64Type(),
        builder_.CreateStructGEP(tensorType(), tensor_ptr, 4), "tslot_dtype");
    llvm::Value* is_f64 = builder_.CreateICmpEQ(dtype,
        llvm::ConstantInt::get(int64Type(), ESHKOL_TENSOR_DTYPE_F64));
    builder_.CreateCondBr(builder_.CreateAnd(is_double, is_f64), inline_bb, runtime_bb);

    builder_.SetInsertPoint(inline_bb);
    llvm::Value* elements = builder_.CreateLoad(ptrType(),
        builder_.CreateStructGEP(tensorType(), tensor_ptr, 2), "tslot_elements");
    llvm::Value* payload = builder_.CreateExtractValue(tagged_value, {4});
    builder_.CreateStore(payload, builder_.CreateGEP(int64Type(), elements, index));
    builder_.CreateBr(done_bb);

    builder_.SetInsertPoint(runtime_bb);
    llvm::Value* val_slot = spillTaggedToEntrySlot(tagged_value, "tslot_val");
    // The vector API promotes the carrier for a value it cannot hold; the
    // tensor API keeps the carrier numeric and refuses (ADR-0020).
    llvm::FunctionCallee store = module_.getOrInsertFunction(
        promote_on_non_numeric ? "eshkol_vector_slot_store" : "eshkol_tensor_slot_store",
        llvm::FunctionType::get(int32Type(), {ptrType(), int64Type(), ptrType()}, false));
    llvm::Value* status = builder_.CreateCall(store, {tensor_ptr, index, val_slot},
                                              "tslot_status");
    emitSlotStoreStatusCheck(status, who);
    builder_.CreateBr(done_bb);

    builder_.SetInsertPoint(done_bb);
}

void CodegenContext::emitSequenceFill(llvm::Value* sequence_tagged,
                                      llvm::Value* tagged_value, const char* who) {
    llvm::Value* seq_slot = spillTaggedToEntrySlot(sequence_tagged, "slot_fill_seq");
    llvm::Value* val_slot = spillTaggedToEntrySlot(tagged_value, "slot_fill_val");
    llvm::FunctionCallee fill = module_.getOrInsertFunction(
        "eshkol_sequence_fill",
        llvm::FunctionType::get(int32Type(), {ptrType(), ptrType()}, false));
    llvm::Value* status = builder_.CreateCall(fill, {seq_slot, val_slot},
                                              "slot_fill_status");
    emitSlotStoreStatusCheck(status, who);
}

void CodegenContext::emitConstructorAllocationCheck(llvm::Value* pointer) {
    llvm::Function* fn = builder_.GetInsertBlock()->getParent();
    auto* success = llvm::BasicBlock::Create(context_, "constructor_allocated", fn);
    auto* failure = llvm::BasicBlock::Create(context_, "constructor_failed", fn);
    builder_.CreateCondBr(builder_.CreateIsNotNull(pointer), success, failure);
    builder_.SetInsertPoint(failure);
    auto raise = module_.getOrInsertFunction("eshkol_raise_allocation_failure",
        llvm::FunctionType::get(voidType(), {ptrType(), sizeType()}, false));
    auto* call = builder_.CreateCall(raise, {builder_.CreateGlobalString("object constructor"),
        llvm::ConstantInt::get(sizeType(), 0)});
    call->setDoesNotReturn();
    builder_.CreateUnreachable();
    builder_.SetInsertPoint(success);
}

// === Runtime Guard Failure ===
//
// See the header for the full history: a guard whose diagnostic was conditional
// on lookupFunction("printf")/("exit") compiled to a bare `unreachable`, which
// let LLVM delete the guarding branch outright. These two helpers are the single
// implementation every codegen module uses to close a guard's failure block.

llvm::BasicBlock* CodegenContext::continueAfterNoReturn(const char* name) {
    return eshkol::continueAfterNoReturn(builder_, name);
}

void CodegenContext::emitRaise(const char* message) {
    llvm::Value* msg = builder_.CreateGlobalString(message ? message : "runtime error");
    emitRaiseWithMessagePtr(msg);
}

void CodegenContext::emitRaiseFmt(const char* format, llvm::ArrayRef<llvm::Value*> args) {
    if (args.empty()) {
        emitRaise(format);
        return;
    }

    // Buffer lives in the entry block: a guard can sit inside a loop body, and
    // an alloca there re-adjusts the stack pointer on every iteration.
    constexpr uint64_t kMsgBufSize = 256;
    llvm::Function* fn = builder_.GetInsertBlock()->getParent();
    llvm::IRBuilderBase::InsertPoint saved_ip = builder_.saveIP();
    if (fn && !fn->empty()) {
        llvm::BasicBlock& entry = fn->getEntryBlock();
        builder_.SetInsertPoint(&entry, entry.begin());
    }
    llvm::AllocaInst* buf = builder_.CreateAlloca(
        int8Type(), llvm::ConstantInt::get(int64Type(), kMsgBufSize), "raise_msg_buf");
    builder_.restoreIP(saved_ip);

    llvm::Function* snprintf_fn = funcs_.getSnprintf();
    if (!snprintf_fn) {
        // No snprintf available: still raise, just without the runtime detail.
        emitRaise(format);
        return;
    }

    std::vector<llvm::Value*> call_args;
    call_args.reserve(args.size() + 3);
    call_args.push_back(buf);
    // snprintf's second parameter is size_t, which is i32 on wasm32 and i64 on
    // native 64-bit — take the width from the type system rather than assuming.
    call_args.push_back(llvm::ConstantInt::get(types_.getSizeType(), kMsgBufSize));
    call_args.push_back(builder_.CreateGlobalString(format));
    for (llvm::Value* a : args) call_args.push_back(a);
    builder_.CreateCall(snprintf_fn, call_args);

    emitRaiseWithMessagePtr(buf);
}

void CodegenContext::emitRaiseWithMessagePtr(llvm::Value* message_ptr) {
    llvm::Function* make_exc = module_.getFunction("eshkol_make_exception_with_header");
    if (!make_exc) {
        llvm::FunctionType* make_ty = llvm::FunctionType::get(
            ptrType(), {int32Type(), ptrType()}, false);
        make_exc = llvm::Function::Create(make_ty, llvm::GlobalValue::ExternalLinkage,
                                          "eshkol_make_exception_with_header", &module_);
    }
    llvm::Function* raise_fn = module_.getFunction("eshkol_raise");
    if (!raise_fn) {
        llvm::FunctionType* raise_ty = llvm::FunctionType::get(
            voidType(), {ptrType()}, false);
        raise_fn = llvm::Function::Create(raise_ty, llvm::GlobalValue::ExternalLinkage,
                                          "eshkol_raise", &module_);
        raise_fn->setDoesNotReturn();
    }

    llvm::Value* exc_type = llvm::ConstantInt::get(int32Type(), ESHKOL_EXCEPTION_ERROR);
    llvm::Value* exc = builder_.CreateCall(make_exc, {exc_type, message_ptr});
    builder_.CreateCall(raise_fn, {exc});
    builder_.CreateUnreachable();
}

CodegenContext::CodegenContext(llvm::LLVMContext& llvm_ctx,
                               llvm::Module& llvm_mod,
                               llvm::IRBuilder<>& ir_builder,
                               TypeSystem& type_sys,
                               FunctionCache& func_cache,
                               MemoryCodegen& mem_codegen)
    : context_(llvm_ctx)
    , module_(llvm_mod)
    , builder_(ir_builder)
    , types_(type_sys)
    , funcs_(func_cache)
    , memory_(mem_codegen) {
    // Start with one local scope
    scope_stack_.emplace_back();
}

// === Symbol Table Management ===

void CodegenContext::pushScope() {
    scope_stack_.emplace_back();
}

void CodegenContext::popScope() {
    if (scope_stack_.size() > 1) {
        scope_stack_.pop_back();
    }
}

llvm::Value* CodegenContext::lookupSymbol(const std::string& name) {
    // Search from innermost to outermost local scope
    for (auto it = scope_stack_.rbegin(); it != scope_stack_.rend(); ++it) {
        auto found = it->find(name);
        if (found != it->end()) {
            return found->second;
        }
    }
    // Fall back to global symbols
    auto global_it = global_symbols_.find(name);
    if (global_it != global_symbols_.end()) {
        return global_it->second;
    }
    return nullptr;
}

void CodegenContext::defineSymbol(const std::string& name, llvm::Value* value) {
    if (!scope_stack_.empty()) {
        scope_stack_.back()[name] = value;
    }
}

void CodegenContext::defineGlobalSymbol(const std::string& name, llvm::Value* value) {
    global_symbols_[name] = value;
}

llvm::Value* CodegenContext::lookupGlobalSymbol(const std::string& name) {
    auto it = global_symbols_.find(name);
    return (it != global_symbols_.end()) ? it->second : nullptr;
}

// === Function Table ===

llvm::Function* CodegenContext::lookupFunction(const std::string& name) {
    auto it = function_table_.find(name);
    return (it != function_table_.end()) ? it->second : nullptr;
}

void CodegenContext::defineFunction(const std::string& name, llvm::Function* func) {
    function_table_[name] = func;
}

bool CodegenContext::hasFunction(const std::string& name) const {
    return function_table_.find(name) != function_table_.end();
}

// === Variadic Function Info ===

void CodegenContext::registerVariadicFunction(const std::string& name,
                                              uint64_t fixedParams,
                                              bool isVariadic) {
    variadic_info_[name] = {fixedParams, isVariadic};
}

std::pair<uint64_t, bool> CodegenContext::getVariadicInfo(const std::string& name) const {
    auto it = variadic_info_.find(name);
    return (it != variadic_info_.end()) ? it->second : std::make_pair(static_cast<uint64_t>(0), false);
}

// === String Interning ===

llvm::GlobalVariable* CodegenContext::internString(const std::string& str) {
    // Check if already interned
    auto it = interned_strings_.find(str);
    if (it != interned_strings_.end()) {
        return it->second;
    }

    // Create a new global string
    llvm::Constant* str_constant = llvm::ConstantDataArray::getString(context_, str, true);
    llvm::GlobalVariable* global_str = new llvm::GlobalVariable(
        module_,
        str_constant->getType(),
        true,  // isConstant
        llvm::GlobalValue::PrivateLinkage,
        str_constant,
        ".str"
    );
    global_str->setUnnamedAddr(llvm::GlobalValue::UnnamedAddr::Global);

    interned_strings_[str] = global_str;
    return global_str;
}

llvm::Value* CodegenContext::internCString(const std::string& str) {
    llvm::GlobalVariable* global_str = internString(str);
    return builder_.CreatePointerCast(global_str, llvm::PointerType::get(context_, 0));
}

llvm::GlobalVariable* CodegenContext::lookupInternedString(const std::string& str) {
    auto it = interned_strings_.find(str);
    return (it != interned_strings_.end()) ? it->second : nullptr;
}

llvm::Value* CodegenContext::internStringWithHeader(const std::string& str, uint8_t subtype) {
    // SYMBOL subtype is special: R7RS §6.5 requires every literal (quote sym)
    // to denote the same object across the whole program. A per-module
    // private constant (what the STRING path below produces) gives us a
    // fresh pointer per module, and since each top-level form in the JIT
    // compiles to its own module, `(define x 'foo) (define y 'foo)` ends
    // up with `(eq? x y)` = #f — broken. Route symbol literals through a
    // runtime helper that hashes the name into a process-global intern
    // table, so every module observes the same canonical pointer.
    //
    // The helper eshkol_intern_symbol_lookup lives in introspection.cpp
    // and shares g_interned_symbols with string->symbol / procedure-name /
    // type-of, so all four interning paths converge.
    if (subtype == HEAP_SUBTYPE_SYMBOL) {
        // Name string constant (module-local; LLVM dedups these across the
        // module naturally, so repeated references to the same symbol share
        // a single underlying `.str` global).
        llvm::Value* name_ptr = eshkol::llvm_compat::createGlobalString(builder_, str, ".sym_name");

        // Declare the extern runtime helper.
        llvm::Type* ptr_ty = llvm::PointerType::get(context_, 0);
        llvm::FunctionType* fn_ty = llvm::FunctionType::get(ptr_ty, {ptr_ty}, false);
        llvm::FunctionCallee fn =
            module_.getOrInsertFunction("eshkol_intern_symbol_lookup", fn_ty);

        // Emit the call. Result is the canonical symbol pointer — same
        // representation as the module-local constant the STRING path
        // produces (pointer to char data, with a HEAP_SUBTYPE_SYMBOL header
        // at ptr-8), so all downstream packPtrToTaggedValue / eq? / etc.
        // callers work unchanged.
        return builder_.CreateCall(fn, {name_ptr}, "sym");
    }

    // Check if already interned with header
    std::string key = str + "_hdr_" + std::to_string(subtype);
    auto it = headered_strings_.find(key);
    if (str.find('\0') == std::string::npos && it != headered_strings_.end()) {
        return it->second;
    }

    // A global constant whose payload begins with NUL can be shortened by the
    // object/linker pipeline even when its LLVM type and header retain the
    // full length.  Materialize such literals in the arena instead, writing
    // the complete payload with explicit byte offsets.  This keeps the
    // length-carrying string contract intact for literals as well as runtime
    // strings and avoids any C-string interpretation at this boundary.
    if (subtype == HEAP_SUBTYPE_STRING && str.find('\0') != std::string::npos) {
        llvm::Value* arena = builder_.CreateLoad(ptrType(), globalArena());
        llvm::Value* length = llvm::ConstantInt::get(int64Type(), str.size());
        llvm::Value* result = builder_.CreateCall(
            memory().getArenaAllocateStringWithHeader(), {arena, length},
            "nul_string_literal");

        std::vector<uint8_t> bytes(str.size() + 1, 0);
        std::memcpy(bytes.data(), str.data(), str.size());
        llvm::Constant* bytes_const = llvm::ConstantDataArray::get(context_, bytes);
        auto* bytes_gv = new llvm::GlobalVariable(
            module_, bytes_const->getType(), true,
            llvm::GlobalValue::PrivateLinkage, bytes_const, ".str_nul_bytes");
        bytes_gv->setUnnamedAddr(llvm::GlobalValue::UnnamedAddr::Global);

        llvm::Function* cur_func = builder_.GetInsertBlock()->getParent();
        llvm::BasicBlock* copy_bb = llvm::BasicBlock::Create(context_, "nul_str_copy", cur_func);
        llvm::BasicBlock* done_bb = llvm::BasicBlock::Create(context_, "nul_str_done", cur_func);
        llvm::Value* non_null = builder_.CreateICmpNE(
            result, llvm::ConstantPointerNull::get(ptrType()));
        builder_.CreateCondBr(non_null, copy_bb, done_bb);

        builder_.SetInsertPoint(copy_bb);
        builder_.CreateMemCpy(result, llvm::MaybeAlign(1),
                              bytes_gv, llvm::MaybeAlign(1),
                              str.size() + 1);
        builder_.CreateBr(done_bb);

        builder_.SetInsertPoint(done_bb);
        return result;
    }

    size_t str_len = str.length() + 1;  // Include null terminator

    llvm::ArrayType* str_array_type = llvm::ArrayType::get(int8Type(), str_len);

    // Create the payload from explicit bytes.  ConstantDataArray::getString
    // treats an embedded NUL as the end of C-string text on this LLVM path,
    // leaving the rest of a length-recorded literal undefined.  That made a
    // long NUL-bearing literal have the right header but nondeterministic
    // contents.  The byte-array overload preserves the complete payload.
    std::vector<llvm::Constant*> str_bytes;
    str_bytes.reserve(str_len);
    for (unsigned char byte : str) {
        str_bytes.push_back(llvm::ConstantInt::get(int8Type(), byte));
    }
    str_bytes.push_back(llvm::ConstantInt::get(int8Type(), 0));
    llvm::Constant* str_data = llvm::ConstantArray::get(
        str_array_type, str_bytes);

#if ESHKOL_MEMORY_ABI_ACTIVE == ESHKOL_MEMORY_ABI_V2
    // ABI v2 (32-byte header, 16-byte aligned across both 64-bit native and 32-bit wasm32):
    // {i32 payload_size, i16 layout_id, i8 subtype, i8 flags, i64 object_id, i64 home, i64 aux, [N x i8] data}
    // Use int64Type() (not ptrType()) for `home` so the packed header is always 32 bytes
    // even on wasm32 where ptr is 4 bytes (otherwise static string literals shift by -4 bytes).
    llvm::StructType* headered_str_type = llvm::StructType::get(
        context_,
        {int32Type(), int16Type(), int8Type(), int8Type(),
         int64Type(), int64Type(), int64Type(), str_array_type},
        true  // packed for exact layout
    );
    llvm::Constant* struct_init = llvm::ConstantStruct::get(
        headered_str_type,
        {llvm::ConstantInt::get(int32Type(), (uint32_t)str_len),
         llvm::ConstantInt::get(int16Type(), 0),
         llvm::ConstantInt::get(int8Type(), subtype),
         llvm::ConstantInt::get(int8Type(), 0),
         llvm::ConstantInt::get(int64Type(), 0),
         llvm::ConstantInt::get(int64Type(), 0),
         llvm::ConstantInt::get(int64Type(), 0),
         str_data}
    );
    constexpr uint32_t kDataFieldIdx = 7;
#else
    // ABI v1 (8-byte header):
    // {i8 subtype, i8 flags, i16 ref_count, i32 size, [N x i8] data}
    llvm::StructType* headered_str_type = llvm::StructType::get(
        context_,
        {int8Type(), int8Type(), int16Type(), int32Type(), str_array_type},
        true  // packed for exact layout
    );
    llvm::Constant* subtype_const = llvm::ConstantInt::get(int8Type(), subtype);
    llvm::Constant* flags_const = llvm::ConstantInt::get(int8Type(), 0);
    llvm::Constant* ref_count_const = llvm::ConstantInt::get(int16Type(), 0);
    llvm::Constant* size_const = llvm::ConstantInt::get(int32Type(), (uint32_t)str_len);
    llvm::Constant* struct_init = llvm::ConstantStruct::get(
        headered_str_type,
        {subtype_const, flags_const, ref_count_const, size_const, str_data}
    );
    constexpr uint32_t kDataFieldIdx = 4;
#endif

    // Create global variable
    llvm::GlobalVariable* global_struct = new llvm::GlobalVariable(
        module_,
        headered_str_type,
        true,  // isConstant
        llvm::GlobalValue::PrivateLinkage,
        struct_init,
        ".str_hdr"
    );
#if ESHKOL_MEMORY_ABI_ACTIVE == ESHKOL_MEMORY_ABI_V2
    global_struct->setAlignment(llvm::Align(16));
#endif
    global_struct->setUnnamedAddr(llvm::GlobalValue::UnnamedAddr::Global);

    // GEP to get pointer to string data
    llvm::Constant* zero = llvm::ConstantInt::get(int32Type(), 0);
    llvm::Constant* idx_data = llvm::ConstantInt::get(int32Type(), kDataFieldIdx);
    llvm::Constant* indices[] = {zero, idx_data, zero};
    llvm::Constant* str_ptr = llvm::ConstantExpr::getInBoundsGetElementPtr(
        headered_str_type, global_struct, indices
    );

    headered_strings_[key] = str_ptr;
    return str_ptr;
}

// === Nested Function Captures ===

void CodegenContext::setFunctionCaptures(const std::string& funcName,
                                         const std::vector<std::string>& captures) {
    function_captures_[funcName] = captures;
}

const std::vector<std::string>* CodegenContext::getFunctionCaptures(const std::string& funcName) const {
    auto it = function_captures_.find(funcName);
    return (it != function_captures_.end()) ? &it->second : nullptr;
}

// === Lambda Return Tracking ===

void CodegenContext::setFunctionReturnsLambda(const std::string& funcName,
                                              const std::string& lambdaName) {
    functions_returning_lambda_[funcName] = lambdaName;
}

std::string CodegenContext::getFunctionReturnsLambda(const std::string& funcName) const {
    auto it = functions_returning_lambda_.find(funcName);
    return (it != functions_returning_lambda_.end()) ? it->second : "";
}

} // namespace eshkol

#endif // ESHKOL_LLVM_BACKEND_ENABLED
