/*
 * Copyright (C) tsotchke
 *
 * SPDX-License-Identifier: MIT
 *
 * StringIOCodegen implementation
 *
 * Note: The complex string and I/O implementations remain in llvm_codegen.cpp
 * for now due to dependencies on AST codegen methods. This module provides
 * the basic string creation and printf utilities which are self-contained.
 */

#include <eshkol/backend/string_io_codegen.h>

#ifdef ESHKOL_LLVM_BACKEND_ENABLED

#include <eshkol/logger.h>
#include <eshkol/runtime_exports.h>
#include <llvm/IR/Constants.h>
#include <llvm/IR/GlobalVariable.h>
#include <llvm/IR/Function.h>
#include <vector>

namespace eshkol {

namespace {

// C size_t is i32 for wasm32, while string indexing and allocation lengths
// use Eshkol's canonical i64 representation. Preserve the C ABI at the call
// and widen its unsigned result only when an internal length is needed.
llvm::Value* strlenAsInt64(CodegenContext& ctx, llvm::Function* strlen_func,
                           llvm::Value* str_ptr, const llvm::Twine& name) {
    llvm::Value* size = ctx.builder().CreateCall(strlen_func, {str_ptr});
    if (size->getType() == ctx.int64Type()) return size;
    return ctx.builder().CreateZExt(size, ctx.int64Type(), name);
}

} // namespace

/**
 * @brief Construct the string/IO codegen helper bound to a shared codegen
 *        context and tagged-value helper.
 */
StringIOCodegen::StringIOCodegen(CodegenContext& ctx, TaggedValueCodegen& tagged)
    : ctx_(ctx)
    , tagged_(tagged)
    , printf_func_(nullptr) {
    eshkol_debug("StringIOCodegen initialized");
}

/**
 * @brief Coerce an LLVM value to a raw (untagged) i64.
 *
 * Handles three cases: values already of type i64 are returned unchanged;
 * narrower integer types are sign-extended; and Eshkol tagged-value structs
 * are unpacked at runtime by branching on the type tag so that a DOUBLE
 * tagged value (as produced by, e.g., FFI calls returning i32, see #145) is
 * converted via FPToSI instead of having its bit pattern read verbatim.
 *
 * @param val  Value to coerce (raw integer or tagged_value struct).
 * @param name Name prefix used for generated basic blocks/values.
 * @return An i64 SSA value, or nullptr if val is null.
 */
llvm::Value* StringIOCodegen::ensureRawInt64(llvm::Value* val, const std::string& name) {
    if (!val) return nullptr;

    // If already raw i64, return as-is
    if (val->getType()->isIntegerTy(64)) {
        return val;
    }

    // If it's a tagged_value struct, dispatch on the runtime type tag.
    //
    // Why this matters: FFI extern functions returning i32 are packed as
    // DOUBLE tagged values (llvm_codegen.cpp ~14889 — the rationale being
    // that Scheme doesn't distinguish int from float for `=`).  Doing a
    // raw `extractvalue field 4` on such a tagged value returns the BIT
    // PATTERN of the double, which is e.g. 0x4055000000000000 for 84.0 —
    // wildly out-of-range when used as a substring index.  We have to
    // check the type tag at runtime and, when it's DOUBLE, bitcast back
    // to a double and FPToSI to int64.
    //
    // First-class symptom (#145): `(substring buf 0 n)` where n came
    // from an FFI i32 return raised "substring: bounds out of range"
    // even though `(display n)` printed the correct integer (because
    // display dispatches on the type tag).
    if (val->getType() == ctx_.taggedValueType()) {
        llvm::Type* int64_ty = ctx_.int64Type();
        llvm::Type* int8_ty  = ctx_.int8Type();
        llvm::Function* current_fn = ctx_.builder().GetInsertBlock()->getParent();

        llvm::Value* type_tag = ctx_.builder().CreateExtractValue(val, {0});
        llvm::Value* raw_data = ctx_.builder().CreateExtractValue(val, {4});

        // Mask off flag bits — base type is the low nibble.  Doubles are
        // type 2; pointer-flagged doubles can be 0x12 / 0x42 etc., so
        // compare on the masked tag.
        llvm::Value* base_tag = ctx_.builder().CreateAnd(type_tag,
            llvm::ConstantInt::get(int8_ty, 0x0F));
        llvm::Value* is_double = ctx_.builder().CreateICmpEQ(base_tag,
            llvm::ConstantInt::get(int8_ty, 2 /* ESHKOL_VALUE_DOUBLE */),
            name + "_is_dbl");

        llvm::BasicBlock* dbl_bb   = llvm::BasicBlock::Create(ctx_.context(),
            name + "_dbl", current_fn);
        llvm::BasicBlock* int_bb   = llvm::BasicBlock::Create(ctx_.context(),
            name + "_int", current_fn);
        llvm::BasicBlock* merge_bb = llvm::BasicBlock::Create(ctx_.context(),
            name + "_merge", current_fn);

        ctx_.builder().CreateCondBr(is_double, dbl_bb, int_bb);

        // Double path: bitcast i64 → double → FPToSI → i64.
        ctx_.builder().SetInsertPoint(dbl_bb);
        llvm::Value* as_dbl = ctx_.builder().CreateBitCast(raw_data,
            ctx_.builder().getDoubleTy(), name + "_dbl_bits");
        llvm::Value* dbl_to_int = ctx_.builder().CreateFPToSI(as_dbl, int64_ty,
            name + "_fp2si");
        ctx_.builder().CreateBr(merge_bb);

        // Int path: data field is already an integer (INT64, BOOL, CHAR, ptr).
        ctx_.builder().SetInsertPoint(int_bb);
        ctx_.builder().CreateBr(merge_bb);

        // Merge.
        ctx_.builder().SetInsertPoint(merge_bb);
        llvm::PHINode* phi = ctx_.builder().CreatePHI(int64_ty, 2, name);
        phi->addIncoming(dbl_to_int, dbl_bb);
        phi->addIncoming(raw_data, int_bb);
        return phi;
    }

    // For other integer types, extend to i64
    if (val->getType()->isIntegerTy()) {
        return ctx_.builder().CreateSExt(val, ctx_.int64Type(), name);
    }

    // Fallback: try to extract from tagged value anyway
    eshkol_warn("ensureRawInt64: unexpected type, attempting unpack");
    return tagged_.unpackInt64(val);
}

/**
 * @brief Intern a C string as a global constant and return an opaque pointer
 *        to it (no Eshkol heap header), suitable for passing to printf-style
 *        runtime calls.
 */
llvm::Value* StringIOCodegen::createString(const char* str) {
    if (!str) return nullptr;

    // Use context's string interning
    llvm::GlobalVariable* global_str = ctx_.internString(str);

    // Cast to generic pointer for use with printf, etc.
    return ctx_.builder().CreatePointerCast(
        global_str,
        llvm::PointerType::getUnqual(ctx_.context())
    );
}

/**
 * @brief Intern a C string as a global with an Eshkol heap header
 *        ([header][data] layout) so it can be treated as a HEAP_PTR value.
 * @param str     Null-terminated string contents.
 * @param subtype Heap subtype tag to store in the header (e.g. HEAP_SUBTYPE_STRING).
 * @return Pointer to the string data (header lives at ptr - 8).
 */
llvm::Value* StringIOCodegen::createStringWithHeader(const char* str, uint8_t subtype) {
    if (!str) return nullptr;

    // Use context's string interning with header
    // This creates a global with [header][string] layout
    // Returns pointer to string data (header at ptr-8)
    return ctx_.internStringWithHeader(str, subtype);
}

/**
 * @brief Intern a C string with a heap header and pack it into a tagged
 *        HEAP_PTR value ready to be used as an Eshkol runtime value.
 */
llvm::Value* StringIOCodegen::packString(const char* str) {
    // Use createStringWithHeader to ensure proper header for HEAP_PTR
    llvm::Value* str_ptr = createStringWithHeader(str, HEAP_SUBTYPE_STRING);
    if (!str_ptr) return tagged_.packNull();
    // Pack as HEAP_PTR - header is now at ptr-8
    return tagged_.packPtr(str_ptr, ESHKOL_VALUE_HEAP_PTR);
}

/**
 * @brief Get (declaring and caching if needed) the C library `printf`
 *        function used to implement display/write output.
 */
llvm::Function* StringIOCodegen::getPrintf() {
    if (printf_func_) return printf_func_;

    // Declare printf if not already declared
    printf_func_ = ctx_.module().getFunction("printf");
    if (!printf_func_) {
        llvm::FunctionType* printf_type = llvm::FunctionType::get(
            ctx_.int32Type(),
            {ctx_.ptrType()},
            true  // variadic
        );
        printf_func_ = llvm::Function::Create(
            printf_type,
            llvm::Function::ExternalLinkage,
            "printf",
            &ctx_.module()
        );
    }
    return printf_func_;
}

// Forward declarations for static helpers defined later in this file
static llvm::Value* getStdout(CodegenContext& ctx);
static llvm::Value* getStdin(CodegenContext& ctx);
static llvm::Function* getOrDeclareFputc(CodegenContext& ctx);
static llvm::Function* getOrDeclareFgetc(CodegenContext& ctx);
static llvm::Function* getOrDeclareUngetc(CodegenContext& ctx);
static llvm::Function* getOrDeclareDisplayToPort(CodegenContext& ctx);
static llvm::Value* portFileOrRaise(CodegenContext& ctx, llvm::Value* port_tagged,
                                   uint8_t direction, const char* proc_name);
static llvm::Function* getOrDeclareStdoutStream(CodegenContext& ctx);
static llvm::Function* getOrDeclareStdinStream(CodegenContext& ctx);

/**
 * @brief Codegen for R7RS `(newline)` / `(newline port)`.
 *
 * Writes a single newline character to the given port (or stdout if no port
 * argument is supplied) via `fputc`.
 * @return Packed null tagged value (the R7RS unspecified result).
 */
llvm::Value* StringIOCodegen::newline(const eshkol_operations_t* op) {
    // (newline) or (newline port) — R7RS: optional port argument
    llvm::Value* file_ptr;
    if (op->call_op.num_vars >= 1 && codegen_typed_ast_callback_ && typed_to_tagged_callback_) {
        // Get port argument
        void* port_tv = codegen_typed_ast_callback_(&op->call_op.variables[0], callback_context_);
        if (port_tv) {
            llvm::Value* port_tagged = typed_to_tagged_callback_(port_tv, callback_context_);
            if (port_tagged) {
                file_ptr = portFileOrRaise(ctx_, port_tagged, ESHKOL_PORT_OUTPUT_FLAG, "newline");
            } else {
                file_ptr = getStdout(ctx_);
            }
        } else {
            file_ptr = getStdout(ctx_);
        }
    } else {
        file_ptr = getStdout(ctx_);
    }

    llvm::Function* fputc_func = getOrDeclareFputc(ctx_);
    ctx_.builder().CreateCall(fputc_func, {
        llvm::ConstantInt::get(ctx_.int32Type(), '\n'), file_ptr
    });
    return tagged_.packUnspecified();  // ADR-0024
}

// Note: The following implementations are complex and depend on:
// - codegenAST, codegenTypedAST (AST code generation)
// - Memory allocation for string manipulation
// - Runtime library functions
//
// These implementations remain in llvm_codegen.cpp until those modules are extracted.
// The functions below provide stubs that warn when called.

/**
 * @brief Codegen for R7RS `(string-length s)`.
 *
 * Calls the `eshkol_utf8_strlen` runtime helper to count Unicode codepoints
 * (not bytes) and packs the result as an exact integer.
 */
llvm::Value* StringIOCodegen::stringLength(const eshkol_operations_t* op) {
    if (!codegen_ast_callback_) {
        eshkol_warn("StringIOCodegen::stringLength - callbacks not set");
        return tagged_.packNull();
    }

    if (op->call_op.num_vars != 1) {
        eshkol_arity_error_current("string-length requires exactly 1 argument");
        return nullptr;
    }

    // Generate code for argument
    llvm::Value* arg = codegen_ast_callback_(&op->call_op.variables[0], callback_context_);
    if (!arg) return nullptr;
    tagged_.requireContainer(arg, tagged_.containerBit(HEAP_SUBTYPE_STRING), "string-length", "string");  // SW-221

    // Extract string pointer from tagged value
    llvm::Value* ptr_int = tagged_.unpackInt64(arg);
    llvm::Value* str_ptr = ctx_.builder().CreateIntToPtr(ptr_int, ctx_.ptrType());

    // Get or declare eshkol_utf8_strlen (counts codepoints, not bytes)
    llvm::Function* utf8_strlen_func = ctx_.module().getFunction("eshkol_utf8_strlen");
    if (!utf8_strlen_func) {
        llvm::FunctionType* strlen_type = llvm::FunctionType::get(
            ctx_.int64Type(), {ctx_.ptrType()}, false);
        utf8_strlen_func = llvm::Function::Create(
            strlen_type, llvm::Function::ExternalLinkage, "eshkol_utf8_strlen", &ctx_.module());
    }

    // Call utf8_strlen and pack result
    llvm::Value* len = ctx_.builder().CreateCall(utf8_strlen_func, {str_ptr});
    return tagged_.packInt64(len, true);
}

/**
 * @brief Codegen for `(string-byte-length s)`.
 *
 * Reads the byte count directly from the string's heap header via
 * `eshkol_string_byte_length` (no UTF-8 decoding), unlike `string-length`
 * which counts codepoints.
 */
llvm::Value* StringIOCodegen::stringByteLength(const eshkol_operations_t* op) {
    if (!codegen_ast_callback_) {
        eshkol_warn("StringIOCodegen::stringByteLength - callbacks not set");
        return tagged_.packNull();
    }

    if (op->call_op.num_vars != 1) {
        eshkol_arity_error_current("string-byte-length requires exactly 1 argument");
        return nullptr;
    }

    // Generate code for argument
    llvm::Value* arg = codegen_ast_callback_(&op->call_op.variables[0], callback_context_);
    if (!arg) return nullptr;
    tagged_.requireContainer(arg, tagged_.containerBit(HEAP_SUBTYPE_STRING), "string-byte-length", "string");  // SW-221

    // Extract string pointer from tagged value
    llvm::Value* ptr_int = tagged_.unpackInt64(arg);
    llvm::Value* str_ptr = ctx_.builder().CreateIntToPtr(ptr_int, ctx_.ptrType());

    // Get or declare eshkol_string_byte_length (reads header.size directly,
    // no UTF-8 decoding — this is the BYTE count, not the codepoint count).
    llvm::Function* byte_length_func = ctx_.module().getFunction("eshkol_string_byte_length");
    if (!byte_length_func) {
        llvm::FunctionType* byte_length_type = llvm::FunctionType::get(
            ctx_.int64Type(), {ctx_.ptrType()}, false);
        byte_length_func = llvm::Function::Create(
            byte_length_type, llvm::Function::ExternalLinkage,
            "eshkol_string_byte_length", &ctx_.module());
    }

    // Call eshkol_string_byte_length and pack result
    llvm::Value* len = ctx_.builder().CreateCall(byte_length_func, {str_ptr});
    return tagged_.packInt64(len, true);
}

/**
 * @brief Codegen for R7RS `(string-ref s k)`.
 *
 * Emits a runtime bounds check against the UTF-8 codepoint count (raising an
 * `eshkol_raise` exception on out-of-range index), then fetches the
 * codepoint at index `k` via `eshkol_utf8_ref` and packs it as a CHAR value.
 */
llvm::Value* StringIOCodegen::stringRef(const eshkol_operations_t* op) {
    if (!codegen_ast_callback_ || !codegen_typed_ast_callback_) {
        eshkol_warn("StringIOCodegen::stringRef - callbacks not set");
        return tagged_.packNull();
    }

    if (op->call_op.num_vars != 2) {
        eshkol_arity_error_current("string-ref requires exactly 2 arguments");
        return nullptr;
    }

    // Get string argument
    llvm::Value* str_arg = codegen_ast_callback_(&op->call_op.variables[0], callback_context_);
    if (!str_arg) return nullptr;
    tagged_.requireContainer(str_arg, tagged_.containerBit(HEAP_SUBTYPE_STRING), "string-ref", "string");  // SW-221

    // Get index via typed AST
    void* idx_tv_ptr = codegen_typed_ast_callback_(&op->call_op.variables[1], callback_context_);
    if (!idx_tv_ptr) return nullptr;

    // Extract the LLVM value from TypedValue - first field is llvm_value
    llvm::Value* idx_raw = *reinterpret_cast<llvm::Value**>(idx_tv_ptr);
    if (!idx_raw) return nullptr;

    // CRITICAL: Ensure index is raw i64, not tagged_value struct
    // GEP indices must be integers - if we have a tagged_value from a variable,
    // we need to extract the actual integer value
    llvm::Value* idx = ensureRawInt64(idx_raw, "string_ref_idx");
    if (!idx) return nullptr;

    // Extract string pointer
    llvm::Value* ptr_int = tagged_.unpackInt64(str_arg);
    llvm::Value* str_ptr = ctx_.builder().CreateIntToPtr(ptr_int, ctx_.ptrType());

    // Single-pass UTF-8 lookup + bounds validation: eshkol_utf8_ref returns
    // the decoded codepoint (>= 0) on success or -1 when idx < 0 or out of bounds.
    llvm::Function* utf8_ref_func = ctx_.module().getFunction("eshkol_utf8_ref");
    if (!utf8_ref_func) {
        llvm::FunctionType* ref_type = llvm::FunctionType::get(
            ctx_.int64Type(), {ctx_.ptrType(), ctx_.int64Type()}, false);
        utf8_ref_func = llvm::Function::Create(
            ref_type, llvm::Function::ExternalLinkage, "eshkol_utf8_ref", &ctx_.module());
    }
    llvm::Value* codepoint = ctx_.builder().CreateCall(utf8_ref_func, {str_ptr, idx});
    llvm::Value* out_of_bounds = ctx_.builder().CreateICmpSLT(
        codepoint, llvm::ConstantInt::get(ctx_.int64Type(), 0));

    llvm::Function* current_func = ctx_.builder().GetInsertBlock()->getParent();
    llvm::BasicBlock* bounds_ok = llvm::BasicBlock::Create(ctx_.context(), "sref_ok", current_func);
    llvm::BasicBlock* bounds_fail = llvm::BasicBlock::Create(ctx_.context(), "sref_fail", current_func);
    ctx_.builder().CreateCondBr(out_of_bounds, bounds_fail, bounds_ok);

    // Bounds check failure: emit runtime error
    ctx_.builder().SetInsertPoint(bounds_fail);
    {
        llvm::Function* raise_func = ctx_.module().getFunction("eshkol_raise");
        if (!raise_func) {
            llvm::FunctionType* raise_type = llvm::FunctionType::get(
                ctx_.builder().getVoidTy(), {ctx_.ptrType()}, false);
            raise_func = llvm::Function::Create(raise_type, llvm::Function::ExternalLinkage,
                "eshkol_raise", &ctx_.module());
            raise_func->setDoesNotReturn();
        }
        llvm::Function* make_exc_func = ctx_.module().getFunction("eshkol_make_exception_with_header");
        if (!make_exc_func) {
            llvm::FunctionType* make_type = llvm::FunctionType::get(ctx_.ptrType(),
                {ctx_.builder().getInt32Ty(), ctx_.ptrType()}, false);
            make_exc_func = llvm::Function::Create(make_type, llvm::Function::ExternalLinkage,
                "eshkol_make_exception_with_header", &ctx_.module());
        }
        llvm::Value* err_msg = ctx_.builder().CreateGlobalString(
            "string-ref: index out of bounds");
        llvm::Value* exc_type = llvm::ConstantInt::get(ctx_.builder().getInt32Ty(), ESHKOL_EXCEPTION_ERROR);
        llvm::Value* exception = ctx_.builder().CreateCall(make_exc_func, {exc_type, err_msg});
        ctx_.builder().CreateCall(raise_func, {exception});
        ctx_.builder().CreateUnreachable();
    }

    // Bounds OK: pack validated Unicode codepoint as CHAR
    ctx_.builder().SetInsertPoint(bounds_ok);
    return tagged_.packChar(codepoint);
}

/**
 * @brief Codegen for R7RS `(string-append s1 s2 ...)`.
 *
 * Computes each argument's header-based byte length (not a NUL-terminated
 * strlen, so embedded NUL bytes are preserved), allocates a single new
 * string with the summed length, memcpy's each argument into place, and
 * appends an explicit NUL terminator for C-string interop.
 */
llvm::Value* StringIOCodegen::stringAppend(const eshkol_operations_t* op) {
    if (!codegen_ast_callback_) {
        eshkol_warn("StringIOCodegen::stringAppend - callbacks not set");
        return tagged_.packNull();
    }

    if (op->call_op.num_vars < 1) {
        eshkol_warn("string-append requires at least 1 argument");
        return nullptr;
    }

    // Use eshkol_string_byte_length (header-based) + memcpy instead of
    // strlen + strcpy/strcat.  Plain strlen stops at the first NUL byte,
    // so `(string-append "echo" (string #\nul) "evil")` was truncating
    // to "echo" (the middle NUL string was reported as length 0 and
    // strcat copied nothing, which also dropped the trailing "evil").
    // Honoring embedded NULs is a hard requirement for binary-data /
    // bytestring callers — agent's tools.bash-security NUL validation
    // and similar relied on this.
    llvm::Function* byte_len_func = ctx_.module().getFunction("eshkol_string_byte_length");
    if (!byte_len_func) {
        llvm::FunctionType* byte_len_ty = llvm::FunctionType::get(
            ctx_.int64Type(), {ctx_.ptrType()}, false);
        byte_len_func = llvm::Function::Create(byte_len_ty,
            llvm::Function::ExternalLinkage,
            "eshkol_string_byte_length", &ctx_.module());
    }
    llvm::Function* memcpy_func = ctx_.funcs().getMemcpy();

    // Calculate total byte length using header sizes (no NUL truncation).
    // arena_allocate_string_with_header reserves len+1 internally for the
    // NUL terminator AND stamps the object header's size field with `len`.
    // Passing sum-of-byte-lengths makes string-length(result) return the
    // true byte count.
    std::vector<llvm::Value*> str_ptrs;
    std::vector<llvm::Value*> str_lens;
    llvm::Value* total_len = llvm::ConstantInt::get(ctx_.int64Type(), 0);

    for (uint64_t i = 0; i < op->call_op.num_vars; i++) {
        llvm::Value* arg = codegen_ast_callback_(&op->call_op.variables[i], callback_context_);
        if (!arg) return nullptr;

        // Extract string pointer from tagged value
        llvm::Value* ptr_int = tagged_.unpackInt64(arg);
        llvm::Value* str_ptr = ctx_.builder().CreateIntToPtr(ptr_int, ctx_.ptrType());
        str_ptrs.push_back(str_ptr);

        // Header-aware byte length
        llvm::Value* len = ctx_.builder().CreateCall(byte_len_func, {str_ptr});
        str_lens.push_back(len);
        total_len = ctx_.builder().CreateAdd(total_len, len);
    }

    // Allocate new string with header using arena_allocate_string_with_header
    llvm::Value* arena_ptr = ctx_.currentArena();
    llvm::Value* new_str = ctx_.builder().CreateCall(
        ctx_.memory().getArenaAllocateStringWithHeader(), {arena_ptr, total_len});

    // memcpy each input into the right offset.  The new_str header was
    // stamped with size = total_len + 1, so eshkol_string_byte_length and
    // string-length will both report total_len.  We then explicitly NUL-
    // terminate at offset total_len so C-string consumers (printf, libc
    // FFI, etc.) still see a clean boundary — arena_allocate_string_with_
    // header only zeroes byte 0, the rest of the payload is uninitialised
    // until we memcpy into it.
    llvm::Value* cursor = llvm::ConstantInt::get(ctx_.int64Type(), 0);
    for (size_t i = 0; i < str_ptrs.size(); i++) {
        llvm::Value* dest = ctx_.builder().CreateGEP(
            ctx_.int8Type(), new_str, cursor);
        ctx_.builder().CreateCall(memcpy_func, {dest, str_ptrs[i], str_lens[i]});
        cursor = ctx_.builder().CreateAdd(cursor, str_lens[i]);
    }
    // Explicit NUL terminator at offset total_len.
    llvm::Value* term_ptr = ctx_.builder().CreateGEP(
        ctx_.int8Type(), new_str, total_len);
    ctx_.builder().CreateStore(
        llvm::ConstantInt::get(ctx_.int8Type(), 0), term_ptr);

    return tagged_.packHeapPtr(new_str);
}

/**
 * @brief Codegen for R7RS `(substring string start [end])`.
 *
 * Accepts both the 2-argument form (end defaults to the string length) and
 * the 3-argument form; validates argument count and delegates the actual
 * slicing to substringImpl().
 */
llvm::Value* StringIOCodegen::substring(const eshkol_operations_t* op) {
    if (!codegen_ast_callback_ || !codegen_typed_ast_callback_) {
        eshkol_warn("StringIOCodegen::substring - callbacks not set");
        return tagged_.packNull();
    }

    // R7RS: (substring string start [end]).  The 2-arg form defaults end
    // to the string length.  Previously only 3 args were accepted; the
    // 2-arg form warned and returned null, which surfaced as () and
    // silently corrupted callers (Noesis ESH-0180).
    const uint32_t nargs = op->call_op.num_vars;
    if (nargs < 2) {
        // UNDER the documented minimum: the canonical sentence, rendered from
        // the shared formatter so it is byte-identical to the one the bytecode
        // VM's compiler prints for the same call — and quoting the MINIMUM (2),
        // not the opcode's three operands. This is the wording the P8 axis-3
        // ratchet compares; see inc/eshkol/core/arity_contract.h.
        eshkol_arity_error_named("substring", 2, (long long)nargs);
        return nullptr;
    }
    if (nargs > 3) {
        // Over the maximum. The guard has something more specific to say than
        // the canonical sentence, so it says it and eshkol_arity_error_current()
        // prepends the class marker centrally.
        eshkol_arity_error_current(
            "substring requires 2 or 3 arguments: (substring string start [end])");
        return nullptr;
    }

    // Get string argument
    llvm::Value* str_arg = codegen_ast_callback_(&op->call_op.variables[0], callback_context_);
    if (!str_arg) return nullptr;

    // Start index (required) via typed AST
    void* start_tv_ptr = codegen_typed_ast_callback_(&op->call_op.variables[1], callback_context_);
    if (!start_tv_ptr) return nullptr;
    llvm::Value* start_raw = *reinterpret_cast<llvm::Value**>(start_tv_ptr);
    if (!start_raw) return nullptr;
    // CRITICAL: Ensure indices are raw i64, not tagged_value struct
    // (GEP, sub, memcpy size all require raw integers)
    llvm::Value* start = ensureRawInt64(start_raw, "substring_start");
    if (!start) return nullptr;

    // End index (optional).  end==nullptr tells substringImpl to default
    // to the string's codepoint length (the 2-arg R7RS form).
    llvm::Value* end = nullptr;
    if (nargs == 3) {
        void* end_tv_ptr = codegen_typed_ast_callback_(&op->call_op.variables[2], callback_context_);
        if (!end_tv_ptr) return nullptr;
        llvm::Value* end_raw = *reinterpret_cast<llvm::Value**>(end_tv_ptr);
        if (!end_raw) return nullptr;
        end = ensureRawInt64(end_raw, "substring_end");
        if (!end) return nullptr;
    }

    // Extract string pointer from tagged value
    llvm::Value* ptr_int = tagged_.unpackInt64(str_arg);
    llvm::Value* str_ptr = ctx_.builder().CreateIntToPtr(ptr_int, ctx_.ptrType());

    return substringImpl(str_ptr, start, end);
}

// Shared substring/string-copy core.  start==nullptr defaults to 0 and
// end==nullptr defaults to the string's codepoint length.
llvm::Value* StringIOCodegen::substringImpl(llvm::Value* str_ptr,
                                            llvm::Value* start,
                                            llvm::Value* end) {
    // Get string length for upper bound check.
    //
    // Use eshkol_utf8_strlen — codepoint count via the string's header
    // (size field), falling back to strlen if no header.  Plain strlen
    // is wrong here for two reasons:
    //   1. Strings with embedded NULs (FFI buffers from `make-string n
    //      #\nul` then a C side that `recv()`s into them) have a header
    //      length larger than what strlen sees, so substring on the
    //      filled portion fails its end <= length check.  Manifested
    //      first as the agent.http_server accept wrapper crashing on
    //      well-formed HTTP requests (#145).
    //   2. For multi-byte UTF-8 the codepoint indices we accept here
    //      are smaller than the byte count strlen returns, so the
    //      strlen-based upper bound was loose anyway — codepoint count
    //      is the correct semantic.
    llvm::Function* utf8_strlen_func = ctx_.module().getFunction("eshkol_utf8_strlen");
    if (!utf8_strlen_func) {
        llvm::FunctionType* utf8_strlen_type = llvm::FunctionType::get(
            ctx_.int64Type(), {ctx_.ptrType()}, false);
        utf8_strlen_func = llvm::Function::Create(
            utf8_strlen_type, llvm::Function::ExternalLinkage,
            "eshkol_utf8_strlen", &ctx_.module());
    }
    llvm::Value* str_len = ctx_.builder().CreateCall(utf8_strlen_func, {str_ptr}, "str_len");

    // Default missing bounds (string-copy 1- and 2-arg forms).
    if (!start) start = llvm::ConstantInt::get(ctx_.int64Type(), 0);
    if (!end)   end = str_len;

    // Bounds validation: start >= 0, end >= start, end <= string_length
    llvm::Value* start_negative = ctx_.builder().CreateICmpSLT(start,
        llvm::ConstantInt::get(ctx_.int64Type(), 0));
    llvm::Value* end_less_than_start = ctx_.builder().CreateICmpSLT(end, start);
    llvm::Value* end_exceeds_length = ctx_.builder().CreateICmpSGT(end, str_len);
    llvm::Value* invalid_bounds = ctx_.builder().CreateOr(start_negative,
        ctx_.builder().CreateOr(end_less_than_start, end_exceeds_length));

    llvm::Function* current_func = ctx_.builder().GetInsertBlock()->getParent();
    llvm::BasicBlock* substr_ok = llvm::BasicBlock::Create(ctx_.context(), "substr_ok", current_func);
    llvm::BasicBlock* substr_fail = llvm::BasicBlock::Create(ctx_.context(), "substr_fail", current_func);
    ctx_.builder().CreateCondBr(invalid_bounds, substr_fail, substr_ok);

    // Bounds check failure: raise error
    ctx_.builder().SetInsertPoint(substr_fail);
    {
        llvm::Function* raise_func = ctx_.module().getFunction("eshkol_raise");
        if (!raise_func) {
            llvm::FunctionType* raise_type = llvm::FunctionType::get(
                ctx_.builder().getVoidTy(), {ctx_.ptrType()}, false);
            raise_func = llvm::Function::Create(raise_type, llvm::Function::ExternalLinkage,
                "eshkol_raise", &ctx_.module());
            raise_func->setDoesNotReturn();
        }
        llvm::Function* make_exc_func = ctx_.module().getFunction("eshkol_make_exception_with_header");
        if (!make_exc_func) {
            llvm::FunctionType* make_type = llvm::FunctionType::get(ctx_.ptrType(),
                {ctx_.builder().getInt32Ty(), ctx_.ptrType()}, false);
            make_exc_func = llvm::Function::Create(make_type, llvm::Function::ExternalLinkage,
                "eshkol_make_exception_with_header", &ctx_.module());
        }
        llvm::Value* err_msg = ctx_.builder().CreateGlobalString(
            "substring: bounds out of range "
            "(start < 0, end < start, or end > string-length)");
        llvm::Value* exc_type = llvm::ConstantInt::get(ctx_.builder().getInt32Ty(), ESHKOL_EXCEPTION_ERROR);
        llvm::Value* exception = ctx_.builder().CreateCall(make_exc_func, {exc_type, err_msg});
        ctx_.builder().CreateCall(raise_func, {exception});
        ctx_.builder().CreateUnreachable();
    }

    // Bounds OK: proceed with UTF-8 aware substring
    ctx_.builder().SetInsertPoint(substr_ok);

    // Use UTF-8 runtime helper for codepoint-based substring
    llvm::Value* arena_ptr = ctx_.currentArena();
    llvm::Function* utf8_substr_func = ctx_.module().getFunction("eshkol_utf8_substring");
    if (!utf8_substr_func) {
        llvm::FunctionType* substr_type = llvm::FunctionType::get(
            ctx_.ptrType(), {ctx_.ptrType(), ctx_.int64Type(), ctx_.int64Type(), ctx_.ptrType()}, false);
        utf8_substr_func = llvm::Function::Create(
            substr_type, llvm::Function::ExternalLinkage, "eshkol_utf8_substring", &ctx_.module());
    }
    llvm::Value* new_str = ctx_.builder().CreateCall(utf8_substr_func, {str_ptr, start, end, arena_ptr});

    return tagged_.packHeapPtr(new_str);
}

// R7RS (string-copy s [start [end]]).  Unlike substring, the start/end
// bounds are optional: 1-arg copies the whole string, 2-arg copies from
// start to the end.  Previously (string-copy s) was delegated to
// substring, which required exactly 3 args and returned () with a
// spurious warning.
llvm::Value* StringIOCodegen::stringCopy(const eshkol_operations_t* op) {
    if (!codegen_ast_callback_ || !codegen_typed_ast_callback_) {
        eshkol_warn("StringIOCodegen::stringCopy - callbacks not set");
        return tagged_.packNull();
    }

    if (op->call_op.num_vars < 1 || op->call_op.num_vars > 3) {
        eshkol_warn("string-copy requires 1 to 3 arguments");
        return nullptr;
    }

    // Source string
    llvm::Value* str_arg = codegen_ast_callback_(&op->call_op.variables[0], callback_context_);
    if (!str_arg) return nullptr;
    llvm::Value* ptr_int = tagged_.unpackInt64(str_arg);
    llvm::Value* str_ptr = ctx_.builder().CreateIntToPtr(ptr_int, ctx_.ptrType());

    // Optional start (nullptr => default 0 inside substringImpl)
    llvm::Value* start = nullptr;
    if (op->call_op.num_vars >= 2) {
        void* start_tv_ptr = codegen_typed_ast_callback_(&op->call_op.variables[1], callback_context_);
        if (!start_tv_ptr) return nullptr;
        llvm::Value* start_raw = *reinterpret_cast<llvm::Value**>(start_tv_ptr);
        if (!start_raw) return nullptr;
        start = ensureRawInt64(start_raw, "string_copy_start");
        if (!start) return nullptr;
    }

    // Optional end (nullptr => default string length inside substringImpl)
    llvm::Value* end = nullptr;
    if (op->call_op.num_vars >= 3) {
        void* end_tv_ptr = codegen_typed_ast_callback_(&op->call_op.variables[2], callback_context_);
        if (!end_tv_ptr) return nullptr;
        llvm::Value* end_raw = *reinterpret_cast<llvm::Value**>(end_tv_ptr);
        if (!end_raw) return nullptr;
        end = ensureRawInt64(end_raw, "string_copy_end");
        if (!end) return nullptr;
    }

    return substringImpl(str_ptr, start, end);
}

/**
 * @brief Codegen for R7RS string comparison predicates
 *        (`string=?`/`string<?`/`string>?`/`string<=?`/`string>=?`).
 *
 * Calls libc `strcmp` and maps the sign of the result to the requested
 * comparison via @p cmp_type (one of "eq"/"lt"/"gt"/"le"/"ge").
 */
llvm::Value* StringIOCodegen::stringCompare(const eshkol_operations_t* op, const std::string& cmp_type) {
    if (!codegen_ast_callback_) {
        eshkol_warn("StringIOCodegen::stringCompare - callbacks not set");
        return tagged_.packNull();
    }

    if (op->call_op.num_vars != 2) {
        eshkol_arity_error_current("String comparison requires exactly 2 arguments");
        return nullptr;
    }

    // Get string arguments
    llvm::Value* str1_arg = codegen_ast_callback_(&op->call_op.variables[0], callback_context_);
    llvm::Value* str2_arg = codegen_ast_callback_(&op->call_op.variables[1], callback_context_);
    if (!str1_arg || !str2_arg) return nullptr;

    // Extract string pointers from tagged values
    llvm::Value* ptr1_int = tagged_.unpackInt64(str1_arg);
    llvm::Value* str1_ptr = ctx_.builder().CreateIntToPtr(ptr1_int, ctx_.ptrType());
    llvm::Value* ptr2_int = tagged_.unpackInt64(str2_arg);
    llvm::Value* str2_ptr = ctx_.builder().CreateIntToPtr(ptr2_int, ctx_.ptrType());

    // Get strcmp function
    llvm::Function* strcmp_func = ctx_.funcs().getStrcmp();

    // Call strcmp
    llvm::Value* cmp_result = ctx_.builder().CreateCall(strcmp_func, {str1_ptr, str2_ptr});
    llvm::Value* zero = llvm::ConstantInt::get(ctx_.int32Type(), 0);
    llvm::Value* result;

    if (cmp_type == "eq") {
        result = ctx_.builder().CreateICmpEQ(cmp_result, zero);
    } else if (cmp_type == "lt") {
        result = ctx_.builder().CreateICmpSLT(cmp_result, zero);
    } else if (cmp_type == "gt") {
        result = ctx_.builder().CreateICmpSGT(cmp_result, zero);
    } else if (cmp_type == "le") {
        result = ctx_.builder().CreateICmpSLE(cmp_result, zero);
    } else if (cmp_type == "ge") {
        result = ctx_.builder().CreateICmpSGE(cmp_result, zero);
    } else {
        result = llvm::ConstantInt::getFalse(ctx_.context());
    }

    return tagged_.packBool(result);
}

/**
 * @brief Codegen for R7RS case-insensitive string comparison predicates
 *        (`string-ci=?` etc.), analogous to stringCompare() but using
 *        `strcasecmp`.
 */
llvm::Value* StringIOCodegen::stringCiCompare(const eshkol_operations_t* op, const std::string& cmp_type) {
    if (!codegen_ast_callback_) {
        eshkol_warn("StringIOCodegen::stringCiCompare - callbacks not set");
        return tagged_.packNull();
    }

    if (op->call_op.num_vars != 2) {
        eshkol_arity_error_current("Case-insensitive string comparison requires exactly 2 arguments");
        return nullptr;
    }

    // Get string arguments
    llvm::Value* str1_arg = codegen_ast_callback_(&op->call_op.variables[0], callback_context_);
    llvm::Value* str2_arg = codegen_ast_callback_(&op->call_op.variables[1], callback_context_);
    if (!str1_arg || !str2_arg) return nullptr;

    // Extract string pointers from tagged values
    llvm::Value* ptr1_int = tagged_.unpackInt64(str1_arg);
    llvm::Value* str1_ptr = ctx_.builder().CreateIntToPtr(ptr1_int, ctx_.ptrType());
    llvm::Value* ptr2_int = tagged_.unpackInt64(str2_arg);
    llvm::Value* str2_ptr = ctx_.builder().CreateIntToPtr(ptr2_int, ctx_.ptrType());

    // Compare explicit UTF-8 byte spans through the pinned Unicode 16.0.0
    // case-fold table.  libc strcasecmp is locale-dependent and byte-based,
    // so it cannot implement R7RS string-ci semantics.
    llvm::Function* byte_len_func = ctx_.module().getFunction("eshkol_string_byte_length");
    if (!byte_len_func) {
        llvm::FunctionType* ft = llvm::FunctionType::get(
            ctx_.int64Type(), {ctx_.ptrType()}, false);
        byte_len_func = llvm::Function::Create(ft, llvm::Function::ExternalLinkage,
                                                "eshkol_string_byte_length", &ctx_.module());
    }
    llvm::Value* len1 = ctx_.builder().CreateCall(byte_len_func, {str1_ptr});
    llvm::Value* len2 = ctx_.builder().CreateCall(byte_len_func, {str2_ptr});
    llvm::FunctionType* cmp_ft = llvm::FunctionType::get(
        ctx_.int32Type(), {ctx_.ptrType(), ctx_.int64Type(),
                           ctx_.ptrType(), ctx_.int64Type()}, false);
    llvm::FunctionCallee cmp_fn = ctx_.module().getOrInsertFunction(
        "eshkol_utf8_casefold_compare", cmp_ft);
    llvm::Value* cmp_result = ctx_.builder().CreateCall(
        cmp_fn, {str1_ptr, len1, str2_ptr, len2});
    llvm::Value* zero = llvm::ConstantInt::get(ctx_.int32Type(), 0);
    llvm::Value* result;

    if (cmp_type == "eq") {
        result = ctx_.builder().CreateICmpEQ(cmp_result, zero);
    } else if (cmp_type == "lt") {
        result = ctx_.builder().CreateICmpSLT(cmp_result, zero);
    } else if (cmp_type == "gt") {
        result = ctx_.builder().CreateICmpSGT(cmp_result, zero);
    } else if (cmp_type == "le") {
        result = ctx_.builder().CreateICmpSLE(cmp_result, zero);
    } else if (cmp_type == "ge") {
        result = ctx_.builder().CreateICmpSGE(cmp_result, zero);
    } else {
        result = llvm::ConstantInt::getFalse(ctx_.context());
    }

    return tagged_.packBool(result);
}

/**
 * @brief Codegen for R7RS `(string->number string [radix])`.
 *
 * Delegates to the `eshkol_string_to_number_tagged` (1-arg) or
 * `eshkol_string_to_number_radix_tagged` (2-arg) runtime helpers, which parse
 * int64/bignum/double/rational forms and `#`-radix prefixes and write the
 * result into a stack-allocated tagged value that is then loaded and returned.
 */
llvm::Value* StringIOCodegen::stringToNumber(const eshkol_operations_t* op) {
    if (!codegen_ast_callback_) {
        eshkol_warn("StringIOCodegen::stringToNumber - callbacks not set");
        return tagged_.packNull();
    }

    // R7RS 6.2.6: (string->number string [radix]). The optional radix arg
    // selects the base for the 2-arg form.
    if (op->call_op.num_vars < 1 || op->call_op.num_vars > 2) {
        eshkol_warn("string->number requires 1 or 2 arguments");
        return nullptr;
    }

    // Get string argument
    llvm::Value* str_arg = codegen_ast_callback_(&op->call_op.variables[0], callback_context_);
    if (!str_arg) return nullptr;

    // Extract string pointer from tagged value
    llvm::Value* ptr_int = tagged_.unpackInt64(str_arg);
    llvm::Value* str_ptr = ctx_.builder().CreateIntToPtr(ptr_int, ctx_.ptrType());

    llvm::Value* arena_ptr = ctx_.currentArena();
    llvm::Value* result_alloca = ctx_.builder().CreateAlloca(ctx_.taggedValueType());

    if (op->call_op.num_vars == 2) {
        // 2-arg form: pass the radix to the radix-aware runtime parser, which
        // also handles #b/#o/#d/#x prefixes and rationals.
        llvm::Value* radix_arg = codegen_ast_callback_(&op->call_op.variables[1], callback_context_);
        if (!radix_arg) return nullptr;
        llvm::Value* radix_i64 = tagged_.unpackInt64(radix_arg);

        llvm::FunctionType* s2nr_type = llvm::FunctionType::get(ctx_.voidType(),
            {ctx_.ptrType(), ctx_.ptrType(), ctx_.int64Type(), ctx_.ptrType()}, false);
        llvm::FunctionCallee s2nr_fn = ctx_.module().getOrInsertFunction(
            "eshkol_string_to_number_radix_tagged", s2nr_type);
        ctx_.builder().CreateCall(s2nr_fn, {arena_ptr, str_ptr, radix_i64, result_alloca});
        return ctx_.builder().CreateLoad(ctx_.taggedValueType(), result_alloca);
    }

    // 1-arg form: eshkol_string_to_number_tagged(arena, str, result_ptr) handles
    // int64, bignum (for overflow), double, rational, and #-prefix parsing.
    llvm::FunctionType* s2n_type = llvm::FunctionType::get(ctx_.voidType(),
        {ctx_.ptrType(), ctx_.ptrType(), ctx_.ptrType()}, false);
    llvm::FunctionCallee s2n_fn = ctx_.module().getOrInsertFunction("eshkol_string_to_number_tagged", s2n_type);
    ctx_.builder().CreateCall(s2n_fn, {arena_ptr, str_ptr, result_alloca});

    return ctx_.builder().CreateLoad(ctx_.taggedValueType(), result_alloca);
}

// Forward declaration of TypedValue layout for callback access
// Must match the actual TypedValue struct in llvm_codegen.cpp
namespace {
    struct TypedValueLayout {
        llvm::Value* llvm_value;
        eshkol_value_type_t type;
        bool is_exact;
        uint8_t flags;
    };
}

/**
 * @brief Codegen for R7RS `(number->string num [radix])`.
 *
 * The 2-arg form calls `eshkol_number_to_string_radix_raw` directly on the
 * unpacked int64 value. The 1-arg form formats the number in-line via
 * snprintf into a header-allocated buffer, then rewrites the header's size
 * field to the actual formatted length (the buffer is over-allocated so it
 * fits any number).
 */
llvm::Value* StringIOCodegen::numberToString(const eshkol_operations_t* op) {
    if (!codegen_typed_ast_callback_) {
        eshkol_warn("StringIOCodegen::numberToString - callbacks not set");
        return tagged_.packNull();
    }

    if (op->call_op.num_vars < 1 || op->call_op.num_vars > 2) {
        eshkol_warn("number->string requires 1 or 2 arguments");
        return nullptr;
    }

    /* If 2 args, the second is the radix. Extract both as int64 in IR,
     * pass to C runtime that returns string via sret. */
    if (op->call_op.num_vars == 2) {
        llvm::Value* num_arg = codegen_ast_callback_(&op->call_op.variables[0], callback_context_);
        llvm::Value* radix_arg = codegen_ast_callback_(&op->call_op.variables[1], callback_context_);
        if (!num_arg || !radix_arg) return nullptr;

        /* Extract int64 values from tagged values */
        llvm::Value* num_i64 = tagged_.unpackInt64(num_arg);
        llvm::Value* rad_i64 = tagged_.unpackInt64(radix_arg);

        /* Call: ptr eshkol_number_to_string_radix_raw(i64 num, i64 radix, ptr arena) */
        llvm::Module* mod = ctx_.builder().GetInsertBlock()->getParent()->getParent();
        llvm::Function* func = mod->getFunction("eshkol_number_to_string_radix_raw");
        if (!func) {
            llvm::FunctionType* ft = llvm::FunctionType::get(ctx_.ptrType(),
                {ctx_.int64Type(), ctx_.int64Type(), ctx_.ptrType()}, false);
            func = llvm::Function::Create(ft, llvm::Function::ExternalLinkage,
                "eshkol_number_to_string_radix_raw", mod);
        }
        llvm::Value* arena_ptr = ctx_.currentArena();
        llvm::Value* result_ptr = ctx_.builder().CreateCall(func, {num_i64, rad_i64, arena_ptr});
        return tagged_.packHeapPtr(result_ptr);
    }

    // Get typed value via callback
    void* tv_ptr = codegen_typed_ast_callback_(&op->call_op.variables[0], callback_context_);
    if (!tv_ptr) return nullptr;

    // Access TypedValue fields
    auto* tv = reinterpret_cast<TypedValueLayout*>(tv_ptr);
    if (!tv->llvm_value) return nullptr;

    // Allocate buffer for string with header (64 bytes should be enough for any number).
    // Note: header.size is stamped to buf_size+1 at allocation time.  We MUST
    // overwrite it after snprintf to reflect the actual content length —
    // otherwise eshkol_string_byte_length and string-length both report 64
    // and downstream code (string-append memcpy, string-ref bounds, equal?
    // hashing, etc.) reads garbage from the trailing uninitialised payload.
    llvm::Value* buf_size = llvm::ConstantInt::get(ctx_.sizeType(), 64);
    llvm::Value* arena_ptr = ctx_.currentArena();
    llvm::Value* buf = ctx_.builder().CreateCall(
        ctx_.memory().getArenaAllocateStringWithHeader(), {arena_ptr, buf_size});

    // Helper to truncate the string's header.size (uint32_t at buf-8+4) to
    // match snprintf's returned written-byte count.  snprintf returns the
    // number of characters that *would have been written* if the buffer had
    // been infinite, which for our 64-byte numbers is always == actual.
    auto truncate_header = [&](llvm::Value* written_i32) {
        llvm::Value* written_i64 = ctx_.builder().CreateZExt(written_i32,
            ctx_.int64Type(), "n2s_written_i64");
        // header.size = written_i64 + 1 (data_size includes NUL)
        llvm::Value* new_size = ctx_.builder().CreateAdd(written_i64,
            llvm::ConstantInt::get(ctx_.int64Type(), 1));
        llvm::Value* new_size_i32 = ctx_.builder().CreateTrunc(new_size,
            llvm::Type::getInt32Ty(ctx_.context()));
        // header.size offset: -8 (header start) + 4 (subtype:1 + flags:1 + ref_count:2)
        llvm::Value* size_field_ptr = ctx_.builder().CreateGEP(
            ctx_.int8Type(), buf,
            llvm::ConstantInt::get(ctx_.int64Type(), eshkol::CodegenContext::headerFieldOffset(eshkol::CodegenContext::ObjectHeaderField::Size)));
        ctx_.builder().CreateStore(new_size_i32, size_field_ptr);
    };

    // Get snprintf function
    llvm::Function* snprintf_func = ctx_.funcs().getSnprintf();

    // R7RS flonum formatter: int eshkol_format_double(char* buf, size_t n,
    // double v). Emits +inf.0 / -inf.0 / +nan.0 for non-finite flonums and
    // "%g" otherwise — the single source of truth shared with display/write.
    llvm::Module* n2s_mod = ctx_.builder().GetInsertBlock()->getParent()->getParent();
    llvm::Function* format_double_func = n2s_mod->getFunction("eshkol_format_double");
    if (!format_double_func) {
        llvm::FunctionType* fd_ft = llvm::FunctionType::get(
            llvm::Type::getInt32Ty(ctx_.context()),
            {ctx_.ptrType(), ctx_.sizeType(), ctx_.doubleType()}, false);
        format_double_func = llvm::Function::Create(fd_ft,
            llvm::Function::ExternalLinkage, "eshkol_format_double", n2s_mod);
    }

    llvm::Value* raw_val = tv->llvm_value;

    // For tagged values, we need runtime type checking since the value
    // might come from a hash table or other dynamic source
    if (raw_val->getType() == ctx_.taggedValueType()) {
        llvm::Function* current_func = ctx_.builder().GetInsertBlock()->getParent();

        // Get runtime type from tagged value
        // Use getBaseType() to properly handle legacy types (>=32)
        // DO NOT use 0x0F mask - 34 & 0x0F = 2 (DOUBLE) which is WRONG!
        llvm::Value* runtime_type = tagged_.getType(raw_val);
        llvm::Value* base_type = tagged_.getBaseType(runtime_type);
        llvm::Value* is_runtime_double = ctx_.builder().CreateICmpEQ(base_type,
            llvm::ConstantInt::get(ctx_.int8Type(), ESHKOL_VALUE_DOUBLE));
        llvm::Value* is_heap_ptr = ctx_.builder().CreateICmpEQ(base_type,
            llvm::ConstantInt::get(ctx_.int8Type(), ESHKOL_VALUE_HEAP_PTR));

        // Extract raw i64 data
        llvm::Value* data_i64 = tagged_.unpackInt64(raw_val);

        // Create blocks for bignum vs double vs integer formatting
        llvm::BasicBlock* bignum_block = llvm::BasicBlock::Create(ctx_.context(), "n2s_bignum", current_func);
        llvm::BasicBlock* dispatch_block = llvm::BasicBlock::Create(ctx_.context(), "n2s_dispatch", current_func);
        llvm::BasicBlock* double_block = llvm::BasicBlock::Create(ctx_.context(), "n2s_double", current_func);
        llvm::BasicBlock* int_block = llvm::BasicBlock::Create(ctx_.context(), "n2s_int", current_func);
        llvm::BasicBlock* merge_block = llvm::BasicBlock::Create(ctx_.context(), "n2s_merge", current_func);

        ctx_.builder().CreateCondBr(is_heap_ptr, bignum_block, dispatch_block);

        // Heap path: check subtype for rational vs bignum
        ctx_.builder().SetInsertPoint(bignum_block);
        llvm::Value* heap_ptr = ctx_.builder().CreateIntToPtr(data_i64, ctx_.ptrType());
        llvm::Value* header_ptr = ctx_.builder().CreateGEP(ctx_.int8Type(), heap_ptr,
            {llvm::ConstantInt::get(ctx_.int64Type(), eshkol::CodegenContext::headerFieldOffset(eshkol::CodegenContext::ObjectHeaderField::Subtype))});
        llvm::Value* subtype_val = ctx_.builder().CreateLoad(ctx_.int8Type(), header_ptr);
        llvm::Value* is_rational = ctx_.builder().CreateICmpEQ(subtype_val,
            llvm::ConstantInt::get(ctx_.int8Type(), HEAP_SUBTYPE_RATIONAL));
        llvm::BasicBlock* rational_block = llvm::BasicBlock::Create(ctx_.context(), "n2s_rational", current_func);
        llvm::BasicBlock* actual_bignum = llvm::BasicBlock::Create(ctx_.context(), "n2s_actual_bignum", current_func);
        ctx_.builder().CreateCondBr(is_rational, rational_block, actual_bignum);

        // Rational path
        ctx_.builder().SetInsertPoint(rational_block);
        llvm::FunctionType* rat_to_str_type = llvm::FunctionType::get(ctx_.ptrType(),
            {ctx_.ptrType(), ctx_.ptrType()}, false);
        llvm::FunctionCallee rat_to_str_fn = ctx_.module().getOrInsertFunction("eshkol_rational_to_string", rat_to_str_type);
        llvm::Value* rat_buf = ctx_.builder().CreateCall(rat_to_str_fn, {arena_ptr, heap_ptr});
        ctx_.builder().CreateBr(merge_block);
        llvm::BasicBlock* rational_exit = ctx_.builder().GetInsertBlock();

        // Bignum path
        ctx_.builder().SetInsertPoint(actual_bignum);
        llvm::FunctionType* bn_to_str_type = llvm::FunctionType::get(ctx_.ptrType(),
            {ctx_.ptrType(), ctx_.ptrType()}, false);
        llvm::FunctionCallee bn_to_str_fn = ctx_.module().getOrInsertFunction("eshkol_bignum_to_string", bn_to_str_type);
        llvm::Value* bn_buf = ctx_.builder().CreateCall(bn_to_str_fn, {arena_ptr, heap_ptr});
        ctx_.builder().CreateBr(merge_block);
        llvm::BasicBlock* bignum_exit = ctx_.builder().GetInsertBlock();

        // Double vs integer dispatch
        ctx_.builder().SetInsertPoint(dispatch_block);
        ctx_.builder().CreateCondBr(is_runtime_double, double_block, int_block);

        // Format as double
        ctx_.builder().SetInsertPoint(double_block);
        llvm::Value* double_val = ctx_.builder().CreateBitCast(data_i64, ctx_.doubleType());
        llvm::Value* dbl_written = ctx_.builder().CreateCall(
            format_double_func, {buf, buf_size, double_val});
        truncate_header(dbl_written);
        ctx_.builder().CreateBr(merge_block);
        llvm::BasicBlock* double_exit = ctx_.builder().GetInsertBlock();

        // Format as integer
        ctx_.builder().SetInsertPoint(int_block);
        llvm::Value* fmt_int = createString("%lld");
        llvm::Value* int_written = ctx_.builder().CreateCall(
            snprintf_func, {buf, buf_size, fmt_int, data_i64});
        truncate_header(int_written);
        ctx_.builder().CreateBr(merge_block);
        llvm::BasicBlock* int_exit = ctx_.builder().GetInsertBlock();

        // Merge: rational/bignum use own buffer, double/int use pre-allocated buf
        ctx_.builder().SetInsertPoint(merge_block);
        llvm::PHINode* result_buf = ctx_.builder().CreatePHI(ctx_.ptrType(), 4, "n2s_result_buf");
        result_buf->addIncoming(rat_buf, rational_exit);
        result_buf->addIncoming(bn_buf, bignum_exit);
        result_buf->addIncoming(buf, double_exit);
        result_buf->addIncoming(buf, int_exit);
        buf = result_buf;
    } else {
        // Non-tagged value: use static type info
        if (tv->type == ESHKOL_VALUE_DOUBLE || !tv->is_exact) {
            // Format as double
            llvm::Value* double_val = raw_val;
            if (raw_val->getType()->isIntegerTy(64)) {
                double_val = ctx_.builder().CreateBitCast(raw_val, ctx_.doubleType());
            } else if (!raw_val->getType()->isDoubleTy()) {
                double_val = ctx_.builder().CreateSIToFP(raw_val, ctx_.doubleType());
            }
            llvm::Value* written = ctx_.builder().CreateCall(
                format_double_func, {buf, buf_size, double_val});
            truncate_header(written);
        } else {
            // Format as integer
            llvm::Value* int_val = raw_val;
            if (raw_val->getType()->isDoubleTy()) {
                int_val = ctx_.builder().CreateFPToSI(raw_val, ctx_.int64Type());
            } else if (!raw_val->getType()->isIntegerTy(64)) {
                int_val = ctx_.builder().CreateSExt(raw_val, ctx_.int64Type());
            }
            llvm::Value* fmt = createString("%lld");
            llvm::Value* written = ctx_.builder().CreateCall(
                snprintf_func, {buf, buf_size, fmt, int_val});
            truncate_header(written);
        }
    }

    return tagged_.packHeapPtr(buf);
}

/**
 * @brief Codegen for R7RS `(make-string k [char])`.
 *
 * Allocates a header-tagged string buffer of length k, fills it with
 * `char` (default space) via memset, and NUL-terminates it.
 */
llvm::Value* StringIOCodegen::makeString(const eshkol_operations_t* op) {
    if (!codegen_typed_ast_callback_ || !typed_to_tagged_callback_) {
        eshkol_warn("StringIOCodegen::makeString - callbacks not set");
        return tagged_.packNull();
    }

    if (op->call_op.num_vars < 1 || op->call_op.num_vars > 2) {
        eshkol_arity_error_current("make-string requires 1 or 2 arguments");
        return nullptr;
    }

    // The length and fill are checked, and the string built, by the one
    // runtime implementation (eshkol_make_string_checked, runtime_string.cpp):
    // an inexact, negative or non-numeric length and a non-character fill raise
    // a catchable type error, and a non-ASCII fill is repeated as UTF-8.
    auto tagged_arg = [&](const eshkol_ast_t* ast) -> llvm::Value* {
        void* tv = codegen_typed_ast_callback_(ast, callback_context_);
        return tv ? typed_to_tagged_callback_(tv, callback_context_) : nullptr;
    };
    llvm::Value* k = tagged_arg(&op->call_op.variables[0]);
    if (!k) return nullptr;
    llvm::Value* fill_ptr = llvm::ConstantPointerNull::get(ctx_.ptrType());
    llvm::Value* k_slot = ctx_.builder().CreateAlloca(ctx_.taggedValueType(), nullptr, "mkstr_k");
    ctx_.builder().CreateStore(k, k_slot);
    if (op->call_op.num_vars == 2) {
        llvm::Value* fill = tagged_arg(&op->call_op.variables[1]);
        if (!fill) return nullptr;
        fill_ptr = ctx_.builder().CreateAlloca(ctx_.taggedValueType(), nullptr, "mkstr_fill");
        ctx_.builder().CreateStore(fill, fill_ptr);
    }
    llvm::FunctionCallee make = ctx_.module().getOrInsertFunction(
        "eshkol_make_string_checked",
        llvm::FunctionType::get(ctx_.ptrType(),
            {ctx_.ptrType(), ctx_.ptrType(), ctx_.ptrType()}, false));
    llvm::Value* buf = ctx_.builder().CreateCall(make, {ctx_.currentArena(), k_slot, fill_ptr});
    return tagged_.packHeapPtr(buf);
}

/**
 * @brief Codegen for R7RS `(string-set! s k char)`.
 *
 * Stores the character byte directly at offset k in the mutable string
 * buffer (no bounds check here) and returns the (unspecified) string.
 */
llvm::Value* StringIOCodegen::stringSet(const eshkol_operations_t* op) {
    if (!codegen_ast_callback_ || !codegen_typed_ast_callback_) {
        eshkol_warn("StringIOCodegen::stringSet - callbacks not set");
        return tagged_.packNull();
    }

    if (op->call_op.num_vars != 3) {
        eshkol_arity_error_current("string-set! requires exactly 3 arguments");
        return nullptr;
    }

    // Get string argument
    llvm::Value* str_arg = codegen_ast_callback_(&op->call_op.variables[0], callback_context_);
    if (!str_arg) return nullptr;
    tagged_.requireContainer(str_arg, tagged_.containerBit(HEAP_SUBTYPE_STRING), "string-set!", "string");  // SW-221

    // Get index via typed AST
    void* idx_tv_ptr = codegen_typed_ast_callback_(&op->call_op.variables[1], callback_context_);
    if (!idx_tv_ptr) return nullptr;

    llvm::Value* idx_raw = *reinterpret_cast<llvm::Value**>(idx_tv_ptr);
    if (!idx_raw) return nullptr;

    // CRITICAL: Ensure index is raw i64, not tagged_value struct
    llvm::Value* idx = ensureRawInt64(idx_raw, "string_set_idx");
    if (!idx) return nullptr;

    // Get character argument
    llvm::Value* char_arg = codegen_ast_callback_(&op->call_op.variables[2], callback_context_);
    if (!char_arg) return nullptr;

    // Extract string pointer from tagged value
    llvm::Value* ptr_int = tagged_.unpackInt64(str_arg);
    llvm::Value* str_ptr = ctx_.builder().CreateIntToPtr(ptr_int, ctx_.ptrType());

    // Get character value
    llvm::Value* char_val = tagged_.unpackInt64(char_arg);
    char_val = ctx_.builder().CreateTrunc(char_val, ctx_.int8Type());

    // Bounds check: 0 <= idx < byte-length.  string-set! writes a raw byte
    // straight at offset idx, so without this guard a negative or out-of-range
    // index (e.g. (string-set! (make-string 4) 900000000000 #\z)) is an
    // out-of-bounds heap WRITE (ASAN: BUS/SEGV on WRITE). Use the header byte
    // length (payload size excluding the trailing NUL) as the exclusive upper
    // bound so writing never clobbers the NUL terminator or beyond.
    llvm::Function* byte_len_func = ctx_.module().getFunction("eshkol_string_byte_length");
    if (!byte_len_func) {
        llvm::FunctionType* byte_len_ty = llvm::FunctionType::get(
            ctx_.int64Type(), {ctx_.ptrType()}, false);
        byte_len_func = llvm::Function::Create(byte_len_ty,
            llvm::Function::ExternalLinkage,
            "eshkol_string_byte_length", &ctx_.module());
    }
    llvm::Value* sset_len = ctx_.builder().CreateCall(byte_len_func, {str_ptr});
    llvm::Value* sset_neg = ctx_.builder().CreateICmpSLT(idx,
        llvm::ConstantInt::get(ctx_.int64Type(), 0));
    llvm::Value* sset_big = ctx_.builder().CreateICmpSGE(idx, sset_len);
    llvm::Value* sset_bad = ctx_.builder().CreateOr(sset_neg, sset_big);

    llvm::Function* sset_func = ctx_.builder().GetInsertBlock()->getParent();
    llvm::BasicBlock* sset_ok = llvm::BasicBlock::Create(ctx_.context(), "sset_ok", sset_func);
    llvm::BasicBlock* sset_fail = llvm::BasicBlock::Create(ctx_.context(), "sset_fail", sset_func);
    ctx_.builder().CreateCondBr(sset_bad, sset_fail, sset_ok);

    ctx_.builder().SetInsertPoint(sset_fail);
    {
        llvm::Function* raise_func = ctx_.module().getFunction("eshkol_raise");
        if (!raise_func) {
            llvm::FunctionType* raise_type = llvm::FunctionType::get(
                ctx_.builder().getVoidTy(), {ctx_.ptrType()}, false);
            raise_func = llvm::Function::Create(raise_type, llvm::Function::ExternalLinkage,
                "eshkol_raise", &ctx_.module());
            raise_func->setDoesNotReturn();
        }
        llvm::Function* make_exc_func = ctx_.module().getFunction("eshkol_make_exception_with_header");
        if (!make_exc_func) {
            llvm::FunctionType* make_type = llvm::FunctionType::get(ctx_.ptrType(),
                {ctx_.builder().getInt32Ty(), ctx_.ptrType()}, false);
            make_exc_func = llvm::Function::Create(make_type, llvm::Function::ExternalLinkage,
                "eshkol_make_exception_with_header", &ctx_.module());
        }
        llvm::Value* err_msg = ctx_.builder().CreateGlobalString(
            "string-set!: index out of bounds");
        llvm::Value* exc_type = llvm::ConstantInt::get(ctx_.builder().getInt32Ty(), ESHKOL_EXCEPTION_ERROR);
        llvm::Value* exception = ctx_.builder().CreateCall(make_exc_func, {exc_type, err_msg});
        ctx_.builder().CreateCall(raise_func, {exception});
        ctx_.builder().CreateUnreachable();
    }

    ctx_.builder().SetInsertPoint(sset_ok);

    // Store character at index
    llvm::Value* char_ptr = ctx_.builder().CreateGEP(ctx_.int8Type(), str_ptr, idx);
    ctx_.builder().CreateStore(char_val, char_ptr);
    llvm::Function* inv_func = ctx_.module().getFunction("eshkol_string_invalidate_cache");
    if (!inv_func) {
        llvm::FunctionType* inv_ty = llvm::FunctionType::get(ctx_.builder().getVoidTy(), {}, false);
        inv_func = llvm::Function::Create(inv_ty, llvm::Function::ExternalLinkage,
            "eshkol_string_invalidate_cache", &ctx_.module());
    }
    ctx_.builder().CreateCall(inv_func, {});

    // Return the string (unspecified in Scheme)
    return str_arg;
}

/**
 * @brief Codegen for R7RS `(string-fill! s char)`.
 *
 * Fills the entire mutable string buffer (length from strlen) with the
 * given character via memset.
 */
llvm::Value* StringIOCodegen::stringFill(const eshkol_operations_t* op) {
    if (!codegen_ast_callback_) {
        eshkol_warn("StringIOCodegen::stringFill - callbacks not set");
        return tagged_.packNull();
    }

    if (op->call_op.num_vars != 2) {
        eshkol_arity_error_current("string-fill! requires exactly 2 arguments");
        return nullptr;
    }

    // Get string argument
    llvm::Value* str_arg = codegen_ast_callback_(&op->call_op.variables[0], callback_context_);
    if (!str_arg) return nullptr;

    // Get character argument
    llvm::Value* char_arg = codegen_ast_callback_(&op->call_op.variables[1], callback_context_);
    if (!char_arg) return nullptr;

    // Extract string pointer from tagged value
    llvm::Value* ptr_int = tagged_.unpackInt64(str_arg);
    llvm::Value* str_ptr = ctx_.builder().CreateIntToPtr(ptr_int, ctx_.ptrType());

    // Get string length via strlen
    llvm::Function* strlen_func = ctx_.funcs().getStrlen();
    llvm::Value* len = ctx_.builder().CreateCall(strlen_func, {str_ptr});

    // Get character value
    llvm::Value* char_val = tagged_.unpackInt64(char_arg);
    llvm::Value* fill_char = ctx_.builder().CreateTrunc(char_val, ctx_.int8Type());

    // Fill with memset
    llvm::Function* memset_func = ctx_.funcs().getMemset();
    llvm::Value* fill_i32 = ctx_.builder().CreateZExt(fill_char, ctx_.int32Type());
    ctx_.builder().CreateCall(memset_func, {str_ptr, fill_i32, len});
    llvm::Function* inv_fill = ctx_.module().getFunction("eshkol_string_invalidate_cache");
    if (!inv_fill) {
        llvm::FunctionType* inv_ty = llvm::FunctionType::get(ctx_.builder().getVoidTy(), {}, false);
        inv_fill = llvm::Function::Create(inv_ty, llvm::Function::ExternalLinkage,
            "eshkol_string_invalidate_cache", &ctx_.module());
    }
    ctx_.builder().CreateCall(inv_fill, {});

    // Return the string (unspecified in Scheme)
    return str_arg;
}

/**
 * @brief Codegen for `(string-split string delimiter)`, where delimiter may
 *        be either a char or a string.
 *
 * Emits a hand-built LLVM IR loop that scans for occurrences of the
 * delimiter (via memcmp at each candidate position), conses each segment
 * found onto a result list, and finally reverses that list (via
 * `eshkol_list_reverse_tagged`) so segments come out in left-to-right order.
 * A char delimiter is materialized by the checked runtime constructor so
 * Unicode characters retain their complete UTF-8 encoding.
 */
llvm::Value* StringIOCodegen::stringSplit(const eshkol_operations_t* op) {
    if (!codegen_ast_callback_ || !cons_create_callback_) {
        eshkol_warn("StringIOCodegen::stringSplit - callbacks not set");
        return tagged_.packNull();
    }

    if (op->call_op.num_vars != 2) {
        eshkol_arity_error_current("string-split requires exactly 2 arguments (string delimiter)");
        return nullptr;
    }

    llvm::Value* str_arg = codegen_ast_callback_(&op->call_op.variables[0], callback_context_);
    llvm::Value* delim_arg = codegen_ast_callback_(&op->call_op.variables[1], callback_context_);
    if (!str_arg || !delim_arg) return nullptr;
    tagged_.requireContainer(str_arg, tagged_.containerBit(HEAP_SUBTYPE_STRING), "string-split", "string");

    llvm::Function* parent_func = ctx_.builder().GetInsertBlock()->getParent();
    llvm::Function* memcpy_func = ctx_.funcs().getMemcpy();
    llvm::Value* arena_ptr = ctx_.currentArena();

    // Extract string pointer
    llvm::Value* str_ptr_int = tagged_.unpackInt64(str_arg);
    llvm::Value* str_ptr = ctx_.builder().CreateIntToPtr(str_ptr_int, ctx_.ptrType());

    // Handle delimiter: could be string or char
    // Check if delimiter is a char (type == ESHKOL_VALUE_CHAR)
    llvm::Value* delim_type = tagged_.getType(delim_arg);
    llvm::Value* is_char = ctx_.builder().CreateICmpEQ(delim_type,
        llvm::ConstantInt::get(ctx_.int8Type(), ESHKOL_VALUE_CHAR));

    // Create blocks for char vs string delimiter handling
    llvm::BasicBlock* char_delim_block = llvm::BasicBlock::Create(ctx_.context(), "split_char_delim", parent_func);
    llvm::BasicBlock* str_delim_block = llvm::BasicBlock::Create(ctx_.context(), "split_str_delim", parent_func);
    llvm::BasicBlock* delim_ready_block = llvm::BasicBlock::Create(ctx_.context(), "split_delim_ready", parent_func);

    // Create alloca for delimiter pointer at function entry
    llvm::IRBuilderBase::InsertPoint saved_ip_delim = ctx_.builder().saveIP();
    llvm::BasicBlock& entry_block = parent_func->getEntryBlock();
    ctx_.builder().SetInsertPoint(&entry_block, entry_block.begin());
    llvm::Value* delim_ptr_storage = ctx_.builder().CreateAlloca(ctx_.ptrType(), nullptr, "delim_ptr_storage");
    llvm::Value* char_length_slot = ctx_.builder().CreateAlloca(
        ctx_.taggedValueType(), nullptr, "split_char_length");
    llvm::Value* char_fill_slot = ctx_.builder().CreateAlloca(
        ctx_.taggedValueType(), nullptr, "split_char_fill");
    ctx_.builder().restoreIP(saved_ip_delim);

    ctx_.builder().CreateCondBr(is_char, char_delim_block, str_delim_block);

    // Encode the character through the runtime's checked UTF-8 constructor.
    ctx_.builder().SetInsertPoint(char_delim_block);
    ctx_.builder().CreateStore(tagged_.packInt64(
        llvm::ConstantInt::get(ctx_.int64Type(), 1)), char_length_slot);
    ctx_.builder().CreateStore(delim_arg, char_fill_slot);
    llvm::FunctionCallee make_char_string = ctx_.module().getOrInsertFunction(
        "eshkol_make_string_checked",
        llvm::FunctionType::get(ctx_.ptrType(),
            {ctx_.ptrType(), ctx_.ptrType(), ctx_.ptrType()}, false));
    llvm::Value* char_string = ctx_.builder().CreateCall(make_char_string,
        {arena_ptr, char_length_slot, char_fill_slot});
    ctx_.builder().CreateStore(char_string, delim_ptr_storage);
    ctx_.builder().CreateBr(delim_ready_block);

    // Handle string delimiter: use directly
    ctx_.builder().SetInsertPoint(str_delim_block);
    tagged_.requireContainer(delim_arg, tagged_.containerBit(HEAP_SUBTYPE_STRING), "string-split", "string or character");
    llvm::Value* delim_ptr_int = tagged_.unpackInt64(delim_arg);
    llvm::Value* str_delim_ptr = ctx_.builder().CreateIntToPtr(delim_ptr_int, ctx_.ptrType());
    ctx_.builder().CreateStore(str_delim_ptr, delim_ptr_storage);
    ctx_.builder().CreateBr(delim_ready_block);

    // Continue with unified delimiter handling
    ctx_.builder().SetInsertPoint(delim_ready_block);
    llvm::Value* delim_ptr = ctx_.builder().CreateLoad(ctx_.ptrType(), delim_ptr_storage);

    // Header lengths preserve embedded NULs and count UTF-8 bytes.
    llvm::FunctionCallee byte_length = ctx_.module().getOrInsertFunction(
        "eshkol_string_byte_length",
        llvm::FunctionType::get(ctx_.int64Type(), {ctx_.ptrType()}, false));
    llvm::Value* delim_len = ctx_.builder().CreateCall(byte_length, {delim_ptr},
                                                        "split_delim_len_i64");
    llvm::Value* str_len = ctx_.builder().CreateCall(byte_length, {str_ptr},
                                                      "split_str_len_i64");

    // Create basic blocks
    llvm::BasicBlock* search_cond = llvm::BasicBlock::Create(ctx_.context(), "split_search", parent_func);
    llvm::BasicBlock* search_body = llvm::BasicBlock::Create(ctx_.context(), "split_body", parent_func);
    llvm::BasicBlock* found_delim = llvm::BasicBlock::Create(ctx_.context(), "split_found", parent_func);
    llvm::BasicBlock* not_found = llvm::BasicBlock::Create(ctx_.context(), "split_not_found", parent_func);
    llvm::BasicBlock* add_segment = llvm::BasicBlock::Create(ctx_.context(), "split_add", parent_func);
    llvm::BasicBlock* loop_end = llvm::BasicBlock::Create(ctx_.context(), "split_end", parent_func);

    // Create allocas at function entry
    llvm::IRBuilderBase::InsertPoint saved_ip = ctx_.builder().saveIP();
    llvm::BasicBlock& entry = parent_func->getEntryBlock();
    ctx_.builder().SetInsertPoint(&entry, entry.begin());
    llvm::Value* result_ptr = ctx_.builder().CreateAlloca(ctx_.taggedValueType(), nullptr, "split_result");
    llvm::Value* pos_ptr = ctx_.builder().CreateAlloca(ctx_.int64Type(), nullptr, "split_pos");
    llvm::Value* segment_start_ptr = ctx_.builder().CreateAlloca(ctx_.int64Type(), nullptr, "split_start");
    ctx_.builder().restoreIP(saved_ip);

    // Initialize: result = '(), pos = 0, segment_start = 0
    llvm::Value* null_val = tagged_.packNull();
    ctx_.builder().CreateStore(null_val, result_ptr);
    ctx_.builder().CreateStore(llvm::ConstantInt::get(ctx_.int64Type(), 0), pos_ptr);
    ctx_.builder().CreateStore(llvm::ConstantInt::get(ctx_.int64Type(), 0), segment_start_ptr);
    ctx_.builder().CreateBr(search_cond);

    // Search condition: pos <= str_len
    ctx_.builder().SetInsertPoint(search_cond);
    llvm::Value* curr_pos = ctx_.builder().CreateLoad(ctx_.int64Type(), pos_ptr);
    llvm::Value* still_searching = ctx_.builder().CreateICmpULE(curr_pos, str_len);
    ctx_.builder().CreateCondBr(still_searching, search_body, loop_end);

    // Search body: check if delimiter starts at current position
    ctx_.builder().SetInsertPoint(search_body);
    // Check if we're at end of string
    llvm::Value* at_end = ctx_.builder().CreateICmpEQ(curr_pos, str_len);

    // Create intermediate block for checking if we should try matching
    llvm::BasicBlock* check_match = llvm::BasicBlock::Create(ctx_.context(), "split_check_match", parent_func);

    // If at end, add the final segment; otherwise check if we can match
    ctx_.builder().CreateCondBr(at_end, add_segment, check_match);

    // Check if we can match delimiter at current position
    ctx_.builder().SetInsertPoint(check_match);
    llvm::Value* remaining = ctx_.builder().CreateSub(str_len, curr_pos);
    llvm::Value* can_match = ctx_.builder().CreateICmpUGE(remaining, delim_len);

    // Check if delimiter length is 0 (edge case)
    llvm::Value* delim_nonzero = ctx_.builder().CreateICmpUGT(delim_len,
        llvm::ConstantInt::get(ctx_.int64Type(), 0));
    llvm::Value* should_check = ctx_.builder().CreateAnd(can_match, delim_nonzero);

    // If we can match, try to match; otherwise just advance
    ctx_.builder().CreateCondBr(should_check, found_delim, not_found);

    // Found possible delimiter location, compare using strncmp
    ctx_.builder().SetInsertPoint(found_delim);
    llvm::Value* curr_ptr = ctx_.builder().CreateGEP(ctx_.int8Type(), str_ptr, curr_pos);

    // Use an explicit byte count so embedded NUL bytes participate in matches.
    llvm::FunctionCallee memcmp_func = ctx_.module().getOrInsertFunction(
        "memcmp", llvm::FunctionType::get(ctx_.int32Type(),
            {ctx_.ptrType(), ctx_.ptrType(), ctx_.sizeType()}, false));
    llvm::Value* cmp_len = ctx_.builder().CreateZExtOrTrunc(delim_len, ctx_.sizeType());
    llvm::Value* cmp_result = ctx_.builder().CreateCall(memcmp_func,
        {curr_ptr, delim_ptr, cmp_len});
    llvm::Value* is_match = ctx_.builder().CreateICmpEQ(cmp_result,
        llvm::ConstantInt::get(ctx_.int32Type(), 0));

    ctx_.builder().CreateCondBr(is_match, add_segment, not_found);

    // Not found at this position, advance
    ctx_.builder().SetInsertPoint(not_found);
    llvm::Value* next_pos = ctx_.builder().CreateAdd(curr_pos, llvm::ConstantInt::get(ctx_.int64Type(), 1));
    ctx_.builder().CreateStore(next_pos, pos_ptr);
    ctx_.builder().CreateBr(search_cond);

    // Add segment: extract substring from segment_start to pos
    ctx_.builder().SetInsertPoint(add_segment);
    llvm::Value* seg_start = ctx_.builder().CreateLoad(ctx_.int64Type(), segment_start_ptr);
    llvm::Value* seg_len = ctx_.builder().CreateSub(curr_pos, seg_start);

    // Allocate new string with header for segment.
    // arena_allocate_string_with_header(arena, length) takes the string
    // *length* (excluding null terminator) and adds +1 internally, then
    // records length in the header. Earlier versions passed seg_len + 1
    // which made the header report a length one byte too long, so
    // (string-length (car (string-split "abc" "x"))) returned 4 instead
    // of 3 — visible as the "substring: end index less than start index"
    // crash in base64url-encode round-trips. Pass seg_len directly.
    llvm::Value* seg_size = ctx_.builder().CreateZExtOrTrunc(seg_len, ctx_.sizeType());
    llvm::Value* seg_buf = ctx_.builder().CreateCall(
        ctx_.memory().getArenaAllocateStringWithHeader(), {arena_ptr, seg_size});

    // Copy characters using memcpy
    llvm::Value* src_ptr = ctx_.builder().CreateGEP(ctx_.int8Type(), str_ptr, seg_start);
    ctx_.builder().CreateCall(memcpy_func, {seg_buf, src_ptr, seg_size});

    // Null-terminate
    llvm::Value* term_ptr = ctx_.builder().CreateGEP(ctx_.int8Type(), seg_buf, seg_len);
    ctx_.builder().CreateStore(llvm::ConstantInt::get(ctx_.int8Type(), 0), term_ptr);

    // Create tagged string value (consolidated HEAP_PTR)
    llvm::Value* seg_tagged = tagged_.packHeapPtr(seg_buf);

    // Cons this segment onto result using callback
    llvm::Value* curr_result = ctx_.builder().CreateLoad(ctx_.taggedValueType(), result_ptr);
    llvm::Value* cons_ptr_int = cons_create_callback_(seg_tagged, curr_result, callback_context_);

    // Pack new cons cell
    llvm::Value* new_result = tagged_.packHeapPtr(
        ctx_.builder().CreateIntToPtr(cons_ptr_int, ctx_.ptrType()));
    ctx_.builder().CreateStore(new_result, result_ptr);

    // Update segment_start to pos + delim_len
    llvm::Value* check_at_end = ctx_.builder().CreateICmpEQ(curr_pos, str_len);
    llvm::Value* new_seg_start = ctx_.builder().CreateSelect(check_at_end,
        str_len,
        ctx_.builder().CreateAdd(curr_pos, delim_len));
    ctx_.builder().CreateStore(new_seg_start, segment_start_ptr);

    // Advance pos past delimiter (or past end)
    llvm::Value* new_pos = ctx_.builder().CreateSelect(check_at_end,
        ctx_.builder().CreateAdd(str_len, llvm::ConstantInt::get(ctx_.int64Type(), 1)),
        ctx_.builder().CreateAdd(curr_pos, delim_len));
    ctx_.builder().CreateStore(new_pos, pos_ptr);
    ctx_.builder().CreateBr(search_cond);

    // Loop end: result is in reverse order because each segment was cons'd
    // onto the head. Call eshkol_list_reverse_tagged to flip into left-to-right
    // order matching split conventions (a,b,c → (a b c), not (c b a)).
    // Uses output-pointer pattern (not by-value return) so the ABI is the
    // same on every platform regardless of LLVM's struct-passing rules.
    ctx_.builder().SetInsertPoint(loop_end);

    // Allocate the output slot at function entry.
    llvm::IRBuilderBase::InsertPoint saved_rev_ip = ctx_.builder().saveIP();
    llvm::BasicBlock& rev_entry = parent_func->getEntryBlock();
    ctx_.builder().SetInsertPoint(&rev_entry, rev_entry.begin());
    llvm::Value* rev_out_ptr = ctx_.builder().CreateAlloca(
        ctx_.taggedValueType(), nullptr, "split_reversed_out");
    ctx_.builder().restoreIP(saved_rev_ip);

    llvm::Module* mod = parent_func->getParent();
    llvm::Function* reverse_fn = mod->getFunction("eshkol_list_reverse_tagged");
    if (!reverse_fn) {
        llvm::FunctionType* ft = llvm::FunctionType::get(
            ctx_.builder().getVoidTy(),
            {ctx_.ptrType(), ctx_.ptrType(), ctx_.ptrType()},
            false);
        reverse_fn = llvm::Function::Create(ft, llvm::GlobalValue::ExternalLinkage,
                                            "eshkol_list_reverse_tagged", mod);
    }
    ctx_.builder().CreateCall(reverse_fn, {arena_ptr, result_ptr, rev_out_ptr});
    return ctx_.builder().CreateLoad(ctx_.taggedValueType(), rev_out_ptr);
}

/**
 * @brief Codegen for `(string-contains? s substr)`: uses the length-aware
 *        runtime search so embedded NULs and UTF-8 byte lengths are honored.
 */
llvm::Value* StringIOCodegen::stringContains(const eshkol_operations_t* op) {
    if (!codegen_ast_callback_) {
        eshkol_warn("StringIOCodegen::stringContains - callbacks not set");
        return tagged_.packNull();
    }

    if (op->call_op.num_vars != 2) {
        eshkol_arity_error_current("string-contains? requires exactly 2 arguments");
        return nullptr;
    }

    // Get string arguments
    llvm::Value* str_arg = codegen_ast_callback_(&op->call_op.variables[0], callback_context_);
    llvm::Value* substr_arg = codegen_ast_callback_(&op->call_op.variables[1], callback_context_);
    if (!str_arg || !substr_arg) return nullptr;

    // Extract string pointers
    llvm::Value* ptr1_int = tagged_.unpackInt64(str_arg);
    llvm::Value* str_ptr = ctx_.builder().CreateIntToPtr(ptr1_int, ctx_.ptrType());
    llvm::Value* ptr2_int = tagged_.unpackInt64(substr_arg);
    llvm::Value* substr_ptr = ctx_.builder().CreateIntToPtr(ptr2_int, ctx_.ptrType());

    llvm::FunctionType* contains_type = llvm::FunctionType::get(
        ctx_.int32Type(), {ctx_.ptrType(), ctx_.ptrType()}, false);
    llvm::FunctionCallee contains_func = ctx_.module().getOrInsertFunction(
        "eshkol_utf8_contains", contains_type);
    llvm::Value* found_i32 = ctx_.builder().CreateCall(
        contains_func, {str_ptr, substr_ptr});
    llvm::Value* found = ctx_.builder().CreateICmpNE(
        found_i32, llvm::ConstantInt::get(ctx_.int32Type(), 0));

    return tagged_.packBool(found);
}

/**
 * @brief Codegen for `(string-index s substr)`: returns the UTF-8 codepoint
 *        index from the length-aware runtime search, or -1 if not found.
 */
llvm::Value* StringIOCodegen::stringIndex(const eshkol_operations_t* op) {
    if (!codegen_ast_callback_) {
        eshkol_warn("StringIOCodegen::stringIndex - callbacks not set");
        return tagged_.packNull();
    }

    if (op->call_op.num_vars != 2) {
        eshkol_arity_error_current("string-index requires exactly 2 arguments");
        return nullptr;
    }

    // Get string arguments
    llvm::Value* str_arg = codegen_ast_callback_(&op->call_op.variables[0], callback_context_);
    llvm::Value* substr_arg = codegen_ast_callback_(&op->call_op.variables[1], callback_context_);
    if (!str_arg || !substr_arg) return nullptr;

    // Extract string pointers
    llvm::Value* ptr1_int = tagged_.unpackInt64(str_arg);
    llvm::Value* str_ptr = ctx_.builder().CreateIntToPtr(ptr1_int, ctx_.ptrType());
    llvm::Value* ptr2_int = tagged_.unpackInt64(substr_arg);
    llvm::Value* substr_ptr = ctx_.builder().CreateIntToPtr(ptr2_int, ctx_.ptrType());

    llvm::FunctionType* index_type = llvm::FunctionType::get(
        ctx_.int64Type(), {ctx_.ptrType(), ctx_.ptrType()}, false);
    llvm::FunctionCallee index_func = ctx_.module().getOrInsertFunction(
        "eshkol_utf8_index_of", index_type);
    llvm::Value* index = ctx_.builder().CreateCall(
        index_func, {str_ptr, substr_ptr});
    return tagged_.packInt64(index, true);
}

/**
 * @brief Codegen for R7RS `(string-upcase s)`.
 *
 * Allocates a new header-tagged string of the same byte length and copies
 * each byte through `toupper` (emitted as an inline byte loop).
 */
llvm::Value* StringIOCodegen::stringUpcase(const eshkol_operations_t* op) {
    if (!codegen_ast_callback_) {
        eshkol_warn("StringIOCodegen::stringUpcase - callbacks not set");
        return tagged_.packNull();
    }

    if (op->call_op.num_vars != 1) {
        eshkol_arity_error_current("string-upcase requires exactly 1 argument");
        return nullptr;
    }

    llvm::Value* str_arg = codegen_ast_callback_(&op->call_op.variables[0], callback_context_);
    if (!str_arg) return nullptr;

    // Extract string pointer
    llvm::Value* ptr_int = tagged_.unpackInt64(str_arg);
    llvm::Value* str_ptr = ctx_.builder().CreateIntToPtr(ptr_int, ctx_.ptrType());

    // Use eshkol_string_byte_length so we honour embedded NULs and the
    // header-recorded payload length.  Pass the byte count to the
    // allocator (which adds +1 internally for the NUL terminator); the
    // old code passed `str_len + 1` which double-counted and made
    // string-length(result) report one too many.
    llvm::Function* byte_len_func = ctx_.module().getFunction("eshkol_string_byte_length");
    if (!byte_len_func) {
        llvm::FunctionType* ft = llvm::FunctionType::get(
            ctx_.int64Type(), {ctx_.ptrType()}, false);
        byte_len_func = llvm::Function::Create(ft,
            llvm::Function::ExternalLinkage,
            "eshkol_string_byte_length", &ctx_.module());
    }
    llvm::Function* parent_func = ctx_.builder().GetInsertBlock()->getParent();

    // Get string length
    llvm::Value* str_len = ctx_.builder().CreateCall(byte_len_func, {str_ptr});

    // Allocate new string with header — pass str_len, NOT str_len+1.
    llvm::Value* arena_ptr = ctx_.currentArena();
    llvm::Value* new_str = ctx_.builder().CreateCall(
        ctx_.memory().getArenaAllocateStringWithHeader(), {arena_ptr, str_len});

    // Create loop to convert each character
    llvm::BasicBlock* loop_cond = llvm::BasicBlock::Create(ctx_.context(), "upcase_cond", parent_func);
    llvm::BasicBlock* loop_body = llvm::BasicBlock::Create(ctx_.context(), "upcase_body", parent_func);
    llvm::BasicBlock* loop_end = llvm::BasicBlock::Create(ctx_.context(), "upcase_end", parent_func);

    // Create alloca for index at function entry
    llvm::IRBuilderBase::InsertPoint saved_ip = ctx_.builder().saveIP();
    llvm::BasicBlock& entry = parent_func->getEntryBlock();
    ctx_.builder().SetInsertPoint(&entry, entry.begin());
    llvm::Value* idx_ptr = ctx_.builder().CreateAlloca(ctx_.int64Type(), nullptr, "upcase_idx");
    ctx_.builder().restoreIP(saved_ip);

    ctx_.builder().CreateStore(llvm::ConstantInt::get(ctx_.int64Type(), 0), idx_ptr);
    ctx_.builder().CreateBr(loop_cond);

    // Loop condition
    ctx_.builder().SetInsertPoint(loop_cond);
    llvm::Value* curr_idx = ctx_.builder().CreateLoad(ctx_.int64Type(), idx_ptr);
    llvm::Value* in_bounds = ctx_.builder().CreateICmpULT(curr_idx, str_len);
    ctx_.builder().CreateCondBr(in_bounds, loop_body, loop_end);

    // Loop body: convert character to uppercase
    ctx_.builder().SetInsertPoint(loop_body);
    llvm::Value* src_char_ptr = ctx_.builder().CreateGEP(ctx_.int8Type(), str_ptr, curr_idx);
    llvm::Value* src_char = ctx_.builder().CreateLoad(ctx_.int8Type(), src_char_ptr);

    // Check if lowercase: 'a' (97) <= c <= 'z' (122)
    llvm::Value* is_lower_a = ctx_.builder().CreateICmpUGE(src_char,
        llvm::ConstantInt::get(ctx_.int8Type(), 97));
    llvm::Value* is_lower_z = ctx_.builder().CreateICmpULE(src_char,
        llvm::ConstantInt::get(ctx_.int8Type(), 122));
    llvm::Value* is_lower = ctx_.builder().CreateAnd(is_lower_a, is_lower_z);

    // Convert: c - 32 ('a' - 'A' = 32)
    llvm::Value* upper_char = ctx_.builder().CreateSub(src_char,
        llvm::ConstantInt::get(ctx_.int8Type(), 32));
    llvm::Value* result_char = ctx_.builder().CreateSelect(is_lower, upper_char, src_char);

    // Store result
    llvm::Value* dest_ptr = ctx_.builder().CreateGEP(ctx_.int8Type(), new_str, curr_idx);
    ctx_.builder().CreateStore(result_char, dest_ptr);

    // Increment index
    llvm::Value* next_idx = ctx_.builder().CreateAdd(curr_idx,
        llvm::ConstantInt::get(ctx_.int64Type(), 1));
    ctx_.builder().CreateStore(next_idx, idx_ptr);
    ctx_.builder().CreateBr(loop_cond);

    // Loop end: null-terminate and return
    ctx_.builder().SetInsertPoint(loop_end);
    llvm::Value* term_ptr = ctx_.builder().CreateGEP(ctx_.int8Type(), new_str, str_len);
    ctx_.builder().CreateStore(llvm::ConstantInt::get(ctx_.int8Type(), 0), term_ptr);

    return tagged_.packHeapPtr(new_str);
}

/**
 * @brief Codegen for R7RS `(string-downcase s)`, mirroring stringUpcase()
 *        but converting 'A'-'Z' bytes to lowercase via an inline byte loop.
 */
llvm::Value* StringIOCodegen::stringDowncase(const eshkol_operations_t* op) {
    if (!codegen_ast_callback_) {
        eshkol_warn("StringIOCodegen::stringDowncase - callbacks not set");
        return tagged_.packNull();
    }

    if (op->call_op.num_vars != 1) {
        eshkol_arity_error_current("string-downcase requires exactly 1 argument");
        return nullptr;
    }

    llvm::Value* str_arg = codegen_ast_callback_(&op->call_op.variables[0], callback_context_);
    if (!str_arg) return nullptr;

    // Extract string pointer
    llvm::Value* ptr_int = tagged_.unpackInt64(str_arg);
    llvm::Value* str_ptr = ctx_.builder().CreateIntToPtr(ptr_int, ctx_.ptrType());

    // Use eshkol_string_byte_length, pass byte count to allocator (no
    // double-count); see stringUpcase comment.
    llvm::Function* byte_len_func = ctx_.module().getFunction("eshkol_string_byte_length");
    if (!byte_len_func) {
        llvm::FunctionType* ft = llvm::FunctionType::get(
            ctx_.int64Type(), {ctx_.ptrType()}, false);
        byte_len_func = llvm::Function::Create(ft,
            llvm::Function::ExternalLinkage,
            "eshkol_string_byte_length", &ctx_.module());
    }
    llvm::Function* parent_func = ctx_.builder().GetInsertBlock()->getParent();

    // Get string length
    llvm::Value* str_len = ctx_.builder().CreateCall(byte_len_func, {str_ptr});

    // Allocate new string with header — pass str_len, NOT str_len+1.
    llvm::Value* arena_ptr = ctx_.currentArena();
    llvm::Value* new_str = ctx_.builder().CreateCall(
        ctx_.memory().getArenaAllocateStringWithHeader(), {arena_ptr, str_len});

    // Create loop to convert each character
    llvm::BasicBlock* loop_cond = llvm::BasicBlock::Create(ctx_.context(), "downcase_cond", parent_func);
    llvm::BasicBlock* loop_body = llvm::BasicBlock::Create(ctx_.context(), "downcase_body", parent_func);
    llvm::BasicBlock* loop_end = llvm::BasicBlock::Create(ctx_.context(), "downcase_end", parent_func);

    // Create alloca for index at function entry
    llvm::IRBuilderBase::InsertPoint saved_ip = ctx_.builder().saveIP();
    llvm::BasicBlock& entry = parent_func->getEntryBlock();
    ctx_.builder().SetInsertPoint(&entry, entry.begin());
    llvm::Value* idx_ptr = ctx_.builder().CreateAlloca(ctx_.int64Type(), nullptr, "downcase_idx");
    ctx_.builder().restoreIP(saved_ip);

    ctx_.builder().CreateStore(llvm::ConstantInt::get(ctx_.int64Type(), 0), idx_ptr);
    ctx_.builder().CreateBr(loop_cond);

    // Loop condition
    ctx_.builder().SetInsertPoint(loop_cond);
    llvm::Value* curr_idx = ctx_.builder().CreateLoad(ctx_.int64Type(), idx_ptr);
    llvm::Value* in_bounds = ctx_.builder().CreateICmpULT(curr_idx, str_len);
    ctx_.builder().CreateCondBr(in_bounds, loop_body, loop_end);

    // Loop body: convert character to lowercase
    ctx_.builder().SetInsertPoint(loop_body);
    llvm::Value* src_char_ptr = ctx_.builder().CreateGEP(ctx_.int8Type(), str_ptr, curr_idx);
    llvm::Value* src_char = ctx_.builder().CreateLoad(ctx_.int8Type(), src_char_ptr);

    // Check if uppercase: 'A' (65) <= c <= 'Z' (90)
    llvm::Value* is_upper_a = ctx_.builder().CreateICmpUGE(src_char,
        llvm::ConstantInt::get(ctx_.int8Type(), 65));
    llvm::Value* is_upper_z = ctx_.builder().CreateICmpULE(src_char,
        llvm::ConstantInt::get(ctx_.int8Type(), 90));
    llvm::Value* is_upper = ctx_.builder().CreateAnd(is_upper_a, is_upper_z);

    // Convert: c + 32
    llvm::Value* lower_char = ctx_.builder().CreateAdd(src_char,
        llvm::ConstantInt::get(ctx_.int8Type(), 32));
    llvm::Value* result_char = ctx_.builder().CreateSelect(is_upper, lower_char, src_char);

    // Store result
    llvm::Value* dest_ptr = ctx_.builder().CreateGEP(ctx_.int8Type(), new_str, curr_idx);
    ctx_.builder().CreateStore(result_char, dest_ptr);

    // Increment index
    llvm::Value* next_idx = ctx_.builder().CreateAdd(curr_idx,
        llvm::ConstantInt::get(ctx_.int64Type(), 1));
    ctx_.builder().CreateStore(next_idx, idx_ptr);
    ctx_.builder().CreateBr(loop_cond);

    // Loop end: null-terminate and return
    ctx_.builder().SetInsertPoint(loop_end);
    llvm::Value* term_ptr = ctx_.builder().CreateGEP(ctx_.int8Type(), new_str, str_len);
    ctx_.builder().CreateStore(llvm::ConstantInt::get(ctx_.int8Type(), 0), term_ptr);

    return tagged_.packHeapPtr(new_str);
}

/** Codegen for R7RS string-foldcase using the shared Unicode 16.0.0 table. */
llvm::Value* StringIOCodegen::stringFoldcase(const eshkol_operations_t* op) {
    if (!codegen_ast_callback_) {
        eshkol_warn("StringIOCodegen::stringFoldcase - callbacks not set");
        return tagged_.packNull();
    }
    if (op->call_op.num_vars != 1) {
        eshkol_arity_error_current("string-foldcase requires exactly 1 argument");
        return nullptr;
    }
    llvm::Value* arg = codegen_ast_callback_(&op->call_op.variables[0], callback_context_);
    if (!arg) return nullptr;
    llvm::Value* str_ptr = ctx_.builder().CreateIntToPtr(
        tagged_.unpackInt64(arg), ctx_.ptrType());
    llvm::Function* byte_len_func = ctx_.module().getFunction("eshkol_string_byte_length");
    if (!byte_len_func) {
        llvm::FunctionType* ft = llvm::FunctionType::get(
            ctx_.int64Type(), {ctx_.ptrType()}, false);
        byte_len_func = llvm::Function::Create(ft, llvm::Function::ExternalLinkage,
                                                "eshkol_string_byte_length", &ctx_.module());
    }
    llvm::Value* byte_len = ctx_.builder().CreateCall(byte_len_func, {str_ptr});
    llvm::FunctionType* fold_ft = llvm::FunctionType::get(
        ctx_.ptrType(), {ctx_.ptrType(), ctx_.ptrType(), ctx_.int64Type()}, false);
    llvm::FunctionCallee fold_fn = ctx_.module().getOrInsertFunction(
        "eshkol_utf8_casefold_string", fold_ft);
    llvm::Value* folded = ctx_.builder().CreateCall(
        fold_fn, {ctx_.currentArena(), str_ptr, byte_len});
    return tagged_.packHeapPtr(folded);
}

/** Codegen for R7RS string->list: decode each Unicode character once. */
llvm::Value* StringIOCodegen::stringToList(const eshkol_operations_t* op) {
    if (!codegen_ast_callback_) {
        eshkol_warn("StringIOCodegen::stringToList - callbacks not set");
        return tagged_.packNull();
    }
    if (op->call_op.num_vars != 1) {
        eshkol_arity_error_current("string->list requires exactly 1 argument");
        return nullptr;
    }
    llvm::Value* arg = codegen_ast_callback_(&op->call_op.variables[0], callback_context_);
    if (!arg) return nullptr;
    tagged_.requireContainer(arg, tagged_.containerBit(HEAP_SUBTYPE_STRING), "string->list", "string");
    auto* function = ctx_.module().getFunction("eshkol_runtime_string_to_list");
    if (!function) {
        auto* type = llvm::FunctionType::get(ctx_.ptrType(), {ctx_.ptrType(), ctx_.ptrType()}, false);
        function = llvm::Function::Create(type, llvm::Function::ExternalLinkage,
                                         "eshkol_runtime_string_to_list", &ctx_.module());
    }
    auto* string = ctx_.builder().CreateIntToPtr(tagged_.unpackInt64(arg), ctx_.ptrType());
    auto* cells = ctx_.builder().CreateCall(function, {ctx_.currentArena(), string});
    return ctx_.builder().CreateSelect(
        ctx_.builder().CreateIsNull(cells), tagged_.packNull(), tagged_.packHeapPtr(cells));
}

/**
 * @brief Codegen for R7RS `(list->string chars)`.
 *
 * Emits an LLVM IR loop that first walks the list to count its length (by
 * following cons cell cdrs at offset 16), computes the UTF-8 byte length,
 * allocates a header-tagged string buffer, then walks the list a second time
 * encoding each character into the buffer.
 */
llvm::Value* StringIOCodegen::listToString(const eshkol_operations_t* op) {
    if (!codegen_ast_callback_) {
        eshkol_warn("StringIOCodegen::listToString - callbacks not set");
        return tagged_.packNull();
    }

    if (op->call_op.num_vars != 1) {
        eshkol_arity_error_current("list->string requires exactly 1 argument");
        return nullptr;
    }

    llvm::Value* list_arg = codegen_ast_callback_(&op->call_op.variables[0], callback_context_);
    if (!list_arg) return nullptr;

    // Ensure list_arg is a tagged value (codegenList returns i64 cons pointer)
    if (list_arg->getType() != ctx_.taggedValueType()) {
        // It's an i64 cons pointer, pack it as HEAP_PTR tagged value
        list_arg = tagged_.packHeapPtr(
            ctx_.builder().CreateIntToPtr(list_arg, ctx_.ptrType()));
    }

    llvm::Function* parent_func = ctx_.builder().GetInsertBlock()->getParent();

    // First, count the length of the list
    llvm::BasicBlock* count_cond = llvm::BasicBlock::Create(ctx_.context(), "lts_count_cond", parent_func);
    llvm::BasicBlock* count_body = llvm::BasicBlock::Create(ctx_.context(), "lts_count_body", parent_func);
    llvm::BasicBlock* count_end = llvm::BasicBlock::Create(ctx_.context(), "lts_count_end", parent_func);
    llvm::BasicBlock* fill_cond = llvm::BasicBlock::Create(ctx_.context(), "lts_fill_cond", parent_func);
    llvm::BasicBlock* fill_body = llvm::BasicBlock::Create(ctx_.context(), "lts_fill_body", parent_func);
    llvm::BasicBlock* fill_end = llvm::BasicBlock::Create(ctx_.context(), "lts_fill_end", parent_func);

    // Create allocas at function entry
    llvm::IRBuilderBase::InsertPoint saved_ip = ctx_.builder().saveIP();
    llvm::BasicBlock& entry = parent_func->getEntryBlock();
    ctx_.builder().SetInsertPoint(&entry, entry.begin());
    llvm::Value* count_ptr = ctx_.builder().CreateAlloca(ctx_.int64Type(), nullptr, "lts_count");
    llvm::Value* list_iter_ptr = ctx_.builder().CreateAlloca(ctx_.taggedValueType(), nullptr, "lts_iter");
    llvm::Value* idx_ptr = ctx_.builder().CreateAlloca(ctx_.int64Type(), nullptr, "lts_idx");
    ctx_.builder().restoreIP(saved_ip);

    // Initialize count = 0, list_iter = list_arg
    ctx_.builder().CreateStore(llvm::ConstantInt::get(ctx_.int64Type(), 0), count_ptr);
    ctx_.builder().CreateStore(list_arg, list_iter_ptr);
    ctx_.builder().CreateBr(count_cond);

    // Count loop condition: while list is not nil
    ctx_.builder().SetInsertPoint(count_cond);
    llvm::Value* iter_val = ctx_.builder().CreateLoad(ctx_.taggedValueType(), list_iter_ptr);
    llvm::Value* type_val = ctx_.builder().CreateExtractValue(iter_val, {0});
    llvm::Value* is_nil = ctx_.builder().CreateICmpEQ(type_val,
        llvm::ConstantInt::get(ctx_.int8Type(), ESHKOL_VALUE_NULL));
    ctx_.builder().CreateCondBr(is_nil, count_end, count_body);

    // Count loop body: add the UTF-8 width of car, move to cdr.
    ctx_.builder().SetInsertPoint(count_body);
    llvm::Value* curr_count = ctx_.builder().CreateLoad(ctx_.int64Type(), count_ptr);
    llvm::Value* count_cons_data = ctx_.builder().CreateExtractValue(iter_val, {4});
    llvm::Value* count_cons_ptr = ctx_.builder().CreateIntToPtr(count_cons_data, ctx_.ptrType());
    llvm::Value* count_car = ctx_.builder().CreateLoad(ctx_.taggedValueType(), count_cons_ptr);
    llvm::Value* count_cp = ctx_.builder().CreateExtractValue(count_car, {4});
    llvm::Value* is_ascii = ctx_.builder().CreateICmpULT(count_cp, llvm::ConstantInt::get(ctx_.int64Type(), 0x80));
    llvm::Value* is_two = ctx_.builder().CreateICmpULT(count_cp, llvm::ConstantInt::get(ctx_.int64Type(), 0x800));
    llvm::Value* is_three = ctx_.builder().CreateICmpULT(count_cp, llvm::ConstantInt::get(ctx_.int64Type(), 0x10000));
    llvm::Value* width = ctx_.builder().CreateSelect(is_ascii,
        llvm::ConstantInt::get(ctx_.int64Type(), 1),
        ctx_.builder().CreateSelect(is_two,
            llvm::ConstantInt::get(ctx_.int64Type(), 2),
            ctx_.builder().CreateSelect(is_three,
                llvm::ConstantInt::get(ctx_.int64Type(), 3),
                llvm::ConstantInt::get(ctx_.int64Type(), 4))));
    llvm::Value* new_count = ctx_.builder().CreateAdd(curr_count, width);
    ctx_.builder().CreateStore(new_count, count_ptr);

    // Get cdr of current cons cell
    llvm::Value* curr_iter = ctx_.builder().CreateLoad(ctx_.taggedValueType(), list_iter_ptr);
    llvm::Value* cons_data = ctx_.builder().CreateExtractValue(curr_iter, {4});
    llvm::Value* cons_ptr = ctx_.builder().CreateIntToPtr(cons_data, ctx_.ptrType());
    // cdr is at offset 16 (second tagged value in cons cell)
    llvm::Value* cdr_ptr = ctx_.builder().CreateGEP(ctx_.int8Type(), cons_ptr,
        llvm::ConstantInt::get(ctx_.int64Type(), 16));
    llvm::Value* cdr_val = ctx_.builder().CreateLoad(ctx_.taggedValueType(), cdr_ptr);
    ctx_.builder().CreateStore(cdr_val, list_iter_ptr);
    ctx_.builder().CreateBr(count_cond);

    // Count end: allocate string buffer with header.
    // arena_allocate_string_with_header(arena, length) treats `length` as
    // the string's payload length (excluding NUL) and adds +1 internally.
    // Pass `final_count` directly — passing final_count+1 makes the header
    // report length+1 (same shape as the original string-upcase/downcase
    // overallocation bug exposed by the substring strlen→utf8 fix).
    ctx_.builder().SetInsertPoint(count_end);
    llvm::Value* final_count = ctx_.builder().CreateLoad(ctx_.int64Type(), count_ptr);
    llvm::Value* arena_ptr = ctx_.currentArena();
    llvm::Value* str_buf = ctx_.builder().CreateCall(
        ctx_.memory().getArenaAllocateStringWithHeader(), {arena_ptr, final_count});

    // Reset iterator and index for filling
    ctx_.builder().CreateStore(list_arg, list_iter_ptr);
    ctx_.builder().CreateStore(llvm::ConstantInt::get(ctx_.int64Type(), 0), idx_ptr);
    ctx_.builder().CreateBr(fill_cond);

    // Fill loop condition
    ctx_.builder().SetInsertPoint(fill_cond);
    llvm::Value* fill_iter = ctx_.builder().CreateLoad(ctx_.taggedValueType(), list_iter_ptr);
    llvm::Value* fill_type = ctx_.builder().CreateExtractValue(fill_iter, {0});
    llvm::Value* fill_is_nil = ctx_.builder().CreateICmpEQ(fill_type,
        llvm::ConstantInt::get(ctx_.int8Type(), ESHKOL_VALUE_NULL));
    ctx_.builder().CreateCondBr(fill_is_nil, fill_end, fill_body);

    // Fill loop body: encode car as one to four UTF-8 bytes.
    ctx_.builder().SetInsertPoint(fill_body);
    llvm::Value* fill_curr = ctx_.builder().CreateLoad(ctx_.taggedValueType(), list_iter_ptr);
    llvm::Value* fill_cons_data = ctx_.builder().CreateExtractValue(fill_curr, {4});
    llvm::Value* fill_cons_ptr = ctx_.builder().CreateIntToPtr(fill_cons_data, ctx_.ptrType());

    // car is at offset 0
    llvm::Value* car_val = ctx_.builder().CreateLoad(ctx_.taggedValueType(), fill_cons_ptr);
    llvm::Value* char_data = ctx_.builder().CreateExtractValue(car_val, {4});
    llvm::Value* curr_idx = ctx_.builder().CreateLoad(ctx_.int64Type(), idx_ptr);
    llvm::Value* fill_ascii = ctx_.builder().CreateICmpULT(char_data, llvm::ConstantInt::get(ctx_.int64Type(), 0x80));
    llvm::Value* fill_two = ctx_.builder().CreateICmpULT(char_data, llvm::ConstantInt::get(ctx_.int64Type(), 0x800));
    llvm::Value* fill_three = ctx_.builder().CreateICmpULT(char_data, llvm::ConstantInt::get(ctx_.int64Type(), 0x10000));
    llvm::Value* fill_width = ctx_.builder().CreateSelect(fill_ascii,
        llvm::ConstantInt::get(ctx_.int64Type(), 1),
        ctx_.builder().CreateSelect(fill_two,
            llvm::ConstantInt::get(ctx_.int64Type(), 2),
            ctx_.builder().CreateSelect(fill_three,
                llvm::ConstantInt::get(ctx_.int64Type(), 3),
                llvm::ConstantInt::get(ctx_.int64Type(), 4))));
    llvm::Function* fill_func = ctx_.builder().GetInsertBlock()->getParent();
    llvm::BasicBlock* enc_one = llvm::BasicBlock::Create(ctx_.context(), "lts_encode_one", fill_func);
    llvm::BasicBlock* enc_check_two = llvm::BasicBlock::Create(ctx_.context(), "lts_check_two", fill_func);
    llvm::BasicBlock* enc_two = llvm::BasicBlock::Create(ctx_.context(), "lts_encode_two", fill_func);
    llvm::BasicBlock* enc_check_three = llvm::BasicBlock::Create(ctx_.context(), "lts_check_three", fill_func);
    llvm::BasicBlock* enc_three = llvm::BasicBlock::Create(ctx_.context(), "lts_encode_three", fill_func);
    llvm::BasicBlock* enc_four = llvm::BasicBlock::Create(ctx_.context(), "lts_encode_four", fill_func);
    llvm::BasicBlock* enc_done = llvm::BasicBlock::Create(ctx_.context(), "lts_encode_done", fill_func);
    ctx_.builder().CreateCondBr(fill_ascii, enc_one, enc_check_two);

    auto store_byte = [&](llvm::Value* offset, llvm::Value* byte) {
        llvm::Value* at = ctx_.builder().CreateAdd(curr_idx, offset);
        llvm::Value* ptr = ctx_.builder().CreateGEP(ctx_.int8Type(), str_buf, at);
        ctx_.builder().CreateStore(ctx_.builder().CreateTrunc(byte, ctx_.int8Type()), ptr);
    };
    auto byte_const = [&](uint64_t n) { return llvm::ConstantInt::get(ctx_.int64Type(), n); };
    auto continuation = [&](unsigned shift) -> llvm::Value* {
        llvm::Value* shifted = ctx_.builder().CreateLShr(char_data, byte_const(shift));
        return ctx_.builder().CreateOr(ctx_.builder().CreateAnd(shifted, byte_const(0x3f)), byte_const(0x80));
    };
    ctx_.builder().SetInsertPoint(enc_one);
    store_byte(byte_const(0), char_data);
    ctx_.builder().CreateBr(enc_done);
    ctx_.builder().SetInsertPoint(enc_check_two);
    ctx_.builder().CreateCondBr(fill_two, enc_two, enc_check_three);
    ctx_.builder().SetInsertPoint(enc_two);
    store_byte(byte_const(0), ctx_.builder().CreateOr(byte_const(0xc0), ctx_.builder().CreateLShr(char_data, byte_const(6))));
    store_byte(byte_const(1), continuation(0));
    ctx_.builder().CreateBr(enc_done);
    ctx_.builder().SetInsertPoint(enc_check_three);
    ctx_.builder().CreateCondBr(fill_three, enc_three, enc_four);
    ctx_.builder().SetInsertPoint(enc_three);
    store_byte(byte_const(0), ctx_.builder().CreateOr(byte_const(0xe0), ctx_.builder().CreateLShr(char_data, byte_const(12))));
    store_byte(byte_const(1), continuation(6));
    store_byte(byte_const(2), continuation(0));
    ctx_.builder().CreateBr(enc_done);
    ctx_.builder().SetInsertPoint(enc_four);
    store_byte(byte_const(0), ctx_.builder().CreateOr(byte_const(0xf0), ctx_.builder().CreateLShr(char_data, byte_const(18))));
    store_byte(byte_const(1), continuation(12));
    store_byte(byte_const(2), continuation(6));
    store_byte(byte_const(3), continuation(0));
    ctx_.builder().CreateBr(enc_done);

    ctx_.builder().SetInsertPoint(enc_done);
    llvm::Value* next_idx = ctx_.builder().CreateAdd(curr_idx, fill_width);
    ctx_.builder().CreateStore(next_idx, idx_ptr);

    // Move to cdr
    llvm::Value* fill_cdr_ptr = ctx_.builder().CreateGEP(ctx_.int8Type(), fill_cons_ptr,
        llvm::ConstantInt::get(ctx_.int64Type(), 16));
    llvm::Value* fill_cdr = ctx_.builder().CreateLoad(ctx_.taggedValueType(), fill_cdr_ptr);
    ctx_.builder().CreateStore(fill_cdr, list_iter_ptr);
    ctx_.builder().CreateBr(fill_cond);

    // Fill end: add null terminator and return
    ctx_.builder().SetInsertPoint(fill_end);
    llvm::Value* term_idx = ctx_.builder().CreateLoad(ctx_.int64Type(), idx_ptr);
    llvm::Value* term_ptr = ctx_.builder().CreateGEP(ctx_.int8Type(), str_buf, term_idx);
    ctx_.builder().CreateStore(llvm::ConstantInt::get(ctx_.int8Type(), 0), term_ptr);

    return tagged_.packHeapPtr(str_buf);
}

/**
 * @brief Codegen for R7RS `(display obj [port])`.
 *
 * When the argument is a variable bound to a preserved homoiconic
 * S-expression (looked up via a `<name>_sexpr` global, scoped to the
 * enclosing function first), displays that S-expression instead of the
 * evaluated value so lambdas/procedures print their source form; otherwise
 * falls back to evaluating the typed AST and calling the unified C
 * `display_value_func_` (or `eshkol_display_value_to_port` when a port
 * argument is given).
 */
llvm::Value* StringIOCodegen::display(const eshkol_operations_t* op) {
    if (!codegen_typed_ast_callback_ || !typed_to_tagged_callback_) {
        eshkol_warn("StringIOCodegen::display - callbacks not set");
        return tagged_.packNull();
    }

    if (!display_value_func_) {
        eshkol_warn("StringIOCodegen::display - display_value_func not set");
        return tagged_.packNull();
    }

    if (op->call_op.num_vars < 1 || op->call_op.num_vars > 2) {
        eshkol_warn("display requires 1 or 2 arguments");
        return nullptr;
    }

    // If 2 args, extract the port FILE* for display-to-port
    llvm::Value* port_file_ptr = nullptr;
    if (op->call_op.num_vars == 2) {
        void* port_tv = codegen_typed_ast_callback_(&op->call_op.variables[1], callback_context_);
        if (port_tv) {
            llvm::Value* port_tagged = typed_to_tagged_callback_(port_tv, callback_context_);
            if (port_tagged) {
                port_file_ptr = portFileOrRaise(ctx_, port_tagged, ESHKOL_PORT_OUTPUT_FLAG, "display");
            }
        }
    }

    // Check for S-expression lookup (for displaying lambdas/procedures).
    //
    // R7RS 5.3.1: skip the short-circuit for a name that is defined more than
    // once at top level. The `<name>_sexpr` global is a compile-time side table
    // keyed by name alone, so it cannot say which definition the binding
    // currently holds -- taking it made `(define (g x) ...)` `(define g 42)`
    // `(display g)` print the procedure source instead of 42. Falling through
    // to the runtime value is also strictly better when the current binding
    // *is* a procedure: the C display path recovers the source form from the
    // lambda registry, which is keyed by the live function pointer.
    if (op->call_op.variables[0].type == ESHKOL_VAR &&
        op->call_op.variables[0].variable.id &&
        !isRedefinedTopLevelName(op->call_op.variables[0].variable.id)) {
        std::string var_name = op->call_op.variables[0].variable.id;

        // Try scoped name first (e.g., "enclosing.var_sexpr")
        llvm::GlobalVariable* sexpr_global = nullptr;
        llvm::Function* enclosing_func = ctx_.builder().GetInsertBlock()->getParent();
        if (enclosing_func) {
            std::string scoped_key = enclosing_func->getName().str() + "." + var_name + "_sexpr";
            sexpr_global = ctx_.module().getNamedGlobal(scoped_key);
            if (sexpr_global) {
                eshkol_debug("[DISPLAY] Found scoped S-expression: %s", scoped_key.c_str());
            }
        }

        // Fall back to unscoped name
        if (!sexpr_global) {
            std::string unscoped_key = var_name + "_sexpr";
            sexpr_global = ctx_.module().getNamedGlobal(unscoped_key);
            if (sexpr_global) {
                eshkol_debug("[DISPLAY] Found unscoped S-expression: %s", unscoped_key.c_str());
            }
        }

        if (sexpr_global) {
            // S-expression global exists - generate runtime load and display
            llvm::Value* sexpr_list = ctx_.builder().CreateLoad(ctx_.int64Type(), sexpr_global);

            // Runtime null check
            llvm::Value* is_not_null = ctx_.builder().CreateICmpNE(sexpr_list,
                llvm::ConstantInt::get(ctx_.int64Type(), 0));

            llvm::Function* current_func = ctx_.builder().GetInsertBlock()->getParent();
            llvm::BasicBlock* sexpr_ok = llvm::BasicBlock::Create(ctx_.context(), "var_sexpr_ok", current_func);
            llvm::BasicBlock* sexpr_fallback = llvm::BasicBlock::Create(ctx_.context(), "var_sexpr_fallback", current_func);
            llvm::BasicBlock* display_done = llvm::BasicBlock::Create(ctx_.context(), "display_done", current_func);

            ctx_.builder().CreateCondBr(is_not_null, sexpr_ok, sexpr_fallback);

            // Display S-expression if valid
            ctx_.builder().SetInsertPoint(sexpr_ok);
            {
                // Create tagged value with type HEAP_PTR for the S-expression (consolidated)
                llvm::Value* sexpr_tagged = llvm::UndefValue::get(ctx_.taggedValueType());
                llvm::Value* cons_type = llvm::ConstantInt::get(ctx_.int8Type(), ESHKOL_VALUE_HEAP_PTR);
                sexpr_tagged = ctx_.builder().CreateInsertValue(sexpr_tagged, cons_type, {0});
                sexpr_tagged = ctx_.builder().CreateInsertValue(sexpr_tagged, sexpr_list, {4});

                llvm::Value* sexpr_ptr = ctx_.builder().CreateAlloca(ctx_.taggedValueType(), nullptr, "display_sexpr");
                ctx_.builder().CreateStore(sexpr_tagged, sexpr_ptr);
                if (port_file_ptr) {
                    auto* dtp = getOrDeclareDisplayToPort(ctx_);
                    ctx_.builder().CreateCall(dtp, {sexpr_ptr, port_file_ptr});
                } else {
                    ctx_.builder().CreateCall(display_value_func_, {sexpr_ptr});
                }
            }
            ctx_.builder().CreateBr(display_done);

            // Fallback: use typed AST codegen
            ctx_.builder().SetInsertPoint(sexpr_fallback);
            {
                void* tv_ptr = codegen_typed_ast_callback_(&op->call_op.variables[0], callback_context_);
                if (tv_ptr) {
                    llvm::Value* fallback_tagged = typed_to_tagged_callback_(tv_ptr, callback_context_);
                    if (fallback_tagged) {
                        llvm::Value* fallback_ptr = ctx_.builder().CreateAlloca(ctx_.taggedValueType(), nullptr, "display_fallback");
                        ctx_.builder().CreateStore(fallback_tagged, fallback_ptr);
                        if (port_file_ptr) {
                            auto* dtp = getOrDeclareDisplayToPort(ctx_);
                            ctx_.builder().CreateCall(dtp, {fallback_ptr, port_file_ptr});
                        } else {
                            ctx_.builder().CreateCall(display_value_func_, {fallback_ptr});
                        }
                    }
                }
            }
            ctx_.builder().CreateBr(display_done);

            ctx_.builder().SetInsertPoint(display_done);
            return tagged_.packUnspecified();  // ADR-0024
        }
    }

    // Standard display: use codegenTypedAST to get typed value, then call C display function
    void* tv_ptr = codegen_typed_ast_callback_(&op->call_op.variables[0], callback_context_);
    if (!tv_ptr) return nullptr;

    llvm::Value* tagged = typed_to_tagged_callback_(tv_ptr, callback_context_);
    if (!tagged) return nullptr;

    // Store on stack and call unified C display function
    llvm::Value* display_ptr = ctx_.builder().CreateAlloca(ctx_.taggedValueType(), nullptr, "display_arg");
    ctx_.builder().CreateStore(tagged, display_ptr);
    if (port_file_ptr) {
        auto* dtp = getOrDeclareDisplayToPort(ctx_);
        ctx_.builder().CreateCall(dtp, {display_ptr, port_file_ptr});
    } else {
        ctx_.builder().CreateCall(display_value_func_, {display_ptr});
    }

    return tagged_.packUnspecified();  // ADR-0024
}

// === File I/O Operations ===

/** @brief Get (declaring if needed) `void eshkol_display_value_to_port(tagged_value*, FILE*)`. */
static llvm::Function* getOrDeclareDisplayToPort(CodegenContext& ctx) {
    if (auto* existing = ctx.module().getFunction("eshkol_display_value_to_port")) return existing;
    auto* ft = llvm::FunctionType::get(ctx.builder().getVoidTy(),
        {ctx.ptrType(), ctx.ptrType()}, false);
    return llvm::Function::Create(ft, llvm::Function::ExternalLinkage, "eshkol_display_value_to_port", ctx.module());
}

/** @brief Get (declaring if needed) the C library `FILE* fopen(const char*, const char*)`. */
static llvm::Function* getOrDeclareFopen(CodegenContext& ctx) {
    if (auto* existing = ctx.module().getFunction(runtime::fopen_symbol)) return existing;
    auto* ft = llvm::FunctionType::get(ctx.ptrType(),
        {ctx.ptrType(), ctx.ptrType()}, false);
    return llvm::Function::Create(
        ft,
        llvm::Function::ExternalLinkage,
        runtime::fopen_symbol,
        ctx.module()
    );
}

// Helper to get or declare fgets
static llvm::Function* getOrDeclareFgets(CodegenContext& ctx) {
    if (auto* existing = ctx.module().getFunction("fgets")) return existing;
    auto* ft = llvm::FunctionType::get(ctx.ptrType(),
        {ctx.ptrType(), ctx.int32Type(), ctx.ptrType()}, false);
    return llvm::Function::Create(ft, llvm::Function::ExternalLinkage, "fgets", ctx.module());
}

// Helper to get or declare fclose
static llvm::Function* getOrDeclareFclose(CodegenContext& ctx) {
    if (auto* existing = ctx.module().getFunction("fclose")) return existing;
    auto* ft = llvm::FunctionType::get(ctx.int32Type(), {ctx.ptrType()}, false);
    return llvm::Function::Create(ft, llvm::Function::ExternalLinkage, "fclose", ctx.module());
}

// Helper to get or declare fputs
static llvm::Function* getOrDeclareFputs(CodegenContext& ctx) {
    if (auto* existing = ctx.module().getFunction("eshkol_fputs")) return existing;
    auto* ft = llvm::FunctionType::get(ctx.int32Type(),
        {ctx.ptrType(), ctx.ptrType()}, false);
    return llvm::Function::Create(ft, llvm::Function::ExternalLinkage,
        "eshkol_fputs", ctx.module());
}

// Helper to get or declare fputc
static llvm::Function* getOrDeclareFputc(CodegenContext& ctx) {
    if (auto* existing = ctx.module().getFunction("fputc")) return existing;
    auto* ft = llvm::FunctionType::get(ctx.int32Type(),
        {ctx.int32Type(), ctx.ptrType()}, false);
    return llvm::Function::Create(ft, llvm::Function::ExternalLinkage, "fputc", ctx.module());
}

// Helper to get or declare fflush
static llvm::Function* getOrDeclareFflush(CodegenContext& ctx) {
    if (auto* existing = ctx.module().getFunction("fflush")) return existing;
    auto* ft = llvm::FunctionType::get(ctx.int32Type(), {ctx.ptrType()}, false);
    return llvm::Function::Create(ft, llvm::Function::ExternalLinkage, "fflush", ctx.module());
}

// Helper to get or declare fgetc
static llvm::Function* getOrDeclareFgetc(CodegenContext& ctx) {
    if (auto* existing = ctx.module().getFunction("fgetc")) return existing;
    auto* ft = llvm::FunctionType::get(ctx.int32Type(), {ctx.ptrType()}, false);
    return llvm::Function::Create(ft, llvm::Function::ExternalLinkage, "fgetc", ctx.module());
}

// Helper to get or declare ungetc
static llvm::Function* getOrDeclareUngetc(CodegenContext& ctx) {
    if (auto* existing = ctx.module().getFunction("ungetc")) return existing;
    auto* ft = llvm::FunctionType::get(ctx.int32Type(),
        {ctx.int32Type(), ctx.ptrType()}, false);
    return llvm::Function::Create(ft, llvm::Function::ExternalLinkage, "ungetc", ctx.module());
}

// Helper to get or declare fread: size_t fread(void* ptr, size_t size, size_t count, FILE* stream)
static llvm::Function* getOrDeclareFread(CodegenContext& ctx) {
    if (auto* existing = ctx.module().getFunction("fread")) return existing;
    auto* ft = llvm::FunctionType::get(ctx.int64Type(),
        {ctx.ptrType(), ctx.int64Type(), ctx.int64Type(), ctx.ptrType()}, false);
    return llvm::Function::Create(ft, llvm::Function::ExternalLinkage, "fread", ctx.module());
}

// Helper to get or declare fwrite: size_t fwrite(const void* ptr, size_t size, size_t count, FILE* stream)
static llvm::Function* getOrDeclareFwrite(CodegenContext& ctx) {
    if (auto* existing = ctx.module().getFunction("fwrite")) return existing;
    auto* ft = llvm::FunctionType::get(ctx.int64Type(),
        {ctx.ptrType(), ctx.int64Type(), ctx.int64Type(), ctx.ptrType()}, false);
    return llvm::Function::Create(ft, llvm::Function::ExternalLinkage, "fwrite", ctx.module());
}

// Helper to get stdin global variable
static llvm::Value* getStdin(CodegenContext& ctx) {
    auto* ft = llvm::FunctionType::get(ctx.ptrType(), {}, false);
    auto callee = ctx.module().getOrInsertFunction(
        "eshkol_runtime_current_input_fp", ft);
    return ctx.builder().CreateCall(callee, {});
}

// Helper that returns the FILE* for the IMPLICIT output port. Goes through
// the runtime cell `eshkol_runtime_current_output_fp()` so that
// `parameterize ((current-output-port p)) (display x)` actually writes into
// `p` instead of stdout. The runtime falls back to real stdout if the cell
// is unset, so behaviour is unchanged when the user doesn't parameterize.
llvm::Value* StringIOCodegen::portFile(llvm::Value* port_tagged, uint8_t direction,
                                      const char* proc_name) {
    return portFileOrRaise(ctx_, port_tagged, direction, proc_name);
}

/**
 * @brief The FILE* behind a port argument, or a raised type error.
 *
 * Every optional-port argument of the textual and binary I/O builtins reaches
 * its FILE* here. A value is a port of @p direction when its type byte is
 * HEAP_PTR with that direction bit set (the binary bit may accompany it).
 * Anything else raises "Type error in <proc>: expected <direction> port",
 * which `guard` can catch; before this check a non-port argument was
 * dereferenced as a FILE* (`(newline 1)` faulted at address 0x69).
 */
static llvm::Value* portFileOrRaise(CodegenContext& ctx, llvm::Value* port_tagged,
                                   uint8_t direction, const char* proc_name) {
    auto& b = ctx.builder();
    llvm::Function* fn = b.GetInsertBlock()->getParent();
    llvm::Value* type_byte = b.CreateExtractValue(port_tagged, {0});
    llvm::Value* without_binary = b.CreateAnd(type_byte,
        llvm::ConstantInt::get(ctx.int8Type(), (uint8_t)~ESHKOL_PORT_BINARY_FLAG));
    llvm::Value* is_port = b.CreateICmpEQ(without_binary,
        llvm::ConstantInt::get(ctx.int8Type(), ESHKOL_VALUE_HEAP_PTR | direction));
    llvm::BasicBlock* bad = llvm::BasicBlock::Create(ctx.context(), "port_arg_bad", fn);
    llvm::BasicBlock* ok = llvm::BasicBlock::Create(ctx.context(), "port_arg_ok", fn);
    b.CreateCondBr(is_port, ok, bad);

    b.SetInsertPoint(bad);
    llvm::Module& m = ctx.module();
    llvm::Function* raise = m.getFunction("eshkol_type_error_with_operand");
    if (!raise) {
        raise = llvm::Function::Create(
            llvm::FunctionType::get(b.getVoidTy(),
                {b.getPtrTy(), b.getPtrTy(), b.getPtrTy()}, false),
            llvm::Function::ExternalLinkage, "eshkol_type_error_with_operand", &m);
        raise->setDoesNotReturn();
    }
    llvm::Value* slot = b.CreateAlloca(ctx.taggedValueType(), nullptr, "port_arg");
    b.CreateStore(port_tagged, slot);
    b.CreateCall(raise, {
        b.CreateGlobalString(proc_name),
        b.CreateGlobalString(direction == ESHKOL_PORT_INPUT_FLAG ? "input port" : "output port"),
        slot});
    b.CreateUnreachable();

    b.SetInsertPoint(ok);
    return b.CreateIntToPtr(b.CreateExtractValue(port_tagged, {4}), ctx.ptrType());
}

static llvm::Value* getStdout(CodegenContext& ctx) {
    auto* ft = llvm::FunctionType::get(ctx.ptrType(), {}, false);
    auto callee = ctx.module().getOrInsertFunction(
        "eshkol_runtime_current_output_fp", ft);
    return ctx.builder().CreateCall(callee, {});
}

/** @brief Get (declaring if needed) the runtime accessor returning the stdout `FILE*` stream. */
static llvm::Function* getOrDeclareStdoutStream(CodegenContext& ctx) {
    if (auto* existing = ctx.module().getFunction(runtime::stdout_stream_symbol)) {
        return existing;
    }
    auto* ft = llvm::FunctionType::get(ctx.ptrType(), {}, false);
    return llvm::Function::Create(
        ft,
        llvm::Function::ExternalLinkage,
        runtime::stdout_stream_symbol,
        ctx.module()
    );
}

/** @brief Get (declaring if needed) the runtime accessor returning the stdin `FILE*` stream. */
static llvm::Function* getOrDeclareStdinStream(CodegenContext& ctx) {
    if (auto* existing = ctx.module().getFunction(runtime::stdin_stream_symbol)) {
        return existing;
    }
    auto* ft = llvm::FunctionType::get(ctx.ptrType(), {}, false);
    return llvm::Function::Create(
        ft,
        llvm::Function::ExternalLinkage,
        runtime::stdin_stream_symbol,
        ctx.module()
    );
}

/**
 * @brief Build a tagged port value from a `FILE*`, or `#f` if the pointer is
 *        null (i.e. the underlying `fopen` call failed).
 * @param file_ptr  Result of an `fopen`-family call.
 * @param port_type Tagged-value type byte to stamp on success (encodes
 *                   input/output/binary port kind).
 * @param name      Prefix used for generated basic block/value names.
 */
static llvm::Value* packFilePortOrFalse(CodegenContext& ctx,
                                         TaggedValueCodegen& tagged,
                                         llvm::Value* file_ptr,
                                         uint8_t port_type,
                                         const char* name,
                                         const char* error_on_unavailable = nullptr) {
    llvm::Function* current_func = ctx.builder().GetInsertBlock()->getParent();
    llvm::Value* is_null = ctx.builder().CreateICmpEQ(
        file_ptr, llvm::ConstantPointerNull::get(ctx.ptrType()),
        std::string(name) + "_is_null");

    llvm::BasicBlock* null_block = llvm::BasicBlock::Create(
        ctx.context(), std::string(name) + "_null", current_func);
    llvm::BasicBlock* port_block = llvm::BasicBlock::Create(
        ctx.context(), std::string(name) + "_port", current_func);
    llvm::BasicBlock* merge_block = llvm::BasicBlock::Create(
        ctx.context(), std::string(name) + "_merge", current_func);

    ctx.builder().CreateCondBr(is_null, null_block, port_block);

    ctx.builder().SetInsertPoint(null_block);
    llvm::Value* false_val = nullptr;
    llvm::BasicBlock* null_exit = nullptr;
    if (error_on_unavailable) {
        /* Capability denial is intentionally still represented by #f (the
         * capability-policy contract), while an allowed but missing file is
         * a real I/O error and must be catchable by Scheme code. */
        llvm::FunctionCallee allows_file_mode = ctx.module().getOrInsertFunction(
            "eshkol_capability_runtime_allows_file_mode",
            llvm::FunctionType::get(ctx.int32Type(), {ctx.ptrType()}, false));
        llvm::Value* mode = ctx.builder().CreateGlobalString("r");
        llvm::Value* capability_allowed = ctx.builder().CreateICmpNE(
            ctx.builder().CreateCall(allows_file_mode, {mode}),
            llvm::ConstantInt::get(ctx.int32Type(), 0));
        llvm::BasicBlock* unavailable = llvm::BasicBlock::Create(
            ctx.context(), std::string(name) + "_unavailable", current_func);
        llvm::BasicBlock* denied = llvm::BasicBlock::Create(
            ctx.context(), std::string(name) + "_denied", current_func);
        ctx.builder().CreateCondBr(capability_allowed, unavailable, denied);

        ctx.builder().SetInsertPoint(unavailable);
        ctx.emitRaise(error_on_unavailable);

        ctx.builder().SetInsertPoint(denied);
        false_val = tagged.packBool(llvm::ConstantInt::getFalse(ctx.context()));
        ctx.builder().CreateBr(merge_block);
        null_exit = ctx.builder().GetInsertBlock();
    } else {
        false_val = tagged.packBool(llvm::ConstantInt::getFalse(ctx.context()));
        ctx.builder().CreateBr(merge_block);
        null_exit = ctx.builder().GetInsertBlock();
    }

    ctx.builder().SetInsertPoint(port_block);
    llvm::FunctionCallee register_port = ctx.module().getOrInsertFunction(
        "eshkol_runtime_register_port",
        llvm::FunctionType::get(ctx.ptrType(),
            {ctx.ptrType(), ctx.int8Type(), ctx.int32Type()}, false));
    file_ptr = ctx.builder().CreateCall(register_port, {
        file_ptr, llvm::ConstantInt::get(ctx.int8Type(), port_type),
        llvm::ConstantInt::get(ctx.int32Type(), 0)},
        std::string(name) + "_registered");
    llvm::Value* file_ptr_int = ctx.builder().CreatePtrToInt(file_ptr, ctx.int64Type());
    llvm::Value* port_val = llvm::UndefValue::get(ctx.taggedValueType());
    port_val = ctx.builder().CreateInsertValue(port_val,
        llvm::ConstantInt::get(ctx.int8Type(), port_type), {0});
    port_val = ctx.builder().CreateInsertValue(port_val,
        llvm::ConstantInt::get(ctx.int8Type(), 0), {1});
    port_val = ctx.builder().CreateInsertValue(port_val,
        llvm::ConstantInt::get(ctx.int16Type(), 0), {2});
    port_val = ctx.builder().CreateInsertValue(port_val, file_ptr_int, {4});
    ctx.builder().CreateBr(merge_block);
    llvm::BasicBlock* port_exit = ctx.builder().GetInsertBlock();

    ctx.builder().SetInsertPoint(merge_block);
    llvm::PHINode* result = ctx.builder().CreatePHI(ctx.taggedValueType(), 2,
        std::string(name) + "_result");
    result->addIncoming(false_val, null_exit);
    result->addIncoming(port_val, port_exit);
    return result;
}

/**
 * @brief Codegen for R7RS `(open-input-file filename)`: calls `fopen` in
 *        "r" mode and packs the result as an input file port (or #f on failure).
 */
llvm::Value* StringIOCodegen::openInputFile(const eshkol_operations_t* op,
                                             bool wrapper_uses_first_argument) {
    if (!codegen_typed_ast_callback_ || !typed_to_tagged_callback_) {
        eshkol_warn("StringIOCodegen::openInputFile - callbacks not set");
        return tagged_.packNull();
    }

    if ((!wrapper_uses_first_argument && op->call_op.num_vars != 1) ||
        (wrapper_uses_first_argument && op->call_op.num_vars < 1)) {
        eshkol_arity_error_current("open-input-file requires exactly 1 argument");
        return nullptr;
    }

    llvm::Function* fopen_func = getOrDeclareFopen(ctx_);
    if (!fopen_func) return nullptr;

    // Get filename argument (should be a string)
    void* tv_ptr = codegen_typed_ast_callback_(&op->call_op.variables[0], callback_context_);
    if (!tv_ptr) return nullptr;

    llvm::Value* tagged = typed_to_tagged_callback_(tv_ptr, callback_context_);
    if (!tagged) return nullptr;

    llvm::Function* current_func = ctx_.builder().GetInsertBlock()->getParent();
    llvm::BasicBlock* invalid_path = llvm::BasicBlock::Create(
        ctx_.context(), "open_input_invalid_path", current_func);
    llvm::BasicBlock* valid_path = llvm::BasicBlock::Create(
        ctx_.context(), "open_input_valid_path", current_func);
    ctx_.builder().CreateCondBr(tagged_.isString(tagged), valid_path, invalid_path);
    ctx_.builder().SetInsertPoint(invalid_path);
    ctx_.emitRaise("open-input-file: expected a string path");
    ctx_.builder().SetInsertPoint(valid_path);

    llvm::Value* filename_ptr = ctx_.builder().CreateIntToPtr(
        ctx_.builder().CreateExtractValue(tagged, {4}),
        ctx_.ptrType());

    // Call fopen with "r" mode
    llvm::Value* mode = createString("r");
    llvm::Value* file_ptr = ctx_.builder().CreateCall(fopen_func, {filename_ptr, mode});

    return packFilePortOrFalse(ctx_, tagged_, file_ptr,
        ESHKOL_VALUE_HEAP_PTR | 0x10, "open_input_file",
        "open-input-file: cannot open file");
}

// Shared body for open-output-file (mode="w") and
// open-output-file-append (mode="a"). Bug Q (2026-04-23) added the
// append variant for write-ahead logs; the only difference from the
// truncating form is the fopen mode passed.
llvm::Value* StringIOCodegen::openOutputFile(const eshkol_operations_t* op,
                                              bool wrapper_uses_first_argument) {
    return openOutputFileImpl(op, "w", "open-output-file",
                              wrapper_uses_first_argument);
}

/** @brief Codegen for `(open-output-file-append filename)`: opens in "a" (append) mode. */
llvm::Value* StringIOCodegen::openOutputFileAppend(const eshkol_operations_t* op) {
    return openOutputFileImpl(op, "a", "open-output-file-append", false);
}

/**
 * @brief Shared implementation for open-output-file and
 *        open-output-file-append: validates arity, calls `fopen` with the
 *        given @p mode_str, and packs the result as an output file port.
 */
llvm::Value* StringIOCodegen::openOutputFileImpl(const eshkol_operations_t* op,
                                                  const char* mode_str,
                                                  const char* scheme_name,
                                                  bool wrapper_uses_first_argument) {
    if (!codegen_typed_ast_callback_ || !typed_to_tagged_callback_) {
        eshkol_warn("StringIOCodegen::%s - callbacks not set", scheme_name);
        return tagged_.packNull();
    }

    if ((!wrapper_uses_first_argument && op->call_op.num_vars != 1) ||
        (wrapper_uses_first_argument && op->call_op.num_vars < 1)) {
        eshkol_arity_error_current("%s requires exactly 1 argument", scheme_name);
        return nullptr;
    }

    llvm::Function* fopen_func = getOrDeclareFopen(ctx_);
    if (!fopen_func) return nullptr;

    void* tv_ptr = codegen_typed_ast_callback_(&op->call_op.variables[0], callback_context_);
    if (!tv_ptr) return nullptr;

    llvm::Value* tagged = typed_to_tagged_callback_(tv_ptr, callback_context_);
    if (!tagged) return nullptr;

    llvm::Value* filename_ptr = ctx_.builder().CreateIntToPtr(
        ctx_.builder().CreateExtractValue(tagged, {4}),
        ctx_.ptrType());

    llvm::Value* mode = createString(mode_str);
    llvm::Value* file_ptr = ctx_.builder().CreateCall(fopen_func, {filename_ptr, mode});

    // Pack as a tagged value with output port type.
    // NOTE: Use 0x40 instead of 0x20 because CONS_PTR=32=0x20, so 32|0x20=32!
    return packFilePortOrFalse(ctx_, tagged_, file_ptr,
        ESHKOL_VALUE_HEAP_PTR | 0x40, "open_output_file");
}

/**
 * @brief Codegen for R7RS `(read-line [port])`.
 *
 * Reads a line via `fgets` into a function-entry-hoisted scratch buffer,
 * strips a trailing newline if present, and copies the result into a
 * freshly right-sized header-tagged string. Returns the eof-object
 * (type byte 0xFF) if `fgets` hits EOF immediately.
 */
llvm::Value* StringIOCodegen::readLine(const eshkol_operations_t* op) {
    if (!codegen_typed_ast_callback_ || !typed_to_tagged_callback_) {
        eshkol_warn("StringIOCodegen::readLine - callbacks not set");
        return tagged_.packNull();
    }

    if (op->call_op.num_vars > 1) {
        eshkol_warn("read-line requires 0 or 1 arguments");
        return nullptr;
    }

    llvm::Function* fgets_func = getOrDeclareFgets(ctx_);
    llvm::Function* strlen_func = ctx_.funcs().getStrlen();
    if (!fgets_func || !strlen_func) return nullptr;

    // Get port argument or default to stdin
    llvm::Value* file_ptr;
    if (op->call_op.num_vars == 1) {
        void* tv_ptr = codegen_typed_ast_callback_(&op->call_op.variables[0], callback_context_);
        if (!tv_ptr) return nullptr;
        llvm::Value* tagged = typed_to_tagged_callback_(tv_ptr, callback_context_);
        if (!tagged) return nullptr;

        /* `open-input-file` deliberately returns #f when the capability
         * policy denies the read.  A failed open must not then reach fgets as
         * a null FILE*: turn every non-input-port argument into the same
         * catchable condition used by the other runtime guards. */
        llvm::Value* type_tag = tagged_.getType(tagged);
        llvm::Value* port_bits = ctx_.builder().CreateAnd(type_tag,
            llvm::ConstantInt::get(ctx_.int8Type(),
                ESHKOL_VALUE_HEAP_PTR | ESHKOL_PORT_ANY_FLAG));
        llvm::Value* is_input_port = ctx_.builder().CreateICmpEQ(port_bits,
            llvm::ConstantInt::get(ctx_.int8Type(),
                ESHKOL_VALUE_HEAP_PTR | ESHKOL_PORT_INPUT_FLAG));

        llvm::Function* current_func = ctx_.builder().GetInsertBlock()->getParent();
        llvm::BasicBlock* invalid_port = llvm::BasicBlock::Create(
            ctx_.context(), "read_line_invalid_port", current_func);
        llvm::BasicBlock* valid_port = llvm::BasicBlock::Create(
            ctx_.context(), "read_line_valid_port", current_func);
        ctx_.builder().CreateCondBr(is_input_port, valid_port, invalid_port);
        ctx_.builder().SetInsertPoint(invalid_port);
        ctx_.emitRaise("read-line: expected an open input port");
        ctx_.builder().SetInsertPoint(valid_port);

        llvm::Value* file_ptr_int = ctx_.builder().CreateExtractValue(tagged, {4});
        file_ptr = ctx_.builder().CreateIntToPtr(file_ptr_int, ctx_.ptrType());
    } else {
        file_ptr = getStdin(ctx_);
    }

    // ESH-0214: read into a fixed-size SCRATCH stack buffer instead of an
    // arena allocation, and only arena-allocate the final, right-sized
    // string once the real line length is known. Two independent problems
    // motivated this:
    //  1. The old code always reserved 1024 arena bytes per call regardless
    //     of actual line length, so a hot read-line loop churned ~1KB/call
    //     of arena garbage even for short lines -- wasteful, and (before the
    //     with-region fixes elsewhere in this change) unreclaimable.
    //  2. The scratch buffer is hoisted to the function's ENTRY block (the
    //     same fix applied to codegenWithRegion): an `alloca` placed at a
    //     loop-body insertion point re-executes -- and re-adjusts the stack
    //     pointer -- on every dynamic iteration, since named-let/do loops
    //     compile to an in-function branch back to a loop header rather than
    //     a real per-iteration call frame. Hoisting to the entry block makes
    //     the scratch buffer a single, reused slot for the whole function
    //     activation instead of an unbounded per-iteration stack leak.
    llvm::Value* scratch_buffer;
    {
        llvm::Function* entry_func = ctx_.builder().GetInsertBlock()->getParent();
        llvm::IRBuilderBase::InsertPoint saved_entry_ip = ctx_.builder().saveIP();
        if (entry_func && !entry_func->empty()) {
            llvm::BasicBlock& entry_bb = entry_func->getEntryBlock();
            ctx_.builder().SetInsertPoint(&entry_bb, entry_bb.begin());
        }
        llvm::ArrayType* scratch_type = llvm::ArrayType::get(ctx_.int8Type(), 1024);
        scratch_buffer = ctx_.builder().CreateAlloca(scratch_type, nullptr, "readline_scratch");
        ctx_.builder().restoreIP(saved_entry_ip);
    }
    llvm::Value* buffer = scratch_buffer;
    llvm::Value* arena_ptr = ctx_.currentArena();

    // Call fgets
    llvm::Value* result_ptr = ctx_.builder().CreateCall(fgets_func, {
        buffer,
        llvm::ConstantInt::get(ctx_.int32Type(), 1024),
        file_ptr
    });

    // Check if fgets returned NULL (EOF or error)
    llvm::Function* current_func = ctx_.builder().GetInsertBlock()->getParent();
    llvm::BasicBlock* eof_block = llvm::BasicBlock::Create(ctx_.context(), "read_eof", current_func);
    llvm::BasicBlock* success_block = llvm::BasicBlock::Create(ctx_.context(), "read_success", current_func);
    llvm::BasicBlock* done_block = llvm::BasicBlock::Create(ctx_.context(), "read_done", current_func);

    llvm::Value* is_null = ctx_.builder().CreateICmpEQ(result_ptr,
        llvm::ConstantPointerNull::get(ctx_.ptrType()));
    ctx_.builder().CreateCondBr(is_null, eof_block, success_block);

    // EOF case: return eof-object (tagged value with type 0xFF)
    ctx_.builder().SetInsertPoint(eof_block);
    llvm::Value* eof_result = llvm::UndefValue::get(ctx_.taggedValueType());
    eof_result = ctx_.builder().CreateInsertValue(eof_result,
        llvm::ConstantInt::get(ctx_.int8Type(), 0xFF), {0}); // type = eof-object
    eof_result = ctx_.builder().CreateInsertValue(eof_result,
        llvm::ConstantInt::get(ctx_.int8Type(), 0), {1});
    eof_result = ctx_.builder().CreateInsertValue(eof_result,
        llvm::ConstantInt::get(ctx_.int16Type(), 0), {2});
    eof_result = ctx_.builder().CreateInsertValue(eof_result,
        llvm::ConstantInt::get(ctx_.int64Type(), 0), {4}); // data at index 4
    ctx_.builder().CreateBr(done_block);

    // Success case: strip newline and return string
    ctx_.builder().SetInsertPoint(success_block);

    // Get string length
    llvm::Value* len = strlenAsInt64(ctx_, strlen_func, buffer,
                                     "readline_len_i64");

    // Strip trailing newline if present
    llvm::Value* last_idx = ctx_.builder().CreateSub(len, llvm::ConstantInt::get(ctx_.int64Type(), 1));
    llvm::Value* last_char_ptr = ctx_.builder().CreateGEP(ctx_.int8Type(), buffer, last_idx);
    llvm::Value* last_char = ctx_.builder().CreateLoad(ctx_.int8Type(), last_char_ptr);
    llvm::Value* is_newline = ctx_.builder().CreateICmpEQ(last_char, llvm::ConstantInt::get(ctx_.int8Type(), '\n'));

    llvm::BasicBlock* strip_block = llvm::BasicBlock::Create(ctx_.context(), "strip_newline", current_func);
    llvm::BasicBlock* no_strip_block = llvm::BasicBlock::Create(ctx_.context(), "no_strip", current_func);
    ctx_.builder().CreateCondBr(is_newline, strip_block, no_strip_block);

    ctx_.builder().SetInsertPoint(strip_block);
    ctx_.builder().CreateStore(llvm::ConstantInt::get(ctx_.int8Type(), 0), last_char_ptr);
    // Strip the newline byte from the recorded length too — `len` is now
    // the count of bytes BEFORE the trailing '\n'.
    llvm::Value* len_after_strip = ctx_.builder().CreateSub(len,
        llvm::ConstantInt::get(ctx_.int64Type(), 1));
    ctx_.builder().CreateBr(no_strip_block);
    llvm::BasicBlock* strip_exit = ctx_.builder().GetInsertBlock();

    ctx_.builder().SetInsertPoint(no_strip_block);
    // Final length is either len (no newline) or len-1 (newline stripped).
    llvm::PHINode* final_len = ctx_.builder().CreatePHI(ctx_.int64Type(), 2, "rl_final_len");
    final_len->addIncoming(len, success_block);
    final_len->addIncoming(len_after_strip, strip_exit);

    // ESH-0214: allocate the FINAL string sized to the real line length
    // (not the 1024-byte scratch capacity) and copy the content out of the
    // reused scratch buffer. arena_allocate_string_with_header(len) reserves
    // len+1 bytes and initializes header.size = len+1 itself, so there is no
    // separate header-patch step needed here (the old code had to patch
    // header.size after the fact because it materialized the *scratch*
    // buffer itself as the string; now the string is a fresh, right-sized
    // allocation).
    llvm::Value* out_buffer = ctx_.builder().CreateCall(
        ctx_.memory().getArenaAllocateStringWithHeader(), {arena_ptr, final_len});
    llvm::Function* memcpy_func = ctx_.funcs().getMemcpy();
    ctx_.builder().CreateCall(memcpy_func, {out_buffer, buffer, final_len});
    llvm::Value* nul_ptr = ctx_.builder().CreateGEP(ctx_.int8Type(), out_buffer, final_len);
    ctx_.builder().CreateStore(llvm::ConstantInt::get(ctx_.int8Type(), 0), nul_ptr);

    // Pack string as tagged value (consolidated HEAP_PTR)
    llvm::Value* buffer_int = ctx_.builder().CreatePtrToInt(out_buffer, ctx_.int64Type());
    llvm::Value* str_result = llvm::UndefValue::get(ctx_.taggedValueType());
    str_result = ctx_.builder().CreateInsertValue(str_result,
        llvm::ConstantInt::get(ctx_.int8Type(), ESHKOL_VALUE_HEAP_PTR), {0});
    str_result = ctx_.builder().CreateInsertValue(str_result,
        llvm::ConstantInt::get(ctx_.int8Type(), 0), {1});
    str_result = ctx_.builder().CreateInsertValue(str_result,
        llvm::ConstantInt::get(ctx_.int16Type(), 0), {2});
    str_result = ctx_.builder().CreateInsertValue(str_result, buffer_int, {4}); // data at index 4
    ctx_.builder().CreateBr(done_block);

    // Done block with PHI
    ctx_.builder().SetInsertPoint(done_block);
    llvm::PHINode* phi = ctx_.builder().CreatePHI(ctx_.taggedValueType(), 2, "read_result");
    phi->addIncoming(eof_result, eof_block);
    phi->addIncoming(str_result, no_strip_block);

    return phi;
}

/**
 * @brief Codegen for R7RS `(read-string k [port])`.
 *
 * Allocates a k+1 byte header-tagged buffer, reads up to k bytes via
 * `fread`, NUL-terminates and truncates the header's recorded size to the
 * actual bytes read, and returns the eof-object if zero bytes were read.
 */
llvm::Value* StringIOCodegen::readString(const eshkol_operations_t* op) {
    if (!codegen_typed_ast_callback_ || !typed_to_tagged_callback_) {
        eshkol_warn("StringIOCodegen::readString - callbacks not set");
        return tagged_.packNull();
    }

    // (read-string k) or (read-string k port)
    if (op->call_op.num_vars < 1 || op->call_op.num_vars > 2) {
        eshkol_warn("read-string requires 1 or 2 arguments");
        return nullptr;
    }

    // Get k (number of characters to read)
    void* k_tv_ptr = codegen_typed_ast_callback_(&op->call_op.variables[0], callback_context_);
    if (!k_tv_ptr) return nullptr;
    llvm::Value* k_tagged = typed_to_tagged_callback_(k_tv_ptr, callback_context_);
    if (!k_tagged) return nullptr;
    llvm::Value* k_val = ctx_.builder().CreateExtractValue(k_tagged, {4}); // int64 count

    // Get port (optional, defaults to stdin)
    llvm::Value* file_ptr;
    if (op->call_op.num_vars == 2) {
        void* port_tv = codegen_typed_ast_callback_(&op->call_op.variables[1], callback_context_);
        if (!port_tv) return nullptr;
        llvm::Value* port_tagged = typed_to_tagged_callback_(port_tv, callback_context_);
        if (!port_tagged) return nullptr;
        file_ptr = portFileOrRaise(ctx_, port_tagged, ESHKOL_PORT_INPUT_FLAG, "read-string");
    } else {
        file_ptr = getStdin(ctx_);
    }

    // Declare fread: size_t fread(void* ptr, size_t size, size_t count, FILE* stream)
    llvm::Function* fread_func = ctx_.module().getFunction("fread");
    if (!fread_func) {
        auto* ft = llvm::FunctionType::get(ctx_.int64Type(),
            {ctx_.ptrType(), ctx_.int64Type(), ctx_.int64Type(), ctx_.ptrType()}, false);
        fread_func = llvm::Function::Create(ft, llvm::Function::ExternalLinkage, "fread", ctx_.module());
    }

    // Allocate buffer: k+1 bytes (for null terminator)
    llvm::Value* buf_size = ctx_.builder().CreateAdd(k_val,
        llvm::ConstantInt::get(ctx_.int64Type(), 1));
    llvm::Value* arena_ptr = ctx_.currentArena();
    llvm::Value* buffer = ctx_.builder().CreateCall(
        ctx_.memory().getArenaAllocateStringWithHeader(), {arena_ptr, buf_size});

    // Call fread(buffer, 1, k, file_ptr)
    llvm::Value* bytes_read = ctx_.builder().CreateCall(fread_func, {
        buffer,
        llvm::ConstantInt::get(ctx_.int64Type(), 1),
        k_val,
        file_ptr
    }, "bytes_read");

    // Null-terminate the buffer at bytes_read position
    llvm::Value* term_ptr = ctx_.builder().CreateGEP(ctx_.int8Type(), buffer, bytes_read);
    ctx_.builder().CreateStore(llvm::ConstantInt::get(ctx_.int8Type(), 0), term_ptr);

    // Truncate header.size to actual bytes_read+1 (data_size includes NUL).
    // The allocation reserved k+2 bytes; reading less leaves uninitialised
    // payload past `bytes_read` that string-length / string-ref must not
    // see (#226 / NUL-preservation fix exposed this latent buffer over-
    // allocation pattern).
    {
        llvm::Value* new_size = ctx_.builder().CreateAdd(bytes_read,
            llvm::ConstantInt::get(ctx_.int64Type(), 1));
        llvm::Value* new_size_i32 = ctx_.builder().CreateTrunc(new_size,
            llvm::Type::getInt32Ty(ctx_.context()));
        llvm::Value* size_field_ptr = ctx_.builder().CreateGEP(
            ctx_.int8Type(), buffer,
            llvm::ConstantInt::get(ctx_.int64Type(), eshkol::CodegenContext::headerFieldOffset(eshkol::CodegenContext::ObjectHeaderField::Size)));
        ctx_.builder().CreateStore(new_size_i32, size_field_ptr);
    }

    // Check if 0 bytes read (EOF)
    llvm::Function* current_func = ctx_.builder().GetInsertBlock()->getParent();
    llvm::BasicBlock* eof_block = llvm::BasicBlock::Create(ctx_.context(), "rs_eof", current_func);
    llvm::BasicBlock* success_block = llvm::BasicBlock::Create(ctx_.context(), "rs_success", current_func);
    llvm::BasicBlock* done_block = llvm::BasicBlock::Create(ctx_.context(), "rs_done", current_func);

    llvm::Value* is_eof = ctx_.builder().CreateICmpEQ(bytes_read,
        llvm::ConstantInt::get(ctx_.int64Type(), 0));
    ctx_.builder().CreateCondBr(is_eof, eof_block, success_block);

    // EOF: return eof-object
    ctx_.builder().SetInsertPoint(eof_block);
    llvm::Value* eof_result = llvm::UndefValue::get(ctx_.taggedValueType());
    eof_result = ctx_.builder().CreateInsertValue(eof_result,
        llvm::ConstantInt::get(ctx_.int8Type(), 0xFF), {0});
    eof_result = ctx_.builder().CreateInsertValue(eof_result,
        llvm::ConstantInt::get(ctx_.int8Type(), 0), {1});
    eof_result = ctx_.builder().CreateInsertValue(eof_result,
        llvm::ConstantInt::get(ctx_.int16Type(), 0), {2});
    eof_result = ctx_.builder().CreateInsertValue(eof_result,
        llvm::ConstantInt::get(ctx_.int64Type(), 0), {4});
    ctx_.builder().CreateBr(done_block);

    // Success: return string
    ctx_.builder().SetInsertPoint(success_block);
    llvm::Value* buffer_int = ctx_.builder().CreatePtrToInt(buffer, ctx_.int64Type());
    llvm::Value* str_result = llvm::UndefValue::get(ctx_.taggedValueType());
    str_result = ctx_.builder().CreateInsertValue(str_result,
        llvm::ConstantInt::get(ctx_.int8Type(), ESHKOL_VALUE_HEAP_PTR), {0});
    str_result = ctx_.builder().CreateInsertValue(str_result,
        llvm::ConstantInt::get(ctx_.int8Type(), 0), {1});
    str_result = ctx_.builder().CreateInsertValue(str_result,
        llvm::ConstantInt::get(ctx_.int16Type(), 0), {2});
    str_result = ctx_.builder().CreateInsertValue(str_result, buffer_int, {4});
    ctx_.builder().CreateBr(done_block);

    // PHI merge
    ctx_.builder().SetInsertPoint(done_block);
    llvm::PHINode* phi = ctx_.builder().CreatePHI(ctx_.taggedValueType(), 2, "rs_result");
    phi->addIncoming(eof_result, eof_block);
    phi->addIncoming(str_result, success_block);

    return phi;
}

/** @brief Codegen for R7RS `(close-port port)`: closes via the lifecycle registry. */
llvm::Value* StringIOCodegen::closePort(const eshkol_operations_t* op) {
    if (!codegen_typed_ast_callback_ || !typed_to_tagged_callback_) {
        eshkol_warn("StringIOCodegen::closePort - callbacks not set");
        return tagged_.packNull();
    }

    if (op->call_op.num_vars != 1) {
        eshkol_arity_error_current("close-port requires exactly 1 argument");
        return nullptr;
    }

    // Get port argument
    void* tv_ptr = codegen_typed_ast_callback_(&op->call_op.variables[0], callback_context_);
    if (!tv_ptr) return nullptr;

    llvm::Value* tagged = typed_to_tagged_callback_(tv_ptr, callback_context_);
    if (!tagged) return nullptr;

    llvm::Value* file_ptr_int = ctx_.builder().CreateExtractValue(tagged, {4});
    llvm::Value* file_ptr = ctx_.builder().CreateIntToPtr(file_ptr_int, ctx_.ptrType());

    llvm::FunctionCallee close_func = ctx_.module().getOrInsertFunction(
        "eshkol_runtime_close_port",
        llvm::FunctionType::get(ctx_.int32Type(), {ctx_.ptrType()}, false));
    ctx_.builder().CreateCall(close_func, {file_ptr});

    // Return void as tagged value (0)
    return tagged_.packInt64(llvm::ConstantInt::get(ctx_.int64Type(), 0), true);
}

/** @brief Codegen for R7RS `(eof-object? obj)`: tests whether the tagged value's type byte is 0xFF. */
llvm::Value* StringIOCodegen::eofObject(const eshkol_operations_t* op) {
    if (!codegen_typed_ast_callback_ || !typed_to_tagged_callback_) {
        eshkol_warn("StringIOCodegen::eofObject - callbacks not set");
        return tagged_.packNull();
    }

    if (op->call_op.num_vars != 1) {
        eshkol_arity_error_current("eof-object? requires exactly 1 argument");
        return nullptr;
    }

    // Get argument
    void* tv_ptr = codegen_typed_ast_callback_(&op->call_op.variables[0], callback_context_);
    if (!tv_ptr) return nullptr;

    llvm::Value* tagged = typed_to_tagged_callback_(tv_ptr, callback_context_);
    if (!tagged) return nullptr;

    llvm::Value* type_byte = ctx_.builder().CreateExtractValue(tagged, {0});

    // Check if type is 0xFF (eof-object)
    llvm::Value* is_eof = ctx_.builder().CreateICmpEQ(type_byte,
        llvm::ConstantInt::get(ctx_.int8Type(), 0xFF));

    return tagged_.packBool(is_eof);
}

/** @brief Codegen for R7RS `(write-string s [port])`: calls `eshkol_fputs` on the string pointer. */
llvm::Value* StringIOCodegen::writeString(const eshkol_operations_t* op) {
    if (!codegen_typed_ast_callback_ || !typed_to_tagged_callback_) {
        eshkol_warn("StringIOCodegen::writeString - callbacks not set");
        return tagged_.packNull();
    }

    if (op->call_op.num_vars < 1 || op->call_op.num_vars > 2) {
        eshkol_warn("write-string requires 1 or 2 arguments");
        return nullptr;
    }

    llvm::Function* fputs_func = getOrDeclareFputs(ctx_);
    if (!fputs_func) return nullptr;

    // Get string argument
    void* str_tv = codegen_typed_ast_callback_(&op->call_op.variables[0], callback_context_);
    if (!str_tv) return nullptr;
    llvm::Value* str_tagged = typed_to_tagged_callback_(str_tv, callback_context_);
    if (!str_tagged) return nullptr;

    // Extract string pointer
    llvm::Value* str_ptr = ctx_.builder().CreateIntToPtr(
        ctx_.builder().CreateExtractValue(str_tagged, {4}), ctx_.ptrType());

    llvm::Value* file_ptr;
    if (op->call_op.num_vars == 2) {
        // Get port argument
        void* port_tv = codegen_typed_ast_callback_(&op->call_op.variables[1], callback_context_);
        if (!port_tv) return nullptr;
        llvm::Value* port_tagged = typed_to_tagged_callback_(port_tv, callback_context_);
        if (!port_tagged) return nullptr;

        file_ptr = portFileOrRaise(ctx_, port_tagged, ESHKOL_PORT_OUTPUT_FLAG, "write-string");
    } else {
        // Write to stdout
        file_ptr = getStdout(ctx_);
    }

    // Call fputs
    ctx_.builder().CreateCall(fputs_func, {str_ptr, file_ptr});

    // Return void as tagged value (0)
    return tagged_.packInt64(llvm::ConstantInt::get(ctx_.int64Type(), 0), true);
}

/**
 * @brief Codegen for `(write-line str [port])`: writes the string followed
 *        by a newline (unspecified return value).
 */
llvm::Value* StringIOCodegen::writeLine(const eshkol_operations_t* op) {
    if (!codegen_typed_ast_callback_ || !typed_to_tagged_callback_) {
        eshkol_warn("StringIOCodegen::writeLine - callbacks not set");
        return tagged_.packNull();
    }

    if (op->call_op.num_vars < 1 || op->call_op.num_vars > 2) {
        eshkol_warn("write-line requires 1 or 2 arguments");
        return nullptr;
    }

    llvm::Function* fputs_func = getOrDeclareFputs(ctx_);
    llvm::Function* fputc_func = getOrDeclareFputc(ctx_);
    if (!fputs_func || !fputc_func) return nullptr;

    // Get string argument
    void* str_tv_ptr = codegen_typed_ast_callback_(&op->call_op.variables[0], callback_context_);
    if (!str_tv_ptr) return nullptr;

    llvm::Value* tagged_str = typed_to_tagged_callback_(str_tv_ptr, callback_context_);
    if (!tagged_str) return nullptr;

    llvm::Value* str_ptr = ctx_.builder().CreateIntToPtr(
        tagged_.unpackInt64(tagged_str),
        ctx_.ptrType());

    llvm::Value* file_ptr;
    if (op->call_op.num_vars == 2) {
        // Get port argument
        void* port_tv_ptr = codegen_typed_ast_callback_(&op->call_op.variables[1], callback_context_);
        if (!port_tv_ptr) return nullptr;

        llvm::Value* tagged_port = typed_to_tagged_callback_(port_tv_ptr, callback_context_);
        if (!tagged_port) return nullptr;

        file_ptr = portFileOrRaise(ctx_, tagged_port, ESHKOL_PORT_OUTPUT_FLAG, "write-line");
    } else {
        // Write to stdout
        file_ptr = getStdout(ctx_);
    }

    // Call fputs for string, then fputc for newline
    ctx_.builder().CreateCall(fputs_func, {str_ptr, file_ptr});
    ctx_.builder().CreateCall(fputc_func, {
        llvm::ConstantInt::get(ctx_.int32Type(), '\n'),
        file_ptr
    });

    // Return void as tagged value (0)
    return tagged_.packInt64(llvm::ConstantInt::get(ctx_.int64Type(), 0), true);
}

/** @brief Codegen for `(write-char char [port])`: writes one char via `fputc` (unspecified return value). */
llvm::Value* StringIOCodegen::writeChar(const eshkol_operations_t* op) {
    if (!codegen_typed_ast_callback_ || !typed_to_tagged_callback_) {
        eshkol_warn("StringIOCodegen::writeChar - callbacks not set");
        return tagged_.packNull();
    }

    if (op->call_op.num_vars < 1 || op->call_op.num_vars > 2) {
        eshkol_warn("write-char requires 1 or 2 arguments");
        return nullptr;
    }

    llvm::Function* fputc_func = getOrDeclareFputc(ctx_);
    if (!fputc_func) return nullptr;

    // Get char argument
    void* char_tv_ptr = codegen_typed_ast_callback_(&op->call_op.variables[0], callback_context_);
    if (!char_tv_ptr) return nullptr;

    // Extract raw LLVM value from TypedValue
    llvm::Value* char_llvm_val = *reinterpret_cast<llvm::Value**>(char_tv_ptr);
    if (!char_llvm_val) return nullptr;

    llvm::Value* char_val;
    if (char_llvm_val->getType()->isIntegerTy(64)) {
        char_val = ctx_.builder().CreateTrunc(char_llvm_val, ctx_.int32Type());
    } else if (char_llvm_val->getType()->isIntegerTy(32)) {
        char_val = char_llvm_val;
    } else {
        // Handle tagged value
        llvm::Value* tagged = typed_to_tagged_callback_(char_tv_ptr, callback_context_);
        if (!tagged) return nullptr;
        llvm::Value* data = tagged_.unpackInt64(tagged);
        char_val = ctx_.builder().CreateTrunc(data, ctx_.int32Type());
    }

    llvm::Value* file_ptr;
    if (op->call_op.num_vars == 2) {
        // Get port argument
        void* port_tv_ptr = codegen_typed_ast_callback_(&op->call_op.variables[1], callback_context_);
        if (!port_tv_ptr) return nullptr;

        llvm::Value* tagged_port = typed_to_tagged_callback_(port_tv_ptr, callback_context_);
        if (!tagged_port) return nullptr;

        file_ptr = portFileOrRaise(ctx_, tagged_port, ESHKOL_PORT_OUTPUT_FLAG, "write-char");
    } else {
        // Write to stdout
        file_ptr = getStdout(ctx_);
    }

    // Call fputc
    ctx_.builder().CreateCall(fputc_func, {char_val, file_ptr});

    // Return void as tagged value (0)
    return tagged_.packInt64(llvm::ConstantInt::get(ctx_.int64Type(), 0), true);
}

/** @brief Codegen for `(flush-output-port port)`: calls libc `fflush` on the port's `FILE*` (unspecified return value). */
llvm::Value* StringIOCodegen::flushOutputPort(const eshkol_operations_t* op) {
    if (!codegen_typed_ast_callback_ || !typed_to_tagged_callback_) {
        eshkol_warn("StringIOCodegen::flushOutputPort - callbacks not set");
        return tagged_.packNull();
    }

    if (op->call_op.num_vars != 1) {
        eshkol_arity_error_current("flush-output-port requires exactly 1 argument");
        return nullptr;
    }

    llvm::Function* fflush_func = getOrDeclareFflush(ctx_);
    if (!fflush_func) return nullptr;

    // Get port argument
    void* port_tv_ptr = codegen_typed_ast_callback_(&op->call_op.variables[0], callback_context_);
    if (!port_tv_ptr) return nullptr;

    llvm::Value* tagged = typed_to_tagged_callback_(port_tv_ptr, callback_context_);
    if (!tagged) return nullptr;

    llvm::Value* file_ptr = ctx_.builder().CreateIntToPtr(
        tagged_.unpackInt64(tagged),
        ctx_.ptrType());

    // Call fflush
    ctx_.builder().CreateCall(fflush_func, {file_ptr});

    // Return void as tagged value (0)
    return tagged_.packInt64(llvm::ConstantInt::get(ctx_.int64Type(), 0), true);
}

// === Character Operations ===

/** @brief Codegen for R7RS `(char->integer c)`: unpacks the char's codepoint and repacks it as an exact integer. */
llvm::Value* StringIOCodegen::charToInteger(const eshkol_operations_t* op) {
    if (!codegen_ast_callback_) {
        eshkol_warn("StringIOCodegen::charToInteger - callbacks not set");
        return tagged_.packNull();
    }

    if (op->call_op.num_vars != 1) {
        eshkol_arity_error_current("char->integer requires exactly 1 argument");
        return nullptr;
    }

    llvm::Value* arg = codegen_ast_callback_(&op->call_op.variables[0], callback_context_);
    if (!arg) return nullptr;

    // Extract the integer value from the char's data field
    llvm::Value* char_val = tagged_.unpackInt64(arg);
    return tagged_.packInt64(char_val, true);
}

/** @brief Codegen for R7RS `(integer->char n)`: packs the raw integer as a CHAR tagged value. */
llvm::Value* StringIOCodegen::integerToChar(const eshkol_operations_t* op) {
    if (!codegen_typed_ast_callback_) {
        eshkol_warn("StringIOCodegen::integerToChar - callbacks not set");
        return tagged_.packNull();
    }

    if (op->call_op.num_vars != 1) {
        eshkol_arity_error_current("integer->char requires exactly 1 argument");
        return nullptr;
    }

    // Get typed value via callback to get raw integer
    void* tv_ptr = codegen_typed_ast_callback_(&op->call_op.variables[0], callback_context_);
    if (!tv_ptr) return nullptr;

    // Extract raw LLVM value from TypedValue
    llvm::Value* int_val = *reinterpret_cast<llvm::Value**>(tv_ptr);
    if (!int_val) return nullptr;

    // Pack as character
    return tagged_.packChar(int_val);
}

/**
 * @brief Codegen for R7RS character comparison predicates
 *        (`char=?`/`char<?`/`char>?`/`char<=?`/`char>=?`), comparing raw
 *        codepoint values per @p cmp_type ("eq"/"lt"/"gt"/"le"/"ge").
 */
llvm::Value* StringIOCodegen::charCompare(const eshkol_operations_t* op, const std::string& cmp_type) {
    if (!codegen_ast_callback_) {
        eshkol_warn("StringIOCodegen::charCompare - callbacks not set");
        return tagged_.packNull();
    }

    if (op->call_op.num_vars < 2) {
        eshkol_arity_error_current("Character comparison requires at least 2 arguments");
        return nullptr;
    }

    // Lower every argument once before emitting any pair comparison. Besides
    // matching Scheme's call evaluation order, this keeps side effects from
    // being repeated by the chain.
    std::vector<llvm::Value*> chars;
    chars.reserve(op->call_op.num_vars);
    for (int i = 0; i < op->call_op.num_vars; ++i) {
        llvm::Value* arg = codegen_ast_callback_(&op->call_op.variables[i], callback_context_);
        if (!arg) return nullptr;
        chars.push_back(tagged_.unpackInt64(arg));
    }

    llvm::Value* result = llvm::ConstantInt::getTrue(ctx_.context());
    for (size_t i = 1; i < chars.size(); ++i) {
        llvm::Value* left = chars[i - 1];
        llvm::Value* right = chars[i];
        llvm::Value* pair_result;
        if (cmp_type == "eq") pair_result = ctx_.builder().CreateICmpEQ(left, right);
        else if (cmp_type == "lt") pair_result = ctx_.builder().CreateICmpSLT(left, right);
        else if (cmp_type == "gt") pair_result = ctx_.builder().CreateICmpSGT(left, right);
        else if (cmp_type == "le") pair_result = ctx_.builder().CreateICmpSLE(left, right);
        else if (cmp_type == "ge") pair_result = ctx_.builder().CreateICmpSGE(left, right);
        else pair_result = llvm::ConstantInt::getFalse(ctx_.context());
        result = ctx_.builder().CreateAnd(result, pair_result);
    }
    return tagged_.packBool(result);
}

/*
 * R7RS case-insensitive character comparisons.  Each operand is
 * folded to its case-equivalent (lowercase for ASCII) before
 * comparison.  Matches the semantics in R7RS 6.6: the result of
 * (char-ci=? c1 c2) is equivalent to
 * (char=? (char-foldcase c1) (char-foldcase c2)) for the supported
 * code-point range.
 *
 * Note: ASCII-only fold for v1.3; full Unicode case folding waits
 * for v1.4's Unicode normalization work.  Documented in
 * docs/breakdown/SCHEME_COMPATIBILITY.md.
 */
llvm::Value* StringIOCodegen::charCiCompare(const eshkol_operations_t* op, const std::string& cmp_type) {
    if (!codegen_ast_callback_) {
        eshkol_warn("StringIOCodegen::charCiCompare - callbacks not set");
        return tagged_.packNull();
    }

    if (op->call_op.num_vars < 2) {
        eshkol_arity_error_current("Character comparison requires at least 2 arguments");
        return nullptr;
    }

    // Evaluate the entire operand list once before comparing adjacent pairs.
    std::vector<llvm::Value*> chars;
    chars.reserve(op->call_op.num_vars);
    for (int i = 0; i < op->call_op.num_vars; ++i) {
        llvm::Value* arg = codegen_ast_callback_(&op->call_op.variables[i], callback_context_);
        if (!arg) return nullptr;
        chars.push_back(tagged_.unpackInt64(arg));
    }

    // Fold each operand through the shared Unicode 16.0.0 simple mapping.
    llvm::FunctionType* fold_type = llvm::FunctionType::get(
        ctx_.int32Type(), {ctx_.int32Type()}, false);
    llvm::FunctionCallee fold_fn = ctx_.module().getOrInsertFunction(
        "eshkol_unicode_simple_foldcase", fold_type);
    auto fold = [&](llvm::Value* v) -> llvm::Value* {
        llvm::Value* folded = ctx_.builder().CreateCall(
            fold_fn, {ctx_.builder().CreateTrunc(v, ctx_.int32Type())});
        return ctx_.builder().CreateZExt(folded, ctx_.int64Type());
    };

    llvm::Value* result = llvm::ConstantInt::getTrue(ctx_.context());
    for (size_t i = 1; i < chars.size(); ++i) {
        llvm::Value* fc1 = fold(chars[i - 1]);
        llvm::Value* fc2 = fold(chars[i]);
        llvm::Value* pair_result;
        if (cmp_type == "eq")      pair_result = ctx_.builder().CreateICmpEQ(fc1, fc2);
        else if (cmp_type == "lt") pair_result = ctx_.builder().CreateICmpSLT(fc1, fc2);
        else if (cmp_type == "gt") pair_result = ctx_.builder().CreateICmpSGT(fc1, fc2);
        else if (cmp_type == "le") pair_result = ctx_.builder().CreateICmpSLE(fc1, fc2);
        else if (cmp_type == "ge") pair_result = ctx_.builder().CreateICmpSGE(fc1, fc2);
        else                       pair_result = llvm::ConstantInt::getFalse(ctx_.context());
        result = ctx_.builder().CreateAnd(result, pair_result);
    }
    return tagged_.packBool(result);
}

// Helper to build read-char / peek-char common logic
// Returns tagged char or EOF object
static llvm::Value* buildReadCharCommon(CodegenContext& ctx, TaggedValueCodegen& tagged,
                                         llvm::Value* file_ptr, bool peek) {
    llvm::Function* fgetc_func = getOrDeclareFgetc(ctx);

    // Call fgetc(file_ptr)
    llvm::Value* ch = ctx.builder().CreateCall(fgetc_func, {file_ptr});

    // If peek, push it back with ungetc
    if (peek) {
        llvm::Function* ungetc_func = getOrDeclareUngetc(ctx);
        // Only ungetc if not EOF (-1)
        llvm::Function* current_func = ctx.builder().GetInsertBlock()->getParent();
        llvm::BasicBlock* not_eof_bb = llvm::BasicBlock::Create(ctx.context(), "peek_not_eof", current_func);
        llvm::BasicBlock* after_bb = llvm::BasicBlock::Create(ctx.context(), "peek_after", current_func);

        llvm::Value* is_eof = ctx.builder().CreateICmpEQ(ch,
            llvm::ConstantInt::get(ctx.int32Type(), -1));
        ctx.builder().CreateCondBr(is_eof, after_bb, not_eof_bb);

        ctx.builder().SetInsertPoint(not_eof_bb);
        ctx.builder().CreateCall(ungetc_func, {ch, file_ptr});
        ctx.builder().CreateBr(after_bb);

        ctx.builder().SetInsertPoint(after_bb);
    }

    // Check for EOF
    llvm::Function* current_func = ctx.builder().GetInsertBlock()->getParent();
    llvm::BasicBlock* eof_bb = llvm::BasicBlock::Create(ctx.context(), "rc_eof", current_func);
    llvm::BasicBlock* ok_bb = llvm::BasicBlock::Create(ctx.context(), "rc_ok", current_func);
    llvm::BasicBlock* merge_bb = llvm::BasicBlock::Create(ctx.context(), "rc_merge", current_func);

    llvm::Value* is_eof = ctx.builder().CreateICmpEQ(ch,
        llvm::ConstantInt::get(ctx.int32Type(), -1));
    ctx.builder().CreateCondBr(is_eof, eof_bb, ok_bb);

    // EOF: return eof-object (type 0xFF)
    ctx.builder().SetInsertPoint(eof_bb);
    llvm::Value* eof_result = llvm::UndefValue::get(ctx.taggedValueType());
    eof_result = ctx.builder().CreateInsertValue(eof_result,
        llvm::ConstantInt::get(ctx.int8Type(), 0xFF), {0});
    eof_result = ctx.builder().CreateInsertValue(eof_result,
        llvm::ConstantInt::get(ctx.int8Type(), 0), {1});
    eof_result = ctx.builder().CreateInsertValue(eof_result,
        llvm::ConstantInt::get(ctx.int16Type(), 0), {2});
    eof_result = ctx.builder().CreateInsertValue(eof_result,
        llvm::ConstantInt::get(ctx.int64Type(), 0), {4});
    ctx.builder().CreateBr(merge_bb);

    // OK: return char tagged value
    ctx.builder().SetInsertPoint(ok_bb);
    llvm::Value* ch_i64 = ctx.builder().CreateZExt(ch, ctx.int64Type());
    llvm::Value* char_result = tagged.packChar(ch_i64);
    ctx.builder().CreateBr(merge_bb);

    ctx.builder().SetInsertPoint(merge_bb);
    llvm::PHINode* phi = ctx.builder().CreatePHI(ctx.taggedValueType(), 2, "rc_result");
    phi->addIncoming(eof_result, eof_bb);
    phi->addIncoming(char_result, ok_bb);
    return phi;
}

/**
 * @brief Codegen for R7RS `(read-char [port])`.
 *
 * Validates that an explicit port argument actually carries the input or
 * output port flag (falling back to stdin otherwise), then delegates to
 * buildReadCharCommon() with `peek=false`.
 */
llvm::Value* StringIOCodegen::readChar(const eshkol_operations_t* op) {
    // (read-char) or (read-char port)
    if (op->call_op.num_vars > 1) {
        eshkol_warn("read-char requires 0 or 1 arguments");
        return nullptr;
    }

    llvm::Value* file_ptr;
    if (op->call_op.num_vars == 1) {
        if (!codegen_typed_ast_callback_ || !typed_to_tagged_callback_) {
            eshkol_warn("StringIOCodegen::readChar - callbacks not set");
            return tagged_.packNull();
        }
        void* tv_ptr = codegen_typed_ast_callback_(&op->call_op.variables[0], callback_context_);
        if (!tv_ptr) return nullptr;
        llvm::Value* tagged = typed_to_tagged_callback_(tv_ptr, callback_context_);
        if (!tagged) return nullptr;
        // Validate that the argument is a port: type byte has 0x10 (input) or 0x40 (output) flag
        llvm::Value* type_tag = tagged_.getType(tagged);
        llvm::Value* port_flags = ctx_.builder().CreateAnd(type_tag,
            llvm::ConstantInt::get(ctx_.int8Type(), 0x50));  // 0x10 | 0x40
        llvm::Value* is_port = ctx_.builder().CreateICmpNE(port_flags,
            llvm::ConstantInt::get(ctx_.int8Type(), 0));
        file_ptr = ctx_.builder().CreateSelect(is_port,
            ctx_.builder().CreateIntToPtr(tagged_.unpackInt64(tagged), ctx_.ptrType()),
            getStdin(ctx_)); // Fall back to stdin if not a port
    } else {
        file_ptr = getStdin(ctx_);
    }

    return buildReadCharCommon(ctx_, tagged_, file_ptr, false);
}

/**
 * @brief Codegen for R7RS `(peek-char [port])`: like readChar() but
 *        delegates to buildReadCharCommon() with `peek=true` so the read
 *        byte is pushed back via `ungetc`.
 */
llvm::Value* StringIOCodegen::peekChar(const eshkol_operations_t* op) {
    // (peek-char) or (peek-char port)
    if (op->call_op.num_vars > 1) {
        eshkol_warn("peek-char requires 0 or 1 arguments");
        return nullptr;
    }

    llvm::Value* file_ptr;
    if (op->call_op.num_vars == 1) {
        if (!codegen_typed_ast_callback_ || !typed_to_tagged_callback_) {
            eshkol_warn("StringIOCodegen::peekChar - callbacks not set");
            return tagged_.packNull();
        }
        void* tv_ptr = codegen_typed_ast_callback_(&op->call_op.variables[0], callback_context_);
        if (!tv_ptr) return nullptr;
        llvm::Value* tagged = typed_to_tagged_callback_(tv_ptr, callback_context_);
        if (!tagged) return nullptr;
        // Validate that the argument is a port: type byte has 0x10 (input) or 0x40 (output) flag
        llvm::Value* type_tag = tagged_.getType(tagged);
        llvm::Value* port_flags = ctx_.builder().CreateAnd(type_tag,
            llvm::ConstantInt::get(ctx_.int8Type(), 0x50));  // 0x10 | 0x40
        llvm::Value* is_port = ctx_.builder().CreateICmpNE(port_flags,
            llvm::ConstantInt::get(ctx_.int8Type(), 0));
        file_ptr = ctx_.builder().CreateSelect(is_port,
            ctx_.builder().CreateIntToPtr(tagged_.unpackInt64(tagged), ctx_.ptrType()),
            getStdin(ctx_)); // Fall back to stdin if not a port
    } else {
        file_ptr = getStdin(ctx_);
    }

    return buildReadCharCommon(ctx_, tagged_, file_ptr, true);
}

/**
 * @brief Codegen for R7RS `(char-ready? [port])`.
 *
 * Evaluates the optional port argument (defaulting to stdin), verifies that it
 * carries the input-port flag (`0x10`), and queries `eshkol_runtime_port_is_open`
 * so open file/string/stdin input ports report `#t` (matching R7RS §6.13.2
 * non-blocking / EOF-ready semantics) while closed or non-input values report `#f`.
 */
llvm::Value* StringIOCodegen::charReady(const eshkol_operations_t* op) {
    // (char-ready?) or (char-ready? port)
    if (op->call_op.num_vars > 1) {
        eshkol_arity_error_current("char-ready? requires 0 or 1 arguments");
        return nullptr;
    }

    llvm::Value* file_ptr = nullptr;
    if (op->call_op.num_vars == 1) {
        if (!codegen_typed_ast_callback_ || !typed_to_tagged_callback_) {
            eshkol_warn("StringIOCodegen::charReady - callbacks not set");
            return tagged_.packBool(llvm::ConstantInt::getFalse(ctx_.context()));
        }
        void* tv_ptr = codegen_typed_ast_callback_(&op->call_op.variables[0], callback_context_);
        if (!tv_ptr) return nullptr;
        llvm::Value* tagged = typed_to_tagged_callback_(tv_ptr, callback_context_);
        if (!tagged) return nullptr;
        llvm::Value* type_tag = tagged_.getType(tagged);
        llvm::Value* is_input_port = ctx_.builder().CreateICmpNE(
            ctx_.builder().CreateAnd(type_tag, llvm::ConstantInt::get(ctx_.int8Type(), 0x10)),
            llvm::ConstantInt::get(ctx_.int8Type(), 0));
        file_ptr = ctx_.builder().CreateSelect(
            is_input_port,
            ctx_.builder().CreateIntToPtr(tagged_.unpackInt64(tagged), ctx_.ptrType()),
            llvm::ConstantPointerNull::get(ctx_.ptrType()));
    } else {
        file_ptr = getStdin(ctx_);
    }

    llvm::FunctionCallee is_open_fn = ctx_.module().getOrInsertFunction(
        "eshkol_runtime_port_is_open",
        llvm::FunctionType::get(ctx_.int32Type(), {ctx_.ptrType(), ctx_.int8Type()}, false));
    llvm::Value* open_res = ctx_.builder().CreateCall(
        is_open_fn, {file_ptr, llvm::ConstantInt::get(ctx_.int8Type(), 0x10)});
    llvm::Value* is_ready = ctx_.builder().CreateICmpNE(
        open_res, llvm::ConstantInt::get(ctx_.int32Type(), 0));
    return tagged_.packBool(is_ready);
}

// ═══════════════════════════════════════════════════════════════════════════
// Binary I/O Operations (R7RS §6.13.3)
// ═══════════════════════════════════════════════════════════════════════════

/**
 * @brief Codegen for R7RS `(open-binary-input-file filename)`: opens via
 *        `fopen` in "rb" mode and packs as a binary input port.
 */
llvm::Value* StringIOCodegen::openBinaryInputFile(const eshkol_operations_t* op) {
    if (!codegen_typed_ast_callback_ || !typed_to_tagged_callback_) {
        eshkol_warn("StringIOCodegen::openBinaryInputFile - callbacks not set");
        return tagged_.packNull();
    }
    if (op->call_op.num_vars != 1) {
        eshkol_arity_error_current("open-binary-input-file requires exactly 1 argument");
        return nullptr;
    }

    llvm::Function* fopen_func = getOrDeclareFopen(ctx_);
    if (!fopen_func) return nullptr;

    void* tv_ptr = codegen_typed_ast_callback_(&op->call_op.variables[0], callback_context_);
    if (!tv_ptr) return nullptr;
    llvm::Value* tagged = typed_to_tagged_callback_(tv_ptr, callback_context_);
    if (!tagged) return nullptr;

    llvm::Value* filename_ptr = ctx_.builder().CreateIntToPtr(
        ctx_.builder().CreateExtractValue(tagged, {4}), ctx_.ptrType());

    // Open in binary read mode
    llvm::Value* mode = createString("rb");
    llvm::Value* file_ptr = ctx_.builder().CreateCall(fopen_func, {filename_ptr, mode});

    // Pack as binary input port: HEAP_PTR | INPUT_FLAG | BINARY_FLAG
    return packFilePortOrFalse(ctx_, tagged_, file_ptr,
        ESHKOL_VALUE_HEAP_PTR | ESHKOL_PORT_INPUT_FLAG | ESHKOL_PORT_BINARY_FLAG,
        "open_binary_input_file");
}

/**
 * @brief Codegen for R7RS `(open-binary-output-file filename)`: opens via
 *        `fopen` in "wb" mode and packs as a binary output port.
 */
llvm::Value* StringIOCodegen::openBinaryOutputFile(const eshkol_operations_t* op) {
    if (!codegen_typed_ast_callback_ || !typed_to_tagged_callback_) {
        eshkol_warn("StringIOCodegen::openBinaryOutputFile - callbacks not set");
        return tagged_.packNull();
    }
    if (op->call_op.num_vars != 1) {
        eshkol_arity_error_current("open-binary-output-file requires exactly 1 argument");
        return nullptr;
    }

    llvm::Function* fopen_func = getOrDeclareFopen(ctx_);
    if (!fopen_func) return nullptr;

    void* tv_ptr = codegen_typed_ast_callback_(&op->call_op.variables[0], callback_context_);
    if (!tv_ptr) return nullptr;
    llvm::Value* tagged = typed_to_tagged_callback_(tv_ptr, callback_context_);
    if (!tagged) return nullptr;

    llvm::Value* filename_ptr = ctx_.builder().CreateIntToPtr(
        ctx_.builder().CreateExtractValue(tagged, {4}), ctx_.ptrType());

    // Open in binary write mode
    llvm::Value* mode = createString("wb");
    llvm::Value* file_ptr = ctx_.builder().CreateCall(fopen_func, {filename_ptr, mode});

    // Pack as binary output port: HEAP_PTR | OUTPUT_FLAG | BINARY_FLAG
    return packFilePortOrFalse(ctx_, tagged_, file_ptr,
        ESHKOL_VALUE_HEAP_PTR | ESHKOL_PORT_OUTPUT_FLAG | ESHKOL_PORT_BINARY_FLAG,
        "open_binary_output_file");
}

/**
 * @brief Codegen for R7RS `(read-u8 [port])`: reads one byte via `fgetc` and
 *        returns it as an exact integer, or the eof-object at EOF.
 */
llvm::Value* StringIOCodegen::readU8(const eshkol_operations_t* op) {
    // (read-u8) or (read-u8 port)
    if (op->call_op.num_vars > 1) {
        eshkol_warn("read-u8 requires 0 or 1 arguments");
        return nullptr;
    }

    llvm::Function* fgetc_func = getOrDeclareFgetc(ctx_);
    if (!fgetc_func) return nullptr;

    llvm::Value* file_ptr;
    if (op->call_op.num_vars == 1) {
        if (!codegen_typed_ast_callback_ || !typed_to_tagged_callback_) {
            eshkol_warn("StringIOCodegen::readU8 - callbacks not set");
            return tagged_.packNull();
        }
        void* tv_ptr = codegen_typed_ast_callback_(&op->call_op.variables[0], callback_context_);
        if (!tv_ptr) return nullptr;
        llvm::Value* tagged = typed_to_tagged_callback_(tv_ptr, callback_context_);
        if (!tagged) return nullptr;
        file_ptr = ctx_.builder().CreateIntToPtr(
            ctx_.builder().CreateExtractValue(tagged, {4}), ctx_.ptrType());
    } else {
        file_ptr = getStdin(ctx_);
    }

    // fgetc returns int (EOF=-1 or 0-255)
    llvm::Value* ch = ctx_.builder().CreateCall(fgetc_func, {file_ptr}, "read_byte");

    // Check for EOF
    llvm::Function* current_func = ctx_.builder().GetInsertBlock()->getParent();
    llvm::BasicBlock* eof_block = llvm::BasicBlock::Create(ctx_.context(), "u8_eof", current_func);
    llvm::BasicBlock* ok_block = llvm::BasicBlock::Create(ctx_.context(), "u8_ok", current_func);
    llvm::BasicBlock* done_block = llvm::BasicBlock::Create(ctx_.context(), "u8_done", current_func);

    llvm::Value* is_eof = ctx_.builder().CreateICmpEQ(ch,
        llvm::ConstantInt::get(ctx_.int32Type(), -1u));
    ctx_.builder().CreateCondBr(is_eof, eof_block, ok_block);

    // EOF: return eof-object (type 0xFF)
    ctx_.builder().SetInsertPoint(eof_block);
    llvm::Value* eof_result = llvm::UndefValue::get(ctx_.taggedValueType());
    eof_result = ctx_.builder().CreateInsertValue(eof_result,
        llvm::ConstantInt::get(ctx_.int8Type(), 0xFF), {0});
    eof_result = ctx_.builder().CreateInsertValue(eof_result,
        llvm::ConstantInt::get(ctx_.int8Type(), 0), {1});
    eof_result = ctx_.builder().CreateInsertValue(eof_result,
        llvm::ConstantInt::get(ctx_.int16Type(), 0), {2});
    eof_result = ctx_.builder().CreateInsertValue(eof_result,
        llvm::ConstantInt::get(ctx_.int64Type(), 0), {4});
    ctx_.builder().CreateBr(done_block);
    llvm::BasicBlock* eof_exit = ctx_.builder().GetInsertBlock();

    // OK: return byte as tagged INT64
    ctx_.builder().SetInsertPoint(ok_block);
    llvm::Value* byte_i64 = ctx_.builder().CreateZExt(ch, ctx_.int64Type());
    llvm::Value* byte_result = tagged_.packInt64(byte_i64);
    ctx_.builder().CreateBr(done_block);
    llvm::BasicBlock* ok_exit = ctx_.builder().GetInsertBlock();

    // Merge
    ctx_.builder().SetInsertPoint(done_block);
    llvm::PHINode* phi = ctx_.builder().CreatePHI(ctx_.taggedValueType(), 2, "u8_result");
    phi->addIncoming(eof_result, eof_exit);
    phi->addIncoming(byte_result, ok_exit);

    return phi;
}

/**
 * @brief Codegen for R7RS `(peek-u8 [port])`: like readU8() but pushes the
 *        byte back with `ungetc` so it is not consumed.
 */
llvm::Value* StringIOCodegen::peekU8(const eshkol_operations_t* op) {
    // (peek-u8) or (peek-u8 port) — R7RS: read byte without consuming
    if (op->call_op.num_vars > 1) {
        eshkol_warn("peek-u8 requires 0 or 1 arguments");
        return nullptr;
    }

    llvm::Function* fgetc_func = getOrDeclareFgetc(ctx_);
    llvm::Function* ungetc_func = getOrDeclareUngetc(ctx_);
    if (!fgetc_func || !ungetc_func) return nullptr;

    llvm::Value* file_ptr;
    if (op->call_op.num_vars == 1) {
        if (!codegen_typed_ast_callback_ || !typed_to_tagged_callback_) {
            eshkol_warn("StringIOCodegen::peekU8 - callbacks not set");
            return tagged_.packNull();
        }
        void* tv_ptr = codegen_typed_ast_callback_(&op->call_op.variables[0], callback_context_);
        if (!tv_ptr) return nullptr;
        llvm::Value* tagged = typed_to_tagged_callback_(tv_ptr, callback_context_);
        if (!tagged) return nullptr;
        file_ptr = ctx_.builder().CreateIntToPtr(
            ctx_.builder().CreateExtractValue(tagged, {4}), ctx_.ptrType());
    } else {
        file_ptr = getStdin(ctx_);
    }

    // fgetc returns int (EOF=-1 or 0-255)
    llvm::Value* ch = ctx_.builder().CreateCall(fgetc_func, {file_ptr}, "peek_byte");

    // Check for EOF
    llvm::Function* current_func = ctx_.builder().GetInsertBlock()->getParent();
    llvm::BasicBlock* eof_block = llvm::BasicBlock::Create(ctx_.context(), "peek_u8_eof", current_func);
    llvm::BasicBlock* ok_block = llvm::BasicBlock::Create(ctx_.context(), "peek_u8_ok", current_func);
    llvm::BasicBlock* done_block = llvm::BasicBlock::Create(ctx_.context(), "peek_u8_done", current_func);

    llvm::Value* is_eof = ctx_.builder().CreateICmpEQ(ch,
        llvm::ConstantInt::get(ctx_.int32Type(), -1u));
    ctx_.builder().CreateCondBr(is_eof, eof_block, ok_block);

    // EOF: return eof-object (type 0xFF)
    ctx_.builder().SetInsertPoint(eof_block);
    llvm::Value* eof_result = llvm::UndefValue::get(ctx_.taggedValueType());
    eof_result = ctx_.builder().CreateInsertValue(eof_result,
        llvm::ConstantInt::get(ctx_.int8Type(), 0xFF), {0});
    eof_result = ctx_.builder().CreateInsertValue(eof_result,
        llvm::ConstantInt::get(ctx_.int8Type(), 0), {1});
    eof_result = ctx_.builder().CreateInsertValue(eof_result,
        llvm::ConstantInt::get(ctx_.int16Type(), 0), {2});
    eof_result = ctx_.builder().CreateInsertValue(eof_result,
        llvm::ConstantInt::get(ctx_.int64Type(), 0), {4});
    ctx_.builder().CreateBr(done_block);
    llvm::BasicBlock* eof_exit = ctx_.builder().GetInsertBlock();

    // OK: push byte back with ungetc, then return as tagged INT64
    ctx_.builder().SetInsertPoint(ok_block);
    ctx_.builder().CreateCall(ungetc_func, {ch, file_ptr});
    llvm::Value* byte_i64 = ctx_.builder().CreateZExt(ch, ctx_.int64Type());
    llvm::Value* byte_result = tagged_.packInt64(byte_i64);
    ctx_.builder().CreateBr(done_block);
    llvm::BasicBlock* ok_exit = ctx_.builder().GetInsertBlock();

    // Merge
    ctx_.builder().SetInsertPoint(done_block);
    llvm::PHINode* phi = ctx_.builder().CreatePHI(ctx_.taggedValueType(), 2, "peek_u8_result");
    phi->addIncoming(eof_result, eof_exit);
    phi->addIncoming(byte_result, ok_exit);

    return phi;
}

/**
 * @brief Codegen for R7RS `(write-u8 byte [port])`: writes one byte via `fputc`.
 */
llvm::Value* StringIOCodegen::writeU8(const eshkol_operations_t* op) {
    // (write-u8 byte) or (write-u8 byte port)
    if (op->call_op.num_vars < 1 || op->call_op.num_vars > 2) {
        eshkol_warn("write-u8 requires 1 or 2 arguments");
        return nullptr;
    }
    if (!codegen_typed_ast_callback_ || !typed_to_tagged_callback_) {
        eshkol_warn("StringIOCodegen::writeU8 - callbacks not set");
        return tagged_.packNull();
    }

    llvm::Function* fputc_func = getOrDeclareFputc(ctx_);
    if (!fputc_func) return nullptr;

    // Get byte value
    void* tv_ptr = codegen_typed_ast_callback_(&op->call_op.variables[0], callback_context_);
    if (!tv_ptr) return nullptr;
    llvm::Value* byte_tagged = typed_to_tagged_callback_(tv_ptr, callback_context_);
    if (!byte_tagged) return nullptr;
    llvm::Value* byte_i64 = tagged_.unpackInt64(byte_tagged);
    llvm::Value* byte_i32 = ctx_.builder().CreateTrunc(byte_i64, ctx_.int32Type());

    // Get port (or stdout)
    llvm::Value* file_ptr;
    if (op->call_op.num_vars == 2) {
        void* port_ptr = codegen_typed_ast_callback_(&op->call_op.variables[1], callback_context_);
        if (!port_ptr) return nullptr;
        llvm::Value* port_tagged = typed_to_tagged_callback_(port_ptr, callback_context_);
        if (!port_tagged) return nullptr;
        file_ptr = portFileOrRaise(ctx_, port_tagged, ESHKOL_PORT_OUTPUT_FLAG, "write-u8");
    } else {
        file_ptr = getStdout(ctx_);
    }

    ctx_.builder().CreateCall(fputc_func, {byte_i32, file_ptr});

    return tagged_.packNull();
}

/**
 * @brief Codegen for R7RS `(read-bytevector k [port])`: reads up to k bytes
 *        via `fread` into a freshly allocated bytevector, or returns the
 *        eof-object if nothing was read.
 */
llvm::Value* StringIOCodegen::readBytevector(const eshkol_operations_t* op) {
    // (read-bytevector k) or (read-bytevector k port)
    if (op->call_op.num_vars < 1 || op->call_op.num_vars > 2) {
        eshkol_warn("read-bytevector requires 1 or 2 arguments");
        return nullptr;
    }
    if (!codegen_typed_ast_callback_ || !typed_to_tagged_callback_) {
        eshkol_warn("StringIOCodegen::readBytevector - callbacks not set");
        return tagged_.packNull();
    }

    llvm::Function* fread_func = getOrDeclareFread(ctx_);
    if (!fread_func) return nullptr;

    // Get count k
    void* tv_ptr = codegen_typed_ast_callback_(&op->call_op.variables[0], callback_context_);
    if (!tv_ptr) return nullptr;
    llvm::Value* k_tagged = typed_to_tagged_callback_(tv_ptr, callback_context_);
    if (!k_tagged) return nullptr;
    llvm::Value* k = tagged_.unpackInt64(k_tagged);

    // Get port (or stdin)
    llvm::Value* file_ptr;
    if (op->call_op.num_vars == 2) {
        void* port_ptr = codegen_typed_ast_callback_(&op->call_op.variables[1], callback_context_);
        if (!port_ptr) return nullptr;
        llvm::Value* port_tagged = typed_to_tagged_callback_(port_ptr, callback_context_);
        if (!port_tagged) return nullptr;
        file_ptr = portFileOrRaise(ctx_, port_tagged, ESHKOL_PORT_INPUT_FLAG, "read-bytevector");
    } else {
        file_ptr = getStdin(ctx_);
    }

    // Allocate bytevector: 8 (length) + k (data)
    llvm::Value* data_size = ctx_.builder().CreateAdd(k, llvm::ConstantInt::get(ctx_.int64Type(), 8));
    llvm::Value* arena_ptr = ctx_.currentArena();
    llvm::Value* bv_ptr = ctx_.builder().CreateCall(
        ctx_.memory().getArenaAllocateWithHeader(),
        {arena_ptr, data_size,
         llvm::ConstantInt::get(ctx_.int8Type(), HEAP_SUBTYPE_BYTEVECTOR),
         llvm::ConstantInt::get(ctx_.int8Type(), 0)});

    // Data starts at offset 8 (after length field)
    llvm::Value* data_ptr = ctx_.builder().CreateGEP(ctx_.int8Type(), bv_ptr,
        llvm::ConstantInt::get(ctx_.int64Type(), 8));

    // fread(data_ptr, 1, k, file_ptr) → returns actual bytes read
    llvm::Value* bytes_read = ctx_.builder().CreateCall(fread_func,
        {data_ptr, llvm::ConstantInt::get(ctx_.int64Type(), 1), k, file_ptr}, "bytes_read");

    // EOF sentinel is only returned when the caller explicitly asked for
    // bytes (k > 0) and fread returned 0 — that means end-of-file before
    // any data arrived. For the k=0 case R7RS §6.13.2 says "If k = 0, an
    // empty bytevector is returned immediately" — do not pretend it was EOF
    // or downstream bytevector-length crashes on the 0xFF tag.
    llvm::Function* current_func = ctx_.builder().GetInsertBlock()->getParent();
    llvm::BasicBlock* eof_block = llvm::BasicBlock::Create(ctx_.context(), "bv_eof", current_func);
    llvm::BasicBlock* ok_block = llvm::BasicBlock::Create(ctx_.context(), "bv_ok", current_func);
    llvm::BasicBlock* done_block = llvm::BasicBlock::Create(ctx_.context(), "bv_done", current_func);

    llvm::Value* zero_bytes = ctx_.builder().CreateICmpEQ(bytes_read,
        llvm::ConstantInt::get(ctx_.int64Type(), 0));
    llvm::Value* k_positive = ctx_.builder().CreateICmpSGT(k,
        llvm::ConstantInt::get(ctx_.int64Type(), 0));
    llvm::Value* is_eof = ctx_.builder().CreateAnd(zero_bytes, k_positive);
    ctx_.builder().CreateCondBr(is_eof, eof_block, ok_block);

    // EOF: return eof-object
    ctx_.builder().SetInsertPoint(eof_block);
    llvm::Value* eof_result = llvm::UndefValue::get(ctx_.taggedValueType());
    eof_result = ctx_.builder().CreateInsertValue(eof_result,
        llvm::ConstantInt::get(ctx_.int8Type(), 0xFF), {0});
    eof_result = ctx_.builder().CreateInsertValue(eof_result,
        llvm::ConstantInt::get(ctx_.int8Type(), 0), {1});
    eof_result = ctx_.builder().CreateInsertValue(eof_result,
        llvm::ConstantInt::get(ctx_.int16Type(), 0), {2});
    eof_result = ctx_.builder().CreateInsertValue(eof_result,
        llvm::ConstantInt::get(ctx_.int64Type(), 0), {4});
    ctx_.builder().CreateBr(done_block);
    llvm::BasicBlock* eof_exit = ctx_.builder().GetInsertBlock();

    // OK: store actual length and return bytevector
    ctx_.builder().SetInsertPoint(ok_block);
    ctx_.builder().CreateStore(bytes_read, bv_ptr);
    llvm::Value* bv_int = ctx_.builder().CreatePtrToInt(bv_ptr, ctx_.int64Type());
    llvm::Value* bv_result = llvm::UndefValue::get(ctx_.taggedValueType());
    bv_result = ctx_.builder().CreateInsertValue(bv_result,
        llvm::ConstantInt::get(ctx_.int8Type(), ESHKOL_VALUE_HEAP_PTR), {0});
    bv_result = ctx_.builder().CreateInsertValue(bv_result,
        llvm::ConstantInt::get(ctx_.int8Type(), 0), {1});
    bv_result = ctx_.builder().CreateInsertValue(bv_result,
        llvm::ConstantInt::get(ctx_.int16Type(), 0), {2});
    bv_result = ctx_.builder().CreateInsertValue(bv_result, bv_int, {4});
    ctx_.builder().CreateBr(done_block);
    llvm::BasicBlock* ok_exit = ctx_.builder().GetInsertBlock();

    // Merge
    ctx_.builder().SetInsertPoint(done_block);
    llvm::PHINode* phi = ctx_.builder().CreatePHI(ctx_.taggedValueType(), 2, "bv_read_result");
    phi->addIncoming(eof_result, eof_exit);
    phi->addIncoming(bv_result, ok_exit);

    return phi;
}

/**
 * @brief Codegen for R7RS `(write-bytevector bv [port [start [end]]])`:
 *        writes the (optionally sliced) bytevector contents via `fwrite`.
 */
llvm::Value* StringIOCodegen::writeBytevector(const eshkol_operations_t* op) {
    // (write-bytevector bv) or (write-bytevector bv port) or (write-bytevector bv port start end)
    if (op->call_op.num_vars < 1 || op->call_op.num_vars > 4) {
        eshkol_warn("write-bytevector requires 1 to 4 arguments");
        return nullptr;
    }
    if (!codegen_typed_ast_callback_ || !typed_to_tagged_callback_) {
        eshkol_warn("StringIOCodegen::writeBytevector - callbacks not set");
        return tagged_.packNull();
    }

    llvm::Function* fwrite_func = getOrDeclareFwrite(ctx_);
    if (!fwrite_func) return nullptr;

    // Get bytevector
    void* bv_tv = codegen_typed_ast_callback_(&op->call_op.variables[0], callback_context_);
    if (!bv_tv) return nullptr;
    llvm::Value* bv_tagged = typed_to_tagged_callback_(bv_tv, callback_context_);
    if (!bv_tagged) return nullptr;
    llvm::Value* bv_ptr = ctx_.builder().CreateIntToPtr(
        ctx_.builder().CreateExtractValue(bv_tagged, {4}), ctx_.ptrType());

    // Read bytevector length
    llvm::Value* bv_len = ctx_.builder().CreateLoad(ctx_.int64Type(), bv_ptr, "bv_len");
    llvm::Value* data_ptr = ctx_.builder().CreateGEP(ctx_.int8Type(), bv_ptr,
        llvm::ConstantInt::get(ctx_.int64Type(), 8));

    // Get port (or stdout)
    llvm::Value* file_ptr;
    if (op->call_op.num_vars >= 2) {
        void* port_tv = codegen_typed_ast_callback_(&op->call_op.variables[1], callback_context_);
        if (!port_tv) return nullptr;
        llvm::Value* port_tagged = typed_to_tagged_callback_(port_tv, callback_context_);
        if (!port_tagged) return nullptr;
        file_ptr = portFileOrRaise(ctx_, port_tagged, ESHKOL_PORT_OUTPUT_FLAG, "write-bytevector");
    } else {
        file_ptr = getStdout(ctx_);
    }

    // Handle optional start/end
    llvm::Value* start = llvm::ConstantInt::get(ctx_.int64Type(), 0);
    llvm::Value* end = bv_len;

    if (op->call_op.num_vars >= 3) {
        void* start_tv = codegen_typed_ast_callback_(&op->call_op.variables[2], callback_context_);
        if (!start_tv) return nullptr;
        llvm::Value* start_tagged = typed_to_tagged_callback_(start_tv, callback_context_);
        if (!start_tagged) return nullptr;
        start = tagged_.unpackInt64(start_tagged);
    }
    if (op->call_op.num_vars >= 4) {
        void* end_tv = codegen_typed_ast_callback_(&op->call_op.variables[3], callback_context_);
        if (!end_tv) return nullptr;
        llvm::Value* end_tagged = typed_to_tagged_callback_(end_tv, callback_context_);
        if (!end_tagged) return nullptr;
        end = tagged_.unpackInt64(end_tagged);
    }

    // Compute write pointer and count
    llvm::Value* write_ptr = ctx_.builder().CreateGEP(ctx_.int8Type(), data_ptr, start);
    llvm::Value* count = ctx_.builder().CreateSub(end, start);

    // fwrite(write_ptr, 1, count, file_ptr)
    ctx_.builder().CreateCall(fwrite_func,
        {write_ptr, llvm::ConstantInt::get(ctx_.int64Type(), 1), count, file_ptr});

    return tagged_.packNull();
}

} // namespace eshkol

#endif // ESHKOL_LLVM_BACKEND_ENABLED
