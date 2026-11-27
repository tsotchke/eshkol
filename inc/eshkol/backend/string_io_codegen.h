/*
 * Copyright (C) tsotchke
 *
 * SPDX-License-Identifier: MIT
 *
 * StringIOCodegen - String and I/O code generation
 *
 * This module handles:
 * - String literal creation with interning
 * - String operations (length, ref, append, compare, etc.)
 * - Basic I/O operations (display, newline, read)
 */
#ifndef ESHKOL_BACKEND_STRING_IO_CODEGEN_H
#define ESHKOL_BACKEND_STRING_IO_CODEGEN_H

#ifdef ESHKOL_LLVM_BACKEND_ENABLED

#include <eshkol/backend/codegen_context.h>
#include <eshkol/backend/tagged_value_codegen.h>
#include <eshkol/eshkol.h>
#include <llvm/IR/Value.h>
#include <string>
#include <unordered_set>

namespace eshkol {

/**
 * StringIOCodegen handles string and I/O operations.
 */
class StringIOCodegen {
public:
    /**
     * Construct StringIOCodegen with context and tagged value helper.
     */
    StringIOCodegen(CodegenContext& ctx, TaggedValueCodegen& tagged);

    // === String Literal Creation ===

    /**
     * Create a global string constant with interning (NO header).
     * @param str The string content
     * @return Pointer to the string constant
     * @deprecated Use createStringWithHeader for HEAP_PTR compatibility
     */
    llvm::Value* createString(const char* str);

    /**
     * Create a global string constant WITH header for HEAP_PTR.
     * The header is prepended to the string data, and the returned pointer
     * points to the string data (after header). Use ESHKOL_GET_HEADER(ptr)
     * to access the header.
     * @param str The string content
     * @param subtype The subtype value (default: HEAP_SUBTYPE_STRING)
     * @return Pointer to the string data (header at ptr-8)
     */
    llvm::Value* createStringWithHeader(const char* str, uint8_t subtype = HEAP_SUBTYPE_STRING);

    /**
     * Create a string tagged value.
     * @param str The string content
     * @return Tagged value with HEAP_PTR type (uses header)
     */
    llvm::Value* packString(const char* str);

    // === String Operations ===

    /**
     * Get string length: (string-length s)
     * @param op The operation AST node
     * @return Length as tagged integer
     */
    llvm::Value* stringLength(const eshkol_operations_t* op);

    /**
     * Get string BYTE length (header.size, no UTF-8 decoding):
     * (string-byte-length s). Distinct from stringLength(), which counts
     * codepoints — a multibyte-UTF-8 string (e.g. containing an em-dash,
     * 3 bytes / 1 char) has a byte length > its char length. Exists so FFI
     * calls like `(fwrite s 1 (string-byte-length s) f)` write the whole
     * string instead of truncating to the codepoint count.
     * @param op The operation AST node
     * @return Byte length as tagged integer
     */
    llvm::Value* stringByteLength(const eshkol_operations_t* op);

    /**
     * Get character at index: (string-ref s idx)
     * @param op The operation AST node
     * @return Character as tagged value
     */
    llvm::Value* stringRef(const eshkol_operations_t* op);

    /**
     * Append strings: (string-append s1 s2 ...)
     * @param op The operation AST node
     * @return New string as tagged value
     */
    llvm::Value* stringAppend(const eshkol_operations_t* op);

    /**
     * Extract substring: (substring s start end)
     * @param op The operation AST node
     * @return New string as tagged value
     */
    llvm::Value* substring(const eshkol_operations_t* op);

    /**
     * Copy a string: R7RS (string-copy s [start [end]]).
     * The 1- and 2-argument forms default the missing bounds to
     * start=0 and end=(string-length s), unlike `substring` which
     * requires all three.  Fixes the 1-arg form returning `()`.
     * @param op The operation AST node
     * @return Fresh string as tagged value
     */
    llvm::Value* stringCopy(const eshkol_operations_t* op);

    /**
     * Compare strings: (string=? s1 s2), (string<? s1 s2), etc.
     * @param op The operation AST node
     * @param cmp_type One of "eq", "lt", "gt", "le", "ge"
     * @return Boolean as tagged value
     */
    llvm::Value* stringCompare(const eshkol_operations_t* op, const std::string& cmp_type);

    /**
     * Case-insensitive string compare: (string-ci=? s1 s2), (string-ci<? s1 s2), etc.
     * @param op The operation AST node
     * @param cmp_type One of "eq", "lt", "gt", "le", "ge"
     * @return Boolean as tagged value
     */
    llvm::Value* stringCiCompare(const eshkol_operations_t* op, const std::string& cmp_type);

    /**
     * Convert string to number: (string->number s)
     * @param op The operation AST node
     * @return Number as tagged value
     */
    llvm::Value* stringToNumber(const eshkol_operations_t* op);

    /**
     * Convert number to string: (number->string n)
     * @param op The operation AST node
     * @return String as tagged value
     */
    llvm::Value* numberToString(const eshkol_operations_t* op);

    /**
     * Create string of given length: (make-string len [char])
     * @param op The operation AST node
     * @return String as tagged value
     */
    llvm::Value* makeString(const eshkol_operations_t* op);

    /**
     * Set character at index: (string-set! s idx char)
     * @param op The operation AST node
     * @return Void/unspecified value
     */
    llvm::Value* stringSet(const eshkol_operations_t* op);

    /**
     * Fill string with character: (string-fill! s char)
     * @param op The operation AST node
     * @return Void/unspecified value
     */
    llvm::Value* stringFill(const eshkol_operations_t* op);

    /**
     * Convert string to list of characters: (string->list s)
     * @param op The operation AST node
     * @return List as tagged value
     */
    llvm::Value* stringToList(const eshkol_operations_t* op);

    /**
     * Convert list of characters to string: (list->string chars)
     * @param op The operation AST node
     * @return String as tagged value
     */
    llvm::Value* listToString(const eshkol_operations_t* op);

    /**
     * Split string by delimiter: (string-split s delim)
     * @param op The operation AST node
     * @return List of strings
     */
    llvm::Value* stringSplit(const eshkol_operations_t* op);

    /**
     * Check if string contains substring: (string-contains? s sub)
     * @param op The operation AST node
     * @return Boolean as tagged value
     */
    llvm::Value* stringContains(const eshkol_operations_t* op);

    /**
     * Find index of substring: (string-index s sub)
     * @param op The operation AST node
     * @return Index or #f as tagged value
     */
    llvm::Value* stringIndex(const eshkol_operations_t* op);

    /**
     * Convert to uppercase: (string-upcase s)
     * @param op The operation AST node
     * @return New string as tagged value
     */
    llvm::Value* stringUpcase(const eshkol_operations_t* op);

    /**
     * Convert to lowercase: (string-downcase s)
     * @param op The operation AST node
     * @return New string as tagged value
     */
    llvm::Value* stringDowncase(const eshkol_operations_t* op);
    llvm::Value* stringFoldcase(const eshkol_operations_t* op);

    // === Character Operations ===

    /**
     * Convert character to integer: (char->integer c)
     * @param op The operation AST node
     * @return Integer as tagged value
     */
    llvm::Value* charToInteger(const eshkol_operations_t* op);

    /**
     * Convert integer to character: (integer->char n)
     * @param op The operation AST node
     * @return Character as tagged value
     */
    llvm::Value* integerToChar(const eshkol_operations_t* op);

    /**
     * Compare characters: (char=? c1 c2), (char<? c1 c2), etc.
     * @param op The operation AST node
     * @param cmp_type One of "eq", "lt", "gt", "le", "ge"
     * @return Boolean as tagged value
     */
    llvm::Value* charCompare(const eshkol_operations_t* op, const std::string& cmp_type);

    /**
     * Case-insensitive character comparison (R7RS 6.6): char-ci=?,
     * char-ci<?, char-ci>?, char-ci<=?, char-ci>=?.  Each operand is
     * fold-cased before comparison; ASCII-only fold for v1.3.
     */
    llvm::Value* charCiCompare(const eshkol_operations_t* op, const std::string& cmp_type);

    // === I/O Operations ===

    /**
     * Display value: (display val)
     * @param op The operation AST node
     * @return Unspecified value
     */
    llvm::Value* display(const eshkol_operations_t* op);

    /**
     * Print newline: (newline)
     * @param op The operation AST node
     * @return Unspecified value
     */
    llvm::Value* newline(const eshkol_operations_t* op);

    /**
     * @brief The FILE* of a port argument of @p direction
     *        (ESHKOL_PORT_INPUT_FLAG or ESHKOL_PORT_OUTPUT_FLAG); any other
     *        value raises a catchable type error naming @p proc_name. Every
     *        optional-port argument of an I/O builtin goes through here.
     */
    llvm::Value* portFile(llvm::Value* port_tagged, uint8_t direction, const char* proc_name);

    /**
     * Read a line from input: (read-line port)
     * @param op The operation AST node
     * @return String or eof-object as tagged value
     */
    llvm::Value* readLine(const eshkol_operations_t* op);

    /**
     * Read k characters from port: (read-string k) or (read-string k port)
     * @param op The operation AST node
     * @return String or eof-object as tagged value
     */
    llvm::Value* readString(const eshkol_operations_t* op);

    /**
     * Open file for input: (open-input-file filename)
     * @param op The operation AST node
     * @return Port as tagged value
     */
    llvm::Value* openInputFile(const eshkol_operations_t* op,
                               bool wrapper_uses_first_argument = false);

    /**
     * Open file for output: (open-output-file filename)
     * @param op The operation AST node
     * @return Port as tagged value
     */
    llvm::Value* openOutputFile(const eshkol_operations_t* op,
                                bool wrapper_uses_first_argument = false);

    /**
     * Open file for append: (open-output-file-append filename).
     * Same shape as open-output-file but fopen is called with "a"
     * mode — file is created if missing, otherwise writes append to
     * the existing contents (O(1) per write). Required for
     * write-ahead logs and other append-only persistence schemes.
     * @param op The operation AST node
     * @return Port as tagged value
     */
    llvm::Value* openOutputFileAppend(const eshkol_operations_t* op);

private:
    /* Shared implementation for open-output-file / open-output-file-append.
     * mode_str is "w" or "a"; scheme_name is the diagnostic name. */
    llvm::Value* openOutputFileImpl(const eshkol_operations_t* op,
                                     const char* mode_str,
                                     const char* scheme_name,
                                     bool wrapper_uses_first_argument = false);

public:

    /**
     * Close a port: (close-port port)
     * @param op The operation AST node
     * @return Unspecified value
     */
    llvm::Value* closePort(const eshkol_operations_t* op);

    /**
     * Check if value is eof-object: (eof-object? obj)
     * @param op The operation AST node
     * @return Boolean as tagged value
     */
    llvm::Value* eofObject(const eshkol_operations_t* op);

    /**
     * Write a string to a port: (write-string s port)
     * @param op The operation AST node
     * @return Unspecified value
     */
    llvm::Value* writeString(const eshkol_operations_t* op);

    /**
     * Write a string followed by newline: (write-line s [port])
     * @param op The operation AST node
     * @return Unspecified value
     */
    llvm::Value* writeLine(const eshkol_operations_t* op);

    /**
     * Write a character to a port: (write-char c [port])
     * @param op The operation AST node
     * @return Unspecified value
     */
    llvm::Value* writeChar(const eshkol_operations_t* op);

    /**
     * Flush an output port: (flush-output-port port)
     * @param op The operation AST node
     * @return Unspecified value
     */
    llvm::Value* flushOutputPort(const eshkol_operations_t* op);

    /**
     * Read a character from a port: (read-char [port])
     * @param op The operation AST node
     * @return Character or eof-object as tagged value
     */
    llvm::Value* readChar(const eshkol_operations_t* op);

    /**
     * Peek at next character without consuming: (peek-char [port])
     * @param op The operation AST node
     * @return Character or eof-object as tagged value
     */
    llvm::Value* peekChar(const eshkol_operations_t* op);

    /**
     * Check if character is ready on port: (char-ready? [port])
     * @param op The operation AST node
     * @return Boolean as tagged value
     */
    llvm::Value* charReady(const eshkol_operations_t* op);

    // === Binary I/O Operations (R7RS) ===

    /**
     * Open file for binary input: (open-binary-input-file filename)
     * @param op The operation AST node
     * @return Binary input port as tagged value
     */
    llvm::Value* openBinaryInputFile(const eshkol_operations_t* op);

    /**
     * Open file for binary output: (open-binary-output-file filename)
     * @param op The operation AST node
     * @return Binary output port as tagged value
     */
    llvm::Value* openBinaryOutputFile(const eshkol_operations_t* op);

    /**
     * Read a single byte: (read-u8 [port])
     * @param op The operation AST node
     * @return Integer (0-255) or eof-object as tagged value
     */
    llvm::Value* readU8(const eshkol_operations_t* op);

    /**
     * Peek at next byte without consuming: (peek-u8 [port])
     * @param op The operation AST node
     * @return Integer (0-255) or eof-object as tagged value
     */
    llvm::Value* peekU8(const eshkol_operations_t* op);

    /**
     * Write a single byte: (write-u8 byte [port])
     * @param op The operation AST node
     * @return Unspecified value
     */
    llvm::Value* writeU8(const eshkol_operations_t* op);

    /**
     * Read k bytes into a bytevector: (read-bytevector k [port])
     * @param op The operation AST node
     * @return Bytevector or eof-object as tagged value
     */
    llvm::Value* readBytevector(const eshkol_operations_t* op);

    /**
     * Write bytevector to port: (write-bytevector bv [port [start [end]]])
     * @param op The operation AST node
     * @return Unspecified value
     */
    llvm::Value* writeBytevector(const eshkol_operations_t* op);

    // === Printf Declaration ===

    /**
     * Get or declare the printf function.
     * @return LLVM Function for printf
     */
    llvm::Function* getPrintf();

private:
    CodegenContext& ctx_;
    TaggedValueCodegen& tagged_;
    llvm::Function* printf_func_ = nullptr;
    llvm::Function* display_value_func_ = nullptr;

    /**
     * Ensure a value is a raw i64 integer, extracting from tagged_value if needed.
     * This is critical for GEP operations that require integer indices.
     * @param val The value (may be raw i64 or tagged_value struct)
     * @param name Name hint for the extracted value
     * @return Raw i64 value suitable for GEP indices
     */
    llvm::Value* ensureRawInt64(llvm::Value* val, const std::string& name = "raw_idx");

    /**
     * Shared implementation for substring / string-copy.
     * @param str_ptr Raw char* to the source string (already unpacked).
     * @param start   Start codepoint index, or nullptr to default to 0.
     * @param end     End codepoint index, or nullptr to default to (length).
     * @return Fresh string as tagged value.
     */
    llvm::Value* substringImpl(llvm::Value* str_ptr, llvm::Value* start, llvm::Value* end);

    // Callbacks for AST code generation (set by main codegen)
    using CodegenASTFunc = llvm::Value* (*)(const void* ast, void* context);
    using CodegenTypedASTFunc = void* (*)(const void* ast, void* context);
    using TypedToTaggedFunc = llvm::Value* (*)(void* typed_value, void* context);
    using ConsCreateFunc = llvm::Value* (*)(llvm::Value* car, llvm::Value* cdr, void* context);

    CodegenASTFunc codegen_ast_callback_ = nullptr;
    CodegenTypedASTFunc codegen_typed_ast_callback_ = nullptr;
    TypedToTaggedFunc typed_to_tagged_callback_ = nullptr;
    ConsCreateFunc cons_create_callback_ = nullptr;
    void* callback_context_ = nullptr;

public:
    /**
     * Set callbacks for AST code generation.
     * Called by EshkolLLVMCodeGen to inject dependencies.
     */
    void setCodegenCallbacks(
        CodegenASTFunc codegen_ast,
        CodegenTypedASTFunc codegen_typed_ast,
        TypedToTaggedFunc typed_to_tagged,
        ConsCreateFunc cons_create,
        void* context
    ) {
        codegen_ast_callback_ = codegen_ast;
        codegen_typed_ast_callback_ = codegen_typed_ast;
        typed_to_tagged_callback_ = typed_to_tagged;
        cons_create_callback_ = cons_create;
        callback_context_ = context;
    }

    /**
     * Set the display value function (C runtime).
     */
    void setDisplayValueFunc(llvm::Function* func) {
        display_value_func_ = func;
    }

    /**
     * Share the set of top-level names that are defined more than once in
     * this compilation unit (R7RS 5.3.1 redefinition).
     *
     * `display` normally short-circuits a bare variable to the `<name>_sexpr`
     * global so a procedure prints its source form. That side table is keyed
     * by name only, with no notion of which definition is current, so for a
     * redefined name it prints a stale definition -- including printing a
     * procedure body for a name now bound to a number. Those names skip the
     * short-circuit and display the runtime value, which reaches the same
     * source form through the lambda registry keyed by the live function
     * pointer.
     */
    void setRedefinedTopLevelNames(const std::unordered_set<std::string>* names) {
        redefined_toplevel_names_ = names;
    }

    /** @return true if @p name is redefined at top level (see above). */
    bool isRedefinedTopLevelName(const std::string& name) const {
        return redefined_toplevel_names_ &&
               redefined_toplevel_names_->find(name) != redefined_toplevel_names_->end();
    }

private:
    const std::unordered_set<std::string>* redefined_toplevel_names_ = nullptr;
};

} // namespace eshkol

#endif // ESHKOL_LLVM_BACKEND_ENABLED
#endif // ESHKOL_BACKEND_STRING_IO_CODEGEN_H
