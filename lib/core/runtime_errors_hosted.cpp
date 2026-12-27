/*
 * Copyright (C) tsotchke
 *
 * SPDX-License-Identifier: MIT
 *
 * Hosted runtime error helpers.
 *
 * This file owns the current stderr/logger/exit-backed error path. The symbol
 * names are still part of the generated-code runtime ABI, but the implementation
 * is hosted until the freestanding panic/error hook ABI is introduced.
 */

#include <eshkol/core/arity_contract.h>
#include <eshkol/core/runtime.h>
#include <eshkol/core/arity_contract.h>
#include <eshkol/eshkol.h>
#include <eshkol/logger.h>
#include <eshkol/exhaustive_dispatch.h>

#include <cstdarg>
#include <cstdio>
#include <string>
#include <cstdlib>
#include <cstring>
#include <cstdint>

/*
 * Current error source location (v1.3 source-span errors).
 *
 * Codegen emits a call to eshkol_set_error_location(file, line, col) on the
 * type-error branch immediately before raising, so the formatter can prefix
 * the message with "file:line:col:". Thread-local so concurrent workers don't
 * clobber one another. The file pointer is a static global string emitted by
 * codegen (stable for the program's lifetime); we hold the pointer, not a copy.
 *
 * Hot paths never touch this: it is only written on an error branch that is
 * about to abort, and only read inside the error formatter.
 */
#ifdef __clang__
#  define ESHKOL_TLS __thread
#elif defined(__GNUC__)
#  define ESHKOL_TLS __thread
#elif defined(_MSC_VER)
#  define ESHKOL_TLS __declspec(thread)
#else
#  define ESHKOL_TLS
#endif

static ESHKOL_TLS const char* g_error_loc_file = nullptr;
static ESHKOL_TLS uint32_t g_error_loc_line = 0;
static ESHKOL_TLS uint32_t g_error_loc_column = 0;

extern "C" {

/**
 * @brief Record the source location to prefix onto the next formatted error
 * message on this thread.
 *
 * Called by codegen immediately before raising a type error, so
 * eshkol_format_error_location_prefix() can render a "file:line:col: "
 * prefix. Stores the raw `file` pointer (not a copy) — codegen is expected
 * to pass a static string literal that lives for the program's lifetime.
 * Thread-local, so concurrent workers do not clobber one another's location.
 *
 * @param file    Source file name (borrowed pointer; must outlive this call).
 * @param line    Source line number (1-based).
 * @param column  Source column number (1-based), or 0 if unknown.
 */
void eshkol_set_error_location(const char* file, uint32_t line, uint32_t column) {
    g_error_loc_file = file;
    g_error_loc_line = line;
    g_error_loc_column = column;
}

/**
 * @brief Clear the current thread's recorded error source location.
 *
 * After this call, eshkol_format_error_location_prefix() will render an
 * empty prefix until eshkol_set_error_location() is called again.
 */
void eshkol_clear_error_location(void) {
    g_error_loc_file = nullptr;
    g_error_loc_line = 0;
    g_error_loc_column = 0;
}

/* Render the current "file:line:col: " prefix into `buf`. Returns the number
 * of bytes written (0 if no location is set). The trailing space is included
 * so callers can concatenate the message directly. `buf` is always a valid
 * C string on return: callers format it with "%s" unconditionally, so the
 * no-location path must leave it empty rather than uninitialized (it used to
 * return without writing, and a message raised with no recorded location
 * began with whatever bytes the caller's stack buffer held). */
static size_t eshkol_format_error_location_prefix(char* buf, size_t buflen) {
    if (buflen == 0) {
        return 0;
    }
    buf[0] = '\0';
    if (g_error_loc_line == 0) {
        return 0;
    }
    int n;
    const char* file = g_error_loc_file ? g_error_loc_file : "<unknown>";
    if (g_error_loc_column > 0) {
        n = std::snprintf(buf, buflen, "%s:%u:%u: ",
                          file, g_error_loc_line, g_error_loc_column);
    } else {
        n = std::snprintf(buf, buflen, "%s:%u: ", file, g_error_loc_line);
    }
    if (n < 0) return 0;
    return (size_t)n < buflen ? (size_t)n : buflen - 1;
}

/**
 * @brief Format and report a fatal runtime error, then raise an exception or
 * terminate the process.
 *
 * Formats `fmt`/`...` (printf-style) into a fixed 512-byte buffer, prints it
 * to stderr, and builds an eshkol_exception_t of `type` via
 * eshkol_make_exception(). If exception construction succeeds, raises it via
 * eshkol_raise() (which may perform a non-local jump / longjmp-style unwind
 * to a handler and not return); if it returns anyway, or if the exception
 * could not be constructed, the process is terminated with std::exit(1) so
 * a fatal condition can never fall through to continued execution.
 *
 * @param type  Exception category to raise.
 * @param fmt   printf-style format string for the error message.
 * @param ...   Format arguments.
 */
void eshkol_runtime_fatal(eshkol_exception_type_t type, const char* fmt, ...) {
    // The whole message, however long: it lives in a per-thread buffer that
    // is reused, so the raise below (which may not return) leaks nothing.
    static thread_local std::string message;
    va_list args;
    va_start(args, fmt);
    va_list sizing;
    va_copy(sizing, args);
    int n = std::vsnprintf(nullptr, 0, fmt, sizing);
    va_end(sizing);
    message.assign(n > 0 ? (size_t)n : 0, '\0');
    if (n > 0) std::vsnprintf(&message[0], (size_t)n + 1, fmt, args);
    va_end(args);
    const char* buf = message.c_str();

    if (!eshkol_raise_will_be_handled()) std::fprintf(stderr, "%s\n", buf);

    eshkol_exception_t* exc = eshkol_make_exception(type, buf);
    if (exc) {
        eshkol_raise(exc);
        // If eshkol_raise returns, do not let callers continue past a fatal
        // runtime condition.
    }
    std::exit(1);
}

/*
 * The capability gate at a sink.
 *
 * The policy store (lib/core/capability_policy.cpp) answers whether an
 * operation is permitted; this is where a denial becomes an Eshkol condition.
 * It lives beside eshkol_runtime_fatal because it raises through exactly the
 * same path, so a denial is catchable by `guard` like any other error and
 * carries the capability name in its message.
 *
 * With no policy installed the fast path is a single allow query and a return,
 * so programs that never install a policy are unaffected.
 */
extern "C" int eshkol_capability_runtime_allows(const char* capability);
extern "C" void eshkol_capability_runtime_deny(const char* capability);

extern "C" void eshkol_capability_enforce(const char* capability,
                                          const char* operation) {
    if (capability == nullptr || capability[0] == '\0') return;
    if (eshkol_capability_runtime_allows(capability)) return;

    eshkol_capability_runtime_deny(capability);
    if (operation != nullptr && operation[0] != '\0') {
        eshkol_runtime_fatal(ESHKOL_EXCEPTION_ERROR,
                             "capability denied: %s (%s)",
                             capability, operation);
    } else {
        eshkol_runtime_fatal(ESHKOL_EXCEPTION_ERROR,
                             "capability denied: %s",
                             capability);
    }
}

/**
 * @brief Report and raise a type error naming only the expected type (no
 * observed-value type available at the call site).
 *
 * Logs via eshkol_error() and then always raises/terminates via
 * eshkol_runtime_fatal() (ESHKOL_EXCEPTION_TYPE_ERROR) — this function never
 * returns to its caller under normal fatal-error semantics.
 *
 * @param proc_name      Name of the procedure/operation that detected the
 *                       error; "<unknown>" is substituted if NULL.
 * @param expected_type  Human-readable name of the expected type;
 *                       "<type>" is substituted if NULL.
 */
void eshkol_type_error(const char* proc_name, const char* expected_type) {
    if (!eshkol_raise_will_be_handled())
        eshkol_error("Type error in %s: expected %s",
                     proc_name ? proc_name : "<unknown>",
                     expected_type ? expected_type : "<type>");

    eshkol_runtime_fatal(ESHKOL_EXCEPTION_TYPE_ERROR,
                         "Type error in %s: expected %s",
                         proc_name ? proc_name : "<unknown>",
                         expected_type ? expected_type : "<type>");
}

/**
 * @brief Report and raise a type error naming both the expected type and the
 * actual observed type.
 *
 * Prefixes the message with the current "file:line:col: " location (see
 * eshkol_set_error_location() / eshkol_format_error_location_prefix()) when
 * one has been set, logs via eshkol_error(), and always raises/terminates
 * via eshkol_runtime_fatal() (ESHKOL_EXCEPTION_TYPE_ERROR) — never returns
 * to its caller under normal fatal-error semantics.
 *
 * @param proc_name      Name of the procedure/operation that detected the
 *                       error; "<unknown>" is substituted if NULL.
 * @param expected_type  Human-readable name of the expected type;
 *                       "<type>" is substituted if NULL.
 * @param actual_type    Human-readable name of the value's actual type;
 *                       "<unknown>" is substituted if NULL.
 */
void eshkol_type_error_with_value(const char* proc_name, const char* expected_type,
                                  const char* actual_type) {
    char prefix[320];
    eshkol_format_error_location_prefix(prefix, sizeof(prefix));

    if (!eshkol_raise_will_be_handled())
        eshkol_error("%sType error in %s: expected %s, got %s",
                     prefix,
                     proc_name ? proc_name : "<unknown>",
                     expected_type ? expected_type : "<type>",
                     actual_type ? actual_type : "<unknown>");

    eshkol_runtime_fatal(ESHKOL_EXCEPTION_TYPE_ERROR,
                         "%sType error in %s: expected %s, got %s",
                         prefix,
                         proc_name ? proc_name : "<unknown>",
                         expected_type ? expected_type : "<type>",
                         actual_type ? actual_type : "<unknown>");
}

/* Render a shape as "(3 2)" into `buf`; "(?)" when the dims pointer is NULL
 * and "()" for a rank-0 operand. Truncates past 16 dimensions, which is the
 * broadcast helper's own rank ceiling. */
static void eshkol_format_shape(char* buf, size_t buflen,
                                const int64_t* dims, int64_t ndim) {
    if (buflen == 0) return;
    if (!dims || ndim < 0) {
        std::snprintf(buf, buflen, "(?)");
        return;
    }
    size_t used = 0;
    int n = std::snprintf(buf, buflen, "(");
    if (n > 0) used = (size_t)n;
    const int64_t shown = (ndim > 16) ? 16 : ndim;
    for (int64_t i = 0; i < shown && used + 1 < buflen; i++) {
        n = std::snprintf(buf + used, buflen - used, "%s%lld",
                          i ? " " : "", (long long)dims[i]);
        if (n <= 0) break;
        used += (size_t)n;
    }
    if (ndim > shown && used + 1 < buflen) {
        n = std::snprintf(buf + used, buflen - used, " ...");
        if (n > 0) used += (size_t)n;
    }
    if (used + 1 < buflen) std::snprintf(buf + used, buflen - used, ")");
}

/**
 * @brief Report and raise a shape error for a non-broadcastable element-wise
 * pair. See the declaration in <eshkol/core/runtime.h> for the contract.
 *
 * Same shape as eshkol_type_error_with_value(): the location prefix, an
 * eshkol_error() log, then eshkol_runtime_fatal(), which raises a catchable
 * condition and never returns to the caller.
 */
void eshkol_shape_error(const char* proc_name,
                        const int64_t* a_dims, int64_t a_ndim,
                        const int64_t* b_dims, int64_t b_ndim) {
    char prefix[320];
    eshkol_format_error_location_prefix(prefix, sizeof(prefix));

    char a_buf[128];
    char b_buf[128];
    eshkol_format_shape(a_buf, sizeof(a_buf), a_dims, a_ndim);
    eshkol_format_shape(b_buf, sizeof(b_buf), b_dims, b_ndim);

    if (!eshkol_raise_will_be_handled())
        eshkol_error("%sShape mismatch in %s: shapes %s and %s are not broadcast-compatible",
                     prefix, proc_name ? proc_name : "<unknown>", a_buf, b_buf);

    eshkol_runtime_fatal(ESHKOL_EXCEPTION_ERROR,
                         "%sShape mismatch in %s: shapes %s and %s are not broadcast-compatible",
                         prefix, proc_name ? proc_name : "<unknown>", a_buf, b_buf);
}

/* Map a tagged value's runtime type to a human-readable type name. */
const char* eshkol_format_value_type_tag(eshkol_tagged_value_t v) {
    uint8_t base_type = (uint8_t)(v.type & 0x0F);
    switch (base_type) {
        case ESHKOL_VALUE_NULL:        return "null";
        case ESHKOL_VALUE_UNSPECIFIED: return "unspecified";
        case ESHKOL_VALUE_INT64:       return "integer";
        case ESHKOL_VALUE_DOUBLE:      return "double";
        case ESHKOL_VALUE_BOOL:        return "boolean";
        case ESHKOL_VALUE_CHAR:        return "character";
        case ESHKOL_VALUE_SYMBOL:      return "symbol";
        case ESHKOL_VALUE_DUAL_NUMBER: return "dual-number";
        case ESHKOL_VALUE_COMPLEX:     return "complex";
        case ESHKOL_VALUE_LOGIC_VAR:   return "logic-var";
        case ESHKOL_VALUE_CALLABLE: {
            void* p = (void*)v.data.ptr_val;
            if (!p) return "procedure";
            uint8_t sub = ESHKOL_GET_SUBTYPE(p);
            // Named enum members, not the raw 2/3 this used to compare against:
            // a magic number is a second, invisible copy of the enum that no
            // compiler checks, and CALLABLE_SUBTYPE_CONTINUATION being 3 was
            // never a fact this file could see. No default over the declared
            // members either — a new callable subtype must be given a name
            // here rather than inheriting "procedure" by omission.
            ESHKOL_EXHAUSTIVE_SWITCH_BEGIN
            switch ((callable_subtype_t)sub) {
                case CALLABLE_SUBTYPE_AD_NODE:       return "ad-node";
                case CALLABLE_SUBTYPE_CONTINUATION:  return "continuation";
                case CALLABLE_SUBTYPE_CLOSURE:
                case CALLABLE_SUBTYPE_LAMBDA_SEXPR:
                case CALLABLE_SUBTYPE_PRIMITIVE:     return "procedure";
            }
            ESHKOL_EXHAUSTIVE_SWITCH_END
            // Only reachable for a byte that is not a declared subtype at all
            // (corrupt or foreign object) — the open-set half.
            return "procedure";
        }
        case ESHKOL_VALUE_HEAP_PTR: {
            void* p = (void*)v.data.ptr_val;
            if (!p) return "null";
            uint8_t sub = ESHKOL_GET_SUBTYPE(p);
            // Exhaustive over heap_subtype_t, no default: this function is the
            // single source of the type name a runtime error reports, and a
            // subtype that falls through a default is reported to the user as
            // the generic "heap-object" — an error message that names the wrong
            // type is its own quiet wrong answer.
            ESHKOL_EXHAUSTIVE_SWITCH_BEGIN
            switch ((heap_subtype_t)sub) {
                case HEAP_SUBTYPE_CONS:           return "pair";
                case HEAP_SUBTYPE_STRING:         return "string";
                case HEAP_SUBTYPE_VECTOR:         return "vector";
                case HEAP_SUBTYPE_TENSOR:         return "tensor";
                case HEAP_SUBTYPE_MULTI_VALUE:    return "values";
                case HEAP_SUBTYPE_HASH:           return "hash-table";
                case HEAP_SUBTYPE_EXCEPTION:      return "exception";
                case HEAP_SUBTYPE_RECORD:         return "record";
                case HEAP_SUBTYPE_BYTEVECTOR:     return "bytevector";
                case HEAP_SUBTYPE_PORT:           return "port";
                case HEAP_SUBTYPE_SYMBOL:         return "symbol";
                case HEAP_SUBTYPE_BIGNUM:         return "bignum";
                case HEAP_SUBTYPE_SUBSTITUTION:   return "substitution";
                case HEAP_SUBTYPE_FACT:           return "fact";
                case HEAP_SUBTYPE_RULE:           return "rule";
                case HEAP_SUBTYPE_KNOWLEDGE_BASE: return "knowledge-base";
                case HEAP_SUBTYPE_FACTOR_GRAPH:   return "factor-graph";
                case HEAP_SUBTYPE_WORKSPACE:      return "workspace";
                case HEAP_SUBTYPE_PROMISE:        return "promise";
                case HEAP_SUBTYPE_RATIONAL:       return "rational";
                case HEAP_SUBTYPE_PRNG:           return "prng";
                case HEAP_SUBTYPE_PARAMETER:      return "parameter";
                case HEAP_SUBTYPE_DNC:            return "dnc";
                case HEAP_SUBTYPE_SDNC:           return "sdnc";
                case HEAP_SUBTYPE_TAYLOR:         return "taylor";
                case HEAP_SUBTYPE_I128:           return "i128";
            }
            ESHKOL_EXHAUSTIVE_SWITCH_END
            // Not a declared subtype: a byte read from a corrupt or foreign
            // object. Genuinely open, so a backstop rather than exhaustiveness.
            return "heap-object";
        }
        case ESHKOL_VALUE_CONS_PTR:    return "pair";
        case ESHKOL_VALUE_STRING_PTR:  return "string";
        case ESHKOL_VALUE_VECTOR_PTR:  return "vector";
        case ESHKOL_VALUE_TENSOR_PTR:  return "tensor";
        case ESHKOL_VALUE_HASH_PTR:    return "hash-table";
        case ESHKOL_VALUE_EXCEPTION:   return "exception";
        default:                       return "unknown-type";
    }
}

/* Raise a type error reporting the operand's actual runtime type
 * alongside the expected one. Generated codegen sites that have the
 * operand in scope should call this so users see "got <actual-type>"
 * instead of guessing which operand was wrong.
 */
void eshkol_type_error_with_operand(const char* proc_name,
                                    const char* expected_type,
                                    const eshkol_tagged_value_t* actual) {
    eshkol_tagged_value_t val;
    if (actual) {
        val = *actual;
    } else {
        val.type = ESHKOL_VALUE_NULL;
        val.flags = 0;
        val.reserved = 0;
        val.data.int_val = 0;
    }
    eshkol_type_error_with_value(proc_name, expected_type,
                                 eshkol_format_value_type_tag(val));
}

/* Runtime arity-contract violation. The one formatter in
 * <eshkol/core/arity_contract.h> renders the message, so it begins with the
 * shared class marker and never with a location prefix, and the condition is
 * raised as an arity error for `guard` to classify. */
void eshkol_arity_mismatch_error(const char* proc_name, int64_t expected, int64_t got) {
    char rendered[512];
    eshkol_format_arity_mismatch(rendered, sizeof(rendered), proc_name,
                                 (int)expected, (long long)got);
    eshkol_runtime_fatal(ESHKOL_EXCEPTION_ARITY_ERROR, "%s", rendered);
}

/* Wrong-type argument at an `extern` pointer parameter (ESH-0363).
 *
 * Emitted by codegen on the rejecting branch of the FFI pointer-argument guard,
 * immediately before the IntToPtr it protects. The message has to be enough to
 * find the mistake without a debugger, so it names the extern, the argument
 * POSITION (positional-argument confusion is what produces this error in
 * practice), the declared parameter type, and renders the offending value —
 * seeing `got the integer 5000` next to a parameter declared `ptr` identifies a
 * misplaced timeout immediately, where `SIGSEGV at 0x1388` did not.
 *
 * Raised through eshkol_runtime_fatal(), so `guard`/`with-exception-handler` can
 * catch it as a type error and an uncaught one exits nonzero — never a fault at
 * a synthesised address. */
void eshkol_ffi_pointer_arg_type_error(const char* extern_name,
                                       const char* real_symbol,
                                       int32_t arg_position,
                                       const char* declared_type,
                                       uint8_t observed_type,
                                       uint64_t observed_bits) {
    eshkol_tagged_value_t observed;
    observed.type = observed_type;
    observed.flags = 0;
    observed.reserved = 0;
    observed.data.int_val = (int64_t)observed_bits;

    const char* observed_name = eshkol_format_value_type_tag(observed);

    /* Render the value itself for the tags this guard actually rejects. */
    char value_text[128];
    switch (observed_type) {
        case ESHKOL_VALUE_INT64:
            std::snprintf(value_text, sizeof(value_text), "the integer %lld",
                          (long long)(int64_t)observed_bits);
            break;
        case ESHKOL_VALUE_DOUBLE: {
            double d;
            std::memcpy(&d, &observed_bits, sizeof(d));
            std::snprintf(value_text, sizeof(value_text), "the number %g", d);
            break;
        }
        case ESHKOL_VALUE_BOOL:
            std::snprintf(value_text, sizeof(value_text), "%s",
                          observed_bits ? "#t" : "#f");
            break;
        case ESHKOL_VALUE_CHAR:
            std::snprintf(value_text, sizeof(value_text), "a character");
            break;
        default:
            std::snprintf(value_text, sizeof(value_text), "a %s", observed_name);
            break;
    }

    const char* name = extern_name && extern_name[0] ? extern_name : "<extern>";
    const char* declared = declared_type && declared_type[0] ? declared_type : "ptr";
    const bool distinct_symbol = real_symbol && real_symbol[0] &&
                                 std::strcmp(real_symbol, name) != 0;

    char prefix[320];
    eshkol_format_error_location_prefix(prefix, sizeof(prefix));

    if (distinct_symbol) {
        if (!eshkol_raise_will_be_handled())
            eshkol_error("%sFFI type error in %s (C symbol %s): argument %d is declared "
                         "`%s` and requires a string or pointer handle, but got %s",
                         prefix, name, real_symbol, (int)arg_position, declared, value_text);
        eshkol_runtime_fatal(ESHKOL_EXCEPTION_TYPE_ERROR,
                             "%sFFI type error in %s (C symbol %s): argument %d is declared "
                             "`%s` and requires a string or pointer handle, but got %s",
                             prefix, name, real_symbol, (int)arg_position, declared, value_text);
    } else {
        if (!eshkol_raise_will_be_handled())
            eshkol_error("%sFFI type error in %s: argument %d is declared `%s` and requires "
                         "a string or pointer handle, but got %s",
                         prefix, name, (int)arg_position, declared, value_text);
        eshkol_runtime_fatal(ESHKOL_EXCEPTION_TYPE_ERROR,
                             "%sFFI type error in %s: argument %d is declared `%s` and requires "
                             "a string or pointer handle, but got %s",
                             prefix, name, (int)arg_position, declared, value_text);
    }
}

}  // extern "C"

/* The closure call protocol's one refusal (SW-204, SW-216).
 *
 * Emitted by codegenClosureCall at the call boundary when the callee is not a
 * procedure (expected < 0) or when the argument count is not one the callee's
 * declaration accepts: exactly `expected`, or at least `expected` for a
 * variadic procedure. Raised through eshkol_runtime_fatal(), so `guard` and
 * `with-exception-handler` catch it and an uncaught one exits nonzero. The
 * wording is the shared arity contract (<eshkol/core/arity_contract.h>). */
extern "C" void eshkol_procedure_call_error(const eshkol_tagged_value_t* callee,
                                            int64_t expected, int64_t got,
                                            int64_t variadic) {
    if (expected < 0) {
        eshkol_type_error_with_operand("apply", "procedure", callee);
        std::exit(1);
    }
    /* The VM's closures carry no name, so both engines render the same
     * "<procedure>" and a program printing the message sees one answer. */
    const char* name = "<procedure>";
    if (!variadic) {
        eshkol_arity_mismatch_error(name, expected, got);   /* the one raiser */
        std::exit(1);
    }
    char msg[512];
    std::snprintf(msg, sizeof(msg),
                  ESHKOL_ARITY_MISMATCH_PREFIX
                  "%s expects at least %lld argument%s but got %lld",
                  name, (long long)expected, expected == 1 ? "" : "s",
                  (long long)got);
    eshkol_runtime_fatal(ESHKOL_EXCEPTION_ARITY_ERROR, "%s", msg);
}
