/*
 * Copyright (C) tsotchke
 *
 * SPDX-License-Identifier: MIT
 *
 * Hosted display and current port runtime support.
 */

#include "arena_memory.h"
#include "../../inc/eshkol/exhaustive_dispatch.h"
#include "../../inc/eshkol/core/bignum.h"
#include "../../inc/eshkol/core/logic.h"
#include "../../inc/eshkol/core/inference.h"
#include "../../inc/eshkol/core/workspace.h"
#include "../../inc/eshkol/core/rational.h"
#include "../../inc/eshkol/core/dtoa_shortest.h"
#include "../../inc/eshkol/core/symbol_syntax.h"

// Native i128 decimal renderer (lib/core/i128_runtime.cpp).
extern "C" void eshkol_i128_display(const void* payload, void* stream);

#include <cstdio>
#include <cstring>
#include <cmath>

// ===== R7RS FLONUM EXTERNAL REPRESENTATION =====
// Single source of truth for rendering an IEEE double as text. R7RS (6.2.6 /
// 7.1.1) mandates the special external representations +inf.0 / -inf.0 /
// +nan.0 for the non-finite flonums, and requires number->string on an inexact
// real to produce a string that reads back to the SAME double (round-trip).
// Every double-formatting site — display, write, number->string, logic-term
// printing — routes through this so the representation is consistent everywhere
// it matters.
//
// The formatter emits the SHORTEST round-trip decimal (see dtoa_shortest.h);
// the previous "%g" convention truncated to 6 significant figures, silently
// dropping precision from high-accuracy results (issue #310). The same routine
// backs the bytecode VM, so native JIT/AOT and the VM produce identical text.
extern "C" int eshkol_format_double(char* buf, size_t n, double v) {
    return eshkol_dtoa_shortest(buf, n, v);
}

// Convenience wrapper: print a double to a FILE* in R7RS external form.
// Typed as void* in the public header so eshkol.h need not pull in <cstdio>.
extern "C" void eshkol_fprint_double(void* file, double v) {
    char tmp[64];
    eshkol_format_double(tmp, sizeof(tmp), v);
    fputs(tmp, file ? (FILE*)file : stdout);
}

// ===== UNIFIED DISPLAY IMPLEMENTATION =====
// Single source of truth for displaying all Eshkol values

// Forward declarations for internal helpers
static void display_tensor(uint64_t tensor_ptr, eshkol_display_opts_t* opts);
static void display_vector(uint64_t vector_ptr, eshkol_display_opts_t* opts);
static void display_char(uint32_t codepoint, eshkol_display_opts_t* opts);

// R7RS `write` string external representation: wrap in double quotes and
// escape the characters the reader would otherwise mis-parse. `\\` and `\"`
// are mandatory; `\a \b \t \n \r` are the named mnemonic escapes; every
// other control byte is emitted as an inline hex escape `\xNN;`. Bytes >=
// 0x80 (UTF-8 continuation/lead bytes) pass through untouched so multi-byte
// characters round-trip. `display` never calls this — only `write`.
static void write_escaped_string(FILE* out, const char* data, size_t len) {
    fputc('"', out);
    for (size_t i = 0; i < len; i++) {
        unsigned char c = (unsigned char)data[i];
        switch (c) {
            case '"':  fputs("\\\"", out); break;
            case '\\': fputs("\\\\", out); break;
            case '\a': fputs("\\a", out); break;
            case '\b': fputs("\\b", out); break;
            case '\t': fputs("\\t", out); break;
            case '\n': fputs("\\n", out); break;
            case '\r': fputs("\\r", out); break;
            default:
                if (c < 0x20 || c == 0x7f) {
                    fprintf(out, "\\x%x;", (unsigned)c);
                } else {
                    fputc((int)c, out);
                }
                break;
        }
    }
    fputc('"', out);
}

// R7RS `write` symbol external representation. A name the 7.1.1 <identifier>
// grammar spells without bars goes out bare — `(write 'foo)` is still `foo`
// — and anything else is wrapped in vertical lines with its <symbol element>*
// body escaped, so `(write (string->symbol "weird sym"))` emits
// `|weird sym|` and reads back as the same symbol. The needs-bars predicate
// and the escaper live in <eshkol/core/symbol_syntax.h> because the VM writer
// has to make byte-identical decisions. `display` never calls this — only
// `write` — so display output is unchanged.
//
// Length is taken with strlen, matching how symbol names are stored (a
// NUL-terminated block behind the HEAP_SUBTYPE_SYMBOL header, allocated by
// several paths that do not agree on what `header->size` counts). A name with
// an embedded NUL therefore renders up to that NUL; that is a property of the
// symbol representation, not of this escaper.
static void write_symbol_name(FILE* out, const char* name) {
    if (!name) return;
    size_t len = strlen(name);
    if (!eshkol_symbol_needs_bars(name, len)) {
        fwrite(name, 1, len, out);
        return;
    }
    size_t body = eshkol_symbol_escaped_body_len(name, len);
    char stack_buf[256];
    char* buf = (body + 1 <= sizeof(stack_buf))
                    ? stack_buf
                    : (char*)malloc(body + 1);
    if (!buf) {  // last resort: emit the raw name rather than nothing
        fwrite(name, 1, len, out);
        return;
    }
    eshkol_symbol_escape_body(name, len, buf);
    fputc('|', out);
    fwrite(buf, 1, body, out);
    fputc('|', out);
    if (buf != stack_buf) free(buf);
}

// ─── R7RS current-output-port / current-input-port / current-error-port ───
// The cells back the Scheme-level `current-output-port` / etc. parameter
// objects. `parameterize` mutates them via the setter; runtime helpers
// (display/write/newline with no explicit port arg) read them.
//
// Default to NULL → fall back to stdio in get_output(). Lazy default so
// constructors run before any FILE* is portable to capture (Windows DLLs).
static FILE* g_current_output_fp = nullptr;
static FILE* g_current_input_fp  = nullptr;
static FILE* g_current_error_fp  = nullptr;

/** @brief Return the current-output-port FILE*, defaulting to stdout when unset. */
extern "C" void* eshkol_runtime_current_output_fp(void) {
    return (void*)(g_current_output_fp ? g_current_output_fp : stdout);
}
/** @brief Return the current-input-port FILE*, defaulting to stdin when unset. */
extern "C" void* eshkol_runtime_current_input_fp(void) {
    return (void*)(g_current_input_fp ? g_current_input_fp : stdin);
}
/** @brief Return the current-error-port FILE*, defaulting to stderr when unset. */
extern "C" void* eshkol_runtime_current_error_fp(void) {
    return (void*)(g_current_error_fp ? g_current_error_fp : stderr);
}
/**
 * @brief Set the FILE* backing `current-output-port`.
 *
 * Called by the `parameterize` machinery when rebinding the port parameter;
 * a null `fp` reverts subsequent reads to the stdio default.
 * @param fp  New output FILE* (may be null).
 */
extern "C" void eshkol_runtime_set_current_output_fp(void* fp) {
    g_current_output_fp = (FILE*)fp;
}

// Helper used by `(string ch ch ...)` and similar: encode a single codepoint
// as UTF-8 into `out`, returning the number of bytes written (1..4). The
// pre-fix codegen truncated each codepoint to one byte, mangling every
// non-ASCII char in `(string ch …)` and `(string-append (string ch) …)` —
// causing Quirk 15 (Unicode block chars hung the bench output).
static int eshkol_utf8_encode_one(uint32_t cp, char* out) {
    if (cp < 0x80) {
        out[0] = (char)cp;
        return 1;
    } else if (cp < 0x800) {
        out[0] = (char)(0xC0 | (cp >> 6));
        out[1] = (char)(0x80 | (cp & 0x3F));
        return 2;
    } else if (cp < 0x10000) {
        out[0] = (char)(0xE0 |  (cp >> 12));
        out[1] = (char)(0x80 | ((cp >> 6) & 0x3F));
        out[2] = (char)(0x80 |  (cp & 0x3F));
        return 3;
    } else if (cp < 0x110000) {
        out[0] = (char)(0xF0 |  (cp >> 18));
        out[1] = (char)(0x80 | ((cp >> 12) & 0x3F));
        out[2] = (char)(0x80 | ((cp >> 6) & 0x3F));
        out[3] = (char)(0x80 |  (cp & 0x3F));
        return 4;
    }
    // Out-of-range codepoint — encode replacement char U+FFFD.
    out[0] = (char)0xEF; out[1] = (char)0xBF; out[2] = (char)0xBD;
    return 3;
}

// Build a HEAP_SUBTYPE_STRING from N codepoints, encoded as UTF-8.
// Caller passes `n` codepoints; we compute the total byte length, allocate
// (n bytes plus a few for multi-byte expansion plus null terminator), and
// fill. Returns the arena-allocated, null-terminated UTF-8 char* — same
// shape as any other Eshkol string, so display / fputs work unchanged.
extern "C" void* eshkol_string_from_codepoints(void* arena_void,
                                               const int64_t* codepoints,
                                               uint64_t n) {
    arena_t* arena = (arena_t*)arena_void;
    if (!arena || (!codepoints && n > 0)) return nullptr;

    // Compute exact byte length first so we don't waste arena space.
    size_t bytes = 0;
    for (uint64_t i = 0; i < n; i++) {
        uint32_t cp = (uint32_t)codepoints[i];
        if      (cp < 0x80)     bytes += 1;
        else if (cp < 0x800)    bytes += 2;
        else if (cp < 0x10000)  bytes += 3;
        else if (cp < 0x110000) bytes += 4;
        else                    bytes += 3;  // U+FFFD replacement
    }

    char* str = (char*)arena_allocate_with_header(
        arena, bytes + 1, HEAP_SUBTYPE_STRING, 0);
    if (!str) return nullptr;

    char* p = str;
    for (uint64_t i = 0; i < n; i++) {
        p += eshkol_utf8_encode_one((uint32_t)codepoints[i], p);
    }
    *p = '\0';
    return (void*)str;
}
/**
 * @brief Set the FILE* backing `current-input-port`.
 * @param fp  New input FILE* (may be null to revert to the stdio default).
 */
extern "C" void eshkol_runtime_set_current_input_fp(void* fp) {
    g_current_input_fp = (FILE*)fp;
}
/**
 * @brief Set the FILE* backing `current-error-port`.
 * @param fp  New error FILE* (may be null to revert to the stdio default).
 */
extern "C" void eshkol_runtime_set_current_error_fp(void* fp) {
    g_current_error_fp = (FILE*)fp;
}

// Get output stream (defaults to stdout via current-output-port parameter)
static FILE* get_output(eshkol_display_opts_t* opts) {
    if (opts && opts->output) {
        return (FILE*)opts->output;
    }
    return (FILE*)eshkol_runtime_current_output_fp();
}

// Display a single tagged value
void eshkol_display_value(const eshkol_tagged_value_t* value) {
    eshkol_display_opts_t opts = eshkol_display_default_opts();
    eshkol_display_value_opts(value, &opts);
}

/**
 * @brief Core dispatcher that renders one tagged value to `opts->output` (or the
 * current-output-port default).
 *
 * Switches on the value's base type (masking off exactness flags for immediate
 * types, using the raw tag for consolidated HEAP_PTR/CALLABLE/legacy types) and
 * recurses into the appropriate helper: lists, vectors, tensors, closures,
 * lambdas, bignums, rationals, complex numbers, logic-engine objects, etc.
 * Honors `opts->quote_strings` (write vs. display semantics), `opts->max_depth`
 * (an explicit elision, when set above zero, truncates with "..."), and
 * `opts->show_types` for the unknown-type fallback. This is the single
 * recursion point every other display helper in this file calls back into.
 *
 * @param value  Tagged value to render; a null pointer prints "()".
 * @param opts   Display options (output port, depth state, quoting); must be non-null.
 */
// ───────────────────────────────────────────────────────────────────────────
// Printing carries its own stack
//
// A value nests as deeply as the reader could read it, and reading has no
// depth limit, so the descent into a list's car and into a vector's elements
// is carried on an explicit work stack: a million-level quoted datum prints
// in full on a constant number of native frames. A list or vector body
// carries its cursor rather than being expanded up front, so a long sequence
// costs one work item, not one per element.
//
// `opts->max_depth` is an explicit elision control, honoured when it is set
// above zero; zero, the default, prints the value as deep as it goes.
// ───────────────────────────────────────────────────────────────────────────

namespace {

enum DisplayWorkKind { DV_VALUE, DV_LIST_REST, DV_VECTOR_REST, DV_TEXT };

struct DisplayWork {
    DisplayWorkKind       kind;
    eshkol_tagged_value_t value;   // DV_VALUE
    uint64_t              ptr;     // DV_LIST_REST / DV_VECTOR_REST
    uint64_t              index;   // vector cursor, or "not the first element"
    uint64_t              length;  // vector length
    int                   depth;
    const char*           text;    // DV_TEXT
};

struct DisplayStack {
    DisplayWork  inline_slots[64];
    DisplayWork* slots = inline_slots;
    size_t       n = 0;
    size_t       cap = 64;
    bool         heap = false;
    bool         failed = false;

    ~DisplayStack() { if (heap) free(slots); }

    void push(const DisplayWork& w) {
        if (failed) return;
        if (n == cap) {
            const size_t next = cap * 2;
            DisplayWork* grown;
            if (heap) {
                grown = (DisplayWork*)realloc(slots, next * sizeof(DisplayWork));
            } else {
                grown = (DisplayWork*)malloc(next * sizeof(DisplayWork));
                if (grown) memcpy(grown, slots, n * sizeof(DisplayWork));
            }
            if (!grown) { failed = true; return; }
            slots = grown;
            cap = next;
            heap = true;
        }
        slots[n++] = w;
    }

    void push_value(const eshkol_tagged_value_t& v, int depth) {
        DisplayWork w{}; w.kind = DV_VALUE; w.value = v; w.depth = depth; push(w);
    }
    void push_list(uint64_t ptr, int depth, uint64_t not_first) {
        DisplayWork w{}; w.kind = DV_LIST_REST; w.ptr = ptr; w.depth = depth;
        w.index = not_first; push(w);
    }
    void push_vector(uint64_t ptr, int depth, uint64_t index, uint64_t length) {
        DisplayWork w{}; w.kind = DV_VECTOR_REST; w.ptr = ptr; w.depth = depth;
        w.index = index; w.length = length; push(w);
    }
    void push_text(const char* text) {
        DisplayWork w{}; w.kind = DV_TEXT; w.text = text; push(w);
    }
};

} // namespace

static void display_value_step(const eshkol_tagged_value_t* value,
                               eshkol_display_opts_t* opts,
                               int depth, DisplayStack* stack);
static void display_drain(eshkol_display_opts_t* opts, DisplayStack* stack);

/* Open a list body and queue the rest of it. */
static void display_push_list(DisplayStack* stack, uint64_t cons_ptr,
                              int depth, eshkol_display_opts_t* opts) {
    if (cons_ptr == 0) { fprintf(get_output(opts), "()"); return; }
    fprintf(get_output(opts), "(");
    stack->push_list(cons_ptr, depth + 1, 0);
}

/* Open a vector body and queue the rest of it. */
static void display_push_vector(DisplayStack* stack, uint64_t vector_ptr,
                                int depth, eshkol_display_opts_t* opts) {
    FILE* out = get_output(opts);
    if (vector_ptr == 0) { fprintf(out, "#()"); return; }
    const uint64_t length = *(uint64_t*)vector_ptr;
    /* The same sanity bound the vector printer has always applied. */
    if (length > 10000) { fprintf(out, "#<invalid-vector>"); return; }
    fprintf(out, "#(");
    stack->push_vector(vector_ptr, depth + 1, 0, length);
}

static void display_value_step(const eshkol_tagged_value_t* value,
                               eshkol_display_opts_t* opts,
                               int depth, DisplayStack* stack) {
    if (!value) {
        fprintf(get_output(opts), "()");
        return;
    }

    // An explicit elision, when one was asked for.
    if (opts->max_depth > 0 && depth > opts->max_depth) {
        fprintf(get_output(opts), "...");
        return;
    }

    uint8_t full_type = value->type;
    // Compute base type correctly:
    // - Legacy types (>= 32): use full_type directly, no masking
    // - Consolidated (8-15) and multimedia (16-31): use full_type directly
    // - Immediate types (< 8): might have exactness flags, mask with 0x0F
    uint8_t base_type;
    if (full_type >= 32) {
        base_type = full_type;  // Legacy types: CONS_PTR=32, STRING_PTR=33, etc.
    } else if (full_type >= 8) {
        base_type = full_type;  // Consolidated/multimedia: HEAP_PTR=8, HANDLE=16, etc.
    } else {
        base_type = full_type & 0x0F;  // Immediate types: strip exactness flags
    }

    // Check for port types BEFORE the switch (they use special flag encoding)
    // Input port: CONS_PTR | 0x10 = 48
    // Output port: CONS_PTR | 0x40 = 96 (NOT 0x20! CONS_PTR=32=0x20)
    if (full_type == (ESHKOL_VALUE_CONS_PTR | 0x10)) {
        FILE* fp = (FILE*)value->data.ptr_val;
        int fd = fp ? fileno(fp) : -1;
        fprintf(get_output(opts), "#<input-port fd:%d>", fd);
        return;
    }
    if (full_type == (ESHKOL_VALUE_CONS_PTR | 0x40)) {
        FILE* fp = (FILE*)value->data.ptr_val;
        int fd = fp ? fileno(fp) : -1;
        fprintf(get_output(opts), "#<output-port fd:%d>", fd);
        return;
    }

    switch (base_type) {
        case ESHKOL_VALUE_NULL:
            fprintf(get_output(opts), "()");
            break;

        case ESHKOL_VALUE_UNSPECIFIED:
            // ADR-0024: the unspecified value produces no output, as the
            // bytecode VM's VAL_VOID does.
            break;

        case ESHKOL_VALUE_HEAP_PTR: {
            // Consolidated heap pointer - read subtype from object header
            void* data_ptr = (void*)value->data.ptr_val;
            if (!data_ptr) {
                fprintf(get_output(opts), "()");
                break;
            }
            eshkol_object_header_active_t* header = ESHKOL_GET_HEADER(data_ptr);
            if (!eshkol_heap_subtype_is_declared(header->subtype)) {
                // Open-set half: a subtype byte that is not a declared member
                // at all (corrupt header, foreign object, headerless
                // allocation). Named loudly rather than absorbed.
                fprintf(get_output(opts), "#<heap:%d>", header->subtype);
                break;
            }
            // Closed-set half. Exhaustive over heap_subtype_t, no default. `display` is where a
            // value tells the user what it is; a subtype that falls through a
            // default prints as "#<heap:23>", a number the reader must go look
            // up, and nothing anywhere fails when a new subtype starts doing
            // that. Naming every member means a new one has to be given a
            // printed form deliberately.
            ESHKOL_EXHAUSTIVE_SWITCH_BEGIN
            switch ((heap_subtype_t)header->subtype) {
                case HEAP_SUBTYPE_CONS:
                    display_push_list(stack, value->data.ptr_val, depth, opts);
                    break;
                case HEAP_SUBTYPE_STRING: {
                    // Use the header's recorded byte length, NOT strlen, so
                    // that strings containing embedded NUL bytes are emitted
                    // in full. `arena_allocate_string_with_header` stores
                    // `length + 1` (including the trailing NUL terminator)
                    // in `header->size`, so subtract one to get the payload
                    // byte count.  Without this, `(display rgb-bytes
                    // binary-port)` truncates at the first 0x00 byte —
                    // blocking P6 PPM raw-output and any other binary
                    // protocol that pipes through `display`.
                    uint32_t raw_size = ESHKOL_GET_OBJ_SIZE(data_ptr);
                    size_t payload = (raw_size > 0) ? (size_t)raw_size - 1 : 0;
                    FILE* out = get_output(opts);
                    if (opts->quote_strings) {
                        write_escaped_string(out, (const char*)data_ptr, payload);
                    } else {
                        if (payload > 0) fwrite(data_ptr, 1, payload, out);
                    }
                    break;
                }
                case HEAP_SUBTYPE_SYMBOL:
                    // `display` emits the bare name (homoiconic representation);
                    // `write` adds R7RS 7.1.1 vertical bars when the name needs
                    // them to read back as this same symbol.
                    if (opts->quote_strings) {
                        write_symbol_name(get_output(opts), (const char*)data_ptr);
                    } else {
                        fprintf(get_output(opts), "%s", (const char*)data_ptr);
                    }
                    break;
                case HEAP_SUBTYPE_VECTOR:
                    display_push_vector(stack, value->data.ptr_val, depth, opts);
                    break;
                case HEAP_SUBTYPE_TENSOR:
                    display_tensor(value->data.ptr_val, opts);
                    break;
                case HEAP_SUBTYPE_HASH:
                    fprintf(get_output(opts), "#<hash>");
                    break;
                case HEAP_SUBTYPE_EXCEPTION:
                    fprintf(get_output(opts), "#<exception>");
                    break;
                case HEAP_SUBTYPE_MULTI_VALUE:
                    fprintf(get_output(opts), "#<values>");
                    break;
                case HEAP_SUBTYPE_BIGNUM:
                    eshkol_bignum_display((const eshkol_bignum_t*)data_ptr, get_output(opts));
                    break;
                case HEAP_SUBTYPE_I128:
                    // Fixed-width i128: display/write both show plain decimal.
                    eshkol_i128_display(data_ptr, get_output(opts));
                    break;
                case HEAP_SUBTYPE_SUBSTITUTION:
                    eshkol_display_substitution((const eshkol_substitution_t*)data_ptr, get_output(opts));
                    break;
                case HEAP_SUBTYPE_FACT:
                    eshkol_display_fact((const eshkol_fact_t*)data_ptr, get_output(opts));
                    break;
                case HEAP_SUBTYPE_RULE:
                    eshkol_display_rule((const eshkol_rule_t*)data_ptr, get_output(opts));
                    break;
                case HEAP_SUBTYPE_KNOWLEDGE_BASE:
                    eshkol_display_kb((const eshkol_knowledge_base_t*)data_ptr, get_output(opts));
                    break;
                case HEAP_SUBTYPE_FACTOR_GRAPH:
                    eshkol_display_factor_graph((const eshkol_factor_graph_t*)data_ptr, get_output(opts));
                    break;
                case HEAP_SUBTYPE_WORKSPACE:
                    eshkol_display_workspace((const eshkol_workspace_t*)data_ptr, get_output(opts));
                    break;
                case HEAP_SUBTYPE_PROMISE:
                    fprintf(get_output(opts), "#<promise>");
                    break;
                case HEAP_SUBTYPE_RATIONAL: {
                    // Handles both int64 and bignum-magnitude rationals.
                    eshkol_rational_display(data_ptr, get_output(opts));
                    break;
                }
                case HEAP_SUBTYPE_PRNG:
                    fprintf(get_output(opts), "#<prng>");
                    break;
                case HEAP_SUBTYPE_PARAMETER:
                    fprintf(get_output(opts), "#<parameter>");
                    break;
                case HEAP_SUBTYPE_RECORD:
                    // Records allocate through the vector allocator, so a live
                    // record normally arrives stamped HEAP_SUBTYPE_VECTOR and
                    // is printed above. Named here so a future record allocator
                    // that stamps subtype 7 prints as a record rather than as
                    // "#<heap:7>".
                    fprintf(get_output(opts), "#<record>");
                    break;
                case HEAP_SUBTYPE_BYTEVECTOR:
                    fprintf(get_output(opts), "#<bytevector>");
                    break;
                case HEAP_SUBTYPE_PORT:
                    // A port normally rides on HEAP_PTR with the port flag bits
                    // set and is handled by the flagged-type checks well above
                    // this switch; reaching here means a port object with no
                    // flags, which still deserves a name.
                    fprintf(get_output(opts), "#<port>");
                    break;
                case HEAP_SUBTYPE_DNC:
                    fprintf(get_output(opts), "#<dnc>");
                    break;
                case HEAP_SUBTYPE_SDNC:
                    fprintf(get_output(opts), "#<sdnc>");
                    break;
                case HEAP_SUBTYPE_TAYLOR:
                    fprintf(get_output(opts), "#<taylor>");
                    break;
            }
            ESHKOL_EXHAUSTIVE_SWITCH_END
            break;
        }

        case ESHKOL_VALUE_CALLABLE: {
            // Consolidated callable - read subtype from object header
            void* data_ptr = (void*)value->data.ptr_val;
            if (!data_ptr) {
                fprintf(get_output(opts), "#<procedure>");
                break;
            }
            eshkol_object_header_active_t* header = ESHKOL_GET_HEADER(data_ptr);
            if (!eshkol_callable_subtype_is_declared(header->subtype)) {
                fprintf(get_output(opts), "#<callable:%d>", header->subtype);
                break;
            }
            ESHKOL_EXHAUSTIVE_SWITCH_BEGIN
            switch ((callable_subtype_t)header->subtype) {
                case CALLABLE_SUBTYPE_CLOSURE:
                    eshkol_display_closure(value->data.ptr_val, opts);
                    break;
                case CALLABLE_SUBTYPE_LAMBDA_SEXPR:
                    eshkol_display_lambda(value->data.ptr_val, opts);
                    break;
                case CALLABLE_SUBTYPE_AD_NODE:
                    /* A dense AD result is a callable wrapper around its
                     * tensor payload.  Render its visible 1-D value like the
                     * tensor it represents (SW-188), while scalar AD nodes
                     * retain the diagnostic representation. */
                    {
                        const ad_node* node = (const ad_node*)data_ptr;
                        if (node->tensor_value && node->shape && node->ndim == 1) {
                            const double* values = (const double*)node->tensor_value;
                            fprintf(get_output(opts), "#(");
                            for (int64_t i = 0; i < node->shape[0]; ++i) {
                                if (i) fputc(' ', get_output(opts));
                                eshkol_fprint_double(get_output(opts), values[i]);
                            }
                            fprintf(get_output(opts), ")");
                        } else {
                            fprintf(get_output(opts), "#<ad-node>");
                        }
                    }
                    break;
                case CALLABLE_SUBTYPE_PRIMITIVE:
                    fprintf(get_output(opts), "#<primitive>");
                    break;
                case CALLABLE_SUBTYPE_CONTINUATION:
                    fprintf(get_output(opts), "#<continuation>");
                    break;
            }
            ESHKOL_EXHAUSTIVE_SWITCH_END
            break;
        }

        case ESHKOL_VALUE_LOGIC_VAR:
            eshkol_display_logic_var(value->data.int_val, get_output(opts));
            break;

        case ESHKOL_VALUE_INT64:
            fprintf(get_output(opts), "%lld", (long long)value->data.int_val);
            break;

        case ESHKOL_VALUE_DOUBLE:
            eshkol_fprint_double(get_output(opts), value->data.double_val);
            break;

        case ESHKOL_VALUE_BOOL:
            fprintf(get_output(opts), "%s", value->data.int_val ? "#t" : "#f");
            break;

        case ESHKOL_VALUE_CHAR:
            display_char((uint32_t)value->data.int_val, opts);
            break;

        case ESHKOL_VALUE_STRING_PTR:
            if (opts->quote_strings) {
                const char* s = (const char*)value->data.ptr_val;
                write_escaped_string(get_output(opts), s, s ? strlen(s) : 0);
            } else {
                fprintf(get_output(opts), "%s", (const char*)value->data.ptr_val);
            }
            break;

        case ESHKOL_VALUE_SYMBOL:
            if (opts->quote_strings) {
                write_symbol_name(get_output(opts), (const char*)value->data.ptr_val);
            } else {
                fprintf(get_output(opts), "%s", (const char*)value->data.ptr_val);
            }
            break;

        case ESHKOL_VALUE_CONS_PTR:
            display_push_list(stack, value->data.ptr_val, depth, opts);
            break;

        case ESHKOL_VALUE_LAMBDA_SEXPR:
            eshkol_display_lambda(value->data.ptr_val, opts);
            break;

        case ESHKOL_VALUE_CLOSURE_PTR:
            eshkol_display_closure(value->data.ptr_val, opts);
            break;

        case ESHKOL_VALUE_TENSOR_PTR:
            display_tensor(value->data.ptr_val, opts);
            break;

        case ESHKOL_VALUE_VECTOR_PTR:
            display_push_vector(stack, value->data.ptr_val, depth, opts);
            break;

        case ESHKOL_VALUE_DUAL_NUMBER: {
            eshkol_dual_number_t* dual = (eshkol_dual_number_t*)value->data.ptr_val;
            if (dual) {
                char dv[48], dd[48];
                eshkol_format_double(dv, sizeof(dv), dual->value);
                eshkol_format_double(dd, sizeof(dd), dual->derivative);
                fprintf(get_output(opts), "(dual %s %s)", dv, dd);
            } else {
                fprintf(get_output(opts), "(dual 0 0)");
            }
            break;
        }

        case ESHKOL_VALUE_COMPLEX: {
            // Complex number: data.ptr_val points to {double real, double imag}
            double* parts = (double*)value->data.ptr_val;
            if (parts) {
                double re = parts[0];
                double im = parts[1];
                FILE* cf = get_output(opts);
                char rbuf[64];
                if (im == 0.0) {
                    // Purely real complex: print just the real part.
                    eshkol_format_double(rbuf, sizeof(rbuf), re);
                    fputs(rbuf, cf);
                } else {
                    // R7RS external repr: <real>±<imag>i, with the real part
                    // omitted when it is zero and the ±i shorthand for ±1.
                    if (re != 0.0) {
                        eshkol_format_double(rbuf, sizeof(rbuf), re);
                        fputs(rbuf, cf);
                    }
                    if (im == 1.0) {
                        fputs("+i", cf);
                    } else if (im == -1.0) {
                        fputs("-i", cf);
                    } else {
                        char ibuf[64];
                        eshkol_format_double(ibuf, sizeof(ibuf), im);
                        // Guarantee an explicit sign on the imaginary part.
                        if (ibuf[0] != '+' && ibuf[0] != '-') {
                            fputc('+', cf);
                        }
                        fputs(ibuf, cf);
                        fputc('i', cf);
                    }
                }
            } else {
                fprintf(get_output(opts), "0");
            }
            break;
        }

        case ESHKOL_VALUE_AD_NODE_PTR:
            fprintf(get_output(opts), "#<ad-node>");
            break;

        case ESHKOL_VALUE_HASH_PTR: {
            eshkol_hash_table_t* ht = (eshkol_hash_table_t*)value->data.ptr_val;
            if (!ht) {
                fprintf(get_output(opts), "#<hash:0>");
            } else {
                fprintf(get_output(opts), "#<hash:%zu>", ht->size);
            }
            break;
        }

        default:
            if (opts->show_types) {
                fprintf(get_output(opts), "#<unknown-type-%d:0x%llx>",
                       base_type, (unsigned long long)value->data.ptr_val);
            } else {
                fprintf(get_output(opts), "#<unknown>");
            }
            break;
    }
}

// Scheme 'write' semantics - quotes strings
/**
 * @brief Displays one value, carrying its nesting on this function's own work
 *        stack rather than on the native stack.
 *
 * Honors `opts->quote_strings` (write vs. display semantics) and
 * `opts->max_depth` when that is set above zero.
 */
void eshkol_display_value_opts(const eshkol_tagged_value_t* value,
                               eshkol_display_opts_t* opts) {
    DisplayStack stack;
    display_value_step(value, opts, 0, &stack);
    display_drain(opts, &stack);
}

void eshkol_write_value(const eshkol_tagged_value_t* value) {
    eshkol_display_opts_t opts = eshkol_display_default_opts();
    opts.quote_strings = 1;
    eshkol_display_value_opts(value, &opts);
}

/** @brief Like `eshkol_write_value`, but renders to an explicit port (FILE*) instead of current-output-port. */
void eshkol_write_value_to_port(const eshkol_tagged_value_t* value, void* port) {
    eshkol_display_opts_t opts = eshkol_display_default_opts();
    opts.quote_strings = 1;
    opts.output = port;
    eshkol_display_value_opts(value, &opts);
}

/** @brief Display a value (unquoted strings) to an explicit port (FILE*) instead of current-output-port. */
void eshkol_display_value_to_port(const eshkol_tagged_value_t* value, void* port) {
    eshkol_display_opts_t opts = eshkol_display_default_opts();
    opts.output = port;
    eshkol_display_value_opts(value, &opts);
}

// Display a list (cons cell chain)
/**
 * @brief Drains a display work stack, emitting in order.
 *
 * Native stack use is constant in how deeply the value nests. When the stack
 * cannot grow, the remaining structure is elided rather than the process
 * ending, and the elision is visible in what was written.
 */
static void display_drain(eshkol_display_opts_t* opts, DisplayStack* stack) {
    FILE* out = get_output(opts);
    while (stack->n > 0 && !stack->failed) {
        const DisplayWork w = stack->slots[--stack->n];
        switch (w.kind) {
            case DV_VALUE:
                display_value_step(&w.value, opts, w.depth, stack);
                break;
            case DV_TEXT:
                fputs(w.text, out);
                break;
            case DV_LIST_REST: {
                arena_tagged_cons_cell_t* cell = (arena_tagged_cons_cell_t*)w.ptr;
                if (!cell) { fprintf(out, ")"); break; }
                if (w.index) fprintf(out, " ");

                // The cdr decides whether the body continues, ends, or is a
                // dotted tail. Both the legacy CONS_PTR form and the
                // consolidated HEAP_PTR form are read, as before.
                const uint8_t cdr_full = cell->cdr.type;
                const uint8_t cdr_type = (cdr_full >= 32) ? cdr_full
                                       : (cdr_full >= 8) ? cdr_full
                                       : (uint8_t)(cdr_full & 0x0F);
                uint64_t next = 0;
                bool dotted = false;
                if (cdr_type == ESHKOL_VALUE_NULL) {
                    /* proper list end */
                } else if (cdr_type == ESHKOL_VALUE_CONS_PTR) {
                    next = cell->cdr.data.ptr_val;
                } else if (cdr_type == ESHKOL_VALUE_HEAP_PTR) {
                    void* cdr_ptr = (void*)cell->cdr.data.ptr_val;
                    if (cdr_ptr) {
                        eshkol_object_header_active_t* hdr = ESHKOL_GET_HEADER(cdr_ptr);
                        if (hdr->subtype == HEAP_SUBTYPE_CONS) next = cell->cdr.data.ptr_val;
                        else dotted = true;
                    }
                } else {
                    dotted = true;
                }

                if (next) {
                    stack->push_list(next, w.depth, 1);
                } else if (dotted) {
                    stack->push_text(")");
                    stack->push_value(cell->cdr, w.depth);
                    stack->push_text(" . ");
                } else {
                    stack->push_text(")");
                }
                stack->push_value(cell->car, w.depth);
                break;
            }
            case DV_VECTOR_REST: {
                if (w.index < w.length) {
                    if (w.index) fprintf(out, " ");
                    const uint8_t* elem_base = (const uint8_t*)w.ptr + 8;
                    const eshkol_tagged_value_t* elem =
                        (const eshkol_tagged_value_t*)(elem_base +
                            w.index * sizeof(eshkol_tagged_value_t));
                    stack->push_vector(w.ptr, w.depth, w.index + 1, w.length);
                    stack->push_value(*elem, w.depth);
                } else {
                    fprintf(out, ")");
                }
                break;
            }
        }
    }
    if (stack->failed) fprintf(out, " ...");
}

/**
 * @brief Displays a cons list, carrying its nesting on this function's own
 *        work stack rather than on the native stack.
 */
void eshkol_display_list(uint64_t cons_ptr, eshkol_display_opts_t* opts) {
    DisplayStack stack;
    display_push_list(&stack, cons_ptr, 0, opts);
    display_drain(opts, &stack);
}

// Display a lambda by extracting embedded S-expression or looking up in registry
void eshkol_display_lambda(uint64_t closure_ptr, eshkol_display_opts_t* opts) {
    FILE* out = get_output(opts);

    if (closure_ptr == 0) {
        fprintf(out, "#<procedure>");
        return;
    }

    // For LAMBDA_SEXPR subtype, the closure_ptr IS a closure struct with sexpr_ptr
    // (same structure as CLOSURE subtype, just no environment)
    eshkol_closure_t* closure = (eshkol_closure_t*)closure_ptr;
    uint64_t sexpr = closure->sexpr_ptr;

    if (sexpr != 0) {
        // Display the embedded S-expression
        eshkol_display_list(sexpr, opts);
    } else {
        // No embedded S-expression - try the registry as fallback
        uint64_t registry_sexpr = eshkol_lambda_registry_lookup(closure->func_ptr);
        if (registry_sexpr != 0) {
            eshkol_display_list(registry_sexpr, opts);
        } else {
            fprintf(out, "#<procedure>");
        }
    }
}

// Display a closure by extracting its embedded S-expression
void eshkol_display_closure(uint64_t closure_ptr, eshkol_display_opts_t* opts) {
    FILE* out = get_output(opts);

    if (closure_ptr == 0) {
        fprintf(out, "#<closure>");
        return;
    }

    // Closure struct: { func_ptr (8), env (8), sexpr_ptr (8) }
    eshkol_closure_t* closure = (eshkol_closure_t*)closure_ptr;
    uint64_t sexpr = closure->sexpr_ptr;

    if (sexpr != 0) {
        // Display the embedded S-expression
        eshkol_display_list(sexpr, opts);
    } else {
        // No S-expression - try the registry as fallback
        uint64_t registry_sexpr = eshkol_lambda_registry_lookup(closure->func_ptr);
        if (registry_sexpr != 0) {
            eshkol_display_list(registry_sexpr, opts);
        } else {
            fprintf(out, "#<closure>");
        }
    }
}

// Display a character
static void display_char(uint32_t codepoint, eshkol_display_opts_t* opts) {
    FILE* out = get_output(opts);

    if (!opts->quote_strings) {
        // display mode: output raw character
        if (codepoint < 128) {
            fputc((char)codepoint, out);
        } else {
            // UTF-8 encode
            if (codepoint < 0x80) {
                fputc(codepoint, out);
            } else if (codepoint < 0x800) {
                fputc(0xC0 | (codepoint >> 6), out);
                fputc(0x80 | (codepoint & 0x3F), out);
            } else if (codepoint < 0x10000) {
                fputc(0xE0 | (codepoint >> 12), out);
                fputc(0x80 | ((codepoint >> 6) & 0x3F), out);
                fputc(0x80 | (codepoint & 0x3F), out);
            } else {
                fputc(0xF0 | (codepoint >> 18), out);
                fputc(0x80 | ((codepoint >> 12) & 0x3F), out);
                fputc(0x80 | ((codepoint >> 6) & 0x3F), out);
                fputc(0x80 | (codepoint & 0x3F), out);
            }
        }
        return;
    }

    // write mode: output #\ notation
    switch (codepoint) {
        case ' ':  fprintf(out, "#\\space"); break;
        case '\n': fprintf(out, "#\\newline"); break;
        case '\t': fprintf(out, "#\\tab"); break;
        case '\r': fprintf(out, "#\\return"); break;
        case 0:    fprintf(out, "#\\null"); break;
        default:
            if (codepoint < 128 && codepoint >= 32) {
                fprintf(out, "#\\%c", (char)codepoint);
            } else {
                fprintf(out, "#\\x%X", codepoint);
            }
            break;
    }
}

// Tensor struct layout is defined in arena_memory.h (eshkol_tensor_t)
// Must match LLVM TypeSystem tensor_type:
// struct Tensor {
//     uint64_t* dimensions;      // idx 0: array of dimension sizes
//     uint64_t  num_dimensions;  // idx 1: number of dimensions
//     int64_t*  elements;        // idx 2: element data (doubles stored as int64 bits)
//     uint64_t  total_elements;  // idx 3: total number of elements
// };

// Recursive helper for displaying N-dimensional tensors
static void display_tensor_recursive(FILE* out, const eshkol_tensor_t* tensor,
                                      uint64_t current_dim, uint64_t offset,
                                      eshkol_display_opts_t* opts_for_elements) {
    if (tensor->num_dimensions == 0) {
        fprintf(out, "#()");
        return;
    }

    uint64_t dim_size = tensor->dimensions[current_dim];

    // Base case: innermost dimension - print actual elements
    if (current_dim == tensor->num_dimensions - 1) {
        fprintf(out, "(");
        const bool tagged = eshkol_tensor_dtype_is_tagged(tensor->dtype) != 0;
        for (uint64_t i = 0; i < dim_size; i++) {
            if (i > 0) fprintf(out, " ");
            if (tagged) {
                // A promoted carrier (ADR-0020) or a dual tensor holds tagged
                // values; each prints as the value it is, like a vector slot.
                const eshkol_tagged_value_t* slots =
                    (const eshkol_tagged_value_t*)tensor->elements;
                eshkol_display_value_opts(&slots[offset + i], opts_for_elements);
                continue;
            }
            // Elements stored as int64 bit pattern of double
            int64_t bits = tensor->elements[offset + i];
            double value;
            memcpy(&value, &bits, sizeof(double));
            eshkol_fprint_double(out, value);
        }
        fprintf(out, ")");
        return;
    }

    // Recursive case: compute stride and iterate over slices
    uint64_t stride = 1;
    for (uint64_t k = current_dim + 1; k < tensor->num_dimensions; k++) {
        stride *= tensor->dimensions[k];
    }

    fprintf(out, "(");
    for (uint64_t i = 0; i < dim_size; i++) {
        if (i > 0) fprintf(out, " ");
        display_tensor_recursive(out, tensor, current_dim + 1, offset + i * stride,
                                 opts_for_elements);
    }
    fprintf(out, ")");
}

// Display a tensor with proper N-dimensional structure
static void display_tensor(uint64_t tensor_ptr, eshkol_display_opts_t* opts) {
    FILE* out = get_output(opts);

    if (tensor_ptr == 0) {
        fprintf(out, "#()");
        return;
    }

    const eshkol_tensor_t* tensor = (const eshkol_tensor_t*)tensor_ptr;

    // Validate tensor structure
    if (tensor->num_dimensions == 0 || tensor->total_elements == 0) {
        fprintf(out, "#()");
        return;
    }

    if (tensor->dimensions == NULL || tensor->elements == NULL) {
        fprintf(out, "#<invalid-tensor>");
        return;
    }

    // Print tensor prefix then contents
    fprintf(out, "#");
    display_tensor_recursive(out, tensor, 0, 0, opts);
}

// Scheme vector structure:
// [length: i64] at offset 0 (8 bytes)
// [elem0: tagged_value] at offset 8 (16 bytes each)
// [elem1: tagged_value] at offset 24
// etc.

// Display a Scheme vector with proper element formatting
/**
 * @brief Displays a Scheme vector, carrying its nesting on this function's own
 *        work stack rather than on the native stack.
 */
static void display_vector(uint64_t vector_ptr, eshkol_display_opts_t* opts) {
    DisplayStack stack;
    display_push_vector(&stack, vector_ptr, 0, opts);
    display_drain(opts, &stack);
}

// ===== END UNIFIED DISPLAY IMPLEMENTATION =====
