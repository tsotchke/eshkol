/*
 * Copyright (C) tsotchke
 *
 * SPDX-License-Identifier: MIT
 *
 * Hosted S-expression reader runtime.
 */

#include "arena_memory.h"
#include "../../inc/eshkol/core/rational.h"
#include "../../inc/eshkol/core/bignum.h"
#include "../../inc/eshkol/core/symbol_syntax.h"
#include "../../inc/eshkol/core/string_escape.h"
#include "../../inc/eshkol/core/reader_limits.h"
#include "../../inc/eshkol/core/unicode.h"

#include <cstdio>
#include <cstdint>
#include <cstdlib>
#include <cstring>

extern "C" const char* eshkol_reader_hosted_env_lookup(const char* name) {
    return name ? std::getenv(name) : nullptr;
}

extern "C" void eshkol_reader_hosted_env_warn(const char* name) {
    std::fprintf(stderr,
                 "eshkol: %s is not a byte count (accepts N, NK, NM, NG); "
                 "keeping the default\n",
                 name ? name : "ESHKOL_MAX_SOURCE_BYTES");
}

// ===== S-EXPRESSION READER (R7RS `read`) =====
// Lightweight runtime S-expression reader: tokenizer + recursive descent parser
// Produces tagged values directly (not compiler AST nodes)

static int read_skip_whitespace(FILE* fp) {
    int ch;
    for (;;) {
        ch = fgetc(fp);
        if (ch == EOF) return EOF;
        if (ch == ';') {
            // Line comment: skip to end of line
            while ((ch = fgetc(fp)) != EOF && ch != '\n') {}
            if (ch == EOF) return EOF;
            continue;
        }
        if (ch != ' ' && ch != '\t' && ch != '\n' && ch != '\r') return ch;
    }
}

// R7RS reader-macro characters terminate an ordinary token even when there
// is no intervening whitespace. Keep this delimiter set aligned with the
// frontend tokenizer: `a,b`, `a`b`, and `a'b` are multiple datums, not symbols
// containing reader syntax.
static bool reader_token_delimiter(int ch) {
    return ch == EOF || ch == ' ' || ch == '\t' || ch == '\n' || ch == '\r' ||
           ch == '(' || ch == ')' || ch == '\'' || ch == '`' || ch == ',' ||
           ch == '"' || ch == ';';
}

// Forward declaration
static eshkol_tagged_value_t read_datum(arena_t* arena, FILE* fp, int first_char);

/* Reader recursion-depth guard (audit C3).
 *
 * (read port) walks `(((((...)))))` via recursive C calls. We ship a
 * 512 MB linker-requested stack so 1M-deep forms happen to work in
 * practice, but that's a platform quirk, not a design. A malicious
 * input file can still exhaust stack deterministically on any build
 * with default limits (8 MB on Linux, ≈ 500 k depth). Counter is
 * thread-local so concurrent `(read)` calls don't share state. */
#define ESHKOL_READ_MAX_DEPTH 4096
static thread_local int g_reader_depth = 0;

static inline eshkol_tagged_value_t make_reader_depth_error(void) {
    eshkol_tagged_value_t val;
    memset(&val, 0, sizeof(val));
    val.type = 0xFF;  /* reuse EOF sentinel — caller treats as malformed */
    return val;
}

static eshkol_tagged_value_t make_eof_tagged(void) {
    eshkol_tagged_value_t val;
    memset(&val, 0, sizeof(val));
    val.type = 0xFF; // EOF object type
    return val;
}

static eshkol_tagged_value_t make_null_tagged(void) {
    eshkol_tagged_value_t val;
    memset(&val, 0, sizeof(val));
    val.type = ESHKOL_VALUE_NULL;
    return val;
}

static eshkol_tagged_value_t make_int_tagged(int64_t n) {
    eshkol_tagged_value_t val;
    memset(&val, 0, sizeof(val));
    val.type = ESHKOL_VALUE_INT64;
    val.data.int_val = n;
    return val;
}

static eshkol_tagged_value_t make_double_tagged(double d) {
    eshkol_tagged_value_t val;
    memset(&val, 0, sizeof(val));
    val.type = ESHKOL_VALUE_DOUBLE;
    union { double d; int64_t i; } conv;
    conv.d = d;
    val.data.int_val = conv.i;
    return val;
}

static eshkol_tagged_value_t make_bool_tagged(int b) {
    eshkol_tagged_value_t val;
    memset(&val, 0, sizeof(val));
    val.type = ESHKOL_VALUE_BOOL;
    val.data.int_val = b ? 1 : 0;
    return val;
}

static eshkol_tagged_value_t make_char_tagged(int32_t ch) {
    eshkol_tagged_value_t val;
    memset(&val, 0, sizeof(val));
    val.type = ESHKOL_VALUE_CHAR;
    val.data.int_val = ch;
    return val;
}

static eshkol_tagged_value_t make_string_tagged(arena_t* arena, const char* str, size_t len) {
    char* s = (char*)arena_allocate_with_header(arena, len + 1, HEAP_SUBTYPE_STRING, 0);
    if (!s) {
        /* Fuzz hardening (reader-fuzz): arena_allocate_with_header returns
         * NULL on OOM/overflow (bounded-arena exhaustion or a data_size
         * that would overflow — see runtime_object_alloc.cpp). This call
         * site memcpy'd into it unconditionally, so any read that drove
         * the arena to exhaustion (e.g. a very large batch of strings
         * against a bounded/region arena) was a NULL-deref crash. Every
         * other allocator in this file already fails safe (see
         * make_cons_tagged); mirror that here instead of trusting the
         * allocation to always succeed on attacker-controlled input. */
        return make_null_tagged();
    }
    memcpy(s, str, len);
    s[len] = '\0';
    eshkol_tagged_value_t val;
    memset(&val, 0, sizeof(val));
    val.type = ESHKOL_VALUE_HEAP_PTR;
    val.data.int_val = (int64_t)(uintptr_t)s;
    return val;
}

/* Runtime symbol interning (Noesis Bug F, 2026-04-19).
 * Previously this allocated a fresh arena block for every (read) symbol,
 * so `(eq? (read port) 'foo)` always returned #f even when the spelled
 * name matched — violating R7RS §6.5 which mandates canonical symbols.
 * Route through the process-global intern pool used by parser-path
 * symbol literals (lib/core/symbol_intern.cpp). Every distinct spelling
 * maps to exactly one pointer so `eq?` across source-quoted symbols
 * and reader-produced symbols matches. The arena arg is now unused
 * (kept for ABI continuity with existing call sites). */
extern "C" void* eshkol_intern_symbol_lookup(const char* name);

static eshkol_tagged_value_t make_symbol_tagged(arena_t* arena, const char* name, size_t len) {
    (void)arena;  /* symbols live in the process-lifetime intern pool now */

    /* Security (audit C1 — symbol NUL-truncation spoofing).
     * Previous code memcpy'd `len` bytes then NUL-terminated. The
     * intern table keys with std::string(cstr) which truncates at the
     * first NUL, so `"admin\0guest"` collapsed to `'admin` and was
     * eq? to the legitimate `'admin` symbol. Any tag-dispatch
     * `(cond ((eq? role 'admin) ...))` on attacker-controlled
     * deserialised data was spoofable. Reject embedded NULs up-front. */
    for (size_t i = 0; i < len; i++) {
        if (name[i] == '\0') {
            /* Return a distinct empty symbol rather than silently
             * truncating. Callers treat NULL-ish returns uniformly;
             * the invalid-symbol surface is auditable. */
            static const char kRejectedSym[] = "|invalid-symbol|";
            void* interned_rej = eshkol_intern_symbol_lookup(kRejectedSym);
            eshkol_tagged_value_t rej;
            memset(&rej, 0, sizeof(rej));
            rej.type = ESHKOL_VALUE_HEAP_PTR;
            rej.data.int_val = (int64_t)(uintptr_t)interned_rej;
            return rej;
        }
    }

    char stack_buf[256];
    char* name_cstr = stack_buf;
    char* heap_buf = NULL;
    if (len + 1 > sizeof(stack_buf)) {
        heap_buf = (char*)malloc(len + 1);
        if (!heap_buf) {
            eshkol_tagged_value_t null_val;
            memset(&null_val, 0, sizeof(null_val));
            null_val.type = ESHKOL_VALUE_NULL;
            return null_val;
        }
        name_cstr = heap_buf;
    }
    memcpy(name_cstr, name, len);
    name_cstr[len] = '\0';
    void* interned = eshkol_intern_symbol_lookup(name_cstr);
    if (heap_buf) free(heap_buf);

    eshkol_tagged_value_t val;
    memset(&val, 0, sizeof(val));
    val.type = ESHKOL_VALUE_HEAP_PTR;
    val.data.int_val = (int64_t)(uintptr_t)interned;
    return val;
}

static eshkol_tagged_value_t make_cons_tagged(arena_t* arena,
    eshkol_tagged_value_t car, eshkol_tagged_value_t cdr) {
    // Use the header-carrying cons allocator so every cons cell has a proper
    // eshkol_object_header_t with HEAP_SUBTYPE_CONS. This lets pair?,
    // equal?, kb-query, eval, and every consolidated-HEAP_PTR dispatch path
    // treat read's output identically to code-constructed cons cells.
    arena_tagged_cons_cell_t* cell = arena_allocate_cons_with_header(arena);
    if (!cell) {
        eshkol_tagged_value_t null_val;
        memset(&null_val, 0, sizeof(null_val));
        null_val.type = ESHKOL_VALUE_NULL;
        return null_val;
    }
    cell->car = car;
    cell->cdr = cdr;
    eshkol_tagged_value_t val;
    memset(&val, 0, sizeof(val));
    val.type = ESHKOL_VALUE_HEAP_PTR;
    val.data.int_val = (int64_t)(uintptr_t)cell;
    return val;
}

// Read a list: ( datum ... ) or ( datum ... . datum )
//
// Bug 2 (reader stack overflow on long lists): this used to recurse via
// read_list() for the cdr of every element — one native stack frame per
// list element. A flat list of ~46k elements overflowed the native stack
// during `read`, independent of ESHKOL_STACK_SIZE. Rewritten to be
// iterative: elements are collected into a growable heap buffer (realloc,
// like read_vector's approach) with a plain loop, then the proper/
// improper list is consed together right-to-left over the buffer — no
// native recursion per element. Nested lists still legitimately recurse
// through read_datum, bounded by g_reader_depth / ESHKOL_READ_MAX_DEPTH;
// that path is untouched.
static eshkol_tagged_value_t read_list(arena_t* arena, FILE* fp) {
    size_t capacity = 64;
    size_t count = 0;
    eshkol_tagged_value_t* elems =
        (eshkol_tagged_value_t*)malloc(capacity * sizeof(eshkol_tagged_value_t));
    if (!elems) return make_null_tagged(); // OOM: fail safe, mirrors make_cons_tagged's OOM path

    eshkol_tagged_value_t tail = make_null_tagged();

    for (;;) {
        int ch = read_skip_whitespace(fp);
        if (ch == EOF) {
            // Matches original semantics: EOF before the closing ')'
            // becomes the terminating tail rather than a hard error —
            // e.g. an unterminated "(1 2 3" reads as (1 2 3 . #<eof>).
            tail = make_eof_tagged();
            break;
        }
        if (ch == ')') {
            tail = make_null_tagged(); // proper list end
            break;
        }

        eshkol_tagged_value_t car = read_datum(arena, fp, ch);
        if (car.type == 0xFF) {
            // Propagate EOF / reader-depth error as the terminating tail
            // (original code returned it bare from the recursive call,
            // which became the enclosing cons's cdr — same shape here).
            tail = car;
            break;
        }

        if (count == capacity) {
            capacity *= 2;
            eshkol_tagged_value_t* grown = (eshkol_tagged_value_t*)realloc(
                elems, capacity * sizeof(eshkol_tagged_value_t));
            if (!grown) {
                free(elems);
                return make_null_tagged(); // OOM: fail safe
            }
            elems = grown;
        }
        elems[count++] = car;

        // Check for dot notation
        ch = read_skip_whitespace(fp);
        if (ch == '.') {
            // Improper list: (a . b)
            int next = fgetc(fp);
            if (next == ' ' || next == '\t' || next == '\n' || next == '\r') {
                int ch2 = read_skip_whitespace(fp);
                eshkol_tagged_value_t cdr = read_datum(arena, fp, ch2);
                // Consume closing paren
                read_skip_whitespace(fp); // should be ')'
                tail = cdr;
                break;
            }
            // Not a dot pair, it's a symbol starting with .
            ungetc(next, fp);
            ungetc('.', fp);
            // Falls through to the next loop iteration, which re-reads
            // '.' via read_skip_whitespace as the start of the next
            // element — same as the original's recursive re-entry.
        } else {
            ungetc(ch, fp);
        }
    }

    // Cons the collected elements onto the tail, right-to-left, so the
    // whole list is built with a plain loop instead of native recursion.
    eshkol_tagged_value_t result = tail;
    for (size_t i = count; i > 0; i--) {
        result = make_cons_tagged(arena, elems[i - 1], result);
    }
    free(elems);
    return result;
}

// Read a vector: #( datum ... )
//
// Fuzz hardening (reader-fuzz, mirrors the Bug 2 fix in read_list above):
// this used to hold elements in a 1024-entry *stack* array
// (`eshkol_tagged_value_t elems[1024]`, ~16 KiB at 16 bytes/entry) that
// lived in read_vector's own frame — one such frame per level of `#(`
// nesting, since each nested vector element still recurses through
// read_datum -> read_atom -> read_vector. A flat run of ~500 nested
// `#(` (well under the intentional ESHKOL_READ_MAX_DEPTH=4096 guard,
// which bounds *recursion count* but was never sized against read_vector's
// per-frame footprint) was enough to blow an 8 MB default stack — a
// deterministic SIGSEGV on adversarial input, found by
// tests/fuzz/reader_fuzz_driver.cpp's mixed_vector_list_nesting category.
// The 1024-element cap also silently truncated any longer vector and left
// the unread remainder sitting in the stream for the *next* read to
// misinterpret. Switch to the same realloc-grown heap buffer read_list
// uses: O(1) stack per frame regardless of vector length, and no silent
// truncation.
static eshkol_tagged_value_t read_vector(arena_t* arena, FILE* fp) {
    size_t capacity = 64;
    size_t count = 0;
    eshkol_tagged_value_t* elems =
        (eshkol_tagged_value_t*)malloc(capacity * sizeof(eshkol_tagged_value_t));
    if (!elems) return make_null_tagged(); // OOM: fail safe

    for (;;) {
        int ch = read_skip_whitespace(fp);
        if (ch == EOF) { free(elems); return make_eof_tagged(); }
        if (ch == ')') break;

        if (count == capacity) {
            capacity *= 2;
            eshkol_tagged_value_t* grown = (eshkol_tagged_value_t*)realloc(
                elems, capacity * sizeof(eshkol_tagged_value_t));
            if (!grown) {
                free(elems);
                return make_null_tagged(); // OOM: fail safe
            }
            elems = grown;
        }

        eshkol_tagged_value_t elem = read_datum(arena, fp, ch);
        if (elem.type == 0xFF) {
            /* Fuzz hardening (reader-fuzz): read_datum returns the shared
             * 0xFF EOF/depth-error sentinel both on real EOF and when the
             * ESHKOL_READ_MAX_DEPTH recursion guard fires. This branch
             * used to be missing entirely — the sentinel got stored as an
             * ordinary vector element and the loop kept going, so a
             * `#(#(#(...` nest deep enough to trip the depth guard didn't
             * report an error at all: it silently embedded a poisoned
             * EOF-shaped tagged value inside otherwise-successful vector
             * data, and the reader's stream position was left wherever
             * the truncated inner parse abandoned it, corrupting any
             * subsequent (read) on the same port. read_list already
             * propagates this sentinel as its terminating tail (see
             * above); do the analogous thing here instead of dropping it
             * on the floor. */
            free(elems);
            return elem;
        }
        elems[count++] = elem;
    }

    // Allocate vector: [header | length(i64) | elements(tagged_value * count)]
    size_t data_size = 8 + count * sizeof(eshkol_tagged_value_t);
    char* vec = (char*)arena_allocate_with_header(arena, data_size, HEAP_SUBTYPE_VECTOR, 0);
    if (!vec) {
        /* Fuzz hardening (reader-fuzz): same NULL-deref class as
         * make_string_tagged — arena_allocate_with_header can return
         * NULL on OOM/overflow, and this wrote through the pointer
         * unconditionally. A large `#(...)` read against an exhausted
         * bounded/region arena was a crash. Fail safe like every other
         * allocator in this file. */
        free(elems);
        return make_null_tagged();
    }
    *(int64_t*)vec = (int64_t)count; // length
    eshkol_tagged_value_t* vec_elems = (eshkol_tagged_value_t*)(vec + 8);
    for (size_t i = 0; i < count; i++) {
        vec_elems[i] = elems[i];
    }
    free(elems);

    eshkol_tagged_value_t val;
    memset(&val, 0, sizeof(val));
    val.type = ESHKOL_VALUE_HEAP_PTR;
    val.data.int_val = (int64_t)(uintptr_t)vec;
    return val;
}

/* Fuzz hardening (reader-fuzz): read_atom used to be one monolithic
 * function whose body declared several large stack buffers (a 4096-byte
 * string-literal buffer, two 256-byte symbol buffers, plus smaller
 * char-name buffers) across different branches. A C++ function's stack
 * frame reserves space for every local it declares regardless of which
 * branch actually runs at a given call — measured with
 * `-Wframe-larger-than`, the original read_atom was a 4480-byte frame
 * *even on the `#(` fast-dispatch path that touches none of those
 * buffers*. `#(` vectors recurse read_datum -> read_atom -> read_vector
 * -> read_datum once per nesting level (mirroring how `(` recurses
 * through read_list), so every level of `#(#(#(...` nesting paid that
 * full 4480 bytes. A mixed vector/list nesting depth well under the
 * intentional ESHKOL_READ_MAX_DEPTH=4096 recursion cap (~1700 levels on
 * an 8 MB default stack) was enough to overflow the native stack —
 * found by tests/fuzz/reader_fuzz_driver.cpp's mixed_vector_list_nesting
 * category (SIGSEGV, reproducible with any fixed seed).
 *
 * Split the heavy-buffer branches into their own (non-inlined) leaf
 * functions so their frames are only paid when that branch is actually
 * taken. The `#(` case is checked and dispatched directly inside the
 * thin read_atom dispatcher below, before any large buffer would be
 * declared, so the recursive vector-nesting chain now costs roughly the
 * same handful of stack bytes per level as plain list nesting does. The
 * split changes stack-layout only; every branch's logic is unchanged.
 */
#if defined(__GNUC__) || defined(__clang__)
#define ESHKOL_READER_NOINLINE __attribute__((noinline))
#else
#define ESHKOL_READER_NOINLINE
#endif

extern "C" void eshkol_runtime_fatal(eshkol_exception_type_t type, const char* fmt, ...);

/* The text of one token -- a number, an identifier, a |...| identifier, a
 * string literal, a `#` form or a character name -- accumulates in a heap
 * buffer that grows as the token does. The buffer lives on the heap, so the
 * leaf readers keep small stack frames however deep the datum nests, and a
 * token has no length limit of its own: the one bound is the documented
 * input-size cap (eshkol_reader_max_source_bytes(), ESHKOL_MAX_SOURCE_BYTES,
 * 0 for none). A token over the cap is consumed to its end, so the stream
 * resumes after it, and `read` raises a read-error naming the cap; a token is
 * never split into several data or cut short. */
struct ReaderToken {
    char* data;
    size_t len;    /* bytes stored */
    size_t cap;    /* bytes allocated */
    size_t limit;  /* the input-size cap, 0 for none */
    size_t seen;   /* bytes the token spans, stored or not */
    bool no_memory;
};

static void reader_token_init(ReaderToken* t) {
    t->cap = 64;
    t->data = (char*)malloc(t->cap);
    t->len = 0;
    t->limit = eshkol_reader_max_source_bytes();
    t->seen = 0;
    t->no_memory = (t->data == nullptr);
    if (t->data) t->data[0] = '\0';
}

/* Appends one byte. Past the cap, or once memory has run out, the byte is
 * counted but not stored; reader_token_check reports the condition when the
 * token has been read to its end. The stored text stays NUL-terminated. */
static void reader_token_push(ReaderToken* t, char c) {
    t->seen++;
    if (t->no_memory || (t->limit != 0 && t->len >= t->limit)) return;
    if (t->len + 1 >= t->cap) {
        size_t next_cap = t->cap * 2;
        char* grown = (char*)realloc(t->data, next_cap);
        if (!grown) {
            t->no_memory = true;
            return;
        }
        t->data = grown;
        t->cap = next_cap;
    }
    t->data[t->len++] = c;
    t->data[t->len] = '\0';
}

static void reader_token_free(ReaderToken* t) {
    free(t->data);
    t->data = nullptr;
    t->len = t->cap = 0;
}

/* Releases the token and raises a catchable read-error carrying @p message. */
static void reader_token_raise(ReaderToken* t, const char* message) {
    reader_token_free(t);
    eshkol_runtime_fatal(ESHKOL_EXCEPTION_READ_ERROR, "%s", message);
}

/* Called once the whole token has been consumed: true when it was stored
 * whole. Otherwise the token is released and a read-error is raised, naming
 * the input-size cap or the allocation that failed. */
static bool reader_token_check(ReaderToken* t) {
    char message[384];
    if (t->limit != 0 && t->seen > t->limit) {
        snprintf(message, sizeof(message),
                 "read: token is %zu bytes, over the %zu-byte input cap "
                 "(raise it with ESHKOL_MAX_SOURCE_BYTES or --max-source-bytes=N; "
                 "0 removes the cap)",
                 t->seen, t->limit);
        reader_token_raise(t, message);
        return false;
    }
    if (t->no_memory || !t->data) {
        snprintf(message, sizeof(message),
                 "read: out of memory holding a %zu-byte token", t->seen);
        reader_token_raise(t, message);
        return false;
    }
    return true;
}

// Leaf: string literal "...". Every byte, escaped or not, goes through
// reader_token_push, so the literal grows on the heap and is bounded only by
// the input-size cap; past the cap the rest of the literal is consumed
// without being stored, so the closing-quote search still terminates.
static int read_hosted_string_escape(FILE* fp, unsigned char out[4], size_t* out_len) {
    unsigned char raw[16];
    size_t n = 0;
    size_t consumed = 0;
    int c;
    int status;
    raw[n++] = '\\';
    c = fgetc(fp);
    if (c == EOF) return ESHKOL_STRING_ESCAPE_INCOMPLETE;
    raw[n++] = (unsigned char)c;
    if (c == 'x' || c == 'X') {
        while (n < sizeof(raw) - 1) {
            c = fgetc(fp);
            if (c == EOF) break;
            if (eshkol_string_escape_hex_digit((unsigned char)c) < 0) {
                if (c == ';') raw[n++] = (unsigned char)c;
                else ungetc(c, fp);
                break;
            }
            raw[n++] = (unsigned char)c;
        }
    } else if (c == 'u') {
        while (n < 6 && (c = fgetc(fp)) != EOF) raw[n++] = (unsigned char)c;
    } else if (c >= '0' && c <= '7') {
        while (n < 4) {
            c = fgetc(fp);
            if (c < '0' || c > '7') {
                if (c != EOF) ungetc(c, fp);
                break;
            }
            raw[n++] = (unsigned char)c;
        }
    } else if (c == ' ' || c == '\t') {
        while (n < sizeof(raw) - 1) {
            c = fgetc(fp);
            if (c != ' ' && c != '\t') break;
            raw[n++] = (unsigned char)c;
        }
        if (c == '\n' || c == '\r') {
            raw[n++] = (unsigned char)c;
            if (c == '\r') {
                c = fgetc(fp);
                if (c == '\n') raw[n++] = (unsigned char)c;
                else if (c != EOF) ungetc(c, fp);
            }
            while (n < sizeof(raw) - 1) {
                c = fgetc(fp);
                if (c != ' ' && c != '\t') {
                    if (c != EOF) ungetc(c, fp);
                    break;
                }
                raw[n++] = (unsigned char)c;
            }
        } else if (c != EOF) {
            ungetc(c, fp);
        }
    } else if (c == '\r') {
        c = fgetc(fp);
        if (c == '\n') raw[n++] = (unsigned char)c;
        else if (c != EOF) ungetc(c, fp);
    }
    status = eshkol_decode_string_escape(raw, n, out, out_len, &consumed);
    return status;
}

static ESHKOL_READER_NOINLINE eshkol_tagged_value_t read_atom_string_literal(
    arena_t* arena, FILE* fp) {
    ReaderToken text;
    reader_token_init(&text);
    int ch;
    while ((ch = fgetc(fp)) != EOF && ch != '"') {
        if (ch == '\\') {
            unsigned char decoded[4] = {0, 0, 0, 0};
            size_t decoded_len = 0;
            int status = read_hosted_string_escape(fp, decoded, &decoded_len);
            if (status != ESHKOL_STRING_ESCAPE_OK) {
                fprintf(stderr, "read: %s string escape\n",
                        status == ESHKOL_STRING_ESCAPE_INCOMPLETE ? "incomplete" : "malformed");
                reader_token_free(&text);
                return make_null_tagged();
            }
            for (size_t i = 0; i < decoded_len; i++)
                reader_token_push(&text, (char)decoded[i]);
        } else {
            reader_token_push(&text, (char)ch);
        }
    }
    if (!reader_token_check(&text)) return make_eof_tagged();
    eshkol_tagged_value_t result = make_string_tagged(arena, text.data, text.len);
    reader_token_free(&text);
    return result;
}

// Reads the rest of an ordinary token -- everything up to the next delimiter
// -- onto @p t. The delimiter stays in the stream.
static void reader_token_read_to_delimiter(ReaderToken* t, FILE* fp) {
    for (;;) {
        int c = fgetc(fp);
        if (reader_token_delimiter(c)) {
            if (c != EOF) ungetc(c, fp);
            return;
        }
        reader_token_push(t, (char)c);
    }
}

// A delimited token is a number exactly when the shared R7RS number-syntax
// recognizer says so (inc/eshkol/core/number_syntax.h) -- the grammar the
// source parser, string->number and the bytecode VM use -- and an identifier
// otherwise. Number syntax with no value (1/0, #e+inf.0) is a read error, not
// a symbol that happens to be spelled like a number. Releases @p t.
static eshkol_tagged_value_t reader_number_or_symbol(arena_t* arena, ReaderToken* t) {
    if (!reader_token_check(t)) return make_eof_tagged();
    eshkol_tagged_value_t value;
    eshkol_numsyn_status_t st = eshkol_number_from_syntax(arena, t->data, t->len, 10, &value);
    if (st == ESHKOL_NUMSYN_NOT_A_NUMBER) value = make_symbol_tagged(arena, t->data, t->len);
    if (st == ESHKOL_NUMSYN_OK || st == ESHKOL_NUMSYN_NOT_A_NUMBER) {
        reader_token_free(t);
        return value;
    }
    char message[384];
    const int shown = t->len > 96 ? 96 : (int)t->len;
    snprintf(message, sizeof(message), "read: %.*s%s: %s", shown, t->data,
             t->len > 96 ? "..." : "", eshkol_number_syntax_status_message(st));
    reader_token_raise(t, message);
    return make_eof_tagged();
}

// Leaf: #t / #f / #\char / any other # token. NOT #( — that is dispatched
// directly by read_atom, so the recursive #(-nesting chain never pays for
// this frame.
static ESHKOL_READER_NOINLINE eshkol_tagged_value_t read_atom_hash_non_vector(
    arena_t* arena, FILE* fp, int ch) {
    ReaderToken t;
    reader_token_init(&t);
    if (ch == '\\') {
        // Character literal. The first character after `#\` belongs to the
        // literal even when it is a delimiter: `#\(`, `#\ `, `#\;`.
        int c1 = fgetc(fp);
        if (c1 == EOF) {
            reader_token_free(&t);
            return make_eof_tagged();
        }
        reader_token_push(&t, (char)c1);
        reader_token_read_to_delimiter(&t, fp);
        if (!reader_token_check(&t)) return make_eof_tagged();
        const char* name = t.data;
        const size_t len = t.len;
        int32_t cp = (unsigned char)name[0];
        uint32_t scalar = 0;
        int invalid = 0;
        const size_t hex_bytes = eshkol_char_hex_literal(name, len, &scalar, &invalid);
        if (len == 1) {
            cp = (unsigned char)name[0];
        } else if (hex_bytes == len && invalid) {
            char message[384];
            const int shown = len > 96 ? 96 : (int)len;
            snprintf(message, sizeof(message),
                     "read: character literal #\\%.*s%s names no Unicode scalar value",
                     shown, name, len > 96 ? "..." : "");
            reader_token_raise(&t, message);
            return make_eof_tagged();
        } else if (hex_bytes == len) {
            cp = (int32_t)scalar;
        } else if (strcmp(name, "space") == 0) {
            cp = ' ';
        } else if (strcmp(name, "newline") == 0) {
            cp = '\n';
        } else if (strcmp(name, "tab") == 0) {
            cp = '\t';
        } else if (strcmp(name, "return") == 0) {
            cp = '\r';
        } else if (strcmp(name, "null") == 0) {
            cp = 0;
        } else if (eshkol_utf8_read_scalar(name, len, &scalar) == len) {
            cp = (int32_t)scalar;  // one multi-byte character: #\λ
        }
        // Any other spelling keeps the reader's historical reading: the
        // first character, with the rest of the token consumed.
        reader_token_free(&t);
        return make_char_tagged(cp);
    }
    // Any other # form: #t / #true / #f / #false, a prefixed number (#x1F,
    // #e1.5, #i1/2+3i) or a symbol -- read whole, then classified.
    reader_token_push(&t, '#');
    reader_token_push(&t, (char)ch);
    reader_token_read_to_delimiter(&t, fp);
    if (!reader_token_check(&t)) return make_eof_tagged();
    if (strcmp(t.data, "#t") == 0 || strcmp(t.data, "#true") == 0) {
        reader_token_free(&t);
        return make_bool_tagged(1);
    }
    if (strcmp(t.data, "#f") == 0 || strcmp(t.data, "#false") == 0) {
        reader_token_free(&t);
        return make_bool_tagged(0);
    }
    return reader_number_or_symbol(arena, &t);
}

// Leaf: number, rational, or symbol.
static ESHKOL_READER_NOINLINE eshkol_tagged_value_t read_atom_number_or_symbol(
    arena_t* arena, FILE* fp, int first_char) {
    ReaderToken t;
    reader_token_init(&t);
    reader_token_push(&t, (char)first_char);
    reader_token_read_to_delimiter(&t, fp);
    return reader_number_or_symbol(arena, &t);
}

// Leaf: R7RS 7.1.1 vertical-line identifier, called with the opening bar
// already consumed.
//
//   <symbol element> -> <any character other than <vertical line> or \>
//                     | <inline hex escape> | <mnemonic escape> | \|
//
// `\\` is accepted too (a superset of the grammar — R7RS gives a symbol no
// two-character backslash spelling, so `write` emits `\x5c;`, but refusing to
// READ `\\` would reject input every other Scheme accepts). The spelling
// accumulates in a growable heap token, like every other token.
//
// A malformed or unterminated escape yields the EOF sentinel — the same
// "malformed datum" signal the rest of this reader uses — plus one diagnostic,
// rather than a partial symbol that would surface later as a mystery.
static ESHKOL_READER_NOINLINE eshkol_tagged_value_t
read_atom_vertical_line_symbol(arena_t* arena, FILE* fp) {
    ReaderToken t;
    reader_token_init(&t);
    int ch;

    while ((ch = fgetc(fp)) != EOF) {
        if (ch == '|') {
            if (!reader_token_check(&t)) return make_eof_tagged();
            eshkol_tagged_value_t sym = make_symbol_tagged(arena, t.data, t.len);
            reader_token_free(&t);
            return sym;
        }
        if (ch != '\\') {
            reader_token_push(&t, (char)ch);
            continue;
        }

        int esc = fgetc(fp);
        if (esc == EOF) break;  // unterminated — reported below

        if (esc == 'x' || esc == 'X') {
            unsigned long cp = 0;
            int digits = 0;
            int term = EOF;
            while (digits < 8) {
                term = fgetc(fp);
                int d = (term == EOF) ? -1
                                      : eshkol_symbol_hex_value((unsigned char)term);
                if (d < 0) break;
                cp = (cp << 4) | (unsigned long)d;
                digits++;
            }
            if (digits == 0 || term != ';') {
                fprintf(stderr, "read: malformed hex escape in |...| symbol — "
                                "expected \\x<hex digits>;\n");
                reader_token_free(&t);
                return make_eof_tagged();
            }
            char utf8[4];
            int n = eshkol_symbol_utf8_encode(cp, utf8);
            if (n == 0) {
                fprintf(stderr, "read: hex escape \\x%lx; in |...| symbol is "
                                "outside Unicode range (max 10FFFF)\n", cp);
                reader_token_free(&t);
                return make_eof_tagged();
            }
            for (int i = 0; i < n; i++) reader_token_push(&t, utf8[i]);
            continue;
        }

        int decoded = eshkol_symbol_escape_value((unsigned char)esc);
        if (decoded < 0) {
            fprintf(stderr, "read: unknown escape \\%c in |...| symbol — R7RS "
                            "7.1.1 allows \\a \\b \\t \\n \\r \\| \\\\ and "
                            "\\x<hex>;\n", (char)esc);
            reader_token_free(&t);
            return make_eof_tagged();
        }
        reader_token_push(&t, (char)decoded);
    }

    reader_token_free(&t);
    fprintf(stderr, "read: unterminated |...| symbol — no closing vertical "
                    "line before end of input\n");
    return make_eof_tagged();
}

// Read an atom (number, symbol, string, #t, #f, #\char, #(vector).
// Thin dispatcher — see the stack-frame-size comment above
// read_atom_string_literal for why the heavy branches are split out.
static eshkol_tagged_value_t read_atom(arena_t* arena, FILE* fp, int first_char) {
    if (first_char == '"') return read_atom_string_literal(arena, fp);

    // R7RS 7.1.1 production 2 — |<symbol element>*| — one symbol whatever it
    // contains, so `(read)` accepts everything `write` can emit.
    if (first_char == '|') return read_atom_vertical_line_symbol(arena, fp);

    if (first_char == '#') {
        int ch = fgetc(fp);
        // #( — vector. Dispatched here, before any large buffer would be
        // declared, so read_datum -> read_atom -> read_vector -> read_datum
        // recursion (one frame set per nesting level) stays cheap.
        if (ch == '(') return read_vector(arena, fp);
        return read_atom_hash_non_vector(arena, fp, ch);
    }

    return read_atom_number_or_symbol(arena, fp, first_char);
}

// Wrap `datum` as (symbol_name datum) — the shared shape behind every
// R7RS 7.1.2 <abbreviation>: 'x -> (quote x), `x -> (quasiquote x),
// ,x -> (unquote x), ,@x -> (unquote-splicing x).
static eshkol_tagged_value_t wrap_reader_abbreviation(
    arena_t* arena, const char* symbol_name, size_t symbol_len,
    eshkol_tagged_value_t datum) {
    eshkol_tagged_value_t sym = make_symbol_tagged(arena, symbol_name, symbol_len);
    eshkol_tagged_value_t inner = make_cons_tagged(arena, datum, make_null_tagged());
    return make_cons_tagged(arena, sym, inner);
}

// Read a single S-expression datum from a FILE*
static eshkol_tagged_value_t read_datum(arena_t* arena, FILE* fp, int first_char) {
    if (first_char == EOF) return make_eof_tagged();

    if (g_reader_depth >= ESHKOL_READ_MAX_DEPTH) {
        return make_reader_depth_error();
    }
    g_reader_depth++;
    eshkol_tagged_value_t result;

    // Quote shorthand: 'x -> (quote x)
    if (first_char == '\'') {
        int ch = read_skip_whitespace(fp);
        eshkol_tagged_value_t quoted = read_datum(arena, fp, ch);
        result = wrap_reader_abbreviation(arena, "quote", 5, quoted);
    }
    // Quasiquote shorthand: `x -> (quasiquote x). R7RS 7.1.2. Previously
    // absent: '`' fell through to read_atom_number_or_symbol(), which read
    // it (and everything up to the next delimiter) as an ordinary symbol,
    // desynchronizing the reader on every subsequent datum in the stream —
    // this is the runtime-`read` half of the SW-54/55/56 family (parser.cpp
    // and vm_parser.c were fixed for the same class of hole in #466; this
    // reader was not).
    else if (first_char == '`') {
        int ch = read_skip_whitespace(fp);
        eshkol_tagged_value_t quoted = read_datum(arena, fp, ch);
        result = wrap_reader_abbreviation(arena, "quasiquote", 10, quoted);
    }
    // Unquote / unquote-splicing shorthand: ,x -> (unquote x),
    // ,@x -> (unquote-splicing x). R7RS 7.1.2. Same missing-case defect as
    // '`' above: ',' fell through to the symbol reader.
    else if (first_char == ',') {
        int next = fgetc(fp);
        if (next == '@') {
            int ch = read_skip_whitespace(fp);
            eshkol_tagged_value_t quoted = read_datum(arena, fp, ch);
            result = wrap_reader_abbreviation(arena, "unquote-splicing", 16, quoted);
        } else {
            if (next != EOF) ungetc(next, fp);
            int ch = read_skip_whitespace(fp);
            eshkol_tagged_value_t quoted = read_datum(arena, fp, ch);
            result = wrap_reader_abbreviation(arena, "unquote", 7, quoted);
        }
    }
    else if (first_char == '(') {
        result = read_list(arena, fp);
    }
    else {
        result = read_atom(arena, fp, first_char);
    }

    g_reader_depth--;
    return result;
}

// Main entry point: read one S-expression from a FILE*
extern "C" void eshkol_read_sexpr(void* arena_void, void* fp_void,
                                   eshkol_tagged_value_t* result) {
    arena_t* arena = (arena_t*)arena_void;
    FILE* fp = (FILE*)fp_void;
    if (!fp) fp = stdin;

    /* Reset depth counter at every top-level entry so a prior
     * exit-via-sentinel doesn't leave a stale count. */
    g_reader_depth = 0;
    int ch = read_skip_whitespace(fp);
    *result = read_datum(arena, fp, ch);
}
