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
#include <cstdarg>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>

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


extern "C" void eshkol_runtime_fatal(eshkol_exception_type_t type, const char* fmt, ...);

// Decodes one string escape, called with the backslash consumed.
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

/* ===== Reader structure =====
 *
 * `read` has no depth limit and no length limit of its own. Nesting lives on
 * an explicit heap stack of frames (one per open list, vector or quotation),
 * so `(((...)))` nests as deeply as memory allows and costs no native stack.
 * The text of each token -- a number, an identifier, a |...| identifier, a
 * string, a `#` form or a character name -- accumulates in one reusable heap
 * buffer per thread that grows as the token does. The one bound is the
 * documented input-size cap (eshkol_reader_max_source_bytes():
 * ESHKOL_MAX_SOURCE_BYTES, `--max-source-bytes=N`, 0 for none), weighed
 * against each token, since a port has no known length.
 *
 * Every malformed input -- a token over the cap, an unterminated string,
 * list or |...| identifier, a malformed escape, an unknown character name,
 * number syntax without a value, a stray `)` -- raises a read-error that
 * `guard` catches. The reader never longjmps out of the middle of a datum:
 * it records the failure, releases its frames and element buffers, and only
 * then raises. A token over the cap is refused at its first byte past the
 * cap, without waiting for the rest of it (a socket that never sends a
 * delimiter cannot hold the reader). The port remembers where the refused
 * datum stood, and the next `read` on it first consumes the rest of that
 * top-level datum, then reads the one after it. */

enum ReaderLex { READER_LEX_NONE = 0, READER_LEX_TOKEN, READER_LEX_STRING, READER_LEX_BAR };

/* The rest of a refused datum, still to be consumed from its port: the
 * lexical state the refusal stopped in, and how many lists or vectors were
 * open around it. */
struct ReaderSkip {
    int lex;
    size_t depth;
};

static std::mutex g_reader_skip_mutex;

static std::unordered_map<FILE*, ReaderSkip>& reader_skips() {
    static std::unordered_map<FILE*, ReaderSkip>* skips =
        new std::unordered_map<FILE*, ReaderSkip>();
    return *skips;
}

/* A port that is opened or closed carries no unfinished datum
 * (runtime_string_ports_hosted.cpp calls this on both). */
extern "C" void eshkol_reader_forget_port(void* fp) {
    std::lock_guard<std::mutex> lock(g_reader_skip_mutex);
    reader_skips().erase(static_cast<FILE*>(fp));
}

static bool reader_take_skip(FILE* fp, ReaderSkip* out) {
    std::lock_guard<std::mutex> lock(g_reader_skip_mutex);
    auto it = reader_skips().find(fp);
    if (it == reader_skips().end()) return false;
    *out = it->second;
    reader_skips().erase(it);
    return true;
}

static void reader_put_skip(FILE* fp, ReaderSkip skip) {
    if (skip.lex == READER_LEX_NONE && skip.depth == 0) return;
    std::lock_guard<std::mutex> lock(g_reader_skip_mutex);
    reader_skips()[fp] = skip;
}

static void reader_skip_quoted(FILE* fp, int close) {
    for (;;) {
        int c = fgetc(fp);
        if (c == EOF || c == close) return;
        if (c == '\\' && fgetc(fp) == EOF) return;
    }
}

static void reader_skip_token(FILE* fp) {
    for (;;) {
        int c = fgetc(fp);
        if (reader_token_delimiter(c)) {
            if (c != EOF) ungetc(c, fp);
            return;
        }
    }
}

/* Consumes what is left of a refused datum: the rest of the token it
 * stopped in, then everything up to the `)` closing its outermost list. */
static void reader_skip_rest(FILE* fp, ReaderSkip skip) {
    if (skip.lex == READER_LEX_TOKEN) reader_skip_token(fp);
    else if (skip.lex == READER_LEX_STRING) reader_skip_quoted(fp, '"');
    else if (skip.lex == READER_LEX_BAR) reader_skip_quoted(fp, '|');
    size_t depth = skip.depth;
    while (depth > 0) {
        int c = read_skip_whitespace(fp);
        if (c == EOF) return;
        if (c == '(') depth++;
        else if (c == ')') depth--;
        else if (c == '"') reader_skip_quoted(fp, '"');
        else if (c == '|') reader_skip_quoted(fp, '|');
        else if (c == '#') {
            int n = fgetc(fp);
            if (n == '(') depth++;
            else if (n == '\\') {
                if (fgetc(fp) != EOF) reader_skip_token(fp);
            } else if (n != EOF) {
                ungetc(n, fp);
                reader_skip_token(fp);
            }
        } else if (c != '\'' && c != '`' && c != ',') {
            reader_skip_token(fp);
        }
    }
}

/* One reusable token buffer per thread: tokens never nest, so one suffices.
 * A buffer grown past 1 MiB by a large token is given back afterwards. */
struct ReaderTokenBuffer {
    char* data = nullptr;
    size_t cap = 0;
    ~ReaderTokenBuffer() { free(data); }
};
static thread_local ReaderTokenBuffer g_reader_token;

/* The message of the read-error being raised. It outlives the raise (which
 * may not return), and is reused, so raising leaks nothing. */
static thread_local std::string g_reader_error;

struct Reader {
    arena_t* arena;
    FILE* fp;
    size_t limit;        /* the input-size cap, 0 for none */
    size_t len;          /* bytes in the current token */
    bool failed;
    int fail_lex;        /* where in a token the failure stopped */
    size_t fail_depth;   /* lists and vectors open at the failure */
};

static void reader_fail(Reader& r, int lex, const char* fmt, ...) {
    if (r.failed) return;
    r.failed = true;
    r.fail_lex = lex;
    va_list args;
    va_start(args, fmt);
    va_list copy;
    va_copy(copy, args);
    int n = std::vsnprintf(nullptr, 0, fmt, copy);
    va_end(copy);
    g_reader_error.assign(n > 0 ? (size_t)n : 0, '\0');
    if (n > 0) std::vsnprintf(&g_reader_error[0], (size_t)n + 1, fmt, args);
    va_end(args);
}

static const char* reader_token_text() {
    return g_reader_token.data ? g_reader_token.data : "";
}

static void reader_token_begin(Reader& r) {
    r.len = 0;
    if (g_reader_token.data) g_reader_token.data[0] = '\0';
}

/* Appends one byte to the current token. At the first byte past the cap, or
 * when memory runs out, records the failure (stopped inside a token of kind
 * @p lex) and returns false; the caller stops reading at once. */
static bool reader_token_push(Reader& r, char c, int lex) {
    if (r.limit != 0 && r.len >= r.limit) {
        reader_fail(r, lex,
                    "read: token is longer than the %zu-byte input cap (raise it with "
                    "ESHKOL_MAX_SOURCE_BYTES or --max-source-bytes=N; 0 removes the cap)",
                    r.limit);
        return false;
    }
    if (r.len + 1 >= g_reader_token.cap) {
        size_t next_cap = g_reader_token.cap ? g_reader_token.cap * 2 : 256;
        char* grown = (char*)realloc(g_reader_token.data, next_cap);
        if (!grown) {
            reader_fail(r, lex, "read: out of memory holding a %zu-byte token", r.len + 1);
            return false;
        }
        g_reader_token.data = grown;
        g_reader_token.cap = next_cap;
    }
    g_reader_token.data[r.len++] = c;
    g_reader_token.data[r.len] = '\0';
    return true;
}

static void reader_token_release(void) {
    if (g_reader_token.cap > 1024 * 1024) {
        free(g_reader_token.data);
        g_reader_token.data = nullptr;
        g_reader_token.cap = 0;
    }
}

/* Reads the rest of an ordinary token -- everything up to the next delimiter
 * -- onto the current token. The delimiter stays in the stream. */
static bool reader_token_read_to_delimiter(Reader& r) {
    for (;;) {
        int c = fgetc(r.fp);
        if (reader_token_delimiter(c)) {
            if (c != EOF) ungetc(c, r.fp);
            return true;
        }
        if (!reader_token_push(r, (char)c, READER_LEX_TOKEN)) return false;
    }
}

static const int kReaderExcerpt = 96;

static int reader_excerpt_len(size_t len) {
    return len > (size_t)kReaderExcerpt ? kReaderExcerpt : (int)len;
}

static const char* reader_excerpt_more(size_t len) {
    return len > (size_t)kReaderExcerpt ? "..." : "";
}

// A delimited token is a number exactly when the shared R7RS number-syntax
// recognizer says so (inc/eshkol/core/number_syntax.h) -- the grammar the
// source parser, string->number and the bytecode VM use -- and an identifier
// otherwise. Number syntax with no value (1/0, #e+inf.0) is a read error, not
// a symbol that happens to be spelled like a number.
static eshkol_tagged_value_t reader_number_or_symbol(Reader& r) {
    const char* text = reader_token_text();
    eshkol_tagged_value_t value;
    eshkol_numsyn_status_t st = eshkol_number_from_syntax(r.arena, text, r.len, 10, &value);
    if (st == ESHKOL_NUMSYN_OK) return value;
    if (st == ESHKOL_NUMSYN_NOT_A_NUMBER) return make_symbol_tagged(r.arena, text, r.len);
    reader_fail(r, READER_LEX_NONE, "read: %.*s%s: %s", reader_excerpt_len(r.len), text,
                reader_excerpt_more(r.len), eshkol_number_syntax_status_message(st));
    return make_eof_tagged();
}

// String literal "...", called with the opening quote consumed.
static eshkol_tagged_value_t read_string_literal(Reader& r) {
    reader_token_begin(r);
    int ch;
    while ((ch = fgetc(r.fp)) != '"') {
        if (ch == EOF) {
            reader_fail(r, READER_LEX_NONE,
                        "read: unterminated string: end of input before the closing \"");
            return make_eof_tagged();
        }
        if (ch == '\\') {
            unsigned char decoded[4] = {0, 0, 0, 0};
            size_t decoded_len = 0;
            int status = read_hosted_string_escape(r.fp, decoded, &decoded_len);
            if (status != ESHKOL_STRING_ESCAPE_OK) {
                reader_fail(r, READER_LEX_STRING, "read: %s string escape",
                            status == ESHKOL_STRING_ESCAPE_INCOMPLETE ? "incomplete" : "malformed");
                return make_eof_tagged();
            }
            for (size_t i = 0; i < decoded_len; i++)
                if (!reader_token_push(r, (char)decoded[i], READER_LEX_STRING))
                    return make_eof_tagged();
        } else if (!reader_token_push(r, (char)ch, READER_LEX_STRING)) {
            return make_eof_tagged();
        }
    }
    return make_string_tagged(r.arena, reader_token_text(), r.len);
}

// R7RS 7.1.1 vertical-line identifier, called with the opening bar consumed.
//
//   <symbol element> -> <any character other than <vertical line> or \>
//                     | <inline hex escape> | <mnemonic escape> | \|
//
// `\\` is accepted too (a superset of the grammar — R7RS gives a symbol no
// two-character backslash spelling, so `write` emits `\x5c;`, but refusing to
// READ `\\` would reject input every other Scheme accepts).
static eshkol_tagged_value_t read_vertical_line_symbol(Reader& r) {
    reader_token_begin(r);
    for (;;) {
        int ch = fgetc(r.fp);
        if (ch == EOF) break;
        if (ch == '|') return make_symbol_tagged(r.arena, reader_token_text(), r.len);
        if (ch != '\\') {
            if (!reader_token_push(r, (char)ch, READER_LEX_BAR)) return make_eof_tagged();
            continue;
        }
        int esc = fgetc(r.fp);
        if (esc == EOF) break;
        if (esc == 'x' || esc == 'X') {
            unsigned long cp = 0;
            int digits = 0;
            int term = EOF;
            while (digits < 8) {
                term = fgetc(r.fp);
                int d = (term == EOF) ? -1 : eshkol_symbol_hex_value((unsigned char)term);
                if (d < 0) break;
                cp = (cp << 4) | (unsigned long)d;
                digits++;
            }
            if (digits == 0 || term != ';') {
                reader_fail(r, term == '|' || term == EOF ? READER_LEX_NONE : READER_LEX_BAR,
                            "read: malformed hex escape in |...| identifier: expected "
                            "\\x<hex digits>;");
                return make_eof_tagged();
            }
            char utf8[4];
            int n = eshkol_symbol_utf8_encode(cp, utf8);
            if (n == 0) {
                reader_fail(r, READER_LEX_BAR,
                            "read: hex escape \\x%lx; in |...| identifier is outside the "
                            "Unicode range (max 10FFFF)", cp);
                return make_eof_tagged();
            }
            for (int i = 0; i < n; i++)
                if (!reader_token_push(r, utf8[i], READER_LEX_BAR)) return make_eof_tagged();
            continue;
        }
        int decoded = eshkol_symbol_escape_value((unsigned char)esc);
        if (decoded < 0) {
            reader_fail(r, READER_LEX_BAR,
                        "read: unknown escape \\%c in |...| identifier: R7RS 7.1.1 allows "
                        "\\a \\b \\t \\n \\r \\| \\\\ and \\x<hex>;", (char)esc);
            return make_eof_tagged();
        }
        if (!reader_token_push(r, (char)decoded, READER_LEX_BAR)) return make_eof_tagged();
    }
    reader_fail(r, READER_LEX_NONE,
                "read: unterminated |...| identifier: end of input before the closing |");
    return make_eof_tagged();
}

// A token is classified by its length and bytes: it may contain a NUL byte,
// so `#t<NUL>x` is a four-byte identifier, not `#t`.
static bool reader_token_is(const char* text, size_t len, const char* word) {
    const size_t n = strlen(word);
    return len == n && memcmp(text, word, n) == 0;
}

// R7RS 7.1.1 character names.
static int reader_character_name(const char* name, size_t len, int32_t* cp) {
    static const struct { const char* name; int32_t cp; } kNames[] = {
        {"alarm", 7}, {"backspace", 8}, {"delete", 127}, {"escape", 27},
        {"newline", '\n'}, {"null", 0}, {"nul", 0}, {"return", '\r'},
        {"space", ' '}, {"tab", '\t'},
    };
    for (const auto& entry : kNames) {
        if (reader_token_is(name, len, entry.name)) {
            *cp = entry.cp;
            return 1;
        }
    }
    return 0;
}

// #t / #f / #\char / any other # token, called with the `#` and the byte
// after it consumed (never `(`: the vector case belongs to the frame stack).
static eshkol_tagged_value_t read_hash_form(Reader& r, int ch) {
    reader_token_begin(r);
    if (ch == '\\') {
        // Character literal. The first character after `#\` belongs to the
        // literal even when it is a delimiter: `#\(`, `#\ `, `#\;`.
        int c1 = fgetc(r.fp);
        if (c1 == EOF) {
            reader_fail(r, READER_LEX_NONE, "read: end of input after #\\");
            return make_eof_tagged();
        }
        if (!reader_token_push(r, (char)c1, READER_LEX_TOKEN) ||
            !reader_token_read_to_delimiter(r))
            return make_eof_tagged();
        const char* name = reader_token_text();
        const size_t len = r.len;
        uint32_t scalar = 0;
        int invalid = 0;
        int32_t cp = 0;
        if (len == 1) return make_char_tagged((unsigned char)name[0]);
        const size_t hex_bytes = eshkol_char_hex_literal(name, len, &scalar, &invalid);
        if (hex_bytes == len && !invalid) return make_char_tagged((int32_t)scalar);
        if (hex_bytes == len) {
            reader_fail(r, READER_LEX_NONE,
                        "read: character literal #\\%.*s%s names no Unicode scalar value",
                        reader_excerpt_len(len), name, reader_excerpt_more(len));
            return make_eof_tagged();
        }
        if (reader_character_name(name, len, &cp)) return make_char_tagged(cp);
        if (eshkol_utf8_read_scalar(name, len, &scalar) == len)
            return make_char_tagged((int32_t)scalar);  // one multi-byte character: #\λ
        reader_fail(r, READER_LEX_NONE, "read: unknown character name #\\%.*s%s",
                    reader_excerpt_len(len), name, reader_excerpt_more(len));
        return make_eof_tagged();
    }
    // #t / #true / #f / #false, a prefixed number (#x1F, #e1.5, #i1/2+3i)
    // or an identifier -- read whole, then classified.
    if (!reader_token_push(r, '#', READER_LEX_TOKEN)) return make_eof_tagged();
    if (ch != EOF && !reader_token_delimiter(ch)) {
        if (!reader_token_push(r, (char)ch, READER_LEX_TOKEN) ||
            !reader_token_read_to_delimiter(r))
            return make_eof_tagged();
    } else if (ch != EOF) {
        ungetc(ch, r.fp);
    }
    const char* text = reader_token_text();
    if (reader_token_is(text, r.len, "#t") || reader_token_is(text, r.len, "#true"))
        return make_bool_tagged(1);
    if (reader_token_is(text, r.len, "#f") || reader_token_is(text, r.len, "#false"))
        return make_bool_tagged(0);
    return reader_number_or_symbol(r);
}

// A number or an identifier starting with @p first_char.
static eshkol_tagged_value_t read_plain_token(Reader& r, int first_char) {
    reader_token_begin(r);
    if (!reader_token_push(r, (char)first_char, READER_LEX_TOKEN) ||
        !reader_token_read_to_delimiter(r))
        return make_eof_tagged();
    return reader_number_or_symbol(r);
}

// Wrap `datum` as (symbol_name datum) — the shared shape behind every
// R7RS 7.1.2 <abbreviation>: 'x -> (quote x), `x -> (quasiquote x),
// ,x -> (unquote x), ,@x -> (unquote-splicing x).
static eshkol_tagged_value_t wrap_reader_abbreviation(
    arena_t* arena, const char* symbol_name, eshkol_tagged_value_t datum) {
    eshkol_tagged_value_t sym = make_symbol_tagged(arena, symbol_name, strlen(symbol_name));
    eshkol_tagged_value_t inner = make_cons_tagged(arena, datum, make_null_tagged());
    return make_cons_tagged(arena, sym, inner);
}

enum ReaderFrameKind { READER_FRAME_LIST, READER_FRAME_VECTOR, READER_FRAME_ABBREVIATION };

/* One open list, vector or quotation. Its elements live in a heap vector
 * that the frame owns, so unwinding the stack releases them. */
struct ReaderFrame {
    ReaderFrameKind kind;
    const char* abbreviation;  /* quote, quasiquote, unquote, unquote-splicing */
    std::vector<eshkol_tagged_value_t> elems;
    bool expect_tail = false;  /* after ` . ` in a list */
    bool has_tail = false;
    eshkol_tagged_value_t tail;
};

static eshkol_tagged_value_t reader_build_list(Reader& r, ReaderFrame& f) {
    eshkol_tagged_value_t result = f.has_tail ? f.tail : make_null_tagged();
    for (size_t i = f.elems.size(); i > 0; i--)
        result = make_cons_tagged(r.arena, f.elems[i - 1], result);
    return result;
}

static eshkol_tagged_value_t reader_build_vector(Reader& r, ReaderFrame& f) {
    // [header | length(i64) | elements(tagged_value * count)]
    size_t count = f.elems.size();
    size_t data_size = 8 + count * sizeof(eshkol_tagged_value_t);
    char* vec = (char*)arena_allocate_with_header(r.arena, data_size, HEAP_SUBTYPE_VECTOR, 0);
    if (!vec) {
        reader_fail(r, READER_LEX_NONE, "read: out of memory building a %zu-element vector",
                    count);
        return make_eof_tagged();
    }
    *(int64_t*)vec = (int64_t)count;
    eshkol_tagged_value_t* vec_elems = (eshkol_tagged_value_t*)(vec + 8);
    for (size_t i = 0; i < count; i++) vec_elems[i] = f.elems[i];
    eshkol_tagged_value_t val;
    memset(&val, 0, sizeof(val));
    val.type = ESHKOL_VALUE_HEAP_PTR;
    val.data.int_val = (int64_t)(uintptr_t)vec;
    return val;
}

static size_t reader_open_brackets(const std::vector<ReaderFrame>& stack) {
    size_t n = 0;
    for (const ReaderFrame& f : stack)
        if (f.kind != READER_FRAME_ABBREVIATION) n++;
    return n;
}

static const char* reader_frame_noun(const ReaderFrame& f) {
    return f.kind == READER_FRAME_LIST ? "list"
         : f.kind == READER_FRAME_VECTOR ? "vector" : "quotation";
}

// Reads one datum whose first non-blank byte is @p ch. Iterative: nesting
// lives on `stack`, never on the native stack.
static eshkol_tagged_value_t reader_read_datum(Reader& r, int ch) {
    std::vector<ReaderFrame> stack;
    eshkol_tagged_value_t value = make_eof_tagged();
    for (;;) {
        // ---- start a datum at `ch`
        bool have = false;
        if (ch == EOF) {
            if (stack.empty()) return make_eof_tagged();
            reader_fail(r, READER_LEX_NONE, "read: end of input inside a %s",
                        reader_frame_noun(stack.back()));
            break;
        }
        if (ch == '\'' || ch == '`' || ch == ',') {
            const char* name = ch == '\'' ? "quote" : ch == '`' ? "quasiquote" : "unquote";
            if (ch == ',') {
                int next = fgetc(r.fp);
                if (next == '@') name = "unquote-splicing";
                else if (next != EOF) ungetc(next, r.fp);
            }
            stack.push_back(ReaderFrame{READER_FRAME_ABBREVIATION, name, {}, false, false, {}});
            ch = read_skip_whitespace(r.fp);
            continue;
        } else if (ch == '(') {
            stack.push_back(ReaderFrame{READER_FRAME_LIST, nullptr, {}, false, false, {}});
        } else if (ch == ')') {
            reader_fail(r, READER_LEX_NONE, "read: unexpected )");
            // The `)` closed the innermost open list, if there was one.
            size_t open = reader_open_brackets(stack);
            r.fail_depth = open ? open - 1 : 0;
            return make_eof_tagged();
        } else if (ch == '#') {
            int next = fgetc(r.fp);
            if (next == '(') {
                stack.push_back(ReaderFrame{READER_FRAME_VECTOR, nullptr, {}, false, false, {}});
            } else {
                value = read_hash_form(r, next);
                have = true;
            }
        } else if (ch == '"') {
            value = read_string_literal(r);
            have = true;
        } else if (ch == '|') {
            value = read_vertical_line_symbol(r);
            have = true;
        } else {
            value = read_plain_token(r, ch);
            have = true;
        }
        if (r.failed) break;

        // ---- hand finished values to their frames; read list elements
        for (;;) {
            if (have) {
                if (stack.empty()) return value;
                ReaderFrame& top = stack.back();
                if (top.kind == READER_FRAME_ABBREVIATION) {
                    value = wrap_reader_abbreviation(r.arena, top.abbreviation, value);
                    stack.pop_back();
                    continue;
                }
                if (top.expect_tail) {
                    top.tail = value;
                    top.has_tail = true;
                    top.expect_tail = false;
                    int c = read_skip_whitespace(r.fp);
                    if (c != ')') {
                        if (c != EOF) ungetc(c, r.fp);
                        reader_fail(r, READER_LEX_NONE,
                                    c == EOF ? "read: end of input inside a list"
                                             : "read: expected ) after the datum following a dot");
                        break;
                    }
                    value = reader_build_list(r, top);
                    stack.pop_back();
                    continue;
                }
                top.elems.push_back(value);
                have = false;
            }
            ReaderFrame& top = stack.back();
            int c = read_skip_whitespace(r.fp);
            if (c == ')') {
                value = top.kind == READER_FRAME_LIST ? reader_build_list(r, top)
                                                      : reader_build_vector(r, top);
                stack.pop_back();
                if (r.failed) break;
                have = true;
                continue;
            }
            if (c == EOF) {
                reader_fail(r, READER_LEX_NONE, "read: end of input inside a %s",
                            reader_frame_noun(top));
                break;
            }
            if (c == '.' && top.kind == READER_FRAME_LIST) {
                int n = fgetc(r.fp);
                if (reader_token_delimiter(n)) {
                    if (n != EOF) ungetc(n, r.fp);
                    if (top.elems.empty()) {
                        reader_fail(r, READER_LEX_NONE,
                                    "read: a dot in a list must follow at least one datum");
                        break;
                    }
                    top.expect_tail = true;
                    c = read_skip_whitespace(r.fp);
                    if (c == ')') {
                        reader_fail(r, READER_LEX_NONE, "read: expected a datum after the dot");
                        size_t open = reader_open_brackets(stack);
                        r.fail_depth = open ? open - 1 : 0;
                        return make_eof_tagged();
                    }
                } else {
                    // `.foo` is an identifier, not dotted-pair punctuation.
                    if (n != EOF) ungetc(n, r.fp);
                }
            }
            ch = c;
            break;
        }
        if (r.failed) break;
    }
    r.fail_depth = reader_open_brackets(stack);
    return make_eof_tagged();
}

// Main entry point: read one S-expression from a FILE*.
extern "C" void eshkol_read_sexpr(void* arena_void, void* fp_void,
                                   eshkol_tagged_value_t* result) {
    FILE* fp = fp_void ? (FILE*)fp_void : stdin;
    Reader r;
    r.arena = (arena_t*)arena_void;
    r.fp = fp;
    r.limit = eshkol_reader_max_source_bytes();
    r.len = 0;
    r.failed = false;
    r.fail_lex = READER_LEX_NONE;
    r.fail_depth = 0;

    ReaderSkip pending;
    if (reader_take_skip(fp, &pending)) reader_skip_rest(fp, pending);

    int ch = read_skip_whitespace(fp);
    eshkol_tagged_value_t value = reader_read_datum(r, ch);
    reader_token_release();
    if (!r.failed) {
        *result = value;
        return;
    }
    // Every frame and element buffer is released by now; remember the rest
    // of the refused datum for the next read, then raise.
    reader_put_skip(fp, ReaderSkip{r.fail_lex, r.fail_depth});
    *result = make_eof_tagged();
    eshkol_runtime_fatal(ESHKOL_EXCEPTION_READ_ERROR, "%s", g_reader_error.c_str());
}
