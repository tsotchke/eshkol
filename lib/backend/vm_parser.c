/*******************************************************************************
 * Eshkol Source Compiler (parser + bytecode generator)
 * Historical parser code retained in the VM backend; the retired standalone compiler is not a live source.
 ******************************************************************************/

#include "eshkol/backend/vm_limits.h"
#include "eshkol/frontend/syntax_color.h"
#include "eshkol/core/unicode.h"
#include "../../inc/eshkol/core/string_escape.h"
#include "../../inc/eshkol/core/number_syntax.h"
#include "../../inc/eshkol/core/reader_limits.h"
#include "../../inc/eshkol/core/stack_guard.h"
#include "eshkol/backend/mutation_observation.h"

/*******************************************************************************
 * S-Expression Parser (reused from stackvm_codegen.c)
 ******************************************************************************/

typedef enum { N_NUMBER, N_SYMBOL, N_LIST, N_STRING, N_BOOL } NodeType;
typedef struct Node {
    NodeType type;
    double numval;
    char* symbol;      /* NUL-terminated spelling of any length: symbol_inline,
                        * or a heap copy when longer (node_set_symbol) */
    char symbol_inline[128];
    char* string_data; /* length-carrying storage for N_STRING nodes */
    size_t string_len;
    struct Node** children;
    int n_children;
    int is_char;      /* N_NUMBER node that originated from a #\ character literal */
    int is_inexact;   /* N_NUMBER literal written in inexact (float) syntax: 2.0, 1e3 */
    int is_int;       /* N_NUMBER exact integer literal that fits int64 (ival holds it) */
    int is_verbatim;  /* N_SYMBOL node spelled with R7RS 7.1.1 vertical bars (|...|),
                       * e.g. |.| -- distinguishes it from the bare `.` TOKEN, which
                       * is the R7RS 7.1.2 dotted-pair delimiter and never an ordinary
                       * datum. Both spell the same one-byte symbol name ".", so this
                       * flag is the only thing that lets compile_quote() (and any
                       * other post-parse dot check) tell them apart -- the native
                       * parser makes the same distinction via Token::verbatim /
                       * token_is_dot_delimiter(). */
    int is_vector;    /* N_LIST node that the reader built from a `#(...)` VECTOR
                       * literal rather than from a parenthesised form. The reader
                       * desugars `#(1 2)` to the call node `(vector 1 2)`, which is
                       * right for an evaluated position but wrong under `quote`:
                       * R7RS 7.1.2 makes `<vector>` a `<datum>`, so `'#(1 2)` is the
                       * VECTOR #(1 2), not the three-element list `(vector 1 2)`.
                       * Only the reader sets this flag, so a hand-written
                       * `'(vector 1 2)` still quotes as the list it reads as — the
                       * same discipline `is_verbatim` uses to keep `|.|` apart from
                       * the dotted-pair delimiter. */
    int is_numeric_literal; /* A numeric token lowered to a constructor call. */
    int is_quote_sugar; /* N_LIST node produced by the reader's `'datum` prefix.
                         * Its shape is also used by explicit `(quote datum)`,
                         * but with-region treats only this spelling as a specifier. */
    int64_t ival;     /* exact int64 value when is_int; avoids the precision loss of
                       * routing large integer literals (up to INT64_MAX) through the
                       * double numval field. */
    int is_bignum;    /* N_NUMBER literal (plain integer, or the numerator/denominator
                       * of a `/` rational literal) whose magnitude overflows int64.
                       * string_data/string_len hold its exact decimal digit text
                       * (optionally signed); numval is only a best-effort double.
                       * compile_expr_impl() builds the runtime bignum from this text
                       * via the same bignum_from_string() the arithmetic runtime and
                       * the `read` datum reader already use (native call 351), so the
                       * VM never re-parses digits into limbs on its own. SW-155. */
    int _cap;         /* allocated capacity of `children`, maintained by every
                       * append site so the macro expander's doubling growth and
                       * the parser's exact growth share one invariant
                       * (_cap >= n_children).  See the MacroNode note below. */
    int macro_scope_limit; /* 0: call-site, -1: global, otherwise registry limit + 1 */
    int macro_value_owner; /* 0: caller, -1: global, positive: lexical frame id */
    int macro_value_slot;
    int macro_value_context;
} Node;

/* Hygienic macro expansion (syntax-rules).
 * Define VM_MACRO_NODE_DEFINED to skip MacroNode's duplicate enum/struct, and
 * make MacroNode *literally* this hub's Node.
 *
 * SW-13 (heap over-read, shipped in the browser build): MacroNode used to be a
 * SEPARATE struct declared here and merely *claimed* to be layout-compatible.
 * It was not.  This hub's Node carries four extra trailing fields
 * (is_char/is_inexact/is_int/ival, offsets 156..175, sizeof 176) that the
 * 160-byte MacroNode did not have, and `_cap` sat exactly on top of `is_char`.
 * Every macro-expanded node is calloc(sizeof(MacroNode))'d by the expander and
 * then read back through `Node*` by the compiler, so
 *   - `is_char`    aliased the children-array CAPACITY, and
 *   - `is_inexact` / `is_int` / `ival` were read 0..16 bytes PAST the end of
 *     the allocation.
 * The constant folder in compile_expr_impl() reads `is_int` and `ival` to decide
 * whether to fold exactly; on wasm32 those out-of-bounds bytes are nonzero, so
 * a two-or-more-define-syntax program folded the FIRST macro's arithmetic from
 * garbage and printed a garbage bignum for `(dbl 21)`.  On 64-bit hosts the
 * bytes past the chunk happened to read zero, which is why the defect was
 * invisible natively while shipping wrong answers in wasm32.
 * A single node type removes the punning at the root; ASAN over the VM
 * standalone now runs the multi-macro corpus clean. */
#define VM_MACRO_NODE_DEFINED
typedef NodeType MacroNodeType;
typedef struct Node MacroNode;
#include "vm_macro.c"

/* Compiler context — encapsulates all mutable state for reentrancy and REPL. */
#define VM_MAX_LOADED_MODULES 256
#define VM_MAX_MODULE_PATH 1024
typedef struct {
    const char* src_ptr;       /* Current parse position */
    int trace_on;              /* Trace execution flag */
    const char* eskb_output;   /* ESKB output path (--emit-eskb) */
    const char* source_path;   /* Source file path */
    /* Canonical paths are returned by the shared resolver. Keep the complete
     * path and enough entries for the documented transitive module graph; a
     * truncated or silently capped cache defeats cycle and duplicate-load
     * protection. */
    char loaded_modules[VM_MAX_LOADED_MODULES][VM_MAX_MODULE_PATH];
    int n_loaded;
    /* R7RS-small 5.6.1: the libraries this compilation unit defines itself.
     * A `(define-library (my lib) …)` records its dotted name here once its
     * whole form has been compiled, and `(import (my lib))` consults this
     * list BEFORE the filesystem search — the same resolution order the
     * native front end uses (lib/frontend/library_registry.h).  Process-
     * global for the same reason it is there: the standalone VM compiles one
     * unit per process and the REPL session is one unit. */
    struct {
        const char* name;        /* interned names, of any length */
        const char* exports[64]; /* the union of the library's export clauses */
        int  n_exports;
    } unit_libraries[64];
    int n_unit_libraries;
    int fold_case_symbols;    /* include-ci reader mode (R7RS case-folding) */
} CompilerContext;

static CompilerContext g_compiler_ctx = {0};

/* Convenience macros — allow existing code to use src_ptr directly */
#define src_ptr   g_compiler_ctx.src_ptr
#define g_trace_on g_compiler_ctx.trace_on

/** @brief Advance src_ptr past whitespace and `;`-to-end-of-line comments. */
static void skip_ws(void) {
    while (*src_ptr) {
        if (isspace(*src_ptr)) { src_ptr++; continue; }
        if (*src_ptr == ';') { while (*src_ptr && *src_ptr != '\n') src_ptr++; continue; }
        break;
    }
}

/** @brief Allocate and zero-initialize a new AST Node of type @p t. */
static Node* make_node(NodeType t) {
    Node* n = (Node*)calloc(1, sizeof(Node));
    if (!n) { fprintf(stderr, "ERROR: allocation failed in make_node\n"); return NULL; }
    macro_node_init_symbol(n);
    n->type = t;
    return n;
}
/** @brief Append child @p c to parent Node @p p's children array, growing
 *         it via realloc. */
static void add_child(Node* p, Node* c) {
    if (!p || !c) return;
    Node** nc = (Node**)realloc(p->children, (p->n_children+1)*sizeof(Node*));
    if (!nc) { fprintf(stderr, "ERROR: allocation failed in add_child\n"); return; }
    p->children = nc;
    p->children[p->n_children++] = c;
    /* Keep the shared `_cap >= n_children` invariant true for parser-built
     * nodes as well: the macro expander appends to these same nodes through
     * macro_node_add_child(), which grows by doubling off `_cap`.  This site
     * grows exactly, so capacity equals the count. */
    p->_cap = p->n_children;
}

static void free_node(Node* n);
static Node* parse_sexp(void);
static void vm_compile_error(const char* message, const char* detail);
static int vm_compile_failed(void);

/**
 * @brief Tests a whole source text against the shared input-size cap.
 *
 * The cap is the reader's size limit on text, it is the same number on every
 * entry point and in both readers, and it is documented in the runtime
 * configuration reference (ESHKOL_MAX_SOURCE_BYTES / --max-source-bytes).
 * Within it, numbers, strings, characters and identifiers have no length
 * limit of their own (a node's spelling grows on the heap past 127 bytes).
 * Nesting depth has no limit: see parse_datum_iterative().
 *
 * @return 1 when the text is within the cap, 0 when it is over it (having
 *         raised the ordinary refusal diagnostic).
 */
static int vm_reader_source_within_cap(const char* source) {
    if (!source) return 1;
    char message[320];
    if (!eshkol_reader_source_over_cap(strlen(source), message, sizeof(message)))
        return 1;
    vm_compile_error("source text is over the input cap", message);
    return 0;
}

/** @brief Append one character to a growable char buffer (*@p buf,
 *         *@p len, *@p cap), doubling capacity via realloc when nearly
 *         full. */
static int append_char_buf(char** buf, int* len, int* cap, char ch) {
    if (!buf || !*buf || !len || !cap) return -1;
    if (*len >= *cap - 2) {
        int next_cap = *cap * 2;
        char* next = (char*)realloc(*buf, next_cap);
        if (!next) return -1;
        *buf = next;
        *cap = next_cap;
    }
    (*buf)[(*len)++] = ch;
    return 0;
}

/** @brief Build an N_SYMBOL leaf node spelled @p text, of any length. */
static Node* make_symbol_node(const char* text) {
    Node* n = make_node(N_SYMBOL);
    if (!n) return NULL;
    if (macro_node_set_symbol(n, text) != 0) { free_node(n); return NULL; }
    return n;
}

/** @brief Build an N_STRING leaf node from a length-delimited byte string. */
static Node* make_string_node_n(const char* text, size_t len) {
    Node* n = make_node(N_STRING);
    if (!n) return NULL;
    n->string_data = (char*)malloc(len + 1);
    if (!n->string_data) { free(n); return NULL; }
    if (len > 0) memcpy(n->string_data, text, len);
    n->string_data[len] = 0;
    n->string_len = len;
    return n;
}

/** @brief Build an N_STRING leaf node from a NUL-terminated text string. */
static Node* make_string_node(const char* text) {
    const char* value = text ? text : "";
    return make_string_node_n(value, strlen(value));
}

/** @brief Build an N_LIST call-form node `(name)` with head symbol
 *         @p name, ready for arguments to be add_child()-ed. */
static Node* make_call_node(const char* name) {
    Node* call = make_node(N_LIST);
    if (!call) return NULL;
    Node* head = make_symbol_node(name);
    if (!head) { free_node(call); return NULL; }
    add_child(call, head);
    if (call->n_children != 1) { free_node(head); free_node(call); return NULL; }
    return call;
}

/**
 * @brief Parse exactly one S-expression from a standalone @p source string
 *        (used for `~a{expr}`-style string-interpolation expressions),
 *        temporarily swapping in @p source as the parse cursor and
 *        restoring the caller's src_ptr afterward. Errors (and returns
 *        NULL) if @p source is empty or contains more than one expression.
 */
/* A `~{…}` expression may itself contain a string literal with a `~{…}` in
 * it, and that is the one place the reader re-enters itself: each level is a
 * new source text, read on its own native frames.  Ordinary code nests a
 * handful of levels; this is the documented ceiling, reported as an ordinary
 * diagnostic.  Depth of DATA nesting is unaffected — that has no limit. */
#define VM_MAX_INTERPOLATION_NESTING 64
static int g_vm_interpolation_depth = 0;

static Node* parse_sexp_from_string(const char* source) {
    const char* saved_src = src_ptr;
    if (g_vm_interpolation_depth >= VM_MAX_INTERPOLATION_NESTING) {
        char detail[128];
        snprintf(detail, sizeof(detail),
                 "at most %d levels of `~{...}` inside `~{...}` are read",
                 VM_MAX_INTERPOLATION_NESTING);
        vm_compile_error("string interpolation nests too deeply", detail);
        return NULL;
    }
    src_ptr = source ? source : "";
    skip_ws();
    if (!*src_ptr) {
        fprintf(stderr, "ERROR: string interpolation expression cannot be empty\n");
        src_ptr = saved_src;
        return NULL;
    }
    g_vm_interpolation_depth++;
    Node* expr = parse_sexp();
    g_vm_interpolation_depth--;
    skip_ws();
    if (*src_ptr) {
        fprintf(stderr, "ERROR: string interpolation accepts exactly one expression\n");
        free_node(expr);
        expr = NULL;
    }
    src_ptr = saved_src;
    return expr;
}

/** @brief Append @p part to a growable Node* array (*@p parts, *@p n_parts,
 *         *@p cap_parts), used to accumulate the literal/interpolated
 *         pieces of a string-interpolation literal. */
static int add_part(Node*** parts, int* n_parts, int* cap_parts, Node* part) {
    if (!parts || !n_parts || !cap_parts || !part) return -1;
    if (*n_parts >= *cap_parts) {
        int next_cap = *cap_parts ? *cap_parts * 2 : 4;
        Node** next = (Node**)realloc(*parts, next_cap * sizeof(Node*));
        if (!next) return -1;
        *parts = next;
        *cap_parts = next_cap;
    }
    (*parts)[(*n_parts)++] = part;
    return 0;
}

/* Parts remain owned here until the complete string expression adopts them. */
static void free_string_parts(Node** parts, int n_parts) {
    for (int i = 0; i < n_parts; ++i) free_node(parts[i]);
    free(parts);
}

/** @brief Wrap an interpolated @p expr as `(format "~a" expr)`, so its
 *         display representation can be spliced into a string literal. */
static Node* make_format_display_node(Node* expr) {
    Node* call = make_call_node("format");
    Node* format = make_string_node("~a");
    if (!call || !format || !expr) {
        free_node(call); free_node(format); free_node(expr); return NULL;
    }
    Node** children = (Node**)realloc(call->children, 3 * sizeof(Node*));
    if (!children) {
        free_node(call); free_node(format); free_node(expr); return NULL;
    }
    call->children = children;
    call->children[1] = format; call->children[2] = expr;
    call->n_children = call->_cap = 3;
    return call;
}

/** @brief Combine the @p n_parts interpolation pieces into a single
 *         expression: the empty string for zero parts, the lone part
 *         unwrapped for one, or `(string-append part...)` for multiple. */
static Node* make_string_append_node(Node** parts, int n_parts) {
    if (n_parts <= 0) return make_string_node("");
    if (n_parts == 1) return parts[0];

    Node* call = make_call_node("string-append");
    if (!call) return NULL;
    Node** children = (Node**)realloc(call->children, ((size_t)n_parts + 1) * sizeof(Node*));
    if (!children) { free_node(call); return NULL; }
    call->children = children;
    for (int i = 0; i < n_parts; ++i) call->children[i + 1] = parts[i];
    call->n_children = call->_cap = n_parts + 1;
    return call;
}

/**
 * @brief Parse a `"..."` string literal (after the opening quote),
 *        handling backslash escapes (\\n \\t \\\\ \\") and Eshkol's
 *        `~{expr}` string-interpolation syntax (with `~~{` as an escaped
 *        literal `~{`). Non-interpolated literals compile to a single
 *        N_STRING node; interpolated ones are split into literal-text and
 *        `(format "~a" expr)` parts and combined via
 *        make_string_append_node().
 * @return The resulting string (or string-append) expression node, or NULL
 *         on allocation failure or an unterminated interpolation.
 */
static Node* parse_string_literal(void) {
    src_ptr++; /* skip opening quote */

    int buf_cap = 256;
    char* buf = (char*)malloc(buf_cap);
    if (!buf) return NULL;
    int len = 0;

    Node** parts = NULL;
    int n_parts = 0;
    int cap_parts = 0;
    int has_interpolation = 0;

    while (*src_ptr && *src_ptr != '"') {
        if (src_ptr[0] == '\\') {
            unsigned char decoded[4] = {0, 0, 0, 0};
            size_t decoded_len = 0;
            size_t consumed = 0;
            int status = eshkol_decode_string_escape(
                (const unsigned char*)src_ptr, strlen(src_ptr),
                decoded, &decoded_len, &consumed);
            if (status != ESHKOL_STRING_ESCAPE_OK) {
                vm_compile_error(
                    status == ESHKOL_STRING_ESCAPE_INCOMPLETE
                        ? "incomplete string escape"
                        : "malformed string escape",
                    "string escapes must use a supported named, bounded octal, or terminated hex form");
                free(buf); free_string_parts(parts, n_parts); return NULL;
            }
            for (size_t i = 0; i < decoded_len; i++) {
                if (append_char_buf(&buf, &len, &buf_cap, (char)decoded[i]) != 0) {
                    free(buf); free_string_parts(parts, n_parts); return NULL;
                }
            }
            src_ptr += consumed;
            continue;
        }

        if (src_ptr[0] == '~' && src_ptr[1] == '~' && src_ptr[2] == '{') {
            if (append_char_buf(&buf, &len, &buf_cap, '~') != 0 ||
                append_char_buf(&buf, &len, &buf_cap, '{') != 0) {
                free(buf); free_string_parts(parts, n_parts); return NULL;
            }
            src_ptr += 3;
            continue;
        }

        if (src_ptr[0] == '~' && src_ptr[1] == '{') {
            has_interpolation = 1;
            if (len > 0) {
                Node* literal = make_string_node_n(buf, (size_t)len);
                if (add_part(&parts, &n_parts, &cap_parts, literal) != 0) {
                    free_node(literal); free(buf); free_string_parts(parts, n_parts); return NULL;
                }
                len = 0;
            }

            src_ptr += 2;
            int expr_cap = 128;
            char* expr_buf = (char*)malloc(expr_cap);
            if (!expr_buf) { free(buf); free_string_parts(parts, n_parts); return NULL; }
            int expr_len = 0;
            int in_expr_string = 0;
            int escaped = 0;
            int closed = 0;

            while (*src_ptr) {
                char ch = *src_ptr;
                if (!in_expr_string && ch == '}') {
                    closed = 1;
                    break;
                }

                char tracked = ch;
                int consumed = 1;
                if (ch == '\\' && src_ptr[1]) {
                    consumed = 2;
                    switch (src_ptr[1]) {
                        case 'n': tracked = '\n'; break;
                        case 't': tracked = '\t'; break;
                        case '\\': tracked = '\\'; break;
                        case '"': tracked = '"'; break;
                        default: tracked = src_ptr[1]; break;
                    }
                }

                if (append_char_buf(&expr_buf, &expr_len, &expr_cap, tracked) != 0) {
                    free(expr_buf); free(buf); free_string_parts(parts, n_parts); return NULL;
                }

                if (in_expr_string) {
                    if (escaped) {
                        escaped = 0;
                    } else if (tracked == '\\') {
                        escaped = 1;
                    } else if (tracked == '"') {
                        in_expr_string = 0;
                    }
                } else if (tracked == '"') {
                    in_expr_string = 1;
                }
                src_ptr += consumed;
            }

            if (!closed) {
                fprintf(stderr, "ERROR: unterminated string interpolation\n");
                free(expr_buf); free(buf); free_string_parts(parts, n_parts); return NULL;
            }

            expr_buf[expr_len] = 0;
            Node* expr = parse_sexp_from_string(expr_buf);
            free(expr_buf);
            if (!expr) { free(buf); free_string_parts(parts, n_parts); return NULL; }

            Node* formatted = make_format_display_node(expr);
            if (add_part(&parts, &n_parts, &cap_parts, formatted) != 0) {
                free_node(formatted); free(buf); free_string_parts(parts, n_parts); return NULL;
            }
            src_ptr++; /* skip closing interpolation brace */
            continue;
        }

        if (append_char_buf(&buf, &len, &buf_cap, *src_ptr) != 0) {
            free(buf); free_string_parts(parts, n_parts); return NULL;
        }
        src_ptr++;
    }

    if (*src_ptr != '"') {
        vm_compile_error("unterminated string literal", "expected closing quote");
        free_string_parts(parts, n_parts); free(buf); return NULL;
    }
    src_ptr++; /* skip closing quote */
    buf[len] = 0;

    if (!has_interpolation) {
        Node* n = make_string_node_n(buf, (size_t)len);
        free(buf);
        return n;
    }

    if (len > 0) {
        Node* literal = make_string_node_n(buf, (size_t)len);
        if (add_part(&parts, &n_parts, &cap_parts, literal) != 0) {
            free_node(literal); free(buf); free_string_parts(parts, n_parts); return NULL;
        }
    }
    free(buf);

    Node* result = make_string_append_node(parts, n_parts);
    if (result) free(parts);
    else free_string_parts(parts, n_parts);
    return result;
}

/* ───────────────────────────────────────────────────────────────────────────
 * The reader's own stack
 *
 * Nesting is carried here, on the heap, rather than on the native stack: a
 * datum nests as deeply as the machine has memory for, and there is no depth
 * limit to configure.  A frame is one container still being filled:
 *
 *   VM_READ_LIST    a `(`-opened list or a `#(`-opened vector; it takes as
 *                   many datums as arrive before the matching `)`.
 *   VM_READ_PREFIX  a reader-prefix wrapper — `'`, `` ` ``, `,`, `,@` — whose
 *                   tag symbol is already in place and which completes as
 *                   soon as exactly one datum arrives.
 *
 * Appending to a container is the only place a datum is attached, so the
 * reader is one loop: open containers until a complete datum is in hand, then
 * deliver it inwards-out, closing every prefix frame it completes.
 * ─────────────────────────────────────────────────────────────────────────── */

typedef enum { VM_READ_LIST, VM_READ_PREFIX } VmReadFrameKind;

typedef struct {
    Node* node;
    VmReadFrameKind kind;
} VmReadFrame;

typedef struct {
    VmReadFrame* frames;
    size_t n;
    size_t cap;
} VmReadStack;

/* 0 on failure to grow, with the frame NOT pushed (the caller owns @p node). */
static int vm_read_push(VmReadStack* st, Node* node, VmReadFrameKind kind) {
    if (!node) return 0;
    if (st->n == st->cap) {
        size_t next = st->cap ? st->cap * 2 : 64;
        VmReadFrame* grown = (VmReadFrame*)realloc(st->frames, next * sizeof(VmReadFrame));
        if (!grown) return 0;
        st->frames = grown;
        st->cap = next;
    }
    st->frames[st->n].node = node;
    st->frames[st->n].kind = kind;
    st->n++;
    return 1;
}

static void vm_read_stack_release(VmReadStack* st) {
    for (size_t i = 0; i < st->n; i++) free_node(st->frames[i].node);
    free(st->frames);
    st->frames = NULL;
    st->n = st->cap = 0;
}

/* Build the `(tag . <one datum>)` wrapper a reader prefix expands to. */
static Node* vm_read_prefix_wrapper(const char* tag_name, int quote_sugar) {
    Node* wrapper = make_node(N_LIST);
    if (!wrapper) return NULL;
    wrapper->is_quote_sugar = quote_sugar;
    Node* tag = make_node(N_SYMBOL);
    if (!tag) { free_node(wrapper); return NULL; }
    macro_node_set_symbol(tag, tag_name);
    add_child(wrapper, tag);
    if (wrapper->n_children != 1) { free_node(tag); free_node(wrapper); return NULL; }
    return wrapper;
}

/** @brief Build an N_NUMBER leaf from a (optionally signed) run of @p len
 *         decimal digit characters at @p digits: an exact int64 node when
 *         the value fits, else a bignum-literal node carrying the exact
 *         digit text (see the Node::is_bignum field comment).  Shared by the
 *         plain-integer literal path and both halves of a `/` rational
 *         literal, so int64-vs-bignum classification happens in exactly one
 *         place. SW-155/SW-156. */
static Node* make_int_or_bignum_node(const char* digits, int len) {
    Node* n = make_node(N_NUMBER);
    if (!n) return NULL;
    if (len <= 0) { n->is_int = 1; n->ival = 0; n->numval = 0.0; return n; }
    errno = 0;
    char* endp = NULL;
    long long iv = strtoll(digits, &endp, 10);
    if (errno == 0 && endp && (endp - digits) == len) {
        n->is_int = 1;
        n->ival = (int64_t)iv;
        n->numval = (double)iv;
        return n;
    }
    /* Overflows int64 — carry the exact digit string; compile_expr_impl()
     * builds the runtime bignum from it rather than collapsing to a
     * precision-losing double. */
    n->is_bignum = 1;
    n->string_data = (char*)malloc((size_t)len + 1);
    if (!n->string_data) { free(n); return NULL; }
    memcpy(n->string_data, digits, (size_t)len);
    n->string_data[len] = 0;
    n->string_len = (size_t)len;
    n->numval = atof(digits); /* defensive best-effort only; unused once is_bignum is honored */
    return n;
}

/* A number token ends where an identifier would. */
static int vm_number_token_delimiter(char c) {
    return c == 0 || isspace((unsigned char)c) || c == '(' || c == ')' || c == '"' ||
           c == ';' || c == '\'' || c == '`' || c == ',' || c == '|';
}

/* An N_NUMBER leaf holding an inexact double. */
static Node* make_inexact_number_node(double v) {
    Node* n = make_node(N_NUMBER);
    if (!n) return NULL;
    n->numval = v;
    n->is_inexact = 1;
    return n;
}

/* The double an inexact canonical part (DECIMAL or INFNAN) spells. */
static double vm_numsyn_inexact_value(const eshkol_numsyn_part_t* p) {
    if (p->kind == ESHKOL_NUMSYN_INFNAN) {
        double v = p->text[1] == 'i' ? INFINITY : NAN;
        return p->text[0] == '-' ? -v : v;
    }
    return strtod(p->text, NULL);
}

/* Preserve numeric-token origin when lowering a literal to its constructor. */
static Node* make_numeric_literal_call(const char* head, Node* a, Node* b) {
    Node* call = make_node(N_LIST);
    Node* op = make_node(N_SYMBOL);
    if (!call || !op || !a || !b) {
        free_node(call); free_node(op); free_node(a); free_node(b);
        return NULL;
    }
    call->is_numeric_literal = 1;
    macro_node_set_symbol(op, head);
    add_child(call, op); add_child(call, a); add_child(call, b);
    return call;
}

/* Build the node for a number the shared recognizer accepted: an exact
 * integer (int64 or bignum), the (exact-rational n d) desugar, an inexact
 * double, or for a complex number the (make-rectangular x y) desugar with
 * inexact parts -- the same shapes the native parser produces. */
static Node* vm_number_node(const eshkol_numsyn_t* syn) {
    const eshkol_numsyn_part_t* p = &syn->part[0];
    if (syn->form == ESHKOL_NUMSYN_REAL) {
        if (p->kind == ESHKOL_NUMSYN_INTEGER)
            return make_int_or_bignum_node(p->text, (int)strlen(p->text));
        if (p->kind == ESHKOL_NUMSYN_RATIONAL) {
            const char* slash = strchr(p->text, '/');
            return make_numeric_literal_call("exact-rational",
                make_int_or_bignum_node(p->text, (int)(slash - p->text)),
                make_int_or_bignum_node(slash + 1, (int)strlen(slash + 1)));
        }
        return make_inexact_number_node(vm_numsyn_inexact_value(p));
    }
    {
        double x = vm_numsyn_inexact_value(&syn->part[0]);
        double y = vm_numsyn_inexact_value(&syn->part[1]);
        if (syn->form == ESHKOL_NUMSYN_POLAR) {
            double m = x, a = y;
            x = m * cos(a);
            y = m * sin(a);
        }
        return make_numeric_literal_call("make-rectangular",
                               make_inexact_number_node(x), make_inexact_number_node(y));
    }
}

/**
 * @brief Reads one LEAF datum from the compiler context's src_ptr cursor:
 *        string literals (via parse_string_literal(), including ~{...}
 *        interpolation), #t/#f, character literals, R7RS special floats
 *        (+nan.0/+inf.0/-inf.0), numbers (including rational literals like
 *        1/3 and scientific notation), `|…|` identifiers, and symbols.
 *
 * Nesting — a list, a vector literal, a quote/quasiquote/unquote(-splicing)
 * prefix — belongs to parse_datum_iterative(), which carries it on the
 * reader's own heap stack; this function never recurses into a sub-datum, so
 * its native frame count is independent of how deep the source nests.
 *
 * @return The parsed Node, or NULL at end of input / on a malformed leaf.
 */
static Node* parse_leaf_datum(void);

/* Algebraic-effect forms (ADR-0045). `define-effect`, `handle`,
 * `handle-shallow` and `declare-effects` are rewritten by the one lowering the
 * native compiler also uses (effect_syntax_core.h), once per complete
 * top-level datum, so every consumer of the reader sees ordinary Scheme.
 * Quoted data is left as written. */
#include "eshkol/frontend/effect_syntax_core.h"

static int g_vm_parse_depth = 0;

/* Lower the effect forms in one node, in place.  Returns the node that now
 * occupies that position: the same node, or the lowering's replacement. */
static Node* vm_effect_lower_here(Node* n) {
    for (;;) {
        if (!n || n->type != N_LIST || n->n_children == 0) return n;
        Node* head = n->children[0];
        if (head->type != N_SYMBOL) return n;
        if (eshkol_syntax_base_is(head->symbol, "quote") ||
            eshkol_syntax_base_is(head->symbol, "quasiquote"))
            return n;
        if (!eshkol_effect_keyword(head->symbol)) return n;
        eshkol_syn* syn = vm_macro_to_syn(n);
        if (!syn) { vm_compile_error("out of memory reading an effect form", head->symbol); return n; }
        if (eshkol_effect_form_of(syn) == ESHKOL_EFFECT_FORM_NONE) {
            eshkol_syn_free(syn);
            return n;
        }
        char message[256];
        eshkol_syn* lowered = eshkol_effect_lower(syn, message, sizeof(message));
        eshkol_syn_free(syn);
        if (!lowered) { vm_compile_error(message, head->symbol); return n; }
        Node* result = vm_macro_from_syn(lowered);
        eshkol_syn_free(lowered);
        if (!result) { vm_compile_error("out of memory lowering an effect form", NULL); return n; }
        free_node(n);
        n = result;   /* the replacement may itself begin with an effect form */
    }
}

/**
 * @brief Lowers every effect form in a complete top-level datum.
 *
 * The descent carries the positions still to visit on the heap, so a datum
 * nests as deeply as memory allows.  A position is a slot inside a parent's
 * children array; lowering writes only that slot and never moves the array,
 * so a queued slot stays the right place to write.  Quoted data is left as
 * written, which is also why the walk stops at a `quote`/`quasiquote` head.
 */
static Node* vm_effect_lower_tree(Node* n) {
    Node* root = vm_effect_lower_here(n);
    if (!root || root->type != N_LIST) return root;

    Node*** pending = NULL;
    size_t n_pending = 0, cap_pending = 0;
    Node** slot = NULL;
    Node* here = root;
    for (;;) {
        /* Quoted data is left exactly as written, so the walk does not enter
         * a `quote`/`quasiquote` form at all. */
        int quoted = here && here->type == N_LIST && here->n_children > 0 &&
                     here->children[0] && here->children[0]->type == N_SYMBOL &&
                     (eshkol_syntax_base_is(here->children[0]->symbol, "quote") ||
                      eshkol_syntax_base_is(here->children[0]->symbol, "quasiquote"));
        if (here && here->type == N_LIST && !quoted) {
            for (int i = 0; i < here->n_children; ++i) {
                if (n_pending == cap_pending) {
                    size_t next = cap_pending ? cap_pending * 2 : 32;
                    Node*** grown = (Node***)realloc(pending, next * sizeof(Node**));
                    if (!grown) {
                        vm_compile_error("out of memory reading a nested form",
                                         "the reader could not record how deep it is");
                        free(pending);
                        return root;
                    }
                    pending = grown;
                    cap_pending = next;
                }
                pending[n_pending++] = &here->children[i];
            }
        }
        if (n_pending == 0) break;
        slot = pending[--n_pending];
        *slot = vm_effect_lower_here(*slot);
        here = *slot;
    }
    free(pending);
    return root;
}

/**
 * @brief Reads one complete datum, carrying its nesting on the reader's own
 *        heap stack.
 *
 * The loop has two halves.  The first reads forward until a complete datum is
 * in hand: an opening `(` or `#(` pushes a container frame and the loop goes
 * round again; a reader prefix pushes a wrapper frame the same way; anything
 * else is a leaf, read by parse_leaf_datum() without recursion.  The second
 * half delivers that datum to the innermost frame — appending to a container
 * and resuming, or closing a prefix wrapper and delivering the wrapper in
 * turn, until a frame takes the value or the stack is empty and the value is
 * the answer.
 *
 * Native stack use is therefore constant in the nesting depth.  A datum nests
 * as deeply as memory allows; when memory runs out the reader says so, with
 * the ordinary diagnostic, and frees everything it had built.
 */
static Node* parse_datum_iterative(void) {
    VmReadStack st = { NULL, 0, 0 };
    Node* value = NULL;

    for (;;) {
        skip_ws();
        const char c = *src_ptr;

        if (!c) {
            if (st.n == 0) {   /* EOF between datums is normal */
                vm_read_stack_release(&st);
                return NULL;
            }
            if (st.frames[st.n - 1].kind == VM_READ_PREFIX)
                vm_compile_error("missing datum after reader prefix", NULL);
            else
                vm_compile_error("unterminated list or vector",
                                 "expected closing parenthesis");
            vm_read_stack_release(&st);
            return NULL;
        }

        if (c == '(') {
            src_ptr++;
            Node* list = make_node(N_LIST);
            if (!vm_read_push(&st, list, VM_READ_LIST)) {
                vm_compile_error("out of memory reading a list",
                                 "the reader could not record how deep it is");
                free_node(list);
                vm_read_stack_release(&st);
                return NULL;
            }
            continue;
        }

        if (c == '#' && src_ptr[1] == '(') {
            src_ptr += 2;
            Node* vec = vm_read_prefix_wrapper("vector", 0);
            if (vec) vec->is_vector = 1;   /* reader-origin marker; see the Node field note */
            if (!vm_read_push(&st, vec, VM_READ_LIST)) {
                vm_compile_error("out of memory reading a vector literal",
                                 "the reader could not record how deep it is");
                free_node(vec);
                vm_read_stack_release(&st);
                return NULL;
            }
            continue;
        }

        if (c == ')') {
            src_ptr++;
            if (st.n == 0) {
                /* A closing parenthesis with nothing open is not a datum; the
                 * caller reports it as an invalid or incomplete one. */
                vm_read_stack_release(&st);
                return NULL;
            }
            if (st.frames[st.n - 1].kind == VM_READ_PREFIX) {
                vm_compile_error("missing datum after reader prefix", NULL);
                vm_read_stack_release(&st);
                return NULL;
            }
            value = st.frames[--st.n].node;
        } else {
            const char* tag_name = NULL;
            int quote_sugar = 0;
            int consume = 1;
            if (c == '\'')                                  { tag_name = "quote"; quote_sugar = 1; }
            else if (c == '`')                              { tag_name = "quasiquote"; }
            else if (c == ',' && src_ptr[1] == '@')         { tag_name = "unquote-splicing"; consume = 2; }
            else if (c == ',')                              { tag_name = "unquote"; }

            if (tag_name) {
                src_ptr += consume;
                Node* wrapper = vm_read_prefix_wrapper(tag_name, quote_sugar);
                if (!vm_read_push(&st, wrapper, VM_READ_PREFIX)) {
                    vm_compile_error("out of memory reading a reader prefix",
                                     "the reader could not record how deep it is");
                    free_node(wrapper);
                    vm_read_stack_release(&st);
                    return NULL;
                }
                continue;
            }

            value = parse_leaf_datum();
            if (!value) {
                vm_read_stack_release(&st);
                return NULL;
            }
        }

        /* Deliver the completed datum inwards-out. */
        while (st.n > 0) {
            VmReadFrame* top = &st.frames[st.n - 1];
            const int before = top->node->n_children;
            add_child(top->node, value);
            if (top->node->n_children != before + 1) {
                vm_compile_error("unable to append parsed datum", "allocation failed");
                free_node(value);
                vm_read_stack_release(&st);
                return NULL;
            }
            if (top->kind == VM_READ_LIST) { value = NULL; break; }
            value = top->node;   /* the prefix wrapper is itself the datum now */
            st.n--;
        }

        if (st.n == 0 && value) {
            free(st.frames);
            return value;
        }
    }
}

/* EOF between complete datums is normal. Failure after a datum starts must
 * poison the entire compilation, rather than execute or emit a valid prefix. */
static Node* parse_sexp(void) {
    skip_ws();
    if (!*src_ptr) return NULL;
    g_vm_parse_depth++;
    Node* datum = parse_datum_iterative();
    g_vm_parse_depth--;
    if (!datum && !vm_compile_failed())
        vm_compile_error("invalid or incomplete Scheme datum", NULL);
    if (datum && g_vm_parse_depth == 0) datum = vm_effect_lower_tree(datum);
    return datum;
}

static Node* parse_leaf_datum(void) {
    skip_ws();
    if (!*src_ptr) return NULL;
    /* String literal */
    if (*src_ptr == '"') {
        return parse_string_literal();
    }
    if (*src_ptr == '#') {
        if (src_ptr[1] == 't' && (src_ptr[2] == 0 || isspace(src_ptr[2]) || src_ptr[2] == ')')) {
            src_ptr += 2; Node* n = make_node(N_BOOL); if (!n) return NULL; n->numval = 1; macro_node_set_symbol(n, "#t"); return n;
        }
        if (src_ptr[1] == 'f' && (src_ptr[2] == 0 || isspace(src_ptr[2]) || src_ptr[2] == ')')) {
            src_ptr += 2; Node* n = make_node(N_BOOL); if (!n) return NULL; n->numval = 0; macro_node_set_symbol(n, "#f"); return n;
        }
        /* Character literal: #\a, #\space, #\newline, #\tab. A
         * non-ASCII literal is one Unicode codepoint even when its UTF-8
         * spelling occupies multiple bytes in the source. */
        if (src_ptr[1] == '\\') {
            src_ptr += 2;
            int ch;
            uint32_t hex_scalar = 0;
            int hex_invalid = 0;
            /* R7RS #\x<hex scalar value>, by the rule both readers share. */
            size_t hex_bytes = eshkol_char_hex_literal(src_ptr, (size_t)-1,
                                                       &hex_scalar, &hex_invalid);
            if (hex_invalid) {
                vm_compile_error("character literal names no Unicode scalar value", NULL);
                return NULL;
            }
            if (hex_bytes) {
                ch = (int)hex_scalar; src_ptr += hex_bytes;
            } else if (strncmp(src_ptr, "space", 5) == 0 && (!src_ptr[5] || isspace(src_ptr[5]) || src_ptr[5] == ')')) {
                ch = ' '; src_ptr += 5;
            } else if (strncmp(src_ptr, "newline", 7) == 0 && (!src_ptr[7] || isspace(src_ptr[7]) || src_ptr[7] == ')')) {
                ch = '\n'; src_ptr += 7;
            } else if (strncmp(src_ptr, "tab", 3) == 0 && (!src_ptr[3] || isspace(src_ptr[3]) || src_ptr[3] == ')')) {
                ch = '\t'; src_ptr += 3;
            } else if (strncmp(src_ptr, "nul", 3) == 0 && (!src_ptr[3] || isspace(src_ptr[3]) || src_ptr[3] == ')')) {
                ch = 0; src_ptr += 3;
            } else {
                uint32_t scalar;
                size_t available = 0;
                while (available < 4 && src_ptr[available]) ++available;
                size_t char_bytes = eshkol_utf8_read_scalar(src_ptr, available, &scalar);
                if (!char_bytes) {
                    vm_compile_error("invalid UTF-8 character literal", NULL);
                    return NULL;
                }
                ch = (int)scalar;
                src_ptr += char_bytes;
            }
            Node* n = make_node(N_NUMBER); if (!n) return NULL;
            n->numval = ch;
            n->is_char = 1;   /* preserve char-ness through to codegen */
            return n;
        }
        /* `#(` opens a vector literal; the reader's own stack takes it
         * (see parse_datum_iterative), so no case for it is needed here. */
    }
    /* R7RS 7.1.1 numbers -- every real and complex spelling, with radix and
     * exactness prefixes -- decided by the recognizer every Eshkol reader
     * shares (inc/eshkol/core/number_syntax.h). A token it rejects is left
     * for the identifier and legacy paths below. */
    if (isdigit((unsigned char)*src_ptr) || *src_ptr == '+' || *src_ptr == '-' ||
        *src_ptr == '.' || *src_ptr == '#') {
        const char* end = src_ptr;
        while (!vm_number_token_delimiter(*end)) end++;
        if (end > src_ptr) {
            eshkol_numsyn_t syn;
            eshkol_numsyn_status_t st =
                eshkol_number_syntax_parse(src_ptr, (size_t)(end - src_ptr), 10, &syn);
            if (st == ESHKOL_NUMSYN_OK) {
                Node* n = vm_number_node(&syn);
                eshkol_number_syntax_free(&syn);
                src_ptr = end;
                return n;
            }
            if (st != ESHKOL_NUMSYN_NOT_A_NUMBER) {
                fprintf(stderr, "ERROR: invalid numeric literal %.*s: %s\n",
                        (int)(end - src_ptr), src_ptr, eshkol_number_syntax_status_message(st));
                src_ptr = end;
                return NULL;
            }
        }
    }
    /* R7RS special float literals: +nan.0, +inf.0, -inf.0 */
    if ((src_ptr[0] == '+' || src_ptr[0] == '-') &&
        (strncmp(src_ptr + 1, "nan.0", 5) == 0 || strncmp(src_ptr + 1, "inf.0", 5) == 0)) {
        double val;
        if (strncmp(src_ptr + 1, "nan.0", 5) == 0) val = NAN;
        else if (src_ptr[0] == '+') val = INFINITY;
        else val = -INFINITY;
        src_ptr += 6; /* skip +nan.0 / +inf.0 / -inf.0 */
        Node* n = make_node(N_NUMBER); if (!n) return NULL;
        n->numval = val;
        n->is_inexact = 1;
        return n;
    }
    /* Number (including rational literals like 1/3, and — SW-155/SW-156 —
     * bignum-magnitude integers/numerators/denominators beyond int64, e.g.
     * 123456789012345678901234567890 or 1/123456789012345678901234567890).
     * The token is captured into a growable buffer (append_char_buf), not a
     * fixed-size array: a fixed 64/32-byte cap silently truncated any digit
     * run past it and left the un-consumed tail digits in the source stream,
     * corrupting the next token — this now reads a literal of any length. */
    if (isdigit(*src_ptr) || (*src_ptr == '-' && isdigit(src_ptr[1]))) {
        int cap = 80, len = 0;
        char* buf = (char*)malloc(cap);
        if (!buf) return NULL;
        if (*src_ptr == '-') {
            if (append_char_buf(&buf, &len, &cap, *src_ptr) != 0) { free(buf); return NULL; }
            src_ptr++;
        }
        while (isdigit(*src_ptr) || *src_ptr == '.') {
            if (append_char_buf(&buf, &len, &cap, *src_ptr) != 0) { free(buf); return NULL; }
            src_ptr++;
        }
        /* Scientific notation: e.g. 1e-6, 2.5E+10 */
        if (*src_ptr == 'e' || *src_ptr == 'E') {
            if (append_char_buf(&buf, &len, &cap, *src_ptr) != 0) { free(buf); return NULL; }
            src_ptr++;
            if (*src_ptr == '+' || *src_ptr == '-') {
                if (append_char_buf(&buf, &len, &cap, *src_ptr) != 0) { free(buf); return NULL; }
                src_ptr++;
            }
            while (isdigit(*src_ptr)) {
                if (append_char_buf(&buf, &len, &cap, *src_ptr) != 0) { free(buf); return NULL; }
                src_ptr++;
            }
        }
        buf[len] = 0;

        /* Check for rational literal: digits/digits */
        if (*src_ptr == '/' && isdigit(src_ptr[1])) {
            char* num_text = buf; int num_len = len; /* ownership kept, freed below */
            src_ptr++; /* skip '/' */
            int den_cap = 80, den_len = 0;
            char* den_buf = (char*)malloc(den_cap);
            if (!den_buf) { free(num_text); return NULL; }
            while (isdigit(*src_ptr)) {
                if (append_char_buf(&den_buf, &den_len, &den_cap, *src_ptr) != 0) {
                    free(num_text); free(den_buf); return NULL;
                }
                src_ptr++;
            }
            den_buf[den_len] = 0;
            /* A zero denominator has no exact value: refuse the literal, as
             * the shared number grammar does, rather than read n/0 as n/1. */
            int den_all_zero = 1;
            for (int k = 0; k < den_len; k++) if (den_buf[k] != '0') { den_all_zero = 0; break; }
            if (den_len == 0 || den_all_zero) {
                char detail[96];
                snprintf(detail, sizeof(detail), "%.40s/%.40s", num_text, den_buf);
                free(num_text); free(den_buf);
                vm_compile_error("rational literal has a zero denominator", detail);
                return NULL;
            }

            /* Emit as (exact-rational num denom) — a list node. Each half is
             * independently classified int64-vs-bignum, so `1/1234...7890`
             * and `1234...7890/3` and `1234.../5678...` all read exactly. */
            Node* div_node = make_node(N_LIST); if (!div_node) { free(num_text); free(den_buf); return NULL; }
            Node* op = make_node(N_SYMBOL);
            if (!op) { free_node(div_node); free(num_text); free(den_buf); return NULL; }
            div_node->is_numeric_literal = 1;
            macro_node_set_symbol(op, "exact-rational");
            Node* n_node = make_int_or_bignum_node(num_text, num_len);
            Node* d_node = make_int_or_bignum_node(den_buf, den_len);
            free(num_text); free(den_buf);
            if (!n_node || !d_node) {
                free_node(div_node); free_node(n_node); free_node(d_node); return NULL;
            }
            add_child(div_node, op); add_child(div_node, n_node); add_child(div_node, d_node);
            return div_node;
        }

        /* Inexact syntax (a decimal point or exponent) must stay inexact even
         * when the value is integral (2.0, 1e3), so downstream codegen emits a
         * float rather than an exact int. Without this the VM collapsed 2.0 to
         * exact 2, and (/ 7 2.0) then produced the rational 7/2 instead of 3.5. */
        int inexact_syntax = 0;
        for (int k = 0; k < len; k++) if (buf[k] == '.' || buf[k] == 'e' || buf[k] == 'E') { inexact_syntax = 1; break; }
        if (!inexact_syntax) {
            /* Pure integer token: preserve the exact value — int64 when it
             * fits (avoiding the precision loss of a double, which made e.g.
             * 9223372036854775807 come out inexact on the VM path), else the
             * exact bignum (SW-155) rather than the inexact double the VM
             * used to fall back to above int64. */
            Node* n = make_int_or_bignum_node(buf, len);
            free(buf);
            return n;
        }
        Node* n = make_node(N_NUMBER);
        if (!n) { free(buf); return NULL; }
        n->numval = atof(buf);
        n->is_inexact = 1;
        free(buf);
        return n;
    }
    /* R7RS 7.1.1 production 2 — a vertical-line identifier:
     *   <identifier> -> <vertical line> <symbol element>* <vertical line>
     * One symbol, whatever it contains, so `|weird sym|` is a single symbol
     * whose name has a space rather than the two tokens a bar-unaware
     * tokenizer splits it into. Escapes accepted: \a \b \t \n \r \| \\ and
     * the inline hex escape \x<hex>;. `#!fold-case` deliberately does NOT
     * apply — the bars are a request for verbatim spelling.
     *
     * This is checked before the bare-symbol scan below, which would
     * otherwise swallow the opening bar as an ordinary name character. */
    if (*src_ptr == '|') {
        int pipe_cap = 64, pipe_len = 0;
        char* pipe_buf = (char*)malloc((size_t)pipe_cap);
        int closed = 0;
        const char* open_at = src_ptr;
        if (!pipe_buf) return NULL;
#define VM_PIPE_PUSH(byte) \
        do { if (append_char_buf(&pipe_buf, &pipe_len, &pipe_cap, (char)(byte)) != 0) \
                 { free(pipe_buf); return NULL; } } while (0)
        src_ptr++;  /* consume the opening '|' */
        while (*src_ptr) {
            if (*src_ptr == '|') { src_ptr++; closed = 1; break; }
            if (*src_ptr == '\\' && src_ptr[1]) {
                unsigned char esc = (unsigned char)src_ptr[1];
                if (esc == 'x' || esc == 'X') {
                    const char* scan = src_ptr + 2;
                    unsigned long cp = 0;
                    int digits = 0;
                    while (*scan && digits < 8) {
                        int d = eshkol_symbol_hex_value((unsigned char)*scan);
                        if (d < 0) break;
                        cp = (cp << 4) | (unsigned long)d;
                        scan++; digits++;
                    }
                    if (digits > 0 && *scan == ';') {
                        char utf8[4];
                        int n_bytes = eshkol_symbol_utf8_encode(cp, utf8);
                        if (n_bytes == 0) {
                            fprintf(stderr, "ERROR: hex escape \\x%lx; in |...| "
                                            "symbol is outside Unicode range\n", cp);
                            free(pipe_buf);
                            return NULL;
                        }
                        for (int b = 0; b < n_bytes; b++) VM_PIPE_PUSH(utf8[b]);
                        src_ptr = scan + 1;
                        continue;
                    }
                    fprintf(stderr, "ERROR: malformed hex escape in |...| symbol "
                                    "— expected \\x<hex digits>;\n");
                    free(pipe_buf);
                    return NULL;
                }
                int decoded = eshkol_symbol_escape_value(esc);
                if (decoded < 0) {
                    fprintf(stderr, "ERROR: unknown escape \\%c in |...| symbol — "
                                    "R7RS 7.1.1 allows \\a \\b \\t \\n \\r \\| \\\\ "
                                    "and \\x<hex>;\n", (char)esc);
                    free(pipe_buf);
                    return NULL;
                }
                VM_PIPE_PUSH(decoded);
                src_ptr += 2;
                continue;
            }
            VM_PIPE_PUSH(*src_ptr);
            src_ptr++;
        }
#undef VM_PIPE_PUSH
        if (!closed) {
            /* The VM tokenizer carries no line/column state, so quote the
             * offending text instead — enough to find the bar, and a clean
             * single failure rather than a cascade of bogus symbols. */
            char excerpt[41];
            int n_excerpt = 0;
            while (n_excerpt < 40 && open_at[n_excerpt] &&
                   open_at[n_excerpt] != '\n')
                { excerpt[n_excerpt] = open_at[n_excerpt]; n_excerpt++; }
            excerpt[n_excerpt] = 0;
            fprintf(stderr, "ERROR: unterminated |...| symbol near \"%s\"%s — no "
                            "closing vertical line before end of input\n",
                    excerpt, n_excerpt == 40 ? "..." : "");
            free(pipe_buf);
            return NULL;
        }
        pipe_buf[pipe_len] = 0;
        if (eshkol_syntax_source_name_reserved(pipe_buf, pipe_len)) {
            free(pipe_buf);
            vm_compile_error("reserved syntax identifier", NULL);
            return NULL;
        }
        Node* pipe_node = make_node(N_SYMBOL);
        if (!pipe_node || macro_node_set_symbol_n(pipe_node, pipe_buf, (size_t)pipe_len) != 0) {
            free(pipe_buf);
            free_node(pipe_node);
            return NULL;
        }
        free(pipe_buf);
        /* |.| is the ordinary symbol named ".", never the R7RS 7.1.2 dotted-
         * pair delimiter -- the bars request a verbatim spelling. Tag it so
         * compile_quote()'s dot check (which only sees the spelled name by
         * the time it runs) does not fold `(a |.| b)` into `(a . b)`. */
        pipe_node->is_verbatim = 1;
        return pipe_node;
    }

    /* Symbol: an identifier of any length. */
    const char* sym_start = src_ptr;
    while (*src_ptr && !isspace((unsigned char)*src_ptr) && *src_ptr != '(' &&
           *src_ptr != ')' && *src_ptr != '"')
        src_ptr++;
    size_t sym_len = (size_t)(src_ptr - sym_start);
    Node* n = make_node(N_SYMBOL);
    if (!n || macro_node_set_symbol_n(n, sym_start, sym_len) != 0) { free_node(n); return NULL; }
    if (g_compiler_ctx.fold_case_symbols) {
        for (size_t j = 0; j < sym_len; j++)
            n->symbol[j] = (char)tolower((unsigned char)n->symbol[j]);
    }
    if (eshkol_syntax_source_name_reserved(n->symbol, sym_len)) {
        free_node(n);
        vm_compile_error("reserved syntax identifier", NULL);
        return NULL;
    }
    return n;
}

/**
 * @brief Frees an AST Node and every node below it.
 *
 * The walk carries its own pending set on the heap, so releasing a tree
 * nests as deeply as memory allows: a million-level datum is freed on a
 * constant number of native frames.  The pending set grows by doubling; if
 * it cannot grow, the remaining children of the node in hand are released
 * one level at a time by re-entering this function on each of them, which
 * costs one frame per level only in that already-out-of-memory case.
 */
static void free_node(Node* n) {
    if (!n) return;
    Node** pending = NULL;
    size_t n_pending = 0, cap_pending = 0;
    Node* current = n;
    for (;;) {
        if (current) {
            for (int i = 0; i < current->n_children; i++) {
                Node* child = current->children[i];
                if (!child) continue;
                if (n_pending == cap_pending) {
                    size_t next = cap_pending ? cap_pending * 2 : 16;
                    Node** grown = (Node**)realloc(pending, next * sizeof(Node*));
                    if (!grown) {
                        /* Out of memory while releasing memory: finish this
                         * subtree the only way left, one frame per level. */
                        for (int j = i; j < current->n_children; j++)
                            free_node(current->children[j]);
                        break;
                    }
                    pending = grown;
                    cap_pending = next;
                }
                pending[n_pending++] = child;
            }
            free(current->children);
            free(current->string_data);
            macro_node_free_symbol(current);
            free(current);
        }
        if (n_pending == 0) break;
        current = pending[--n_pending];
    }
    free(pending);
}

/*******************************************************************************
 * Compiler: AST → Bytecode
 ******************************************************************************/

#ifndef MAX_CODE
#define MAX_CODE 32768
#endif
#define MAX_LOCALS 512
#define MAX_FUNCS 64

typedef struct {
    char* name;   /* heap-allocated via strdup() */
    int slot;
    int depth;
    int boxed;    /* 1 = variable is heap-boxed (stored in 1-element vector) */
    unsigned serial; /* creation order among all bindings (g_vm_binding_serial) */
    uint32_t coverage_binding_id; /* exact exported origin; zero for user locals */
    int compiler_temporary; /* stack accounting only; never a source binding */
    /* 1 when the body prepass reserved this location for an internal
     * definition in the scope it records; only such a location is the one an
     * internal `define` in that scope stores into. */
    int predeclared_definition;
    int iteration_binding; /* a `do` variable: rebound to a fresh location on
                            * every iteration, so a closure captures its
                            * current value (or box), never the slot itself */
} Local;

typedef struct {
    char* name;   /* heap-allocated via strdup() */
    int enclosing_slot;  /* slot or upvalue index in the enclosing scope */
    int index;           /* upvalue index in this closure */
    int is_local;        /* 1 = enclosing_slot is a local, 0 = it's an upvalue */
    int boxed;           /* 1 = the captured variable is heap-boxed */
} Upvalue;

typedef struct {
    char* name;   /* heap-allocated via strdup() */
    int n_params;
    int n_locals;
    int n_upvalues;
    int code_offset;
    int code_len;
} ChunkEntry;

#define CHUNK_INIT_CODE 256
#define CHUNK_INIT_CONSTS 64
#define CHUNK_INIT_LOCALS 32
#define CHUNK_INIT_ENTRIES 8
#define CHUNK_INIT_UPVALUES 16

typedef struct FuncChunk {
    int binding_env_id;
    Instr* code;         int code_len;     int code_cap;
    Value* constants;    int n_constants;  int const_cap;
    Local* locals;       int n_locals;     int local_cap;
    /* Scope exit rewinds n_locals. A retired slot still owns its name
     * until reuse or teardown, including during nested compilation. */
    int initialized_locals;
    ChunkEntry* entries; int n_entries;    int entry_cap;
    Upvalue* upvalues;
    int n_upvalues;
    int upvalue_cap;
    int scope_depth;
    int scope_stack_base[64]; /* stack depth at scope entry, for cleanup on exit */
    struct FuncChunk* enclosing;
    int param_count;
    int stack_depth;  /* compile-time stack depth (values above fp) */
    int tail_cleanup; /* active local slots to discard on a tail transfer */
    const char* function_name; /* top-level define name, when applicable */
    int guard_self_tail_only;  /* guarded body permits only direct self TCO */
    int guard_pop_on_self_tail; /* collapsible guards to retire before TCO */
} FuncChunk;

static int g_vm_binding_env_serial = 0;

/** @brief Zero-initialize a stack-allocated FuncChunk and allocate its
 *         dynamic code/constants/locals/entries arrays at their initial
 *         capacities (CHUNK_INIT_*). On partial allocation failure, frees
 *         whatever succeeded and returns -1.
 * @return 0 on success, -1 on allocation failure.
 */
static int chunk_init_arrays(FuncChunk* c) {
    memset(c, 0, sizeof(FuncChunk));
    c->binding_env_id = ++g_vm_binding_env_serial;
    c->code_cap = CHUNK_INIT_CODE;
    c->code = (Instr*)calloc(c->code_cap, sizeof(Instr));
    c->const_cap = CHUNK_INIT_CONSTS;
    c->constants = (Value*)calloc(c->const_cap, sizeof(Value));
    c->local_cap = CHUNK_INIT_LOCALS;
    c->locals = (Local*)calloc(c->local_cap, sizeof(Local));
    c->entry_cap = CHUNK_INIT_ENTRIES;
    c->entries = (ChunkEntry*)calloc(c->entry_cap, sizeof(ChunkEntry));
    c->upvalue_cap = CHUNK_INIT_UPVALUES;
    c->upvalues = (Upvalue*)calloc(c->upvalue_cap, sizeof(Upvalue));
    if (!c->code || !c->constants || !c->locals || !c->entries || !c->upvalues) {
        free(c->code); free(c->constants); free(c->locals); free(c->entries);
        free(c->upvalues);
        c->code = NULL; c->constants = NULL; c->locals = NULL; c->entries = NULL;
        c->upvalues = NULL;
        fprintf(stderr, "ERROR: cannot allocate FuncChunk arrays\n");
        return -1;
    }
    return 0;
}

static void chunk_discard_locals(FuncChunk* c, int keep) {
    while (c->initialized_locals > keep)
        free(c->locals[--c->initialized_locals].name);
    c->n_locals = keep;
}

/** @brief Free a FuncChunk's dynamic arrays and every strdup'd name they
 *         hold (locals, entries, upvalues), for a stack-allocated
 *         FuncChunk previously set up by chunk_init_arrays(). */
static void chunk_free_arrays(FuncChunk* c) {
    if (!c) return;
    chunk_discard_locals(c, 0);
    for (int i = 0; i < c->n_entries; i++) free(c->entries[i].name);
    for (int i = 0; i < c->n_upvalues; i++) free(c->upvalues[i].name);
    free(c->code); free(c->constants); free(c->locals); free(c->entries);
    free(c->upvalues);
    c->code = NULL; c->constants = NULL; c->locals = NULL; c->entries = NULL;
    c->upvalues = NULL;
}

/** @brief Grow the compiler's free-variable table to hold @p needed entries.
 *         Capture count is a property of the source closure, not a fixed
 *         compiler profile limit. The bytecode encoding validates the final
 *         count at emission time. */
static int chunk_ensure_upvalue_cap(FuncChunk* c, int needed) {
    if (needed <= c->upvalue_cap) return 1;
    int new_cap = c->upvalue_cap > 0 ? c->upvalue_cap : CHUNK_INIT_UPVALUES;
    while (new_cap < needed) {
        if (new_cap > 32767) {
            new_cap = needed;
            break;
        }
        new_cap *= 2;
    }
    Upvalue* grown = (Upvalue*)realloc(c->upvalues,
                                       (size_t)new_cap * sizeof(Upvalue));
    if (!grown) {
        fprintf(stderr, "ERROR: closure capture table allocation failed\n");
        return 0;
    }
    memset(grown + c->upvalue_cap, 0,
           (size_t)(new_cap - c->upvalue_cap) * sizeof(Upvalue));
    c->upvalues = grown;
    c->upvalue_cap = new_cap;
    return 1;
}

/** @brief Check whether Node @p n is a symbol equal to string @p s. */
/* Keyword grammar recognises a spelling: an identifier a macro template
 * introduced carries a syntax color (ADR-0026) and still names the keyword. */
static int is_sym(Node* n, const char* s) {
    return n && n->type == N_SYMBOL && eshkol_syntax_base_is(n->symbol, s);
}

/** @brief Grow chunk @p c's code array (doubling) until it can hold
 *         @p needed more instructions.
 * @return 1 when the capacity is available. On allocation failure the
 *         compilation is marked failed, the array is left unchanged and 0
 *         is returned, so no caller writes past the current capacity. */
static int chunk_ensure_code_cap(FuncChunk* c, int needed) {
    while (c->code_len + needed > c->code_cap) {
        int new_cap = c->code_cap * 2;
        Instr* new_code = (Instr*)realloc(c->code, new_cap * sizeof(Instr));
        if (!new_code) {
            vm_compile_error("bytecode allocation failed", NULL);
            return 0;
        }
        c->code = new_code;
        c->code_cap = new_cap;
    }
    return 1;
}

/** @brief Append one bytecode instruction (@p op, @p operand) to chunk
 *         @p c, growing the code array as needed. When the array cannot
 *         grow, nothing is appended and code_len is unchanged. */
static void chunk_emit(FuncChunk* c, uint8_t op, int32_t operand) {
    if (!chunk_ensure_code_cap(c, 1)) return;
    c->code[c->code_len++] = (Instr){op, operand};
}

/** @brief Emit a closure creation with a lossless capture count.
 *
 * Counts through 255 and constant indices through 65535 retain the compact
 * legacy instruction. Larger counts or constant indices use
 * the version-2 pair OP_CLOSURE_LONG/OP_CLOSURE_COUNT; the second word is an
 * ordinary signed operand and is therefore not subject to bit-field wrapping.
 */
static void chunk_emit_closure(FuncChunk* c, int32_t const_idx, int n_upvalues) {
    if (n_upvalues <= 255 && const_idx >= 0 && const_idx <= 0xFFFF) {
        chunk_emit(c, OP_CLOSURE, const_idx | (n_upvalues << 16));
    } else {
        chunk_emit(c, OP_CLOSURE_LONG, const_idx);
        chunk_emit(c, OP_CLOSURE_COUNT, n_upvalues);
    }
}

static int vm_closure_const_index(Instr instr) {
    return instr.op == OP_CLOSURE_LONG ? instr.operand : (instr.operand & 0xFFFF);
}

static void vm_remap_closure_constant(Instr* instr, const int* const_map) {
    if (!instr || !const_map) return;
    if (instr->op == OP_CLOSURE_LONG) {
        instr->operand = const_map[instr->operand];
    } else if (instr->op == OP_CLOSURE) {
        int n_upvalues = (instr->operand >> 16) & 0xFF;
        instr->operand = const_map[instr->operand & 0xFFFF] | (n_upvalues << 16);
    }
}

static int* vm_alloc_const_map(int n_constants) {
    size_t count = n_constants > 0 ? (size_t)n_constants : 1u;
    return (int*)calloc(count, sizeof(int));
}

/** @brief Copy an already-constructed instruction @p fi directly into
 *         chunk @p c (used when inlining another function's compiled
 *         code). */
static void chunk_emit_instr(FuncChunk* c, Instr fi) {
    if (!chunk_ensure_code_cap(c, 1)) return;
    c->code[c->code_len++] = fi;
}


/**
 * @brief Append a value to chunk @p c's constant pool. Deliberately does
 *        not deduplicate: function PC placeholders get patched in place
 *        after creation, which would corrupt any literal constant that
 *        happened to match the placeholder's value.
 * @return The new constant's index, or -1 if reallocation fails.
 */
static int chunk_add_const(FuncChunk* c, Value v) {
    if (c->n_constants >= c->const_cap) {
        int new_cap = c->const_cap * 2;
        Value* new_consts = (Value*)realloc(c->constants, new_cap * sizeof(Value));
        if (!new_consts) { fprintf(stderr, "ERROR: constant pool realloc failed\n"); return -1; }
        c->constants = new_consts;
        c->const_cap = new_cap;
    }
    c->constants[c->n_constants] = v;
    return c->n_constants++;
}

/** @brief Emit an OP_NOP placeholder instruction to be patch()ed once its
 *         real target is known.
 * @return The code index of the placeholder slot.
 */
static int placeholder(FuncChunk* c) {
    int slot = c->code_len;
    chunk_emit(c, OP_NOP, 0);
    return slot;
}

/** @brief Overwrite the instruction at @p slot with (@p op, @p target).
 *         A slot that was never emitted (its emission failed to allocate)
 *         is left alone. */
static void patch(FuncChunk* c, int slot, uint8_t op, int32_t target) {
    if (slot < 0 || slot >= c->code_len) return;
    c->code[slot] = (Instr){op, target};
}

/** @brief Look up a local variable by name in the innermost-to-outermost
 *         scope of chunk @p c.
 * @return The local's stack slot, or -1 if not found in this chunk.
 */
static int resolve_local(FuncChunk* c, const char* name) {
    for (int i = c->n_locals - 1; i >= 0; i--) {
        if (!c->locals[i].compiler_temporary && strcmp(c->locals[i].name, name) == 0) return c->locals[i].slot;
    }
    return -1;
}

/** @brief Register a new local variable named @p name (strdup'd) in chunk
 *         @p c at the current scope depth, growing the locals array as
 *         needed.
 * @return The assigned slot index, or -1 on allocation failure.
 */
static int add_local(FuncChunk* c, const char* name) {
    if (c->n_locals >= c->local_cap) {
        int new_cap = c->local_cap * 2;
        Local* new_locals = (Local*)realloc(c->locals, new_cap * sizeof(Local));
        if (!new_locals) { fprintf(stderr, "ERROR: local variable realloc failed\n"); return -1; }
        c->locals = new_locals;
        c->local_cap = new_cap;
    }
    int slot = c->n_locals;
    char* copy = strdup(name);
    if (!copy) {
        vm_compile_error("cannot allocate local name", name);
        return -1;
    }
    if (slot < c->initialized_locals) free(c->locals[slot].name);
    else c->initialized_locals = slot + 1;
    c->locals[slot].name = copy;
    c->locals[c->n_locals].slot = slot;
    c->locals[c->n_locals].depth = c->scope_depth;
    c->locals[c->n_locals].boxed = 0;
    c->locals[c->n_locals].serial = ++g_vm_binding_serial;
    c->locals[c->n_locals].coverage_binding_id = 0;
    c->locals[c->n_locals].compiler_temporary = 0;
    c->locals[c->n_locals].predeclared_definition = 0;
    c->locals[c->n_locals].iteration_binding = 0;
    c->n_locals++;
    return slot;
}

/* Compiler bookkeeping slots must never shadow legal Scheme identifiers. */
static int add_temporary_local(FuncChunk* c, const char* label) {
    int slot = add_local(c, label);
    if (slot >= 0) c->locals[slot].compiler_temporary = 1;
    return slot;
}

static int add_operand_local(FuncChunk* c) {
    return add_temporary_local(c, "__operand__");
}

/**
 * @brief Register a compiled function's metadata (name, param/local/upvalue
 *        counts, and its [code_offset, code_offset+code_len) span within
 *        the chunk's shared code array) in @p c's entry table, growing it
 *        as needed. Validates argument ranges (fixed or variadic arity, signed
 *        resource-domain upvalues,
 *        non-empty name, valid offset/length) before recording.
 *
 * The table is a name-to-definition INDEX (it backs --require-vm-entry and the
 * ESKB named-function section), so a name may appear at most once. R7RS 5.3.1
 * makes a later top-level define of an existing name an assignment to the same
 * binding, so when the same name is registered twice the later registration
 * REPLACES the earlier: the index has to name the definition that is in effect,
 * exactly as the binding does.
 *
 * Appending instead produced two same-named entries. The writer accepted them
 * and eskb_write_file_with_functions() emitted both, but eskb_load_file()
 * rejects a module with duplicate function names outright, so any program with
 * a redefined top-level procedure serialized to bytecode that would not load:
 * "ERROR: invalid ESKB payload". Executable code is unaffected either way --
 * the named entries are slices of the "main" function, which carries the whole
 * chunk, so replacing an entry drops an index row and no instructions.
 *
 * @return 0 on success, -1 on invalid arguments or allocation failure.
 */
static int chunk_add_entry(FuncChunk* c, const char* name, int n_params,
                           int n_locals, int n_upvalues, int code_offset,
                           int code_len) {
    if (!c || !name || !name[0] || code_offset < 0 || code_len <= 0) return -1;
    if (n_params != VM_FUNC_ARITY_VARIADIC &&
        (n_params < 0 || n_params > VM_FUNC_ARITY_MAX)) return -1;
    if (n_locals < 0 || n_upvalues < 0) return -1;
    for (int i = 0; i < c->n_entries; i++) {
        if (c->entries[i].name && strcmp(c->entries[i].name, name) == 0) {
            c->entries[i].n_params = n_params;
            c->entries[i].n_locals = n_locals;
            c->entries[i].n_upvalues = n_upvalues;
            c->entries[i].code_offset = code_offset;
            c->entries[i].code_len = code_len;
            return 0;
        }
    }
    if (c->n_entries >= c->entry_cap) {
        int new_cap = c->entry_cap * 2;
        ChunkEntry* new_entries =
            (ChunkEntry*)realloc(c->entries, new_cap * sizeof(ChunkEntry));
        if (!new_entries) {
            fprintf(stderr, "ERROR: entry table realloc failed\n");
            return -1;
        }
        memset(new_entries + c->entry_cap, 0,
               (size_t)(new_cap - c->entry_cap) * sizeof(ChunkEntry));
        c->entries = new_entries;
        c->entry_cap = new_cap;
    }
    ChunkEntry* entry = &c->entries[c->n_entries];
    memset(entry, 0, sizeof(*entry));
    entry->name = strdup(name);
    if (!entry->name) return -1;
    entry->n_params = n_params;
    entry->n_locals = n_locals;
    entry->n_upvalues = n_upvalues;
    entry->code_offset = code_offset;
    entry->code_len = code_len;
    c->n_entries++;
    return 0;
}

static void compile_expr(FuncChunk* c, Node* node, int tail_position);

/** @brief Scan an AST subtree for a `(set! name ...)` reference to
 *         @p name. */
/* The binding scanners below walk a form with native recursion.  A form can
 * be nested as deeply as the reader could read it, so each one asks for stack
 * headroom on entry and poisons the compilation rather than descending past
 * its bound.  The answer it then returns is the conservative one; no program
 * is produced from a poisoned compilation, so it is never acted on. */
#define VM_SCAN_GUARD(conservative_answer)                                   \
    do {                                                                     \
        if (!eshkol_stack_headroom_ok()) {                                   \
            char vm_scan_message[320];                                       \
            eshkol_reader_depth_message("scanning a nested form's bindings", \
                                        eshkol_reader_max_pass_depth(),      \
                                        vm_scan_message,                     \
                                        sizeof(vm_scan_message));            \
            vm_compile_error("form nesting too deep to scan",                \
                             vm_scan_message);                              \
            return (conservative_answer);                                    \
        }                                                                    \
    } while (0)

static int scan_for_reference_scoped(Node* node, const char* name, int shadowed);

static int scan_for_set_scoped(Node* node, const char* name, int shadowed) {
    VM_SCAN_GUARD(1);
    if (!node) return 0;
    if (node->type == N_LIST && node->n_children >= 3) {
        Node* head = node->children[0];
        if (head->type == N_SYMBOL && eshkol_syntax_base_is(head->symbol, "set!")
            && node->children[1]->type == N_SYMBOL
            && !shadowed && strcmp(node->children[1]->symbol, name) == 0)
            return 1;
    }
    if (node->type == N_LIST) {
        Node* head = node->n_children ? node->children[0] : NULL;
        if (head && head->type == N_SYMBOL && eshkol_syntax_base_is(head->symbol, "lambda")
            && node->n_children >= 3 && node->children[1]->type == N_LIST) {
            int inner_shadowed = shadowed;
            for (int i = 0; i < node->children[1]->n_children; i++)
                if (node->children[1]->children[i]->type == N_SYMBOL &&
                    strcmp(node->children[1]->children[i]->symbol, name) == 0)
                    inner_shadowed = 1;
            for (int i = 2; i < node->n_children; i++)
                if (scan_for_set_scoped(node->children[i], name, inner_shadowed)) return 1;
            return 0;
        }
        if (head && head->type == N_SYMBOL && eshkol_syntax_base_is(head->symbol, "define")
            && node->n_children >= 3 && node->children[1]->type == N_LIST) {
            Node* sig = node->children[1];
            int inner_shadowed = shadowed;
            for (int i = 0; i < sig->n_children; i++)
                if (sig->children[i]->type == N_SYMBOL &&
                    strcmp(sig->children[i]->symbol, name) == 0)
                    inner_shadowed = 1;
            for (int i = 2; i < node->n_children; i++)
                if (scan_for_set_scoped(node->children[i], name, inner_shadowed)) return 1;
            return 0;
        }
        if (head && head->type == N_SYMBOL && eshkol_syntax_base_is(head->symbol, "let")
            && node->n_children >= 4 && node->children[1]->type == N_SYMBOL
            && node->children[2]->type == N_LIST) {
            Node* bindings = node->children[2];
            int body_shadowed = shadowed || strcmp(node->children[1]->symbol, name) == 0;
            for (int i = 0; i < bindings->n_children; i++) {
                Node* b = bindings->children[i];
                if (b->type != N_LIST || b->n_children < 1) continue;
                if (b->n_children >= 2 &&
                    scan_for_set_scoped(b->children[1], name, shadowed)) return 1;
                if (b->children[0]->type == N_SYMBOL &&
                    strcmp(b->children[0]->symbol, name) == 0) body_shadowed = 1;
            }
            for (int i = 3; i < node->n_children; i++)
                if (scan_for_set_scoped(node->children[i], name, body_shadowed)) return 1;
            return 0;
        }
        if (head && head->type == N_SYMBOL &&
            (eshkol_syntax_base_is(head->symbol, "let") || eshkol_syntax_base_is(head->symbol, "let*") ||
             eshkol_syntax_base_is(head->symbol, "letrec") || eshkol_syntax_base_is(head->symbol, "letrec*")) &&
            node->n_children >= 3 && node->children[1]->type == N_LIST) {
            Node* bindings = node->children[1];
            int body_shadowed = shadowed;
            for (int i = 0; i < bindings->n_children; i++) {
                Node* b = bindings->children[i];
                if (b->type != N_LIST || b->n_children < 1) continue;
                int value_shadowed = (eshkol_syntax_base_is(head->symbol, "letrec") ||
                                      eshkol_syntax_base_is(head->symbol, "letrec*"))
                    ? body_shadowed : shadowed;
                if (b->n_children >= 2 &&
                    scan_for_set_scoped(b->children[1], name, value_shadowed)) return 1;
                if (b->children[0]->type == N_SYMBOL &&
                    strcmp(b->children[0]->symbol, name) == 0) body_shadowed = 1;
            }
            for (int i = 2; i < node->n_children; i++)
                if (scan_for_set_scoped(node->children[i], name, body_shadowed)) return 1;
            return 0;
        }
        if (head && head->type == N_SYMBOL && eshkol_syntax_base_is(head->symbol, "guard") &&
            node->n_children >= 3) {
            int handler_shadowed = shadowed;
            Node* spec = node->children[1];
            if (spec && spec->type == N_LIST && spec->n_children > 0 &&
                spec->children[0]->type == N_SYMBOL &&
                strcmp(spec->children[0]->symbol, name) == 0) handler_shadowed = 1;
            if (spec && scan_for_set_scoped(spec, name, handler_shadowed)) return 1;
            for (int i = 2; i < node->n_children; i++)
                if (scan_for_set_scoped(node->children[i], name, shadowed)) return 1;
            return 0;
        }
        if (head && head->type == N_SYMBOL &&
            (eshkol_syntax_base_is(head->symbol, "let-values") ||
             eshkol_syntax_base_is(head->symbol, "let*-values")) &&
            node->n_children >= 3 && node->children[1]->type == N_LIST) {
            int current_shadowed = shadowed;
            for (int i = 0; i < node->children[1]->n_children; i++) {
                Node* b = node->children[1]->children[i];
                if (b->type == N_LIST && b->n_children >= 2 &&
                    scan_for_set_scoped(b->children[1], name, current_shadowed)) return 1;
                if (eshkol_syntax_base_is(head->symbol, "let*-values") &&
                    b->type == N_LIST && b->n_children >= 1 && b->children[0]->type == N_LIST) {
                    for (int j = 0; j < b->children[0]->n_children; j++)
                        if (b->children[0]->children[j]->type == N_SYMBOL &&
                            strcmp(b->children[0]->children[j]->symbol, name) == 0) current_shadowed = 1;
                }
            }
            int body_shadowed = current_shadowed;
            if (eshkol_syntax_base_is(head->symbol, "let-values")) {
                for (int i = 0; i < node->children[1]->n_children; i++) {
                    Node* b = node->children[1]->children[i];
                    if (b->type == N_LIST && b->n_children >= 1 && b->children[0]->type == N_LIST)
                        for (int j = 0; j < b->children[0]->n_children; j++)
                            if (b->children[0]->children[j]->type == N_SYMBOL &&
                                strcmp(b->children[0]->children[j]->symbol, name) == 0) body_shadowed = 1;
                }
            }
            for (int i = 2; i < node->n_children; i++)
                if (scan_for_set_scoped(node->children[i], name, body_shadowed)) return 1;
            return 0;
        }
        if (head && head->type == N_SYMBOL && !shadowed &&
            vm_head_is_active_macro(head) &&
            scan_for_reference_scoped(node, name, shadowed)) {
            return 1;
        }
        for (int i = 0; i < node->n_children; i++)
            if (scan_for_set_scoped(node->children[i], name, shadowed)) return 1;
    }
    return 0;
}

/**
 * @brief Whether a form contains a `set!` anywhere below it.
 *
 * A pure structural question with no scope state, so it is asked with an
 * explicit pending set rather than native recursion: this runs over whole
 * top-level forms, quoted data included, and a datum nests as deeply as the
 * reader could read it. If the pending set cannot grow, the answer is the
 * conservative yes — the caller boxes a binding it might not have needed to,
 * which is always safe.
 */
static int node_contains_set(Node* node) {
    if (!node || node->type != N_LIST) return 0;
    Node** pending = NULL;
    size_t n_pending = 0, cap_pending = 0;
    int answer = 0;
    Node* here = node;
    for (;;) {
        if (here && here->type == N_LIST) {
            if (here->n_children >= 1 && here->children[0] &&
                here->children[0]->type == N_SYMBOL &&
                eshkol_syntax_base_is(here->children[0]->symbol, "set!")) {
                answer = 1;
                break;
            }
            for (int i = 0; i < here->n_children; ++i) {
                Node* child = here->children[i];
                if (!child || child->type != N_LIST) continue;
                if (n_pending == cap_pending) {
                    size_t next = cap_pending ? cap_pending * 2 : 32;
                    Node** grown = (Node**)realloc(pending, next * sizeof(Node*));
                    if (!grown) { answer = 1; goto done; }
                    pending = grown;
                    cap_pending = next;
                }
                pending[n_pending++] = child;
            }
        }
        if (n_pending == 0) break;
        here = pending[--n_pending];
    }
done:
    free(pending);
    return answer;
}

static int scan_for_set(Node* node, const char* name) {
    return scan_for_set_scoped(node, name, 0);
}

/* A mutated local only needs a heap cell when a closure or a continuation can
 * observe its location after the current control frame is copied.  Plain
 * mutation remains a direct stack-slot store; this is the VM counterpart of
 * native assignment conversion's alloca fast path and keeps hot loops flat. */
static int scan_for_callcc(Node* node) {
    VM_SCAN_GUARD(1);
    if (!node) return 0;
    if (node->type != N_LIST) return 0;
    if (node->n_children > 0 && node->children[0]->type == N_SYMBOL &&
        eshkol_syntax_base_is(node->children[0]->symbol, "quote"))
        return 0;
    if (node->n_children > 0 && node->children[0]->type == N_SYMBOL &&
        (eshkol_syntax_base_is(node->children[0]->symbol, "call/cc") ||
         eshkol_syntax_base_is(node->children[0]->symbol, "call-with-current-continuation")))
        return 1;
    for (int i = 0; i < node->n_children; i++)
        if (scan_for_callcc(node->children[i])) return 1;
    return 0;
}

/* Conservative closure presence test for local escape pruning.  The precise
 * capture walk is intentionally not used for the storage-class fast path:
 * an internal define or a nested binder may relay a location through more
 * than one lowered scope. Seeing any closure constructor keeps the local in a
 * shared cell; the no-closure case is the performance case we can prove. */
static int scan_for_reference_scoped(Node* node, const char* name, int shadowed) {
    VM_SCAN_GUARD(1);
    if (!node) return 0;
    if (node->type == N_SYMBOL)
        return !shadowed && strcmp(node->symbol, name) == 0;
    if (node->type != N_LIST) return 0;
    if (node->n_children > 0 && node->children[0]->type == N_SYMBOL &&
        eshkol_syntax_base_is(node->children[0]->symbol, "quote")) return 0;

    Node* head = node->n_children ? node->children[0] : NULL;
    if (head && head->type == N_SYMBOL && eshkol_syntax_base_is(head->symbol, "lambda") &&
        node->n_children >= 3 && node->children[1]->type == N_LIST) {
        int inner = shadowed;
        for (int i = 0; i < node->children[1]->n_children; i++)
            if (node->children[1]->children[i]->type == N_SYMBOL &&
                strcmp(node->children[1]->children[i]->symbol, name) == 0) inner = 1;
        for (int i = 2; i < node->n_children; i++)
            if (scan_for_reference_scoped(node->children[i], name, inner)) return 1;
        return 0;
    }
    if (head && head->type == N_SYMBOL && eshkol_syntax_base_is(head->symbol, "define") &&
        node->n_children >= 3) {
        int inner = shadowed;
        if (node->children[1]->type == N_SYMBOL &&
            strcmp(node->children[1]->symbol, name) == 0) inner = 1;
        if (node->children[1]->type == N_LIST) {
            for (int i = 1; i < node->children[1]->n_children; i++)
                if (node->children[1]->children[i]->type == N_SYMBOL &&
                    strcmp(node->children[1]->children[i]->symbol, name) == 0) inner = 1;
        }
        for (int i = 2; i < node->n_children; i++)
            if (scan_for_reference_scoped(node->children[i], name, inner)) return 1;
        return 0;
    }
    if (head && head->type == N_SYMBOL && eshkol_syntax_base_is(head->symbol, "let") &&
        node->n_children >= 4 && node->children[1]->type == N_SYMBOL &&
        node->children[2]->type == N_LIST) {
        int body_inner = shadowed || strcmp(node->children[1]->symbol, name) == 0;
        for (int i = 0; i < node->children[2]->n_children; i++) {
            Node* b = node->children[2]->children[i];
            if (b->type == N_LIST && b->n_children >= 2 &&
                scan_for_reference_scoped(b->children[1], name, shadowed)) return 1;
            if (b->type == N_LIST && b->n_children >= 1 && b->children[0]->type == N_SYMBOL &&
                strcmp(b->children[0]->symbol, name) == 0) body_inner = 1;
        }
        for (int i = 3; i < node->n_children; i++)
            if (scan_for_reference_scoped(node->children[i], name, body_inner)) return 1;
        return 0;
    }
    if (head && head->type == N_SYMBOL &&
        (eshkol_syntax_base_is(head->symbol, "let*") || eshkol_syntax_base_is(head->symbol, "letrec") ||
         eshkol_syntax_base_is(head->symbol, "letrec*")) && node->n_children >= 3 &&
        node->children[1]->type == N_LIST) {
        int current = shadowed;
        int all_shadow = shadowed;
        if (eshkol_syntax_base_is(head->symbol, "letrec") ||
            eshkol_syntax_base_is(head->symbol, "letrec*")) {
            for (int i = 0; i < node->children[1]->n_children; i++) {
                Node* b = node->children[1]->children[i];
                if (b->type == N_LIST && b->n_children >= 1 &&
                    b->children[0]->type == N_SYMBOL &&
                    strcmp(b->children[0]->symbol, name) == 0) all_shadow = 1;
            }
        }
        for (int i = 0; i < node->children[1]->n_children; i++) {
            Node* b = node->children[1]->children[i];
            int value_shadow = current;
            if ((eshkol_syntax_base_is(head->symbol, "letrec") ||
                 eshkol_syntax_base_is(head->symbol, "letrec*"))) value_shadow = all_shadow;
            if (b->type == N_LIST && b->n_children >= 2 &&
                scan_for_reference_scoped(b->children[1], name, value_shadow)) return 1;
            if (b->type == N_LIST && b->n_children >= 1 && b->children[0]->type == N_SYMBOL &&
                strcmp(b->children[0]->symbol, name) == 0) {
                current = 1;
                all_shadow = 1;
            }
        }
        for (int i = 2; i < node->n_children; i++)
            if (scan_for_reference_scoped(node->children[i], name, current || all_shadow)) return 1;
        return 0;
    }
    if (head && head->type == N_SYMBOL && eshkol_syntax_base_is(head->symbol, "guard") &&
        node->n_children >= 3) {
        int handler_inner = shadowed;
        Node* spec = node->children[1];
        if (spec && spec->type == N_LIST && spec->n_children > 0 &&
            spec->children[0]->type == N_SYMBOL &&
            strcmp(spec->children[0]->symbol, name) == 0) handler_inner = 1;
        for (int i = 2; i < node->n_children; i++)
            if (scan_for_reference_scoped(node->children[i], name, shadowed)) return 1;
        if (spec && scan_for_reference_scoped(spec, name, handler_inner)) return 1;
        return 0;
    }
    for (int i = 0; i < node->n_children; i++)
        if (scan_for_reference_scoped(node->children[i], name, shadowed)) return 1;
    return 0;
}

static int scan_for_observing_context_scoped(Node* node, const char* name, int shadowed) {
    VM_SCAN_GUARD(1);
    if (!node || node->type != N_LIST) return 0;
    Node* head = node->n_children ? node->children[0] : NULL;
    if (head && head->type == N_SYMBOL) {
        const char* spelling = head->symbol;
        /* Strip syntax-rules hygiene color suffix (if any) so macro-expanded
         * lambda/define/let/guard/delay forms are recognized identically to
         * uncolored source forms (ICC 22726 / 22792). */
        char base_buf[64];
        const char* base = spelling;
        const char* sep = strchr(spelling, '\x1f');
        if (sep && (size_t)(sep - spelling) < sizeof(base_buf)) {
            size_t blen = (size_t)(sep - spelling);
            memcpy(base_buf, spelling, blen);
            base_buf[blen] = '\0';
            base = base_buf;
        }
        if (eshkol_syntax_base_is(spelling, "lambda") && node->n_children >= 3 &&
            node->children[1]->type == N_LIST) {
            int inner = shadowed;
            for (int i = 0; i < node->children[1]->n_children; i++)
                if (node->children[1]->children[i]->type == N_SYMBOL &&
                    strcmp(node->children[1]->children[i]->symbol, name) == 0) inner = 1;
            if (!inner && scan_for_reference_scoped(node, name, shadowed)) return 1;
            for (int i = 2; i < node->n_children; i++)
                if (scan_for_observing_context_scoped(node->children[i], name, inner)) return 1;
            return 0;
        }
        if (eshkol_syntax_base_is(spelling, "define") && node->n_children >= 3) {
            int inner = shadowed;
            if (node->children[1]->type == N_SYMBOL &&
                strcmp(node->children[1]->symbol, name) == 0) inner = 1;
            if (node->children[1]->type == N_LIST)
                for (int i = 1; i < node->children[1]->n_children; i++)
                    if (node->children[1]->children[i]->type == N_SYMBOL &&
                        strcmp(node->children[1]->children[i]->symbol, name) == 0) inner = 1;
            if (!shadowed && scan_for_reference_scoped(node, name, shadowed)) return 1;
            for (int i = 2; i < node->n_children; i++)
                if (scan_for_observing_context_scoped(node->children[i], name, inner)) return 1;
            return 0;
        }
        if (eshkol_syntax_base_is(spelling, "let") && node->n_children >= 4 &&
            node->children[1]->type == N_SYMBOL && node->children[2]->type == N_LIST) {
            int inner = shadowed || strcmp(node->children[1]->symbol, name) == 0;
            for (int i = 0; i < node->children[2]->n_children; i++) {
                Node* b = node->children[2]->children[i];
                if (b->type == N_LIST && b->n_children >= 1 && b->children[0]->type == N_SYMBOL &&
                    strcmp(b->children[0]->symbol, name) == 0) inner = 1;
            }
            if (!inner && scan_for_reference_scoped(node, name, shadowed)) return 1;
            for (int i = 0; i < node->children[2]->n_children; i++) {
                Node* b = node->children[2]->children[i];
                if (b->type == N_LIST && b->n_children >= 2 &&
                    scan_for_observing_context_scoped(b->children[1], name, shadowed)) return 1;
            }
            for (int i = 3; i < node->n_children; i++)
                if (scan_for_observing_context_scoped(node->children[i], name, inner)) return 1;
            return 0;
        }
        if (eshkol_syntax_base_is(spelling, "guard") && node->n_children >= 3) {
            int handler_inner = shadowed;
            Node* spec = node->children[1];
            if (spec && spec->type == N_LIST && spec->n_children > 0 &&
                spec->children[0]->type == N_SYMBOL &&
                strcmp(spec->children[0]->symbol, name) == 0) handler_inner = 1;
            if (!shadowed && !handler_inner && spec &&
                scan_for_reference_scoped(spec, name, handler_inner)) return 1;
            for (int i = 2; i < node->n_children; i++)
                if (scan_for_observing_context_scoped(node->children[i], name, shadowed)) return 1;
            if (spec && scan_for_observing_context_scoped(spec, name, handler_inner)) return 1;
            return 0;
        }
        if ((eshkol_syntax_base_is(spelling, "let") || eshkol_syntax_base_is(spelling, "let*") ||
             eshkol_syntax_base_is(spelling, "letrec") || eshkol_syntax_base_is(spelling, "letrec*")) &&
            node->n_children >= 3 && node->children[1]->type == N_LIST) {
            int current = shadowed;
            int all_shadow = shadowed;
            if (eshkol_syntax_base_is(spelling, "letrec") || eshkol_syntax_base_is(spelling, "letrec*")) {
                for (int i = 0; i < node->children[1]->n_children; i++) {
                    Node* b = node->children[1]->children[i];
                    if (b->type == N_LIST && b->n_children >= 1 && b->children[0]->type == N_SYMBOL &&
                        strcmp(b->children[0]->symbol, name) == 0) all_shadow = 1;
                }
            }
            for (int i = 0; i < node->children[1]->n_children; i++) {
                Node* b = node->children[1]->children[i];
                int value_shadow = (eshkol_syntax_base_is(spelling, "letrec") ||
                                    eshkol_syntax_base_is(spelling, "letrec*"))
                    ? all_shadow : current;
                if (b->type == N_LIST && b->n_children >= 2 &&
                    scan_for_observing_context_scoped(b->children[1], name, value_shadow)) return 1;
                if (eshkol_syntax_base_is(spelling, "let*") && b->type == N_LIST &&
                    b->n_children >= 1 && b->children[0]->type == N_SYMBOL &&
                    strcmp(b->children[0]->symbol, name) == 0) current = 1;
            }
            int body_shadow = (eshkol_syntax_base_is(spelling, "letrec") ||
                               eshkol_syntax_base_is(spelling, "letrec*"))
                ? all_shadow : current;
            for (int i = 2; i < node->n_children; i++)
                if (scan_for_observing_context_scoped(node->children[i], name, body_shadow)) return 1;
            return 0;
        }
        if ((eshkol_syntax_base_is(spelling, "let-values") ||
             eshkol_syntax_base_is(spelling, "let*-values")) && node->n_children >= 3 &&
            node->children[1]->type == N_LIST) {
            int current = shadowed;
            int all_shadow = shadowed;
            for (int i = 0; i < node->children[1]->n_children; i++) {
                Node* b = node->children[1]->children[i];
                if (b->type == N_LIST && b->n_children >= 2 &&
                    scan_for_observing_context_scoped(b->children[1], name, current)) return 1;
                if (b->type == N_LIST && b->n_children >= 1 && b->children[0]->type == N_LIST)
                    for (int j = 0; j < b->children[0]->n_children; j++)
                        if (b->children[0]->children[j]->type == N_SYMBOL &&
                            strcmp(b->children[0]->children[j]->symbol, name) == 0) {
                            current = 1;
                            all_shadow = 1;
                        }
            }
            for (int i = 2; i < node->n_children; i++)
                if (scan_for_observing_context_scoped(node->children[i], name, all_shadow)) return 1;
            return 0;
        }
        if ((eshkol_mutation_head_observes(base) || vm_head_is_active_macro(head)) &&
            !shadowed &&
            scan_for_reference_scoped(node, name, shadowed)) return 1;
    }
    for (int i = 0; i < node->n_children; i++)
        if (scan_for_observing_context_scoped(node->children[i], name, shadowed)) return 1;
    return 0;
}

static int scan_for_observing_context(Node* node, const char* name) {
    return scan_for_observing_context_scoped(node, name, 0);
}

/**
 * @brief Scan for free references to @p name inside nested lambda bodies —
 *        explicit `lambda`, `define`-as-implicit-lambda, and named `let`
 *        (whose body is lowered to a lambda). A reference is free (a
 *        capture) if @p name is not rebound as a parameter, a loop
 *        variable or a let binding at an inner scope. @p in_lambda tracks
 *        whether the current recursion is inside a lambda body.
 */
static int scan_for_capture(Node* node, const char* name, int in_lambda) {
    VM_SCAN_GUARD(1);
    if (!node) return 0;
    if (node->type == N_SYMBOL && in_lambda && strcmp(node->symbol, name) == 0)
        return 1;
    if (node->type == N_LIST && node->n_children >= 1) {
        Node* head = node->children[0];
        /* (define (name ...) body) is an implicit lambda — check params and scan body */
        if (head->type == N_SYMBOL && eshkol_syntax_base_is(head->symbol, "define")
            && node->n_children >= 3 && node->children[1]->type == N_LIST) {
            Node* sig = node->children[1];
            for (int i = 1; i < sig->n_children; i++)
                if (sig->children[i]->type == N_SYMBOL && strcmp(sig->children[i]->symbol, name) == 0)
                    return 0; /* rebound as parameter */
            for (int i = 2; i < node->n_children; i++)
                if (scan_for_capture(node->children[i], name, 1)) return 1;
            return 0;
        }
        /* Check if this lambda/let rebinds the variable — if so, it's not a capture */
        if (head->type == N_SYMBOL && eshkol_syntax_base_is(head->symbol, "lambda") && node->n_children >= 3) {
            /* Check if name is a parameter of this lambda */
            Node* params = node->children[1];
            if (params->type == N_LIST) {
                for (int i = 0; i < params->n_children; i++)
                    if (params->children[i]->type == N_SYMBOL && strcmp(params->children[i]->symbol, name) == 0)
                        return 0; /* rebound as parameter — not a capture */
            }
            /* Scan body (now inside lambda) */
            for (int i = 2; i < node->n_children; i++)
                if (scan_for_capture(node->children[i], name, 1)) return 1;
            return 0;
        }
        /* Named let — (let loop ((v init) ...) body ...) — is lowered to
         * (letrec ((loop (lambda (v ...) body ...))) (loop init ...)), so its
         * body IS a lambda body: a free reference to @p name inside it is a
         * capture, exactly as it would be inside an explicit `lambda`.  The
         * generic `let` arm below cannot see this because a named let's
         * children[1] is the loop SYMBOL, not the binding list, so without
         * this arm the loop body was scanned with in_lambda unchanged and a
         * variable that is `set!` only from inside a named let was reported
         * as un-captured — leaving it unboxed, so the loop closure mutated a
         * private by-value copy that was discarded when the loop returned
         * (tests/vm_parity/corpus/36_set_from_named_let.esk). */
        if (head->type == N_SYMBOL && eshkol_syntax_base_is(head->symbol, "let")
            && node->n_children >= 4 && node->children[1]->type == N_SYMBOL
            && node->children[2]->type == N_LIST) {
            Node* bindings = node->children[2];
            /* The loop name and the loop variables shadow @p name inside the
             * body; the init expressions are evaluated in the ENCLOSING scope
             * and so keep the caller's in_lambda state. */
            int rebound = (strcmp(node->children[1]->symbol, name) == 0);
            for (int i = 0; i < bindings->n_children; i++) {
                Node* b = bindings->children[i];
                if (b->type != N_LIST || b->n_children < 1) continue;
                if (b->n_children >= 2
                    && scan_for_capture(b->children[1], name, in_lambda)) return 1;
                if (b->children[0]->type == N_SYMBOL
                    && strcmp(b->children[0]->symbol, name) == 0) rebound = 1;
            }
            if (rebound) return 0;
            for (int i = 3; i < node->n_children; i++)
                if (scan_for_capture(node->children[i], name, 1)) return 1;
            return 0;
        }
        if (head->type == N_SYMBOL && (eshkol_syntax_base_is(head->symbol, "let") ||
            eshkol_syntax_base_is(head->symbol, "let*") || eshkol_syntax_base_is(head->symbol, "letrec") ||
            eshkol_syntax_base_is(head->symbol, "letrec*"))) {
            /* Check if name is rebound in this let's bindings */
            if (node->n_children >= 3 && node->children[1]->type == N_LIST) {
                Node* bindings = node->children[1];
                for (int i = 0; i < bindings->n_children; i++) {
                    Node* b = bindings->children[i];
                    if (b->type == N_LIST && b->n_children >= 1 && b->children[0]->type == N_SYMBOL
                        && strcmp(b->children[0]->symbol, name) == 0)
                        return 0; /* rebound in inner let */
                }
            }
        }
        /* Recurse into children */
        int new_lambda = in_lambda;
        if (head->type == N_SYMBOL && eshkol_syntax_base_is(head->symbol, "lambda"))
            new_lambda = 1;
        for (int i = 0; i < node->n_children; i++)
            if (scan_for_capture(node->children[i], name, new_lambda)) return 1;
    }
    return 0;
}

/** @brief Check whether a lexical variable @p name needs assignment conversion.
 *         Every set!-assigned local is stored in a heap cell. Closure capture
 *         is not required: a re-entered continuation restores control state,
 *         not the mutable location (SW-62). */
static int needs_boxing(Node* body_nodes[], int n_bodies, const char* name) {
    int has_set = 0;
    for (int i = 0; i < n_bodies; i++) {
        if (scan_for_set(body_nodes[i], name)) has_set = 1;
    }
    return has_set;
}

/* Local binding forms can avoid the vector cell when neither a nested
 * closure nor a continuation can observe the location. Parameters keep the
 * conservative entry conversion below because their frame may outlive the
 * point where the nested closure is created. */
static int needs_local_boxing(Node* body_nodes[], int n_bodies,
                              const char* name) {
    int has_set = 0;
    int has_capture = 0;
    int has_callcc = 0;
    for (int i = 0; i < n_bodies; i++) {
        if (scan_for_set(body_nodes[i], name)) has_set = 1;
        if (scan_for_observing_context(body_nodes[i], name)) has_capture = 1;
        if (scan_for_callcc(body_nodes[i])) has_callcc = 1;
    }
    return eshkol_mutation_may_be_observed_after_mutation(
        has_set, has_capture, has_callcc);
}

/* Parameters have a distinct lifetime from let locals: a nested closure can
 * capture a parameter before the call site's frame is retired. Keep the
 * parameter entry conversion conservative while local binding forms use the
 * escape-pruned needs_boxing() path above. */
static int needs_parameter_boxing(Node* body_nodes[], int n_bodies,
                                  const char* name) {
    return needs_boxing(body_nodes, n_bodies, name);
}

/** @brief Compile a `(quote datum)` literal: numbers/booleans/strings as
 *         constants, symbols as packed 8-byte constant chunks passed to
 *         native call 101 (symbol construction), and lists as a chain of
 *         OP_CONS built from an OP_NIL base (right to left). */
/**
 * @brief Emit bytecode that builds a heap string at runtime from @p data
 *        (@p len bytes), packed 8 bytes per OP_CONST plus a length constant
 *        and a single OP_NATIVE_CALL — the packed-string encoding N_STRING
 *        literals use. Also used to carry a bignum literal's exact decimal
 *        digit text (Node::is_bignum) so both compile_expr_impl() (an
 *        evaluated bignum literal) and compile_quote() (a quoted one) build
 *        it via bignum_from_string (native 351) off one packing routine.
 *        SW-155.
 */
static void compile_packed_text_packs(FuncChunk* c, const char* data, int len);
static void compile_packed_text_piece(FuncChunk* c, const char* data, int len, int fid_base) {
    compile_packed_text_packs(c, data, len);
    chunk_emit(c, OP_NATIVE_CALL, fid_base + (len + 7) / 8);
}

/* Emit the @p n_packs 8-byte packs of @p len bytes, after their length. */
static void compile_packed_text_packs(FuncChunk* c, const char* data, int len) {
    int n_packs = (len + 7) / 8;
    chunk_emit(c, OP_CONST, chunk_add_const(c, INT_VAL(len)));
    for (int p = 0; p < n_packs; p++) {
        uint64_t pack = 0;
        for (int b = 0; b < 8 && p * 8 + b < len; b++)
            pack |= ((uint64_t)(unsigned char)data[p * 8 + b]) << (b * 8);
        chunk_emit(c, OP_CONST, chunk_add_const(c, INT_VAL((int64_t)pack)));
    }
}

/* The end of the piece that starts at @p at: at most @p piece bytes on, moved
 * back (by at most three bytes) to a byte that is not a UTF-8 continuation
 * byte. Every such byte starts a codepoint wherever the decoder begins, so
 * the pieces' codepoint counts add up to the literal's. */
static size_t compile_packed_piece_end(const char* data, size_t len, size_t at, size_t piece) {
    size_t end = at + piece;
    if (end >= len) return len;
    for (size_t back = 0; back < 4 && end - back > at + 1; ++back)
        if (((unsigned char)data[end - back] & 0xC0u) != 0x80u) return end - back;
    return end;
}

/* A string (or, with @p symbol, a symbol) literal of any length, built at a
 * constant operand-stack depth. A literal of at most
 * ESHKOL_VM_PACKED_LITERAL_PIECE_BYTES bytes is one packed literal. A longer
 * one is a packed string of its first piece followed by one packed append
 * (native ESHKOL_VM_PACKED_APPEND_FID_BASE + packs) per later piece, each
 * writing its bytes onto the end of the string below it, so the stack never
 * holds more than ESHKOL_VM_PACKED_PIECE_STACK_SLOTS values for it; a symbol
 * is then interned by string->symbol (native 185). The only bound is what a
 * VM string holds (INT32_MAX bytes), far past the default input cap. */
static void compile_packed_text(FuncChunk* c, const char* data, size_t len, int symbol) {
    const size_t piece = ESHKOL_VM_PACKED_LITERAL_PIECE_BYTES;
    if (len > (size_t)INT32_MAX) {
        vm_compile_error("literal is longer than a VM string holds (2147483647 bytes)", NULL);
        return;
    }
    if (len <= piece) {
        compile_packed_text_piece(c, data, (int)len,
                                  symbol ? ESHKOL_VM_PACKED_SYMBOL_FID_BASE
                                         : ESHKOL_VM_PACKED_STRING_FID_BASE);
        return;
    }
    size_t end = compile_packed_piece_end(data, len, 0, piece);
    compile_packed_text_piece(c, data, (int)end, ESHKOL_VM_PACKED_STRING_FID_BASE);
    for (size_t at = end; at < len; at = end) {
        end = compile_packed_piece_end(data, len, at, piece);
        int n = (int)(end - at);
        compile_packed_text_packs(c, data + at, n);
        chunk_emit(c, OP_NATIVE_CALL, ESHKOL_VM_PACKED_APPEND_FID_BASE + (n + 7) / 8);
    }
    if (symbol) chunk_emit(c, OP_NATIVE_CALL, 185);  /* string->symbol */
}

static void compile_packed_string_literal(FuncChunk* c, const char* data, size_t len) {
    compile_packed_text(c, data, len, 0);
}

/* ───────────────────────────────────────────────────────────────────────────
 * Quoted data is built with the compiler's own stack
 *
 * A quoted datum nests as deeply as the reader could read it, so emitting one
 * walks the tree with an explicit work stack instead of native recursion.  A
 * work item is one step of the emission the recursive shape used to perform
 * in order; items are pushed in reverse, so popping replays that order
 * exactly — which matters, because the order of chunk_add_const() calls is
 * the constant-pool layout and therefore part of the emitted bytecode.  That
 * is also why QW_CONST_INT carries the VALUE and interns it when it runs,
 * rather than an index computed when it was pushed.
 * ─────────────────────────────────────────────────────────────────────────── */

typedef enum {
    QW_DATUM,            /* emit this datum (may push further work)         */
    QW_OP,               /* chunk_emit(op, operand)                        */
    QW_CONST_INT,        /* OP_CONST of an interned exact integer          */
    QW_LOCALS_MARK,      /* remember n_locals, then add a temporary local   */
    QW_LOCALS_RESTORE    /* restore the n_locals remembered by the mark     */
} QuoteWorkKind;

typedef struct {
    QuoteWorkKind kind;
    Node*       datum;
    uint8_t     op;
    int32_t     operand;
    int64_t     value;
    const char* label;
} QuoteWork;

typedef struct {
    QuoteWork* items;  size_t n;  size_t cap;
    int*       marks;  size_t n_marks;  size_t cap_marks;
    int        failed;
} QuoteWorkStack;

static void qw_push(QuoteWorkStack* st, QuoteWork w) {
    if (st->failed) return;
    if (st->n == st->cap) {
        size_t next = st->cap ? st->cap * 2 : 64;
        QuoteWork* grown = (QuoteWork*)realloc(st->items, next * sizeof(QuoteWork));
        if (!grown) {
            vm_compile_error("out of memory emitting quoted data",
                             "the compiler could not record how deep the datum is");
            st->failed = 1;
            return;
        }
        st->items = grown;
        st->cap = next;
    }
    st->items[st->n++] = w;
}

static void qw_push_datum(QuoteWorkStack* st, Node* datum) {
    QuoteWork w; memset(&w, 0, sizeof(w));
    w.kind = QW_DATUM; w.datum = datum;
    qw_push(st, w);
}

static void qw_push_op(QuoteWorkStack* st, uint8_t op, int32_t operand) {
    QuoteWork w; memset(&w, 0, sizeof(w));
    w.kind = QW_OP; w.op = op; w.operand = operand;
    qw_push(st, w);
}

static void qw_push_const_int(QuoteWorkStack* st, int64_t value) {
    QuoteWork w; memset(&w, 0, sizeof(w));
    w.kind = QW_CONST_INT; w.value = value;
    qw_push(st, w);
}

static void qw_push_locals(QuoteWorkStack* st, QuoteWorkKind kind, const char* label) {
    QuoteWork w; memset(&w, 0, sizeof(w));
    w.kind = kind; w.label = label;
    qw_push(st, w);
}

static void qw_mark_locals(QuoteWorkStack* st, int n_locals) {
    if (st->n_marks == st->cap_marks) {
        size_t next = st->cap_marks ? st->cap_marks * 2 : 32;
        int* grown = (int*)realloc(st->marks, next * sizeof(int));
        if (!grown) {
            vm_compile_error("out of memory emitting a quoted vector literal",
                             "the compiler could not record its temporaries");
            st->failed = 1;
            return;
        }
        st->marks = grown;
        st->cap_marks = next;
    }
    st->marks[st->n_marks++] = n_locals;
}

static void compile_quote_datum(FuncChunk* c, Node* datum, QuoteWorkStack* st);

/**
 * @brief Emits the code that builds a quoted datum.
 *
 * Native stack use is constant in the datum's nesting depth: the structure is
 * carried on the work stack above.  When that stack cannot grow, the datum is
 * refused with the ordinary diagnostic rather than the process ending.
 */
static void compile_quote(FuncChunk* c, Node* datum) {
    QuoteWorkStack st;
    memset(&st, 0, sizeof(st));
    qw_push_datum(&st, datum);
    while (st.n > 0 && !st.failed) {
        QuoteWork w = st.items[--st.n];
        switch (w.kind) {
            case QW_DATUM:
                compile_quote_datum(c, w.datum, &st);
                break;
            case QW_OP:
                chunk_emit(c, w.op, w.operand);
                break;
            case QW_CONST_INT:
                chunk_emit(c, OP_CONST, chunk_add_const(c, INT_VAL(w.value)));
                break;
            case QW_LOCALS_MARK:
                qw_mark_locals(&st, c->n_locals);
                add_temporary_local(c, w.label);
                break;
            case QW_LOCALS_RESTORE:
                if (st.n_marks > 0) c->n_locals = st.marks[--st.n_marks];
                break;
        }
    }
    free(st.items);
    free(st.marks);
}

static void compile_quote_datum(FuncChunk* c, Node* datum, QuoteWorkStack* st) {
    if (!datum) { chunk_emit(c, OP_NIL, 0); return; }
    if (datum->type == N_NUMBER) {
        /* Same three-way discrimination compile_expr() applies to an evaluated
         * numeric literal — quoting a datum must not change WHAT the datum is.
         * This branch used to test only `is_int`, dropping both of the other
         * reader flags with exit 0 and no diagnostic:
         *   - `is_char`:    '(#\a #\b) answered the integer list (97 98), so
         *                   (char? (car '(#\a))) was #f where native and chibi
         *                   say #t;
         *   - `is_inexact`: '(2.0) answered the EXACT 2, so
         *                   (exact? (car '(2.0))) was #t where native and chibi
         *                   say #f — R7RS 6.2.1 exactness is a property of the
         *                   literal, and quote is not an exactness conversion.
         *   - `is_bignum`:  '(123456789012345678901234567890) dropped straight
         *                   to `v` (a lossy double) with none of the three
         *                   branches below applying to it, so a quoted bignum
         *                   literal was inexact and imprecise — SW-155. */
        if (datum->is_bignum) {
            compile_packed_string_literal(c, datum->string_data, datum->string_len);
            chunk_emit(c, OP_NATIVE_CALL, 351 /* bignum_from_string */);
            return;
        }
        double v = datum->numval;
        if (datum->is_char) {
            /* Codepoint + native 228 tags it VAL_CHAR at runtime, exactly as
             * the evaluated path does; keeps the ESKB constant pool unchanged. */
            chunk_emit(c, OP_CONST, chunk_add_const(c, INT_VAL((int64_t)v)));
            chunk_emit(c, OP_NATIVE_CALL, 228);
        } else if (datum->is_int)
            chunk_emit(c, OP_CONST, chunk_add_const(c, INT_VAL(datum->ival)));
        else if (!datum->is_inexact && v == (int64_t)v && fabs(v) < 1e15)
            chunk_emit(c, OP_CONST, chunk_add_const(c, INT_VAL((int64_t)v)));
        else
            chunk_emit(c, OP_CONST, chunk_add_const(c, FLOAT_VAL(v)));
        return;
    }
    if (datum->type == N_BOOL) {
        chunk_emit(c, datum->numval ? OP_TRUE : OP_FALSE, 0);
        return;
    }
    if (datum->type == N_STRING) {
        compile_expr(c, datum, 0); /* reuse string literal compilation */
        return;
    }
    if (datum->type == N_SYMBOL) {
        /* Quoted symbol → preserve its distinct Scheme symbol tag. A symbol
         * in data never carries a syntax color (ADR-0026). */
        compile_packed_text(c, datum->symbol, eshkol_syntax_base_length(datum->symbol), 1);
        return;
    }
    if (datum->type == N_LIST && !datum->is_vector && datum->n_children == 3 &&
        datum->children[0]->type == N_SYMBOL &&
        eshkol_syntax_base_is(datum->children[0]->symbol, "exact-rational") &&
        datum->children[1]->type == N_NUMBER &&
        datum->children[2]->type == N_NUMBER) {
        /* Rational literal 1/3 desugars to the list node (exact-rational
         * num denom) (see the '/' handling in the reader above), which the
         * evaluated path (vm_compiler.c's `exact-rational` special form)
         * turns into the RATIONAL VALUE via native 330 — quoting must build
         * the same value, not the 3-element list (exact-rational 1 3).
         * Without this case, '1/3 quoted to a list: (car '1/3) was the
         * SYMBOL exact-rational and (exact? (cadr '1/3)) tested a bare int
         * instead of the rational ever existing — SW-168. Each half is
         * compiled through compile_quote() so a bignum numerator/denominator
         * (e.g. '1/123456789012345678901234567890) still reads exactly.
         *
         * The N_NUMBER/N_NUMBER guard on both operands is deliberate and
         * narrow — it is the only shape the reader's own desugar can
         * produce (SW-163's native fix applies the identical restriction to
         * its `make-rational` desugar, for the same reason): a hand-written
         * `'(exact-rational x 3)` with a non-literal operand must stay
         * ordinary quoted list data, since quote never evaluates `x`. */
        qw_push_op(st, OP_NATIVE_CALL, 330);
        qw_push_datum(st, datum->children[2]);
        qw_push_datum(st, datum->children[1]);
        return;
    }
    if (datum->type == N_LIST && !datum->is_vector && datum->n_children == 3 &&
        datum->children[0]->type == N_SYMBOL &&
        eshkol_syntax_base_is(datum->children[0]->symbol, "make-rectangular") &&
        datum->children[1]->type == N_NUMBER && datum->children[1]->is_inexact &&
        datum->children[2]->type == N_NUMBER && datum->children[2]->is_inexact) {
        /* The complex-literal desugar (1+2i -> (make-rectangular 1.0 2.0),
         * vm_number_node above): quoted, it is the complex number, built by
         * make-rectangular (native 300) exactly as the evaluated literal is.
         * Only the reader's own shape -- two inexact literal parts -- counts. */
        qw_push_op(st, OP_NATIVE_CALL, 300);
        qw_push_datum(st, datum->children[2]);
        qw_push_datum(st, datum->children[1]);
        return;
    }
    if (datum->type == N_LIST && datum->is_vector) {
        /* Quoted vector literal '#(…). R7RS 7.1.2: a vector IS a datum, so the
         * quoted form must produce a VECTOR whose elements are themselves
         * quoted data — not the `(vector …)` list the reader's desugaring
         * spells. Before this arm, `'#(1 2)` fell through to the N_LIST case
         * and answered the list `(vector 1 2)` with exit 0: `(vector? '#(1 2))`
         * was #f and `(vector-ref '#(9 8) 1)` was () where native and chibi
         * both say #t and 8.
         *
         * Built at CONSTANT operand-stack depth — allocate once via
         * make-vector(n, 0) (native 218), then fill slot by slot — so a
         * literal's member count is bounded by the code/constant arrays rather
         * than by ESHKOL_VM_STACK_SIZE. That is the same reason vm_compiler.c's
         * evaluated `(vector …)` path switches to this shape past
         * VM_VEC_LITERAL_STACK_CHUNK elements; a quoted literal is compiled
         * once, so it simply always takes the safe shape instead of carrying a
         * second threshold that could drift. */
        /* Pushed in reverse so the pop order is the emission order above. */
        const int n_elems = datum->n_children - 1;   /* children[0] is the "vector" tag */
        qw_push_locals(st, QW_LOCALS_RESTORE, NULL);
        for (int i = datum->n_children - 1; i >= 1; i--) {
            qw_push_op(st, OP_POP, 0);         /* drop the nil */
            qw_push_op(st, OP_VEC_SET, 0);     /* pops val, idx, vec; pushes nil */
            qw_push_locals(st, QW_LOCALS_RESTORE, NULL);
            qw_push_datum(st, datum->children[i]);                   /* val */
            qw_push_locals(st, QW_LOCALS_MARK, "__quoted_vec_idx__");
            qw_push_const_int(st, (int64_t)(i - 1));                 /* idx */
            qw_push_op(st, OP_DUP, 0);                               /* vec */
        }
        qw_push_locals(st, QW_LOCALS_MARK, "__quoted_vec_literal__");
        qw_push_op(st, OP_NATIVE_CALL, 218);   /* make-vector(n, fill) */
        qw_push_const_int(st, 0);
        qw_push_const_int(st, (int64_t)n_elems);
        return;
    }
    if (datum->type == N_LIST) {
        if (datum->n_children == 0) { chunk_emit(c, OP_NIL, 0); return; }
        /* Build the list back-to-front. For a DOTTED list the last child is
         * the final cdr rather than an element, so it seeds the chain in
         * place of '(). */
        /* R7RS 7.1.2 dot notation. The reader leaves `(a b . c)` as the
         * children [a, b, ".", c] -- the `.` stays a real child because the
         * compiler's VARIADIC-parameter detection (`(define (f . args) ...)`)
         * looks for exactly that symbol. Only QUOTED data reinterprets it:
         * the element after the dot becomes the final cdr instead of '().
         * Without this `'(a . 42)` built the three-element list `(a |.| 42)`,
         * so `(cdr '(a . 42))` was `(. 42)` on the VM and `42` natively, and
         * `(equal? '(:found . 42) (cons ':found 42))` was #f.
         *
         * `is_verbatim` excludes the R7RS 7.1.1 vertical-line spelling `|.|`
         * from this check: it is the ORDINARY symbol named ".", not the dot
         * delimiter, so `(a |.| b)` must stay the proper 3-element list it
         * reads as, not fold into the dotted pair `(a . b)`. */
        int n = datum->n_children;
        int dotted = (n >= 3 &&
                      datum->children[n - 2]->type == N_SYMBOL &&
                      !datum->children[n - 2]->is_verbatim &&
                      eshkol_syntax_base_is(datum->children[n - 2]->symbol, "."));
        Node* seed = NULL;
        if (dotted) {
            seed = datum->children[n - 1];
            n -= 2;                       /* drop the tail AND the dot */
        }
        /* The LAST element is built first, while nothing of this list is on
         * the operand stack yet; the seed (the final cdr, or '()) follows it
         * and the cons native (202, car pushed first) joins them. Each earlier
         * element is then built on top of the growing list and joined by
         * OP_CONS (car on top). So a datum nested through last elements --
         * '((((...)))) at any depth -- holds one operand slot in all, not one
         * per level, and only nesting through an earlier element costs the
         * one slot of the list under construction.
         *
         * Pushed in reverse, so the pop order is that emission order. */
        for (int i = 0; i < n - 1; i++) {
            qw_push_op(st, OP_CONS, 0);
            qw_push_datum(st, datum->children[i]);
        }
        qw_push_op(st, OP_NATIVE_CALL, 202);
        if (seed) qw_push_datum(st, seed);
        else      qw_push_op(st, OP_NIL, 0);
        qw_push_datum(st, datum->children[n - 1]);
        return;
    }
    chunk_emit(c, OP_NIL, 0); /* fallback */
}
