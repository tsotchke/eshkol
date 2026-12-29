/*
 * Copyright (C) tsotchke
 *
 * SPDX-License-Identifier: MIT
 *
 */
#include <eshkol/module_resolver.h>
#include <eshkol/frontend/feature_identifiers.h>
#include <eshkol/builtin_libraries.h>
#include <eshkol/core/ast_routing.h>
#include <eshkol/eshkol.h>
#include <eshkol/core/logic.h>
#include <eshkol/core/unicode.h>
#include <eshkol/frontend/ast_strings.h>
#include <eshkol/frontend/source_paths.h>
#include <eshkol/frontend/node_identity.h>
#include <eshkol/frontend/differentiation_graph.h>
#include <eshkol/core/runtime.h>
#include <eshkol/core/symbol_syntax.h>
#include <eshkol/core/number_syntax.h>
#include <eshkol/core/string_escape.h>
#include <eshkol/core/stack_guard.h>
#include <eshkol/core/reader_limits.h>
#include <eshkol/logger.h>
#include <eshkol/types/hott_types.h>
#include <eshkol/types/quantum_types.h>
#include <eshkol/frontend/binding_forms.h>
#include <eshkol/frontend/syntax_color.h>
#include <eshkol/frontend/syntax_datum.h>
#include "ast_storage.h"
#include <eshkol/frontend/effect_syntax_core.h>
#include "parser_task.h"
#include "token_type.h"
#include "vm_source_syntax.h"

#include <string.h>
#include <new>
#include <algorithm>
#include <cctype>
#include <cerrno>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <filesystem>
#include <limits>
#include <sstream>
#include <vector>
#include <set>
#include <deque>
#include <mutex>
#include <unordered_map>
#include <unordered_set>
#if defined(__APPLE__) || defined(__linux__)
#include <pthread.h>
#endif

static thread_local unsigned vm_source_syntax_depth = 0;

eshkol::frontend::VmSourceSyntaxScope::VmSourceSyntaxScope() noexcept {
    ++vm_source_syntax_depth;
}

eshkol::frontend::VmSourceSyntaxScope::~VmSourceSyntaxScope() noexcept {
    --vm_source_syntax_depth;
}

/* ── Parse context for diagnostic messages ── */
// Only the compiler-owned generated-source parser can mint runtime gateways.
static thread_local bool g_parse_compiler_runtime = false;
static thread_local std::string g_parse_filename = "<unknown>";
/* Interned id of g_parse_filename, stamped onto every top-level form so a
 * diagnostic can name the file the form really came from rather than whichever
 * file happened to be the ambient source context at codegen time. */
static thread_local uint32_t g_parse_filename_id = 0;
static thread_local const char* g_parse_source = NULL;
static thread_local std::set<std::string>* g_parser_macro_names = nullptr;
static thread_local std::set<std::string>* g_parser_library_names = nullptr;
static thread_local std::vector<std::string> g_active_include_stack;

namespace {
int parser_macro_names_slot() {
    static const int slot = std::ios_base::xalloc();
    return slot;
}
void parser_macro_names_event(std::ios_base::event event, std::ios_base& stream, int slot) {
    auto*& stored = stream.pword(slot);
    if (event == std::ios_base::erase_event) {
        delete static_cast<std::set<std::string>*>(stored);
        stored = nullptr;
    } else if (event == std::ios_base::copyfmt_event && stored) {
        stored = new std::set<std::string>(*static_cast<std::set<std::string>*>(stored));
    }
}
int parser_library_names_slot() {
    static const int slot = std::ios_base::xalloc();
    return slot;
}
std::set<std::string>& parser_stream_names(std::istream& stream, int slot) {
    auto*& stored = stream.pword(slot);
    if (!stored) {
        stored = new std::set<std::string>;
        stream.register_callback(parser_macro_names_event, slot);
    }
    return *static_cast<std::set<std::string>*>(stored);
}
class ParserMacroStreamBinding {
    std::set<std::string>* previous_macros_;
    std::set<std::string>* previous_libraries_;
public:
    explicit ParserMacroStreamBinding(std::istream& stream)
        : previous_macros_(g_parser_macro_names), previous_libraries_(g_parser_library_names) {
        auto& macros = parser_stream_names(stream, parser_macro_names_slot());
        auto& libraries = parser_stream_names(stream, parser_library_names_slot());
        g_parser_macro_names = &macros;
        g_parser_library_names = &libraries;
    }
    ~ParserMacroStreamBinding() {
        g_parser_macro_names = previous_macros_;
        g_parser_library_names = previous_libraries_;
    }
};
}

// C++-only hook for long-lived clients (the REPL) that parse each input in a
// fresh stream but retain macro definitions across evaluations.  The names are
// stored in the same stream-owned pword set used by ParserMacroStreamBinding,
// so ordinary file/import streams remain isolated.
void eshkol_parser_seed_macro_names(std::istream& stream,
                                    const std::set<std::string>& names) {
    const int slot = parser_macro_names_slot();
    auto*& stored = stream.pword(slot);
    if (!stored) {
        stored = new std::set<std::string>;
        stream.register_callback(parser_macro_names_event, slot);
    }
    auto* seeded = static_cast<std::set<std::string>*>(stored);
    seeded->insert(names.begin(), names.end());
}
/* Cumulative file line across successive eshkol_parse_next_ast_from_stream
 * calls.  Each call advances the counter by however many newlines it
 * consumed (form text + skipped leading whitespace + comment lines). The
 * tokenizer for the next form starts at this line.  Reset by
 * eshkol_reset_parse_line_counter() at the start of a fresh file. */
static thread_local uint32_t g_stream_line = 1;
static thread_local uint32_t g_stream_column = 1;
/* Set by eshkol_reset_parse_line_counter(): the next stream parsed starts at
 * line 1, column 1, whatever position that stream had recorded. */
static thread_local bool g_stream_reset_pending = false;

/* The cumulative position belongs to the STREAM, not to the thread. It used
 * to live only in g_stream_line/g_stream_column, so parsing a second stream
 * part-way through the first (the AOT driver walks a required module's
 * requires while still reading that module) reset or advanced the first
 * stream's count: its remaining forms were numbered from the nested file's
 * last line, giving locations past the end of the file they name. Each
 * stream now records its own position in ios_base storage, which a fresh
 * stream reads as unset (line 1) and which dies with the stream, and the
 * globals are bound to that stream only for the duration of one call. */
namespace {
int stream_line_slot() {
    static const int slot = std::ios_base::xalloc();
    return slot;
}
int stream_column_slot() {
    static const int slot = std::ios_base::xalloc();
    return slot;
}

class StreamPositionBinding {
public:
    explicit StreamPositionBinding(std::istream& stream)
        : stream_(stream),
          saved_line_(g_stream_line),
          saved_column_(g_stream_column) {
        if (g_stream_reset_pending) {
            g_stream_reset_pending = false;
            g_stream_line = 1;
            g_stream_column = 1;
        } else {
            const long line = stream_.iword(stream_line_slot());
            const long column = stream_.iword(stream_column_slot());
            g_stream_line = line > 0 ? static_cast<uint32_t>(line) : 1;
            g_stream_column = column > 0 ? static_cast<uint32_t>(column) : 1;
        }
    }
    ~StreamPositionBinding() {
        stream_.iword(stream_line_slot()) = static_cast<long>(g_stream_line);
        stream_.iword(stream_column_slot()) = static_cast<long>(g_stream_column);
        g_stream_line = saved_line_;
        g_stream_column = saved_column_;
    }
    StreamPositionBinding(const StreamPositionBinding&) = delete;
    StreamPositionBinding& operator=(const StreamPositionBinding&) = delete;

private:
    std::istream& stream_;
    uint32_t saved_line_;
    uint32_t saved_column_;
};
}  // namespace
static thread_local bool g_parse_had_error = false;

/* Feature names supplied by the driver's -D NAME[=VALUE] options. */
static bool command_line_feature_defined(const std::string& feature) {
    const char* encoded = std::getenv("ESHKOL_COMMAND_DEFINES");
    if (!encoded || !*encoded || feature.empty()) return false;
    std::stringstream fields(encoded);
    std::string field;
    while (std::getline(fields, field, ',')) {
        const size_t equals = field.find('=');
        if (equals != std::string::npos) field.resize(equals);
        if (field == feature) return true;
    }
    return false;
}

/**
 * @brief Give a node its source location AND its substrate identity.
 *
 * ADR-0000 Stage 1 (phase A). Every site in this file that used to write
 * `node.line` / `node.column` writes them through here instead, so a node's
 * location and its `NodeId` are established in the same statement and cannot
 * drift apart. The `line`/`column` fields keep their exact previous values —
 * this is strictly additive, and every consumer that has not moved onto the
 * substrate yet reads what it always read.
 *
 * The file comes from the ambient parse context, which is correct at the
 * moment of the call: `eshkol_set_parse_source_context` rebinds it around
 * every unit the driver, the REPL and `(load)` open, so a node stamped while
 * a required module is being parsed records THAT module. `eshkol_ast_t`'s own
 * `source_file_id` is stamped only on top-level forms (inner nodes inherit
 * the ambient file at codegen time); the substrate stamps it on every node it
 * touches, which is what lets a consumer resolve a location without depending
 * on where in a traversal it happens to be.
 */
// stamp_node defined in parser_internal.h

#include "parser_ast_transforms.h"
static inline void stamp_missing_nodes(eshkol_ast_t* root, uint32_t fallback_line, uint32_t fallback_column) {
    eshkol::parser_detail::stamp_missing_nodes(root, g_parse_filename_id, fallback_line, fallback_column);
}

/* Emit error with file:line:col + caret underline.
 * Falls back to plain eshkol_error if source text unavailable. */
// A type-family application whose head the parser does not know is read
// as a trial (see parseTypeExpression): an argument list that is not a type
// language phrase keeps the historical reading (the bare head name) instead
// of becoming a parse error. While a trial is running an error only marks
// the trial failed.
static thread_local int g_type_parse_trial_depth = 0;
static thread_local bool g_type_parse_trial_failed = false;

namespace eshkol::parser_detail {
bool& parse_had_error() { return g_parse_had_error; }
std::string& parse_filename() { return g_parse_filename; }
uint32_t& parse_filename_id() { return g_parse_filename_id; }
const char*& parse_source() { return g_parse_source; }
std::set<std::string>*& parser_macro_names() { return g_parser_macro_names; }
std::set<std::string>*& parser_library_names() { return g_parser_library_names; }
int& type_parse_trial_depth() { return g_type_parse_trial_depth; }
bool& type_parse_trial_failed() { return g_type_parse_trial_failed; }
}  // namespace eshkol::parser_detail

#include "parser_internal.h"
using eshkol::parser_detail::parsePrimitiveType;
using eshkol::parser_detail::parseIndexLiteralToken;
using eshkol::parser_detail::parseTypeExpression;
using eshkol::parser_detail::parse_quoted_data;
using eshkol::parser_detail::parse_quoted_data_with_token;
using eshkol::parser_detail::parse_quoted_list_internal;
using eshkol::parser_detail::parse_quasiquoted_data;
using eshkol::parser_detail::parse_quasiquoted_data_with_token;
using eshkol::parser_detail::parse_quasiquoted_list_internal;
using eshkol::parser_detail::parse_pattern;
// Stack space check: detect remaining stack and bail before overflow.
// Uses platform APIs to measure actual stack consumption rather than
// imposing an arbitrary depth limit.
/**
 * @brief Checks whether the current thread has enough remaining stack space
 * to safely resume a parser continuation.
 *
 * Uses platform-specific APIs (pthread stack introspection on macOS/Linux)
 * to measure how much of the thread's stack has actually been consumed,
 * rather than imposing an arbitrary recursion-depth limit. Reserves a fixed
 * @c STACK_SAFETY_MARGIN (64 KB) below the top of the stack.
 *
 * @return true if there is still more than the safety margin of stack space
 *         free (or the check is unsupported/unavailable on this platform,
 *         in which case it conservatively returns true); false if the
 *         thread is at risk of stack overflow and parsing should bail out.
 */
// check_stack_space defined in parser_internal.h

static bool parser_language_coverage_enabled() {
    static const bool enabled = [] {
        const char* dir = std::getenv("ESHKOL_LANGUAGE_COVERAGE_TRACE_DIR");
        return dir && *dir;
    }();
    return enabled;
}

static void trace_parser_dispatch(uint32_t line,
                                  uint32_t column,
                                  uint32_t operation,
                                  const char* name) {
    if (!parser_language_coverage_enabled()) return;
    eshkol_language_coverage_parse(
        g_parse_filename.c_str(), line, column, operation, name);
}

static void trace_parser_accept(uint32_t line,
                                uint32_t column,
                                uint32_t operation) {
    if (!parser_language_coverage_enabled()) return;
    eshkol_language_coverage_accept(
        g_parse_filename.c_str(), line, column, operation);
}

static void trace_parser_reject(uint32_t line,
                                uint32_t column,
                                uint32_t operation,
                                const char* name) {
    if (!parser_language_coverage_enabled()) return;
    eshkol_language_coverage_reject(
        g_parse_filename.c_str(), line, column, operation, name);
}

// SchemeTokenizer defined in parser_internal.h / parser_tokenizer.cpp

static ParserTask<eshkol_ast_t> parse_expression(SchemeTokenizer& tokenizer);

static ParserTask<eshkol_ast_t> parse_atom(const Token& token);
namespace eshkol::parser_detail {
ParserTask<eshkol_ast_t> parse_expression(SchemeTokenizer& tokenizer) {
    co_return (co_await ::parse_expression(tokenizer));
}
ParserTask<eshkol_ast_t> parse_atom(const Token& token) {
    co_return (co_await ::parse_atom(token));
}
void trace_parser_dispatch(uint32_t line, uint32_t column, uint32_t operation, const char* name) {
    ::trace_parser_dispatch(line, column, operation, name);
}
}  // namespace eshkol::parser_detail

/**
 * @brief Builds an eshkol_ast_t string-literal node from a C++ string.
 *
 * Copies @p value into the AST string owner (ast_strings.h) and wires it into the
 * AST via eshkol_ast_make_string(), stamping the node with the given
 * source @p line and @p column for diagnostics.
 */
static eshkol_ast_t make_parser_string_ast(const std::string& value,
                                           uint32_t line,
                                           uint32_t column) {
    eshkol_ast_t ast = {};
    stamp_node(ast, line, column);
    eshkol_ast_make_string(&ast, eshkol_ast_string_copy(value), value.length() + 1);
    return ast;
}

/**
 * @brief Builds an ESHKOL_VAR AST node referencing the symbol @p name.
 *
 * Copies @p name into the AST string owner for ast.variable.id and
 * stamps the node with @p line / @p column.
 */
static eshkol_ast_t make_parser_var_ast(const char* name,
                                        uint32_t line,
                                        uint32_t column) {
    eshkol_ast_t ast = {};
    ast.type = ESHKOL_VAR;
    stamp_node(ast, line, column);
    ast.variable.id = eshkol_ast_strdup(name);
    ast.variable.data = nullptr;
    return ast;
}

/**
 * @brief Builds an ESHKOL_CALL_OP AST node calling the function named @p name
 * with the given @p args.
 *
 * Synthesizes a variable-reference AST node for @p name as the callee and
 * copies @p args into a heap-allocated array, producing the same shape a
 * parsed `(name arg...)` form would produce. Used by the parser to inject
 * synthetic calls (e.g. to helper procedures such as "list", "format",
 * "string-append") that don't come directly from source text.
 */
static eshkol_ast_t make_parser_call_ast(const char* name,
                                         const std::vector<eshkol_ast_t>& args,
                                         uint32_t line,
                                         uint32_t column) {
    eshkol_ast_t ast = {};
    ast.type = ESHKOL_OP;
    stamp_node(ast, line, column);
    ast.operation.op = ESHKOL_CALL_OP;
    ast.operation.call_op.func = eshkol::frontend::ast_storage_new<eshkol_ast_t>();
    *ast.operation.call_op.func = make_parser_var_ast(name, line, column);
    ast.operation.call_op.num_vars = args.size();
    if (!args.empty()) {
        ast.operation.call_op.variables = eshkol::frontend::ast_storage_new_array<eshkol_ast_t>(args.size());
        for (size_t i = 0; i < args.size(); i++) {
            ast.operation.call_op.variables[i] = args[i];
        }
    } else {
        ast.operation.call_op.variables = nullptr;
    }
    return ast;
}

/* ───────────────────────── Reader syntax for macros (ADR-0026) ─────────────
 *
 * A macro use and a syntax-rules transformer are kept as the datum the reader
 * produced (inc/eshkol/frontend/syntax_datum.h). Macro expansion rewrites
 * datums and re-parses the result through this same parser, so an expansion
 * means what the same text means anywhere else. */

/** @brief True if symbol @p token is spelled @p keyword, ignoring any syntax
 *         color (ADR-0026): keyword grammar inside a form recognises the
 *         spelling a template wrote, like head dispatch does. */
// token_is_keyword and token_base defined in parser_internal.h


static eshkol::SyntaxDatum syntax_atom_from_token(const Token& token) {
    eshkol::SyntaxDatum datum;
    datum.kind = token.type == TOKEN_SYMBOL ? eshkol::SyntaxDatum::Kind::Symbol
                                            : eshkol::SyntaxDatum::Kind::Atom;
    datum.token_type = static_cast<int>(token.type);
    datum.text = token.value;
    datum.verbatim = token.verbatim;
    datum.interpolations = token.interpolations;
    datum.line = token.line;
    datum.column = token.column;
    return datum;
}

/**
 * @brief Read one datum whose first token is @p first; @p next yields the
 *        following tokens (a live tokenizer, or a recorded tape).
 * @return false (after reporting) on a malformed datum.
 */
template <typename NextToken>
static bool read_syntax_datum_from(NextToken& next, const Token& first,
                                   eshkol::SyntaxDatum& out) {
    using Kind = eshkol::SyntaxDatum::Kind;
    if (!check_stack_space()) {
        PARSE_ERROR_AT(first, "macro syntax nested too deeply");
        return false;
    }
    switch (first.type) {
        case TOKEN_EOF:
            PARSE_ERROR_AT(first, "unexpected end of input in macro syntax");
            return false;
        case TOKEN_RPAREN:
            PARSE_ERROR_AT(first, "unexpected ) in macro syntax");
            return false;
        case TOKEN_QUOTE:
        case TOKEN_BACKQUOTE:
        case TOKEN_COMMA:
        case TOKEN_COMMA_AT: {
            out = syntax_atom_from_token(first);
            out.kind = Kind::Prefix;
            out.items.emplace_back();
            return read_syntax_datum_from(next, next(), out.items.back());
        }
        case TOKEN_LPAREN:
        case TOKEN_VECTOR_START: {
            out = syntax_atom_from_token(first);
            out.kind = first.type == TOKEN_LPAREN ? Kind::List : Kind::Vector;
            while (true) {
                Token token = next();
                if (token.type == TOKEN_RPAREN) return true;
                if (out.kind == Kind::List && token_is_dot_delimiter(token) &&
                    !out.items.empty()) {
                    out.items.emplace_back();
                    if (!read_syntax_datum_from(next, next(), out.items.back()))
                        return false;
                    out.dotted = true;
                    Token close = next();
                    if (close.type != TOKEN_RPAREN) {
                        PARSE_ERROR_AT(close, "expected ) after dotted tail in macro syntax");
                        return false;
                    }
                    return true;
                }
                out.items.emplace_back();
                if (!read_syntax_datum_from(next, token, out.items.back())) return false;
            }
        }
        default:
            out = syntax_atom_from_token(first);
            return true;
    }
}

static bool read_syntax_datum(SchemeTokenizer& tokenizer, const Token& first,
                              eshkol::SyntaxDatum& out) {
    auto next = [&tokenizer]() { return tokenizer.nextToken(); };
    return read_syntax_datum_from(next, first, out);
}

/** @brief Append the tokens that spell @p datum to @p out, in reading order.
 *
 * This walk is natively recursive. The datum reader applies the same 64 KB
 * headroom margin at read time, so a datum READ from source cannot be deeper
 * than this walk can take; the guard here does not depend on that staying
 * true, so a datum from any other producer is reported rather than taking the
 * stack out. */
static void emit_syntax_tokens(const eshkol::SyntaxDatum& datum, std::vector<Token>& out) {
    using Kind = eshkol::SyntaxDatum::Kind;
    if (!check_stack_space()) {
        eshkol_error("macro syntax nested too deeply to spell out");
        return;
    }
    Token token{static_cast<TokenType>(datum.token_type), datum.text, 0,
                datum.line, datum.column};
    token.verbatim = datum.verbatim;
    token.interpolations = datum.interpolations;
    switch (datum.kind) {
        case Kind::Symbol:
            token.type = TOKEN_SYMBOL;
            out.push_back(token);
            return;
        case Kind::Atom:
            out.push_back(token);
            return;
        case Kind::Prefix:
            out.push_back(token);
            for (const auto& item : datum.items) emit_syntax_tokens(item, out);
            return;
        case Kind::List:
        case Kind::Vector: {
            if (datum.kind == Kind::List) {
                token.type = TOKEN_LPAREN;
                token.value = "(";
            }
            out.push_back(token);
            for (size_t i = 0; i < datum.items.size(); ++i) {
                if (datum.dotted && i + 1 == datum.items.size()) {
                    Token dot{TOKEN_SYMBOL, ".", 0, datum.items[i].line, datum.items[i].column};
                    out.push_back(dot);
                }
                emit_syntax_tokens(datum.items[i], out);
            }
            out.push_back(Token{TOKEN_RPAREN, ")", 0, datum.line, datum.column});
            return;
        }
    }
}

/* ── Algebraic-effect forms (ADR-0045) ──────────────────────────────────────
 * `define-effect`, `handle`, `handle-shallow` and `declare-effects` are
 * lowered by the one lowering both engines share (effect_syntax_core.h). This
 * adapter converts reader syntax to that neutral tree and back. Atoms keep the
 * datum they were read from (the lowering never makes new atoms); symbols and
 * lists the lowering introduces take the form's own position. */
static eshkol_syn* effect_datum_to_syn(const eshkol::SyntaxDatum& datum) {
    /* Natively recursive; same reasoning as emit_syntax_tokens above. */
    if (!check_stack_space()) {
        eshkol_error("effect form nested too deeply");
        return nullptr;
    }
    using Kind = eshkol::SyntaxDatum::Kind;
    eshkol_syn_kind kind = ESHKOL_SYN_ATOM;
    switch (datum.kind) {
        case Kind::Symbol: kind = ESHKOL_SYN_SYMBOL; break;
        case Kind::Atom: kind = ESHKOL_SYN_ATOM; break;
        case Kind::List: kind = ESHKOL_SYN_LIST; break;
        case Kind::Vector: kind = ESHKOL_SYN_VECTOR; break;
        case Kind::Prefix: kind = ESHKOL_SYN_PREFIX; break;
    }
    eshkol_syn* node = eshkol_syn_new(kind, datum.text.c_str(), &datum);
    if (!node) return nullptr;
    node->dotted = datum.dotted ? 1 : 0;
    for (const auto& item : datum.items) {
        if (!eshkol_syn_push(node, effect_datum_to_syn(item))) {
            eshkol_syn_free(node);
            return nullptr;
        }
    }
    return node;
}

static eshkol::SyntaxDatum effect_syn_to_datum(const eshkol_syn* node, uint32_t line,
                                               uint32_t column) {
    using Kind = eshkol::SyntaxDatum::Kind;
    const auto* origin = static_cast<const eshkol::SyntaxDatum*>(node->origin);
    eshkol::SyntaxDatum datum;
    if (origin && (node->kind == ESHKOL_SYN_ATOM || node->kind == ESHKOL_SYN_VECTOR ||
                   node->kind == ESHKOL_SYN_PREFIX || node->kind == ESHKOL_SYN_SYMBOL)) {
        datum.token_type = origin->token_type;
        datum.verbatim = origin->verbatim;
        datum.interpolations = origin->interpolations;
        datum.text = origin->text;
    }
    datum.line = origin ? origin->line : line;
    datum.column = origin ? origin->column : column;
    switch (node->kind) {
        case ESHKOL_SYN_SYMBOL: datum.kind = Kind::Symbol; datum.text = node->text; break;
        case ESHKOL_SYN_ATOM: datum.kind = Kind::Atom; break;
        case ESHKOL_SYN_PREFIX: datum.kind = Kind::Prefix; datum.text = node->text; break;
        case ESHKOL_SYN_LIST: datum.kind = Kind::List; datum.text = "("; break;
        case ESHKOL_SYN_VECTOR: datum.kind = Kind::Vector; break;
    }
    datum.dotted = node->dotted != 0;
    for (int i = 0; i < node->n_items; ++i)
        datum.items.push_back(effect_syn_to_datum(node->items[i], datum.line, datum.column));
    return datum;
}

/** @return 1 lowered into @p out, 0 not an effect form, -1 error in @p error. */
static int lower_effect_datum(const eshkol::SyntaxDatum& form, eshkol::SyntaxDatum& out,
                              std::string& error) {
    eshkol_syn* syn = effect_datum_to_syn(form);
    if (!syn) { error = "out of memory reading an effect form"; return -1; }
    if (eshkol_effect_form_of(syn) == ESHKOL_EFFECT_FORM_NONE) {
        eshkol_syn_free(syn);
        return 0;
    }
    char message[256];
    eshkol_syn* lowered = eshkol_effect_lower(syn, message, sizeof(message));
    eshkol_syn_free(syn);
    if (!lowered) { error = message; return -1; }
    out = effect_syn_to_datum(lowered, form.line, form.column);
    eshkol_syn_free(lowered);
    return 1;
}

/* Set when a form headed by an effect keyword turned out not to be one: the
 * re-parse of that same form is an ordinary call, not a second lowering. */
static thread_local bool g_effect_form_is_call = false;

/** @brief Read a `(syntax-rules [ellipsis] (literal ...) (pattern template) ...)`
 *         transformer whose opening `(` has been consumed. */
static bool read_syntax_rules(SchemeTokenizer& tokenizer, const Token& open,
                              eshkol_macro_def_t* macro, eshkol::MacroSyntax& syntax) {
    eshkol::SyntaxDatum spec;
    if (!read_syntax_datum(tokenizer, open, spec)) return false;
    if (spec.items.empty() || !spec.items[0].isSymbol() ||
        !eshkol_syntax_base_is(spec.items[0].text.c_str(), "syntax-rules")) {
        PARSE_ERROR_AT(open, "only syntax-rules transformers are supported");
        return false;
    }
    size_t next = 1;
    if (next < spec.items.size() && spec.items[next].isSymbol()) {
        syntax.ellipsis = spec.items[next].text;   // R7RS 4.3.2 custom ellipsis
        ++next;
    }
    if (next >= spec.items.size() || !spec.items[next].isList() || spec.items[next].dotted) {
        PARSE_ERROR_AT(open, "syntax-rules requires a literals list");
        return false;
    }
    for (const auto& literal : spec.items[next].items) {
        if (!literal.isSymbol()) {
            PARSE_ERROR_AT(open, "syntax-rules literals must be identifiers");
            return false;
        }
        syntax.literals.push_back(literal.text);
    }
    for (++next; next < spec.items.size(); ++next) {
        auto& rule = spec.items[next];
        if (!rule.isList() || rule.dotted || rule.items.size() != 2 ||
            !rule.items[0].isList() || rule.items[0].items.empty()) {
            PARSE_ERROR_AT(open, "syntax-rules rule must be ((keyword pattern ...) template)");
            return false;
        }
        syntax.rules.emplace_back(std::move(rule.items[0]), std::move(rule.items[1]));
    }
    macro->literals = nullptr;
    macro->num_literals = syntax.literals.size();
    if (!syntax.literals.empty()) {
        macro->literals = eshkol::frontend::ast_storage_new_array<char*>(syntax.literals.size());
        for (size_t i = 0; i < syntax.literals.size(); ++i)
            macro->literals[i] = eshkol_ast_strdup(syntax.literals[i].c_str());
    }
    // The rules live in the syntax table (syntax_macro()), as reader syntax;
    // the public record carries the keyword and literals only.
    macro->rules = nullptr;
    macro->num_rules = 0;
    return true;
}

struct KeywordFormal {
    std::string keyword;
    std::string parameter;
    uint32_t line;
    uint32_t column;
};

/**
 * @brief Generates a unique synthetic parameter name for the "rest" argument
 * that collects keyword arguments not bound to an explicit formal.
 *
 * The name is derived from @p line and @p column so it cannot collide with
 * any other synthetic or user-written identifier at a different source
 * location.
 */
static std::string make_keyword_rest_name(uint32_t line, uint32_t column) {
    return ESHKOL_SYNTAX_DESUGAR_PREFIX "kw_rest_" + std::to_string(line) + "_" +
           std::to_string(column);
}

/**
 * @brief Checks whether @p keyword already appears among @p formals.
 *
 * Used to detect duplicate `#:keyword` formal parameters in a lambda/define
 * argument list.
 */
static bool has_keyword_formal(const std::vector<KeywordFormal>& formals,
                               const std::string& keyword) {
    for (const KeywordFormal& formal : formals) {
        if (formal.keyword == keyword) return true;
    }
    return false;
}

/**
 * @brief Builds an AST node equivalent to `(quote name)` for the symbol
 * @p name.
 *
 * Wraps a synthesized ESHKOL_VAR node for @p name in an ESHKOL_QUOTE_OP,
 * so the symbol evaluates to itself rather than being looked up as a
 * variable. Used e.g. to embed keyword-formal names as quoted symbol
 * literals in synthesized validation calls.
 */
static eshkol_ast_t make_parser_quoted_symbol_ast(const std::string& name,
                                                  uint32_t line,
                                                  uint32_t column) {
    eshkol_ast_t sym_var = make_parser_var_ast(name.c_str(), line, column);

    eshkol_ast_t ast = {};
    ast.type = ESHKOL_OP;
    stamp_node(ast, line, column);
    ast.operation.op = ESHKOL_QUOTE_OP;
    ast.operation.call_op.func = nullptr;
    ast.operation.call_op.num_vars = 1;
    ast.operation.call_op.variables = eshkol::frontend::ast_storage_new_array<eshkol_ast_t>(1);
    ast.operation.call_op.variables[0] = sym_var;
    return ast;
}

/**
 * @brief Builds a `(list 'kw1 'kw2 ...)` AST node enumerating the allowed
 * keywords from @p formals.
 *
 * Used to synthesize the second argument of a `(__keyword-args-validate
 * rest allowed-list)` call so unrecognized `#:keyword` arguments can be
 * rejected at run time.
 */
static eshkol_ast_t make_keyword_allowed_list_ast(
    const std::vector<KeywordFormal>& formals,
    uint32_t line,
    uint32_t column) {
    std::vector<eshkol_ast_t> args;
    args.reserve(formals.size());
    for (const KeywordFormal& formal : formals) {
        args.push_back(make_parser_quoted_symbol_ast(formal.keyword,
                                                     formal.line,
                                                     formal.column));
    }
    return make_parser_call_ast("list", args, line, column);
}

/**
 * @brief Builds a single `(name . value)` cons-cell AST node representing
 * one let-binding.
 *
 * @p name becomes an ESHKOL_VAR node stored in the car; @p value (already
 * a parsed/synthesized AST) is stored in the cdr.
 */
static eshkol_ast_t make_parser_binding_ast(const char* name,
                                            eshkol_ast_t value,
                                            uint32_t line,
                                            uint32_t column) {
    eshkol_ast_t binding = {};
    binding.type = ESHKOL_CONS;
    stamp_node(binding, line, column);
    binding.cons_cell.car = eshkol::frontend::ast_storage_new<eshkol_ast_t>();
    *binding.cons_cell.car = make_parser_var_ast(name, line, column);
    binding.cons_cell.cdr = eshkol::frontend::ast_storage_new<eshkol_ast_t>();
    *binding.cons_cell.cdr = value;
    return binding;
}

/**
 * @brief Wraps @p body in a synthesized `let` that destructures keyword
 * arguments (`#:key val ...`) collected in @p rest_param into their
 * matching @p formals.
 *
 * For each keyword formal, generates a binding that calls the
 * `__keyword-arg` helper against @p rest_param to fetch that keyword's
 * value. When @p validate_rest is true, prepends a call to
 * `__keyword-args-validate` (via an ESHKOL_SEQUENCE_OP) that raises an
 * error if @p rest_param contains any keyword not present in @p formals.
 * If @p formals is empty, returns @p body unchanged.
 *
 * @param formals        Keyword formal parameters to bind (keyword name,
 *                        local parameter name, and source location).
 * @param rest_param      Name of the synthetic rest-argument variable
 *                        (see make_keyword_rest_name()) holding the raw
 *                        keyword-argument list at run time.
 * @param body            Original lambda/define body to wrap.
 * @param validate_rest   Whether to emit a run-time check rejecting
 *                        unknown keywords.
 * @param line, column    Source location used for the synthesized nodes.
 * @return The original @p body when there are no keyword formals,
 *         otherwise a synthesized ESHKOL_LET_OP node.
 */
static eshkol_ast_t wrap_keyword_formal_body(
    const std::vector<KeywordFormal>& formals,
    const char* rest_param,
    eshkol_ast_t body,
    bool validate_rest,
    uint32_t line,
    uint32_t column) {
    if (formals.empty()) return body;

    eshkol_ast_t ast = {};
    ast.type = ESHKOL_OP;
    stamp_node(ast, line, column);
    ast.operation.op = ESHKOL_LET_OP;
    ast.operation.let_op.num_bindings = formals.size();
    ast.operation.let_op.bindings = eshkol::frontend::ast_storage_new_array<eshkol_ast_t>(formals.size());
    ast.operation.let_op.name = nullptr;
    ast.operation.let_op.binding_types = nullptr;

    for (size_t i = 0; i < formals.size(); i++) {
        const KeywordFormal& formal = formals[i];
        std::vector<eshkol_ast_t> args;
        args.push_back(make_parser_var_ast(rest_param, formal.line, formal.column));
        args.push_back(make_parser_quoted_symbol_ast(formal.keyword,
                                                     formal.line,
                                                     formal.column));
        eshkol_ast_t value =
            make_parser_call_ast("__keyword-arg", args, formal.line, formal.column);
        ast.operation.let_op.bindings[i] =
            make_parser_binding_ast(formal.parameter.c_str(), value,
                                    formal.line, formal.column);
    }

    if (validate_rest) {
        std::vector<eshkol_ast_t> validation_args;
        validation_args.push_back(make_parser_var_ast(rest_param, line, column));
        validation_args.push_back(make_keyword_allowed_list_ast(formals, line, column));
        eshkol_ast_t validation =
            make_parser_call_ast("__keyword-args-validate", validation_args, line, column);

        eshkol_ast_t sequence = {};
        sequence.type = ESHKOL_OP;
        stamp_node(sequence, line, column);
        sequence.operation.op = ESHKOL_SEQUENCE_OP;
        sequence.operation.sequence_op.num_expressions = 2;
        sequence.operation.sequence_op.expressions = eshkol::frontend::ast_storage_new_array<eshkol_ast_t>(2);
        sequence.operation.sequence_op.expressions[0] = validation;
        sequence.operation.sequence_op.expressions[1] = body;
        body = sequence;
    }

    ast.operation.let_op.body = eshkol::frontend::ast_storage_new<eshkol_ast_t>();
    *ast.operation.let_op.body = body;
    return ast;
}

/**
 * @brief Returns true if @p value is empty or contains only whitespace
 * characters.
 */
static bool is_blank_string(const std::string& value) {
    for (char c : value) {
        if (!std::isspace(static_cast<unsigned char>(c))) return false;
    }
    return true;
}

/**
 * @brief Parses the Scheme expression embedded in a `~{...}`-style string
 * interpolation placeholder and wraps it in a `(format "~a" expr)` call.
 *
 * @p source is the raw text between the interpolation delimiters. Rejects
 * blank/empty expressions and expressions that don't parse to exactly one
 * complete form (any trailing tokens after the first expression are an
 * error). @p token is used only for diagnostic source-location reporting.
 *
 * @return The synthesized `(format "~a" expr)` call AST, or an
 *         ESHKOL_INVALID node (with an error already reported) on failure.
 */
#include "parser_atoms.inc"
#include "parser_r7rs.inc"
static thread_local bool g_parse_toplevel_form = false;

namespace eshkol {
ToplevelFormParseScope::ToplevelFormParseScope() : previous_(g_parse_toplevel_form) {
    g_parse_toplevel_form = true;
}
ToplevelFormParseScope::~ToplevelFormParseScope() { g_parse_toplevel_form = previous_; }

static void splice_toplevel_form(const eshkol_ast_t& form, std::vector<eshkol_ast_t>& out) {
    if (form.type == ESHKOL_OP && form.operation.op == ESHKOL_SEQUENCE_OP) {
        for (uint64_t i = 0; i < form.operation.sequence_op.num_expressions; ++i)
            splice_toplevel_form(form.operation.sequence_op.expressions[i], out);
        return;
    }
    out.push_back(form);
}

void splice_toplevel_forms(std::vector<eshkol_ast_t>& forms) {
    std::vector<eshkol_ast_t> spliced;
    spliced.reserve(forms.size());
    for (const auto& form : forms) splice_toplevel_form(form, spliced);
    forms = std::move(spliced);
}
} // namespace eshkol

// Scan direct leading definitions in a body, or the binding list of
// letrec/letrec*. Work on the current token stream and replay each token.
static bool pending_value_match(SchemeTokenizer& tokenizer, bool definitions) {
    if (tokenizer.lexicalMatch()) return true;
    std::vector<Token> consumed;
    auto next = [&]() {
        Token t = tokenizer.nextToken();
        consumed.push_back(t);
        return t;
    };
    auto skip_balanced = [&](size_t level) -> bool {
        while (level) {
            Token t = next();
            if (t.type == TOKEN_EOF) return false;
            if (t.type == TOKEN_LPAREN || t.type == TOKEN_VECTOR_START) ++level;
            else if (t.type == TOKEN_RPAREN) --level;
        }
        return true;
    };
    bool found = false;
    auto scan_seq = [&](const auto& self, bool in_begin) -> bool {
        for (;;) {
            Token start = next();
            if (in_begin && start.type == TOKEN_RPAREN) return true;
            if (start.type != TOKEN_LPAREN) return false;
            Token name = next();
            if (definitions) {
                if (name.type == TOKEN_SYMBOL && name.value == "begin") {
                    if (!self(self, true)) return false;
                    if (found) return true;
                    continue;
                }
                if (name.type != TOKEN_SYMBOL || name.value != "define") return false;
                name = next();
                if (name.type == TOKEN_LPAREN) name = next();
            }
            if (name.type != TOKEN_SYMBOL) return false;
            if (name.value == "match") { found = true; return true; }
            size_t level = definitions && consumed.size() >= 2 &&
                consumed[consumed.size()-2].type == TOKEN_LPAREN ? 2 : 1;
            if (!skip_balanced(level)) return false;
        }
    };
    scan_seq(scan_seq, false);
    for (auto i = consumed.rbegin(); i != consumed.rend(); ++i) tokenizer.pushBack(*i);
    return found;
}

static ParserTask<eshkol_ast_t> parse_list(SchemeTokenizer& tokenizer) {
    eshkol_ast_t ast = {};  // Zero-initialize all fields
    // Consume the top-level-form flag before anything nested is parsed.
    const bool toplevel_form = g_parse_toplevel_form;
    g_parse_toplevel_form = false;
    // Consumed the same way: it applies to this list only, never a nested one.
    const bool effect_form_is_call = g_effect_form_is_call;
    g_effect_form_is_call = false;
    ast.type = ESHKOL_OP;
    std::vector<eshkol_ast_t> elements;

    Token token = tokenizer.nextToken();
    const Token head_token = token;
    // Set source location from first token in the list
    stamp_node(ast, token.line, token.column);
    // Nodes synthesised while lowering this form (internal-define letrec*,
    // body sequences, named-let/do/case/record-type expansions, ...) are
    // born with the form's own location, the same one stamped above.
    EshkolAstBirthLocationScope birth_location(token.line, token.column);

    // Resolve explicit syntax bindings before lowering keyword grammar. Keep
    // unrelated streams (stdlib, imports, user program) separate: a user macro
    // must not retroactively reinterpret a previously parsed library form.
    //
    // A macro use is kept as reader syntax (ADR-0026): its operands are not
    // code until the transformer has rewritten them, so they are read as
    // datums, never parsed as expressions here.
    if (token.type == TOKEN_SYMBOL && tokenizer.isMacroName(token.value)) {
        eshkol::SyntaxDatum use;
        tokenizer.pushBack(token);
        Token open = head_token;
        open.type = TOKEN_LPAREN;
        open.value = "(";
        if (!read_syntax_datum(tokenizer, open, use)) {
            ast.type = ESHKOL_INVALID;
            co_return ast;
        }
        eshkol_ast_t call = make_parser_call_ast(use.items[0].text.c_str(), {},
                                                 token.line, token.column);
        if (call.node_id == ESHKOL_NODE_ID_NONE) {
            PARSE_ERROR_AT(token, "node identity space exhausted recording a macro use");
            ast.type = ESHKOL_INVALID;
            co_return ast;
        }
        eshkol::syntax_record_use(call.node_id, std::move(use));
        co_return call;
    }
    // HoTT kernel forms (ADR-0043): their operands are kernel syntax, kept as
    // the reader datum for the cubical kernel, never parsed as expressions.
    if (token.type == TOKEN_SYMBOL && (token.value == "hott" || token.value == "hott-eval")) {
        eshkol::SyntaxDatum form;
        tokenizer.pushBack(token);
        Token open = head_token;
        open.type = TOKEN_LPAREN;
        open.value = "(";
        if (!read_syntax_datum(tokenizer, open, form)) {
            ast.type = ESHKOL_INVALID;
            co_return ast;
        }
        if (ast.node_id == ESHKOL_NODE_ID_NONE) {
            PARSE_ERROR_AT(token, "node identity space exhausted recording a HoTT form");
            ast.type = ESHKOL_INVALID;
            co_return ast;
        }
        ast.operation.op = ESHKOL_HOTT_OP;
        ast.operation.hott_op.is_eval = token.value == "hott-eval" ? 1 : 0;
        trace_parser_dispatch(head_token.line, head_token.column,
                              static_cast<uint32_t>(ESHKOL_HOTT_OP),
                              token.value.c_str());
        trace_parser_accept(head_token.line, head_token.column,
                            static_cast<uint32_t>(ESHKOL_HOTT_OP));
        eshkol::syntax_record_use(ast.node_id, std::move(form));
        co_return ast;
    }
    // Algebraic-effect forms (ADR-0045): read as syntax, lowered by the shared
    // lowering, and the lowered form parsed in its place. A user macro of the
    // same name was handled just above and takes precedence.
    if (token.type == TOKEN_SYMBOL && !effect_form_is_call &&
        eshkol_effect_keyword(token.value.c_str()) &&
        !eshkol_syntax_is_colored(token.value.c_str())) {
        eshkol::SyntaxDatum form;
        tokenizer.pushBack(token);
        Token open = head_token;
        open.type = TOKEN_LPAREN;
        open.value = "(";
        if (!read_syntax_datum(tokenizer, open, form)) {
            ast.type = ESHKOL_INVALID;
            co_return ast;
        }
        eshkol::SyntaxDatum lowered;
        std::string error;
        const int status = lower_effect_datum(form, lowered, error);
        if (status < 0) {
            PARSE_ERROR_AT(token, "%s", error.c_str());
            ast.type = ESHKOL_INVALID;
            co_return ast;
        }
        if (status > 0) {
            trace_parser_dispatch(head_token.line, head_token.column,
                                  static_cast<uint32_t>(ESHKOL_CALL_OP),
                                  token.value.c_str());
            if (token.value == "define-effect" || token.value == "declare-effects") {
                trace_parser_accept(head_token.line, head_token.column,
                                    static_cast<uint32_t>(ESHKOL_CALL_OP));
            }
        }
        g_effect_form_is_call = status == 0;
        std::set<std::string> names = g_parser_macro_names ? *g_parser_macro_names
                                                           : std::set<std::string>{};
        eshkol_ast_t result;
        if (toplevel_form) {
            eshkol::ToplevelFormParseScope toplevel_scope;
            result = eshkol::parse_syntax_datum(status > 0 ? lowered : form, names);
        } else {
            result = eshkol::parse_syntax_datum(status > 0 ? lowered : form, names);
        }
        g_effect_form_is_call = false;
        co_return result;
    }
    // A head that a macro expansion colored names whatever its spelling meant
    // where the macro was defined (ADR-0026). Keyword grammar dispatches on the
    // spelling; an ordinary call keeps the colored identifier so the expander
    // can resolve it in the definition environment. It is never a use-site
    // macro: a definition-site macro keyword was already emitted as an alias.
    std::string colored_head;
    if (token.type == TOKEN_SYMBOL && eshkol_syntax_is_colored(token.value.c_str())) {
        colored_head = token.value;
        decolor_symbol_token(token);
    }
    const bool syntax_scope = token.type == TOKEN_SYMBOL &&
        (token.value == "lambda" || token.value == "let" || token.value == "let*" ||
         token.value == "letrec" || token.value == "letrec*" ||
         token.value == "let-syntax" || token.value == "letrec-syntax" ||
         (token.value == "define" && tokenizer.peekToken().type == TOKEN_LPAREN));
    SchemeTokenizer::MacroScope macro_scope(tokenizer, syntax_scope);
    
    // Empty list (ESH-0217).
    //
    // A bare () reaching this point is a standalone datum/argument-position
    // value — e.g. a macro-call argument like (flatten2 () (1 2)), or any
    // other spot the ordinary expression parser is asked to parse a value.
    // Binding/formal lists such as (let () ...) and (lambda () ...) never
    // reach this branch: each of those checks for TOKEN_RPAREN itself,
    // immediately after consuming its own '(', before ever delegating to
    // parse_list/parse_expression, so they are unaffected by this change.
    //
    // Previously this returned a bespoke ESHKOL_INVALID_OP sentinel node,
    // which is a *different AST shape* from every other route to the empty
    // list. (quote ()), '(), and an explicit (list) call all lower to a
    // CALL_OP invoking "list" with zero arguments (see
    // parse_quoted_list_internal and make_parser_call_ast) — the quoted
    // spellings additionally wrap that CALL_OP in ESHKOL_QUOTE_OP, but the
    // payload underneath is the same zero-arg "list" call every route
    // shares. Structural consumers that recognize "an empty/unquoted list
    // argument" by that CALL_OP shape — most importantly macro-call
    // argument pattern matching, which is how a caller-supplied argument
    // like the () in (flatten2 () (1 2)) is inspected against a list
    // pattern such as (a ...) — never recognized ESHKOL_INVALID_OP, so a
    // bare () silently failed to pattern-match a spot that an explicit
    // (list) (an empty list built the "long way") already matched fine.
    // Building the identical zero-arg (list) CALL_OP here — rather than
    // wrapping it in ESHKOL_QUOTE_OP — keeps bare () indistinguishable
    // from (list) for exactly this structural inspection, instead of
    // opting it out of the same treatment via a quote wrapper that no
    // other unquoted list argument gets. codegen already special-cases
    // the "list" callee by name (EshkolLLVMCodeGen::codegenCall /
    // CollectionCodegen::list) independent of whether a "list" symbol is
    // actually bound, so this holds even under --no-stdlib. (() used as a
    // call head, e.g. (() 1 2), still flows into the "first element is an
    // expression" branch below unchanged — it now calls the nil value
    // produced by (list) instead of an ESHKOL_INVALID_OP node, which still
    // fails at runtime with a normal "not callable" error rather than a
    // parser-level distinction, consistent with R7RS treating () as an
    // error outside quote.)
    if (token.type == TOKEN_RPAREN) {
        ast = make_parser_call_ast("list", {}, token.line, token.column);
        co_return ast;
    }

    // Handle case where first element is a lambda or other expression (e.g., ((lambda ...) ...))
    if (token.type == TOKEN_LPAREN) {
        // Parse the first element as an expression (could be lambda, function call, etc.)
        eshkol_ast_t func_expr = (co_await parse_list(tokenizer));
        if (func_expr.type == ESHKOL_INVALID) {
            ast.type = ESHKOL_INVALID;
            co_return ast;
        }
        
        // Parse remaining elements as arguments
        while (true) {
            token = tokenizer.nextToken();
            if (token.type == TOKEN_RPAREN) break;
            if (token.type == TOKEN_EOF) {
                PARSE_ERROR_AT(token, "unexpected end of input in list");
                ast.type = ESHKOL_INVALID;
                co_return ast;
            }
            
            // Use parse_expression for full expression support in arguments
            tokenizer.pushBack(token);
            eshkol_ast_t element = (co_await parse_expression(tokenizer));
            if (element.type == ESHKOL_INVALID) {
                ast.type = ESHKOL_INVALID;
                co_return ast;
            }
            elements.push_back(element);
        }

        // Set up as a function call with the lambda/expression as the function
        ast.operation.op = ESHKOL_CALL_OP;
        ast.operation.call_op.func = eshkol::frontend::ast_storage_new<eshkol_ast_t>();
        *ast.operation.call_op.func = func_expr;
        
        ast.operation.call_op.num_vars = elements.size();
        if (ast.operation.call_op.num_vars > 0) {
            ast.operation.call_op.variables = eshkol::frontend::ast_storage_new_array<eshkol_ast_t>(ast.operation.call_op.num_vars);
            for (size_t i = 0; i < ast.operation.call_op.num_vars; i++) {
                ast.operation.call_op.variables[i] = elements[i];
            }
        } else {
            ast.operation.call_op.variables = nullptr;
        }
        
        co_return ast;
    }

    // Handle type annotation: (: name type)
    if (token.type == TOKEN_COLON) {
        trace_parser_dispatch(token.line, token.column,
                              static_cast<uint32_t>(ESHKOL_TYPE_ANNOTATION_OP),
                              ":");
        // Parse: (: name type-expression)
        Token name_token = tokenizer.nextToken();
        if (name_token.type != TOKEN_SYMBOL) {
            PARSE_ERROR_AT(token, "expected identifier after : in type annotation");
            ast.type = ESHKOL_INVALID;
            co_return ast;
        }

        hott_type_expr_t* type_expr = (co_await parseTypeExpression(tokenizer));
        if (!type_expr) {
            PARSE_ERROR_AT(token, "failed to parse type expression in type annotation");
            ast.type = ESHKOL_INVALID;
            co_return ast;
        }

        Token rparen = tokenizer.nextToken();
        if (rparen.type != TOKEN_RPAREN) {
            PARSE_ERROR_AT(token, "expected ) after type annotation");
            hott_free_type_expr(type_expr);
            ast.type = ESHKOL_INVALID;
            co_return ast;
        }

        // Set up type annotation operation
        ast.operation.op = ESHKOL_TYPE_ANNOTATION_OP;
        ast.operation.type_annotation_op.name = eshkol_ast_string_copy(name_token.value);
        ast.operation.type_annotation_op.type_expr = type_expr;

        eshkol_debug("Parsed type annotation for '%s'", name_token.value.c_str());
        co_return ast;
    }

    // Handle expression-level type ascription: (the <type> <expr>)
    //
    // This is a checked cast: it asserts <expr> has <type> to the type checker
    // (letting a value recovered from a dynamic container — e.g.
    // (the string (cdr (assoc key alist))) — satisfy a typed parameter without
    // reconstruction) and is a pure no-op at runtime, evaluating exactly to
    // <expr>. `the` is only special in head position; used as an ordinary
    // identifier elsewhere it is unaffected.
    if (token.type == TOKEN_SYMBOL && token.value == "the") {
        // Look ahead: (the <type> <expr>). We must not steal the identifier
        // `the` when it heads something that is not a type ascription (e.g. a
        // user procedure named `the`); in that case fall through to the
        // ordinary call path below. An ascription's second element is a type:
        // either a parenthesised type form `(vector any)` or a bare type name.
        // A bare non-type symbol keeps `the` an ordinary call head.
        //
        // Bare names are recognised through the type system's canonical registry
        // (eshkol::hott::isBuiltinTypeName) — the same registry that populates
        // the type environment's name table and drives parsePrimitiveType above.
        // A second hand-maintained allow-list lived here, and omitting `number`
        // from it is exactly what made `(the number 3)` the parse error "Unknown
        // function: the" while `(the string s)` worked.
        Token t2 = tokenizer.peekToken();  // non-destructive (pushes back)
        bool looks_like_ascription =
            (t2.type == TOKEN_LPAREN) ||
            (t2.type == TOKEN_SYMBOL && eshkol::hott::isBuiltinTypeName(token_base(t2)));
        if (looks_like_ascription) {
            hott_type_expr_t* type_expr = (co_await parseTypeExpression(tokenizer));
            if (!type_expr) {
                PARSE_ERROR_AT(token, "failed to parse type expression in (the ...) ascription");
                ast.type = ESHKOL_INVALID;
                co_return ast;
            }
            eshkol_ast_t inner = (co_await parse_expression(tokenizer));
            if (inner.type == ESHKOL_INVALID) {
                hott_free_type_expr(type_expr);
                ast.type = ESHKOL_INVALID;
                co_return ast;
            }
            Token rparen = tokenizer.nextToken();
            if (rparen.type != TOKEN_RPAREN) {
                PARSE_ERROR_AT(token, "expected ) after (the type expr) ascription");
                hott_free_type_expr(type_expr);
                ast.type = ESHKOL_INVALID;
                co_return ast;
            }
            ast.type = ESHKOL_OP;
            ast.operation.op = ESHKOL_THE_OP;
            ast.operation.the_op.type_expr = type_expr;
            ast.operation.the_op.expr = eshkol::frontend::ast_storage_new<eshkol_ast_t>(inner);
            co_return ast;
        }
        // else: not an ascription — fall through to ordinary symbol handling.
    }

    // Quantum regions (ADR-0048) are syntax over define, lambda and the
    // core.quantum procedure call-with-quantum-region, rewritten here at the
    // token level so every later stage (macro expansion, the checker, both
    // engines) sees only ordinary forms:
    //   (define-quantum-region R (name . formals) [: type] body ...)
    //     => (define (name . formals) [: type]
    //          (call-with-quantum-region (lambda ((R : qregion)) body ...)))
    //   (with-quantum-region (R) body ...)
    //     => (call-with-quantum-region (lambda ((R : qregion)) body ...))
    // The body's own tokens keep their positions and tape indices.
    if (token.type == TOKEN_SYMBOL &&
        (token_base(token) == "define-quantum-region" || token_base(token) == "with-quantum-region")) {
        const bool is_define = token_base(token) == "define-quantum-region";
        const std::string form = is_define ? "define-quantum-region" : "with-quantum-region";
        std::vector<Token> rest;
        int depth = 0;
        while (true) {
            Token t = tokenizer.nextToken();
            if (t.type == TOKEN_EOF) {
                PARSE_ERROR_AT(token, "unexpected end of input in %s", form.c_str());
                ast.type = ESHKOL_INVALID;
                co_return ast;
            }
            if (t.type == TOKEN_LPAREN || t.type == TOKEN_VECTOR_START) ++depth;
            if (t.type == TOKEN_RPAREN) {
                if (depth == 0) { rest.push_back(t); break; }
                --depth;
            }
            rest.push_back(t);
        }
        const auto synth = [&](TokenType type, const char* value) {
            Token k{type, value, token.pos, token.line, token.column};
            k.index = 0;  // not on the tape: never a macro re-read anchor
            return k;
        };
        // index just past the balanced datum that starts at rest[i]
        const auto datum_end = [&](size_t i) -> size_t {
            if (i >= rest.size()) return i;
            if (rest[i].type != TOKEN_LPAREN && rest[i].type != TOKEN_VECTOR_START) return i + 1;
            int d = 0;
            for (size_t j = i; j < rest.size(); ++j) {
                if (rest[j].type == TOKEN_LPAREN || rest[j].type == TOKEN_VECTOR_START) ++d;
                else if (rest[j].type == TOKEN_RPAREN && --d == 0) return j + 1;
            }
            return rest.size();
        };
        std::vector<Token> out;
        size_t body_start = 0;
        Token region_name;
        if (is_define) {
            if (rest.size() < 3 || rest[0].type != TOKEN_SYMBOL || rest[1].type != TOKEN_LPAREN) {
                PARSE_ERROR_AT(token, "define-quantum-region expects a region name and a procedure header: "
                               "(define-quantum-region R (name formals ...) body ...)");
                ast.type = ESHKOL_INVALID;
                co_return ast;
            }
            region_name = rest[0];
            const size_t header_end = datum_end(1);
            out.push_back(synth(TOKEN_SYMBOL, "define"));
            for (size_t j = 1; j < header_end; ++j) out.push_back(rest[j]);
            body_start = header_end;
            if (body_start < rest.size() && rest[body_start].type == TOKEN_COLON) {
                const size_t type_end = datum_end(body_start + 1);
                for (size_t j = body_start; j < type_end; ++j) out.push_back(rest[j]);
                body_start = type_end;
            }
            out.push_back(synth(TOKEN_LPAREN, "("));
        } else {
            if (rest.size() < 4 || rest[0].type != TOKEN_LPAREN || rest[1].type != TOKEN_SYMBOL ||
                rest[2].type != TOKEN_RPAREN) {
                PARSE_ERROR_AT(token, "with-quantum-region expects (R) then a body: (with-quantum-region (R) body ...)");
                ast.type = ESHKOL_INVALID;
                co_return ast;
            }
            region_name = rest[1];
            body_start = 3;
        }
        if (body_start + 1 >= rest.size()) {
            PARSE_ERROR_AT(token, "%s requires a body", form.c_str());
            ast.type = ESHKOL_INVALID;
            co_return ast;
        }
        out.push_back(synth(TOKEN_SYMBOL, "call-with-quantum-region"));
        out.push_back(synth(TOKEN_LPAREN, "("));
        out.push_back(synth(TOKEN_SYMBOL, "lambda"));
        out.push_back(synth(TOKEN_LPAREN, "("));
        out.push_back(synth(TOKEN_LPAREN, "("));
        out.push_back(region_name);
        out.push_back(synth(TOKEN_COLON, ":"));
        out.push_back(synth(TOKEN_SYMBOL, "qregion"));
        out.push_back(synth(TOKEN_RPAREN, ")"));
        out.push_back(synth(TOKEN_RPAREN, ")"));
        for (size_t j = body_start; j + 1 < rest.size(); ++j) out.push_back(rest[j]);
        out.push_back(synth(TOKEN_RPAREN, ")"));      // lambda
        if (is_define) out.push_back(synth(TOKEN_RPAREN, ")"));  // call
        out.push_back(rest.back());                    // the form's own ')'
        for (auto it = out.rbegin(); it != out.rend(); ++it) tokenizer.pushBack(*it);
        token = tokenizer.nextToken();
    }

    // First element should determine the operation
    if (token.type == TOKEN_SYMBOL) {
        std::string first_symbol = token.value;  // Store the function name
        ast.operation.op = (colored_head.empty() && token.value == "match" &&
                            tokenizer.lexicalMatch())
            ? ESHKOL_CALL_OP : get_operator_type(token.value);
        trace_parser_dispatch(token.line, token.column,
                              static_cast<uint32_t>(ast.operation.op),
                              first_symbol.c_str());

#include "parser_forms_core.inc"
#include "parser_forms_r7rs_macros.inc"
#include "parser_forms_ad_systems.inc"
                ast.type = ESHKOL_INVALID;
                co_return ast;
            }

            // ESH-0094: pushBack + parse_expression handles quote, quasiquote
            // and #(...) vector tokens uniformly in the non-symbol-head list
            // element position (the bolt-on TOKEN_QUOTE branch missed `/,/#()).
            tokenizer.pushBack(token);
            eshkol_ast_t element = (co_await parse_expression(tokenizer));
            if (element.type == ESHKOL_INVALID) {
                ast.type = ESHKOL_INVALID;
                co_return ast;
            }
            elements.push_back(element);
        }

        // Create as CALL_OP structure: func=first_elem, variables=rest
        ast.operation.op = ESHKOL_CALL_OP;
        ast.operation.call_op.func = eshkol::frontend::ast_storage_new<eshkol_ast_t>();
        *ast.operation.call_op.func = first_elem;

        ast.operation.call_op.num_vars = elements.size();
        if (ast.operation.call_op.num_vars > 0) {
            ast.operation.call_op.variables = eshkol::frontend::ast_storage_new_array<eshkol_ast_t>(ast.operation.call_op.num_vars);
            for (size_t i = 0; i < ast.operation.call_op.num_vars; i++) {
                ast.operation.call_op.variables[i] = elements[i];
            }
        } else {
            ast.operation.call_op.variables = nullptr;
        }
    }

    co_return ast;
}
#include "parser_stream.inc"
