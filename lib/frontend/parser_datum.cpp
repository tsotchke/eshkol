/*
 * Copyright (C) tsotchke
 *
 * SPDX-License-Identifier: MIT
 *
 * Quoted/quasiquoted datum parsers and match pattern parser
 * (extracted from parser.cpp).
 */
#include "parser_internal.h"
#include "ast_storage.h"
#include <eshkol/frontend/ast_strings.h>

#include <algorithm>
#include <string>
#include <vector>

namespace eshkol::parser_detail {

static eshkol_ast_t make_parser_quoted_symbol_ast(const std::string& name,
                                                  uint32_t line,
                                                  uint32_t column) {
    eshkol_ast_t sym_var = {};
    sym_var.type = ESHKOL_VAR;
    stamp_node(sym_var, line, column);
    sym_var.variable.id = eshkol_ast_strdup(name.c_str());
    sym_var.variable.data = nullptr;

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

// Parse quoted data - allows any expression including data lists like (1 2 3)
// Helper: build a (cons car cdr) CALL_OP node used by both quoted and
// quasiquoted list parsers when they encounter a dotted-pair tail.
/**
 * @brief Builds a `(cons @p car_ast @p cdr_ast)` CALL_OP AST node.
 *
 * Shared helper used by the quoted- and quasiquoted-list parsers to
 * represent a dotted-pair tail, e.g. `'(a b . c)` lowers to
 * `(cons a (cons b c))`.
 */
static eshkol_ast_t make_cons_call(eshkol_ast_t car_ast, eshkol_ast_t cdr_ast) {
    eshkol_ast_t ast = {};
    ast.type = ESHKOL_OP;
    stamp_node(ast, car_ast.line, car_ast.column);
    ast.operation.op = ESHKOL_CALL_OP;
    ast.operation.call_op.func = eshkol::frontend::ast_storage_new<eshkol_ast_t>();
    ast.operation.call_op.func->type = ESHKOL_VAR;
    stamp_node(*ast.operation.call_op.func, car_ast.line, car_ast.column);
    ast.operation.call_op.func->variable.id = eshkol_ast_strdup("cons");
    ast.operation.call_op.func->variable.data = nullptr;
    ast.operation.call_op.num_vars = 2;
    ast.operation.call_op.variables = eshkol::frontend::ast_storage_new_array<eshkol_ast_t>(2);
    ast.operation.call_op.variables[0] = car_ast;
    ast.operation.call_op.variables[1] = cdr_ast;
    return ast;
}

// This is called AFTER consuming the opening token (QUOTE or first element of quote form)
/**
 * @brief Reads the next token and parses it as a quoted datum, e.g. the body of `'expr` or `(quote expr)`.
 *
 * Thin wrapper around parse_quoted_data_with_token() for callers that have
 * not yet consumed the datum's first token.
 */
ParserTask<eshkol_ast_t> parse_quoted_data(SchemeTokenizer& tokenizer) {
    Token token = tokenizer.nextToken();
    co_return (co_await parse_quoted_data_with_token(tokenizer, token));
}

// Parse quoted data when we already have the first token
/**
 * @brief Parses a quoted datum whose first token, @p token, has already been consumed.
 *
 * Dispatches on @p token: `(` begins a (possibly dotted) quoted list via
 * parse_quoted_list_internal(); `#(` begins a quoted vector literal
 * (R7RS 7.1.2 `<vector>` is a `<datum>`) parsed into a 1-D ESHKOL_TENSOR_OP
 * of quoted elements; a nested quote / quasiquote / unquote / unquote-splicing
 * token recurses and wraps the result in the matching homoiconic op node
 * (inside a quote those markers are DATA, so `'(a ,b)` is the two-element list
 * `(a (unquote b))`); anything else is parsed as a literal atom via
 * parse_atom(). Unlike expression parsing, quoted data is treated as literal —
 * symbols and lists are not evaluated as calls.
 *
 * ESH-0229-residue: this dispatch used to be a bare
 * `if (LPAREN) … else parse_atom(token)`, the same partial-dispatch shape that
 * #229 fixed in the `and` / `or` argument loops. `parse_atom` has no case for
 * TOKEN_VECTOR_START / TOKEN_BACKQUOTE / TOKEN_COMMA / TOKEN_COMMA_AT, so it
 * returned an empty node and left the datum's own tokens in the stream. When
 * those leftovers happened to balance — `'#()` in `(or x '#())`, whose only
 * leftover is the `)` the enclosing form wanted anyway — the program compiled
 * and ran with exit 0 while the quoted datum had silently become `()`: the
 * function body `(or x '#())` answered `()` for every input, including `(g 7)`.
 * When they did not balance, the whole rest of the file was swallowed and the
 * compile failed with "source parsing failed". One partial dispatch, two
 * failure modes; the fix is to give every legal datum token a real branch.
 */
ParserTask<eshkol_ast_t> parse_quoted_data_with_token(SchemeTokenizer& tokenizer, Token token) {
    if (token.type == TOKEN_LPAREN) {
        // Parse a list without requiring a symbol as first element
        co_return (co_await parse_quoted_list_internal(tokenizer));
    } else if (token.type == TOKEN_VECTOR_START) {
        // Quoted vector literal: '#(1 two "three"). R7RS 7.1.2 makes a vector
        // a datum, so its elements are quoted data (symbols stay symbols, not
        // variable references) and nesting is arbitrary. Represented as the
        // same 1-D TENSOR_OP the quasiquote reader builds, which
        // codegenQuotedOperation materialises into a Scheme vector.
        std::vector<eshkol_ast_t> elements;
        while (true) {
            Token elem_token = tokenizer.nextToken();
            if (elem_token.type == TOKEN_RPAREN) break;
            if (elem_token.type == TOKEN_EOF) {
                PARSE_ERROR_AT(elem_token,
                    "unexpected end of input in quoted vector #(...)");
                co_return {.type = ESHKOL_INVALID};
            }
            eshkol_ast_t elem = (co_await parse_quoted_data_with_token(tokenizer, elem_token));
            if (elem.type == ESHKOL_INVALID) co_return elem;
            elements.push_back(elem);
        }
        eshkol_ast_t ast = {};
        ast.type = ESHKOL_OP;
        stamp_node(ast, token.line, token.column);
        ast.operation.op = ESHKOL_TENSOR_OP;
        ast.operation.tensor_op.num_dimensions = 1;
        ast.operation.tensor_op.dimensions = eshkol::frontend::ast_storage_new_array<uint64_t>(1);
        ast.operation.tensor_op.dimensions[0] = elements.size();
        ast.operation.tensor_op.total_elements = elements.size();
        ast.operation.tensor_op.elements =
            elements.empty() ? nullptr : eshkol::frontend::ast_storage_new_array<eshkol_ast_t>(elements.size());
        for (size_t i = 0; i < elements.size(); i++) {
            ast.operation.tensor_op.elements[i] = elements[i];
        }
        co_return ast;
    } else if (token.type == TOKEN_QUOTE ||
               token.type == TOKEN_BACKQUOTE ||
               token.type == TOKEN_COMMA ||
               token.type == TOKEN_COMMA_AT) {
        // Nested reader macro inside quoted data. All four are DATA here, not
        // evaluation: R7RS 4.1.2 says `''a` reads as `(quote a)`, and by the
        // same rule `'(a ,b)` reads as `(a (unquote b))`. Wrap the inner datum
        // in the matching homoiconic op — codegenQuotedOperation renders each
        // as the two-element list `(<tag> <datum>)`.
        eshkol_ast_t inner = (co_await parse_quoted_data(tokenizer));
        if (inner.type == ESHKOL_INVALID) co_return inner;
        eshkol_ast_t ast = {};
        ast.type = ESHKOL_OP;
        stamp_node(ast, token.line, token.column);
        ast.operation.op =
            token.type == TOKEN_QUOTE     ? ESHKOL_QUOTE_OP :
            token.type == TOKEN_BACKQUOTE ? ESHKOL_QUASIQUOTE_OP :
            token.type == TOKEN_COMMA     ? ESHKOL_UNQUOTE_OP :
                                            ESHKOL_UNQUOTE_SPLICING_OP;
        ast.operation.call_op.func = nullptr;
        ast.operation.call_op.num_vars = 1;
        ast.operation.call_op.variables = eshkol::frontend::ast_storage_new_array<eshkol_ast_t>(1);
        ast.operation.call_op.variables[0] = inner;
        co_return ast;
    } else {
        // Atom. In R7RS quoted data, `->` and `:` are ordinary symbols (not
        // type syntax). A symbol in data never carries a syntax color (ADR-0026):
        // quoted operands may be caller syntax an outer template colored.
        if (token.type == TOKEN_ARROW || token.type == TOKEN_COLON) {
            token.type = TOKEN_SYMBOL;
        }
        decolor_symbol_token(token);
        co_return (co_await parse_atom(token));
    }
}

// Parse a quoted list - called after consuming '('
// Handles both proper lists '(a b c) and dotted/improper lists '(a b . c).
/**
 * @brief Parses the elements of a quoted list after the opening `(` has been consumed.
 *
 * Handles both proper lists `'(a b c)`, which are built as a `(list a b c)`
 * CALL_OP node, and dotted/improper lists `'(a b . c)` (R7RS 7.1.2), which
 * are built as a right-nested chain of make_cons_call() nodes:
 * `(cons a (cons b c))`. Each element is parsed recursively so quoted data
 * can nest arbitrarily.
 *
 * @return The resulting list AST, or an ESHKOL_INVALID node on a malformed
 *         dotted pair or unexpected end of input.
 */
ParserTask<eshkol_ast_t> parse_quoted_list_internal(SchemeTokenizer& tokenizer) {
    std::vector<eshkol_ast_t> elements;
    bool has_dot_tail = false;
    eshkol_ast_t dot_tail;

    while (true) {
        Token inner_token = tokenizer.nextToken();
        if (inner_token.type == TOKEN_RPAREN) break;
        if (inner_token.type == TOKEN_EOF) {
            PARSE_ERROR_AT(inner_token, "unexpected end of input in quoted list");
            co_return {.type = ESHKOL_INVALID};
        }

        // R7RS §7.1.2 — a bare '.' between datums introduces a dotted pair.
        // '(a b . c) means (cons a (cons b c)), NOT (list a b (symbol ".") c).
        if (token_is_dot_delimiter(inner_token)) {
            dot_tail = (co_await parse_quoted_data(tokenizer));
            if (dot_tail.type == ESHKOL_INVALID) co_return dot_tail;
            Token close = tokenizer.nextToken();
            if (close.type != TOKEN_RPAREN) {
                PARSE_ERROR_AT(close, "expected ')' after dotted pair tail — only one datum may follow '.'");
                co_return {.type = ESHKOL_INVALID};
            }
            has_dot_tail = true;
            break;
        }

        // Recursively parse each element (handles arbitrary nesting)
        eshkol_ast_t elem = (co_await parse_quoted_data_with_token(tokenizer, inner_token));
        if (elem.type == ESHKOL_INVALID) {
            co_return elem;
        }
        elements.push_back(elem);
    }

    if (has_dot_tail) {
        // Build right-nested cons chain: (cons e0 (cons e1 ... (cons eN dot_tail)...))
        eshkol_ast_t result = dot_tail;
        for (int i = (int)elements.size() - 1; i >= 0; i--) {
            result = make_cons_call(elements[i], result);
        }
        co_return result;
    }

    // Proper list — build as (list e0 e1 ... eN)
    const uint32_t list_line = elements.empty() ? 0 : elements[0].line;
    const uint32_t list_col = elements.empty() ? 0 : elements[0].column;
    eshkol_ast_t ast = {};
    ast.type = ESHKOL_OP;
    stamp_node(ast, list_line, list_col);
    ast.operation.op = ESHKOL_CALL_OP;
    ast.operation.call_op.func = eshkol::frontend::ast_storage_new<eshkol_ast_t>();
    ast.operation.call_op.func->type = ESHKOL_VAR;
    stamp_node(*ast.operation.call_op.func, list_line, list_col);
    ast.operation.call_op.func->variable.id = eshkol_ast_strdup("list");
    ast.operation.call_op.func->variable.data = nullptr;
    ast.operation.call_op.num_vars = elements.size();
    if (elements.size() > 0) {
        ast.operation.call_op.variables = eshkol::frontend::ast_storage_new_array<eshkol_ast_t>(elements.size());
        for (size_t i = 0; i < elements.size(); i++) {
            ast.operation.call_op.variables[i] = elements[i];
        }
    } else {
        ast.operation.call_op.variables = nullptr;
    }
    co_return ast;
}

// Forward declarations for quasiquote parsing
ParserTask<eshkol_ast_t> parse_quasiquoted_data(SchemeTokenizer& tokenizer);
ParserTask<eshkol_ast_t> parse_quasiquoted_data_with_token(SchemeTokenizer& tokenizer, Token token);
ParserTask<eshkol_ast_t> parse_quasiquoted_list_internal(SchemeTokenizer& tokenizer);

// parse_expression is declared in parser_internal.h


// Parse quasiquoted data - similar to quoted data but handles unquote/unquote-splicing
/**
 * @brief Reads the next token and parses it as a quasiquoted datum, e.g. the body of `` `expr `` or `(quasiquote expr)`.
 *
 * Thin wrapper around parse_quasiquoted_data_with_token() for callers that
 * have not yet consumed the datum's first token.
 */
ParserTask<eshkol_ast_t> parse_quasiquoted_data(SchemeTokenizer& tokenizer) {
    Token token = tokenizer.nextToken();
    co_return (co_await parse_quasiquoted_data_with_token(tokenizer, token));
}

// Parse quasiquoted data when we already have the first token
/**
 * @brief Parses a quasiquoted datum whose first token, @p token, has already been consumed.
 *
 * Extends parse_quoted_data_with_token() with R7RS §4.2.8 quasiquote
 * escapes: `(` recurses into parse_quasiquoted_list_internal(); `#(` parses
 * a quasiquoted vector literal into a 1-D ESHKOL_TENSOR_OP whose elements
 * may themselves contain unquotes; `,expr` / `,@expr` (TOKEN_COMMA /
 * TOKEN_COMMA_AT) escape back to full expression-mode parsing via
 * parse_expression() and become ESHKOL_UNQUOTE_OP / ESHKOL_UNQUOTE_SPLICING_OP
 * nodes (their bodies are evaluated, not treated as literal data); a nested
 * backquote recurses as a nested ESHKOL_QUASIQUOTE_OP; anything else is a
 * literal atom.
 */
ParserTask<eshkol_ast_t> parse_quasiquoted_data_with_token(SchemeTokenizer& tokenizer, Token token) {
    if (token.type == TOKEN_LPAREN) {
        // Parse a list without requiring a symbol as first element
        co_return (co_await parse_quasiquoted_list_internal(tokenizer));
    } else if (token.type == TOKEN_VECTOR_START) {
        // Quasiquoted vector: `#(1 ,(+ 2 2) 3). R7RS §4.2.8 allows unquote /
        // unquote-splicing inside a vector template. Parse each element as
        // quasiquoted data (so ,expr / ,@expr become UNQUOTE(_SPLICING)_OP)
        // and store them as a 1-D TENSOR_OP. codegenQuasiquote recognises the
        // TENSOR_OP and materialises a Scheme vector, evaluating the unquotes.
        std::vector<eshkol_ast_t> elements;
        while (true) {
            Token elem_token = tokenizer.nextToken();
            if (elem_token.type == TOKEN_RPAREN) break;
            if (elem_token.type == TOKEN_EOF) {
                PARSE_ERROR_AT(elem_token,
                    "unexpected end of input in quasiquoted vector #(...)");
                co_return {.type = ESHKOL_INVALID};
            }
            eshkol_ast_t elem = (co_await parse_quasiquoted_data_with_token(tokenizer, elem_token));
            if (elem.type == ESHKOL_INVALID) co_return elem;
            elements.push_back(elem);
        }
        eshkol_ast_t ast = {};
        ast.type = ESHKOL_OP;
        stamp_node(ast, token.line, token.column);
        ast.operation.op = ESHKOL_TENSOR_OP;
        ast.operation.tensor_op.num_dimensions = 1;
        ast.operation.tensor_op.dimensions = eshkol::frontend::ast_storage_new_array<uint64_t>(1);
        ast.operation.tensor_op.dimensions[0] = elements.size();
        ast.operation.tensor_op.total_elements = elements.size();
        ast.operation.tensor_op.elements =
            elements.empty() ? nullptr : eshkol::frontend::ast_storage_new_array<eshkol_ast_t>(elements.size());
        for (size_t i = 0; i < elements.size(); i++) {
            ast.operation.tensor_op.elements[i] = elements[i];
        }
        co_return ast;
    } else if (token.type == TOKEN_COMMA) {
        // Unquote: ,expr escapes back to full expression mode. R7RS §4.2.8
        // says the body of an unquote is evaluated, so parse it the same way
        // we'd parse any other expression — `parse_quasiquoted_data` would
        // instead treat `(* y 2)` as literal data, producing a
        // (list * y 2) form rather than a multiplication.
        trace_parser_dispatch(token.line, token.column,
                              static_cast<uint32_t>(ESHKOL_UNQUOTE_OP),
                              "unquote");
        eshkol_ast_t inner = (co_await parse_expression(tokenizer));
        eshkol_ast_t ast = {};
        ast.type = ESHKOL_OP;
        stamp_node(ast, token.line, token.column);
        ast.operation.op = ESHKOL_UNQUOTE_OP;
        ast.operation.call_op.func = nullptr;
        ast.operation.call_op.num_vars = 1;
        ast.operation.call_op.variables = eshkol::frontend::ast_storage_new_array<eshkol_ast_t>(1);
        ast.operation.call_op.variables[0] = inner;
        co_return ast;
    } else if (token.type == TOKEN_COMMA_AT) {
        // Unquote-splicing: ,@expr — same escape-to-expression rule as comma.
        trace_parser_dispatch(token.line, token.column,
                              static_cast<uint32_t>(ESHKOL_UNQUOTE_SPLICING_OP),
                              "unquote-splicing");
        eshkol_ast_t inner = (co_await parse_expression(tokenizer));
        eshkol_ast_t ast = {};
        ast.type = ESHKOL_OP;
        stamp_node(ast, token.line, token.column);
        ast.operation.op = ESHKOL_UNQUOTE_SPLICING_OP;
        ast.operation.call_op.func = nullptr;
        ast.operation.call_op.num_vars = 1;
        ast.operation.call_op.variables = eshkol::frontend::ast_storage_new_array<eshkol_ast_t>(1);
        ast.operation.call_op.variables[0] = inner;
        co_return ast;
    } else if (token.type == TOKEN_QUOTE) {
        // Nested quote inside quasiquote
        eshkol_ast_t quoted = (co_await parse_quoted_data(tokenizer));
        eshkol_ast_t ast = {};
        ast.type = ESHKOL_OP;
        stamp_node(ast, token.line, token.column);
        ast.operation.op = ESHKOL_QUOTE_OP;
        ast.operation.call_op.func = nullptr;
        ast.operation.call_op.num_vars = 1;
        ast.operation.call_op.variables = eshkol::frontend::ast_storage_new_array<eshkol_ast_t>(1);
        ast.operation.call_op.variables[0] = quoted;
        co_return ast;
    } else if (token.type == TOKEN_BACKQUOTE) {
        // Nested quasiquote
        eshkol_ast_t inner = (co_await parse_quasiquoted_data(tokenizer));
        eshkol_ast_t ast = {};
        ast.type = ESHKOL_OP;
        stamp_node(ast, token.line, token.column);
        ast.operation.op = ESHKOL_QUASIQUOTE_OP;
        ast.operation.call_op.func = nullptr;
        ast.operation.call_op.num_vars = 1;
        ast.operation.call_op.variables = eshkol::frontend::ast_storage_new_array<eshkol_ast_t>(1);
        ast.operation.call_op.variables[0] = inner;
        co_return ast;
    } else {
        // Atom. In R7RS quoted data, `->` and `:` are ordinary symbols (not
        // type syntax). A symbol in data never carries a syntax color (ADR-0026):
        // quoted operands may be caller syntax an outer template colored.
        if (token.type == TOKEN_ARROW || token.type == TOKEN_COLON) {
            token.type = TOKEN_SYMBOL;
        }
        decolor_symbol_token(token);
        co_return (co_await parse_atom(token));
    }
}

// Parse a quasiquoted list - called after consuming '('
/**
 * @brief Parses the elements of a quasiquoted list after the opening `(` has been consumed.
 *
 * First checks for the long-form spellings `(unquote e)`,
 * `(unquote-splicing e)`, `(quasiquote e)`, and `(quote e)`, which R7RS
 * §4.2.8 requires to behave identically to the `,e` / `,@e` / `` `e `` / `'e`
 * reader sugar; if none match, the head token is pushed back and the list
 * is parsed as an ordinary (possibly dotted) quasiquoted list via
 * parse_quasiquoted_data_with_token(), mirroring parse_quoted_list_internal()
 * but preserving unquote/unquote-splicing escapes and building dotted
 * tails with make_cons_call().
 *
 * @return The resulting list (or long-form escape) AST, or an
 *         ESHKOL_INVALID node on malformed input.
 */
ParserTask<eshkol_ast_t> parse_quasiquoted_list_internal(SchemeTokenizer& tokenizer) {
    std::vector<eshkol_ast_t> elements;
    bool has_dot_tail = false;
    eshkol_ast_t dot_tail;

    // Long-form (unquote e) / (unquote-splicing e) / (quasiquote e) /
    // (quote e) inside quasiquoted data. R7RS §4.2.8: `(a (unquote e) c) is
    // identical to `(a ,e c) — the list spellings must behave exactly like the
    // ,/,@/`/' reader sugar. The quasiquote data parser previously only
    // recognised the sugar tokens, so the long forms survived as literal
    // (unquote e) list data and were never interpolated (ESH-0094 / EM-4).
    {
        Token head = tokenizer.nextToken();
        if (head.type == TOKEN_SYMBOL &&
            (token_is_keyword(head, "unquote") || token_is_keyword(head, "unquote-splicing") ||
             token_is_keyword(head, "quasiquote") || token_is_keyword(head, "quote"))) {
            eshkol_ast_t ast = {};
            ast.type = ESHKOL_OP;
            stamp_node(ast, head.line, head.column);
            ast.operation.call_op.func = nullptr;
            ast.operation.call_op.num_vars = 1;
            ast.operation.call_op.variables = eshkol::frontend::ast_storage_new_array<eshkol_ast_t>(1);
            if (token_is_keyword(head, "unquote")) {
                // Active unquote — its body is evaluated (same as ,expr).
                ast.operation.op = ESHKOL_UNQUOTE_OP;
                trace_parser_dispatch(
                    head.line, head.column,
                    static_cast<uint32_t>(ESHKOL_UNQUOTE_OP), "unquote");
                ast.operation.call_op.variables[0] = (co_await parse_expression(tokenizer));
            } else if (token_is_keyword(head, "unquote-splicing")) {
                ast.operation.op = ESHKOL_UNQUOTE_SPLICING_OP;
                trace_parser_dispatch(
                    head.line, head.column,
                    static_cast<uint32_t>(ESHKOL_UNQUOTE_SPLICING_OP),
                    "unquote-splicing");
                ast.operation.call_op.variables[0] = (co_await parse_expression(tokenizer));
            } else if (token_is_keyword(head, "quasiquote")) {
                // Nested quasiquote — keep parsing as quasiquoted data (same
                // as the `expr sugar); codegen renders it as literal data.
                ast.operation.op = ESHKOL_QUASIQUOTE_OP;
                ast.operation.call_op.variables[0] = (co_await parse_quasiquoted_data(tokenizer));
            } else { // quote
                ast.operation.op = ESHKOL_QUOTE_OP;
                ast.operation.call_op.variables[0] = (co_await parse_quoted_data(tokenizer));
            }
            if (ast.operation.call_op.variables[0].type == ESHKOL_INVALID) {
                co_return {.type = ESHKOL_INVALID};
            }
            Token close = tokenizer.nextToken();
            if (close.type != TOKEN_RPAREN) {
                PARSE_ERROR_AT(close,
                    "long-form unquote/unquote-splicing/quasiquote/quote takes exactly one argument");
                co_return {.type = ESHKOL_INVALID};
            }
            co_return ast;
        }
        // Not a long-form special: push the head token back and parse the
        // list normally.
        tokenizer.pushBack(head);
    }

    while (true) {
        Token inner_token = tokenizer.nextToken();
        if (inner_token.type == TOKEN_RPAREN) break;
        if (inner_token.type == TOKEN_EOF) {
            PARSE_ERROR_AT(inner_token, "unexpected end of input in quasiquoted list");
            co_return {.type = ESHKOL_INVALID};
        }

        // Dotted-pair tail: `(a b . c) or `(a b . ,expr)
        if (token_is_dot_delimiter(inner_token)) {
            dot_tail = (co_await parse_quasiquoted_data(tokenizer));
            if (dot_tail.type == ESHKOL_INVALID) co_return dot_tail;
            Token close = tokenizer.nextToken();
            if (close.type != TOKEN_RPAREN) {
                PARSE_ERROR_AT(close, "expected ')' after dotted pair tail — only one datum may follow '.'");
                co_return {.type = ESHKOL_INVALID};
            }
            has_dot_tail = true;
            break;
        }

        // Recursively parse each element (handles unquote/unquote-splicing)
        eshkol_ast_t elem = (co_await parse_quasiquoted_data_with_token(tokenizer, inner_token));
        if (elem.type == ESHKOL_INVALID) {
            co_return elem;
        }
        elements.push_back(elem);
    }

    if (has_dot_tail) {
        eshkol_ast_t result = dot_tail;
        for (int i = (int)elements.size() - 1; i >= 0; i--) {
            result = make_cons_call(elements[i], result);
        }
        co_return result;
    }

    // Proper list — build as (list e0 e1 ... eN)
    eshkol_ast_t ast;
    ast.type = ESHKOL_OP;
    ast.operation.op = ESHKOL_CALL_OP;
    ast.operation.call_op.func = eshkol::frontend::ast_storage_new<eshkol_ast_t>();
    ast.operation.call_op.func->type = ESHKOL_VAR;
    ast.operation.call_op.func->variable.id = eshkol_ast_strdup("list");
    ast.operation.call_op.func->variable.data = nullptr;
    ast.operation.call_op.num_vars = elements.size();
    if (elements.size() > 0) {
        ast.operation.call_op.variables = eshkol::frontend::ast_storage_new_array<eshkol_ast_t>(elements.size());
        for (size_t i = 0; i < elements.size(); i++) {
            ast.operation.call_op.variables[i] = elements[i];
        }
    } else {
        ast.operation.call_op.variables = nullptr;
    }
    co_return ast;
}

// ===== PATTERN MATCHING HELPER =====

static eshkol_pattern_t* literal_pattern(const eshkol_ast_t& value, bool string_literal = false) {
    auto* pattern = eshkol::frontend::ast_storage_new<eshkol_pattern_t>();
    pattern->type = value.type == ESHKOL_INVALID ? PATTERN_INVALID : PATTERN_LITERAL;
    pattern->literal.value = eshkol::frontend::ast_storage_new<eshkol_ast_t>(value);
    pattern->literal.compare_string_contents = string_literal;
    return pattern;
}

static eshkol_pattern_t* sequence_pattern(pattern_type_t type,
                                          const std::vector<eshkol_pattern_t*>& children) {
    auto* pattern = eshkol::frontend::ast_storage_new<eshkol_pattern_t>();
    pattern->type = type;
    auto** items = eshkol::frontend::ast_storage_new_array<eshkol_pattern_t*>(children.size());
    std::copy(children.begin(), children.end(), items);
    if (type == PATTERN_OR) {
        pattern->or_pat = {items, children.size()};
    } else {
        pattern->list = {items, children.size()};
    }
    return pattern;
}

// At positive depth identifiers are data. The matching unquote re-enters
// ordinary pattern syntax, including nested constructors and predicates.
ParserTask<eshkol_pattern_t*> parse_pattern(SchemeTokenizer& tokenizer,
                                            unsigned quasi_depth) {
    Token token = tokenizer.nextToken();
    // A pattern's nesting rides on continuation frames, which are heap
    // allocated, so this does not fire on nesting alone. It is the same guard
    // parse_expression() and read_syntax_datum_from() keep, for the same
    // reason: a caller that entered the parser with an exhausted stack must be
    // told so rather than discovering it in a later frame.
    if (!check_stack_space()) {
        PARSE_ERROR_AT(token, "match pattern nested too deeply");
        auto* refused = eshkol::frontend::ast_storage_new<eshkol_pattern_t>();
        refused->type = PATTERN_INVALID;
        co_return refused;
    }
    bool list = token.type == TOKEN_LPAREN;
    Token head = list ? tokenizer.peekToken() : token;
    const bool long_form = list && head.type == TOKEN_SYMBOL;
    const bool quasi = token.type == TOKEN_BACKQUOTE ||
                       (long_form && token_is_keyword(head, "quasiquote"));
    const bool unquote = token.type == TOKEN_COMMA ||
                         (long_form && token_is_keyword(head, "unquote"));
    const bool quote = token.type == TOKEN_QUOTE || (long_form && token_is_keyword(head, "quote"));
    const bool splice = token.type == TOKEN_COMMA_AT ||
                        (long_form && token_is_keyword(head, "unquote-splicing"));

    if (quasi || unquote || quote || splice) {
        if (list) tokenizer.nextToken();
        eshkol_pattern_t* result = nullptr;
        if (quote && !quasi_depth) {
            auto datum = (co_await parse_quoted_data(tokenizer));
            if (datum.type == ESHKOL_INVALID) co_return nullptr;
            eshkol_ast_t quoted{};
            quoted.type = ESHKOL_OP;
            quoted.operation.op = ESHKOL_QUOTE_OP;
            quoted.operation.call_op.variables = eshkol::frontend::ast_storage_new<eshkol_ast_t>(datum);
            quoted.operation.call_op.num_vars = 1;
            result = literal_pattern(quoted, datum.type == ESHKOL_STRING);
        } else {
            if (((unquote || splice) && !quasi_depth) || (splice && quasi_depth == 1)) {
                PARSE_ERROR_AT(token, "unexpected unquote or splice in match pattern");
                co_return nullptr;
            }
            unsigned depth = quasi ? quasi_depth + 1 : quote ? quasi_depth : quasi_depth - 1;
            result = (co_await parse_pattern(tokenizer, depth));
            if (!result) co_return nullptr;
            if (quasi_depth && !(unquote && quasi_depth == 1)) {
                const char* name = quasi ? "quasiquote" : quote ? "quote" :
                                   splice ? "unquote-splicing" : "unquote";
                auto* marker = literal_pattern(make_parser_quoted_symbol_ast(name, token.line, token.column));
                result = sequence_pattern(PATTERN_LIST, {marker, result});
            }
        }
        if (list && tokenizer.nextToken().type != TOKEN_RPAREN) {
            PARSE_ERROR_AT(head, "match pattern prefix requires one datum");
            co_return nullptr;
        }
        co_return result;
    }

    if (token.type == TOKEN_SYMBOL) {
        if (quasi_depth)
            co_return literal_pattern(make_parser_quoted_symbol_ast(token.value, token.line, token.column));
        auto* pattern = eshkol::frontend::ast_storage_new<eshkol_pattern_t>();
        if (token_is_keyword(token, "_")) {
            pattern->type = PATTERN_WILDCARD;
        } else {
            pattern->type = PATTERN_VARIABLE;
            pattern->variable.name = eshkol_ast_string_copy(token.value);
        }
        co_return pattern;
    }
    if (!list && token.type != TOKEN_VECTOR_START) {
        auto value = (co_await parse_atom(token));
        if (value.type == ESHKOL_INVALID) co_return nullptr;
        co_return literal_pattern(value, token.type == TOKEN_STRING);
    }

    pattern_type_t type = list ? PATTERN_LIST : PATTERN_VECTOR;
    if (list && !quasi_depth && head.type != TOKEN_RPAREN) {
        tokenizer.nextToken();
        if (token_is_keyword(head, "?")) {
            auto pred = (co_await parse_expression(tokenizer));
            if (pred.type == ESHKOL_INVALID) co_return nullptr;
            auto* pattern = eshkol::frontend::ast_storage_new<eshkol_pattern_t>();
            pattern->type = PATTERN_PREDICATE;
            pattern->predicate.predicate = eshkol::frontend::ast_storage_new<eshkol_ast_t>(pred);
            Token binding = tokenizer.nextToken();
            if (binding.type == TOKEN_SYMBOL) {
                if (!token_is_keyword(binding, "_"))
                    pattern->predicate.binding_name = eshkol_ast_string_copy(binding.value);
                binding = tokenizer.nextToken();
            }
            if (binding.type != TOKEN_RPAREN) {
                PARSE_ERROR_AT(binding, "expected (? predicate [identifier])");
                co_return nullptr;
            }
            co_return pattern;
        }
        if (token_is_keyword(head, "cons")) type = PATTERN_CONS;
        else if (token_is_keyword(head, "vector")) type = PATTERN_VECTOR;
        else if (token_is_keyword(head, "or")) type = PATTERN_OR;
        else if (!token_is_keyword(head, "list")) {
            PARSE_ERROR_AT(head, "unknown match pattern constructor");
            co_return nullptr;
        }
    }

    std::vector<eshkol_pattern_t*> children;
    while (tokenizer.peekToken().type != TOKEN_RPAREN) {
        Token next = tokenizer.peekToken();
        if (next.type == TOKEN_EOF) {
            PARSE_ERROR_AT(next, "unexpected end of input in match pattern");
            co_return nullptr;
        }
        if (token_is_dot_delimiter(next)) {
            tokenizer.nextToken();
            if (!quasi_depth || !list || children.empty()) {
                PARSE_ERROR_AT(next, "expected a list prefix before a quasi-pattern tail");
                co_return nullptr;
            }
            auto* tail = (co_await parse_pattern(tokenizer, quasi_depth));
            if (!tail || tokenizer.nextToken().type != TOKEN_RPAREN) {
                PARSE_ERROR_AT(next, "expected one quasi-pattern after dot");
                co_return nullptr;
            }
            for (auto it = children.rbegin(); it != children.rend(); ++it) {
                auto* pair = eshkol::frontend::ast_storage_new<eshkol_pattern_t>();
                pair->type = PATTERN_CONS;
                pair->cons = {*it, tail};
                tail = pair;
            }
            co_return tail;
        }
        auto* child = (co_await parse_pattern(tokenizer, quasi_depth));
        if (!child) co_return nullptr;
        children.push_back(child);
    }
    tokenizer.nextToken();
    if (type == PATTERN_CONS) {
        if (children.size() != 2) {
            PARSE_ERROR_AT(head, "cons pattern requires two patterns");
            co_return nullptr;
        }
        auto* pair = eshkol::frontend::ast_storage_new<eshkol_pattern_t>();
        pair->type = PATTERN_CONS;
        pair->cons = {children[0], children[1]};
        co_return pair;
    }
    co_return sequence_pattern(type, children);
}

// ===== END PATTERN MATCHING HELPER =====

}  // namespace eshkol::parser_detail
