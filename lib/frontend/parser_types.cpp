/*
 * Copyright (C) tsotchke
 *
 * SPDX-License-Identifier: MIT
 *
 * HoTT type expression parser (extracted from parser.cpp).
 */
#include "parser_internal.h"
#include "ast_storage.h"
#include <eshkol/frontend/ast_strings.h>
#include <eshkol/types/hott_types.h>
#include <eshkol/types/quantum_types.h>
#include <eshkol/frontend/syntax_color.h>

#include <cerrno>
#include <cstdlib>
#include <string>
#include <vector>

namespace eshkol::parser_detail {

// ===== HoTT TYPE EXPRESSION PARSING =====
// Parse type expressions for the HoTT type system
// Supports: primitive types, arrow types, container types, forall, etc.

// Parse a bare type name and return the corresponding type expression.
//
// Bare type-name spellings come from the type system's canonical registry
// (eshkol::hott::builtinTypeSpellings()) — this function must NOT keep a
// private list of its own. A registry entry either names a dedicated
// hott_type_kind_t (`integer` -> HOTT_TYPE_INTEGER) or carries HOTT_TYPE_VAR,
// meaning "resolve by name", which TypeChecker::resolveType() does through the
// type environment's name table. That table is populated from the very same
// registry, so a spelling accepted here always resolves to a real type.
//
// Anything not in the registry is a type variable (the `a` in
// `(forall (a) (-> a a))`), unchanged.
hott_type_expr_t* parsePrimitiveType(const std::string& spelled) {
    // Type names are not lexical bindings a template can capture.
    const std::string name = spelled.substr(0, eshkol_syntax_base_length(spelled.c_str()));
    const eshkol::hott::BuiltinTypeSpelling* spelling =
        eshkol::hott::lookupBuiltinTypeSpelling(name);

    if (spelling && spelling->kind != HOTT_TYPE_VAR) {
        return hott_make_primitive_type(spelling->kind);
    }
    return hott_make_type_var(name.c_str());
}

// Parse a type expression from the tokenizer
// Handles: primitive types, arrow types, list/vector types, forall, etc.
// Each child is a fresh arena-owned tree. Attach it to a shallow constructor
// result: the public constructors copy borrowed children recursively, which
// would reintroduce native recursion and quadratic allocation while unwinding
// a deeply nested type. Parsed children never have another mutable owner.
// An integer written in an index position of a type, e.g. the 3 of
// (vector real 3). Only exact integers index types.
bool parseIndexLiteralToken(const Token& token, int64_t& out) {
    if (token.type != TOKEN_NUMBER || token.value.empty()) return false;
    errno = 0;
    char* end = nullptr;
    const long long value = std::strtoll(token.value.c_str(), &end, 10);
    if (errno != 0 || !end || *end != '\0') return false;
    out = static_cast<int64_t>(value);
    return true;
}

// Restores the trial depth however the trial ends.
struct TypeParseTrialScope {
    TypeParseTrialScope() { ++type_parse_trial_depth(); }
    ~TypeParseTrialScope() { --type_parse_trial_depth(); }
};

ParserTask<hott_type_expr_t*> parseTypeExpression(SchemeTokenizer& tokenizer) {
    Token token = tokenizer.nextToken();
    decolor_symbol_token(token);

    if (token.type == TOKEN_SYMBOL) {
        // Simple type name or type variable
        co_return parsePrimitiveType(token.value);
    }

    if (token.type == TOKEN_NUMBER) {
        // An index literal: (vector real 3), (Matrix real 2 3).
        int64_t value = 0;
        if (!parseIndexLiteralToken(token, value)) {
            PARSE_ERROR_AT(token, "only an exact integer can index a type, found %s",
                           token.value.c_str());
            co_return nullptr;
        }
        co_return hott_make_index_literal(value);
    }

    if (token.type == TOKEN_ARROW) {
        // Shorthand: -> without parens is a type constructor
        // This shouldn't happen in well-formed input, treat as error
        PARSE_ERROR_AT(token, "unexpected -> in type expression");
        co_return nullptr;
    }

    if (token.type == TOKEN_LPAREN) {
        // Compound type expression
        Token first = tokenizer.nextToken();
        decolor_symbol_token(first);

        if (first.type == TOKEN_RPAREN) {
            // Empty parens () - treat as null/unit type
            co_return hott_make_null_type();
        }

        if (first.type == TOKEN_ARROW) {
            // Arrow type: (-> param1 param2 ... return)
            std::vector<hott_type_expr_t*> param_types;

            while (true) {
                Token peek = tokenizer.peekToken();
                if (peek.type == TOKEN_RPAREN) {
                    tokenizer.nextToken();  // consume the )
                    // End of arrow type - last element was return type
                    if (param_types.empty()) {
                        PARSE_ERROR_AT(token, "arrow type requires at least a return type");
                        co_return nullptr;
                    }
                    // Pop last as return type
                    hott_type_expr_t* return_type = param_types.back();
                    param_types.pop_back();

                    std::vector<hott_type_expr_t*> slots(param_types.size(), nullptr);
                    hott_type_expr_t* result = hott_make_arrow_type(
                        slots.data(), slots.size(), nullptr);
                    for (size_t i = 0; i < param_types.size(); ++i)
                        result->arrow.param_types[i] = param_types[i];
                    result->arrow.return_type = return_type;

                    co_return result;
                }
                if (peek.type == TOKEN_EOF) {
                    PARSE_ERROR_AT(token, "unexpected end of input in arrow type");
                    for (auto* p : param_types) hott_free_type_expr(p);
                    co_return nullptr;
                }

                // Parse next type in the arrow (recursive call handles all cases)
                hott_type_expr_t* next_type = (co_await parseTypeExpression(tokenizer));
                if (!next_type) {
                    for (auto* p : param_types) hott_free_type_expr(p);
                    co_return nullptr;
                }
                param_types.push_back(next_type);
            }
        }

        if (first.type == TOKEN_SYMBOL) {
            std::string type_name = first.value;
            std::string lower = type_name;
            for (auto& c : lower) c = std::tolower((unsigned char)c);

            if (lower == "list") {
                // (list element-type)
                hott_type_expr_t* elem = (co_await parseTypeExpression(tokenizer));
                Token rparen = tokenizer.nextToken();
                if (rparen.type != TOKEN_RPAREN) {
                    PARSE_ERROR_AT(token, "expected ) after list element type");
                    hott_free_type_expr(elem);
                    co_return nullptr;
                }
                hott_type_expr_t* result = hott_make_list_type(nullptr);
                result->container.element_type = elem;
                co_return result;
            }

            if (lower == "vector") {
                // (vector element-type) or the length-indexed family
                // (vector element-type length), ADR-0042.
                hott_type_expr_t* elem = (co_await parseTypeExpression(tokenizer));
                if (!elem) co_return nullptr;
                Token after = tokenizer.peekToken();
                if (after.type != TOKEN_RPAREN && after.type != TOKEN_EOF) {
                    hott_type_expr_t* length = (co_await parseTypeExpression(tokenizer));
                    if (!length) co_return nullptr;
                    Token rparen = tokenizer.nextToken();
                    if (rparen.type != TOKEN_RPAREN) {
                        PARSE_ERROR_AT(token, "expected ) after vector length index");
                        co_return nullptr;
                    }
                    hott_type_expr_t* result = hott_make_app_type(HOTT_TYPE_APP, "vector",
                                                                  nullptr, 2);
                    result->app.args[0] = elem;
                    result->app.args[1] = length;
                    co_return result;
                }
                Token rparen = tokenizer.nextToken();
                if (rparen.type != TOKEN_RPAREN) {
                    PARSE_ERROR_AT(token, "expected ) after vector element type");
                    hott_free_type_expr(elem);
                    co_return nullptr;
                }
                hott_type_expr_t* result = hott_make_vector_type(nullptr);
                result->container.element_type = elem;
                co_return result;
            }

            if (lower == "tensor") {
                // (tensor element-type) - same as vector but for multi-dimensional arrays
                hott_type_expr_t* elem = (co_await parseTypeExpression(tokenizer));
                Token rparen = tokenizer.nextToken();
                if (rparen.type != TOKEN_RPAREN) {
                    PARSE_ERROR_AT(token, "expected ) after tensor element type");
                    hott_free_type_expr(elem);
                    co_return nullptr;
                }
                hott_type_expr_t* result = hott_make_tensor_type(nullptr);
                result->container.element_type = elem;
                co_return result;
            }

            if (lower == "ptr" || lower == "pointer") {
                // (ptr element-type) - raw pointer type constructor
                hott_type_expr_t* elem = (co_await parseTypeExpression(tokenizer));
                Token rparen = tokenizer.nextToken();
                if (rparen.type != TOKEN_RPAREN) {
                    PARSE_ERROR_AT(token, "expected ) after ptr element type");
                    hott_free_type_expr(elem);
                    co_return nullptr;
                }
                hott_type_expr_t* result = hott_make_pointer_type(nullptr);
                result->container.element_type = elem;
                co_return result;
            }

            if (lower == "pair") {
                // (pair left right)
                hott_type_expr_t* left = (co_await parseTypeExpression(tokenizer));
                hott_type_expr_t* right = (co_await parseTypeExpression(tokenizer));
                Token rparen = tokenizer.nextToken();
                if (rparen.type != TOKEN_RPAREN) {
                    PARSE_ERROR_AT(token, "expected ) after pair types");
                    hott_free_type_expr(left);
                    hott_free_type_expr(right);
                    co_return nullptr;
                }
                hott_type_expr_t* result = hott_make_pair_type(nullptr, nullptr);
                result->pair.left = left;
                result->pair.right = right;
                co_return result;
            }

            if (lower == "*" || lower == "product" ||
                lower == "+" || lower == "sum" || lower == "either") {
                // (* A B ...) product / (+ A B ...) sum, read as nested binary
                // nodes. In an index position the same spellings are index
                // multiplication and addition; the type checker reads them by
                // the position they occupy (ADR-0042).
                const bool is_sum = lower == "+" || lower == "sum" || lower == "either";
                std::vector<hott_type_expr_t*> parts;
                while (true) {
                    Token peek = tokenizer.peekToken();
                    if (peek.type == TOKEN_RPAREN) {
                        tokenizer.nextToken();
                        break;
                    }
                    if (peek.type == TOKEN_EOF) {
                        PARSE_ERROR_AT(token, is_sum ? "expected ) after sum types"
                                                     : "expected ) after product types");
                        co_return nullptr;
                    }
                    hott_type_expr_t* part = (co_await parseTypeExpression(tokenizer));
                    if (!part) co_return nullptr;
                    parts.push_back(part);
                }
                if (parts.size() < 2) {
                    PARSE_ERROR_AT(token, is_sum ? "a sum type needs at least two arms"
                                                 : "a product type needs at least two components");
                    co_return nullptr;
                }
                hott_type_expr_t* result = parts.back();
                for (size_t i = parts.size() - 1; i-- > 0;) {
                    hott_type_expr_t* node = is_sum ? hott_make_sum_type(nullptr, nullptr)
                                                    : hott_make_product_type(nullptr, nullptr);
                    if (is_sum) {
                        node->sum.left = parts[i];
                        node->sum.right = result;
                    } else {
                        node->pair.left = parts[i];
                        node->pair.right = result;
                    }
                    result = node;
                }
                co_return result;
            }

            if (type_name == "-") {
                // (- m n ...) index subtraction; (- n) negation.
                std::vector<hott_type_expr_t*> args;
                while (true) {
                    Token peek = tokenizer.peekToken();
                    if (peek.type == TOKEN_RPAREN) {
                        tokenizer.nextToken();
                        break;
                    }
                    if (peek.type == TOKEN_EOF) {
                        PARSE_ERROR_AT(token, "expected ) after index subtraction");
                        co_return nullptr;
                    }
                    hott_type_expr_t* arg = (co_await parseTypeExpression(tokenizer));
                    if (!arg) co_return nullptr;
                    args.push_back(arg);
                }
                if (args.empty()) {
                    PARSE_ERROR_AT(token, "index subtraction needs an operand");
                    co_return nullptr;
                }
                hott_type_expr_t* result = hott_make_app_type(HOTT_TYPE_INDEX_OP, "-", nullptr,
                                                              args.size());
                for (size_t i = 0; i < args.size(); ++i) result->app.args[i] = args[i];
                co_return result;
            }

            if (type_name == "Pi" || type_name == "\xCE\xA0" ||
                type_name == "Sigma" || type_name == "\xCE\xA3") {
                // (Pi ((x : A) (y : B) ...) Body) dependent function type,
                // (Sigma ((x : A) ...) Body) dependent pair type. Each binder
                // type may mention the earlier binders; Body may mention all.
                const bool is_sigma = type_name == "Sigma" || type_name == "\xCE\xA3";
                const char* form = is_sigma ? "Sigma" : "Pi";
                Token open = tokenizer.nextToken();
                if (open.type != TOKEN_LPAREN) {
                    PARSE_ERROR_AT(token, "expected ( to open the binders of %s", form);
                    co_return nullptr;
                }
                std::vector<std::string> names;
                std::vector<hott_type_expr_t*> types;
                while (true) {
                    Token binder = tokenizer.nextToken();
                    if (binder.type == TOKEN_RPAREN) break;
                    if (binder.type != TOKEN_LPAREN) {
                        PARSE_ERROR_AT(binder, "a %s binder is written (name : type)", form);
                        co_return nullptr;
                    }
                    Token name = tokenizer.nextToken();
                    decolor_symbol_token(name);
                    if (name.type != TOKEN_SYMBOL) {
                        PARSE_ERROR_AT(name, "expected a binder name in %s", form);
                        co_return nullptr;
                    }
                    Token colon = tokenizer.nextToken();
                    if (colon.type != TOKEN_COLON) {
                        PARSE_ERROR_AT(colon, "expected ':' after the %s binder %s", form,
                                       name.value.c_str());
                        co_return nullptr;
                    }
                    hott_type_expr_t* binder_type = (co_await parseTypeExpression(tokenizer));
                    if (!binder_type) co_return nullptr;
                    Token close = tokenizer.nextToken();
                    if (close.type != TOKEN_RPAREN) {
                        PARSE_ERROR_AT(close, "expected ) after the type of the %s binder %s",
                                       form, name.value.c_str());
                        co_return nullptr;
                    }
                    names.push_back(name.value.substr(
                        0, eshkol_syntax_base_length(name.value.c_str())));
                    types.push_back(binder_type);
                }
                if (names.empty()) {
                    PARSE_ERROR_AT(token, "%s needs at least one binder", form);
                    co_return nullptr;
                }
                hott_type_expr_t* body = (co_await parseTypeExpression(tokenizer));
                if (!body) co_return nullptr;
                Token rparen = tokenizer.nextToken();
                if (rparen.type != TOKEN_RPAREN) {
                    PARSE_ERROR_AT(token, "expected ) after the body of %s", form);
                    co_return nullptr;
                }
                hott_type_expr_t* result = hott_make_dependent_type(
                    is_sigma ? HOTT_TYPE_SIGMA : HOTT_TYPE_DEPENDENT, nullptr, nullptr,
                    names.size(), nullptr);
                for (size_t i = 0; i < names.size(); ++i) {
                    result->dependent.binder_names[i] = eshkol_ast_strdup(names[i].c_str());
                    result->dependent.binder_types[i] = types[i];
                }
                result->dependent.body = body;
                co_return result;
            }

            if (lower == "universe") {
                // (universe n): the universe at level n. (universe 0) holds
                // the ground types; (universe n) lives in (universe n+1).
                Token level = tokenizer.nextToken();
                int64_t value = 0;
                if (!parseIndexLiteralToken(level, value) || value < 0 || value > 254) {
                    PARSE_ERROR_AT(level, "a universe level is an integer from 0 to 254");
                    co_return nullptr;
                }
                Token rparen = tokenizer.nextToken();
                if (rparen.type != TOKEN_RPAREN) {
                    PARSE_ERROR_AT(token, "expected ) after the universe level");
                    co_return nullptr;
                }
                co_return hott_make_universe_type(static_cast<uint32_t>(value));
            }

            if (lower == "refine") {
                // (Refine base predicate) or (Refine base binder predicate):
                // the refinement type {binder : base | predicate} (ADR-0044).
                // The predicate is an ordinary expression; which forms it may
                // use is decided by the refinement checker, not here.
                hott_type_expr_t* base = (co_await parseTypeExpression(tokenizer));
                if (!base) co_return nullptr;
                eshkol_ast_t first_expr = (co_await parse_expression(tokenizer));
                if (first_expr.type == ESHKOL_INVALID) co_return nullptr;
                std::string binder;
                eshkol_ast_t predicate = first_expr;
                if (tokenizer.peekToken().type != TOKEN_RPAREN) {
                    if (first_expr.type != ESHKOL_VAR || !first_expr.variable.id) {
                        PARSE_ERROR_AT(token, "expected a binder name in (Refine type binder predicate)");
                        co_return nullptr;
                    }
                    binder = first_expr.variable.id;
                    predicate = (co_await parse_expression(tokenizer));
                    if (predicate.type == ESHKOL_INVALID) co_return nullptr;
                }
                Token rparen = tokenizer.nextToken();
                if (rparen.type != TOKEN_RPAREN) {
                    PARSE_ERROR_AT(token, "expected ) after refinement predicate");
                    co_return nullptr;
                }
                eshkol_ast_t* pred = eshkol::frontend::ast_storage_new<eshkol_ast_t>(predicate);
                co_return hott_make_refine_type(base, binder.empty() ? nullptr : binder.c_str(),
                                                pred);
            }

            if (lower == "forall") {
                // (forall (a b ...) body-type)
                Token vars_start = tokenizer.nextToken();
                if (vars_start.type != TOKEN_LPAREN) {
                    PARSE_ERROR_AT(token, "expected ( after forall");
                    co_return nullptr;
                }

                // Scratch spellings only: hott_make_forall_type() copies each
                // name into the AST string owner, so the vector owns these.
                std::vector<std::string> type_var_names;
                while (true) {
                    Token var = tokenizer.nextToken();
                    decolor_symbol_token(var);
                    if (var.type == TOKEN_RPAREN) break;
                    if (var.type != TOKEN_SYMBOL) {
                        PARSE_ERROR_AT(token, "expected type variable name in forall");
                        co_return nullptr;
                    }
                    type_var_names.push_back(var.value);
                }

                hott_type_expr_t* body = (co_await parseTypeExpression(tokenizer));
                Token rparen = tokenizer.nextToken();
                if (rparen.type != TOKEN_RPAREN) {
                    PARSE_ERROR_AT(token, "expected ) after forall body");
                    hott_free_type_expr(body);
                    co_return nullptr;
                }

                std::vector<char*> type_vars;
                type_vars.reserve(type_var_names.size());
                for (auto& name : type_var_names) type_vars.push_back(name.data());
                hott_type_expr_t* result = hott_make_forall_type(
                    type_vars.data(), type_vars.size(), nullptr);
                result->forall.body = body;
                co_return result;
            }

            if (lower == "qreg" || lower == "qidx") {
                // (qreg e) / (qidx e): the indexed quantum families (ADR-0048),
                // spelled canonically as qreg<e> for the checker. The index is
                // a natural, a name, or (+ ...) (- ...) (* k e) over them.
                std::string index_text;
                int depth = 0;
                while (true) {
                    Token t = tokenizer.nextToken();
                    decolor_symbol_token(t);
                    if (t.type == TOKEN_EOF) {
                        PARSE_ERROR_AT(token, "unexpected end of input in %s type", lower.c_str());
                        co_return nullptr;
                    }
                    if (t.type == TOKEN_RPAREN && depth == 0) break;
                    if (t.type == TOKEN_LPAREN) { index_text += "("; ++depth; continue; }
                    if (t.type == TOKEN_RPAREN) { index_text += ")"; --depth; continue; }
                    if (!index_text.empty() && index_text.back() != '(') index_text += " ";
                    index_text += t.value;
                }
                auto spelled = eshkol::hott::quantum::canonicalIndexedSpelling(lower, index_text);
                if (!spelled) {
                    PARSE_ERROR_AT(token, "malformed index '%s' in (%s ...): an index is a natural, a name, "
                                   "or (+ ...), (- ...), (* k ...) of them", index_text.c_str(), lower.c_str());
                    co_return nullptr;
                }
                co_return hott_make_type_var(spelled->c_str());
            }

            // Any other head is a type-family application (F arg ...): a
            // define-type family such as (Matrix real 2 3), each argument a
            // type or an index term (ADR-0042). The argument list is read as
            // a trial: a list that is not a type-language phrase keeps the
            // historical reading, the bare head name, rather than becoming a
            // parse error in a program that always compiled.
            std::vector<Token> arg_tokens;
            int depth = 1;
            while (depth > 0) {
                Token t = tokenizer.nextToken();
                if (t.type == TOKEN_LPAREN) depth++;
                else if (t.type == TOKEN_RPAREN) depth--;
                else if (t.type == TOKEN_EOF) break;
                if (depth > 0) arg_tokens.push_back(t);
            }
            if (!arg_tokens.empty()) {
                SchemeTokenizer replay(arg_tokens);
                std::vector<hott_type_expr_t*> args;
                bool ok = true;
                {
                    TypeParseTrialScope trial;
                    const bool outer_failed = type_parse_trial_failed();
                    type_parse_trial_failed() = false;
                    while (replay.peekToken().type != TOKEN_EOF) {
                        hott_type_expr_t* arg = (co_await parseTypeExpression(replay));
                        if (!arg || type_parse_trial_failed()) {
                            ok = false;
                            break;
                        }
                        args.push_back(arg);
                    }
                    type_parse_trial_failed() = outer_failed;
                }
                if (ok && !args.empty()) {
                    const std::string head =
                        type_name.substr(0, eshkol_syntax_base_length(type_name.c_str()));
                    hott_type_expr_t* result = hott_make_app_type(HOTT_TYPE_APP, head.c_str(),
                                                                  nullptr, args.size());
                    for (size_t i = 0; i < args.size(); ++i) result->app.args[i] = args[i];
                    co_return result;
                }
            }
            co_return parsePrimitiveType(type_name);
        }

        // Unexpected token in type expression
        PARSE_ERROR_AT(token, "unexpected token in type expression");
        co_return nullptr;
    }

    // Unexpected token
    PARSE_ERROR_AT(token, "expected type expression");
    co_return nullptr;
}

// ===== END HoTT TYPE EXPRESSION PARSING =====

}  // namespace eshkol::parser_detail
