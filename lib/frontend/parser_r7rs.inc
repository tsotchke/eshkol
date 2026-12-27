static bool parse_r7rs_library_name(SchemeTokenizer& tokenizer,
                                    const Token& form_token,
                                    std::string* out_name,
                                    const char* context) {
    Token open = tokenizer.nextToken();
    if (open.type != TOKEN_LPAREN) {
        PARSE_ERROR_AT(open, "%s requires a parenthesized library name", context);
        return false;
    }

    std::vector<std::string> parts;
    while (true) {
        Token token = tokenizer.nextToken();
        if (token.type == TOKEN_RPAREN) break;
        if (token.type == TOKEN_EOF) {
            PARSE_ERROR_AT(form_token, "unexpected end of input in %s library name", context);
            return false;
        }
        if (token.type != TOKEN_SYMBOL) {
            PARSE_ERROR_AT(token, "%s library name parts must be symbols", context);
            return false;
        }
        parts.push_back(token.value);
    }

    if (parts.empty()) {
        PARSE_ERROR_AT(open, "%s library name cannot be empty", context);
        return false;
    }

    if (out_name) *out_name = join_r7rs_library_name(parts);
    return true;
}

/**
 * @brief Checks whether @p value names one of the R7RS import-set modifiers: `only`, `except`, `prefix`, or `rename`.
 */
static bool is_r7rs_import_modifier(const std::string& spelled) {
    const std::string value = spelled.substr(0, eshkol_syntax_base_length(spelled.c_str()));
    return value == "only" || value == "except" ||
           value == "prefix" || value == "rename";
}

/**
 * @brief Reads a non-empty list of bare symbol tokens up to a closing `)` and appends them to @p out.
 *
 * Used for the symbol lists inside `only`/`except` import-set modifiers.
 *
 * @param form_token Token of the enclosing form, used for error location on
 *   unexpected end-of-input.
 * @param context Short description of the calling construct, used in error messages.
 * @param out Vector that parsed symbol names are appended to.
 * @return true on success; false (with a parse error emitted) if a
 *   non-symbol token is encountered, input ends unexpectedly, or the list
 *   turns out to be empty.
 */
static bool parse_r7rs_symbol_list_until_rparen(SchemeTokenizer& tokenizer,
                                                const Token& form_token,
                                                const char* context,
                                                std::vector<std::string>* out) {
    while (true) {
        Token token = tokenizer.nextToken();
        if (token.type == TOKEN_RPAREN) break;
        if (token.type == TOKEN_EOF) {
            PARSE_ERROR_AT(form_token, "unexpected end of input in %s", context);
            return false;
        }
        if (token.type != TOKEN_SYMBOL) {
            PARSE_ERROR_AT(token, "%s expects symbol names", context);
            return false;
        }
        out->push_back(token.value);
    }
    if (out->empty()) {
        PARSE_ERROR_AT(form_token, "%s expects at least one symbol", context);
        return false;
    }
    return true;
}

/**
 * @brief Recursively parses the body of one R7RS import-set datum (already past its opening `(`) into an R7rsImportSpec.
 *
 * A plain import set is a library name, e.g. `(foo bar)`, which sets
 * @p out_spec's `module`. Otherwise the set may be wrapped in one of the
 * four R7RS modifiers, each of which recursively parses a nested import
 * set and then augments it: `(only <set> name...)` sets the allowed name
 * list, `(except <set> name...)` extends the excluded-name list,
 * `(prefix <set> prefix)` prepends @p prefix to any existing prefix, and
 * `(rename <set> (old new)...)` accumulates old/new rename pairs. The
 * (possibly nested-and-augmented) resulting spec is written to @p out_spec.
 *
 * @param open_token The already-consumed opening `(` token of this import
 *   set, used for error location on unexpected end-of-input.
 * @return true on success; false (with a parse error emitted) on malformed input.
 */
static ParserTask<bool> parse_r7rs_import_set_body(SchemeTokenizer& tokenizer,
                                       const Token& open_token,
                                       R7rsImportSpec* out_spec) {
    Token first = tokenizer.nextToken();
    if (first.type == TOKEN_EOF) {
        PARSE_ERROR_AT(open_token, "unexpected end of input in import set");
        co_return false;
    }
    if (first.type != TOKEN_SYMBOL) {
        PARSE_ERROR_AT(first, "R7RS import set must begin with a library name symbol");
        co_return false;
    }

    if (is_r7rs_import_modifier(first.value)) {
        Token nested_open = tokenizer.nextToken();
        if (nested_open.type != TOKEN_LPAREN) {
            PARSE_ERROR_AT(nested_open, "R7RS %s import requires a nested import set",
                           first.value.c_str());
            co_return false;
        }

        R7rsImportSpec nested;
        if (!(co_await parse_r7rs_import_set_body(tokenizer, nested_open, &nested))) {
            co_return false;
        }

        if (token_is_keyword(first, "only")) {
            std::vector<std::string> names;
            if (!parse_r7rs_symbol_list_until_rparen(tokenizer, first,
                                                     "R7RS only import",
                                                     &names)) {
                co_return false;
            }
            nested.only = names;
            if (out_spec) *out_spec = nested;
            co_return true;
        }

        if (token_is_keyword(first, "except")) {
            std::vector<std::string> names;
            if (!parse_r7rs_symbol_list_until_rparen(tokenizer, first,
                                                     "R7RS except import",
                                                     &names)) {
                co_return false;
            }
            nested.except.insert(nested.except.end(), names.begin(), names.end());
            if (out_spec) *out_spec = nested;
            co_return true;
        }

        if (token_is_keyword(first, "prefix")) {
            Token prefix = tokenizer.nextToken();
            if (prefix.type != TOKEN_SYMBOL) {
                PARSE_ERROR_AT(prefix, "R7RS prefix import expects a prefix symbol");
                co_return false;
            }
            Token close = tokenizer.nextToken();
            if (close.type != TOKEN_RPAREN) {
                PARSE_ERROR_AT(close, "R7RS prefix import takes exactly one prefix");
                co_return false;
            }
            nested.prefix = prefix.value + nested.prefix;
            if (out_spec) *out_spec = nested;
            co_return true;
        }

        std::vector<R7rsImportRename> renames;
        while (true) {
            Token pair_open = tokenizer.nextToken();
            if (pair_open.type == TOKEN_RPAREN) break;
            if (pair_open.type == TOKEN_EOF) {
                PARSE_ERROR_AT(first, "unexpected end of input in R7RS rename import");
                co_return false;
            }
            if (pair_open.type != TOKEN_LPAREN) {
                PARSE_ERROR_AT(pair_open, "R7RS rename import expects parenthesized rename pairs");
                co_return false;
            }
            Token from = tokenizer.nextToken();
            Token to = tokenizer.nextToken();
            Token pair_close = tokenizer.nextToken();
            if (from.type != TOKEN_SYMBOL || to.type != TOKEN_SYMBOL ||
                pair_close.type != TOKEN_RPAREN) {
                PARSE_ERROR_AT(pair_open, "R7RS rename pairs must be (old new)");
                co_return false;
            }
            renames.push_back({from.value, to.value});
        }
        if (renames.empty()) {
            PARSE_ERROR_AT(first, "R7RS rename import expects at least one rename pair");
            co_return false;
        }
        nested.renames.insert(nested.renames.end(), renames.begin(), renames.end());
        if (out_spec) *out_spec = nested;
        co_return true;
    }

    std::vector<std::string> parts;
    parts.push_back(first.value);
    while (true) {
        Token token = tokenizer.nextToken();
        if (token.type == TOKEN_RPAREN) break;
        if (token.type == TOKEN_EOF) {
            PARSE_ERROR_AT(open_token, "unexpected end of input in import set");
            co_return false;
        }
        if (token.type != TOKEN_SYMBOL) {
            PARSE_ERROR_AT(token, "R7RS import set library names must contain only symbols");
            co_return false;
        }
        parts.push_back(token.value);
    }

    if (out_spec) out_spec->module = join_r7rs_library_name(parts);
    co_return true;
}

/**
 * @brief Parses a sequence of parenthesized R7RS import sets up to a closing `)`, appending each to @p specs.
 *
 * Used for the body of an `import` form (or a `define-library` `import`
 * clause): each element must itself be a parenthesized import set, parsed
 * via parse_r7rs_import_set_body().
 *
 * @param form_token Token of the enclosing form, used for error location.
 * @return true on success; false (with a parse error emitted) if a
 *   non-list element is found, input ends unexpectedly, or no import sets
 *   were present.
 */
static ParserTask<bool> parse_r7rs_import_sets(SchemeTokenizer& tokenizer,
                                   const Token& form_token,
                                   std::vector<R7rsImportSpec>* specs) {
    while (true) {
        Token token = tokenizer.nextToken();
        if (token.type == TOKEN_RPAREN) break;
        if (token.type == TOKEN_EOF) {
            PARSE_ERROR_AT(form_token, "unexpected end of input in R7RS import");
            co_return false;
        }
        if (token.type != TOKEN_LPAREN) {
            PARSE_ERROR_AT(token, "R7RS import expects library import sets");
            co_return false;
        }

        R7rsImportSpec spec;
        if (!(co_await parse_r7rs_import_set_body(tokenizer, token, &spec))) {
            co_return false;
        }
        specs->push_back(spec);
    }

    if (specs->empty()) {
        PARSE_ERROR_AT(form_token, "R7RS import expects at least one library");
        co_return false;
    }
    co_return true;
}

/**
 * @brief Lowers parsed R7RS import specs to one metadata-bearing require form.
 *
 * Binding modifiers are retained on the require node. The old compatibility
 * lowering emitted value-copying `define` forms, which lost provider identity
 * and made the compiler, VM, and tools disagree about imported bindings.
 */
static void append_r7rs_import_forms(const std::vector<R7rsImportSpec>& specs,
                                     std::vector<eshkol_ast_t>* forms,
                                     uint32_t line,
                                     uint32_t column) {
    forms->push_back(make_r7rs_require_ast(specs, line, column));
}

/**
 * @brief Builds the AST for a top-level R7RS `import` form from its parsed import specs.
 *
 * Lowers @p specs into a metadata-bearing require form and wraps it into a
 * single AST node with
 * make_sequence_or_null_ast().
 */
static eshkol_ast_t make_r7rs_import_ast(const std::vector<R7rsImportSpec>& specs,
                                         uint32_t line,
                                         uint32_t column) {
    std::vector<eshkol_ast_t> forms;
    append_r7rs_import_forms(specs, &forms, line, column);
    return make_sequence_or_null_ast(forms, line, column);
}

/**
 * @brief Parses an R7RS `(define-library (name ...) <library-declaration>*)` top-level form into a lowered AST.
 *
 * First parses the parenthesized library name, then iterates the library's
 * declaration clauses:
 *  - `(export name...)` contributes to the library's export surface;
 *    renamed exports (`(export (old new))`) are not yet supported.
 *  - `(import <import-set>...)` is parsed via parse_r7rs_import_sets() and
 *    lowered to require/alias forms via append_r7rs_import_forms().
 *  - `(begin expr...)` has each contained expression parsed in place via
 *    parse_expression() and appended as-is.
 *  - any other clause name is a parse error (unsupported clause).
 *
 * The lowered body is followed by a single library-definition marker
 * (make_library_definition_ast()) naming the library and listing every
 * exported symbol. The marker is what makes the library exist for the rest of
 * the compilation unit: the driver's require handling reads it into the
 * frontend library registry, so a later `(import (name ...))` resolves to this
 * library rather than searching the filesystem for a file that was never
 * written (R7RS-small 5.6.1). Emitting it last — after the body, and after any
 * `import` clause of this same library — is what keeps the ordering rule
 * honest: a library is established by its whole `define-library` form, so it
 * cannot satisfy an import written above it.
 *
 * All lowered forms across the library's clauses are combined into a
 * single AST via make_sequence_or_null_ast().
 *
 * @return The combined AST for the whole library body, or an
 *   ESHKOL_INVALID AST on any parse error.
 */
static ParserTask<eshkol_ast_t> parse_define_library_form(SchemeTokenizer& tokenizer,
                                             const Token& form_token) {
    std::string library_name;
    if (!parse_r7rs_library_name(tokenizer, form_token, &library_name,
                                 "define-library")) {
        co_return {.type = ESHKOL_INVALID};
    }

    if (eshkol_stdlib_module_path(library_name.c_str())) {
        PARSE_ERROR_AT(form_token, "library name belongs to the installed stdlib: %s",
                       library_name.c_str());
        co_return {.type = ESHKOL_INVALID};
    }

    std::vector<std::string> library_exports;
    std::vector<eshkol_ast_t> lowered_forms;
    while (true) {
        Token clause_open = tokenizer.nextToken();
        if (clause_open.type == TOKEN_RPAREN) break;
        if (clause_open.type == TOKEN_EOF) {
            PARSE_ERROR_AT(form_token, "unexpected end of input in define-library");
            co_return {.type = ESHKOL_INVALID};
        }
        if (clause_open.type != TOKEN_LPAREN) {
            PARSE_ERROR_AT(clause_open, "define-library clauses must be parenthesized");
            co_return {.type = ESHKOL_INVALID};
        }

        Token clause_name = tokenizer.nextToken();
        if (clause_name.type != TOKEN_SYMBOL) {
            PARSE_ERROR_AT(clause_name, "define-library clause name must be a symbol");
            co_return {.type = ESHKOL_INVALID};
        }

        if (token_is_keyword(clause_name, "export")) {
            std::vector<std::string> exports;
            while (true) {
                Token token = tokenizer.nextToken();
                if (token.type == TOKEN_RPAREN) break;
                if (token.type == TOKEN_EOF) {
                    PARSE_ERROR_AT(clause_name, "unexpected end of input in define-library export");
                    co_return {.type = ESHKOL_INVALID};
                }
                if (token.type == TOKEN_LPAREN) {
                    PARSE_ERROR_AT(token, "R7RS export renaming is not supported yet");
                    co_return {.type = ESHKOL_INVALID};
                }
                if (token.type != TOKEN_SYMBOL) {
                    PARSE_ERROR_AT(token, "define-library export names must be symbols");
                    co_return {.type = ESHKOL_INVALID};
                }
                exports.push_back(token.value);
            }
            if (exports.empty()) {
                PARSE_ERROR_AT(clause_name, "define-library export expects at least one symbol");
                co_return {.type = ESHKOL_INVALID};
            }
            // Accumulated rather than emitted per clause: R7RS allows several
            // `export` clauses, and the library's importable surface is their
            // union, which the single trailing marker carries.
            library_exports.insert(library_exports.end(),
                                   exports.begin(), exports.end());
        } else if (token_is_keyword(clause_name, "import")) {
            std::vector<R7rsImportSpec> specs;
            if (!(co_await parse_r7rs_import_sets(tokenizer, clause_name, &specs))) {
                co_return {.type = ESHKOL_INVALID};
            }
            append_r7rs_import_forms(specs, &lowered_forms, clause_name.line,
                                     clause_name.column);
        } else if (token_is_keyword(clause_name, "begin")) {
            while (true) {
                Token token = tokenizer.nextToken();
                if (token.type == TOKEN_RPAREN) break;
                if (token.type == TOKEN_EOF) {
                    PARSE_ERROR_AT(clause_name, "unexpected end of input in define-library begin");
                    co_return {.type = ESHKOL_INVALID};
                }
                tokenizer.pushBack(token);
                eshkol_ast_t expr = (co_await parse_expression(tokenizer));
                if (expr.type == ESHKOL_INVALID) {
                    co_return expr;
                }
                lowered_forms.push_back(expr);
            }
        } else {
            PARSE_ERROR_AT(clause_name, "unsupported define-library clause '%s'",
                           clause_name.value.c_str());
            co_return {.type = ESHKOL_INVALID};
        }
    }

    tokenizer.noteLibrary(library_name);
    lowered_forms.push_back(make_library_definition_ast(
        library_name, library_exports, form_token.line, form_token.column));

    co_return make_sequence_or_null_ast(lowered_forms, form_token.line, form_token.column);
}

/**
 * @brief Builds the AST for the fallback `(error "let-match pattern failed")` call raised when a `let-match` binding pattern fails to match.
 */
static eshkol_ast_t make_let_match_failure_ast(uint32_t line, uint32_t column) {
    std::vector<eshkol_ast_t> args;
    args.push_back(make_parser_string_ast("let-match pattern failed", line, column));
    return make_parser_call_ast("error", args, line, column);
}

/**
 * @brief Recursively lowers `let-match` bindings starting at @p index into nested ESHKOL_MATCH_OP AST nodes wrapping @p body.
 *
 * For binding @p index, builds a two-clause match on that binding's
 * expression: the first clause uses the binding's pattern with the
 * recursively-built continuation (bindings after @p index, terminating in
 * @p body) as its success branch, and the second is a wildcard clause
 * whose body raises the let-match failure error
 * (make_let_match_failure_ast()). Once @p index reaches the end of
 * @p bindings, simply returns @p body unchanged — the base case of the
 * recursion.
 *
 * @return The (possibly nested) AST implementing all remaining pattern-matched bindings.
 */
static eshkol_ast_t build_let_match_ast(const std::vector<LetMatchBinding>& bindings,
                                        size_t index,
                                        eshkol_ast_t body,
                                        uint32_t line,
                                        uint32_t column) {
    if (index >= bindings.size()) {
        return body;
    }

    eshkol_ast_t success =
        build_let_match_ast(bindings, index + 1, body, line, column);
    eshkol_ast_t failure = make_let_match_failure_ast(line, column);

    eshkol_ast_t ast = {};
    ast.type = ESHKOL_OP;
    stamp_node(ast, line, column);
    ast.operation.op = ESHKOL_MATCH_OP;
    ast.operation.match_op.expr = eshkol::frontend::ast_storage_new<eshkol_ast_t>();
    *ast.operation.match_op.expr = bindings[index].expr;
    ast.operation.match_op.num_clauses = 2;
    ast.operation.match_op.clauses = eshkol::frontend::ast_storage_new_array<eshkol_match_clause_t>(2);

    ast.operation.match_op.clauses[0].pattern = bindings[index].pattern;
    ast.operation.match_op.clauses[0].guard = nullptr;
    ast.operation.match_op.clauses[0].body = eshkol::frontend::ast_storage_new<eshkol_ast_t>();
    *ast.operation.match_op.clauses[0].body = success;

    ast.operation.match_op.clauses[1].pattern = make_wildcard_pattern();
    ast.operation.match_op.clauses[1].guard = nullptr;
    ast.operation.match_op.clauses[1].body = eshkol::frontend::ast_storage_new<eshkol_ast_t>();
    *ast.operation.match_op.clauses[1].body = failure;
    return ast;
}

/**
 * @brief Parses the `let-match` special form `(let-match ((pattern expr) ...) body ...)` into a lowered AST.
 *
 * Parses a required parenthesized list of `(pattern expr)` bindings — each
 * pattern via parse_pattern() and each expression via parse_expression() —
 * followed by one or more body expressions. The body expressions are
 * combined with make_sequence_or_null_ast(), then each binding is lowered,
 * outermost-first, into a chain of pattern-match tests via
 * build_let_match_ast(): if a binding's expression fails to match its
 * pattern, evaluation raises a runtime error instead of proceeding to the
 * next binding or the body.
 *
 * @return The lowered AST for the whole `let-match` form, or an
 *   ESHKOL_INVALID AST if the bindings, patterns, or body fail to parse.
 */
static ParserTask<eshkol_ast_t> parse_let_match_form(SchemeTokenizer& tokenizer,
                                         const Token& form_token) {
    std::vector<LetMatchBinding> bindings;

    Token token = tokenizer.nextToken();
    if (token.type != TOKEN_LPAREN) {
        PARSE_ERROR_AT(form_token,
                       "let-match requires a binding list: (let-match ((pattern expr) ...) body ...)");
        co_return {.type = ESHKOL_INVALID};
    }

    while (true) {
        token = tokenizer.nextToken();
        if (token.type == TOKEN_RPAREN) break;
        if (token.type == TOKEN_EOF) {
            PARSE_ERROR_AT(form_token, "unexpected end of input in let-match bindings");
            co_return {.type = ESHKOL_INVALID};
        }
        if (token.type != TOKEN_LPAREN) {
            PARSE_ERROR_AT(token, "let-match binding must be a list: (pattern expr)");
            co_return {.type = ESHKOL_INVALID};
        }

        LetMatchBinding binding;
        binding.pattern = (co_await parse_pattern(tokenizer));
        if (!binding.pattern || binding.pattern->type == PATTERN_INVALID) {
            PARSE_ERROR_AT(token, "invalid pattern in let-match binding");
            co_return {.type = ESHKOL_INVALID};
        }

        Token expr_start = tokenizer.nextToken();
        if (expr_start.type == TOKEN_RPAREN || expr_start.type == TOKEN_EOF) {
            PARSE_ERROR_AT(token, "let-match binding requires an expression");
            co_return {.type = ESHKOL_INVALID};
        }
        tokenizer.pushBack(expr_start);
        binding.expr = (co_await parse_expression(tokenizer));
        if (binding.expr.type == ESHKOL_INVALID) {
            co_return binding.expr;
        }

        Token close = tokenizer.nextToken();
        if (close.type != TOKEN_RPAREN) {
            PARSE_ERROR_AT(close, "let-match binding takes exactly one expression");
            co_return {.type = ESHKOL_INVALID};
        }

        bindings.push_back(binding);
    }

    std::vector<eshkol_ast_t> body_exprs;
    while (true) {
        token = tokenizer.nextToken();
        if (token.type == TOKEN_RPAREN) break;
        if (token.type == TOKEN_EOF) {
            PARSE_ERROR_AT(form_token, "unexpected end of input in let-match body");
            co_return {.type = ESHKOL_INVALID};
        }
        tokenizer.pushBack(token);
        eshkol_ast_t body_expr = (co_await parse_expression(tokenizer));
        if (body_expr.type == ESHKOL_INVALID) {
            co_return body_expr;
        }
        body_exprs.push_back(body_expr);
    }

    if (body_exprs.empty()) {
        PARSE_ERROR_AT(form_token, "let-match body cannot be empty");
        co_return {.type = ESHKOL_INVALID};
    }

    eshkol_ast_t body =
        make_sequence_or_null_ast(body_exprs, form_token.line, form_token.column);
    co_return build_let_match_ast(bindings, 0, body, form_token.line, form_token.column);
}

/**
 * @brief Parses a parenthesized form after the opening `(` has been consumed,
 * dispatching over the entire set of Scheme/Eshkol special forms.
 *
 * Called with @p tokenizer positioned to read the head of the list. Reads
 * the first token and, when it is a symbol, classifies it via
 * get_operator_type() and then branches through a long if/else-if chain keyed
 * on the resulting operator (with a handful of forms — e.g. `let-match` and
 * `define-library` — dispatched by name to dedicated helper parsers before
 * that). Recognized categories include: binding forms (`let`/`let*`/`letrec`/
 * `letrec*`/`let-values`/`let*-values`/`let-match`/`let-syntax`/
 * `letrec-syntax`); definition forms (`define`, `define-type`,
 * `define-record-type`, `define-syntax`, `define-library`); `lambda` and
 * `case-lambda`; quoting forms (`quote`, `quasiquote`, and their unquote/
 * unquote-splicing counterparts); ordinary control forms (`if`, `cond`,
 * `case`, `when`, `unless`, `do`, `and`, `or`, `begin`, `set!`); R7RS
 * library/module forms (`import`, `require`, `provide`, `include`,
 * `cond-expand`, `extern`, `extern-var`); multiple-values forms (`values`,
 * `call-with-values`); exception handling (`guard`, `raise`) and
 * continuations (`call/cc`, `dynamic-wind`); pattern matching (`match`,
 * `let-match`); ownership/borrow-checking forms (`with-region`, `owned`,
 * `move`, `borrow`, `shared`, `weak-ref`); automatic-differentiation forms
 * (`diff`, `derivative`, `taylor`, `derivative-n`, `gradient`, `jacobian`,
 * `hessian`, `divergence`, `curl`, `laplacian`, `directional-derivative`);
 * tensor literals (`tensor`); parameter objects (`make-parameter`,
 * `parameterize`); promises (`delay`, `delay-force`); a `(: name type)` type
 * annotation; and the neuro-symbolic consciousness-engine operation family
 * (unify/kb-query/workspace/DNC ops).
 *
 * When the head symbol matches none of the recognized special forms (i.e.
 * get_operator_type() reports an ordinary call), or when the head itself is
 * not a bare symbol (e.g. `((lambda ...) ...)` or `(#t 'yes)` appearing as a
 * list head), the function falls through to the default case: the head is
 * treated as the callee expression and the remaining elements are parsed as
 * argument expressions, producing an ESHKOL_CALL_OP AST node.
 */
// R7RS 5.1: a `begin` at the top level of a program splices its forms into
// that top level, so its definitions are top-level definitions. The parser
// learns a list is a top-level form from this flag, which the top-level entry
// points set immediately before parsing a form and parse_list consumes on
// entry, so it never reaches a nested list. A top-level `begin` and a
// top-level `with-region` pass it on to their own forms, which is what makes
// nested splices and a `begin` in a top-level region top-level too.
