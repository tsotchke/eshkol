static ParserTask<eshkol_ast_t> parse_string_interpolation_expr(const Token& token,
                                                    const std::string& source) {
    if (is_blank_string(source)) {
        PARSE_ERROR_AT(token, "string interpolation expression cannot be empty");
        co_return {.type = ESHKOL_INVALID};
    }

    SchemeTokenizer expr_tokenizer(source, token.line, token.column);
    eshkol_ast_t expr = (co_await parse_expression(expr_tokenizer));
    if (expr.type == ESHKOL_INVALID) {
        PARSE_ERROR_AT(token, "failed to parse string interpolation expression");
        co_return expr;
    }

    Token trailing = expr_tokenizer.nextToken();
    if (trailing.type != TOKEN_EOF) {
        PARSE_ERROR_AT(token, "string interpolation accepts exactly one expression");
        co_return {.type = ESHKOL_INVALID};
    }

    std::vector<eshkol_ast_t> args;
    args.push_back(make_parser_string_ast("~a", token.line, token.column));
    args.push_back(expr);
    co_return make_parser_call_ast("format", args, token.line, token.column);
}

/**
 * @brief Converts a (possibly interpolated) string token into its AST
 * representation.
 *
 * The lexer records the boundaries of each source expression. Bytes
 * between those ranges belong to the string literal.
 *
 * @return AST node for the (possibly concatenated) string, or
 *         ESHKOL_INVALID on an unterminated or malformed interpolation.
 */
static ParserTask<eshkol_ast_t> parse_interpolated_string_token(const Token& token) {
    if (token.interpolations.empty()) {
        co_return make_parser_string_ast(token.value, token.line, token.column);
    }
    std::vector<eshkol_ast_t> parts;
    size_t literal_start = 0;
    for (const auto& span : token.interpolations) {
        if (span.start > literal_start) {
            parts.push_back(make_parser_string_ast(
                token.value.substr(literal_start, span.start - literal_start),
                token.line, token.column));
        }
        const size_t expr_start = span.start + 2;
        auto formatted = co_await parse_string_interpolation_expr(
            token, token.value.substr(expr_start, span.end - 1 - expr_start));
        if (formatted.type == ESHKOL_INVALID) co_return formatted;
        parts.push_back(formatted);
        literal_start = span.end;
    }
    if (literal_start < token.value.size()) {
        parts.push_back(make_parser_string_ast(token.value.substr(literal_start),
                                              token.line, token.column));
    }
    if (parts.size() == 1) {
        co_return parts[0];
    }
    co_return make_parser_call_ast("string-append", parts, token.line, token.column);
}

/**
 * @brief Parses a single atomic (non-list) token into its eshkol_ast_t
 * representation.
 *
 * Dispatches on token.type:
 *  - TOKEN_STRING: delegates to parse_interpolated_string_token().
 *  - TOKEN_NUMBER: recognizes R7RS special float literals (+inf.0,
 *    -inf.0, +nan.0/-nan.0); rational literals of the form `num/den`
 *    (synthesized as a `(make-rational num den)` call); floating-point
 *    literals (containing '.', 'e', or 'E', parsed with strtod); and
 *    plain integers (parsed with std::stoll, falling back to an
 *    ESHKOL_BIGNUM_LITERAL string payload for values that overflow
 *    int64_t, to be reconstructed as a bignum at codegen time).
 *  - TOKEN_BOOLEAN: `#t`/`#f` literal.
 *  - TOKEN_KEYWORD: a Racket-style self-evaluating `#:name` keyword,
 *    wrapped in ESHKOL_QUOTE_OP so it evaluates to itself.
 *  - TOKEN_CHAR: decodes the token's UTF-8 byte sequence into a single
 *    Unicode codepoint for eshkol_ast_make_char().
 *  - TOKEN_SYMBOL: logic-variable syntax (`?x`, `?name`, ...) becomes an
 *    ESHKOL_LOGIC_VAR_OP node; all other symbols, including the synthesis
 *    hole `??`, become a plain ESHKOL_VAR reference.
 *  - Any other token type: returns an ESHKOL_INVALID node.
 *
 * Malformed numeric literals report a parse error via PARSE_ERROR_AT and
 * leave the node's type as whatever was set before the error (typically
 * ESHKOL_INVALID or a partially-built node).
 */
static ParserTask<eshkol_ast_t> parse_atom(const Token& token) {
    eshkol_ast_t ast = {};  // Zero-initialize all fields
    ast.type = ESHKOL_INVALID;
    stamp_node(ast, token.line, token.column);

    switch (token.type) {
        case TOKEN_STRING: {
            ast = (co_await parse_interpolated_string_token(token));
            break;
        }

        case TOKEN_NUMBER: {
            // The token is R7RS number syntax; the shared recognizer
            // (inc/eshkol/core/number_syntax.h) splits it into canonical
            // parts -- the same decision `read`, string->number and the VM
            // make. An exact integer becomes an int64 literal (or an
            // ESHKOL_BIGNUM_LITERAL string, constructed at codegen, ESH-0123);
            // an exact rational the `(make-rational n d)` desugar; an inexact
            // real a double; a complex number the
            // `(make-rectangular <double> <double>)` desugar, whose parts are
            // always inexact.
            eshkol_numsyn_t syn;
            eshkol_numsyn_status_t st = eshkol_number_syntax_parse(
                token.value.data(), token.value.size(), 10, &syn);
            if (st != ESHKOL_NUMSYN_OK) {
                PARSE_ERROR_AT(token, "invalid numeric literal %s: %s", token.value.c_str(),
                               eshkol_number_syntax_status_message(st));
                break;
            }

            // A signed decimal integer as an int64 or bignum literal node.
            auto build_int = [&](const char* text, eshkol_ast_t* node) {
                *node = eshkol_ast_t{};
                stamp_node(*node, token.line, token.column);
                errno = 0;
                char* endptr = nullptr;
                long long v = std::strtoll(text, &endptr, 10);
                if (errno != ERANGE && endptr && *endptr == '\0') {
                    eshkol_ast_make_int64(node, (int64_t)v);
                    return;
                }
                node->type = ESHKOL_BIGNUM_LITERAL;
                size_t len = std::strlen(text);
                char* ptr = eshkol_ast_string_alloc(len + 1);
                memcpy(ptr, text, len + 1);
                node->str_val.ptr = ptr;
                node->str_val.size = len + 1;
            };
            auto inexact_value = [](const eshkol_numsyn_part_t& p) -> double {
                if (p.kind == ESHKOL_NUMSYN_INFNAN) {
                    double v = p.text[1] == 'i' ? std::numeric_limits<double>::infinity()
                                                : std::numeric_limits<double>::quiet_NaN();
                    return p.text[0] == '-' ? -v : v;
                }
                return std::strtod(p.text, nullptr);
            };
            auto make_call = [&](const char* callee, eshkol_ast_t* operands) {
                ast.type = ESHKOL_OP;
                ast.operation.op = ESHKOL_CALL_OP;
                ast.operation.call_op.func = eshkol::frontend::ast_storage_new<eshkol_ast_t>();
                *ast.operation.call_op.func = eshkol_ast_t{};
                ast.operation.call_op.func->type = ESHKOL_VAR;
                ast.operation.call_op.func->variable.id = eshkol_ast_strdup(callee);
                ast.operation.call_op.func->variable.data = nullptr;
                ast.operation.call_op.num_vars = 2;
                ast.operation.call_op.variables = operands;
            };

            if (syn.form == ESHKOL_NUMSYN_REAL) {
                const eshkol_numsyn_part_t& part = syn.part[0];
                if (part.kind == ESHKOL_NUMSYN_INTEGER) {
                    build_int(part.text, &ast);
                } else if (part.kind == ESHKOL_NUMSYN_RATIONAL) {
                    std::string text(part.text);
                    size_t slash = text.find('/');
                    eshkol_ast_t* operands = eshkol::frontend::ast_storage_new_array<eshkol_ast_t>(2);
                    build_int(text.substr(0, slash).c_str(), &operands[0]);
                    build_int(text.substr(slash + 1).c_str(), &operands[1]);
                    make_call("make-rational", operands);
                } else {
                    eshkol_ast_make_double(&ast, inexact_value(part));
                }
            } else {
                double x = inexact_value(syn.part[0]);
                double y = inexact_value(syn.part[1]);
                if (syn.form == ESHKOL_NUMSYN_POLAR) {
                    double m = x, a = y;
                    x = m * std::cos(a);
                    y = m * std::sin(a);
                }
                eshkol_ast_t* operands = eshkol::frontend::ast_storage_new_array<eshkol_ast_t>(2);
                operands[0] = eshkol_ast_t{};
                operands[1] = eshkol_ast_t{};
                stamp_node(operands[0], token.line, token.column);
                stamp_node(operands[1], token.line, token.column);
                eshkol_ast_make_double(&operands[0], x);
                eshkol_ast_make_double(&operands[1], y);
                make_call("make-rectangular", operands);
            }
            eshkol_number_syntax_free(&syn);
            break;
        }

        case TOKEN_BOOLEAN:
            eshkol_ast_make_bool(&ast, token.value == "#t");
            break;

        case TOKEN_KEYWORD: {
            // `#:name` — Racket-style self-evaluating keyword literal. The
            // token text includes the "#:" prefix so (symbol->string #:foo)
            // returns "#:foo" (preserves round-trip print/read identity).
            // We wrap in QUOTE_OP so the evaluator treats the keyword as a
            // quoted symbol literal rather than a variable reference.
            eshkol_ast_t sym_var = {};
            sym_var.type = ESHKOL_VAR;
            size_t _len = token.value.length();
            sym_var.variable.id = eshkol_ast_string_alloc(_len + 1);
            memcpy(sym_var.variable.id, token.value.c_str(), _len + 1);
            sym_var.variable.data = nullptr;

            ast.type = ESHKOL_OP;
            ast.operation.op = ESHKOL_QUOTE_OP;
            ast.operation.call_op.func = nullptr;
            ast.operation.call_op.num_vars = 1;
            ast.operation.call_op.variables = eshkol::frontend::ast_storage_new_array<eshkol_ast_t>(1);
            ast.operation.call_op.variables[0] = sym_var;
            break;
        }

        case TOKEN_CHAR: {
            uint32_t codepoint;
            if (!eshkol_utf8_read_scalar(token.value.data(), token.value.size(), &codepoint)) {
                PARSE_ERROR_AT(token, "invalid UTF-8 character literal");
                co_return {.type = ESHKOL_INVALID};
            }
            eshkol_ast_make_char(&ast, codepoint);
            break;
        }

        case TOKEN_SYMBOL:
            // Check for logic variable syntax: ?x, ?name, etc. `??` is not a
            // logic variable: it is the synthesis hole identifier (ADR-0052),
            // an ordinary variable reference that the type checker completes
            // when it is unbound.
            if (!token.value.empty() && token.value[0] == '?' && token.value.length() > 1 &&
                token.value != "??") {
                ast.type = ESHKOL_OP;
                ast.operation.op = ESHKOL_LOGIC_VAR_OP;
                // A logic variable is named data, never a lexical binding.
                uint64_t var_id = eshkol_make_logic_var(token_base(token).c_str());
                ast.operation.logic_var_op.var_id = var_id;
                size_t _len = token.value.length();
                ast.operation.logic_var_op.name = eshkol_ast_string_alloc(_len + 1);
                if (ast.operation.logic_var_op.name) {
                    memcpy(const_cast<char*>(ast.operation.logic_var_op.name), token.value.c_str(), _len + 1);
                }
            } else {
                ast.type = ESHKOL_VAR;
                size_t _len = token.value.length();
                ast.variable.id = eshkol_ast_string_alloc(_len + 1);
                if (ast.variable.id) {
                    memcpy(ast.variable.id, token.value.c_str(), _len + 1);
                }
                ast.variable.data = nullptr;
            }
            break;

        default:
            break;
    }

    co_return ast;
}

/**
 * @brief Maps a special-form keyword (e.g. "if", "lambda", "let", "quote")
 * to its eshkol_op_t enum value.
 *
 * Covers R7RS core special forms, Eshkol's ownership-aware memory
 * operators (with-region, owned, move, borrow, shared, weak-ref),
 * automatic-differentiation operators (diff, derivative, gradient,
 * jacobian, hessian, ...), exception handling (guard, raise), multiple
 * values, the neuro-symbolic consciousness engine (unify, make-kb,
 * kb-query, ...), differentiable external memory (dnc-*, sdnc-*), active
 * inference (make-factor-graph, fg-infer!, ...), the global workspace
 * (make-workspace, ws-step!, ...), and R7RS "Wave 3" forms
 * (case-lambda, define-record-type, parameterize, cond-expand, ...).
 *
 * @return The matching eshkol_op_t, or ESHKOL_CALL_OP if @p op is not a
 *         recognized special form (i.e. it should be treated as an
 *         ordinary function call).
 */
static int parser_binding_form_for_spelling(const std::string& spelling) {
#define ESHKOL_PARSER_BINDING_FORM_MATCH(id, spelling_text, flags) \
    if (spelling == spelling_text) return ESHKOL_PARSER_BINDING_FORM_##id;
    ESHKOL_PARSER_BINDING_FORM_TABLE(ESHKOL_PARSER_BINDING_FORM_MATCH)
#undef ESHKOL_PARSER_BINDING_FORM_MATCH
    return -1;
}

static eshkol_op_t parser_binding_form_operator(int form) {
    switch (form) {
        case ESHKOL_PARSER_BINDING_FORM_LET: return ESHKOL_LET_OP;
        case ESHKOL_PARSER_BINDING_FORM_LET_STAR: return ESHKOL_LET_STAR_OP;
        case ESHKOL_PARSER_BINDING_FORM_LETREC: return ESHKOL_LETREC_OP;
        case ESHKOL_PARSER_BINDING_FORM_LETREC_STAR: return ESHKOL_LETREC_STAR_OP;
        case ESHKOL_PARSER_BINDING_FORM_LET_VALUES: return ESHKOL_LET_VALUES_OP;
        case ESHKOL_PARSER_BINDING_FORM_LET_STAR_VALUES: return ESHKOL_LET_STAR_VALUES_OP;
        case ESHKOL_PARSER_BINDING_FORM_NAMED_LET: return ESHKOL_LET_OP;
        case ESHKOL_PARSER_BINDING_FORM_DO: return ESHKOL_DO_OP;
        case ESHKOL_PARSER_BINDING_FORM_INTERNAL_DEFINE: return ESHKOL_DEFINE_OP;
        case ESHKOL_PARSER_BINDING_FORM_LAMBDA_PARAMS: return ESHKOL_LAMBDA_OP;
        case ESHKOL_PARSER_BINDING_FORM_GUARD: return ESHKOL_GUARD_OP;
        case ESHKOL_PARSER_BINDING_FORM_DYNAMIC_WIND: return ESHKOL_DYNAMIC_WIND_OP;
        case ESHKOL_PARSER_BINDING_FORM_PARAMETERIZE: return ESHKOL_PARAMETERIZE_OP;
        case ESHKOL_PARSER_BINDING_FORM_CASE_LAMBDA: return ESHKOL_CASE_LAMBDA_OP;
        case ESHKOL_PARSER_BINDING_FORM_DEFINE_VALUES: return ESHKOL_DEFINE_OP;
        default: return ESHKOL_CALL_OP;
    }
}

static eshkol_op_t get_operator_type(const std::string& op) {
    const int parser_binding_form = parser_binding_form_for_spelling(op);
    if (parser_binding_form >= 0) {
        return parser_binding_form_operator(parser_binding_form);
    }
    if (op == "if") return ESHKOL_IF_OP;
    if (op == "lambda") return ESHKOL_LAMBDA_OP;
    if (op == "let") return ESHKOL_LET_OP;
    if (op == "let*") return ESHKOL_LET_STAR_OP;
    if (op == "letrec") return ESHKOL_LETREC_OP;
    if (op == "letrec*") return ESHKOL_LETREC_STAR_OP;
    if (op == "and") return ESHKOL_AND_OP;
    if (op == "or") return ESHKOL_OR_OP;
    if (op == "cond") return ESHKOL_COND_OP;
    if (op == "case") return ESHKOL_CASE_OP;
    if (op == "match") return ESHKOL_MATCH_OP;
    if (op == "do") return ESHKOL_DO_OP;
    if (op == "when") return ESHKOL_WHEN_OP;
    if (op == "unless") return ESHKOL_UNLESS_OP;
    if (op == "quote") return ESHKOL_QUOTE_OP;
    if (op == "quasiquote") return ESHKOL_QUASIQUOTE_OP;
    if (op == "unquote") return ESHKOL_UNQUOTE_OP;
    if (op == "unquote-splicing") return ESHKOL_UNQUOTE_SPLICING_OP;
    // Note: "compose" is now a user-definable higher-order function, not a special op
    if (op == "define") return ESHKOL_DEFINE_OP;
    if (op == "define-type") return ESHKOL_DEFINE_TYPE_OP;
    if (op == "define-syntax") return ESHKOL_DEFINE_SYNTAX_OP;
    if (op == "let-syntax") return ESHKOL_LET_SYNTAX_OP;
    if (op == "letrec-syntax") return ESHKOL_LETREC_SYNTAX_OP;
    if (op == "call/cc") return ESHKOL_CALL_CC_OP;
    if (op == "call-with-current-continuation") return ESHKOL_CALL_CC_OP;
    if (op == "dynamic-wind") return ESHKOL_DYNAMIC_WIND_OP;
    if (op == "set!") return ESHKOL_SET_OP;
    if (op == "import") return ESHKOL_IMPORT_OP;
    if (op == "require") return ESHKOL_REQUIRE_OP;  // module system: (require module.name ...)
    if (op == "load") return ESHKOL_REQUIRE_OP;     // R7RS load: alias for require with file path
    if (op == "provide") return ESHKOL_PROVIDE_OP;  // module system: (provide name1 name2 ...)
    // Memory management operators (OALR - Ownership-Aware Lexical Regions)
    if (op == "with-region") return ESHKOL_WITH_REGION_OP;
    if (op == "owned") return ESHKOL_OWNED_OP;
    if (op == "move") return ESHKOL_MOVE_OP;
    if (op == "borrow") return ESHKOL_BORROW_OP;
    if (op == "shared") return ESHKOL_SHARED_OP;
    if (op == "weak-ref") return ESHKOL_WEAK_REF_OP;
    if (op == "extern") return ESHKOL_EXTERN_OP;
    if (op == "extern-var") return ESHKOL_EXTERN_VAR_OP;
    if (op == "tensor") return ESHKOL_TENSOR_OP;
    // Note: "vector" is now a function call for Scheme vectors (heterogeneous)
    // Use "tensor" for homogeneous numerical arrays
    // Native source has a dimension-prefixed matrix literal. In bytecode
    // source, matrix is an ordinary procedure name with expression arguments.
    if (op == "matrix" && vm_source_syntax_depth == 0) return ESHKOL_TENSOR_OP;
    if (op == "diff") return ESHKOL_DIFF_OP;
    if (op == "differentiate") return ESHKOL_DIFF_OP;
    // Automatic differentiation operators
    if (op == "derivative") return ESHKOL_DERIVATIVE_OP;
    if (op == "D") return ESHKOL_DERIVATIVE_OP;
    if (op == "taylor") return ESHKOL_TAYLOR_OP;
    if (op == "derivative-n") return ESHKOL_DERIVATIVE_N_OP;
    if (op == "gradient") return ESHKOL_GRADIENT_OP;
    if (op == "jacobian") return ESHKOL_JACOBIAN_OP;
    if (op == "hessian") return ESHKOL_HESSIAN_OP;
    if (op == "divergence") return ESHKOL_DIVERGENCE_OP;
    if (op == "curl") return ESHKOL_CURL_OP;
    if (op == "laplacian") return ESHKOL_LAPLACIAN_OP;
    if (op == "directional-derivative") return ESHKOL_DIRECTIONAL_DERIV_OP;
    // Exception handling operators
    if (op == "guard") return ESHKOL_GUARD_OP;
    if (op == "raise") return ESHKOL_RAISE_OP;
    // Multiple return values operations
    if (op == "values") return ESHKOL_VALUES_OP;
    if (op == "call-with-values") return ESHKOL_CALL_WITH_VALUES_OP;
    if (op == "let-values") return ESHKOL_LET_VALUES_OP;
    if (op == "let*-values") return ESHKOL_LET_STAR_VALUES_OP;
    // Neuro-symbolic consciousness engine operations
    if (op == "unify") return ESHKOL_UNIFY_OP;
    if (op == "make-substitution") return ESHKOL_MAKE_SUBST_OP;
    if (op == "walk") return ESHKOL_WALK_OP;
    if (op == "make-fact") return ESHKOL_MAKE_FACT_OP;
    if (op == "make-kb") return ESHKOL_MAKE_KB_OP;
    if (op == "kb-assert!") return ESHKOL_KB_ASSERT_OP;
    if (op == "kb-query") return ESHKOL_KB_QUERY_OP;
    if (op == "kb-query-prefix") return ESHKOL_KB_QUERY_PREFIX_OP;
    // Differentiable external memory (core.dnc)
    if (op == "make-dnc-memory") return ESHKOL_DNC_MAKE_OP;
    if (op == "dnc-content-address") return ESHKOL_DNC_CONTENT_ADDR_OP;
    if (op == "dnc-loc-address") return ESHKOL_DNC_LOC_ADDR_OP;
    if (op == "dnc-read") return ESHKOL_DNC_READ_OP;
    if (op == "dnc-write!") return ESHKOL_DNC_WRITE_OP;
    if (op == "dnc-alloc-weights") return ESHKOL_DNC_ALLOC_WEIGHTS_OP;
    if (op == "dnc-read-grad") return ESHKOL_DNC_READ_GRAD_OP;
    if (op == "dnc-memory?") return ESHKOL_DNC_PRED_OP;
    // SDNC weight-program (core.sdnc)
    if (op == "sdnc-program") return ESHKOL_SDNC_PROGRAM_OP;
    if (op == "sdnc-run") return ESHKOL_SDNC_RUN_OP;
    if (op == "sdnc-weight-grad") return ESHKOL_SDNC_WEIGHT_GRAD_OP;
    if (op == "sdnc-params") return ESHKOL_SDNC_PARAMS_OP;
    if (op == "sdnc-set-params!") return ESHKOL_SDNC_SET_PARAMS_OP;
    if (op == "sdnc-improve!") return ESHKOL_SDNC_IMPROVE_OP;
    if (op == "sdnc?") return ESHKOL_SDNC_PRED_OP;
    if (op == "logic-var?") return ESHKOL_LOGIC_VAR_PRED_OP;
    if (op == "substitution?") return ESHKOL_SUBSTITUTION_PRED_OP;
    if (op == "kb?") return ESHKOL_KB_PRED_OP;
    // Active inference operations
    if (op == "make-factor-graph") return ESHKOL_MAKE_FACTOR_GRAPH_OP;
    if (op == "fg-add-factor!") return ESHKOL_FG_ADD_FACTOR_OP;
    if (op == "fg-infer!") return ESHKOL_FG_INFER_OP;
    if (op == "fg-observe!") return ESHKOL_FG_OBSERVE_OP;
    if (op == "free-energy") return ESHKOL_FREE_ENERGY_OP;
    if (op == "expected-free-energy") return ESHKOL_EXPECTED_FREE_ENERGY_OP;
    // Global workspace operations
    if (op == "make-workspace") return ESHKOL_MAKE_WORKSPACE_OP;
    if (op == "ws-register!") return ESHKOL_WS_REGISTER_OP;
    if (op == "ws-step!") return ESHKOL_WS_STEP_OP;
    if (op == "fg-update-cpt!") return ESHKOL_FG_UPDATE_CPT_OP;
    // Type predicates
    if (op == "fact?") return ESHKOL_FACT_PRED_OP;
    if (op == "factor-graph?") return ESHKOL_FACTOR_GRAPH_PRED_OP;
    if (op == "workspace?") return ESHKOL_WORKSPACE_PRED_OP;
    // R7RS Wave 3 special forms
    if (op == "case-lambda") return ESHKOL_CASE_LAMBDA_OP;
    if (op == "define-record-type") return ESHKOL_DEFINE_RECORD_TYPE_OP;
    if (op == "parameterize") return ESHKOL_PARAMETERIZE_OP;
    if (op == "make-parameter") return ESHKOL_MAKE_PARAMETER_OP;
    if (op == "cond-expand") return ESHKOL_COND_EXPAND_OP;
    if (op == "include") return ESHKOL_INCLUDE_OP;
    if (op == "include-ci") return ESHKOL_INCLUDE_OP;  // handled same as include
    if (op == "syntax-error") return ESHKOL_SYNTAX_ERROR_OP;
    // Treat arithmetic operations as special CALL_OPs so they get proper argument handling
    // We'll store the operation type in the function name and handle display in the printer
    return ESHKOL_CALL_OP;
}

// parse_quoted_* declared in parser_internal.h

/**
 * @brief Parses @p token as an unsigned 64-bit decimal integer literal.
 *
 * Rejects negative signs, decimal points, fractions ('/'), and exponent
 * markers ('e'/'E'), so it only accepts plain non-negative integer tokens
 * (used by declaration modifiers such as `:align`). On success stores the
 * parsed value in @p out.
 *
 * @param token Tokenizer token to parse; must be a TOKEN_NUMBER.
 * @param out   Receives the parsed value on success; must not be null.
 * @return true if @p token is a valid unsigned 64-bit decimal integer.
 */
#include "parser_modifiers.inc"

// HoTT type expression parsing moved to lib/frontend/parser_types.cpp

// Quoted/quasiquoted datum parsing moved to lib/frontend/parser_datum.cpp

// Closure capture analysis & internal-define->letrec* moved to lib/frontend/parser_ast_transforms.cpp
using eshkol::parser_detail::collectDefinedVariables;
using eshkol::parser_detail::collectBodyDefinedVariables;
using eshkol::parser_detail::collectVariableReferences;
static inline eshkol_ast_t transformInternalDefinesToLetrec(const std::vector<eshkol_ast_t>& body_exprs) {
    return eshkol::parser_detail::transformInternalDefinesToLetrec(body_exprs, g_parse_filename_id);
}
using eshkol::parser_detail::analyzeLambdaCaptures;

static ParserTask<eshkol_ast_t> parse_expression(SchemeTokenizer& tokenizer);

static ParserTask<eshkol_ast_t> parse_list(SchemeTokenizer& tokenizer);
static ParserTask<eshkol_ast_t> parse_vector_body(SchemeTokenizer& tokenizer,
                                                  std::vector<eshkol_ast_t> leading = {});

/**
 * @brief Parses a `define`-style function signature `(name param...)` into an ESHKOL_FUNC AST node.
 *
 * Consumes tokens for the function name followed by its parameter list,
 * supporting plain symbol parameters, inline-typed parameters
 * `(param : type)`, a dotted rest parameter `(name a b . rest)`, and (when
 * @p keyword_formals is non-null) `#:keyword` formals collected into
 * @p keyword_formals. If keyword formals were parsed and no explicit rest
 * parameter was given, a synthetic rest parameter is generated to collect
 * them and @p generated_keyword_rest is set to true.
 *
 * @param keyword_formals Out-param collecting any `#:keyword name` formals;
 *   if null, encountering a keyword formal is a parse error.
 * @param generated_keyword_rest Out-param set to true if a rest parameter
 *   was synthesized to hold keyword formals.
 * @return An ESHKOL_FUNC AST populated with name, parameters, and (if any)
 *   rest-parameter/variadic info, or an ESHKOL_INVALID AST on parse error.
 */
static ParserTask<eshkol_ast_t> parse_function_signature(
    SchemeTokenizer& tokenizer,
    std::vector<KeywordFormal>* keyword_formals,
    bool* generated_keyword_rest) {
    // Parse function signature: (func-name param1 param2 ...)
    // Or:                       (func-name param1 . rest)  - with rest parameter
    // Or:                       (func-name (x : int) (y : real))  - with inline type annotations
    // Returns an AST with function name and parameters
    eshkol_ast_t signature = {.type = ESHKOL_FUNC};
    std::vector<eshkol_ast_t> params;
    std::vector<hott_type_expr_t*> param_types;

    // Initialize variadic fields
    signature.eshkol_func.is_variadic = 0;
    signature.eshkol_func.rest_param = nullptr;
    signature.eshkol_func.param_types = nullptr;
    signature.eshkol_func.return_type = nullptr;
    if (generated_keyword_rest) *generated_keyword_rest = false;

    Token token = tokenizer.nextToken();

    // First token should be the function name
    if (token.type != TOKEN_SYMBOL) {
        PARSE_ERROR_AT(token, "expected function name in define");
        signature.type = ESHKOL_INVALID;
        co_return signature;
    }

    // Set function name
    signature.eshkol_func.id = eshkol_ast_string_copy(token.value);
    signature.eshkol_func.is_lambda = 0;

    const uint32_t signature_line = token.line;
    const uint32_t signature_column = token.column;

    // Parse parameters
    while (true) {
        token = tokenizer.nextToken();
        if (token.type == TOKEN_RPAREN) break;
        if (token.type == TOKEN_EOF) {
            PARSE_ERROR_AT(token, "unexpected end of input in function signature");
            signature.type = ESHKOL_INVALID;
            co_return signature;
        }

        if (token.type == TOKEN_KEYWORD) {
            if (!keyword_formals) {
                PARSE_ERROR_AT(token, "keyword formals are not valid here");
                signature.type = ESHKOL_INVALID;
                co_return signature;
            }
            if (has_keyword_formal(*keyword_formals, token.value)) {
                PARSE_ERROR_AT(token, "duplicate keyword formal in function signature");
                signature.type = ESHKOL_INVALID;
                co_return signature;
            }

            Token param_token = tokenizer.nextToken();
            if (param_token.type != TOKEN_SYMBOL || token_is_dot_delimiter(param_token)) {
                PARSE_ERROR_AT(token, "keyword formal requires a parameter name");
                signature.type = ESHKOL_INVALID;
                co_return signature;
            }

            keyword_formals->push_back(
                {token.value, param_token.value, token.line, token.column});
            signature.eshkol_func.is_variadic = 1;
            continue;
        }

        // Check for dotted rest parameter: (func-name x y . rest)
        if (token_is_dot_delimiter(token)) {
            // Next token should be the rest parameter name
            token = tokenizer.nextToken();
            if (token.type != TOKEN_SYMBOL) {
                PARSE_ERROR_AT(token, "expected rest parameter name after '.'");
                signature.type = ESHKOL_INVALID;
                co_return signature;
            }
            signature.eshkol_func.is_variadic = 1;
            signature.eshkol_func.rest_param = eshkol_ast_string_copy(token.value);

            // Expect closing paren
            token = tokenizer.nextToken();
            if (token.type != TOKEN_RPAREN) {
                PARSE_ERROR_AT(token, "expected ')' after rest parameter");
                signature.type = ESHKOL_INVALID;
                co_return signature;
            }
            break;
        }

        // Check for inline type annotation: (param-name : type)
        if (token.type == TOKEN_LPAREN) {
            // Parse (param-name : type)
            Token param_token = tokenizer.nextToken();
            if (param_token.type != TOKEN_SYMBOL) {
                PARSE_ERROR_AT(token, "expected parameter name in typed parameter");
                signature.type = ESHKOL_INVALID;
                co_return signature;
            }

            // Create parameter AST
            eshkol_ast_t param = {.type = ESHKOL_VAR};
            param.variable.id = eshkol_ast_string_copy(param_token.value);
            param.variable.data = nullptr;

            // Expect colon
            Token colon = tokenizer.nextToken();
            if (colon.type != TOKEN_COLON) {
                PARSE_ERROR_AT(token, "expected ':' after parameter name in typed parameter");
                signature.type = ESHKOL_INVALID;
                co_return signature;
            }

            // Parse type expression
            hott_type_expr_t* type_expr = (co_await parseTypeExpression(tokenizer));
            if (!type_expr) {
                PARSE_ERROR_AT(token, "failed to parse type in typed parameter");
                signature.type = ESHKOL_INVALID;
                co_return signature;
            }

            // Expect closing paren
            Token rparen = tokenizer.nextToken();
            if (rparen.type != TOKEN_RPAREN) {
                PARSE_ERROR_AT(token, "expected ')' after type in typed parameter");
                hott_free_type_expr(type_expr);
                signature.type = ESHKOL_INVALID;
                co_return signature;
            }

            params.push_back(param);
            param_types.push_back(type_expr);

            eshkol_debug("Parsed typed parameter '%s'", param_token.value.c_str());
            continue;
        }

        if (token.type == TOKEN_SYMBOL) {
            eshkol_ast_t param = {.type = ESHKOL_VAR};
            param.variable.id = eshkol_ast_string_copy(token.value);
            param.variable.data = nullptr;
            params.push_back(param);
            param_types.push_back(nullptr);  // No type annotation
        } else {
            PARSE_ERROR_AT(token, "expected parameter name in function signature");
            signature.type = ESHKOL_INVALID;
            co_return signature;
        }
    }

    if (keyword_formals && !keyword_formals->empty() &&
        !signature.eshkol_func.rest_param) {
        std::string generated_rest =
            make_keyword_rest_name(signature_line, signature_column);
        signature.eshkol_func.is_variadic = 1;
        signature.eshkol_func.rest_param = eshkol_ast_string_copy(generated_rest);
        if (generated_keyword_rest) *generated_keyword_rest = true;
    }

    // Set up parameter array
    signature.eshkol_func.num_variables = params.size();
    if (signature.eshkol_func.num_variables > 0) {
        signature.eshkol_func.variables = eshkol::frontend::ast_storage_new_array<eshkol_ast_t>(signature.eshkol_func.num_variables);
        signature.eshkol_func.param_types = new hott_type_expr_t*[signature.eshkol_func.num_variables];
        for (size_t i = 0; i < signature.eshkol_func.num_variables; i++) {
            signature.eshkol_func.variables[i] = params[i];
            signature.eshkol_func.param_types[i] = param_types[i];  // Transfer ownership
        }
    } else {
        signature.eshkol_func.variables = nullptr;
        signature.eshkol_func.param_types = nullptr;
    }

    co_return signature;
}

// Pattern matching parser moved to lib/frontend/parser_datum.cpp

struct LetMatchBinding {
    eshkol_pattern_t* pattern;
    eshkol_ast_t expr;
};

/**
 * @brief Creates a fresh PATTERN_WILDCARD pattern node (matches anything, binds nothing).
 *
 * Used, e.g., as the catch-all clause in `let-match`'s generated failure branch.
 * @return A newly-allocated eshkol_pattern_t; caller owns the result.
 */
static eshkol_pattern_t* make_wildcard_pattern() {
    eshkol_pattern_t* pattern = eshkol::frontend::ast_storage_new<eshkol_pattern_t>();
    pattern->type = PATTERN_WILDCARD;
    return pattern;
}

/**
 * @brief Wraps zero or more expressions into a single AST node for use as a body/sequence.
 *
 * Empty @p exprs yields a null-datum AST; a single expression is returned
 * unwrapped; two or more are combined into an ESHKOL_SEQUENCE_OP node
 * evaluated in order. Used to lower `define-library`/`import`/`let-match`
 * bodies (which may lower to any number of forms) into one AST value.
 *
 * @return The resulting AST node, tagged with @p line / @p column.
 */
static eshkol_ast_t make_sequence_or_null_ast(const std::vector<eshkol_ast_t>& exprs,
                                              uint32_t line,
                                              uint32_t column) {
    if (exprs.empty()) {
        eshkol_ast_t ast = {};
        stamp_node(ast, line, column);
        eshkol_ast_make_null(&ast);
        return ast;
    }
    if (exprs.size() == 1) {
        return exprs[0];
    }

    eshkol_ast_t ast = {};
    ast.type = ESHKOL_OP;
    stamp_node(ast, line, column);
    ast.operation.op = ESHKOL_SEQUENCE_OP;
    ast.operation.sequence_op.num_expressions = exprs.size();
    ast.operation.sequence_op.expressions = eshkol::frontend::ast_storage_new_array<eshkol_ast_t>(exprs.size());
    for (size_t i = 0; i < exprs.size(); i++) {
        ast.operation.sequence_op.expressions[i] = exprs[i];
    }
    return ast;
}

/**
 * @brief Joins an R7RS library-name's symbol @p parts (e.g. `(foo bar baz)`) into an internal module-name string.
 *
 * Parts are joined with `.` (e.g. `(foo bar baz)` becomes `"foo.bar.baz"`),
 * then mapped through the shared built-in library table
 * (inc/eshkol/builtin_libraries.h) so a library Eshkol provides itself —
 * `(scheme base)` — becomes its built-in module name instead of a source file
 * nobody can find. The bytecode VM consults the SAME table in
 * vm_library_name_from_datum(), which is what keeps the two engines agreeing
 * on which libraries exist without a source file.
 */
static std::string join_r7rs_library_name(const std::vector<std::string>& parts) {
    std::string out;
    for (size_t i = 0; i < parts.size(); i++) {
        if (i > 0) out += ".";
        out += parts[i];
    }
    if (const char* builtin = eshkol_builtin_library_module(out.c_str())) {
        return std::string(builtin);
    }
    return out;
}

struct R7rsImportRename {
    std::string from;
    std::string to;
};

struct R7rsImportSpec {
    std::string module;
    std::vector<std::string> only;
    std::vector<std::string> except;
    std::vector<R7rsImportRename> renames;
    std::string prefix;
};

static eshkol_ast_t refused_module(const std::string& name, uint32_t line, uint32_t column) {
    auto message = make_parser_string_ast(ESHKOL_MODULE_REFUSAL_PREFIX + name, line, column);
    return make_parser_call_ast("error", {message}, line, column);
}

/**
 * @brief Builds an ESHKOL_REQUIRE_OP AST node requiring @p modules, with empty
 * per-module import-set metadata.
 *
 * Allocates parallel arrays sized to @p modules.size(). Import modifiers stay
 * metadata on this node and are consumed by the shared binding resolver; the
 * parser never manufactures value-copying `define` aliases.
 */
static eshkol_ast_t make_require_ast(const std::vector<std::string>& modules,
                                     uint32_t line,
                                     uint32_t column) {
    eshkol_ast_t ast = {};
    ast.type = ESHKOL_OP;
    stamp_node(ast, line, column);
    ast.operation.op = ESHKOL_REQUIRE_OP;
    ast.operation.require_op.num_modules = modules.size();
    ast.operation.require_op.module_names = eshkol::frontend::ast_storage_new_array<char*>(modules.size());
    ast.operation.require_op.import_prefixes = eshkol::frontend::ast_storage_new_array<char*>(modules.size());
    ast.operation.require_op.import_except_names = eshkol::frontend::ast_storage_new_array<char**>(modules.size());
    ast.operation.require_op.num_import_except_names = eshkol::frontend::ast_storage_new_array<uint64_t>(modules.size());
    ast.operation.require_op.import_only_names = eshkol::frontend::ast_storage_new_array<char**>(modules.size());
    ast.operation.require_op.num_import_only_names = eshkol::frontend::ast_storage_new_array<uint64_t>(modules.size());
    ast.operation.require_op.import_rename_from = eshkol::frontend::ast_storage_new_array<char**>(modules.size());
    ast.operation.require_op.import_rename_to = eshkol::frontend::ast_storage_new_array<char**>(modules.size());
    ast.operation.require_op.num_import_renames = eshkol::frontend::ast_storage_new_array<uint64_t>(modules.size());
    for (size_t i = 0; i < modules.size(); i++) {
        ast.operation.require_op.module_names[i] = eshkol_ast_string_copy(modules[i]);
        ast.operation.require_op.import_prefixes[i] = nullptr;
        ast.operation.require_op.import_except_names[i] = nullptr;
        ast.operation.require_op.num_import_except_names[i] = 0;
        ast.operation.require_op.import_only_names[i] = nullptr;
        ast.operation.require_op.num_import_only_names[i] = 0;
        ast.operation.require_op.import_rename_from[i] = nullptr;
        ast.operation.require_op.import_rename_to[i] = nullptr;
        ast.operation.require_op.num_import_renames[i] = 0;
    }
    return ast;
}

/**
 * @brief Builds an ESHKOL_REQUIRE_OP AST for a set of parsed R7RS import specs, wiring up per-module prefix/except data.
 *
 * Delegates module-name collection to make_require_ast(), then for each
 * spec fills in the complete import-set metadata. No compatibility aliases
 * are generated: consumers resolve these names to the provider BindingId.
 */
static eshkol_ast_t make_r7rs_require_ast(const std::vector<R7rsImportSpec>& specs,
                                          uint32_t line,
                                          uint32_t column) {
    std::vector<std::string> modules;
    modules.reserve(specs.size());
    for (const auto& spec : specs) {
        if (!eshkol_module_name_allowed(spec.module.c_str()))
            return refused_module(spec.module, line, column);
        modules.push_back(spec.module);
    }

    eshkol_ast_t ast = make_require_ast(modules, line, column);
    for (size_t i = 0; i < specs.size(); i++) {
        const auto& spec = specs[i];
        ast.operation.require_op.import_prefixes[i] = eshkol_ast_string_copy(spec.prefix);
        if (!spec.except.empty()) {
            ast.operation.require_op.num_import_except_names[i] = spec.except.size();
            ast.operation.require_op.import_except_names[i] = eshkol::frontend::ast_storage_new_array<char*>(spec.except.size());
            for (size_t j = 0; j < spec.except.size(); j++) {
                ast.operation.require_op.import_except_names[i][j] =
                    eshkol_ast_string_copy(spec.except[j]);
            }
        }
        if (!spec.only.empty()) {
            ast.operation.require_op.num_import_only_names[i] = spec.only.size();
            ast.operation.require_op.import_only_names[i] = eshkol::frontend::ast_storage_new_array<char*>(spec.only.size());
            for (size_t j = 0; j < spec.only.size(); ++j)
                ast.operation.require_op.import_only_names[i][j] = eshkol_ast_string_copy(spec.only[j]);
        }
        if (!spec.renames.empty()) {
            ast.operation.require_op.num_import_renames[i] = spec.renames.size();
            ast.operation.require_op.import_rename_from[i] = eshkol::frontend::ast_storage_new_array<char*>(spec.renames.size());
            ast.operation.require_op.import_rename_to[i] = eshkol::frontend::ast_storage_new_array<char*>(spec.renames.size());
            for (size_t j = 0; j < spec.renames.size(); ++j) {
                ast.operation.require_op.import_rename_from[i][j] = eshkol_ast_string_copy(spec.renames[j].from);
                ast.operation.require_op.import_rename_to[i][j] = eshkol_ast_string_copy(spec.renames[j].to);
            }
        }
    }
    return ast;
}

/** Build a plain variable definition from an already constructed value AST. */
static eshkol_ast_t make_parser_define_value_ast(const std::string& name,
                                                  eshkol_ast_t value,
                                                  uint32_t line,
                                                  uint32_t column) {
    eshkol_ast_t ast = {};
    ast.type = ESHKOL_OP;
    stamp_node(ast, line, column);
    ast.operation.op = ESHKOL_DEFINE_OP;
    ast.operation.define_op.name = eshkol_ast_string_copy(name);
    ast.operation.define_op.value = eshkol::frontend::ast_storage_new<eshkol_ast_t>(value);
    ast.operation.define_op.is_function = 0;
    ast.operation.define_op.parameters = nullptr;
    ast.operation.define_op.num_params = 0;
    ast.operation.define_op.is_variadic = 0;
    ast.operation.define_op.rest_param = nullptr;
    ast.operation.define_op.is_external = 0;
    ast.operation.define_op.return_type = nullptr;
    ast.operation.define_op.param_types = nullptr;
    return ast;
}

/** Build a set! node used by parser lowerings. */
static eshkol_ast_t make_parser_set_ast(const std::string& name,
                                        eshkol_ast_t value,
                                        uint32_t line,
                                        uint32_t column) {
    eshkol_ast_t ast = {};
    ast.type = ESHKOL_OP;
    stamp_node(ast, line, column);
    ast.operation.op = ESHKOL_SET_OP;
    ast.operation.set_op.name = eshkol_ast_string_copy(name);
    ast.operation.set_op.value = eshkol::frontend::ast_storage_new<eshkol_ast_t>(value);
    return ast;
}

/** Build a lambda node with fixed parameters and an optional rest parameter. */
static eshkol_ast_t make_parser_lambda_ast(const std::vector<std::string>& params,
                                           const std::string* rest_param,
                                           eshkol_ast_t body,
                                           uint32_t line,
                                           uint32_t column) {
    eshkol_ast_t ast = {};
    ast.type = ESHKOL_OP;
    stamp_node(ast, line, column);
    ast.operation.op = ESHKOL_LAMBDA_OP;
    ast.operation.lambda_op.num_params = params.size();
    ast.operation.lambda_op.parameters = params.empty()
        ? nullptr : eshkol::frontend::ast_storage_new_array<eshkol_ast_t>(params.size());
    for (size_t i = 0; i < params.size(); i++) {
        ast.operation.lambda_op.parameters[i] =
            make_parser_var_ast(params[i].c_str(), line, column);
    }
    ast.operation.lambda_op.body = eshkol::frontend::ast_storage_new<eshkol_ast_t>(body);
    ast.operation.lambda_op.captured_vars = nullptr;
    ast.operation.lambda_op.num_captured = 0;
    ast.operation.lambda_op.is_variadic = rest_param ? 1 : 0;
    ast.operation.lambda_op.rest_param = rest_param
        ? eshkol_ast_string_copy(*rest_param) : nullptr;
    ast.operation.lambda_op.return_type = nullptr;
    ast.operation.lambda_op.param_types = nullptr;
    return ast;
}

/**
 * @brief Builds an ESHKOL_PROVIDE_OP AST node exporting the given symbol names.
 *
 * Used to lower an R7RS `define-library` `(export ...)` clause into
 * Eshkol's native provide/export form.
 */
static eshkol_ast_t make_provide_ast(const std::vector<std::string>& exports,
                                     uint32_t line,
                                     uint32_t column) {
    eshkol_ast_t ast = {};
    ast.type = ESHKOL_OP;
    stamp_node(ast, line, column);
    ast.operation.op = ESHKOL_PROVIDE_OP;
    ast.operation.provide_op.num_exports = exports.size();
    ast.operation.provide_op.export_names = eshkol::frontend::ast_storage_new_array<char*>(exports.size());
    ast.operation.provide_op.library_name = nullptr;
    for (size_t i = 0; i < exports.size(); i++) {
        ast.operation.provide_op.export_names[i] = eshkol_ast_string_copy(exports[i]);
    }
    return ast;
}

/**
 * @brief Builds the marker node that establishes an R7RS library in this compilation unit.
 *
 * Identical to a `(provide ...)` node except that it also carries the dotted
 * library name. `process_requires()` (AOT) and the JIT/REPL require handler
 * read that name into the frontend library registry
 * (lib/frontend/library_registry.h), so a later `(import (name ...))` in the
 * same compilation unit resolves without a filesystem search — which is what
 * R7RS-small 5.6.1 requires of a library defined before the forms that import
 * it. Carrying the export list here as well (rather than only on the
 * per-clause provide) is what lets `(import (prefix (name) p:))` build its
 * aliases for a same-unit library.
 *
 * The node generates no code: every lane strips `ESHKOL_PROVIDE_OP` before
 * codegen, and codegen itself lowers it to nil.
 */
static eshkol_ast_t make_library_definition_ast(const std::string& library_name,
                                                const std::vector<std::string>& exports,
                                                uint32_t line,
                                                uint32_t column) {
    eshkol_ast_t ast = make_provide_ast(exports, line, column);
    ast.operation.provide_op.library_name = eshkol_ast_string_copy(library_name);
    return ast;
}

/**
 * @brief Parses a parenthesized R7RS library-name datum, e.g. `(foo bar baz)`, into a joined module name.
 *
 * Expects an opening `(` followed by one or more symbol tokens up to the
 * matching `)`; each part must be a bare symbol (nested sub-forms like
 * `(bar 1)` version specifiers are not supported here). On success, the
 * joined name (via join_r7rs_library_name()) is written to @p out_name.
 *
 * @param form_token Token of the enclosing form, used for error location on
 *   unexpected end-of-input.
 * @param out_name Out-param receiving the joined library/module name; may be null.
 * @param context Short description of the calling form (e.g. "define-library"),
 *   used in error messages.
 * @return true on success; false (with a parse error emitted) on malformed input.
 */
