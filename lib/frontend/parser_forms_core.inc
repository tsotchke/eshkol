        if (first_symbol == "let" && tokenizer.peekToken().type == TOKEN_SYMBOL) {
            trace_parser_dispatch(token.line, token.column,
                                  static_cast<uint32_t>(ESHKOL_LET_OP),
                                  "named-let");
        }

        if (first_symbol == "let-match") {
            co_return (co_await parse_let_match_form(tokenizer, token));
        }

        if (first_symbol == "define-library") {
            co_return (co_await parse_define_library_form(tokenizer, token));
        }

        // R7RS define-values is lowered into ordinary top-level definitions
        // plus one call-with-values.  The producer is evaluated exactly once;
        // a generated consumer assigns each result into its predeclared global.
        // Using the existing multiple-values machinery keeps arity checking and
        // variadic/dotted formals consistent with lambda semantics.
        if (first_symbol == "define-values") {
            const uint32_t form_line = token.line;
            const uint32_t form_column = token.column;
            std::vector<std::string> names;
            std::string rest_name;
            bool has_rest = false;

            token = tokenizer.nextToken();
            if (token.type == TOKEN_LPAREN) {
                while (true) {
                    token = tokenizer.nextToken();
                    if (token.type == TOKEN_RPAREN) break;
                    if (token.type != TOKEN_SYMBOL) {
                        PARSE_ERROR_AT(token, "define-values formals must be identifiers");
                        ast.type = ESHKOL_INVALID;
                        co_return ast;
                    }
                    if (token_is_dot_delimiter(token)) {
                        token = tokenizer.nextToken();
                        if (token.type != TOKEN_SYMBOL || token_is_dot_delimiter(token)) {
                            PARSE_ERROR_AT(token, "define-values dotted tail must be an identifier");
                            ast.type = ESHKOL_INVALID;
                            co_return ast;
                        }
                        rest_name = token.value;
                        has_rest = true;
                        token = tokenizer.nextToken();
                        if (token.type != TOKEN_RPAREN) {
                            PARSE_ERROR_AT(token, "define-values dotted tail must end the formals list");
                            ast.type = ESHKOL_INVALID;
                            co_return ast;
                        }
                        break;
                    }
                    names.push_back(token.value);
                }
            } else if (token.type == TOKEN_SYMBOL) {
                rest_name = token.value;
                has_rest = true;
            } else {
                PARSE_ERROR_AT(token, "define-values requires an identifier or formals list");
                ast.type = ESHKOL_INVALID;
                co_return ast;
            }

            token = tokenizer.nextToken();
            if (token.type == TOKEN_EOF || token.type == TOKEN_RPAREN) {
                PARSE_ERROR_AT(token, "define-values requires a producer expression");
                ast.type = ESHKOL_INVALID;
                co_return ast;
            }
            tokenizer.pushBack(token);
            eshkol_ast_t producer_expr = (co_await parse_expression(tokenizer));
            if (producer_expr.type == ESHKOL_INVALID) co_return producer_expr;
            token = tokenizer.nextToken();
            if (token.type != TOKEN_RPAREN) {
                PARSE_ERROR_AT(token, "define-values takes exactly one producer expression");
                ast.type = ESHKOL_INVALID;
                co_return ast;
            }

            std::vector<eshkol_ast_t> lowered;
            eshkol_ast_t false_ast = {};
            stamp_node(false_ast, form_line, form_column);
            eshkol_ast_make_bool(&false_ast, false);
            for (const std::string& name : names) {
                lowered.push_back(make_parser_define_value_ast(
                    name, false_ast, form_line, form_column));
            }
            if (has_rest) {
                lowered.push_back(make_parser_define_value_ast(
                    rest_name, false_ast, form_line, form_column));
            }

            std::vector<std::string> temp_names;
            std::vector<eshkol_ast_t> assignments;
            temp_names.reserve(names.size());
            for (size_t i = 0; i < names.size(); i++) {
                std::string temp = ESHKOL_SYNTAX_DESUGAR_PREFIX "define_values_" +
                    std::to_string(form_line) + "_" +
                    std::to_string(form_column) + "_" + std::to_string(i);
                temp_names.push_back(temp);
                assignments.push_back(make_parser_set_ast(
                    names[i], make_parser_var_ast(temp.c_str(), form_line, form_column),
                    form_line, form_column));
            }
            std::string temp_rest;
            const std::string* temp_rest_ptr = nullptr;
            if (has_rest) {
                temp_rest = ESHKOL_SYNTAX_DESUGAR_PREFIX "define_values_rest_" +
                    std::to_string(form_line) + "_" + std::to_string(form_column);
                temp_rest_ptr = &temp_rest;
                assignments.push_back(make_parser_set_ast(
                    rest_name,
                    make_parser_var_ast(temp_rest.c_str(), form_line, form_column),
                    form_line, form_column));
            }
            assignments.push_back(false_ast);

            eshkol_ast_t producer_lambda = make_parser_lambda_ast(
                {}, nullptr, producer_expr, form_line, form_column);
            eshkol_ast_t consumer_lambda = make_parser_lambda_ast(
                temp_names, temp_rest_ptr,
                make_sequence_or_null_ast(assignments, form_line, form_column),
                form_line, form_column);
            eshkol_ast_t invoke = {};
            invoke.type = ESHKOL_OP;
            stamp_node(invoke, form_line, form_column);
            invoke.operation.op = ESHKOL_CALL_WITH_VALUES_OP;
            invoke.operation.call_with_values_op.producer =
                eshkol::frontend::ast_storage_new<eshkol_ast_t>(producer_lambda);
            invoke.operation.call_with_values_op.consumer =
                eshkol::frontend::ast_storage_new<eshkol_ast_t>(consumer_lambda);
            lowered.push_back(invoke);
            co_return make_sequence_or_null_ast(lowered, form_line, form_column);
        }

        // R7RS (delay expr) → (%make-lazy-promise (lambda () expr))
        // (delay-force expr) → (%make-lazy-promise-force (lambda () expr))
        if (first_symbol == "delay" || first_symbol == "delay-force") {
            // Parse the body expression
            eshkol_ast_t body_expr = (co_await parse_expression(tokenizer));
            if (body_expr.type == ESHKOL_INVALID) {
                ast.type = ESHKOL_INVALID;
                co_return ast;
            }
            // Expect closing paren
            token = tokenizer.nextToken();
            if (token.type != TOKEN_RPAREN) {
                PARSE_ERROR_AT(token, "%s requires exactly one expression", first_symbol.c_str());
                ast.type = ESHKOL_INVALID;
                co_return ast;
            }
            // Build: (lambda () body_expr)
            eshkol_ast_t lambda_ast = {};
            lambda_ast.type = ESHKOL_OP;
            lambda_ast.operation.op = ESHKOL_LAMBDA_OP;
            lambda_ast.operation.lambda_op.parameters = nullptr;
            lambda_ast.operation.lambda_op.num_params = 0;
            lambda_ast.operation.lambda_op.body = eshkol::frontend::ast_storage_new<eshkol_ast_t>(body_expr);
            lambda_ast.operation.lambda_op.captured_vars = nullptr;
            lambda_ast.operation.lambda_op.num_captured = 0;
            lambda_ast.operation.lambda_op.is_variadic = false;
            lambda_ast.operation.lambda_op.rest_param = nullptr;
            lambda_ast.operation.lambda_op.return_type = nullptr;
            lambda_ast.operation.lambda_op.param_types = nullptr;
            // Build call: (%make-lazy-promise lambda_ast)
            const char* func_id = (first_symbol == "delay-force")
                ? "%make-lazy-promise-force" : "%make-lazy-promise";
            ast.type = ESHKOL_OP;
            ast.operation.op = ESHKOL_CALL_OP;
            ast.operation.call_op.func = eshkol::frontend::ast_storage_new<eshkol_ast_t>();
            ast.operation.call_op.func->type = ESHKOL_VAR;
            ast.operation.call_op.func->variable.id = eshkol_ast_strdup(func_id);
            ast.operation.call_op.num_vars = 1;
            ast.operation.call_op.variables = eshkol::frontend::ast_storage_new_array<eshkol_ast_t>(1);
            ast.operation.call_op.variables[0] = lambda_ast;
            co_return ast;
        }

        // ADR-0047: (certify (f arg ...)) -> (certify-call "f" f (list arg ...)).
        // The operator must be a name: core.certificate looks up the
        // certifying producer registered under that name, and certify-call
        // returns the value of (f arg ...) whether or not a sink is active.
        if (first_symbol == "certify") {
            Token open = tokenizer.nextToken();
            if (open.type != TOKEN_LPAREN) {
                PARSE_ERROR_AT(open, "certify expects one call (f arg ...)");
                ast.type = ESHKOL_INVALID;
                co_return ast;
            }
            Token op_name = tokenizer.nextToken();
            if (op_name.type != TOKEN_SYMBOL || op_name.verbatim) {
                PARSE_ERROR_AT(op_name, "certify expects a call whose operator is a name");
                ast.type = ESHKOL_INVALID;
                co_return ast;
            }
            std::vector<eshkol_ast_t> call_args;
            while (tokenizer.peekToken().type != TOKEN_RPAREN) {
                if (tokenizer.peekToken().type == TOKEN_EOF) {
                    PARSE_ERROR_AT(op_name, "unterminated call in certify");
                    ast.type = ESHKOL_INVALID;
                    co_return ast;
                }
                eshkol_ast_t arg = (co_await parse_expression(tokenizer));
                if (arg.type == ESHKOL_INVALID) {
                    ast.type = ESHKOL_INVALID;
                    co_return ast;
                }
                call_args.push_back(arg);
            }
            tokenizer.nextToken();  // ) of the call
            Token close = tokenizer.nextToken();
            if (close.type != TOKEN_RPAREN) {
                PARSE_ERROR_AT(close, "certify takes exactly one call");
                ast.type = ESHKOL_INVALID;
                co_return ast;
            }
            std::vector<eshkol_ast_t> certify_args;
            certify_args.push_back(make_parser_string_ast(op_name.value, op_name.line, op_name.column));
            certify_args.push_back(make_parser_var_ast(op_name.value.c_str(), op_name.line, op_name.column));
            certify_args.push_back(make_parser_call_ast("list", call_args, token.line, token.column));
            co_return make_parser_call_ast("certify-call", certify_args, token.line, token.column);
        }

        // Special handling for define - we need to check if next token is LPAREN for function definitions
        if (ast.operation.op == ESHKOL_DEFINE_OP) {
            token = tokenizer.nextToken();
            if (token.type == TOKEN_RPAREN) {
                PARSE_ERROR_AT(token, "define requires arguments");
                ast.type = ESHKOL_INVALID;
                co_return ast;
            }
            
            if (token.type == TOKEN_LPAREN) {
                // Function definition: (define (name params...) body)
                // Or with return type: (define (name params...) : type body)
                std::vector<KeywordFormal> keyword_formals;
                bool generated_keyword_rest = false;
                eshkol_ast_t func_signature =
                    (co_await parse_function_signature(tokenizer, &keyword_formals,
                                             &generated_keyword_rest));
                if (func_signature.type == ESHKOL_INVALID) {
                    ast.type = ESHKOL_INVALID;
                    co_return ast;
                }

                // Check for optional return type annotation: : type
                Token peek = tokenizer.peekToken();
                if (peek.type == TOKEN_COLON) {
                    tokenizer.nextToken();  // consume ':'
                    func_signature.eshkol_func.return_type = (co_await parseTypeExpression(tokenizer));
                    if (!func_signature.eshkol_func.return_type) {
                        PARSE_ERROR_AT(token, "failed to parse return type annotation in define");
                        ast.type = ESHKOL_INVALID;
                        co_return ast;
                    }
                    eshkol_debug("Parsed return type annotation for function '%s'",
                                func_signature.eshkol_func.id);
                }

                const auto& signature = func_signature.eshkol_func;
                bool binds_match = (signature.rest_param && std::string_view(signature.rest_param) == "match") ||
                                   (signature.id && std::string_view(signature.id) == "match");
                for (size_t i = 0; i < signature.num_variables; ++i) {
                    const auto& arg = signature.variables[i];
                    if (arg.type == ESHKOL_VAR && arg.variable.id &&
                        std::string_view(arg.variable.id) == "match") binds_match = true;
                }
                SchemeTokenizer::MatchValueScope value_scope(tokenizer, binds_match || pending_value_match(tokenizer, true));
                // Parse function body (can be multiple expressions)
                std::vector<eshkol_ast_t> body_expressions;
                bool has_modifier_tail = false;
                Token modifier_start;
                
                while (true) {
                    token = tokenizer.nextToken();
                    if (token.type == TOKEN_RPAREN) break;
                    if (token.type == TOKEN_EOF) {
                        PARSE_ERROR_AT(token, "unexpected end of input in function body");
                        ast.type = ESHKOL_INVALID;
                        co_return ast;
                    }
                    if (is_declaration_modifier_start(token)) {
                        has_modifier_tail = true;
                        modifier_start = token;
                        break;
                    }

                    // Push the token back and let parse_expression handle it.
                    // Manual LPAREN/atom dispatch here dropped quote,
                    // quasiquote and #(...) vector tokens (ESH-0091 family);
                    // parse_expression covers every expression-position token.
                    tokenizer.pushBack(token);
                    eshkol_ast_t expr = (co_await parse_expression(tokenizer));
                    body_expressions.push_back(expr);
                }
                
                // Transform internal defines to letrec (if any)
                // This handles: single expression, sequence, and internal defines
                if (body_expressions.empty()) {
                    PARSE_ERROR_AT(token, "function body cannot be empty");
                    ast.type = ESHKOL_INVALID;
                    co_return ast;
                }

                eshkol_ast_t body = transformInternalDefinesToLetrec(body_expressions);

                if (!keyword_formals.empty()) {
                    body = wrap_keyword_formal_body(keyword_formals,
                                                    func_signature.eshkol_func.rest_param,
                                                    body, generated_keyword_rest,
                                                    ast.line, ast.column);
                }
                
                // Set up define operation for function
                ast.operation.define_op.name = eshkol_ast_strdup(func_signature.eshkol_func.id);
                
                ast.operation.define_op.is_function = 1;
                ast.operation.define_op.num_params = func_signature.eshkol_func.num_variables;
                
                if (ast.operation.define_op.num_params > 0) {
                    ast.operation.define_op.parameters = eshkol::frontend::ast_storage_new_array<eshkol_ast_t>(ast.operation.define_op.num_params);
                    for (size_t i = 0; i < ast.operation.define_op.num_params; i++) {
                        ast.operation.define_op.parameters[i] = func_signature.eshkol_func.variables[i];
                    }
                } else {
                    ast.operation.define_op.parameters = nullptr;
                }
                
                ast.operation.define_op.value = eshkol::frontend::ast_storage_new<eshkol_ast_t>();
                *ast.operation.define_op.value = body;

                // Copy variadic information from function signature
                ast.operation.define_op.is_variadic = func_signature.eshkol_func.is_variadic;
                if (func_signature.eshkol_func.rest_param) {
                    ast.operation.define_op.rest_param = eshkol_ast_strdup(func_signature.eshkol_func.rest_param);
                } else {
                    ast.operation.define_op.rest_param = nullptr;
                }

                // Copy HoTT type annotations from function signature
                if (func_signature.eshkol_func.param_types && ast.operation.define_op.num_params > 0) {
                    ast.operation.define_op.param_types = eshkol::frontend::ast_storage_new_array<hott_type_expr_t*>(ast.operation.define_op.num_params);
                    for (size_t i = 0; i < ast.operation.define_op.num_params; i++) {
                        // Transfer ownership of type expressions
                        ast.operation.define_op.param_types[i] = func_signature.eshkol_func.param_types[i];
                    }
                    delete[] func_signature.eshkol_func.param_types;  // Free the temporary array; annotations remain owned
                } else {
                    ast.operation.define_op.param_types = nullptr;
                }
                ast.operation.define_op.return_type = func_signature.eshkol_func.return_type;

                if (has_modifier_tail) {
                    if (!parse_define_modifier_tail(tokenizer, &ast, modifier_start)) {
                        ast.type = ESHKOL_INVALID;
                    }
                }

                co_return ast;
                
            } else if (token.type == TOKEN_SYMBOL) {
                // Variable definition: (define name value)
                eshkol_ast_t name_ast = (co_await parse_atom(token));

                // Parse value expression using parse_expression for full syntax support
                eshkol_ast_t value = (co_await parse_expression(tokenizer));
                
                // Check for closing paren
                token = tokenizer.nextToken();
                if (token.type != TOKEN_RPAREN && !is_declaration_modifier_start(token)) {
                    PARSE_ERROR_AT(token, "expected closing parenthesis after variable value");
                    ast.type = ESHKOL_INVALID;
                    co_return ast;
                }
                
                // Set up define operation for variable
                ast.operation.define_op.name = eshkol_ast_strdup(name_ast.variable.id);
                
                ast.operation.define_op.value = eshkol::frontend::ast_storage_new<eshkol_ast_t>();
                *ast.operation.define_op.value = value;
                
                ast.operation.define_op.is_function = 0;
                ast.operation.define_op.parameters = nullptr;
                ast.operation.define_op.num_params = 0;

                if (is_declaration_modifier_start(token)) {
                    if (!parse_define_modifier_tail(tokenizer, &ast, token)) {
                        ast.type = ESHKOL_INVALID;
                    }
                }
                
                co_return ast;
                
            } else {
                PARSE_ERROR_AT(token, "define first argument must be a symbol or parameter list");
                ast.type = ESHKOL_INVALID;
                co_return ast;
            }
        }

        // Special handling for set! - variable mutation
        if (ast.operation.op == ESHKOL_SET_OP) {
            // Syntax: (set! varname value)
            token = tokenizer.nextToken();
            if (token.type == TOKEN_RPAREN) {
                PARSE_ERROR_AT(token, "set! requires a variable name and value");
                ast.type = ESHKOL_INVALID;
                co_return ast;
            }

            if (token.type != TOKEN_SYMBOL) {
                PARSE_ERROR_AT(token, "set! first argument must be a variable name");
                ast.type = ESHKOL_INVALID;
                co_return ast;
            }

            // Store variable name
            ast.operation.set_op.name = eshkol_ast_string_copy(token.value);

            // Parse value
            token = tokenizer.nextToken();
            if (token.type == TOKEN_EOF || token.type == TOKEN_RPAREN) {
                PARSE_ERROR_AT(token, "set! requires a value");
                ast.type = ESHKOL_INVALID;
                co_return ast;
            }

            // Push token back and let parse_expression handle it — covers
            // TOKEN_LPAREN, atoms, TOKEN_QUOTE (for `'()`/`'sym`),
            // TOKEN_BACKQUOTE, TOKEN_VECTOR_START (for `#(…)` literals),
            // and TOKEN_KEYWORD. The old manual dispatch only covered
            // LPAREN + atom, so `(set! var '())` / `(set! var #(1 2))`
            // silently mis-parsed and tripped the "exactly 2 arguments"
            // check on the stray tokens.
            tokenizer.pushBack(token);
            eshkol_ast_t value = (co_await parse_expression(tokenizer));

            ast.operation.set_op.value = eshkol::frontend::ast_storage_new<eshkol_ast_t>();
            *ast.operation.set_op.value = value;

            // Expect closing paren
            token = tokenizer.nextToken();
            if (token.type != TOKEN_RPAREN) {
                PARSE_ERROR_AT(token, "set! takes exactly 2 arguments: variable name and value");
                ast.type = ESHKOL_INVALID;
                co_return ast;
            }

            co_return ast;
        }

        // Special handling for define-type - type alias definition
        // Syntax: (define-type Name type-expr)
        //     or: (define-type (Name a b) type-expr)  - parameterized
        if (ast.operation.op == ESHKOL_DEFINE_TYPE_OP) {
            token = tokenizer.nextToken();

            std::string type_name;
            std::vector<std::string> type_params;
            std::vector<hott_type_expr_t*> type_param_kinds;

            if (token.type == TOKEN_SYMBOL) {
                // Simple type alias: (define-type Name type-expr)
                type_name = token.value;
            } else if (token.type == TOKEN_LPAREN) {
                // Parameterized type: (define-type (Name a b) type-expr)
                token = tokenizer.nextToken();
                if (token.type != TOKEN_SYMBOL) {
                    PARSE_ERROR_AT(token, "define-type requires type name");
                    ast.type = ESHKOL_INVALID;
                    co_return ast;
                }
                type_name = token.value;

                // Parse type parameters: a bare name, or a name with a
                // declared sort, (m : integer) for an index parameter or
                // (a : (universe 0)) for a type parameter (ADR-0042).
                while (true) {
                    token = tokenizer.nextToken();
                    if (token.type == TOKEN_RPAREN) break;
                    if (token.type == TOKEN_LPAREN) {
                        Token pname = tokenizer.nextToken();
                        decolor_symbol_token(pname);
                        Token colon = tokenizer.nextToken();
                        if (pname.type != TOKEN_SYMBOL || colon.type != TOKEN_COLON) {
                            PARSE_ERROR_AT(token, "a define-type parameter is a name or (name : sort)");
                            ast.type = ESHKOL_INVALID;
                            co_return ast;
                        }
                        hott_type_expr_t* kind = (co_await parseTypeExpression(tokenizer));
                        Token close = tokenizer.nextToken();
                        if (!kind || close.type != TOKEN_RPAREN) {
                            PARSE_ERROR_AT(token, "expected ) after the sort of define-type parameter %s",
                                           pname.value.c_str());
                            ast.type = ESHKOL_INVALID;
                            co_return ast;
                        }
                        type_params.push_back(pname.value);
                        type_param_kinds.resize(type_params.size(), nullptr);
                        type_param_kinds.back() = kind;
                        continue;
                    }
                    if (token.type != TOKEN_SYMBOL) {
                        PARSE_ERROR_AT(token, "define-type parameters must be symbols");
                        ast.type = ESHKOL_INVALID;
                        co_return ast;
                    }
                    type_params.push_back(token.value);
                    type_param_kinds.resize(type_params.size(), nullptr);
                }
            } else {
                PARSE_ERROR_AT(token, "define-type requires type name or (name params...)");
                ast.type = ESHKOL_INVALID;
                co_return ast;
            }

            // Parse type expression
            hott_type_expr_t* type_expr = (co_await parseTypeExpression(tokenizer));
            if (!type_expr) {
                PARSE_ERROR_AT(token, "failed to parse type expression in define-type");
                ast.type = ESHKOL_INVALID;
                co_return ast;
            }

            // Expect closing paren
            token = tokenizer.nextToken();
            if (token.type != TOKEN_RPAREN) {
                PARSE_ERROR_AT(token, "expected ')' after define-type");
                hott_free_type_expr(type_expr);
                ast.type = ESHKOL_INVALID;
                co_return ast;
            }

            // Set up define-type operation
            ast.operation.define_type_op.name = eshkol_ast_string_copy(type_name);
            ast.operation.define_type_op.type_expr = type_expr;
            ast.operation.define_type_op.num_type_params = type_params.size();

            if (!type_params.empty()) {
                ast.operation.define_type_op.type_params = eshkol::frontend::ast_storage_new_array<char*>(type_params.size());
                for (size_t i = 0; i < type_params.size(); i++) {
                    ast.operation.define_type_op.type_params[i] = eshkol_ast_string_copy(type_params[i]);
                }
            } else {
                ast.operation.define_type_op.type_params = nullptr;
            }
            ast.operation.define_type_op.type_param_kinds = nullptr;
            bool any_kind = false;
            for (auto* kind : type_param_kinds) any_kind = any_kind || kind;
            if (any_kind) {
                ast.operation.define_type_op.type_param_kinds =
                    eshkol::frontend::ast_storage_new_array<hott_type_expr_t*>(type_params.size());
                for (size_t i = 0; i < type_params.size(); i++) {
                    ast.operation.define_type_op.type_param_kinds[i] =
                        i < type_param_kinds.size() ? type_param_kinds[i] : nullptr;
                }
            }

            eshkol_debug("Parsed define-type '%s' with %zu type parameters",
                        type_name.c_str(), type_params.size());
            co_return ast;
        }

        // Special handling for if - conditional expression
        if (ast.operation.op == ESHKOL_IF_OP) {
            // Syntax: (if condition then-expr else-expr)
            
            // Parse condition — use parse_expression for full syntax support
            // (handles #(...) vectors, quoted data, backquotes, etc.)
            eshkol_ast_t condition = (co_await parse_expression(tokenizer));
            if (condition.type == ESHKOL_INVALID) {
                PARSE_ERROR_AT(token, "if requires condition as first argument");
                ast.type = ESHKOL_INVALID;
                co_return ast;
            }

            // Parse then expression — same full expression support
            eshkol_ast_t then_expr = (co_await parse_expression(tokenizer));
            if (then_expr.type == ESHKOL_INVALID) {
                PARSE_ERROR_AT(token, "if requires then-expression as second argument");
                ast.type = ESHKOL_INVALID;
                co_return ast;
            }
            
            // Parse else expression (optional in Scheme)
            token = tokenizer.nextToken();

            eshkol_ast_t else_expr;
            bool has_else = false;

            if (token.type == TOKEN_RPAREN) {
                // No else clause: the form evaluates to the unspecified value
                // (ADR-0024), spelled as a call to `void`, not to '().
                else_expr = *eshkol_alloc_symbolic_ast();
                else_expr.type = ESHKOL_OP;
                else_expr.operation.op = ESHKOL_CALL_OP;
                else_expr.operation.call_op.func = eshkol_make_var_ast("void");
                else_expr.operation.call_op.num_vars = 0;
                else_expr.operation.call_op.variables = nullptr;
                has_else = false;
            } else if (token.type == TOKEN_EOF) {
                PARSE_ERROR_AT(token, "unexpected end of input in if expression");
                ast.type = ESHKOL_INVALID;
                co_return ast;
            } else {
                // Push back and use parse_expression for full syntax support
                // (handles #(...) vectors, quotes, backquotes, etc.)
                tokenizer.pushBack(token);
                else_expr = (co_await parse_expression(tokenizer));
                has_else = true;
            }

            // Check for closing paren (only if we had an else clause)
            if (has_else) {
                token = tokenizer.nextToken();
                if (token.type != TOKEN_RPAREN) {
                    // Noesis Quirk 7: users coming from C/Python treat the
                    // else branch as a "block" and pile multiple expressions
                    // there. R7RS §4.1.5 requires exactly three subforms —
                    // (if <test> <then> <else>) — so extra expressions must
                    // be wrapped in (begin ...). Give a targeted diagnostic
                    // instead of the generic "expected closing parenthesis"
                    // which leaves the user guessing.
                    PARSE_ERROR_AT(token,
                        "if expects three subforms (test, then, else); got "
                        "an extra expression in the else position. Wrap "
                        "multiple else expressions in (begin ...), or switch "
                        "to cond.");
                    ast.type = ESHKOL_INVALID;
                    co_return ast;
                }
            }
            
            // Preserve the resolved builtin binding. IF_OP uses the same
            // three call_op operands but cannot be captured by a later macro.
            ast.operation.op = ESHKOL_IF_OP;
            
            // Create function name AST node for "if"
            ast.operation.call_op.func = eshkol::frontend::ast_storage_new<eshkol_ast_t>();
            ast.operation.call_op.func->type = ESHKOL_VAR;
            ast.operation.call_op.func->variable.id = eshkol_ast_strdup("if");
            ast.operation.call_op.func->variable.data = nullptr;
            
            // Set up arguments: condition, then-expr, else-expr
            ast.operation.call_op.num_vars = 3;
            ast.operation.call_op.variables = eshkol::frontend::ast_storage_new_array<eshkol_ast_t>(3);
            ast.operation.call_op.variables[0] = condition;
            ast.operation.call_op.variables[1] = then_expr;
            ast.operation.call_op.variables[2] = else_expr;
            
            co_return ast;
        }
        
        // Special handling for lambda - anonymous function
        if (ast.operation.op == ESHKOL_LAMBDA_OP) {
            // Syntax: (lambda (param1 param2 ...) body)
            // Or:     (lambda (param1 param2 . rest) body)  - with rest parameter
            // Or:     (lambda args body)                     - variadic, all args as list
            // Or:     (lambda ((x : int) (y : real)) body)   - with inline type annotations

            // Initialize variadic fields
            ast.operation.lambda_op.is_variadic = 0;
            ast.operation.lambda_op.rest_param = nullptr;
            ast.operation.lambda_op.param_types = nullptr;
            ast.operation.lambda_op.return_type = nullptr;

            // Parse parameter list or single symbol
            token = tokenizer.nextToken();

            std::vector<eshkol_ast_t> params;
            std::vector<hott_type_expr_t*> param_types;
            std::vector<KeywordFormal> keyword_formals;
            bool generated_keyword_rest = false;

            if (token.type == TOKEN_SYMBOL) {
                // Variadic lambda: (lambda args body)
                // All arguments are captured as a single list parameter
                ast.operation.lambda_op.is_variadic = 1;
                ast.operation.lambda_op.rest_param = eshkol_ast_string_copy(token.value);
                // No fixed parameters
            } else if (token.type == TOKEN_LPAREN) {
                // Regular parameter list or mixed with rest parameter
                while (true) {
                    token = tokenizer.nextToken();
                    if (token.type == TOKEN_RPAREN) break;
                    if (token.type == TOKEN_EOF) {
                        PARSE_ERROR_AT(token, "unexpected end of input in lambda parameter list");
                        ast.type = ESHKOL_INVALID;
                        co_return ast;
                    }

                    if (token.type == TOKEN_KEYWORD) {
                        if (has_keyword_formal(keyword_formals, token.value)) {
                            PARSE_ERROR_AT(token, "duplicate keyword formal in lambda");
                            ast.type = ESHKOL_INVALID;
                            co_return ast;
                        }

                        Token param_token = tokenizer.nextToken();
                        if (param_token.type != TOKEN_SYMBOL || token_is_dot_delimiter(param_token)) {
                            PARSE_ERROR_AT(token, "keyword formal requires a parameter name");
                            ast.type = ESHKOL_INVALID;
                            co_return ast;
                        }

                        keyword_formals.push_back(
                            {token.value, param_token.value, token.line, token.column});
                        ast.operation.lambda_op.is_variadic = 1;
                        continue;
                    }

                    // Check for dotted rest parameter: (x y . rest)
                    if (token_is_dot_delimiter(token)) {
                        // Next token should be the rest parameter name
                        token = tokenizer.nextToken();
                        if (token.type != TOKEN_SYMBOL) {
                            PARSE_ERROR_AT(token, "expected rest parameter name after '.'");
                            ast.type = ESHKOL_INVALID;
                            co_return ast;
                        }
                        ast.operation.lambda_op.is_variadic = 1;
                        ast.operation.lambda_op.rest_param = eshkol_ast_string_copy(token.value);

                        // Expect closing paren
                        token = tokenizer.nextToken();
                        if (token.type != TOKEN_RPAREN) {
                            PARSE_ERROR_AT(token, "expected ')' after rest parameter");
                            ast.type = ESHKOL_INVALID;
                            co_return ast;
                        }
                        break;
                    }

                    // Check for inline type annotation: (param-name : type)
                    if (token.type == TOKEN_LPAREN) {
                        Token param_token = tokenizer.nextToken();
                        if (param_token.type != TOKEN_SYMBOL) {
                            PARSE_ERROR_AT(token, "expected parameter name in typed lambda parameter");
                            ast.type = ESHKOL_INVALID;
                            co_return ast;
                        }

                        eshkol_ast_t param = {.type = ESHKOL_VAR};
                        param.variable.id = eshkol_ast_string_copy(param_token.value);
                        param.variable.data = nullptr;

                        Token colon = tokenizer.nextToken();
                        if (colon.type != TOKEN_COLON) {
                            PARSE_ERROR_AT(token, "expected ':' after parameter name in typed lambda parameter");
                            ast.type = ESHKOL_INVALID;
                            co_return ast;
                        }

                        hott_type_expr_t* type_expr = (co_await parseTypeExpression(tokenizer));
                        if (!type_expr) {
                            PARSE_ERROR_AT(token, "failed to parse type in typed lambda parameter");
                            ast.type = ESHKOL_INVALID;
                            co_return ast;
                        }

                        Token rparen = tokenizer.nextToken();
                        if (rparen.type != TOKEN_RPAREN) {
                            PARSE_ERROR_AT(token, "expected ')' after type in typed lambda parameter");
                            hott_free_type_expr(type_expr);
                            ast.type = ESHKOL_INVALID;
                            co_return ast;
                        }

                        params.push_back(param);
                        param_types.push_back(type_expr);
                        continue;
                    }

                    if (token.type == TOKEN_SYMBOL) {
                        eshkol_ast_t param = {.type = ESHKOL_VAR};
                        param.variable.id = eshkol_ast_string_copy(token.value);
                        param.variable.data = nullptr;
                        params.push_back(param);
                        param_types.push_back(nullptr);  // No type annotation
                    } else {
                        PARSE_ERROR_AT(token, "expected parameter name in lambda");
                        ast.type = ESHKOL_INVALID;
                        co_return ast;
                    }
                }
            } else {
                PARSE_ERROR_AT(token, "lambda requires parameter list or rest parameter symbol");
                ast.type = ESHKOL_INVALID;
                co_return ast;
            }

            if (!keyword_formals.empty() && !ast.operation.lambda_op.rest_param) {
                std::string generated_rest =
                    make_keyword_rest_name(ast.line, ast.column);
                ast.operation.lambda_op.is_variadic = 1;
                ast.operation.lambda_op.rest_param = eshkol_ast_string_copy(generated_rest);
                generated_keyword_rest = true;
            }

            // Check for optional return type annotation: : type
            // Syntax: (lambda (params...) : type body)
            Token peek = tokenizer.peekToken();
            if (peek.type == TOKEN_COLON) {
                tokenizer.nextToken();  // consume ':'
                ast.operation.lambda_op.return_type = (co_await parseTypeExpression(tokenizer));
                if (!ast.operation.lambda_op.return_type) {
                    PARSE_ERROR_AT(token, "failed to parse return type annotation in lambda");
                    ast.type = ESHKOL_INVALID;
                    co_return ast;
                }
                eshkol_debug("Parsed return type annotation for lambda");
            }

            const char* tail_name = ast.operation.lambda_op.rest_param;
            bool binds_match = tail_name && std::string_view(tail_name) == "match";
            for (const auto& arg : params)
                if (arg.type == ESHKOL_VAR && arg.variable.id &&
                    std::string_view(arg.variable.id) == "match") binds_match = true;
            SchemeTokenizer::MatchValueScope value_scope(tokenizer, binds_match || pending_value_match(tokenizer, true));
            // Parse lambda body (can be multiple expressions with internal defines)
            std::vector<eshkol_ast_t> body_expressions;

            while (true) {
                token = tokenizer.nextToken();
                if (token.type == TOKEN_RPAREN) break;
                if (token.type == TOKEN_EOF) {
                    PARSE_ERROR_AT(token, "unexpected end of input in lambda body");
                    ast.type = ESHKOL_INVALID;
                    co_return ast;
                }

                // Push the token back and let parse_expression handle it —
                // covers quote, quasiquote, #(...) vectors and every other
                // expression-position token (ESH-0091 family).
                tokenizer.pushBack(token);
                eshkol_ast_t expr = (co_await parse_expression(tokenizer));
                body_expressions.push_back(expr);
            }

            if (body_expressions.empty()) {
                PARSE_ERROR_AT(token, "lambda requires body expression");
                ast.type = ESHKOL_INVALID;
                co_return ast;
            }

            // Transform internal defines to letrec (same as function define)
            eshkol_ast_t body = transformInternalDefinesToLetrec(body_expressions);

            if (!keyword_formals.empty()) {
                body = wrap_keyword_formal_body(keyword_formals,
                                                ast.operation.lambda_op.rest_param,
                                                body, generated_keyword_rest,
                                                ast.line, ast.column);
            }
            
            // Set up lambda operation
            ast.operation.lambda_op.num_params = params.size();
            if (ast.operation.lambda_op.num_params > 0) {
                ast.operation.lambda_op.parameters = eshkol::frontend::ast_storage_new_array<eshkol_ast_t>(ast.operation.lambda_op.num_params);
                ast.operation.lambda_op.param_types = eshkol::frontend::ast_storage_new_array<hott_type_expr_t*>(ast.operation.lambda_op.num_params);
                for (size_t i = 0; i < ast.operation.lambda_op.num_params; i++) {
                    ast.operation.lambda_op.parameters[i] = params[i];
                    ast.operation.lambda_op.param_types[i] = param_types[i];  // Transfer ownership
                }
            } else {
                ast.operation.lambda_op.parameters = nullptr;
                ast.operation.lambda_op.param_types = nullptr;
            }
            
                ast.operation.lambda_op.body = eshkol::frontend::ast_storage_new<eshkol_ast_t>();
            *ast.operation.lambda_op.body = body;
            
            // Analyze for captured variables
            // NOTE: During parsing we don't have complete scope context yet
            // Real capture analysis happens in codegen via findFreeVariables()
            // Pass empty set for now - this just populates AST structure
            std::set<std::string> empty_parent_scope;
            std::vector<std::string> captures = analyzeLambdaCaptures(&body, params, empty_parent_scope);
            
            if (!captures.empty()) {
                // Lambda has captured variables - populate AST
                ast.operation.lambda_op.num_captured = captures.size();
                ast.operation.lambda_op.captured_vars = eshkol::frontend::ast_storage_new_array<eshkol_ast_t>(captures.size());
                
                for (size_t i = 0; i < captures.size(); i++) {
                    ast.operation.lambda_op.captured_vars[i].type = ESHKOL_VAR;
                    { size_t _len = captures[i].length();
                    ast.operation.lambda_op.captured_vars[i].variable.id =
                        eshkol_ast_string_alloc(_len + 1);
                    memcpy(ast.operation.lambda_op.captured_vars[i].variable.id,
                           captures[i].c_str(), _len + 1); }
                    ast.operation.lambda_op.captured_vars[i].variable.data = nullptr;
                }
                
                eshkol_debug("Lambda has %zu captured variables", captures.size());
            } else {
                // No captured variables
                ast.operation.lambda_op.captured_vars = nullptr;
                ast.operation.lambda_op.num_captured = 0;
            }
            
            co_return ast;
        }
        
        // Special handling for let/let*/letrec/letrec* - local variable bindings
        // let: bindings can't reference each other
        // let*: sequential (each binding can reference previous ones)
        // letrec: all bindings visible to all values (mutual recursion)
        // letrec*: sequential + recursive (R7RS: left-to-right with mutual visibility)
        // We use the same parsing - codegen handles the difference
        if (ast.operation.op == ESHKOL_LET_OP || ast.operation.op == ESHKOL_LET_STAR_OP ||
            ast.operation.op == ESHKOL_LETREC_OP || ast.operation.op == ESHKOL_LETREC_STAR_OP) {
            // Syntax: (let ((var1 val1) (var2 val2) ...) body)
            // Named let: (let name ((var1 init1) ...) body)

            // Parse bindings list (or name for named let)
            token = tokenizer.nextToken();

            // Check for named let: (let name ((var init) ...) body)
            // Named let is only valid for regular let, not let* or letrec
            std::string named_let_name;
            if (ast.operation.op == ESHKOL_LET_OP && token.type == TOKEN_SYMBOL) {
                // This is a named let - save the name and get the bindings
                named_let_name = token.value;
                eshkol_debug("Parsing named let with name '%s'", named_let_name.c_str());
                token = tokenizer.nextToken();
            }

            if (token.type != TOKEN_LPAREN) {
                PARSE_ERROR_AT(token, "let requires bindings list as first argument");
                ast.type = ESHKOL_INVALID;
                co_return ast;
            }

            std::vector<eshkol_ast_t> bindings;
            std::vector<hott_type_expr_t*> binding_types;

            const bool recursive_scope = ast.operation.op == ESHKOL_LETREC_OP ||
                                         ast.operation.op == ESHKOL_LETREC_STAR_OP;
            SchemeTokenizer::MatchValueScope initializers(tokenizer,
                recursive_scope && pending_value_match(tokenizer, false));
            // Parse each binding: (variable value) or (variable : type value)
            while (true) {
                token = tokenizer.nextToken();
                if (token.type == TOKEN_RPAREN) break;
                if (token.type == TOKEN_EOF) {
                    PARSE_ERROR_AT(token, "unexpected end of input in let bindings");
                    ast.type = ESHKOL_INVALID;
                    co_return ast;
                }

                if (token.type != TOKEN_LPAREN) {
                    PARSE_ERROR_AT(token, "let binding must be a list (variable value) or (variable : type value)");
                    ast.type = ESHKOL_INVALID;
                    co_return ast;
                }

                // Parse variable name
                token = tokenizer.nextToken();
                if (token.type != TOKEN_SYMBOL) {
                    PARSE_ERROR_AT(token, "let binding must start with variable name");
                    ast.type = ESHKOL_INVALID;
                    co_return ast;
                }

                eshkol_ast_t var_ast = {.type = ESHKOL_VAR};
                var_ast.variable.id = eshkol_ast_string_copy(token.value);
                var_ast.variable.data = nullptr;

                // Check for optional type annotation: (var : type value)
                hott_type_expr_t* binding_type = nullptr;
                Token peek = tokenizer.peekToken();
                if (peek.type == TOKEN_COLON) {
                    tokenizer.nextToken();  // consume ':'
                    binding_type = (co_await parseTypeExpression(tokenizer));
                    if (!binding_type) {
                        PARSE_ERROR_AT(token, "failed to parse type annotation in let binding");
                        ast.type = ESHKOL_INVALID;
                        co_return ast;
                    }
                    eshkol_debug("Parsed type annotation for let binding '%s'", var_ast.variable.id);
                }

                // Parse value expression using parse_expression for full syntax support
                eshkol_ast_t val_ast = (co_await parse_expression(tokenizer));
                
                if (val_ast.type == ESHKOL_INVALID) {
                    ast.type = ESHKOL_INVALID;
                    co_return ast;
                }
                
                // Check for closing paren of binding
                token = tokenizer.nextToken();
                if (token.type != TOKEN_RPAREN) {
                    PARSE_ERROR_AT(token, "expected closing parenthesis after let binding");
                    ast.type = ESHKOL_INVALID;
                    co_return ast;
                }
                
                // Store binding as a cons cell (var . val)
                eshkol_ast_t binding = {.type = ESHKOL_CONS};
                binding.cons_cell.car = eshkol::frontend::ast_storage_new<eshkol_ast_t>();
                *binding.cons_cell.car = var_ast;
                binding.cons_cell.cdr = eshkol::frontend::ast_storage_new<eshkol_ast_t>();
                *binding.cons_cell.cdr = val_ast;

                if (ast.operation.op == ESHKOL_LET_STAR_OP && var_ast.variable.id &&
                    std::string_view(var_ast.variable.id) == "match")
                    initializers.activate(); // only subsequent RHSs and the body
                bindings.push_back(binding);
                binding_types.push_back(binding_type);  // May be nullptr if no annotation
            }
            
            // Enter only after initializers. A named let cannot see its
            // own name in those expressions.
            bool binds_match = named_let_name == "match";
            for (const auto& binding : bindings) {
                const auto* variable = binding.cons_cell.car;
                if (variable && variable->type == ESHKOL_VAR && variable->variable.id &&
                    std::string_view(variable->variable.id) == "match") binds_match = true;
            }
            SchemeTokenizer::MatchValueScope value_scope(tokenizer, binds_match || pending_value_match(tokenizer, true));
            // Parse body expressions (can be multiple, like in define)
            std::vector<eshkol_ast_t> body_expressions;
            
            while (true) {
                token = tokenizer.nextToken();
                if (token.type == TOKEN_RPAREN) break;
                if (token.type == TOKEN_EOF) {
                    PARSE_ERROR_AT(token, "unexpected end of input in let body");
                    ast.type = ESHKOL_INVALID;
                    co_return ast;
                }
                
                // Push the token back and let parse_expression handle it.
                // Manual LPAREN/atom dispatch here dropped quote, quasiquote
                // and #(...) vector tokens in let-family body positions
                // (ESH-0091): 'ok became parse_atom(TOKEN_QUOTE) → INVALID,
                // invalidating the whole let and leaving the datum tokens to
                // be re-parsed as spurious sibling expressions.
                tokenizer.pushBack(token);
                eshkol_ast_t expr = (co_await parse_expression(tokenizer));

                if (expr.type == ESHKOL_INVALID) {
                    ast.type = ESHKOL_INVALID;
                    co_return ast;
                }

                body_expressions.push_back(expr);
            }

            if (body_expressions.empty()) {
                PARSE_ERROR_AT(token, "let body cannot be empty");
                ast.type = ESHKOL_INVALID;
                co_return ast;
            }
            
            // Transform internal defines to letrec (same as function and lambda bodies)
            // This handles: single expression, sequence, and internal defines
            eshkol_ast_t body = transformInternalDefinesToLetrec(body_expressions);
            
            // Set up let operation
            ast.operation.let_op.num_bindings = bindings.size();
            if (ast.operation.let_op.num_bindings > 0) {
                ast.operation.let_op.bindings = eshkol::frontend::ast_storage_new_array<eshkol_ast_t>(ast.operation.let_op.num_bindings);
                ast.operation.let_op.binding_types = eshkol::frontend::ast_storage_new_array<hott_type_expr_t*>(ast.operation.let_op.num_bindings);
                for (size_t i = 0; i < ast.operation.let_op.num_bindings; i++) {
                    ast.operation.let_op.bindings[i] = bindings[i];
                    ast.operation.let_op.binding_types[i] = binding_types[i];  // Transfer ownership
                }
            } else {
                ast.operation.let_op.bindings = nullptr;
                ast.operation.let_op.binding_types = nullptr;
            }
            
            ast.operation.let_op.body = eshkol::frontend::ast_storage_new<eshkol_ast_t>();
            *ast.operation.let_op.body = body;

            // Set named let name (NULL for regular let)
            if (!named_let_name.empty()) {
                ast.operation.let_op.name = eshkol_ast_string_copy(named_let_name);
                eshkol_debug("Created named let '%s' with %zu bindings",
                            named_let_name.c_str(), bindings.size());
            } else {
                ast.operation.let_op.name = nullptr;
            }

            co_return ast;
        }

        // ===== MULTIPLE RETURN VALUES OPERATIONS =====

        // Special handling for values - return multiple values
        // Syntax: (values expr1 expr2 ...)
        if (ast.operation.op == ESHKOL_VALUES_OP) {
            std::vector<eshkol_ast_t> values;

            // Parse all value expressions
            while (true) {
                token = tokenizer.nextToken();
                if (token.type == TOKEN_RPAREN) break;
                if (token.type == TOKEN_EOF) {
                    PARSE_ERROR_AT(token, "unexpected end of input in values");
                    ast.type = ESHKOL_INVALID;
                    co_return ast;
                }

                // ESH-0094: pushBack + parse_expression handles quote,
                // quasiquote and #(...) vector tokens uniformly (the bolt-on
                // TOKEN_QUOTE branch only covered ' and missed `/,/#(...)).
                tokenizer.pushBack(token);
                eshkol_ast_t expr = (co_await parse_expression(tokenizer));

                if (expr.type == ESHKOL_INVALID) {
                    ast.type = ESHKOL_INVALID;
                    co_return ast;
                }

                values.push_back(expr);
            }

            // Store values
            ast.operation.values_op.num_values = values.size();
            if (values.size() > 0) {
                ast.operation.values_op.expressions = eshkol::frontend::ast_storage_new_array<eshkol_ast_t>(values.size());
                for (size_t i = 0; i < values.size(); i++) {
                    ast.operation.values_op.expressions[i] = values[i];
                }
            } else {
                ast.operation.values_op.expressions = nullptr;
            }

            co_return ast;
        }

        // Special handling for call-with-values - apply consumer to producer's values
        // Syntax: (call-with-values producer consumer)
        if (ast.operation.op == ESHKOL_CALL_WITH_VALUES_OP) {
            // Parse producer (a thunk that returns multiple values)
            token = tokenizer.nextToken();
            if (token.type == TOKEN_EOF) {
                PARSE_ERROR_AT(token, "call-with-values requires producer argument");
                ast.type = ESHKOL_INVALID;
                co_return ast;
            }

            // ESH-0094: pushBack + parse_expression handles quote,
            // quasiquote and #(...) vector tokens that the manual
            // LPAREN/atom dispatch dropped (same family as #110/#229).
            tokenizer.pushBack(token);
            eshkol_ast_t producer = (co_await parse_expression(tokenizer));

            if (producer.type == ESHKOL_INVALID) {
                ast.type = ESHKOL_INVALID;
                co_return ast;
            }

            // Parse consumer (a function that takes the multiple values)
            token = tokenizer.nextToken();
            if (token.type == TOKEN_EOF) {
                PARSE_ERROR_AT(token, "call-with-values requires consumer argument");
                ast.type = ESHKOL_INVALID;
                co_return ast;
            }

            // ESH-0094: pushBack + parse_expression handles quote,
            // quasiquote and #(...) vector tokens that the manual
            // LPAREN/atom dispatch dropped (same family as #110/#229).
            tokenizer.pushBack(token);
            eshkol_ast_t consumer = (co_await parse_expression(tokenizer));

            if (consumer.type == ESHKOL_INVALID) {
                ast.type = ESHKOL_INVALID;
                co_return ast;
            }

            // Check for closing paren
            token = tokenizer.nextToken();
            if (token.type != TOKEN_RPAREN) {
                PARSE_ERROR_AT(token, "call-with-values takes exactly 2 arguments");
                ast.type = ESHKOL_INVALID;
                co_return ast;
            }

            ast.operation.call_with_values_op.producer = eshkol::frontend::ast_storage_new<eshkol_ast_t>();
            *ast.operation.call_with_values_op.producer = producer;
            ast.operation.call_with_values_op.consumer = eshkol::frontend::ast_storage_new<eshkol_ast_t>();
            *ast.operation.call_with_values_op.consumer = consumer;

            co_return ast;
        }

        // Special handling for let-values and let*-values - bind multiple values from producers
        // Syntax: (let-values (((var1 var2 ...) producer1) ...) body ...)
        if (ast.operation.op == ESHKOL_LET_VALUES_OP || ast.operation.op == ESHKOL_LET_STAR_VALUES_OP) {
            // Parse bindings list
            token = tokenizer.nextToken();
            if (token.type != TOKEN_LPAREN) {
                PARSE_ERROR_AT(token, "let-values requires bindings list as first argument");
                ast.type = ESHKOL_INVALID;
                co_return ast;
            }

            std::vector<std::vector<std::string>> all_vars;  // Variable names per binding
            std::vector<eshkol_ast_t> producers;             // Producer expressions

            // Parse each binding: ((var1 var2 ...) producer)
            while (true) {
                token = tokenizer.nextToken();
                if (token.type == TOKEN_RPAREN) break;
                if (token.type == TOKEN_EOF) {
                    PARSE_ERROR_AT(token, "unexpected end of input in let-values bindings");
                    ast.type = ESHKOL_INVALID;
                    co_return ast;
                }

                if (token.type != TOKEN_LPAREN) {
                    PARSE_ERROR_AT(token, "let-values binding must be a list ((vars ...) producer)");
                    ast.type = ESHKOL_INVALID;
                    co_return ast;
                }

                // Parse variable list: (var1 var2 ...)
                token = tokenizer.nextToken();
                if (token.type != TOKEN_LPAREN) {
                    PARSE_ERROR_AT(token, "let-values binding must start with variable list");
                    ast.type = ESHKOL_INVALID;
                    co_return ast;
                }

                std::vector<std::string> vars;
                while (true) {
                    token = tokenizer.nextToken();
                    if (token.type == TOKEN_RPAREN) break;
                    if (token.type == TOKEN_EOF) {
                        PARSE_ERROR_AT(token, "unexpected end of input in let-values variable list");
                        ast.type = ESHKOL_INVALID;
                        co_return ast;
                    }
                    if (token.type != TOKEN_SYMBOL) {
                        PARSE_ERROR_AT(token, "let-values variable list must contain only symbols");
                        ast.type = ESHKOL_INVALID;
                        co_return ast;
                    }
                    vars.push_back(token.value);
                }

                // Parse producer expression
                token = tokenizer.nextToken();
                if (token.type == TOKEN_EOF) {
                    PARSE_ERROR_AT(token, "expected producer expression in let-values binding");
                    ast.type = ESHKOL_INVALID;
                    co_return ast;
                }

                // ESH-0094: pushBack + parse_expression handles quote,
                // quasiquote and #(...) vector tokens uniformly.
                tokenizer.pushBack(token);
                eshkol_ast_t producer = (co_await parse_expression(tokenizer));

                if (producer.type == ESHKOL_INVALID) {
                    ast.type = ESHKOL_INVALID;
                    co_return ast;
                }

                // Check for closing paren of binding
                token = tokenizer.nextToken();
                if (token.type != TOKEN_RPAREN) {
                    PARSE_ERROR_AT(token, "expected closing parenthesis after let-values binding");
                    ast.type = ESHKOL_INVALID;
                    co_return ast;
                }

                all_vars.push_back(vars);
                producers.push_back(producer);
            }

            // Parse body expressions
            std::vector<eshkol_ast_t> body_expressions;

            while (true) {
                token = tokenizer.nextToken();
                if (token.type == TOKEN_RPAREN) break;
                if (token.type == TOKEN_EOF) {
                    PARSE_ERROR_AT(token, "unexpected end of input in let-values body");
                    ast.type = ESHKOL_INVALID;
                    co_return ast;
                }

                // Push back + parse_expression: manual LPAREN/atom dispatch
                // dropped quote/quasiquote/#(...) tokens (ESH-0091 family).
                tokenizer.pushBack(token);
                eshkol_ast_t expr = (co_await parse_expression(tokenizer));

                if (expr.type == ESHKOL_INVALID) {
                    ast.type = ESHKOL_INVALID;
                    co_return ast;
                }

                body_expressions.push_back(expr);
            }

            if (body_expressions.empty()) {
                PARSE_ERROR_AT(token, "let-values body cannot be empty");
                ast.type = ESHKOL_INVALID;
                co_return ast;
            }

            // Transform internal defines to letrec
            eshkol_ast_t body = transformInternalDefinesToLetrec(body_expressions);

            // Set up let-values operation
            ast.operation.let_values_op.num_bindings = all_vars.size();
            if (all_vars.size() > 0) {
                ast.operation.let_values_op.binding_vars = eshkol::frontend::ast_storage_new_array<char**>(all_vars.size());
                ast.operation.let_values_op.binding_var_counts = eshkol::frontend::ast_storage_new_array<uint64_t>(all_vars.size());
                ast.operation.let_values_op.producers = eshkol::frontend::ast_storage_new_array<eshkol_ast_t>(all_vars.size());

                for (size_t i = 0; i < all_vars.size(); i++) {
                    ast.operation.let_values_op.binding_var_counts[i] = all_vars[i].size();
                    ast.operation.let_values_op.binding_vars[i] = eshkol::frontend::ast_storage_new_array<char*>(all_vars[i].size());
                    for (size_t j = 0; j < all_vars[i].size(); j++) {
                        ast.operation.let_values_op.binding_vars[i][j] = eshkol_ast_string_copy(all_vars[i][j]);
                    }
                    ast.operation.let_values_op.producers[i] = producers[i];
                }
            } else {
                ast.operation.let_values_op.binding_vars = nullptr;
                ast.operation.let_values_op.binding_var_counts = nullptr;
                ast.operation.let_values_op.producers = nullptr;
            }

            ast.operation.let_values_op.body = eshkol::frontend::ast_storage_new<eshkol_ast_t>();
            *ast.operation.let_values_op.body = body;

            co_return ast;
        }

        // ===== END MULTIPLE RETURN VALUES OPERATIONS =====

        // Special handling for guard - exception handler (R7RS)
        // Syntax: (guard (var clause ...) body ...)
        // Where each clause is (test expr ...) or (else expr ...)
        if (ast.operation.op == ESHKOL_GUARD_OP) {
            // Parse handler specification: (var clause ...)
            token = tokenizer.nextToken();
            if (token.type != TOKEN_LPAREN) {
                PARSE_ERROR_AT(token, "guard requires handler specification (var clause ...) as first argument");
                ast.type = ESHKOL_INVALID;
                co_return ast;
            }

            // Parse exception variable name
            token = tokenizer.nextToken();
            if (token.type != TOKEN_SYMBOL) {
                PARSE_ERROR_AT(token, "guard handler specification must start with variable name");
                ast.type = ESHKOL_INVALID;
                co_return ast;
            }

            // Store variable name
            ast.operation.guard_op.var_name = eshkol_ast_string_copy(token.value);

            // Parse clauses: ((test expr ...) ...)
            std::vector<eshkol_ast_t> clauses;

            while (true) {
                token = tokenizer.nextToken();
                if (token.type == TOKEN_RPAREN) break;  // End of handler spec
                if (token.type == TOKEN_EOF) {
                    PARSE_ERROR_AT(token, "unexpected end of input in guard handler");
                    ast.type = ESHKOL_INVALID;
                    co_return ast;
                }

                if (token.type != TOKEN_LPAREN) {
                    PARSE_ERROR_AT(token, "guard clause must be a list (test expr ...)");
                    ast.type = ESHKOL_INVALID;
                    co_return ast;
                }

                // Parse clause: (test expr ...) or (else expr ...)
                eshkol_ast_t clause = {.type = ESHKOL_OP};
                clause.operation.op = ESHKOL_CALL_OP;

                // Parse test (first element)
                token = tokenizer.nextToken();
                if (token.type == TOKEN_EOF) {
                    PARSE_ERROR_AT(token, "guard clause cannot be empty");
                    ast.type = ESHKOL_INVALID;
                    co_return ast;
                }

                // Push the token back and route through parse_expression.
                // Manual LPAREN/atom dispatch here dropped quote, quasiquote
                // and #(...) vector tokens in the guard-clause test position
                // (ESH-0094 family): a test written as 'sym or #(1 2) fell
                // into parse_atom, corrupting the token stream.
                tokenizer.pushBack(token);
                eshkol_ast_t test = (co_await parse_expression(tokenizer));

                clause.operation.call_op.func = eshkol::frontend::ast_storage_new<eshkol_ast_t>();
                *clause.operation.call_op.func = test;

                // Parse body expressions
                std::vector<eshkol_ast_t> body_exprs;
                while (true) {
                    token = tokenizer.nextToken();
                    if (token.type == TOKEN_RPAREN) break;
                    if (token.type == TOKEN_EOF) {
                        PARSE_ERROR_AT(token, "unexpected end of input in guard clause body");
                        ast.type = ESHKOL_INVALID;
                        co_return ast;
                    }

                    // Push back + parse_expression: the manual LPAREN/atom
                    // dispatch dropped quoted symbols/lists in guard-clause
                    // bodies, so (guard (e (#t 'c)) 42) parsed 'c as a bare
                    // variable reference -> "Undefined variable: c"
                    // (ESH-0094 / EM-2).
                    tokenizer.pushBack(token);
                    eshkol_ast_t expr = (co_await parse_expression(tokenizer));
                    body_exprs.push_back(expr);
                }

                clause.operation.call_op.num_vars = body_exprs.size();
                if (body_exprs.size() > 0) {
                    clause.operation.call_op.variables = eshkol::frontend::ast_storage_new_array<eshkol_ast_t>(body_exprs.size());
                    for (size_t i = 0; i < body_exprs.size(); i++) {
                        clause.operation.call_op.variables[i] = body_exprs[i];
                    }
                } else {
                    clause.operation.call_op.variables = nullptr;
                }

                clauses.push_back(clause);
            }

            // Store clauses
            ast.operation.guard_op.num_clauses = clauses.size();
            if (clauses.size() > 0) {
                ast.operation.guard_op.clauses = eshkol::frontend::ast_storage_new_array<eshkol_ast_t>(clauses.size());
                for (size_t i = 0; i < clauses.size(); i++) {
                    ast.operation.guard_op.clauses[i] = clauses[i];
                }
            } else {
                ast.operation.guard_op.clauses = nullptr;
            }

            // Parse body expressions
            std::vector<eshkol_ast_t> body_expressions;

            while (true) {
                token = tokenizer.nextToken();
                if (token.type == TOKEN_RPAREN) break;
                if (token.type == TOKEN_EOF) {
                    PARSE_ERROR_AT(token, "unexpected end of input in guard body");
                    ast.type = ESHKOL_INVALID;
                    co_return ast;
                }

                // Push back + parse_expression so quoted/quasiquoted/#(...)
                // tokens in the guard body are handled (ESH-0094 family).
                tokenizer.pushBack(token);
                eshkol_ast_t expr = (co_await parse_expression(tokenizer));
                body_expressions.push_back(expr);
            }

            if (body_expressions.empty()) {
                PARSE_ERROR_AT(token, "guard body cannot be empty");
                ast.type = ESHKOL_INVALID;
                co_return ast;
            }

            // Transform internal defines to letrec if needed
            eshkol_ast_t body = transformInternalDefinesToLetrec(body_expressions);

            ast.operation.guard_op.body = eshkol::frontend::ast_storage_new_array<eshkol_ast_t>(1);
            ast.operation.guard_op.body[0] = body;
            ast.operation.guard_op.num_body_exprs = 1;

            eshkol_debug("Parsed guard with variable '%s' and %zu clauses",
                        ast.operation.guard_op.var_name, clauses.size());
            co_return ast;
        }

        // Special handling for raise - raise exception
        // Syntax: (raise exception)
        if (ast.operation.op == ESHKOL_RAISE_OP) {
            // Parse exception expression
            token = tokenizer.nextToken();
            if (token.type == TOKEN_EOF || token.type == TOKEN_RPAREN) {
                PARSE_ERROR_AT(token, "raise requires an exception expression");
                ast.type = ESHKOL_INVALID;
                co_return ast;
            }

            // Push back + parse_expression: the manual LPAREN/atom dispatch
            // parsed (raise 'boom) with 'boom as a bare variable reference
            // -> "Undefined variable: boom" (ESH-0094 / EM-2). parse_expression
            // handles quote/quasiquote/#(...) and every other token.
            tokenizer.pushBack(token);
            eshkol_ast_t exception = (co_await parse_expression(tokenizer));

            if (exception.type == ESHKOL_INVALID) {
                ast.type = ESHKOL_INVALID;
                co_return ast;
            }

            ast.operation.raise_op.exception = eshkol::frontend::ast_storage_new<eshkol_ast_t>();
            *ast.operation.raise_op.exception = exception;

            // Expect closing paren
            token = tokenizer.nextToken();
            if (token.type != TOKEN_RPAREN) {
                PARSE_ERROR_AT(token, "raise takes exactly one argument");
                ast.type = ESHKOL_INVALID;
                co_return ast;
            }

            eshkol_debug("Parsed raise expression");
            co_return ast;
        }

        // Special handling for case - switch on value
        // case: (case key ((datum ...) expr ...) ... (else expr ...))
        if (ast.operation.op == ESHKOL_CASE_OP) {
            // Parse key expression
            token = tokenizer.nextToken();
            if (token.type == TOKEN_EOF || token.type == TOKEN_RPAREN) {
                PARSE_ERROR_AT(token, "case requires a key expression");
                ast.type = ESHKOL_INVALID;
                co_return ast;
            }

            // Push back + parse_expression so a quoted/quasiquoted/#(...) key
            // like (case 'b ...) is handled — the manual LPAREN/atom dispatch
            // fed 'b into parse_atom, corrupting the token stream and silently
            // truncating the rest of the program (ESH-0094 family).
            tokenizer.pushBack(token);
            eshkol_ast_t key = (co_await parse_expression(tokenizer));

            if (key.type == ESHKOL_INVALID) {
                ast.type = ESHKOL_INVALID;
                co_return ast;
            }

            // Parse clauses
            std::vector<eshkol_ast_t> clauses;

            while (true) {
                token = tokenizer.nextToken();
                if (token.type == TOKEN_RPAREN) break;
                if (token.type == TOKEN_EOF) {
                    PARSE_ERROR_AT(token, "unexpected end of input in case expression");
                    ast.type = ESHKOL_INVALID;
                    co_return ast;
                }

                if (token.type != TOKEN_LPAREN) {
                    PARSE_ERROR_AT(token, "case clause must be a list");
                    ast.type = ESHKOL_INVALID;
                    co_return ast;
                }

                // Parse clause: ((datum ...) expr ...) or (else expr ...)
                // First, check if it's an else clause
                token = tokenizer.nextToken();

                eshkol_ast_t clause;
                clause.type = ESHKOL_CONS;

                if (token_is_keyword(token, "else")) {
                    // else clause - create special marker for datums
                    eshkol_ast_t else_marker = {.type = ESHKOL_VAR};
                    else_marker.variable.id = eshkol_ast_strdup("else");
                    else_marker.variable.data = nullptr;

                    clause.cons_cell.car = eshkol::frontend::ast_storage_new<eshkol_ast_t>();
                    *clause.cons_cell.car = else_marker;
                } else if (token.type == TOKEN_LPAREN) {
                    // Datums list - parse as quoted data
                    // Parse the datums list as quoted data
                    std::vector<eshkol_ast_t> datums;

                    while (true) {
                        Token inner = tokenizer.nextToken();
                        if (inner.type == TOKEN_RPAREN) break;
                        if (inner.type == TOKEN_EOF) {
                            PARSE_ERROR_AT(token, "unexpected end of input in case datums");
                            ast.type = ESHKOL_INVALID;
                            co_return ast;
                        }

                        // Parse each datum as quoted data (not as expression).
                        // Bug O fix (2026-04-21): parse_quoted_data_with_token
                        // returns the raw parsed datum — for a plain symbol
                        // like `Lam` that's ESHKOL_VAR, which codegen would
                        // try to evaluate as a variable reference. Per R7RS
                        // §4.2.1, case datums are literals compared via
                        // `eqv?`; wrap every non-literal datum in a
                        // QUOTE_OP so codegen produces the symbol/list
                        // value instead of a lookup.
                        eshkol_ast_t datum = (co_await parse_quoted_data_with_token(tokenizer, inner));
                        if (datum.type == ESHKOL_INVALID) {
                            ast.type = ESHKOL_INVALID;
                            co_return ast;
                        }
                        /* Wrap symbols, cons-lists and other non-self-evaluating
                         * forms in a QUOTE_OP. Numbers / strings / chars /
                         * booleans are already self-evaluating so wrapping is
                         * harmless but unnecessary — wrap uniformly for
                         * simplicity. */
                        {
                            eshkol_ast_t quoted = {};
                            quoted.type = ESHKOL_OP;
                            quoted.operation.op = ESHKOL_QUOTE_OP;
                            quoted.operation.call_op.func = nullptr;
                            quoted.operation.call_op.num_vars = 1;
                            quoted.operation.call_op.variables = eshkol::frontend::ast_storage_new_array<eshkol_ast_t>(1);
                            quoted.operation.call_op.variables[0] = datum;
                            datum = quoted;
                        }
                        datums.push_back(datum);
                    }

                    // Store datums as a proper list
                    // Build the list from the datums
                    if (datums.empty()) {
                        PARSE_ERROR_AT(token, "case clause datums list cannot be empty");
                        ast.type = ESHKOL_INVALID;
                        co_return ast;
                    }

                    // Create a CALL_OP structure to hold the datums
                    // This way codegen can iterate through them
                    eshkol_ast_t datums_list = {.type = ESHKOL_OP};
                    datums_list.operation.op = ESHKOL_CALL_OP;
                    datums_list.operation.call_op.func = nullptr;
                    datums_list.operation.call_op.num_vars = datums.size();
                    datums_list.operation.call_op.variables = eshkol::frontend::ast_storage_new_array<eshkol_ast_t>(datums.size());
                    for (size_t i = 0; i < datums.size(); i++) {
                        datums_list.operation.call_op.variables[i] = datums[i];
                    }

                    clause.cons_cell.car = eshkol::frontend::ast_storage_new<eshkol_ast_t>();
                    *clause.cons_cell.car = datums_list;
                } else {
                    PARSE_ERROR_AT(token, "case clause must start with datums list or else");
                    ast.type = ESHKOL_INVALID;
                    co_return ast;
                }

                // Parse body expressions.
                // Bug O fix (2026-04-21) originally bolted on TOKEN_QUOTE /
                // TOKEN_BACKQUOTE cases here; ESH-0094 replaces the whole
                // manual dispatch with pushBack + parse_expression, the one
                // form that also covers #(...) vector literals and unquote
                // tokens uniformly with every other expression position.
                std::vector<eshkol_ast_t> body_exprs;

                while (true) {
                    token = tokenizer.nextToken();
                    if (token.type == TOKEN_RPAREN) break;
                    if (token.type == TOKEN_EOF) {
                        PARSE_ERROR_AT(token, "unexpected end of input in case clause body");
                        ast.type = ESHKOL_INVALID;
                        co_return ast;
                    }

                    tokenizer.pushBack(token);
                    eshkol_ast_t expr = (co_await parse_expression(tokenizer));

                    if (expr.type == ESHKOL_INVALID) {
                        ast.type = ESHKOL_INVALID;
                        co_return ast;
                    }
                    body_exprs.push_back(expr);
                }

                // Store body as CALL_OP for iteration
                eshkol_ast_t body = {.type = ESHKOL_OP};
                body.operation.op = ESHKOL_CALL_OP;
                body.operation.call_op.func = nullptr;
                body.operation.call_op.num_vars = body_exprs.size();
                if (body_exprs.size() > 0) {
                    body.operation.call_op.variables = eshkol::frontend::ast_storage_new_array<eshkol_ast_t>(body_exprs.size());
                    for (size_t i = 0; i < body_exprs.size(); i++) {
                        body.operation.call_op.variables[i] = body_exprs[i];
                    }
                } else {
                    body.operation.call_op.variables = nullptr;
                }

                clause.cons_cell.cdr = eshkol::frontend::ast_storage_new<eshkol_ast_t>();
                *clause.cons_cell.cdr = body;

                clauses.push_back(clause);
            }

            // Set up case operation
            ast.operation.call_op.func = eshkol::frontend::ast_storage_new<eshkol_ast_t>();
            *ast.operation.call_op.func = key;
            ast.operation.call_op.num_vars = clauses.size();
            if (clauses.size() > 0) {
                ast.operation.call_op.variables = eshkol::frontend::ast_storage_new_array<eshkol_ast_t>(clauses.size());
                for (size_t i = 0; i < clauses.size(); i++) {
                    ast.operation.call_op.variables[i] = clauses[i];
                }
            } else {
                ast.operation.call_op.variables = nullptr;
            }

            co_return ast;
        }

        // Special handling for match - pattern matching
        // match: (match expr (pattern body ...) ... (_ default-body ...))
        if (ast.operation.op == ESHKOL_MATCH_OP) {
            // Parse expression to match against
            token = tokenizer.nextToken();
            if (token.type == TOKEN_EOF || token.type == TOKEN_RPAREN) {
                PARSE_ERROR_AT(token, "match requires an expression to match against");
                ast.type = ESHKOL_INVALID;
                co_return ast;
            }

            // Parse the match subject expression. A bare TOKEN_QUOTE /
            // TOKEN_BACKQUOTE / TOKEN_COMMA passed to parse_atom(token)
            // emitted a degenerate symbol AST and the subsequent datum got
            // mis-parsed as a match clause, producing a silent parse hang
            // (e.g. `(match 'foo (_ "x"))` would appear to freeze with no
            // output). ESH-0094 replaces the manual dispatch with pushBack +
            // parse_expression, which handles quote/quasiquote/#(...) and
            // every other token uniformly.
            tokenizer.pushBack(token);
            eshkol_ast_t expr = (co_await parse_expression(tokenizer));

            if (expr.type == ESHKOL_INVALID) {
                ast.type = ESHKOL_INVALID;
                co_return ast;
            }

            // Parse clauses: (pattern body ...)
            std::vector<eshkol_match_clause_t> clauses;

            while (true) {
                token = tokenizer.nextToken();
                if (token.type == TOKEN_RPAREN) break;
                if (token.type == TOKEN_EOF) {
                    PARSE_ERROR_AT(token, "unexpected end of input in match expression");
                    ast.type = ESHKOL_INVALID;
                    co_return ast;
                }

                if (token.type != TOKEN_LPAREN) {
                    // If the first argument after expr is not a clause list `(pat body ...)`,
                    // treat `(match a b ...)` as a regular call to a lexically shadowed `match`
                    // binding (e.g. `(define (check-leaves match a b) (match a b))`).
                    if (clauses.empty()) {
                        std::vector<eshkol_ast_t> call_args;
                        call_args.push_back(expr);
                        tokenizer.pushBack(token);
                        while (true) {
                            Token next_tok = tokenizer.nextToken();
                            if (next_tok.type == TOKEN_RPAREN) break;
                            if (next_tok.type == TOKEN_EOF) {
                                PARSE_ERROR_AT(next_tok, "unexpected end of input in match call");
                                ast.type = ESHKOL_INVALID;
                                co_return ast;
                            }
                            tokenizer.pushBack(next_tok);
                            auto extra_arg = (co_await parse_expression(tokenizer));
                            if (extra_arg.type == ESHKOL_INVALID) {
                                ast.type = ESHKOL_INVALID;
                                co_return ast;
                            }
                            call_args.push_back(extra_arg);
                        }
                        ast.type = ESHKOL_OP;
                        ast.operation.op = ESHKOL_CALL_OP;
                        ast.operation.call_op.func = eshkol::frontend::ast_storage_new<eshkol_ast_t>();
                        ast.operation.call_op.func->type = ESHKOL_VAR;
                        ast.operation.call_op.func->variable.id = eshkol_ast_strdup("match");
                        ast.operation.call_op.func->variable.data = nullptr;
                        ast.operation.call_op.num_vars = call_args.size();
                        ast.operation.call_op.variables =
                            eshkol::frontend::ast_storage_new_array<eshkol_ast_t>(call_args.size());
                        for (size_t ci = 0; ci < call_args.size(); ++ci) {
                            ast.operation.call_op.variables[ci] = call_args[ci];
                        }
                        co_return ast;
                    }
                    PARSE_ERROR_AT(token, "match clause must be a list (pattern body ...)");
                    ast.type = ESHKOL_INVALID;
                    co_return ast;
                }

                eshkol_match_clause_t clause;
                clause.guard = nullptr;

                // Parse pattern using the recursive pattern parser
                clause.pattern = (co_await parse_pattern(tokenizer));
                if (!clause.pattern || clause.pattern->type == PATTERN_INVALID) {
                    PARSE_ERROR_AT(token, "invalid pattern in match clause");
                    ast.type = ESHKOL_INVALID;
                    co_return ast;
                }

                Token guard_marker = tokenizer.peekToken();
                if (guard_marker.type == TOKEN_KEYWORD && guard_marker.value == "#:when") {
                    tokenizer.nextToken();
                    auto guard = (co_await parse_expression(tokenizer));
                    if (guard.type == ESHKOL_INVALID) {
                        PARSE_ERROR_AT(guard_marker, "expected a guard expression after #:when");
                        ast.type = ESHKOL_INVALID;
                        co_return ast;
                    }
                    clause.guard = eshkol::frontend::ast_storage_new<eshkol_ast_t>(guard);
                }

                // Parse body expressions
                std::vector<eshkol_ast_t> body_exprs;

                while (true) {
                    token = tokenizer.nextToken();
                    if (token.type == TOKEN_RPAREN) break;
                    if (token.type == TOKEN_EOF) {
                        PARSE_ERROR_AT(token, "unexpected end of input in match clause body");
                        ast.type = ESHKOL_INVALID;
                        co_return ast;
                    }

                    // Push back + parse_expression: the manual LPAREN/atom
                    // dispatch dropped quoted results in match-clause bodies,
                    // so (_ 'no) parsed 'no as a bare variable and fed a
                    // corrupt AST into match codegen, segfaulting at runtime
                    // and corrupting surrounding parses (ESH-0094 / EM-3).
                    tokenizer.pushBack(token);
                    eshkol_ast_t body_expr = (co_await parse_expression(tokenizer));

                    if (body_expr.type == ESHKOL_INVALID) {
                        ast.type = ESHKOL_INVALID;
                        co_return ast;
                    }
                    if (!clause.guard && body_exprs.empty() && body_expr.type == ESHKOL_OP &&
                        body_expr.operation.op == ESHKOL_WHEN_OP &&
                        body_expr.operation.call_op.num_vars == 1) {
                        clause.guard = &body_expr.operation.call_op.variables[0];
                        continue;
                    }
                    body_exprs.push_back(body_expr);
                }

                // Store body - if multiple, wrap in sequence
                if (body_exprs.size() == 1) {
                    clause.body = eshkol::frontend::ast_storage_new<eshkol_ast_t>();
                    *clause.body = body_exprs[0];
                } else if (body_exprs.size() > 1) {
                    clause.body = eshkol::frontend::ast_storage_new<eshkol_ast_t>();
                    clause.body->type = ESHKOL_OP;
                    clause.body->operation.op = ESHKOL_SEQUENCE_OP;
                    clause.body->operation.sequence_op.num_expressions = body_exprs.size();
                    clause.body->operation.sequence_op.expressions = eshkol::frontend::ast_storage_new_array<eshkol_ast_t>(body_exprs.size());
                    for (size_t i = 0; i < body_exprs.size(); i++) {
                        clause.body->operation.sequence_op.expressions[i] = body_exprs[i];
                    }
                } else {
                    clause.body = eshkol::frontend::ast_storage_new<eshkol_ast_t>();
                    eshkol_ast_make_null(clause.body);
                }

                clauses.push_back(clause);
            }

            // Set up match operation
            ast.operation.match_op.expr = eshkol::frontend::ast_storage_new<eshkol_ast_t>();
            *ast.operation.match_op.expr = expr;
            ast.operation.match_op.num_clauses = clauses.size();
            if (clauses.size() > 0) {
                ast.operation.match_op.clauses = eshkol::frontend::ast_storage_new_array<eshkol_match_clause_t>(clauses.size());
                for (size_t i = 0; i < clauses.size(); i++) {
                    ast.operation.match_op.clauses[i] = clauses[i];
                }
            } else {
                ast.operation.match_op.clauses = nullptr;
            }

            co_return ast;
        }

        // Special handling for define-syntax - macro definition
        // define-syntax: (define-syntax name (syntax-rules (literals...) ((pattern) template) ...))
