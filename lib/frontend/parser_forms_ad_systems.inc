        if (ast.operation.op == ESHKOL_TENSOR_OP) {
            std::string tensor_name = first_symbol;
            
            if (tensor_name == "vector") {
                // Syntax: (vector element1 element2 ...)
                std::vector<eshkol_ast_t> tensor_elements;
                
                while (true) {
                    token = tokenizer.nextToken();
                    if (token.type == TOKEN_RPAREN) break;
                    if (token.type == TOKEN_EOF) {
                        PARSE_ERROR_AT(token, "unexpected end of input in vector literal");
                        ast.type = ESHKOL_INVALID;
                        co_return ast;
                    }
                    
                    // ESH-0094: pushBack + parse_expression handles quote,
                    // quasiquote and #(...) vector tokens that the manual
                    // LPAREN/atom dispatch dropped (same family as #110/#229).
                    tokenizer.pushBack(token);
                    eshkol_ast_t element = (co_await parse_expression(tokenizer));
                    tensor_elements.push_back(element);
                }
                
                // Set up 1D tensor (vector)
                ast.operation.tensor_op.num_dimensions = 1;
                ast.operation.tensor_op.dimensions = eshkol::frontend::ast_storage_new_array<uint64_t>(1);
                ast.operation.tensor_op.dimensions[0] = tensor_elements.size();
                ast.operation.tensor_op.total_elements = tensor_elements.size();
                
                if (ast.operation.tensor_op.total_elements > 0) {
                    ast.operation.tensor_op.elements = eshkol::frontend::ast_storage_new_array<eshkol_ast_t>(ast.operation.tensor_op.total_elements);
                    for (size_t i = 0; i < ast.operation.tensor_op.total_elements; i++) {
                        ast.operation.tensor_op.elements[i] = tensor_elements[i];
                    }
                } else {
                    ast.operation.tensor_op.elements = nullptr;
                }
                
                co_return ast;
                
            } else if (tensor_name == "matrix") {
                // Syntax: (matrix rows cols element1 element2 ...)
                
                // Parse number of rows
                token = tokenizer.nextToken();
                if (token.type != TOKEN_NUMBER) {
                    PARSE_ERROR_AT(token, "matrix requires rows as first argument");
                    ast.type = ESHKOL_INVALID;
                    co_return ast;
                }
                uint64_t rows = std::stoull(token.value);
                
                // Parse number of columns
                token = tokenizer.nextToken();
                if (token.type != TOKEN_NUMBER) {
                    PARSE_ERROR_AT(token, "matrix requires columns as second argument");
                    ast.type = ESHKOL_INVALID;
                    co_return ast;
                }
                uint64_t cols = std::stoull(token.value);
                
                // Parse matrix elements
                std::vector<eshkol_ast_t> tensor_elements;
                uint64_t expected_elements = rows * cols;
                
                for (uint64_t i = 0; i < expected_elements; i++) {
                    token = tokenizer.nextToken();
                    if (token.type == TOKEN_RPAREN) {
                        if (i < expected_elements - 1) {
                            PARSE_ERROR_AT(token, "matrix has insufficient elements: expected %llu, got %llu", 
                                       (unsigned long long)expected_elements, (unsigned long long)i);
                            ast.type = ESHKOL_INVALID;
                            co_return ast;
                        }
                        break;
                    }
                    if (token.type == TOKEN_EOF) {
                        PARSE_ERROR_AT(token, "unexpected end of input in matrix literal");
                        ast.type = ESHKOL_INVALID;
                        co_return ast;
                    }
                    
                    // ESH-0094: pushBack + parse_expression handles quote,
                    // quasiquote and #(...) vector tokens that the manual
                    // LPAREN/atom dispatch dropped (same family as #110/#229).
                    tokenizer.pushBack(token);
                    eshkol_ast_t element = (co_await parse_expression(tokenizer));
                    tensor_elements.push_back(element);
                }
                
                // Consume closing parenthesis if not already consumed
                if (tensor_elements.size() == expected_elements) {
                    token = tokenizer.nextToken();
                    if (token.type != TOKEN_RPAREN) {
                        PARSE_ERROR_AT(token, "expected closing parenthesis after matrix elements");
                        ast.type = ESHKOL_INVALID;
                        co_return ast;
                    }
                }
                
                // Set up 2D tensor (matrix)
                ast.operation.tensor_op.num_dimensions = 2;
                ast.operation.tensor_op.dimensions = eshkol::frontend::ast_storage_new_array<uint64_t>(2);
                ast.operation.tensor_op.dimensions[0] = rows;
                ast.operation.tensor_op.dimensions[1] = cols;
                ast.operation.tensor_op.total_elements = expected_elements;
                ast.operation.tensor_op.elements = eshkol::frontend::ast_storage_new_array<eshkol_ast_t>(expected_elements);
                
                for (size_t i = 0; i < expected_elements; i++) {
                    ast.operation.tensor_op.elements[i] = tensor_elements[i];
                }
                
                co_return ast;
                
            } else {
                // Generic tensor supports both:
                //   (tensor 1.0 2.0 3.0)              => 1D tensor
                //   (tensor 2 2 1.0 2.0 3.0 4.0)      => shaped tensor
                //   (tensor 2 2 1 2 3 4)              => shaped integer tensor
                // All-integer operands are ambiguous, so choose a dimensions
                // prefix only when its product exactly matches the remaining
                // operand count. Otherwise treat the operands as 1D elements.
                struct tensor_operand_t {
                    eshkol_ast_t ast;
                    bool dimension_candidate;
                    uint64_t dimension_value;
                };

                auto is_unsigned_integer_token = [](const std::string& value) -> bool {
                    if (value.empty()) return false;
                    for (char c : value) {
                        if (c < '0' || c > '9') return false;
                    }
                    return true;
                };

                std::vector<tensor_operand_t> operands;
                while (true) {
                    token = tokenizer.nextToken();
                    if (token.type == TOKEN_RPAREN) break;
                    if (token.type == TOKEN_EOF) {
                        PARSE_ERROR_AT(token, "unexpected end of input in tensor literal");
                        ast.type = ESHKOL_INVALID;
                        co_return ast;
                    }

                    tensor_operand_t operand{};
                    operand.dimension_candidate =
                        token.type == TOKEN_NUMBER && is_unsigned_integer_token(token.value);
                    operand.dimension_value =
                        operand.dimension_candidate ? std::stoull(token.value) : 0;

                    // ESH-0094: pushBack + parse_expression handles quote/
                    // quasiquote/#(...) tokens in tensor operand position.
                    tokenizer.pushBack(token);
                    operand.ast = (co_await parse_expression(tokenizer));
                    if (operand.ast.type == ESHKOL_INVALID) {
                        ast.type = ESHKOL_INVALID;
                        co_return ast;
                    }
                    operands.push_back(operand);
                }

                size_t dimension_count = 0;
                uint64_t total_elements = 0;
                bool use_explicit_dimensions = false;
                size_t first_non_dimension = operands.size();
                for (size_t i = 0; i < operands.size(); i++) {
                    if (!operands[i].dimension_candidate) {
                        first_non_dimension = i;
                        break;
                    }
                }

                auto compute_product = [&](size_t count, uint64_t* out) -> bool {
                    uint64_t product = 1;
                    for (size_t i = 0; i < count; i++) {
                        const uint64_t dim = operands[i].dimension_value;
                        if (dim != 0 && product > UINT64_MAX / dim) {
                            return false;
                        }
                        product *= dim;
                    }
                    *out = product;
                    return true;
                };

                if (first_non_dimension > 0 && first_non_dimension < operands.size()) {
                    // A run of leading integers followed by non-integer operands
                    // is only a shape prefix when the product of those integers
                    // exactly matches the number of remaining (element) operands
                    // (e.g. `(tensor 2 2 1.0 2.0 3.0 4.0)`). When it does not
                    // match — the classic case being a mixed int+float element
                    // list like `(tensor 1 2.5 3)` — the leading integers are NOT
                    // a shape: treat every operand as a 1-D element. Previously
                    // this misread the leading ints as dimensions and raised a
                    // confusing "insufficient elements" error.
                    dimension_count = first_non_dimension;
                    uint64_t candidate_total = 0;
                    const uint64_t provided_elements =
                        (uint64_t)(operands.size() - dimension_count);
                    if (compute_product(dimension_count, &candidate_total) &&
                        candidate_total == provided_elements) {
                        total_elements = candidate_total;
                        use_explicit_dimensions = true;
                    }
                } else if (first_non_dimension == operands.size() && !operands.empty()) {
                    for (size_t candidate_count = 1; candidate_count <= operands.size();
                         candidate_count++) {
                        uint64_t candidate_total = 0;
                        if (!compute_product(candidate_count, &candidate_total)) {
                            break;
                        }
                        const size_t remaining = operands.size() - candidate_count;
                        if (candidate_total == (uint64_t)remaining) {
                            dimension_count = candidate_count;
                            total_elements = candidate_total;
                            use_explicit_dimensions = true;
                            break;
                        }
                    }
                }

                std::vector<uint64_t> dimensions;
                std::vector<eshkol_ast_t> tensor_elements;
                if (use_explicit_dimensions) {
                    dimensions.reserve(dimension_count);
                    for (size_t i = 0; i < dimension_count; i++) {
                        dimensions.push_back(operands[i].dimension_value);
                    }
                    tensor_elements.reserve((size_t)total_elements);
                    for (size_t i = dimension_count; i < operands.size(); i++) {
                        tensor_elements.push_back(operands[i].ast);
                    }
                } else {
                    dimensions.push_back((uint64_t)operands.size());
                    total_elements = (uint64_t)operands.size();
                    tensor_elements.reserve(operands.size());
                    for (const tensor_operand_t& operand : operands) {
                        tensor_elements.push_back(operand.ast);
                    }
                }

                ast.operation.tensor_op.num_dimensions = dimensions.size();
                ast.operation.tensor_op.dimensions = eshkol::frontend::ast_storage_new_array<uint64_t>(dimensions.size());
                for (size_t i = 0; i < dimensions.size(); i++) {
                    ast.operation.tensor_op.dimensions[i] = dimensions[i];
                }

                ast.operation.tensor_op.total_elements = total_elements;
                if (total_elements > 0) {
                    ast.operation.tensor_op.elements = eshkol::frontend::ast_storage_new_array<eshkol_ast_t>(total_elements);
                    for (size_t i = 0; i < total_elements; i++) {
                        ast.operation.tensor_op.elements[i] = tensor_elements[i];
                    }
                } else {
                    ast.operation.tensor_op.elements = nullptr;
                }

                co_return ast;
            }
        }

        // Special handling for diff - symbolic differentiation
        if (ast.operation.op == ESHKOL_DIFF_OP) {
            // Syntax: (diff expression variable)
            // Example: (diff (+ (* x x) (* 2 x)) x)
            
            // Parse the expression to differentiate
            token = tokenizer.nextToken();
            if (token.type == TOKEN_EOF) {
                PARSE_ERROR_AT(token, "diff requires expression as first argument");
                ast.type = ESHKOL_INVALID;
                co_return ast;
            }
            
            // ESH-0094: pushBack + parse_expression handles quote,
            // quasiquote and #(...) vector tokens that the manual
            // LPAREN/atom dispatch dropped (same family as #110/#229).
            tokenizer.pushBack(token);
            eshkol_ast_t expression = (co_await parse_expression(tokenizer));
            
            if (expression.type == ESHKOL_INVALID) {
                ast.type = ESHKOL_INVALID;
                co_return ast;
            }
            
            // Explicit interpretations use one validated compiler graph. Keep
            // the legacy (differentiate expression variable) symbolic route.
            const eshkol_ast_t* interpretation = nullptr;
            if (expression.type == ESHKOL_OP && expression.operation.op == ESHKOL_QUOTE_OP &&
                expression.operation.call_op.num_vars == 1 && expression.operation.call_op.variables)
                interpretation = &expression.operation.call_op.variables[0];
            const bool explicit_mode = first_symbol == "differentiate" && interpretation &&
                (interpretation->type == ESHKOL_SYMBOL || interpretation->type == ESHKOL_VAR) &&
                interpretation->str_val.ptr &&
                (std::strcmp(interpretation->str_val.ptr, "numeric") == 0 ||
                 std::strcmp(interpretation->str_val.ptr, "incremental") == 0);
            if (explicit_mode) {
                const std::string mode = interpretation->str_val.ptr;
                eshkol_ast_t function = (co_await parse_expression(tokenizer));
                eshkol_ast_t point = (co_await parse_expression(tokenizer));
                Token close = tokenizer.nextToken();
                if (function.type == ESHKOL_INVALID || point.type == ESHKOL_INVALID || close.type != TOKEN_RPAREN) {
                    PARSE_ERROR_AT(head_token, "differentiate interpretation requires an inline lambda and one point vector");
                    co_return {.type = ESHKOL_INVALID};
                }
                ast.operation.op = ESHKOL_CALL_OP;
                ast.operation.call_op.func = eshkol::frontend::ast_storage_new<eshkol_ast_t>();
                ast.operation.call_op.func->type = ESHKOL_VAR;
                ast.operation.call_op.func->variable.id = eshkol_ast_string_copy(mode == "numeric"
                    ? eshkol::frontend::differentiation_numeric_marker
                    : eshkol::frontend::differentiation_incremental_marker);
                // A reserved identity distinguishes the parser-owned gateway
                // from source calls, including calls whose NodeId is exhausted.
                ast.operation.call_op.func->node_id = mode == "numeric"
                    ? eshkol::frontend::differentiation_gateway_node
                    : eshkol::frontend::differentiation_incremental_gateway_node;
                std::vector<const char*> helpers = {"vector?", "vector-length", "vector-ref", "not", "=", "error", "make-rational",
                                                    "real?", "exact?", "finite?", "<", "+"};
                if (mode == "incremental") {
                    const char* extra[] = {"vector", "make-vector", "vector-set!", "quotient", "-", "eq?", "eqv?", "type-name"};
                    helpers.insert(helpers.end(), std::begin(extra), std::end(extra));
                }
                const size_t helper_count = helpers.size();
                ast.operation.call_op.num_vars = 2 + helper_count;
                ast.operation.call_op.variables = eshkol::frontend::ast_storage_new_array<eshkol_ast_t>(2 + helper_count);
                ast.operation.call_op.variables[0] = function;
                ast.operation.call_op.variables[1] = point;
                for (size_t i = 0; i < helper_count; ++i) {
                    auto& helper = ast.operation.call_op.variables[2 + i];
                    helper.type = ESHKOL_VAR;
                    helper.variable.id = eshkol_ast_string_copy(helpers[i]);
                    stamp_node(helper, head_token.line, head_token.column);
                }
                co_return ast;
            }

            // Parse the variable to differentiate with respect to
            token = tokenizer.nextToken();
            // Accept a variable and both equivalent spellings of its quoted symbol.
            if (token.type == TOKEN_QUOTE) {
                token = tokenizer.nextToken();
            } else if (token.type == TOKEN_LPAREN) {
                Token quote = tokenizer.nextToken();
                token = tokenizer.nextToken();
                Token end_quote = tokenizer.nextToken();
                if (!token_is_keyword(quote, "quote") || end_quote.type != TOKEN_RPAREN) {
                    PARSE_ERROR_AT(quote, "diff requires variable name as second argument");
                    co_return {.type = ESHKOL_INVALID};
                }
            }
            if (token.type != TOKEN_SYMBOL) {
                PARSE_ERROR_AT(token, "diff requires variable name as second argument");
                ast.type = ESHKOL_INVALID;
                co_return ast;
            }
            
            // Check for closing paren
            Token close_token = tokenizer.nextToken();
            if (close_token.type != TOKEN_RPAREN) {
                PARSE_ERROR_AT(token, "expected closing parenthesis after diff arguments");
                ast.type = ESHKOL_INVALID;
                co_return ast;
            }
            
            // Set up diff operation
            ast.operation.diff_op.expression = eshkol::frontend::ast_storage_new<eshkol_ast_t>();
            *ast.operation.diff_op.expression = expression;
            
            ast.operation.diff_op.variable = eshkol_ast_string_copy(token.value);
            
            co_return ast;
        }
        
        // Special handling for derivative - forward-mode automatic differentiation
        if (ast.operation.op == ESHKOL_DERIVATIVE_OP) {
            // Syntax: (derivative function point)
            // Example: (derivative (lambda (x) (* x x)) 5.0)
            
            // Parse the function to differentiate (can be lambda or function reference)
            token = tokenizer.nextToken();
            if (token.type == TOKEN_EOF) {
                PARSE_ERROR_AT(token, "derivative requires function as first argument");
                ast.type = ESHKOL_INVALID;
                co_return ast;
            }
            
            // ESH-0094: pushBack + parse_expression handles quote,
            // quasiquote and #(...) vector tokens that the manual
            // LPAREN/atom dispatch dropped (same family as #110/#229).
            tokenizer.pushBack(token);
            eshkol_ast_t function = (co_await parse_expression(tokenizer));
            
            if (function.type == ESHKOL_INVALID) {
                ast.type = ESHKOL_INVALID;
                co_return ast;
            }
            
            // Parse the evaluation point (optional for higher-order usage)
            token = tokenizer.nextToken();

            // Check if this is the 1-argument form (derivative f) - returns a closure
            if (token.type == TOKEN_RPAREN) {
                // Higher-order form: (derivative f) returns a function that computes derivatives
                ast.operation.derivative_op.function = eshkol::frontend::ast_storage_new<eshkol_ast_t>();
                *ast.operation.derivative_op.function = function;
                ast.operation.derivative_op.point = nullptr;  // No point = higher-order form
                ast.operation.derivative_op.mode = 0; // Forward-mode by default
                co_return ast;
            }

            if (token.type == TOKEN_EOF) {
                PARSE_ERROR_AT(token, "derivative requires evaluation point as second argument");
                ast.type = ESHKOL_INVALID;
                co_return ast;
            }

            // ESH-0094: pushBack + parse_expression handles quote,
            // quasiquote and #(...) vector tokens that the manual
            // LPAREN/atom dispatch dropped (same family as #110/#229).
            tokenizer.pushBack(token);
            eshkol_ast_t point = (co_await parse_expression(tokenizer));

            if (point.type == ESHKOL_INVALID) {
                ast.type = ESHKOL_INVALID;
                co_return ast;
            }

            // Check for closing paren
            Token close_token = tokenizer.nextToken();
            if (close_token.type != TOKEN_RPAREN) {
                PARSE_ERROR_AT(token, "expected closing parenthesis after derivative arguments");
                ast.type = ESHKOL_INVALID;
                co_return ast;
            }

            // Set up derivative operation (2-argument form)
            ast.operation.derivative_op.function = eshkol::frontend::ast_storage_new<eshkol_ast_t>();
            *ast.operation.derivative_op.function = function;

            ast.operation.derivative_op.point = eshkol::frontend::ast_storage_new<eshkol_ast_t>();
            *ast.operation.derivative_op.point = point;

            ast.operation.derivative_op.mode = 0; // Forward-mode by default

            co_return ast;
        }

        // Arbitrary-order Taylor-tower AD (ESH-0186):
        //   (taylor       f x k)  -> list of the K+1 Taylor coefficients c[0..k]
        //   (derivative-n f x k)  -> the k-th derivative f^(k)(x) = k! * c[k]
        // Both share taylor_op {function, point, order}.
        if (ast.operation.op == ESHKOL_TAYLOR_OP ||
            ast.operation.op == ESHKOL_DERIVATIVE_N_OP) {
            const char* opname = (ast.operation.op == ESHKOL_TAYLOR_OP)
                                 ? "taylor" : "derivative-n";

            // function
            token = tokenizer.nextToken();
            if (token.type == TOKEN_EOF) {
                PARSE_ERROR_AT(token, "taylor/derivative-n requires a function argument");
                ast.type = ESHKOL_INVALID; co_return ast;
            }
            tokenizer.pushBack(token);
            eshkol_ast_t t_function = (co_await parse_expression(tokenizer));
            if (t_function.type == ESHKOL_INVALID) { ast.type = ESHKOL_INVALID; co_return ast; }

            // point
            token = tokenizer.nextToken();
            if (token.type == TOKEN_EOF || token.type == TOKEN_RPAREN) {
                PARSE_ERROR_AT(token, "taylor/derivative-n requires an evaluation point");
                ast.type = ESHKOL_INVALID; co_return ast;
            }
            tokenizer.pushBack(token);
            eshkol_ast_t t_point = (co_await parse_expression(tokenizer));
            if (t_point.type == ESHKOL_INVALID) { ast.type = ESHKOL_INVALID; co_return ast; }

            // order k
            token = tokenizer.nextToken();
            if (token.type == TOKEN_EOF || token.type == TOKEN_RPAREN) {
                PARSE_ERROR_AT(token, "taylor/derivative-n requires an order k");
                ast.type = ESHKOL_INVALID; co_return ast;
            }
            tokenizer.pushBack(token);
            eshkol_ast_t t_order = (co_await parse_expression(tokenizer));
            if (t_order.type == ESHKOL_INVALID) { ast.type = ESHKOL_INVALID; co_return ast; }

            Token t_close = tokenizer.nextToken();
            if (t_close.type != TOKEN_RPAREN) {
                PARSE_ERROR_AT(t_close, "expected closing parenthesis after");
                (void)opname;
                ast.type = ESHKOL_INVALID; co_return ast;
            }

            ast.operation.taylor_op.function = eshkol::frontend::ast_storage_new<eshkol_ast_t>();
            *ast.operation.taylor_op.function = t_function;
            ast.operation.taylor_op.point = eshkol::frontend::ast_storage_new<eshkol_ast_t>();
            *ast.operation.taylor_op.point = t_point;
            ast.operation.taylor_op.order = eshkol::frontend::ast_storage_new<eshkol_ast_t>();
            *ast.operation.taylor_op.order = t_order;
            co_return ast;
        }

        // Special handling for gradient - reverse-mode automatic differentiation
        if (ast.operation.op == ESHKOL_GRADIENT_OP) {
            // Syntax: (gradient function vector)
            // Example: (gradient (lambda (v) (dot v v)) (vector 1.0 2.0 3.0))
            
            // Parse the function to differentiate (can be lambda or function reference)
            token = tokenizer.nextToken();
            if (token.type == TOKEN_EOF) {
                PARSE_ERROR_AT(token, "gradient requires function as first argument");
                ast.type = ESHKOL_INVALID;
                co_return ast;
            }
            
            // ESH-0094: pushBack + parse_expression handles quote,
            // quasiquote and #(...) vector tokens that the manual
            // LPAREN/atom dispatch dropped (same family as #110/#229).
            tokenizer.pushBack(token);
            eshkol_ast_t function = (co_await parse_expression(tokenizer));
            
            if (function.type == ESHKOL_INVALID) {
                ast.type = ESHKOL_INVALID;
                co_return ast;
            }
            
            // Parse the evaluation point (optional for higher-order usage)
            token = tokenizer.nextToken();

            // Check if this is the 1-argument form (gradient f) - returns a closure
            if (token.type == TOKEN_RPAREN) {
                // Higher-order form: (gradient f) returns a function that computes gradients
                ast.operation.gradient_op.function = eshkol::frontend::ast_storage_new<eshkol_ast_t>();
                *ast.operation.gradient_op.function = function;
                ast.operation.gradient_op.point = nullptr;  // No point = higher-order form
                co_return ast;
            }

            if (token.type == TOKEN_EOF) {
                PARSE_ERROR_AT(token, "gradient requires evaluation vector as second argument");
                ast.type = ESHKOL_INVALID;
                co_return ast;
            }

            // Use pushBack + parse_expression so the point can be ANY
            // expression — including `#(...)` tensor literals, `'(...)`
            // quoted data, and back-quotes.  The previous manual
            // LPAREN/atom dispatch silently dropped TOKEN_VECTOR_START
            // (`#(`) tokens; that family of bug is documented at
            // parser.cpp:6372 and MEMORY.md.
            tokenizer.pushBack(token);
            eshkol_ast_t point = (co_await parse_expression(tokenizer));

            if (point.type == ESHKOL_INVALID) {
                ast.type = ESHKOL_INVALID;
                co_return ast;
            }

            // Check for closing paren or additional point arguments
            // Supports: (gradient f x), (gradient f x y), (gradient f x y z ...)
            //
            // The separate-scalar form is defined as sugar for the vector point
            // `(gradient f #(x y z ...))`, so it is parsed AS that literal: the
            // first point argument seeds parse_vector_body, which reads the rest
            // with parse_expression and builds the ordinary ESHKOL_TENSOR_OP node.
            // Every point argument may therefore be any expression (a variable, a
            // parameter, a call, a loop variable), and is evaluated by the one
            // element evaluator every vector literal uses.
            //
            // SW-182: this site used to assemble a bare ESHKOL_TENSOR node by
            // hand. That node kind has a literal-only lowering which stored 0 for
            // any element that was not a raw number, so `(gradient f p q)`
            // differentiated at the origin with no diagnostic.
            Token close_token = tokenizer.nextToken();
            if (close_token.type != TOKEN_RPAREN) {
                if (close_token.type == TOKEN_EOF) {
                    PARSE_ERROR_AT(token, "unterminated gradient expression");
                    ast.type = ESHKOL_INVALID;
                    co_return ast;
                }
                tokenizer.pushBack(close_token);
                std::vector<eshkol_ast_t> leading_point_args;
                leading_point_args.push_back(point);
                point = (co_await parse_vector_body(tokenizer, std::move(leading_point_args)));
                if (point.type == ESHKOL_INVALID) {
                    ast.type = ESHKOL_INVALID;
                    co_return ast;
                }
            }

            // Set up gradient operation (2-argument form, point may be packed tensor)
            ast.operation.gradient_op.function = eshkol::frontend::ast_storage_new<eshkol_ast_t>();
            *ast.operation.gradient_op.function = function;

            ast.operation.gradient_op.point = eshkol::frontend::ast_storage_new<eshkol_ast_t>();
            *ast.operation.gradient_op.point = point;

            co_return ast;
        }
        
        // Special handling for jacobian - matrix of partial derivatives
        if (ast.operation.op == ESHKOL_JACOBIAN_OP) {
            // Syntax: (jacobian function vector)
            // Example: (jacobian (lambda (v) (vector (* (vref v 0) (vref v 1)) (pow (vref v 0) 2))) (vector 2.0 3.0))
            
            // Parse the function to differentiate
            token = tokenizer.nextToken();
            if (token.type == TOKEN_EOF) {
                PARSE_ERROR_AT(token, "jacobian requires function as first argument");
                ast.type = ESHKOL_INVALID;
                co_return ast;
            }
            
            // ESH-0094: pushBack + parse_expression handles quote,
            // quasiquote and #(...) vector tokens that the manual
            // LPAREN/atom dispatch dropped (same family as #110/#229).
            tokenizer.pushBack(token);
            eshkol_ast_t function = (co_await parse_expression(tokenizer));
            
            if (function.type == ESHKOL_INVALID) {
                ast.type = ESHKOL_INVALID;
                co_return ast;
            }
            
            // Parse the evaluation point (vector).  Use pushBack +
            // parse_expression so `#(...)` tensor literals work.
            token = tokenizer.nextToken();
            if (token.type == TOKEN_EOF) {
                PARSE_ERROR_AT(token, "jacobian requires evaluation vector as second argument");
                ast.type = ESHKOL_INVALID;
                co_return ast;
            }
            tokenizer.pushBack(token);
            eshkol_ast_t point = (co_await parse_expression(tokenizer));

            if (point.type == ESHKOL_INVALID) {
                ast.type = ESHKOL_INVALID;
                co_return ast;
            }

            // Check for closing paren
            Token close_token = tokenizer.nextToken();
            if (close_token.type != TOKEN_RPAREN) {
                PARSE_ERROR_AT(token, "expected closing parenthesis after jacobian arguments");
                ast.type = ESHKOL_INVALID;
                co_return ast;
            }

            // Set up jacobian operation
            ast.operation.jacobian_op.function = eshkol::frontend::ast_storage_new<eshkol_ast_t>();
            *ast.operation.jacobian_op.function = function;

            ast.operation.jacobian_op.point = eshkol::frontend::ast_storage_new<eshkol_ast_t>();
            *ast.operation.jacobian_op.point = point;

            co_return ast;
        }
        
        // Special handling for hessian - matrix of second derivatives
        if (ast.operation.op == ESHKOL_HESSIAN_OP) {
            // Syntax: (hessian function vector)
            // Example: (hessian (lambda (v) (dot v v)) (vector 1.0 2.0 3.0))
            
            // Parse the function to differentiate
            token = tokenizer.nextToken();
            if (token.type == TOKEN_EOF) {
                PARSE_ERROR_AT(token, "hessian requires function as first argument");
                ast.type = ESHKOL_INVALID;
                co_return ast;
            }
            
            // ESH-0094: pushBack + parse_expression handles quote,
            // quasiquote and #(...) vector tokens that the manual
            // LPAREN/atom dispatch dropped (same family as #110/#229).
            tokenizer.pushBack(token);
            eshkol_ast_t function = (co_await parse_expression(tokenizer));
            
            if (function.type == ESHKOL_INVALID) {
                ast.type = ESHKOL_INVALID;
                co_return ast;
            }
            
            // Parse the evaluation point (vector).  Use pushBack +
            // parse_expression so `#(...)` tensor literals work.
            token = tokenizer.nextToken();
            if (token.type == TOKEN_EOF) {
                PARSE_ERROR_AT(token, "hessian requires evaluation vector as second argument");
                ast.type = ESHKOL_INVALID;
                co_return ast;
            }
            tokenizer.pushBack(token);
            eshkol_ast_t point = (co_await parse_expression(tokenizer));
            
            if (point.type == ESHKOL_INVALID) {
                ast.type = ESHKOL_INVALID;
                co_return ast;
            }
            
            // Check for closing paren
            Token close_token = tokenizer.nextToken();
            if (close_token.type != TOKEN_RPAREN) {
                PARSE_ERROR_AT(token, "expected closing parenthesis after hessian arguments");
                ast.type = ESHKOL_INVALID;
                co_return ast;
            }
            
            // Set up hessian operation
            ast.operation.hessian_op.function = eshkol::frontend::ast_storage_new<eshkol_ast_t>();
            *ast.operation.hessian_op.function = function;
            
            ast.operation.hessian_op.point = eshkol::frontend::ast_storage_new<eshkol_ast_t>();
            *ast.operation.hessian_op.point = point;
            
            co_return ast;
        }
        
        // Special handling for divergence - vector field divergence
        if (ast.operation.op == ESHKOL_DIVERGENCE_OP) {
            // Syntax: (divergence function vector)
            // Example: (divergence (lambda (v) v) (vector 1.0 2.0 3.0))
            
            // Parse the function (vector field F: ℝⁿ → ℝⁿ)
            token = tokenizer.nextToken();
            if (token.type == TOKEN_EOF) {
                PARSE_ERROR_AT(token, "divergence requires function as first argument");
                ast.type = ESHKOL_INVALID;
                co_return ast;
            }
            
            // ESH-0094: pushBack + parse_expression handles quote,
            // quasiquote and #(...) vector tokens that the manual
            // LPAREN/atom dispatch dropped (same family as #110/#229).
            tokenizer.pushBack(token);
            eshkol_ast_t function = (co_await parse_expression(tokenizer));
            
            if (function.type == ESHKOL_INVALID) {
                ast.type = ESHKOL_INVALID;
                co_return ast;
            }
            
            // Parse the evaluation point (vector).  Use pushBack +
            // parse_expression so `#(...)` tensor literals work.
            token = tokenizer.nextToken();
            if (token.type == TOKEN_EOF) {
                PARSE_ERROR_AT(token, "divergence requires evaluation vector as second argument");
                ast.type = ESHKOL_INVALID;
                co_return ast;
            }
            tokenizer.pushBack(token);
            eshkol_ast_t point = (co_await parse_expression(tokenizer));
            
            if (point.type == ESHKOL_INVALID) {
                ast.type = ESHKOL_INVALID;
                co_return ast;
            }
            
            // Check for closing paren
            Token close_token = tokenizer.nextToken();
            if (close_token.type != TOKEN_RPAREN) {
                PARSE_ERROR_AT(token, "expected closing parenthesis after divergence arguments");
                ast.type = ESHKOL_INVALID;
                co_return ast;
            }
            
            // Set up divergence operation
            ast.operation.divergence_op.function = eshkol::frontend::ast_storage_new<eshkol_ast_t>();
            *ast.operation.divergence_op.function = function;
            
            ast.operation.divergence_op.point = eshkol::frontend::ast_storage_new<eshkol_ast_t>();
            *ast.operation.divergence_op.point = point;
            
            co_return ast;
        }
        
        // Special handling for curl - vector field curl (3D only)
        if (ast.operation.op == ESHKOL_CURL_OP) {
            // Syntax: (curl function vector)
            // Example: (curl (lambda (v) (vector (* (vref v 1) (vref v 2)) ...)) (vector 1.0 2.0 3.0))
            
            // Parse the function (vector field F: ℝ³ → ℝ³)
            token = tokenizer.nextToken();
            if (token.type == TOKEN_EOF) {
                PARSE_ERROR_AT(token, "curl requires function as first argument");
                ast.type = ESHKOL_INVALID;
                co_return ast;
            }
            
            // ESH-0094: pushBack + parse_expression handles quote,
            // quasiquote and #(...) vector tokens that the manual
            // LPAREN/atom dispatch dropped (same family as #110/#229).
            tokenizer.pushBack(token);
            eshkol_ast_t function = (co_await parse_expression(tokenizer));
            
            if (function.type == ESHKOL_INVALID) {
                ast.type = ESHKOL_INVALID;
                co_return ast;
            }
            
            // Parse the evaluation point (vector).  Use pushBack +
            // parse_expression so `#(...)` tensor literals work.
            token = tokenizer.nextToken();
            if (token.type == TOKEN_EOF) {
                PARSE_ERROR_AT(token, "curl requires evaluation vector as second argument");
                ast.type = ESHKOL_INVALID;
                co_return ast;
            }
            tokenizer.pushBack(token);
            eshkol_ast_t point = (co_await parse_expression(tokenizer));
            
            if (point.type == ESHKOL_INVALID) {
                ast.type = ESHKOL_INVALID;
                co_return ast;
            }
            
            // Check for closing paren
            Token close_token = tokenizer.nextToken();
            if (close_token.type != TOKEN_RPAREN) {
                PARSE_ERROR_AT(token, "expected closing parenthesis after curl arguments");
                ast.type = ESHKOL_INVALID;
                co_return ast;
            }
            
            // Set up curl operation
            ast.operation.curl_op.function = eshkol::frontend::ast_storage_new<eshkol_ast_t>();
            *ast.operation.curl_op.function = function;
            
            ast.operation.curl_op.point = eshkol::frontend::ast_storage_new<eshkol_ast_t>();
            *ast.operation.curl_op.point = point;
            
            co_return ast;
        }
        
        // Special handling for laplacian - scalar field laplacian
        if (ast.operation.op == ESHKOL_LAPLACIAN_OP) {
            // Syntax: (laplacian function vector)
            // Example: (laplacian (lambda (v) (dot v v)) (vector 1.0 2.0 3.0))
            
            // Parse the function (scalar field f: ℝⁿ → ℝ)
            token = tokenizer.nextToken();
            if (token.type == TOKEN_EOF) {
                PARSE_ERROR_AT(token, "laplacian requires function as first argument");
                ast.type = ESHKOL_INVALID;
                co_return ast;
            }
            
            // ESH-0094: pushBack + parse_expression handles quote,
            // quasiquote and #(...) vector tokens that the manual
            // LPAREN/atom dispatch dropped (same family as #110/#229).
            tokenizer.pushBack(token);
            eshkol_ast_t function = (co_await parse_expression(tokenizer));
            
            if (function.type == ESHKOL_INVALID) {
                ast.type = ESHKOL_INVALID;
                co_return ast;
            }
            
            // Parse the evaluation point (vector).  Use pushBack +
            // parse_expression so `#(...)` tensor literals work.
            token = tokenizer.nextToken();
            if (token.type == TOKEN_EOF) {
                PARSE_ERROR_AT(token, "laplacian requires evaluation vector as second argument");
                ast.type = ESHKOL_INVALID;
                co_return ast;
            }
            tokenizer.pushBack(token);
            eshkol_ast_t point = (co_await parse_expression(tokenizer));
            
            if (point.type == ESHKOL_INVALID) {
                ast.type = ESHKOL_INVALID;
                co_return ast;
            }
            
            // Check for closing paren
            Token close_token = tokenizer.nextToken();
            if (close_token.type != TOKEN_RPAREN) {
                PARSE_ERROR_AT(token, "expected closing parenthesis after laplacian arguments");
                ast.type = ESHKOL_INVALID;
                co_return ast;
            }
            
            // Set up laplacian operation
            ast.operation.laplacian_op.function = eshkol::frontend::ast_storage_new<eshkol_ast_t>();
            *ast.operation.laplacian_op.function = function;
            
            ast.operation.laplacian_op.point = eshkol::frontend::ast_storage_new<eshkol_ast_t>();
            *ast.operation.laplacian_op.point = point;
            
            co_return ast;
        }
        
        // Special handling for directional-derivative - derivative in a direction
        if (ast.operation.op == ESHKOL_DIRECTIONAL_DERIV_OP) {
            // Syntax: (directional-derivative function point direction)
            // Example: (directional-derivative f (vector 1.0 2.0) (vector 1.0 0.0))
            
            // Parse the function (scalar field f: ℝⁿ → ℝ)
            token = tokenizer.nextToken();
            if (token.type == TOKEN_EOF) {
                PARSE_ERROR_AT(token, "directional-derivative requires function as first argument");
                ast.type = ESHKOL_INVALID;
                co_return ast;
            }
            
            // ESH-0094: pushBack + parse_expression handles quote,
            // quasiquote and #(...) vector tokens that the manual
            // LPAREN/atom dispatch dropped (same family as #110/#229).
            tokenizer.pushBack(token);
            eshkol_ast_t function = (co_await parse_expression(tokenizer));
            
            if (function.type == ESHKOL_INVALID) {
                ast.type = ESHKOL_INVALID;
                co_return ast;
            }
            
            // Parse the evaluation point (vector)
            token = tokenizer.nextToken();
            if (token.type == TOKEN_EOF) {
                PARSE_ERROR_AT(token, "directional-derivative requires evaluation point as second argument");
                ast.type = ESHKOL_INVALID;
                co_return ast;
            }
            
            // ESH-0094: pushBack + parse_expression handles quote,
            // quasiquote and #(...) vector tokens that the manual
            // LPAREN/atom dispatch dropped (same family as #110/#229).
            tokenizer.pushBack(token);
            eshkol_ast_t point = (co_await parse_expression(tokenizer));
            
            if (point.type == ESHKOL_INVALID) {
                ast.type = ESHKOL_INVALID;
                co_return ast;
            }
            
            // Parse the direction vector
            token = tokenizer.nextToken();
            if (token.type == TOKEN_EOF) {
                PARSE_ERROR_AT(token, "directional-derivative requires direction vector as third argument");
                ast.type = ESHKOL_INVALID;
                co_return ast;
            }
            
            // ESH-0094: pushBack + parse_expression handles quote,
            // quasiquote and #(...) vector tokens that the manual
            // LPAREN/atom dispatch dropped (same family as #110/#229).
            tokenizer.pushBack(token);
            eshkol_ast_t direction = (co_await parse_expression(tokenizer));
            
            if (direction.type == ESHKOL_INVALID) {
                ast.type = ESHKOL_INVALID;
                co_return ast;
            }
            
            // Check for closing paren
            Token close_token = tokenizer.nextToken();
            if (close_token.type != TOKEN_RPAREN) {
                PARSE_ERROR_AT(token, "expected closing parenthesis after directional-derivative arguments");
                ast.type = ESHKOL_INVALID;
                co_return ast;
            }
            
            // Set up directional-derivative operation
            ast.operation.directional_deriv_op.function = eshkol::frontend::ast_storage_new<eshkol_ast_t>();
            *ast.operation.directional_deriv_op.function = function;
            
            ast.operation.directional_deriv_op.point = eshkol::frontend::ast_storage_new<eshkol_ast_t>();
            *ast.operation.directional_deriv_op.point = point;
            
            ast.operation.directional_deriv_op.direction = eshkol::frontend::ast_storage_new<eshkol_ast_t>();
            *ast.operation.directional_deriv_op.direction = direction;
            
            co_return ast;
        }

        // Special handling for extern - declare external C variable/function.
        if (ast.operation.op == ESHKOL_EXTERN_VAR_OP) {
            // Syntax: (extern-var type variable name)

            // Parse type
            token = tokenizer.nextToken();
            if (token.type != TOKEN_SYMBOL) {
                PARSE_ERROR_AT(token, "extern-var requires type as first argument");
                ast.type = ESHKOL_INVALID;
                co_return ast;
            }

            ast.operation.extern_var_op.type = eshkol_ast_string_copy(token.value);

            // Parse variable name
            token = tokenizer.nextToken();
            if (token.type != TOKEN_SYMBOL) {
                PARSE_ERROR_AT(token, "extern-var requires variable name as second argument");
                ast.type = ESHKOL_INVALID;
                co_return ast;
            }

            ast.operation.extern_var_op.name = eshkol_ast_string_copy(token.value);
            ast.operation.extern_var_op.real_name = nullptr;

            token = tokenizer.nextToken();
            if (is_declaration_modifier_start(token)) {
                if (!parse_extern_var_modifier_tail(tokenizer, &ast, token)) {
                    ast.type = ESHKOL_INVALID;
                }
                co_return ast;
            }

            if (token.type != TOKEN_RPAREN) {
                PARSE_ERROR_AT(token, "extern-var takes exactly a type, a name, and optional declaration modifiers");
                ast.type = ESHKOL_INVALID;
            }
            co_return ast;
        } else if (ast.operation.op == ESHKOL_EXTERN_OP) {
            // Syntax: (extern return-type function-name param1-type param2-type ...)
            // Example: (extern void print_hello)
            // Example: (extern int add int int)
            
            // Parse return type
            token = tokenizer.nextToken();
            if (token.type != TOKEN_SYMBOL) {
                PARSE_ERROR_AT(token, "extern requires return type as first argument");
                ast.type = ESHKOL_INVALID;
                co_return ast;
            }
            
            ast.operation.extern_op.return_type = eshkol_ast_string_copy(token.value);
            
            // Parse function name
            token = tokenizer.nextToken();
            if (token.type != TOKEN_SYMBOL) {
                PARSE_ERROR_AT(token, "extern requires function name as second argument");
                ast.type = ESHKOL_INVALID;
                co_return ast;
            }
            
            ast.operation.extern_op.name = eshkol_ast_string_copy(token.value);
            
            // Initialize declaration modifiers
            ast.operation.extern_op.real_name = nullptr;
            ast.operation.extern_op.is_weak = 0;
            ast.operation.extern_op.is_no_return = 0;
            ast.operation.extern_op.is_no_alloc = 0;

            // Parse parameter types and declaration modifiers.
            std::vector<eshkol_ast_t> param_types;
            token = tokenizer.nextToken();

            while (true) {
                if (token.type == TOKEN_RPAREN) break;
                if (token.type == TOKEN_EOF) {
                    PARSE_ERROR_AT(token, "unexpected end of input in extern declaration");
                    ast.type = ESHKOL_INVALID;
                    co_return ast;
                }

                if (is_declaration_modifier_start(token)) {
                    if (!parse_extern_modifier_tail(tokenizer, &ast, token)) {
                        ast.type = ESHKOL_INVALID;
                    }
                    break;
                }

                if (token.type != TOKEN_SYMBOL) {
                    PARSE_ERROR_AT(token, "extern parameter types must be symbols");
                    ast.type = ESHKOL_INVALID;
                    co_return ast;
                }

                // Create parameter type AST node
                eshkol_ast_t param_type = {};
                {
                    size_t len = token.value.length();
                    char* ptr = eshkol_ast_string_alloc(len + 1);
                    memcpy(ptr, token.value.c_str(), len + 1);
                    eshkol_ast_make_string(&param_type, ptr, len + 1);
                }

                param_types.push_back(param_type);

                // Get next token
                token = tokenizer.nextToken();
            }
            
            // Set up extern operation
            ast.operation.extern_op.num_params = param_types.size();
            if (ast.operation.extern_op.num_params > 0) {
                ast.operation.extern_op.parameters = eshkol::frontend::ast_storage_new_array<eshkol_ast_t>(ast.operation.extern_op.num_params);
                for (size_t i = 0; i < ast.operation.extern_op.num_params; i++) {
                    ast.operation.extern_op.parameters[i] = param_types[i];
                }
            } else {
                ast.operation.extern_op.parameters = nullptr;
            }
            
            co_return ast;
        } else if (ast.operation.op == ESHKOL_IMPORT_OP) {
            // Legacy syntax: (import "path/to/file.esk")
            token = tokenizer.nextToken();
            if (token.type == TOKEN_LPAREN) {
                std::vector<R7rsImportSpec> specs;
                R7rsImportSpec first_spec;
                if (!(co_await parse_r7rs_import_set_body(tokenizer, token, &first_spec))) {
                    ast.type = ESHKOL_INVALID;
                    co_return ast;
                }
                specs.push_back(first_spec);

                while (true) {
                    token = tokenizer.nextToken();
                    if (token.type == TOKEN_RPAREN) break;
                    if (token.type == TOKEN_EOF) {
                        PARSE_ERROR_AT(token, "unexpected end of input in R7RS import");
                        ast.type = ESHKOL_INVALID;
                        co_return ast;
                    }
                    if (token.type != TOKEN_LPAREN) {
                        PARSE_ERROR_AT(token, "R7RS import expects library import sets");
                        ast.type = ESHKOL_INVALID;
                        co_return ast;
                    }
                    R7rsImportSpec spec;
                    if (!(co_await parse_r7rs_import_set_body(tokenizer, token, &spec))) {
                        ast.type = ESHKOL_INVALID;
                        co_return ast;
                    }
                    specs.push_back(spec);
                }
                // ESH-0365: locate the lowered node at the `import` form's
                // START, not at `token` — which by here is the form's CLOSING
                // PAREN, because the spec loop above exits on TOKEN_RPAREN.
                // `ast.line`/`ast.column` still hold the operator token, i.e.
                // where the construct actually begins.
                //
                // A desugared node that reports its closing paren is the same
                // defect class as ESH-0364: a location must identify the
                // construct it describes. Two consequences, both real:
                //
                //  * A diagnostic about a bad import pointed a caret at `)`.
                //  * `import` earned no execution-backed coverage of its own.
                //    The tracker credits a compile-time form when a parser
                //    dispatch event and an accept/codegen event share an exact
                //    source position; the dispatch event is recorded at the
                //    operator token, while the accept event took its position
                //    from this call — so they never matched. `import` was
                //    nonetheless certified covered, by an ACCIDENT: before
                //    ESH-0364, a required module's codegen events were attributed
                //    to the REQUIRING file, and in
                //    tests/modules/r7rs_import_modifiers_test.esk the imported
                //    module's `define`s at lines 5-7 column 2 collided with that
                //    file's own `(import …)` forms at lines 5-7 column 2. The
                //    position-only credit rule ignores the operation kind, so an
                //    unrelated `define` in another file was granting `import` its
                //    coverage. Fixing the attribution removed the collision and
                //    exposed that this position was wrong all along.
                co_return make_r7rs_import_ast(specs, ast.line, ast.column);
            }
            if (token.type != TOKEN_STRING) {
                PARSE_ERROR_AT(token, "import requires a string path or R7RS library import set");
                ast.type = ESHKOL_INVALID;
                co_return ast;
            }

            const std::string import_path = token.value;

            // Expect closing paren
            token = tokenizer.nextToken();
            if (token.type != TOKEN_RPAREN) {
                PARSE_ERROR_AT(token, "import takes exactly one argument");
                ast.type = ESHKOL_INVALID;
                co_return ast;
            }

            if (!eshkol_module_name_allowed(import_path.c_str()))
                co_return refused_module(import_path, ast.line, ast.column);
            ast.operation.import_op.path = eshkol_ast_string_copy(import_path);
            co_return ast;
        } else if (ast.operation.op == ESHKOL_REQUIRE_OP) {
            // Module system syntax: (require module.name ...)
            // Module names are symbolic (e.g., data.json, core.strings)
            std::vector<std::string> modules;

            while (true) {
                token = tokenizer.nextToken();
                if (token.type == TOKEN_RPAREN) break;
                if (token.type == TOKEN_EOF) {
                    PARSE_ERROR_AT(token, "unexpected end of input in require");
                    ast.type = ESHKOL_INVALID;
                    co_return ast;
                }
                if (token.type == TOKEN_STRING) {
                    // (load "path/to/file.esk") — keep the path string verbatim.
                    // Earlier versions stripped `.esk` and rewrote `/` → `.`
                    // so the path could be reused as a dotted module name,
                    // but that mangled paths whose directory components
                    // legitimately contain dots (e.g. on macOS, anything
                    // under $TMPDIR which is /var/folders/<hash>.<rand>/T,
                    // or any cache dir named like `cache.v2`).  The
                    // round-trip back through `/` substitution corrupted
                    // those into nonexistent files.  resolveModulePath
                    // now detects path-like inputs and uses them
                    // directly.
                    modules.push_back(token.value);
                } else if (token.type != TOKEN_SYMBOL) {
                    PARSE_ERROR_AT(token, "require expects symbolic module names (e.g., data.json)");
                    ast.type = ESHKOL_INVALID;
                    co_return ast;
                } else {
                    modules.push_back(token.value);
                }
            }

            if (modules.empty()) {
                PARSE_ERROR_AT(token, "require expects at least one module name");
                ast.type = ESHKOL_INVALID;
                co_return ast;
            }

            for (const auto& name : modules) {
                if (!eshkol_module_name_allowed(name.c_str()))
                    co_return refused_module(name, ast.line, ast.column);
            }
            ast = make_require_ast(modules, ast.line, ast.column);
            ast.operation.require_op.is_load = first_symbol == "load";
            co_return ast;
        } else if (ast.operation.op == ESHKOL_PROVIDE_OP) {
            // Module system syntax: (provide name1 name2 ...)
            // Export names are symbols
            std::vector<std::string> exports;

            while (true) {
                token = tokenizer.nextToken();
                if (token.type == TOKEN_RPAREN) break;
                if (token.type == TOKEN_EOF) {
                    PARSE_ERROR_AT(token, "unexpected end of input in provide");
                    ast.type = ESHKOL_INVALID;
                    co_return ast;
                }
                if (token.type != TOKEN_SYMBOL) {
                    PARSE_ERROR_AT(token, "provide expects symbol names to export");
                    ast.type = ESHKOL_INVALID;
                    co_return ast;
                }
                exports.push_back(token.value);
            }

            if (exports.empty()) {
                PARSE_ERROR_AT(token, "provide expects at least one export name");
                ast.type = ESHKOL_INVALID;
                co_return ast;
            }

            // Allocate and copy export names
            ast.operation.provide_op.num_exports = exports.size();
            ast.operation.provide_op.export_names = eshkol::frontend::ast_storage_new_array<char*>(exports.size());
            for (size_t i = 0; i < exports.size(); i++) {
                ast.operation.provide_op.export_names[i] = eshkol_ast_string_copy(exports[i]);
            }

            co_return ast;
        } else if (ast.operation.op == ESHKOL_WITH_REGION_OP) {
            // Memory management syntax: (with-region body ...)
            // or: (with-region 'name body ...)
            // or: (with-region ('name size) body ...)
            ast.operation.with_region_op.name = nullptr;
            ast.operation.with_region_op.size_hint = 0;

            token = tokenizer.nextToken();

            // Check for optional region name or (name size) pair
            if (token.type == TOKEN_QUOTE) {
                // (with-region 'name body ...)
                Token name_token = tokenizer.nextToken();
                if (name_token.type != TOKEN_SYMBOL) {
                    PARSE_ERROR_AT(token, "with-region name must be a symbol");
                    ast.type = ESHKOL_INVALID;
                    co_return ast;
                }
                ast.operation.with_region_op.name = eshkol_ast_strdup(name_token.value.c_str());
                token = tokenizer.nextToken();
            } else if (token.type == TOKEN_LPAREN) {
                // Could be ('name size) or a body expression
                Token peek = tokenizer.nextToken();
                if (peek.type == TOKEN_QUOTE) {
                    // ('name size) - named region with size hint
                    Token name_token = tokenizer.nextToken();
                    if (name_token.type != TOKEN_SYMBOL) {
                        PARSE_ERROR_AT(token, "with-region name must be a symbol");
                        ast.type = ESHKOL_INVALID;
                        co_return ast;
                    }
                    ast.operation.with_region_op.name = eshkol_ast_strdup(name_token.value.c_str());

                    Token size_token = tokenizer.nextToken();
                    if (size_token.type == TOKEN_NUMBER) {
                        ast.operation.with_region_op.size_hint = std::stoull(size_token.value);
                    }

                    Token close = tokenizer.nextToken();
                    if (close.type != TOKEN_RPAREN) {
                        PARSE_ERROR_AT(token, "expected closing paren in with-region name/size spec");
                        ast.type = ESHKOL_INVALID;
                        co_return ast;
                    }
                    token = tokenizer.nextToken();
                } else {
                    // It's a body expression starting with (.  We've already
                    // consumed the opening '(' and the head token (peek).
                    //
                    // Bug-WASM-regions: the previous implementation hand-rolled
                    // the AST construction and ONLY initialised the `call_op`
                    // union slot when peek was an operator name that mapped to
                    // ESHKOL_CALL_OP.  For any other op (lambda, let, letrec,
                    // …), the eshkol_operations_t union was left UNINITIALISED
                    // — its fields had whatever stack garbage happened to be
                    // there.  The OwnershipAnalyzer then read e.g.
                    // `op->lambda_op.num_params` and saw a 64-bit garbage
                    // value, iterating the parameter loop ~10^15 times — what
                    // looked like an infinite WASM-codegen hang was actually a
                    // legitimately-finite (but practically infinite) for-loop
                    // walking a bogus parameter count.
                    //
                    // Fix: pushBack the peek token and delegate to parse_list,
                    // which knows how to construct a properly-initialised AST
                    // for every operator type (lambda, let, letrec, etc.) by
                    // way of zero-init + parse_expression.
                    tokenizer.pushBack(peek);
                    g_parse_toplevel_form = toplevel_form;
                    eshkol_ast_t first_body = (co_await parse_list(tokenizer));
                    if (first_body.type == ESHKOL_INVALID) {
                        ast.type = ESHKOL_INVALID;
                        co_return ast;
                    }

                    // Now continue parsing more body expressions for with-region
                    std::vector<eshkol_ast_t> body_elements;
                    body_elements.push_back(first_body);

                    while (true) {
                        token = tokenizer.nextToken();
                        if (token.type == TOKEN_RPAREN) break;  // End of with-region
                        if (token.type == TOKEN_EOF) {
                            PARSE_ERROR_AT(token, "unexpected end of input in with-region");
                            ast.type = ESHKOL_INVALID;
                            co_return ast;
                        }
                        // ESH-0094: pushBack + parse_expression handles quote,
                        // quasiquote and #(...) vector tokens that the manual
                        // LPAREN/atom dispatch dropped (same family as #110/#229).
                        tokenizer.pushBack(token);
                        g_parse_toplevel_form = toplevel_form;   // a top-level region's forms are top-level
                        eshkol_ast_t body_expr = (co_await parse_expression(tokenizer));
                        g_parse_toplevel_form = false;
                        body_elements.push_back(body_expr);
                    }

                    ast.operation.with_region_op.num_body_exprs = body_elements.size();
                    ast.operation.with_region_op.body = eshkol::frontend::ast_storage_new_array<eshkol_ast_t>(body_elements.size());
                    for (size_t i = 0; i < body_elements.size(); i++) {
                        ast.operation.with_region_op.body[i] = body_elements[i];
                    }
                    co_return ast;
                }
            }

            // Parse body expressions
            std::vector<eshkol_ast_t> body_exprs;
            while (token.type != TOKEN_RPAREN) {
                if (token.type == TOKEN_EOF) {
                    PARSE_ERROR_AT(token, "unexpected end of input in with-region body");
                    ast.type = ESHKOL_INVALID;
                    co_return ast;
                }
                // ESH-0094: pushBack + parse_expression handles quote,
                // quasiquote and #(...) vector tokens that the manual
                // LPAREN/atom dispatch dropped (same family as #110/#229).
                tokenizer.pushBack(token);
                g_parse_toplevel_form = toplevel_form;   // a top-level region's forms are top-level
                eshkol_ast_t body_expr = (co_await parse_expression(tokenizer));
                g_parse_toplevel_form = false;
                body_exprs.push_back(body_expr);
                token = tokenizer.nextToken();
            }

            if (body_exprs.empty()) {
                PARSE_ERROR_AT(token, "with-region requires at least one body expression");
                ast.type = ESHKOL_INVALID;
                co_return ast;
            }

            ast.operation.with_region_op.num_body_exprs = body_exprs.size();
            ast.operation.with_region_op.body = eshkol::frontend::ast_storage_new_array<eshkol_ast_t>(body_exprs.size());
            for (size_t i = 0; i < body_exprs.size(); i++) {
                ast.operation.with_region_op.body[i] = body_exprs[i];
            }

            co_return ast;
        } else if (ast.operation.op == ESHKOL_OWNED_OP) {
            // Memory management syntax: (owned expr)
            token = tokenizer.nextToken();
            if (token.type == TOKEN_RPAREN) {
                PARSE_ERROR_AT(token, "owned requires exactly one argument");
                ast.type = ESHKOL_INVALID;
                co_return ast;
            }

            // ESH-0094: pushBack + parse_expression handles quote,
            // quasiquote and #(...) vector tokens that the manual
            // LPAREN/atom dispatch dropped (same family as #110/#229).
            tokenizer.pushBack(token);
            eshkol_ast_t value_expr = (co_await parse_expression(tokenizer));

            ast.operation.owned_op.value = eshkol::frontend::ast_storage_new<eshkol_ast_t>();
            *ast.operation.owned_op.value = value_expr;

            token = tokenizer.nextToken();
            if (token.type != TOKEN_RPAREN) {
                PARSE_ERROR_AT(token, "owned requires exactly one argument");
                ast.type = ESHKOL_INVALID;
                co_return ast;
            }

            co_return ast;
        } else if (ast.operation.op == ESHKOL_MOVE_OP) {
            // Memory management syntax: (move value).
            // If called with 0 or 2+ arguments (e.g., a user-defined `(move a b c)`),
            // treat it as a regular procedure call to `move` rather than hijacking
            // the identifier as the 1-argument ownership special form.
            token = tokenizer.nextToken();
            if (token.type == TOKEN_RPAREN) {
                ast.operation.op = ESHKOL_CALL_OP;
                ast.operation.call_op.func = eshkol::frontend::ast_storage_new<eshkol_ast_t>();
                ast.operation.call_op.func->type = ESHKOL_VAR;
                ast.operation.call_op.func->variable.id = eshkol_ast_strdup("move");
                ast.operation.call_op.func->variable.data = nullptr;
                ast.operation.call_op.num_vars = 0;
                ast.operation.call_op.variables = nullptr;
                co_return ast;
            }

            // ESH-0094: pushBack + parse_expression handles quote,
            // quasiquote and #(...) vector tokens that the manual
            // LPAREN/atom dispatch dropped (same family as #110/#229).
            tokenizer.pushBack(token);
            eshkol_ast_t value_expr = (co_await parse_expression(tokenizer));

            token = tokenizer.nextToken();
            if (token.type != TOKEN_RPAREN) {
                std::vector<eshkol_ast_t> call_args;
                call_args.push_back(value_expr);
                tokenizer.pushBack(token);
                while (true) {
                    Token next_tok = tokenizer.nextToken();
                    if (next_tok.type == TOKEN_RPAREN) break;
                    if (next_tok.type == TOKEN_EOF) {
                        PARSE_ERROR_AT(next_tok, "unexpected end of input in (move ...) call");
                        ast.type = ESHKOL_INVALID;
                        co_return ast;
                    }
                    tokenizer.pushBack(next_tok);
                    eshkol_ast_t arg = (co_await parse_expression(tokenizer));
                    if (arg.type == ESHKOL_INVALID) {
                        ast.type = ESHKOL_INVALID;
                        co_return ast;
                    }
                    call_args.push_back(arg);
                }
                ast.operation.op = ESHKOL_CALL_OP;
                ast.operation.call_op.func = eshkol::frontend::ast_storage_new<eshkol_ast_t>();
                ast.operation.call_op.func->type = ESHKOL_VAR;
                ast.operation.call_op.func->variable.id = eshkol_ast_strdup("move");
                ast.operation.call_op.func->variable.data = nullptr;
                ast.operation.call_op.num_vars = call_args.size();
                ast.operation.call_op.variables =
                    eshkol::frontend::ast_storage_new_array<eshkol_ast_t>(call_args.size());
                for (size_t i = 0; i < call_args.size(); ++i) {
                    ast.operation.call_op.variables[i] = call_args[i];
                }
                co_return ast;
            }

            ast.operation.move_op.value = eshkol::frontend::ast_storage_new<eshkol_ast_t>();
            *ast.operation.move_op.value = value_expr;

            co_return ast;
        } else if (ast.operation.op == ESHKOL_BORROW_OP) {
            // Memory management syntax: (borrow value body ...)
            token = tokenizer.nextToken();
            if (token.type == TOKEN_RPAREN) {
                PARSE_ERROR_AT(token, "borrow requires a value and body expressions");
                ast.type = ESHKOL_INVALID;
                co_return ast;
            }

            // Parse the value to borrow
            // ESH-0094: pushBack + parse_expression handles quote,
            // quasiquote and #(...) vector tokens that the manual
            // LPAREN/atom dispatch dropped (same family as #110/#229).
            tokenizer.pushBack(token);
            eshkol_ast_t value_expr = (co_await parse_expression(tokenizer));

            ast.operation.borrow_op.value = eshkol::frontend::ast_storage_new<eshkol_ast_t>();
            *ast.operation.borrow_op.value = value_expr;

            // Parse body expressions
            std::vector<eshkol_ast_t> body_exprs;
            while (true) {
                token = tokenizer.nextToken();
                if (token.type == TOKEN_RPAREN) break;
                if (token.type == TOKEN_EOF) {
                    PARSE_ERROR_AT(token, "unexpected end of input in borrow body");
                    ast.type = ESHKOL_INVALID;
                    co_return ast;
                }
                // ESH-0094: pushBack + parse_expression handles quote,
                // quasiquote and #(...) vector tokens that the manual
                // LPAREN/atom dispatch dropped (same family as #110/#229).
                tokenizer.pushBack(token);
                eshkol_ast_t body_expr = (co_await parse_expression(tokenizer));
                body_exprs.push_back(body_expr);
            }

            if (body_exprs.empty()) {
                PARSE_ERROR_AT(token, "borrow requires at least one body expression");
                ast.type = ESHKOL_INVALID;
                co_return ast;
            }

            ast.operation.borrow_op.num_body_exprs = body_exprs.size();
            ast.operation.borrow_op.body = eshkol::frontend::ast_storage_new_array<eshkol_ast_t>(body_exprs.size());
            for (size_t i = 0; i < body_exprs.size(); i++) {
                ast.operation.borrow_op.body[i] = body_exprs[i];
            }

            co_return ast;
        } else if (ast.operation.op == ESHKOL_SHARED_OP) {
            // Memory management syntax: (shared expr)
            token = tokenizer.nextToken();
            if (token.type == TOKEN_RPAREN) {
                PARSE_ERROR_AT(token, "shared requires exactly one argument");
                ast.type = ESHKOL_INVALID;
                co_return ast;
            }

            // ESH-0094: pushBack + parse_expression handles quote,
            // quasiquote and #(...) vector tokens that the manual
            // LPAREN/atom dispatch dropped (same family as #110/#229).
            tokenizer.pushBack(token);
            eshkol_ast_t value_expr = (co_await parse_expression(tokenizer));

            ast.operation.shared_op.value = eshkol::frontend::ast_storage_new<eshkol_ast_t>();
            *ast.operation.shared_op.value = value_expr;

            token = tokenizer.nextToken();
            if (token.type != TOKEN_RPAREN) {
                PARSE_ERROR_AT(token, "shared requires exactly one argument");
                ast.type = ESHKOL_INVALID;
                co_return ast;
            }

            co_return ast;
        } else if (ast.operation.op == ESHKOL_WEAK_REF_OP) {
            // Memory management syntax: (weak-ref shared-value)
            token = tokenizer.nextToken();
            if (token.type == TOKEN_RPAREN) {
                PARSE_ERROR_AT(token, "weak-ref requires exactly one argument");
                ast.type = ESHKOL_INVALID;
                co_return ast;
            }

            // ESH-0094: pushBack + parse_expression handles quote,
            // quasiquote and #(...) vector tokens that the manual
            // LPAREN/atom dispatch dropped (same family as #110/#229).
            tokenizer.pushBack(token);
            eshkol_ast_t value_expr = (co_await parse_expression(tokenizer));

            ast.operation.weak_ref_op.value = eshkol::frontend::ast_storage_new<eshkol_ast_t>();
            *ast.operation.weak_ref_op.value = value_expr;

            token = tokenizer.nextToken();
            if (token.type != TOKEN_RPAREN) {
                PARSE_ERROR_AT(token, "weak-ref requires exactly one argument");
                ast.type = ESHKOL_INVALID;
                co_return ast;
            }

            co_return ast;
        }

        // Special handling for begin - transform internal defines to letrec
        // This implements R6RS/R7RS semantics where internal defines in begin are letrec*
        if (first_symbol == "begin") {
            // Parse all expressions in the begin block
            std::vector<eshkol_ast_t> begin_expressions;
            while (true) {
                token = tokenizer.nextToken();
                if (token.type == TOKEN_RPAREN) break;
                if (token.type == TOKEN_EOF) {
                    PARSE_ERROR_AT(token, "unexpected end of input in begin expression");
                    ast.type = ESHKOL_INVALID;
                    co_return ast;
                }

                // ESH-0094: pushBack + parse_expression handles quote,
                // quasiquote and #(...) vector tokens uniformly (the bolt-on
                // TOKEN_QUOTE branch only covered ' and missed `/,/#(...)).
                tokenizer.pushBack(token);
                // A top-level begin's forms are top-level forms (R7RS 5.1).
                g_parse_toplevel_form = toplevel_form;
                eshkol_ast_t expr = (co_await parse_expression(tokenizer));
                g_parse_toplevel_form = false;

                if (expr.type == ESHKOL_INVALID) {
                    ast.type = ESHKOL_INVALID;
                    co_return ast;
                }
                begin_expressions.push_back(expr);
            }

            if (begin_expressions.empty()) {
                PARSE_ERROR_AT(token, "begin requires at least one expression");
                ast.type = ESHKOL_INVALID;
                co_return ast;
            }

            // Check if there are any internal defines (including inside nested begin).
            // Per R7RS §5.3.2, a `begin` consisting solely of definitions (or nested
            // definition-only `begin`s) splices into the enclosing body rather than
            // creating an isolated `letrec*` scope.
            auto is_pure_def_form = [](const auto& self, const eshkol_ast_t& e) -> bool {
                if (e.type == ESHKOL_OP && e.operation.op == ESHKOL_DEFINE_OP) return true;
                if (e.type == ESHKOL_OP && e.operation.op == ESHKOL_SEQUENCE_OP &&
                    e.operation.sequence_op.num_expressions > 0) {
                    for (uint64_t j = 0; j < e.operation.sequence_op.num_expressions; ++j) {
                        if (!self(self, e.operation.sequence_op.expressions[j])) return false;
                    }
                    return true;
                }
                return false;
            };
            bool has_defines = false;
            bool all_pure_defs = !begin_expressions.empty();
            for (const auto& expr : begin_expressions) {
                bool pure = is_pure_def_form(is_pure_def_form, expr);
                if (pure) has_defines = true;
                else all_pure_defs = false;
            }

            if (has_defines && !toplevel_form && !all_pure_defs) {
                // Transform internal defines to letrec - this handles nested function defines correctly
                eshkol_debug("Transforming begin with internal defines to letrec");
                co_return transformInternalDefinesToLetrec(begin_expressions);
            } else {
                // No defines, or a top-level begin: a sequence. At top level
                // the sequence is spliced into the program, definitions
                // included (eshkol_splice_toplevel_forms).
                if (begin_expressions.size() == 1) {
                    co_return begin_expressions[0];
                }
                ast.type = ESHKOL_OP;
                ast.operation.op = ESHKOL_SEQUENCE_OP;
                ast.operation.sequence_op.num_expressions = begin_expressions.size();
                ast.operation.sequence_op.expressions = eshkol::frontend::ast_storage_new_array<eshkol_ast_t>(begin_expressions.size());
                for (size_t i = 0; i < begin_expressions.size(); i++) {
                    ast.operation.sequence_op.expressions[i] = begin_expressions[i];
                }
                co_return ast;
            }
        }

        // Parse arguments for non-define operations
        // Special handling for quote - its argument can be any data, including (1 2 3)
        if (ast.operation.op == ESHKOL_QUOTE_OP) {
            token = tokenizer.nextToken();
            if (token.type == TOKEN_RPAREN) {
                PARSE_ERROR_AT(token, "quote requires exactly one argument");
                ast.type = ESHKOL_INVALID;
                co_return ast;
            }
            if (token.type == TOKEN_EOF) {
                PARSE_ERROR_AT(token, "unexpected end of input in quote");
                ast.type = ESHKOL_INVALID;
                co_return ast;
            }

            // Parse the quoted expression using our special quoted data parser
            eshkol_ast_t quoted = (co_await parse_quoted_data_with_token(tokenizer, token));
            if (quoted.type == ESHKOL_INVALID) {
                ast.type = ESHKOL_INVALID;
                co_return ast;
            }
            elements.push_back(quoted);

            // Expect closing paren
            token = tokenizer.nextToken();
            if (token.type != TOKEN_RPAREN) {
                PARSE_ERROR_AT(token, "quote requires exactly one argument");
                ast.type = ESHKOL_INVALID;
                co_return ast;
            }
        } else if (ast.operation.op == ESHKOL_QUASIQUOTE_OP) {
            // Special handling for quasiquote - its argument can be any data, with unquote/unquote-splicing
            token = tokenizer.nextToken();
            if (token.type == TOKEN_RPAREN) {
                PARSE_ERROR_AT(token, "quasiquote requires exactly one argument");
                ast.type = ESHKOL_INVALID;
                co_return ast;
            }
            if (token.type == TOKEN_EOF) {
                PARSE_ERROR_AT(token, "unexpected end of input in quasiquote");
                ast.type = ESHKOL_INVALID;
                co_return ast;
            }

            // Parse the quasiquoted expression using our special quasiquoted data parser
            eshkol_ast_t quoted = (co_await parse_quasiquoted_data_with_token(tokenizer, token));
            if (quoted.type == ESHKOL_INVALID) {
                ast.type = ESHKOL_INVALID;
                co_return ast;
            }
            elements.push_back(quoted);

            // Expect closing paren
            token = tokenizer.nextToken();
            if (token.type != TOKEN_RPAREN) {
                PARSE_ERROR_AT(token, "quasiquote requires exactly one argument");
                ast.type = ESHKOL_INVALID;
                co_return ast;
            }
        } else {
            while (true) {
                token = tokenizer.nextToken();
                if (token.type == TOKEN_RPAREN) break;
                if (token.type == TOKEN_EOF) {
                    PARSE_ERROR_AT(token, "unexpected end of input in list");
                    ast.type = ESHKOL_INVALID;
                    co_return ast;
                }

                // Use parse_expression for full expression support in arguments
                // (handles #(...) vector literals, quoted expressions, nested lists, atoms, etc.)
                tokenizer.pushBack(token);
                eshkol_ast_t element = (co_await parse_expression(tokenizer));
                if (element.type == ESHKOL_INVALID) {
                    ast.type = ESHKOL_INVALID;
                    co_return ast;
                }
                elements.push_back(element);
            }
        }

        // Hash mutation is a fixed-arity primitive on both engines.  Check
        // the source form here, before backend lowering can turn a malformed
        // call into a null value or a locationless warning.  The backend
        // keeps a matching fatal guard for synthesized/macro-generated ASTs
        // that do not pass through this parser branch.
        if (first_symbol == "hash-set!" && elements.size() != 3) {
            PARSE_ERROR_AT(head_token,
                "hash-set! requires exactly 3 arguments (table key value); got %zu",
                elements.size());
            ast.type = ESHKOL_INVALID;
            co_return ast;
        }

        // Set up operation based on type and arguments
        if (ast.operation.op == ESHKOL_CALL_OP) {
            // Create function name AST node
            ast.operation.call_op.func = eshkol::frontend::ast_storage_new<eshkol_ast_t>();
            ast.operation.call_op.func->type = ESHKOL_VAR;
            stamp_node(*ast.operation.call_op.func, head_token.line, head_token.column);
            ast.operation.call_op.func->variable.id =
                eshkol_ast_string_copy(colored_head.empty() ? first_symbol : colored_head);
            ast.operation.call_op.func->variable.data = nullptr;
            if (g_parse_compiler_runtime) {
                if (first_symbol == "__eshkol_incremental_state")
                    ast.operation.call_op.func->node_id = eshkol::frontend::incremental_state_gateway_node;
                else if (first_symbol == "__eshkol_incremental_check")
                    ast.operation.call_op.func->node_id = eshkol::frontend::incremental_check_gateway_node;
            }
            // Keep a reference to this call's reader syntax (ADR-0026): if
            // the expander finds the head is a macro keyword the parser did
            // not know about, it re-reads the call from the tape.
            {
                const auto& tape = tokenizer.tape();
                const uint32_t open_index = head_token.index;
                if (open_index > 0 && open_index < tape->size() &&
                    (*tape)[open_index - 1].type == TOKEN_LPAREN &&
                    (*tape)[open_index].type == TOKEN_SYMBOL &&
                    ast.node_id != ESHKOL_NODE_ID_NONE)
                    eshkol::syntax_record_use_tape(ast.node_id, tape, open_index - 1);
            }

            // For function calls, allocate variables array for arguments
            ast.operation.call_op.num_vars = elements.size();
            if (ast.operation.call_op.num_vars > 0) {
                ast.operation.call_op.variables = eshkol::frontend::ast_storage_new_array<eshkol_ast_t>(ast.operation.call_op.num_vars);
                for (size_t i = 0; i < ast.operation.call_op.num_vars; i++) {
                    ast.operation.call_op.variables[i] = elements[i];
                }
            } else {
                ast.operation.call_op.variables = nullptr;
            }
        } else if (ast.operation.op == ESHKOL_COND_OP) {
            // cond uses the call_op structure to hold its clauses
            // Each clause is a list (test expr...) parsed into elements
            ast.operation.call_op.func = nullptr;  // cond doesn't have a function
            ast.operation.call_op.num_vars = elements.size();
            if (ast.operation.call_op.num_vars > 0) {
                ast.operation.call_op.variables = eshkol::frontend::ast_storage_new_array<eshkol_ast_t>(ast.operation.call_op.num_vars);
                for (size_t i = 0; i < ast.operation.call_op.num_vars; i++) {
                    ast.operation.call_op.variables[i] = elements[i];
                }
            } else {
                ast.operation.call_op.variables = nullptr;
            }
        } else if (ast.operation.op == ESHKOL_WHEN_OP || ast.operation.op == ESHKOL_UNLESS_OP) {
            // when/unless uses call_op structure: test, expr1, expr2, ...
            // All elements (test and body expressions) are stored in variables
            ast.operation.call_op.func = nullptr;
            ast.operation.call_op.num_vars = elements.size();
            if (ast.operation.call_op.num_vars > 0) {
                ast.operation.call_op.variables = eshkol::frontend::ast_storage_new_array<eshkol_ast_t>(ast.operation.call_op.num_vars);
                for (size_t i = 0; i < ast.operation.call_op.num_vars; i++) {
                    ast.operation.call_op.variables[i] = elements[i];
                }
            } else {
                ast.operation.call_op.variables = nullptr;
            }
        } else if (ast.operation.op == ESHKOL_QUOTE_OP) {
            // quote takes exactly one argument - the expression to quote
            // Store it in call_op.variables[0] for codegenQuotedAST to access
            if (elements.size() != 1) {
                PARSE_ERROR_AT(token, "quote requires exactly one argument");
                ast.type = ESHKOL_INVALID;
                co_return ast;
            }
            ast.operation.call_op.func = nullptr;
            ast.operation.call_op.num_vars = 1;
            ast.operation.call_op.variables = eshkol::frontend::ast_storage_new_array<eshkol_ast_t>(1);
            ast.operation.call_op.variables[0] = elements[0];
        } else if (ast.operation.op == ESHKOL_QUASIQUOTE_OP) {
            // quasiquote takes exactly one argument - the expression to quasiquote
            // Store it in call_op.variables[0] for codegenQuasiquotedAST to access
            if (elements.size() != 1) {
                PARSE_ERROR_AT(token, "quasiquote requires exactly one argument");
                ast.type = ESHKOL_INVALID;
                co_return ast;
            }
            ast.operation.call_op.func = nullptr;
            ast.operation.call_op.num_vars = 1;
            ast.operation.call_op.variables = eshkol::frontend::ast_storage_new_array<eshkol_ast_t>(1);
            ast.operation.call_op.variables[0] = elements[0];
        } else if ((ast.operation.op >= ESHKOL_UNIFY_OP && ast.operation.op <= ESHKOL_WORKSPACE_PRED_OP) ||
                    ast.operation.op == ESHKOL_KB_QUERY_PREFIX_OP ||
                    (ast.operation.op >= ESHKOL_DNC_MAKE_OP && ast.operation.op <= ESHKOL_SDNC_PRED_OP)) {
            // Neuro-symbolic consciousness engine operations
            // All use call_op structure: func=nullptr, variables=arguments
            // kb-query-prefix sits outside the contiguous UNIFY_OP..WORKSPACE_PRED_OP
            // range (added later at end of enum to preserve ABI), so it needs an
            // explicit opt-in here.
            ast.operation.call_op.func = nullptr;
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
    } else {
        // Non-symbol first element - parse as a cons structure
        // This handles cases like (#t 'yes) or ((null? lst) #f) in cond clauses
        // Structure: CALL_OP with func=first_element, variables=rest

        // ESH-0094: pushBack + parse_expression handles quote,
        // quasiquote and #(...) vector tokens that the manual
        // LPAREN/atom dispatch dropped (same family as #110/#229).
        tokenizer.pushBack(token);
        eshkol_ast_t first_elem = (co_await parse_expression(tokenizer));

        if (first_elem.type == ESHKOL_INVALID) {
            ast.type = ESHKOL_INVALID;
            co_return ast;
        }

        // Parse remaining elements
        while (true) {
            token = tokenizer.nextToken();
            if (token.type == TOKEN_RPAREN) break;
            if (token.type == TOKEN_EOF) {
                PARSE_ERROR_AT(token, "unexpected end of input in list");
