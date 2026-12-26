        if (ast.operation.op == ESHKOL_DEFINE_SYNTAX_OP) {
            token = tokenizer.nextToken();
            if (token.type != TOKEN_SYMBOL) {
                PARSE_ERROR_AT(token, "define-syntax requires a name");
                ast.type = ESHKOL_INVALID;
                co_return ast;
            }

            eshkol_macro_def_t *macro = eshkol::frontend::ast_storage_new<eshkol_macro_def_t>();
            macro->name = eshkol_ast_strdup(token.value.c_str());
            macro->literals = nullptr;
            macro->num_literals = 0;
            macro->rules = nullptr;
            macro->num_rules = 0;
            // Declared before the transformer is read, so a recursive use in
            // the transformer's own templates is recorded as a macro use.
            tokenizer.declareMacroName(token.value);

            token = tokenizer.nextToken();
            if (token.type != TOKEN_LPAREN) {
                PARSE_ERROR_AT(token, "define-syntax requires (syntax-rules ...) as second argument");
                ast.type = ESHKOL_INVALID;
                co_return ast;
            }
            eshkol::MacroSyntax syntax;
            if (!read_syntax_rules(tokenizer, token, macro, syntax)) {
                ast.type = ESHKOL_INVALID;
                co_return ast;
            }
            eshkol::syntax_record_macro(macro, std::move(syntax));

            token = tokenizer.nextToken();
            if (token.type != TOKEN_RPAREN) {
                PARSE_ERROR_AT(token, "expected closing paren after define-syntax");
                ast.type = ESHKOL_INVALID;
                co_return ast;
            }

            ast.operation.define_syntax_op.macro = macro;
            co_return ast;
        }

        // Special handling for let-syntax / letrec-syntax - local macro bindings
        // (let-syntax ((name (syntax-rules ...)) ...) body ...)
        if (ast.operation.op == ESHKOL_LET_SYNTAX_OP ||
            ast.operation.op == ESHKOL_LETREC_SYNTAX_OP) {

            // Parse bindings list: ((name1 (syntax-rules ...)) (name2 (syntax-rules ...)) ...)
            token = tokenizer.nextToken();
            if (token.type != TOKEN_LPAREN) {
                PARSE_ERROR_AT(token, "let-syntax requires bindings list");
                ast.type = ESHKOL_INVALID;
                co_return ast;
            }

            std::vector<eshkol_macro_def_t*> macro_defs;

            if (ast.operation.op == ESHKOL_LETREC_SYNTAX_OP) {
                // All names are in scope in every transformer of the group.
                auto lookahead = tokenizer;
                int depth = 0;
                bool binding_head = false;
                while (true) {
                    const Token next = lookahead.nextToken();
                    if (next.type == TOKEN_EOF) break;
                    if (next.type == TOKEN_LPAREN) {
                        ++depth;
                        binding_head = depth == 1;
                    } else if (next.type == TOKEN_RPAREN) {
                        if (depth == 0) break;
                        --depth;
                        binding_head = false;
                    } else if (binding_head) {
                        if (next.type == TOKEN_SYMBOL) tokenizer.declareMacroName(next.value);
                        binding_head = false;
                    }
                }
            }

            while (true) {
                token = tokenizer.nextToken();
                if (token.type == TOKEN_RPAREN) break;  // End of bindings list
                if (token.type == TOKEN_EOF) {
                    PARSE_ERROR_AT(token, "unexpected end of input in let-syntax bindings");
                    ast.type = ESHKOL_INVALID;
                    co_return ast;
                }
                if (token.type != TOKEN_LPAREN) {
                    PARSE_ERROR_AT(token, "let-syntax binding must be (name (syntax-rules ...))");
                    ast.type = ESHKOL_INVALID;
                    co_return ast;
                }

                token = tokenizer.nextToken();
                if (token.type != TOKEN_SYMBOL) {
                    PARSE_ERROR_AT(token, "let-syntax binding requires a name");
                    ast.type = ESHKOL_INVALID;
                    co_return ast;
                }

                eshkol_macro_def_t* macro = eshkol::frontend::ast_storage_new<eshkol_macro_def_t>();
                macro->name = eshkol_ast_strdup(token.value.c_str());
                macro->literals = nullptr;
                macro->num_literals = 0;
                macro->rules = nullptr;
                macro->num_rules = 0;

                token = tokenizer.nextToken();
                if (token.type != TOKEN_LPAREN) {
                    PARSE_ERROR_AT(token, "let-syntax binding value must be (syntax-rules ...)");
                    ast.type = ESHKOL_INVALID;
                    co_return ast;
                }
                eshkol::MacroSyntax syntax;
                if (!read_syntax_rules(tokenizer, token, macro, syntax)) {
                    ast.type = ESHKOL_INVALID;
                    co_return ast;
                }
                eshkol::syntax_record_macro(macro, std::move(syntax));

                // Consume closing paren of this binding: (name (syntax-rules ...))
                token = tokenizer.nextToken();
                if (token.type != TOKEN_RPAREN) {
                    PARSE_ERROR_AT(token, "expected closing paren after let-syntax binding");
                    ast.type = ESHKOL_INVALID;
                    co_return ast;
                }

                macro_defs.push_back(macro);
            }

            for (const auto* macro : macro_defs)
                if (macro && macro->name) tokenizer.declareMacroName(macro->name);

            // Parse body expressions
            std::vector<eshkol_ast_t> body_exprs;
            while (true) {
                token = tokenizer.nextToken();
                if (token.type == TOKEN_RPAREN) break;  // End of let-syntax
                if (token.type == TOKEN_EOF) {
                    PARSE_ERROR_AT(token, "unexpected end of input in let-syntax body");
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

            // Store macro definitions
            ast.operation.let_syntax_op.num_macros = macro_defs.size();
            if (macro_defs.size() > 0) {
                ast.operation.let_syntax_op.macros = eshkol::frontend::ast_storage_new_array<eshkol_macro_def_t*>(macro_defs.size());
                for (size_t i = 0; i < macro_defs.size(); i++) {
                    ast.operation.let_syntax_op.macros[i] = macro_defs[i];
                }
            } else {
                ast.operation.let_syntax_op.macros = nullptr;
            }

            // Wrap body in sequence if multiple expressions, or single expr
            if (body_exprs.size() == 1) {
                ast.operation.let_syntax_op.body = eshkol::frontend::ast_storage_new<eshkol_ast_t>();
                *ast.operation.let_syntax_op.body = body_exprs[0];
            } else if (body_exprs.size() > 1) {
                eshkol_ast_t* seq = eshkol::frontend::ast_storage_new<eshkol_ast_t>();
                seq->type = ESHKOL_OP;
                seq->operation.op = ESHKOL_SEQUENCE_OP;
                seq->operation.sequence_op.num_expressions = body_exprs.size();
                seq->operation.sequence_op.expressions = eshkol::frontend::ast_storage_new_array<eshkol_ast_t>(body_exprs.size());
                for (size_t i = 0; i < body_exprs.size(); i++) {
                    seq->operation.sequence_op.expressions[i] = body_exprs[i];
                }
                ast.operation.let_syntax_op.body = seq;
            } else {
                eshkol_ast_t* null_body = eshkol::frontend::ast_storage_new<eshkol_ast_t>();
                eshkol_ast_make_null(null_body);
                ast.operation.let_syntax_op.body = null_body;
            }

            trace_parser_accept(ast.line, ast.column,
                                static_cast<uint32_t>(ast.operation.op));
            co_return ast;
        }

        // Special handling for call/cc - first-class continuations
        // (call/cc proc) or (call-with-current-continuation proc)
        if (ast.operation.op == ESHKOL_CALL_CC_OP) {
            token = tokenizer.nextToken();
            // ESH-0094: pushBack + parse_expression handles quote,
            // quasiquote and #(...) vector tokens that the manual
            // LPAREN/atom dispatch dropped (same family as #110/#229).
            tokenizer.pushBack(token);
            eshkol_ast_t proc_ast = (co_await parse_expression(tokenizer));
            ast.operation.call_cc_op.proc = eshkol::frontend::ast_storage_new<eshkol_ast_t>();
            *ast.operation.call_cc_op.proc = proc_ast;

            // Consume closing paren
            token = tokenizer.nextToken();
            if (token.type != TOKEN_RPAREN) {
                PARSE_ERROR_AT(token, "call/cc expects exactly one argument");
                ast.type = ESHKOL_INVALID;
                co_return ast;
            }
            co_return ast;
        }

        // Special handling for dynamic-wind
        // (dynamic-wind before thunk after)
        if (ast.operation.op == ESHKOL_DYNAMIC_WIND_OP) {
            // Parse before thunk
            token = tokenizer.nextToken();
            // ESH-0094: pushBack + parse_expression handles quote,
            // quasiquote and #(...) vector tokens that the manual
            // LPAREN/atom dispatch dropped (same family as #110/#229).
            tokenizer.pushBack(token);
            eshkol_ast_t before_ast = (co_await parse_expression(tokenizer));
            ast.operation.dynamic_wind_op.before = eshkol::frontend::ast_storage_new<eshkol_ast_t>();
            *ast.operation.dynamic_wind_op.before = before_ast;

            // Parse body thunk
            token = tokenizer.nextToken();
            // ESH-0094: pushBack + parse_expression handles quote,
            // quasiquote and #(...) vector tokens that the manual
            // LPAREN/atom dispatch dropped (same family as #110/#229).
            tokenizer.pushBack(token);
            eshkol_ast_t thunk_ast = (co_await parse_expression(tokenizer));
            ast.operation.dynamic_wind_op.thunk = eshkol::frontend::ast_storage_new<eshkol_ast_t>();
            *ast.operation.dynamic_wind_op.thunk = thunk_ast;

            // Parse after thunk
            token = tokenizer.nextToken();
            // ESH-0094: pushBack + parse_expression handles quote,
            // quasiquote and #(...) vector tokens that the manual
            // LPAREN/atom dispatch dropped (same family as #110/#229).
            tokenizer.pushBack(token);
            eshkol_ast_t after_ast = (co_await parse_expression(tokenizer));
            ast.operation.dynamic_wind_op.after = eshkol::frontend::ast_storage_new<eshkol_ast_t>();
            *ast.operation.dynamic_wind_op.after = after_ast;

            // Consume closing paren
            token = tokenizer.nextToken();
            if (token.type != TOKEN_RPAREN) {
                PARSE_ERROR_AT(token, "dynamic-wind expects exactly three arguments");
                ast.type = ESHKOL_INVALID;
                co_return ast;
            }
            co_return ast;
        }

        // ===== R7RS WAVE 3: syntax-error - compile-time error =====
        // (syntax-error "message" datum ...)
        if (ast.operation.op == ESHKOL_SYNTAX_ERROR_OP) {
            // Collect all remaining elements as the error message
            std::string error_msg = "syntax-error: ";
            while (true) {
                token = tokenizer.nextToken();
                if (token.type == TOKEN_RPAREN) break;
                if (token.type == TOKEN_EOF) {
                    PARSE_ERROR_AT(token, "unexpected end of input in syntax-error");
                    ast.type = ESHKOL_INVALID;
                    co_return ast;
                }
                if (token.type == TOKEN_STRING) {
                    error_msg += token.value;
                } else {
                    error_msg += token.value;
                }
                error_msg += " ";
            }
            trace_parser_reject(
                ast.line, ast.column,
                static_cast<uint32_t>(ESHKOL_SYNTAX_ERROR_OP),
                "syntax-error");
            PARSE_ERROR_AT(token, "%s", error_msg.c_str());
            ast.type = ESHKOL_INVALID;
            co_return ast;
        }

        // ===== R7RS WAVE 3: cond-expand - conditional expansion =====
        // (cond-expand (feature-req body ...) ... (else body ...))
        if (ast.operation.op == ESHKOL_COND_EXPAND_OP) {
            // Define supported features
            auto hasFeature = [](const std::string& feature) -> bool {
                if (command_line_feature_defined(feature)) return true;
                for (const char* const* it = eshkol_cond_expand_features; *it; ++it)
                    if (feature == *it) return true;
                return false;
            };

            // Parse clauses until we find a match
            bool matched = false;
            std::vector<eshkol_ast_t> matched_body;

            // Feature requirements are recursive R7RS datums. In particular,
            // `(and ALPHA (not MISSING))` must consume the nested requirement
            // as one operand; treating its tokens as a flat stream makes the
            // following clause body look like part of the requirement.
            std::function<ParserTask<bool>()> parse_feature_requirement = [&]() -> ParserTask<bool> {
                Token head = tokenizer.nextToken();
                if (head.type == TOKEN_SYMBOL) {
                    if (token_is_keyword(head, "and") || token_is_keyword(head, "or")) {
                        bool result = token_is_keyword(head, "and");
                        while (true) {
                            Token operand = tokenizer.nextToken();
                            if (operand.type == TOKEN_RPAREN) break;
                            bool value = false;
                            if (operand.type == TOKEN_LPAREN) {
                                value = co_await parse_feature_requirement();
                            } else if (operand.type == TOKEN_SYMBOL) {
                                value = hasFeature(token_base(operand));
                            }
                            if (token_is_keyword(head, "and")) result = result && value;
                            else result = result || value;
                        }
                        co_return result;
                    }
                    if (token_is_keyword(head, "not")) {
                        Token operand = tokenizer.nextToken();
                        bool value = false;
                        if (operand.type == TOKEN_LPAREN) {
                            value = co_await parse_feature_requirement();
                        } else if (operand.type == TOKEN_SYMBOL) {
                            value = hasFeature(token_base(operand));
                        }
                        Token close = tokenizer.nextToken();
                        if (close.type != TOKEN_RPAREN) {
                            while (close.type != TOKEN_RPAREN && close.type != TOKEN_EOF)
                                close = tokenizer.nextToken();
                        }
                        co_return !value;
                    }

                    if (token_is_keyword(head, "library")) {
                        std::string name;
                        if (!parse_r7rs_library_name(tokenizer, head, &name, "cond-expand library"))
                            co_return false;
                        Token close = tokenizer.nextToken();
                        if (close.type != TOKEN_RPAREN) {
                            PARSE_ERROR_AT(close, "cond-expand library requires one library name");
                            co_return false;
                        }
                        if (!eshkol_module_name_allowed(name.c_str())) co_return false;
                        if (tokenizer.hasLibrary(name) || eshkol_stdlib_module_path(name.c_str()))
                            co_return true;
                        const auto separator = g_parse_filename.find_last_of("/\\");
                        const auto base = separator == std::string::npos ? std::string(".")
                            : g_parse_filename.substr(0, separator + 1);
                        char path[4096];
                        co_return eshkol_resolve_module_source_path_c(
                            name.c_str(), base.c_str(), nullptr, path, sizeof(path)) != 0;
                    }
                    // Consume an unrecognized compound requirement as one datum.
                    int depth = 1;
                    while (depth > 0) {
                        Token rest = tokenizer.nextToken();
                        if (rest.type == TOKEN_LPAREN) ++depth;
                        else if (rest.type == TOKEN_RPAREN) --depth;
                        else if (rest.type == TOKEN_EOF) break;
                    }
                    co_return false;
                }

                int depth = 1;
                while (depth > 0) {
                    Token rest = tokenizer.nextToken();
                    if (rest.type == TOKEN_LPAREN) ++depth;
                    else if (rest.type == TOKEN_RPAREN) --depth;
                    else if (rest.type == TOKEN_EOF) break;
                }
                co_return false;
            };

            while (true) {
                token = tokenizer.nextToken();
                if (token.type == TOKEN_RPAREN) break;
                if (token.type == TOKEN_EOF) {
                    PARSE_ERROR_AT(token, "unexpected end of input in cond-expand");
                    ast.type = ESHKOL_INVALID;
                    co_return ast;
                }

                if (token.type != TOKEN_LPAREN) {
                    PARSE_ERROR_AT(token, "cond-expand clause must be a list");
                    ast.type = ESHKOL_INVALID;
                    co_return ast;
                }

                // Parse feature requirement
                token = tokenizer.nextToken();
                bool clause_matches = false;

                if (token_is_keyword(token, "else")) {
                    clause_matches = !matched;
                } else if (token.type == TOKEN_SYMBOL) {
                    clause_matches = !matched && hasFeature(token_base(token));
                } else if (token.type == TOKEN_LPAREN) {
                    clause_matches = !matched && (co_await parse_feature_requirement());
                }

                const bool select = clause_matches && !matched;
                std::set<std::string> previous_libraries;
                if (!select) previous_libraries = tokenizer.formLibraries();
                std::vector<eshkol_ast_t> clause_body;
                while (true) {
                    token = tokenizer.nextToken();
                    if (token.type == TOKEN_RPAREN) break;
                    if (token.type == TOKEN_EOF) {
                        PARSE_ERROR_AT(token, "unexpected end of input in cond-expand clause");
                        ast.type = ESHKOL_INVALID;
                        co_return ast;
                    }
                    // ESH-0094: pushBack + parse_expression handles quote,
                    // quasiquote and #(...) vector tokens that the manual
                    // LPAREN/atom dispatch dropped (same family as #110/#229).
                    tokenizer.pushBack(token);
                    eshkol_ast_t expr = (co_await parse_expression(tokenizer));
                    clause_body.push_back(expr);
                }

                if (select) {
                    matched = true;
                    matched_body = std::move(clause_body);
                } else {
                    tokenizer.restoreFormLibraries(std::move(previous_libraries));
                }
            }

            if (!matched || matched_body.empty()) {
                // No matching clause or empty body — return void/null
                trace_parser_accept(
                    ast.line, ast.column,
                    static_cast<uint32_t>(ESHKOL_COND_EXPAND_OP));
                ast.type = ESHKOL_OP;
                ast.operation.op = ESHKOL_SEQUENCE_OP;
                ast.operation.sequence_op.num_expressions = 0;
                ast.operation.sequence_op.expressions = nullptr;
                co_return ast;
            }

            if (matched_body.size() == 1) {
                trace_parser_accept(
                    ast.line, ast.column,
                    static_cast<uint32_t>(ESHKOL_COND_EXPAND_OP));
                co_return matched_body[0];
            }

            // Wrap multiple expressions in a sequence
            ast.type = ESHKOL_OP;
            ast.operation.op = ESHKOL_SEQUENCE_OP;
            ast.operation.sequence_op.num_expressions = matched_body.size();
            ast.operation.sequence_op.expressions = eshkol::frontend::ast_storage_new_array<eshkol_ast_t>(matched_body.size());
            for (size_t i = 0; i < matched_body.size(); i++) {
                ast.operation.sequence_op.expressions[i] = matched_body[i];
            }
            trace_parser_accept(
                ast.line, ast.column,
                static_cast<uint32_t>(ESHKOL_COND_EXPAND_OP));
            co_return ast;
        }

        // ===== R7RS WAVE 3: include / include-ci - file inclusion =====
        // (include "filename" ...)
        if (ast.operation.op == ESHKOL_INCLUDE_OP) {
            std::vector<eshkol_ast_t> all_exprs;
            const bool case_insensitive = (first_symbol == "include-ci");

            while (true) {
                token = tokenizer.nextToken();
                if (token.type == TOKEN_RPAREN) break;
                if (token.type == TOKEN_EOF) {
                    PARSE_ERROR_AT(token, "unexpected end of input in include");
                    ast.type = ESHKOL_INVALID;
                    co_return ast;
                }

                if (token.type != TOKEN_STRING) {
                    PARSE_ERROR_AT(token, "include requires string filename arguments");
                    ast.type = ESHKOL_INVALID;
                    co_return ast;
                }

                // Read and parse the included file. Resolve first beside the
                // host file currently being parsed, then through the shared
                // project/module search policy.  g_parse_filename is a
                // display spelling (and may be repository-relative), so use
                // the host path retained by its source-file id as the base.
                std::string filename = token.value;
                const char* including_host =
                    eshkol_source_file_host_path(g_parse_filename_id);
                const std::filesystem::path including_path =
                    (including_host && *including_host)
                        ? std::filesystem::path(including_host)
                        : std::filesystem::path(g_parse_filename);
                std::string base_dir = including_path.parent_path().string();
                if (base_dir.empty()) base_dir = ".";

                char resolved_buffer[4096];
                std::string resolved_filename;
                if (eshkol_resolve_module_source_path_c(
                        filename.c_str(), base_dir.c_str(), nullptr,
                        resolved_buffer, sizeof(resolved_buffer))) {
                    resolved_filename = resolved_buffer;
                } else {
                    // Keep legacy include spellings (absolute paths and
                    // paths containing `..`) available when the module
                    // resolver intentionally rejects them.
                    std::error_code path_error;
                    const auto beside = including_path.parent_path() / filename;
                    if (std::filesystem::is_regular_file(beside, path_error) &&
                        !path_error) {
                        resolved_filename = beside.string();
                    } else {
                        path_error.clear();
                        const std::filesystem::path from_cwd(filename);
                        if (std::filesystem::is_regular_file(from_cwd, path_error) &&
                            !path_error) {
                            resolved_filename = from_cwd.string();
                        }
                    }
                }

                constexpr size_t kMaxIncludeDepth = 64;
                std::error_code canon_ec;
                std::filesystem::path canon_path =
                    std::filesystem::weakly_canonical(resolved_filename, canon_ec);
                const std::string canonical_key =
                    canon_ec ? resolved_filename : canon_path.string();

                if (g_active_include_stack.size() >= kMaxIncludeDepth) {
                    PARSE_ERROR_AT(token,
                        "include: maximum include depth (%zu) exceeded for '%s'",
                        kMaxIncludeDepth, filename.c_str());
                    ast.type = ESHKOL_INVALID;
                    co_return ast;
                }

                bool is_cycle = std::find(g_active_include_stack.begin(),
                                          g_active_include_stack.end(),
                                          canonical_key) != g_active_include_stack.end();
                if (!is_cycle && g_active_include_stack.empty() &&
                    !g_parse_filename.empty() && g_parse_filename[0] != '<') {
                    std::error_code top_ec;
                    std::filesystem::path top_canon =
                        std::filesystem::weakly_canonical(g_parse_filename, top_ec);
                    if (!top_ec && top_canon.string() == canonical_key) {
                        is_cycle = true;
                    }
                }
                if (is_cycle) {
                    PARSE_ERROR_AT(token, "include: cyclic include detected for '%s'",
                                   filename.c_str());
                    ast.type = ESHKOL_INVALID;
                    co_return ast;
                }

                std::ifstream inc_file(resolved_filename, std::ios::binary);
                if (!inc_file.is_open()) {
                    PARSE_ERROR_AT(token, "include: cannot open file '%s'", filename.c_str());
                    ast.type = ESHKOL_INVALID;
                    co_return ast;
                }

                struct IncludeStackGuard {
                    std::vector<std::string>& stack;
                    IncludeStackGuard(std::vector<std::string>& s, std::string key) : stack(s) {
                        stack.push_back(std::move(key));
                    }
                    ~IncludeStackGuard() {
                        if (!stack.empty()) stack.pop_back();
                    }
                } include_guard(g_active_include_stack, canonical_key);

                const std::string including_source = g_parse_filename;
                const uint32_t including_file_id = g_parse_filename_id;
                const uint32_t included_file_id = eshkol_intern_source_file(
                    resolved_filename.c_str());
                g_parse_filename_id = included_file_id;
                const char* included_display =
                    eshkol_source_file_name(included_file_id);
                g_parse_filename = included_display ? included_display : resolved_filename;
                if (case_insensitive) {
                    std::ostringstream buffer;
                    buffer << inc_file.rdbuf();
                    SchemeTokenizer included(buffer.str(), 1, 1, true);
                    while (true) {
                        Token peek = included.peekToken();
                        if (peek.type == TOKEN_EOF) break;
                        eshkol_ast_t file_ast = (co_await parse_expression(included));
                        if (file_ast.type == ESHKOL_INVALID) break;
                        all_exprs.push_back(file_ast);
                    }
                } else {
                    while (true) {
                        eshkol_ast_t file_ast = eshkol_parse_next_ast_from_stream(inc_file);
                        if (file_ast.type == ESHKOL_INVALID) break;
                        all_exprs.push_back(file_ast);
                    }
                }
                g_parse_filename = including_source;
                g_parse_filename_id = including_file_id;
                inc_file.close();
            }

            if (all_exprs.empty()) {
                trace_parser_accept(
                    ast.line, ast.column,
                    static_cast<uint32_t>(ESHKOL_INCLUDE_OP));
                ast.type = ESHKOL_OP;
                ast.operation.op = ESHKOL_SEQUENCE_OP;
                ast.operation.sequence_op.num_expressions = 0;
                ast.operation.sequence_op.expressions = nullptr;
                co_return ast;
            }

            if (all_exprs.size() == 1) {
                trace_parser_accept(
                    ast.line, ast.column,
                    static_cast<uint32_t>(ESHKOL_INCLUDE_OP));
                co_return all_exprs[0];
            }

            ast.type = ESHKOL_OP;
            ast.operation.op = ESHKOL_SEQUENCE_OP;
            ast.operation.sequence_op.num_expressions = all_exprs.size();
            ast.operation.sequence_op.expressions = eshkol::frontend::ast_storage_new_array<eshkol_ast_t>(all_exprs.size());
            for (size_t i = 0; i < all_exprs.size(); i++) {
                ast.operation.sequence_op.expressions[i] = all_exprs[i];
            }
            trace_parser_accept(
                ast.line, ast.column,
                static_cast<uint32_t>(ESHKOL_INCLUDE_OP));
            co_return ast;
        }

        // ===== R7RS WAVE 3: case-lambda - multi-arity dispatch =====
        // Transforms at parse time into a variadic lambda with arity dispatch:
        //   (case-lambda (() body0) ((x) body1) ((x y) body2))
        // => (lambda __cl_args
        //      (if (= (length __cl_args) 0) body0
        //        (if (= (length __cl_args) 1) (let ((x (car __cl_args))) body1)
        //          (if (= (length __cl_args) 2) (let ((x (car __cl_args)) (y (car (cdr __cl_args)))) body2)
        //            #f))))
        if (ast.operation.op == ESHKOL_CASE_LAMBDA_OP) {
            // --- Helper lambdas for AST construction ---
            auto clMakeVar = [](const char* name) -> eshkol_ast_t {
                eshkol_ast_t v = {};
                v.type = ESHKOL_VAR;
                size_t _len = strlen(name);
                v.variable.id = eshkol_ast_string_alloc(_len + 1);
                memcpy(v.variable.id, name, _len + 1);
                v.variable.data = nullptr;
                return v;
            };
            auto clMakeInt = [](int64_t val) -> eshkol_ast_t {
                eshkol_ast_t lit = {};
                eshkol_ast_make_int64(&lit, val);
                return lit;
            };
            auto clMakeCall1 = [&clMakeVar](const char* func, eshkol_ast_t arg) -> eshkol_ast_t {
                eshkol_ast_t call = {};
                call.type = ESHKOL_OP;
                call.operation.op = ESHKOL_CALL_OP;
                call.operation.call_op.func = eshkol::frontend::ast_storage_new<eshkol_ast_t>();
                *call.operation.call_op.func = clMakeVar(func);
                call.operation.call_op.num_vars = 1;
                call.operation.call_op.variables = eshkol::frontend::ast_storage_new_array<eshkol_ast_t>(1);
                call.operation.call_op.variables[0] = arg;
                return call;
            };
            auto clMakeCall2 = [&clMakeVar](const char* func, eshkol_ast_t a, eshkol_ast_t b) -> eshkol_ast_t {
                eshkol_ast_t call = {};
                call.type = ESHKOL_OP;
                call.operation.op = ESHKOL_CALL_OP;
                call.operation.call_op.func = eshkol::frontend::ast_storage_new<eshkol_ast_t>();
                *call.operation.call_op.func = clMakeVar(func);
                call.operation.call_op.num_vars = 2;
                call.operation.call_op.variables = eshkol::frontend::ast_storage_new_array<eshkol_ast_t>(2);
                call.operation.call_op.variables[0] = a;
                call.operation.call_op.variables[1] = b;
                return call;
            };
            auto clMakeIf = [](eshkol_ast_t cond, eshkol_ast_t then_e, eshkol_ast_t else_e) -> eshkol_ast_t {
                eshkol_ast_t if_ast = {};
                if_ast.type = ESHKOL_OP;
                if_ast.operation.op = ESHKOL_IF_OP;
                if_ast.operation.call_op.func = nullptr;
                if_ast.operation.call_op.num_vars = 3;
                if_ast.operation.call_op.variables = eshkol::frontend::ast_storage_new_array<eshkol_ast_t>(3);
                if_ast.operation.call_op.variables[0] = cond;
                if_ast.operation.call_op.variables[1] = then_e;
                if_ast.operation.call_op.variables[2] = else_e;
                return if_ast;
            };
            // Extract Nth arg from list: car(cdr^N(list))
            auto clMakeNthArg = [&clMakeCall1, &clMakeVar](int n) -> eshkol_ast_t {
                eshkol_ast_t cur = clMakeVar(ESHKOL_SYNTAX_DESUGAR_PREFIX "cl_args");
                for (int i = 0; i < n; i++) {
                    cur = clMakeCall1("cdr", cur);
                }
                return clMakeCall1("car", cur);
            };

            // --- Parse all clauses ---
            struct CaseClause {
                std::vector<std::string> param_names;
                bool is_variadic;
                std::string rest_param;
                eshkol_ast_t body;
            };
            std::vector<CaseClause> parsed_clauses;

            while (true) {
                token = tokenizer.nextToken();
                if (token.type == TOKEN_RPAREN) break;
                if (token.type == TOKEN_EOF) {
                    PARSE_ERROR_AT(token, "unexpected end of input in case-lambda");
                    ast.type = ESHKOL_INVALID;
                    co_return ast;
                }
                if (token.type != TOKEN_LPAREN) {
                    PARSE_ERROR_AT(token, "case-lambda clause must be (formals body ...)");
                    ast.type = ESHKOL_INVALID;
                    co_return ast;
                }

                CaseClause clause;
                clause.is_variadic = false;

                // Parse formals
                token = tokenizer.nextToken();
                if (token.type == TOKEN_SYMBOL) {
                    clause.is_variadic = true;
                    clause.rest_param = token.value;
                } else if (token.type == TOKEN_LPAREN) {
                    while (true) {
                        token = tokenizer.nextToken();
                        if (token.type == TOKEN_RPAREN) break;
                        if (token_is_dot_delimiter(token)) {
                            token = tokenizer.nextToken();
                            clause.is_variadic = true;
                            clause.rest_param = token.value;
                            token = tokenizer.nextToken(); // consume rparen
                            break;
                        }
                        if (token.type == TOKEN_SYMBOL) {
                            clause.param_names.push_back(token.value);
                        }
                    }
                }

                // Parse body
                std::vector<eshkol_ast_t> body_exprs;
                while (true) {
                    token = tokenizer.nextToken();
                    if (token.type == TOKEN_RPAREN) break;
                    if (token.type == TOKEN_EOF) break;
                    // ESH-0094: pushBack + parse_expression handles quote,
                    // quasiquote and #(...) vector tokens that the manual
                    // LPAREN/atom dispatch dropped (same family as #110/#229).
                    tokenizer.pushBack(token);
                    eshkol_ast_t expr = (co_await parse_expression(tokenizer));
                    body_exprs.push_back(expr);
                }
                clause.body = transformInternalDefinesToLetrec(body_exprs);
                parsed_clauses.push_back(clause);
            }

            // --- Build dispatch body (from last clause to first) ---
            // Fallback: #f
            eshkol_ast_t dispatch_body = {};
            eshkol_ast_make_bool(&dispatch_body, false);

            for (int i = (int)parsed_clauses.size() - 1; i >= 0; i--) {
                auto& cl = parsed_clauses[i];

                // For variadic clauses (catch-all), just use the body directly
                if (cl.is_variadic && cl.param_names.empty()) {
                    // (let ((rest_param __cl_args)) body)
                    eshkol_ast_t let_ast = {};
                    let_ast.type = ESHKOL_OP;
                    let_ast.operation.op = ESHKOL_LET_OP;
                    let_ast.operation.let_op.num_bindings = 1;
                    let_ast.operation.let_op.bindings = eshkol::frontend::ast_storage_new_array<eshkol_ast_t>(1);
                    let_ast.operation.let_op.binding_types = nullptr;
                    let_ast.operation.let_op.name = nullptr;
                    let_ast.operation.let_op.bindings[0].type = ESHKOL_CONS;
                    let_ast.operation.let_op.bindings[0].cons_cell.car = eshkol::frontend::ast_storage_new<eshkol_ast_t>();
                    *let_ast.operation.let_op.bindings[0].cons_cell.car = clMakeVar(cl.rest_param.c_str());
                    let_ast.operation.let_op.bindings[0].cons_cell.cdr = eshkol::frontend::ast_storage_new<eshkol_ast_t>();
                    *let_ast.operation.let_op.bindings[0].cons_cell.cdr = clMakeVar(ESHKOL_SYNTAX_DESUGAR_PREFIX "cl_args");
                    let_ast.operation.let_op.body = eshkol::frontend::ast_storage_new<eshkol_ast_t>();
                    *let_ast.operation.let_op.body = cl.body;
                    dispatch_body = let_ast;
                    continue;
                }

                uint64_t nparams = cl.param_names.size();

                // Condition: fixed clauses require exactly N elements;
                // dotted clauses accept any list with at least N elements.
                // N=0: (null? __cl_args)
                // N=1: (if (null? __cl_args) #f (null? (cdr __cl_args)))
                // N=2: (if (null? __cl_args) #f (if (null? (cdr __cl_args)) #f (null? (cdr (cdr __cl_args)))))
                eshkol_ast_t cond;
                if (nparams == 0) {
                    cond = clMakeCall1("null?", clMakeVar(ESHKOL_SYNTAX_DESUGAR_PREFIX "cl_args"));
                } else {
                    // Build: (null? (cdr^N __cl_args))
                    eshkol_ast_t nth_cdr = clMakeVar(ESHKOL_SYNTAX_DESUGAR_PREFIX "cl_args");
                    for (uint64_t k = 0; k < nparams; k++) {
                        nth_cdr = clMakeCall1("cdr", nth_cdr);
                    }
                    eshkol_ast_t tail_null;
                    if (cl.is_variadic) {
                        eshkol_ast_make_bool(&tail_null, true);
                    } else {
                        tail_null = clMakeCall1("null?", nth_cdr);
                    }

                    // Guard: check list has at least N elements
                    // Wrap in: (if (null? cdr^(N-1) __cl_args) #f tail_null)
                    // from innermost to outermost
                    eshkol_ast_t false_ast = {};
                    eshkol_ast_make_bool(&false_ast, false);

                    cond = tail_null;
                    for (int64_t k = (int64_t)nparams - 1; k >= 0; k--) {
                        eshkol_ast_t kth_cdr = clMakeVar(ESHKOL_SYNTAX_DESUGAR_PREFIX "cl_args");
                        for (int64_t m = 0; m < k; m++) {
                            kth_cdr = clMakeCall1("cdr", kth_cdr);
                        }
                        eshkol_ast_t guard = clMakeCall1("null?", kth_cdr);
                        cond = clMakeIf(guard, false_ast, cond);
                    }
                }

                // Then branch
                eshkol_ast_t then_branch;
                if (nparams == 0) {
                    then_branch = cl.body;
                } else {
                    // Bind fixed parameters and, for dotted formals, the
                    // remaining tail: (let ((p0 ...) ... (rest (cdr^N args))) body)
                    eshkol_ast_t let_ast = {};
                    let_ast.type = ESHKOL_OP;
                    let_ast.operation.op = ESHKOL_LET_OP;
                    uint64_t nbindings = nparams + (cl.is_variadic ? 1 : 0);
                    let_ast.operation.let_op.num_bindings = nbindings;
                    let_ast.operation.let_op.bindings = eshkol::frontend::ast_storage_new_array<eshkol_ast_t>(nbindings);
                    let_ast.operation.let_op.binding_types = nullptr;
                    let_ast.operation.let_op.name = nullptr;

                    for (uint64_t j = 0; j < nparams; j++) {
                        let_ast.operation.let_op.bindings[j].type = ESHKOL_CONS;
                        let_ast.operation.let_op.bindings[j].cons_cell.car = eshkol::frontend::ast_storage_new<eshkol_ast_t>();
                        *let_ast.operation.let_op.bindings[j].cons_cell.car = clMakeVar(cl.param_names[j].c_str());
                        let_ast.operation.let_op.bindings[j].cons_cell.cdr = eshkol::frontend::ast_storage_new<eshkol_ast_t>();
                        *let_ast.operation.let_op.bindings[j].cons_cell.cdr = clMakeNthArg((int)j);
                    }
                    if (cl.is_variadic) {
                        eshkol_ast_t rest_tail = clMakeVar(ESHKOL_SYNTAX_DESUGAR_PREFIX "cl_args");
                        for (uint64_t j = 0; j < nparams; j++) {
                            rest_tail = clMakeCall1("cdr", rest_tail);
                        }
                        auto& rest_binding = let_ast.operation.let_op.bindings[nparams];
                        rest_binding.type = ESHKOL_CONS;
                        rest_binding.cons_cell.car = eshkol::frontend::ast_storage_new<eshkol_ast_t>();
                        *rest_binding.cons_cell.car = clMakeVar(cl.rest_param.c_str());
                        rest_binding.cons_cell.cdr = eshkol::frontend::ast_storage_new<eshkol_ast_t>();
                        *rest_binding.cons_cell.cdr = rest_tail;
                    }

                    let_ast.operation.let_op.body = eshkol::frontend::ast_storage_new<eshkol_ast_t>();
                    *let_ast.operation.let_op.body = cl.body;
                    then_branch = let_ast;
                }

                dispatch_body = clMakeIf(cond, then_branch, dispatch_body);
            }

            // --- Create variadic lambda: (lambda __cl_args dispatch_body) ---
            ast.type = ESHKOL_OP;
            ast.operation.op = ESHKOL_LAMBDA_OP;
            ast.operation.lambda_op.is_variadic = 1;
            ast.operation.lambda_op.rest_param = eshkol_ast_strdup(ESHKOL_SYNTAX_DESUGAR_PREFIX "cl_args");
            ast.operation.lambda_op.num_params = 0;
            ast.operation.lambda_op.parameters = nullptr;
            ast.operation.lambda_op.param_types = nullptr;
            ast.operation.lambda_op.return_type = nullptr;
            ast.operation.lambda_op.captured_vars = nullptr;
            ast.operation.lambda_op.num_captured = 0;
            ast.operation.lambda_op.body = eshkol::frontend::ast_storage_new<eshkol_ast_t>();
            *ast.operation.lambda_op.body = dispatch_body;
            co_return ast;
        }

        // ===== R7RS WAVE 3: define-record-type =====
        // (define-record-type <name> (ctor field ...) pred (field accessor [mutator]) ...)
        // Expands into multiple defines at parse time
        if (ast.operation.op == ESHKOL_DEFINE_RECORD_TYPE_OP) {
            // Parse record type name
            token = tokenizer.nextToken();
            if (token.type != TOKEN_SYMBOL) {
                PARSE_ERROR_AT(token, "define-record-type requires a type name");
                ast.type = ESHKOL_INVALID;
                co_return ast;
            }
            // define-record-type defines names, and a definition a template
            // introduces defines the name as written (ADR-0026).
            std::string type_name = token_base(token);
            // Strip angle brackets if present: <point> -> point
            if (type_name.front() == '<' && type_name.back() == '>') {
                type_name = type_name.substr(1, type_name.size() - 2);
            }

            // Parse constructor: (make-name field1 field2 ...)
            token = tokenizer.nextToken();
            if (token.type != TOKEN_LPAREN) {
                PARSE_ERROR_AT(token, "define-record-type requires constructor specification");
                ast.type = ESHKOL_INVALID;
                co_return ast;
            }
            token = tokenizer.nextToken();
            std::string ctor_name = token_base(token);
            std::vector<std::string> ctor_fields;
            while (true) {
                token = tokenizer.nextToken();
                if (token.type == TOKEN_RPAREN) break;
                if (token.type == TOKEN_SYMBOL) {
                    ctor_fields.push_back(token_base(token));
                }
            }

            // Parse predicate name
            token = tokenizer.nextToken();
            std::string pred_name = (token.type == TOKEN_SYMBOL) ? token_base(token) : "";

            // Parse field specifications: (field-name accessor [mutator]) ...
            struct FieldSpec {
                std::string name;
                std::string accessor;
                std::string mutator;
                int index;
            };
            std::vector<FieldSpec> fields;

            while (true) {
                token = tokenizer.nextToken();
                if (token.type == TOKEN_RPAREN) break;
                if (token.type == TOKEN_EOF) {
                    PARSE_ERROR_AT(token, "unexpected end of input in define-record-type");
                    ast.type = ESHKOL_INVALID;
                    co_return ast;
                }

                if (token.type == TOKEN_LPAREN) {
                    FieldSpec fs;
                    token = tokenizer.nextToken();
                    fs.name = token_base(token);
                    fs.index = (int)fields.size();
                    token = tokenizer.nextToken();
                    fs.accessor = (token.type == TOKEN_SYMBOL) ? token_base(token) : "";
                    Token peek = tokenizer.peekToken();
                    if (peek.type == TOKEN_SYMBOL) {
                        token = tokenizer.nextToken();
                        fs.mutator = token_base(token);
                    }
                    token = tokenizer.nextToken(); // consume rparen
                    fields.push_back(fs);
                }
            }

            // Expand into a sequence of defines:
            // 1. Constructor: (define (make-name f1 f2) (vector 'type-tag f1 f2))
            // 2. Predicate: (define (pred? obj) (and (vector? obj) (eq? (vector-ref obj 0) 'type-tag)))
            // 3. Accessors: (define (field-accessor obj) (vector-ref obj index))
            // 4. Mutators: (define (field-mutator! obj val) (vector-set! obj index val))

            // We represent the record as a vector: [type-tag field0 field1 ...]
            // type-tag is a symbol identifying the record type

            std::vector<eshkol_ast_t> defines;

            // Build constructor define
            // (define (ctor-name f1 f2 ...) (vector 'type-tag f1 f2 ...))
            {
                eshkol_ast_t def = {};
                def.type = ESHKOL_OP;
                def.operation.op = ESHKOL_DEFINE_OP;
                def.operation.define_op.name = eshkol_ast_string_copy(ctor_name);
                def.operation.define_op.is_function = 1;
                def.operation.define_op.is_variadic = 0;
                def.operation.define_op.rest_param = nullptr;
                def.operation.define_op.is_external = 0;
                def.operation.define_op.return_type = nullptr;
                def.operation.define_op.param_types = nullptr;
                def.operation.define_op.num_params = ctor_fields.size();
                def.operation.define_op.parameters = eshkol::frontend::ast_storage_new_array<eshkol_ast_t>(ctor_fields.size());
                for (size_t i = 0; i < ctor_fields.size(); i++) {
                    def.operation.define_op.parameters[i].type = ESHKOL_VAR;
                    def.operation.define_op.parameters[i].variable.id = eshkol_ast_string_copy(ctor_fields[i]);
                    def.operation.define_op.parameters[i].variable.data = nullptr;
                }

                // Body: (vector 'type-tag f1 f2 ...)
                // Build as a call to "vector" with type tag + fields
                eshkol_ast_t* body = eshkol::frontend::ast_storage_new<eshkol_ast_t>();
                body->type = ESHKOL_OP;
                body->operation.op = ESHKOL_CALL_OP;
                body->operation.call_op.func = eshkol::frontend::ast_storage_new<eshkol_ast_t>();
                body->operation.call_op.func->type = ESHKOL_VAR;
                body->operation.call_op.func->variable.id = eshkol_ast_strdup("vector");
                body->operation.call_op.func->variable.data = nullptr;
                body->operation.call_op.num_vars = 1 + ctor_fields.size(); // type-tag + fields
                body->operation.call_op.variables = eshkol::frontend::ast_storage_new_array<eshkol_ast_t>(body->operation.call_op.num_vars);

                // First element: type tag as a quoted symbol
                body->operation.call_op.variables[0].type = ESHKOL_OP;
                body->operation.call_op.variables[0].operation.op = ESHKOL_QUOTE_OP;
                body->operation.call_op.variables[0].operation.call_op.func = nullptr;
                body->operation.call_op.variables[0].operation.call_op.num_vars = 1;
                body->operation.call_op.variables[0].operation.call_op.variables = eshkol::frontend::ast_storage_new_array<eshkol_ast_t>(1);
                body->operation.call_op.variables[0].operation.call_op.variables[0].type = ESHKOL_VAR;
                body->operation.call_op.variables[0].operation.call_op.variables[0].variable.id = eshkol_ast_string_copy(type_name);
                body->operation.call_op.variables[0].operation.call_op.variables[0].variable.data = nullptr;

                // Remaining elements: field references
                for (size_t i = 0; i < ctor_fields.size(); i++) {
                    body->operation.call_op.variables[1 + i].type = ESHKOL_VAR;
                    body->operation.call_op.variables[1 + i].variable.id = eshkol_ast_string_copy(ctor_fields[i]);
                    body->operation.call_op.variables[1 + i].variable.data = nullptr;
                }

                def.operation.define_op.value = body;
                defines.push_back(def);
            }

            // Build predicate define. R7RS §5.5 requires the predicate
            // distinguish one record type from another, not simply identify
            // any vector. The generated form is:
            //   (define (pred? obj)
            //     (if (vector? obj)
            //         (if (> (vector-length obj) 0)
            //             (equal? (vector-ref obj 0) 'type-tag)
            //             #f)
            //         #f))
            // A bare `vector?` would false-positive on any vector, including
            // other record types, which breaks the audit's requirement that
            // (pt? (ma 1)) → #f for distinct record types `pt` and `a`.
            if (!pred_name.empty()) {
                // Helpers.
                auto drMakeVar = [](const char* name) -> eshkol_ast_t {
                    eshkol_ast_t v = {};
                    v.type = ESHKOL_VAR;
                    size_t _len = strlen(name);
                    v.variable.id = eshkol_ast_string_alloc(_len + 1);
                    memcpy(v.variable.id, name, _len + 1);
                    v.variable.data = nullptr;
                    return v;
                };
                auto drMakeCall = [&drMakeVar](const char* func,
                                               std::vector<eshkol_ast_t> args) -> eshkol_ast_t {
                    eshkol_ast_t call = {};
                    call.type = ESHKOL_OP;
                    call.operation.op = ESHKOL_CALL_OP;
                    call.operation.call_op.func = eshkol::frontend::ast_storage_new<eshkol_ast_t>();
                    *call.operation.call_op.func = drMakeVar(func);
                    call.operation.call_op.num_vars = args.size();
                    if (!args.empty()) {
                        call.operation.call_op.variables = eshkol::frontend::ast_storage_new_array<eshkol_ast_t>(args.size());
                        for (size_t i = 0; i < args.size(); i++) {
                            call.operation.call_op.variables[i] = args[i];
                        }
                    } else {
                        call.operation.call_op.variables = nullptr;
                    }
                    return call;
                };
                auto drMakeInt = [](int64_t val) -> eshkol_ast_t {
                    eshkol_ast_t lit = {};
                    eshkol_ast_make_int64(&lit, val);
                    return lit;
                };
                auto drMakeBool = [](int val) -> eshkol_ast_t {
                    eshkol_ast_t lit = {};
                    lit.type = ESHKOL_BOOL;
                    lit.int64_val = val ? 1 : 0;
                    return lit;
                };
                auto drMakeIf = [](eshkol_ast_t test, eshkol_ast_t then_ast,
                                   eshkol_ast_t else_ast) -> eshkol_ast_t {
                    eshkol_ast_t if_ast = {};
                    if_ast.type = ESHKOL_OP;
                    if_ast.operation.op = ESHKOL_IF_OP;
                    if_ast.operation.call_op.func = nullptr;
                    if_ast.operation.call_op.num_vars = 3;
                    if_ast.operation.call_op.variables = eshkol::frontend::ast_storage_new_array<eshkol_ast_t>(3);
                    if_ast.operation.call_op.variables[0] = test;
                    if_ast.operation.call_op.variables[1] = then_ast;
                    if_ast.operation.call_op.variables[2] = else_ast;
                    return if_ast;
                };
                auto drMakeQuotedSymbol = [](const std::string& name) -> eshkol_ast_t {
                    eshkol_ast_t sym_var = {};
                    sym_var.type = ESHKOL_VAR;
                    sym_var.variable.id = eshkol_ast_string_copy(name);
                    sym_var.variable.data = nullptr;
                    eshkol_ast_t quoted = {};
                    quoted.type = ESHKOL_OP;
                    quoted.operation.op = ESHKOL_QUOTE_OP;
                    quoted.operation.call_op.func = nullptr;
                    quoted.operation.call_op.num_vars = 1;
                    quoted.operation.call_op.variables = eshkol::frontend::ast_storage_new_array<eshkol_ast_t>(1);
                    quoted.operation.call_op.variables[0] = sym_var;
                    return quoted;
                };

                eshkol_ast_t def = {};
                def.type = ESHKOL_OP;
                def.operation.op = ESHKOL_DEFINE_OP;
                def.operation.define_op.name = eshkol_ast_string_copy(pred_name);
                def.operation.define_op.is_function = 1;
                def.operation.define_op.is_variadic = 0;
                def.operation.define_op.rest_param = nullptr;
                def.operation.define_op.is_external = 0;
                def.operation.define_op.return_type = nullptr;
                def.operation.define_op.param_types = nullptr;
                def.operation.define_op.num_params = 1;
                def.operation.define_op.parameters = eshkol::frontend::ast_storage_new_array<eshkol_ast_t>(1);
                def.operation.define_op.parameters[0] = drMakeVar("obj");

                // (equal? (vector-ref obj 0) 'type-name)
                eshkol_ast_t tag_eq = drMakeCall("equal?", {
                    drMakeCall("vector-ref", {drMakeVar("obj"), drMakeInt(0)}),
                    drMakeQuotedSymbol(type_name)
                });

                // (if (> (vector-length obj) 0) tag_eq #f)
                //   — guards against empty vector so vector-ref doesn't crash
                eshkol_ast_t len_guard = drMakeIf(
                    drMakeCall(">", {
                        drMakeCall("vector-length", {drMakeVar("obj")}),
                        drMakeInt(0)
                    }),
                    tag_eq,
                    drMakeBool(0)
                );

                // (if (vector? obj) len_guard #f)
                eshkol_ast_t body_val = drMakeIf(
                    drMakeCall("vector?", {drMakeVar("obj")}),
                    len_guard,
                    drMakeBool(0)
                );

                eshkol_ast_t* body = eshkol::frontend::ast_storage_new<eshkol_ast_t>();
                *body = body_val;
                def.operation.define_op.value = body;
                defines.push_back(def);
            }

            // An accessor or mutator applied to anything but a record of this
            // type raises, on both engines (SW-249): the body becomes
            //   (if (pred? obj) <body> (error "<name>: not a <type> record" obj))
            // A record is a tagged vector, so without the check a plain vector
            // or another record type was read silently.
            auto guardWithPredicate = [&](eshkol_ast_t* body, const std::string& proc) -> eshkol_ast_t* {
                if (pred_name.empty()) return body;
                auto var = [](const char* name) {
                    eshkol_ast_t v = {};
                    v.type = ESHKOL_VAR;
                    v.variable.id = eshkol_ast_strdup(name);
                    v.variable.data = nullptr;
                    return v;
                };
                auto call = [](eshkol_ast_t func, std::vector<eshkol_ast_t> args) {
                    eshkol_ast_t c = {};
                    c.type = ESHKOL_OP;
                    c.operation.op = ESHKOL_CALL_OP;
                    c.operation.call_op.func = eshkol::frontend::ast_storage_new<eshkol_ast_t>(func);
                    c.operation.call_op.num_vars = args.size();
                    c.operation.call_op.variables = eshkol::frontend::ast_storage_new_array<eshkol_ast_t>(args.size());
                    for (size_t i = 0; i < args.size(); i++) c.operation.call_op.variables[i] = args[i];
                    return c;
                };
                eshkol_ast_t message = {};
                const std::string text = proc + ": not a " + type_name + " record";
                eshkol_ast_make_string(&message, eshkol_ast_string_copy(text), text.size() + 1);
                eshkol_ast_t* guarded = eshkol::frontend::ast_storage_new<eshkol_ast_t>();
                guarded->type = ESHKOL_OP;
                guarded->operation.op = ESHKOL_IF_OP;
                guarded->operation.call_op.func = nullptr;
                guarded->operation.call_op.num_vars = 3;
                guarded->operation.call_op.variables = eshkol::frontend::ast_storage_new_array<eshkol_ast_t>(3);
                guarded->operation.call_op.variables[0] = call(var(pred_name.c_str()), {var("obj")});
                guarded->operation.call_op.variables[1] = *body;
                guarded->operation.call_op.variables[2] = call(var("error"), {message, var("obj")});
                return guarded;
            };

            // Build accessor defines
            for (const auto& fs : fields) {
                if (fs.accessor.empty()) continue;

                // Find field index: +1 because index 0 is the type tag
                int actual_index = -1;
                for (size_t i = 0; i < ctor_fields.size(); i++) {
                    if (ctor_fields[i] == fs.name) {
                        actual_index = (int)i + 1; // +1 for type tag
                        break;
                    }
                }
                if (actual_index < 0) actual_index = fs.index + 1;

                // (define (accessor obj) (vector-ref obj index))
                eshkol_ast_t def = {};
                def.type = ESHKOL_OP;
                def.operation.op = ESHKOL_DEFINE_OP;
                def.operation.define_op.name = eshkol_ast_string_copy(fs.accessor);
                def.operation.define_op.is_function = 1;
                def.operation.define_op.is_variadic = 0;
                def.operation.define_op.rest_param = nullptr;
                def.operation.define_op.is_external = 0;
                def.operation.define_op.return_type = nullptr;
                def.operation.define_op.param_types = nullptr;
                def.operation.define_op.num_params = 1;
                def.operation.define_op.parameters = eshkol::frontend::ast_storage_new_array<eshkol_ast_t>(1);
                def.operation.define_op.parameters[0].type = ESHKOL_VAR;
                def.operation.define_op.parameters[0].variable.id = eshkol_ast_strdup("obj");
                def.operation.define_op.parameters[0].variable.data = nullptr;

                eshkol_ast_t* body = eshkol::frontend::ast_storage_new<eshkol_ast_t>();
                body->type = ESHKOL_OP;
                body->operation.op = ESHKOL_CALL_OP;
                body->operation.call_op.func = eshkol::frontend::ast_storage_new<eshkol_ast_t>();
                body->operation.call_op.func->type = ESHKOL_VAR;
                body->operation.call_op.func->variable.id = eshkol_ast_strdup("vector-ref");
                body->operation.call_op.func->variable.data = nullptr;
                body->operation.call_op.num_vars = 2;
                body->operation.call_op.variables = eshkol::frontend::ast_storage_new_array<eshkol_ast_t>(2);
                body->operation.call_op.variables[0].type = ESHKOL_VAR;
                body->operation.call_op.variables[0].variable.id = eshkol_ast_strdup("obj");
                body->operation.call_op.variables[0].variable.data = nullptr;
                eshkol_ast_make_int64(&body->operation.call_op.variables[1], actual_index);

                def.operation.define_op.value = guardWithPredicate(body, fs.accessor);
                defines.push_back(def);

                // Build mutator if present
                if (!fs.mutator.empty()) {
                    // (define (mutator obj val) (vector-set! obj index val))
                    eshkol_ast_t mut_def = {};
                    mut_def.type = ESHKOL_OP;
                    mut_def.operation.op = ESHKOL_DEFINE_OP;
                    mut_def.operation.define_op.name = eshkol_ast_string_copy(fs.mutator);
                    mut_def.operation.define_op.is_function = 1;
                    mut_def.operation.define_op.is_variadic = 0;
                    mut_def.operation.define_op.rest_param = nullptr;
                    mut_def.operation.define_op.is_external = 0;
                    mut_def.operation.define_op.return_type = nullptr;
                    mut_def.operation.define_op.param_types = nullptr;
                    mut_def.operation.define_op.num_params = 2;
                    mut_def.operation.define_op.parameters = eshkol::frontend::ast_storage_new_array<eshkol_ast_t>(2);
                    mut_def.operation.define_op.parameters[0].type = ESHKOL_VAR;
                    mut_def.operation.define_op.parameters[0].variable.id = eshkol_ast_strdup("obj");
                    mut_def.operation.define_op.parameters[0].variable.data = nullptr;
                    mut_def.operation.define_op.parameters[1].type = ESHKOL_VAR;
                    mut_def.operation.define_op.parameters[1].variable.id = eshkol_ast_strdup("val");
                    mut_def.operation.define_op.parameters[1].variable.data = nullptr;

                    eshkol_ast_t* mut_body = eshkol::frontend::ast_storage_new<eshkol_ast_t>();
                    mut_body->type = ESHKOL_OP;
                    mut_body->operation.op = ESHKOL_CALL_OP;
                    mut_body->operation.call_op.func = eshkol::frontend::ast_storage_new<eshkol_ast_t>();
                    mut_body->operation.call_op.func->type = ESHKOL_VAR;
                    mut_body->operation.call_op.func->variable.id = eshkol_ast_strdup("vector-set!");
                    mut_body->operation.call_op.func->variable.data = nullptr;
                    mut_body->operation.call_op.num_vars = 3;
                    mut_body->operation.call_op.variables = eshkol::frontend::ast_storage_new_array<eshkol_ast_t>(3);
                    mut_body->operation.call_op.variables[0].type = ESHKOL_VAR;
                    mut_body->operation.call_op.variables[0].variable.id = eshkol_ast_strdup("obj");
                    mut_body->operation.call_op.variables[0].variable.data = nullptr;
                    eshkol_ast_make_int64(&mut_body->operation.call_op.variables[1], actual_index);
                    mut_body->operation.call_op.variables[2].type = ESHKOL_VAR;
                    mut_body->operation.call_op.variables[2].variable.id = eshkol_ast_strdup("val");
                    mut_body->operation.call_op.variables[2].variable.data = nullptr;

                    mut_def.operation.define_op.value = guardWithPredicate(mut_body, fs.mutator);
                    defines.push_back(mut_def);
                }
            }

            // Return as a sequence of defines
            ast.type = ESHKOL_OP;
            ast.operation.op = ESHKOL_SEQUENCE_OP;
            ast.operation.sequence_op.num_expressions = defines.size();
            ast.operation.sequence_op.expressions = eshkol::frontend::ast_storage_new_array<eshkol_ast_t>(defines.size());
            for (size_t i = 0; i < defines.size(); i++) {
                ast.operation.sequence_op.expressions[i] = defines[i];
            }
            co_return ast;
        }

        // ===== R7RS WAVE 3: make-parameter =====
        // Keep this as a first-class operation until native codegen.  The old
        // lowering made a closure over a one-cell vector, which looked
        // callable but bypassed the real eshkol_param_t dynamic stack
        // entirely.  codegenMakeParameter now allocates that runtime object.
        if (ast.operation.op == ESHKOL_MAKE_PARAMETER_OP) {
            std::vector<eshkol_ast_t> args;
            while (true) {
                token = tokenizer.nextToken();
                if (token.type == TOKEN_RPAREN) break;
                if (token.type == TOKEN_EOF) {
                    PARSE_ERROR_AT(token, "unexpected end of input in make-parameter");
                    ast.type = ESHKOL_INVALID;
                    co_return ast;
                }
                tokenizer.pushBack(token);
                eshkol_ast_t arg = (co_await parse_expression(tokenizer));
                if (arg.type == ESHKOL_INVALID) {
                    ast.type = ESHKOL_INVALID;
                    co_return ast;
                }
                args.push_back(arg);
            }

            if (args.empty() || args.size() > 2) {
                PARSE_ERROR_AT(token,
                               "make-parameter requires an initial value and an optional converter");
                ast.type = ESHKOL_INVALID;
                co_return ast;
            }

            ast.operation.call_op.func = nullptr;
            ast.operation.call_op.num_vars = args.size();
            ast.operation.call_op.variables = eshkol::frontend::ast_storage_new_array<eshkol_ast_t>(args.size());
            for (size_t i = 0; i < args.size(); ++i) {
                ast.operation.call_op.variables[i] = args[i];
            }
            co_return ast;
        }

        // ===== R7RS WAVE 3: parameterize =====
        // (parameterize ((param1 val1) (param2 val2) ...) body ...)
        // Transforms to:
        //   (let ((__saved0 (param0)) (__saved1 (param1)) ...)
        //     (param0 val0) (param1 val1) ...
        //     (let ((__result (begin body ...)))
        //       (param0 __saved0) (param1 __saved1) ...
        //       __result))
        if (ast.operation.op == ESHKOL_PARAMETERIZE_OP) {
            const uint32_t parameterize_line = ast.line;
            const uint32_t parameterize_column = ast.column;
            // Parse bindings list
            token = tokenizer.nextToken();
            if (token.type != TOKEN_LPAREN) {
                PARSE_ERROR_AT(token, "parameterize requires bindings list");
                ast.type = ESHKOL_INVALID;
                co_return ast;
            }

            std::vector<eshkol_ast_t> params;
            std::vector<eshkol_ast_t> values;

            while (true) {
                token = tokenizer.nextToken();
                if (token.type == TOKEN_RPAREN) break;
                if (token.type == TOKEN_EOF) {
                    PARSE_ERROR_AT(token, "unexpected end of input in parameterize bindings");
                    ast.type = ESHKOL_INVALID;
                    co_return ast;
                }
                if (token.type != TOKEN_LPAREN) {
                    PARSE_ERROR_AT(token, "parameterize binding must be (param value)");
                    ast.type = ESHKOL_INVALID;
                    co_return ast;
                }
                // Parse param expression
                token = tokenizer.nextToken();
                // ESH-0094: pushBack + parse_expression handles quote,
                // quasiquote and #(...) vector tokens that the manual
                // LPAREN/atom dispatch dropped (same family as #110/#229).
                tokenizer.pushBack(token);
                eshkol_ast_t param_expr = (co_await parse_expression(tokenizer));
                // Parse value expression
                token = tokenizer.nextToken();
                // ESH-0094: pushBack + parse_expression handles quote,
                // quasiquote and #(...) vector tokens that the manual
                // LPAREN/atom dispatch dropped (same family as #110/#229).
                tokenizer.pushBack(token);
                eshkol_ast_t val_expr = (co_await parse_expression(tokenizer));
                // Consume closing paren
                token = tokenizer.nextToken();
                if (token.type != TOKEN_RPAREN) {
                    PARSE_ERROR_AT(token, "parameterize binding must contain exactly a parameter and a value");
                    ast.type = ESHKOL_INVALID;
                    co_return ast;
                }
                if (param_expr.type == ESHKOL_INVALID || val_expr.type == ESHKOL_INVALID) {
                    ast.type = ESHKOL_INVALID;
                    co_return ast;
                }
                params.push_back(param_expr);
                values.push_back(val_expr);
            }

            // Parse body expressions
            std::vector<eshkol_ast_t> body_exprs;
            while (true) {
                token = tokenizer.nextToken();
                if (token.type == TOKEN_RPAREN) break;
                if (token.type == TOKEN_EOF) break;
                // ESH-0094: pushBack + parse_expression handles quote,
                // quasiquote and #(...) vector tokens that the manual
                // LPAREN/atom dispatch dropped (same family as #110/#229).
                tokenizer.pushBack(token);
                eshkol_ast_t expr = (co_await parse_expression(tokenizer));
                body_exprs.push_back(expr);
            }

            if (body_exprs.empty()) {
                PARSE_ERROR_AT(token, "parameterize requires at least one body expression");
                ast.type = ESHKOL_INVALID;
                co_return ast;
            }

            eshkol_ast_t body = transformInternalDefinesToLetrec(body_exprs);

            // Lower to an explicit dynamic-wind.  The outer lets evaluate each
            // parameter/value expression once, then apply every converter once
            // before the wind frame is entered.  The before thunk contains only
            // raw pushes; therefore a converter exception cannot leave a
            // partially-installed dynamic binding.  The after thunk pops in
            // reverse binding order on both normal and non-local exits.
            auto pmMakeVar = [](const char* name) -> eshkol_ast_t {
                eshkol_ast_t v = {};
                v.type = ESHKOL_VAR;
                size_t _len = strlen(name);
                v.variable.id = eshkol_ast_string_alloc(_len + 1);
                memcpy(v.variable.id, name, _len + 1);
                v.variable.data = nullptr;
                return v;
            };
            size_t n = params.size();

            if (n == 0) {
                stamp_node(body, parameterize_line, parameterize_column);
                co_return body;
            }

            auto pmMakeCall = [&pmMakeVar](const char* name,
                                            const std::vector<eshkol_ast_t>& args) -> eshkol_ast_t {
                eshkol_ast_t call = {};
                call.type = ESHKOL_OP;
                call.operation.op = ESHKOL_CALL_OP;
                call.operation.call_op.func = eshkol::frontend::ast_storage_new<eshkol_ast_t>();
                *call.operation.call_op.func = pmMakeVar(name);
                call.operation.call_op.num_vars = args.size();
                call.operation.call_op.variables = args.empty() ? nullptr : eshkol::frontend::ast_storage_new_array<eshkol_ast_t>(args.size());
                for (size_t i = 0; i < args.size(); ++i) call.operation.call_op.variables[i] = args[i];
                return call;
            };
            auto pmMakeSequence = [](const std::vector<eshkol_ast_t>& expressions) -> eshkol_ast_t {
                eshkol_ast_t seq = {};
                seq.type = ESHKOL_OP;
                seq.operation.op = ESHKOL_SEQUENCE_OP;
                seq.operation.sequence_op.num_expressions = expressions.size();
                seq.operation.sequence_op.expressions = expressions.empty() ? nullptr : eshkol::frontend::ast_storage_new_array<eshkol_ast_t>(expressions.size());
                for (size_t i = 0; i < expressions.size(); ++i) seq.operation.sequence_op.expressions[i] = expressions[i];
                return seq;
            };
            auto pmMakeLambda = [](eshkol_ast_t lambda_body) -> eshkol_ast_t {
                eshkol_ast_t lambda = {};
                lambda.type = ESHKOL_OP;
                lambda.operation.op = ESHKOL_LAMBDA_OP;
                lambda.operation.lambda_op.is_variadic = 0;
                lambda.operation.lambda_op.rest_param = nullptr;
                lambda.operation.lambda_op.num_params = 0;
                lambda.operation.lambda_op.parameters = nullptr;
                lambda.operation.lambda_op.param_types = nullptr;
                lambda.operation.lambda_op.return_type = nullptr;
                lambda.operation.lambda_op.captured_vars = nullptr;
                lambda.operation.lambda_op.num_captured = 0;
                lambda.operation.lambda_op.body = eshkol::frontend::ast_storage_new<eshkol_ast_t>();
                *lambda.operation.lambda_op.body = lambda_body;
                return lambda;
            };
            auto pmMakeLet = [&pmMakeVar](const std::vector<std::pair<std::string, eshkol_ast_t>>& bindings,
                                           eshkol_ast_t let_body) -> eshkol_ast_t {
                eshkol_ast_t let = {};
                let.type = ESHKOL_OP;
                let.operation.op = ESHKOL_LET_OP;
                let.operation.let_op.num_bindings = bindings.size();
                let.operation.let_op.bindings = bindings.empty() ? nullptr : eshkol::frontend::ast_storage_new_array<eshkol_ast_t>(bindings.size());
                let.operation.let_op.binding_types = nullptr;
                let.operation.let_op.name = nullptr;
                for (size_t i = 0; i < bindings.size(); ++i) {
                    let.operation.let_op.bindings[i].type = ESHKOL_CONS;
                    let.operation.let_op.bindings[i].cons_cell.car = eshkol::frontend::ast_storage_new<eshkol_ast_t>();
                    *let.operation.let_op.bindings[i].cons_cell.car = pmMakeVar(bindings[i].first.c_str());
                    let.operation.let_op.bindings[i].cons_cell.cdr = eshkol::frontend::ast_storage_new<eshkol_ast_t>();
                    *let.operation.let_op.bindings[i].cons_cell.cdr = bindings[i].second;
                }
                let.operation.let_op.body = eshkol::frontend::ast_storage_new<eshkol_ast_t>();
                *let.operation.let_op.body = let_body;
                return let;
            };

            std::vector<std::pair<std::string, eshkol_ast_t>> evaluated_bindings;
            std::vector<std::pair<std::string, eshkol_ast_t>> converted_bindings;
            std::vector<eshkol_ast_t> push_expressions;
            std::vector<eshkol_ast_t> pop_expressions;
            std::vector<const char*> port_parameter_names(n, nullptr);

            // current-{input,output,error}-port predate general parameter
            // objects: their values are backed by dedicated hosted FILE*
            // cells consulted directly by I/O codegen. Preserve that runtime
            // contract as a compatibility binding while ordinary parameters
            // below use the real eshkol_param_t stack.  This also keeps port
            // rebinding unwind-safe through the same generated dynamic-wind.
            auto pmRuntimePortParameterName = [](const eshkol_ast_t& parameter)
                -> const char* {
                if (parameter.type != ESHKOL_VAR || !parameter.variable.id) return nullptr;
                const char* name = parameter.variable.id;
                if (strcmp(name, "current-input-port") == 0 ||
                    strcmp(name, "current-output-port") == 0 ||
                    strcmp(name, "current-error-port") == 0) {
                    return name;
                }
                return nullptr;
            };

            for (size_t i = 0; i < n; ++i) {
                std::string param_name = ESHKOL_SYNTAX_DESUGAR_PREFIX "pz_param_" + std::to_string(i);
                std::string raw_name = ESHKOL_SYNTAX_DESUGAR_PREFIX "pz_raw_" + std::to_string(i);
                std::string value_name = ESHKOL_SYNTAX_DESUGAR_PREFIX "pz_value_" + std::to_string(i);
                std::string saved_name = ESHKOL_SYNTAX_DESUGAR_PREFIX "pz_saved_" + std::to_string(i);

                port_parameter_names[i] = pmRuntimePortParameterName(params[i]);
                if (port_parameter_names[i]) {
                    // Preserve normal evaluation order: evaluate the new
                    // value before snapshotting the cell that will be
                    // restored after this dynamic extent.
                    evaluated_bindings.push_back({raw_name, values[i]});
                    evaluated_bindings.push_back({saved_name,
                        pmMakeCall(port_parameter_names[i], {})});
                    push_expressions.push_back(
                        pmMakeCall(port_parameter_names[i], {pmMakeVar(raw_name.c_str())}));
                    continue;
                }

                evaluated_bindings.push_back({param_name, params[i]});
                evaluated_bindings.push_back({raw_name, values[i]});
                converted_bindings.push_back({value_name,
                    pmMakeCall("__eshkol_parameter_convert",
                               {pmMakeVar(param_name.c_str()), pmMakeVar(raw_name.c_str())})});
                push_expressions.push_back(
                    pmMakeCall("__eshkol_parameter_push",
                               {pmMakeVar(param_name.c_str()), pmMakeVar(value_name.c_str())}));
            }
            for (size_t i = n; i-- > 0;) {
                if (port_parameter_names[i]) {
                    pop_expressions.push_back(
                        pmMakeCall(port_parameter_names[i],
                                   {pmMakeVar((ESHKOL_SYNTAX_DESUGAR_PREFIX "pz_saved_" + std::to_string(i)).c_str())}));
                    continue;
                }
                pop_expressions.push_back(
                    pmMakeCall("__eshkol_parameter_pop", {pmMakeVar((ESHKOL_SYNTAX_DESUGAR_PREFIX "pz_param_" + std::to_string(i)).c_str())}));
            }

            eshkol_ast_t wind = {};
            wind.type = ESHKOL_OP;
            wind.operation.op = ESHKOL_DYNAMIC_WIND_OP;
            wind.operation.dynamic_wind_op.before = eshkol::frontend::ast_storage_new<eshkol_ast_t>();
            *wind.operation.dynamic_wind_op.before = pmMakeLambda(pmMakeSequence(push_expressions));
            wind.operation.dynamic_wind_op.thunk = eshkol::frontend::ast_storage_new<eshkol_ast_t>();
            *wind.operation.dynamic_wind_op.thunk = pmMakeLambda(body);
            wind.operation.dynamic_wind_op.after = eshkol::frontend::ast_storage_new<eshkol_ast_t>();
            *wind.operation.dynamic_wind_op.after = pmMakeLambda(pmMakeSequence(pop_expressions));

            ast = pmMakeLet(evaluated_bindings, pmMakeLet(converted_bindings, wind));
            stamp_node(ast, parameterize_line, parameterize_column);
            co_return ast;
        }

        // Special handling for do - iteration construct
        // do: (do ((var init step) ...) ((test) result ...) body ...)
        if (ast.operation.op == ESHKOL_DO_OP) {
            // Parse bindings list: ((var1 init1 step1) (var2 init2 step2) ...)
            token = tokenizer.nextToken();
            if (token.type != TOKEN_LPAREN) {
                PARSE_ERROR_AT(token, "do requires bindings list as first argument");
                ast.type = ESHKOL_INVALID;
                co_return ast;
            }

            std::vector<eshkol_ast_t> bindings;

            // Parse each binding: (variable init [step])
            while (true) {
                token = tokenizer.nextToken();
                if (token.type == TOKEN_RPAREN) break;
                if (token.type == TOKEN_EOF) {
                    PARSE_ERROR_AT(token, "unexpected end of input in do bindings");
                    ast.type = ESHKOL_INVALID;
                    co_return ast;
                }

                if (token.type != TOKEN_LPAREN) {
                    PARSE_ERROR_AT(token, "do binding must be a list (variable init [step])");
                    ast.type = ESHKOL_INVALID;
                    co_return ast;
                }

                // Parse variable name
                token = tokenizer.nextToken();
                if (token.type != TOKEN_SYMBOL) {
                    PARSE_ERROR_AT(token, "do binding must start with variable name");
                    ast.type = ESHKOL_INVALID;
                    co_return ast;
                }

                eshkol_ast_t var_ast = {.type = ESHKOL_VAR};
                var_ast.variable.id = eshkol_ast_string_copy(token.value);
                var_ast.variable.data = nullptr;

                // Parse init expression
                token = tokenizer.nextToken();
                if (token.type == TOKEN_EOF || token.type == TOKEN_RPAREN) {
                    PARSE_ERROR_AT(token, "do binding requires init expression");
                    ast.type = ESHKOL_INVALID;
                    co_return ast;
                }

                // ESH-0094: pushBack + parse_expression handles quote,
                // quasiquote and #(...) vector tokens that the manual
                // LPAREN/atom dispatch dropped (same family as #110/#229).
                tokenizer.pushBack(token);
                eshkol_ast_t init_ast = (co_await parse_expression(tokenizer));

                if (init_ast.type == ESHKOL_INVALID) {
                    ast.type = ESHKOL_INVALID;
                    co_return ast;
                }

                // Parse optional step expression
                token = tokenizer.nextToken();
                eshkol_ast_t step_ast;
                bool has_step = false;

                if (token.type != TOKEN_RPAREN) {
                    has_step = true;
                    // ESH-0094: pushBack + parse_expression handles quote/
                    // quasiquote/#(...) tokens in the do-loop step position.
                    tokenizer.pushBack(token);
                    step_ast = (co_await parse_expression(tokenizer));

                    if (step_ast.type == ESHKOL_INVALID) {
                        ast.type = ESHKOL_INVALID;
                        co_return ast;
                    }

                    // Expect closing paren
                    token = tokenizer.nextToken();
                    if (token.type != TOKEN_RPAREN) {
                        PARSE_ERROR_AT(token, "expected closing parenthesis after do binding");
                        ast.type = ESHKOL_INVALID;
                        co_return ast;
                    }
                }

                // Store binding as CONS: car=var, cdr=CONS(init, step_or_var)
                // If no step, step is same as var (no update)
                eshkol_ast_t inner_cons = {.type = ESHKOL_CONS};
                inner_cons.cons_cell.car = eshkol::frontend::ast_storage_new<eshkol_ast_t>();
                *inner_cons.cons_cell.car = init_ast;
                inner_cons.cons_cell.cdr = eshkol::frontend::ast_storage_new<eshkol_ast_t>();
                if (has_step) {
                    *inner_cons.cons_cell.cdr = step_ast;
                } else {
                    *inner_cons.cons_cell.cdr = var_ast;  // Step is just the var (no change)
                }

                eshkol_ast_t binding = {.type = ESHKOL_CONS};
                binding.cons_cell.car = eshkol::frontend::ast_storage_new<eshkol_ast_t>();
                *binding.cons_cell.car = var_ast;
                binding.cons_cell.cdr = eshkol::frontend::ast_storage_new<eshkol_ast_t>();
                *binding.cons_cell.cdr = inner_cons;

                bindings.push_back(binding);
            }

            // Parse test clause: ((test) result ...)
            token = tokenizer.nextToken();
            if (token.type != TOKEN_LPAREN) {
                PARSE_ERROR_AT(token, "do requires test clause as second argument");
                ast.type = ESHKOL_INVALID;
                co_return ast;
            }

            // Parse test expression (first element of test clause)
            token = tokenizer.nextToken();
            if (token.type == TOKEN_EOF || token.type == TOKEN_RPAREN) {
                PARSE_ERROR_AT(token, "do test clause requires test expression");
                ast.type = ESHKOL_INVALID;
                co_return ast;
            }

            // ESH-0094: pushBack + parse_expression handles quote,
            // quasiquote and #(...) vector tokens that the manual
            // LPAREN/atom dispatch dropped (same family as #110/#229).
            tokenizer.pushBack(token);
            eshkol_ast_t test_ast = (co_await parse_expression(tokenizer));

            if (test_ast.type == ESHKOL_INVALID) {
                ast.type = ESHKOL_INVALID;
                co_return ast;
            }

            // Parse result expressions
            std::vector<eshkol_ast_t> result_exprs;
            while (true) {
                token = tokenizer.nextToken();
                if (token.type == TOKEN_RPAREN) break;
                if (token.type == TOKEN_EOF) {
                    PARSE_ERROR_AT(token, "unexpected end of input in do test clause");
                    ast.type = ESHKOL_INVALID;
                    co_return ast;
                }

                // ESH-0094: pushBack + parse_expression handles quote,
                // quasiquote and #(...) vector tokens that the manual
                // LPAREN/atom dispatch dropped (same family as #110/#229).
                tokenizer.pushBack(token);
                eshkol_ast_t expr = (co_await parse_expression(tokenizer));

                if (expr.type == ESHKOL_INVALID) {
                    ast.type = ESHKOL_INVALID;
                    co_return ast;
                }
                result_exprs.push_back(expr);
            }

            // Parse body expressions
            std::vector<eshkol_ast_t> body_exprs;
            while (true) {
                token = tokenizer.nextToken();
                if (token.type == TOKEN_RPAREN) break;
                if (token.type == TOKEN_EOF) {
                    PARSE_ERROR_AT(token, "unexpected end of input in do body");
                    ast.type = ESHKOL_INVALID;
                    co_return ast;
                }

                // ESH-0094: pushBack + parse_expression handles quote,
                // quasiquote and #(...) vector tokens that the manual
                // LPAREN/atom dispatch dropped (same family as #110/#229).
                tokenizer.pushBack(token);
                eshkol_ast_t expr = (co_await parse_expression(tokenizer));

                if (expr.type == ESHKOL_INVALID) {
                    ast.type = ESHKOL_INVALID;
                    co_return ast;
                }
                body_exprs.push_back(expr);
            }

            // Store structure:
            // call_op.func = CONS(bindings-list, test-clause)
            // call_op.variables = body expressions
            // Where bindings-list is a CALL_OP with bindings as variables
            // And test-clause is a CONS(test, results-list)

            // Create bindings list as CALL_OP
            eshkol_ast_t bindings_list = {.type = ESHKOL_OP};
            bindings_list.operation.op = ESHKOL_CALL_OP;
            bindings_list.operation.call_op.func = nullptr;
            bindings_list.operation.call_op.num_vars = bindings.size();
            if (bindings.size() > 0) {
                bindings_list.operation.call_op.variables = eshkol::frontend::ast_storage_new_array<eshkol_ast_t>(bindings.size());
                for (size_t i = 0; i < bindings.size(); i++) {
                    bindings_list.operation.call_op.variables[i] = bindings[i];
                }
            } else {
                bindings_list.operation.call_op.variables = nullptr;
            }

            // Create results list as CALL_OP
            eshkol_ast_t results_list = {.type = ESHKOL_OP};
            results_list.operation.op = ESHKOL_CALL_OP;
            results_list.operation.call_op.func = nullptr;
            results_list.operation.call_op.num_vars = result_exprs.size();
            if (result_exprs.size() > 0) {
                results_list.operation.call_op.variables = eshkol::frontend::ast_storage_new_array<eshkol_ast_t>(result_exprs.size());
                for (size_t i = 0; i < result_exprs.size(); i++) {
                    results_list.operation.call_op.variables[i] = result_exprs[i];
                }
            } else {
                results_list.operation.call_op.variables = nullptr;
            }

            // Create test clause as CONS(test, results)
            eshkol_ast_t test_clause = {.type = ESHKOL_CONS};
            test_clause.cons_cell.car = eshkol::frontend::ast_storage_new<eshkol_ast_t>();
            *test_clause.cons_cell.car = test_ast;
            test_clause.cons_cell.cdr = eshkol::frontend::ast_storage_new<eshkol_ast_t>();
            *test_clause.cons_cell.cdr = results_list;

            // Create main structure CONS(bindings-list, test-clause)
            eshkol_ast_t main_cons = {.type = ESHKOL_CONS};
            main_cons.cons_cell.car = eshkol::frontend::ast_storage_new<eshkol_ast_t>();
            *main_cons.cons_cell.car = bindings_list;
            main_cons.cons_cell.cdr = eshkol::frontend::ast_storage_new<eshkol_ast_t>();
            *main_cons.cons_cell.cdr = test_clause;

            // Set up do operation
            ast.operation.call_op.func = eshkol::frontend::ast_storage_new<eshkol_ast_t>();
            *ast.operation.call_op.func = main_cons;
            ast.operation.call_op.num_vars = body_exprs.size();
            if (body_exprs.size() > 0) {
                ast.operation.call_op.variables = eshkol::frontend::ast_storage_new_array<eshkol_ast_t>(body_exprs.size());
                for (size_t i = 0; i < body_exprs.size(); i++) {
                    ast.operation.call_op.variables[i] = body_exprs[i];
                }
            } else {
                ast.operation.call_op.variables = nullptr;
            }

            co_return ast;
        }

        // Special handling for and - short-circuit logical AND
        if (ast.operation.op == ESHKOL_AND_OP) {
            // Syntax: (and expr1 expr2 ...)
            // Returns first false value or last value if all are true
            //
            // #229 (2026-05-07): the per-arg dispatch used to be just
            //   `if (TOKEN_LPAREN) parse_list else parse_atom`, which
            // silently dropped TOKEN_QUOTE / TOKEN_VECTOR_START / TOKEN_BACKQUOTE /
            // TOKEN_COMMA / TOKEN_COMMA_AT — `parse_atom` returns an empty AST for
            // those, the apostrophe gets re-tokenized into the next iteration,
            // and the trailing forms of the program get consumed as `or`/`and`
            // arguments. Symptoms in the wild: `(or #f '())` and `(and #t #(1 2))`
            // appear to compile but the binary silently truncates everything
            // after them. Fix: push the consumed token back and delegate to
            // `parse_expression`, which already handles every kind of token
            // (quotes, vectors, quasi-quotes, etc.) the same way it does in
            // every other expression position.
            std::vector<eshkol_ast_t> exprs;

            while (true) {
                token = tokenizer.nextToken();
                if (token.type == TOKEN_RPAREN) break;
                if (token.type == TOKEN_EOF) {
                    PARSE_ERROR_AT(token, "unexpected end of input in and expression");
                    ast.type = ESHKOL_INVALID;
                    co_return ast;
                }

                tokenizer.pushBack(token);
                eshkol_ast_t expr = (co_await parse_expression(tokenizer));

                if (expr.type == ESHKOL_INVALID) {
                    ast.type = ESHKOL_INVALID;
                    co_return ast;
                }

                exprs.push_back(expr);
            }

            // Store in sequence_op
            ast.operation.sequence_op.num_expressions = exprs.size();
            if (exprs.size() > 0) {
                ast.operation.sequence_op.expressions = eshkol::frontend::ast_storage_new_array<eshkol_ast_t>(exprs.size());
                for (size_t i = 0; i < exprs.size(); i++) {
                    ast.operation.sequence_op.expressions[i] = exprs[i];
                }
            } else {
                ast.operation.sequence_op.expressions = nullptr;
            }

            co_return ast;
        }

        // Special handling for or - short-circuit logical OR
        if (ast.operation.op == ESHKOL_OR_OP) {
            // Syntax: (or expr1 expr2 ...)
            // Returns first true value or last value if all are false
            // See the and-handler above for the #229 dispatch fix rationale —
            // same broken pattern lived here too. `parse_expression` is the
            // only correct way to read an arbitrary argument expression.
            std::vector<eshkol_ast_t> exprs;

            while (true) {
                token = tokenizer.nextToken();
                if (token.type == TOKEN_RPAREN) break;
                if (token.type == TOKEN_EOF) {
                    PARSE_ERROR_AT(token, "unexpected end of input in or expression");
                    ast.type = ESHKOL_INVALID;
                    co_return ast;
                }

                tokenizer.pushBack(token);
                eshkol_ast_t expr = (co_await parse_expression(tokenizer));

                if (expr.type == ESHKOL_INVALID) {
                    ast.type = ESHKOL_INVALID;
                    co_return ast;
                }

                exprs.push_back(expr);
            }

            // Store in sequence_op
            ast.operation.sequence_op.num_expressions = exprs.size();
            if (exprs.size() > 0) {
                ast.operation.sequence_op.expressions = eshkol::frontend::ast_storage_new_array<eshkol_ast_t>(exprs.size());
                for (size_t i = 0; i < exprs.size(); i++) {
                    ast.operation.sequence_op.expressions[i] = exprs[i];
                }
            } else {
                ast.operation.sequence_op.expressions = nullptr;
            }

            co_return ast;
        }

        // Special handling for tensor - create tensor literals
