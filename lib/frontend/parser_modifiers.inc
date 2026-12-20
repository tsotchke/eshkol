// Extracted from lib/frontend/parser.cpp (ICC find-clusters #46):
// Declaration modifier-tail parsers (define, extern, extern-var) and u64 helpers.

static bool parse_uint64_token(const Token& token, uint64_t* out) {
    if (!out || token.type != TOKEN_NUMBER || token.value.empty()) {
        return false;
    }
    if (token.value[0] == '-' ||
        token.value.find('.') != std::string::npos ||
        token.value.find('/') != std::string::npos ||
        token.value.find('e') != std::string::npos ||
        token.value.find('E') != std::string::npos) {
        return false;
    }

    try {
        size_t consumed = 0;
        unsigned long long parsed = std::stoull(token.value, &consumed, 10);
        if (consumed != token.value.length()) {
            return false;
        }
        *out = static_cast<uint64_t>(parsed);
        return true;
    } catch (...) {
        return false;
    }
}

/**
 * @brief Returns true if @p value is a nonzero power of two.
 */
static bool is_power_of_two_u64(uint64_t value) {
    return value != 0 && (value & (value - 1)) == 0;
}

static constexpr uint64_t kMaxLlvmGlobalAlignment = uint64_t{1} << 32;

/**
 * @brief Checks whether @p token begins a `:modifier` declaration tail (e.g. on `define`/`extern` forms).
 *
 * True for a bare TOKEN_COLON, or a TOKEN_SYMBOL that begins with ':'
 * (such as `:align`).
 */
static bool is_declaration_modifier_start(const Token& token) {
    return token.type == TOKEN_COLON ||
           (token.type == TOKEN_SYMBOL && token.value.size() > 1 && token.value[0] == ':');
}

/**
 * @brief Extracts the modifier name following a leading ':' from @p token.
 *
 * If @p token is a symbol like `:align`, returns "align" directly. If
 * @p token is a bare TOKEN_COLON, reads the next token from @p tokenizer
 * and returns its text (stripping a redundant leading ':' if present).
 *
 * @return The modifier name, or an empty string if no valid name follows.
 */
static std::string declaration_modifier_name(const Token& token, SchemeTokenizer& tokenizer) {
    if (token.type == TOKEN_SYMBOL && token.value.size() > 1 && token.value[0] == ':') {
        return token.value.substr(1);
    }
    if (token.type == TOKEN_COLON) {
        Token modifier = tokenizer.nextToken();
        if (modifier.type == TOKEN_SYMBOL && !modifier.value.empty()) {
            return modifier.value[0] == ':' ? modifier.value.substr(1) : modifier.value;
        }
    }
    return "";
}

/**
 * @brief Parses the trailing `:modifier` clauses of a `(define ...)` form.
 *
 * Starting from @p modifier_start (the first modifier token already read),
 * repeatedly parses declaration modifiers and applies them to @p ast, which
 * must be an ESHKOL_DEFINE_OP node. Supports `:link-section <name>`,
 * `:align <power-of-two>`, `:used`, `:weak`, `:export-symbol [<name>]`
 * (which may itself be followed by further modifiers), and `:no-return`
 * (only valid on function definitions). Each modifier may appear at most
 * once. Consumes tokens up to and including the closing `)`.
 *
 * @param modifier_start The first modifier-start token (':' or `:name`).
 * @return true on success; false and reports a parse error on malformed
 *         or duplicate modifiers.
 */
static bool parse_define_modifier_tail(SchemeTokenizer& tokenizer,
                                       eshkol_ast_t* ast,
                                       Token modifier_start) {
    if (!ast || ast->type != ESHKOL_OP || ast->operation.op != ESHKOL_DEFINE_OP) {
        PARSE_ERROR_AT(modifier_start, "internal parser error: define modifier target is invalid");
        return false;
    }

    while (true) {
        std::string modifier = declaration_modifier_name(modifier_start, tokenizer);
        if (modifier.empty()) {
            PARSE_ERROR_AT(modifier_start, "define declaration modifier name must follow ':'");
            return false;
        }

        if (modifier == "link-section") {
            Token value = tokenizer.nextToken();
            if (value.type != TOKEN_STRING &&
                (value.type != TOKEN_SYMBOL || is_declaration_modifier_start(value))) {
                PARSE_ERROR_AT(value, "define :link-section requires a section name");
                return false;
            }
            if (ast->operation.define_op.link_section) {
                PARSE_ERROR_AT(modifier_start, "define :link-section may only appear once");
                return false;
            }
            ast->operation.define_op.link_section = eshkol_ast_string_copy(value.value);
        } else if (modifier == "align") {
            Token value = tokenizer.nextToken();
            uint64_t alignment = 0;
            if (!parse_uint64_token(value, &alignment) || !is_power_of_two_u64(alignment)) {
                PARSE_ERROR_AT(value, "define :align requires a positive power-of-two integer");
                return false;
            }
            if (alignment > kMaxLlvmGlobalAlignment) {
                PARSE_ERROR_AT(value, "define :align must not exceed LLVM's maximum global alignment");
                return false;
            }
            if (ast->operation.define_op.has_alignment) {
                PARSE_ERROR_AT(modifier_start, "define :align may only appear once");
                return false;
            }
            ast->operation.define_op.alignment = alignment;
            ast->operation.define_op.has_alignment = 1;
        } else if (modifier == "used") {
            if (ast->operation.define_op.is_used) {
                PARSE_ERROR_AT(modifier_start, "define :used may only appear once");
                return false;
            }
            ast->operation.define_op.is_used = 1;
        } else if (modifier == "weak") {
            if (ast->operation.define_op.is_weak) {
                PARSE_ERROR_AT(modifier_start, "define :weak may only appear once");
                return false;
            }
            ast->operation.define_op.is_weak = 1;
        } else if (modifier == "export-symbol") {
            if (ast->operation.define_op.export_symbol) {
                PARSE_ERROR_AT(modifier_start, "define :export-symbol may only appear once");
                return false;
            }
            ast->operation.define_op.export_symbol = 1;
            Token next = tokenizer.nextToken();
            if (next.type == TOKEN_STRING ||
                (next.type == TOKEN_SYMBOL && !is_declaration_modifier_start(next))) {
                ast->operation.define_op.export_name = eshkol_ast_string_copy(next.value);
                next = tokenizer.nextToken();
            }
            if (next.type == TOKEN_RPAREN) {
                return true;
            }
            if (!is_declaration_modifier_start(next)) {
                PARSE_ERROR_AT(next, "define declaration modifiers must appear at the end of the form");
                return false;
            }
            modifier_start = next;
            continue;
        } else if (modifier == "no-return") {
            if (!ast->operation.define_op.is_function) {
                PARSE_ERROR_AT(modifier_start, "define :no-return is only valid on function definitions");
                return false;
            }
            if (ast->operation.define_op.is_no_return) {
                PARSE_ERROR_AT(modifier_start, "define :no-return may only appear once");
                return false;
            }
            ast->operation.define_op.is_no_return = 1;
        } else if (modifier == "naked") {
            if (!ast->operation.define_op.is_function) {
                PARSE_ERROR_AT(modifier_start, "define :naked is only valid on function definitions");
                return false;
            }
            if (ast->operation.define_op.is_naked) {
                PARSE_ERROR_AT(modifier_start, "define :naked may only appear once");
                return false;
            }
            if (ast->operation.define_op.is_interrupt) {
                PARSE_ERROR_AT(modifier_start, "define :naked cannot be combined with :interrupt");
                return false;
            }
            ast->operation.define_op.is_naked = 1;
        } else if (modifier == "interrupt") {
            if (!ast->operation.define_op.is_function) {
                PARSE_ERROR_AT(modifier_start, "define :interrupt is only valid on function definitions");
                return false;
            }
            if (ast->operation.define_op.is_interrupt) {
                PARSE_ERROR_AT(modifier_start, "define :interrupt may only appear once");
                return false;
            }
            if (ast->operation.define_op.is_naked) {
                PARSE_ERROR_AT(modifier_start, "define :interrupt cannot be combined with :naked");
                return false;
            }
            ast->operation.define_op.is_interrupt = 1;
        } else if (modifier == "arch-hal") {
            if (!ast->operation.define_op.is_function) {
                PARSE_ERROR_AT(modifier_start, "define :arch-hal is only valid on function definitions");
                return false;
            }
            if (ast->operation.define_op.is_arch_hal) {
                PARSE_ERROR_AT(modifier_start, "define :arch-hal may only appear once");
                return false;
            }
            ast->operation.define_op.is_arch_hal = 1;
        } else if (modifier == "no-alloc") {
            if (!ast->operation.define_op.is_function) {
                PARSE_ERROR_AT(modifier_start, "define :no-alloc is only valid on function definitions");
                return false;
            }
            if (ast->operation.define_op.is_no_alloc) {
                PARSE_ERROR_AT(modifier_start, "define :no-alloc may only appear once");
                return false;
            }
            ast->operation.define_op.is_no_alloc = 1;
        } else if (modifier == "fpu-safe") {
            if (!ast->operation.define_op.is_function) {
                PARSE_ERROR_AT(modifier_start, "define :fpu-safe is only valid on function definitions");
                return false;
            }
            if (ast->operation.define_op.is_fpu_safe) {
                PARSE_ERROR_AT(modifier_start, "define :fpu-safe may only appear once");
                return false;
            }
            ast->operation.define_op.is_fpu_safe = 1;
        } else {
            PARSE_ERROR_AT(modifier_start, "unsupported define declaration modifier '%s'",
                           modifier.c_str());
            return false;
        }

        Token next = tokenizer.nextToken();
        if (next.type == TOKEN_RPAREN) {
            return true;
        }
        if (!is_declaration_modifier_start(next)) {
            PARSE_ERROR_AT(next, "define declaration modifiers must appear at the end of the form");
            return false;
        }
        modifier_start = next;
    }
}

/**
 * @brief Parses the trailing `:modifier` clauses of an `(extern ...)` form.
 *
 * Mirrors parse_define_modifier_tail() for ESHKOL_EXTERN_OP nodes.
 * Supports `:extern-symbol <name>` / `:real <name>` (the external linkage
 * name), `:weak`, and `:no-return`, each at most once, terminated by the
 * form's closing `)`.
 *
 * @param modifier_start The first modifier-start token (':' or `:name`).
 * @return true on success; false and reports a parse error on malformed
 *         or duplicate modifiers.
 */
static bool parse_extern_modifier_tail(SchemeTokenizer& tokenizer,
                                       eshkol_ast_t* ast,
                                       Token modifier_start) {
    if (!ast || ast->type != ESHKOL_OP || ast->operation.op != ESHKOL_EXTERN_OP) {
        PARSE_ERROR_AT(modifier_start, "internal parser error: extern modifier target is invalid");
        return false;
    }

    while (true) {
        std::string modifier = declaration_modifier_name(modifier_start, tokenizer);
        if (modifier.empty()) {
            PARSE_ERROR_AT(modifier_start, "extern declaration modifier name must follow ':'");
            return false;
        }

        if (modifier == "extern-symbol" || modifier == "real") {
            Token value = tokenizer.nextToken();
            if (value.type != TOKEN_STRING &&
                (value.type != TOKEN_SYMBOL || is_declaration_modifier_start(value))) {
                PARSE_ERROR_AT(value, "extern :%s requires a symbol name", modifier.c_str());
                return false;
            }
            if (ast->operation.extern_op.real_name) {
                PARSE_ERROR_AT(modifier_start, "extern symbol name modifier may only appear once");
                return false;
            }
            ast->operation.extern_op.real_name = eshkol_ast_string_copy(value.value);
        } else if (modifier == "weak") {
            if (ast->operation.extern_op.is_weak) {
                PARSE_ERROR_AT(modifier_start, "extern :weak may only appear once");
                return false;
            }
            ast->operation.extern_op.is_weak = 1;
        } else if (modifier == "no-return") {
            if (ast->operation.extern_op.is_no_return) {
                PARSE_ERROR_AT(modifier_start, "extern :no-return may only appear once");
                return false;
            }
            ast->operation.extern_op.is_no_return = 1;
        } else if (modifier == "no-alloc" || modifier == "interrupt-safe") {
            if (ast->operation.extern_op.is_no_alloc) {
                PARSE_ERROR_AT(modifier_start, "extern :no-alloc/:interrupt-safe may only appear once");
                return false;
            }
            ast->operation.extern_op.is_no_alloc = 1;
        } else {
            PARSE_ERROR_AT(modifier_start, "unsupported extern declaration modifier '%s'",
                           modifier.c_str());
            return false;
        }

        Token next = tokenizer.nextToken();
        if (next.type == TOKEN_RPAREN) {
            return true;
        }
        if (!is_declaration_modifier_start(next)) {
            PARSE_ERROR_AT(next, "extern declaration modifiers must appear at the end of the form");
            return false;
        }
        modifier_start = next;
    }
}

/**
 * @brief Parses the trailing `:modifier` clauses of an `(extern-var ...)` form.
 *
 * Mirrors parse_extern_modifier_tail() for ESHKOL_EXTERN_VAR_OP nodes.
 * Currently only supports `:extern-symbol <name>` / `:real <name>` to
 * override the external variable's linkage name, at most once, terminated
 * by the form's closing `)`.
 *
 * @param modifier_start The first modifier-start token (':' or `:name`).
 * @return true on success; false and reports a parse error on malformed
 *         or duplicate modifiers.
 */
static bool parse_extern_var_modifier_tail(SchemeTokenizer& tokenizer,
                                           eshkol_ast_t* ast,
                                           Token modifier_start) {
    if (!ast || ast->type != ESHKOL_OP || ast->operation.op != ESHKOL_EXTERN_VAR_OP) {
        PARSE_ERROR_AT(modifier_start, "internal parser error: extern-var modifier target is invalid");
        return false;
    }

    while (true) {
        std::string modifier = declaration_modifier_name(modifier_start, tokenizer);
        if (modifier.empty()) {
            PARSE_ERROR_AT(modifier_start, "extern-var declaration modifier name must follow ':'");
            return false;
        }

        if (modifier == "extern-symbol" || modifier == "real") {
            Token value = tokenizer.nextToken();
            if (value.type != TOKEN_STRING &&
                (value.type != TOKEN_SYMBOL || is_declaration_modifier_start(value))) {
                PARSE_ERROR_AT(value, "extern-var :%s requires a symbol name", modifier.c_str());
                return false;
            }
            if (ast->operation.extern_var_op.real_name) {
                PARSE_ERROR_AT(modifier_start, "extern-var symbol name modifier may only appear once");
                return false;
            }
            ast->operation.extern_var_op.real_name = eshkol_ast_string_copy(value.value);
        } else {
            PARSE_ERROR_AT(modifier_start, "unsupported extern-var declaration modifier '%s'",
                           modifier.c_str());
            return false;
        }

        Token next = tokenizer.nextToken();
        if (next.type == TOKEN_RPAREN) {
            return true;
        }
        if (!is_declaration_modifier_start(next)) {
            PARSE_ERROR_AT(next, "extern-var declaration modifiers must appear at the end of the form");
            return false;
        }
        modifier_start = next;
    }
}

