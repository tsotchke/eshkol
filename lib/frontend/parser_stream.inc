
/**
 * True when a flat #(...) element is a LITERAL whose value cannot be
 * losslessly represented as a tensor's f64 storage: an exact-rational
 * literal (parsed as a `(make-rational num den)` call, SW-153), a
 * bignum-magnitude integer literal (ESHKOL_BIGNUM_LITERAL — an int64 tensor
 * element could at least round-trip through double for small values, but a
 * bignum is exact precisely because it does not fit either), or a
 * non-numeric literal (string/bool/char/symbol — docs/COMPLETE_LANGUAGE_
 * SPECIFICATION.md:461 documents `#(1 "two" #t)` as valid "Mixed types").
 *
 * Deliberately does NOT flag an arbitrary sub-expression (ESHKOL_VAR,
 * ESHKOL_OP other than the make-rational desugar): those are evaluated at
 * run time and the parser cannot know their type, and the gradient special
 * form already relies on exactly this — a synthesized `#(x y z ...)` of
 * variable references (parser.cpp, "gradient" handling above) must keep
 * tensor-promoting. Only a literal the parser can PROVE unsafe forces the
 * vector fallback.
 */
static bool is_tensor_unsafe_literal_element(const eshkol_ast_t& elem) {
    switch (elem.type) {
        case ESHKOL_STRING:
        case ESHKOL_BOOL:
        case ESHKOL_CHAR:
        case ESHKOL_SYMBOL:
        case ESHKOL_BIGNUM_LITERAL:
            return true;
        default:
            break;
    }
    // The `1/2` -> `(make-rational 1 2)` desugar (see the rational-literal
    // branch above): a genuine exact rational, never safe to bit-coerce to
    // a tensor's f64 storage without silently losing exactness (or, before
    // this fix, reinterpreting the heap pointer as raw double bits).
    // The complex-literal desugar (`1+2i` -> `(make-rectangular 1.0 2.0)`)
    // has no f64 slot representation either.
    if (elem.type == ESHKOL_OP && elem.operation.op == ESHKOL_CALL_OP &&
        elem.operation.call_op.func && elem.operation.call_op.func->type == ESHKOL_VAR &&
        elem.operation.call_op.func->variable.id &&
        (strcmp(elem.operation.call_op.func->variable.id, "make-rational") == 0 ||
         strcmp(elem.operation.call_op.func->variable.id, "make-rectangular") == 0)) {
        return true;
    }
    return false;
}

/**
 * Parse the body of a vector literal after the opening #( has been consumed.
 * Handles recursive nesting: #(#(1 2) #(3 4)) → 2D tensor [2,2]
 * Also supports arbitrary depth: #(#(#(1 2) #(3 4)) #(#(5 6) #(7 8))) → 3D tensor [2,2,2]
 *
 * When all elements are sub-tensors with identical shapes, they are flattened
 * into an N+1-dimensional tensor. Otherwise, elements are kept as a 1D vector.
 *
 * A flat literal (no sub-tensor elements at all) additionally stays a real
 * vector — instead of promoting to a tensor — when any element is a literal
 * is_tensor_unsafe_literal_element() flags (SW-153). Nesting composes with
 * this for free: if a NESTED #(...) contains such an element, the recursive
 * call below has already demoted that sub-literal to `(vector ...)`, so it is
 * no longer ESHKOL_TENSOR_OP by the time this level inspects it — the
 * existing any_sub_tensor/sub_shapes_match check just below already demotes
 * THIS level too, the same way it already handles a ragged nest.
 */
static ParserTask<eshkol_ast_t> parse_vector_body(SchemeTokenizer& tokenizer,
                                                  std::vector<eshkol_ast_t> leading) {
    eshkol_ast_t ast = {};
    ast.type = ESHKOL_OP;
    ast.operation.op = ESHKOL_TENSOR_OP;

    // `leading` holds elements a caller has already parsed. A form that is
    // defined as sugar for a vector literal (the separate-scalar point form
    // of `gradient`) continues here, so it builds the SAME node through the
    // SAME rules as a written `#(...)` instead of assembling its own.
    std::vector<eshkol_ast_t> elements = std::move(leading);

    while (true) {
        Token elem_token = tokenizer.nextToken();
        if (elem_token.type == TOKEN_RPAREN) break;
        if (elem_token.type == TOKEN_EOF) {
            PARSE_ERROR_AT(elem_token, "unexpected end of input in vector literal #(...)");
            ast.type = ESHKOL_INVALID;
            co_return ast;
        }

        // Push back the token and use parse_expression to handle ALL expression
        // types uniformly: nested #(...), quoted 'expr, lists, atoms, etc.
        tokenizer.pushBack(elem_token);
        eshkol_ast_t element = (co_await parse_expression(tokenizer));

        if (element.type == ESHKOL_INVALID) {
            ast.type = ESHKOL_INVALID;
            co_return ast;
        }
        elements.push_back(element);
    }

    if (elements.empty()) {
        // Empty vector: #() → 1D tensor with 0 elements
        ast.operation.tensor_op.num_dimensions = 1;
        ast.operation.tensor_op.dimensions = eshkol::frontend::ast_storage_new_array<uint64_t>(1);
        ast.operation.tensor_op.dimensions[0] = 0;
        ast.operation.tensor_op.total_elements = 0;
        ast.operation.tensor_op.elements = nullptr;
        co_return ast;
    }

    // Check if ALL elements are tensor_ops with identical shapes → nested vector flattening
    bool all_sub_tensors = true;
    bool any_sub_tensor = false;
    for (auto& elem : elements) {
        if (elem.type == ESHKOL_OP && elem.operation.op == ESHKOL_TENSOR_OP) {
            any_sub_tensor = true;
        } else {
            all_sub_tensors = false;
        }
    }

    // A nest whose sub-shapes do not all agree cannot be a tensor. Decide that
    // here so both the ragged case (`#(#(1 2) #(3))`) and the mixed case
    // (`#(#(1 2) 3)`) take the same exit as the runtime-built spelling below.
    bool sub_shapes_match = all_sub_tensors;
    if (all_sub_tensors) {
        const uint64_t sub_ndim = elements[0].operation.tensor_op.num_dimensions;
        const uint64_t* sub_dims = elements[0].operation.tensor_op.dimensions;
        for (size_t i = 1; i < elements.size() && sub_shapes_match; i++) {
            if (elements[i].operation.tensor_op.num_dimensions != sub_ndim) {
                sub_shapes_match = false;
                break;
            }
            for (uint64_t d = 0; d < sub_ndim; d++) {
                if (elements[i].operation.tensor_op.dimensions[d] != sub_dims[d]) {
                    sub_shapes_match = false;
                    break;
                }
            }
        }
    }

    // NON-RECTANGULAR NEST: build the value, do not flatten and do not fail the
    // parse.  `#(#(1.0 2.0) #(3.0))` and `#(#(1.0 2.0) 3.0)` describe no tensor,
    // so the only honest answer is the one the runtime already gives the
    // identical runtime-built value: a catchable error naming the mismatch, from
    // eshkol_tensor_from_collection, at the operation that asked for a tensor.
    //
    // This used to raise a *parse* diagnostic and return ESHKOL_INVALID, which
    // was both uncatchable and not fatal: `(tensor-shape #(#(1.0 2.0) #(3.0)))`
    // silently answered `()` and kept running, and binding the literal and then
    // reading it (`(define v #(#(1.0 2.0) #(3.0)))` … `(vector-length v)`)
    // dereferenced the hole the invalid node left behind and SIGSEGVed.
    //
    // Lowering the nest to `(vector <sub-literal> ...)` keeps ONE
    // raggedness check for the whole language — the value-based walker — so the
    // literal and the runtime-built spelling of the same value cannot disagree,
    // and it matches the bytecode VM, which also treats the ragged literal as an
    // ordinary nested vector value and only complains when a tensor is demanded.
    // Rectangular nests are untouched: they keep the compile-time flattening
    // that makes `#(#(1 2) #(3 4))` Eshkol's rank-2 tensor literal.
    if (any_sub_tensor && !sub_shapes_match) {
        co_return make_parser_call_ast("vector", elements,
                                    elements[0].line, elements[0].column);
    }

    if (all_sub_tensors && elements.size() > 0) {
        // Every sub-tensor has the same shape (checked above), so the nest is
        // rectangular and flattens into one higher-rank tensor literal.
        uint64_t sub_ndim = elements[0].operation.tensor_op.num_dimensions;
        uint64_t* sub_dims = elements[0].operation.tensor_op.dimensions;
        uint64_t sub_total = elements[0].operation.tensor_op.total_elements;

        {
            // Flatten into N+1 dimensional tensor
            // #(#(1 2) #(3 4)) with sub_dims=[2] → dims=[2, 2], elements=[1, 2, 3, 4]
            uint64_t outer_count = elements.size();
            uint64_t new_ndim = sub_ndim + 1;
            uint64_t* new_dims = eshkol::frontend::ast_storage_new_array<uint64_t>(new_ndim);
            new_dims[0] = outer_count;
            for (uint64_t d = 0; d < sub_ndim; d++) {
                new_dims[d + 1] = sub_dims[d];
            }

            uint64_t new_total = outer_count * sub_total;
            eshkol_ast_t* new_elements = eshkol::frontend::ast_storage_new_array<eshkol_ast_t>(new_total);

            uint64_t idx = 0;
            for (auto& elem : elements) {
                for (uint64_t i = 0; i < sub_total; i++) {
                    new_elements[idx++] = elem.operation.tensor_op.elements[i];
                }
                // Free the sub-tensor's allocated arrays (they've been flattened)
                eshkol::frontend::ast_storage_release(elem.operation.tensor_op.dimensions);
                eshkol::frontend::ast_storage_release(elem.operation.tensor_op.elements);
            }

            ast.operation.tensor_op.num_dimensions = new_ndim;
            ast.operation.tensor_op.dimensions = new_dims;
            ast.operation.tensor_op.total_elements = new_total;
            ast.operation.tensor_op.elements = new_elements;
            co_return ast;
        }
    }

    // SW-153: a flat literal containing an exact-rational, bignum, or
    // non-numeric element is not a tensor — fall back to a genuine vector
    // that preserves every element exactly, the same exit the ragged/mixed
    // nested case above already takes for the identical reason.
    for (const auto& elem : elements) {
        if (is_tensor_unsafe_literal_element(elem)) {
            co_return make_parser_call_ast("vector", elements,
                                        elements[0].line, elements[0].column);
        }
    }

    // Default: 1D vector of scalar elements
    ast.operation.tensor_op.num_dimensions = 1;
    ast.operation.tensor_op.dimensions = eshkol::frontend::ast_storage_new_array<uint64_t>(1);
    ast.operation.tensor_op.dimensions[0] = elements.size();
    ast.operation.tensor_op.total_elements = elements.size();
    ast.operation.tensor_op.elements = eshkol::frontend::ast_storage_new_array<eshkol_ast_t>(elements.size());
    for (size_t i = 0; i < elements.size(); i++) {
        ast.operation.tensor_op.elements[i] = elements[i];
    }

    co_return ast;
}

/**
 * @brief Top-level recursive-descent dispatcher: reads one token and parses the
 * single datum/expression it begins, delegating to the appropriate specialized
 * parser for its syntactic form.
 *
 * Consumes exactly one token from @p tokenizer via nextToken() and switches on
 * its type: `(` recurses into parse_list() for lists and special forms; `#(`
 * delegates to parse_vector_body() for vector literals (including nested
 * vectors flattened into tensors); `'`, `` ` ``, `,`, and `,@` build
 * ESHKOL_QUOTE_OP / ESHKOL_QUASIQUOTE_OP / ESHKOL_UNQUOTE_OP /
 * ESHKOL_UNQUOTE_SPLICING_OP wrapper nodes around the recursively parsed
 * sub-expression (quote uses parse_quoted_data(), quasiquote uses
 * parse_quasiquoted_data() so list *shape* is preserved for unquote splicing);
 * symbols, strings, numbers, booleans, characters, and keywords are handed to
 * parse_atom(). Before consuming any token it calls check_stack_space() to
 * detect near-exhausted native stack (guards against segfaults from
 * pathologically deep nesting) and, on a stray `)` or EOF, reports an error
 * and returns an invalid node instead of recursing further.
 *
 * @return The parsed eshkol_ast_t for the single datum read; an ESHKOL_INVALID
 * node on a stack-space guard trip, unexpected `)`, EOF, or a parse error
 * propagated from a delegate parser.
 */
static ParserTask<eshkol_ast_t> parse_expression(SchemeTokenizer& tokenizer) {
    // Stack space guard: detect actual remaining stack space using platform APIs.
    // Continuations do not consume nesting-dependent native stack space. Keep
    // the guard for callers that entered the parser with an exhausted stack.
    if (!check_stack_space()) {
        eshkol_error( "stack space exhausted during parsing — expression nesting too deep");
        eshkol_ast_t invalid = {};
        invalid.type = ESHKOL_INVALID;
        co_return invalid;
    }

    Token token = tokenizer.nextToken();
    // Every node born while parsing this expression (atoms, quote and
    // vector shorthands, and anything they desugar into) inherits the
    // expression's own location unless it is stamped with a more precise
    // one. parse_list narrows this to the head token of a list form.
    EshkolAstBirthLocationScope birth_location(token.line, token.column);

    switch (token.type) {
        case TOKEN_LPAREN:
            co_return (co_await parse_list(tokenizer));

        case TOKEN_VECTOR_START: {
            // Handle vector literal: #(element1 element2 ...)
            // Supports nested vectors: #(#(1 2) #(3 4)) → 2D tensor
            trace_parser_dispatch(token.line, token.column,
                                  static_cast<uint32_t>(ESHKOL_TENSOR_OP),
                                  "vector");
            eshkol_ast_t ast = (co_await parse_vector_body(tokenizer));
            stamp_node(ast, token.line, token.column);
            co_return ast;
        }

        case TOKEN_QUOTE: {
            trace_parser_dispatch(token.line, token.column,
                                  static_cast<uint32_t>(ESHKOL_QUOTE_OP),
                                  "quote");
            // Handle quoted expressions - use parse_quoted_data for proper data list handling
            eshkol_ast_t quoted_expr = (co_await parse_quoted_data(tokenizer));
            if (quoted_expr.type == ESHKOL_INVALID) {
                co_return quoted_expr;
            }

            // Create a quote operation
            eshkol_ast_t ast = {};
            ast.type = ESHKOL_OP;
            stamp_node(ast, token.line, token.column);
            ast.operation.op = ESHKOL_QUOTE_OP;
            ast.operation.call_op.func = nullptr;
            ast.operation.call_op.num_vars = 1;
            ast.operation.call_op.variables = eshkol::frontend::ast_storage_new_array<eshkol_ast_t>(1);
            ast.operation.call_op.variables[0] = quoted_expr;
            co_return ast;
        }

        case TOKEN_BACKQUOTE: {
            trace_parser_dispatch(token.line, token.column,
                                  static_cast<uint32_t>(ESHKOL_QUASIQUOTE_OP),
                                  "quasiquote");
            // Handle quasiquoted expressions - `expr becomes (quasiquote expr).
            //
            // Previously this used parse_expression, which parses `(a ,x b)`
            // as a function call whose first atom `a` becomes the callee and
            // the list-shape is lost. That made the codegen side build a
            // (call a ,x b) tree instead of a quoted list, so the comma
            // interpolation quietly produced the wrong output (`(a () b)`).
            // Routing through parse_quasiquoted_data keeps the list as data
            // and emits CALL_OP(list, [...]) with UNQUOTE_OP children that the
            // codegen (codegenQuasiquote) can correctly splice into.
            eshkol_ast_t inner_expr = (co_await parse_quasiquoted_data(tokenizer));
            if (inner_expr.type == ESHKOL_INVALID) {
                co_return inner_expr;
            }

            // Create a quasiquote operation
            eshkol_ast_t ast = {};
            ast.type = ESHKOL_OP;
            stamp_node(ast, token.line, token.column);
            ast.operation.op = ESHKOL_QUASIQUOTE_OP;
            ast.operation.call_op.func = nullptr;
            ast.operation.call_op.num_vars = 1;
            ast.operation.call_op.variables = eshkol::frontend::ast_storage_new_array<eshkol_ast_t>(1);
            ast.operation.call_op.variables[0] = inner_expr;
            co_return ast;
        }

        case TOKEN_COMMA: {
            trace_parser_dispatch(token.line, token.column,
                                  static_cast<uint32_t>(ESHKOL_UNQUOTE_OP),
                                  "unquote");
            // Handle unquote - ,expr becomes (unquote expr)
            eshkol_ast_t inner_expr = (co_await parse_expression(tokenizer));
            if (inner_expr.type == ESHKOL_INVALID) {
                co_return inner_expr;
            }

            // Create an unquote operation
            eshkol_ast_t ast = {};
            ast.type = ESHKOL_OP;
            stamp_node(ast, token.line, token.column);
            ast.operation.op = ESHKOL_UNQUOTE_OP;
            ast.operation.call_op.func = nullptr;
            ast.operation.call_op.num_vars = 1;
            ast.operation.call_op.variables = eshkol::frontend::ast_storage_new_array<eshkol_ast_t>(1);
            ast.operation.call_op.variables[0] = inner_expr;
            co_return ast;
        }

        case TOKEN_COMMA_AT: {
            trace_parser_dispatch(
                token.line, token.column,
                static_cast<uint32_t>(ESHKOL_UNQUOTE_SPLICING_OP),
                "unquote-splicing");
            // Handle unquote-splicing - ,@expr becomes (unquote-splicing expr)
            eshkol_ast_t inner_expr = (co_await parse_expression(tokenizer));
            if (inner_expr.type == ESHKOL_INVALID) {
                co_return inner_expr;
            }

            // Create an unquote-splicing operation
            eshkol_ast_t ast = {};
            ast.type = ESHKOL_OP;
            stamp_node(ast, token.line, token.column);
            ast.operation.op = ESHKOL_UNQUOTE_SPLICING_OP;
            ast.operation.call_op.func = nullptr;
            ast.operation.call_op.num_vars = 1;
            ast.operation.call_op.variables = eshkol::frontend::ast_storage_new_array<eshkol_ast_t>(1);
            ast.operation.call_op.variables[0] = inner_expr;
            co_return ast;
        }

        case TOKEN_SYMBOL:
        case TOKEN_STRING:
        case TOKEN_NUMBER:
        case TOKEN_BOOLEAN:
        case TOKEN_CHAR:
        case TOKEN_KEYWORD:
            co_return (co_await parse_atom(token));

        case TOKEN_RPAREN:
            eshkol_error( "unexpected closing parenthesis");
            co_return {.type = ESHKOL_INVALID};

        case TOKEN_EOF:
        default:
            co_return {.type = ESHKOL_INVALID};
    }
}

/**
 * @brief Public entry point: reads and parses the next complete top-level
 * S-expression from an arbitrary std::istream.
 *
 * Scans @p in_stream character-by-character (not via SchemeTokenizer) to find
 * the boundary of one complete top-level form, tracking string-quote state
 * (`"`) and R7RS 7.1.1 |...| vertical-line-symbol state (`|`) -- both
 * honoring backslash-escaping, by the same odd/even trailing-backslash
 * parity check, since both grammars use `\` as their escape character -- and
 * parenthesis nesting depth, so commas, quotes, bars, and nested parens
 * inside strings, |...| symbols, or character literals (`#\(`, `#\)`,
 * `#\"`, `#\;`, `#\|`) are not mistaken for structural tokens. A `;` inside
 * either a string or a |...| symbol is ordinary content, not a comment
 * starter (R7RS 7.1.1's own example, `\x48;`, ends in one). Line comments
 * (`;`) are stripped from the accumulated text but their terminating newline
 * is preserved so downstream line-number tracking (@c g_stream_line /
 * @c g_stream_column) stays accurate. A bare top-level atom (not inside
 * parens) is read up to the next whitespace/paren/comment; reader-prefix
 * characters (`'`, `` ` ``, `,`, `#`) are treated as part of the following
 * expression rather than standalone atoms. Once a complete form's text is
 * isolated, leading/trailing whitespace is trimmed (advancing the line/column
 * counters for any skipped newlines), a fresh SchemeTokenizer is constructed
 * over just that form, and parse_expression() is invoked to produce the AST.
 * The cumulative @c g_stream_line / @c g_stream_column counters are advanced
 * by the exact text consumed on every call, whether or not a form was found,
 * so repeated calls over the same stream keep accurate source positions for
 * error reporting.
 *
 * @param in_stream Input stream positioned at (or before) the next form; may
 * have leading whitespace/comments.
 * @return The parsed eshkol_ast_t for the next top-level form, or an
 * ESHKOL_INVALID node at end of stream or on a parse error.
 */
namespace eshkol {

SyntaxDatum syntax_read_tape(const void* opaque, uint32_t start) {
    const auto& tape = *static_cast<const std::vector<Token>*>(opaque);
    size_t cursor = start;
    auto next = [&]() -> Token {
        if (cursor < tape.size()) return tape[cursor++];
        Token eof{TOKEN_EOF, "", 0, 0, 0};
        return eof;
    };
    SyntaxDatum datum;
    read_syntax_datum_from(next, next(), datum);
    return datum;
}

static eshkol_ast_t parse_token_tape(std::vector<Token> tokens,
                                     const std::set<std::string>& macro_names,
                                     bool lexical_match = false) {
    std::set<std::string> names = macro_names;
    auto* const previous_names = g_parser_macro_names;
    const char* const previous_source = g_parse_source;
    g_parser_macro_names = &names;
    g_parse_source = NULL;   // positions name the original text, not this replay
    uint32_t fallback_line = eshkol_ast_birth_location.line;
    uint32_t fallback_col = eshkol_ast_birth_location.column;
    for (const auto& t : tokens) {
        if (t.line > 0) {
            fallback_line = t.line;
            fallback_col = t.column;
            break;
        }
    }
    eshkol_ast_t result;
    {
        SchemeTokenizer tokenizer(std::move(tokens));
        SchemeTokenizer::MatchValueScope value_scope(tokenizer, lexical_match);
        result = parse_expression(tokenizer).run();
    }
    stamp_missing_nodes(&result, fallback_line, fallback_col);
    g_parse_source = previous_source;
    g_parser_macro_names = previous_names;
    return result;
}

eshkol_ast_t parse_syntax_datum(const SyntaxDatum& datum,
                                const std::set<std::string>& macro_names,
                                bool lexical_match) {
    std::vector<Token> tokens;
    emit_syntax_tokens(datum, tokens);
    return parse_token_tape(std::move(tokens), macro_names, lexical_match);
}

eshkol_ast_t parse_syntax_tokens(std::vector<SyntaxToken> tokens,
                                 const std::set<std::string>& macro_names) {
    std::vector<Token> tape;
    tape.reserve(tokens.size());
    for (auto& source : tokens) {
        Token token{static_cast<TokenType>(source.token_type), std::move(source.text), 0, 0, 0};
        token.verbatim = source.verbatim;
        tape.push_back(std::move(token));
    }
    tokens.clear();
    tokens.shrink_to_fit();
    return parse_token_tape(std::move(tape), macro_names);
}

} // namespace eshkol

/* The body of eshkol_parse_next_ast_from_stream(); see the wrapper below for
 * the input cap and the allocation boundary that stand in front of it. */
static eshkol_ast_t parse_next_ast_from_stream_body(std::istream &in_stream)
{
    StreamPositionBinding stream_position(in_stream);
    ParserMacroStreamBinding macro_stream(in_stream);
    std::string input;
    bool in_quote = false;
    bool in_bar_symbol = false;  // inside an R7RS 7.1.1 |...| vertical-line symbol
    int bracket_depth = 0;
    bool found_expression = false;
    const size_t source_cap = eshkol_reader_max_source_bytes();

    // Read characters until we have a complete S-expression.
    // Comments are stripped *but their newlines are preserved* so the
    // tokenizer's line counter stays accurate for the post-comment text.
    while (!in_stream.eof()) {
        int c = in_stream.get();
        if (in_stream.eof()) break;

        // The one documented input-size cap, shared by both readers and every
        // entry point: a single form longer than it is refused here, before
        // the tokenizer and the continuation frames it would need. Nesting
        // depth itself has no limit (inc/eshkol/core/reader_limits.h). The cap
        // is read once per form, not per byte, so this costs one comparison
        // against a local on the hot path.
        if (source_cap && input.size() >= source_cap) {
            char cap_message[320];
            (void)eshkol_reader_source_over_cap(input.size() + 1,
                                                cap_message, sizeof(cap_message));
            Token where{TOKEN_EOF, "", 0, g_stream_line, g_stream_column};
            PARSE_ERROR_AT(where, "%s", cap_message);
            return {.type = ESHKOL_INVALID};
        }

        // If the current byte is the payload of a character literal such
        // as #\(, #\), #\", or #\;, it is data, not reader syntax. Not
        // meaningful inside a |...| symbol: a bare '#' or '\' there is
        // ordinary <symbol element> content, and '\' always starts THAT
        // grammar's own escape (handled by the bar toggle below), never a
        // character-literal prefix.
        bool is_char_literal_payload =
            !in_bar_symbol &&
            input.size() >= 2 &&
            input[input.size() - 2] == '#' &&
            input[input.size() - 1] == '\\';

        // Handle comments - skip to end of line, but keep the trailing \n.
        // BUT NOT when ; is part of a #\; character literal, inside a
        // string, or inside a |...| symbol -- R7RS 7.1.1 makes ';' an
        // ordinary <symbol element> (e.g. the ';' terminating the inline
        // hex escape \x48; in |\x48;i|), not a comment starter.
        if (c == ';' && !in_quote && !in_bar_symbol && !is_char_literal_payload) {
            // Consume comment body (up to but not including the \n).
            while (!in_stream.eof()) {
                int cc = in_stream.peek();
                if (cc == EOF || cc == '\n') break;
                in_stream.get();
            }
            // Append a space if we're inside a form so the comment
            // doesn't visually merge two tokens; the trailing \n (if
            // any) will be picked up on the next loop iteration and
            // appended to `input` for accurate line tracking.
            if (bracket_depth == 0 && !input.empty()) {
                input += ' ';
            }
            continue;
        }

        // Track quotes - a quote is escaped only if preceded by ODD number of
        // backslashes. Not meaningful inside a |...| symbol, where '"' is
        // ordinary <symbol element> content rather than a string delimiter.
        if (c == '"' && !is_char_literal_payload && !in_bar_symbol) {
            size_t backslash_count = 0;
            for (size_t i = input.size(); i > 0 && input[i-1] == '\\'; i--) {
                backslash_count++;
            }
            if (backslash_count % 2 == 0) {
                in_quote = !in_quote;
            }
        }

        // Track |...| vertical-line symbols (R7RS 7.1.1) the same way a
        // string's quotes are tracked: a bar toggles bar-symbol mode unless
        // it is itself escaped (odd trailing backslash count) -- the same
        // parity check that isolates a string's \" from \\" isolates a
        // symbol's \| from \\| here, since both grammars use '\' as their
        // escape character. Not meaningful inside a string, where '|' is
        // ordinary <string element> content, not a symbol delimiter.
        bool bar_closed = false;
        if (c == '|' && !is_char_literal_payload && !in_quote) {
            size_t backslash_count = 0;
            for (size_t i = input.size(); i > 0 && input[i-1] == '\\'; i--) {
                backslash_count++;
            }
            if (backslash_count % 2 == 0) {
                in_bar_symbol = !in_bar_symbol;
                bar_closed = !in_bar_symbol;
            }
        }

        input += static_cast<char>(c);

        // Track parentheses depth (only outside quotes and |...| symbols --
        // '(' ')' ';' '"' are all ordinary <symbol element> content between
        // the bars, so none of them are structural while in_bar_symbol).
        if (!in_quote && !in_bar_symbol && !is_char_literal_payload) {
            if (c == '(') {
                bracket_depth++;
                found_expression = true;
            } else if (c == ')') {
                bracket_depth--;
                if (bracket_depth == 0 && found_expression) {
                    break; // Complete expression found
                }
            } else if (bar_closed && bracket_depth == 0) {
                // A bare top-level |...| symbol (no enclosing parens, e.g.
                // a lone '|weird sym| or the |weird sym| a reader-prefix
                // deferred into) just closed -- that IS the complete form.
                found_expression = true;
                break;
            } else if (!std::isspace((unsigned char)c) && bracket_depth == 0) {
                // Reader prefix chars (' ` , #) modify the next expression —
                // don't treat them as standalone atoms, continue to read what follows.
                if (c == '\'' || c == '`' || c == ',' || c == '#') {
                    found_expression = true;
                    continue;
                }
                // Found atom at top level - read until whitespace or special
                // char. '|' stops it too: a bare identifier can never
                // legally contain one (R7RS 7.1.1 reserves it), so it marks
                // the boundary before a following |...| symbol.
                while (!in_stream.eof()) {
                    int next_c = in_stream.peek();
                    if (next_c == EOF || next_c == std::char_traits<char>::eof()) {
                        break;
                    }
                    if (std::isspace(static_cast<unsigned char>(next_c)) ||
                        next_c == '(' || next_c == ')' || next_c == ';' ||
                        next_c == '|') {
                        break;
                    }
                    c = in_stream.get();
                    if (c == '"') in_quote = !in_quote;
                    input += static_cast<char>(c);
                }
                found_expression = true;
                break;
            }
        }
    }

    // Account for any trailing leftover bytes in `input` after the form
    // closes (we never have any with the loop above), and update the file
    // line/column counters from whatever we just consumed.

    if (!input.empty() && found_expression) {
        // Skip leading whitespace, but advance the line counter for any
        // newlines we drop so the tokenizer starts at the form's actual
        // file line.
        size_t skip = 0;
        uint32_t form_line = g_stream_line;
        uint32_t form_column = g_stream_column;
        while (skip < input.size()) {
            char c = input[skip];
            if (c == '\n') {
                form_line++;
                form_column = 1;
                skip++;
            } else if (c == ' ' || c == '\t' || c == '\r') {
                form_column++;
                skip++;
            } else {
                break;
            }
        }

        // Trim trailing whitespace too; doesn't affect line tracking
        // since the tokenizer already saw the whole form.
        size_t end = input.find_last_not_of(" \t\n\r");
        if (skip <= end) {
            std::string form_text = input.substr(skip, end - skip + 1);

            g_parse_source = form_text.c_str();
            SchemeTokenizer tokenizer(form_text, form_line, form_column);
            eshkol_ast_t result;
            {
                eshkol::ToplevelFormParseScope toplevel;
                result = parse_expression(tokenizer).run();
                if (result.type != ESHKOL_INVALID) tokenizer.commitFormLibraries();
            }
            g_parse_source = NULL;

            /* Stamp the form's originating FILE. This is the one choke point
             * every top-level form passes through, and a form cannot span two
             * files, so stamping here (rather than at each of the ~40 places
             * that assign `line`) gives complete provenance with no chance of a
             * missed site. Inner nodes stay 0 and inherit this form's file. */
            result.source_file_id = g_parse_filename_id;
            stamp_missing_nodes(&result, form_line, form_column);

            /* Close the form's span. This is the one place in the frontend
             * that knows where a construct ENDS: the tokenizer reports where
             * each token begins, and only the stream reader, which found this
             * form's closing delimiter to cut `form_text` in the first place,
             * has both halves. Recording it here turns the top-level form's
             * entry from a point into a range, which is what a caret that
             * underlines a whole form needs — and is measured separately from
             * "has a location" by the Stage-1 gate, so an extent is never
             * inferred where none was taken. Inner nodes are points until the
             * lossless token stream of ADR-0008 M0 gives every node one. */
            {
                uint32_t end_line = form_line;
                uint32_t end_column = form_column;
                /* Walk PAST each character in [skip, end) so the counters land
                 * on the position of `input[end]` — the form's last character,
                 * which is what the span's end names. */
                for (size_t i = skip; i < end && i < input.size(); ++i) {
                    if (input[i] == '\n') {
                        end_line++;
                        end_column = 1;
                    } else {
                        end_column++;
                    }
                }
                eshkol_node_span_set_extent(result.node_id, end_line, end_column);
            }

            if (result.type == ESHKOL_OP && parser_language_coverage_enabled()) {
                eshkol_language_coverage_accept(
                    g_parse_filename.c_str(),
                    result.line,
                    result.column,
                    static_cast<uint32_t>(result.operation.op));
            }

            // Advance the cumulative counter by the full input we
            // consumed (including leading skip and trailing junk), so the
            // next form starts on the right line/column.
            for (char c : input) {
                if (c == '\n') {
                    g_stream_line++;
                    g_stream_column = 1;
                } else {
                    g_stream_column++;
                }
            }

            return result;
        }
    }

    // Even if no expression was found, advance the counter by whatever
    // we read so a follow-up call doesn't rewind to the file start.
    for (char c : input) {
        if (c == '\n') {
            g_stream_line++;
            g_stream_column = 1;
        } else {
            g_stream_column++;
        }
    }

    return {.type = ESHKOL_INVALID};
}

/**
 * @brief Reads the next top-level form from @p in_stream and returns its AST.
 *
 * This is the one choke point every top-level form passes through on the
 * native front end — the file compiler, the REPL, the server and the
 * WebAssembly build all arrive here — so it is where running out of memory
 * while reading becomes an ordinary diagnostic. Nesting is carried on
 * continuation frames, which are heap allocated, so a deeply nested form
 * exhausts memory rather than the stack; that exhaustion is reported with the
 * form's position and the caller sees a refused form, exactly as it would for
 * a syntax error. The process is never ended by it.
 */
eshkol_ast_t eshkol_parse_next_ast_from_stream(std::istream &in_stream)
{
    try {
        return parse_next_ast_from_stream_body(in_stream);
    } catch (const std::bad_alloc&) {
        g_parse_source = NULL;
        Token where{TOKEN_EOF, "", 0, g_stream_line, g_stream_column};
        PARSE_ERROR_AT(where,
                       "out of memory reading this form; its nesting or size "
                       "needs more memory than this process has (reading has "
                       "no depth limit, and the input cap is configurable with "
                       "ESHKOL_MAX_SOURCE_BYTES or --max-source-bytes=N)");
        return {.type = ESHKOL_INVALID};
    }
}

/**
 * @brief Resets the cumulative stream line/column counters (@c g_stream_line,
 * @c g_stream_column) used by eshkol_parse_next_ast_from_stream() for error
 * reporting.
 *
 * The next stream parsed starts at line 1, column 1. A stream that was never
 * parsed already starts there, and each stream keeps its own position, so
 * this is needed only to restart a stream that has already been read from.
 */
extern "C" void eshkol_reset_parse_line_counter(void) {
    g_stream_line = 1;
    g_stream_column = 1;
    g_stream_reset_pending = true;
}

/* Interned source-file table backing eshkol_ast_t::source_file_id.
 *
 * Two columns per entry, because a compiler does two different things with a
 * path (ADR-0021): it READS the file by its host path, and it RECORDS where
 * code came from. Recording an absolute host path carries the build machine's
 * directory layout into diagnostics and into the string constants the backend
 * embeds in shipped objects and WebAssembly modules, and makes those artifacts
 * differ between two builds of the same source. So `display` -- computed once,
 * by the one normalizer in inc/eshkol/frontend/source_paths.h -- is what every
 * recording site uses, and `host` is kept only so the diagnostic printer can
 * open the file to render a caret line.
 *
 * A deque of entries (never reallocates its elements) plus a name->id map. Ids
 * are 1-based so 0 stays the "unknown" sentinel, and the table is process-
 * lifetime so an id stamped during parsing resolves correctly at codegen time,
 * long after the loader's own path string has died. */
struct SourceFileEntry {
    std::string display;
    std::string host;
};
static std::mutex g_source_file_table_mutex;
static std::deque<SourceFileEntry>& source_file_table() {
    static std::deque<SourceFileEntry> table;
    return table;
}
static std::unordered_map<std::string, uint32_t>& source_file_ids() {
    static std::unordered_map<std::string, uint32_t> ids;
    return ids;
}

extern "C" uint32_t eshkol_intern_source_file(const char* path) {
    if (!path || !*path) return 0;
    /* Key on the path as given: two different files may normalize to the same
     * display spelling, and they must stay two ids. */
    const char* display = eshkol_source_path_display(path);
    std::lock_guard<std::mutex> lock(g_source_file_table_mutex);
    auto& ids = source_file_ids();
    auto it = ids.find(path);
    if (it != ids.end()) return it->second;
    auto& table = source_file_table();
    table.push_back(SourceFileEntry{display ? display : path, path});
    uint32_t id = (uint32_t)table.size();  // 1-based
    ids.emplace(path, id);
    return id;
}

extern "C" const char* eshkol_source_file_name(uint32_t id) {
    if (id == 0) return NULL;
    std::lock_guard<std::mutex> lock(g_source_file_table_mutex);
    auto& table = source_file_table();
    if (id > table.size()) return NULL;  // unset/garbage id reads as unknown
    return table[id - 1].display.c_str();
}

extern "C" const char* eshkol_source_file_host_path(uint32_t id) {
    if (id == 0) return NULL;
    std::lock_guard<std::mutex> lock(g_source_file_table_mutex);
    auto& table = source_file_table();
    if (id > table.size()) return NULL;
    return table[id - 1].host.c_str();
}

extern "C" void eshkol_set_parse_source_context(const char* source_name) {
    /* The parse context is a RECORDING site: it is what diagnostics print and
     * what the backend inherits as its ambient location. */
    const char* named = (source_name && *source_name) ? source_name : "<unknown>";
    g_parse_filename_id = eshkol_intern_source_file(named);
    const char* display = eshkol_source_file_name(g_parse_filename_id);
    g_parse_filename = display ? display : named;
}

extern "C" const char* eshkol_get_parse_source_context(void) {
    return g_parse_filename.c_str();
}

extern "C" void eshkol_reset_parse_errors(void) {
    g_parse_had_error = false;
}

extern "C" int eshkol_parse_had_error(void) {
    return g_parse_had_error ? 1 : 0;
}

/**
 * @brief Public entry point: reads and parses the next top-level S-expression
 * from a file stream.
 *
 * Thin wrapper that forwards @p in_file to
 * eshkol_parse_next_ast_from_stream() (an std::ifstream is-a std::istream),
 * kept for source/binary backwards compatibility with callers that pass an
 * ifstream specifically.
 *
 * @param in_file Open input file stream positioned at (or before) the next
 * form.
 * @return The parsed eshkol_ast_t for the next top-level form, or an
 * ESHKOL_INVALID node at end of file or on a parse error.
 */
eshkol_ast_t eshkol_parse_next_ast(std::ifstream &in_file)
{
    return eshkol_parse_next_ast_from_stream(in_file);
}

namespace eshkol::frontend {
eshkol_ast_t parse_generated_differentiation(const std::string& source, DifferentiationOrigin location) {
    struct ContextGuard {
        uint32_t file_id = g_parse_filename_id;
        bool compiler_runtime = g_parse_compiler_runtime;
        decltype(g_parser_macro_names) macro_names = g_parser_macro_names;
        ~ContextGuard() {
            g_parse_filename_id = file_id;
            g_parse_compiler_runtime = compiler_runtime;
            g_parser_macro_names = macro_names;
        }
    } guard;
    g_parse_compiler_runtime = true;
    // The emitted wrapper is already core syntax. Ambient user macro names
    // must not turn a private helper or primitive into a macro-use placeholder.
    g_parser_macro_names = nullptr;
    if (location.file_id) g_parse_filename_id = location.file_id;
    EshkolAstBirthLocationScope birth(location.line, location.column);
    SchemeTokenizer generated(source, location.line, location.column);
    eshkol_ast_t result = parse_expression(generated).run();
    if (generated.nextToken().type != TOKEN_EOF) result.type = ESHKOL_INVALID;
    return result;
}
}
