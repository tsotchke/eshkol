/*
 * Copyright (C) tsotchke
 *
 * SPDX-License-Identifier: MIT
 *
 * Out-of-line lexer methods for SchemeTokenizer (extracted from parser.cpp).
 */
#include "parser_internal.h"
#include <eshkol/core/number_syntax.h>
#include <eshkol/core/reader_limits.h>
#include <eshkol/core/string_escape.h>
#include <eshkol/core/symbol_syntax.h>
#include <eshkol/core/unicode.h>
#include <eshkol/frontend/syntax_color.h>

#include <algorithm>
#include <cctype>
#include <cstdint>
#include <string>
#include <vector>

Token SchemeTokenizer::lexToken() {
        skipWhitespace();

        if (pos >= length) {
            return {TOKEN_EOF, "", pos, line_, column_};
        }

        // Save current location for the token
        uint32_t tok_line = line_;
        uint32_t tok_col = column_;

        char ch = input[pos];

        switch (ch) {
            case '(':
                pos++;
                column_++;
                return {TOKEN_LPAREN, "(", pos - 1, tok_line, tok_col};
            case ')':
                pos++;
                column_++;
                return {TOKEN_RPAREN, ")", pos - 1, tok_line, tok_col};
            case '\'':
                pos++;
                column_++;
                return {TOKEN_QUOTE, "'", pos - 1, tok_line, tok_col};
            case '`':
                pos++;
                column_++;
                return {TOKEN_BACKQUOTE, "`", pos - 1, tok_line, tok_col};
            case ',':
                pos++;
                column_++;
                // Check for ,@ (unquote-splicing)
                if (pos < length && input[pos] == '@') {
                    pos++;
                    column_++;
                    return {TOKEN_COMMA_AT, ",@", pos - 2, tok_line, tok_col};
                }
                return {TOKEN_COMMA, ",", pos - 1, tok_line, tok_col};
            case ':': {
                // Two distinct uses of ':' in Eshkol source:
                //   - As a stand-alone token between an identifier and a
                //     type expression: `(lambda (x : int) ...)`. Always
                //     surrounded by whitespace.
                //   - As the prefix of a keyword/self-quoting symbol used
                //     in record-style alists: `(cons ':key 1)` or
                //     `(list :name "x" :age 42)`. Same shape that Racket
                //     spells `#:foo`.
                // Disambiguate by peeking the next byte: if it begins an
                // identifier (anything that isn't whitespace, paren,
                // quote, double-quote or another colon), consume the
                // entire run as one TOKEN_SYMBOL whose first char is `:`.
                // The downstream parser/codegen treats `:foo` as just
                // another identifier — it interns to a unique symbol that
                // (eq?) and (equal?) work over, exactly like #:foo does
                // for the existing keyword path. (Noesis residual audit
                // v3 BUG A.)
                if (pos + 1 < length) {
                    char next = input[pos + 1];
                    bool is_terminator =
                        std::isspace((unsigned char)next) ||
                        next == '(' || next == ')' ||
                        next == '\'' || next == '"' ||
                        next == ':' || next == ',' ||
                        next == ';';
                    if (!is_terminator) {
                        // Read `:foo…` as a single symbol. Manually consume
                        // the leading ':' then defer to the same predicate
                        // readSymbol uses (stop at whitespace / paren /
                        // quote / colon).
                        size_t start = pos;
                        std::string value;
                        value += input[pos++];
                        column_++;
                        while (pos < length && !std::isspace((unsigned char)input[pos]) &&
                               input[pos] != '(' && input[pos] != ')' &&
                               input[pos] != '\'' && input[pos] != '"' &&
                               input[pos] != ':') {
                            value += input[pos++];
                            column_++;
                        }
                        return {TOKEN_SYMBOL, value, start, tok_line, tok_col};
                    }
                }
                pos++;
                column_++;
                return {TOKEN_COLON, ":", pos - 1, tok_line, tok_col};
            }
            case '"':
                return readString();
            case '|':
                // R7RS 7.1.1 production 2:
                //   <identifier> -> <vertical line> <symbol element>* <vertical line>
                // One token, whatever it contains — spaces, escapes, the lot.
                return readVerticalLineSymbol();
            default:
                // R7RS 7.1.1: a delimited token is a number exactly when the
                // shared number-syntax recognizer says so (1+2i, +i, 1@2, .5,
                // 1/3, -inf.0, ...), whatever character it starts with.
                if (std::isdigit((unsigned char)ch) || ch == '+' || ch == '-' || ch == '.') {
                    Token num;
                    if (tryReadNumberToken(pos, tok_line, tok_col, &num)) return num;
                }
                // A standalone `->` is the function-type separator.  Symbols
                // may legitimately begin with the same characters (`->foo`),
                // so require a token boundary after the arrow instead of
                // splitting every such symbol into TOKEN_ARROW + TOKEN_SYMBOL.
                if (ch == '-' && pos + 1 < length && input[pos + 1] == '>' &&
                    (pos + 2 == length ||
                     std::isspace((unsigned char)input[pos + 2]) ||
                     input[pos + 2] == '(' || input[pos + 2] == ')' ||
                     input[pos + 2] == '\'' || input[pos + 2] == '"')) {
                    pos += 2;
                    column_ += 2;
                    return {TOKEN_ARROW, "->", pos - 2, tok_line, tok_col};
                }
                if (std::isdigit((unsigned char)ch) || (ch == '-' && pos + 1 < length && std::isdigit((unsigned char)input[pos + 1]))) {
                    return readNumber();
                } else if (ch == '#') {
                    return readBoolean();
                } else if ((ch == '+' || ch == '-') && pos + 4 < length &&
                           (input.substr(pos + 1, 4) == "inf." || input.substr(pos + 1, 4) == "nan.")) {
                    // R7RS special float literals: +inf.0, -inf.0, +nan.0, -nan.0
                    size_t start_pos = pos;
                    std::string value;
                    while (pos < length && !std::isspace((unsigned char)input[pos]) &&
                           input[pos] != '(' && input[pos] != ')' &&
                           input[pos] != '\'' && input[pos] != '"') {
                        value += input[pos++];
                        column_++;
                    }
                    if (value == "+inf.0" || value == "-inf.0" ||
                        value == "+nan.0" || value == "-nan.0") {
                        return {TOKEN_NUMBER, value, start_pos, tok_line, tok_col};
                    }
                    // Not a special literal, treat as symbol
                    pos = start_pos;
                    column_ = tok_col;
                    return readSymbol();
                } else {
                    return readSymbol();
                }
        }
    }
    
    // A number token ends where an identifier would: at whitespace, a
    // parenthesis, a string or comment start, or a quotation character.
bool SchemeTokenizer::isNumberTokenDelimiter(char c) {
        return std::isspace((unsigned char)c) || c == '(' || c == ')' || c == '[' ||
               c == ']' || c == '{' || c == '}' || c == '"' || c == ';' ||
               c == '\'' || c == '`' || c == ',' || c == '|';
    }

    // Read the delimited token at `at` as a TOKEN_NUMBER when it is R7RS
    // number syntax (inc/eshkol/core/number_syntax.h); leave the position
    // untouched and return false otherwise. An exact integer is handed on as
    // its decimal digits (`#xFF` -> "255"), the spelling the integer-only
    // consumers of TOKEN_NUMBER (declaration modifiers, sizes) read; every
    // other number keeps its source spelling for parse_atom.
bool SchemeTokenizer::tryReadNumberToken(size_t at, uint32_t tok_line, uint32_t tok_col, Token* out) {
        size_t end = at;
        while (end < length && !isNumberTokenDelimiter(input[end])) end++;
        if (end == at) return false;
        eshkol_numsyn_t syn;
        eshkol_numsyn_status_t st =
            eshkol_number_syntax_parse(input.data() + at, end - at, 10, &syn);
        if (st == ESHKOL_NUMSYN_NOT_A_NUMBER) return false;
        std::string value = input.substr(at, end - at);
        if (st == ESHKOL_NUMSYN_OK) {
            if (syn.form == ESHKOL_NUMSYN_REAL && syn.part[0].kind == ESHKOL_NUMSYN_INTEGER)
                value = syn.part[0].text;
            eshkol_number_syntax_free(&syn);
        }
        column_ += static_cast<uint32_t>(end - at);
        pos = end;
        *out = {TOKEN_NUMBER, value, at, tok_line, tok_col};
        return true;
    }

void SchemeTokenizer::skipWhitespace() {
        while (pos < length) {
            // Skip whitespace
            if (std::isspace((unsigned char)input[pos])) {
                if (input[pos] == '\n') {
                    line_++;
                    pos++;
                    line_start_ = pos;
                } else {
                    pos++;
                }
                continue;
            }
            // Skip comments (from ; to end of line)
            if (input[pos] == ';') {
                while (pos < length && input[pos] != '\n') {
                    pos++;
                }
                continue;
            }
            // Not whitespace or comment, stop
            break;
        }
        // Update column after whitespace.
        // line_start_ may not be a meaningful base when the tokenizer starts
        // mid-line (e.g. caller hands us a slice with start_column != 1) and
        // we haven't yet seen a newline that resets line_start_. In that
        // case, derive column from the original column_ + how many chars
        // we've consumed on the same line.
        column_ = static_cast<uint32_t>(pos - line_start_ + 1);
    }
    
Token SchemeTokenizer::readString() {
        size_t start = pos;
        uint32_t tok_line = line_;
        uint32_t tok_col = column_;
        pos++; // skip opening quote
        column_++;
        std::string value;

        std::vector<eshkol::InterpolationSpan> interpolations;

        // Append a Unicode codepoint as UTF-8 to value.
        auto append_utf8 = [&value](uint32_t cp) {
            if (cp < 0x80) {
                value += static_cast<char>(cp);
            } else if (cp < 0x800) {
                value += static_cast<char>(0xC0 | (cp >> 6));
                value += static_cast<char>(0x80 | (cp & 0x3F));
            } else if (cp < 0x10000) {
                value += static_cast<char>(0xE0 | (cp >> 12));
                value += static_cast<char>(0x80 | ((cp >> 6) & 0x3F));
                value += static_cast<char>(0x80 | (cp & 0x3F));
            } else if (cp <= 0x10FFFF) {
                value += static_cast<char>(0xF0 | (cp >> 18));
                value += static_cast<char>(0x80 | ((cp >> 12) & 0x3F));
                value += static_cast<char>(0x80 | ((cp >> 6) & 0x3F));
                value += static_cast<char>(0x80 | (cp & 0x3F));
            }
            // codepoints > 0x10FFFF are silently dropped (out of Unicode range).
        };

        auto hex_digit = [](char c) -> int {
            if (c >= '0' && c <= '9') return c - '0';
            if (c >= 'a' && c <= 'f') return 10 + (c - 'a');
            if (c >= 'A' && c <= 'F') return 10 + (c - 'A');
            return -1;
        };

        while (pos < length && input[pos] != '"') {
            if (input[pos] == '\\') {
                size_t escape_start = pos;
                unsigned char decoded[4] = {0, 0, 0, 0};
                size_t decoded_len = 0;
                size_t consumed = 0;
                int status = eshkol_decode_string_escape(
                    reinterpret_cast<const unsigned char*>(input.data() + pos),
                    length - pos, decoded, &decoded_len, &consumed);
                if (status != ESHKOL_STRING_ESCAPE_OK) {
                    Token escape_token{TOKEN_STRING, value, start, tok_line, tok_col};
                    PARSE_ERROR_AT(escape_token, status == ESHKOL_STRING_ESCAPE_INCOMPLETE
                                   ? "incomplete string escape"
                                   : "malformed string escape");
                    return escape_token;
                }
                value.append(reinterpret_cast<const char*>(decoded), decoded_len);
                bool saw_newline = false;
                for (size_t raw = escape_start; raw < escape_start + consumed; raw++) {
                    if (input[raw] == '\n') {
                        line_++;
                        line_start_ = raw + 1;
                        saw_newline = true;
                    } else if (input[raw] == '\r' &&
                               (raw + 1 >= escape_start + consumed || input[raw + 1] != '\n')) {
                        line_++;
                        line_start_ = raw + 1;
                        saw_newline = true;
                    }
                }
                pos += consumed;
                column_ = saw_newline
                    ? static_cast<uint32_t>(pos - line_start_ + 1)
                    : column_ + static_cast<uint32_t>(consumed);
                continue;
            }
            /* Escape decoding is handled by the shared decoder above. */
            if (false && input[pos] == '\\' && pos + 1 < length) {
                pos++;
                column_++;
                char esc = input[pos];
                switch (esc) {
                    case 'n': value += '\n'; break;
                    case 't': value += '\t'; break;
                    case 'r': value += '\r'; break;
                    case 'a': value += '\a'; break;
                    case 'b': value += '\b'; break;
                    case '\\': value += '\\'; break;
                    case '"': value += '"'; break;
                    case '|': value += '|'; break;
                    case '0': value += '\0'; break;
                    case 'x': {
                        // R7RS \xHEX; — variable-length hex codepoint terminated by ';'.
                        // Read up to 8 hex digits, require trailing ';'. On
                        // malformed input fall back to literal 'x' so we don't
                        // swallow user characters silently.
                        size_t scan = pos + 1;
                        uint32_t cp = 0;
                        size_t digits = 0;
                        while (scan < length && digits < 8) {
                            int d = hex_digit(input[scan]);
                            if (d < 0) break;
                            cp = (cp << 4) | static_cast<uint32_t>(d);
                            scan++;
                            digits++;
                        }
                        if (digits > 0 && scan < length && input[scan] == ';') {
                            append_utf8(cp);
                            // Advance past hex digits + ';'. Outer pos++ at the
                            // bottom of the loop advances past the ';'.
                            size_t consumed = (scan - pos);  // 'x' is at pos
                            pos += consumed;
                            column_ += static_cast<uint32_t>(consumed);
                        } else {
                            // Malformed \x escape — keep as literal 'x'.
                            value += 'x';
                        }
                        break;
                    }
                    case 'u': {
                        // Non-R7RS but commonly requested: \uNNNN exactly 4 hex digits
                        // (unterminated). Useful for JSON/JS interop.
                        if (pos + 4 < length) {
                            uint32_t cp = 0;
                            bool ok = true;
                            for (int i = 1; i <= 4; i++) {
                                int d = hex_digit(input[pos + i]);
                                if (d < 0) { ok = false; break; }
                                cp = (cp << 4) | static_cast<uint32_t>(d);
                            }
                            if (ok) {
                                append_utf8(cp);
                                pos += 4;
                                column_ += 4;
                            } else {
                                value += 'u';
                            }
                        } else {
                            value += 'u';
                        }
                        break;
                    }
                    case ' ': case '\t': case '\n': case '\r': {
                        // Line continuation: \<intraline whitespace>*<newline><intraline whitespace>*
                        // Skip intraline whitespace, then exactly one newline, then more
                        // whitespace. If no newline appears, treat as literal whitespace
                        // (preserve backwards-compat for `\<space>` users — though R7RS
                        // would reject this). Track line_/line_start_ when consuming \n.
                        size_t scan = pos;
                        while (scan < length && (input[scan] == ' ' || input[scan] == '\t')) scan++;
                        if (scan < length && (input[scan] == '\n' || input[scan] == '\r')) {
                            // Consume CRLF/CR/LF as one line terminator.
                            if (input[scan] == '\r' && scan + 1 < length && input[scan + 1] == '\n') {
                                scan += 2;
                            } else {
                                scan += 1;
                            }
                            line_++;
                            line_start_ = scan;
                            while (scan < length && (input[scan] == ' ' || input[scan] == '\t')) scan++;
                            // Advance pos to one before scan; outer pos++ moves past it.
                            size_t consumed = scan - pos - 1;
                            pos += consumed;
                            column_ = static_cast<uint32_t>(pos - line_start_ + 1);
                        } else {
                            // Just a literal whitespace after backslash.
                            value += esc;
                        }
                        break;
                    }
                    default: value += esc; break;
                }
            } else if (input[pos] == '~' &&
                       pos + 2 < length &&
                       input[pos + 1] == '~' &&
                       input[pos + 2] == '{') {
                // `~~{` is a literal `~{`, so users can write the
                // interpolation opener without starting an interpolation.
                value += "~{";
                pos += 3;
                column_ += 3;
                continue;
            } else if (input[pos] == '~' &&
                       pos + 1 < length &&
                       input[pos + 1] == '{') {
                Token marker{TOKEN_STRING, "~{", pos, line_, column_};
                pos += 2;
                column_ += 2;

                std::string expr_source;
                bool in_expr_string = false;
                bool escaped = false;
                bool closed = false;

                auto track_expr_char = [&](char ch) {
                    if (in_expr_string) {
                        if (escaped) {
                            escaped = false;
                        } else if (ch == '\\') {
                            escaped = true;
                        } else if (ch == '"') {
                            in_expr_string = false;
                        }
                    } else if (ch == '"') {
                        in_expr_string = true;
                    }
                };

                while (pos < length) {
                    char c = input[pos];
                    if (!in_expr_string && c == '}') {
                        closed = true;
                        break;
                    }

                    size_t consumed = 1;
                    char tracked = c;
                    if (c == '\\' && pos + 1 < length) {
                        char esc = input[pos + 1];
                        consumed = 2;
                        switch (esc) {
                            case 'n': tracked = '\n'; break;
                            case 't': tracked = '\t'; break;
                            case 'r': tracked = '\r'; break;
                            case '\\': tracked = '\\'; break;
                            case '"': tracked = '"'; break;
                            default: tracked = esc; break;
                        }
                    }
                    expr_source += tracked;
                    track_expr_char(tracked);

                    for (size_t j = 0; j < consumed; j++) {
                        char raw = input[pos++];
                        if (raw == '\n') {
                            line_++;
                            line_start_ = pos;
                            column_ = 1;
                        } else {
                            column_++;
                        }
                    }
                }

                if (!closed) {
                    PARSE_ERROR_AT(marker, "unterminated string interpolation");
                    return {TOKEN_STRING, value, start, tok_line, tok_col};
                }

                const size_t begin = value.size();
                value += "~{";
                value += expr_source;
                value += '}';
                interpolations.push_back({begin, value.size()});

                pos++; // skip closing interpolation brace
                column_++;
                continue;
            } else if (input[pos] == '\n') {
                value += input[pos];
                line_++;
                line_start_ = pos + 1;
            } else {
                value += input[pos];
            }
            pos++;
            column_ = static_cast<uint32_t>(pos - line_start_ + 1);
        }

        if (pos < length) {
            pos++; // skip closing quote
            column_++;
        }
        Token token{TOKEN_STRING, std::move(value), start, tok_line, tok_col};
        token.interpolations = std::move(interpolations);
        return token;
    }
    
Token SchemeTokenizer::readNumber() {
        size_t start = pos;
        uint32_t tok_line = line_;
        uint32_t tok_col = column_;
        std::string value;

        if (input[pos] == '-') {
            value += input[pos++];
            column_++;
        }

        // Read integer or decimal part
        while (pos < length && (std::isdigit((unsigned char)input[pos]) || input[pos] == '.')) {
            value += input[pos++];
            column_++;
        }

        // Handle rational literals (e.g., 1/3, 22/7)
        // Only if we haven't seen a decimal point and next char is '/'
        if (pos < length && input[pos] == '/' &&
            value.find('.') == std::string::npos &&
            pos + 1 < length && std::isdigit((unsigned char)input[pos + 1])) {
            value += input[pos++]; // consume '/'
            column_++;
            while (pos < length && std::isdigit((unsigned char)input[pos])) {
                value += input[pos++];
                column_++;
            }
            return {TOKEN_NUMBER, value, start, tok_line, tok_col};
        }

        // Handle scientific notation (e.g., 1e-7, 2.5E+10, 3e4)
        if (pos < length && (input[pos] == 'e' || input[pos] == 'E')) {
            value += input[pos++];
            column_++;
            // Handle optional sign after 'e'
            if (pos < length && (input[pos] == '+' || input[pos] == '-')) {
                value += input[pos++];
                column_++;
            }
            // Read exponent digits
            while (pos < length && std::isdigit((unsigned char)input[pos])) {
                value += input[pos++];
                column_++;
            }

            // Check for extreme exponent values that may cause overflow/underflow
            {
                size_t e_pos = value.find_last_of("eE");
                if (e_pos != std::string::npos) {
                    std::string exp_str = value.substr(e_pos + 1);
                    try {
                        long exponent = std::stol(exp_str);
                        if (exponent > 400 || exponent < -400) {
                            eshkol_warn("extreme exponent %ld in number literal '%s' (may lose precision or overflow)",
                                       exponent, value.c_str());
                        }
                    } catch (...) {
                        // stol failed — exponent too large to even parse as long
                        eshkol_warn("unparseable exponent in number literal '%s'", value.c_str());
                    }
                }
            }
        }

        return {TOKEN_NUMBER, value, start, tok_line, tok_col};
    }
    
Token SchemeTokenizer::readBoolean() {
        size_t start = pos;
        uint32_t tok_line = line_;
        uint32_t tok_col = column_;
        pos++; // skip #
        column_++;

        // Check for vector literal: #(
        if (pos < length && input[pos] == '(') {
            pos++;  // skip (
            column_++;
            return {TOKEN_VECTOR_START, "#(", start, tok_line, tok_col};
        }

        if (pos < length && (input[pos] == 't' || input[pos] == 'f')) {
            std::string value = std::string("#") + input[pos];
            pos++;
            column_++;
            return {TOKEN_BOOLEAN, value, start, tok_line, tok_col};
        }

        // Racket-style keyword literal: #:name
        //
        // A keyword is a self-evaluating, interned symbol whose printed form
        // begins with `#:`. We represent it as a regular symbol whose name
        // starts with "#:" so existing symbol infrastructure (interning,
        // symbol?, symbol->string, display) works unchanged. A dedicated
        // keyword? predicate in stdlib distinguishes it from ordinary
        // symbols. Parsing emits a QUOTE wrapper so the symbol is
        // self-quoting in an evaluation context — i.e. `#:name` never tries
        // to resolve `#:name` as a variable.
        if (pos < length && input[pos] == ':') {
            pos++;  // skip ':'
            column_++;
            std::string value = "#:";
            while (pos < length && !std::isspace((unsigned char)input[pos]) &&
                   input[pos] != '(' && input[pos] != ')' &&
                   input[pos] != '[' && input[pos] != ']' &&
                   input[pos] != ';' && input[pos] != ',' &&
                   input[pos] != '`' && input[pos] != '\'' &&
                   input[pos] != '"') {
                value += input[pos];
                pos++;
                column_++;
            }
            // Emit as a dedicated KEYWORD token so the parser can quote it
            // automatically; downstream codegen sees a quoted symbol whose
            // name begins with "#:".
            return {TOKEN_KEYWORD, value, start, tok_line, tok_col};
        }

        // Check for character literal: #\x
        if (pos < length && input[pos] == '\\') {
            pos++; // skip backslash
            column_++;
            if (pos < length) {
                // R7RS #\x<hex scalar value>, decided by the rule both
                // readers share.
                uint32_t hex_scalar = 0;
                int hex_invalid = 0;
                const size_t hex_bytes = eshkol_char_hex_literal(
                    input.data() + pos, length - pos, &hex_scalar, &hex_invalid);
                if (hex_invalid) {
                    Token at{TOKEN_EOF, "", start, tok_line, tok_col};
                    PARSE_ERROR_AT(at, "character literal #\\%.*s names no Unicode scalar value",
                                   (int)hex_bytes, input.data() + pos);
                    return at;
                }
                if (hex_bytes) {
                    unsigned char bytes[4];
                    size_t width = 0;
                    (void)eshkol_string_escape_append_utf8(hex_scalar, bytes, &width);
                    pos += hex_bytes;
                    column_ += hex_bytes;
                    return {TOKEN_CHAR, std::string(reinterpret_cast<const char*>(bytes), width),
                            start, tok_line, tok_col};
                }
                // Check for named characters like #\space, #\newline, #\tab
                if (pos + 4 < length && input.substr(pos, 5) == "space") {
                    pos += 5;
                    column_ += 5;
                    return {TOKEN_CHAR, " ", start, tok_line, tok_col};
                } else if (pos + 6 < length && input.substr(pos, 7) == "newline") {
                    pos += 7;
                    column_ += 7;
                    return {TOKEN_CHAR, "\n", start, tok_line, tok_col};
                } else if (pos + 2 < length && input.substr(pos, 3) == "tab") {
                    pos += 3;
                    column_ += 3;
                    return {TOKEN_CHAR, "\t", start, tok_line, tok_col};
                } else if (pos + 2 < length && input.substr(pos, 3) == "nul") {
                    // R7RS: #\null (4 chars) or #\nul (3 chars)
                    if (pos + 3 < length && input[pos + 3] == 'l') {
                        pos += 4; column_ += 4;
                    } else {
                        pos += 3; column_ += 3;
                    }
                    return {TOKEN_CHAR, std::string(1, '\0'), start, tok_line, tok_col};
                } else if (pos + 5 < length && input.substr(pos, 6) == "return") {
                    pos += 6; column_ += 6;
                    return {TOKEN_CHAR, "\r", start, tok_line, tok_col};
                } else if (pos + 4 < length && input.substr(pos, 5) == "alarm") {
                    pos += 5; column_ += 5;
                    return {TOKEN_CHAR, "\a", start, tok_line, tok_col};
                } else if (pos + 8 < length && input.substr(pos, 9) == "backspace") {
                    pos += 9; column_ += 9;
                    return {TOKEN_CHAR, "\b", start, tok_line, tok_col};
                } else if (pos + 5 < length && input.substr(pos, 6) == "delete") {
                    pos += 6; column_ += 6;
                    return {TOKEN_CHAR, std::string(1, '\x7f'), start, tok_line, tok_col};
                } else if (pos + 5 < length && input.substr(pos, 6) == "escape") {
                    pos += 6; column_ += 6;
                    return {TOKEN_CHAR, std::string(1, '\x1b'), start, tok_line, tok_col};
                } else {
                    uint32_t scalar;
                    size_t nbytes = eshkol_utf8_read_scalar(input.data() + pos,
                                                           length - pos, &scalar);
                    if (!nbytes) {
                        Token at{TOKEN_EOF, "", start, tok_line, tok_col};
                        PARSE_ERROR_AT(at, "invalid UTF-8 character literal");
                        return at;
                    }
                    std::string value(input, pos, nbytes);
                    pos += nbytes;
                    column_++;  // Visually one column regardless of UTF-8 width.
                    return {TOKEN_CHAR, value, start, tok_line, tok_col};
                }
            }
        }

        // R7RS 7.1.1 prefixed numbers: #b #o #d #x #e #i, alone or chained
        // (#e#xFF, #x#e10), before any real or complex body -- decided by the
        // shared number-syntax recognizer like every other number token.
        {
            Token num;
            pos = start;
            column_ = tok_col;
            if (tryReadNumberToken(start, tok_line, tok_col, &num)) return num;
            goto not_radix;
        }
    not_radix:

        // Invalid boolean, treat as symbol
        pos = start;
        column_ = tok_col;
        return readSymbol();
    }
    
    /**
     * @brief Read an R7RS 7.1.1 vertical-line identifier: `|<symbol element>*|`.
     *
     * Called with `pos` on the opening bar. Produces ONE TOKEN_SYMBOL whose
     * value is the decoded name, so `|weird sym|` is a single symbol
     * containing a space rather than the two tokens `|weird` and `sym|` that
     * a bar-unaware lexer splits it into.
     *
     *   <symbol element> -> <any character other than <vertical line> or \>
     *                     | <inline hex escape> | <mnemonic escape> | \|
     *
     * `\\` is accepted as well (a superset of the grammar — R7RS gives a
     * symbol no two-character backslash spelling, so the writer emits
     * `\x5c;`, but refusing to READ `\\` would reject input every other
     * Scheme accepts). Newlines inside the bars are ordinary content and are
     * tracked so later tokens keep honest line/column numbers.
     *
     * An unterminated bar is a lexical error reported at the OPENING bar —
     * the only position that means anything to the reader — and terminates
     * the token stream rather than emitting a partial symbol that would
     * cascade into "undefined variable" noise downstream.
     *
     * The bars are a request for a verbatim spelling, so `#!fold-case` does
     * not apply: `|Foo|` stays `Foo` where bare `Foo` would fold to `foo`.
     * Folding here would leave the notation unable to express the one thing
     * it exists for.
     */
Token SchemeTokenizer::readVerticalLineSymbol() {
        size_t start = pos;
        uint32_t tok_line = line_;
        uint32_t tok_col = column_;
        pos++;  // consume the opening '|'
        column_++;

        std::string value;
        bool closed = false;

        while (pos < length) {
            char ch = input[pos];

            if (ch == '|') {
                pos++;
                column_++;
                closed = true;
                break;
            }

            if (ch == '\\') {
                if (pos + 1 >= length) break;  // unterminated — reported below
                unsigned char esc = (unsigned char)input[pos + 1];

                if (esc == 'x' || esc == 'X') {
                    // <inline hex escape>: \x<hex scalar value>;
                    size_t scan = pos + 2;
                    unsigned long cp = 0;
                    size_t digits = 0;
                    while (scan < length && digits < 8) {
                        int d = eshkol_symbol_hex_value((unsigned char)input[scan]);
                        if (d < 0) break;
                        cp = (cp << 4) | (unsigned long)d;
                        scan++;
                        digits++;
                    }
                    if (digits > 0 && scan < length && input[scan] == ';') {
                        if (cp == 0) {
                            Token at{TOKEN_SYMBOL, "", pos, line_, column_};
                            PARSE_ERROR_AT(at,
                                "hex escape \\x0; (NUL) is not allowed in |...| symbol");
                            return {TOKEN_EOF, "", pos, line_, column_};
                        }
                        char utf8[4];
                        int n = eshkol_symbol_utf8_encode(cp, utf8);
                        if (n == 0) {
                            Token at{TOKEN_SYMBOL, "", pos, line_, column_};
                            PARSE_ERROR_AT(at,
                                "hex escape \\x%lx; in |...| symbol is outside "
                                "Unicode range (max 10FFFF)", cp);
                            return {TOKEN_EOF, "", pos, line_, column_};
                        }
                        value.append(utf8, (size_t)n);
                        column_ += (uint32_t)(scan + 1 - pos);
                        pos = scan + 1;  // past the ';'
                        continue;
                    }
                    Token at{TOKEN_SYMBOL, "", pos, line_, column_};
                    PARSE_ERROR_AT(at,
                        "malformed hex escape in |...| symbol — expected "
                        "\\x<hex digits>; ");
                    return {TOKEN_EOF, "", pos, line_, column_};
                }

                int decoded = eshkol_symbol_escape_value(esc);
                if (decoded < 0) {
                    Token at{TOKEN_SYMBOL, "", pos, line_, column_};
                    PARSE_ERROR_AT(at,
                        "unknown escape \\%c in |...| symbol — R7RS 7.1.1 "
                        "allows \\a \\b \\t \\n \\r \\| \\\\ and \\x<hex>;",
                        (char)esc);
                    return {TOKEN_EOF, "", pos, line_, column_};
                }
                value += (char)decoded;
                pos += 2;
                column_ += 2;
                continue;
            }

            if (ch == '\n') {
                value += ch;
                pos++;
                line_++;
                line_start_ = pos;
                column_ = 1;
                continue;
            }

            value += ch;
            pos++;
            column_++;
        }

        if (!closed) {
            Token at{TOKEN_SYMBOL, "", start, tok_line, tok_col};
            PARSE_ERROR_AT(at, "unterminated |...| symbol — no closing "
                               "vertical line before end of input");
            return {TOKEN_EOF, "", pos, line_, column_};
        }

        Token token{TOKEN_SYMBOL, value, start, tok_line, tok_col};
        token.verbatim = true;
        return token;
    }

Token SchemeTokenizer::readSymbol() {
        size_t start = pos;
        uint32_t tok_line = line_;
        uint32_t tok_col = column_;
        std::string value;

        while (pos < length && !std::isspace((unsigned char)input[pos]) &&
               input[pos] != '(' && input[pos] != ')' &&
               input[pos] != '\'' && input[pos] != '"' &&
               input[pos] != ':') {  // Stop at colon for type annotations
            // Note: We allow '->' within symbols (e.g., number->string)
            // The TOKEN_ARROW is only recognized at the start of a new token
            value += input[pos++];
            column_++;
        }

        if (fold_case_symbols_) {
            std::transform(value.begin(), value.end(), value.begin(),
                           [](unsigned char c) { return (char)std::tolower(c); });
        }
        return {TOKEN_SYMBOL, value, start, tok_line, tok_col};
    }
