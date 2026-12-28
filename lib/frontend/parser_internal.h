/*
 * Copyright (C) tsotchke
 *
 * SPDX-License-Identifier: MIT
 *
 * Internal shared declarations across Eshkol parser translation units
 * (parser.cpp, parser_tokenizer.cpp, parser_types.cpp).
 */
#ifndef ESHKOL_FRONTEND_PARSER_INTERNAL_H
#define ESHKOL_FRONTEND_PARSER_INTERNAL_H

#include <eshkol/eshkol.h>
#include <eshkol/core/stack_guard.h>
#include <eshkol/core/string_escape.h>
#include <eshkol/frontend/node_identity.h>
#include <eshkol/frontend/syntax_color.h>
#include <eshkol/frontend/syntax_datum.h>
#include <eshkol/logger.h>
#include <eshkol/types/hott_types.h>
#include "parser_task.h"
#include "token_type.h"

#include <cstdint>
#include <memory>
#include <set>
#include <string>
#include <vector>

namespace eshkol::parser_detail {

bool& parse_had_error();
std::string& parse_filename();
uint32_t& parse_filename_id();
const char*& parse_source();
std::set<std::string>*& parser_macro_names();
std::set<std::string>*& parser_library_names();
int& type_parse_trial_depth();
bool& type_parse_trial_failed();

}  // namespace eshkol::parser_detail

#ifndef PARSE_ERROR_AT
#define PARSE_ERROR_AT(tok, ...) do { \
    if (::eshkol::parser_detail::type_parse_trial_depth() > 0) { \
        ::eshkol::parser_detail::type_parse_trial_failed() = true; \
        break; \
    } \
    ::eshkol::parser_detail::parse_had_error() = true; \
    if (::eshkol::parser_detail::parse_source()) { \
        eshkol_error_at(::eshkol::parser_detail::parse_filename().c_str(), \
                        (tok).line, (tok).column, \
                        ::eshkol::parser_detail::parse_source(), __VA_ARGS__); \
    } else { \
        eshkol_error(__VA_ARGS__); \
    } \
} while(0)
#endif

#ifndef PARSE_WARN_AT
#define PARSE_WARN_AT(tok, ...) do { \
    if (::eshkol::parser_detail::parse_source()) { \
        eshkol_warn_at(::eshkol::parser_detail::parse_filename().c_str(), \
                       (tok).line, (tok).column, \
                       ::eshkol::parser_detail::parse_source(), __VA_ARGS__); \
    } else { \
        eshkol_warn(__VA_ARGS__); \
    } \
} while(0)
#endif

struct Token {
    TokenType type;
    std::string value;
    size_t pos;
    uint32_t line;    // 1-based line number
    uint32_t column;  // 1-based column number
    bool verbatim = false;
    uint32_t index = 0;
    std::vector<eshkol::InterpolationSpan> interpolations{};
};

static inline bool token_is_dot_delimiter(const Token& token) {
    return token.type == TOKEN_SYMBOL && !token.verbatim && token.value == ".";
}

static inline void decolor_symbol_token(Token& token) {
    if (token.type != TOKEN_SYMBOL) return;
    const size_t base = eshkol_syntax_base_length(token.value.c_str());
    if (base < token.value.size()) token.value.resize(base);
}

static inline bool token_is_keyword(const Token& token, const char* keyword) {
    return token.type == TOKEN_SYMBOL && eshkol_syntax_base_is(token.value.c_str(), keyword);
}

static inline std::string token_base(const Token& token) {
    return token.value.substr(0, eshkol_syntax_base_length(token.value.c_str()));
}

static inline void stamp_node(eshkol_ast_t& node, uint32_t line, uint32_t column) {
    node.line = line;
    node.column = column;
    node.node_id = eshkol_node_id_new(::eshkol::parser_detail::parse_filename_id(), line, column);
}

static inline bool check_stack_space() {
    return eshkol_stack_headroom_ok() != 0;
}

class SchemeTokenizer {
private:
    std::string input;
    size_t pos;
    size_t length;
    uint32_t line_;
    uint32_t column_;
    size_t line_start_;
    std::vector<Token> pushback_buffer;
    bool fold_case_symbols_;
    std::vector<std::set<std::string>> macro_names_;
    unsigned lexical_match_depth_ = 0;
    std::set<std::string> declared_libraries_;
    std::shared_ptr<std::vector<Token>> tape_;

public:
    void noteLibrary(const std::string& name) { declared_libraries_.insert(name); }
    bool hasLibrary(const std::string& name) const {
        return declared_libraries_.count(name) != 0 ||
               (::eshkol::parser_detail::parser_library_names() &&
                ::eshkol::parser_detail::parser_library_names()->count(name));
    }
    const std::set<std::string>& formLibraries() const { return declared_libraries_; }
    void restoreFormLibraries(std::set<std::string> names) { declared_libraries_ = std::move(names); }
    void commitFormLibraries() const {
        if (::eshkol::parser_detail::parser_library_names()) {
            ::eshkol::parser_detail::parser_library_names()->insert(
                declared_libraries_.begin(), declared_libraries_.end());
        }
    }

    SchemeTokenizer(const std::string& text, uint32_t start_line = 1,
                    uint32_t start_column = 1, bool fold_case_symbols = false)
        : input(text), pos(0), length(text.length()),
          line_(start_line), column_(start_column),
          line_start_(0), fold_case_symbols_(fold_case_symbols),
          macro_names_{::eshkol::parser_detail::parser_macro_names()
                           ? *::eshkol::parser_detail::parser_macro_names()
                           : std::set<std::string>{}},
          tape_(std::make_shared<std::vector<Token>>()) {}

    explicit SchemeTokenizer(std::vector<Token> tokens)
        : SchemeTokenizer(std::string(), tokens.empty() ? 1 : tokens.front().line,
                          tokens.empty() ? 1 : tokens.front().column) {
        for (size_t i = 0; i < tokens.size(); ++i)
            tokens[i].index = static_cast<uint32_t>(i);
        *tape_ = tokens;
        for (auto it = tokens.rbegin(); it != tokens.rend(); ++it)
            pushback_buffer.push_back(*it);
    }

    SchemeTokenizer(const SchemeTokenizer& other)
        : input(other.input), pos(other.pos), length(other.length),
          line_(other.line_), column_(other.column_), line_start_(other.line_start_),
          pushback_buffer(other.pushback_buffer),
          fold_case_symbols_(other.fold_case_symbols_),
          macro_names_(other.macro_names_),
          lexical_match_depth_(other.lexical_match_depth_),
          declared_libraries_(other.declared_libraries_),
          tape_(std::make_shared<std::vector<Token>>(*other.tape_)) {}
    SchemeTokenizer& operator=(const SchemeTokenizer&) = delete;

    const std::shared_ptr<std::vector<Token>>& tape() const { return tape_; }

    bool isMacroName(const std::string& name) const {
        for (auto scope = macro_names_.rbegin(); scope != macro_names_.rend(); ++scope)
            if (scope->count(name)) return true;
        return false;
    }
    void declareMacroName(const std::string& name) {
        macro_names_.back().insert(name);
        if (macro_names_.size() == 1 && ::eshkol::parser_detail::parser_macro_names())
            ::eshkol::parser_detail::parser_macro_names()->insert(name);
    }
    // Decide before pattern parsing. Both actual arguments can be lists.
    // A scope belongs to this tokenizer, including suspended parser tasks.
    bool lexicalMatch() const { return lexical_match_depth_ != 0; }
    class MatchValueScope {
        SchemeTokenizer& tokenizer_;
        bool active_;
    public:
        MatchValueScope(SchemeTokenizer& tokenizer, bool enabled)
            : tokenizer_(tokenizer), active_(enabled) {
            if (active_) ++tokenizer_.lexical_match_depth_;
        }
        void activate() {
            if (!active_) { ++tokenizer_.lexical_match_depth_; active_ = true; }
        }
        ~MatchValueScope() { if (active_) --tokenizer_.lexical_match_depth_; }
        MatchValueScope(const MatchValueScope&) = delete;
        MatchValueScope& operator=(const MatchValueScope&) = delete;
    };
    class MacroScope {
        SchemeTokenizer& tokenizer_;
        bool enabled_;
    public:
        MacroScope(SchemeTokenizer& tokenizer, bool enabled)
            : tokenizer_(tokenizer), enabled_(enabled) {
            if (enabled_) tokenizer_.macro_names_.emplace_back();
        }
        ~MacroScope() { if (enabled_) tokenizer_.macro_names_.pop_back(); }
    };

    void pushBack(const Token& token) {
        pushback_buffer.push_back(token);
    }

    Token peekToken() {
        Token t = nextToken();
        pushBack(t);
        return t;
    }

    Token nextToken() {
        if (!pushback_buffer.empty()) {
            Token t = pushback_buffer.back();
            pushback_buffer.pop_back();
            return t;
        }
        Token t = lexToken();
        if ((t.type == TOKEN_SYMBOL || t.type == TOKEN_KEYWORD) &&
            eshkol_syntax_source_name_reserved(t.value.c_str(), t.value.size())) {
            PARSE_ERROR_AT(t, "reserved syntax identifier");
            t.type = TOKEN_EOF;
        }
        t.index = static_cast<uint32_t>(tape_->size());
        tape_->push_back(t);
        return t;
    }

private:
    Token lexToken();
    static bool isNumberTokenDelimiter(char c);
    bool tryReadNumberToken(size_t at, uint32_t tok_line, uint32_t tok_col, Token* out);
    void skipWhitespace();
    Token readString();
    Token readNumber();
    Token readBoolean();
    Token readVerticalLineSymbol();
    Token readSymbol();
};

namespace eshkol::parser_detail {

hott_type_expr_t* parsePrimitiveType(const std::string& spelled);
bool parseIndexLiteralToken(const Token& token, int64_t& out);
ParserTask<hott_type_expr_t*> parseTypeExpression(SchemeTokenizer& tokenizer);
ParserTask<eshkol_ast_t> parse_expression(SchemeTokenizer& tokenizer);
ParserTask<eshkol_ast_t> parse_atom(const Token& token);
void trace_parser_dispatch(uint32_t line, uint32_t column, uint32_t operation, const char* name);
ParserTask<eshkol_ast_t> parse_quoted_data(SchemeTokenizer& tokenizer);
ParserTask<eshkol_ast_t> parse_quoted_data_with_token(SchemeTokenizer& tokenizer, Token token);
ParserTask<eshkol_ast_t> parse_quoted_list_internal(SchemeTokenizer& tokenizer);
ParserTask<eshkol_ast_t> parse_quasiquoted_data(SchemeTokenizer& tokenizer);
ParserTask<eshkol_ast_t> parse_quasiquoted_data_with_token(SchemeTokenizer& tokenizer, Token token);
ParserTask<eshkol_ast_t> parse_quasiquoted_list_internal(SchemeTokenizer& tokenizer);
ParserTask<eshkol_pattern_t*> parse_pattern(SchemeTokenizer& tokenizer, unsigned quasi_depth = 0);

}  // namespace eshkol::parser_detail

#endif  // ESHKOL_FRONTEND_PARSER_INTERNAL_H
