/*
 * Copyright (C) tsotchke
 *
 * SPDX-License-Identifier: MIT
 *
 */
#include <eshkol/module_resolver.h>
#include <eshkol/frontend/feature_identifiers.h>
#include <eshkol/builtin_libraries.h>
#include <eshkol/core/ast_routing.h>
#include <eshkol/eshkol.h>
#include <eshkol/core/logic.h>
#include <eshkol/core/unicode.h>
#include <eshkol/frontend/ast_strings.h>
#include <eshkol/frontend/source_paths.h>
#include <eshkol/frontend/node_identity.h>
#include <eshkol/frontend/differentiation_graph.h>
#include <eshkol/core/runtime.h>
#include <eshkol/core/symbol_syntax.h>
#include <eshkol/core/number_syntax.h>
#include <eshkol/core/string_escape.h>
#include <eshkol/core/stack_guard.h>
#include <eshkol/core/reader_limits.h>
#include <eshkol/logger.h>
#include <eshkol/types/hott_types.h>
#include <eshkol/types/quantum_types.h>
#include <eshkol/frontend/binding_forms.h>
#include <eshkol/frontend/syntax_color.h>
#include <eshkol/frontend/syntax_datum.h>
#include "ast_storage.h"
#include <eshkol/frontend/effect_syntax_core.h>
#include "parser_task.h"
#include "token_type.h"
#include "vm_source_syntax.h"

#include <string.h>
#include <new>
#include <algorithm>
#include <cctype>
#include <cerrno>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <filesystem>
#include <limits>
#include <sstream>
#include <vector>
#include <set>
#include <deque>
#include <mutex>
#include <unordered_map>
#include <unordered_set>
#if defined(__APPLE__) || defined(__linux__)
#include <pthread.h>
#endif

static thread_local unsigned vm_source_syntax_depth = 0;

eshkol::frontend::VmSourceSyntaxScope::VmSourceSyntaxScope() noexcept {
    ++vm_source_syntax_depth;
}

eshkol::frontend::VmSourceSyntaxScope::~VmSourceSyntaxScope() noexcept {
    --vm_source_syntax_depth;
}

/* ── Parse context for diagnostic messages ── */
// Only the compiler-owned generated-source parser can mint runtime gateways.
static thread_local bool g_parse_compiler_runtime = false;
static thread_local std::string g_parse_filename = "<unknown>";
/* Interned id of g_parse_filename, stamped onto every top-level form so a
 * diagnostic can name the file the form really came from rather than whichever
 * file happened to be the ambient source context at codegen time. */
static thread_local uint32_t g_parse_filename_id = 0;
static thread_local const char* g_parse_source = NULL;
static thread_local std::set<std::string>* g_parser_macro_names = nullptr;
static thread_local std::set<std::string>* g_parser_library_names = nullptr;
static thread_local std::vector<std::string> g_active_include_stack;

namespace {
int parser_macro_names_slot() {
    static const int slot = std::ios_base::xalloc();
    return slot;
}
void parser_macro_names_event(std::ios_base::event event, std::ios_base& stream, int slot) {
    auto*& stored = stream.pword(slot);
    if (event == std::ios_base::erase_event) {
        delete static_cast<std::set<std::string>*>(stored);
        stored = nullptr;
    } else if (event == std::ios_base::copyfmt_event && stored) {
        stored = new std::set<std::string>(*static_cast<std::set<std::string>*>(stored));
    }
}
int parser_library_names_slot() {
    static const int slot = std::ios_base::xalloc();
    return slot;
}
std::set<std::string>& parser_stream_names(std::istream& stream, int slot) {
    auto*& stored = stream.pword(slot);
    if (!stored) {
        stored = new std::set<std::string>;
        stream.register_callback(parser_macro_names_event, slot);
    }
    return *static_cast<std::set<std::string>*>(stored);
}
class ParserMacroStreamBinding {
    std::set<std::string>* previous_macros_;
    std::set<std::string>* previous_libraries_;
public:
    explicit ParserMacroStreamBinding(std::istream& stream)
        : previous_macros_(g_parser_macro_names), previous_libraries_(g_parser_library_names) {
        auto& macros = parser_stream_names(stream, parser_macro_names_slot());
        auto& libraries = parser_stream_names(stream, parser_library_names_slot());
        g_parser_macro_names = &macros;
        g_parser_library_names = &libraries;
    }
    ~ParserMacroStreamBinding() {
        g_parser_macro_names = previous_macros_;
        g_parser_library_names = previous_libraries_;
    }
};
}

// C++-only hook for long-lived clients (the REPL) that parse each input in a
// fresh stream but retain macro definitions across evaluations.  The names are
// stored in the same stream-owned pword set used by ParserMacroStreamBinding,
// so ordinary file/import streams remain isolated.
void eshkol_parser_seed_macro_names(std::istream& stream,
                                    const std::set<std::string>& names) {
    const int slot = parser_macro_names_slot();
    auto*& stored = stream.pword(slot);
    if (!stored) {
        stored = new std::set<std::string>;
        stream.register_callback(parser_macro_names_event, slot);
    }
    auto* seeded = static_cast<std::set<std::string>*>(stored);
    seeded->insert(names.begin(), names.end());
}
/* Cumulative file line across successive eshkol_parse_next_ast_from_stream
 * calls.  Each call advances the counter by however many newlines it
 * consumed (form text + skipped leading whitespace + comment lines). The
 * tokenizer for the next form starts at this line.  Reset by
 * eshkol_reset_parse_line_counter() at the start of a fresh file. */
static thread_local uint32_t g_stream_line = 1;
static thread_local uint32_t g_stream_column = 1;
/* Set by eshkol_reset_parse_line_counter(): the next stream parsed starts at
 * line 1, column 1, whatever position that stream had recorded. */
static thread_local bool g_stream_reset_pending = false;

/* The cumulative position belongs to the STREAM, not to the thread. It used
 * to live only in g_stream_line/g_stream_column, so parsing a second stream
 * part-way through the first (the AOT driver walks a required module's
 * requires while still reading that module) reset or advanced the first
 * stream's count: its remaining forms were numbered from the nested file's
 * last line, giving locations past the end of the file they name. Each
 * stream now records its own position in ios_base storage, which a fresh
 * stream reads as unset (line 1) and which dies with the stream, and the
 * globals are bound to that stream only for the duration of one call. */
namespace {
int stream_line_slot() {
    static const int slot = std::ios_base::xalloc();
    return slot;
}
int stream_column_slot() {
    static const int slot = std::ios_base::xalloc();
    return slot;
}

class StreamPositionBinding {
public:
    explicit StreamPositionBinding(std::istream& stream)
        : stream_(stream),
          saved_line_(g_stream_line),
          saved_column_(g_stream_column) {
        if (g_stream_reset_pending) {
            g_stream_reset_pending = false;
            g_stream_line = 1;
            g_stream_column = 1;
        } else {
            const long line = stream_.iword(stream_line_slot());
            const long column = stream_.iword(stream_column_slot());
            g_stream_line = line > 0 ? static_cast<uint32_t>(line) : 1;
            g_stream_column = column > 0 ? static_cast<uint32_t>(column) : 1;
        }
    }
    ~StreamPositionBinding() {
        stream_.iword(stream_line_slot()) = static_cast<long>(g_stream_line);
        stream_.iword(stream_column_slot()) = static_cast<long>(g_stream_column);
        g_stream_line = saved_line_;
        g_stream_column = saved_column_;
    }
    StreamPositionBinding(const StreamPositionBinding&) = delete;
    StreamPositionBinding& operator=(const StreamPositionBinding&) = delete;

private:
    std::istream& stream_;
    uint32_t saved_line_;
    uint32_t saved_column_;
};
}  // namespace
static thread_local bool g_parse_had_error = false;

/* Feature names supplied by the driver's -D NAME[=VALUE] options. */
static bool command_line_feature_defined(const std::string& feature) {
    const char* encoded = std::getenv("ESHKOL_COMMAND_DEFINES");
    if (!encoded || !*encoded || feature.empty()) return false;
    std::stringstream fields(encoded);
    std::string field;
    while (std::getline(fields, field, ',')) {
        const size_t equals = field.find('=');
        if (equals != std::string::npos) field.resize(equals);
        if (field == feature) return true;
    }
    return false;
}

/**
 * @brief Give a node its source location AND its substrate identity.
 *
 * ADR-0000 Stage 1 (phase A). Every site in this file that used to write
 * `node.line` / `node.column` writes them through here instead, so a node's
 * location and its `NodeId` are established in the same statement and cannot
 * drift apart. The `line`/`column` fields keep their exact previous values —
 * this is strictly additive, and every consumer that has not moved onto the
 * substrate yet reads what it always read.
 *
 * The file comes from the ambient parse context, which is correct at the
 * moment of the call: `eshkol_set_parse_source_context` rebinds it around
 * every unit the driver, the REPL and `(load)` open, so a node stamped while
 * a required module is being parsed records THAT module. `eshkol_ast_t`'s own
 * `source_file_id` is stamped only on top-level forms (inner nodes inherit
 * the ambient file at codegen time); the substrate stamps it on every node it
 * touches, which is what lets a consumer resolve a location without depending
 * on where in a traversal it happens to be.
 */
static inline void stamp_node(eshkol_ast_t& node, uint32_t line, uint32_t column) {
    node.line = line;
    node.column = column;
    node.node_id = eshkol_node_id_new(g_parse_filename_id, line, column);
}

/**
 * @brief Ensure every synthetic/desugared AST node in @p root carries a
 *        resolvable NodeId without altering any already-stamped node.
 *
 * Desugaring lowerings (case-lambda, parameterize, internal-define letrec*,
 * delay/delay-force, define-values, do/cond, macro-replayed token tapes, ...)
 * construct synthetic AST subtrees whose birth line/column are populated by
 * EshkolAstBirthLocationScope while node_id starts at ESHKOL_NODE_ID_NONE.
 * Walking the completed form iteratively at the parser exit choke points gives
 * every synthetic node a substrate identity pointing at its originating source
 * location while preserving every existing NodeId, span, and extent untouched.
 */
static void stamp_missing_nodes(eshkol_ast_t* root,
                                uint32_t fallback_line,
                                uint32_t fallback_column) {
    if (!root || root->type == ESHKOL_INVALID) return;
    struct StampItem {
        eshkol_ast_t* node;
        uint32_t line;
        uint32_t col;
    };
    std::vector<StampItem> stack;
    std::unordered_set<const eshkol_ast_t*> visited;
    stack.push_back({root, fallback_line, fallback_column});

    auto push_node = [&](eshkol_ast_t* child, uint32_t l, uint32_t c) {
        if (child) stack.push_back({child, l, c});
    };
    auto push_array = [&](eshkol_ast_t* items, uint64_t count, uint32_t l, uint32_t c) {
        if (!items) return;
        for (uint64_t i = 0; i < count; ++i) {
            stack.push_back({&items[i], l, c});
        }
    };
    auto push_pattern = [&](eshkol_pattern_t* pat, uint32_t l, uint32_t c) {
        if (!pat) return;
        std::vector<eshkol_pattern_t*> pstack;
        pstack.push_back(pat);
        while (!pstack.empty()) {
            eshkol_pattern_t* cur = pstack.back();
            pstack.pop_back();
            if (!cur) continue;
            switch (cur->type) {
                case PATTERN_LITERAL:
                    push_node(cur->literal.value, l, c);
                    break;
                case PATTERN_PREDICATE:
                    push_node(cur->predicate.predicate, l, c);
                    break;
                case PATTERN_CONS:
                    if (cur->cons.car_pattern) pstack.push_back(cur->cons.car_pattern);
                    if (cur->cons.cdr_pattern) pstack.push_back(cur->cons.cdr_pattern);
                    break;
                case PATTERN_LIST:
                case PATTERN_VECTOR:
                    if (cur->list.patterns) {
                        for (uint64_t i = 0; i < cur->list.num_patterns; ++i) {
                            if (cur->list.patterns[i]) pstack.push_back(cur->list.patterns[i]);
                        }
                    }
                    break;
                case PATTERN_OR:
                    if (cur->or_pat.patterns) {
                        for (uint64_t i = 0; i < cur->or_pat.num_patterns; ++i) {
                            if (cur->or_pat.patterns[i]) pstack.push_back(cur->or_pat.patterns[i]);
                        }
                    }
                    break;
                default:
                    break;
            }
        }
    };

    while (!stack.empty()) {
        StampItem item = stack.back();
        stack.pop_back();
        eshkol_ast_t* node = item.node;
        if (!node || !visited.insert(node).second) continue;

        const uint32_t cur_line = (node->line > 0) ? node->line : item.line;
        const uint32_t cur_col  = (node->line > 0) ? node->column : item.col;
        if (node->node_id == ESHKOL_NODE_ID_NONE) {
            stamp_node(*node, cur_line, cur_col);
        }

        switch (node->type) {
            case ESHKOL_CONS:
                push_node(node->cons_cell.car, cur_line, cur_col);
                push_node(node->cons_cell.cdr, cur_line, cur_col);
                break;
            case ESHKOL_TENSOR:
                push_array(node->tensor_val.elements, node->tensor_val.total_elements, cur_line, cur_col);
                break;
            case ESHKOL_FUNC:
                push_array(node->eshkol_func.variables, node->eshkol_func.num_variables, cur_line, cur_col);
                break;
            case ESHKOL_OP: {
                eshkol_operations_t* op = &node->operation;
                enum class StampRoute {
                    Call, CallPayload, Sequence, Define, Lambda, Let, Match,
                    Set, Guard, Raise, Values, CallCc, DynamicWind, The,
                    Compose, Tensor, Diff, Derivative, Gradient, Jacobian,
                    Hessian, Divergence, Curl, Laplacian, DirectionalDeriv,
                    Taylor, WithRegion, Owned, Move, Shared, WeakRef, Borrow,
                    CallWithValues, LetValues, CaseLambda, Parameterize,
                    LetSyntax, Leaf
                };
                switch (eshkol::routeAstOperation(op->op,
                    eshkol::AstRouteGroup<StampRoute::Call,
                        ESHKOL_CALL_OP, ESHKOL_IF_OP, ESHKOL_COND_OP, ESHKOL_CASE_OP,
                        ESHKOL_DO_OP, ESHKOL_WHEN_OP, ESHKOL_UNLESS_OP, ESHKOL_QUOTE_OP,
                        ESHKOL_QUASIQUOTE_OP, ESHKOL_UNQUOTE_OP, ESHKOL_UNQUOTE_SPLICING_OP
                    >{},
                    eshkol::AstRouteGroup<StampRoute::CallPayload,
                        ESHKOL_UNIFY_OP, ESHKOL_MAKE_SUBST_OP, ESHKOL_WALK_OP,
                        ESHKOL_MAKE_FACT_OP, ESHKOL_MAKE_KB_OP, ESHKOL_KB_ASSERT_OP,
                        ESHKOL_KB_QUERY_OP, ESHKOL_MAKE_FACTOR_GRAPH_OP, ESHKOL_FG_ADD_FACTOR_OP,
                        ESHKOL_FG_INFER_OP, ESHKOL_FREE_ENERGY_OP, ESHKOL_EXPECTED_FREE_ENERGY_OP,
                        ESHKOL_MAKE_WORKSPACE_OP, ESHKOL_WS_REGISTER_OP, ESHKOL_WS_STEP_OP,
                        ESHKOL_FG_UPDATE_CPT_OP, ESHKOL_FG_OBSERVE_OP, ESHKOL_LOGIC_VAR_PRED_OP,
                        ESHKOL_SUBSTITUTION_PRED_OP, ESHKOL_KB_PRED_OP, ESHKOL_FACT_PRED_OP,
                        ESHKOL_FACTOR_GRAPH_PRED_OP, ESHKOL_WORKSPACE_PRED_OP, ESHKOL_KB_QUERY_PREFIX_OP,
                        ESHKOL_DNC_MAKE_OP, ESHKOL_DNC_CONTENT_ADDR_OP, ESHKOL_DNC_LOC_ADDR_OP,
                        ESHKOL_DNC_READ_OP, ESHKOL_DNC_WRITE_OP, ESHKOL_DNC_ALLOC_WEIGHTS_OP,
                        ESHKOL_DNC_READ_GRAD_OP, ESHKOL_DNC_PRED_OP, ESHKOL_SDNC_PROGRAM_OP,
                        ESHKOL_SDNC_RUN_OP, ESHKOL_SDNC_WEIGHT_GRAD_OP, ESHKOL_SDNC_PARAMS_OP,
                        ESHKOL_SDNC_SET_PARAMS_OP, ESHKOL_SDNC_IMPROVE_OP, ESHKOL_SDNC_PRED_OP
                    >{},
                    eshkol::AstRouteGroup<StampRoute::Sequence,
                        ESHKOL_SEQUENCE_OP, ESHKOL_AND_OP, ESHKOL_OR_OP
                    >{},
                    eshkol::AstRouteGroup<StampRoute::Define, ESHKOL_DEFINE_OP>{},
                    eshkol::AstRouteGroup<StampRoute::Lambda, ESHKOL_LAMBDA_OP>{},
                    eshkol::AstRouteGroup<StampRoute::Let,
                        ESHKOL_LET_OP, ESHKOL_LET_STAR_OP, ESHKOL_LETREC_OP, ESHKOL_LETREC_STAR_OP
                    >{},
                    eshkol::AstRouteGroup<StampRoute::Match, ESHKOL_MATCH_OP>{},
                    eshkol::AstRouteGroup<StampRoute::Set, ESHKOL_SET_OP>{},
                    eshkol::AstRouteGroup<StampRoute::Guard, ESHKOL_GUARD_OP>{},
                    eshkol::AstRouteGroup<StampRoute::Raise, ESHKOL_RAISE_OP>{},
                    eshkol::AstRouteGroup<StampRoute::Values, ESHKOL_VALUES_OP>{},
                    eshkol::AstRouteGroup<StampRoute::CallCc, ESHKOL_CALL_CC_OP>{},
                    eshkol::AstRouteGroup<StampRoute::DynamicWind, ESHKOL_DYNAMIC_WIND_OP>{},
                    eshkol::AstRouteGroup<StampRoute::The, ESHKOL_THE_OP>{},
                    eshkol::AstRouteGroup<StampRoute::Compose, ESHKOL_COMPOSE_OP>{},
                    eshkol::AstRouteGroup<StampRoute::Tensor, ESHKOL_TENSOR_OP>{},
                    eshkol::AstRouteGroup<StampRoute::Diff, ESHKOL_DIFF_OP>{},
                    eshkol::AstRouteGroup<StampRoute::Derivative, ESHKOL_DERIVATIVE_OP>{},
                    eshkol::AstRouteGroup<StampRoute::Gradient, ESHKOL_GRADIENT_OP>{},
                    eshkol::AstRouteGroup<StampRoute::Jacobian, ESHKOL_JACOBIAN_OP>{},
                    eshkol::AstRouteGroup<StampRoute::Hessian, ESHKOL_HESSIAN_OP>{},
                    eshkol::AstRouteGroup<StampRoute::Divergence, ESHKOL_DIVERGENCE_OP>{},
                    eshkol::AstRouteGroup<StampRoute::Curl, ESHKOL_CURL_OP>{},
                    eshkol::AstRouteGroup<StampRoute::Laplacian, ESHKOL_LAPLACIAN_OP>{},
                    eshkol::AstRouteGroup<StampRoute::DirectionalDeriv, ESHKOL_DIRECTIONAL_DERIV_OP>{},
                    eshkol::AstRouteGroup<StampRoute::Taylor, ESHKOL_TAYLOR_OP, ESHKOL_DERIVATIVE_N_OP>{},
                    eshkol::AstRouteGroup<StampRoute::WithRegion, ESHKOL_WITH_REGION_OP>{},
                    eshkol::AstRouteGroup<StampRoute::Owned, ESHKOL_OWNED_OP>{},
                    eshkol::AstRouteGroup<StampRoute::Move, ESHKOL_MOVE_OP>{},
                    eshkol::AstRouteGroup<StampRoute::Shared, ESHKOL_SHARED_OP>{},
                    eshkol::AstRouteGroup<StampRoute::WeakRef, ESHKOL_WEAK_REF_OP>{},
                    eshkol::AstRouteGroup<StampRoute::Borrow, ESHKOL_BORROW_OP>{},
                    eshkol::AstRouteGroup<StampRoute::CallWithValues, ESHKOL_CALL_WITH_VALUES_OP>{},
                    eshkol::AstRouteGroup<StampRoute::LetValues,
                        ESHKOL_LET_VALUES_OP, ESHKOL_LET_STAR_VALUES_OP
                    >{},
                    eshkol::AstRouteGroup<StampRoute::CaseLambda, ESHKOL_CASE_LAMBDA_OP>{},
                    eshkol::AstRouteGroup<StampRoute::Parameterize, ESHKOL_PARAMETERIZE_OP>{},
                    eshkol::AstRouteGroup<StampRoute::LetSyntax,
                        ESHKOL_LET_SYNTAX_OP, ESHKOL_LETREC_SYNTAX_OP
                    >{},
                    eshkol::AstRouteGroup<StampRoute::Leaf,
                        ESHKOL_INVALID_OP, ESHKOL_ADD_OP, ESHKOL_SUB_OP, ESHKOL_MUL_OP, ESHKOL_DIV_OP,
                        ESHKOL_EXTERN_OP, ESHKOL_EXTERN_VAR_OP, ESHKOL_DEFINE_TYPE_OP, ESHKOL_HOTT_OP,
                        ESHKOL_IMPORT_OP, ESHKOL_REQUIRE_OP, ESHKOL_PROVIDE_OP, ESHKOL_TYPE_ANNOTATION_OP,
                        ESHKOL_FORALL_OP, ESHKOL_DEFINE_SYNTAX_OP, ESHKOL_LOGIC_VAR_OP,
                        ESHKOL_DEFINE_RECORD_TYPE_OP, ESHKOL_MAKE_PARAMETER_OP, ESHKOL_COND_EXPAND_OP,
                        ESHKOL_INCLUDE_OP, ESHKOL_SYNTAX_ERROR_OP
                    >{}
                )) {
                    case StampRoute::Call:
                        push_node(op->call_op.func, cur_line, cur_col);
                        push_array(op->call_op.variables, op->call_op.num_vars, cur_line, cur_col);
                        break;
                    case StampRoute::CallPayload:
                        push_array(op->call_op.variables, op->call_op.num_vars, cur_line, cur_col);
                        break;
                    case StampRoute::Sequence:
                        push_array(op->sequence_op.expressions, op->sequence_op.num_expressions, cur_line, cur_col);
                        break;
                    case StampRoute::Define:
                        push_node(op->define_op.value, cur_line, cur_col);
                        push_array(op->define_op.parameters, op->define_op.num_params, cur_line, cur_col);
                        break;
                    case StampRoute::Lambda:
                        push_node(op->lambda_op.body, cur_line, cur_col);
                        push_array(op->lambda_op.parameters, op->lambda_op.num_params, cur_line, cur_col);
                        push_array(op->lambda_op.captured_vars, op->lambda_op.num_captured, cur_line, cur_col);
                        break;
                    case StampRoute::Let:
                        push_node(op->let_op.body, cur_line, cur_col);
                        push_array(op->let_op.bindings, op->let_op.num_bindings, cur_line, cur_col);
                        break;
                    case StampRoute::Match:
                        push_node(op->match_op.expr, cur_line, cur_col);
                        if (op->match_op.clauses) {
                            for (uint64_t i = 0; i < op->match_op.num_clauses; ++i) {
                                push_pattern(op->match_op.clauses[i].pattern, cur_line, cur_col);
                                push_node(op->match_op.clauses[i].guard, cur_line, cur_col);
                                push_node(op->match_op.clauses[i].body, cur_line, cur_col);
                            }
                        }
                        break;
                    case StampRoute::Set:
                        push_node(op->set_op.value, cur_line, cur_col);
                        break;
                    case StampRoute::Guard:
                        push_array(op->guard_op.clauses, op->guard_op.num_clauses, cur_line, cur_col);
                        push_array(op->guard_op.body, op->guard_op.num_body_exprs, cur_line, cur_col);
                        break;
                    case StampRoute::Raise:
                        push_node(op->raise_op.exception, cur_line, cur_col);
                        break;
                    case StampRoute::Values:
                        push_array(op->values_op.expressions, op->values_op.num_values, cur_line, cur_col);
                        break;
                    case StampRoute::CallCc:
                        push_node(op->call_cc_op.proc, cur_line, cur_col);
                        break;
                    case StampRoute::DynamicWind:
                        push_node(op->dynamic_wind_op.before, cur_line, cur_col);
                        push_node(op->dynamic_wind_op.thunk, cur_line, cur_col);
                        push_node(op->dynamic_wind_op.after, cur_line, cur_col);
                        break;
                    case StampRoute::The:
                        push_node(op->the_op.expr, cur_line, cur_col);
                        break;
                    case StampRoute::Compose:
                        push_node(op->compose_op.func_a, cur_line, cur_col);
                        push_node(op->compose_op.func_b, cur_line, cur_col);
                        break;
                    case StampRoute::Tensor:
                        push_array(op->tensor_op.elements, op->tensor_op.total_elements, cur_line, cur_col);
                        break;
                    case StampRoute::Diff:
                        push_node(op->diff_op.expression, cur_line, cur_col);
                        break;
                    case StampRoute::Derivative:
                        push_node(op->derivative_op.function, cur_line, cur_col);
                        push_node(op->derivative_op.point, cur_line, cur_col);
                        break;
                    case StampRoute::Gradient:
                        push_node(op->gradient_op.function, cur_line, cur_col);
                        push_node(op->gradient_op.point, cur_line, cur_col);
                        break;
                    case StampRoute::Jacobian:
                        push_node(op->jacobian_op.function, cur_line, cur_col);
                        push_node(op->jacobian_op.point, cur_line, cur_col);
                        break;
                    case StampRoute::Hessian:
                        push_node(op->hessian_op.function, cur_line, cur_col);
                        push_node(op->hessian_op.point, cur_line, cur_col);
                        break;
                    case StampRoute::Divergence:
                        push_node(op->divergence_op.function, cur_line, cur_col);
                        push_node(op->divergence_op.point, cur_line, cur_col);
                        break;
                    case StampRoute::Curl:
                        push_node(op->curl_op.function, cur_line, cur_col);
                        push_node(op->curl_op.point, cur_line, cur_col);
                        break;
                    case StampRoute::Laplacian:
                        push_node(op->laplacian_op.function, cur_line, cur_col);
                        push_node(op->laplacian_op.point, cur_line, cur_col);
                        break;
                    case StampRoute::DirectionalDeriv:
                        push_node(op->directional_deriv_op.function, cur_line, cur_col);
                        push_node(op->directional_deriv_op.point, cur_line, cur_col);
                        push_node(op->directional_deriv_op.direction, cur_line, cur_col);
                        break;
                    case StampRoute::Taylor:
                        push_node(op->taylor_op.function, cur_line, cur_col);
                        push_node(op->taylor_op.point, cur_line, cur_col);
                        push_node(op->taylor_op.order, cur_line, cur_col);
                        break;
                    case StampRoute::WithRegion:
                        push_array(op->with_region_op.body, op->with_region_op.num_body_exprs, cur_line, cur_col);
                        break;
                    case StampRoute::Owned:
                        push_node(op->owned_op.value, cur_line, cur_col);
                        break;
                    case StampRoute::Move:
                        push_node(op->move_op.value, cur_line, cur_col);
                        break;
                    case StampRoute::Shared:
                        push_node(op->shared_op.value, cur_line, cur_col);
                        break;
                    case StampRoute::WeakRef:
                        push_node(op->weak_ref_op.value, cur_line, cur_col);
                        break;
                    case StampRoute::Borrow:
                        push_node(op->borrow_op.value, cur_line, cur_col);
                        push_array(op->borrow_op.body, op->borrow_op.num_body_exprs, cur_line, cur_col);
                        break;
                    case StampRoute::CallWithValues:
                        push_node(op->call_with_values_op.producer, cur_line, cur_col);
                        push_node(op->call_with_values_op.consumer, cur_line, cur_col);
                        break;
                    case StampRoute::LetValues:
                        push_array(op->let_values_op.producers, op->let_values_op.num_bindings, cur_line, cur_col);
                        push_node(op->let_values_op.body, cur_line, cur_col);
                        break;
                    case StampRoute::CaseLambda:
                        push_array(op->case_lambda_op.clauses, op->case_lambda_op.num_clauses, cur_line, cur_col);
                        break;
                    case StampRoute::Parameterize:
                        push_array(op->parameterize_op.params, op->parameterize_op.num_bindings, cur_line, cur_col);
                        push_array(op->parameterize_op.values, op->parameterize_op.num_bindings, cur_line, cur_col);
                        push_node(op->parameterize_op.body, cur_line, cur_col);
                        break;
                    case StampRoute::LetSyntax:
                        push_node(op->let_syntax_op.body, cur_line, cur_col);
                        break;
                    case StampRoute::Leaf:
                        break;
                }
                break;
            }
            default:
                break;
        }
    }
}

/* Emit error with file:line:col + caret underline.
 * Falls back to plain eshkol_error if source text unavailable. */
// A type-family application whose head the parser does not know is read
// as a trial (see parseTypeExpression): an argument list that is not a type
// language phrase keeps the historical reading (the bare head name) instead
// of becoming a parse error. While a trial is running an error only marks
// the trial failed.
static thread_local int g_type_parse_trial_depth = 0;
static thread_local bool g_type_parse_trial_failed = false;

#define PARSE_ERROR_AT(tok, ...) do { \
    if (g_type_parse_trial_depth > 0) { g_type_parse_trial_failed = true; break; } \
    g_parse_had_error = true; \
    if (g_parse_source) { \
        eshkol_error_at(g_parse_filename.c_str(), (tok).line, (tok).column, \
                        g_parse_source, __VA_ARGS__); \
    } else { \
        eshkol_error(__VA_ARGS__); \
    } \
} while(0)

#define PARSE_WARN_AT(tok, ...) do { \
    if (g_parse_source) { \
        eshkol_warn_at(g_parse_filename.c_str(), (tok).line, (tok).column, \
                       g_parse_source, __VA_ARGS__); \
    } else { \
        eshkol_warn(__VA_ARGS__); \
    } \
} while(0)

// Stack space check: detect remaining stack and bail before overflow.
// Uses platform APIs to measure actual stack consumption rather than
// imposing an arbitrary depth limit.
/**
 * @brief Checks whether the current thread has enough remaining stack space
 * to safely resume a parser continuation.
 *
 * Uses platform-specific APIs (pthread stack introspection on macOS/Linux)
 * to measure how much of the thread's stack has actually been consumed,
 * rather than imposing an arbitrary recursion-depth limit. Reserves a fixed
 * @c STACK_SAFETY_MARGIN (64 KB) below the top of the stack.
 *
 * @return true if there is still more than the safety margin of stack space
 *         free (or the check is unsupported/unavailable on this platform,
 *         in which case it conservatively returns true); false if the
 *         thread is at risk of stack overflow and parsing should bail out.
 */
static bool check_stack_space() {
    // The measurement itself lives in inc/eshkol/core/stack_guard.h so the
    // front end, the bytecode VM's toolchain and every pass that stays
    // natively recursive ask the same question with the same 64 KB margin and
    // the same per-thread caching of the stack extent. The guard here is
    // unchanged in strength: same margin, same real-frame-address probe, same
    // conservative "yes" where a platform offers no way to ask.
    return eshkol_stack_headroom_ok() != 0;
}

struct Token {
    TokenType type;
    std::string value;
    size_t pos;
    uint32_t line;    // 1-based line number
    uint32_t column;  // 1-based column number
    // Set on a TOKEN_SYMBOL that was spelled with R7RS 7.1.1 vertical bars.
    // `value` already holds the DECODED name, so `|weird sym|` and a symbol
    // named "weird sym" are indistinguishable by value alone — which is
    // correct, because |foo| and foo denote the same identifier. The one
    // place the spelling still matters is `.`: bare `.` is the dotted-pair
    // delimiter, whereas `|.|` is an ordinary symbol whose name is ".".
    bool verbatim = false;
    // Position of this token in its tokenizer's tape (see SchemeTokenizer):
    // the order in which it was read. A list's opening `(` sits at the
    // index just before its head token.
    uint32_t index = 0;
    std::vector<eshkol::InterpolationSpan> interpolations{};
};

/**
 * @brief Is this token the bare `.` delimiter (R7RS 7.1.2 dotted pairs, and
 *        the rest-parameter marker in a lambda list)?
 *
 * A `.` written between bars is NOT the delimiter: `|.|` is production 2 of
 * the 7.1.1 <identifier> grammar and denotes an ordinary symbol whose name is
 * ".". Every site that gives `.` its delimiter meaning must therefore ask
 * this rather than comparing the token's value, which is identical in both
 * spellings.
 */
static inline bool token_is_dot_delimiter(const Token& token) {
    return token.type == TOKEN_SYMBOL && !token.verbatim && token.value == ".";
}

static bool parser_language_coverage_enabled() {
    static const bool enabled = [] {
        const char* dir = std::getenv("ESHKOL_LANGUAGE_COVERAGE_TRACE_DIR");
        return dir && *dir;
    }();
    return enabled;
}

static void trace_parser_dispatch(uint32_t line,
                                  uint32_t column,
                                  uint32_t operation,
                                  const char* name) {
    if (!parser_language_coverage_enabled()) return;
    eshkol_language_coverage_parse(
        g_parse_filename.c_str(), line, column, operation, name);
}

static void trace_parser_accept(uint32_t line,
                                uint32_t column,
                                uint32_t operation) {
    if (!parser_language_coverage_enabled()) return;
    eshkol_language_coverage_accept(
        g_parse_filename.c_str(), line, column, operation);
}

static void trace_parser_reject(uint32_t line,
                                uint32_t column,
                                uint32_t operation,
                                const char* name) {
    if (!parser_language_coverage_enabled()) return;
    eshkol_language_coverage_reject(
        g_parse_filename.c_str(), line, column, operation, name);
}

class SchemeTokenizer {
private:
    std::string input;
    size_t pos;
    size_t length;
    uint32_t line_;
    uint32_t column_;
    size_t line_start_;  // Position of current line start for column calculation
    std::vector<Token> pushback_buffer;  // Buffer for pushed back tokens
    bool fold_case_symbols_;
    std::vector<std::set<std::string>> macro_names_;
    std::set<std::string> declared_libraries_;
    // Every token this tokenizer has read, in reading order (ADR-0026). A
    // call keeps a reference into the tape, so the reader syntax of any
    // call can be recovered if the expander later finds its head is a
    // macro keyword (a forward reference, a macro another module or another
    // expansion defined). A copy (a lookahead) gets its own tape.
    std::shared_ptr<std::vector<Token>> tape_;

public:
    void noteLibrary(const std::string& name) { declared_libraries_.insert(name); }
    bool hasLibrary(const std::string& name) const {
        return declared_libraries_.count(name) != 0 ||
               (g_parser_library_names && g_parser_library_names->count(name));
    }
    const std::set<std::string>& formLibraries() const { return declared_libraries_; }
    void restoreFormLibraries(std::set<std::string> names) { declared_libraries_ = std::move(names); }
    void commitFormLibraries() const {
        if (g_parser_library_names)
            g_parser_library_names->insert(declared_libraries_.begin(), declared_libraries_.end());
    }

    SchemeTokenizer(const std::string& text, uint32_t start_line = 1,
                    uint32_t start_column = 1, bool fold_case_symbols = false)
        : input(text), pos(0), length(text.length()),
          line_(start_line), column_(start_column),
          line_start_(0), fold_case_symbols_(fold_case_symbols),
          macro_names_{g_parser_macro_names ? *g_parser_macro_names : std::set<std::string>{}},
          tape_(std::make_shared<std::vector<Token>>()) {}

    /** Replay @p tokens (an expansion) instead of lexing text. */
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
        if (macro_names_.size() == 1 && g_parser_macro_names)
            g_parser_macro_names->insert(name);
    }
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

    // Push a token back to be returned by the next nextToken() call
    void pushBack(const Token& token) {
        pushback_buffer.push_back(token);
    }

    // Peek at the next token without consuming it
    Token peekToken() {
        Token t = nextToken();
        pushBack(t);
        return t;
    }

    Token nextToken() {
        // First check pushback buffer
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
    Token lexToken() {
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
    
private:
    // A number token ends where an identifier would: at whitespace, a
    // parenthesis, a string or comment start, or a quotation character.
    static bool isNumberTokenDelimiter(char c) {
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
    bool tryReadNumberToken(size_t at, uint32_t tok_line, uint32_t tok_col, Token* out) {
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

    void skipWhitespace() {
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
    
    Token readString() {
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
    
    Token readNumber() {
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
    
    Token readBoolean() {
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
    Token readVerticalLineSymbol() {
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

    Token readSymbol() {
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
};

static ParserTask<eshkol_ast_t> parse_expression(SchemeTokenizer& tokenizer);

/**
 * @brief Builds an eshkol_ast_t string-literal node from a C++ string.
 *
 * Copies @p value into the AST string owner (ast_strings.h) and wires it into the
 * AST via eshkol_ast_make_string(), stamping the node with the given
 * source @p line and @p column for diagnostics.
 */
static eshkol_ast_t make_parser_string_ast(const std::string& value,
                                           uint32_t line,
                                           uint32_t column) {
    eshkol_ast_t ast = {};
    stamp_node(ast, line, column);
    eshkol_ast_make_string(&ast, eshkol_ast_string_copy(value), value.length() + 1);
    return ast;
}

/**
 * @brief Builds an ESHKOL_VAR AST node referencing the symbol @p name.
 *
 * Copies @p name into the AST string owner for ast.variable.id and
 * stamps the node with @p line / @p column.
 */
static eshkol_ast_t make_parser_var_ast(const char* name,
                                        uint32_t line,
                                        uint32_t column) {
    eshkol_ast_t ast = {};
    ast.type = ESHKOL_VAR;
    stamp_node(ast, line, column);
    ast.variable.id = eshkol_ast_strdup(name);
    ast.variable.data = nullptr;
    return ast;
}

/**
 * @brief Builds an ESHKOL_CALL_OP AST node calling the function named @p name
 * with the given @p args.
 *
 * Synthesizes a variable-reference AST node for @p name as the callee and
 * copies @p args into a heap-allocated array, producing the same shape a
 * parsed `(name arg...)` form would produce. Used by the parser to inject
 * synthetic calls (e.g. to helper procedures such as "list", "format",
 * "string-append") that don't come directly from source text.
 */
static eshkol_ast_t make_parser_call_ast(const char* name,
                                         const std::vector<eshkol_ast_t>& args,
                                         uint32_t line,
                                         uint32_t column) {
    eshkol_ast_t ast = {};
    ast.type = ESHKOL_OP;
    stamp_node(ast, line, column);
    ast.operation.op = ESHKOL_CALL_OP;
    ast.operation.call_op.func = eshkol::frontend::ast_storage_new<eshkol_ast_t>();
    *ast.operation.call_op.func = make_parser_var_ast(name, line, column);
    ast.operation.call_op.num_vars = args.size();
    if (!args.empty()) {
        ast.operation.call_op.variables = eshkol::frontend::ast_storage_new_array<eshkol_ast_t>(args.size());
        for (size_t i = 0; i < args.size(); i++) {
            ast.operation.call_op.variables[i] = args[i];
        }
    } else {
        ast.operation.call_op.variables = nullptr;
    }
    return ast;
}

/* ───────────────────────── Reader syntax for macros (ADR-0026) ─────────────
 *
 * A macro use and a syntax-rules transformer are kept as the datum the reader
 * produced (inc/eshkol/frontend/syntax_datum.h). Macro expansion rewrites
 * datums and re-parses the result through this same parser, so an expansion
 * means what the same text means anywhere else. */

/** @brief True if symbol @p token is spelled @p keyword, ignoring any syntax
 *         color (ADR-0026): keyword grammar inside a form recognises the
 *         spelling a template wrote, like head dispatch does. */
static bool token_is_keyword(const Token& token, const char* keyword) {
    return token.type == TOKEN_SYMBOL && eshkol_syntax_base_is(token.value.c_str(), keyword);
}

/** @brief Uncolored spelling of @p token's value. */
static std::string token_base(const Token& token) {
    return token.value.substr(0, eshkol_syntax_base_length(token.value.c_str()));
}

/** @brief Remove every syntax color from a symbol token (quoted data). */
static void decolor_symbol_token(Token& token) {
    if (token.type != TOKEN_SYMBOL) return;
    const size_t base = eshkol_syntax_base_length(token.value.c_str());
    if (base < token.value.size()) token.value.resize(base);
}

static eshkol::SyntaxDatum syntax_atom_from_token(const Token& token) {
    eshkol::SyntaxDatum datum;
    datum.kind = token.type == TOKEN_SYMBOL ? eshkol::SyntaxDatum::Kind::Symbol
                                            : eshkol::SyntaxDatum::Kind::Atom;
    datum.token_type = static_cast<int>(token.type);
    datum.text = token.value;
    datum.verbatim = token.verbatim;
    datum.interpolations = token.interpolations;
    datum.line = token.line;
    datum.column = token.column;
    return datum;
}

/**
 * @brief Read one datum whose first token is @p first; @p next yields the
 *        following tokens (a live tokenizer, or a recorded tape).
 * @return false (after reporting) on a malformed datum.
 */
template <typename NextToken>
static bool read_syntax_datum_from(NextToken& next, const Token& first,
                                   eshkol::SyntaxDatum& out) {
    using Kind = eshkol::SyntaxDatum::Kind;
    if (!check_stack_space()) {
        PARSE_ERROR_AT(first, "macro syntax nested too deeply");
        return false;
    }
    switch (first.type) {
        case TOKEN_EOF:
            PARSE_ERROR_AT(first, "unexpected end of input in macro syntax");
            return false;
        case TOKEN_RPAREN:
            PARSE_ERROR_AT(first, "unexpected ) in macro syntax");
            return false;
        case TOKEN_QUOTE:
        case TOKEN_BACKQUOTE:
        case TOKEN_COMMA:
        case TOKEN_COMMA_AT: {
            out = syntax_atom_from_token(first);
            out.kind = Kind::Prefix;
            out.items.emplace_back();
            return read_syntax_datum_from(next, next(), out.items.back());
        }
        case TOKEN_LPAREN:
        case TOKEN_VECTOR_START: {
            out = syntax_atom_from_token(first);
            out.kind = first.type == TOKEN_LPAREN ? Kind::List : Kind::Vector;
            while (true) {
                Token token = next();
                if (token.type == TOKEN_RPAREN) return true;
                if (out.kind == Kind::List && token_is_dot_delimiter(token) &&
                    !out.items.empty()) {
                    out.items.emplace_back();
                    if (!read_syntax_datum_from(next, next(), out.items.back()))
                        return false;
                    out.dotted = true;
                    Token close = next();
                    if (close.type != TOKEN_RPAREN) {
                        PARSE_ERROR_AT(close, "expected ) after dotted tail in macro syntax");
                        return false;
                    }
                    return true;
                }
                out.items.emplace_back();
                if (!read_syntax_datum_from(next, token, out.items.back())) return false;
            }
        }
        default:
            out = syntax_atom_from_token(first);
            return true;
    }
}

static bool read_syntax_datum(SchemeTokenizer& tokenizer, const Token& first,
                              eshkol::SyntaxDatum& out) {
    auto next = [&tokenizer]() { return tokenizer.nextToken(); };
    return read_syntax_datum_from(next, first, out);
}

/** @brief Append the tokens that spell @p datum to @p out, in reading order.
 *
 * This walk is natively recursive. The datum reader applies the same 64 KB
 * headroom margin at read time, so a datum READ from source cannot be deeper
 * than this walk can take; the guard here does not depend on that staying
 * true, so a datum from any other producer is reported rather than taking the
 * stack out. */
static void emit_syntax_tokens(const eshkol::SyntaxDatum& datum, std::vector<Token>& out) {
    using Kind = eshkol::SyntaxDatum::Kind;
    if (!check_stack_space()) {
        eshkol_error("macro syntax nested too deeply to spell out");
        return;
    }
    Token token{static_cast<TokenType>(datum.token_type), datum.text, 0,
                datum.line, datum.column};
    token.verbatim = datum.verbatim;
    token.interpolations = datum.interpolations;
    switch (datum.kind) {
        case Kind::Symbol:
            token.type = TOKEN_SYMBOL;
            out.push_back(token);
            return;
        case Kind::Atom:
            out.push_back(token);
            return;
        case Kind::Prefix:
            out.push_back(token);
            for (const auto& item : datum.items) emit_syntax_tokens(item, out);
            return;
        case Kind::List:
        case Kind::Vector: {
            if (datum.kind == Kind::List) {
                token.type = TOKEN_LPAREN;
                token.value = "(";
            }
            out.push_back(token);
            for (size_t i = 0; i < datum.items.size(); ++i) {
                if (datum.dotted && i + 1 == datum.items.size()) {
                    Token dot{TOKEN_SYMBOL, ".", 0, datum.items[i].line, datum.items[i].column};
                    out.push_back(dot);
                }
                emit_syntax_tokens(datum.items[i], out);
            }
            out.push_back(Token{TOKEN_RPAREN, ")", 0, datum.line, datum.column});
            return;
        }
    }
}

/* ── Algebraic-effect forms (ADR-0045) ──────────────────────────────────────
 * `define-effect`, `handle`, `handle-shallow` and `declare-effects` are
 * lowered by the one lowering both engines share (effect_syntax_core.h). This
 * adapter converts reader syntax to that neutral tree and back. Atoms keep the
 * datum they were read from (the lowering never makes new atoms); symbols and
 * lists the lowering introduces take the form's own position. */
static eshkol_syn* effect_datum_to_syn(const eshkol::SyntaxDatum& datum) {
    /* Natively recursive; same reasoning as emit_syntax_tokens above. */
    if (!check_stack_space()) {
        eshkol_error("effect form nested too deeply");
        return nullptr;
    }
    using Kind = eshkol::SyntaxDatum::Kind;
    eshkol_syn_kind kind = ESHKOL_SYN_ATOM;
    switch (datum.kind) {
        case Kind::Symbol: kind = ESHKOL_SYN_SYMBOL; break;
        case Kind::Atom: kind = ESHKOL_SYN_ATOM; break;
        case Kind::List: kind = ESHKOL_SYN_LIST; break;
        case Kind::Vector: kind = ESHKOL_SYN_VECTOR; break;
        case Kind::Prefix: kind = ESHKOL_SYN_PREFIX; break;
    }
    eshkol_syn* node = eshkol_syn_new(kind, datum.text.c_str(), &datum);
    if (!node) return nullptr;
    node->dotted = datum.dotted ? 1 : 0;
    for (const auto& item : datum.items) {
        if (!eshkol_syn_push(node, effect_datum_to_syn(item))) {
            eshkol_syn_free(node);
            return nullptr;
        }
    }
    return node;
}

static eshkol::SyntaxDatum effect_syn_to_datum(const eshkol_syn* node, uint32_t line,
                                               uint32_t column) {
    using Kind = eshkol::SyntaxDatum::Kind;
    const auto* origin = static_cast<const eshkol::SyntaxDatum*>(node->origin);
    eshkol::SyntaxDatum datum;
    if (origin && (node->kind == ESHKOL_SYN_ATOM || node->kind == ESHKOL_SYN_VECTOR ||
                   node->kind == ESHKOL_SYN_PREFIX || node->kind == ESHKOL_SYN_SYMBOL)) {
        datum.token_type = origin->token_type;
        datum.verbatim = origin->verbatim;
        datum.interpolations = origin->interpolations;
        datum.text = origin->text;
    }
    datum.line = origin ? origin->line : line;
    datum.column = origin ? origin->column : column;
    switch (node->kind) {
        case ESHKOL_SYN_SYMBOL: datum.kind = Kind::Symbol; datum.text = node->text; break;
        case ESHKOL_SYN_ATOM: datum.kind = Kind::Atom; break;
        case ESHKOL_SYN_PREFIX: datum.kind = Kind::Prefix; datum.text = node->text; break;
        case ESHKOL_SYN_LIST: datum.kind = Kind::List; datum.text = "("; break;
        case ESHKOL_SYN_VECTOR: datum.kind = Kind::Vector; break;
    }
    datum.dotted = node->dotted != 0;
    for (int i = 0; i < node->n_items; ++i)
        datum.items.push_back(effect_syn_to_datum(node->items[i], datum.line, datum.column));
    return datum;
}

/** @return 1 lowered into @p out, 0 not an effect form, -1 error in @p error. */
static int lower_effect_datum(const eshkol::SyntaxDatum& form, eshkol::SyntaxDatum& out,
                              std::string& error) {
    eshkol_syn* syn = effect_datum_to_syn(form);
    if (!syn) { error = "out of memory reading an effect form"; return -1; }
    if (eshkol_effect_form_of(syn) == ESHKOL_EFFECT_FORM_NONE) {
        eshkol_syn_free(syn);
        return 0;
    }
    char message[256];
    eshkol_syn* lowered = eshkol_effect_lower(syn, message, sizeof(message));
    eshkol_syn_free(syn);
    if (!lowered) { error = message; return -1; }
    out = effect_syn_to_datum(lowered, form.line, form.column);
    eshkol_syn_free(lowered);
    return 1;
}

/* Set when a form headed by an effect keyword turned out not to be one: the
 * re-parse of that same form is an ordinary call, not a second lowering. */
static thread_local bool g_effect_form_is_call = false;

/** @brief Read a `(syntax-rules [ellipsis] (literal ...) (pattern template) ...)`
 *         transformer whose opening `(` has been consumed. */
static bool read_syntax_rules(SchemeTokenizer& tokenizer, const Token& open,
                              eshkol_macro_def_t* macro, eshkol::MacroSyntax& syntax) {
    eshkol::SyntaxDatum spec;
    if (!read_syntax_datum(tokenizer, open, spec)) return false;
    if (spec.items.empty() || !spec.items[0].isSymbol() ||
        !eshkol_syntax_base_is(spec.items[0].text.c_str(), "syntax-rules")) {
        PARSE_ERROR_AT(open, "only syntax-rules transformers are supported");
        return false;
    }
    size_t next = 1;
    if (next < spec.items.size() && spec.items[next].isSymbol()) {
        syntax.ellipsis = spec.items[next].text;   // R7RS 4.3.2 custom ellipsis
        ++next;
    }
    if (next >= spec.items.size() || !spec.items[next].isList() || spec.items[next].dotted) {
        PARSE_ERROR_AT(open, "syntax-rules requires a literals list");
        return false;
    }
    for (const auto& literal : spec.items[next].items) {
        if (!literal.isSymbol()) {
            PARSE_ERROR_AT(open, "syntax-rules literals must be identifiers");
            return false;
        }
        syntax.literals.push_back(literal.text);
    }
    for (++next; next < spec.items.size(); ++next) {
        auto& rule = spec.items[next];
        if (!rule.isList() || rule.dotted || rule.items.size() != 2 ||
            !rule.items[0].isList() || rule.items[0].items.empty()) {
            PARSE_ERROR_AT(open, "syntax-rules rule must be ((keyword pattern ...) template)");
            return false;
        }
        syntax.rules.emplace_back(std::move(rule.items[0]), std::move(rule.items[1]));
    }
    macro->literals = nullptr;
    macro->num_literals = syntax.literals.size();
    if (!syntax.literals.empty()) {
        macro->literals = eshkol::frontend::ast_storage_new_array<char*>(syntax.literals.size());
        for (size_t i = 0; i < syntax.literals.size(); ++i)
            macro->literals[i] = eshkol_ast_strdup(syntax.literals[i].c_str());
    }
    // The rules live in the syntax table (syntax_macro()), as reader syntax;
    // the public record carries the keyword and literals only.
    macro->rules = nullptr;
    macro->num_rules = 0;
    return true;
}

struct KeywordFormal {
    std::string keyword;
    std::string parameter;
    uint32_t line;
    uint32_t column;
};

/**
 * @brief Generates a unique synthetic parameter name for the "rest" argument
 * that collects keyword arguments not bound to an explicit formal.
 *
 * The name is derived from @p line and @p column so it cannot collide with
 * any other synthetic or user-written identifier at a different source
 * location.
 */
static std::string make_keyword_rest_name(uint32_t line, uint32_t column) {
    return ESHKOL_SYNTAX_DESUGAR_PREFIX "kw_rest_" + std::to_string(line) + "_" +
           std::to_string(column);
}

/**
 * @brief Checks whether @p keyword already appears among @p formals.
 *
 * Used to detect duplicate `#:keyword` formal parameters in a lambda/define
 * argument list.
 */
static bool has_keyword_formal(const std::vector<KeywordFormal>& formals,
                               const std::string& keyword) {
    for (const KeywordFormal& formal : formals) {
        if (formal.keyword == keyword) return true;
    }
    return false;
}

/**
 * @brief Builds an AST node equivalent to `(quote name)` for the symbol
 * @p name.
 *
 * Wraps a synthesized ESHKOL_VAR node for @p name in an ESHKOL_QUOTE_OP,
 * so the symbol evaluates to itself rather than being looked up as a
 * variable. Used e.g. to embed keyword-formal names as quoted symbol
 * literals in synthesized validation calls.
 */
static eshkol_ast_t make_parser_quoted_symbol_ast(const std::string& name,
                                                  uint32_t line,
                                                  uint32_t column) {
    eshkol_ast_t sym_var = make_parser_var_ast(name.c_str(), line, column);

    eshkol_ast_t ast = {};
    ast.type = ESHKOL_OP;
    stamp_node(ast, line, column);
    ast.operation.op = ESHKOL_QUOTE_OP;
    ast.operation.call_op.func = nullptr;
    ast.operation.call_op.num_vars = 1;
    ast.operation.call_op.variables = eshkol::frontend::ast_storage_new_array<eshkol_ast_t>(1);
    ast.operation.call_op.variables[0] = sym_var;
    return ast;
}

/**
 * @brief Builds a `(list 'kw1 'kw2 ...)` AST node enumerating the allowed
 * keywords from @p formals.
 *
 * Used to synthesize the second argument of a `(__keyword-args-validate
 * rest allowed-list)` call so unrecognized `#:keyword` arguments can be
 * rejected at run time.
 */
static eshkol_ast_t make_keyword_allowed_list_ast(
    const std::vector<KeywordFormal>& formals,
    uint32_t line,
    uint32_t column) {
    std::vector<eshkol_ast_t> args;
    args.reserve(formals.size());
    for (const KeywordFormal& formal : formals) {
        args.push_back(make_parser_quoted_symbol_ast(formal.keyword,
                                                     formal.line,
                                                     formal.column));
    }
    return make_parser_call_ast("list", args, line, column);
}

/**
 * @brief Builds a single `(name . value)` cons-cell AST node representing
 * one let-binding.
 *
 * @p name becomes an ESHKOL_VAR node stored in the car; @p value (already
 * a parsed/synthesized AST) is stored in the cdr.
 */
static eshkol_ast_t make_parser_binding_ast(const char* name,
                                            eshkol_ast_t value,
                                            uint32_t line,
                                            uint32_t column) {
    eshkol_ast_t binding = {};
    binding.type = ESHKOL_CONS;
    stamp_node(binding, line, column);
    binding.cons_cell.car = eshkol::frontend::ast_storage_new<eshkol_ast_t>();
    *binding.cons_cell.car = make_parser_var_ast(name, line, column);
    binding.cons_cell.cdr = eshkol::frontend::ast_storage_new<eshkol_ast_t>();
    *binding.cons_cell.cdr = value;
    return binding;
}

/**
 * @brief Wraps @p body in a synthesized `let` that destructures keyword
 * arguments (`#:key val ...`) collected in @p rest_param into their
 * matching @p formals.
 *
 * For each keyword formal, generates a binding that calls the
 * `__keyword-arg` helper against @p rest_param to fetch that keyword's
 * value. When @p validate_rest is true, prepends a call to
 * `__keyword-args-validate` (via an ESHKOL_SEQUENCE_OP) that raises an
 * error if @p rest_param contains any keyword not present in @p formals.
 * If @p formals is empty, returns @p body unchanged.
 *
 * @param formals        Keyword formal parameters to bind (keyword name,
 *                        local parameter name, and source location).
 * @param rest_param      Name of the synthetic rest-argument variable
 *                        (see make_keyword_rest_name()) holding the raw
 *                        keyword-argument list at run time.
 * @param body            Original lambda/define body to wrap.
 * @param validate_rest   Whether to emit a run-time check rejecting
 *                        unknown keywords.
 * @param line, column    Source location used for the synthesized nodes.
 * @return The original @p body when there are no keyword formals,
 *         otherwise a synthesized ESHKOL_LET_OP node.
 */
static eshkol_ast_t wrap_keyword_formal_body(
    const std::vector<KeywordFormal>& formals,
    const char* rest_param,
    eshkol_ast_t body,
    bool validate_rest,
    uint32_t line,
    uint32_t column) {
    if (formals.empty()) return body;

    eshkol_ast_t ast = {};
    ast.type = ESHKOL_OP;
    stamp_node(ast, line, column);
    ast.operation.op = ESHKOL_LET_OP;
    ast.operation.let_op.num_bindings = formals.size();
    ast.operation.let_op.bindings = eshkol::frontend::ast_storage_new_array<eshkol_ast_t>(formals.size());
    ast.operation.let_op.name = nullptr;
    ast.operation.let_op.binding_types = nullptr;

    for (size_t i = 0; i < formals.size(); i++) {
        const KeywordFormal& formal = formals[i];
        std::vector<eshkol_ast_t> args;
        args.push_back(make_parser_var_ast(rest_param, formal.line, formal.column));
        args.push_back(make_parser_quoted_symbol_ast(formal.keyword,
                                                     formal.line,
                                                     formal.column));
        eshkol_ast_t value =
            make_parser_call_ast("__keyword-arg", args, formal.line, formal.column);
        ast.operation.let_op.bindings[i] =
            make_parser_binding_ast(formal.parameter.c_str(), value,
                                    formal.line, formal.column);
    }

    if (validate_rest) {
        std::vector<eshkol_ast_t> validation_args;
        validation_args.push_back(make_parser_var_ast(rest_param, line, column));
        validation_args.push_back(make_keyword_allowed_list_ast(formals, line, column));
        eshkol_ast_t validation =
            make_parser_call_ast("__keyword-args-validate", validation_args, line, column);

        eshkol_ast_t sequence = {};
        sequence.type = ESHKOL_OP;
        stamp_node(sequence, line, column);
        sequence.operation.op = ESHKOL_SEQUENCE_OP;
        sequence.operation.sequence_op.num_expressions = 2;
        sequence.operation.sequence_op.expressions = eshkol::frontend::ast_storage_new_array<eshkol_ast_t>(2);
        sequence.operation.sequence_op.expressions[0] = validation;
        sequence.operation.sequence_op.expressions[1] = body;
        body = sequence;
    }

    ast.operation.let_op.body = eshkol::frontend::ast_storage_new<eshkol_ast_t>();
    *ast.operation.let_op.body = body;
    return ast;
}

/**
 * @brief Returns true if @p value is empty or contains only whitespace
 * characters.
 */
static bool is_blank_string(const std::string& value) {
    for (char c : value) {
        if (!std::isspace(static_cast<unsigned char>(c))) return false;
    }
    return true;
}

/**
 * @brief Parses the Scheme expression embedded in a `~{...}`-style string
 * interpolation placeholder and wraps it in a `(format "~a" expr)` call.
 *
 * @p source is the raw text between the interpolation delimiters. Rejects
 * blank/empty expressions and expressions that don't parse to exactly one
 * complete form (any trailing tokens after the first expression are an
 * error). @p token is used only for diagnostic source-location reporting.
 *
 * @return The synthesized `(format "~a" expr)` call AST, or an
 *         ESHKOL_INVALID node (with an error already reported) on failure.
 */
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

// Forward declarations
static ParserTask<eshkol_ast_t> parse_quoted_data(SchemeTokenizer& tokenizer);
static ParserTask<eshkol_ast_t> parse_quoted_data_with_token(SchemeTokenizer& tokenizer, Token token);
static ParserTask<eshkol_ast_t> parse_quoted_list_internal(SchemeTokenizer& tokenizer);
static ParserTask<hott_type_expr_t*> parseTypeExpression(SchemeTokenizer& tokenizer);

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
static hott_type_expr_t* parsePrimitiveType(const std::string& spelled) {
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
static bool parseIndexLiteralToken(const Token& token, int64_t& out) {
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
    TypeParseTrialScope() { ++g_type_parse_trial_depth; }
    ~TypeParseTrialScope() { --g_type_parse_trial_depth; }
};

static ParserTask<hott_type_expr_t*> parseTypeExpression(SchemeTokenizer& tokenizer) {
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
                    const bool outer_failed = g_type_parse_trial_failed;
                    g_type_parse_trial_failed = false;
                    while (replay.peekToken().type != TOKEN_EOF) {
                        hott_type_expr_t* arg = (co_await parseTypeExpression(replay));
                        if (!arg || g_type_parse_trial_failed) {
                            ok = false;
                            break;
                        }
                        args.push_back(arg);
                    }
                    g_type_parse_trial_failed = outer_failed;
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

// Parse quoted data - allows any expression including data lists like (1 2 3)
// Helper: build a (cons car cdr) CALL_OP node used by both quoted and
// quasiquoted list parsers when they encounter a dotted-pair tail.
/**
 * @brief Builds a `(cons @p car_ast @p cdr_ast)` CALL_OP AST node.
 *
 * Shared helper used by the quoted- and quasiquoted-list parsers to
 * represent a dotted-pair tail, e.g. `'(a b . c)` lowers to
 * `(cons a (cons b c))`.
 */
static eshkol_ast_t make_cons_call(eshkol_ast_t car_ast, eshkol_ast_t cdr_ast) {
    eshkol_ast_t ast = {};
    ast.type = ESHKOL_OP;
    stamp_node(ast, car_ast.line, car_ast.column);
    ast.operation.op = ESHKOL_CALL_OP;
    ast.operation.call_op.func = eshkol::frontend::ast_storage_new<eshkol_ast_t>();
    ast.operation.call_op.func->type = ESHKOL_VAR;
    stamp_node(*ast.operation.call_op.func, car_ast.line, car_ast.column);
    ast.operation.call_op.func->variable.id = eshkol_ast_strdup("cons");
    ast.operation.call_op.func->variable.data = nullptr;
    ast.operation.call_op.num_vars = 2;
    ast.operation.call_op.variables = eshkol::frontend::ast_storage_new_array<eshkol_ast_t>(2);
    ast.operation.call_op.variables[0] = car_ast;
    ast.operation.call_op.variables[1] = cdr_ast;
    return ast;
}

// This is called AFTER consuming the opening token (QUOTE or first element of quote form)
/**
 * @brief Reads the next token and parses it as a quoted datum, e.g. the body of `'expr` or `(quote expr)`.
 *
 * Thin wrapper around parse_quoted_data_with_token() for callers that have
 * not yet consumed the datum's first token.
 */
static ParserTask<eshkol_ast_t> parse_quoted_data(SchemeTokenizer& tokenizer) {
    Token token = tokenizer.nextToken();
    co_return (co_await parse_quoted_data_with_token(tokenizer, token));
}

// Parse quoted data when we already have the first token
/**
 * @brief Parses a quoted datum whose first token, @p token, has already been consumed.
 *
 * Dispatches on @p token: `(` begins a (possibly dotted) quoted list via
 * parse_quoted_list_internal(); `#(` begins a quoted vector literal
 * (R7RS 7.1.2 `<vector>` is a `<datum>`) parsed into a 1-D ESHKOL_TENSOR_OP
 * of quoted elements; a nested quote / quasiquote / unquote / unquote-splicing
 * token recurses and wraps the result in the matching homoiconic op node
 * (inside a quote those markers are DATA, so `'(a ,b)` is the two-element list
 * `(a (unquote b))`); anything else is parsed as a literal atom via
 * parse_atom(). Unlike expression parsing, quoted data is treated as literal —
 * symbols and lists are not evaluated as calls.
 *
 * ESH-0229-residue: this dispatch used to be a bare
 * `if (LPAREN) … else parse_atom(token)`, the same partial-dispatch shape that
 * #229 fixed in the `and` / `or` argument loops. `parse_atom` has no case for
 * TOKEN_VECTOR_START / TOKEN_BACKQUOTE / TOKEN_COMMA / TOKEN_COMMA_AT, so it
 * returned an empty node and left the datum's own tokens in the stream. When
 * those leftovers happened to balance — `'#()` in `(or x '#())`, whose only
 * leftover is the `)` the enclosing form wanted anyway — the program compiled
 * and ran with exit 0 while the quoted datum had silently become `()`: the
 * function body `(or x '#())` answered `()` for every input, including `(g 7)`.
 * When they did not balance, the whole rest of the file was swallowed and the
 * compile failed with "source parsing failed". One partial dispatch, two
 * failure modes; the fix is to give every legal datum token a real branch.
 */
static ParserTask<eshkol_ast_t> parse_quoted_data_with_token(SchemeTokenizer& tokenizer, Token token) {
    if (token.type == TOKEN_LPAREN) {
        // Parse a list without requiring a symbol as first element
        co_return (co_await parse_quoted_list_internal(tokenizer));
    } else if (token.type == TOKEN_VECTOR_START) {
        // Quoted vector literal: '#(1 two "three"). R7RS 7.1.2 makes a vector
        // a datum, so its elements are quoted data (symbols stay symbols, not
        // variable references) and nesting is arbitrary. Represented as the
        // same 1-D TENSOR_OP the quasiquote reader builds, which
        // codegenQuotedOperation materialises into a Scheme vector.
        std::vector<eshkol_ast_t> elements;
        while (true) {
            Token elem_token = tokenizer.nextToken();
            if (elem_token.type == TOKEN_RPAREN) break;
            if (elem_token.type == TOKEN_EOF) {
                PARSE_ERROR_AT(elem_token,
                    "unexpected end of input in quoted vector #(...)");
                co_return {.type = ESHKOL_INVALID};
            }
            eshkol_ast_t elem = (co_await parse_quoted_data_with_token(tokenizer, elem_token));
            if (elem.type == ESHKOL_INVALID) co_return elem;
            elements.push_back(elem);
        }
        eshkol_ast_t ast = {};
        ast.type = ESHKOL_OP;
        stamp_node(ast, token.line, token.column);
        ast.operation.op = ESHKOL_TENSOR_OP;
        ast.operation.tensor_op.num_dimensions = 1;
        ast.operation.tensor_op.dimensions = eshkol::frontend::ast_storage_new_array<uint64_t>(1);
        ast.operation.tensor_op.dimensions[0] = elements.size();
        ast.operation.tensor_op.total_elements = elements.size();
        ast.operation.tensor_op.elements =
            elements.empty() ? nullptr : eshkol::frontend::ast_storage_new_array<eshkol_ast_t>(elements.size());
        for (size_t i = 0; i < elements.size(); i++) {
            ast.operation.tensor_op.elements[i] = elements[i];
        }
        co_return ast;
    } else if (token.type == TOKEN_QUOTE ||
               token.type == TOKEN_BACKQUOTE ||
               token.type == TOKEN_COMMA ||
               token.type == TOKEN_COMMA_AT) {
        // Nested reader macro inside quoted data. All four are DATA here, not
        // evaluation: R7RS 4.1.2 says `''a` reads as `(quote a)`, and by the
        // same rule `'(a ,b)` reads as `(a (unquote b))`. Wrap the inner datum
        // in the matching homoiconic op — codegenQuotedOperation renders each
        // as the two-element list `(<tag> <datum>)`.
        eshkol_ast_t inner = (co_await parse_quoted_data(tokenizer));
        if (inner.type == ESHKOL_INVALID) co_return inner;
        eshkol_ast_t ast = {};
        ast.type = ESHKOL_OP;
        stamp_node(ast, token.line, token.column);
        ast.operation.op =
            token.type == TOKEN_QUOTE     ? ESHKOL_QUOTE_OP :
            token.type == TOKEN_BACKQUOTE ? ESHKOL_QUASIQUOTE_OP :
            token.type == TOKEN_COMMA     ? ESHKOL_UNQUOTE_OP :
                                            ESHKOL_UNQUOTE_SPLICING_OP;
        ast.operation.call_op.func = nullptr;
        ast.operation.call_op.num_vars = 1;
        ast.operation.call_op.variables = eshkol::frontend::ast_storage_new_array<eshkol_ast_t>(1);
        ast.operation.call_op.variables[0] = inner;
        co_return ast;
    } else {
        // Atom. A symbol in data never carries a syntax color (ADR-0026):
        // quoted operands may be caller syntax an outer template colored.
        decolor_symbol_token(token);
        co_return (co_await parse_atom(token));
    }
}

// Parse a quoted list - called after consuming '('
// Handles both proper lists '(a b c) and dotted/improper lists '(a b . c).
/**
 * @brief Parses the elements of a quoted list after the opening `(` has been consumed.
 *
 * Handles both proper lists `'(a b c)`, which are built as a `(list a b c)`
 * CALL_OP node, and dotted/improper lists `'(a b . c)` (R7RS 7.1.2), which
 * are built as a right-nested chain of make_cons_call() nodes:
 * `(cons a (cons b c))`. Each element is parsed recursively so quoted data
 * can nest arbitrarily.
 *
 * @return The resulting list AST, or an ESHKOL_INVALID node on a malformed
 *         dotted pair or unexpected end of input.
 */
static ParserTask<eshkol_ast_t> parse_quoted_list_internal(SchemeTokenizer& tokenizer) {
    std::vector<eshkol_ast_t> elements;
    bool has_dot_tail = false;
    eshkol_ast_t dot_tail;

    while (true) {
        Token inner_token = tokenizer.nextToken();
        if (inner_token.type == TOKEN_RPAREN) break;
        if (inner_token.type == TOKEN_EOF) {
            PARSE_ERROR_AT(inner_token, "unexpected end of input in quoted list");
            co_return {.type = ESHKOL_INVALID};
        }

        // R7RS §7.1.2 — a bare '.' between datums introduces a dotted pair.
        // '(a b . c) means (cons a (cons b c)), NOT (list a b (symbol ".") c).
        if (token_is_dot_delimiter(inner_token)) {
            dot_tail = (co_await parse_quoted_data(tokenizer));
            if (dot_tail.type == ESHKOL_INVALID) co_return dot_tail;
            Token close = tokenizer.nextToken();
            if (close.type != TOKEN_RPAREN) {
                PARSE_ERROR_AT(close, "expected ')' after dotted pair tail — only one datum may follow '.'");
                co_return {.type = ESHKOL_INVALID};
            }
            has_dot_tail = true;
            break;
        }

        // Recursively parse each element (handles arbitrary nesting)
        eshkol_ast_t elem = (co_await parse_quoted_data_with_token(tokenizer, inner_token));
        if (elem.type == ESHKOL_INVALID) {
            co_return elem;
        }
        elements.push_back(elem);
    }

    if (has_dot_tail) {
        // Build right-nested cons chain: (cons e0 (cons e1 ... (cons eN dot_tail)...))
        eshkol_ast_t result = dot_tail;
        for (int i = (int)elements.size() - 1; i >= 0; i--) {
            result = make_cons_call(elements[i], result);
        }
        co_return result;
    }

    // Proper list — build as (list e0 e1 ... eN)
    const uint32_t list_line = elements.empty() ? 0 : elements[0].line;
    const uint32_t list_col = elements.empty() ? 0 : elements[0].column;
    eshkol_ast_t ast = {};
    ast.type = ESHKOL_OP;
    stamp_node(ast, list_line, list_col);
    ast.operation.op = ESHKOL_CALL_OP;
    ast.operation.call_op.func = eshkol::frontend::ast_storage_new<eshkol_ast_t>();
    ast.operation.call_op.func->type = ESHKOL_VAR;
    stamp_node(*ast.operation.call_op.func, list_line, list_col);
    ast.operation.call_op.func->variable.id = eshkol_ast_strdup("list");
    ast.operation.call_op.func->variable.data = nullptr;
    ast.operation.call_op.num_vars = elements.size();
    if (elements.size() > 0) {
        ast.operation.call_op.variables = eshkol::frontend::ast_storage_new_array<eshkol_ast_t>(elements.size());
        for (size_t i = 0; i < elements.size(); i++) {
            ast.operation.call_op.variables[i] = elements[i];
        }
    } else {
        ast.operation.call_op.variables = nullptr;
    }
    co_return ast;
}

// Forward declarations for quasiquote parsing
static ParserTask<eshkol_ast_t> parse_quasiquoted_data(SchemeTokenizer& tokenizer);
static ParserTask<eshkol_ast_t> parse_quasiquoted_data_with_token(SchemeTokenizer& tokenizer, Token token);
static ParserTask<eshkol_ast_t> parse_quasiquoted_list_internal(SchemeTokenizer& tokenizer);

// Forward declaration for parse_expression, needed because ,expr / ,@expr
// escape from data-mode back to expression-mode per R7RS §4.2.8.
static ParserTask<eshkol_ast_t> parse_expression(SchemeTokenizer& tokenizer);

// Parse quasiquoted data - similar to quoted data but handles unquote/unquote-splicing
/**
 * @brief Reads the next token and parses it as a quasiquoted datum, e.g. the body of `` `expr `` or `(quasiquote expr)`.
 *
 * Thin wrapper around parse_quasiquoted_data_with_token() for callers that
 * have not yet consumed the datum's first token.
 */
static ParserTask<eshkol_ast_t> parse_quasiquoted_data(SchemeTokenizer& tokenizer) {
    Token token = tokenizer.nextToken();
    co_return (co_await parse_quasiquoted_data_with_token(tokenizer, token));
}

// Parse quasiquoted data when we already have the first token
/**
 * @brief Parses a quasiquoted datum whose first token, @p token, has already been consumed.
 *
 * Extends parse_quoted_data_with_token() with R7RS §4.2.8 quasiquote
 * escapes: `(` recurses into parse_quasiquoted_list_internal(); `#(` parses
 * a quasiquoted vector literal into a 1-D ESHKOL_TENSOR_OP whose elements
 * may themselves contain unquotes; `,expr` / `,@expr` (TOKEN_COMMA /
 * TOKEN_COMMA_AT) escape back to full expression-mode parsing via
 * parse_expression() and become ESHKOL_UNQUOTE_OP / ESHKOL_UNQUOTE_SPLICING_OP
 * nodes (their bodies are evaluated, not treated as literal data); a nested
 * backquote recurses as a nested ESHKOL_QUASIQUOTE_OP; anything else is a
 * literal atom.
 */
static ParserTask<eshkol_ast_t> parse_quasiquoted_data_with_token(SchemeTokenizer& tokenizer, Token token) {
    if (token.type == TOKEN_LPAREN) {
        // Parse a list without requiring a symbol as first element
        co_return (co_await parse_quasiquoted_list_internal(tokenizer));
    } else if (token.type == TOKEN_VECTOR_START) {
        // Quasiquoted vector: `#(1 ,(+ 2 2) 3). R7RS §4.2.8 allows unquote /
        // unquote-splicing inside a vector template. Parse each element as
        // quasiquoted data (so ,expr / ,@expr become UNQUOTE(_SPLICING)_OP)
        // and store them as a 1-D TENSOR_OP. codegenQuasiquote recognises the
        // TENSOR_OP and materialises a Scheme vector, evaluating the unquotes.
        std::vector<eshkol_ast_t> elements;
        while (true) {
            Token elem_token = tokenizer.nextToken();
            if (elem_token.type == TOKEN_RPAREN) break;
            if (elem_token.type == TOKEN_EOF) {
                PARSE_ERROR_AT(elem_token,
                    "unexpected end of input in quasiquoted vector #(...)");
                co_return {.type = ESHKOL_INVALID};
            }
            eshkol_ast_t elem = (co_await parse_quasiquoted_data_with_token(tokenizer, elem_token));
            if (elem.type == ESHKOL_INVALID) co_return elem;
            elements.push_back(elem);
        }
        eshkol_ast_t ast = {};
        ast.type = ESHKOL_OP;
        stamp_node(ast, token.line, token.column);
        ast.operation.op = ESHKOL_TENSOR_OP;
        ast.operation.tensor_op.num_dimensions = 1;
        ast.operation.tensor_op.dimensions = eshkol::frontend::ast_storage_new_array<uint64_t>(1);
        ast.operation.tensor_op.dimensions[0] = elements.size();
        ast.operation.tensor_op.total_elements = elements.size();
        ast.operation.tensor_op.elements =
            elements.empty() ? nullptr : eshkol::frontend::ast_storage_new_array<eshkol_ast_t>(elements.size());
        for (size_t i = 0; i < elements.size(); i++) {
            ast.operation.tensor_op.elements[i] = elements[i];
        }
        co_return ast;
    } else if (token.type == TOKEN_COMMA) {
        // Unquote: ,expr escapes back to full expression mode. R7RS §4.2.8
        // says the body of an unquote is evaluated, so parse it the same way
        // we'd parse any other expression — `parse_quasiquoted_data` would
        // instead treat `(* y 2)` as literal data, producing a
        // (list * y 2) form rather than a multiplication.
        trace_parser_dispatch(token.line, token.column,
                              static_cast<uint32_t>(ESHKOL_UNQUOTE_OP),
                              "unquote");
        eshkol_ast_t inner = (co_await parse_expression(tokenizer));
        eshkol_ast_t ast = {};
        ast.type = ESHKOL_OP;
        stamp_node(ast, token.line, token.column);
        ast.operation.op = ESHKOL_UNQUOTE_OP;
        ast.operation.call_op.func = nullptr;
        ast.operation.call_op.num_vars = 1;
        ast.operation.call_op.variables = eshkol::frontend::ast_storage_new_array<eshkol_ast_t>(1);
        ast.operation.call_op.variables[0] = inner;
        co_return ast;
    } else if (token.type == TOKEN_COMMA_AT) {
        // Unquote-splicing: ,@expr — same escape-to-expression rule as comma.
        trace_parser_dispatch(token.line, token.column,
                              static_cast<uint32_t>(ESHKOL_UNQUOTE_SPLICING_OP),
                              "unquote-splicing");
        eshkol_ast_t inner = (co_await parse_expression(tokenizer));
        eshkol_ast_t ast = {};
        ast.type = ESHKOL_OP;
        stamp_node(ast, token.line, token.column);
        ast.operation.op = ESHKOL_UNQUOTE_SPLICING_OP;
        ast.operation.call_op.func = nullptr;
        ast.operation.call_op.num_vars = 1;
        ast.operation.call_op.variables = eshkol::frontend::ast_storage_new_array<eshkol_ast_t>(1);
        ast.operation.call_op.variables[0] = inner;
        co_return ast;
    } else if (token.type == TOKEN_QUOTE) {
        // Nested quote inside quasiquote
        eshkol_ast_t quoted = (co_await parse_quoted_data(tokenizer));
        eshkol_ast_t ast = {};
        ast.type = ESHKOL_OP;
        stamp_node(ast, token.line, token.column);
        ast.operation.op = ESHKOL_QUOTE_OP;
        ast.operation.call_op.func = nullptr;
        ast.operation.call_op.num_vars = 1;
        ast.operation.call_op.variables = eshkol::frontend::ast_storage_new_array<eshkol_ast_t>(1);
        ast.operation.call_op.variables[0] = quoted;
        co_return ast;
    } else if (token.type == TOKEN_BACKQUOTE) {
        // Nested quasiquote
        eshkol_ast_t inner = (co_await parse_quasiquoted_data(tokenizer));
        eshkol_ast_t ast = {};
        ast.type = ESHKOL_OP;
        stamp_node(ast, token.line, token.column);
        ast.operation.op = ESHKOL_QUASIQUOTE_OP;
        ast.operation.call_op.func = nullptr;
        ast.operation.call_op.num_vars = 1;
        ast.operation.call_op.variables = eshkol::frontend::ast_storage_new_array<eshkol_ast_t>(1);
        ast.operation.call_op.variables[0] = inner;
        co_return ast;
    } else {
        // Atom. A symbol in data never carries a syntax color (ADR-0026):
        // quoted operands may be caller syntax an outer template colored.
        decolor_symbol_token(token);
        co_return (co_await parse_atom(token));
    }
}

// Parse a quasiquoted list - called after consuming '('
/**
 * @brief Parses the elements of a quasiquoted list after the opening `(` has been consumed.
 *
 * First checks for the long-form spellings `(unquote e)`,
 * `(unquote-splicing e)`, `(quasiquote e)`, and `(quote e)`, which R7RS
 * §4.2.8 requires to behave identically to the `,e` / `,@e` / `` `e `` / `'e`
 * reader sugar; if none match, the head token is pushed back and the list
 * is parsed as an ordinary (possibly dotted) quasiquoted list via
 * parse_quasiquoted_data_with_token(), mirroring parse_quoted_list_internal()
 * but preserving unquote/unquote-splicing escapes and building dotted
 * tails with make_cons_call().
 *
 * @return The resulting list (or long-form escape) AST, or an
 *         ESHKOL_INVALID node on malformed input.
 */
static ParserTask<eshkol_ast_t> parse_quasiquoted_list_internal(SchemeTokenizer& tokenizer) {
    std::vector<eshkol_ast_t> elements;
    bool has_dot_tail = false;
    eshkol_ast_t dot_tail;

    // Long-form (unquote e) / (unquote-splicing e) / (quasiquote e) /
    // (quote e) inside quasiquoted data. R7RS §4.2.8: `(a (unquote e) c) is
    // identical to `(a ,e c) — the list spellings must behave exactly like the
    // ,/,@/`/' reader sugar. The quasiquote data parser previously only
    // recognised the sugar tokens, so the long forms survived as literal
    // (unquote e) list data and were never interpolated (ESH-0094 / EM-4).
    {
        Token head = tokenizer.nextToken();
        if (head.type == TOKEN_SYMBOL &&
            (token_is_keyword(head, "unquote") || token_is_keyword(head, "unquote-splicing") ||
             token_is_keyword(head, "quasiquote") || token_is_keyword(head, "quote"))) {
            eshkol_ast_t ast = {};
            ast.type = ESHKOL_OP;
            stamp_node(ast, head.line, head.column);
            ast.operation.call_op.func = nullptr;
            ast.operation.call_op.num_vars = 1;
            ast.operation.call_op.variables = eshkol::frontend::ast_storage_new_array<eshkol_ast_t>(1);
            if (token_is_keyword(head, "unquote")) {
                // Active unquote — its body is evaluated (same as ,expr).
                ast.operation.op = ESHKOL_UNQUOTE_OP;
                trace_parser_dispatch(
                    head.line, head.column,
                    static_cast<uint32_t>(ESHKOL_UNQUOTE_OP), "unquote");
                ast.operation.call_op.variables[0] = (co_await parse_expression(tokenizer));
            } else if (token_is_keyword(head, "unquote-splicing")) {
                ast.operation.op = ESHKOL_UNQUOTE_SPLICING_OP;
                trace_parser_dispatch(
                    head.line, head.column,
                    static_cast<uint32_t>(ESHKOL_UNQUOTE_SPLICING_OP),
                    "unquote-splicing");
                ast.operation.call_op.variables[0] = (co_await parse_expression(tokenizer));
            } else if (token_is_keyword(head, "quasiquote")) {
                // Nested quasiquote — keep parsing as quasiquoted data (same
                // as the `expr sugar); codegen renders it as literal data.
                ast.operation.op = ESHKOL_QUASIQUOTE_OP;
                ast.operation.call_op.variables[0] = (co_await parse_quasiquoted_data(tokenizer));
            } else { // quote
                ast.operation.op = ESHKOL_QUOTE_OP;
                ast.operation.call_op.variables[0] = (co_await parse_quoted_data(tokenizer));
            }
            if (ast.operation.call_op.variables[0].type == ESHKOL_INVALID) {
                co_return {.type = ESHKOL_INVALID};
            }
            Token close = tokenizer.nextToken();
            if (close.type != TOKEN_RPAREN) {
                PARSE_ERROR_AT(close,
                    "long-form unquote/unquote-splicing/quasiquote/quote takes exactly one argument");
                co_return {.type = ESHKOL_INVALID};
            }
            co_return ast;
        }
        // Not a long-form special: push the head token back and parse the
        // list normally.
        tokenizer.pushBack(head);
    }

    while (true) {
        Token inner_token = tokenizer.nextToken();
        if (inner_token.type == TOKEN_RPAREN) break;
        if (inner_token.type == TOKEN_EOF) {
            PARSE_ERROR_AT(inner_token, "unexpected end of input in quasiquoted list");
            co_return {.type = ESHKOL_INVALID};
        }

        // Dotted-pair tail: `(a b . c) or `(a b . ,expr)
        if (token_is_dot_delimiter(inner_token)) {
            dot_tail = (co_await parse_quasiquoted_data(tokenizer));
            if (dot_tail.type == ESHKOL_INVALID) co_return dot_tail;
            Token close = tokenizer.nextToken();
            if (close.type != TOKEN_RPAREN) {
                PARSE_ERROR_AT(close, "expected ')' after dotted pair tail — only one datum may follow '.'");
                co_return {.type = ESHKOL_INVALID};
            }
            has_dot_tail = true;
            break;
        }

        // Recursively parse each element (handles unquote/unquote-splicing)
        eshkol_ast_t elem = (co_await parse_quasiquoted_data_with_token(tokenizer, inner_token));
        if (elem.type == ESHKOL_INVALID) {
            co_return elem;
        }
        elements.push_back(elem);
    }

    if (has_dot_tail) {
        eshkol_ast_t result = dot_tail;
        for (int i = (int)elements.size() - 1; i >= 0; i--) {
            result = make_cons_call(elements[i], result);
        }
        co_return result;
    }

    // Proper list — build as (list e0 e1 ... eN)
    eshkol_ast_t ast;
    ast.type = ESHKOL_OP;
    ast.operation.op = ESHKOL_CALL_OP;
    ast.operation.call_op.func = eshkol::frontend::ast_storage_new<eshkol_ast_t>();
    ast.operation.call_op.func->type = ESHKOL_VAR;
    ast.operation.call_op.func->variable.id = eshkol_ast_strdup("list");
    ast.operation.call_op.func->variable.data = nullptr;
    ast.operation.call_op.num_vars = elements.size();
    if (elements.size() > 0) {
        ast.operation.call_op.variables = eshkol::frontend::ast_storage_new_array<eshkol_ast_t>(elements.size());
        for (size_t i = 0; i < elements.size(); i++) {
            ast.operation.call_op.variables[i] = elements[i];
        }
    } else {
        ast.operation.call_op.variables = nullptr;
    }
    co_return ast;
}

// ===== CLOSURE CAPTURE ANALYSIS =====
// Static AST analysis for closure capture detection

// Helper: Collect all defined variables at a given AST level (not recursing into nested functions)
/**
 * @brief Records the name bound by @p ast if it is a top-level `(define ...)` node.
 *
 * Does not recurse into nested subexpressions; used to gather the set of
 * names a single body-level form introduces, for closure-capture analysis.
 *
 * @param defined_vars Set of variable names to insert into.
 */
static void collectDefinedVariables(const eshkol_ast_t* ast, std::set<std::string>& defined_vars) {
    if (!ast) return;
    
    // Only look at top-level defines, not nested ones
    if (ast->type == ESHKOL_OP && ast->operation.op == ESHKOL_DEFINE_OP) {
        if (ast->operation.define_op.name) {
            defined_vars.insert(ast->operation.define_op.name);
        }
    }
}

// Helper: Collect defined variables from function body (for function's local scope)
/**
 * @brief Collects all top-level defined variable names from a function/lambda body.
 *
 * If @p body is an ESHKOL_SEQUENCE_OP, applies collectDefinedVariables() to
 * each expression in the sequence; otherwise treats @p body itself as the
 * single expression to inspect.
 *
 * @param defined_vars Set of variable names to insert into.
 */
static void collectBodyDefinedVariables(const eshkol_ast_t* body, std::set<std::string>& defined_vars) {
    if (!body) return;
    
    // Handle sequence of expressions (common in function bodies)
    if (body->type == ESHKOL_OP && body->operation.op == ESHKOL_SEQUENCE_OP) {
        for (uint64_t i = 0; i < body->operation.sequence_op.num_expressions; i++) {
            collectDefinedVariables(&body->operation.sequence_op.expressions[i], defined_vars);
        }
    } else {
        collectDefinedVariables(body, defined_vars);
    }
}

// Collect variable references using an explicit work stack
/**
 * @brief Collects every variable name referenced within @p ast into @p refs without native recursion.
 *
 * Walks ESHKOL_VAR leaves, call arguments/function position, lambda bodies
 * (lambda parameters are not collected, since they shadow), define values,
 * let / let* / letrec bindings and bodies, sequences, and the AD-operator
 * function/point/order subexpressions (derivative, gradient, taylor,
 * derivative-n). Used by analyzeLambdaCaptures() to determine which outer
 * variables a lambda body references.
 *
 * @param refs Set of variable names to insert into.
 */
static void collectVariableReferences(const eshkol_ast_t* ast, std::set<std::string>& refs) {
    std::vector<const eshkol_ast_t*> pending{ast};
    while (!pending.empty()) {
        ast = pending.back();
        pending.pop_back();
        if (!ast) continue;

        switch (ast->type) {
            case ESHKOL_VAR:
                // Found a variable reference
                if (ast->variable.id) {
                    refs.insert(ast->variable.id);
                }
                break;

            case ESHKOL_OP:
                {
                    enum class AstRoute {
                        Call, Lambda, Define, Let, Sequence, The,
                        Derivative, Gradient, Taylor, OtherOperations
                    };
                    switch (eshkol::routeAstOperation(ast->operation.op,
                        eshkol::AstRouteGroup<AstRoute::Call, ESHKOL_CALL_OP>{},
                        eshkol::AstRouteGroup<AstRoute::Lambda, ESHKOL_LAMBDA_OP>{},
                        eshkol::AstRouteGroup<AstRoute::Define, ESHKOL_DEFINE_OP>{},
                        eshkol::AstRouteGroup<AstRoute::Let,
                            ESHKOL_LET_OP, ESHKOL_LET_STAR_OP, ESHKOL_LETREC_OP
                        >{},
                        eshkol::AstRouteGroup<AstRoute::Sequence, ESHKOL_SEQUENCE_OP>{},
                        eshkol::AstRouteGroup<AstRoute::The, ESHKOL_THE_OP>{},
                        eshkol::AstRouteGroup<AstRoute::Derivative, ESHKOL_DERIVATIVE_OP>{},
                        eshkol::AstRouteGroup<AstRoute::Gradient, ESHKOL_GRADIENT_OP>{},
                        eshkol::AstRouteGroup<AstRoute::Taylor,
                            ESHKOL_TAYLOR_OP, ESHKOL_DERIVATIVE_N_OP
                        >{},
                        eshkol::AstRouteGroup<AstRoute::OtherOperations,
                            ESHKOL_INVALID_OP, ESHKOL_COMPOSE_OP, ESHKOL_IF_OP, ESHKOL_ADD_OP,
                            ESHKOL_SUB_OP, ESHKOL_MUL_OP, ESHKOL_DIV_OP, ESHKOL_EXTERN_OP,
                            ESHKOL_EXTERN_VAR_OP, ESHKOL_LETREC_STAR_OP, ESHKOL_AND_OP, ESHKOL_OR_OP,
                            ESHKOL_COND_OP, ESHKOL_CASE_OP, ESHKOL_MATCH_OP, ESHKOL_DO_OP,
                            ESHKOL_WHEN_OP, ESHKOL_UNLESS_OP, ESHKOL_QUOTE_OP, ESHKOL_QUASIQUOTE_OP,
                            ESHKOL_UNQUOTE_OP, ESHKOL_UNQUOTE_SPLICING_OP, ESHKOL_SET_OP, ESHKOL_DEFINE_TYPE_OP, ESHKOL_HOTT_OP,
                            ESHKOL_IMPORT_OP, ESHKOL_REQUIRE_OP, ESHKOL_PROVIDE_OP, ESHKOL_WITH_REGION_OP,
                            ESHKOL_OWNED_OP, ESHKOL_MOVE_OP, ESHKOL_BORROW_OP, ESHKOL_SHARED_OP,
                            ESHKOL_WEAK_REF_OP, ESHKOL_TENSOR_OP, ESHKOL_DIFF_OP, ESHKOL_JACOBIAN_OP,
                            ESHKOL_HESSIAN_OP, ESHKOL_DIVERGENCE_OP, ESHKOL_CURL_OP, ESHKOL_LAPLACIAN_OP,
                            ESHKOL_DIRECTIONAL_DERIV_OP, ESHKOL_TYPE_ANNOTATION_OP, ESHKOL_FORALL_OP, ESHKOL_GUARD_OP,
                            ESHKOL_RAISE_OP, ESHKOL_LET_VALUES_OP, ESHKOL_LET_STAR_VALUES_OP, ESHKOL_VALUES_OP,
                            ESHKOL_CALL_WITH_VALUES_OP, ESHKOL_DEFINE_SYNTAX_OP, ESHKOL_LET_SYNTAX_OP, ESHKOL_LETREC_SYNTAX_OP,
                            ESHKOL_CALL_CC_OP, ESHKOL_DYNAMIC_WIND_OP, ESHKOL_LOGIC_VAR_OP, ESHKOL_UNIFY_OP,
                            ESHKOL_MAKE_SUBST_OP, ESHKOL_WALK_OP, ESHKOL_MAKE_FACT_OP, ESHKOL_MAKE_KB_OP,
                            ESHKOL_KB_ASSERT_OP, ESHKOL_KB_QUERY_OP, ESHKOL_MAKE_FACTOR_GRAPH_OP, ESHKOL_FG_ADD_FACTOR_OP,
                            ESHKOL_FG_INFER_OP, ESHKOL_FREE_ENERGY_OP, ESHKOL_EXPECTED_FREE_ENERGY_OP, ESHKOL_MAKE_WORKSPACE_OP,
                            ESHKOL_WS_REGISTER_OP, ESHKOL_WS_STEP_OP, ESHKOL_FG_UPDATE_CPT_OP, ESHKOL_FG_OBSERVE_OP,
                            ESHKOL_LOGIC_VAR_PRED_OP, ESHKOL_SUBSTITUTION_PRED_OP, ESHKOL_KB_PRED_OP, ESHKOL_FACT_PRED_OP,
                            ESHKOL_FACTOR_GRAPH_PRED_OP, ESHKOL_WORKSPACE_PRED_OP, ESHKOL_CASE_LAMBDA_OP, ESHKOL_DEFINE_RECORD_TYPE_OP,
                            ESHKOL_PARAMETERIZE_OP, ESHKOL_MAKE_PARAMETER_OP, ESHKOL_COND_EXPAND_OP, ESHKOL_INCLUDE_OP,
                            ESHKOL_SYNTAX_ERROR_OP, ESHKOL_KB_QUERY_PREFIX_OP, ESHKOL_DNC_MAKE_OP, ESHKOL_DNC_CONTENT_ADDR_OP,
                            ESHKOL_DNC_LOC_ADDR_OP, ESHKOL_DNC_READ_OP, ESHKOL_DNC_WRITE_OP, ESHKOL_DNC_ALLOC_WEIGHTS_OP,
                            ESHKOL_DNC_READ_GRAD_OP, ESHKOL_DNC_PRED_OP, ESHKOL_SDNC_PROGRAM_OP, ESHKOL_SDNC_RUN_OP,
                            ESHKOL_SDNC_WEIGHT_GRAD_OP, ESHKOL_SDNC_PARAMS_OP, ESHKOL_SDNC_SET_PARAMS_OP, ESHKOL_SDNC_IMPROVE_OP,
                            ESHKOL_SDNC_PRED_OP
                        >{}
                    )) {
                    case AstRoute::Call:
                        // Collect from function
                        if (ast->operation.call_op.func) {
                            pending.push_back(ast->operation.call_op.func);
                        }
                        // Collect from arguments
                        for (uint64_t i = 0; i < ast->operation.call_op.num_vars; i++) {
                            pending.push_back(&ast->operation.call_op.variables[i]);
                        }
                        break;

                    case AstRoute::Lambda:
                        // Don't collect from lambda parameters (they shadow)
                        // But do collect from lambda body
                        if (ast->operation.lambda_op.body) {
                            pending.push_back(ast->operation.lambda_op.body);
                        }
                        break;

                    case AstRoute::Define:
                        // Collect from defined value
                        if (ast->operation.define_op.value) {
                            pending.push_back(ast->operation.define_op.value);
                        }
                        break;

                    case AstRoute::Let:
                        // Collect from bindings and body
                        for (uint64_t i = 0; i < ast->operation.let_op.num_bindings; i++) {
                            pending.push_back(&ast->operation.let_op.bindings[i]);
                        }
                        if (ast->operation.let_op.body) {
                            pending.push_back(ast->operation.let_op.body);
                        }
                        break;

                    case AstRoute::Sequence:
                        // Collect from all expressions in sequence
                        for (uint64_t i = 0; i < ast->operation.sequence_op.num_expressions; i++) {
                            pending.push_back(&ast->operation.sequence_op.expressions[i]);
                        }
                        break;

                    case AstRoute::The:
                        // (the T e): the wrapped expression may reference captured
                        // variables — collect them so closures capture correctly.
                        if (ast->operation.the_op.expr) {
                            pending.push_back(ast->operation.the_op.expr);
                        }
                        break;

                    case AstRoute::Derivative:
                        if (ast->operation.derivative_op.function) {
                            pending.push_back(ast->operation.derivative_op.function);
                        }
                        if (ast->operation.derivative_op.point) {
                            pending.push_back(ast->operation.derivative_op.point);
                        }
                        break;

                    case AstRoute::Gradient:
                        if (ast->operation.gradient_op.function) {
                            pending.push_back(ast->operation.gradient_op.function);
                        }
                        if (ast->operation.gradient_op.point) {
                            pending.push_back(ast->operation.gradient_op.point);
                        }
                        break;

                    case AstRoute::Taylor:
                        if (ast->operation.taylor_op.function) {
                            pending.push_back(ast->operation.taylor_op.function);
                        }
                        if (ast->operation.taylor_op.point) {
                            pending.push_back(ast->operation.taylor_op.point);
                        }
                        if (ast->operation.taylor_op.order) {
                            pending.push_back(ast->operation.taylor_op.order);
                        }
                        break;

                    case AstRoute::OtherOperations:
                        // These explicitly listed operations have no reference-collection action.
                        break;
                }
                }
                break;

            case ESHKOL_CONS:
                if (ast->cons_cell.car) {
                    pending.push_back(ast->cons_cell.car);
                }
                if (ast->cons_cell.cdr) {
                    pending.push_back(ast->cons_cell.cdr);
                }
                break;

            default:
                // Leaf nodes (numbers, strings, etc.) don't reference variables
                break;
        }
    }
}

static eshkol_ast_t make_parser_set_ast(const std::string& name,
                                        eshkol_ast_t value,
                                        uint32_t line,
                                        uint32_t column);

// Transform internal defines to letrec
// Takes a vector of body expressions and returns a transformed AST
// ALL internal define NAMES are collected into a letrec, regardless of
// position; an interspersed value define's INITIALIZER stays where it was
// written (emitted as a `set!` on its slot).
//
// Example:
//   (display "before")
//   (define a 1)
//   (define (helper x) (+ x 1))
//   (+ a (helper 2))
// Becomes:
//   (letrec* ((a '()) (helper (lambda (x) (+ x 1))))
//     (begin (display "before") (set! a 1) (+ a (helper 2))))
/**
 * @brief Collects all internal `define`s in a body into a single `letrec*`, per R7RS §5.3.3 (Racket-compatible interspersed-define semantics).
 *
 * Splits @p body_expressions into defines and non-define expressions,
 * regardless of where the defines appear in the body (interspersed defines
 * are accepted, matching Racket/MIT/Guile/Chez rather than requiring all
 * defines to precede all expressions). Every define contributes a `letrec*`
 * binding, so all internal names share one mutually-visible recursive scope
 * — function defines are wrapped in an ESHKOL_LAMBDA_OP capturing the
 * original parameters/rest-param/type annotations, and simple variable
 * defines use their value expression directly. All non-define expressions
 * are preserved in their original relative order and become the resulting
 * letrec*'s body (wrapped in an ESHKOL_SEQUENCE_OP if there is more than
 * one).
 *
 * Initializer *evaluation order* is source order, not binding order: a
 * value define that appears after any body expression keeps its initializer
 * at that source position (the slot is bound unset and a `set!` is emitted
 * in place), because hoisting it would evaluate it before the expressions
 * it was written after and silently observe pre-mutation state. Function
 * defines and leading value defines (those before any body expression) are
 * initialized in the `letrec*` head as before: creating a closure has no
 * observable effect, and a leading initializer is already first in source
 * order.
 *
 * @param body_expressions The body's expressions in source order.
 * @return An ESHKOL_LETREC_STAR_OP AST node; if there are no defines,
 *         returns @p body_expressions unchanged (a single expression, or a
 *         plain ESHKOL_SEQUENCE_OP of them).
 */
static eshkol_ast_t transformInternalDefinesToLetrec(const std::vector<eshkol_ast_t>& body_expressions) {
    eshkol_ast_t result;

    // INTERSPERSED INTERNAL DEFINES (Racket-compatible semantics):
    //
    //  Per R7RS §5.3.3 internal definitions must be at the beginning of a
    //  body. In practice, however, interspersed defines are the norm in
    //  idiomatic Scheme — Noesis's Sigma pipeline uses them extensively.
    //  Racket (and most MIT/Guile/Chez derivatives) accept them and treat
    //  each `(define x V)` as introducing a binding that is visible for
    //  the remainder of the enclosing body: equivalent to hoisting ALL
    //  internal defines into a single `letrec*` with the non-define
    //  expressions forming the body, in source order.
    //
    //  The previous implementation hoisted only the INITIAL RUN of
    //  consecutive defines; later defines were left as raw AST nodes in
    //  the body sequence. Codegen then compiled each late define as a
    //  fresh local binding inside a sequence, which doesn't participate
    //  in the surrounding let's capture analysis. Self-recursive lambdas
    //  inside such defines have their body resolved against a stale view
    //  of enclosing-let bindings, corrupting captures of outer-scope
    //  variables. The Sigma fit.esk crash reduced to a two-define case:
    //
    //    (let ((n 2))
    //      (define (helper i) (if (>= i n) #t (helper (+ i 1))))
    //      (helper 0)
    //      (define (build-fitted i) (if (>= i n) 99 (build-fitted (+ i 1))))
    //      (build-fitted 0))
    //
    //  build-fitted's capture of n got wired to the wrong storage; at
    //  runtime the reference loaded `(list n)` cons bits instead of
    //  the scalar. Trapping (AOT exit 139 / JIT 138).
    //
    //  Architectural fix: collect ALL defines from the body regardless of
    //  position, emit them as a single `letrec*` binding set. Non-define
    //  expressions remain in their original relative order and form the
    //  letrec* body. Any expression that runs before a late-define
    //  binding's value expression (in source order) will see that
    //  binding as the Eshkol-standard initially-unset slot; referencing
    //  it there is a bug in the user's code (per R6RS / Racket), but
    //  most code doesn't. This matches the Racket semantics the
    //  Sigma/Noesis sources were written against.
    //
    //  Preserving side-effect order: non-define expressions appear in the
    //  letrec* body in their original source order, so `(display "a")`,
    //  `(helper 0)`, `(display "b")` all execute in that order.
    //
    //  ONLY THE NAMES ARE HOISTED, NOT EVERY INITIALIZER. Hoisting a value
    //  define's initializer as well reordered evaluation across the body and
    //  silently produced stale results:
    //
    //    (define (f n)
    //      (define v (make-vector 4 0.0))
    //      (define (fill! i) ... (vector-set! v i (+ i 1.0)) ...)
    //      (fill! 0)
    //      (define t (reshape v n n))   ; ran BEFORE (fill! 0)
    //      (tensor-data t))             ; => #(0 0 0 0), not #(1 2 3 4)
    //
    //  `reshape` snapshots its vector operand into tensor storage, so a
    //  hoisted initializer captured the pre-mutation zeros and every
    //  downstream matmul computed on them — wrong values, no error. The
    //  probe is order-only and needs no tensors at all:
    //  `(display "A") (define x (begin (display "B") 5)) (display "C")`
    //  printed "BAC" natively (the bytecode VM already printed "ABC").
    //
    //  So: a value define that appears after any body expression keeps its
    //  initializer at that source position — the letrec* head binds the slot
    //  unset and a `set!` is emitted in place. letrec* slots are activation
    //  cells read indirectly, so a hoisted lambda that closes over such a
    //  name still observes the value once the `set!` has run.
    //
    //  Function defines keep their hoisted lambda initializer: constructing a
    //  closure has no observable effect, and hoisting is what lets a body
    //  expression call a function whose define appears later. Leading value
    //  defines (before any body expression) are likewise unchanged — they are
    //  already first in source order.

    std::vector<eshkol_ast_t> defines;     // All internal defines, in source order
    std::vector<bool> defer_initializer;   // Parallel to `defines`
    std::vector<eshkol_ast_t> body_exprs;  // Non-define expressions + deferred
                                           // initializers, in source order

    bool seen_body_expression = false;
    for (size_t i = 0; i < body_expressions.size(); i++) {
        const eshkol_ast_t& expr = body_expressions[i];
        if (expr.type != ESHKOL_OP || expr.operation.op != ESHKOL_DEFINE_OP) {
            seen_body_expression = true;
            body_exprs.push_back(expr);
            continue;
        }

        const bool defer = seen_body_expression &&
                           !expr.operation.define_op.is_function &&
                           expr.operation.define_op.value != nullptr &&
                           expr.operation.define_op.name != nullptr;

        defines.push_back(expr);
        defer_initializer.push_back(defer);

        if (defer) {
            body_exprs.push_back(make_parser_set_ast(
                expr.operation.define_op.name,
                *expr.operation.define_op.value,
                expr.line,
                expr.column));
        }
    }

    // Retain original variable names for the rest of this function so the
    // below code can continue to refer to `after_defines` semantically.
    std::vector<eshkol_ast_t>& after_defines = body_exprs;
    std::vector<eshkol_ast_t> before_defines;  // Unused under the new semantics

    // If no internal defines, return original body
    if (defines.empty()) {
        if (body_expressions.size() == 1) {
            return body_expressions[0];
        } else {
            // Create sequence
            result.type = ESHKOL_OP;
            result.operation.op = ESHKOL_SEQUENCE_OP;
            result.operation.sequence_op.num_expressions = body_expressions.size();
            result.operation.sequence_op.expressions = eshkol::frontend::ast_storage_new_array<eshkol_ast_t>(body_expressions.size());
            for (size_t i = 0; i < body_expressions.size(); i++) {
                result.operation.sequence_op.expressions[i] = body_expressions[i];
            }
            return result;
        }
    }

    eshkol_debug("Transforming %zu internal defines to letrec*", defines.size());

    // Create letrec* AST (R7RS: internal defines use letrec* semantics)
    // letrec* evaluates bindings left-to-right, each can see previous bindings
    result.type = ESHKOL_OP;
    result.operation.op = ESHKOL_LETREC_STAR_OP;

    // Convert defines to bindings
    result.operation.let_op.num_bindings = defines.size();
    result.operation.let_op.bindings = eshkol::frontend::ast_storage_new_array<eshkol_ast_t>(defines.size());
    result.operation.let_op.binding_types = nullptr;  // No type annotations for internal defines
    result.operation.let_op.name = nullptr;  // Not a named let

    for (size_t i = 0; i < defines.size(); i++) {
        const auto& def = defines[i];

        // Create variable node for binding
        eshkol_ast_t var_ast = {.type = ESHKOL_VAR};
        var_ast.variable.id = eshkol_ast_strdup(def.operation.define_op.name);
        var_ast.variable.data = nullptr;

        // Get value - if it's a function define, wrap in lambda
        eshkol_ast_t val_ast;
        if (def.operation.define_op.is_function) {
            // Create lambda for function definition
            val_ast.type = ESHKOL_OP;
            val_ast.operation.op = ESHKOL_LAMBDA_OP;
            val_ast.operation.lambda_op.num_params = def.operation.define_op.num_params;

            if (val_ast.operation.lambda_op.num_params > 0) {
                val_ast.operation.lambda_op.parameters = eshkol::frontend::ast_storage_new_array<eshkol_ast_t>(val_ast.operation.lambda_op.num_params);
                for (size_t j = 0; j < val_ast.operation.lambda_op.num_params; j++) {
                    val_ast.operation.lambda_op.parameters[j] = def.operation.define_op.parameters[j];
                }
            } else {
                val_ast.operation.lambda_op.parameters = nullptr;
            }

            val_ast.operation.lambda_op.body = def.operation.define_op.value;
            val_ast.operation.lambda_op.captured_vars = nullptr;
            val_ast.operation.lambda_op.num_captured = 0;
            val_ast.operation.lambda_op.is_variadic = def.operation.define_op.is_variadic;
            if (def.operation.define_op.rest_param) {
                val_ast.operation.lambda_op.rest_param = eshkol_ast_strdup(def.operation.define_op.rest_param);
            } else {
                val_ast.operation.lambda_op.rest_param = nullptr;
            }

            // HoTT type annotations - copy from define_op if present
            val_ast.operation.lambda_op.return_type = def.operation.define_op.return_type;
            if (val_ast.operation.lambda_op.num_params > 0 && def.operation.define_op.param_types) {
                val_ast.operation.lambda_op.param_types = eshkol::frontend::ast_storage_new_array<hott_type_expr_t*>(val_ast.operation.lambda_op.num_params);
                for (size_t j = 0; j < val_ast.operation.lambda_op.num_params; j++) {
                    val_ast.operation.lambda_op.param_types[j] = def.operation.define_op.param_types[j];
                }
            } else {
                val_ast.operation.lambda_op.param_types = nullptr;
            }
        } else if (defer_initializer[i]) {
            // Interspersed value define: the initializer stays at its source
            // position (emitted as a `set!` in the body above), so the slot is
            // bound unset here. Hoisting it would evaluate it before the body
            // expressions it was written after.
            // The slot's real type comes from the deferred initializer and is
            // synthesized at its `set!` site; TypeChecker::synthesizeLet()
            // recognizes an unset-and-later-assigned letrec* slot and keeps it
            // at the root supertype rather than narrowing it to Null.
            val_ast = eshkol_ast_t{};
            eshkol_ast_make_null(&val_ast);
            stamp_node(val_ast, def.line, def.column);
        } else {
            // Simple variable define - use value directly
            val_ast = *def.operation.define_op.value;
        }

        // Create binding as cons cell (var . val)
        result.operation.let_op.bindings[i].type = ESHKOL_CONS;
        result.operation.let_op.bindings[i].cons_cell.car = eshkol::frontend::ast_storage_new<eshkol_ast_t>();
        *result.operation.let_op.bindings[i].cons_cell.car = var_ast;
        result.operation.let_op.bindings[i].cons_cell.cdr = eshkol::frontend::ast_storage_new<eshkol_ast_t>();
        *result.operation.let_op.bindings[i].cons_cell.cdr = val_ast;
    }

    // Create body from expressions after defines
    eshkol_ast_t body;

    if (after_defines.empty()) {
        // No body expressions after defines - this is an error
        // But for robustness, return null
        eshkol_error("internal defines must be followed by at least one expression");
        eshkol_ast_make_null(&body);
    } else if (after_defines.size() == 1) {
        body = after_defines[0];
    } else {
        // Multiple expressions - wrap in sequence
        body.type = ESHKOL_OP;
        body.operation.op = ESHKOL_SEQUENCE_OP;
        body.operation.sequence_op.num_expressions = after_defines.size();
        body.operation.sequence_op.expressions = eshkol::frontend::ast_storage_new_array<eshkol_ast_t>(after_defines.size());
        for (size_t i = 0; i < after_defines.size(); i++) {
            body.operation.sequence_op.expressions[i] = after_defines[i];
        }
    }

    result.operation.let_op.body = eshkol::frontend::ast_storage_new<eshkol_ast_t>();
    *result.operation.let_op.body = body;

    // If there are statements before the first define, wrap in sequence
    // (begin before1 before2 ... (letrec ...))
    if (!before_defines.empty()) {
        eshkol_ast_t final_result;
        final_result.type = ESHKOL_OP;
        final_result.operation.op = ESHKOL_SEQUENCE_OP;
        final_result.operation.sequence_op.num_expressions = before_defines.size() + 1;
        final_result.operation.sequence_op.expressions = eshkol::frontend::ast_storage_new_array<eshkol_ast_t>(before_defines.size() + 1);

        // Copy before_defines statements first
        for (size_t i = 0; i < before_defines.size(); i++) {
            final_result.operation.sequence_op.expressions[i] = before_defines[i];
        }
        // Then the letrec
        final_result.operation.sequence_op.expressions[before_defines.size()] = result;

        return final_result;
    }

    return result;
}

// Analyze lambda for captured variables using STATIC AST ANALYSIS
// Returns a list of variable names that are captured from parent scope
// parent_defined_vars: variables available in the enclosing scope
/**
 * @brief Determines which outer-scope variables a lambda body captures, via static AST analysis.
 *
 * A referenced variable in @p lambda_body counts as a capture when it is
 * not one of @p params, not locally defined within @p lambda_body (per
 * collectBodyDefinedVariables()), and is present in @p parent_defined_vars
 * (the enclosing scope's defined names).
 *
 * @param lambda_body          The lambda's body AST.
 * @param params               The lambda's parameter list (these shadow outer bindings).
 * @param parent_defined_vars  Variable names defined in the enclosing scope.
 * @return The captured variable names.
 */
static std::vector<std::string> analyzeLambdaCaptures(
    const eshkol_ast_t* lambda_body,
    const std::vector<eshkol_ast_t>& params,
    const std::set<std::string>& parent_defined_vars
) {
    // Collect parameter names (these shadow parent scope)
    std::set<std::string> param_names;
    for (const auto& param : params) {
        if (param.type == ESHKOL_VAR && param.variable.id) {
            param_names.insert(param.variable.id);
        }
    }
    
    // Collect variables defined in lambda body (these are local)
    std::set<std::string> local_defined;
    collectBodyDefinedVariables(lambda_body, local_defined);
    
    // Collect all variable references in lambda body
    std::set<std::string> all_refs;
    collectVariableReferences(lambda_body, all_refs);
    
    // Determine captures: referenced, not in params, not locally defined, but in parent scope
    std::vector<std::string> captures;
    for (const auto& var : all_refs) {
        if (param_names.count(var) == 0 &&          // Not a parameter
            local_defined.count(var) == 0 &&         // Not locally defined
            parent_defined_vars.count(var) > 0) {    // Available in parent scope
            captures.push_back(var);
            eshkol_debug("Lambda captures variable: %s", var.c_str());
        }
    }
    
    return captures;
}

// ===== END CLOSURE CAPTURE ANALYSIS =====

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

// ===== PATTERN MATCHING HELPER =====

static eshkol_pattern_t* literal_pattern(const eshkol_ast_t& value, bool string_literal = false) {
    auto* pattern = eshkol::frontend::ast_storage_new<eshkol_pattern_t>();
    pattern->type = value.type == ESHKOL_INVALID ? PATTERN_INVALID : PATTERN_LITERAL;
    pattern->literal.value = eshkol::frontend::ast_storage_new<eshkol_ast_t>(value);
    pattern->literal.compare_string_contents = string_literal;
    return pattern;
}

static eshkol_pattern_t* sequence_pattern(pattern_type_t type,
                                          const std::vector<eshkol_pattern_t*>& children) {
    auto* pattern = eshkol::frontend::ast_storage_new<eshkol_pattern_t>();
    pattern->type = type;
    auto** items = eshkol::frontend::ast_storage_new_array<eshkol_pattern_t*>(children.size());
    std::copy(children.begin(), children.end(), items);
    if (type == PATTERN_OR) {
        pattern->or_pat = {items, children.size()};
    } else {
        pattern->list = {items, children.size()};
    }
    return pattern;
}

// At positive depth identifiers are data. The matching unquote re-enters
// ordinary pattern syntax, including nested constructors and predicates.
static ParserTask<eshkol_pattern_t*> parse_pattern(SchemeTokenizer& tokenizer,
                                                   unsigned quasi_depth = 0) {
    Token token = tokenizer.nextToken();
    // A pattern's nesting rides on continuation frames, which are heap
    // allocated, so this does not fire on nesting alone. It is the same guard
    // parse_expression() and read_syntax_datum_from() keep, for the same
    // reason: a caller that entered the parser with an exhausted stack must be
    // told so rather than discovering it in a later frame.
    if (!check_stack_space()) {
        PARSE_ERROR_AT(token, "match pattern nested too deeply");
        auto* refused = eshkol::frontend::ast_storage_new<eshkol_pattern_t>();
        refused->type = PATTERN_INVALID;
        co_return refused;
    }
    bool list = token.type == TOKEN_LPAREN;
    Token head = list ? tokenizer.peekToken() : token;
    const bool long_form = list && head.type == TOKEN_SYMBOL;
    const bool quasi = token.type == TOKEN_BACKQUOTE ||
                       (long_form && token_is_keyword(head, "quasiquote"));
    const bool unquote = token.type == TOKEN_COMMA ||
                         (long_form && token_is_keyword(head, "unquote"));
    const bool quote = token.type == TOKEN_QUOTE || (long_form && token_is_keyword(head, "quote"));
    const bool splice = token.type == TOKEN_COMMA_AT ||
                        (long_form && token_is_keyword(head, "unquote-splicing"));

    if (quasi || unquote || quote || splice) {
        if (list) tokenizer.nextToken();
        eshkol_pattern_t* result = nullptr;
        if (quote && !quasi_depth) {
            auto datum = (co_await parse_quoted_data(tokenizer));
            if (datum.type == ESHKOL_INVALID) co_return nullptr;
            eshkol_ast_t quoted{};
            quoted.type = ESHKOL_OP;
            quoted.operation.op = ESHKOL_QUOTE_OP;
            quoted.operation.call_op.variables = eshkol::frontend::ast_storage_new<eshkol_ast_t>(datum);
            quoted.operation.call_op.num_vars = 1;
            result = literal_pattern(quoted, datum.type == ESHKOL_STRING);
        } else {
            if (((unquote || splice) && !quasi_depth) || (splice && quasi_depth == 1)) {
                PARSE_ERROR_AT(token, "unexpected unquote or splice in match pattern");
                co_return nullptr;
            }
            unsigned depth = quasi ? quasi_depth + 1 : quote ? quasi_depth : quasi_depth - 1;
            result = (co_await parse_pattern(tokenizer, depth));
            if (!result) co_return nullptr;
            if (quasi_depth && !(unquote && quasi_depth == 1)) {
                const char* name = quasi ? "quasiquote" : quote ? "quote" :
                                   splice ? "unquote-splicing" : "unquote";
                auto* marker = literal_pattern(make_parser_quoted_symbol_ast(name, token.line, token.column));
                result = sequence_pattern(PATTERN_LIST, {marker, result});
            }
        }
        if (list && tokenizer.nextToken().type != TOKEN_RPAREN) {
            PARSE_ERROR_AT(head, "match pattern prefix requires one datum");
            co_return nullptr;
        }
        co_return result;
    }

    if (token.type == TOKEN_SYMBOL) {
        if (quasi_depth)
            co_return literal_pattern(make_parser_quoted_symbol_ast(token.value, token.line, token.column));
        auto* pattern = eshkol::frontend::ast_storage_new<eshkol_pattern_t>();
        if (token_is_keyword(token, "_")) {
            pattern->type = PATTERN_WILDCARD;
        } else {
            pattern->type = PATTERN_VARIABLE;
            pattern->variable.name = eshkol_ast_string_copy(token.value);
        }
        co_return pattern;
    }
    if (!list && token.type != TOKEN_VECTOR_START) {
        auto value = (co_await parse_atom(token));
        if (value.type == ESHKOL_INVALID) co_return nullptr;
        co_return literal_pattern(value, token.type == TOKEN_STRING);
    }

    pattern_type_t type = list ? PATTERN_LIST : PATTERN_VECTOR;
    if (list && !quasi_depth && head.type != TOKEN_RPAREN) {
        tokenizer.nextToken();
        if (token_is_keyword(head, "?")) {
            auto pred = (co_await parse_expression(tokenizer));
            if (pred.type == ESHKOL_INVALID) co_return nullptr;
            auto* pattern = eshkol::frontend::ast_storage_new<eshkol_pattern_t>();
            pattern->type = PATTERN_PREDICATE;
            pattern->predicate.predicate = eshkol::frontend::ast_storage_new<eshkol_ast_t>(pred);
            Token binding = tokenizer.nextToken();
            if (binding.type == TOKEN_SYMBOL) {
                if (!token_is_keyword(binding, "_"))
                    pattern->predicate.binding_name = eshkol_ast_string_copy(binding.value);
                binding = tokenizer.nextToken();
            }
            if (binding.type != TOKEN_RPAREN) {
                PARSE_ERROR_AT(binding, "expected (? predicate [identifier])");
                co_return nullptr;
            }
            co_return pattern;
        }
        if (token_is_keyword(head, "cons")) type = PATTERN_CONS;
        else if (token_is_keyword(head, "vector")) type = PATTERN_VECTOR;
        else if (token_is_keyword(head, "or")) type = PATTERN_OR;
        else if (!token_is_keyword(head, "list")) {
            PARSE_ERROR_AT(head, "unknown match pattern constructor");
            co_return nullptr;
        }
    }

    std::vector<eshkol_pattern_t*> children;
    while (tokenizer.peekToken().type != TOKEN_RPAREN) {
        Token next = tokenizer.peekToken();
        if (next.type == TOKEN_EOF) {
            PARSE_ERROR_AT(next, "unexpected end of input in match pattern");
            co_return nullptr;
        }
        if (token_is_dot_delimiter(next)) {
            tokenizer.nextToken();
            if (!quasi_depth || !list || children.empty()) {
                PARSE_ERROR_AT(next, "expected a list prefix before a quasi-pattern tail");
                co_return nullptr;
            }
            auto* tail = (co_await parse_pattern(tokenizer, quasi_depth));
            if (!tail || tokenizer.nextToken().type != TOKEN_RPAREN) {
                PARSE_ERROR_AT(next, "expected one quasi-pattern after dot");
                co_return nullptr;
            }
            for (auto it = children.rbegin(); it != children.rend(); ++it) {
                auto* pair = eshkol::frontend::ast_storage_new<eshkol_pattern_t>();
                pair->type = PATTERN_CONS;
                pair->cons = {*it, tail};
                tail = pair;
            }
            co_return tail;
        }
        auto* child = (co_await parse_pattern(tokenizer, quasi_depth));
        if (!child) co_return nullptr;
        children.push_back(child);
    }
    tokenizer.nextToken();
    if (type == PATTERN_CONS) {
        if (children.size() != 2) {
            PARSE_ERROR_AT(head, "cons pattern requires two patterns");
            co_return nullptr;
        }
        auto* pair = eshkol::frontend::ast_storage_new<eshkol_pattern_t>();
        pair->type = PATTERN_CONS;
        pair->cons = {children[0], children[1]};
        co_return pair;
    }
    co_return sequence_pattern(type, children);
}

// ===== END PATTERN MATCHING HELPER =====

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
static thread_local bool g_parse_toplevel_form = false;

namespace eshkol {
ToplevelFormParseScope::ToplevelFormParseScope() : previous_(g_parse_toplevel_form) {
    g_parse_toplevel_form = true;
}
ToplevelFormParseScope::~ToplevelFormParseScope() { g_parse_toplevel_form = previous_; }

static void splice_toplevel_form(const eshkol_ast_t& form, std::vector<eshkol_ast_t>& out) {
    if (form.type == ESHKOL_OP && form.operation.op == ESHKOL_SEQUENCE_OP) {
        for (uint64_t i = 0; i < form.operation.sequence_op.num_expressions; ++i)
            splice_toplevel_form(form.operation.sequence_op.expressions[i], out);
        return;
    }
    out.push_back(form);
}

void splice_toplevel_forms(std::vector<eshkol_ast_t>& forms) {
    std::vector<eshkol_ast_t> spliced;
    spliced.reserve(forms.size());
    for (const auto& form : forms) splice_toplevel_form(form, spliced);
    forms = std::move(spliced);
}
} // namespace eshkol

static ParserTask<eshkol_ast_t> parse_list(SchemeTokenizer& tokenizer) {
    eshkol_ast_t ast = {};  // Zero-initialize all fields
    // Consume the top-level-form flag before anything nested is parsed.
    const bool toplevel_form = g_parse_toplevel_form;
    g_parse_toplevel_form = false;
    // Consumed the same way: it applies to this list only, never a nested one.
    const bool effect_form_is_call = g_effect_form_is_call;
    g_effect_form_is_call = false;
    ast.type = ESHKOL_OP;
    std::vector<eshkol_ast_t> elements;

    Token token = tokenizer.nextToken();
    const Token head_token = token;
    // Set source location from first token in the list
    stamp_node(ast, token.line, token.column);
    // Nodes synthesised while lowering this form (internal-define letrec*,
    // body sequences, named-let/do/case/record-type expansions, ...) are
    // born with the form's own location, the same one stamped above.
    EshkolAstBirthLocationScope birth_location(token.line, token.column);

    // Resolve explicit syntax bindings before lowering keyword grammar. Keep
    // unrelated streams (stdlib, imports, user program) separate: a user macro
    // must not retroactively reinterpret a previously parsed library form.
    //
    // A macro use is kept as reader syntax (ADR-0026): its operands are not
    // code until the transformer has rewritten them, so they are read as
    // datums, never parsed as expressions here.
    if (token.type == TOKEN_SYMBOL && tokenizer.isMacroName(token.value)) {
        eshkol::SyntaxDatum use;
        tokenizer.pushBack(token);
        Token open = head_token;
        open.type = TOKEN_LPAREN;
        open.value = "(";
        if (!read_syntax_datum(tokenizer, open, use)) {
            ast.type = ESHKOL_INVALID;
            co_return ast;
        }
        eshkol_ast_t call = make_parser_call_ast(use.items[0].text.c_str(), {},
                                                 token.line, token.column);
        if (call.node_id == ESHKOL_NODE_ID_NONE) {
            PARSE_ERROR_AT(token, "node identity space exhausted recording a macro use");
            ast.type = ESHKOL_INVALID;
            co_return ast;
        }
        eshkol::syntax_record_use(call.node_id, std::move(use));
        co_return call;
    }
    // HoTT kernel forms (ADR-0043): their operands are kernel syntax, kept as
    // the reader datum for the cubical kernel, never parsed as expressions.
    if (token.type == TOKEN_SYMBOL && (token.value == "hott" || token.value == "hott-eval")) {
        eshkol::SyntaxDatum form;
        tokenizer.pushBack(token);
        Token open = head_token;
        open.type = TOKEN_LPAREN;
        open.value = "(";
        if (!read_syntax_datum(tokenizer, open, form)) {
            ast.type = ESHKOL_INVALID;
            co_return ast;
        }
        if (ast.node_id == ESHKOL_NODE_ID_NONE) {
            PARSE_ERROR_AT(token, "node identity space exhausted recording a HoTT form");
            ast.type = ESHKOL_INVALID;
            co_return ast;
        }
        ast.operation.op = ESHKOL_HOTT_OP;
        ast.operation.hott_op.is_eval = token.value == "hott-eval" ? 1 : 0;
        trace_parser_dispatch(head_token.line, head_token.column,
                              static_cast<uint32_t>(ESHKOL_HOTT_OP),
                              token.value.c_str());
        trace_parser_accept(head_token.line, head_token.column,
                            static_cast<uint32_t>(ESHKOL_HOTT_OP));
        eshkol::syntax_record_use(ast.node_id, std::move(form));
        co_return ast;
    }
    // Algebraic-effect forms (ADR-0045): read as syntax, lowered by the shared
    // lowering, and the lowered form parsed in its place. A user macro of the
    // same name was handled just above and takes precedence.
    if (token.type == TOKEN_SYMBOL && !effect_form_is_call &&
        eshkol_effect_keyword(token.value.c_str()) &&
        !eshkol_syntax_is_colored(token.value.c_str())) {
        eshkol::SyntaxDatum form;
        tokenizer.pushBack(token);
        Token open = head_token;
        open.type = TOKEN_LPAREN;
        open.value = "(";
        if (!read_syntax_datum(tokenizer, open, form)) {
            ast.type = ESHKOL_INVALID;
            co_return ast;
        }
        eshkol::SyntaxDatum lowered;
        std::string error;
        const int status = lower_effect_datum(form, lowered, error);
        if (status < 0) {
            PARSE_ERROR_AT(token, "%s", error.c_str());
            ast.type = ESHKOL_INVALID;
            co_return ast;
        }
        if (status > 0) {
            trace_parser_dispatch(head_token.line, head_token.column,
                                  static_cast<uint32_t>(ESHKOL_CALL_OP),
                                  token.value.c_str());
            if (token.value == "define-effect" || token.value == "declare-effects") {
                trace_parser_accept(head_token.line, head_token.column,
                                    static_cast<uint32_t>(ESHKOL_CALL_OP));
            }
        }
        g_effect_form_is_call = status == 0;
        std::set<std::string> names = g_parser_macro_names ? *g_parser_macro_names
                                                           : std::set<std::string>{};
        eshkol_ast_t result;
        if (toplevel_form) {
            eshkol::ToplevelFormParseScope toplevel_scope;
            result = eshkol::parse_syntax_datum(status > 0 ? lowered : form, names);
        } else {
            result = eshkol::parse_syntax_datum(status > 0 ? lowered : form, names);
        }
        g_effect_form_is_call = false;
        co_return result;
    }
    // A head that a macro expansion colored names whatever its spelling meant
    // where the macro was defined (ADR-0026). Keyword grammar dispatches on the
    // spelling; an ordinary call keeps the colored identifier so the expander
    // can resolve it in the definition environment. It is never a use-site
    // macro: a definition-site macro keyword was already emitted as an alias.
    std::string colored_head;
    if (token.type == TOKEN_SYMBOL && eshkol_syntax_is_colored(token.value.c_str())) {
        colored_head = token.value;
        decolor_symbol_token(token);
    }
    const bool syntax_scope = token.type == TOKEN_SYMBOL &&
        (token.value == "lambda" || token.value == "let" || token.value == "let*" ||
         token.value == "letrec" || token.value == "letrec*" ||
         token.value == "let-syntax" || token.value == "letrec-syntax" ||
         (token.value == "define" && tokenizer.peekToken().type == TOKEN_LPAREN));
    SchemeTokenizer::MacroScope macro_scope(tokenizer, syntax_scope);
    
    // Empty list (ESH-0217).
    //
    // A bare () reaching this point is a standalone datum/argument-position
    // value — e.g. a macro-call argument like (flatten2 () (1 2)), or any
    // other spot the ordinary expression parser is asked to parse a value.
    // Binding/formal lists such as (let () ...) and (lambda () ...) never
    // reach this branch: each of those checks for TOKEN_RPAREN itself,
    // immediately after consuming its own '(', before ever delegating to
    // parse_list/parse_expression, so they are unaffected by this change.
    //
    // Previously this returned a bespoke ESHKOL_INVALID_OP sentinel node,
    // which is a *different AST shape* from every other route to the empty
    // list. (quote ()), '(), and an explicit (list) call all lower to a
    // CALL_OP invoking "list" with zero arguments (see
    // parse_quoted_list_internal and make_parser_call_ast) — the quoted
    // spellings additionally wrap that CALL_OP in ESHKOL_QUOTE_OP, but the
    // payload underneath is the same zero-arg "list" call every route
    // shares. Structural consumers that recognize "an empty/unquoted list
    // argument" by that CALL_OP shape — most importantly macro-call
    // argument pattern matching, which is how a caller-supplied argument
    // like the () in (flatten2 () (1 2)) is inspected against a list
    // pattern such as (a ...) — never recognized ESHKOL_INVALID_OP, so a
    // bare () silently failed to pattern-match a spot that an explicit
    // (list) (an empty list built the "long way") already matched fine.
    // Building the identical zero-arg (list) CALL_OP here — rather than
    // wrapping it in ESHKOL_QUOTE_OP — keeps bare () indistinguishable
    // from (list) for exactly this structural inspection, instead of
    // opting it out of the same treatment via a quote wrapper that no
    // other unquoted list argument gets. codegen already special-cases
    // the "list" callee by name (EshkolLLVMCodeGen::codegenCall /
    // CollectionCodegen::list) independent of whether a "list" symbol is
    // actually bound, so this holds even under --no-stdlib. (() used as a
    // call head, e.g. (() 1 2), still flows into the "first element is an
    // expression" branch below unchanged — it now calls the nil value
    // produced by (list) instead of an ESHKOL_INVALID_OP node, which still
    // fails at runtime with a normal "not callable" error rather than a
    // parser-level distinction, consistent with R7RS treating () as an
    // error outside quote.)
    if (token.type == TOKEN_RPAREN) {
        ast = make_parser_call_ast("list", {}, token.line, token.column);
        co_return ast;
    }

    // Handle case where first element is a lambda or other expression (e.g., ((lambda ...) ...))
    if (token.type == TOKEN_LPAREN) {
        // Parse the first element as an expression (could be lambda, function call, etc.)
        eshkol_ast_t func_expr = (co_await parse_list(tokenizer));
        if (func_expr.type == ESHKOL_INVALID) {
            ast.type = ESHKOL_INVALID;
            co_return ast;
        }
        
        // Parse remaining elements as arguments
        while (true) {
            token = tokenizer.nextToken();
            if (token.type == TOKEN_RPAREN) break;
            if (token.type == TOKEN_EOF) {
                PARSE_ERROR_AT(token, "unexpected end of input in list");
                ast.type = ESHKOL_INVALID;
                co_return ast;
            }
            
            // Use parse_expression for full expression support in arguments
            tokenizer.pushBack(token);
            eshkol_ast_t element = (co_await parse_expression(tokenizer));
            if (element.type == ESHKOL_INVALID) {
                ast.type = ESHKOL_INVALID;
                co_return ast;
            }
            elements.push_back(element);
        }

        // Set up as a function call with the lambda/expression as the function
        ast.operation.op = ESHKOL_CALL_OP;
        ast.operation.call_op.func = eshkol::frontend::ast_storage_new<eshkol_ast_t>();
        *ast.operation.call_op.func = func_expr;
        
        ast.operation.call_op.num_vars = elements.size();
        if (ast.operation.call_op.num_vars > 0) {
            ast.operation.call_op.variables = eshkol::frontend::ast_storage_new_array<eshkol_ast_t>(ast.operation.call_op.num_vars);
            for (size_t i = 0; i < ast.operation.call_op.num_vars; i++) {
                ast.operation.call_op.variables[i] = elements[i];
            }
        } else {
            ast.operation.call_op.variables = nullptr;
        }
        
        co_return ast;
    }

    // Handle type annotation: (: name type)
    if (token.type == TOKEN_COLON) {
        trace_parser_dispatch(token.line, token.column,
                              static_cast<uint32_t>(ESHKOL_TYPE_ANNOTATION_OP),
                              ":");
        // Parse: (: name type-expression)
        Token name_token = tokenizer.nextToken();
        if (name_token.type != TOKEN_SYMBOL) {
            PARSE_ERROR_AT(token, "expected identifier after : in type annotation");
            ast.type = ESHKOL_INVALID;
            co_return ast;
        }

        hott_type_expr_t* type_expr = (co_await parseTypeExpression(tokenizer));
        if (!type_expr) {
            PARSE_ERROR_AT(token, "failed to parse type expression in type annotation");
            ast.type = ESHKOL_INVALID;
            co_return ast;
        }

        Token rparen = tokenizer.nextToken();
        if (rparen.type != TOKEN_RPAREN) {
            PARSE_ERROR_AT(token, "expected ) after type annotation");
            hott_free_type_expr(type_expr);
            ast.type = ESHKOL_INVALID;
            co_return ast;
        }

        // Set up type annotation operation
        ast.operation.op = ESHKOL_TYPE_ANNOTATION_OP;
        ast.operation.type_annotation_op.name = eshkol_ast_string_copy(name_token.value);
        ast.operation.type_annotation_op.type_expr = type_expr;

        eshkol_debug("Parsed type annotation for '%s'", name_token.value.c_str());
        co_return ast;
    }

    // Handle expression-level type ascription: (the <type> <expr>)
    //
    // This is a checked cast: it asserts <expr> has <type> to the type checker
    // (letting a value recovered from a dynamic container — e.g.
    // (the string (cdr (assoc key alist))) — satisfy a typed parameter without
    // reconstruction) and is a pure no-op at runtime, evaluating exactly to
    // <expr>. `the` is only special in head position; used as an ordinary
    // identifier elsewhere it is unaffected.
    if (token.type == TOKEN_SYMBOL && token.value == "the") {
        // Look ahead: (the <type> <expr>). We must not steal the identifier
        // `the` when it heads something that is not a type ascription (e.g. a
        // user procedure named `the`); in that case fall through to the
        // ordinary call path below. An ascription's second element is a type:
        // either a parenthesised type form `(vector any)` or a bare type name.
        // A bare non-type symbol keeps `the` an ordinary call head.
        //
        // Bare names are recognised through the type system's canonical registry
        // (eshkol::hott::isBuiltinTypeName) — the same registry that populates
        // the type environment's name table and drives parsePrimitiveType above.
        // A second hand-maintained allow-list lived here, and omitting `number`
        // from it is exactly what made `(the number 3)` the parse error "Unknown
        // function: the" while `(the string s)` worked.
        Token t2 = tokenizer.peekToken();  // non-destructive (pushes back)
        bool looks_like_ascription =
            (t2.type == TOKEN_LPAREN) ||
            (t2.type == TOKEN_SYMBOL && eshkol::hott::isBuiltinTypeName(token_base(t2)));
        if (looks_like_ascription) {
            hott_type_expr_t* type_expr = (co_await parseTypeExpression(tokenizer));
            if (!type_expr) {
                PARSE_ERROR_AT(token, "failed to parse type expression in (the ...) ascription");
                ast.type = ESHKOL_INVALID;
                co_return ast;
            }
            eshkol_ast_t inner = (co_await parse_expression(tokenizer));
            if (inner.type == ESHKOL_INVALID) {
                hott_free_type_expr(type_expr);
                ast.type = ESHKOL_INVALID;
                co_return ast;
            }
            Token rparen = tokenizer.nextToken();
            if (rparen.type != TOKEN_RPAREN) {
                PARSE_ERROR_AT(token, "expected ) after (the type expr) ascription");
                hott_free_type_expr(type_expr);
                ast.type = ESHKOL_INVALID;
                co_return ast;
            }
            ast.type = ESHKOL_OP;
            ast.operation.op = ESHKOL_THE_OP;
            ast.operation.the_op.type_expr = type_expr;
            ast.operation.the_op.expr = eshkol::frontend::ast_storage_new<eshkol_ast_t>(inner);
            co_return ast;
        }
        // else: not an ascription — fall through to ordinary symbol handling.
    }

    // Quantum regions (ADR-0048) are syntax over define, lambda and the
    // core.quantum procedure call-with-quantum-region, rewritten here at the
    // token level so every later stage (macro expansion, the checker, both
    // engines) sees only ordinary forms:
    //   (define-quantum-region R (name . formals) [: type] body ...)
    //     => (define (name . formals) [: type]
    //          (call-with-quantum-region (lambda ((R : qregion)) body ...)))
    //   (with-quantum-region (R) body ...)
    //     => (call-with-quantum-region (lambda ((R : qregion)) body ...))
    // The body's own tokens keep their positions and tape indices.
    if (token.type == TOKEN_SYMBOL &&
        (token_base(token) == "define-quantum-region" || token_base(token) == "with-quantum-region")) {
        const bool is_define = token_base(token) == "define-quantum-region";
        const std::string form = is_define ? "define-quantum-region" : "with-quantum-region";
        std::vector<Token> rest;
        int depth = 0;
        while (true) {
            Token t = tokenizer.nextToken();
            if (t.type == TOKEN_EOF) {
                PARSE_ERROR_AT(token, "unexpected end of input in %s", form.c_str());
                ast.type = ESHKOL_INVALID;
                co_return ast;
            }
            if (t.type == TOKEN_LPAREN || t.type == TOKEN_VECTOR_START) ++depth;
            if (t.type == TOKEN_RPAREN) {
                if (depth == 0) { rest.push_back(t); break; }
                --depth;
            }
            rest.push_back(t);
        }
        const auto synth = [&](TokenType type, const char* value) {
            Token k{type, value, token.pos, token.line, token.column};
            k.index = 0;  // not on the tape: never a macro re-read anchor
            return k;
        };
        // index just past the balanced datum that starts at rest[i]
        const auto datum_end = [&](size_t i) -> size_t {
            if (i >= rest.size()) return i;
            if (rest[i].type != TOKEN_LPAREN && rest[i].type != TOKEN_VECTOR_START) return i + 1;
            int d = 0;
            for (size_t j = i; j < rest.size(); ++j) {
                if (rest[j].type == TOKEN_LPAREN || rest[j].type == TOKEN_VECTOR_START) ++d;
                else if (rest[j].type == TOKEN_RPAREN && --d == 0) return j + 1;
            }
            return rest.size();
        };
        std::vector<Token> out;
        size_t body_start = 0;
        Token region_name;
        if (is_define) {
            if (rest.size() < 3 || rest[0].type != TOKEN_SYMBOL || rest[1].type != TOKEN_LPAREN) {
                PARSE_ERROR_AT(token, "define-quantum-region expects a region name and a procedure header: "
                               "(define-quantum-region R (name formals ...) body ...)");
                ast.type = ESHKOL_INVALID;
                co_return ast;
            }
            region_name = rest[0];
            const size_t header_end = datum_end(1);
            out.push_back(synth(TOKEN_SYMBOL, "define"));
            for (size_t j = 1; j < header_end; ++j) out.push_back(rest[j]);
            body_start = header_end;
            if (body_start < rest.size() && rest[body_start].type == TOKEN_COLON) {
                const size_t type_end = datum_end(body_start + 1);
                for (size_t j = body_start; j < type_end; ++j) out.push_back(rest[j]);
                body_start = type_end;
            }
            out.push_back(synth(TOKEN_LPAREN, "("));
        } else {
            if (rest.size() < 4 || rest[0].type != TOKEN_LPAREN || rest[1].type != TOKEN_SYMBOL ||
                rest[2].type != TOKEN_RPAREN) {
                PARSE_ERROR_AT(token, "with-quantum-region expects (R) then a body: (with-quantum-region (R) body ...)");
                ast.type = ESHKOL_INVALID;
                co_return ast;
            }
            region_name = rest[1];
            body_start = 3;
        }
        if (body_start + 1 >= rest.size()) {
            PARSE_ERROR_AT(token, "%s requires a body", form.c_str());
            ast.type = ESHKOL_INVALID;
            co_return ast;
        }
        out.push_back(synth(TOKEN_SYMBOL, "call-with-quantum-region"));
        out.push_back(synth(TOKEN_LPAREN, "("));
        out.push_back(synth(TOKEN_SYMBOL, "lambda"));
        out.push_back(synth(TOKEN_LPAREN, "("));
        out.push_back(synth(TOKEN_LPAREN, "("));
        out.push_back(region_name);
        out.push_back(synth(TOKEN_COLON, ":"));
        out.push_back(synth(TOKEN_SYMBOL, "qregion"));
        out.push_back(synth(TOKEN_RPAREN, ")"));
        out.push_back(synth(TOKEN_RPAREN, ")"));
        for (size_t j = body_start; j + 1 < rest.size(); ++j) out.push_back(rest[j]);
        out.push_back(synth(TOKEN_RPAREN, ")"));      // lambda
        if (is_define) out.push_back(synth(TOKEN_RPAREN, ")"));  // call
        out.push_back(rest.back());                    // the form's own ')'
        for (auto it = out.rbegin(); it != out.rend(); ++it) tokenizer.pushBack(*it);
        token = tokenizer.nextToken();
    }

    // First element should determine the operation
    if (token.type == TOKEN_SYMBOL) {
        std::string first_symbol = token.value;  // Store the function name
        ast.operation.op = get_operator_type(token.value);
        trace_parser_dispatch(token.line, token.column,
                              static_cast<uint32_t>(ast.operation.op),
                              first_symbol.c_str());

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

                bindings.push_back(binding);
                binding_types.push_back(binding_type);  // May be nullptr if no annotation
            }
            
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
            // Memory management syntax: (move value)
            token = tokenizer.nextToken();
            if (token.type == TOKEN_RPAREN) {
                PARSE_ERROR_AT(token, "move requires exactly one argument");
                ast.type = ESHKOL_INVALID;
                co_return ast;
            }

            // ESH-0094: pushBack + parse_expression handles quote,
            // quasiquote and #(...) vector tokens that the manual
            // LPAREN/atom dispatch dropped (same family as #110/#229).
            tokenizer.pushBack(token);
            eshkol_ast_t value_expr = (co_await parse_expression(tokenizer));

            ast.operation.move_op.value = eshkol::frontend::ast_storage_new<eshkol_ast_t>();
            *ast.operation.move_op.value = value_expr;

            token = tokenizer.nextToken();
            if (token.type != TOKEN_RPAREN) {
                PARSE_ERROR_AT(token, "move requires exactly one argument");
                ast.type = ESHKOL_INVALID;
                co_return ast;
            }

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

            // Check if there are any internal defines
            bool has_defines = false;
            for (const auto& expr : begin_expressions) {
                if (expr.type == ESHKOL_OP && expr.operation.op == ESHKOL_DEFINE_OP) {
                    has_defines = true;
                    break;
                }
            }

            if (has_defines && !toplevel_form) {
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
                ast.type = ESHKOL_INVALID;
                co_return ast;
            }

            // ESH-0094: pushBack + parse_expression handles quote, quasiquote
            // and #(...) vector tokens uniformly in the non-symbol-head list
            // element position (the bolt-on TOKEN_QUOTE branch missed `/,/#()).
            tokenizer.pushBack(token);
            eshkol_ast_t element = (co_await parse_expression(tokenizer));
            if (element.type == ESHKOL_INVALID) {
                ast.type = ESHKOL_INVALID;
                co_return ast;
            }
            elements.push_back(element);
        }

        // Create as CALL_OP structure: func=first_elem, variables=rest
        ast.operation.op = ESHKOL_CALL_OP;
        ast.operation.call_op.func = eshkol::frontend::ast_storage_new<eshkol_ast_t>();
        *ast.operation.call_op.func = first_elem;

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

    co_return ast;
}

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
                                     const std::set<std::string>& macro_names) {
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
        result = parse_expression(tokenizer).run();
    }
    stamp_missing_nodes(&result, fallback_line, fallback_col);
    g_parse_source = previous_source;
    g_parser_macro_names = previous_names;
    return result;
}

eshkol_ast_t parse_syntax_datum(const SyntaxDatum& datum,
                                const std::set<std::string>& macro_names) {
    std::vector<Token> tokens;
    emit_syntax_tokens(datum, tokens);
    return parse_token_tape(std::move(tokens), macro_names);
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
