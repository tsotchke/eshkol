#ifndef ESHKOL_FRONTEND_OWNERSHIP_INTERNAL_H
#define ESHKOL_FRONTEND_OWNERSHIP_INTERNAL_H

#include <eshkol/core/ast_routing.h>
#include <eshkol/frontend/ownership.h>
#include <eshkol/frontend/syntax_color.h>
#include <eshkol/types/type_checker.h>


#include <algorithm>
#include <atomic>
#include <cctype>
#include <cstdint>
#include <cstring>
#include <memory>
#include <optional>
#include <sstream>
#include <utility>


namespace eshkol {
namespace ownership_detail {
namespace sr = strict_resources;


// ── value flow helpers for alias and escape checking ────────────────────
// Every expression a node evaluates or closes over, following the payload of
// each operator the macro expander traverses. Leaf operators have none.
template <class F>
void forEachChildExpr(const eshkol_ast_t* e, F&& f) {
    if (!e) return;
    if (e->type == ESHKOL_CONS) {
        f(e->cons_cell.car);
        f(e->cons_cell.cdr);
        return;
    }
    if (e->type != ESHKOL_OP) return;
    const auto& op = e->operation;
    auto each = [&](const eshkol_ast_t* nodes, uint64_t count) {
        if (nodes)
            for (uint64_t i = 0; i < count; ++i) f(&nodes[i]);
    };
    {
        enum class AstRoute { Sequence, Define, Lambda, Let, Match, Set, Guard, Raise, Values, CallCc, DynamicWind, The, Compose, Tensor, Diff, Derivative, Gradient, DirectionalDeriv, Taylor, WithRegion, Owned, Move, Shared, WeakRef, Borrow, CallWithValues, LetValues, CaseLambda, Parameterize, Call, OtherOperations };
        switch (eshkol::routeAstOperation(op.op,
            eshkol::AstRouteGroup<AstRoute::Sequence,
                ESHKOL_SEQUENCE_OP, ESHKOL_AND_OP, ESHKOL_OR_OP
            >{},
            eshkol::AstRouteGroup<AstRoute::Define, ESHKOL_DEFINE_OP>{},
            eshkol::AstRouteGroup<AstRoute::Lambda, ESHKOL_LAMBDA_OP>{},
            eshkol::AstRouteGroup<AstRoute::Let,
                ESHKOL_LET_OP, ESHKOL_LET_STAR_OP, ESHKOL_LETREC_OP, ESHKOL_LETREC_STAR_OP
            >{},
            eshkol::AstRouteGroup<AstRoute::Match, ESHKOL_MATCH_OP>{},
            eshkol::AstRouteGroup<AstRoute::Set, ESHKOL_SET_OP>{},
            eshkol::AstRouteGroup<AstRoute::Guard, ESHKOL_GUARD_OP>{},
            eshkol::AstRouteGroup<AstRoute::Raise, ESHKOL_RAISE_OP>{},
            eshkol::AstRouteGroup<AstRoute::Values, ESHKOL_VALUES_OP>{},
            eshkol::AstRouteGroup<AstRoute::CallCc, ESHKOL_CALL_CC_OP>{},
            eshkol::AstRouteGroup<AstRoute::DynamicWind, ESHKOL_DYNAMIC_WIND_OP>{},
            eshkol::AstRouteGroup<AstRoute::The, ESHKOL_THE_OP>{},
            eshkol::AstRouteGroup<AstRoute::Compose, ESHKOL_COMPOSE_OP>{},
            eshkol::AstRouteGroup<AstRoute::Tensor, ESHKOL_TENSOR_OP>{},
            eshkol::AstRouteGroup<AstRoute::Diff, ESHKOL_DIFF_OP>{},
            eshkol::AstRouteGroup<AstRoute::Derivative, ESHKOL_DERIVATIVE_OP>{},
            eshkol::AstRouteGroup<AstRoute::Gradient,
                ESHKOL_GRADIENT_OP, ESHKOL_JACOBIAN_OP, ESHKOL_HESSIAN_OP, ESHKOL_DIVERGENCE_OP,
                ESHKOL_CURL_OP, ESHKOL_LAPLACIAN_OP
            >{},
            eshkol::AstRouteGroup<AstRoute::DirectionalDeriv, ESHKOL_DIRECTIONAL_DERIV_OP>{},
            eshkol::AstRouteGroup<AstRoute::Taylor,
                ESHKOL_TAYLOR_OP, ESHKOL_DERIVATIVE_N_OP
            >{},
            eshkol::AstRouteGroup<AstRoute::WithRegion, ESHKOL_WITH_REGION_OP>{},
            eshkol::AstRouteGroup<AstRoute::Owned, ESHKOL_OWNED_OP>{},
            eshkol::AstRouteGroup<AstRoute::Move, ESHKOL_MOVE_OP>{},
            eshkol::AstRouteGroup<AstRoute::Shared, ESHKOL_SHARED_OP>{},
            eshkol::AstRouteGroup<AstRoute::WeakRef, ESHKOL_WEAK_REF_OP>{},
            eshkol::AstRouteGroup<AstRoute::Borrow, ESHKOL_BORROW_OP>{},
            eshkol::AstRouteGroup<AstRoute::CallWithValues, ESHKOL_CALL_WITH_VALUES_OP>{},
            eshkol::AstRouteGroup<AstRoute::LetValues,
                ESHKOL_LET_VALUES_OP, ESHKOL_LET_STAR_VALUES_OP
            >{},
            eshkol::AstRouteGroup<AstRoute::CaseLambda, ESHKOL_CASE_LAMBDA_OP>{},
            eshkol::AstRouteGroup<AstRoute::Parameterize, ESHKOL_PARAMETERIZE_OP>{},
            eshkol::AstRouteGroup<AstRoute::Call,
                ESHKOL_CALL_OP, ESHKOL_IF_OP, ESHKOL_ADD_OP, ESHKOL_SUB_OP,
                ESHKOL_MUL_OP, ESHKOL_DIV_OP, ESHKOL_QUASIQUOTE_OP, ESHKOL_UNQUOTE_OP,
                ESHKOL_UNQUOTE_SPLICING_OP, ESHKOL_COND_OP, ESHKOL_CASE_OP, ESHKOL_WHEN_OP,
                ESHKOL_UNLESS_OP, ESHKOL_DO_OP, ESHKOL_UNIFY_OP, ESHKOL_MAKE_SUBST_OP,
                ESHKOL_WALK_OP, ESHKOL_MAKE_FACT_OP, ESHKOL_MAKE_KB_OP, ESHKOL_KB_ASSERT_OP,
                ESHKOL_KB_QUERY_OP, ESHKOL_MAKE_FACTOR_GRAPH_OP, ESHKOL_FG_ADD_FACTOR_OP, ESHKOL_FG_INFER_OP,
                ESHKOL_FREE_ENERGY_OP, ESHKOL_EXPECTED_FREE_ENERGY_OP, ESHKOL_MAKE_WORKSPACE_OP, ESHKOL_WS_REGISTER_OP,
                ESHKOL_WS_STEP_OP, ESHKOL_FG_UPDATE_CPT_OP, ESHKOL_FG_OBSERVE_OP, ESHKOL_LOGIC_VAR_PRED_OP,
                ESHKOL_SUBSTITUTION_PRED_OP, ESHKOL_KB_PRED_OP, ESHKOL_FACT_PRED_OP, ESHKOL_FACTOR_GRAPH_PRED_OP,
                ESHKOL_WORKSPACE_PRED_OP, ESHKOL_KB_QUERY_PREFIX_OP, ESHKOL_DNC_MAKE_OP, ESHKOL_DNC_CONTENT_ADDR_OP,
                ESHKOL_DNC_LOC_ADDR_OP, ESHKOL_DNC_READ_OP, ESHKOL_DNC_WRITE_OP, ESHKOL_DNC_ALLOC_WEIGHTS_OP,
                ESHKOL_DNC_READ_GRAD_OP, ESHKOL_DNC_PRED_OP, ESHKOL_SDNC_PROGRAM_OP, ESHKOL_SDNC_RUN_OP,
                ESHKOL_SDNC_WEIGHT_GRAD_OP, ESHKOL_SDNC_PARAMS_OP, ESHKOL_SDNC_SET_PARAMS_OP, ESHKOL_SDNC_IMPROVE_OP,
                ESHKOL_SDNC_PRED_OP
            >{},
            eshkol::AstRouteGroup<AstRoute::OtherOperations,
                ESHKOL_INVALID_OP, ESHKOL_EXTERN_OP, ESHKOL_EXTERN_VAR_OP, ESHKOL_QUOTE_OP,
                ESHKOL_DEFINE_TYPE_OP, ESHKOL_IMPORT_OP, ESHKOL_REQUIRE_OP, ESHKOL_PROVIDE_OP,
                ESHKOL_TYPE_ANNOTATION_OP, ESHKOL_FORALL_OP, ESHKOL_DEFINE_SYNTAX_OP, ESHKOL_LET_SYNTAX_OP,
                ESHKOL_LETREC_SYNTAX_OP, ESHKOL_LOGIC_VAR_OP, ESHKOL_DEFINE_RECORD_TYPE_OP, ESHKOL_MAKE_PARAMETER_OP,
                ESHKOL_COND_EXPAND_OP, ESHKOL_INCLUDE_OP, ESHKOL_SYNTAX_ERROR_OP, ESHKOL_HOTT_OP
            >{}
        )) {
            case AstRoute::Sequence:
            each(op.sequence_op.expressions, op.sequence_op.num_expressions);
            return;
                    case AstRoute::Define:
            f(op.define_op.value);
            return;
                    case AstRoute::Lambda:
            f(op.lambda_op.body);
            return;
                    case AstRoute::Let:
            for (uint64_t i = 0; op.let_op.bindings && i < op.let_op.num_bindings; ++i) {
                const eshkol_ast_t& binding = op.let_op.bindings[i];
                if (binding.type == ESHKOL_CONS) f(binding.cons_cell.cdr);
            }
            f(op.let_op.body);
            return;
                    case AstRoute::Match:
            f(op.match_op.expr);
            for (uint64_t i = 0; op.match_op.clauses && i < op.match_op.num_clauses; ++i) {
                f(op.match_op.clauses[i].guard);
                f(op.match_op.clauses[i].body);
            }
            return;
                    case AstRoute::Set:
            f(op.set_op.value);
            return;
                    case AstRoute::Guard:
            each(op.guard_op.clauses, op.guard_op.num_clauses);
            each(op.guard_op.body, op.guard_op.num_body_exprs);
            return;
                    case AstRoute::Raise:
            f(op.raise_op.exception);
            return;
                    case AstRoute::Values:
            each(op.values_op.expressions, op.values_op.num_values);
            return;
                    case AstRoute::CallCc:
            f(op.call_cc_op.proc);
            return;
                    case AstRoute::DynamicWind:
            f(op.dynamic_wind_op.before);
            f(op.dynamic_wind_op.thunk);
            f(op.dynamic_wind_op.after);
            return;
                    case AstRoute::The:
            f(op.the_op.expr);
            return;
                    case AstRoute::Compose:
            f(op.compose_op.func_a);
            f(op.compose_op.func_b);
            return;
                    case AstRoute::Tensor:
            each(op.tensor_op.elements, op.tensor_op.total_elements);
            return;
                    case AstRoute::Diff:
            f(op.diff_op.expression);
            return;
                    case AstRoute::Derivative:
            f(op.derivative_op.function);
            f(op.derivative_op.point);
            return;
                    case AstRoute::Gradient:
            f(op.gradient_op.function);
            f(op.gradient_op.point);
            return;
                    case AstRoute::DirectionalDeriv:
            f(op.directional_deriv_op.function);
            f(op.directional_deriv_op.point);
            f(op.directional_deriv_op.direction);
            return;
                    case AstRoute::Taylor:
            f(op.taylor_op.function);
            f(op.taylor_op.point);
            f(op.taylor_op.order);
            return;
                    case AstRoute::WithRegion:
            each(op.with_region_op.body, op.with_region_op.num_body_exprs);
            return;
                    case AstRoute::Owned:
            f(op.owned_op.value);
            return;
                    case AstRoute::Move:
            f(op.move_op.value);
            return;
                    case AstRoute::Shared:
            f(op.shared_op.value);
            return;
                    case AstRoute::WeakRef:
            f(op.weak_ref_op.value);
            return;
                    case AstRoute::Borrow:
            f(op.borrow_op.value);
            each(op.borrow_op.body, op.borrow_op.num_body_exprs);
            return;
                    case AstRoute::CallWithValues:
            f(op.call_with_values_op.producer);
            f(op.call_with_values_op.consumer);
            return;
                    case AstRoute::LetValues:
            each(op.let_values_op.producers, op.let_values_op.num_bindings);
            f(op.let_values_op.body);
            return;
                    case AstRoute::CaseLambda:
            each(op.case_lambda_op.clauses, op.case_lambda_op.num_clauses);
            return;
                    case AstRoute::Parameterize:
            each(op.parameterize_op.params, op.parameterize_op.num_bindings);
            each(op.parameterize_op.values, op.parameterize_op.num_bindings);
            f(op.parameterize_op.body);
            return;
                    case AstRoute::Call:
            f(op.call_op.func);
            each(op.call_op.variables, op.call_op.num_vars);
            return;
                    case AstRoute::OtherOperations:
            return;


        }
    }
}


inline bool containsOwnershipForm(const eshkol_ast_t* e, unsigned depth = 0) {
    if (!e || depth > 4096) return e != nullptr;
    if (e->type == ESHKOL_OP && (e->operation.op == ESHKOL_OWNED_OP ||
                                 e->operation.op == ESHKOL_MOVE_OP ||
                                 e->operation.op == ESHKOL_BORROW_OP))
        return true;
    bool found = false;
    forEachChildExpr(e, [&](const eshkol_ast_t* child) {
        found = found || containsOwnershipForm(child, depth + 1);
    });
    return found;
}


// Builtins whose result holds no reference to an argument: numbers,
// booleans, characters, fresh strings and symbols, and the unspecified value.
inline bool isScalarResultBuiltin(const std::string& name) {
    if (!name.empty() && name.back() == '?') return true;
    static const std::set<std::string> names = {
        "+", "-", "*", "/", "=", "<", "<=", ">", ">=", "not", "quotient", "remainder",
        "modulo", "abs", "min", "max", "expt", "exp", "log", "sqrt", "sin", "cos", "tan",
        "asin", "acos", "atan", "floor", "ceiling", "round", "truncate", "square", "gcd",
        "lcm", "numerator", "denominator", "exact->inexact", "inexact->exact", "exact",
        "inexact", "number->string", "string->number", "length", "vector-length",
        "string-length", "string-ref", "char->integer", "integer->char", "symbol->string",
        "string->symbol", "string-append", "substring", "string-copy", "list->string",
        "string-upcase", "string-downcase", "display", "write", "newline", "write-string",
        "write-char", "print", "println", "void", "type-name", "bitwise-and", "bitwise-or",
        "bitwise-xor", "bitwise-not", "arithmetic-shift", "hash", "string-hash", "eq-hash"
    };
    return names.count(name) != 0;
}


// Builtins that may call a procedure argument with their other arguments.
inline bool callsProcedureArguments(const std::string& name) {
    static const char* const parts[] = {
        "map", "for-each", "fold", "reduce", "filter", "sort", "apply", "find", "any",
        "every", "count", "partition", "remove", "call-with", "call/cc", "with-",
        "dynamic-wind", "walk", "update", "spawn", "thread", "parallel", "future", "force",
        "promise", "tabulate", "iterate", "compose", "memo", "assoc", "member", "delete"
    };
    for (const char* part : parts)
        if (name.find(part) != std::string::npos) return true;
    return false;
}


// Builtins that keep an argument after they return. A Scheme mutator keeps
// every argument after the object it mutates; the others keep all of them.
enum class Keeps { NONE, AFTER_FIRST, ALL };
inline Keeps builtinKeeps(const std::string& name) {
    static const char* const parts[] = {
        "spawn", "thread", "register", "schedule", "async", "future", "send", "enqueue",
        "publish", "atexit", "set-", "parameter", "promise", "delay", "channel"
    };
    for (const char* part : parts)
        if (name.find(part) != std::string::npos) return Keeps::ALL;
    if (!name.empty() && name.back() == '!') return Keeps::AFTER_FIRST;
    return Keeps::NONE;
}


// What a procedure does with its arguments beyond computing its result.
struct ProcSummary {
    std::set<size_t> keeps;                       // parameter slots stored past the call
    std::map<size_t, std::set<size_t>> passes;    // procedure slot -> slots it receives
    size_t num_params = 0;
    bool rest = false;


    bool operator==(const ProcSummary& other) const {
        return keeps == other.keeps && passes == other.passes;
    }
    bool keepsNothing() const { return keeps.empty() && passes.empty(); }
    size_t slot(size_t argument) const {
        if (argument < num_params) return argument;
        return rest ? num_params : SIZE_MAX;
    }
};


class OwnershipAnalyzer {
public:
    using ResourceKind = sr::Kind;


    // Typestate of one tracked handle binding (docs/design/adr/0056-linear-handle-typestate.md).
    enum class ResourceState : uint8_t {
        NONE,
        ERROR_OR_LIVE,    // acquisition result not yet refined
        ERROR_ONLY,       // refined to the failure value: owns nothing
        LIVE,             // open
        CLOSED,           // consumed by its close operation
        CLOSED_OR_ERROR,  // closed on every path that acquired it
        MAYBE_LIVE,       // open on some paths only: an error at every use and at scope exit
        MOVED             // ownership transferred to another owner or returned
    };


    enum class CallableEffect : uint8_t {
        NONE,
        CONTRACT,          // a handle contract from inc/eshkol/strict_resource_contracts.h
        USER_FUNCTION,     // analyzed at each call site against the caller's handle states
        CONTINUATION,      // an escape-only continuation bound by call/cc
        LOOP,              // a named-let loop: tail calls are back edges
        TERMINAL_CONTROL,  // exit / error
        UNKNOWN_RESOURCE_EFFECT
    };


    // Ownership state for a variable
    using State = OwnershipState;
    struct VariableInfo {
        State state = State::UNOWNED;
        std::string defined_at;  // Location info for error messages
        bool is_owned_binding = false;   // Was bound with (owned ...)
        uint64_t binding_id = 0;
        ResourceKind resource_kind = ResourceKind::NONE;
        ResourceState resource_state = ResourceState::NONE;
        CallableEffect callable_effect = CallableEffect::NONE;
        std::string resource_alias;
        ResourceState moved_from_state = ResourceState::NONE;
        bool is_defined = false;
        const sr::Contract* contract = nullptr;
        bool is_proven_callable = false;
        bool is_verified_stdlib_primitive = false;
        const eshkol_ast_t* function_node = nullptr;  // DEFINE (function form) or LAMBDA node
        uint64_t function_scope_id = 0;                // scope the function closes over
        uint64_t frame_id = 0;                         // CONTINUATION / LOOP frame
        bool lent = false;                             // lent by a borrow scope that closes it
        bool is_exit = false;                          // TERMINAL_CONTROL that ends the process
        std::string unknown_reason;
        // Alias facts, recorded while the unit uses owned, move or borrow.
        std::set<uint64_t> reaches;                   // bindings its value may refer to
        const eshkol_ast_t* proc_node = nullptr;      // function definition or lambda it holds
        std::shared_ptr<const ProcSummary> summary;   // procedure accepted by an earlier input
        bool loop_proc = false;                       // a named-let loop procedure
        bool data = false;                            // holds a value that is never a procedure
        bool external = false;                        // declared here, defined by a linked object


        VariableInfo() = default;
        VariableInfo(State s, std::string at, bool owned, uint64_t id)
            : state(s), defined_at(std::move(at)), is_owned_binding(owned), binding_id(id) {}
    };


    // Ownership scope (lexical block)
    struct Scope {
        std::map<std::string, VariableInfo> variables;
        std::string name;  // For debugging
        uint64_t id = 0;
    };


    OwnershipAnalyzer(const ResourceContracts* contracts, bool follow_branches)
        : contracts_(contracts), follow_branches_(follow_branches), has_errors_(false) {}


    bool needsBranchAnalysis() const { return needs_branch_analysis_; }


    // Run analysis on all ASTs
    bool analyze(const std::vector<eshkol_ast_t>& asts, OwnershipBindings* globals) {
        has_errors_ = false;
        strict_resources_ = contracts_ != nullptr;
        errors_.clear();
        reported_.clear();
        scope_stack_.clear();
        borrowed_counts_.clear();
        branch_frames_.clear();
        accepted_factory_nodes_.clear();
        accepted_move_nodes_.clear();
        allowed_resource_use_nodes_.clear();
        parallel_binding_info_.clear();
        call_position_nodes_.clear();
        proc_arg_nodes_.clear();
        alias_value_nodes_.clear();
        named_lambda_nodes_.clear();
        inline_lambdas_.clear();
        inline_pre_states_.clear();
        pending_procs_.clear();
        let_init_nodes_.clear();
        closed_frames_.clear();
        pending_bind_.clear();
        last_call_result_.clear();
        frames_.clear();
        saved_snapshots_.clear();
        summary_memo_.clear();
        in_progress_.clear();
        memoizable_stack_.clear();
        classification_memo_.clear();
        classification_in_progress_.clear();
        call_chain_.clear();
        fn_ = nullptr;
        dead_ = false;
        handler_depth_ = 0;
        callable_epoch_ = 0;
        capture_scan_truncated_ = false;
        next_binding_id_ = 1;
        next_scope_id_ = 1;
        next_frame_id_ = 1;


        if (strict_resources_) {
            for (const auto& module : contracts_->untrusted_modules)
                reportResourceError(module +
                    " source does not match the pinned stock SDK contract; resource effects are unsupported");
        }


        // Push global scope
        pushScope("global");
        if (globals) loadSession(*globals);
        prepareAliasTracking(asts, globals);
        prepareStrictBindings(asts);


        // Required module ASTs are also executed by the compiler/JIT module
        // loader. Check their top-level initializers under the same effect
        // policy as user forms; DEFINE_OP already suppresses traversal into
        // function bodies, which are declarations rather than initializers.
        for (size_t i = 0; i < asts.size(); ++i) {
            analyzeAST(&asts[i], true);
            if (needs_branch_analysis_) return false;
        }


        if (strict_resources_) {
            checkResourceScopeExit();
        }


        // Check global scope exit
        checkScopeExit();
        if (globals && !has_errors_) saveSession(*globals);
        popScope();


        return !has_errors_;
    }


    // Get error messages
    const std::vector<std::string>& getErrors() const { return errors_; }
private:
    const ResourceContracts* contracts_;
    bool follow_branches_;
    bool needs_branch_analysis_ = false;
    const sr::Contract* trustedResourceContract(const eshkol_ast_t* ast) {
        if (!contracts_ || !ast || ast->type != ESHKOL_OP || ast->operation.op != ESHKOL_DEFINE_OP ||
            !ast->operation.define_op.name) return nullptr;
        auto it = contracts_->definitions.find(ast->operation.define_op.name);
        return it == contracts_->definitions.end() ? nullptr : it->second;
    }


    bool hasVerifiedStdlibScalarPrimitiveName(const char* name) {
        return contracts_ && name && contracts_->scalar_primitives.count(name) != 0;
    }


    bool isVerifiedStdlibScalarPrimitive(const eshkol_ast_t* ast) {
        if (!ast || ast->type != ESHKOL_OP) return false;
        const char* name = nullptr;
        if (ast->operation.op == ESHKOL_DEFINE_OP)
            name = ast->operation.define_op.name;
        else if (ast->operation.op == ESHKOL_EXTERN_OP)
            name = ast->operation.extern_op.name;
        return hasVerifiedStdlibScalarPrimitiveName(name);
    }


    const sr::Contract* verifiedStdlibContract(const eshkol_ast_t* ast) {
        if (!contracts_ || !ast || ast->type != ESHKOL_OP) return nullptr;
        const char* name = nullptr;
        if (ast->operation.op == ESHKOL_DEFINE_OP)
            name = ast->operation.define_op.name;
        else if (ast->operation.op == ESHKOL_EXTERN_OP)
            name = ast->operation.extern_op.name;
        auto it = name ? contracts_->stdlib_contracts.find(name) : contracts_->stdlib_contracts.end();
        return it == contracts_->stdlib_contracts.end() ? nullptr : it->second;
    }


    std::vector<Scope> scope_stack_;
    std::vector<std::string> errors_;
    std::set<std::string> reported_;
    bool has_errors_;
    bool strict_resources_ = false;


    struct WorkItem {
        enum class Kind { AST, LET_BINDING, LET_SEQUENTIAL_INSTALL,
                          LET_PARALLEL_INIT, LET_PARALLEL_INSTALL,
                          EXIT_SCOPE, UNBORROW, IF_AFTER_CONDITION,
                          IF_AFTER_TRUE, IF_AFTER_FALSE, COND_CLAUSE,
                          LOOP_END, LOOP_BACKEDGE, DO_INSTALL, DO_AFTER_TEST,
                          DO_AFTER_ITERATION, DO_EXIT, GUARD_AFTER_BODY,
                          GUARD_JOIN, WIND_ENTER, WIND_AFTER_BODY,
                          WIND_AFTER_RAISES, WIND_FORWARD, CALLCC_JOIN,
                          INLINE_END, CALL_AFTER, USER_CALL_APPLY,
                          TERMINAL_AFTER, RAISE_AFTER, POP_FRAME };
        Kind kind = Kind::AST;
        const eshkol_ast_t* ast = nullptr;
        const eshkol_operations_t* op = nullptr;
        uint64_t index = 0;
        std::string name;
        uint64_t binding_id = 0;
        uint64_t branch_id = 0;
        bool resource_effects_enabled = true;
        const eshkol_ast_t* clauses = nullptr;
        uint64_t count = 0;
        bool flag = false;


        static WorkItem astNode(const eshkol_ast_t* node,
                                bool resource_effects_enabled = true) {
            WorkItem item;
            item.ast = node;
            item.resource_effects_enabled = resource_effects_enabled;
            return item;
        }
        static WorkItem continuation(Kind kind, const eshkol_operations_t* op,
                                     uint64_t index = 0,
                                     bool resource_effects_enabled = true) {
            WorkItem item;
            item.kind = kind;
            item.op = op;
            item.index = index;
            item.resource_effects_enabled = resource_effects_enabled;
            return item;
        }
        static WorkItem unborrow(uint64_t binding_id) {
            WorkItem item;
            item.kind = Kind::UNBORROW;
            item.binding_id = binding_id;
            return item;
        }
        static WorkItem branchContinuation(Kind kind, const eshkol_ast_t* node,
                                           uint64_t branch_id,
                                           bool resource_effects_enabled = true) {
            WorkItem item;
            item.kind = kind;
            item.ast = node;
            item.branch_id = branch_id;
            item.resource_effects_enabled = resource_effects_enabled;
            return item;
        }
        static WorkItem marker(Kind kind, const eshkol_ast_t* node, uint64_t id,
                               bool resource_effects_enabled = true) {
            WorkItem item;
            item.kind = kind;
            item.ast = node;
            item.branch_id = id;
            item.resource_effects_enabled = resource_effects_enabled;
            return item;
        }
        static WorkItem condClause(const eshkol_ast_t* clauses, uint64_t count,
                                   uint64_t index, bool is_guard,
                                   bool resource_effects_enabled = true) {
            WorkItem item;
            item.kind = Kind::COND_CLAUSE;
            item.clauses = clauses;
            item.count = count;
            item.index = index;
            item.flag = is_guard;
            item.resource_effects_enabled = resource_effects_enabled;
            return item;
        }
    };


    // Analysis state at one program point: every lexical binding's typestate,
    // the active loans, and whether the point is reachable.
    struct Snapshot {
        std::vector<Scope> scopes;
        std::map<uint64_t, size_t> borrows;
        bool dead = false;
    };


    struct BranchFrame {
        const eshkol_ast_t* condition = nullptr;
        bool resource_effects_enabled = true;
        std::vector<WorkItem> true_items;
        std::vector<WorkItem> false_items;
        Snapshot base;
        Snapshot true_state;
    };


    // Control frames that collect the states of non-local exits.
    enum class FrameKind { GUARD, WIND, CALLCC, LOOP, DO };
    struct Frame {
        FrameKind kind = FrameKind::GUARD;
        uint64_t id = 0;
        size_t depth = 0;            // scopes [0, depth) survive the exit
        bool any = false;            // GUARD/WIND: raise points; CALLCC: escapes
        Snapshot exits;
        bool raised = false;                  // WIND: an exception passes through
        std::set<uint64_t> escape_targets;    // WIND: continuations that escape through it
        // LOOP / DO
        std::string loop_name;
        uint64_t loop_binding_id = 0;
        std::map<uint64_t, ResourceState> entry_states;
        std::map<uint64_t, ResourceKind> entry_kinds;
        std::map<uint64_t, size_t> entry_borrows;
        std::set<const eshkol_ast_t*> tail_calls;
    };


    // Return facts for the function body being analyzed at a call site.
    struct FunctionContext {
        std::string name;
        std::set<const eshkol_ast_t*> return_nodes;
        std::set<uint64_t> param_ids;
        size_t function_depth = 0;
        bool returned_handle = false;
        bool returned_value = false;
        bool return_conflict = false;
        bool may_exit = false;          // some path ends the process
        bool may_raise_unhandled = false;  // some path raises with no handler in the chain
        ResourceKind return_kind = ResourceKind::NONE;
        ResourceState return_state = ResourceState::NONE;
    };


    struct ParamPost {
        size_t index = 0;
        ResourceKind resource_kind = ResourceKind::NONE;
        ResourceState resource_state = ResourceState::NONE;
        ResourceState moved_from_state = ResourceState::NONE;
        State state = State::UNOWNED;
    };


    // Effect of one call on the caller's handles, computed by analyzing the
    // callee body against the caller's handle states (context-sensitive).
    struct Summary {
        bool dead = false;
        std::vector<std::pair<uint64_t, VariableInfo>> env_post;
        std::vector<ParamPost> param_post;
        bool returns_handle = false;
        ResourceKind return_kind = ResourceKind::NONE;
        ResourceState return_state = ResourceState::NONE;
        bool may_exit = false;
        bool may_raise_unhandled = false;
    };


    struct ArgHandle {
        size_t index = 0;
        uint64_t caller_id = 0;  // 0: a handle lent by a borrow scope
        ResourceKind kind = ResourceKind::NONE;
        ResourceState state = ResourceState::NONE;
        bool borrowed = false;
        bool lent = false;
        std::string name;
    };


    struct PendingCall {
        VariableInfo function;
        std::string name;
        std::vector<ArgHandle> handles;
        std::set<size_t> pure_callables;
        const sr::Contract* lender = nullptr;  // borrow scope applying a named procedure
        sr::ProcMode mode = sr::ProcMode::ONCE;
    };


    struct InlineLambda {
        sr::ProcMode mode = sr::ProcMode::ONCE;
        ResourceKind lend_kind = ResourceKind::NONE;
        std::string lender;
    };


    struct InProgress {
        size_t depth = 0;
        Summary assumption;
        bool used = false;
    };


    // Mixed-case enumerators: the Windows SDK defines PURE as a macro.
    enum class FnClass { Pure, Relevant, Unknown };
    struct FnClassResult {
        FnClass cls = FnClass::Pure;
        std::string reason;
    };


    struct FunctionShape {
        const eshkol_ast_t* params = nullptr;
        uint64_t num_params = 0;
        const eshkol_ast_t* body = nullptr;
        const char* rest = nullptr;
    };


    struct SavedContext {
        std::vector<Scope> scopes;
        std::map<uint64_t, size_t> borrows;
        bool dead = false;
        std::vector<Frame> frames;
        int handler_depth = 0;
        FunctionContext* fn = nullptr;
        bool effects = true;
        std::vector<size_t> markers;
    };


    static std::string kindText(ResourceKind kind) { return sr::kindName(kind); }
    static std::string acceptedText(uint32_t mask) {
        std::string out;
        for (unsigned k = 1; k < static_cast<unsigned>(ResourceKind::COUNT); ++k) {
            if (!(mask & (1u << k))) continue;
            if (!out.empty()) out += " or ";
            out += sr::kindName(static_cast<ResourceKind>(k));
        }
        return out.empty() ? "no handle" : out;
    }
    static std::string stateText(ResourceState state) {
        switch (state) {
            case ResourceState::ERROR_OR_LIVE: return "not yet checked for failure";
            case ResourceState::ERROR_ONLY: return "a failed acquisition";
            case ResourceState::LIVE: return "open";
            case ResourceState::CLOSED: return "closed";
            case ResourceState::CLOSED_OR_ERROR: return "closed";
            case ResourceState::MAYBE_LIVE: return "open on some paths only";
            case ResourceState::MOVED: return "moved";
            default: return "untracked";
        }
    }
    static ResourceState initialFactoryState(ResourceKind kind) {
        return sr::failureOf(kind) == sr::Failure::RAISES ? ResourceState::LIVE
                                                          : ResourceState::ERROR_OR_LIVE;
    }
    struct Callee {
        CallableEffect effect = CallableEffect::NONE;
        const sr::Contract* contract = nullptr;
        VariableInfo* binding = nullptr;
        std::string name;
    };
    Callee resolveCallee(const eshkol_ast_t* func) {
        Callee callee;
        callee.name = getVarName(func);
        if (callee.name.empty()) return callee;
        callee.binding = lookupVariable(callee.name);
        if (callee.binding) {
            if (callee.binding->is_verified_stdlib_primitive) return callee;
            callee.effect = callee.binding->callable_effect;
            callee.contract = callee.binding->contract;
            return callee;
        }
        unresolvedCallable(callee.name, &callee.effect, &callee.contract);
        return callee;
    }
    static bool contractHasHandleEffect(const sr::Contract* contract) {
        if (!contract) return false;
        if (contract->role == sr::Role::SAFE) return false;
        if (contract->role == sr::Role::OBSERVE) {
            for (const auto& arg : contract->handle_args)
                if (arg.index >= 0 && !arg.optional) return true;
            return false;
        }
        return true;
    }
    static bool isTrueLiteral(const eshkol_ast_t* node) {
        return node && node->type == ESHKOL_BOOL && node->int64_val != 0;
    }
    State joinOwnershipState(State left, State right) const {
        if (left == right) return left;
        if (left == State::MOVED || right == State::MOVED ||
            left == State::MAYBE_MOVED || right == State::MAYBE_MOVED)
            return State::MAYBE_MOVED;
        return State::UNOWNED;
    }
    Frame* findFrame(uint64_t id) {
        for (auto it = frames_.rbegin(); it != frames_.rend(); ++it)
            if (it->id == id) return &*it;
        return nullptr;
    }
    struct PreparedBinding {
        CallableEffect effect = CallableEffect::NONE;
        const sr::Contract* contract = nullptr;
        const eshkol_ast_t* function_node = nullptr;
        bool proven = false;
        bool is_exit = false;
        ResourceKind future_kind = ResourceKind::NONE;
        std::string unknown_reason;
    };
    PreparedBinding prepareFromName(const std::string& source,
                                    const std::map<std::string, PreparedBinding>& known) const {
        PreparedBinding out;
        auto it = known.find(source);
        if (it != known.end()) {
            out = it->second;
            out.future_kind = ResourceKind::NONE;
            return out;
        }
        unresolvedCallable(source, &out.effect, &out.contract);
        out.is_exit = source == "exit";
        if (out.effect == CallableEffect::UNKNOWN_RESOURCE_EFFECT) {
            out.unknown_reason = "builtin '" + source + "' has no strict resource effect summary";
            out.proven = false;
        } else {
            out.proven = out.effect != CallableEffect::NONE || isKnownResourceSafeBuiltin(source);
        }
        return out;
    }
    static void decomposeDo(const eshkol_operations_t& op,
                            std::vector<const eshkol_ast_t*>* bindings,
                            const eshkol_ast_t** test, const eshkol_ast_t** results) {
        const eshkol_ast_t* main = op.call_op.func;
        if (!main || main->type != ESHKOL_CONS) return;
        const eshkol_ast_t* list = main->cons_cell.car;
        if (list && list->type == ESHKOL_OP && list->operation.op == ESHKOL_CALL_OP)
            for (uint64_t i = 0; i < list->operation.call_op.num_vars; ++i)
                bindings->push_back(&list->operation.call_op.variables[i]);
        const eshkol_ast_t* clause = main->cons_cell.cdr;
        if (clause && clause->type == ESHKOL_CONS) {
            *test = clause->cons_cell.car;
            *results = clause->cons_cell.cdr;
        }
    }
    static FunctionShape functionShape(const eshkol_ast_t* node) {
        FunctionShape shape;
        if (!node || node->type != ESHKOL_OP) return shape;
        if (node->operation.op == ESHKOL_DEFINE_OP && node->operation.define_op.is_function) {
            shape.params = node->operation.define_op.parameters;
            shape.num_params = node->operation.define_op.num_params;
            shape.body = node->operation.define_op.value;
            shape.rest = node->operation.define_op.rest_param;
        } else if (node->operation.op == ESHKOL_LAMBDA_OP) {
            shape.params = node->operation.lambda_op.parameters;
            shape.num_params = node->operation.lambda_op.num_params;
            shape.body = node->operation.lambda_op.body;
            shape.rest = node->operation.lambda_op.rest_param;
        }
        return shape;
    }
    /** @brief Move the owner of @p argument out, for an operation that takes
     *  ownership of the handle (sr::HandleArg::consumed).
     *
     *  The produced value — a TLS session over the stream it was handshaked
     *  on, say — is the single close site from then on, so the caller's owner
     *  becomes moved-from and a later use or close of it is reported. A
     *  borrowed owner cannot be given away at all. */
    void moveHandleOwner(const eshkol_ast_t* argument, const std::string& operation,
                         bool retired = false) {
        const std::string name = getVarName(argument);
        VariableInfo* info = name.empty() ? nullptr : lookupVariable(name);
        if (!info || info->resource_kind == ResourceKind::NONE) return;
        if (info->lent || isBorrowed(info->binding_id)) {
            reportResourceError("cannot pass borrowed resource '" + name + "' to " + operation +
                ", which takes ownership of it");
            return;
        }
        if (info->resource_state == ResourceState::LIVE ||
            (retired && info->resource_state == ResourceState::CLOSED)) {
            info->moved_from_state = info->resource_state;
            info->resource_state = ResourceState::MOVED;
            info->state = State::MOVED;
        }
    }
    static bool sameMutable(const VariableInfo& a, const VariableInfo& b) {
        return a.resource_kind == b.resource_kind && a.resource_state == b.resource_state &&
               a.moved_from_state == b.moved_from_state && a.state == b.state &&
               a.callable_effect == b.callable_effect && a.contract == b.contract &&
               a.function_node == b.function_node && a.is_proven_callable == b.is_proven_callable &&
               a.lent == b.lent && a.is_defined == b.is_defined;
    }
    static bool sameSummary(const Summary& a, const Summary& b) {
        if (a.dead != b.dead || a.returns_handle != b.returns_handle ||
            a.may_exit != b.may_exit || a.may_raise_unhandled != b.may_raise_unhandled ||
            a.return_kind != b.return_kind || a.return_state != b.return_state ||
            a.env_post.size() != b.env_post.size() || a.param_post.size() != b.param_post.size())
            return false;
        for (size_t i = 0; i < a.env_post.size(); ++i)
            if (a.env_post[i].first != b.env_post[i].first ||
                !sameMutable(a.env_post[i].second, b.env_post[i].second)) return false;
        for (size_t i = 0; i < a.param_post.size(); ++i)
            if (a.param_post[i].index != b.param_post[i].index ||
                a.param_post[i].resource_kind != b.param_post[i].resource_kind ||
                a.param_post[i].resource_state != b.param_post[i].resource_state ||
                a.param_post[i].state != b.param_post[i].state) return false;
        return true;
    }
    static void copyMutable(VariableInfo& target, const VariableInfo& source) {
        target.resource_kind = source.resource_kind;
        target.resource_state = source.resource_state;
        target.moved_from_state = source.moved_from_state;
        target.state = source.state;
        target.callable_effect = source.callable_effect;
        target.contract = source.contract;
        target.function_node = source.function_node;
        target.function_scope_id = source.function_scope_id;
        target.is_proven_callable = source.is_proven_callable;
        target.lent = source.lent;
        target.is_defined = source.is_defined;
        target.unknown_reason = source.unknown_reason;
    }
    Summary analyzeFunctionCall(const VariableInfo& fn, const std::string& name,
                                const std::vector<ArgHandle>& handles,
                                const std::set<size_t>& pure_callables) {
        int env_depth = findScopeIndexById(fn.function_scope_id);
        const bool escaped = env_depth < 0;
        if (escaped) env_depth = 0;
        const std::string key = summaryKey(fn, env_depth, handles, pure_callables);
        auto memo = summary_memo_.find(key);
        if (memo != summary_memo_.end()) return memo->second;
        auto running = in_progress_.find(key);
        if (running != in_progress_.end()) {
            running->second.used = true;
            for (size_t j = running->second.depth + 1; j < memoizable_stack_.size(); ++j)
                memoizable_stack_[j] = false;
            return running->second.assumption;
        }
        if (call_chain_.size() > 64) {
            reportResourceError("call chain through '" + name + "' is deeper than the checker follows");
            return Summary{};
        }
        const size_t depth = memoizable_stack_.size();
        memoizable_stack_.push_back(true);
        InProgress progress;
        progress.depth = depth;
        progress.assumption.dead = true;
        in_progress_[key] = progress;
        const size_t error_mark = errors_.size();
        Summary result;
        bool converged = false;
        for (int iteration = 0; iteration < 6; ++iteration) {
            in_progress_[key].used = false;
            truncateErrors(error_mark);
            Summary current = runFunctionBody(fn, name, env_depth, escaped, handles, pure_callables);
            if (!in_progress_[key].used || sameSummary(current, in_progress_[key].assumption)) {
                result = std::move(current);
                converged = true;
                break;
            }
            in_progress_[key].assumption = current;
            result = std::move(current);
        }
        in_progress_.erase(key);
        const bool memoizable = memoizable_stack_.back();
        memoizable_stack_.pop_back();
        if (!converged)
            reportResourceError("recursive function '" + name +
                "' does not reach a stable handle state; the checker cannot summarize it");
        if (memoizable && converged) summary_memo_[key] = result;
        return result;
    }
    Summary runFunctionBody(const VariableInfo& fn, const std::string& name, int env_depth,
                            bool escaped, const std::vector<ArgHandle>& handles,
                            const std::set<size_t>& pure_callables) {
        SavedContext saved = saveContext();
        const bool caller_has_handler = saved.handler_depth > 0 || hasHandlerFrame();
        std::vector<Scope> env(saved.scopes.begin(),
                               saved.scopes.begin() + std::min<size_t>(saved.scopes.size(),
                                                                       static_cast<size_t>(env_depth) + 1));
        scope_stack_ = std::move(env);
        body_markers_.clear();
        // While the call runs, a handle passed as an argument is owned by its
        // parameter; the caller's binding is not a second owner the callee
        // may use or must close.
        for (const auto& handle : handles) {
            if (handle.caller_id == 0) continue;
            if (VariableInfo* outer = findBindingById(handle.caller_id)) {
                outer->moved_from_state = outer->resource_state;
                outer->resource_state = ResourceState::MOVED;
            }
        }
        borrowed_counts_ = saved.borrows;
        dead_ = false;
        frames_.clear();
        handler_depth_ = caller_has_handler ? 1 : 0;
        FunctionShape shape = functionShape(fn.function_node);
        FunctionContext context;
        context.name = name;
        collectTailNodes(shape.body, context.return_nodes, false);
        for (const auto* tail : context.return_nodes)
            if (tail->type == ESHKOL_OP && tail->operation.op == ESHKOL_CALL_OP)
                accepted_factory_nodes_.insert(tail);
        fn_ = &context;
        call_chain_.push_back(name);
        pushScope("function " + name);
        context.function_depth = scope_stack_.size() - 1;
        std::map<size_t, std::string> param_names;
        for (uint64_t i = 0; i < shape.num_params; ++i) {
            const std::string param = getVarName(&shape.params[i]);
            if (param.empty()) continue;
            VariableInfo info{State::UNOWNED, param, false, next_binding_id_++};
            info.is_defined = true;
            if (pure_callables.count(static_cast<size_t>(i))) info.is_proven_callable = true;
            for (const auto& handle : handles) {
                if (handle.index != i) continue;
                info.resource_kind = handle.kind;
                info.resource_state = handle.state;
                info.resource_alias = param;
                info.lent = handle.lent;
                if (handle.borrowed || handle.lent) ++borrowed_counts_[info.binding_id];
                context.param_ids.insert(info.binding_id);
                param_names[handle.index] = param;
            }
            currentScope().variables[param] = std::move(info);
        }
        if (shape.rest) currentScope().variables[shape.rest] =
            VariableInfo{State::UNOWNED, shape.rest, false, next_binding_id_++};
        (void)escaped;
        analyzeAST(shape.body, true);


        Summary summary;
        summary.dead = dead_;
        if (!dead_) {
            for (const auto& entry : currentScope().variables) {
                const auto& info = entry.second;
                if (context.param_ids.count(info.binding_id) || info.lent) continue;
                if (info.resource_kind != ResourceKind::NONE && isLiveResourceState(info.resource_state))
                    reportResourceError("handle '" + entry.first + "' (" + kindText(info.resource_kind) +
                        ") may still be open when function '" + name +
                        "' returns; close it on every path or return it");
            }
            if (context.returned_handle && context.returned_value)
                reportResourceError("function '" + name + "' returns an owned handle on some paths "
                    "and another value on others; a caller cannot know whether to close the result");
            if (context.return_conflict)
                reportResourceError("function '" + name + "' returns handles of different kinds");
        }
        for (const auto& entry : param_names) {
            auto it = currentScope().variables.find(entry.second);
            if (it == currentScope().variables.end()) continue;
            ParamPost post;
            post.index = entry.first;
            post.resource_kind = it->second.resource_kind;
            post.resource_state = it->second.resource_state;
            post.moved_from_state = it->second.moved_from_state;
            post.state = it->second.state;
            summary.param_post.push_back(post);
            auto borrow = borrowed_counts_.find(it->second.binding_id);
            if (borrow != borrowed_counts_.end()) borrowed_counts_.erase(borrow);
        }
        summary.returns_handle = context.returned_handle && !context.returned_value;
        summary.may_exit = context.may_exit;
        summary.may_raise_unhandled = context.may_raise_unhandled;
        summary.return_kind = context.return_kind;
        summary.return_state = context.return_state;
        popScope();
        for (size_t i = 0; i < scope_stack_.size() && i < saved.scopes.size(); ++i) {
            for (const auto& entry : scope_stack_[i].variables) {
                auto before = saved.scopes[i].variables.find(entry.first);
                if (before != saved.scopes[i].variables.end() &&
                    before->second.binding_id == entry.second.binding_id &&
                    sameMutable(before->second, entry.second))
                    continue;
                if (before == saved.scopes[i].variables.end() ||
                    before->second.binding_id != entry.second.binding_id)
                    continue;  // a binding the callee introduced at an outer level
                summary.env_post.emplace_back(entry.second.binding_id, entry.second);
            }
        }
        call_chain_.pop_back();
        restoreContext(saved);
        return summary;
    }
    Frame makeLoopFrame(FrameKind kind, const std::string& name, uint64_t binding_id) {
        Frame frame;
        frame.kind = kind;
        frame.id = next_frame_id_++;
        // The loop's own scope is checked on the back edge: a handle defined
        // directly in the body must be closed before the next iteration.
        frame.depth = scope_stack_.empty() ? 0 : scope_stack_.size() - 1;
        frame.loop_name = name;
        frame.loop_binding_id = binding_id;
        for (const auto& scope : scope_stack_)
            for (const auto& entry : scope.variables)
                if (entry.second.resource_kind != ResourceKind::NONE) {
                    frame.entry_states[entry.second.binding_id] = entry.second.resource_state;
                    frame.entry_kinds[entry.second.binding_id] = entry.second.resource_kind;
                }
        frame.entry_borrows = borrowed_counts_;
        return frame;
    }
    Scope& currentScope() {
        return scope_stack_.back();
    }
    uint64_t next_binding_id_ = 1;
    uint64_t next_scope_id_ = 1;
    uint64_t next_frame_id_ = 1;
    std::map<uint64_t, size_t> borrowed_counts_;
    uint64_t next_branch_id_ = 1;
    std::map<uint64_t, BranchFrame> branch_frames_;
    std::set<const eshkol_ast_t*> accepted_factory_nodes_;
    std::set<const eshkol_ast_t*> accepted_move_nodes_;
    struct LoanResult {
        uint64_t owner;
        std::set<const eshkol_ast_t*> expressions;
    };
    std::vector<LoanResult> loan_results_;
    std::set<const eshkol_ast_t*> allowed_resource_use_nodes_;
    std::map<const eshkol_ast_t*, VariableInfo> parallel_binding_info_;
    std::set<const eshkol_ast_t*> call_position_nodes_;
    std::set<const eshkol_ast_t*> proc_arg_nodes_;
    std::set<const eshkol_ast_t*> alias_value_nodes_;
    std::set<const eshkol_ast_t*> named_lambda_nodes_;
    std::set<const eshkol_ast_t*> let_init_nodes_;
    std::map<const eshkol_ast_t*, InlineLambda> inline_lambdas_;
    std::vector<std::map<uint64_t, ResourceState>> inline_pre_states_;
    std::map<uint64_t, PendingCall> pending_procs_;
    std::map<const eshkol_ast_t*, uint64_t> pending_bind_;
    std::map<const eshkol_ast_t*, std::pair<ResourceKind, ResourceState>> last_call_result_;
    std::vector<Frame> frames_;
    std::map<uint64_t, Frame> closed_frames_;
    std::map<uint64_t, Snapshot> saved_snapshots_;
    std::map<std::string, Summary> summary_memo_;
    std::map<std::string, InProgress> in_progress_;
    std::vector<bool> memoizable_stack_;
    std::map<const eshkol_ast_t*, FnClassResult> classification_memo_;
    std::set<const eshkol_ast_t*> classification_in_progress_;
    std::vector<std::string> call_chain_;
    FunctionContext* fn_ = nullptr;
    bool dead_ = false;
    int handler_depth_ = 0;
    uint64_t callable_epoch_ = 0;
    bool capture_scan_truncated_ = false;
    std::set<std::string> captured_builtin_contracts_;
    bool active_resource_effects_enabled_ = true;
    WorkItem astChild(const eshkol_ast_t* node) const {
        return WorkItem::astNode(node, active_resource_effects_enabled_);
    }
    static hott::BorrowState borrowState(const VariableInfo& binding) {
        if (binding.state == State::MOVED || binding.state == State::MAYBE_MOVED)
            return hott::BorrowState::Moved;
        return hott::BorrowState::Owned;
    }
    static void pushItems(std::vector<WorkItem>& work, const std::vector<WorkItem>& items) {
        for (size_t i = items.size(); i > 0; --i) work.push_back(items[i - 1]);
    }
    using Reach = std::set<uint64_t>;
    struct ScopedOut {
        std::string name;
        State state = State::UNOWNED;
        bool owner = false;
        Reach reaches;
    };
    struct ParamReach {
        std::vector<Reach> positional;
        Reach all;
    };
    struct BindingView {
        std::string name;
        State state = State::UNOWNED;
        bool owner = false;
        const Reach* reaches = nullptr;
    };
    bool alias_tracking_ = false;
    bool record_procs_ = false;                   // keep procedure facts for a session
    std::map<uint64_t, ScopedOut> scoped_out_;
    std::map<std::string, uint64_t> predeclared_;
    std::map<uint64_t, std::string> predeclared_names_;
    std::set<uint64_t> future_owners_;
    std::map<std::string, const eshkol_ast_t*> global_procs_;
    std::set<std::string> global_names_;
    std::set<std::string> external_names_;
    std::vector<size_t> body_markers_;
    std::vector<std::set<std::string>> shadows_;  // binder names inside a value being measured
    std::set<const eshkol_ast_t*> immediate_lambdas_;
    std::set<const eshkol_ast_t*> clause_nodes_;
    std::map<const eshkol_ast_t*, ParamReach> lambda_param_reach_;
    std::map<const eshkol_ast_t*, ProcSummary> proc_table_;
    std::set<const eshkol_ast_t*> proc_final_;
    static bool isLambdaNode(const eshkol_ast_t* e) {
        return e && e->type == ESHKOL_OP && e->operation.op == ESHKOL_LAMBDA_OP;
    }
    template <class Visit>
    bool visitBinder(const eshkol_ast_t* e, Visit&& visit) {
        if (!e || e->type != ESHKOL_OP) return false;
        const auto& op = e->operation;
        auto shadow = [&](const std::vector<std::string>& names, const eshkol_ast_t* body) {
            shadows_.emplace_back(names.begin(), names.end());
            visit(body);
            shadows_.pop_back();
        };
        auto params = [&](const eshkol_ast_t* list, uint64_t count, const char* rest) {
            std::vector<std::string> names;
            for (uint64_t i = 0; list && i < count; ++i) names.push_back(getVarName(&list[i]));
            if (rest) names.push_back(rest);
            return names;
        };
        if (op.op == ESHKOL_LAMBDA_OP) {
            shadow(params(op.lambda_op.parameters, op.lambda_op.num_params, op.lambda_op.rest_param),
                   op.lambda_op.body);
            return true;
        }
        if (op.op == ESHKOL_DEFINE_OP && op.define_op.is_function) {
            shadow(params(op.define_op.parameters, op.define_op.num_params, op.define_op.rest_param),
                   op.define_op.value);
            return true;
        }
        if (op.op == ESHKOL_LET_OP || op.op == ESHKOL_LET_STAR_OP || op.op == ESHKOL_LETREC_OP ||
            op.op == ESHKOL_LETREC_STAR_OP) {
            std::vector<std::string> names;
            if (op.let_op.name) names.push_back(op.let_op.name);
            for (uint64_t i = 0; op.let_op.bindings && i < op.let_op.num_bindings; ++i) {
                const eshkol_ast_t& binding = op.let_op.bindings[i];
                if (binding.type != ESHKOL_CONS) continue;
                names.push_back(getVarName(binding.cons_cell.car));
                visit(binding.cons_cell.cdr);
            }
            shadow(names, op.let_op.body);
            return true;
        }
        return false;
    }
    class ProcScan {
    public:
        ProcScan(OwnershipAnalyzer& analyzer, ProcSummary& out, std::vector<const eshkol_ast_t*>& deps)
            : a_(analyzer), out_(out), deps_(deps) {}


        void run(const eshkol_ast_t* proc) {
            const FunctionShape shape = functionShape(proc);
            out_.num_params = shape.num_params;
            out_.rest = shape.rest != nullptr;
            for (uint64_t i = 0; i < shape.num_params; ++i)
                env_.push_back({a_.getVarName(&shape.params[i]), Tokens{static_cast<size_t>(i)}});
            if (shape.rest) env_.push_back({shape.rest, Tokens{static_cast<size_t>(shape.num_params)}});
            scan(shape.body);
        }


    private:
        using Tokens = std::set<size_t>;
        struct Entry {
            std::string name;
            Tokens tokens;
            const eshkol_ast_t* proc = nullptr;
            bool loop = false;
            size_t loop_vars = 0;
            size_t loop_count = 0;
        };
        struct LambdaFlow {
            Tokens captured;
            Tokens result;
        };
        enum class Head { LOOP, PROC, PARAM, BUILTIN, UNKNOWN };


        OwnershipAnalyzer& a_;
        ProcSummary& out_;
        std::vector<const eshkol_ast_t*>& deps_;
        std::vector<Entry> env_;
        std::vector<std::pair<size_t, Tokens>> frames_;
        unsigned depth_ = 0;


        static void add(Tokens& to, const Tokens& from) { to.insert(from.begin(), from.end()); }
        Tokens all() const {
            Tokens tokens;
            for (size_t i = 0; i <= out_.num_params; ++i) tokens.insert(i);
            return tokens;
        }
        void keep(const Tokens& tokens) { add(out_.keeps, tokens); }
        int find(const std::string& name) const {
            for (size_t i = env_.size(); i > 0; --i)
                if (env_[i - 1].name == name) return static_cast<int>(i - 1);
            return -1;
        }
        Tokens lookup(const std::string& name) {
            const int i = find(name);
            if (i < 0) return {};
            for (auto& frame : frames_)
                if (static_cast<size_t>(i) < frame.first) add(frame.second, env_[i].tokens);
            return env_[i].tokens;
        }
        const ProcSummary* globalSummary(const std::string& name) {
            auto proc = a_.global_procs_.find(name);
            if (proc != a_.global_procs_.end()) return &a_.summaryForScan(proc->second, deps_);
            if (a_.external_names_.count(name) || a_.scope_stack_.empty()) return nullptr;
            auto session = a_.scope_stack_.front().variables.find(name);
            if (session != a_.scope_stack_.front().variables.end() && session->second.summary)
                return session->second.summary.get();
            return nullptr;
        }
        bool isBuiltin(const std::string& name) const {
            return a_.external_names_.count(name) || !a_.global_names_.count(name);
        }


        Tokens mentions(const eshkol_ast_t* e, unsigned depth = 0) {
            Tokens tokens;
            if (!e || depth > 1024) return depth > 1024 ? all() : tokens;
            if (e->type == ESHKOL_VAR) return lookup(a_.getVarName(e));
            if (e->type == ESHKOL_OP && e->operation.op == ESHKOL_QUOTE_OP) return tokens;
            forEachChildExpr(e, [&](const eshkol_ast_t* child) { add(tokens, mentions(child, depth + 1)); });
            return tokens;
        }


        LambdaFlow lambdaScan(const eshkol_ast_t* node, const std::vector<Tokens>* positional,
                              const Tokens* every) {
            const FunctionShape shape = functionShape(node);
            const size_t mark = env_.size();
            frames_.push_back({mark, {}});
            for (uint64_t i = 0; i < shape.num_params; ++i) {
                Tokens tokens;
                if (positional && i < positional->size()) tokens = (*positional)[i];
                else if (every) tokens = *every;
                env_.push_back({a_.getVarName(&shape.params[i]), tokens});
            }
            if (shape.rest) {
                Tokens tokens;
                if (every) tokens = *every;
                if (positional)
                    for (size_t i = shape.num_params; i < positional->size(); ++i) add(tokens, (*positional)[i]);
                env_.push_back({shape.rest, tokens});
            }
            LambdaFlow flow;
            flow.result = scan(shape.body);
            flow.captured = std::move(frames_.back().second);
            frames_.pop_back();
            env_.resize(mark);
            for (auto& frame : frames_)
                if (frame.first <= mark) add(frame.second, flow.captured);
            return flow;
        }


        Tokens scanLet(const eshkol_ast_t* e) {
            const auto& let = e->operation.let_op;
            const eshkol_op_t kind = e->operation.op;
            const size_t mark = env_.size();
            auto name = [&](uint64_t i) {
                const eshkol_ast_t& binding = let.bindings[i];
                return binding.type == ESHKOL_CONS ? a_.getVarName(binding.cons_cell.car) : std::string();
            };
            auto init = [&](uint64_t i) -> const eshkol_ast_t* {
                const eshkol_ast_t& binding = let.bindings[i];
                return binding.type == ESHKOL_CONS ? binding.cons_cell.cdr : nullptr;
            };
            const uint64_t count = let.bindings ? let.num_bindings : 0;
            if (kind == ESHKOL_LET_OP && let.name) {
                std::vector<Tokens> inits;
                for (uint64_t i = 0; i < count; ++i) inits.push_back(scan(init(i)));
                const size_t base = env_.size();
                for (uint64_t i = 0; i < count; ++i) env_.push_back({name(i), inits[i]});
                Entry loop{let.name, {}};
                loop.loop = true;
                loop.loop_vars = base;
                loop.loop_count = count;
                env_.push_back(loop);
                Tokens result;
                for (int round = 0; round < 8; ++round) {
                    std::vector<Tokens> before;
                    for (uint64_t i = 0; i < count; ++i) before.push_back(env_[base + i].tokens);
                    result = scan(let.body);
                    bool stable = true;
                    for (uint64_t i = 0; i < count; ++i) stable = stable && before[i] == env_[base + i].tokens;
                    if (stable) break;
                    if (round == 7) {
                        result = all();
                        keep(result);
                    }
                }
                env_.resize(mark);
                return result;
            }
            if (kind == ESHKOL_LET_OP) {
                std::vector<Entry> entries;
                for (uint64_t i = 0; i < count; ++i) {
                    Entry entry{name(i), scan(init(i))};
                    if (isLambdaNode(init(i))) entry.proc = init(i);
                    entries.push_back(std::move(entry));
                }
                for (auto& entry : entries) env_.push_back(std::move(entry));
            } else if (kind == ESHKOL_LET_STAR_OP) {
                for (uint64_t i = 0; i < count; ++i) {
                    Entry entry{name(i), scan(init(i))};
                    if (isLambdaNode(init(i))) entry.proc = init(i);
                    env_.push_back(std::move(entry));
                }
            } else {
                for (uint64_t i = 0; i < count; ++i) {
                    Entry entry{name(i), {}};
                    if (isLambdaNode(init(i))) entry.proc = init(i);
                    env_.push_back(std::move(entry));
                }
                for (int round = 0; round < 3; ++round)
                    for (uint64_t i = 0; i < count; ++i) {
                        Tokens tokens = scan(init(i));
                        add(env_[mark + i].tokens, tokens);
                    }
            }
            Tokens result = scan(let.body);
            env_.resize(mark);
            return result;
        }


        // A procedure argument that may be called with @p values.
        void receive(const eshkol_ast_t* arg, const Tokens& values) {
            if (values.empty() || !arg || isLambdaNode(arg)) return;
            if (arg->type != ESHKOL_VAR) {
                if (arg->type == ESHKOL_OP && arg->operation.op != ESHKOL_QUOTE_OP) keep(values);
                return;
            }
            const std::string name = a_.getVarName(arg);
            const int i = find(name);
            if (i >= 0) {
                if (env_[i].proc && !env_[i].loop) {
                    if (!a_.summaryForScan(env_[i].proc, deps_).keepsNothing()) keep(values);
                } else if (!env_[i].tokens.empty() && !env_[i].loop) {
                    for (size_t p : Tokens(env_[i].tokens)) add(out_.passes[p], values);
                } else {
                    keep(values);
                }
                return;
            }
            if (const ProcSummary* summary = globalSummary(name)) {
                if (!summary->keepsNothing()) keep(values);
                return;
            }
            if (isBuiltin(name)) {
                if (builtinKeeps(name) != Keeps::NONE) keep(values);
                return;
            }
            keep(values);
        }


        Tokens scanCall(const eshkol_ast_t* e) {
            const auto& call = e->operation.call_op;
            const eshkol_ast_t* head = call.func;
            const size_t n = call.variables ? call.num_vars : 0;
            std::vector<Tokens> args(n);
            for (size_t j = 0; j < n; ++j)
                if (!isLambdaNode(&call.variables[j])) args[j] = scan(&call.variables[j]);
            auto others = [&](size_t k) {
                Tokens tokens;
                for (size_t j = 0; j < n; ++j)
                    if (j != k) add(tokens, args[j]);
                return tokens;
            };
            if (isLambdaNode(head)) {
                for (size_t j = 0; j < n; ++j)
                    if (isLambdaNode(&call.variables[j])) {
                        const Tokens every = others(j);
                        args[j] = lambdaScan(&call.variables[j], nullptr, &every).captured;
                    }
                LambdaFlow flow = lambdaScan(head, &args, nullptr);
                add(flow.result, flow.captured);
                return flow.result;
            }
            Head kind = Head::UNKNOWN;
            const ProcSummary* summary = nullptr;
            Tokens head_tokens;
            std::string head_name;
            int head_index = -1;
            if (head && head->type == ESHKOL_VAR) {
                head_name = a_.getVarName(head);
                head_index = find(head_name);
                head_tokens = lookup(head_name);
                if (head_index >= 0) {
                    const Entry& entry = env_[head_index];
                    if (entry.loop) kind = Head::LOOP;
                    else if (entry.proc) {
                        kind = Head::PROC;
                        summary = &a_.summaryForScan(entry.proc, deps_);
                    } else if (!entry.tokens.empty()) kind = Head::PARAM;
                } else if ((summary = globalSummary(head_name))) {
                    kind = Head::PROC;
                } else if (isBuiltin(head_name)) {
                    kind = Head::BUILTIN;
                }
            } else {
                head_tokens = scan(head);
            }
            std::vector<Tokens> receives(n);
            if (kind == Head::PROC) {
                for (const auto& [slot, sources] : summary->passes)
                    for (size_t k = 0; k < n; ++k) {
                        if (summary->slot(k) != slot) continue;
                        for (size_t j = 0; j < n; ++j)
                            if (sources.count(summary->slot(j))) add(receives[k], args[j]);
                    }
            } else if (kind != Head::LOOP &&
                       (kind != Head::BUILTIN || callsProcedureArguments(head_name))) {
                for (size_t k = 0; k < n; ++k) receives[k] = others(k);
            }
            for (size_t j = 0; j < n; ++j)
                if (isLambdaNode(&call.variables[j]))
                    args[j] = lambdaScan(&call.variables[j], nullptr, &receives[j]).captured;
            switch (kind) {
                case Head::LOOP: {
                    const size_t base = env_[head_index].loop_vars;
                    const size_t count = std::min(n, env_[head_index].loop_count);
                    for (size_t j = 0; j < count; ++j) add(env_[base + j].tokens, args[j]);
                    break;
                }
                case Head::PARAM: {
                    Tokens values;
                    for (const auto& tokens : args) add(values, tokens);
                    for (size_t p : Tokens(env_[head_index].tokens)) add(out_.passes[p], values);
                    break;
                }
                case Head::PROC:
                    for (size_t j = 0; j < n; ++j)
                        if (summary->keeps.count(summary->slot(j))) keep(args[j]);
                    for (size_t k = 0; k < n; ++k) receive(&call.variables[k], receives[k]);
                    break;
                case Head::BUILTIN: {
                    const Keeps keeps = builtinKeeps(head_name);
                    for (size_t j = 0; j < n; ++j)
                        if (keeps == Keeps::ALL || (keeps == Keeps::AFTER_FIRST && j > 0)) keep(args[j]);
                    if (callsProcedureArguments(head_name))
                        for (size_t k = 0; k < n; ++k) receive(&call.variables[k], others(k));
                    break;
                }
                case Head::UNKNOWN:
                    for (const auto& tokens : args) keep(tokens);
                    break;
            }
            if (kind == Head::BUILTIN && isScalarResultBuiltin(head_name)) return {};
            Tokens result = head_tokens;
            for (const auto& tokens : args) add(result, tokens);
            return result;
        }


        Tokens scan(const eshkol_ast_t* e) {
            if (!e) return {};
            if (depth_ > 1024) {
                Tokens tokens = all();
                keep(tokens);
                return tokens;
            }
            struct Depth {
                unsigned& value;
                explicit Depth(unsigned& d) : value(d) { ++value; }
                ~Depth() { --value; }
            } guard(depth_);
            if (e->type == ESHKOL_VAR) return lookup(a_.getVarName(e));
            if (e->type == ESHKOL_CONS) {
                Tokens tokens = scan(e->cons_cell.car);
                add(tokens, scan(e->cons_cell.cdr));
                return tokens;
            }
            if (e->type != ESHKOL_OP) return {};
            const auto& op = e->operation;
            if (a_.isIfForm(e)) {
                Tokens tokens;
                scan(&op.call_op.variables[0]);
                for (uint64_t i = 1; i < op.call_op.num_vars; ++i) add(tokens, scan(&op.call_op.variables[i]));
                return tokens;
            }
            auto last = [&](const eshkol_ast_t* nodes, uint64_t count) {
                Tokens tokens;
                for (uint64_t i = 0; nodes && i < count; ++i) tokens = scan(&nodes[i]);
                return tokens;
            };
            {
                enum class AstRoute { Quote, Add, Sequence, WithRegion, And, When, Cond, Define, Set, Lambda, Let, Owned, Move, Shared, WeakRef, The, Borrow, Raise, Call, OtherOperations };
                switch (eshkol::routeAstOperation(op.op,
                    eshkol::AstRouteGroup<AstRoute::Quote,
                        ESHKOL_QUOTE_OP, ESHKOL_DEFINE_TYPE_OP, ESHKOL_IMPORT_OP, ESHKOL_REQUIRE_OP,
                        ESHKOL_PROVIDE_OP, ESHKOL_DEFINE_SYNTAX_OP, ESHKOL_TYPE_ANNOTATION_OP, ESHKOL_EXTERN_OP,
                        ESHKOL_EXTERN_VAR_OP
                    >{},
                    eshkol::AstRouteGroup<AstRoute::Add,
                        ESHKOL_ADD_OP, ESHKOL_SUB_OP, ESHKOL_MUL_OP, ESHKOL_DIV_OP
                    >{},
                    eshkol::AstRouteGroup<AstRoute::Sequence, ESHKOL_SEQUENCE_OP>{},
                    eshkol::AstRouteGroup<AstRoute::WithRegion, ESHKOL_WITH_REGION_OP>{},
                    eshkol::AstRouteGroup<AstRoute::And,
                        ESHKOL_AND_OP, ESHKOL_OR_OP
                    >{},
                    eshkol::AstRouteGroup<AstRoute::When,
                        ESHKOL_WHEN_OP, ESHKOL_UNLESS_OP
                    >{},
                    eshkol::AstRouteGroup<AstRoute::Cond, ESHKOL_COND_OP>{},
                    eshkol::AstRouteGroup<AstRoute::Define, ESHKOL_DEFINE_OP>{},
                    eshkol::AstRouteGroup<AstRoute::Set, ESHKOL_SET_OP>{},
                    eshkol::AstRouteGroup<AstRoute::Lambda, ESHKOL_LAMBDA_OP>{},
                    eshkol::AstRouteGroup<AstRoute::Let,
                        ESHKOL_LET_OP, ESHKOL_LET_STAR_OP, ESHKOL_LETREC_OP, ESHKOL_LETREC_STAR_OP
                    >{},
                    eshkol::AstRouteGroup<AstRoute::Owned, ESHKOL_OWNED_OP>{},
                    eshkol::AstRouteGroup<AstRoute::Move, ESHKOL_MOVE_OP>{},
                    eshkol::AstRouteGroup<AstRoute::Shared, ESHKOL_SHARED_OP>{},
                    eshkol::AstRouteGroup<AstRoute::WeakRef, ESHKOL_WEAK_REF_OP>{},
                    eshkol::AstRouteGroup<AstRoute::The, ESHKOL_THE_OP>{},
                    eshkol::AstRouteGroup<AstRoute::Borrow, ESHKOL_BORROW_OP>{},
                    eshkol::AstRouteGroup<AstRoute::Raise, ESHKOL_RAISE_OP>{},
                    eshkol::AstRouteGroup<AstRoute::Call, ESHKOL_CALL_OP>{},
                    eshkol::AstRouteGroup<AstRoute::OtherOperations,
                        ESHKOL_INVALID_OP, ESHKOL_COMPOSE_OP, ESHKOL_IF_OP, ESHKOL_CASE_OP,
                        ESHKOL_MATCH_OP, ESHKOL_DO_OP, ESHKOL_QUASIQUOTE_OP, ESHKOL_UNQUOTE_OP,
                        ESHKOL_UNQUOTE_SPLICING_OP, ESHKOL_TENSOR_OP, ESHKOL_DIFF_OP, ESHKOL_DERIVATIVE_OP,
                        ESHKOL_GRADIENT_OP, ESHKOL_JACOBIAN_OP, ESHKOL_HESSIAN_OP, ESHKOL_DIVERGENCE_OP,
                        ESHKOL_CURL_OP, ESHKOL_LAPLACIAN_OP, ESHKOL_DIRECTIONAL_DERIV_OP, ESHKOL_TAYLOR_OP,
                        ESHKOL_DERIVATIVE_N_OP, ESHKOL_FORALL_OP, ESHKOL_GUARD_OP, ESHKOL_LET_VALUES_OP,
                        ESHKOL_LET_STAR_VALUES_OP, ESHKOL_VALUES_OP, ESHKOL_CALL_WITH_VALUES_OP, ESHKOL_LET_SYNTAX_OP,
                        ESHKOL_LETREC_SYNTAX_OP, ESHKOL_CALL_CC_OP, ESHKOL_DYNAMIC_WIND_OP, ESHKOL_LOGIC_VAR_OP,
                        ESHKOL_UNIFY_OP, ESHKOL_MAKE_SUBST_OP, ESHKOL_WALK_OP, ESHKOL_MAKE_FACT_OP,
                        ESHKOL_MAKE_KB_OP, ESHKOL_KB_ASSERT_OP, ESHKOL_KB_QUERY_OP, ESHKOL_MAKE_FACTOR_GRAPH_OP,
                        ESHKOL_FG_ADD_FACTOR_OP, ESHKOL_FG_INFER_OP, ESHKOL_FREE_ENERGY_OP, ESHKOL_EXPECTED_FREE_ENERGY_OP,
                        ESHKOL_MAKE_WORKSPACE_OP, ESHKOL_WS_REGISTER_OP, ESHKOL_WS_STEP_OP, ESHKOL_FG_UPDATE_CPT_OP,
                        ESHKOL_FG_OBSERVE_OP, ESHKOL_LOGIC_VAR_PRED_OP, ESHKOL_SUBSTITUTION_PRED_OP, ESHKOL_KB_PRED_OP,
                        ESHKOL_FACT_PRED_OP, ESHKOL_FACTOR_GRAPH_PRED_OP, ESHKOL_WORKSPACE_PRED_OP, ESHKOL_CASE_LAMBDA_OP,
                        ESHKOL_DEFINE_RECORD_TYPE_OP, ESHKOL_PARAMETERIZE_OP, ESHKOL_MAKE_PARAMETER_OP, ESHKOL_COND_EXPAND_OP,
                        ESHKOL_INCLUDE_OP, ESHKOL_SYNTAX_ERROR_OP, ESHKOL_KB_QUERY_PREFIX_OP, ESHKOL_DNC_MAKE_OP,
                        ESHKOL_DNC_CONTENT_ADDR_OP, ESHKOL_DNC_LOC_ADDR_OP, ESHKOL_DNC_READ_OP, ESHKOL_DNC_WRITE_OP,
                        ESHKOL_DNC_ALLOC_WEIGHTS_OP, ESHKOL_DNC_READ_GRAD_OP, ESHKOL_DNC_PRED_OP, ESHKOL_SDNC_PROGRAM_OP,
                        ESHKOL_SDNC_RUN_OP, ESHKOL_SDNC_WEIGHT_GRAD_OP, ESHKOL_SDNC_PARAMS_OP, ESHKOL_SDNC_SET_PARAMS_OP,
                        ESHKOL_SDNC_IMPROVE_OP, ESHKOL_SDNC_PRED_OP, ESHKOL_HOTT_OP
                    >{}
                )) {
                    case AstRoute::Quote:
                    return {};
                                    case AstRoute::Add:
                    for (uint64_t i = 0; op.call_op.variables && i < op.call_op.num_vars; ++i)
                        scan(&op.call_op.variables[i]);
                    return {};
                                    case AstRoute::Sequence:
                    return last(op.sequence_op.expressions, op.sequence_op.num_expressions);
                                    case AstRoute::WithRegion:
                    return last(op.with_region_op.body, op.with_region_op.num_body_exprs);
                                    case AstRoute::And: {
                    Tokens tokens;
                    for (uint64_t i = 0; i < op.sequence_op.num_expressions; ++i)
                        add(tokens, scan(&op.sequence_op.expressions[i]));
                    return tokens;
                }
                                    case AstRoute::When:
                    return last(op.call_op.variables, op.call_op.num_vars);
                                    case AstRoute::Cond: {
                    Tokens tokens;
                    for (uint64_t i = 0; op.call_op.variables && i < op.call_op.num_vars; ++i) {
                        const eshkol_ast_t* clause = &op.call_op.variables[i];
                        if (clause->type == ESHKOL_OP && clause->operation.op == ESHKOL_CALL_OP) {
                            add(tokens, scan(clause->operation.call_op.func));
                            add(tokens, last(clause->operation.call_op.variables,
                                             clause->operation.call_op.num_vars));
                        } else {
                            add(tokens, scan(clause));
                        }
                    }
                    return tokens;
                }
                                    case AstRoute::Define: {
                    const auto& define = op.define_op;
                    Entry entry{define.name ? define.name : "", {}};
                    if (define.is_function) {
                        entry.tokens = lambdaScan(e, nullptr, nullptr).captured;
                        if (!define.is_external) entry.proc = e;
                    } else {
                        entry.tokens = scan(define.value);
                        if (isLambdaNode(define.value)) entry.proc = define.value;
                    }
                    env_.push_back(std::move(entry));
                    return {};
                }
                                    case AstRoute::Set: {
                    const Tokens tokens = scan(op.set_op.value);
                    keep(tokens);
                    if (op.set_op.name) {
                        const int i = find(op.set_op.name);
                        if (i >= 0) {
                            add(env_[i].tokens, tokens);
                            env_[i].proc = nullptr;
                        }
                    }
                    return {};
                }
                                    case AstRoute::Lambda:
                    return lambdaScan(e, nullptr, nullptr).captured;
                                    case AstRoute::Let:
                    return scanLet(e);
                                    case AstRoute::Owned:
                    return scan(op.owned_op.value);
                                    case AstRoute::Move:
                    return scan(op.move_op.value);
                                    case AstRoute::Shared:
                    return scan(op.shared_op.value);
                                    case AstRoute::WeakRef:
                    return scan(op.weak_ref_op.value);
                                    case AstRoute::The:
                    return scan(op.the_op.expr);
                                    case AstRoute::Borrow:
                    scan(op.borrow_op.value);
                    return last(op.borrow_op.body, op.borrow_op.num_body_exprs);
                                    case AstRoute::Raise:
                    keep(scan(op.raise_op.exception));
                    return {};
                                    case AstRoute::Call:
                    return scanCall(e);
                                    case AstRoute::OtherOperations: {
                    Tokens tokens = mentions(e);
                    keep(tokens);
                    return tokens;
                }


                }
            }
        }
    };
    static std::string scopedOutKey(const std::string& name, uint64_t id) {
        return std::string("\x1f") + name + "\x1f" + std::to_string(id);
    }
    static std::string scopedOutName(const std::string& key) {
        if (key.empty() || key[0] != '\x1f') return key;
        const size_t end = key.find('\x1f', 1);
        return key.substr(1, end == std::string::npos ? std::string::npos : end - 1);
    }

    // Out-of-line method declarations
    void reportResourceError(const std::string& message);
    void truncateErrors(size_t mark);
    void unresolvedCallable(const std::string& name, CallableEffect* effect,
                            const sr::Contract** contract) const;
    CallableEffect callableEffectOf(const eshkol_ast_t* expression);
    const sr::Contract* contractOf(const eshkol_ast_t* expression);
    ResourceKind factoryKindOfCall(const eshkol_ast_t* call_node);
    bool isUserFunctionCall(const eshkol_ast_t* call_node);
    bool isIfForm(const eshkol_ast_t* node) const;
    bool isLiveResourceState(ResourceState state) const;
    bool hasTrackedResourceBinding() const;
    void checkResourceScopeExit();
    ResourceState joinResourceState(ResourceState left, ResourceState right) const;
    Snapshot snapshot() const;
    void restore(const Snapshot& state);
    void joinVariable(VariableInfo& joined, const VariableInfo& a, const VariableInfo& b);
    Snapshot joinSnapshots(const Snapshot& a, const Snapshot& b);
    void truncateForExit(Snapshot& state, size_t depth, const std::string& reason);
    void addExit(Frame& frame, Snapshot state, const std::string& reason);
    bool hasHandlerFrame() const;
    void recordRaisePoint(const std::string& reason);
    void checkFunctionLocalsOnExit(const std::string& reason);
    void explicitRaise(const std::string& what);
    bool conditionRefinement(const eshkol_ast_t* condition,
                             uint64_t* binding_id, bool* true_is_error);
    void refineBranchCondition(const eshkol_ast_t* condition, bool truth);
    bool isStaticDataLiteral(const eshkol_ast_t* value) const;
    bool isPureResourceDataBuiltin(const std::string& name) const;
    bool isStaticDataExpression(
        const eshkol_ast_t* value,
        const std::map<std::string, PreparedBinding>* known = nullptr,
        unsigned depth = 0);
    bool isKnownResourceSafeBuiltin(const std::string& name) const;
    bool isRawResourceBuiltin(const std::string& name) const;
    void prepareStrictBindings(const std::vector<eshkol_ast_t>& asts);
    bool expressionContainsResource(const eshkol_ast_t* expression);
    bool expressionProducesResourceValue(const eshkol_ast_t* expression);
    bool expressionContainsCallableContract(const eshkol_ast_t* expression);
    bool expressionHasResourceTransition(const eshkol_ast_t* expression);
    void bindResourceInitializer(VariableInfo& target, const eshkol_ast_t* value,
                                 const std::string& target_name, uint64_t env_scope_id);
    void acceptDirectFactoryInitializer(const eshkol_ast_t* value);
    void collectCapturedResourceIds(const eshkol_ast_t* node,
                                    std::vector<std::set<std::string>>& lexical,
                                    std::set<uint64_t>& captures,
                                    unsigned depth = 0);
    void checkLambdaResourceCapture(const eshkol_ast_t* lambda,
                                    bool reject_callable_contract_captures = true);
    void collectTailNodes(const eshkol_ast_t* root, std::set<const eshkol_ast_t*>& out,
                          bool calls_only);
    FnClassResult classifyBinding(const VariableInfo& fn);
    void classifyName(const std::string& name, bool call_position,
                      const std::vector<std::set<std::string>>& lexical, size_t env_depth,
                      FnClassResult& result);
    void scanFunctionBody(const eshkol_ast_t* node, std::vector<std::set<std::string>>& lexical,
                          size_t env_depth, FnClassResult& result, bool call_position,
                          unsigned depth);
    ResourceKind useHandleArg(const eshkol_ast_t* argument, const sr::HandleArg& spec,
                              const std::string& operation, bool allow_error_union = false);
    void closeHandle(const eshkol_ast_t* argument, const sr::Contract& contract,
                     const std::string& operation);
    void setupProcArgs(const eshkol_ast_t* node, const sr::Contract& contract,
                       ResourceKind lend_kind, std::vector<WorkItem>& work);
    void handleUserCall(const eshkol_ast_t* node, const Callee& callee,
                        std::vector<WorkItem>& work);
    std::string summaryKey(const VariableInfo& fn, int env_depth,
                           const std::vector<ArgHandle>& handles,
                           const std::set<size_t>& pure_callables) const;
    SavedContext saveContext() const;
    void restoreContext(SavedContext& saved);
    void checkCallerHandlesAtProgramEnd(const PendingCall& pending, const Summary& summary);
    void applySummary(const eshkol_ast_t* node, const PendingCall& pending, const Summary& summary);
    void recordReturnedHandle(ResourceKind kind, ResourceState state);
    void applyPendingUserCall(const WorkItem& item);
    void handleContractCall(const eshkol_ast_t* node, const sr::Contract& contract,
                            const std::string& function_name, std::vector<WorkItem>& work);
    void checkPlainCallArguments(const eshkol_ast_t* node, const std::string& function_name);
    void handleContinuationCall(const eshkol_ast_t* node, const Callee& callee);
    void routeEscape(Snapshot state, uint64_t target_id, const std::string& reason);
    void handleLoopCall(const eshkol_ast_t* node, const Callee& callee,
                        std::vector<WorkItem>& work);
    void checkBackEdge(const Frame& frame, const std::string& what);
    void processResourceCall(const eshkol_ast_t* node, std::vector<WorkItem>& work);
    void pushScope(const std::string& name = "");
    void popScope();
    VariableInfo* lookupVariable(const std::string& name);
    VariableInfo* lookupVariableUpTo(const std::string& name, size_t depth);
    VariableInfo* findBindingById(uint64_t id, std::string* name = nullptr);
    int findScopeIndexById(uint64_t id) const;
    bool isBorrowed(uint64_t binding_id) const;
    void reportError(const std::string& msg);
    void checkScopeExit();
    std::string getVarName(const eshkol_ast_t* ast) const;
    void startBranch(const eshkol_ast_t* condition, std::vector<WorkItem> true_items,
                     std::vector<WorkItem> false_items, bool effects,
                     std::vector<WorkItem>& work);
    std::vector<WorkItem> astItems(const eshkol_ast_t* nodes, uint64_t count, bool effects,
                                   uint64_t first = 0) const;
    void bindLoopName(const std::string& name, uint64_t frame_id);
    void analyzeAST(const eshkol_ast_t* ast, bool resource_effects_enabled = true);
    void checkVariableUse(const eshkol_ast_t* node, const std::string& name, VariableInfo& info);
    void defineFunctionInfo(VariableInfo& info, const eshkol_ast_t* node, const std::string& name);
    void startInlineLambda(const eshkol_ast_t* node, const InlineLambda& info,
                           std::vector<WorkItem>& work);
    void analyzeOperation(const eshkol_ast_t* node, const WorkItem& item,
                          std::vector<WorkItem>& work);
    void prepareAliasTracking(const std::vector<eshkol_ast_t>& asts, const OwnershipBindings* globals);
    bool shadowed(const std::string& name) const;
    uint64_t resolveName(const std::string& name);
    bool isBuiltinName(const std::string& name);
    bool viewBinding(uint64_t id, BindingView& view);
    std::vector<BindingView> reachedOwners(const Reach& seeds, uint64_t self = 0);
    void allVisibleOwners(Reach& out) const;
    void reachOf(const eshkol_ast_t* e, Reach& out, unsigned depth = 0);
    void mentionsOf(const eshkol_ast_t* e, Reach& out, unsigned depth = 0);
    bool neverProcedure(const eshkol_ast_t* e);
    void bindValueFacts(VariableInfo& info, const eshkol_ast_t* value);
    void bindFunctionFacts(VariableInfo& info, const eshkol_ast_t* define_node);
    void enterBody();
    bool boundOutsideCurrentBody(const std::string& name) const;
    void checkAliasUse(const std::string& name, const VariableInfo& info);
    std::string ownerReachedBy(const eshkol_ast_t* e);
    bool touchesOwnership(const eshkol_ast_t* e, std::string& name, unsigned depth = 0);
    static const char* unfollowedFormName(eshkol_op_t op);
    void refuseUnfollowed(const eshkol_ast_t* node);
    const ProcSummary& summaryForScan(const eshkol_ast_t* proc, std::vector<const eshkol_ast_t*>& deps);
    const ProcSummary& summaryOf(const eshkol_ast_t* proc);
    const ProcSummary* summaryOfBinding(const VariableInfo& info);
    const ProcSummary* globalSummaryByName(const std::string& name);
    void checkCallFlow(const eshkol_ast_t* node);
    void bindLoopFacts(const eshkol_operations_t* op);
    void loadSession(const OwnershipBindings& globals);
    void saveSession(OwnershipBindings& globals);
    void checkCopy(const eshkol_ast_t* value);
    bool isOwnedExpr(const eshkol_ast_t* ast);
    bool isMoveExpr(const eshkol_ast_t* ast);
    bool transfersOwnership(const eshkol_ast_t* ast);
};

} // namespace ownership_detail
} // namespace eshkol

#endif // ESHKOL_FRONTEND_OWNERSHIP_INTERNAL_H
