// Extracted modular TypeChecker translation unit (zero behavior change).
#include "type_checker_internal.h"

namespace eshkol::hott {

static TypeId narrowTypeForPredicate(const std::string& pred) {
    if (pred == "number?")    return BuiltinTypes::Number;
    if (pred == "string?")    return BuiltinTypes::String;
    if (pred == "vector?")    return BuiltinTypes::Vector;
    if (pred == "pair?")      return BuiltinTypes::Pair;
    if (pred == "boolean?")   return BuiltinTypes::Boolean;
    if (pred == "procedure?") return BuiltinTypes::Function;
    if (pred == "null?")      return BuiltinTypes::Null;
    if (pred == "symbol?")    return BuiltinTypes::Symbol;
    return BuiltinTypes::Invalid;
}

/**
 * @brief A single occurrence-typing refinement: variable @c var is known to
 * have type @c type on the guarded path.
 */
struct PredicateNarrowing {
    std::string var;
    TypeId type;
};

/**
 * @brief True if @p e is a call `(pred? x)` where pred? is a narrowing
 * predicate and x is a plain variable; on success fills @p out.
 */
static bool matchPredicateGuard(const eshkol_ast_t* e, PredicateNarrowing& out) {
    if (!e || e->type != ESHKOL_OP) return false;
    if (e->operation.op != ESHKOL_CALL_OP) return false;
    const auto& call = e->operation.call_op;
    if (!call.func || call.func->type != ESHKOL_VAR || !call.func->variable.id) return false;
    if (call.num_vars != 1) return false;
    const eshkol_ast_t& arg = call.variables[0];
    if (arg.type != ESHKOL_VAR || !arg.variable.id) return false;
    TypeId t = narrowTypeForPredicate(call.func->variable.id);
    if (!t.isValid()) return false;
    out.var = arg.variable.id;
    out.type = t;
    return true;
}

/**
 * @brief Collect the occurrence-typing refinements implied on the true path of
 * a condition @p cond.
 *
 * Handles a bare predicate guard `(pred? x)` and an `and` chain
 * `(and (pred? x) (pred? y) ...)` — every predicate conjunct contributes a
 * refinement, since the whole `and` being true means each conjunct is true.
 * Non-predicate conjuncts are simply ignored (they impose no refinement).
 */
static std::vector<PredicateNarrowing> collectPredicateNarrowings(const eshkol_ast_t* cond) {
    std::vector<PredicateNarrowing> result;
    if (!cond) return result;

    PredicateNarrowing pn;
    if (matchPredicateGuard(cond, pn)) {
        result.push_back(pn);
        return result;
    }

    if (cond->type == ESHKOL_OP && cond->operation.op == ESHKOL_AND_OP) {
        const auto& seq = cond->operation.sequence_op;
        for (uint64_t i = 0; i < seq.num_expressions; ++i) {
            PredicateNarrowing conj;
            if (matchPredicateGuard(&seq.expressions[i], conj)) {
                result.push_back(conj);
            }
        }
    }
    return result;
}

/**
 * @brief True if @p e mutates @p var anywhere within it (a `set!` whose target
 * is @p var). Recurses through all operation shapes conservatively.
 *
 * Used to cancel narrowing: if the guarded branch reassigns the refined
 * variable, the refinement no longer holds for uses after the assignment, so
 * (being conservative and not doing full flow analysis) we drop the
 * refinement for the whole branch.
 */
bool exprAssignsVar(const eshkol_ast_t* e, const std::string& var) {
    if (!e) return false;
    if (e->type == ESHKOL_OP && e->operation.op == ESHKOL_SET_OP) {
        if (e->operation.set_op.name && var == e->operation.set_op.name) {
            return true;
        }
        if (exprAssignsVar(e->operation.set_op.value, var)) return true;
        return false;
    }
    if (e->type != ESHKOL_OP) {
        // cons cells / literals / bare vars cannot contain a set!
        if (e->type == ESHKOL_CONS) {
            return exprAssignsVar(e->cons_cell.car, var) ||
                   exprAssignsVar(e->cons_cell.cdr, var);
        }
        return false;
    }

    // Generic conservative descent: most compound forms are laid out as a
    // call_op (func + variables) or a sequence_op (expressions). Scanning both
    // covers if/begin/let-bodies/applications/and/or without enumerating every
    // op kind. Anything we don't structurally recognise is treated as "might
    // assign" only if it actually is a set!, handled above; otherwise we scan
    // the two common child layouts.
    const auto& op = e->operation;
    switch (op.op) {
        case ESHKOL_SEQUENCE_OP:
        case ESHKOL_AND_OP:
        case ESHKOL_OR_OP:
            for (uint64_t i = 0; i < op.sequence_op.num_expressions; ++i) {
                if (exprAssignsVar(&op.sequence_op.expressions[i], var)) return true;
            }
            return false;
        case ESHKOL_IF_OP:
        case ESHKOL_CALL_OP: {
            if (op.call_op.func && exprAssignsVar(op.call_op.func, var)) return true;
            for (uint64_t i = 0; i < op.call_op.num_vars; ++i) {
                if (exprAssignsVar(&op.call_op.variables[i], var)) return true;
            }
            return false;
        }
        case ESHKOL_LET_OP:
        case ESHKOL_LET_STAR_OP:
        case ESHKOL_LETREC_OP:
        case ESHKOL_LETREC_STAR_OP: {
            const auto& let = op.let_op;
            for (uint64_t i = 0; i < let.num_bindings; ++i) {
                if (exprAssignsVar(&let.bindings[i], var)) return true;
            }
            if (exprAssignsVar(let.body, var)) return true;
            return false;
        }
        default:
            // Any other compound form (cond/case/when/unless/do/guard/match, …)
            // has an op-specific union layout we do not walk here. Rather than
            // risk missing a `set!` nested inside one — which would make the
            // narrowing unsound — we conservatively assume such a branch MIGHT
            // reassign the variable and cancel the refinement. This only forgoes
            // precision (the branch behaves as it did before narrowing existed);
            // it never accepts an unsound program.
            return true;
    }
}

/**
 * @brief Synthesis rule for `if` expressions: type is the least common
 * supertype (LCS) of the branch types.
 *
 * The condition itself is not type-checked here, but it is inspected for
 * predicate-guarded narrowing (occurrence typing): when the condition is a
 * type predicate on a variable — `(number? c)` — or an `and` chain of such
 * predicates, the guarded variable(s) are refined to the predicted type while
 * synthesizing the then-branch, so idiomatic `(if (number? c) (+ c 1) …)` on a
 * value typed number-or-#f checks cleanly. The refinement is conservative:
 * it is dropped entirely for any variable the then-branch reassigns (`set!`).
 *
 * The result is joinBranchTypes() of the two branches, the rule every other
 * branching form uses, so `(if c a b)` and `(cond (c a) (else b))` have one
 * type. A Value branch makes the join Value: an `if` whose branch the checker
 * cannot type does not claim the other branch's type. (It used to, for a
 * named let whose recursive call is still Value, and it fell back to the
 * then-branch's type when the branches shared no supertype; both claimed more
 * than the branches show.) A recursive call no longer yields Value while its
 * procedure's result is being inferred: it yields Never, which the join
 * ignores (see synthesizeLetTask()). The parser supplies `'()` for a missing
 * else.
 * @return The failing branch's result if synthesis of a branch fails;
 * otherwise the join of both branch types.
 */
ContinuationTask<TypeCheckResult> TypeChecker::synthesizeIfTask(eshkol_ast_t* expr) {
    // if has: condition, then-branch, else-branch
    if (expr->operation.call_op.num_vars < 2) {
        co_return errorAt(expr, "if requires condition and then-branch");
    }

    eshkol_ast_t* cond = &expr->operation.call_op.variables[0];
    eshkol_ast_t* then_branch = &expr->operation.call_op.variables[1];

    // Compute narrowings from the condition's structure *before* synthesizing
    // it, then synthesize the condition for its side effects (type-checking any
    // nested expressions and recording their inferred types) — matching the
    // pre-synthesis the generic application path used to perform.
    std::vector<PredicateNarrowing> narrowings = collectPredicateNarrowings(cond);
    expectAt(cond, BuiltinTypes::Boolean);
    (co_await synthesizeTask(cond));
    // Drop any refinement whose variable is reassigned inside the branch.
    std::vector<PredicateNarrowing> active;
    for (const auto& n : narrowings) {
        if (!exprAssignsVar(then_branch, n.var)) {
            active.push_back(n);
        }
    }

    // Snapshot linear usage before the branches so mutually-exclusive branches
    // are charged the MAX linear use across them, not the sum (#320 item 2):
    // (if b (X q) (Z q)) consumes the linear q exactly once at runtime.
    auto linear_before = ctx_.snapshotLinearUsage();

    TypeCheckResult then_type;
    if (!active.empty()) {
        ctx_.pushScope();
        for (const auto& n : active) {
            const TypeId current = ctx_.lookup(n.var).value_or(BuiltinTypes::Value);
            ctx_.bind(n.var, TypeRelation(env_).narrow(current, n.type));
        }
        then_type = (co_await synthesizeTask(then_branch));
        ctx_.popScope();
    } else {
        then_type = (co_await synthesizeTask(then_branch));
    }
    if (!then_type.success) co_return then_type;

    if (expr->operation.call_op.num_vars >= 3) {
        // Rewind linear usage to the pre-branch baseline, synthesize the else
        // branch from that same baseline, then charge max(then, else) per linear
        // variable — the two branches are mutually exclusive at runtime.
        auto after_then = ctx_.snapshotLinearUsage();
        ctx_.restoreLinearUsage(linear_before);

        auto else_type = (co_await synthesizeTask(&expr->operation.call_op.variables[2]));
        if (!else_type.success) co_return else_type;

        ctx_.mergeMaxLinearUsage(after_then);

        co_return TypeCheckResult::ok(
            joinBranchTypes({then_type.inferred_type, else_type.inferred_type}));
    }

    co_return TypeCheckResult::ok(joinBranchTypes({then_type.inferred_type, BuiltinTypes::Null}));
}

// ============================================================================
// CONTROL AND BINDING FORMS
// ============================================================================
//
// Each form below evaluates subexpressions, and every one of them is
// synthesized here in the scope it runs in. These forms used to return a fixed
// type without looking inside (and `begin` synthesized only its last
// expression), so a wrong argument in a clause, a loop body, a handler or a
// template escape was never reported although the same call warned at top
// level.
//
// Rules shared by the branching forms:
//  - A branch body runs in a scope of its own. Backward inference inside one
//    branch (arithmetic narrowing a Value-typed variable to Number) describes
//    that path only. If it escaped, it would narrow an enclosing function's
//    parameter and warn at a caller whose argument takes another path.
//  - Linear-usage counters are charged the maximum over mutually exclusive
//    branches, as in synthesizeIfTask().
//  - A branch whose synthesis fails contributes Value. A failure inside a
//    branch is not the form's own failure, and propagating it would report the
//    enclosing definition for a subexpression the checker merely could not type.
//  - The result is the join of the branch types, including the value the form
//    yields when no branch is taken: #f for cond, case, when and unless. An
//    unmatched match raises and a guard with no matching clause re-raises, so
//    neither contributes a fall-through value.
//  - Unknowns are Value. Nothing here claims more than the branches show.

namespace {

/** True if a clause head is the `else` keyword. */
bool isElseHead(const eshkol_ast_t* head) {
    return head && head->type == ESHKOL_VAR && head->variable.id &&
           std::strcmp(head->variable.id, "else") == 0;
}

/** True if a clause body is R7RS 4.2.1's `=> receiver` form. */
/** True if any of @p count expressions assigns @p var. */
bool anyAssigns(const eshkol_ast_t* items, uint64_t count, const std::string& var) {
    for (uint64_t i = 0; i < count; ++i) {
        if (exprAssignsVar(&items[i], var)) return true;
    }
    return false;
}

/**
 * The occurrence-typing refinements a true @p test proves for a body of
 * @p count expressions, minus any variable that body reassigns (the same
 * cancellation synthesizeIfTask() applies).
 */
std::vector<PredicateNarrowing> narrowingsForBody(const eshkol_ast_t* test,
                                                  const eshkol_ast_t* body,
                                                  uint64_t count) {
    std::vector<PredicateNarrowing> active;
    for (const auto& n : collectPredicateNarrowings(test)) {
        if (!anyAssigns(body, count, n.var)) active.push_back(n);
    }
    return active;
}

/** Call @p fn with every name @p p binds. */
template <class Fn>
void forEachPatternName(const eshkol_pattern_t* root, Fn&& fn) {
    if (!root) return;
    std::vector<const eshkol_pattern_t*> work{root};
    while (!work.empty()) {
        const eshkol_pattern_t* p = work.back();
        work.pop_back();
        if (!p) continue;
        switch (p->type) {
            case PATTERN_VARIABLE:
                if (p->variable.name) fn(p->variable.name);
                break;
            case PATTERN_CONS:
                if (p->cons.cdr_pattern) work.push_back(p->cons.cdr_pattern);
                if (p->cons.car_pattern) work.push_back(p->cons.car_pattern);
                break;
            case PATTERN_VECTOR:
            case PATTERN_LIST:
                for (uint64_t i = p->list.num_patterns; i-- > 0;) {
                    if (p->list.patterns[i]) work.push_back(p->list.patterns[i]);
                }
                break;
            case PATTERN_PREDICATE:
                if (p->predicate.binding_name) fn(p->predicate.binding_name);
                break;
            case PATTERN_OR:
                for (uint64_t i = p->or_pat.num_patterns; i-- > 0;) {
                    if (p->or_pat.patterns[i]) work.push_back(p->or_pat.patterns[i]);
                }
                break;
            default:
                break;
        }
    }
}

}  // namespace

namespace {
/** Passes a recursive procedure's result may take before it is given Value. */
constexpr size_t kMaxRecursionPasses = 8;
}  // namespace

/** @brief Count a reference to @p name against the innermost frame of that name, if it resolves to that frame's binding. */
void TypeChecker::noteRecursiveUse(const std::string& name, TypeId bound) {
    for (auto frame = loop_frames_.rbegin(); frame != loop_frames_.rend(); ++frame) {
        if (frame->name != name) continue;
        auto scope = ctx_.bindingScopeOf(name);
        if (scope && *scope == frame->scope_index && bound == frame->loop_type) {
            ++frame->uses;
        }
        break;
    }
}

TypeChecker::SpeculationMark TypeChecker::markSpeculation() const {
    return SpeculationMark{errors_.size(), deferred_diagnostics_.size(), linearity_violations_,
                           ctx_.snapshotLinearUsage(), obligation_violations_};
}

void TypeChecker::rollbackSpeculation(const SpeculationMark& mark) {
    errors_.resize(mark.errors);
    deferred_diagnostics_.resize(mark.deferred);
    linearity_violations_ = mark.linearity;
    obligation_violations_ = mark.obligations;
    ctx_.restoreLinearUsage(mark.linear_usage);
}

void TypeChecker::releaseSpeculation(const SpeculationMark& mark) {
    if (speculation_depth_ != 0) return;
    for (size_t d = mark.deferred; d < deferred_diagnostics_.size(); ++d) {
        fprintf(stderr, "%s\n", deferred_diagnostics_[d].c_str());
    }
    deferred_diagnostics_.resize(mark.deferred);
}

TypeId TypeChecker::nextRecursionResult(TypeId current, TypeId body, size_t pass) const {
    TypeId next = joinBranchTypes({current, body});
    if (next == BuiltinTypes::Never || pass + 1 >= kMaxRecursionPasses) {
        next = BuiltinTypes::Value;
    }
    return next;
}

/**
 * @brief Synthesis of a lambda bound by letrec / letrec* under @p name.
 *
 * The lambda may call itself through @p name, so its result is inferred the
 * way a function define's is: the name is bound to the lambda's parameters
 * with result Never for the first pass, and a pass that referred to the name
 * is repeated against the join of the guess and the result it produced, until
 * that join is stable. A lambda with a return annotation is checked once
 * against it. The binding the caller makes afterwards is unchanged.
 */
ContinuationTask<TypeCheckResult> TypeChecker::synthesizeRecursiveLambdaTask(const std::string& name,
                                                                           eshkol_ast_t* expr) {
    const auto& lambda = expr->operation.lambda_op;
    if (lambda.return_type) {
        co_return (co_await synthesizeTask(expr));
    }
    std::vector<TypeId> params;
    for (size_t i = 0; i < lambda.num_params; ++i) {
        params.push_back(lambda.param_types && lambda.param_types[i]
                             ? resolveType(lambda.param_types[i])
                             : BuiltinTypes::Value);
    }
    const size_t scope = ctx_.scopeCount() - 1;
    TypeId guess = BuiltinTypes::Never;
    TypeCheckResult result;
    for (size_t pass = 0;; ++pass) {
        const TypeId self = env_.makeFunctionType(params, guess, lambda.is_variadic);
        ctx_.bind(name, self);
        const SpeculationMark mark = markSpeculation();
        loop_frames_.push_back(LoopFrame{name, scope, self,
                                         std::vector<std::vector<TypeId>>(params.size())});
        ++speculation_depth_;
        result = (co_await synthesizeTask(expr));
        --speculation_depth_;
        LoopFrame frame = std::move(loop_frames_.back());
        loop_frames_.pop_back();
        const TypeId produced =
            result.success ? applicationResultOf(result.inferred_type) : BuiltinTypes::Value;
        const TypeId next = nextRecursionResult(guess, produced, pass);
        if (frame.uses == 0 || next == guess) {
            releaseSpeculation(mark);
            break;
        }
        rollbackSpeculation(mark);
        guess = next;
    }
    co_return result;
}

/**
 * @brief Join of branch result types: their least common supertype, or Value
 * when any branch is Value or the branches share no supertype but the top.
 * Never, the result of a recursive call whose procedure is still being
 * inferred, is the identity.
 */
TypeId TypeChecker::joinBranchTypes(const std::vector<TypeId>& types) const {
    return TypeRelation(env_).joinAll(types);
}

/** @brief The result type of applying a value of type @p callee: its codomain, or Value. */
TypeId TypeChecker::applicationResultOf(TypeId callee) const {
    return env_.isFunctionType(callee) ? env_.getFunctionReturnType(callee)
                                       : BuiltinTypes::Value;
}

/**
 * @brief Synthesize @p count expressions run in sequence; the result is the
 * last one's type, @p empty_type when there are none, and Value when the last
 * one cannot be typed. Never fails.
 */
ContinuationTask<TypeCheckResult> TypeChecker::synthesizeSequenceTask(eshkol_ast_t* exprs,
                                                                     uint64_t count,
                                                                     TypeId empty_type) {
    TypeId last = empty_type;
    for (uint64_t i = 0; i < count; ++i) {
        auto result = (co_await synthesizeTask(&exprs[i]));
        if (result.success && i + 1 < count) reportDiscardedLinear(result.inferred_type, &exprs[i]);
        last = result.success ? result.inferred_type : BuiltinTypes::Value;
    }
    co_return TypeCheckResult::ok(last);
}

/**
 * @brief Synthesize one cond/case/guard clause body laid out as @p count
 * expressions.
 *
 * An empty body yields the clause's test value (`(cond (x) ...)` returns x),
 * whose type is @p test_type. `(test => receiver)` applies the receiver to that
 * value, so the body's type is the receiver's codomain. Otherwise the body is
 * a sequence.
 */
ContinuationTask<TypeCheckResult> TypeChecker::synthesizeClauseBodyTask(eshkol_ast_t* body,
                                                                       uint64_t count,
                                                                       TypeId test_type) {
    if (count == 0) {
        co_return TypeCheckResult::ok(test_type);
    }
    if (isArrowBody(body, count)) {
        auto receiver = (co_await synthesizeTask(&body[1]));
        co_return TypeCheckResult::ok(receiver.success
                                          ? applicationResultOf(receiver.inferred_type)
                                          : BuiltinTypes::Value);
    }
    co_return (co_await synthesizeSequenceTask(body, count, BuiltinTypes::Value));
}

/**
 * @brief Synthesize a ladder of `(test body ...)` clauses (cond, and a guard's
 * handler clauses).
 *
 * Tests run in order, each only if every earlier one was false, so a test's
 * narrowing (occurrence typing and backward inference) stays visible to the
 * tests after it; the caller supplies the scope that bounds it. Each body runs
 * in its own scope under its test's predicate refinements. Appends one result
 * type per clause to @p results and sets @p has_else when an `else` clause was
 * reached. Linear usage on return is the maximum over "every test, no body"
 * and each "tests up to i, then body i" path.
 */
ContinuationTask<TypeCheckResult> TypeChecker::synthesizeClauseLadderTask(
    eshkol_ast_t* clauses, uint64_t count, std::vector<TypeId>& results, bool& has_else) {
    has_else = false;
    auto tests_so_far = ctx_.snapshotLinearUsage();
    std::vector<std::map<std::string, int>> branch_usage;

    for (uint64_t i = 0; i < count; ++i) {
        eshkol_ast_t* clause = &clauses[i];
        if (clause->type != ESHKOL_OP || clause->operation.op != ESHKOL_CALL_OP) continue;
        auto& cl = clause->operation.call_op;
        const bool is_else = isElseHead(cl.func);

        ctx_.restoreLinearUsage(tests_so_far);
        TypeId test_type = BuiltinTypes::Value;
        if (!is_else && cl.func) {
            auto test = (co_await synthesizeTask(cl.func));
            if (test.success) test_type = test.inferred_type;
        }
        tests_so_far = ctx_.snapshotLinearUsage();

        std::vector<PredicateNarrowing> active;
        if (!is_else) active = narrowingsForBody(cl.func, cl.variables, cl.num_vars);
        ctx_.pushScope();
        for (const auto& n : active) {
            const TypeId current = ctx_.lookup(n.var).value_or(BuiltinTypes::Value);
            ctx_.bind(n.var, TypeRelation(env_).narrow(current, n.type));
        }
        auto body = (co_await synthesizeClauseBodyTask(cl.variables, cl.num_vars, test_type));
        ctx_.popScope();

        results.push_back(body.success ? body.inferred_type : BuiltinTypes::Value);
        branch_usage.push_back(ctx_.snapshotLinearUsage());
        if (is_else) {
            // R7RS requires else to be last; clauses after it never run.
            has_else = true;
            break;
        }
    }

    ctx_.restoreLinearUsage(tests_so_far);
    for (const auto& usage : branch_usage) ctx_.mergeMaxLinearUsage(usage);
    co_return TypeCheckResult::ok(BuiltinTypes::Value);
}

/**
 * @brief Synthesis rule for `cond`: variables[i] is a clause whose func is the
 * test (or `else`) and whose variables are the body.
 *
 * The result is the join of the clause results, plus Boolean when there is no
 * `else` clause, because a cond that matches nothing yields #f.
 */
ContinuationTask<TypeCheckResult> TypeChecker::synthesizeCondTask(eshkol_ast_t* expr) {
    auto& cond = expr->operation.call_op;
    std::vector<TypeId> results;
    bool has_else = false;
    ctx_.pushScope();
    (co_await synthesizeClauseLadderTask(cond.variables, cond.num_vars, results, has_else));
    ctx_.popScope();
    if (!has_else) results.push_back(BuiltinTypes::Boolean);
    co_return TypeCheckResult::ok(joinBranchTypes(results));
}

/**
 * @brief Synthesis rule for `case`: func is the key, variables[i] is
 * CONS(datums | else, CALL(body ...)).
 *
 * The key is synthesized once; the datums are quoted data and are not. Each
 * body runs in its own scope, and a `=> receiver` body applies the receiver to
 * the key. The result joins the clause results, plus Boolean without an
 * `else` clause (a case that matches nothing yields #f).
 */
ContinuationTask<TypeCheckResult> TypeChecker::synthesizeCaseTask(eshkol_ast_t* expr) {
    auto& cs = expr->operation.call_op;
    ctx_.pushScope();
    TypeId key_type = BuiltinTypes::Value;
    if (cs.func) {
        auto key = (co_await synthesizeTask(cs.func));
        if (key.success) key_type = key.inferred_type;
    }
    const auto after_key = ctx_.snapshotLinearUsage();

    std::vector<TypeId> results;
    std::vector<std::map<std::string, int>> branch_usage;
    bool has_else = false;
    for (uint64_t i = 0; i < cs.num_vars; ++i) {
        eshkol_ast_t* clause = &cs.variables[i];
        if (clause->type != ESHKOL_CONS) continue;
        const bool is_else = isElseHead(clause->cons_cell.car);
        eshkol_ast_t* body = clause->cons_cell.cdr;

        ctx_.restoreLinearUsage(after_key);
        ctx_.pushScope();
        TypeCheckResult body_result = TypeCheckResult::ok(BuiltinTypes::Value);
        if (body && body->type == ESHKOL_OP && body->operation.op == ESHKOL_CALL_OP) {
            body_result = (co_await synthesizeClauseBodyTask(body->operation.call_op.variables,
                                                             body->operation.call_op.num_vars,
                                                             key_type));
        } else if (body) {
            body_result = (co_await synthesizeTask(body));
        }
        ctx_.popScope();

        results.push_back(body_result.success ? body_result.inferred_type : BuiltinTypes::Value);
        branch_usage.push_back(ctx_.snapshotLinearUsage());
        if (is_else) {
            has_else = true;
            break;
        }
    }

    ctx_.restoreLinearUsage(after_key);
    for (const auto& usage : branch_usage) ctx_.mergeMaxLinearUsage(usage);
    ctx_.popScope();
    if (!has_else) results.push_back(BuiltinTypes::Boolean);
    co_return TypeCheckResult::ok(joinBranchTypes(results));
}

/**
 * @brief Synthesis rule for `when` / `unless`: variables[0] is the test, the
 * rest is the body.
 *
 * The body runs in its own scope; under `when` it sees the test's predicate
 * refinements. A form whose body does not run yields #f, and an empty body
 * yields #t, so the result is the join of the body's type with Boolean.
 */
ContinuationTask<TypeCheckResult> TypeChecker::synthesizeWhenUnlessTask(eshkol_ast_t* expr) {
    auto& form = expr->operation.call_op;
    if (form.num_vars == 0 || !form.variables) {
        co_return TypeCheckResult::ok(BuiltinTypes::Value);
    }
    const bool is_when = expr->operation.op == ESHKOL_WHEN_OP;
    eshkol_ast_t* test = &form.variables[0];
    eshkol_ast_t* body = form.variables + 1;
    const uint64_t body_count = form.num_vars - 1;

    ctx_.pushScope();
    (co_await synthesizeTask(test));
    std::vector<PredicateNarrowing> active;
    if (is_when) active = narrowingsForBody(test, body, body_count);
    ctx_.pushScope();
    for (const auto& n : active) {
        const TypeId current = ctx_.lookup(n.var).value_or(BuiltinTypes::Value);
        ctx_.bind(n.var, TypeRelation(env_).narrow(current, n.type));
    }
    auto body_result = (co_await synthesizeSequenceTask(body, body_count, BuiltinTypes::Boolean));
    ctx_.popScope();
    ctx_.popScope();

    co_return TypeCheckResult::ok(
        joinBranchTypes({body_result.inferred_type, BuiltinTypes::Boolean}));
}

/**
 * @brief Synthesis rule for `do`.
 *
 * Layout: func is CONS(CALL(bindings), CONS(test, CALL(results))), each binding
 * is CONS(var, CONS(init, step)) where a missing step is the variable itself,
 * and variables[] is the body.
 *
 * The inits run once, in the enclosing scope. A loop variable holds its init on
 * the first iteration and its step's value on every later one, so its type is
 * the join of the init and the step, the principle synthesizeLetTask() applies
 * to a named let's parameters. The join is computed to a fixpoint: each pass
 * binds the variables at the current types and synthesizes the test, the body
 * and the steps speculatively. If a step widened a variable, the pass's
 * diagnostics, recorded errors, linearity count and linear-usage counters are
 * rolled back and the loop is checked again. The pass that widens nothing is
 * the real check.
 *
 * One difference from the named let: a join that reaches Value IS adopted. A
 * named let's recursive call is itself an argument check, so an incompatible
 * argument that is not joined in is still reported there. A `do` step has no
 * such check, and a variable that kept its init's type would claim a type the
 * step's value does not have. A step of unknown type (Value) likewise makes the
 * variable Value. Termination: a variable only moves strictly up its finite
 * supertype chain, and Value is the top.
 *
 * The result expressions run once, after the loop, with the variables in
 * scope. The result is the last one's type, or Value when there are none (an
 * unspecified value).
 */
ContinuationTask<TypeCheckResult> TypeChecker::synthesizeDoTask(eshkol_ast_t* expr) {
    auto& form = expr->operation.call_op;
    eshkol_ast_t* main_cons = form.func;
    if (!main_cons || main_cons->type != ESHKOL_CONS || !main_cons->cons_cell.cdr ||
        main_cons->cons_cell.cdr->type != ESHKOL_CONS) {
        co_return TypeCheckResult::ok(BuiltinTypes::Value);
    }
    eshkol_ast_t* bindings = main_cons->cons_cell.car;
    eshkol_ast_t* test = main_cons->cons_cell.cdr->cons_cell.car;
    eshkol_ast_t* results = main_cons->cons_cell.cdr->cons_cell.cdr;

    std::vector<std::string> names;
    std::vector<eshkol_ast_t*> steps;
    std::vector<TypeId> types;
    if (bindings && bindings->type == ESHKOL_OP && bindings->operation.op == ESHKOL_CALL_OP) {
        auto& list = bindings->operation.call_op;
        for (uint64_t i = 0; i < list.num_vars; ++i) {
            eshkol_ast_t* binding = &list.variables[i];
            if (binding->type != ESHKOL_CONS) continue;
            eshkol_ast_t* var = binding->cons_cell.car;
            eshkol_ast_t* rest = binding->cons_cell.cdr;
            if (!var || var->type != ESHKOL_VAR || !var->variable.id ||
                !rest || rest->type != ESHKOL_CONS) {
                continue;
            }
            TypeId init_type = BuiltinTypes::Value;
            if (rest->cons_cell.car) {
                auto init = (co_await synthesizeTask(rest->cons_cell.car));
                if (init.success) init_type = init.inferred_type;
            }
            names.push_back(var->variable.id);
            steps.push_back(rest->cons_cell.cdr);
            types.push_back(init_type);
        }
    }

    ctx_.pushScope();
    const auto linear_before = ctx_.snapshotLinearUsage();

    for (;;) {
        for (size_t i = 0; i < names.size(); ++i) ctx_.bind(names[i], types[i]);

        const size_t errors_mark = errors_.size();
        const size_t deferred_mark = deferred_diagnostics_.size();
        const size_t linearity_mark = linearity_violations_;
        const size_t obligation_mark = obligation_violations_;

        ++speculation_depth_;
        if (test) (co_await synthesizeTask(test));
        (co_await synthesizeSequenceTask(form.variables, form.num_vars, BuiltinTypes::Value));
        // R7RS 4.2.4: every step is evaluated before any variable is rebound,
        // so each sees the same bindings the body saw.
        std::vector<TypeId> step_types(names.size(), BuiltinTypes::Value);
        for (size_t i = 0; i < names.size(); ++i) {
            if (!steps[i]) {
                step_types[i] = types[i];
                continue;
            }
            auto step = (co_await synthesizeTask(steps[i]));
            step_types[i] = step.success ? step.inferred_type : BuiltinTypes::Value;
        }
        --speculation_depth_;

        bool widened = false;
        for (size_t i = 0; i < names.size(); ++i) {
            const WidenResult result = TypeRelation(env_).widen(
                types[i], step_types[i], WidenPolicy::AdoptTop);
            if (result.changed) {
                types[i] = result.type;
                widened = true;
            }
        }

        if (!widened) {
            if (speculation_depth_ == 0) {
                for (size_t d = deferred_mark; d < deferred_diagnostics_.size(); ++d) {
                    fprintf(stderr, "%s\n", deferred_diagnostics_[d].c_str());
                }
                deferred_diagnostics_.resize(deferred_mark);
            }
            break;
        }

        errors_.resize(errors_mark);
        deferred_diagnostics_.resize(deferred_mark);
        linearity_violations_ = linearity_mark;
        obligation_violations_ = obligation_mark;
        ctx_.restoreLinearUsage(linear_before);
    }

    TypeId result_type = BuiltinTypes::Value;
    if (results && results->type == ESHKOL_OP && results->operation.op == ESHKOL_CALL_OP) {
        auto result = (co_await synthesizeSequenceTask(results->operation.call_op.variables,
                                                       results->operation.call_op.num_vars,
                                                       BuiltinTypes::Value));
        result_type = result.inferred_type;
    }
    ctx_.popScope();
    co_return TypeCheckResult::ok(result_type);
}

/**
 * @brief Synthesis rule for `guard`: `(guard (var clause ...) body ...)`.
 *
 * The body runs in its own scope. A handler clause runs with the condition
 * variable bound to whatever was raised, about which nothing is known, so it
 * is Value (a predicate test such as `(string? e)` still refines it in that
 * clause's body). The clauses form a ladder like cond's. The result joins the
 * body's type with the clause results; a guard with no matching clause
 * re-raises, so no fall-through value is added.
 */
ContinuationTask<TypeCheckResult> TypeChecker::synthesizeGuardTask(eshkol_ast_t* expr) {
    auto& guard = expr->operation.guard_op;
    const auto before = ctx_.snapshotLinearUsage();

    ctx_.pushScope();
    auto body = (co_await synthesizeSequenceTask(guard.body, guard.num_body_exprs,
                                                 BuiltinTypes::Value));
    ctx_.popScope();
    const auto after_body = ctx_.snapshotLinearUsage();

    std::vector<TypeId> results{body.inferred_type};
    bool has_else = false;
    ctx_.restoreLinearUsage(before);
    ctx_.pushScope();
    if (guard.var_name) ctx_.bind(guard.var_name, BuiltinTypes::Value);
    (co_await synthesizeClauseLadderTask(guard.clauses, guard.num_clauses, results, has_else));
    ctx_.popScope();

    const auto handlers = ctx_.snapshotLinearUsage();
    ctx_.restoreLinearUsage(after_body);
    ctx_.mergeMaxLinearUsage(handlers);
    co_return TypeCheckResult::ok(joinBranchTypes(results));
}

/** @brief Synthesize the evaluated expressions inside a pattern: its `(? pred)` predicates. */
ContinuationTask<TypeCheckResult> TypeChecker::synthesizePatternExpressionsTask(
    const eshkol_pattern_t* pattern) {
    if (!pattern) co_return TypeCheckResult::ok(BuiltinTypes::Value);
    switch (pattern->type) {
        case PATTERN_PREDICATE:
            if (pattern->predicate.predicate) {
                (co_await synthesizeTask(pattern->predicate.predicate));
            }
            break;
        case PATTERN_CONS:
            (co_await synthesizePatternExpressionsTask(pattern->cons.car_pattern));
            (co_await synthesizePatternExpressionsTask(pattern->cons.cdr_pattern));
            break;
        case PATTERN_VECTOR:
        case PATTERN_LIST:
            for (uint64_t i = 0; i < pattern->list.num_patterns; ++i) {
                (co_await synthesizePatternExpressionsTask(pattern->list.patterns[i]));
            }
            break;
        case PATTERN_OR:
            for (uint64_t i = 0; i < pattern->or_pat.num_patterns; ++i) {
                (co_await synthesizePatternExpressionsTask(pattern->or_pat.patterns[i]));
            }
            break;
        default:
            // Literals are data; variables and wildcards evaluate nothing.
            break;
    }
    co_return TypeCheckResult::ok(BuiltinTypes::Value);
}

/**
 * @brief Bind the variables @p pattern binds, given that it matches a value of
 * type @p matched.
 *
 * A variable pattern at this position binds the matched value itself. A
 * `(? pred name)` pattern binds a value that passed pred: when pred is one of
 * the narrowing predicates (number?, string?, ...), that proves the predicate's
 * type unless @p matched is already at least as precise. A component of a
 * cons or list pattern is not tracked through the destructuring, so it is
 * Value. An `or` pattern binds Value throughout, because each alternative may
 * bind a different value, or none, under the same name.
 */
void TypeChecker::bindPatternVariables(const eshkol_pattern_t* root, TypeId root_matched) {
    if (!root) return;
    std::vector<std::pair<const eshkol_pattern_t*, TypeId>> work{{root, root_matched}};
    while (!work.empty()) {
        auto [pattern, matched] = work.back();
        work.pop_back();
        if (!pattern) continue;
        switch (pattern->type) {
            case PATTERN_VARIABLE:
                if (pattern->variable.name) ctx_.bind(pattern->variable.name, matched);
                break;
            case PATTERN_CONS:
                if (pattern->cons.cdr_pattern) work.push_back({pattern->cons.cdr_pattern, BuiltinTypes::Value});
                if (pattern->cons.car_pattern) work.push_back({pattern->cons.car_pattern, BuiltinTypes::Value});
                break;
            case PATTERN_VECTOR:
            case PATTERN_LIST:
                for (uint64_t i = pattern->list.num_patterns; i-- > 0;) {
                    if (pattern->list.patterns[i]) work.push_back({pattern->list.patterns[i], BuiltinTypes::Value});
                }
                break;
            case PATTERN_PREDICATE:
                if (pattern->predicate.binding_name) {
                    TypeId bound = matched;
                    const eshkol_ast_t* pred = pattern->predicate.predicate;
                    if (pred && pred->type == ESHKOL_VAR && pred->variable.id) {
                        TypeId proven = narrowTypeForPredicate(pred->variable.id);
                        if (proven.isValid()) bound = TypeRelation(env_).narrow(matched, proven);
                    }
                    ctx_.bind(pattern->predicate.binding_name, bound);
                }
                break;
            case PATTERN_OR:
                forEachPatternName(pattern, [this](const char* name) {
                    ctx_.bind(name, BuiltinTypes::Value);
                });
                break;
            default:
                break;
        }
    }
}

/**
 * @brief Synthesis rule for `match`.
 *
 * The scrutinee is synthesized once. Each clause runs in its own scope: its
 * pattern's predicate expressions are synthesized, its variables are bound as
 * bindPatternVariables() describes, and its guard and body are synthesized
 * there. The result is the join of the clause bodies; a match with no matching
 * clause raises, so no fall-through value is added.
 */
ContinuationTask<TypeCheckResult> TypeChecker::synthesizeMatchTask(eshkol_ast_t* expr) {
    auto& match = expr->operation.match_op;
    ctx_.pushScope();
    TypeId scrutinee = BuiltinTypes::Value;
    if (match.expr) {
        auto matched = (co_await synthesizeTask(match.expr));
        if (matched.success) scrutinee = matched.inferred_type;
    }
    const auto after_scrutinee = ctx_.snapshotLinearUsage();

    std::vector<TypeId> results;
    std::vector<std::map<std::string, int>> branch_usage;
    for (uint64_t i = 0; i < match.num_clauses; ++i) {
        eshkol_match_clause_t& clause = match.clauses[i];
        ctx_.restoreLinearUsage(after_scrutinee);
        ctx_.pushScope();
        (co_await synthesizePatternExpressionsTask(clause.pattern));
        bindPatternVariables(clause.pattern, scrutinee);
        if (clause.guard) (co_await synthesizeTask(clause.guard));
        TypeId body_type = BuiltinTypes::Value;
        if (clause.body) {
            auto body = (co_await synthesizeTask(clause.body));
            if (body.success) body_type = body.inferred_type;
        }
        ctx_.popScope();
        results.push_back(body_type);
        branch_usage.push_back(ctx_.snapshotLinearUsage());
    }

    ctx_.restoreLinearUsage(after_scrutinee);
    for (const auto& usage : branch_usage) ctx_.mergeMaxLinearUsage(usage);
    ctx_.popScope();
    co_return TypeCheckResult::ok(joinBranchTypes(results));
}

/**
 * @brief Synthesis rule for `and` / `or`.
 *
 * Every operand is synthesized. Operands after the first run only when the
 * earlier ones allowed it, so they share a scope that bounds their narrowing;
 * under `and`, each operand also sees the predicate refinements of the operands
 * before it, as `(and (pair? x) (car x))` intends.
 *
 * `(and)` is #t and `(or)` is #f. `(and e ... last)` yields #f or last's value,
 * so its type is the join of Boolean with last's. `(or e ...)` yields the first
 * true operand's value or the last operand's value, so its type is the join of
 * all operand types. A single operand is that operand's value.
 */
ContinuationTask<TypeCheckResult> TypeChecker::synthesizeAndOrTask(eshkol_ast_t* expr) {
    auto& seq = expr->operation.sequence_op;
    const bool is_and = expr->operation.op == ESHKOL_AND_OP;
    if (seq.num_expressions == 0 || !seq.expressions) {
        co_return TypeCheckResult::ok(BuiltinTypes::Boolean);
    }

    std::vector<TypeId> types;
    ctx_.pushScope();
    for (uint64_t i = 0; i < seq.num_expressions; ++i) {
        eshkol_ast_t* operand = &seq.expressions[i];
        auto result = (co_await synthesizeTask(operand));
        types.push_back(result.success ? result.inferred_type : BuiltinTypes::Value);
        if (is_and) {
            const eshkol_ast_t* later = seq.expressions + i + 1;
            const uint64_t later_count = seq.num_expressions - i - 1;
            for (const auto& n : collectPredicateNarrowings(operand)) {
                if (!anyAssigns(later, later_count, n.var)) {
                    const TypeId current = ctx_.lookup(n.var).value_or(BuiltinTypes::Value);
                    ctx_.bind(n.var, TypeRelation(env_).narrow(current, n.type));
                }
            }
        }
    }
    ctx_.popScope();

    if (types.size() == 1) co_return TypeCheckResult::ok(types.front());
    if (is_and) {
        co_return TypeCheckResult::ok(joinBranchTypes({BuiltinTypes::Boolean, types.back()}));
    }
    co_return TypeCheckResult::ok(joinBranchTypes(types));
}

/**
 * @brief Synthesis rule for `let-values` / `let*-values`.
 *
 * let-values evaluates every producer in the enclosing scope; let*-values
 * evaluates each producer with the earlier bindings visible. The bound
 * variables receive values whose types are not tracked through the values
 * protocol, so they are Value. The result is the body's type.
 */
ContinuationTask<TypeCheckResult> TypeChecker::synthesizeLetValuesTask(eshkol_ast_t* expr) {
    auto& lv = expr->operation.let_values_op;
    const bool sequential = expr->operation.op == ESHKOL_LET_STAR_VALUES_OP;

    if (!sequential) {
        for (uint64_t i = 0; i < lv.num_bindings; ++i) {
            (co_await synthesizeTask(&lv.producers[i]));
        }
    }
    ctx_.pushScope();
    for (uint64_t i = 0; i < lv.num_bindings; ++i) {
        if (sequential) (co_await synthesizeTask(&lv.producers[i]));
        for (uint64_t j = 0; lv.binding_vars && j < lv.binding_var_counts[i]; ++j) {
            if (lv.binding_vars[i][j]) ctx_.bind(lv.binding_vars[i][j], BuiltinTypes::Value);
        }
    }
    TypeId body_type = BuiltinTypes::Value;
    if (lv.body) {
        auto body = (co_await synthesizeTask(lv.body));
        if (body.success) body_type = body.inferred_type;
    }
    ctx_.popScope();
    co_return TypeCheckResult::ok(body_type);
}

/**
 * @brief Synthesize the escapes in a quasiquote template at nesting level
 * @p depth.
 *
 * The parser lays a template list out as a call to `list` (or `cons` for a
 * dotted tail) over its elements, and a vector template as a tensor. Only an
 * unquote or unquote-splicing at level 1 is evaluated. A nested quasiquote
 * raises the level and an unquote inside it lowers it again. Plain data,
 * including anything under a quote, is not an expression and is not
 * synthesized.
 */
ContinuationTask<TypeCheckResult> TypeChecker::synthesizeQuasiTemplateTask(eshkol_ast_t* node,
                                                                          int depth) {
    if (!node || node->type != ESHKOL_OP) co_return TypeCheckResult::ok(BuiltinTypes::Value);
    auto& op = node->operation;
    switch (op.op) {
        case ESHKOL_UNQUOTE_OP:
        case ESHKOL_UNQUOTE_SPLICING_OP:
            if (op.call_op.num_vars > 0 && op.call_op.variables) {
                if (depth <= 1) {
                    (co_await synthesizeTask(&op.call_op.variables[0]));
                } else {
                    (co_await synthesizeQuasiTemplateTask(&op.call_op.variables[0], depth - 1));
                }
            }
            break;
        case ESHKOL_QUASIQUOTE_OP:
            if (op.call_op.num_vars > 0 && op.call_op.variables) {
                (co_await synthesizeQuasiTemplateTask(&op.call_op.variables[0], depth + 1));
            }
            break;
        case ESHKOL_CALL_OP:
            for (uint64_t i = 0; i < op.call_op.num_vars; ++i) {
                (co_await synthesizeQuasiTemplateTask(&op.call_op.variables[i], depth));
            }
            break;
        case ESHKOL_TENSOR_OP:
            for (uint64_t i = 0; i < op.tensor_op.total_elements && op.tensor_op.elements; ++i) {
                (co_await synthesizeQuasiTemplateTask(&op.tensor_op.elements[i], depth));
            }
            break;
        default:
            break;
    }
    co_return TypeCheckResult::ok(BuiltinTypes::Value);
}

/**
 * @brief Check whether @p type is a function type, and if so extract the
 * domain of its first parameter and its codomain.
 *
 * A signature (legacy PiType) yields its first parameter (Value for a
 * nullary signature) and its result; the generic Function type yields Value
 * for both. A dependent Pi is a function type too; its components may
 * mention its binders, so they are reported erased.
 */
bool TypeChecker::isFunctionType(TypeId type, TypeId& domain, TypeId& codomain) const {
    if (const PiType* pi = env_.getFunctionType(type)) {
        domain = pi->params.empty() ? BuiltinTypes::Value : pi->params[0].type;
        codomain = pi->return_type;
        return true;
    }
    if (type == BuiltinTypes::Function || type == BuiltinTypes::Closure) {
        domain = BuiltinTypes::Value;
        codomain = BuiltinTypes::Value;
        return true;
    }
    if (env_.isTermType(type)) {
        const TypeId erased = env_.erase(type);
        if (env_.getFunctionType(erased)) return isFunctionType(erased, domain, codomain);
    }
    return false;
}

/**
 * @brief Simple type unification: true if @p a and @p b are equal or either
 * is a subtype of the other.
 *
 * This is not full bidirectional unification with substitution/metavariable
 * solving — it is a compatibility check used where the checker needs a
 * best-effort answer to "can these two types be reconciled."
 */
bool TypeChecker::unify(TypeId a, TypeId b) {
    // Simple unification - just check equality or subtyping
    return a == b || env_.isSubtype(a, b) || env_.isSubtype(b, a);
}

/**
 * @brief Resolve a parsed HoTT type expression (as written in source, e.g.
 * a type annotation) to a concrete TypeId in the type environment.
 */
/**
 * @brief Resolve a parsed hott_type_expr_t (a type annotation as written in
 * source) to a concrete runtime TypeId.
 *
 * Maps each HOTT_TYPE_* primitive kind to its corresponding BuiltinTypes
 * entry (Integer->Int64, Real->Float64, String, Boolean, Char, Null, Symbol,
 * Any->Value). HOTT_TYPE_VAR is resolved by first checking whether its name
 * is a registered type alias (Context::lookupTypeAlias(), recursing into the
 * alias's expansion) and otherwise a builtin type name
 * (TypeEnvironment::lookupType()), falling back to Value if neither matches.
 * HOTT_TYPE_ARROW recursively resolves its parameter and return types and
 * builds a proper function type via TypeEnvironment::makeFunctionType().
 * List/Vector/Tensor/Pointer/Pair map to their respective builtin container
 * types; Product and Sum types are both represented at runtime as Pair
 * (Sum specifically as a tagged `(tag . value)` cons cell, since HoTT
 * polymorphism is erased and tagged values carry their own type tag).
 * HOTT_TYPE_FORALL resolves to its body's type (the quantifier itself has no
 * runtime representation — instantiation/substitution happens at compile
 * time via substituteTypeVars()). HOTT_TYPE_REFINE resolves to its base: the
 * representation is unchanged and the predicate is the refinement checker's
 * obligation (ADR-0044). Any other/unrecognized kind, or a null @p
 * type_expr, resolves to BuiltinTypes::Value.
 */
TypeId TypeChecker::resolveType(const hott_type_expr_t* type_expr) {
    // An annotation in the dependent type language resolves to a core term
    // (ADR-0042); every other annotation resolves exactly as it always has.
    if (!usesDependentSyntax(type_expr)) return resolveNominalType(type_expr);
    ResolveEnv env;
    env.site = resolve_site_;
    const TermRef term = resolveTerm(type_expr, env, TermPosition::Type);
    if (term == kNoTerm) return BuiltinTypes::Value;
    if (!env_.universeOf(env_.typeFromTerm(term))) {
        reportObligation("ill-formed type: " + env_.printTerm(term) + " is not a type",
                         resolve_site_);
        return BuiltinTypes::Value;
    }
    return env_.typeFromTerm(term);
}

TypeId TypeChecker::resolveNominalType(const hott_type_expr_t* type_expr) {
    if (!type_expr) {
        return BuiltinTypes::Value;
    }

    switch (type_expr->kind) {
        // Primitive types - each has its own kind
        case HOTT_TYPE_INTEGER:
            return BuiltinTypes::Int64;

        case HOTT_TYPE_REAL:
            return BuiltinTypes::Float64;

        // The `number` supertype. HOTT_TYPE_NUMBER existed in the kind enum and
        // was handled in codegen, but never had a case here — so a `number`
        // annotation resolved through `default:` to Value (any), silently
        // widening it. It is now produced by the canonical spelling registry.
        case HOTT_TYPE_NUMBER:
            return BuiltinTypes::Number;

        case HOTT_TYPE_STRING:
            return BuiltinTypes::String;

        case HOTT_TYPE_BOOLEAN:
            return BuiltinTypes::Boolean;

        case HOTT_TYPE_CHAR:
            return BuiltinTypes::Char;

        case HOTT_TYPE_NULL:
            return BuiltinTypes::Null;

        case HOTT_TYPE_SYMBOL:
            return BuiltinTypes::Symbol;

        case HOTT_TYPE_ANY:
            return BuiltinTypes::Value;

        // Type variable - check for alias
        case HOTT_TYPE_VAR: {
            if (type_expr->var_name) {
                // qreg<e> / qidx<e> (ADR-0048): the spelled index is parsed here
                std::string spelling_error;
                if (auto indexed = quantum::parseIndexedSpelling(type_expr->var_name, &spelling_error)) {
                    if (!spelling_error.empty()) reportTypeIssue(spelling_error);
                    return quantum::indexedType(env_, indexed->first, indexed->second);
                }
                auto alias = ctx_.lookupTypeAlias(type_expr->var_name);
                if (alias) {
                    return resolveType(*alias);
                }
                auto builtin = env_.lookupType(type_expr->var_name);
                if (builtin) {
                    return *builtin;
                }
            }
            return BuiltinTypes::Value;
        }

        case HOTT_TYPE_ARROW: {
            // Resolve arrow type to a proper function type with param/return types
            std::vector<TypeId> param_types;
            for (uint64_t i = 0; i < type_expr->arrow.num_params; i++) {
                if (type_expr->arrow.param_types && type_expr->arrow.param_types[i]) {
                    param_types.push_back(resolveType(type_expr->arrow.param_types[i]));
                } else {
                    param_types.push_back(BuiltinTypes::Value);
                }
            }
            TypeId return_type = BuiltinTypes::Value;
            if (type_expr->arrow.return_type) {
                return_type = resolveType(type_expr->arrow.return_type);
            }
            return env_.makeFunctionType(param_types, return_type);
        }

        case HOTT_TYPE_LIST:
            return BuiltinTypes::List;

        case HOTT_TYPE_VECTOR:
            return BuiltinTypes::Vector;

        case HOTT_TYPE_TENSOR:
            return BuiltinTypes::Tensor;

        case HOTT_TYPE_POINTER:
            return BuiltinTypes::Pointer;

        case HOTT_TYPE_PAIR:
            return BuiltinTypes::Pair;

        case HOTT_TYPE_PRODUCT:
            return BuiltinTypes::Pair;  // Product types represented as pairs at runtime

        case HOTT_TYPE_SUM: {
            // Honor the explicit sum: resolve both arms and build a synthetic
            // sum TypeId so a value of either arm is accepted where the sum is
            // expected (and the sum is accepted only where every arm fits).
            // Runtime representation is unchanged — sums collapse to Pair for
            // codegen (see codegenReprOf / storeAndReturn).
            std::vector<TypeId> arms;
            if (type_expr->sum.left)  arms.push_back(resolveType(type_expr->sum.left));
            if (type_expr->sum.right) arms.push_back(resolveType(type_expr->sum.right));
            return env_.makeSumType(arms);
        }

        case HOTT_TYPE_REFINE:
            // A refinement has its base's representation; the predicate is an
            // obligation for the refinement checker (lib/types/refinement.cpp).
            return type_expr->refine.base ? resolveType(type_expr->refine.base)
                                          : BuiltinTypes::Value;

        case HOTT_TYPE_FORALL:
            // Polymorphic types are erased at runtime — tagged values handle polymorphism
            // naturally since every value carries its own type tag. The type checker
            // performs substitution/instantiation at compile time (see substituteTypeVars).
            if (type_expr->forall.body) {
                return resolveType(type_expr->forall.body);
            }
            return BuiltinTypes::Value;

        default:
            return BuiltinTypes::Value;
    }
}

/**
 * @brief Append a plain error TypeCheckResult (@p msg at @p line:@p col) to the recorded error list.
 */
void TypeChecker::addError(const std::string& msg, int line, int col) {
    // A diagnostic names identifiers as the user wrote them, never by the
    // expander's fresh binder spelling (syntax_color.h).
    errors_.push_back(TypeCheckResult::error(eshkol_syntax_source_text(msg), line, col));
}

/**
 * @brief Record a formatted "type mismatch: expected X, got Y" error at @p line:@p col.
 */
void TypeChecker::addTypeMismatch(TypeId expected, TypeId actual, int line, int col) {
    std::ostringstream ss;
    ss << "Type mismatch: expected " << env_.getTypeName(expected)
       << ", got " << env_.getTypeName(actual);
    addError(ss.str(), line, col);
}

/**
 * @brief Decide whether `(the <ascribed> expr)` over an expression synthesized
 *        as @p actual is believable, i.e. not a provable contradiction.
 *
 * See the header for the full rule. Summary: accept widening, accept
 * narrowing (the reason the form exists), accept anything touching the
 * dynamic root or an unresolved type, accept numeric-to-numeric because this
 * type graph keeps the numeric tower flat, and reject only two concrete types
 * that sit in disjoint branches of the graph.
 *
 * @return false only when no value could ever inhabit both types.
 */
bool TypeChecker::ascriptionIsBelievable(TypeId actual, TypeId ascribed) const {
    return TypeRelation(env_).castable(actual, ascribed);
}

/**
 * @brief Unified type-issue reporting entry point, respecting unsafe/strict mode.
 *
 * In unsafe mode, does nothing (issues are silently ignored). Otherwise
 * appends @p node's line/column (when available) to @p msg and prints it to
 * stderr — as `[ERROR] Type error: ...` if strict_types_ is set, or
 * `[WARN] Type warning: ...` otherwise (gradual typing: warn and continue) —
 * and always records the unformatted @p msg via addError() so it also
 * appears in errors().
 */
void TypeChecker::reportTypeIssue(const std::string& msg, const eshkol_ast_t* node) {
    if (unsafe_mode_) return;

    std::string loc_msg = msg;
    if (node && node->line > 0) {
        loc_msg += " (line " + std::to_string(node->line);
        if (node->column > 0) {
            loc_msg += ":" + std::to_string(node->column);
        }
        loc_msg += ")";
    }

    const std::string line =
        (strict_types_ ? "[ERROR] Type error: " : "[WARN] Type warning: ") + loc_msg;
    // A checking pass re-judges code synthesis already judged; it adds only
    // findings that are new.
    if (dedupe_depth_ > 0 && emitted_diagnostics_.count(eshkol_syntax_source_text(line))) return;
    emitDiagnostic(line);
    eshkol_diagnostic_emit_v1(strict_types_ ? ESHKOL_DIAGNOSTIC_ERROR : ESHKOL_DIAGNOSTIC_WARNING,
                              node ? node->node_id : ESHKOL_NODE_ID_NONE, "E-TYPE", msg.c_str());
    addError(msg, node ? node->line : 0, node ? node->column : 0);
}

void TypeChecker::reportObligation(const std::string& msg, const eshkol_ast_t* node) {
    if (unsafe_mode_) return;

    std::string loc_msg = msg;
    appendLocation(loc_msg, node);
    const std::string line = "[ERROR] Type error: " + loc_msg;
    if (dedupe_depth_ > 0 && emitted_diagnostics_.count(eshkol_syntax_source_text(line))) return;
    emitDiagnostic(line);
    eshkol_diagnostic_emit_v1(ESHKOL_DIAGNOSTIC_ERROR,
                              node ? node->node_id : ESHKOL_NODE_ID_NONE, "E-TYPE-DEPENDENT",
                              msg.c_str());
    obligation_violations_++;
    addError(msg, node ? node->line : 0, node ? node->column : 0);
}

/**
 * @brief Print @p line (plus a newline) to stderr, or hold it back while a
 * named-let body is being synthesized against a signature that may still widen.
 *
 * See synthesizeLetTask(): a pass that does not reach the fixpoint discards
 * what it held; the pass that does releases it, in order, once no enclosing
 * speculative pass remains.
 */
void TypeChecker::emitDiagnostic(const std::string& raw_line) {
    // Every checker diagnostic passes here (deferred ones included), so this
    // is where identifiers get their source spelling back (syntax_color.h).
    const std::string line = eshkol_syntax_source_text(raw_line);
    emitted_diagnostics_.insert(line);
    if (speculation_depth_ > 0) {
        deferred_diagnostics_.push_back(line);
        return;
    }
    fprintf(stderr, "%s\n", line.c_str());
}

/**
 * @brief Append " (line L:C)" to @p msg for @p node, when the position is real.
 *
 * Nodes synthesized by lowering (internal defines becoming a `letrec*`, for
 * one) do not always carry a source position, and an uninitialised column
 * prints as a nine-digit number that makes a correct diagnostic look like a
 * compiler fault. A column past any plausible line length is treated as absent
 * rather than printed.
 */
void TypeChecker::appendLocation(std::string& msg, const eshkol_ast_t* node) {
    if (!node || node->line <= 0) return;
    msg += " (line " + std::to_string(node->line);
    if (node->column > 0 && node->column < 100000) {
        msg += ":" + std::to_string(node->column);
        // The measured extent of the construct, when the reader recorded one.
        eshkol_source_span_t span{};
        if (node->node_id != ESHKOL_NODE_ID_NONE && eshkol_node_span_lookup(node->node_id, &span) &&
            span.has_extent && span.start_line == node->line &&
            span.start_column == node->column &&
            (span.end_line != span.start_line || span.end_column != span.start_column)) {
            msg += "-" + std::to_string(span.end_line) + ":" + std::to_string(span.end_column);
        }
    }
    msg += ")";
}

/**
 * @brief Linearity enforcement point: report a no-cloning / no-discard
 * violation, fatally.
 *
 * Same formatting and recording as reportTypeIssue(), with one deliberate
 * difference: the severity does not depend on `--strict-types`. Gradual typing
 * is a statement about how much the checker can INFER, not a licence to compile
 * a program it has PROVEN ill-formed, and the no-cloning guarantee `Qubit`
 * advertises is worth nothing if violating it still exits 0 and writes a
 * runnable binary. `--unsafe` — documented precisely as "linear types can be
 * duplicated (no-cloning bypassed)" — remains the one way to proceed anyway.
 */
void TypeChecker::reportHottRejection(const std::string& msg, uint32_t line, uint32_t column) {
    std::string loc_msg = "HoTT: " + msg;
    if (line > 0) {
        loc_msg += " (line " + std::to_string(line);
        if (column > 0) loc_msg += ":" + std::to_string(column);
        loc_msg += ")";
    }
    emitDiagnostic("[ERROR] Type error: " + loc_msg);
    hott_rejections_++;
    addError("HoTT: " + msg, line, column);
}

void TypeChecker::reportLinearViolation(const std::string& msg,
                                        const eshkol_ast_t* node) {
    if (unsafe_mode_) return;

    std::string loc_msg = msg;
    appendLocation(loc_msg, node);

    emitDiagnostic("[ERROR] Type error: " + loc_msg);
    linearity_violations_++;
    addError(msg, node ? node->line : 0, node ? node->column : 0);
}

/**
 * @brief Structural enforcement point (ADR-0046): a row, rank or protocol
 * violation the structural layer has proven. Fatal in every mode except
 * `--unsafe`, for the reason reportLinearViolation() gives.
 */
void TypeChecker::reportStructuralViolation(const std::string& msg,
                                            const eshkol_ast_t* node) {
    if (unsafe_mode_) return;

    std::string loc_msg = msg;
    appendLocation(loc_msg, node);

    emitDiagnostic("[ERROR] Type error: " + loc_msg);
    structural_violations_++;
    addError(msg, node ? node->line : 0, node ? node->column : 0);
}

// ============================================================================
// Dimension Checking (Phase 5.3)
// ============================================================================

/**
 * @brief Check that a vector/tensor access @p index is within the compile-time bound @p bound.
 *
 * Delegates to DimensionChecker::checkBounds(); on failure, both records the
 * error via addError() and returns it.
 * @param context Description used in the diagnostic message on failure.
 * @return TypeCheckResult::ok(BuiltinTypes::Boolean) if in bounds, otherwise
 * a failing result carrying DimensionChecker's error message.
 */
TypeCheckResult TypeChecker::checkVectorBounds(const CTValue& index, const CTValue& bound,
                                               const std::string& context) {
    auto result = DimensionChecker::checkBounds(index, bound, context);
    if (result.valid) {
        return TypeCheckResult::ok(BuiltinTypes::Boolean);
    }
    addError(result.error_message);
    return TypeCheckResult::error(result.error_message);
}

/**
 * @brief Check that @p left and @p right have compatible dimensions for a dot product.
 *
 * Delegates to DimensionChecker::checkDotProductDimensions(); on failure,
 * both records the error via addError() and returns it.
 * @return TypeCheckResult::ok(BuiltinTypes::Float64) (a dot product is a
 * scalar) if the dimensions are compatible, otherwise a failing result
 * carrying DimensionChecker's error message.
 */
TypeCheckResult TypeChecker::checkDotProductDimensions(const DependentType& left,
                                                       const DependentType& right) {
    auto result = DimensionChecker::checkDotProductDimensions(left, right, "dot product");
    if (result.valid) {
        // Dot product returns scalar
        return TypeCheckResult::ok(BuiltinTypes::Float64);
    }
    addError(result.error_message);
    return TypeCheckResult::error(result.error_message);
}

/**
 * @brief Check that @p left and @p right have compatible dimensions for matrix multiplication.
 *
 * Delegates to DimensionChecker::checkMatMulDimensions(); on failure, both
 * records the error via addError() and returns it. The result dimensions
 * for a valid (m x n) * (n x p) -> (m x p) multiply are not yet tracked
 * precisely — only the generic Tensor type is returned.
 * @return TypeCheckResult::ok(BuiltinTypes::Tensor) if the dimensions are
 * compatible, otherwise a failing result carrying DimensionChecker's error
 * message.
 */
TypeCheckResult TypeChecker::checkMatrixMultiplyDimensions(const DependentType& left,
                                                           const DependentType& right) {
    auto result = DimensionChecker::checkMatMulDimensions(left, right, "matrix multiply");
    if (result.valid) {
        // Matrix multiply result dimensions: (m x n) * (n x p) -> (m x p)
        // For now, just return Tensor as the result type
        return TypeCheckResult::ok(BuiltinTypes::Tensor);
    }
    addError(result.error_message);
    return TypeCheckResult::error(result.error_message);
}

/**
 * @brief Extract the compile-time size of dimension @p dim_index of a vector/tensor @p type.
 *
 * First checks the type environment's per-@p type dimension cache
 * (TypeEnvironment::getDimensionInfo()); if that misses and @p type is
 * exactly BuiltinTypes::Tensor or BuiltinTypes::Vector, falls back to
 * checking the cache keyed by that base builtin type (dimensions recorded
 * generically rather than per concrete instantiation).
 * @return The dimension's CTValue if it is known and statically a natural
 * number (CTValue::isNat()); std::nullopt if unknown or symbolic.
 */
std::optional<CTValue> TypeChecker::extractDimension(TypeId type, size_t dim_index) const {
    // Look up dimension info from the type environment's cache
    auto dim_info = env_.getDimensionInfo(type);
    if (dim_info && dim_index < dim_info->size()) {
        const auto& dim = (*dim_info)[dim_index];
        if (dim.isNat()) {
            return CTValue::makeNat(dim.nat_value);
        }
    }

    // Check if this is a tensor type with known dimensions
    if (type == BuiltinTypes::Tensor) {
        // Check dimension cache again (may have been stored with base type)
        auto tensor_dims = env_.getDimensionInfo(BuiltinTypes::Tensor);
        if (tensor_dims && dim_index < tensor_dims->size()) {
            const auto& dim = (*tensor_dims)[dim_index];
            if (dim.isNat()) {
                return CTValue::makeNat(dim.nat_value);
            }
        }
        return std::nullopt;
    }

    // Check if this is a vector type
    if (type == BuiltinTypes::Vector) {
        // Check dimension cache with base type
        auto vec_dims = env_.getDimensionInfo(BuiltinTypes::Vector);
        if (vec_dims && dim_index < vec_dims->size()) {
            const auto& dim = (*vec_dims)[dim_index];
            if (dim.isNat()) {
                return CTValue::makeNat(dim.nat_value);
            }
        }
        return std::nullopt;
    }

    return std::nullopt;
}

} // namespace eshkol::hott
