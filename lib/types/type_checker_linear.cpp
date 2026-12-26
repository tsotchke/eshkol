// Extracted modular TypeChecker translation unit (zero behavior change).
#include "type_checker_internal.h"

namespace eshkol::hott {


// ============================================================================
// Linear Type Checking (Phase 6.2)
// ============================================================================

// ---------------------------------------------------------------------------
// Static linear-use analysis
//
// The incidental usage counters on Context are a by-product of type synthesis,
// and type synthesis does not visit the whole program: `begin` synthesizes only
// its LAST expression, `and`/`or` synthesize no operand at all, and
// cond/case/when/unless/do/guard/match synthesize nothing and just answer
// `Value`. Reading a linearity verdict off those counters is therefore wrong in
// BOTH directions at once — it missed `(begin (h q) (z q))` (a clone counted as
// one use) while rejecting `(cond (b (h q)) (else (z q)))` as "never consumed"
// (a legal program whose only use is invisible). A warning can survive that
// sloppiness; a fatal error cannot, so the enforcement this file now performs
// is driven by a dedicated walk instead.
//
// The walk answers ONE question — how many times can this binding be used along
// a single worst-case execution path — and it answers "I do not know" rather
// than guessing. That is the decidability flag: any form outside the fragment
// below sets `decidable = false`, and no verdict, fatal or otherwise, is drawn
// from an undecidable body. Under-approximating (missing a clone) is a bounded
// gap that a later release can close; over-approximating would reject correct
// quantum programs, which is the one failure this must never have.
//
// Accounting rules, and why each is the worst case:
//   * `if`         cond + max(then, else). The branches are mutually exclusive,
//                  so no path runs both (#320 item 2).
//   * sequence     sum. Every sub-expression of a `begin` runs.
//   * `and`/`or`   sum. Short-circuit means FEWER evaluations on some paths,
//                  never more, and linear typing rejects a binding that any
//                  path can duplicate.
//   * `let`-family sum of binding values + body, with two refinements: a
//                  binding whose value is a bare reference to a tracked name is
//                  an ALIAS and extends tracking to the new name (this is what
//                  `(let ((a q)) (cons a a))` needs); a binding that shadows a
//                  tracked name ends tracking for that name in the body.
//   * `lambda`     body uses, counted as written. A closure that captures a
//                  linear value and uses it twice clones it; a closure that
//                  captures it once and is itself invoked many times is the
//                  dynamic duplication this static analysis does not see, and
//                  which the enforcement scope documents as out of range.
//   * `define`     the body of an internal define, with the same shadowing rule.
//   * `cond`/`case`/`match`
//                  the EXACT worst path over the clause ladder, not a coarse
//                  "all tests plus the biggest body". Reaching clause k runs the
//                  tests of clauses 0..k and then exactly ONE body, so the count
//                  is max over k of (prefix of tests through k + body of k),
//                  taken against the fall-through path that runs every test and
//                  no body at all. A cheaper `sum(tests) + max(body)` would be
//                  sound but would over-charge a long ladder, and over-charging
//                  is how a correct program gets rejected.
//   * `when`/`unless`
//                  test + the body, which either runs whole or not at all. This
//                  matches the one-armed `if` rule: a body that consumes the
//                  binding once is the S14 shape #471 measured as legal.
//   * `guard`      the body, when NO handler clause mentions the binding. If a
//                  handler does mention it the form is reported undecidable:
//                  an exception can be raised after the body already consumed
//                  the resource, so the handler's use may or may not be a
//                  second one and neither answer is knowable here.
//   * `do` / named `let`
//                  a loop body runs an unknown number of times, so a use inside
//                  it is not a single-path quantity — undecidable (BI-2). But
//                  the loop-carried region using the binding ZERO times IS
//                  decidable: the loop then contributes nothing whatever its
//                  trip count, and the uses around it are counted normally.
//                  This is what makes `(begin (h q) (do ((i 0 (+ i 1))) …))`
//                  enforceable instead of surrendering the whole body.
//   * `set!`       the value's uses. A `set!` whose value is a bare reference
//                  to a tracked name MOVES the resource into the assigned name,
//                  and the sequence walk keeps tracking it there; a `set!` that
//                  overwrites a tracked name is undecidable, because whether
//                  the overwritten value was already consumed is a flow fact
//                  this walk does not carry.
//   * `((lambda (a) …) q)`
//                  an immediately applied lambda IS a `let`, and it aliases the
//                  same way. Not recognising that was the alias-laundering hole
//                  (BI-3): the argument counted as one use and the clone inside
//                  the body was invisible because the parameter erased the type.
//
// Escape (BI-3, the sound half of place-keyed tracking). Storing a bare
// reference to a tracked name into an untyped container — `cons`, `list`,
// `vector`, `vector-set!`, … — puts the resource somewhere this name-keyed
// analysis cannot follow, and the container can then be read any number of
// times. That is recorded as an ESCAPE and reported as a violation rather than
// silently accepted: the honest verdict for "I handed the linear value to
// something that erases its type" is a rejection, not a pass. It is reported
// only after the use count has had its say, so `(cons q q)` still reads as the
// clone it is.
// ---------------------------------------------------------------------------

namespace {

/** Names currently aliasing the linear binding under analysis. */
using LinearAliasSet = std::set<std::string>;

/**
 * @brief Usage interval of a binding over one expression (ADR-0004 usage
 * intervals): `lo` is the fewest uses on any single execution path, `hi` the
 * most. `hi` is what the no-cloning rule reads (it is the old worst-case
 * count, unchanged); a strict-linear binding — a session endpoint or a
 * one-shot closure (ADR-0046) — also needs `lo == 1`, because dropping it on
 * one path abandons its protocol.
 */
struct UseRange {
    int lo = 0;
    int hi = 0;
    UseRange& operator+=(const UseRange& o) { lo += o.lo; hi += o.hi; return *this; }
    friend UseRange operator+(UseRange a, const UseRange& b) { a += b; return a; }
};

/** The two ranges of mutually exclusive paths. */
static inline UseRange altUses(const UseRange& a, const UseRange& b) {
    return {a.lo < b.lo ? a.lo : b.lo, a.hi > b.hi ? a.hi : b.hi};
}

/**
 * @brief Everything the walk learns besides the use count.
 *
 * Carried by reference through the recursion so a single undecidable form, or
 * a single escape, is visible to the caller without threading three separate
 * out-parameters through every helper.
 */
struct LinearWalkState {
    // Named-let loop parameters that are themselves enforced as linear
    // binders (keyed by the named let's operation payload, valued by
    // parameter index). An
    // alias of the tracked value into such a parameter is ONE use: the loop
    // owns the resource from then on and its own binder is checked per
    // iteration (ADR-0046).
    const std::map<const void*, std::set<size_t>>* enforced_loops = nullptr;
    bool decidable = true;          // false: the body left the decidable fragment
    const char* blocker = "";       // the form that ended decidability
    const char* escaped_into = nullptr;  // container a bare reference was stored into
};

/** Give up on the walk, naming @p why as the form that stopped it. */
static inline void giveUp(LinearWalkState& st, const char* why) {
    st.decidable = false;
    st.blocker = why;
}

/**
 * @brief Worst-case count of uses of any name in @p names within @p e.
 *
 * Sets `st.decidable` to false (and records the blocker) the first time it
 * meets a form it cannot account for. Once false it stays false; the returned
 * count is then meaningless and callers must not read it.
 */
static UseRange countLinearUses(const eshkol_ast_t* e,
                           const LinearAliasSet& names,
                           LinearWalkState& st);

/** True if @p e is a bare reference to one of @p names (an alias source). */
static bool isBareRefTo(const eshkol_ast_t* e, const LinearAliasSet& names) {
    return e && e->type == ESHKOL_VAR && e->variable.id &&
           names.count(e->variable.id) > 0;
}

/**
 * @brief True if @p name is a container constructor or mutator (BI-3).
 *
 * Handing a bare linear reference to one of these stores it in a value whose
 * type carries no linearity, so every later read of that container is an
 * unchecked use. The list is deliberately the aggregate builders and mutators
 * only — an ordinary procedure call such as `(h q)` CONSUMES the qubit and
 * returns a fresh one, which is the shape linear quantum code is written in.
 */
static bool isUntypedContainerForm(const char* name) {
    static const char* const kContainers[] = {
        "cons", "list", "list*", "cons*", "append",
        "vector", "make-vector", "vector-set!", "vector-fill!", "vector-push!",
        "list->vector", "vector-grow",
        "set-car!", "set-cdr!",
        "hash-table-set!", "hash-set!", "hash-table-update!",
        "make-parameter",
    };
    for (const char* c : kContainers) {
        if (std::strcmp(name, c) == 0) return true;
    }
    return false;
}

/** Collect every name a `match` pattern binds, so the clause body shadows it. */
static void collectPatternBindings(const eshkol_pattern_t* root,
                                   std::set<std::string>& out) {
    if (!root) return;
    std::vector<const eshkol_pattern_t*> work{root};
    while (!work.empty()) {
        const eshkol_pattern_t* p = work.back();
        work.pop_back();
        if (!p) continue;
        switch (p->type) {
            case PATTERN_VARIABLE:
                if (p->variable.name) out.insert(p->variable.name);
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
                if (p->predicate.binding_name) out.insert(p->predicate.binding_name);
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

/** Uses inside a pattern's own EXPRESSIONS (predicate guards, literals). */
static UseRange countPatternUses(const eshkol_pattern_t* root,
                            const LinearAliasSet& names,
                            LinearWalkState& st) {
    if (!root || !st.decidable) return {};
    UseRange total;
    std::vector<const eshkol_pattern_t*> work{root};
    while (!work.empty() && st.decidable) {
        const eshkol_pattern_t* p = work.back();
        work.pop_back();
        if (!p) continue;
        switch (p->type) {
            case PATTERN_LITERAL:
                total += countLinearUses(p->literal.value, names, st);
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
                total += countLinearUses(p->predicate.predicate, names, st);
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
    return total;
}

/** Sum uses over a contiguous array of @p n sub-expressions. */
static UseRange sumUses(const eshkol_ast_t* items, uint64_t n,
                   const LinearAliasSet& names, LinearWalkState& st) {
    UseRange total;
    for (uint64_t i = 0; i < n && st.decidable; ++i) {
        total += countLinearUses(&items[i], names, st);
    }
    return total;
}

/**
 * @brief Uses over @p n expressions evaluated in sequence, following `set!`.
 *
 * Identical to sumUses() except that it carries the tracked-name set FORWARD
 * across the sequence, so a `(set! a q)` earlier in a `begin` moves tracking to
 * `a` for everything after it. That is one of the laundering routes BI-3 named:
 * without it, `(begin (set! a q) (cons (h a) (h a)))` charged exactly one use
 * and the clone through `a` was invisible.
 */
static UseRange countSequenceUses(const eshkol_ast_t* items, uint64_t n,
                             const LinearAliasSet& names, LinearWalkState& st) {
    LinearAliasSet cur = names;
    UseRange total;
    for (uint64_t i = 0; i < n && st.decidable; ++i) {
        const eshkol_ast_t& item = items[i];
        if (item.type == ESHKOL_OP && item.operation.op == ESHKOL_SET_OP &&
            item.operation.set_op.name &&
            isBareRefTo(item.operation.set_op.value, cur)) {
            // A move, not a use: the resource is now reachable under the
            // assigned name for the rest of the sequence.
            cur.insert(item.operation.set_op.name);
            continue;
        }
        total += countLinearUses(&item, cur, st);
    }
    return total;
}

/**
 * @brief Uses within an `if`: condition + the LARGER of the two branches.
 *
 * Laid out as a call_op — variables[0]=condition, [1]=then, [2]=else — whether
 * it arrived as ESHKOL_IF_OP or as the lowered call to the builtin "if".
 */
static UseRange countIfUses(const eshkol_operations_t& op,
                       const LinearAliasSet& names,
                       LinearWalkState& st) {
    if (op.call_op.num_vars < 2) {
        giveUp(st, "a malformed if");
        return {};
    }
    UseRange cond = countLinearUses(&op.call_op.variables[0], names, st);
    UseRange then_uses = countLinearUses(&op.call_op.variables[1], names, st);
    UseRange else_uses;
    if (op.call_op.num_vars >= 3) {
        else_uses = countLinearUses(&op.call_op.variables[2], names, st);
    }
    return cond + altUses(then_uses, else_uses);
}

/**
 * @brief Uses over a clause ladder: tests run in order, at most one body runs.
 *
 * @p tests and @p bodies are parallel per-clause counts already computed by the
 * caller (cond, case and match differ only in how they get them). The result is
 * the exact worst path — see the accounting note above.
 */
static UseRange ladderWorstCase(const std::vector<UseRange>& tests,
                                const std::vector<UseRange>& bodies,
                                bool has_else = false) {
    UseRange prefix;
    UseRange worst;
    bool first = true;
    for (size_t i = 0; i < tests.size(); ++i) {
        prefix += tests[i];
        UseRange here = prefix + bodies[i];
        worst = first ? here : altUses(worst, here);
        first = false;
    }
    // The fall-through path runs every test and no body at all; a ladder
    // ending in `else` has no such path.
    if (has_else && !first) return worst;
    return first ? prefix : altUses(worst, prefix);
}

/** True if a cond/guard clause is the `else` clause. */
static bool clauseIsElse(const eshkol_ast_t* clause) {
    return clause && clause->type == ESHKOL_OP &&
           clause->operation.op == ESHKOL_CALL_OP &&
           clause->operation.call_op.func &&
           clause->operation.call_op.func->type == ESHKOL_VAR &&
           clause->operation.call_op.func->variable.id &&
           std::strcmp(clause->operation.call_op.func->variable.id, "else") == 0;
}

/**
 * @brief Uses in a clause BODY laid out as a call_op's variables[].
 *
 * Handles R7RS §5.5's `(test => receiver)` form, whose body is the two-element
 * sequence [`=>`, receiver] and whose real evaluation is receiver applied to
 * the test value — the test is already charged by the caller.
 */
static UseRange countClauseBody(const eshkol_operations_t& body_op,
                           const LinearAliasSet& names, LinearWalkState& st) {
    if (body_op.call_op.num_vars == 2 &&
        body_op.call_op.variables[0].type == ESHKOL_VAR &&
        body_op.call_op.variables[0].variable.id &&
        std::strcmp(body_op.call_op.variables[0].variable.id, "=>") == 0) {
        return countLinearUses(&body_op.call_op.variables[1], names, st);
    }
    return countSequenceUses(body_op.call_op.variables, body_op.call_op.num_vars,
                             names, st);
}

/** Uses within a `cond`: variables[i] is a clause (func = test, vars = body). */
static UseRange countCondUses(const eshkol_operations_t& op,
                         const LinearAliasSet& names, LinearWalkState& st) {
    std::vector<UseRange> tests, bodies;
    bool has_else = false;
    for (uint64_t i = 0; i < op.call_op.num_vars && st.decidable; ++i) {
        const eshkol_ast_t* clause = &op.call_op.variables[i];
        if (clause->type != ESHKOL_OP || clause->operation.op != ESHKOL_CALL_OP) {
            giveUp(st, "a malformed cond clause");
            return {};
        }
        bool is_else = clauseIsElse(clause);
        tests.push_back(is_else ? UseRange{}
                                : countLinearUses(clause->operation.call_op.func, names, st));
        bodies.push_back(countClauseBody(clause->operation, names, st));
        if (is_else) { has_else = true; break; }
    }
    if (!st.decidable) return {};
    return ladderWorstCase(tests, bodies, has_else);
}

/** Uses within a `case`: func = key, variables[i] = CONS(datums, body). */
static UseRange countCaseUses(const eshkol_operations_t& op,
                         const LinearAliasSet& names, LinearWalkState& st) {
    UseRange key = countLinearUses(op.call_op.func, names, st);
    std::vector<UseRange> tests, bodies;
    bool has_else = false;
    for (uint64_t i = 0; i < op.call_op.num_vars && st.decidable; ++i) {
        const eshkol_ast_t* clause = &op.call_op.variables[i];
        if (clause->type != ESHKOL_CONS) {
            giveUp(st, "a malformed case clause");
            return {};
        }
        const eshkol_ast_t* datums = clause->cons_cell.car;
        const eshkol_ast_t* body = clause->cons_cell.cdr;
        bool is_else = datums && datums->type == ESHKOL_VAR && datums->variable.id &&
                       std::strcmp(datums->variable.id, "else") == 0;
        UseRange datum_uses;
        if (!is_else && datums && datums->type == ESHKOL_OP &&
            datums->operation.op == ESHKOL_CALL_OP) {
            datum_uses = sumUses(datums->operation.call_op.variables,
                                 datums->operation.call_op.num_vars, names, st);
        }
        UseRange body_uses;
        if (body && body->type == ESHKOL_OP && body->operation.op == ESHKOL_CALL_OP) {
            body_uses = countClauseBody(body->operation, names, st);
        } else if (body) {
            body_uses = countLinearUses(body, names, st);
        }
        tests.push_back(datum_uses);
        bodies.push_back(body_uses);
        if (is_else) { has_else = true; break; }
    }
    if (!st.decidable) return {};
    return key + ladderWorstCase(tests, bodies, has_else);
}

/** Uses within `when`/`unless`: variables[0] is the test, the rest the body. */
static UseRange countWhenUnlessUses(const eshkol_operations_t& op,
                               const LinearAliasSet& names, LinearWalkState& st) {
    if (op.call_op.num_vars < 1) {
        giveUp(st, "a malformed when/unless");
        return {};
    }
    UseRange test = countLinearUses(&op.call_op.variables[0], names, st);
    // The body either runs whole or not at all — the one-armed `if` rule.
    UseRange body = countSequenceUses(op.call_op.variables + 1,
                                      op.call_op.num_vars - 1, names, st);
    return test + altUses(body, UseRange{});
}

/**
 * @brief Uses within a `guard`, when its handlers do not mention the binding.
 *
 * If a handler DOES mention it, the form is undecidable: an exception can be
 * raised at any point in the body, including after the body already consumed
 * the resource, so the handler's use is a second one on some paths and the
 * first on others. Refusing to rule is the honest answer; charging
 * `body + handler` would reject the perfectly ordinary
 * `(guard (e (#t (release q))) (h q))` and charging `max` would miss a clone.
 */
static UseRange countGuardUses(const eshkol_operations_t& op,
                          const LinearAliasSet& names, LinearWalkState& st) {
    LinearAliasSet handler_names = names;
    if (op.guard_op.var_name) handler_names.erase(op.guard_op.var_name);

    UseRange handler_uses;
    for (uint64_t i = 0; i < op.guard_op.num_clauses && st.decidable; ++i) {
        const eshkol_ast_t* clause = &op.guard_op.clauses[i];
        if (clause->type != ESHKOL_OP || clause->operation.op != ESHKOL_CALL_OP) {
            giveUp(st, "a malformed guard clause");
            return {};
        }
        if (!clauseIsElse(clause)) {
            handler_uses += countLinearUses(clause->operation.call_op.func,
                                            handler_names, st);
        }
        handler_uses += countClauseBody(clause->operation, handler_names, st);
    }
    if (!st.decidable) return {};
    if (handler_uses.hi > 0) {
        giveUp(st, "a guard handler that may run after a partial body");
        return {};
    }
    return countSequenceUses(op.guard_op.body, op.guard_op.num_body_exprs, names, st);
}

/** Uses within a `match`: expr + the worst clause ladder, patterns shadowing. */
static UseRange countMatchUses(const eshkol_operations_t& op,
                          const LinearAliasSet& names, LinearWalkState& st) {
    UseRange key = countLinearUses(op.match_op.expr, names, st);
    std::vector<UseRange> tests, bodies;
    for (uint64_t i = 0; i < op.match_op.num_clauses && st.decidable; ++i) {
        const eshkol_match_clause_t& clause = op.match_op.clauses[i];
        std::set<std::string> bound;
        collectPatternBindings(clause.pattern, bound);
        LinearAliasSet inner = names;
        for (const auto& b : bound) inner.erase(b);

        UseRange test = countPatternUses(clause.pattern, names, st);
        if (clause.guard) test += countLinearUses(clause.guard, inner, st);
        tests.push_back(test);
        bodies.push_back(clause.body ? countLinearUses(clause.body, inner, st) : UseRange{});
    }
    if (!st.decidable) return {};
    return key + ladderWorstCase(tests, bodies);
}

/**
 * @brief Uses within a `do` loop.
 *
 * Layout (see codegenDo): call_op.func is CONS(bindings, CONS(test, results)),
 * and call_op.variables[] is the body. The init expressions run ONCE, in the
 * enclosing scope; the test, the steps and the body run an unknown number of
 * times; the results run once, after the loop.
 */
static UseRange countDoUses(const eshkol_operations_t& op,
                       const LinearAliasSet& names, LinearWalkState& st) {
    const eshkol_ast_t* main_cons = op.call_op.func;
    if (!main_cons || main_cons->type != ESHKOL_CONS) {
        giveUp(st, "a malformed do");
        return {};
    }
    const eshkol_ast_t* bindings = main_cons->cons_cell.car;
    const eshkol_ast_t* test_clause = main_cons->cons_cell.cdr;
    if (!test_clause || test_clause->type != ESHKOL_CONS) {
        giveUp(st, "a malformed do");
        return {};
    }

    LinearAliasSet inner = names;
    UseRange once;                      // uses that happen exactly once
    UseRange loop_carried;              // uses inside the repeated region
    std::vector<const eshkol_ast_t*> steps;

    if (bindings && bindings->type == ESHKOL_OP &&
        bindings->operation.op == ESHKOL_CALL_OP) {
        for (uint64_t i = 0; i < bindings->operation.call_op.num_vars && st.decidable; ++i) {
            const eshkol_ast_t* b = &bindings->operation.call_op.variables[i];
            if (b->type != ESHKOL_CONS) continue;
            const eshkol_ast_t* var = b->cons_cell.car;
            const eshkol_ast_t* rest = b->cons_cell.cdr;
            if (!rest || rest->type != ESHKOL_CONS) continue;
            const eshkol_ast_t* init = rest->cons_cell.car;
            if (isBareRefTo(init, names)) {
                // The resource is carried INTO the loop under the loop
                // variable's name, where it may be read once per iteration.
                giveUp(st, "a do binding aliased from a linear value");
                return {};
            }
            once += countLinearUses(init, names, st);
            steps.push_back(rest->cons_cell.cdr);
            if (var && var->type == ESHKOL_VAR && var->variable.id) {
                inner.erase(var->variable.id);
            }
        }
    }
    if (!st.decidable) return {};

    loop_carried += countLinearUses(test_clause->cons_cell.car, inner, st);
    for (const eshkol_ast_t* s : steps) {
        loop_carried += countLinearUses(s, inner, st);
    }
    loop_carried += countSequenceUses(op.call_op.variables, op.call_op.num_vars,
                                      inner, st);
    if (!st.decidable) return {};
    if (loop_carried.hi > 0) {
        giveUp(st, "a do loop body that may run any number of times");
        return {};
    }

    // The result expressions run exactly once, after the loop exits.
    const eshkol_ast_t* results = test_clause->cons_cell.cdr;
    if (results && results->type == ESHKOL_OP &&
        results->operation.op == ESHKOL_CALL_OP) {
        once += countSequenceUses(results->operation.call_op.variables,
                                  results->operation.call_op.num_vars, inner, st);
    }
    return once;
}

/**
 * @brief Uses within a `let`-family form, honouring aliasing and shadowing.
 *
 * A named `let` is a loop: its body runs any number of times, so a use inside
 * it is not a single-path quantity and the form is reported undecidable
 * (BI-2). A loop whose body does NOT mention the binding contributes nothing
 * whatever its trip count, and that case stays decidable so the uses around
 * the loop are still enforced.
 */
static UseRange countLetUses(const eshkol_operations_t& op,
                        const LinearAliasSet& names, LinearWalkState& st) {
    const auto& let = op.let_op;

    if (let.name) {
        LinearAliasSet inner = names;
        UseRange total;
        for (uint64_t i = 0; i < let.num_bindings && st.decidable; ++i) {
            const eshkol_ast_t& binding = let.bindings[i];
            if (binding.type != ESHKOL_CONS) {
                giveUp(st, "a malformed named let binding");
                return {};
            }
            const eshkol_ast_t* value = binding.cons_cell.cdr;
            if (isBareRefTo(value, names)) {
                // Handing the resource to a loop parameter that is enforced
                // as a linear binder of its own is one use: from here the
                // loop owns it. Any other loop parameter would read it once
                // per iteration, which this walk cannot count.
                bool enforced = false;
                if (st.enforced_loops) {
                    auto it = st.enforced_loops->find(static_cast<const void*>(&op));
                    enforced = it != st.enforced_loops->end() && it->second.count(i) > 0;
                }
                if (!enforced) {
                    giveUp(st, "a named let binding aliased from a linear value");
                    return {};
                }
                total += UseRange{1, 1};
                const eshkol_ast_t* var = binding.cons_cell.car;
                if (var && var->type == ESHKOL_VAR && var->variable.id) {
                    inner.erase(var->variable.id);
                }
                continue;
            }
            total += countLinearUses(value, names, st);
            const eshkol_ast_t* var = binding.cons_cell.car;
            if (var && var->type == ESHKOL_VAR && var->variable.id) {
                inner.erase(var->variable.id);
            }
        }
        if (!st.decidable) return {};
        inner.erase(let.name);
        if (inner.empty()) return total;
        UseRange loop_carried = countLinearUses(let.body, inner, st);
        if (!st.decidable) return {};
        if (loop_carried.hi > 0) {
            giveUp(st, "a named let loop body that may run any number of times");
            return {};
        }
        return total;
    }

    LinearAliasSet inner = names;
    UseRange total;
    for (uint64_t i = 0; i < let.num_bindings && st.decidable; ++i) {
        const eshkol_ast_t& binding = let.bindings[i];
        if (binding.type != ESHKOL_CONS) {
            giveUp(st, "let binding");
            return {};
        }
        const eshkol_ast_t* value = binding.cons_cell.cdr;
        // An alias binds the SAME resource under a new name: charge no use for
        // the reference itself and track the new name instead. Anything else is
        // an ordinary sub-expression whose uses are charged normally.
        bool is_alias = isBareRefTo(value, inner);
        if (!is_alias) {
            total += countLinearUses(value, inner, st);
        }
        const eshkol_ast_t* var = binding.cons_cell.car;
        if (var && var->type == ESHKOL_VAR && var->variable.id) {
            if (is_alias) {
                inner.insert(var->variable.id);
            } else {
                inner.erase(var->variable.id);   // shadows the tracked name
            }
        }
    }
    if (!st.decidable) return {};
    if (inner.empty()) return total;      // every tracked name was shadowed
    return total + countLinearUses(let.body, inner, st);
}

/**
 * @brief Uses within an immediately applied lambda: `((lambda (a …) body) q …)`.
 *
 * This form IS a `let`, and it must alias like one. Treating it as an ordinary
 * call charged the argument as one use and then walked the lambda body with the
 * parameter erased, so a clone through the parameter was invisible — the
 * alias-laundering hole #471 pinned as an intentional accept (BI-3).
 */
static UseRange countAppliedLambdaUses(const eshkol_operations_t& op,
                                  const LinearAliasSet& names,
                                  LinearWalkState& st) {
    const eshkol_operations_t& lam = op.call_op.func->operation;
    LinearAliasSet inner = names;
    UseRange total;

    for (uint64_t i = 0; i < op.call_op.num_vars && st.decidable; ++i) {
        const eshkol_ast_t* arg = &op.call_op.variables[i];
        const char* param = nullptr;
        if (i < lam.lambda_op.num_params) {
            const eshkol_ast_t& p = lam.lambda_op.parameters[i];
            if (p.type == ESHKOL_VAR && p.variable.id) param = p.variable.id;
        }
        if (param && isBareRefTo(arg, names)) {
            inner.insert(param);          // an alias: the argument is not a use
        } else {
            total += countLinearUses(arg, names, st);
            if (param) inner.erase(param);
        }
    }
    if (!st.decidable) return {};

    for (uint64_t i = op.call_op.num_vars; i < lam.lambda_op.num_params; ++i) {
        const eshkol_ast_t& p = lam.lambda_op.parameters[i];
        if (p.type == ESHKOL_VAR && p.variable.id) inner.erase(p.variable.id);
    }
    if (lam.lambda_op.rest_param) inner.erase(lam.lambda_op.rest_param);
    if (inner.empty()) return total;
    return total + countLinearUses(lam.lambda_op.body, inner, st);
}

static UseRange countLinearUses(const eshkol_ast_t* e,
                           const LinearAliasSet& names,
                           LinearWalkState& st) {
    if (!e || !st.decidable || names.empty()) return {};

    switch (e->type) {
        case ESHKOL_VAR:
            return (e->variable.id && names.count(e->variable.id) > 0) ? UseRange{1, 1} : UseRange{};
        case ESHKOL_UINT8:  case ESHKOL_UINT16: case ESHKOL_UINT32:
        case ESHKOL_UINT64: case ESHKOL_INT8:   case ESHKOL_INT16:
        case ESHKOL_INT32:  case ESHKOL_INT64:  case ESHKOL_DOUBLE:
        case ESHKOL_STRING: case ESHKOL_CHAR:   case ESHKOL_BOOL:
        case ESHKOL_NULL:   case ESHKOL_BIGNUM_LITERAL:
        case ESHKOL_SYMBOL: case ESHKOL_UNTYPED:
            return {};   // a literal cannot mention a binding
        case ESHKOL_CONS:
            return countLinearUses(e->cons_cell.car, names, st) +
                   countLinearUses(e->cons_cell.cdr, names, st);
        case ESHKOL_OP:
            break;
        default:
            giveUp(st, "unrecognised AST node");
            return {};
    }

    const auto& op = e->operation;
    switch (op.op) {
        case ESHKOL_SEQUENCE_OP:
            return countSequenceUses(op.sequence_op.expressions,
                                     op.sequence_op.num_expressions, names, st);

        case ESHKOL_AND_OP:
        case ESHKOL_OR_OP: {
            // Short-circuit: every operand may run (the worst case `hi` sums
            // them all), but only the first one is certain to (`lo`).
            UseRange total;
            for (uint64_t i = 0; i < op.sequence_op.num_expressions && st.decidable; ++i) {
                UseRange u = countLinearUses(&op.sequence_op.expressions[i], names, st);
                total.hi += u.hi;
                if (i == 0) total.lo += u.lo;
            }
            return total;
        }

        case ESHKOL_VALUES_OP:
            return sumUses(op.values_op.expressions, op.values_op.num_values, names, st);

        case ESHKOL_LET_VALUES_OP:
        case ESHKOL_LET_STAR_VALUES_OP: {
            // Producers run once each, in order; each binding's formals shadow
            // a tracked name for what follows (sequential form) and for the
            // body (both forms).
            const auto& lv = op.let_values_op;
            const bool sequential = op.op == ESHKOL_LET_STAR_VALUES_OP;
            LinearAliasSet inner = names;
            UseRange total;
            for (uint64_t i = 0; i < lv.num_bindings && st.decidable; ++i) {
                total += countLinearUses(&lv.producers[i], sequential ? inner : names, st);
                for (uint64_t j = 0; lv.binding_vars && lv.binding_var_counts &&
                                     j < lv.binding_var_counts[i]; ++j) {
                    if (lv.binding_vars[i] && lv.binding_vars[i][j]) {
                        inner.erase(lv.binding_vars[i][j]);
                    }
                }
            }
            if (!st.decidable) return {};
            if (inner.empty() || !lv.body) return total;
            return total + countLinearUses(lv.body, inner, st);
        }

        case ESHKOL_IF_OP:
            return countIfUses(op, names, st);

        case ESHKOL_COND_OP:
            return countCondUses(op, names, st);

        case ESHKOL_CASE_OP:
            return countCaseUses(op, names, st);

        case ESHKOL_WHEN_OP:
        case ESHKOL_UNLESS_OP:
            return countWhenUnlessUses(op, names, st);

        case ESHKOL_DO_OP:
            return countDoUses(op, names, st);

        case ESHKOL_GUARD_OP:
            return countGuardUses(op, names, st);

        case ESHKOL_MATCH_OP:
            return countMatchUses(op, names, st);

        case ESHKOL_SET_OP:
            // A `set!` whose value is a bare reference is handled one level up,
            // by countSequenceUses(), which can keep tracking the moved
            // resource under the assigned name. Reaching here with one means
            // the assignment is NOT in a sequence this walk is following, so
            // the resource goes somewhere the walk cannot see.
            if (op.set_op.name && names.count(op.set_op.name) > 0) {
                giveUp(st, "a set! that overwrites a linear binding");
                return {};
            }
            if (isBareRefTo(op.set_op.value, names)) {
                giveUp(st, "a set! that moves a linear value out of the analysed scope");
                return {};
            }
            return countLinearUses(op.set_op.value, names, st);

        case ESHKOL_CALL_OP:
        case ESHKOL_ADD_OP:
        case ESHKOL_SUB_OP:
        case ESHKOL_MUL_OP:
        case ESHKOL_DIV_OP: {
            // The parser lowers `if` to a CALL of a builtin named "if" rather
            // than to ESHKOL_IF_OP (synthesizeApplication routes it back to
            // synthesizeIf on the same test). Summing its arguments the way an
            // ordinary call is summed charges BOTH branches, which reports
            // `(if b (h q) (z q))` — a qubit consumed exactly once on either
            // path — as a clone. That is precisely the correct quantum program
            // an over-strict rule must never reject (#320 item 2).
            if (op.call_op.func && op.call_op.func->type == ESHKOL_VAR &&
                op.call_op.func->variable.id &&
                std::strcmp(op.call_op.func->variable.id, "if") == 0 &&
                op.call_op.num_vars >= 2) {
                return countIfUses(op, names, st);
            }
            // `((lambda (a) …) q)` is a let, and aliases like one (BI-3).
            if (op.call_op.func && op.call_op.func->type == ESHKOL_OP &&
                op.call_op.func->operation.op == ESHKOL_LAMBDA_OP) {
                return countAppliedLambdaUses(op, names, st);
            }
            // Handing a bare reference to a container erases the linear type
            // (BI-3). Recorded, not counted: the use count still has to run
            // first so `(cons q q)` reads as the clone it is.
            if (op.call_op.func && op.call_op.func->type == ESHKOL_VAR &&
                op.call_op.func->variable.id &&
                isUntypedContainerForm(op.call_op.func->variable.id)) {
                for (uint64_t i = 0; i < op.call_op.num_vars; ++i) {
                    if (isBareRefTo(&op.call_op.variables[i], names)) {
                        st.escaped_into = op.call_op.func->variable.id;
                        break;
                    }
                }
            }
            UseRange total = countLinearUses(op.call_op.func, names, st);
            total += sumUses(op.call_op.variables, op.call_op.num_vars, names, st);
            return total;
        }

        case ESHKOL_LET_OP:
        case ESHKOL_LET_STAR_OP:
        case ESHKOL_LETREC_OP:
        case ESHKOL_LETREC_STAR_OP:
            return countLetUses(op, names, st);

        case ESHKOL_LAMBDA_OP: {
            LinearAliasSet inner = names;
            for (uint64_t i = 0; i < op.lambda_op.num_params; ++i) {
                const eshkol_ast_t& p = op.lambda_op.parameters[i];
                if (p.type == ESHKOL_VAR && p.variable.id) inner.erase(p.variable.id);
            }
            if (op.lambda_op.rest_param) inner.erase(op.lambda_op.rest_param);
            if (inner.empty()) return {};
            return countLinearUses(op.lambda_op.body, inner, st);
        }

        case ESHKOL_DEFINE_OP: {
            LinearAliasSet inner = names;
            inner.erase(op.define_op.name ? op.define_op.name : "");
            for (uint64_t i = 0; i < op.define_op.num_params; ++i) {
                const eshkol_ast_t& p = op.define_op.parameters[i];
                if (p.type == ESHKOL_VAR && p.variable.id) inner.erase(p.variable.id);
            }
            if (op.define_op.rest_param) inner.erase(op.define_op.rest_param);
            if (inner.empty()) return {};
            return countLinearUses(op.define_op.value, inner, st);
        }

        case ESHKOL_THE_OP:
            // The ascription is erased at runtime; the wrapped expression runs
            // verbatim, so its uses are the form's uses.
            return countLinearUses(op.the_op.expr, names, st);

        case ESHKOL_HOTT_OP:
            // Kernel syntax mentions no program variables.
            return {};

        case ESHKOL_QUOTE_OP:
            return {};   // quoted data is never evaluated

        default:
            // call/cc, dynamic-wind, let-values, the region/ownership forms and
            // everything else: an op-specific union layout this walk does not
            // model. Refusing to guess is the whole point — see the header
            // comment. The caller downgrades to a warning and says so.
            giveUp(st, "a control-flow or special form outside the decidable fragment");
            return {};
    }
}

}  // namespace

/**
 * @brief Count worst-case uses of the linear binding @p name within @p body.
 *
 * See the block comment above for the decidable fragment and the accounting
 * rules. When the returned verdict is not `decidable`, its `uses` field carries
 * no information and no linearity conclusion may be drawn from it.
 */
TypeChecker::LinearUseAnalysis
TypeChecker::analyzeLinearUses(const eshkol_ast_t* body,
                               const std::string& name) const {
    LinearUseAnalysis result;
    if (!body) {
        // No body to walk: an `extern`/`is_external` define takes its
        // implementation from a linked object, so nothing here can say how its
        // parameters are used. Zero uses would read as a discard and reject a
        // perfectly good declaration.
        result.decidable = false;
        result.blocker = "no body (external declaration)";
        return result;
    }
    LinearAliasSet names{name};
    LinearWalkState st;
    st.enforced_loops = &enforced_loop_params_;
    UseRange range = countLinearUses(body, names, st);
    result.uses = range.hi;
    result.min_uses = range.lo;
    result.decidable = st.decidable;
    result.blocker = st.blocker;
    result.escaped_into = st.escaped_into;
    if (!result.decidable) result.uses = result.min_uses = 0;
    return result;
}

/**
 * @brief As analyzeLinearUses(), over a region of expressions run in sequence.
 *
 * A `let` binding is NOT consumed only in the body. The values of every later
 * binding in the same form are evaluated in its scope too, and that is exactly
 * where a chained alias consumes it: in `(let* ((a q) (b a)) (h b))` the sole
 * use of `a` is the value of `b`. Analysing the body alone counted zero and
 * rejected that correct program as a discard.
 */
TypeChecker::LinearUseAnalysis
TypeChecker::analyzeLinearUses(const std::vector<const eshkol_ast_t*>& region,
                               const std::string& name) const {
    LinearUseAnalysis result;
    LinearAliasSet names{name};
    LinearWalkState st;
    st.enforced_loops = &enforced_loop_params_;
    UseRange total;
    for (const eshkol_ast_t* e : region) {
        if (!st.decidable) break;
        total += countLinearUses(e, names, st);
    }
    result.decidable = st.decidable;
    result.blocker = st.blocker;
    result.escaped_into = st.escaped_into;
    result.uses = result.decidable ? total.hi : 0;
    result.min_uses = result.decidable ? total.lo : 0;
    return result;
}

/**
 * @brief Enforce use-exactly-once for each of @p linear_names over @p body.
 *
 * Reports at @p site (the `define`/`lambda`/`let` form) so the diagnostic
 * points at the binder that made the promise. Two uses is a clone — the
 * no-cloning violation the `Qubit` type exists to reject — and zero uses is a
 * discard; both are fatal. A body outside the decidable fragment yields a
 * warning that NAMES the form which stopped the analysis, because the honest
 * report of an unenforced shape is "not checked here", not silence and not a
 * guess.
 */
void TypeChecker::enforceLinearBindings(const std::vector<std::string>& linear_names,
                                        const eshkol_ast_t* body,
                                        const eshkol_ast_t* site,
                                        bool strict) {
    for (const auto& name : linear_names) {
        reportLinearVerdict(name, analyzeLinearUses(body, name), site, strict);
    }
}

/**
 * @brief As enforceLinearBindings(), but each name carries its own scope region.
 */
void TypeChecker::enforceLinearRegions(
    const std::vector<std::pair<std::string, std::vector<const eshkol_ast_t*>>>& regions,
    const eshkol_ast_t* site,
    bool strict) {
    for (const auto& entry : regions) {
        reportLinearVerdict(entry.first, analyzeLinearUses(entry.second, entry.first), site,
                            strict);
    }
}

/** Turn one analysis verdict into the right diagnostic (or none). */
void TypeChecker::reportLinearVerdict(const std::string& name,
                                      const LinearUseAnalysis& verdict,
                                      const eshkol_ast_t* site,
                                      bool strict) {
    if (!verdict.decidable && strict) {
        // A strict-linear binding (a session endpoint, a one-shot closure)
        // carries a protocol obligation the program asked the compiler to
        // prove; a body the analysis cannot read does not discharge it.
        reportLinearViolation("linear variable '" + name +
                              "' is used inside " + verdict.blocker +
                              ", where exactly-once use cannot be established", site);
        return;
    }
    if (!verdict.decidable) {
        // NOT routed through reportTypeIssue(): this says something about the
        // CHECKER's reach, not about the program, so it must never be counted
        // as a type error — under `--strict-types` that would reject
        // `(cond (b (h q)) (else (z q)))`, a correct single-use quantum
        // program, purely because the analysis does not model `cond` yet. It is
        // printed anyway so the boundary of the no-cloning guarantee is visible
        // in the build log and not only in the documentation.
        if (!unsafe_mode_) {
            std::string loc = "linear variable '" + name +
                              "' is not statically decidable here (body contains " +
                              verdict.blocker + "); use-exactly-once is NOT enforced for it";
            appendLocation(loc, site);
            emitDiagnostic("[WARN] Linearity not enforced: " + loc);
        }
        return;
    }
    if (verdict.uses > 1) {
        reportLinearViolation("linear variable '" + name +
                              "' was consumed more than once", site);
    } else if (verdict.uses == 0) {
        reportLinearViolation("linear variable '" + name +
                              "' was not consumed", site);
    } else if (strict && verdict.min_uses == 0) {
        reportLinearViolation("linear variable '" + name +
                              "' is not consumed on every path", site);
    } else if (verdict.escaped_into) {
        // Exactly one static use, but that use handed the resource to a
        // container whose type carries no linearity. The container can be read
        // any number of times and this name-keyed analysis cannot follow it, so
        // "used once" would be an unearned pass. Ordered AFTER the count so a
        // genuine double use — `(cons q q)` — keeps its clone diagnosis.
        reportLinearViolation("linear variable '" + name +
                              "' escapes into an untyped container ('" +
                              verdict.escaped_into +
                              "'), where use-exactly-once cannot be enforced",
                              site);
    }
}

/**
 * @brief True if @p type is linear (must be used exactly once): the no-cloning constraint.
 *
 * Checks both @p type's own TYPE_FLAG_LINEAR bit and, as a fallback, the
 * flags on the type's registered TypeNode in the environment
 * (TypeEnvironment::getTypeNode()), in case the flag was set at
 * registration time rather than on this particular TypeId instance.
 */
bool TypeChecker::isLinearType(TypeId type) const {
    // Check if the type has the LINEAR flag set
    if (type.flags & TYPE_FLAG_LINEAR) {
        return true;
    }

    // Also check the TypeNode in the environment
    const TypeNode* node = env_.getTypeNode(type);
    if (node && (node->id.flags & TYPE_FLAG_LINEAR)) {
        return true;
    }

    return false;
}

/**
 * @brief Check linear variable usage across the current context, recording
 * an error for every violation found.
 *
 * Reports (via addError()) one error per linear variable in
 * Context::getUnusedLinear() (never used) and one per variable in
 * Context::getOverusedLinear() (used more than once). Does not itself
 * return a result — callers inspect errors() afterward.
 */
void TypeChecker::checkLinearUsage() {
    // Check for unused linear variables
    auto unused = ctx_.getUnusedLinear();
    for (const auto& name : unused) {
        addError("Linear variable '" + name + "' was never used (must be used exactly once)");
    }

    // Check for overused linear variables
    auto overused = ctx_.getOverusedLinear();
    for (const auto& name : overused) {
        addError("Linear variable '" + name + "' was used more than once (must be used exactly once)");
    }
}

/**
 * @brief Verify a single use-site of variable @p name, enforcing linear no-cloning.
 *
 * If @p name is not tracked as linear, this is just a normal variable
 * lookup. If it is linear, checks whether it was already used
 * (Context::isLinearUsed()): in isUnsafe() mode, a repeat use is tolerated
 * (still recorded via Context::useLinear() for tracking) and its type
 * returned; otherwise a repeat use is an error. On a fresh (first) use,
 * marks it used and returns its type.
 * @return The variable's type on success; an error if @p name is unbound,
 * or if it is linear and already used outside unsafe mode.
 */
TypeCheckResult TypeChecker::checkLinearVariable(const std::string& name) {
    // Check if this is a linear variable
    if (!ctx_.isLinear(name)) {
        // Not a linear variable, no special checking needed
        auto type = ctx_.lookup(name);
        if (type) {
            return TypeCheckResult::ok(*type);
        }
        // The default-port parameters are runtime-provided procedures rather
        // than lexical definitions.  Treat their bare references as values so
        // parser lowering can preserve `parameterize` compatibility bindings.
        if (name == "current-input-port" || name == "current-output-port" ||
            name == "current-error-port") {
            return TypeCheckResult::ok(BuiltinTypes::Value);
        }
        return TypeCheckResult::error("Undefined variable: " + name);
    }

    // It's a linear variable - check if it was already used
    if (ctx_.isLinearUsed(name)) {
        // In unsafe context, allow multiple uses
        if (isUnsafe()) {
            // Mark as used anyway for tracking
            ctx_.useLinear(name);
            auto type = ctx_.lookup(name);
            if (type) {
                return TypeCheckResult::ok(*type);
            }
        }
        return TypeCheckResult::error("Linear variable '" + name + "' was already used (cannot use more than once)");
    }

    // Mark as used
    ctx_.useLinear(name);

    // Return the type
    auto type = ctx_.lookup(name);
    if (type) {
        return TypeCheckResult::ok(*type);
    }
    return TypeCheckResult::error("Undefined linear variable: " + name);
}

/**
 * @brief Check that all linear @p bindings introduced by a let scope were consumed exactly once.
 *
 * Intended to be called at the end of a let scope's lifetime. In isUnsafe()
 * mode, all checks are skipped and success is returned unconditionally.
 * Otherwise, filters @p bindings down to those tracked as linear
 * (Context::isLinear()) and collects any that were never used
 * (Context::isLinearUsed() false); overuse is not re-checked here since
 * checkLinearVariable() already reports it at the use site. If any bindings
 * are unused, records and returns a single combined error listing all of
 * their names.
 * @return TypeCheckResult::ok(BuiltinTypes::Null) if unsafe or all linear
 * bindings were used; otherwise an error naming the unconsumed bindings.
 */
TypeCheckResult TypeChecker::checkLinearLet(const std::vector<std::string>& bindings) {
    // Check that all linear bindings were consumed exactly once
    // This is called at the end of a let scope

    // In unsafe context, skip these checks
    if (isUnsafe()) {
        return TypeCheckResult::ok(BuiltinTypes::Null);
    }

    std::vector<std::string> unused;
    std::vector<std::string> overused;

    for (const auto& name : bindings) {
        if (!ctx_.isLinear(name)) {
            continue;  // Only check linear variables
        }

        if (!ctx_.isLinearUsed(name)) {
            unused.push_back(name);
        }
        // Note: overuse is checked in checkLinearVariable
    }

    // Report unused linear variables
    if (!unused.empty()) {
        std::ostringstream ss;
        ss << "Linear variable(s) not consumed: ";
        bool first = true;
        for (const auto& name : unused) {
            if (!first) ss << ", ";
            ss << "'" << name << "'";
            first = false;
        }
        ss << " (linear types must be used exactly once)";
        addError(ss.str());
        return TypeCheckResult::error(ss.str());
    }

    return TypeCheckResult::ok(BuiltinTypes::Null);
}

// ============================================================================
// Unsafe Context (Phase 6.4)
// ============================================================================

/**
 * @brief Enter an unsafe block: relax linear/borrow restrictions for its duration.
 *
 * Delegates to UnsafeContext::enterUnsafe(), incrementing the nesting depth.
 */
void TypeChecker::enterUnsafe() {
    unsafe_.enterUnsafe();
}

/**
 * @brief Exit the innermost unsafe block, restoring the previous safety level.
 *
 * Delegates to UnsafeContext::exitUnsafe(), decrementing the nesting depth.
 */
void TypeChecker::exitUnsafe() {
    unsafe_.exitUnsafe();
}

/**
 * @brief True if the checker is currently inside one or more nested unsafe blocks.
 */
bool TypeChecker::isUnsafe() const {
    return unsafe_.isUnsafe();
}

// ============================================================================
// Program-Level Type Checking
// ============================================================================

// ============================================================================
// BIDIRECTIONAL CHECKING AND DEPENDENT TYPES (ADR-0042)
// ============================================================================
//
// The checking judgment is synthesis followed by the tail rule: synthesis
// records every node's precise type (record()), and a check against an
// expected type judges each tail of the expression -- each branch, the last
// expression of each body -- at that precise type (judgeTails()). The AST
// keeps the erased codegen representation, and checking passes that bind
// variables at types synthesis did not see (a lambda checked against an
// expected signature) leave the AST untouched, so checking never changes
// the code that is generated.
//
// Dependent types are core terms (type_term.h). Annotations that use the
// dependent language are resolved by resolveTerm(): Pi and Sigma telescopes,
// universes, family applications (a define-type family is expanded with its
// arguments, delta and beta), and index terms over stable program variables.
// A failed obligation of that fragment is reported by reportObligation(),
// which is fatal in every mode except --unsafe.

TypeCheckResult TypeChecker::record(eshkol_ast_t* expr, TypeCheckResult result) {
    if (result.success && expr) {
        precise_types_[expr] = result.inferred_type;
        if (ast_write_suppressed_ == 0) return storeAndReturn(expr, result, &env_);
    }
    return result;
}

TypeId TypeChecker::preciseTypeOf(const eshkol_ast_t* expr) const {
    auto it = precise_types_.find(expr);
    if (it != precise_types_.end()) return it->second;
    return BuiltinTypes::Value;
}

bool TypeChecker::involvesDependentType(TypeId t) const {
    if (env_.isTermType(t)) return true;
    if (const PiType* pi = env_.getFunctionType(t)) {
        for (const auto& param : pi->params) {
            if (env_.isTermType(param.type)) return true;
        }
        return env_.isTermType(pi->return_type);
    }
    if (auto elems = env_.getPairElementTypes(t)) {
        return env_.isTermType(elems->first) || env_.isTermType(elems->second);
    }
    return false;
}

bool TypeChecker::flowAccepted(TypeId actual, TypeId expected, const CheckSite& site) const {
    TypeRelation rel(env_);
    if (site.cast) return rel.castable(actual, expected);
    if (rel.isConsistentSubtype(actual, expected)) return true;
    // Arguments: R7RS numbers convert, so a numeric value may fill any
    // numeric slot (the rule synthesizeApplicationTask() applies to calls).
    return site.numeric && isNumericType(env_, expected) && isNumericType(env_, actual);
}

bool TypeChecker::isDependentFailure(TypeId actual, TypeId expected, const CheckSite& site) const {
    // A failure is an obligation of the dependent fragment when the erased
    // types would flow and only the dependent part (an index, a universe)
    // does not. A vector where a number is expected is a nominal mismatch,
    // whatever its length.
    if (!involvesDependentType(expected) && !involvesDependentType(actual)) return false;
    return flowAccepted(env_.erase(actual), env_.erase(expected), site);
}

void TypeChecker::reportFlowFailure(const eshkol_ast_t* node, const std::string& label,
                                    TypeId expected, TypeId actual, const CheckSite& site) {
    // Against a nominal expected type the found type is spelled as its
    // erasure, the type the nominal judgment compares.
    const TypeId shown = involvesDependentType(expected) ? actual : env_.erase(actual);
    const std::string msg = label + ": expected " + env_.getTypeName(expected) + ", got " +
                            env_.getTypeName(shown);
    if (isDependentFailure(actual, expected, site)) {
        reportObligation(msg, node);
    } else {
        reportTypeIssue(msg, node);
    }
}

namespace {

/** The callee name of a call, or empty. */
std::string calleeName(const eshkol_ast_t* e) {
    if (!e || e->type != ESHKOL_OP || e->operation.op != ESHKOL_CALL_OP) return {};
    const eshkol_ast_t* f = e->operation.call_op.func;
    if (!f || f->type != ESHKOL_VAR || !f->variable.id) return {};
    return eshkol_syntax_source_text(f->variable.id);
}

}  // namespace

size_t TypeChecker::judgeTails(const eshkol_ast_t* expr, TypeId expected, const CheckSite& site) {
    if (!expr || !expected.isValid() || expected == BuiltinTypes::Value) return 0;
    if (expr->type == ESHKOL_OP) {
        const auto& op = expr->operation;
        const std::string callee = calleeName(expr);
        if ((op.op == ESHKOL_IF_OP || callee == "if") && op.call_op.num_vars >= 2) {
            size_t n = judgeTails(&op.call_op.variables[1], expected, site);
            if (op.call_op.num_vars >= 3) n += judgeTails(&op.call_op.variables[2], expected, site);
            return n;
        }
        if (callee == "begin" && op.call_op.num_vars > 0) {
            return judgeTails(&op.call_op.variables[op.call_op.num_vars - 1], expected, site);
        }
        switch (op.op) {
            case ESHKOL_SEQUENCE_OP:
                if (op.sequence_op.num_expressions > 0 && op.sequence_op.expressions) {
                    return judgeTails(&op.sequence_op.expressions[op.sequence_op.num_expressions - 1],
                                      expected, site);
                }
                return 0;
            case ESHKOL_LET_OP:
            case ESHKOL_LET_STAR_OP:
            case ESHKOL_LETREC_OP:
            case ESHKOL_LETREC_STAR_OP:
                if (!op.let_op.name) return judgeTails(op.let_op.body, expected, site);
                break;
            case ESHKOL_COND_OP: {
                size_t n = 0;
                for (uint64_t i = 0; i < op.call_op.num_vars; ++i) {
                    const eshkol_ast_t* clause = &op.call_op.variables[i];
                    if (clause->type != ESHKOL_OP || clause->operation.op != ESHKOL_CALL_OP) continue;
                    const auto& cl = clause->operation.call_op;
                    if (cl.num_vars == 0 || isArrowBody(cl.variables, cl.num_vars)) continue;
                    n += judgeTails(&cl.variables[cl.num_vars - 1], expected, site);
                }
                return n;
            }
            case ESHKOL_CASE_OP: {
                size_t n = 0;
                for (uint64_t i = 0; i < op.call_op.num_vars; ++i) {
                    const eshkol_ast_t* clause = &op.call_op.variables[i];
                    if (clause->type != ESHKOL_CONS || !clause->cons_cell.cdr) continue;
                    const eshkol_ast_t* body = clause->cons_cell.cdr;
                    if (body->type == ESHKOL_OP && body->operation.op == ESHKOL_CALL_OP) {
                        const auto& b = body->operation.call_op;
                        if (b.num_vars == 0 || isArrowBody(b.variables, b.num_vars)) continue;
                        n += judgeTails(&b.variables[b.num_vars - 1], expected, site);
                    }
                }
                return n;
            }
            case ESHKOL_WHEN_OP:
            case ESHKOL_UNLESS_OP:
                if (op.call_op.num_vars >= 2) {
                    return judgeTails(&op.call_op.variables[op.call_op.num_vars - 1], expected, site);
                }
                return 0;
            default:
                break;
        }
    }
    return judgeLeaf(expr, expected, site);
}

size_t TypeChecker::judgeLeaf(const eshkol_ast_t* leaf, TypeId expected, const CheckSite& site) {
    TermStore& terms = env_.terms();
    const std::string callee = calleeName(leaf);
    if (env_.isTermType(expected) && !callee.empty()) {
        const TermNode want = terms.node(terms.normalize(env_.termOf(expected)));
        const auto& call = leaf->operation.call_op;
        // A vector literal against a length-indexed vector: the length is an
        // obligation, each element is checked against the element type.
        if (want.kind == TermKind::App && want.name == "vector" && want.args.size() == 2 &&
            callee == "vector") {
            size_t n = 0;
            const TermEq length = terms.definitionallyEqual(
                terms.intLit(static_cast<int64_t>(call.num_vars)), want.args[1]);
            if (length == TermEq::Unequal) {
                reportObligation(site.label + ": expected " + env_.getTypeName(expected) +
                                     ", got a vector of " + std::to_string(call.num_vars) +
                                     " element" + (call.num_vars == 1 ? "" : "s"),
                                 leaf);
                ++n;
            }
            const TypeId element = env_.typeFromTerm(want.args[0]);
            for (uint64_t i = 0; i < call.num_vars; ++i) {
                CheckSite element_site = site;
                element_site.label = "element " + std::to_string(i + 1) + " of " + site.label;
                n += judgeTails(&call.variables[i], element, element_site);
            }
            return n;
        }
        // A pair against a dependent pair: the second component is checked
        // at the type its first component's value selects.
        if (want.kind == TermKind::Sigma && callee == "cons" && call.num_vars == 2) {
            CheckSite first_site = site;
            first_site.label = "first component of " + site.label;
            size_t n = judgeTails(&call.variables[0], env_.typeFromTerm(want.args[0]), first_site);
            TermRef second = want.args[1];
            CheckSite second_site = site;
            second_site.label = "second component of " + site.label;
            if (terms.mentionsBound(second, 0)) {
                auto value = indexTermOf(&call.variables[0]);
                if (!value) {
                    // The first component is not a stable term: what the
                    // second must be is not known statically.
                    return n + judgeTails(&call.variables[1], env_.eraseTerm(second), second_site);
                }
                second = terms.instantiate(second, {*value});
            } else {
                second = terms.instantiate(second, {terms.intLit(0)});
            }
            return n + judgeTails(&call.variables[1], env_.typeFromTerm(second), second_site);
        }
    }
    const TypeId actual = preciseTypeOf(leaf);
    if (flowAccepted(actual, expected, site)) return 0;
    reportFlowFailure(leaf, site.label, expected, actual, site);
    return 1;
}

ContinuationTask<TypeCheckResult> TypeChecker::checkLambdaAgainst(eshkol_ast_t* expr,
                                                                  TypeId expected,
                                                                  const CheckSite& site) {
    if (!expr || expr->type != ESHKOL_OP || expr->operation.op != ESHKOL_LAMBDA_OP) {
        co_return TypeCheckResult::ok(expected);
    }
    const auto& lambda = expr->operation.lambda_op;
    co_return (co_await checkAbstractionAgainst(lambda.parameters, lambda.num_params,
                                                lambda.param_types, lambda.body, expected,
                                                site, "the lambda"));
}

ContinuationTask<TypeCheckResult> TypeChecker::checkDefineAgainst(eshkol_ast_t* expr,
                                                                  TypeId expected,
                                                                  const CheckSite& site) {
    const auto& def = expr->operation.define_op;
    if (!def.is_function || !def.value) co_return TypeCheckResult::ok(expected);
    co_return (co_await checkAbstractionAgainst(def.parameters, def.num_params, def.param_types,
                                                def.value, expected, site,
                                                "'" + eshkol_syntax_source_text(def.name) + "'"));
}

ContinuationTask<TypeCheckResult> TypeChecker::checkAbstractionAgainst(
    const eshkol_ast_t* parameters, uint64_t num_params, hott_type_expr_t* const* annotations,
    eshkol_ast_t* body_expr, TypeId expected, const CheckSite& site, std::string what) {
    struct {
        const eshkol_ast_t* parameters;
        uint64_t num_params;
        hott_type_expr_t* const* param_types;
        eshkol_ast_t* body;
    } lambda{parameters, num_params, annotations, body_expr};
    TermStore& terms = env_.terms();

    // The expected parameter types and result, with the parameters' own
    // (rigid) terms substituted where the expected type is dependent.
    std::vector<TypeId> domains;
    std::vector<std::optional<TermRef>> param_terms;
    TypeId codomain = BuiltinTypes::Value;
    if (const PiType* pi = env_.getFunctionType(expected)) {
        if (pi->is_variadic || pi->params.size() != lambda.num_params) {
            co_return TypeCheckResult::ok(expected);
        }
        for (const auto& p : pi->params) domains.push_back(p.type);
        param_terms.assign(domains.size(), std::nullopt);
        codomain = pi->return_type;
    } else if (env_.isTermType(expected)) {
        TermRef t = terms.normalize(env_.termOf(expected));
        TermNode node = terms.node(t);
        if (node.kind == TermKind::Pi && (node.value & kPiImplicit)) {
            // Checking against an index-polymorphic type: its index
            // variables are rigid (any value) inside the lambda.
            std::vector<TermRef> rigid;
            for (size_t j = 0; j + 1 < node.args.size(); ++j) {
                const std::string hint = j < node.hints.size() ? node.hints[j] : "n";
                rigid.push_back(terms.freeVar(terms.freshStamp(), hint));
            }
            t = terms.normalize(terms.instantiate(node.args.back(), rigid));
            node = terms.node(t);
        }
        if (node.kind != TermKind::Pi || (node.value & kPiVariadic) ||
            node.args.size() - 1 != lambda.num_params) {
            co_return TypeCheckResult::ok(expected);
        }
        std::vector<TermRef> values;
        for (size_t i = 0; i + 1 < node.args.size(); ++i) {
            const TermRef dom = terms.instantiate(node.args[i], values);
            domains.push_back(env_.typeFromTerm(dom));
            const std::string name = lambda.parameters[i].variable.id
                                         ? lambda.parameters[i].variable.id : "x";
            const TermRef own = terms.freeVar(terms.freshStamp(), name);
            values.push_back(own);
            param_terms.push_back(own);
        }
        codomain = env_.typeFromTerm(terms.instantiate(node.args.back(), values));
    } else {
        co_return TypeCheckResult::ok(expected);
    }

    ++ast_write_suppressed_;
    ++dedupe_depth_;
    ctx_.pushScope();
    for (size_t i = 0; i < lambda.num_params; ++i) {
        if (!lambda.parameters[i].variable.id) continue;
        const std::string name = lambda.parameters[i].variable.id;
        // A written annotation stays the parameter's type: the expected
        // domain only supplies what the lambda left unsaid.
        TypeId type = domains[i];
        if (lambda.param_types && lambda.param_types[i]) type = resolveType(lambda.param_types[i]);
        ctx_.bind(name, type);
        if (param_terms[i]) ctx_.bindTerm(name, *param_terms[i]);
    }
    auto body = (co_await synthesizeTask(lambda.body));
    if (body.success && codomain != BuiltinTypes::Value) {
        CheckSite body_site = site;
        body_site.label = "result of " + what + " in " + site.label;
        body_site.numeric = false;
        judgeTails(lambda.body, codomain, body_site);
    }
    ctx_.popScope();
    --dedupe_depth_;
    --ast_write_suppressed_;
    co_return TypeCheckResult::ok(expected);
}

std::optional<TermRef> TypeChecker::indexTermOf(const eshkol_ast_t* expr) {
    if (!expr) return std::nullopt;
    TermStore& terms = env_.terms();
    switch (expr->type) {
        case ESHKOL_INT64:
            return terms.intLit(expr->int64_val);
        case ESHKOL_VAR: {
            if (!expr->variable.id) return std::nullopt;
            auto t = ctx_.lookupTerm(expr->variable.id);
            if (!t) return std::nullopt;
            const TermNode& n = terms.node(*t);
            if (n.kind == TermKind::Free && assigned_stamps_.count(static_cast<uint64_t>(n.value))) {
                return std::nullopt;
            }
            return t;
        }
        case ESHKOL_OP:
            break;
        default:
            return std::nullopt;
    }
    const auto& op = expr->operation;
    std::string head;
    switch (op.op) {
        case ESHKOL_ADD_OP: head = "+"; break;
        case ESHKOL_SUB_OP: head = "-"; break;
        case ESHKOL_MUL_OP: head = "*"; break;
        case ESHKOL_CALL_OP: head = calleeName(expr); break;
        default: return std::nullopt;
    }
    if (head.empty() || !op.call_op.variables) return std::nullopt;
    std::vector<TermRef> args;
    if (head == "+" || head == "-" || head == "*") {
        for (uint64_t i = 0; i < op.call_op.num_vars; ++i) {
            auto a = indexTermOf(&op.call_op.variables[i]);
            if (!a) return std::nullopt;
            args.push_back(*a);
        }
        if (args.empty()) return std::nullopt;
        return terms.normalize(terms.op(head, std::move(args)));
    }
    if ((head == "car" || head == "cdr") && op.call_op.num_vars == 1) {
        auto a = indexTermOf(&op.call_op.variables[0]);
        if (!a) return std::nullopt;
        return terms.op(head, {*a});
    }
    if (head == "vector-length" && op.call_op.num_vars == 1) {
        // The length of a length-indexed vector is its index.
        const TypeId v = preciseTypeOf(&op.call_op.variables[0]);
        if (!env_.isTermType(v)) return std::nullopt;
        const TermNode n = terms.node(terms.normalize(env_.termOf(v)));
        if (n.kind == TermKind::App && n.name == "vector" && n.args.size() == 2 &&
            !terms.hasUnsolvedMetas(n.args[1])) {
            return n.args[1];
        }
    }
    return std::nullopt;
}

void TypeChecker::bindStableTerm(const std::string& name, const eshkol_ast_t* scope_body,
                                 std::optional<TermRef> definition) {
    TermStore& terms = env_.terms();
    const uint64_t stamp = terms.freshStamp();
    ctx_.bindTerm(name, terms.freeVar(stamp, name));
    // The value is the definition only while nothing can assign it.
    if (definition && !(scope_body && exprAssignsVar(scope_body, name))) {
        terms.defineFree(stamp, *definition);
    }
}

TypeId TypeChecker::closeOverScope(TypeId t) {
    TermStore& terms = env_.terms();
    const TermRef term = terms.normalize(env_.termOf(t));
    for (TermRef local : ctx_.innermostTerms()) {
        std::vector<TermRef> stack{term};
        while (!stack.empty()) {
            const TermRef x = stack.back();
            stack.pop_back();
            if (x == local) return env_.eraseTerm(term);
            for (TermRef a : terms.node(x).args) stack.push_back(a);
        }
    }
    return t;
}

void TypeChecker::noteAssignment(const std::string& name, const eshkol_ast_t* site) {
    auto t = ctx_.lookupTerm(name);
    if (!t) return;
    const TermNode& n = env_.terms().node(*t);
    if (n.kind != TermKind::Free) return;
    const uint64_t stamp = static_cast<uint64_t>(n.value);
    assigned_stamps_.insert(stamp);
    if (annotated_stamps_.count(stamp)) {
        reportObligation("'" + eshkol_syntax_source_text(name) +
                             "' occurs in a dependent type and cannot be assigned with set!",
                         site);
    }
}

bool TypeChecker::usesDependentSyntax(const hott_type_expr_t* e) const {
    // Depth-bounded: an alias that refers to itself is reported where it is resolved.
    std::vector<std::pair<const hott_type_expr_t*, int>> stack{{e, 0}};
    while (!stack.empty()) {
        auto [t, depth] = stack.back();
        stack.pop_back();
        if (!t || depth > 64) continue;
        switch (t->kind) {
            case HOTT_TYPE_DEPENDENT:
            case HOTT_TYPE_SIGMA:
            case HOTT_TYPE_APP:
            case HOTT_TYPE_INDEX_LIT:
            case HOTT_TYPE_INDEX_OP:
            case HOTT_TYPE_UNIVERSE:
                return true;
            case HOTT_TYPE_VAR:
                if (t->var_name) {
                    if (auto alias = ctx_.lookupTypeAlias(t->var_name)) {
                        stack.push_back({*alias, depth + 1});
                    }
                }
                break;
            case HOTT_TYPE_ARROW:
                for (uint64_t i = 0; i < t->arrow.num_params; ++i) {
                    stack.push_back({t->arrow.param_types[i], depth + 1});
                }
                stack.push_back({t->arrow.return_type, depth + 1});
                break;
            case HOTT_TYPE_LIST:
            case HOTT_TYPE_VECTOR:
            case HOTT_TYPE_TENSOR:
            case HOTT_TYPE_POINTER:
                stack.push_back({t->container.element_type, depth + 1});
                break;
            case HOTT_TYPE_PAIR:
            case HOTT_TYPE_PRODUCT:
                stack.push_back({t->pair.left, depth + 1});
                stack.push_back({t->pair.right, depth + 1});
                break;
            case HOTT_TYPE_SUM:
                stack.push_back({t->sum.left, depth + 1});
                stack.push_back({t->sum.right, depth + 1});
                break;
            case HOTT_TYPE_FORALL:
                stack.push_back({t->forall.body, depth + 1});
                break;
            default:
                break;
        }
    }
    return false;
}

TermRef TypeChecker::resolveTerm(const hott_type_expr_t* e, ResolveEnv& env, TermPosition pos) {
    TermStore& terms = env_.terms();
    const TermRef value_term = env_.termOf(BuiltinTypes::Value);
    if (!e) return pos == TermPosition::Index ? kNoTerm : value_term;
    auto fail = [&](const std::string& msg) -> TermRef {
        reportObligation("ill-formed type: " + msg, env.site);
        return kNoTerm;
    };
    auto spelled = [](const hott_type_expr_t* t) {
        char* text = hott_type_to_string(t);
        return std::string(text ? text : "?");
    };

    switch (e->kind) {
        case HOTT_TYPE_INDEX_LIT:
            if (pos == TermPosition::Type) {
                return fail(std::to_string(e->index_value) + " is an index, not a type");
            }
            return terms.intLit(e->index_value);

        case HOTT_TYPE_INDEX_OP:
        case HOTT_TYPE_SUM:
        case HOTT_TYPE_PRODUCT: {
            // (+ a b) and (* a b) are sum and product types in a type
            // position and index arithmetic in an index position; (- a b)
            // is always arithmetic.
            const bool arithmetic = e->kind == HOTT_TYPE_INDEX_OP || pos == TermPosition::Index ||
                                    (pos == TermPosition::Either && [&] {
                                        ResolveEnv probe = env;
                                        return phraseIsIndex(e, probe);
                                    }());
            if (!arithmetic) break;  // a type former: resolved below
            if (pos == TermPosition::Type) {
                return fail(spelled(e) + " is index arithmetic, not a type");
            }
            std::string head;
            std::vector<const hott_type_expr_t*> operands;
            if (e->kind == HOTT_TYPE_INDEX_OP) {
                head = e->app.head ? e->app.head : "-";
                for (uint64_t i = 0; i < e->app.num_args; ++i) operands.push_back(e->app.args[i]);
            } else if (e->kind == HOTT_TYPE_SUM) {
                head = "+";
                operands = {e->sum.left, e->sum.right};
            } else {
                head = "*";
                operands = {e->pair.left, e->pair.right};
            }
            std::vector<TermRef> args;
            for (const auto* operand : operands) {
                const TermRef a = resolveTerm(operand, env, TermPosition::Index);
                if (a == kNoTerm) return kNoTerm;
                args.push_back(a);
            }
            return terms.normalize(terms.op(head, std::move(args)));
        }

        case HOTT_TYPE_VAR: {
            if (!e->var_name) return value_term;
            const std::string name = e->var_name;
            // 1. A binder of an enclosing Pi/Sigma.
            for (size_t k = env.binders.size(); k-- > 0;) {
                if (env.binders[k] != name) continue;
                return terms.bound(static_cast<uint32_t>(env.binders.size() - 1 - k));
            }
            // 2. A parameter of the family being expanded.
            auto arg = env.args.find(name);
            if (arg != env.args.end()) {
                return terms.shift(arg->second.first,
                                   static_cast<int64_t>(env.binders.size() - arg->second.second));
            }
            // 3. A stable program variable, in an index position.
            if (pos != TermPosition::Type) {
                if (auto t = ctx_.lookupTerm(name)) {
                    const TermNode& n = terms.node(*t);
                    if (n.kind == TermKind::Free) {
                        const uint64_t stamp = static_cast<uint64_t>(n.value);
                        if (assigned_stamps_.count(stamp)) {
                            return fail("'" + eshkol_syntax_source_text(name) +
                                        "' is assigned with set! and cannot occur in a type");
                        }
                        annotated_stamps_.insert(stamp);
                    }
                    return *t;
                }
                if (env.implicits) {
                    for (const auto& [iname, stamp] : *env.implicits) {
                        if (iname == name) return terms.freeVar(stamp, name);
                    }
                }
            }
            // 4. A type: an alias, a builtin name, or a type variable.
            if (pos != TermPosition::Index) {
                if (auto alias = ctx_.lookupTypeAlias(name)) {
                    const auto& kinds = ctx_.getTypeAliasKinds(name);
                    for (const auto* kind : kinds) {
                        if (kind) {
                            return fail("the family " + eshkol_syntax_source_text(name) +
                                        " needs " + std::to_string(kinds.size()) + " argument" +
                                        (kinds.size() == 1 ? "" : "s"));
                        }
                    }
                    if (env.alias_depth > 64) {
                        return fail("the type alias " + eshkol_syntax_source_text(name) +
                                    " does not terminate");
                    }
                    ResolveEnv inner;
                    inner.site = env.site;
                    inner.alias_depth = env.alias_depth + 1;
                    const TermRef body = resolveTerm(*alias, inner, TermPosition::Type);
                    return body == kNoTerm ? kNoTerm
                                           : terms.shift(body,
                                                         static_cast<int64_t>(env.binders.size()));
                }
                if (auto builtin = env_.lookupType(name)) return env_.termOf(*builtin);
                return value_term;  // a type variable: the gradual unknown, as before
            }
            // 5. An index variable nothing binds: an implicit binder of the
            //    signature being resolved, or an error.
            if (env.allow_implicit && env.implicits) {
                const uint64_t stamp = terms.freshStamp();
                env.implicits->push_back({name, stamp});
                return terms.freeVar(stamp, name);
            }
            return fail("unknown index variable '" + eshkol_syntax_source_text(name) + "'");
        }

        case HOTT_TYPE_UNIVERSE:
            if (pos == TermPosition::Index) return fail(spelled(e) + " is a type, not an index");
            return terms.universe(e->universe.level);

        case HOTT_TYPE_DEPENDENT:
        case HOTT_TYPE_SIGMA: {
            if (pos == TermPosition::Index) return fail(spelled(e) + " is a type, not an index");
            const auto& dep = e->dependent;
            std::vector<TermRef> domains;
            std::vector<std::string> names;
            const size_t before = env.binders.size();
            bool ok = true;
            for (uint64_t i = 0; i < dep.num_binders && ok; ++i) {
                const TermRef dom = resolveTerm(dep.binder_types[i], env, TermPosition::Type);
                if (dom == kNoTerm) {
                    ok = false;
                    break;
                }
                domains.push_back(dom);
                names.push_back(dep.binder_names[i] ? dep.binder_names[i] : "_");
                env.binders.push_back(names.back());
            }
            TermRef body = ok ? resolveTerm(dep.body, env, TermPosition::Type) : kNoTerm;
            env.binders.resize(before);
            if (body == kNoTerm) return kNoTerm;
            if (e->kind == HOTT_TYPE_DEPENDENT) {
                return terms.pi(std::move(domains), body, 0, std::move(names));
            }
            for (size_t i = domains.size(); i-- > 0;) body = terms.sigma(domains[i], body, names[i]);
            return body;
        }

        case HOTT_TYPE_APP: {
            const std::string head = e->app.head ? e->app.head : "";
            const auto& app = e->app;
            // A stable projection in an index position: (car p), (cdr p),
            // (vector-length v) -- the same index terms expressions denote.
            if (pos != TermPosition::Type &&
                (head == "car" || head == "cdr" || head == "vector-length") && app.num_args == 1) {
                const TermRef a = resolveTerm(app.args[0], env, TermPosition::Index);
                if (a == kNoTerm) return kNoTerm;
                if (head != "vector-length") return terms.op(head, {a});
                // The length of a vector variable is the index of its type.
                const TermNode an = terms.node(a);
                if (an.kind == TermKind::Free && app.args[0]->kind == HOTT_TYPE_VAR &&
                    app.args[0]->var_name) {
                    if (auto vt = ctx_.lookup(app.args[0]->var_name); vt && env_.isTermType(*vt)) {
                        const TermNode vn = terms.node(terms.normalize(env_.termOf(*vt)));
                        if (vn.kind == TermKind::App && vn.name == "vector" && vn.args.size() == 2) {
                            return vn.args[1];
                        }
                    }
                }
                return terms.op(head, {a});
            }
            if (pos == TermPosition::Index) return fail(spelled(e) + " is a type, not an index");
            if (head == "vector" && app.num_args == 2) {
                const TermRef element = resolveTerm(app.args[0], env, TermPosition::Type);
                const TermRef length = resolveTerm(app.args[1], env, TermPosition::Index);
                if (element == kNoTerm || length == kNoTerm) return kNoTerm;
                return terms.app("vector", {element, length});
            }
            if (ctx_.hasTypeAliasParams(head)) {
                // A define-type family: check each argument against the
                // parameter's declared sort, then expand the body with the
                // arguments (delta and beta).
                const auto& params = ctx_.getTypeAliasParams(head);
                const auto& kinds = ctx_.getTypeAliasKinds(head);
                if (app.num_args != params.size()) {
                    return fail("the family " + eshkol_syntax_source_text(head) + " takes " +
                                std::to_string(params.size()) + " argument" +
                                (params.size() == 1 ? "" : "s") + ", found " +
                                std::to_string(app.num_args));
                }
                if (env.alias_depth > 64) {
                    return fail("the family " + eshkol_syntax_source_text(head) +
                                " does not terminate");
                }
                ResolveEnv inner;
                inner.site = env.site;
                inner.alias_depth = env.alias_depth + 1;
                for (size_t i = 0; i < params.size(); ++i) {
                    const hott_type_expr_t* kind = i < kinds.size() ? kinds[i] : nullptr;
                    TermRef arg = kNoTerm;
                    if (!kind) {
                        arg = resolveTerm(app.args[i], env, TermPosition::Either);
                    } else {
                        ResolveEnv kind_env;
                        kind_env.site = env.site;
                        const TermRef sort = resolveTerm(kind, kind_env, TermPosition::Type);
                        if (sort == kNoTerm) return kNoTerm;
                        const TermNode sn = terms.node(terms.normalize(sort));
                        if (sn.kind == TermKind::Universe) {
                            arg = resolveTerm(app.args[i], env, TermPosition::Type);
                            if (arg == kNoTerm) return kNoTerm;
                            const TypeId arg_type = env_.typeFromTerm(arg);
                            const auto level = terms.hasLooseBound(arg)
                                                   ? std::optional<uint32_t>(0)
                                                   : env_.universeOf(arg_type);
                            if (!level || *level > static_cast<uint32_t>(sn.value)) {
                                return fail(
                                    "universe inconsistency: argument " + std::to_string(i + 1) +
                                    " of " + eshkol_syntax_source_text(head) + ", " +
                                    env_.printTerm(arg) +
                                    (level ? ", lives in (universe " + std::to_string(*level) + ")"
                                           : ", is not a type") +
                                    ", but parameter " + eshkol_syntax_source_text(params[i]) +
                                    " ranges over (universe " + std::to_string(sn.value) + ")");
                            }
                        } else {
                            arg = resolveTerm(app.args[i], env, TermPosition::Index);
                        }
                    }
                    if (arg == kNoTerm) return kNoTerm;
                    // The inner environment starts with no binders, so the
                    // argument is recorded at depth 0 and shifted under any
                    // binder the body introduces.
                    inner.args[params[i]] = {arg, 0};
                }
                const auto alias = ctx_.lookupTypeAlias(head);
                if (!alias) return value_term;
                const TermRef body = resolveTerm(*alias, inner, TermPosition::Type);
                return body;
            }
            // A builtin type name or an alias without parameters applied to
            // arguments: the arguments are documentation, as they always
            // were (HashTable string integer is a HashTable).
            hott_type_expr_t head_var{};
            head_var.kind = HOTT_TYPE_VAR;
            head_var.var_name = const_cast<char*>(head.c_str());
            return resolveTerm(&head_var, env, TermPosition::Type);
        }

        case HOTT_TYPE_ARROW: {
            if (pos == TermPosition::Index) return fail(spelled(e) + " is a type, not an index");
            const auto& arrow = e->arrow;
            std::vector<TermRef> domains;
            for (uint64_t i = 0; i < arrow.num_params; ++i) {
                const TermRef d = resolveTerm(arrow.param_types ? arrow.param_types[i] : nullptr, env,
                                              TermPosition::Type);
                if (d == kNoTerm) return kNoTerm;
                // A non-dependent arrow: domain i sits under i binders it
                // does not mention.
                domains.push_back(terms.shift(d, static_cast<int64_t>(i)));
            }
            const TermRef ret = resolveTerm(arrow.return_type, env, TermPosition::Type);
            if (ret == kNoTerm) return kNoTerm;
            return terms.pi(std::move(domains),
                            terms.shift(ret, static_cast<int64_t>(arrow.num_params)), 0);
        }

        default:
            break;
    }

    // Every other form: an index position cannot hold it.
    if (pos == TermPosition::Index) return fail(spelled(e) + " is a type, not an index");
    // Sum types keep their arms' dependent precision; the remaining formers
    // resolve as they always have (element types of list/vector/tensor are
    // not tracked, products are pairs).
    if (e->kind == HOTT_TYPE_SUM) {
        const TermRef l = resolveTerm(e->sum.left, env, TermPosition::Type);
        const TermRef r = resolveTerm(e->sum.right, env, TermPosition::Type);
        if (l == kNoTerm || r == kNoTerm) return kNoTerm;
        if (terms.hasLooseBound(l) || terms.hasLooseBound(r)) return value_term;
        return env_.termOf(env_.makeSumType({env_.typeFromTerm(l), env_.typeFromTerm(r)}));
    }
    if (e->kind == HOTT_TYPE_FORALL) return resolveTerm(e->forall.body, env, TermPosition::Type);
    return env_.termOf(resolveNominalType(e));
}

bool TypeChecker::phraseIsIndex(const hott_type_expr_t* e, ResolveEnv& env) {
    if (!e) return false;
    switch (e->kind) {
        case HOTT_TYPE_INDEX_LIT:
        case HOTT_TYPE_INDEX_OP:
            return true;
        case HOTT_TYPE_SUM:
            return phraseIsIndex(e->sum.left, env) || phraseIsIndex(e->sum.right, env);
        case HOTT_TYPE_PRODUCT:
            return phraseIsIndex(e->pair.left, env) || phraseIsIndex(e->pair.right, env);
        case HOTT_TYPE_VAR: {
            if (!e->var_name) return false;
            const std::string name = e->var_name;
            TermStore& terms = env_.terms();
            auto arg = env.args.find(name);
            if (arg != env.args.end()) return terms.isIndexTerm(terms.normalize(arg->second.first));
            if (ctx_.lookupTerm(name)) return true;
            if (env.implicits) {
                for (const auto& entry : *env.implicits) {
                    if (entry.first == name) return true;
                }
            }
            return false;
        }
        default:
            return false;
    }
}

TypeChecker::Signature TypeChecker::resolveSignature(const eshkol_ast_t* params, uint64_t num_params,
                                                     hott_type_expr_t* const* param_types,
                                                     const hott_type_expr_t* return_type,
                                                     const eshkol_ast_t* site) {
    Signature sig;
    bool dependent = usesDependentSyntax(return_type);
    for (uint64_t i = 0; i < num_params && !dependent; ++i) {
        dependent = param_types && usesDependentSyntax(param_types[i]);
    }
    sig.dependent = dependent;
    TermStore& terms = env_.terms();
    if (!dependent) {
        // Each parameter still has an index term: an annotation inside the
        // body may name it, and an inferred result may mention it.
        for (uint64_t i = 0; i < num_params; ++i) {
            if (!params || params[i].type != ESHKOL_VAR || !params[i].variable.id) continue;
            {
                ResolveSiteGuard guard(*this, site);
                sig.param_types.push_back(param_types && param_types[i]
                                              ? resolveType(param_types[i])
                                              : BuiltinTypes::Value);
            }
            const uint64_t stamp = terms.freshStamp();
            sig.stamps.push_back(stamp);
            sig.param_terms.push_back(terms.freeVar(stamp, params[i].variable.id));
        }
        return sig;
    }

    // A telescope: each parameter's annotation is resolved where the earlier
    // parameters are bound as program variables.
    ResolveEnv env;
    env.allow_implicit = true;
    env.implicits = &sig.implicits;
    env.site = site;
    ctx_.pushScope();
    for (uint64_t i = 0; i < num_params; ++i) {
        if (!params || params[i].type != ESHKOL_VAR || !params[i].variable.id) continue;
        const std::string name = params[i].variable.id;
        TermRef dom = param_types && param_types[i]
                          ? resolveTerm(param_types[i], env, TermPosition::Type)
                          : env_.termOf(BuiltinTypes::Value);
        if (dom == kNoTerm) dom = env_.termOf(BuiltinTypes::Value);
        const TypeId type = env_.typeFromTerm(dom);
        sig.param_types.push_back(type);
        const uint64_t stamp = terms.freshStamp();
        const TermRef own = terms.freeVar(stamp, name);
        sig.stamps.push_back(stamp);
        sig.param_terms.push_back(own);
        ctx_.bind(name, type);
        ctx_.bindTerm(name, own);
    }
    if (return_type) {
        const TermRef ret = resolveTerm(return_type, env, TermPosition::Type);
        if (ret != kNoTerm) sig.return_term = ret;
    }
    ctx_.popScope();
    return sig;
}

TypeId TypeChecker::closeSignature(const Signature& sig, TypeId result_inner, bool variadic) {
    // A signature with no dependent type anywhere is the nominal signature
    // it has always been.
    bool any_term = involvesDependentType(result_inner);
    for (TypeId p : sig.param_types) any_term = any_term || involvesDependentType(p);
    if (!sig.dependent && !any_term) {
        return env_.makeFunctionType(sig.param_types, result_inner, variadic);
    }
    TermStore& terms = env_.terms();
    std::vector<uint64_t> scope;
    std::vector<std::string> implicit_names;
    for (const auto& [name, stamp] : sig.implicits) {
        scope.push_back(stamp);
        implicit_names.push_back(name);
    }
    std::vector<TermRef> domains;
    std::vector<std::string> names;
    for (size_t i = 0; i < sig.param_types.size(); ++i) {
        domains.push_back(terms.abstractFrees(env_.termOf(sig.param_types[i]), scope));
        if (i < sig.param_terms.size() && sig.param_terms[i]) {
            names.push_back(terms.node(*sig.param_terms[i]).name);
        } else {
            names.push_back("x");
        }
        if (i < sig.stamps.size()) scope.push_back(sig.stamps[i]);
    }
    const TermRef body = terms.abstractFrees(env_.termOf(result_inner), scope);
    TermRef fn = terms.pi(std::move(domains), body, variadic ? kPiVariadic : 0, std::move(names));
    if (!sig.implicits.empty()) {
        std::vector<TermRef> index_domains(sig.implicits.size(),
                                           env_.termOf(BuiltinTypes::Int64));
        fn = terms.pi(std::move(index_domains), fn, kPiImplicit, std::move(implicit_names));
    }
    return env_.typeFromTerm(fn);
}

void TypeChecker::bindSignature(const Signature& sig, const eshkol_ast_t* params,
                                uint64_t num_params, const eshkol_ast_t* body,
                                std::vector<std::string>& linear_params) {
    TermStore& terms = env_.terms();
    for (const auto& [name, stamp] : sig.implicits) {
        // An implicit index variable is type-level only: it has a term but
        // no runtime binding.
        ctx_.bindTerm(name, terms.freeVar(stamp, name));
    }
    size_t k = 0;
    for (uint64_t i = 0; i < num_params; ++i) {
        if (!params || params[i].type != ESHKOL_VAR || !params[i].variable.id) continue;
        const std::string name = params[i].variable.id;
        const TypeId type = k < sig.param_types.size() ? sig.param_types[k] : BuiltinTypes::Value;
        if (type.flags & TYPE_FLAG_LINEAR) {
            ctx_.bindLinear(name, type);
            linear_params.push_back(name);
        } else {
            ctx_.bind(name, type);
        }
        if (k < sig.param_terms.size() && sig.param_terms[k]) {
            ctx_.bindTerm(name, *sig.param_terms[k]);
        } else {
            bindStableTerm(name, body, std::nullopt);
        }
        ++k;
    }
}

TypeId TypeChecker::applyDependent(TypeId callee, const eshkol_ast_t* expr,
                                   const std::vector<TypeCheckResult>& arg_types,
                                   const std::string& callee_name) {
    TermStore& terms = env_.terms();
    TypeRelation rel(env_);
    TermRef t = terms.normalize(env_.termOf(callee));
    TermNode node = terms.node(t);
    if (node.kind == TermKind::Pi && (node.value & kPiImplicit)) {
        // Implicit index binders become metavariables the arguments solve.
        std::vector<TermRef> metas;
        for (size_t j = 0; j + 1 < node.args.size(); ++j) metas.push_back(terms.freshMeta());
        t = terms.normalize(terms.instantiate(node.args.back(), metas));
        node = terms.node(t);
    }
    if (node.kind != TermKind::Pi) return env_.eraseTerm(t);

    const auto& call = expr->operation.call_op;
    const size_t count = node.args.size() - 1;
    const bool variadic = (node.value & kPiVariadic) != 0;
    if ((!variadic && call.num_vars != count) || (variadic && call.num_vars + 1 < count)) {
        reportObligation("'" + callee_name + "' expects " + std::to_string(count) + " argument" +
                             (count == 1 ? "" : "s") + ", got " + std::to_string(call.num_vars),
                         expr);
    }
    const auto leaf = [this, &terms, &rel](uint32_t x, uint32_t y) {
        return rel.accepts(env_.typeFromTerm(terms.constant(x)),
                           env_.typeFromTerm(terms.constant(y)))
                   ? TermEq::Equal
                   : TermEq::Unequal;
    };

    std::vector<TermRef> values;
    const size_t n = std::min<size_t>(count, call.num_vars);
    for (size_t i = 0; i < n; ++i) {
        const TermRef dom = terms.normalize(terms.instantiate(node.args[i], values));
        const TypeId actual = arg_types[i].success ? arg_types[i].inferred_type : BuiltinTypes::Value;
        const std::string label = "argument " + std::to_string(i + 1) + " of '" + callee_name + "'";
        const eshkol_ast_t* arg = &call.variables[i];
        if (!terms.hasUnsolvedMetas(dom)) {
            // A closed domain: the ordinary flow judgment and its tails.
            const TypeId expected = env_.typeFromTerm(dom);
            if (!flowAccepted(actual, expected, CheckSite{label, true, false})) {
                reportFlowFailure(arg, label, expected, actual, CheckSite{label, true, false});
            } else {
                judgeTails(arg, expected, CheckSite{label, true, false});
            }
        } else {
            // The domain mentions an index the call has not determined yet:
            // unification fixes it from this argument. Against a nominal
            // argument only the erasure can be judged.
            const bool erased_ok = rel.isConsistentSubtype(env_.erase(actual), env_.eraseTerm(dom));
            const bool ok = env_.isTermType(actual)
                                ? erased_ok && terms.unify(env_.termOf(actual), dom, leaf,
                                                           /*solve=*/true) != TermEq::Unequal
                                : erased_ok;
            if (!ok) {
                const std::string msg = label + ": expected " +
                                        env_.printTerm(terms.normalize(dom)) + ", got " +
                                        env_.getTypeName(actual);
                if (erased_ok) {
                    reportObligation(msg, arg);
                } else {
                    reportTypeIssue(msg, arg);
                }
            }
        }
        auto value = indexTermOf(arg);
        values.push_back(value ? *value : terms.freshMeta());
    }
    while (values.size() < count) values.push_back(terms.freshMeta());
    const TermRef result = terms.normalize(terms.instantiate(node.args.back(), values));
    if (terms.hasUnsolvedMetas(result)) return env_.eraseTerm(result);
    return env_.typeFromTerm(result);
}

/**
 * @brief Type check a complete program: synthesize the type of every
 * top-level AST in @p asts.
 *
 * Constructs a fresh TypeChecker over @p env (using default strict/unsafe
 * settings) and calls synthesize() on each of the @p num_asts top-level
 * definitions in order. If @p strict is true, returns immediately with the
 * accumulated errors as soon as any top-level synthesis fails; if false,
 * continues checking all remaining top-level forms regardless of earlier
 * failures so all errors can be reported together.
 * @param env The type environment.
 * @param asts Array of top-level ASTs.
 * @param num_asts Number of ASTs.
 * @param strict If true, stop and return on the first error; if false,
 * collect all errors across the whole program.
 * @return The type checker's accumulated errors (empty if the program is
 * well-typed).
 */
std::vector<TypeCheckResult> typeCheckProgram(
    TypeEnvironment& env,
    eshkol_ast_t* asts,
    size_t num_asts,
    bool strict) {

    TypeChecker checker(env, strict);
    checker.beginProgram(asts, num_asts);

    for (size_t i = 0; i < num_asts; i++) {
        auto result = checker.synthesize(&asts[i]);
        if (!result.success) {
            if (strict) {
                return checker.errors();
            }
        }
    }

    return checker.errors();
}


} // namespace eshkol::hott
