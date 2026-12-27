/**
 * @file type_checker.h
 * @brief Bidirectional type checker for Eshkol's HoTT type system
 *
 * Implements a bidirectional type checking algorithm that alternates between:
 * - Synthesis mode (Γ ⊢ e ⇒ τ): Infer type from expression structure (bottom-up)
 * - Checking mode (Γ ⊢ e ⇐ τ): Verify expression has expected type (top-down)
 *
 * This approach provides good type inference while keeping error messages precise.
 */

#ifndef ESHKOL_TYPE_CHECKER_H
#define ESHKOL_TYPE_CHECKER_H

#include "eshkol/types/hott_types.h"
#include "eshkol/types/dependent.h"
#include "eshkol/types/quantum_types.h"
#include "eshkol/types/post_cubical.h"
#include "eshkol/types/witness_reflection.h"
#include "eshkol/eshkol.h"
#include <eshkol/util/continuation_task.h>
#include <vector>
#include <map>
#include <tuple>
#include <memory>
#include <set>
#include <optional>
#include <string>

namespace eshkol::hott {

/**
 * Result of a type checking operation
 */
struct TypeCheckResult {
    bool success;                  // True if the check/synthesis succeeded
    TypeId inferred_type;          // Resulting type (valid when success is true)
    std::string error_message;     // Diagnostic message (populated when success is false)

    // Source location for error reporting
    int line = 0;
    int column = 0;

    // Additional context for better error messages
    std::string context;           // e.g., "in function 'foo'"
    std::string expected_type;     // For type mismatches
    std::string actual_type;       // For type mismatches
    std::string hint;              // Suggested fix

    // Factory methods
    /** Construct a successful result carrying the given inferred/checked type. */
    static TypeCheckResult ok(TypeId type) {
        return {true, type, "", 0, 0, "", "", "", ""};
    }

    /** Construct a failed result with a plain error message and optional source location. */
    static TypeCheckResult error(const std::string& msg, int line = 0, int col = 0) {
        return {false, TypeId{}, msg, line, col, "", "", "", ""};
    }

    // Enhanced error factory with context
    static TypeCheckResult typeMismatch(const std::string& expected, const std::string& actual,
                                        const std::string& context = "") {
        TypeCheckResult result;
        result.success = false;
        result.expected_type = expected;
        result.actual_type = actual;
        result.context = context;
        result.error_message = "Type mismatch: expected '" + expected + "', got '" + actual + "'";
        if (!context.empty()) {
            result.error_message += " " + context;
        }
        return result;
    }

    // Error with hint
    static TypeCheckResult errorWithHint(const std::string& msg, const std::string& hint,
                                         int line = 0, int col = 0) {
        TypeCheckResult result = error(msg, line, col);
        result.hint = hint;
        return result;
    }

    // Format error for display
    std::string formatError() const {
        std::string result = error_message;
        if (!hint.empty()) {
            result += "\n  Hint: " + hint;
        }
        return result;
    }
};

/**
 * Type checking context - tracks variable bindings in scope
 */
class Context {
public:
    /** Construct a context with a single (global) empty scope. */
    Context();

    // Scope management
    /** Push a new (empty) variable scope. */
    void pushScope();
    /** Pop the innermost variable scope, discarding its bindings. */
    void popScope();

    // Variable bindings
    /** Bind @p name to @p type in the innermost scope. */
    void bind(const std::string& name, TypeId type);
    /** Look up @p name, searching from the innermost scope outward. Returns nullopt if unbound. */
    std::optional<TypeId> lookup(const std::string& name) const;
    /** Number of active scopes; the innermost scope's index is scopeCount() - 1. */
    size_t scopeCount() const { return scopes_.size(); }
    /**
     * Index (0 = global) of the innermost scope that binds @p name, i.e. the
     * binding lookup() would return, or nullopt if unbound. Identifies WHICH
     * binding a use resolves to, where lookup() only says what type it has.
     */
    std::optional<size_t> bindingScopeOf(const std::string& name) const;

    // Type aliases (from define-type)
    /** Register a (possibly parameterized) type alias introduced by `define-type`. */
    void defineTypeAlias(const std::string& name, hott_type_expr_t* type_expr,
                        const std::vector<std::string>& params = {});
    /** Look up a type alias by name. Returns nullopt if not defined. */
    std::optional<hott_type_expr_t*> lookupTypeAlias(const std::string& name) const;

    // Parameterized type alias support
    /** True if the named type alias has formal type parameters. */
    bool hasTypeAliasParams(const std::string& name) const;
    /** Get the formal parameter names for a parameterized type alias. */
    const std::vector<std::string>& getTypeAliasParams(const std::string& name) const;

    /**
     * Instantiate a parameterized type alias with concrete type arguments
     * @param name The type alias name
     * @param type_args The concrete type arguments to substitute
     * @return A new type expression with parameters substituted, or nullptr if not found
     */
    hott_type_expr_t* instantiateTypeAlias(const std::string& name,
                                           const std::vector<hott_type_expr_t*>& type_args) const;

    // Index terms of stable variables (ADR-0042). A variable that is never
    // assigned can occur in a type -- (vector real n) -- and is represented
    // there by its Free term. bind() of the same name in a scope hides an
    // outer term binding; popScope() drops the scope's terms.
    /** Bind @p name to the index term @p term in the innermost scope. */
    void bindTerm(const std::string& name, TermRef term);
    /** The index term of the binding @p name resolves to, if it has one. */
    std::optional<TermRef> lookupTerm(const std::string& name) const;
    /** Remove @p name's index term from the innermost scope. */
    void dropTerm(const std::string& name);
    /** The index terms bound in the innermost scope. */
    std::vector<TermRef> innermostTerms() const {
        std::vector<TermRef> out;
        if (!term_scopes_.empty()) {
            for (const auto& entry : term_scopes_.back()) out.push_back(entry.second);
        }
        return out;
    }

    // Linear type binding (Phase 6)
    //
    // Enforcement scope — what "use exactly once" actually covers today (#320).
    // The AUTHORITATIVE judgment is no longer the incidental usage counting
    // below: it is TypeChecker::analyzeLinearUses(), a dedicated worst-case-path
    // walk of the binder's body (see its documentation for the decidable
    // fragment and for why a body outside that fragment yields no verdict at
    // all rather than a wrong one). The counters here remain for the use-site
    // bookkeeping that checkLinearVariable() and the narrowing paths rely on.
    //  * Enforced (fatal): `define`/`lambda` PARAMETERS and `let`-family
    //    BINDINGS typed TYPE_FLAG_LINEAR, when the body lies inside the
    //    decidable fragment.
    //  * Static, not dynamic: a use is counted where a linear variable NAME
    //    appears. A closure that captures a linear variable counts as ONE static
    //    use regardless of how many times the closure is later invoked (0 or many
    //    dynamic duplications are invisible to this check).
    /** Bind @p name as a linear variable of the given type (must be used exactly once). */
    void bindLinear(const std::string& name, TypeId type);
    /** Record a use of the linear variable @p name, incrementing its usage count. */
    void useLinear(const std::string& name);
    /** Mark the linear variable @p name as consumed (fully used). */
    void consumeLinear(const std::string& name);
    /** True if @p name was bound via bindLinear(). */
    bool isLinear(const std::string& name) const;
    /** True if the linear variable @p name has been used at least once. */
    bool isLinearUsed(const std::string& name) const;

    // Linear type verification
    /** Get names of linear variables in scope that were never used. */
    std::vector<std::string> getUnusedLinear() const;
    /** Get names of linear variables in scope that were used more than once. */
    std::vector<std::string> getOverusedLinear() const;
    /** True if all linear variables in scope were used exactly once. */
    bool checkLinearConstraints() const;

    // Branch-exclusive linear accounting (#320 item 2). Mutually-exclusive
    // branches (if/cond) must charge the MAX linear use across them, not the sum
    // — e.g. (if b (X q) (Z q)) consumes the linear q exactly once at runtime.
    /** Capture the current per-variable linear usage counts. */
    std::map<std::string, int> snapshotLinearUsage() const { return linear_usage_count_; }
    /** Restore linear usage counts to a previous snapshot (rewind a branch). */
    void restoreLinearUsage(const std::map<std::string, int>& snap) { linear_usage_count_ = snap; }
    /** Merge another branch's usage counts in by taking the per-variable max. */
    void mergeMaxLinearUsage(const std::map<std::string, int>& other) {
        for (const auto& kv : other) {
            auto it = linear_usage_count_.find(kv.first);
            if (it == linear_usage_count_.end() || kv.second > it->second) {
                linear_usage_count_[kv.first] = kv.second;
            }
        }
    }

    /**
     * Every binding visible at this point, innermost first, with the depth of
     * the scope that binds it (0 = global). A name shadowed by an inner scope
     * appears once, with its innermost binding. Used by `??` hole synthesis
     * (ADR-0052) to enumerate the terms in scope at a hole.
     */
    std::vector<std::tuple<std::string, TypeId, size_t>> visibleBindings() const;

    /** Formal parameter sorts of a define-type family (NULL entry = undeclared). */
    void defineTypeAliasKinds(const std::string& name, std::vector<hott_type_expr_t*> kinds);
    /** The declared sorts of the family @p name, empty when none were declared. */
    const std::vector<hott_type_expr_t*>& getTypeAliasKinds(const std::string& name) const;

private:
    // Stack of scopes, each scope is a map from name to type
    std::vector<std::map<std::string, TypeId>> scopes_;
    // Index terms of stable variables, parallel to scopes_.
    std::vector<std::map<std::string, TermRef>> term_scopes_;
    std::map<std::string, std::vector<hott_type_expr_t*>> type_alias_kinds_;
    static inline const std::vector<hott_type_expr_t*> empty_kinds_ = {};

    // Type aliases defined by define-type
    std::map<std::string, hott_type_expr_t*> type_aliases_;

    // Type alias parameters for parameterized types (e.g., (define-type (MyList a) (list a)))
    std::map<std::string, std::vector<std::string>> type_alias_params_;

    // Empty vector for when no params exist (returned by reference)
    static inline const std::vector<std::string> empty_params_ = {};

    // Linear type tracking
    std::set<std::string> linear_vars_;
    std::map<std::string, int> linear_usage_count_;  // 0=unused, 1=used, 2+=overused

    // Per-scope record of names bound linear (via bindLinear) in each active
    // scope, parallel to scopes_. popScope() uses it to remove exactly this
    // scope's linear tracking — restoring any shadowed outer binding — so a
    // linear variable and its over/under-use diagnostics do not leak into
    // sibling defines/lambdas (#320). had_prior/prior_count carry the shadowed
    // outer usage count to restore when this scope exits.
    struct LinearScopeEntry { std::string name; bool had_prior; int prior_count; };
    std::vector<std::vector<LinearScopeEntry>> linear_scope_saves_;
};

/**
 * Linear type usage tracker for quantum no-cloning enforcement
 */
class LinearContext {
public:
    /** Usage state of a tracked linear variable. */
    enum class Usage {
        Unused,       // Declared but never used
        UsedOnce,     // Used exactly once (satisfies linearity)
        UsedMultiple  // Used more than once (violates linearity)
    };

    /** Declare @p name as a tracked linear variable (initially Unused). */
    void declareLinear(const std::string& name);
    /** Record a use of @p name, advancing its usage state. */
    void use(const std::string& name);
    void consume(const std::string& name);  // Mark as fully consumed (must use exactly once)

    /** True if every declared linear variable has been used exactly once. */
    bool checkAllUsedOnce() const;
    /** Get names of declared linear variables that were never used. */
    std::vector<std::string> getUnused() const;
    /** Get names of declared linear variables that were used more than once. */
    std::vector<std::string> getOverused() const;

    // Query usage
    /** Get the current usage state of @p name. */
    Usage getUsage(const std::string& name) const;
    /** True if @p name is a declared linear variable. */
    bool isLinear(const std::string& name) const;

private:
    std::map<std::string, Usage> usage_;
    std::set<std::string> linear_vars_;
};

/**
 * Borrow state for ownership tracking
 */
enum class BorrowState {
    Owned,          // Value is owned, can be moved or borrowed
    Moved,          // Value has been moved, cannot be used
    BorrowedShared, // Value is borrowed immutably (multiple readers allowed)
    BorrowedMut,    // Value is borrowed mutably (exclusive access)
    Dropped         // Value has been explicitly dropped
};

/**
 * Borrow checker for ownership and borrowing semantics
 *
 * Tracks:
 * - Ownership of values (owned, moved, dropped)
 * - Active borrows (shared or mutable)
 * - Borrow lifetimes (scopes)
 *
 * Rules enforced:
 * 1. A value can be moved only once
 * 2. While borrowed, a value cannot be moved
 * 3. Mutable borrows are exclusive (no other borrows allowed)
 * 4. Shared borrows allow multiple readers
 * 5. Borrows must not outlive the borrowed value
 */
class BorrowChecker {
public:
    /** Per-variable ownership/borrow bookkeeping. */
    struct BorrowInfo {
        BorrowState state;
        size_t borrow_count;        // Number of active shared borrows
        bool has_mutable_borrow;    // Is there an active mutable borrow?
        size_t scope_depth;         // Scope where value was defined

        BorrowInfo()
            : state(BorrowState::Owned)
            , borrow_count(0)
            , has_mutable_borrow(false)
            , scope_depth(0) {}
    };

    /** A single ownership/borrow-checking violation. */
    struct BorrowError {
        /** Category of ownership/borrow violation. */
        enum class Kind {
            UseAfterMove,             // Value used after being moved
            UseAfterDrop,             // Value used after being dropped
            MoveWhileBorrowed,        // Attempted to move a value with active borrows
            DoubleMutableBorrow,      // Attempted a second mutable borrow while one is active
            MutableBorrowWhileShared, // Attempted a mutable borrow while shared borrows are active
            BorrowOutlivesValue       // Borrow's scope outlived the borrowed value
        };
        Kind kind;              // Violation category
        std::string variable;   // Name of the offending variable
        std::string message;    // Human-readable diagnostic
    };

    /** Construct a checker starting at scope depth 0 with no tracked values. */
    BorrowChecker() : current_scope_(0) {}

    // Scope management
    /** Enter a new nested scope. */
    void pushScope();
    /** Exit the current scope, returning to its parent. */
    void popScope();
    /** Get the current scope nesting depth. */
    size_t currentScope() const { return current_scope_; }

    // Evaluate a binding at one program point. The ownership analyzer supplies
    // its path-joined facts and the type checker supplies its lexical facts.
    static std::optional<BorrowError::Kind> moveViolation(BorrowState state, bool active_loan);
    static std::optional<BorrowError::Kind> sharedBorrowViolation(BorrowState state, bool exclusive);

    // Ownership operations
    /** Declare @p name as a newly owned value in the current scope. */
    void declareOwned(const std::string& name);
    bool move(const std::string& name);          // Returns false if move not allowed
    bool drop(const std::string& name);          // Explicitly drop a value

    // Borrowing operations
    bool borrowShared(const std::string& name);  // Immutable borrow
    bool borrowMut(const std::string& name);     // Mutable borrow
    void returnBorrow(const std::string& name);  // End a borrow

    // State queries
    /** Get the current BorrowState of @p name. */
    BorrowState getState(const std::string& name) const;
    /** True if @p name can currently be used (not moved-from or dropped). */
    bool canUse(const std::string& name) const;
    /** True if @p name can currently be moved (owned, no active borrows). */
    bool canMove(const std::string& name) const;
    /** True if @p name can currently be borrowed immutably. */
    bool canBorrowShared(const std::string& name) const;
    /** True if @p name can currently be borrowed mutably (no other active borrows). */
    bool canBorrowMut(const std::string& name) const;

    // Error access
    /** True if any borrow-checking violations have been recorded. */
    bool hasErrors() const { return !errors_.empty(); }
    /** Get all recorded borrow-checking violations. */
    const std::vector<BorrowError>& errors() const { return errors_; }
    /** Discard all recorded violations. */
    void clearErrors() { errors_.clear(); }

private:
    std::map<std::string, BorrowInfo> values_;
    std::vector<BorrowError> errors_;
    size_t current_scope_;

    void addError(BorrowError::Kind kind, const std::string& var, const std::string& msg);
};

/**
 * Unsafe context for escape hatches
 *
 * In unsafe blocks, the following restrictions are relaxed:
 * - Linear types can be duplicated (no-cloning bypassed)
 * - Borrows can be used after the original is moved
 * - Linear variables don't need to be consumed
 *
 * This is needed for:
 * - FFI interop with C libraries
 * - Low-level memory manipulation
 * - Performance-critical code that needs to bypass safety checks
 * - Implementing safe abstractions on top of unsafe primitives
 */
class UnsafeContext {
public:
    /** Construct a context outside any unsafe block (depth 0). */
    UnsafeContext() : unsafe_depth_(0) {}

    // Enter/exit unsafe blocks
    /** Enter an unsafe block, incrementing the nesting depth. */
    void enterUnsafe() { unsafe_depth_++; }
    /** Exit an unsafe block, decrementing the nesting depth (floored at 0). */
    void exitUnsafe() { if (unsafe_depth_ > 0) unsafe_depth_--; }

    // Check if currently in unsafe context
    bool isUnsafe() const { return unsafe_depth_ > 0; }

    // Get nesting depth (for nested unsafe blocks)
    size_t depth() const { return unsafe_depth_; }

    // RAII helper for scoped unsafe blocks
    class ScopedUnsafe {
    public:
        /** Enter an unsafe block on @p ctx for the lifetime of this object. */
        explicit ScopedUnsafe(UnsafeContext& ctx) : ctx_(ctx) { ctx_.enterUnsafe(); }
        /** Exit the unsafe block entered by the constructor. */
        ~ScopedUnsafe() { ctx_.exitUnsafe(); }
        ScopedUnsafe(const ScopedUnsafe&) = delete;
        ScopedUnsafe& operator=(const ScopedUnsafe&) = delete;
    private:
        UnsafeContext& ctx_;
    };

private:
    size_t unsafe_depth_;
};

/**
 * Main type checker class
 *
 * Usage:
 *   TypeEnvironment env;
 *   TypeChecker checker(env);
 *
 *   // Check a function
 *   auto result = checker.synthesize(ast);
 *   if (!result.success) {
 *       reportError(result);
 *   }
 */
class TypeChecker;

/**
 * @brief Receives every `??` synthesis hole the checker reaches (ADR-0052).
 *
 * `??` is an ordinary identifier to the reader. When it is unbound at its use,
 * the checker treats it as a typed hole: it calls onHole() while the hole's
 * scope is still live (so `checker.context()` holds exactly the bindings in
 * scope at the hole) and gives the hole its expected type. A hole the checker
 * reaches more than once (a named-let body re-synthesized to a fixpoint) is
 * reported each time; the observer keeps the last report per node.
 */
class HoleObserver {
public:
    virtual ~HoleObserver() = default;
    /** @p expected is the type the context requires, or Value if unknown. */
    virtual void onHole(TypeChecker& checker, eshkol_ast_t* hole, TypeId expected) = 0;
};

/** True for an occurrence of the hole identifier `??`. */
bool isSynthesisHole(const eshkol_ast_t* expr);

class StructuralChecker;

class TypeChecker {
public:
    /**
     * Construct a type checker over the given type environment.
     * @param env Type environment providing type registration/lookup/subtyping
     * @param strict_types If true, type issues call eshkol_error() and abort compilation;
     *                     if false (default), issues call eshkol_warn() and compilation continues
     * @param unsafe_mode If true, starts with type/linear/borrow issues silently ignored
     */
    explicit TypeChecker(TypeEnvironment& env, bool strict_types = false, bool unsafe_mode = false);

    // === Bidirectional Type Checking ===

    /**
     * Synthesize: Infer type from expression (bottom-up)
     * Γ ⊢ e ⇒ τ
     * Stores the inferred type in expr->inferred_hott_type
     */
    TypeCheckResult synthesize(eshkol_ast_t* expr);

    /**
     * Check: Verify expression has expected type (top-down)
     * Γ ⊢ e ⇐ τ
     * Stores the checked type in expr->inferred_hott_type
     */
    TypeCheckResult check(eshkol_ast_t* expr, TypeId expected);

    // === Synthesis holes (ADR-0052) ===

    /** Install (or clear, with nullptr) the observer that receives `??` holes. */
    void setHoleObserver(HoleObserver* observer) { hole_observer_ = observer; }

    /**
     * Record that @p expr, if it is a hole (or a `begin`, let-family body or
     * `if` branch whose value is one), is expected to have type @p expected. This is the checking direction for
     * holes in the positions the synthesis rules already know a type for: a
     * function body under a return annotation, an argument of a callee with a
     * known signature, and an `if` test. checkTask() reports a hole with its
     * expected type directly.
     */
    void expectAt(const eshkol_ast_t* expr, TypeId expected);

    /**
     * Γ ⊢ e ⇐ τ with no lasting effect: errors, deferred diagnostics, linear
     * use counts and the warning stream are all restored afterwards. Used to
     * validate hole candidates in the hole's own scope.
     */
    TypeCheckResult checkSpeculative(eshkol_ast_t* expr, TypeId expected);

    /** The type environment (type names, function signatures, subtyping). */
    TypeEnvironment& environment() { return env_; }

    // === Error Management ===

    /** True if any type errors have been recorded during synthesis/checking. */
    bool hasErrors() const { return !errors_.empty(); }
    /** Get all recorded type errors. */
    const std::vector<TypeCheckResult>& errors() const { return errors_; }
    /** Discard all recorded type errors. */
    void clearErrors() { errors_.clear(); }

    // === Context Access ===

    /** Get the mutable variable-binding context. */
    Context& context() { return ctx_; }
    /** Get the variable-binding context. */
    const Context& context() const { return ctx_; }

    // === Type Resolution ===

    /**
     * Resolve a HoTT type expression to a TypeId
     */
    TypeId resolveType(const hott_type_expr_t* type_expr);

    /**
     * @brief Whether ascribing @p ascribed to an expression synthesized as
     *        @p actual is believable, i.e. not a provable contradiction.
     *
     * The checker reports a static contradiction when the inferred and ascribed
     * types are disjoint. The backend tests the evaluated operand's runtime tag.
     *
     * Deliberately permissive — it only rejects the provably impossible:
     * - widening (`actual <: ascribed`) is fine;
     * - narrowing (`ascribed <: actual`) is fine and is the whole point of
     *   the form (recovering a precise type from a dynamic container);
     * - anything involving the dynamic root `Value`, or an unresolved type,
     *   is trusted;
     * - numeric-tower to numeric-tower is always allowed, because this type
     *   graph keeps `Integer`/`Rational`/`Real`/`Complex` flat as siblings
     *   under `Number`, so cross-tower ascriptions like `(the real 1)` have
     *   no subtyping relation in either direction yet are entirely
     *   legitimate.
     *
     * @param actual   Type synthesized for the inner expression.
     * @param ascribed Type named by the ascription.
     * @return false only when the two types are both concrete and disjoint.
     */
    bool ascriptionIsBelievable(TypeId actual, TypeId ascribed) const;

    // === Dimension Checking (Phase 5.3) ===

    /**
     * Check that a vector/tensor access is within bounds
     * @param index_type Type of the index expression
     * @param bound_type Type containing the dimension bound
     * @param context Description for error messages
     */
    TypeCheckResult checkVectorBounds(const CTValue& index, const CTValue& bound,
                                      const std::string& context = "");

    /**
     * Check that two vectors have compatible dimensions for dot product
     */
    TypeCheckResult checkDotProductDimensions(const DependentType& left,
                                              const DependentType& right);

    /**
     * Check matrix multiplication dimension compatibility
     */
    TypeCheckResult checkMatrixMultiplyDimensions(const DependentType& left,
                                                  const DependentType& right);

    /**
     * Extract dimension information from a vector/tensor type
     */
    std::optional<CTValue> extractDimension(TypeId type, size_t dim_index = 0) const;

    // === Linear Type Checking (Phase 6.2) ===

    /**
     * Check if a type is linear (must be used exactly once)
     */
    bool isLinearType(TypeId type) const;

    /**
     * Check linear variable usage in a function body
     * Reports errors for unused or overused linear variables
     */
    void checkLinearUsage();

    /**
     * Verify a linear variable is being used correctly
     * Returns error if variable was already used
     */
    TypeCheckResult checkLinearVariable(const std::string& name);

    /**
     * Check linear bindings at let scope end
     * Verifies all linear bindings were consumed exactly once
     */
    TypeCheckResult checkLinearLet(const std::vector<std::string>& bindings);

    // === Unsafe Context (Phase 6.4) ===

    /**
     * Enter an unsafe block (escape hatch)
     * Linear and borrow restrictions are relaxed
     */
    void enterUnsafe();

    /**
     * Exit an unsafe block
     */
    void exitUnsafe();

    /**
     * Check if currently in unsafe context
     */
    bool isUnsafe() const;

    // === Borrow Checking (Phase 6.3) ===

    /**
     * Get the borrow checker for ownership tracking
     */
    /** Get the mutable borrow checker used for ownership/borrow tracking. */
    BorrowChecker& borrowChecker() { return borrow_; }
    /** Get the borrow checker used for ownership/borrow tracking. */
    const BorrowChecker& borrowChecker() const { return borrow_; }

    // === Unified Enforcement ===

    /**
     * Unified enforcement point: respects strict_types/unsafe_mode config.
     * In unsafe mode: silently ignores.
     * In strict mode: calls eshkol_error() (compilation stops).
     * In gradual mode (default): calls eshkol_warn() (continues).
     */
    void reportTypeIssue(const std::string& msg, const eshkol_ast_t* node = nullptr);

    /**
     * Linearity enforcement point: a no-cloning / no-discard violation.
     *
     * Unlike reportTypeIssue(), this is FATAL in every mode except `--unsafe`.
     * Gradual typing is a statement about how much the checker can INFER; it is
     * not a licence to compile a program the checker has PROVEN ill-formed.
     * `Qubit` is documented — in the language guide, the specification, the
     * v1.3.4 release notes and the public announcement — as making the
     * no-cloning theorem a compile-time type error, and a diagnostic that lets
     * the compile exit 0 and write a runnable binary is not a type error. Only
     * `--unsafe`, whose whole documented purpose is "linear types can be
     * duplicated (no-cloning bypassed)", still suppresses it.
     */
    void reportLinearViolation(const std::string& msg, const eshkol_ast_t* node = nullptr);

    /** A HoTT kernel rejection (ADR-0043): fatal in every mode. */
    void reportHottRejection(const std::string& msg, uint32_t line, uint32_t column);
    bool hasHottRejections() const { return hott_rejections_ > 0; }
    size_t hottRejections() const { return hott_rejections_; }

    /**
     * Dependent-type enforcement point (ADR-0042): an obligation of the
     * dependent fragment that is provably not met -- an index that is not
     * definitionally equal to the one required, a universe inconsistency, an
     * ill-formed Pi/Sigma/family type, a dependent application with the
     * an arity mismatch, an assigned index variable. Only programs that write dependent
     * types can incur one, so it is fatal in every mode except `--unsafe`,
     * like a linearity violation.
     */
    void reportObligation(const std::string& msg, const eshkol_ast_t* node = nullptr);
    /** True if any dependent-type obligation failed. */
    bool hasObligationViolations() const { return obligation_violations_ > 0; }
    /** Number of failed dependent-type obligations. */
    size_t obligationViolations() const { return obligation_violations_; }

    /** True if any linearity violation was reported (fatal regardless of --strict-types). */
    bool hasLinearityViolations() const { return linearity_violations_ > 0; }
    /** Number of linearity violations reported. */
    size_t linearityViolations() const { return linearity_violations_; }

    /**
     * @brief Verdict of the static linear-use analysis over one binder body.
     *
     * `decidable` is the load-bearing field: it is false when the body contains
     * a form the analysis cannot account for, in which case `uses` is
     * meaningless and NO linearity verdict may be drawn from it.
     */
    struct LinearUseAnalysis {
        bool decidable = true;      // false: body left the decidable fragment
        int  uses = 0;              // worst-case uses along any single path
        int  min_uses = 0;          // fewest uses along any single path
        const char* blocker = "";   // name of the form that ended decidability
        // Non-null when a bare reference to the binding was stored into an
        // untyped container (`cons`, `vector`, …). The container's type carries
        // no linearity, so every later read of it is an unchecked use — the
        // laundering route BI-3 named. Reported only after the use count, so a
        // genuine double use is still described as the clone it is.
        const char* escaped_into = nullptr;
    };

    /**
     * @brief Count worst-case uses of the linear binding @p name within @p body.
     *
     * See the implementation for the decidable fragment and the accounting
     * rules (max across mutually-exclusive `if` branches, sum across sequenced
     * and short-circuit forms, alias propagation through `let`, shadowing).
     */
    LinearUseAnalysis analyzeLinearUses(const eshkol_ast_t* body,
                                        const std::string& name) const;

    /**
     * @brief As analyzeLinearUses(), over a REGION of expressions evaluated in
     *        sequence rather than a single body.
     *
     * A `let` binding's scope is not just the body: the values of every LATER
     * binding are evaluated in it too, and that is where a chained alias
     * (`(let* ((a q) (b a)) …)`) consumes the earlier one.
     */
    LinearUseAnalysis analyzeLinearUses(const std::vector<const eshkol_ast_t*>& region,
                                        const std::string& name) const;

    /**
     * @brief Enforce use-exactly-once for each name in @p linear_names over
     *        @p body, reporting violations at @p site.
     *
     * Fatal (reportLinearViolation) when analyzeLinearUses() reaches a verdict;
     * a warning naming the undecidable form otherwise, so the boundary of what
     * is enforced is visible in the build log rather than only in the docs.
     */
    void enforceLinearBindings(const std::vector<std::string>& linear_names,
                               const eshkol_ast_t* body,
                               const eshkol_ast_t* site,
                               bool strict = false);

    /** As enforceLinearBindings(), but each name carries its own scope region. */
    void enforceLinearRegions(
        const std::vector<std::pair<std::string, std::vector<const eshkol_ast_t*>>>& regions,
        const eshkol_ast_t* site,
        bool strict = false);

    /**
     * Turn one analysis verdict into the right diagnostic (or none).
     * @p strict (session endpoints, one-shot closures; ADR-0046) also
     * requires a use on every path and treats an undecidable body as a
     * violation rather than a warning.
     */
    void reportLinearVerdict(const std::string& name,
                             const LinearUseAnalysis& verdict,
                             const eshkol_ast_t* site,
                             bool strict = false);

    /**
     * Mark parameter @p index of the named let whose operation payload is
     * @p named_let_op as an enforced linear binder: aliasing a tracked value
     * into it counts as one use (the loop owns it from then on).
     */
    void markEnforcedLoopParam(const void* named_let_op, size_t index) {
        enforced_loop_params_[named_let_op].insert(index);
    }

    // === Structural layer (ADR-0046: rows, higher rank, sessions) ===

    /**
     * Give the structural layer the whole program before the first form is
     * checked, so forward references to structurally typed definitions
     * resolve. Optional: without it (the REPL) forms are taken one by one.
     */
    void beginProgram(const eshkol_ast_t* asts, size_t num_asts);

    /**
     * Structural enforcement point: a program the structural layer has
     * proven ill-typed (a row, rank or protocol violation). Fatal in every
     * mode except `--unsafe`, exactly like reportLinearViolation().
     */
    void reportStructuralViolation(const std::string& msg, const eshkol_ast_t* node = nullptr);
    /** True if any structural violation was reported. */
    bool hasStructuralViolations() const { return structural_violations_ > 0; }
    /** Number of structural violations reported. */
    size_t structuralViolations() const { return structural_violations_; }
    /** The structural layer of this checker. */
    StructuralChecker& structural();

    ~TypeChecker();

    /** Append " (line L:C)" for @p node when it carries a plausible position. */
    static void appendLocation(std::string& msg, const eshkol_ast_t* node);

private:
    bool strict_types_ = false;
    bool unsafe_mode_ = false;
    size_t linearity_violations_ = 0;
    size_t hott_rejections_ = 0;
    size_t structural_violations_ = 0;
    std::map<const void*, std::set<size_t>> enforced_loop_params_;
    std::unique_ptr<StructuralChecker> structural_;
    size_t obligation_violations_ = 0;

    // ---- Bidirectional checking and dependent types (ADR-0042) ----------

    /**
     * Where an expected type comes from. The label prefixes the diagnostic
     * ("argument 1 of 'area'", "return value of 'f'"); `numeric` lets a value
     * of the numeric tower flow to any numeric slot (argument positions);
     * `cast` judges leaves by castability (the `the` ascription).
     */
    struct CheckSite {
        std::string label;
        bool numeric = false;
        bool cast = false;
    };

    /**
     * The precise type each node was synthesized at. The AST keeps the erased
     * codegen representation (codegenReprOf); checking judges the precise one.
     */
    std::map<const eshkol_ast_t*, TypeId> precise_types_;
    /** While > 0, synthesis records precise types but leaves the AST untouched. */
    size_t ast_write_suppressed_ = 0;
    /**
     * Stability of index variables. A binding's Free term stands for its
     * value only while the binding is not assigned. `set!` of a variable
     * marks its stamp assigned: it no longer denotes an index, and if a
     * written annotation already used it, the assignment is an obligation
     * failure (ADR-0004 invariant 3: only stable terms occur in types).
     */
    std::set<uint64_t> assigned_stamps_;
    std::set<uint64_t> annotated_stamps_;
    /** @p t with any index variable of the innermost scope erased (it is leaving scope). */
    TypeId closeOverScope(TypeId t);
    /** Note `set!` of @p name at @p site against its index term, if any. */
    void noteAssignment(const std::string& name, const eshkol_ast_t* site);
    /** Types declared by `(: name type)` and not yet consumed by a define. */
    std::map<std::string, TypeId> declared_types_;
    /** Every diagnostic line emitted so far (checking passes add only new ones). */
    std::set<std::string> emitted_diagnostics_;
    /** Depth of check passes whose new diagnostics are deduplicated against emitted ones. */
    size_t dedupe_depth_ = 0;

    /** Record @p result as the type of @p expr (side table, and the AST unless suppressed). */
    TypeCheckResult record(eshkol_ast_t* expr, TypeCheckResult result);
    /** The precise type @p expr was last synthesized at (Value if never). */
    TypeId preciseTypeOf(const eshkol_ast_t* expr) const;

    /** True if @p t is or contains a dependent (term-backed) type. */
    bool involvesDependentType(TypeId t) const;
    /** Report that a value of @p actual reached a slot of @p expected, at the right severity. */
    void reportFlowFailure(const eshkol_ast_t* node, const std::string& label,
                           TypeId expected, TypeId actual, const CheckSite& site);
    /** True if the flow fails only in its dependent part (indices, universes). */
    bool isDependentFailure(TypeId actual, TypeId expected, const CheckSite& site) const;
    /** Whether a value of @p actual may flow where @p site expects @p expected. */
    bool flowAccepted(TypeId actual, TypeId expected, const CheckSite& site) const;

    /**
     * The checking judgment's tail rule: every expression whose value becomes
     * the value of @p expr (the branches of if/cond/case/when/unless, the last
     * expression of a body) is judged against @p expected, using the precise
     * types synthesis recorded. Reports at the leaf that does not fit.
     * Returns the number of leaves reported.
     */
    size_t judgeTails(const eshkol_ast_t* expr, TypeId expected, const CheckSite& site);
    /** judgeTails() for one leaf, including element-wise checks of constructors. */
    size_t judgeLeaf(const eshkol_ast_t* leaf, TypeId expected, const CheckSite& site);

    /**
     * Check a lambda against an expected function type: its parameters take
     * the expected domains and its body is checked against the codomain. Run
     * after the lambda was synthesized; the pass leaves the AST untouched and
     * adds only diagnostics the synthesis did not already make.
     */
    ContinuationTask<TypeCheckResult> checkLambdaAgainst(eshkol_ast_t* expr, TypeId expected,
                                                         const CheckSite& site);
    /** checkLambdaAgainst() for a function define checked against its declaration. */
    ContinuationTask<TypeCheckResult> checkDefineAgainst(eshkol_ast_t* expr, TypeId expected,
                                                         const CheckSite& site);
    /** The shared check pass of an abstraction (parameters, annotations, body). */
    ContinuationTask<TypeCheckResult> checkAbstractionAgainst(
        const eshkol_ast_t* parameters, uint64_t num_params, hott_type_expr_t* const* annotations,
        eshkol_ast_t* body, TypeId expected, const CheckSite& site, std::string what);

    /** The index term @p expr denotes, when it is a stable, pure index expression. */
    std::optional<TermRef> indexTermOf(const eshkol_ast_t* expr);
    /** Bind @p name's index term when it is stable; @p scope_body is where it could be assigned. */
    void bindStableTerm(const std::string& name, const eshkol_ast_t* scope_body,
                        std::optional<TermRef> definition);

    /** Where a phrase of a type expression sits: a type, an index, or either. */
    enum class TermPosition { Type, Index, Either };
    /** Resolution state: Pi/Sigma binders in scope, family arguments, implicit index variables. */
    struct ResolveEnv {
        std::vector<std::string> binders;                      // innermost last
        std::map<std::string, std::pair<TermRef, size_t>> args; // family parameter -> (term, depth)
        bool allow_implicit = false;
        std::vector<std::pair<std::string, uint64_t>>* implicits = nullptr;
        size_t alias_depth = 0;
        const eshkol_ast_t* site = nullptr;                    // for diagnostics
    };
    /** Resolve a type expression to a core term (ADR-0042). kNoTerm when ill-formed (reported). */
    TermRef resolveTerm(const hott_type_expr_t* type_expr, ResolveEnv& env, TermPosition pos);
    /** True if @p e, in an argument position of undeclared sort, denotes an index. */
    bool phraseIsIndex(const hott_type_expr_t* e, ResolveEnv& env);
    /** The node a type expression being resolved belongs to (for diagnostics). */
    const eshkol_ast_t* resolve_site_ = nullptr;
    /** Sets resolve_site_ for the lifetime of the guard. */
    struct ResolveSiteGuard {
        ResolveSiteGuard(TypeChecker& c, const eshkol_ast_t* site) : c_(c), saved_(c.resolve_site_) {
            c_.resolve_site_ = site;
        }
        ~ResolveSiteGuard() { c_.resolve_site_ = saved_; }
        TypeChecker& c_;
        const eshkol_ast_t* saved_;
    };
    /** True if the type expression uses the dependent type language. */
    bool usesDependentSyntax(const hott_type_expr_t* type_expr) const;
    /** The pre-ADR-0042 resolution of a type expression (no dependent syntax). */
    TypeId resolveNominalType(const hott_type_expr_t* type_expr);

    /**
     * A function signature resolved as a dependent telescope: parameter types
     * as seen in the body (mentioning the parameters' own terms), the
     * function's closed type, and the implicit index variables it quantifies.
     */
    struct Signature {
        std::vector<TypeId> param_types;
        std::vector<std::optional<TermRef>> param_terms;
        std::vector<uint64_t> stamps;                            // per parameter
        std::vector<std::pair<std::string, uint64_t>> implicits;
        std::optional<TermRef> return_term;                      // inner return type, if declared
        bool dependent = false;
    };
    /**
     * Resolve a signature. Parameter annotations are resolved left to right
     * in a scope where earlier parameters are bound; an index variable no
     * parameter binds becomes an implicit binder.
     */
    Signature resolveSignature(const eshkol_ast_t* params, uint64_t num_params,
                               hott_type_expr_t* const* param_types,
                               const hott_type_expr_t* return_type, const eshkol_ast_t* site);
    /** The closed type of a dependent signature with result @p result_inner. */
    TypeId closeSignature(const Signature& sig, TypeId result_inner, bool variadic);
    /** Bind a signature's parameters (and implicit index variables) in the current scope. */
    void bindSignature(const Signature& sig, const eshkol_ast_t* params, uint64_t num_params,
                       const eshkol_ast_t* body, std::vector<std::string>& linear_params);

    /** Application of a callee whose type is a dependent Pi. */
    TypeId applyDependent(TypeId callee, const eshkol_ast_t* expr,
                          const std::vector<TypeCheckResult>& arg_types,
                          const std::string& callee_name);
    TypeEnvironment& env_;
    Context ctx_;
    BorrowChecker borrow_;
    UnsafeContext unsafe_;
    std::vector<TypeCheckResult> errors_;
    // Quantum signatures (ADR-0048): core.quantum primitives and every
    // definition whose annotations mention qreg/qidx/qregion.
    quantum::Registry quantum_;
    // Post-Cubical metavariable store (ADR-0066): Miller pattern unification
    // with occurs check for implicit arguments & directed interval constraints.
    post_cubical::MetaStore meta_store_;
public:
    post_cubical::MetaStore& metaStore() { return meta_store_; }
    const post_cubical::MetaStore& metaStore() const { return meta_store_; }

    /** Validate directed interval lifetime ordering r1 ⊑ r2 in monotone lattice 2. */
    bool checkDirectedOrder(const post_cubical::DirFormula& lhs,
                            const post_cubical::DirFormula& rhs) const;

    /** TCB witness-checked reflection hooks (ADR-0066 Phase 5): verify an
     *  external algebraic/LP/interval certificate in O(witness) inside the
     *  type checker and record a type error if the witness is invalid/forged. */
    bool verifyGroebnerWitness(const eshkol::types::ExactPoly& target,
                               const std::vector<eshkol::types::ExactPoly>& generators,
                               const std::vector<eshkol::types::ExactPoly>& cofactors);
    bool verifyFarkasWitness(const std::vector<std::vector<eshkol::types::ExactRat>>& A,
                             const std::vector<eshkol::types::ExactRat>& b,
                             const std::vector<eshkol::types::ExactRat>& y);
    bool verifyIntervalWitness(eshkol::types::ExactRat inner_lo,
                               eshkol::types::ExactRat inner_hi,
                               eshkol::types::ExactRat outer_lo,
                               eshkol::types::ExactRat outer_hi);
private:
    /** Fatal reporter handed to the quantum checks. */
    quantum::ViolationReporter quantumReporter();
    /** A linear value computed and dropped in a sequence is a discard. */
    void reportDiscardedLinear(TypeId type, const eshkol_ast_t* node);

    // Named-let parameter widening (see synthesizeLetTask()). A named let's
    // loop parameters are typed by the join of every value the loop carries in
    // them -- the seed and each recursive call's argument -- not by the seed
    // alone. One frame per named let whose body is being synthesized; a call
    // that resolves to the frame's own loop binding records its argument types.
    //
    // The same frame serves the result fixpoint of every recursive procedure
    // (a named let, a function define, a letrec lambda): while its result is
    // being inferred the procedure is bound with result Never, and `uses`
    // counts the references that resolved to that binding. A pass nothing
    // referred to cannot have depended on the guessed result.
    struct LoopFrame {
        std::string name;
        size_t scope_index;                        // scope the loop name is bound in
        TypeId loop_type;                          // signature the body is checked against
        std::vector<std::vector<TypeId>> args;     // per parameter: types supplied by calls
        size_t uses = 0;                           // references resolving to loop_type
    };
    std::vector<LoopFrame> loop_frames_;

    /** Record a reference to @p name bound at @p bound against the innermost frame of that name. */
    void noteRecursiveUse(const std::string& name, TypeId bound);

    /** Everything a speculative pass records, so a discarded pass can be undone. */
    struct SpeculationMark {
        size_t errors;
        size_t deferred;
        size_t linearity;
        std::map<std::string, int> linear_usage;
        size_t obligations = 0;
    };
    SpeculationMark markSpeculation() const;
    /** Undo what the pass since @p mark recorded. */
    void rollbackSpeculation(const SpeculationMark& mark);
    /** Keep the pass since @p mark, printing its held diagnostics unless an enclosing pass still decides. */
    void releaseSpeculation(const SpeculationMark& mark);
    /**
     * The result type a recursive procedure's next pass is checked against:
     * the join of the current guess with the body type, or Value once the
     * guess stays Never (no path returns) or the pass budget is spent.
     */
    TypeId nextRecursionResult(TypeId current, TypeId body, size_t pass) const;

    // Diagnostics produced while a named-let body is synthesized against a
    // signature that may still widen are held back, and only the pass that
    // reaches the fixpoint releases them. Depth > 0 means "inside such a pass";
    // nested passes append to the same buffer, so an inner loop's released
    // diagnostics stay subject to the outer loop's decision.
    size_t speculation_depth_ = 0;
    std::vector<std::string> deferred_diagnostics_;

    // `??` holes (ADR-0052): the observer, and the expected types recorded by
    // expectAt() for hole nodes, keyed by node.
    HoleObserver* hole_observer_ = nullptr;
    std::map<const eshkol_ast_t*, TypeId> hole_goals_;
    TypeCheckResult reportHole(eshkol_ast_t* expr, TypeId expected);
    /** Print one diagnostic line to stderr, or hold it while speculating. */
    void emitDiagnostic(const std::string& line);

    ContinuationTask<TypeCheckResult> synthesizeTask(eshkol_ast_t* expr);
    ContinuationTask<TypeCheckResult> checkTask(eshkol_ast_t* expr, TypeId expected);

    // === Synthesis Helpers ===

    TypeCheckResult synthesizeLiteral(eshkol_ast_t* expr);
    TypeCheckResult synthesizeVariable(eshkol_ast_t* expr);
    ContinuationTask<TypeCheckResult> synthesizeOperationTask(eshkol_ast_t* expr);
    ContinuationTask<TypeCheckResult> synthesizeLambdaTask(eshkol_ast_t* expr);
    ContinuationTask<TypeCheckResult> synthesizeApplicationTask(eshkol_ast_t* expr);
    ContinuationTask<TypeCheckResult> synthesizeDefineTask(eshkol_ast_t* expr);
    ContinuationTask<TypeCheckResult> synthesizeLetTask(eshkol_ast_t* expr);
    /** A letrec lambda bound under @p name: its result is the least fixpoint over its self-calls. */
    ContinuationTask<TypeCheckResult> synthesizeRecursiveLambdaTask(const std::string& name,
                                                                    eshkol_ast_t* expr);
    ContinuationTask<TypeCheckResult> synthesizeIfTask(eshkol_ast_t* expr);

    // === Control and binding forms (every evaluated subexpression is checked) ===

    /** `cond`: tests as a ladder, each body in its own scope; result joins the bodies (+ Boolean without else). */
    ContinuationTask<TypeCheckResult> synthesizeCondTask(eshkol_ast_t* expr);
    /** `case`: the key once, each body in its own scope; result joins the bodies (+ Boolean without else). */
    ContinuationTask<TypeCheckResult> synthesizeCaseTask(eshkol_ast_t* expr);
    /** `when` / `unless`: test, then the body in its own scope; result joins the body with Boolean. */
    ContinuationTask<TypeCheckResult> synthesizeWhenUnlessTask(eshkol_ast_t* expr);
    /** `do`: each loop variable is the fixpoint join of its init and its step. */
    ContinuationTask<TypeCheckResult> synthesizeDoTask(eshkol_ast_t* expr);
    /** `guard`: body, then handler clauses with the condition variable bound to Value. */
    ContinuationTask<TypeCheckResult> synthesizeGuardTask(eshkol_ast_t* expr);
    /** `match`: scrutinee once, each clause in its own scope with its pattern variables bound. */
    ContinuationTask<TypeCheckResult> synthesizeMatchTask(eshkol_ast_t* expr);
    /** `and` / `or`: every operand; `and` refines later operands by earlier predicates. */
    ContinuationTask<TypeCheckResult> synthesizeAndOrTask(eshkol_ast_t* expr);
    /** `let-values` / `let*-values`: producers, then the body with the variables bound to Value. */
    ContinuationTask<TypeCheckResult> synthesizeLetValuesTask(eshkol_ast_t* expr);
    /** A clause ladder shared by cond and guard; appends one result type per clause taken. */
    ContinuationTask<TypeCheckResult> synthesizeClauseLadderTask(eshkol_ast_t* clauses, uint64_t count,
                                                                 std::vector<TypeId>& results,
                                                                 bool& has_else);
    /** One clause body: empty yields @p test_type, `=> receiver` the receiver's codomain. */
    ContinuationTask<TypeCheckResult> synthesizeClauseBodyTask(eshkol_ast_t* body, uint64_t count,
                                                               TypeId test_type);
    /** Expressions run in sequence; the last one's type, @p empty_type if none. Never fails. */
    ContinuationTask<TypeCheckResult> synthesizeSequenceTask(eshkol_ast_t* exprs, uint64_t count,
                                                             TypeId empty_type);
    /** The unquote escapes of a quasiquote template at nesting level @p depth. */
    ContinuationTask<TypeCheckResult> synthesizeQuasiTemplateTask(eshkol_ast_t* node, int depth);
    /** The predicate expressions inside a match pattern. */
    ContinuationTask<TypeCheckResult> synthesizePatternExpressionsTask(const eshkol_pattern_t* pattern);
    /** Bind the variables a match pattern binds, given the type of the value it matches. */
    void bindPatternVariables(const eshkol_pattern_t* pattern, TypeId matched);
    /** Least common supertype of branch result types; Value when any is Value or none is shared; Never is the identity. */
    TypeId joinBranchTypes(const std::vector<TypeId>& types) const;
    /** Result of applying a value of type @p callee: its codomain, or Value. */
    TypeId applicationResultOf(TypeId callee) const;

    // === Checking Helpers ===

    // === Type Operations ===

    /**
     * Check if a type is a function type and extract domain/codomain
     */
    bool isFunctionType(TypeId type, TypeId& domain, TypeId& codomain) const;

    /**
     * Unify two types (for type inference)
     */
    bool unify(TypeId a, TypeId b);

    // === Error Reporting ===

    void addError(const std::string& msg, int line = 0, int col = 0);
    void addTypeMismatch(TypeId expected, TypeId actual, int line = 0, int col = 0);
};

/**
 * Type check a complete program (list of top-level definitions)
 *
 * @param env The type environment
 * @param asts Array of top-level ASTs
 * @param num_asts Number of ASTs
 * @param strict If true, abort on first error; if false, collect all errors
 * @return Vector of type check results (errors)
 */
std::vector<TypeCheckResult> typeCheckProgram(
    TypeEnvironment& env,
    eshkol_ast_t* asts,
    size_t num_asts,
    bool strict = false);

} // namespace eshkol::hott

#endif // ESHKOL_TYPE_CHECKER_H
