/**
 * @file type_checker.cpp
 * @brief Implementation of bidirectional type checking for Eshkol's HoTT type system
 */

#include <set>
#include "../core/taylor_opcodes.h"
#include "eshkol/types/type_checker.h"
#include "eshkol/types/hott_forms.h"
#include "eshkol/types/structural_checker.h"
#include <eshkol/frontend/ast_strings.h>
#include <eshkol/frontend/differentiation_graph.h>
#include <eshkol/frontend/syntax_color.h>
#include <eshkol/frontend/diagnostic.h>
#include "eshkol/types/type_relation.h"
#include "../../lib/core/arena_memory.h"
#include <cstdio>
#include <sstream>
#include <cstring>
#include <cstdlib>

namespace eshkol::hott {

// ============================================================================
// Context Implementation
// ============================================================================

/**
 * @brief Construct a type-checking context, seeding it with a single global scope.
 */
Context::Context() {
    // Start with global scope
    scopes_.push_back({});
    term_scopes_.push_back({});
    linear_scope_saves_.push_back({});
}

/**
 * @brief Push a new, empty variable-binding scope onto the scope stack.
 */
void Context::pushScope() {
    scopes_.push_back({});
    term_scopes_.push_back({});
    linear_scope_saves_.push_back({});
}

/**
 * @brief Pop the innermost variable-binding scope, discarding its bindings.
 *
 * The outermost (global) scope is never popped, so the scope stack always
 * has at least one entry.
 */
void Context::popScope() {
    if (scopes_.size() > 1) {
        // Tear down this scope's linear tracking so linear variables — and their
        // over/under-use diagnostics — do not leak into sibling defines/lambdas
        // (#320). A binding that shadowed an outer linear variable restores the
        // outer usage count; a fresh binding is removed outright. Usage of a
        // non-shadowed outer linear variable is left intact so it still
        // propagates up to the enclosing scope's constraint check.
        auto& saves = linear_scope_saves_.back();
        for (auto it = saves.rbegin(); it != saves.rend(); ++it) {
            if (it->had_prior) {
                linear_usage_count_[it->name] = it->prior_count;
            } else {
                linear_vars_.erase(it->name);
                linear_usage_count_.erase(it->name);
            }
        }
        linear_scope_saves_.pop_back();
        scopes_.pop_back();
        term_scopes_.pop_back();
    }
}

/**
 * @brief Bind @p name to @p type in the innermost (current) scope.
 *
 * If @p name is already bound in the innermost scope, the previous binding
 * is shadowed/overwritten.
 */
void Context::bind(const std::string& name, TypeId type) {
    if (!scopes_.empty()) {
        scopes_.back()[name] = type;
    }
}

void Context::bindTerm(const std::string& name, TermRef term) {
    if (!term_scopes_.empty()) term_scopes_.back()[name] = term;
}

std::optional<TermRef> Context::lookupTerm(const std::string& name) const {
    // The innermost scope that mentions the name decides: a plain binding
    // there hides any outer index term.
    for (size_t i = scopes_.size(); i-- > 0;) {
        auto term = term_scopes_[i].find(name);
        if (term != term_scopes_[i].end()) return term->second;
        if (scopes_[i].count(name)) return std::nullopt;
    }
    return std::nullopt;
}

void Context::dropTerm(const std::string& name) {
    if (!term_scopes_.empty()) term_scopes_.back().erase(name);
}

void Context::defineTypeAliasKinds(const std::string& name,
                                   std::vector<hott_type_expr_t*> kinds) {
    type_alias_kinds_[name] = std::move(kinds);
}

const std::vector<hott_type_expr_t*>& Context::getTypeAliasKinds(const std::string& name) const {
    auto it = type_alias_kinds_.find(name);
    return it != type_alias_kinds_.end() ? it->second : empty_kinds_;
}

/**
 * @brief Look up the type bound to @p name, searching from the innermost
 * scope outward to the global scope.
 * @return The bound TypeId, or std::nullopt if @p name is not bound in any
 * scope.
 */
std::optional<TypeId> Context::lookup(const std::string& name) const {
    // Search from innermost to outermost scope
    for (auto it = scopes_.rbegin(); it != scopes_.rend(); ++it) {
        auto found = it->find(name);
        if (found != it->end()) {
            return found->second;
        }
    }
    return std::nullopt;
}

/**
 * @brief Index (0 = global) of the innermost scope binding @p name — the
 * binding lookup() resolves to — or std::nullopt if @p name is unbound.
 */
std::optional<size_t> Context::bindingScopeOf(const std::string& name) const {
    for (size_t i = scopes_.size(); i-- > 0;) {
        if (scopes_[i].count(name)) return i;
    }
    return std::nullopt;
}

/**
 * @brief Every visible binding, innermost first, each name once (its
 * innermost binding), with the index of the scope that binds it.
 */
std::vector<std::tuple<std::string, TypeId, size_t>> Context::visibleBindings() const {
    std::vector<std::tuple<std::string, TypeId, size_t>> out;
    std::set<std::string> seen;
    for (size_t i = scopes_.size(); i-- > 0;) {
        for (const auto& kv : scopes_[i]) {
            if (seen.insert(kv.first).second) out.emplace_back(kv.first, kv.second, i);
        }
    }
    return out;
}

bool isSynthesisHole(const eshkol_ast_t* expr) {
    return expr && expr->type == ESHKOL_VAR && expr->variable.id &&
           std::strcmp(expr->variable.id, "??") == 0;
}

/**
 * @brief Register a type alias introduced by a `define-type` form.
 *
 * Records @p type_expr under @p name so later references to @p name resolve
 * to it. If @p params is non-empty, @p name is also recorded as a
 * parameterized (generic) alias, e.g. `(define-type (MyList a) (list a))`.
 */
void Context::defineTypeAlias(const std::string& name, hott_type_expr_t* type_expr,
                              const std::vector<std::string>& params) {
    type_aliases_[name] = type_expr;
    // Store parameters for parameterized type aliases (e.g., (define-type (MyList a) (list a)))
    if (!params.empty()) {
        type_alias_params_[name] = params;
    }
}

/**
 * @brief True if the type alias @p name was declared with formal type parameters.
 */
bool Context::hasTypeAliasParams(const std::string& name) const {
    return type_alias_params_.find(name) != type_alias_params_.end();
}

/**
 * @brief Get the formal type parameter names for the parameterized type alias @p name.
 * @return The declared parameter names, or a reference to an empty vector if
 * @p name has no parameters (or is not a known alias).
 */
const std::vector<std::string>& Context::getTypeAliasParams(const std::string& name) const {
    auto it = type_alias_params_.find(name);
    if (it != type_alias_params_.end()) {
        return it->second;
    }
    return empty_params_;
}

/**
 * @brief Look up the type expression registered for the type alias @p name.
 * @return The alias's type expression, or std::nullopt if @p name is not a
 * known alias.
 */
std::optional<hott_type_expr_t*> Context::lookupTypeAlias(const std::string& name) const {
    auto found = type_aliases_.find(name);
    if (found != type_aliases_.end()) {
        return found->second;
    }
    return std::nullopt;
}

/**
 * @brief Allocate a zero-initialized hott_type_expr_t of the given @p kind from the global arena.
 * @return The new type expression with `kind` set (and all other fields
 * zeroed), or nullptr if arena allocation fails.
 */
static hott_type_expr_t* allocTypeExpr(hott_type_kind_t kind) {
    void* mem = arena_allocate_zeroed(get_global_arena(), sizeof(hott_type_expr_t));
    hott_type_expr_t* type = (hott_type_expr_t*)mem;
    if (type) type->kind = kind;
    return type;
}

/**
 * @brief Recursively substitute type variables in @p type_expr per @p substitutions.
 *
 * Deep-copies @p type_expr, replacing any HOTT_TYPE_VAR node whose name is a
 * key of @p substitutions with a copy of the corresponding replacement type
 * (falling back to copying the variable itself if unmapped). For
 * HOTT_TYPE_FORALL, the variables bound by the forall are removed from the
 * substitution map before recursing into its body so bound variables are not
 * accidentally captured/replaced. Used to instantiate parameterized type
 * aliases (see Context::instantiateTypeAlias).
 * @return A freshly allocated type expression with substitutions applied, or
 * nullptr if @p type_expr is nullptr.
 */
static hott_type_expr_t* substituteTypeVars(
    const hott_type_expr_t* type_expr,
    const std::map<std::string, hott_type_expr_t*>& substitutions) {
    if (!type_expr) return nullptr;

    // Check if this is a type variable that needs substitution
    if (type_expr->kind == HOTT_TYPE_VAR && type_expr->var_name) {
        auto it = substitutions.find(type_expr->var_name);
        if (it != substitutions.end()) {
            // Return a copy of the substituted type
            return hott_copy_type_expr(it->second);
        }
        // Not in substitutions, return a copy of the original
        return hott_copy_type_expr(type_expr);
    }

    // Create a new type expression with substituted children
    hott_type_expr_t* result = allocTypeExpr(type_expr->kind);

    switch (type_expr->kind) {
        case HOTT_TYPE_VAR:
            // Already handled above, but needed for completeness
            result->var_name = type_expr->var_name ? eshkol_ast_strdup(type_expr->var_name) : nullptr;
            break;

        case HOTT_TYPE_ARROW:
            if (type_expr->arrow.num_params > 0 && type_expr->arrow.param_types) {
                result->arrow.param_types = (hott_type_expr_t**)arena_allocate(get_global_arena(),
                    type_expr->arrow.num_params * sizeof(hott_type_expr_t*));
                for (uint64_t i = 0; i < type_expr->arrow.num_params; i++) {
                    result->arrow.param_types[i] = substituteTypeVars(
                        type_expr->arrow.param_types[i], substitutions);
                }
            }
            result->arrow.num_params = type_expr->arrow.num_params;
            result->arrow.return_type = substituteTypeVars(
                type_expr->arrow.return_type, substitutions);
            break;

        case HOTT_TYPE_FORALL:
            // For forall types, we need to be careful not to substitute bound variables
            if (type_expr->forall.num_vars > 0 && type_expr->forall.type_vars) {
                result->forall.type_vars = (char**)arena_allocate(get_global_arena(),
                    type_expr->forall.num_vars * sizeof(char*));
                // Create a modified substitution map excluding bound variables
                std::map<std::string, hott_type_expr_t*> inner_subst = substitutions;
                for (uint64_t i = 0; i < type_expr->forall.num_vars; i++) {
                    result->forall.type_vars[i] = eshkol_ast_strdup(type_expr->forall.type_vars[i]);
                    inner_subst.erase(type_expr->forall.type_vars[i]);
                }
                result->forall.num_vars = type_expr->forall.num_vars;
                result->forall.body = substituteTypeVars(type_expr->forall.body, inner_subst);
            } else {
                result->forall.num_vars = 0;
                result->forall.type_vars = nullptr;
                result->forall.body = substituteTypeVars(type_expr->forall.body, substitutions);
            }
            break;

        case HOTT_TYPE_LIST:
        case HOTT_TYPE_VECTOR:
        case HOTT_TYPE_TENSOR:
        case HOTT_TYPE_POINTER:
            result->container.element_type = substituteTypeVars(
                type_expr->container.element_type, substitutions);
            break;

        case HOTT_TYPE_PAIR:
        case HOTT_TYPE_PRODUCT:
            result->pair.left = substituteTypeVars(type_expr->pair.left, substitutions);
            result->pair.right = substituteTypeVars(type_expr->pair.right, substitutions);
            break;

        case HOTT_TYPE_SUM:
            result->sum.left = substituteTypeVars(type_expr->sum.left, substitutions);
            result->sum.right = substituteTypeVars(type_expr->sum.right, substitutions);
            break;

        case HOTT_TYPE_UNIVERSE:
            result->universe.level = type_expr->universe.level;
            break;

        case HOTT_TYPE_REFINE:
            result->refine.base = substituteTypeVars(type_expr->refine.base, substitutions);
            result->refine.binder = type_expr->refine.binder;
            result->refine.predicate = type_expr->refine.predicate;
            break;

        default:
            // Primitive types have no additional data to substitute
            break;
    }

    return result;
}

/**
 * @brief Instantiate the parameterized type alias @p name with concrete type arguments.
 *
 * Looks up @p name's registered type expression and formal parameters, binds
 * each formal parameter to the corresponding entry of @p type_args (pairing
 * up to `min(params.size(), type_args.size())`), and returns the result of
 * substituting those bindings into the alias body via substituteTypeVars().
 * If @p name has no declared parameters, a plain copy of the alias's type
 * expression is returned.
 * @return The instantiated type expression, or nullptr if @p name is not a
 * known type alias.
 */
hott_type_expr_t* Context::instantiateTypeAlias(
    const std::string& name,
    const std::vector<hott_type_expr_t*>& type_args) const {

    // Look up the type alias
    auto alias_it = type_aliases_.find(name);
    if (alias_it == type_aliases_.end()) {
        return nullptr;  // Alias not found
    }

    // Look up the type parameters
    auto params_it = type_alias_params_.find(name);
    if (params_it == type_alias_params_.end()) {
        // No parameters - just return a copy of the alias
        return hott_copy_type_expr(alias_it->second);
    }

    const std::vector<std::string>& params = params_it->second;

    // Build substitution map
    std::map<std::string, hott_type_expr_t*> substitutions;
    size_t num_to_substitute = std::min(params.size(), type_args.size());
    for (size_t i = 0; i < num_to_substitute; i++) {
        substitutions[params[i]] = type_args[i];
    }

    // Perform substitution
    return substituteTypeVars(alias_it->second, substitutions);
}

// ============================================================================
// LinearContext Implementation
// ============================================================================

/**
 * @brief Declare @p name as a tracked linear variable, starting in the Unused state.
 */
void LinearContext::declareLinear(const std::string& name) {
    linear_vars_.insert(name);
    usage_[name] = Usage::Unused;
}

/**
 * @brief Record a use of @p name, advancing its usage state.
 *
 * No-op if @p name is not a declared linear variable. Otherwise transitions
 * Unused -> UsedOnce on the first use, and UsedOnce/UsedMultiple ->
 * UsedMultiple on any subsequent use, so a linearity violation (used more
 * than once) is detectable later via getOverused()/checkAllUsedOnce().
 */
void LinearContext::use(const std::string& name) {
    if (linear_vars_.count(name) == 0) return;

    auto& u = usage_[name];
    if (u == Usage::Unused) {
        u = Usage::UsedOnce;
    } else {
        u = Usage::UsedMultiple;
    }
}

/**
 * @brief Check that every declared linear variable was used exactly once.
 * @return True if all tracked variables are in the UsedOnce state; false if
 * any is Unused or UsedMultiple.
 */
bool LinearContext::checkAllUsedOnce() const {
    for (const auto& name : linear_vars_) {
        auto it = usage_.find(name);
        if (it == usage_.end() || it->second != Usage::UsedOnce) {
            return false;
        }
    }
    return true;
}

/**
 * @brief Get the names of declared linear variables that were never used.
 * @return Names currently in the Unused usage state.
 */
std::vector<std::string> LinearContext::getUnused() const {
    std::vector<std::string> result;
    for (const auto& name : linear_vars_) {
        auto it = usage_.find(name);
        if (it == usage_.end() || it->second == Usage::Unused) {
            result.push_back(name);
        }
    }
    return result;
}

/**
 * @brief Get the names of declared linear variables that were used more than once.
 * @return Names currently in the UsedMultiple usage state.
 */
std::vector<std::string> LinearContext::getOverused() const {
    std::vector<std::string> result;
    for (const auto& name : linear_vars_) {
        auto it = usage_.find(name);
        if (it != usage_.end() && it->second == Usage::UsedMultiple) {
            result.push_back(name);
        }
    }
    return result;
}

/**
 * @brief Mark @p name as fully consumed (must be used exactly once).
 *
 * Semantically delegates to use(); provided as a clearer-named API entry
 * point for call sites that consume a linear variable outright.
 */
void LinearContext::consume(const std::string& name) {
    // Mark as used exactly once (same as use() semantically, but clearer for API)
    use(name);
}

/**
 * @brief Get the current usage state of @p name.
 * @return The tracked Usage value, or Usage::Unused if @p name has no
 * recorded usage (including if it is not a declared linear variable).
 */
LinearContext::Usage LinearContext::getUsage(const std::string& name) const {
    auto it = usage_.find(name);
    if (it == usage_.end()) {
        return Usage::Unused;
    }
    return it->second;
}

/**
 * @brief True if @p name was declared via declareLinear().
 */
bool LinearContext::isLinear(const std::string& name) const {
    return linear_vars_.count(name) > 0;
}

// ============================================================================
// BorrowChecker Implementation (Phase 6.3)
// ============================================================================

/**
 * @brief Enter a new nested scope, incrementing the current scope depth.
 */
void BorrowChecker::pushScope() {
    current_scope_++;
}

/**
 * @brief Exit the current scope, checking that no borrows outlive it.
 *
 * For every tracked value whose BorrowInfo::scope_depth equals the scope
 * being popped and which still has an active shared or mutable borrow,
 * records a BorrowError::Kind::BorrowOutlivesValue error before decrementing
 * the scope depth. No-op if already at the outermost scope (depth 0).
 */
void BorrowChecker::popScope() {
    if (current_scope_ > 0) {
        // Check for borrows that outlive their scope
        for (auto& [name, info] : values_) {
            if (info.scope_depth == current_scope_ &&
                (info.borrow_count > 0 || info.has_mutable_borrow)) {
                addError(BorrowError::Kind::BorrowOutlivesValue, name,
                        "Borrow of '" + name + "' outlives its scope");
            }
        }
        current_scope_--;
    }
}

/**
 * @brief Declare @p name as a newly owned value in the current scope.
 *
 * Initializes (or resets) its BorrowInfo to BorrowState::Owned, no active
 * borrows, and BorrowInfo::scope_depth set to the current scope.
 */
void BorrowChecker::declareOwned(const std::string& name) {
    BorrowInfo info;
    info.state = BorrowState::Owned;
    info.scope_depth = current_scope_;
    values_[name] = info;
}

std::optional<BorrowChecker::BorrowError::Kind>
BorrowChecker::moveViolation(BorrowState state, bool active_loan) {
    if (state == BorrowState::Moved) return BorrowError::Kind::UseAfterMove;
    if (state == BorrowState::Dropped) return BorrowError::Kind::UseAfterDrop;
    if (active_loan) return BorrowError::Kind::MoveWhileBorrowed;
    return std::nullopt;
}

std::optional<BorrowChecker::BorrowError::Kind>
BorrowChecker::sharedBorrowViolation(BorrowState state, bool exclusive) {
    if (state == BorrowState::Moved) return BorrowError::Kind::UseAfterMove;
    if (state == BorrowState::Dropped) return BorrowError::Kind::UseAfterDrop;
    if (exclusive) return BorrowError::Kind::MutableBorrowWhileShared;
    return std::nullopt;
}

/**
 * @brief Attempt to move the value bound to @p name.
 *
 * Fails (recording the corresponding BorrowError) if @p name is unknown,
 * already moved (UseAfterMove), already dropped (UseAfterDrop), or has any
 * active shared/mutable borrow (MoveWhileBorrowed). On success, transitions
 * @p name's state to BorrowState::Moved.
 * @return True if the move succeeded; false otherwise.
 */
bool BorrowChecker::move(const std::string& name) {
    auto it = values_.find(name);
    if (it == values_.end()) {
        return false;
    }

    auto& info = it->second;

    if (auto issue = moveViolation(info.state, info.borrow_count || info.has_mutable_borrow)) {
        const char* reason = "currently borrowed";
        if (*issue == BorrowError::Kind::UseAfterMove) reason = "already moved";
        if (*issue == BorrowError::Kind::UseAfterDrop) reason = "already dropped";
        addError(*issue, name, "Cannot move '" + name + "': " + reason);
        return false;
    }

    info.state = BorrowState::Moved;
    return true;
}

/**
 * @brief Explicitly drop the value bound to @p name.
 *
 * Fails silently (returns false, no error recorded) if @p name is unknown or
 * already moved/dropped. Fails with a MoveWhileBorrowed error if @p name has
 * any active shared/mutable borrow. On success, transitions @p name's state
 * to BorrowState::Dropped.
 * @return True if the drop succeeded; false otherwise.
 */
bool BorrowChecker::drop(const std::string& name) {
    auto it = values_.find(name);
    if (it == values_.end()) {
        return false;
    }

    auto& info = it->second;

    if (info.state == BorrowState::Moved || info.state == BorrowState::Dropped) {
        return false;  // Already gone
    }

    if (info.borrow_count > 0 || info.has_mutable_borrow) {
        addError(BorrowError::Kind::MoveWhileBorrowed, name,
                "Cannot drop '" + name + "': currently borrowed");
        return false;
    }

    info.state = BorrowState::Dropped;
    return true;
}

/**
 * @brief Attempt to take an immutable (shared) borrow of @p name.
 *
 * Fails if @p name is unknown, already moved (UseAfterMove), already dropped
 * (UseAfterDrop), or currently has an active mutable borrow
 * (MutableBorrowWhileShared). On success, increments the shared borrow
 * count and, if the value was Owned, transitions it to BorrowedShared.
 * @return True if the borrow succeeded; false otherwise.
 */
bool BorrowChecker::borrowShared(const std::string& name) {
    auto it = values_.find(name);
    if (it == values_.end()) {
        return false;
    }

    auto& info = it->second;

    if (auto issue = sharedBorrowViolation(info.state, info.has_mutable_borrow)) {
        if (*issue == BorrowError::Kind::MutableBorrowWhileShared)
            addError(*issue, name, "Cannot create shared borrow of '" + name + "': mutable borrow active");
        else
            addError(*issue, name, "Cannot borrow '" + name +
                     (*issue == BorrowError::Kind::UseAfterMove ? "': already moved" : "': already dropped"));
        return false;
    }

    info.borrow_count++;
    if (info.state == BorrowState::Owned) {
        info.state = BorrowState::BorrowedShared;
    }
    return true;
}

/**
 * @brief Attempt to take an exclusive (mutable) borrow of @p name.
 *
 * Fails if @p name is unknown, already moved (UseAfterMove), already dropped
 * (UseAfterDrop), has any active shared borrows (MutableBorrowWhileShared),
 * or already has an active mutable borrow (DoubleMutableBorrow). On success,
 * sets BorrowInfo::has_mutable_borrow and transitions the state to
 * BorrowState::BorrowedMut.
 * @return True if the borrow succeeded; false otherwise.
 */
bool BorrowChecker::borrowMut(const std::string& name) {
    auto it = values_.find(name);
    if (it == values_.end()) {
        return false;
    }

    auto& info = it->second;

    if (info.state == BorrowState::Moved) {
        addError(BorrowError::Kind::UseAfterMove, name,
                "Cannot borrow '" + name + "': already moved");
        return false;
    }
    if (info.state == BorrowState::Dropped) {
        addError(BorrowError::Kind::UseAfterDrop, name,
                "Cannot borrow '" + name + "': already dropped");
        return false;
    }

    // Cannot create mutable borrow if any borrows exist
    if (info.borrow_count > 0) {
        addError(BorrowError::Kind::MutableBorrowWhileShared, name,
                "Cannot create mutable borrow of '" + name + "': shared borrows active");
        return false;
    }
    if (info.has_mutable_borrow) {
        addError(BorrowError::Kind::DoubleMutableBorrow, name,
                "Cannot create mutable borrow of '" + name + "': already mutably borrowed");
        return false;
    }

    info.has_mutable_borrow = true;
    info.state = BorrowState::BorrowedMut;
    return true;
}

/**
 * @brief End one active borrow of @p name (mutable borrow takes priority over shared).
 *
 * No-op if @p name is unknown. Releases the mutable borrow if one is active,
 * otherwise decrements the shared borrow count if positive. If no borrows
 * remain afterward, restores the state from BorrowedShared/BorrowedMut back
 * to BorrowState::Owned.
 */
void BorrowChecker::returnBorrow(const std::string& name) {
    auto it = values_.find(name);
    if (it == values_.end()) {
        return;
    }

    auto& info = it->second;

    if (info.has_mutable_borrow) {
        info.has_mutable_borrow = false;
    } else if (info.borrow_count > 0) {
        info.borrow_count--;
    }

    // Restore to Owned if no borrows remain
    if (!info.has_mutable_borrow && info.borrow_count == 0) {
        if (info.state == BorrowState::BorrowedShared ||
            info.state == BorrowState::BorrowedMut) {
            info.state = BorrowState::Owned;
        }
    }
}

/**
 * @brief Get the current BorrowState of @p name.
 * @return The tracked state, or BorrowState::Owned if @p name is not tracked
 * (treated as an untracked value that is assumed owned).
 */
BorrowState BorrowChecker::getState(const std::string& name) const {
    auto it = values_.find(name);
    if (it == values_.end()) {
        return BorrowState::Owned;  // Unknown = assume owned
    }
    return it->second.state;
}

/**
 * @brief True if @p name can currently be used, i.e. it has not been moved-from or dropped.
 *
 * Untracked names are assumed usable.
 */
bool BorrowChecker::canUse(const std::string& name) const {
    auto it = values_.find(name);
    if (it == values_.end()) {
        return true;  // Unknown = assume usable
    }
    return it->second.state != BorrowState::Moved &&
           it->second.state != BorrowState::Dropped;
}

/**
 * @brief True if @p name can currently be moved: owned, with no active shared or mutable borrows.
 *
 * Untracked names are assumed movable.
 */
bool BorrowChecker::canMove(const std::string& name) const {
    auto it = values_.find(name);
    if (it == values_.end()) {
        return true;
    }
    const auto& info = it->second;
    return info.state == BorrowState::Owned &&
           info.borrow_count == 0 &&
           !info.has_mutable_borrow;
}

/**
 * @brief True if @p name can currently be borrowed immutably: owned or already
 * shared-borrowed, and not mutably borrowed.
 *
 * Untracked names are assumed borrowable.
 */
bool BorrowChecker::canBorrowShared(const std::string& name) const {
    auto it = values_.find(name);
    if (it == values_.end()) {
        return true;
    }
    const auto& info = it->second;
    return (info.state == BorrowState::Owned ||
            info.state == BorrowState::BorrowedShared) &&
           !info.has_mutable_borrow;
}

/**
 * @brief True if @p name can currently be borrowed mutably: owned, with no
 * active shared or mutable borrows.
 *
 * Untracked names are assumed borrowable.
 */
bool BorrowChecker::canBorrowMut(const std::string& name) const {
    auto it = values_.find(name);
    if (it == values_.end()) {
        return true;
    }
    const auto& info = it->second;
    return info.state == BorrowState::Owned &&
           info.borrow_count == 0 &&
           !info.has_mutable_borrow;
}

/**
 * @brief Record a borrow-checking violation of the given @p kind for variable @p var.
 */
void BorrowChecker::addError(BorrowError::Kind kind, const std::string& var,
                              const std::string& msg) {
    errors_.push_back({kind, var, msg});
}

// ============================================================================
// Context Linear Methods (Phase 6)
// ============================================================================

/**
 * @brief Bind @p name to @p type in the innermost scope and mark it as a
 * linear variable (must be used exactly once).
 *
 * Combines an ordinary Context::bind() with registering @p name in the
 * linear-variable tracking set with a fresh usage count of 0.
 */
void Context::bindLinear(const std::string& name, TypeId type) {
    // Bind the variable normally
    bind(name, type);
    // Record what this scope is about to overwrite so popScope() can restore a
    // shadowed outer linear binding (or drop a fresh one) — see popScope (#320).
    if (!linear_scope_saves_.empty()) {
        bool had_prior = linear_vars_.count(name) > 0;
        int prior_count = had_prior ? linear_usage_count_[name] : 0;
        linear_scope_saves_.back().push_back({name, had_prior, prior_count});
    }
    // Mark it as linear
    linear_vars_.insert(name);
    linear_usage_count_[name] = 0;  // Unused initially
}

/**
 * @brief Record a use of the linear variable @p name, incrementing its usage count.
 *
 * No-op if @p name was not bound via bindLinear(). A count greater than 1
 * indicates a linearity violation, surfaced via getOverusedLinear().
 */
void Context::useLinear(const std::string& name) {
    if (linear_vars_.count(name) > 0) {
        linear_usage_count_[name]++;
    }
}

/**
 * @brief Mark the linear variable @p name as consumed.
 *
 * Currently identical to useLinear(); kept as a distinctly named entry point
 * for call sites that consume a linear binding outright (e.g. at let scope
 * exit).
 */
void Context::consumeLinear(const std::string& name) {
    // Same as useLinear for tracking
    useLinear(name);
}

/**
 * @brief True if @p name was bound via bindLinear().
 */
bool Context::isLinear(const std::string& name) const {
    return linear_vars_.count(name) > 0;
}

/**
 * @brief True if the linear variable @p name has been used at least once.
 */
bool Context::isLinearUsed(const std::string& name) const {
    auto it = linear_usage_count_.find(name);
    return it != linear_usage_count_.end() && it->second > 0;
}

/**
 * @brief Get the names of linear variables in scope that were never used.
 * @return Names whose usage count is zero (or has no recorded entry).
 */
std::vector<std::string> Context::getUnusedLinear() const {
    std::vector<std::string> result;
    for (const auto& name : linear_vars_) {
        auto it = linear_usage_count_.find(name);
        if (it == linear_usage_count_.end() || it->second == 0) {
            result.push_back(name);
        }
    }
    return result;
}

/**
 * @brief Get the names of linear variables in scope that were used more than once.
 * @return Names whose usage count exceeds 1.
 */
std::vector<std::string> Context::getOverusedLinear() const {
    std::vector<std::string> result;
    for (const auto& name : linear_vars_) {
        auto it = linear_usage_count_.find(name);
        if (it != linear_usage_count_.end() && it->second > 1) {
            result.push_back(name);
        }
    }
    return result;
}

/**
 * @brief True if every linear variable currently in scope was used exactly once.
 */
bool Context::checkLinearConstraints() const {
    for (const auto& name : linear_vars_) {
        auto it = linear_usage_count_.find(name);
        if (it == linear_usage_count_.end() || it->second != 1) {
            return false;  // Not used exactly once
        }
    }
    return true;
}

// ============================================================================
// TypeChecker Implementation
// ============================================================================

/**
 * @brief Construct a type checker over @p env with the given strictness/safety mode.
 * @param env Type environment providing type registration/lookup/subtyping.
 * @param strict_types If true, reported type issues call eshkol_error() and
 * abort compilation; if false, they call eshkol_warn() and compilation
 * continues (gradual typing).
 * @param unsafe_mode If true, the checker starts with type/linear/borrow
 * issues silently ignored.
 */
TypeChecker::TypeChecker(TypeEnvironment& env, bool strict_types, bool unsafe_mode)
    : strict_types_(strict_types), unsafe_mode_(unsafe_mode), env_(env),
      structural_(std::make_unique<StructuralChecker>(*this, env)) {
    // The core.quantum primitives carry dependent signatures (qalloc's result
    // is qreg<n> for its argument n). They are bound like any definition, so a
    // program's own definition of the same name shadows them.
    quantum_.bindPrimitives(env_, [this](const std::string& name, TypeId type) {
        ctx_.bind(name, type);
    });
}

TypeChecker::~TypeChecker() = default;

StructuralChecker& TypeChecker::structural() { return *structural_; }

void TypeChecker::beginProgram(const eshkol_ast_t* asts, size_t num_asts) {
    structural_->beginProgram(asts, num_asts);
}

quantum::ViolationReporter TypeChecker::quantumReporter() {
    return [this](const std::string& msg, const eshkol_ast_t* node) {
        reportLinearViolation(msg, node);
    };
}

/**
 * @brief A linear value (a qubit, a quantum register) produced in a sequence
 * position whose value is dropped: the no-discard half of linearity for
 * values that never received a name.
 */
void TypeChecker::reportDiscardedLinear(TypeId type, const eshkol_ast_t* node) {
    if (!(type.flags & TYPE_FLAG_LINEAR) && !isLinearType(type)) return;
    reportLinearViolation("a linear value of type " + env_.getTypeName(type) +
                              " is computed and discarded (linear values are used exactly once)",
                          node);
}

/**
 * @brief Store a successful result's inferred type into @p expr->inferred_hott_type, then return the result unchanged.
 *
 * Common tail call used by the synthesize()/check() helpers so every
 * synthesis/checking rule records its result type on the AST node it typed.
 * Failed results pass through without touching @p expr.
 */
static TypeCheckResult storeAndReturn(eshkol_ast_t* expr, TypeCheckResult result,
                                      const TypeEnvironment* env = nullptr) {
    if (result.success && expr) {
        // Sum types are a checker-only refinement with no distinct runtime
        // representation. Collapse them to their codegen-facing form (Pair)
        // before writing the AST's inferred type so that adding sum precision
        // never changes what codegen reads from inferred_hott_type. The
        // TypeCheckResult itself still carries the true (sum) type upward for
        // subtype checks.
        TypeId stored = result.inferred_type;
        if (env) {
            stored = env->codegenReprOf(stored);
        }
        expr->inferred_hott_type = stored.pack();
    }
    return result;
}

/**
 * @brief Build a TypeCheckResult::error() using @p expr's source line/column, if available.
 *
 * Falls back to an error with no location (line/column 0) if @p expr is null.
 */
static TypeCheckResult errorAt(const eshkol_ast_t* expr, const std::string& msg) {
    if (expr) {
        return TypeCheckResult::error(msg, expr->line, expr->column);
    }
    return TypeCheckResult::error(msg);
}

/**
 * @brief Bind @p name in @p ctx to a synthetic function type of the given @p arity.
 *
 * Used to seed the context with the signatures of well-known stdlib
 * procedures (see bindKnownRequireExports()) whose parameter/return types
 * are approximated as BuiltinTypes::Value, so calls to them type-check
 * without requiring full stdlib type declarations.
 */
static void bindKnownProcedure(Context& ctx,
                               TypeEnvironment& env,
                               const char* name,
                               size_t arity,
                               bool is_variadic = false) {
    std::vector<TypeId> params(arity, BuiltinTypes::Value);
    ctx.bind(name, env.makeFunctionType(params, BuiltinTypes::Value, is_variadic));
}

/**
 * @brief True if a `require` operation @p op lists @p module_name among its imported modules.
 */
static bool requireNamesModule(const eshkol_operation& op, const char* module_name) {
    for (uint64_t i = 0; i < op.require_op.num_modules; ++i) {
        const char* candidate = op.require_op.module_names[i];
        if (candidate && std::strcmp(candidate, module_name) == 0) {
            return true;
        }
    }
    return false;
}

/**
 * @brief Bind the known exported procedures of a `require`d module into @p ctx.
 *
 * Given a `require` operation @p op, checks whether it imports the "stdlib"
 * or "core.list.higher_order" module and, if so, binds the well-known
 * higher-order list procedures (map1/map2/map3, fold variants, for-each,
 * any, every) via bindKnownProcedure() so subsequent calls to them
 * type-check even though the stdlib's own type declarations are not loaded
 * during isolated type checking.
 */
static void bindKnownRequireExports(Context& ctx,
                                    TypeEnvironment& env,
                                    const eshkol_operation& op) {
    const bool imports_stdlib = requireNamesModule(op, "stdlib");
    const bool imports_higher_order =
        imports_stdlib || requireNamesModule(op, "core.list.higher_order");

    if (imports_higher_order) {
        bindKnownProcedure(ctx, env, "map1", 2);
        bindKnownProcedure(ctx, env, "map2", 3);
        bindKnownProcedure(ctx, env, "map3", 4);
        bindKnownProcedure(ctx, env, "fold", 3);
        bindKnownProcedure(ctx, env, "fold-left", 3);
        bindKnownProcedure(ctx, env, "foldl", 3);
        bindKnownProcedure(ctx, env, "fold-right", 3);
        bindKnownProcedure(ctx, env, "foldr", 3);
        bindKnownProcedure(ctx, env, "for-each", 2);
        bindKnownProcedure(ctx, env, "any", 2);
        bindKnownProcedure(ctx, env, "every", 2);
    }
}

/**
 * @brief Synthesis-mode entry point: infer the type of @p expr bottom-up (Γ ⊢ e ⇒ τ).
 *
 * Dispatches on @p expr's AST node kind to the appropriate synthesize*
 * helper (literals/symbols to synthesizeLiteral(), variable references to
 * synthesizeVariable(), operation forms to synthesizeOperationTask(), lambdas to
 * synthesizeLambdaTask(), and cons cells trivially to BuiltinTypes::List). On
 * success, stores the inferred type into @p expr->inferred_hott_type via
 * storeAndReturn().
 * @return A successful TypeCheckResult carrying the inferred type, or a
 * failing result (e.g. null expression, or an AST node kind with no
 * synthesis rule).
 */
// Public callers remain synchronous. Recursive checking/synthesis rules await
// one another on the same explicit continuation stack used by the parser;
// scopes, linear-use state and argument results survive each suspension.
TypeCheckResult TypeChecker::synthesize(eshkol_ast_t* expr) {
    TypeCheckResult result = synthesizeTask(expr).run();
    // The structural layer (ADR-0046) judges the same top-level form for the
    // row, rank and protocol obligations the TypeId layer cannot represent.
    // It reports through reportStructuralViolation() and the linear judgment
    // above, so both engines see one verdict.
    structural_->checkTopLevel(expr);
    return result;
}

// ===== `??` synthesis holes (ADR-0052) =====

void TypeChecker::expectAt(const eshkol_ast_t* expr, TypeId expected) {
    if (!expr) return;
    if (isSynthesisHole(expr)) {
        hole_goals_[expr] = expected;
        return;
    }
    if (expr->type != ESHKOL_OP) return;
    // The expected type passes to the subterm whose value is the form's value:
    // the last expression of a sequence, the body of a let-family form, and
    // both branches of an if.
    const auto& op = expr->operation;
    switch (op.op) {
        case ESHKOL_SEQUENCE_OP:
            if (op.sequence_op.num_expressions > 0) {
                expectAt(&op.sequence_op.expressions[op.sequence_op.num_expressions - 1], expected);
            }
            break;
        case ESHKOL_LET_OP:
        case ESHKOL_LET_STAR_OP:
        case ESHKOL_LETREC_OP:
        case ESHKOL_LETREC_STAR_OP:
            expectAt(op.let_op.body, expected);
            break;
        case ESHKOL_IF_OP:
            if (op.call_op.num_vars >= 2) expectAt(&op.call_op.variables[1], expected);
            if (op.call_op.num_vars >= 3) expectAt(&op.call_op.variables[2], expected);
            break;
        default:
            break;
    }
}

TypeCheckResult TypeChecker::reportHole(eshkol_ast_t* expr, TypeId expected) {
    // A hole is reported once, by the synthesis pass that types the program.
    // The checking passes of ADR-0042 (checkAbstractionAgainst()) synthesize a
    // body a second time with AST writes suppressed, only to judge its tails;
    // they add no findings of their own about holes.
    if (hole_observer_ && ast_write_suppressed_ == 0) hole_observer_->onHole(*this, expr, expected);
    return TypeCheckResult::ok(expected);
}

TypeCheckResult TypeChecker::checkSpeculative(eshkol_ast_t* expr, TypeId expected) {
    const SpeculationMark mark = markSpeculation();
    HoleObserver* saved = hole_observer_;
    hole_observer_ = nullptr;
    ++speculation_depth_;
    TypeCheckResult result = check(expr, expected);
    --speculation_depth_;
    hole_observer_ = saved;
    rollbackSpeculation(mark);
    return result;
}

TypeCheckResult TypeChecker::check(eshkol_ast_t* expr, TypeId expected) {
    return checkTask(expr, expected).run();
}

ContinuationTask<TypeCheckResult> TypeChecker::synthesizeTask(eshkol_ast_t* expr) {
    if (!expr) {
        co_return TypeCheckResult::error("Null expression");
    }

    TypeCheckResult result;
    switch (expr->type) {
        case ESHKOL_INT64:
        case ESHKOL_DOUBLE:
        case ESHKOL_STRING:
        case ESHKOL_BOOL:
        case ESHKOL_NULL:
        case ESHKOL_CHAR:
        case ESHKOL_BIGNUM_LITERAL:
        case ESHKOL_SYMBOL:
            result = synthesizeLiteral(expr);
            break;

        case ESHKOL_VAR:
            result = synthesizeVariable(expr);
            break;

        case ESHKOL_OP:
            result = (co_await synthesizeOperationTask(expr));
            break;

        case ESHKOL_FUNC:
            result = (co_await synthesizeLambdaTask(expr));
            break;

        case ESHKOL_CONS:
            // Cons cell - synthesize as list
            result = TypeCheckResult::ok(BuiltinTypes::List);
            break;

        default:
            co_return TypeCheckResult::error("Cannot synthesize type for this expression");
    }

    co_return record(expr, result);
}

/**
 * @brief Checking-mode entry point: verify @p expr has the expected type, top-down (Γ ⊢ e ⇐ τ).
 *
 * The checking judgment is synthesis followed by the tail rule (ADR-0042):
 * @p expr is synthesized by the ordinary rules, which record each node's
 * precise type, and then every expression whose value becomes the value of
 * @p expr -- each branch of an if/cond/case/when/unless, the last
 * expression of a body -- is judged against @p expected. A join of two
 * branches can be Value and so consistent with anything; judging the
 * branches one by one finds the branch that does not fit and reports it
 * there. A lambda checked against a function type additionally has its
 * body checked against the codomain with its parameters at the domains
 * (checkLambdaAgainst()).
 * @return TypeCheckResult::ok(expected) when every tail fits, else an error
 * (the mismatch is reported at the tail that does not fit).
 */
ContinuationTask<TypeCheckResult> TypeChecker::checkTask(eshkol_ast_t* expr, TypeId expected) {
    if (!expr) {
        co_return TypeCheckResult::error("Null expression");
    }

    // A `??` hole takes the type it is checked against (ADR-0052).
    if (isSynthesisHole(expr) && !ctx_.lookup("??")) {
        co_return reportHole(expr, expected);
    }

    // Synthesis, then the tail rule. A lambda needs no rule of its own here:
    // synthesis covers it, and checkLambdaAgainst() below checks its body
    // against the expected codomain.
    auto result = (co_await synthesizeTask(expr));
    if (!result.success) {
        co_return result;
    }
    const CheckSite site{"expression", false, false};
    size_t reported = judgeTails(expr, expected, site);
    if (expr->type == ESHKOL_OP && expr->operation.op == ESHKOL_LAMBDA_OP) {
        (co_await checkLambdaAgainst(expr, expected, site));
    }
    if (reported > 0) {
        co_return errorAt(expr,
            "Type mismatch: expected " + env_.getTypeName(expected) +
            ", got " + env_.getTypeName(result.inferred_type));
    }
    co_return TypeCheckResult::ok(expected);
}

/**
 * @brief Synthesis rule for self-evaluating literals and bare symbols.
 *
 * Maps each literal AST node kind to its builtin type: ESHKOL_INT64 ->
 * Int64, ESHKOL_BIGNUM_LITERAL -> BigInt, ESHKOL_DOUBLE -> Float64,
 * ESHKOL_STRING -> String, ESHKOL_BOOL -> Boolean, ESHKOL_NULL -> Null,
 * ESHKOL_CHAR -> Char, and ESHKOL_SYMBOL -> Symbol.
 * @return TypeCheckResult::ok() with the corresponding builtin type, or an
 * error if @p expr->type is not one of the recognized literal kinds.
 */
TypeCheckResult TypeChecker::synthesizeLiteral(eshkol_ast_t* expr) {
    switch (expr->type) {
        case ESHKOL_INT64:
            return TypeCheckResult::ok(BuiltinTypes::Int64);
        case ESHKOL_BIGNUM_LITERAL:
            return TypeCheckResult::ok(BuiltinTypes::BigInt);

        case ESHKOL_DOUBLE:
            return TypeCheckResult::ok(BuiltinTypes::Float64);

        case ESHKOL_STRING:
            return TypeCheckResult::ok(BuiltinTypes::String);

        case ESHKOL_BOOL:
            return TypeCheckResult::ok(BuiltinTypes::Boolean);

        case ESHKOL_NULL:
            return TypeCheckResult::ok(BuiltinTypes::Null);

        case ESHKOL_CHAR:
            return TypeCheckResult::ok(BuiltinTypes::Char);

        case ESHKOL_SYMBOL:
            return TypeCheckResult::ok(BuiltinTypes::Symbol);

        default:
            return TypeCheckResult::error("Unknown literal type");
    }
}

/**
 * @brief Synthesis rule for variable references (Γ ⊢ x ⇒ τ).
 *
 * Looks up the variable's name in the context. If unbound, special-cases a
 * few builtins used as first-class values: the arithmetic operators
 * (+, -, *, /) synthesize a variadic-looking (Int64, Int64) -> Int64
 * function type, and the I/O procedures (display, write, newline)
 * synthesize a (Value) -> Null function type, matching how codegen wraps
 * them as unary closures. Any other unbound name is an error. If the
 * variable is bound and tracked as linear (Context::isLinear()), records a
 * use via Context::useLinear() and reports a type issue if it was already
 * used (linearity violation).
 * @return The variable's bound type (or the synthesized builtin function
 * type), or an error if the name is unbound and not a recognized builtin.
 */
TypeCheckResult TypeChecker::synthesizeVariable(eshkol_ast_t* expr) {
    if (!expr->variable.id) {
        return errorAt(expr, "Variable has no name");
    }

    std::string name = expr->variable.id;
    auto type = ctx_.lookup(name);
    if (type && !loop_frames_.empty()) noteRecursiveUse(name, *type);
    if (!type && name == "??") {
        // An unbound `??` is a synthesis hole: it has the type its position
        // expects (recorded by expectAt()), or Value where none is known.
        auto goal = hole_goals_.find(expr);
        return reportHole(expr, goal != hole_goals_.end() ? goal->second : BuiltinTypes::Value);
    }
    if (!type) {
        // Check if it's a builtin arithmetic operator (used as first-class value)
        // These are valid but not in the type context when used as values
        if (name == "+" || name == "-" || name == "*" || name == "/") {
            // Return a function type (variadic, returns number)
            // For now, return a simple (Number, Number) -> Number
            // Using Int64 as the base numeric type
            return TypeCheckResult::ok(
                env_.makeFunctionType({BuiltinTypes::Int64, BuiltinTypes::Int64}, BuiltinTypes::Int64));
        }
        // Quirk 11: I/O builtins as first-class values (display, write,
        // newline). Codegen wraps each as a unary closure in codegenVariable;
        // the type checker just needs to agree they're callable.
        if (name == "display" || name == "write" || name == "newline") {
            return TypeCheckResult::ok(
                env_.makeFunctionType({BuiltinTypes::Value}, BuiltinTypes::Null));
        }
        // These R7RS variadic builtins are also procedures when referenced
        // as values. Keep the gradual Value result for constructors and for
        // error (which raises), rather than diagnosing valid aliases as unbound.
        // SW-230: the math builtins are first-class values (codegen's
        // isFirstClassMathBuiltin: the math dispatch's own table), numeric in
        // and out, with `atan` and `round` taking one or two arguments.
        if (eshkol_taylor_unary_opcode(name.c_str()) >= 0 ||
            eshkol_taylor_binary_opcode(name.c_str()) >= 0 ||
            name == "square" || name == "inexact" || name == "exact->inexact") {
            return TypeCheckResult::ok(
                env_.makeFunctionType({BuiltinTypes::Value}, BuiltinTypes::Value,
                                      /*is_variadic=*/true));
        }
        if (name == "error" || name == "list" || name == "vector" || name == "string") {
            return TypeCheckResult::ok(
                env_.makeFunctionType({BuiltinTypes::Value}, BuiltinTypes::Value,
                                      /*is_variadic=*/true));
        }
        if (name == "make-promise" || name == "force") {
            return TypeCheckResult::ok(
                env_.makeFunctionType({BuiltinTypes::Value}, BuiltinTypes::Value));
        }
        return errorAt(expr, "Unbound variable: " + name);
    }

    // Track linear variable usage. The COUNT is kept (checkLinearVariable() and
    // the branch snapshot/restore machinery read it), but the VERDICT is no
    // longer drawn here. This site fired on the second name occurrence type
    // synthesis happened to reach, which is neither an upper nor a lower bound
    // on the real use count: it never sees a `cond` body at all, and it treats
    // a plain `bind()` that SHADOWS a linear name as another use of the
    // original, since bind() does not clear linear_vars_. The authoritative
    // judgment is analyzeLinearUses(), run over the whole binder body at scope
    // exit, which models both.
    if (ctx_.isLinear(name)) {
        ctx_.useLinear(name);
    }

    return TypeCheckResult::ok(*type);
}

/**
 * @brief True for the primitive operations the parser lays out as a call_op
 * whose variables[] are ordinary argument expressions and whose func is null:
 * the logic, inference, workspace, DNC and SDNC primitives and make-parameter.
 * Mirrors the parser's own test for that layout.
 */
static bool hasCallLayoutOperands(eshkol_op_t op) {
    return (op >= ESHKOL_UNIFY_OP && op <= ESHKOL_WORKSPACE_PRED_OP) ||
           op == ESHKOL_KB_QUERY_PREFIX_OP ||
           (op >= ESHKOL_DNC_MAKE_OP && op <= ESHKOL_SDNC_PRED_OP) ||
           op == ESHKOL_MAKE_PARAMETER_OP;
}

/**
 * @brief Synthesis rule for ESHKOL_OP nodes: dispatches on the operation kind
 * (expr->operation.op) to the appropriate typing rule.
 *
 * Delegates the structurally interesting forms to dedicated helpers:
 * `define` to synthesizeDefineTask(), `let`/`let*`/`letrec`/`letrec*` to
 * synthesizeLetTask(), `if` to synthesizeIfTask(), `lambda`/`case-lambda` to
 * synthesizeLambdaTask(), and function calls to synthesizeApplicationTask().
 * `define-type` is handled inline: it registers the named (possibly
 * parameterized) type alias into the context via Context::defineTypeAlias()
 * and synthesizes BuiltinTypes::Null. `require` binds the known exported
 * procedures of imported stdlib modules via bindKnownRequireExports() and
 * also synthesizes Null. Arithmetic (+, -, *, /) synthesizes every operand
 * and returns the arithmetic-promoted type of the first two via
 * TypeEnvironment::promoteForArithmetic(); `begin`/sequence synthesizes every
 * sub-expression and returns the type of the last (or Null if empty). The
 * control and binding forms (cond, case, match, when, unless, do, guard,
 * and/or, let-values) have dedicated rules below synthesizeIfTask(). Every
 * other form whose subexpressions are evaluated (set!, raise, call/cc,
 * dynamic-wind, values, call-with-values, quasiquote escapes, the region and
 * ownership forms, tensor elements, the calculus operators' function and
 * point, and the call-layout primitives) synthesizes those subexpressions and
 * then yields its builtin result type: mostly BuiltinTypes::Value where the
 * result is runtime-dependent, Boolean for predicates, and Function for the
 * calculus operators. Forms with no evaluated subexpression (quote, extern,
 * syntax and type declarations) synthesize their type directly.
 * @return A successful TypeCheckResult per the rule above; this function has
 * no failure path of its own (unsuccessful results only propagate from
 * delegated helpers or nested synthesize() calls).
 */
ContinuationTask<TypeCheckResult> TypeChecker::synthesizeOperationTask(eshkol_ast_t* expr) {
    if (hasCallLayoutOperands(expr->operation.op)) {
        const auto& args = expr->operation.call_op;
        for (uint64_t i = 0; i < args.num_vars && args.variables; ++i) {
            (co_await synthesizeTask(&args.variables[i]));
        }
    }

    switch (expr->operation.op) {
        case ESHKOL_DEFINE_OP:
            co_return (co_await synthesizeDefineTask(expr));

        case ESHKOL_LET_OP:
        case ESHKOL_LET_STAR_OP:
        case ESHKOL_LETREC_OP:
        case ESHKOL_LETREC_STAR_OP:
            co_return (co_await synthesizeLetTask(expr));

        case ESHKOL_IF_OP:
            co_return (co_await synthesizeIfTask(expr));

        case ESHKOL_LAMBDA_OP:
        case ESHKOL_CASE_LAMBDA_OP:
            co_return (co_await synthesizeLambdaTask(expr));

        case ESHKOL_CALL_OP:
            co_return (co_await synthesizeApplicationTask(expr));

        case ESHKOL_HOTT_OP: {
            // (hott decl...) / (hott-eval term): the cubical kernel (ADR-0043).
            HottFormOutcome outcome = elaborateHottForm(env_.cubicalKernel(), expr);
            if (!outcome.ok) {
                reportHottRejection(outcome.message, outcome.line, outcome.column);
                co_return TypeCheckResult::error(outcome.message, (int)outcome.line, (int)outcome.column);
            }
            if (outcome.rewritten) co_return (co_await synthesizeTask(expr));
            co_return TypeCheckResult::ok(BuiltinTypes::Null);
        }

        case ESHKOL_THE_OP: {
            // The ascribed type flows to the enclosing expression after the
            // runtime tag check. Diagnose provable contradictions here as well.
            TypeId ascribed;
            {
                ResolveSiteGuard site(*this, expr);
                ascribed = resolveType(expr->operation.the_op.type_expr);
            }
            if (expr->operation.the_op.expr) {
                auto inner = (co_await synthesizeTask(expr->operation.the_op.expr));
                if (inner.success) {
                    const std::string contradiction =
                        "ascription (the " + env_.getTypeName(ascribed) +
                        " ...) contradicts the inferred type " +
                        env_.getTypeName(inner.inferred_type) + "; no value can satisfy it";
                    if (!ascriptionIsBelievable(inner.inferred_type, ascribed)) {
                        if (ascriptionIsBelievable(env_.erase(inner.inferred_type),
                                                   env_.erase(ascribed))) {
                            reportObligation(contradiction, expr);
                        } else {
                            reportTypeIssue(contradiction, expr);
                        }
                    } else {
                        // The checking direction: each branch whose value the
                        // ascription covers must itself be castable to it.
                        judgeTails(expr->operation.the_op.expr, ascribed,
                                   CheckSite{"ascription (the " + env_.getTypeName(ascribed) +
                                                 " ...)",
                                             false, true});
                    }
                }
                if (!inner.success) {
                    // The result was previously DISCARDED, so the comment above
                    // was not true: a failing inner synthesis (an unbound
                    // variable, say) vanished and the ascription reported
                    // nothing at all — the ascription hid exactly the nested
                    // error it promises not to hide. errorAt() only builds a
                    // failing result; nothing is recorded until it is reported.
                    // Route it through the unified enforcement point so it is
                    // both printed and counted (and therefore fatal under
                    // --strict-types), while the ascribed type still flows
                    // onward: `the` trusts the TYPE, not the expression.
                    reportTypeIssue(inner.error_message,
                                    expr->operation.the_op.expr);
                }
            }
            co_return TypeCheckResult::ok(ascribed);
        }

        case ESHKOL_DEFINE_TYPE_OP: {
            // Type definition - register alias and return null
            const auto& dt = expr->operation.define_type_op;
            if (dt.name && dt.type_expr) {
                // Extract type parameters if present, with their declared
                // sorts: (m : integer) indexes, (a : (universe 0)) types.
                std::vector<std::string> type_params;
                std::vector<hott_type_expr_t*> kinds;
                bool any_kind = false;
                for (uint64_t i = 0; i < dt.num_type_params; i++) {
                    if (dt.type_params[i]) {
                        type_params.push_back(dt.type_params[i]);
                        hott_type_expr_t* kind = dt.type_param_kinds ? dt.type_param_kinds[i]
                                                                     : nullptr;
                        kinds.push_back(kind);
                        any_kind = any_kind || kind;
                    }
                }
                ctx_.defineTypeAlias(dt.name, dt.type_expr, type_params);
                ctx_.defineTypeAliasKinds(dt.name, any_kind ? kinds
                                                            : std::vector<hott_type_expr_t*>{});
                if (any_kind) {
                    // Each declared sort must itself be a sort: a universe or
                    // a type of index values.
                    ResolveSiteGuard site(*this, expr);
                    for (size_t i = 0; i < kinds.size(); ++i) {
                        if (!kinds[i]) continue;
                        ResolveEnv kind_env;
                        kind_env.site = expr;
                        (void)resolveTerm(kinds[i], kind_env, TermPosition::Type);
                    }
                }
            }
            co_return TypeCheckResult::ok(BuiltinTypes::Null);
        }

        // Arithmetic operations
        case ESHKOL_ADD_OP:
        case ESHKOL_SUB_OP:
        case ESHKOL_MUL_OP:
        case ESHKOL_DIV_OP: {
            if (expr->operation.call_op.num_vars < 2) {
                co_return errorAt(expr, "Arithmetic requires at least 2 operands");
            }
            for (uint64_t i = 0; i < expr->operation.call_op.num_vars; ++i) {
                expectAt(&expr->operation.call_op.variables[i], BuiltinTypes::Number);
            }
            auto left = (co_await synthesizeTask(&expr->operation.call_op.variables[0]));
            auto right = (co_await synthesizeTask(&expr->operation.call_op.variables[1]));
            for (uint64_t i = 2; i < expr->operation.call_op.num_vars; ++i) {
                (co_await synthesizeTask(&expr->operation.call_op.variables[i]));
            }
            if (!left.success) co_return left;
            if (!right.success) co_return right;

            // Promote types
            TypeId result_type = env_.promoteForArithmetic(
                left.inferred_type, right.inferred_type);
            co_return TypeCheckResult::ok(result_type);
        }

        // Tensor operations. An unquoted `#(...)`, `(tensor ...)` and
        // `(matrix ...)` evaluate their elements; a quoted vector is wrapped
        // in a quote and never reaches here as an expression.
        case ESHKOL_TENSOR_OP: {
            const auto& tensor = expr->operation.tensor_op;
            for (uint64_t i = 0; i < tensor.total_elements && tensor.elements; ++i) {
                (co_await synthesizeTask(&tensor.elements[i]));
            }
            co_return TypeCheckResult::ok(BuiltinTypes::Vector);
        }

        // A sequence runs every expression and yields the last one's value.
        // Every expression is synthesized; the last one's result, success or
        // failure, is the sequence's.
        case ESHKOL_SEQUENCE_OP: {
            const auto& seq = expr->operation.sequence_op;
            if (seq.num_expressions == 0 || !seq.expressions) {
                co_return TypeCheckResult::ok(BuiltinTypes::Null);
            }
            for (uint64_t i = 0; i + 1 < seq.num_expressions; ++i) {
                auto step = (co_await synthesizeTask(&seq.expressions[i]));
                if (step.success) reportDiscardedLinear(step.inferred_type, &seq.expressions[i]);
            }
            co_return (co_await synthesizeTask(&seq.expressions[seq.num_expressions - 1]));
        }

        // Short-circuit operators
        case ESHKOL_AND_OP:
        case ESHKOL_OR_OP:
            co_return (co_await synthesizeAndOrTask(expr));

        // Predicate operations — always return Boolean
        case ESHKOL_LOGIC_VAR_PRED_OP:
        case ESHKOL_SUBSTITUTION_PRED_OP:
        case ESHKOL_KB_PRED_OP:
        case ESHKOL_FACT_PRED_OP:
        case ESHKOL_FACTOR_GRAPH_PRED_OP:
        case ESHKOL_WORKSPACE_PRED_OP:
            co_return TypeCheckResult::ok(BuiltinTypes::Boolean);

        // set! evaluates its value and yields nothing useful.
        case ESHKOL_SET_OP:
            if (expr->operation.set_op.value) {
                (co_await synthesizeTask(expr->operation.set_op.value));
            }
            if (expr->operation.set_op.name) noteAssignment(expr->operation.set_op.name, expr);
            co_return TypeCheckResult::ok(BuiltinTypes::Null);

        // Side-effect operations — return Null (void)
        case ESHKOL_IMPORT_OP:
        case ESHKOL_PROVIDE_OP:
        case ESHKOL_KB_ASSERT_OP:
        case ESHKOL_FG_ADD_FACTOR_OP:
        case ESHKOL_WS_REGISTER_OP:
        case ESHKOL_DEFINE_SYNTAX_OP:
        case ESHKOL_DEFINE_RECORD_TYPE_OP:
            co_return TypeCheckResult::ok(BuiltinTypes::Null);

        case ESHKOL_TYPE_ANNOTATION_OP: {
            // (: name type) declares the type the following definition of
            // name is checked against (ADR-0042).
            const auto& ann = expr->operation.type_annotation_op;
            if (ann.name && ann.type_expr) {
                ResolveSiteGuard site(*this, expr);
                declared_types_[ann.name] = resolveType(ann.type_expr);
            }
            co_return TypeCheckResult::ok(BuiltinTypes::Null);
        }

        case ESHKOL_REQUIRE_OP:
            bindKnownRequireExports(ctx_, env_, expr->operation);
            co_return TypeCheckResult::ok(BuiltinTypes::Null);

        // Calculus operations. The function and evaluation point are ordinary
        // expressions and are synthesized. diff's expression is differentiated
        // symbolically with respect to a variable it does not bind, not
        // evaluated, so it is left alone.
        case ESHKOL_DIFF_OP:
            co_return TypeCheckResult::ok(BuiltinTypes::Function);
        // Given an evaluation point, an operator yields its value there (a
        // derivative is a number, a gradient a vector, a Hessian or Jacobian a
        // matrix), not a procedure. Its precise shape depends on the function
        // and the point, so it is Value. Without a point, the operator yields
        // the derivative procedure.
        case ESHKOL_DERIVATIVE_OP: {
            const auto& d = expr->operation.derivative_op;
            if (d.function) (co_await synthesizeTask(d.function));
            if (!d.point) co_return TypeCheckResult::ok(BuiltinTypes::Function);
            (co_await synthesizeTask(d.point));
            co_return TypeCheckResult::ok(BuiltinTypes::Value);
        }
        case ESHKOL_GRADIENT_OP:
        case ESHKOL_JACOBIAN_OP:
        case ESHKOL_HESSIAN_OP:
        case ESHKOL_DIVERGENCE_OP:
        case ESHKOL_CURL_OP:
        case ESHKOL_LAPLACIAN_OP: {
            // These six share the {function, point} layout.
            const auto& field = expr->operation.gradient_op;
            if (field.function) (co_await synthesizeTask(field.function));
            if (!field.point) co_return TypeCheckResult::ok(BuiltinTypes::Function);
            (co_await synthesizeTask(field.point));
            co_return TypeCheckResult::ok(BuiltinTypes::Value);
        }
        case ESHKOL_DIRECTIONAL_DERIV_OP: {
            const auto& dd = expr->operation.directional_deriv_op;
            if (dd.function) (co_await synthesizeTask(dd.function));
            if (dd.direction) (co_await synthesizeTask(dd.direction));
            if (!dd.point) co_return TypeCheckResult::ok(BuiltinTypes::Function);
            (co_await synthesizeTask(dd.point));
            co_return TypeCheckResult::ok(BuiltinTypes::Value);
        }
        case ESHKOL_TAYLOR_OP:
        case ESHKOL_DERIVATIVE_N_OP: {
            const auto& taylor = expr->operation.taylor_op;
            if (taylor.function) (co_await synthesizeTask(taylor.function));
            if (taylor.point) (co_await synthesizeTask(taylor.point));
            if (taylor.order) (co_await synthesizeTask(taylor.order));
            co_return TypeCheckResult::ok(BuiltinTypes::Value);
        }

        // Free energy operations — return scalar Float64
        case ESHKOL_FREE_ENERGY_OP:
        case ESHKOL_EXPECTED_FREE_ENERGY_OP:
            co_return TypeCheckResult::ok(BuiltinTypes::Float64);

        // Control flow: see the rules below synthesizeIfTask().
        case ESHKOL_COND_OP:
            co_return (co_await synthesizeCondTask(expr));
        case ESHKOL_CASE_OP:
            co_return (co_await synthesizeCaseTask(expr));
        case ESHKOL_MATCH_OP:
            co_return (co_await synthesizeMatchTask(expr));
        case ESHKOL_WHEN_OP:
        case ESHKOL_UNLESS_OP:
            co_return (co_await synthesizeWhenUnlessTask(expr));
        case ESHKOL_DO_OP:
            co_return (co_await synthesizeDoTask(expr));
        case ESHKOL_GUARD_OP:
            co_return (co_await synthesizeGuardTask(expr));
        case ESHKOL_RAISE_OP:
            if (expr->operation.raise_op.exception) {
                (co_await synthesizeTask(expr->operation.raise_op.exception));
            }
            co_return TypeCheckResult::ok(BuiltinTypes::Value);

        // Continuations. A continuation may be invoked with any value, so
        // call/cc's result is Value. dynamic-wind yields what its thunk returns.
        case ESHKOL_CALL_CC_OP:
            if (expr->operation.call_cc_op.proc) {
                (co_await synthesizeTask(expr->operation.call_cc_op.proc));
            }
            co_return TypeCheckResult::ok(BuiltinTypes::Value);
        case ESHKOL_DYNAMIC_WIND_OP: {
            const auto& wind = expr->operation.dynamic_wind_op;
            if (wind.before) (co_await synthesizeTask(wind.before));
            TypeId result_type = BuiltinTypes::Value;
            if (wind.thunk) {
                auto thunk = (co_await synthesizeTask(wind.thunk));
                if (thunk.success) result_type = applicationResultOf(thunk.inferred_type);
            }
            if (wind.after) (co_await synthesizeTask(wind.after));
            co_return TypeCheckResult::ok(result_type);
        }

        // Multiple values. Types are not tracked through the values protocol,
        // except that call-with-values yields what its consumer returns.
        case ESHKOL_VALUES_OP: {
            const auto& values = expr->operation.values_op;
            for (uint64_t i = 0; i < values.num_values && values.expressions; ++i) {
                (co_await synthesizeTask(&values.expressions[i]));
            }
            co_return TypeCheckResult::ok(BuiltinTypes::Value);
        }
        case ESHKOL_CALL_WITH_VALUES_OP: {
            const auto& cwv = expr->operation.call_with_values_op;
            if (cwv.producer) (co_await synthesizeTask(cwv.producer));
            TypeId result_type = BuiltinTypes::Value;
            if (cwv.consumer) {
                auto consumer = (co_await synthesizeTask(cwv.consumer));
                if (consumer.success) result_type = applicationResultOf(consumer.inferred_type);
            }
            co_return TypeCheckResult::ok(result_type);
        }
        case ESHKOL_LET_VALUES_OP:
        case ESHKOL_LET_STAR_VALUES_OP:
            co_return (co_await synthesizeLetValuesTask(expr));

        // Quoting — return Value (any datum). A quasiquote template's escapes
        // are evaluated; an unquote outside a template evaluates its operand.
        case ESHKOL_QUOTE_OP:
            co_return TypeCheckResult::ok(BuiltinTypes::Value);
        case ESHKOL_QUASIQUOTE_OP:
            if (expr->operation.call_op.num_vars > 0 && expr->operation.call_op.variables) {
                (co_await synthesizeQuasiTemplateTask(&expr->operation.call_op.variables[0], 1));
            }
            co_return TypeCheckResult::ok(BuiltinTypes::Value);
        case ESHKOL_UNQUOTE_OP:
        case ESHKOL_UNQUOTE_SPLICING_OP:
            if (expr->operation.call_op.num_vars > 0 && expr->operation.call_op.variables) {
                (co_await synthesizeTask(&expr->operation.call_op.variables[0]));
            }
            co_return TypeCheckResult::ok(BuiltinTypes::Value);

        // Logic/consciousness constructors — return Value (opaque heap objects).
        // Their operands were synthesized by the call-layout pre-pass above.
        case ESHKOL_LOGIC_VAR_OP:
        case ESHKOL_UNIFY_OP:
        case ESHKOL_WALK_OP:
        case ESHKOL_MAKE_SUBST_OP:
        case ESHKOL_MAKE_FACT_OP:
        case ESHKOL_MAKE_KB_OP:
        case ESHKOL_KB_QUERY_OP:
        case ESHKOL_KB_QUERY_PREFIX_OP:
        case ESHKOL_MAKE_FACTOR_GRAPH_OP:
        case ESHKOL_FG_INFER_OP:
        case ESHKOL_FG_UPDATE_CPT_OP:
        case ESHKOL_MAKE_WORKSPACE_OP:
        case ESHKOL_WS_STEP_OP:
        case ESHKOL_DNC_MAKE_OP:
        case ESHKOL_DNC_CONTENT_ADDR_OP:
        case ESHKOL_DNC_LOC_ADDR_OP:
        case ESHKOL_DNC_READ_OP:
        case ESHKOL_DNC_WRITE_OP:
        case ESHKOL_DNC_ALLOC_WEIGHTS_OP:
        case ESHKOL_DNC_READ_GRAD_OP:
        case ESHKOL_DNC_PRED_OP:
        case ESHKOL_SDNC_PROGRAM_OP:
        case ESHKOL_SDNC_RUN_OP:
        case ESHKOL_SDNC_WEIGHT_GRAD_OP:
        case ESHKOL_SDNC_PARAMS_OP:
        case ESHKOL_SDNC_SET_PARAMS_OP:
        case ESHKOL_SDNC_IMPROVE_OP:
        case ESHKOL_SDNC_PRED_OP:
            co_return TypeCheckResult::ok(BuiltinTypes::Value);

        // Memory management. with-region and borrow are blocks that yield
        // their body's value; the ownership wrappers yield Value.
        case ESHKOL_WITH_REGION_OP: {
            const auto& region = expr->operation.with_region_op;
            co_return (co_await synthesizeSequenceTask(region.body, region.num_body_exprs,
                                                       BuiltinTypes::Value));
        }
        case ESHKOL_BORROW_OP: {
            const auto& borrow = expr->operation.borrow_op;
            if (borrow.value) (co_await synthesizeTask(borrow.value));
            co_return (co_await synthesizeSequenceTask(borrow.body, borrow.num_body_exprs,
                                                       BuiltinTypes::Value));
        }
        case ESHKOL_OWNED_OP:
            if (expr->operation.owned_op.value) (co_await synthesizeTask(expr->operation.owned_op.value));
            co_return TypeCheckResult::ok(BuiltinTypes::Value);
        case ESHKOL_MOVE_OP:
            if (expr->operation.move_op.value) (co_await synthesizeTask(expr->operation.move_op.value));
            co_return TypeCheckResult::ok(BuiltinTypes::Value);
        case ESHKOL_SHARED_OP:
            if (expr->operation.shared_op.value) (co_await synthesizeTask(expr->operation.shared_op.value));
            co_return TypeCheckResult::ok(BuiltinTypes::Value);
        case ESHKOL_WEAK_REF_OP:
            if (expr->operation.weak_ref_op.value) (co_await synthesizeTask(expr->operation.weak_ref_op.value));
            co_return TypeCheckResult::ok(BuiltinTypes::Value);

        // External declarations — return Value
        case ESHKOL_EXTERN_OP:
        case ESHKOL_EXTERN_VAR_OP:
        case ESHKOL_COMPOSE_OP:
            co_return TypeCheckResult::ok(BuiltinTypes::Value);

        // Macro/syntax forms — return Value (should be expanded before reaching here)
        case ESHKOL_LET_SYNTAX_OP:
        case ESHKOL_LETREC_SYNTAX_OP:
        case ESHKOL_PARAMETERIZE_OP:
        case ESHKOL_MAKE_PARAMETER_OP:
        case ESHKOL_COND_EXPAND_OP:
        case ESHKOL_INCLUDE_OP:
        case ESHKOL_FORALL_OP:
        case ESHKOL_SYNTAX_ERROR_OP:
            co_return TypeCheckResult::ok(BuiltinTypes::Value);

        case ESHKOL_INVALID_OP:
        default:
            co_return TypeCheckResult::ok(BuiltinTypes::Value);
    }
}

/**
 * @brief Synthesis rule for lambda/case-lambda expressions (Γ ⊢ (lambda ...) ⇒ τ).
 *
 * Pushes a fresh scope and binds each parameter: its type comes from an
 * explicit annotation (resolveType()) if present, otherwise defaults to
 * BuiltinTypes::Value; parameters whose type carries TYPE_FLAG_LINEAR are
 * bound via Context::bindLinear() so single-use is enforced. The body is
 * then synthesized in this scope. Before popping the scope, verifies linear
 * parameter usage via Context::checkLinearConstraints(), reporting a type
 * issue for every unused or overused linear parameter. If the lambda has a
 * return type annotation, checks the synthesized body type is a subtype of
 * it (failing otherwise) and uses the annotated type for the result;
 * otherwise uses the body's inferred type directly.
 * @return A function type (via TypeEnvironment::makeFunctionType()) from the
 * parameter types to the return type, respecting lambda.is_variadic; or an
 * error if the body fails to synthesize or violates the return annotation.
 */
ContinuationTask<TypeCheckResult> TypeChecker::synthesizeLambdaTask(eshkol_ast_t* expr) {
    const auto& lambda = expr->operation.lambda_op;

    // The signature: annotations resolved left to right, a telescope when
    // they use the dependent type language (ADR-0042).
    Signature sig = resolveSignature(lambda.parameters, lambda.num_params, lambda.param_types,
                                     lambda.return_type, expr);

    ctx_.pushScope();
    std::vector<std::string> linear_params;
    bindSignature(sig, lambda.parameters, lambda.num_params, lambda.body, linear_params);

    // Synthesize body type
    auto body_result = (co_await synthesizeTask(lambda.body));

    // Enforce linearity for THIS lambda's own linear parameters, over THIS
    // lambda's body. The previous scope-exit check consulted
    // checkLinearConstraints(), which ranges over every linear variable alive
    // anywhere in the context — so an unrelated inner lambda closing its scope
    // reported the ENCLOSING function's not-yet-consumed qubit as unconsumed,
    // rejecting a correct program.
    enforceLinearBindings(linear_params, lambda.body, expr);

    ctx_.popScope();

    if (!body_result.success) {
        co_return body_result;
    }

    // Determine return type
    TypeId return_type = body_result.inferred_type;

    // If return type annotation exists, check against it. The check is gradual
    // consistency, not subtyping: a body the checker types as Value is unknown,
    // not wrong, and satisfies any annotation; a concrete body that is not a
    // subtype (String against Number) is still reported. The checking
    // direction then judges each tail of the body, so a branch that does not
    // fit is found even when the join of the branches is Value.
    if (lambda.return_type) {
        TypeId expected_return;
        if (sig.return_term) {
            expected_return = env_.typeFromTerm(*sig.return_term);
        } else {
            ResolveSiteGuard site(*this, expr);
            expected_return = resolveType(lambda.return_type);
        }
        const CheckSite site{"result of the lambda", false, false};
        if (involvesDependentType(expected_return) ||
            involvesDependentType(body_result.inferred_type)) {
            judgeTails(lambda.body, expected_return, site);
        } else if (!TypeRelation(env_).isConsistentSubtype(body_result.inferred_type,
                                                           expected_return)) {
            co_return TypeCheckResult::error(
                "Lambda body type " + env_.getTypeName(body_result.inferred_type) +
                " doesn't match return annotation " + env_.getTypeName(expected_return));
        } else {
            judgeTails(lambda.body, expected_return, site);
        }
        return_type = expected_return;  // Use annotated type for precision
    }

    co_return TypeCheckResult::ok(closeSignature(sig, return_type, lambda.is_variadic));
}

/**
 * @brief Synthesis rule for function application, ESHKOL_CALL_OP (Γ ⊢ (f a...) ⇒ τ).
 *
 * This is the largest and most detail-heavy synthesis rule in the checker:
 * it implements per-builtin typing for essentially all of Eshkol's
 * primitive procedures, then falls back to generic function-type lookup for
 * user-defined calls and inline lambdas.
 *
 * Structure:
 * - If there is no callee expression, synthesizes BuiltinTypes::Value.
 * - Determines whether the callee is a named builtin (a bare ESHKOL_VAR),
 *   and computes should_skip_builtin_designator_arg(), a local predicate
 *   identifying positional arguments that are compile-time designators
 *   rather than ordinary values (e.g. the ordering/width argument of
 *   atomic-, volatile-, target-intrinsic builtins) so those slots are not
 *   mistakenly type-checked as values.
 * - Pre-synthesizes every argument (skipping designator slots, which are
 *   given BuiltinTypes::Value) so nested sub-expressions are always
 *   type-checked even when the callee's own return type doesn't depend on
 *   argument types (e.g. `(display (vector-ref v -1))` still checks the
 *   vector-ref).
 * - If the callee is a recognized builtin name, dispatches through a long
 *   chain of name comparisons covering: arithmetic (+,-,*,/) with backward
 *   inference that narrows Value-typed variable operands to Number;
 *   comparison and numeric predicates (returns Boolean, also narrowing
 *   operands to Number); polymorphic type predicates (equal?, pair?,
 *   number?, ...); list operations with parametric Pair<A,B> tracking for
 *   car/cdr/cons (including the R7RS proper-vs-improper list narrowing rule
 *   for cons); string operations (with Value->String narrowing); numeric
 *   library functions (abs, sqrt, trig, floor/ceiling/round, expt, modulo,
 *   etc.); low-level FFI/memory intrinsics (volatile-load/store,
 *   atomic-load/store/exchange/compare-exchange/fetch-*, target-intrinsic,
 *   compiler-fence, memory-fence, addr-of, null-ptr, ptr->usize,
 *   usize->ptr, ptr-add); vector operations (vector-ref/length/set!/copy/
 *   append, list<->vector conversions); port and I/O predicates/procedures;
 *   promises; bytevectors; tensor/model save-load; rational and complex
 *   number constructors/accessors; DSP operations (fft, filters, window
 *   functions, convolution); numerical optimization (gradient-descent,
 *   adam, l-bfgs, conjugate-gradient, line-search, tensor-dot/norm/svd);
 *   display/newline/write, set!, begin, textual/binary I/O; and the
 *   not/and/or and `if`-as-procedure forms, with `if` computing the least
 *   common supertype of its branches via TypeRelation::join().
 * - If the callee is not (or is no longer, having fallen through) a
 *   recognized builtin, resolves its function type by looking it up in the
 *   context (named callee) or synthesizing it (inline lambda callee). If
 *   that resolves to a function type, checks argument count against the
 *   PiType (skipped for variadic callees) and checks each argument's
 *   synthesized type against the parameter type (allowing Value on either
 *   side, and using the relation's consistent-subtyping judgment), reporting a
 *   type issue via reportTypeIssue() for any mismatch, then returns the
 *   function's return type.
 * @return A TypeCheckResult per the builtin/generic rule above.
 * BuiltinTypes::Value is used as the fallback whenever the callee's
 * signature or the call itself cannot be determined precisely.
 */
ContinuationTask<TypeCheckResult> TypeChecker::synthesizeApplicationTask(eshkol_ast_t* expr) {
    const auto& call = expr->operation.call_op;

    // The function being called is in call.func, arguments are in call.variables
    const eshkol_ast_t* func_expr = call.func;

    // If we have no function expression, return Value
    if (!func_expr) {
        co_return TypeCheckResult::ok(BuiltinTypes::Value);
    }
    if (func_expr->node_id == eshkol::frontend::incremental_state_gateway_node ||
        func_expr->node_id == eshkol::frontend::incremental_check_gateway_node) {
        for (uint64_t i = 0; i < call.num_vars; ++i) {
            auto argument = co_await synthesizeTask(&call.variables[i]);
            if (!argument.success) co_return argument;
        }
        co_return TypeCheckResult::ok(func_expr->node_id == eshkol::frontend::incremental_state_gateway_node
            ? BuiltinTypes::Function : BuiltinTypes::Value);
    }

    // A compiler region is not an ordinary call to its marker spelling.
    // The graph pass owns admission of the function and synthetic helpers;
    // only the caller's point is an expression evaluated by this wrapper.
    if (func_expr->type == ESHKOL_VAR &&
        (func_expr->node_id == eshkol::frontend::differentiation_gateway_node ||
         func_expr->node_id == eshkol::frontend::differentiation_incremental_gateway_node)) {
        if (call.num_vars >= 2 && call.variables) {
            auto point = (co_await synthesizeTask(&call.variables[1]));
            if (!point.success) co_return point;
        }
        co_return TypeCheckResult::ok(func_expr->node_id == eshkol::frontend::differentiation_gateway_node
            ? BuiltinTypes::Value : BuiltinTypes::Function);
    }

    std::string builtin_name;
    const bool has_builtin_name = func_expr->type == ESHKOL_VAR && func_expr->variable.id;
    if (has_builtin_name) {
        builtin_name = func_expr->variable.id;
    }

    // `if` is lowered by the parser to a call to the builtin "if" (func == "if",
    // args = condition/then/else). Route it to synthesizeIfTask() BEFORE the generic
    // argument pre-synthesis below, so the then-branch is synthesized under
    // predicate-guarded narrowing rather than being eagerly checked without it.
    if (has_builtin_name && builtin_name == "if" && call.num_vars >= 2) {
        co_return (co_await synthesizeIfTask(expr));
    }

    const auto should_skip_builtin_designator_arg = [&](size_t index) {
        if (!has_builtin_name) {
            return false;
        }

        if (builtin_name == "compiler-fence" || builtin_name == "memory-fence" ||
            builtin_name == "volatile-load" || builtin_name == "volatile-store!") {
            return index == 0;
        }

        if (builtin_name == "atomic-load") {
            return index == 0 || index == 2;
        }

        if (builtin_name == "atomic-store!" || builtin_name == "atomic-exchange!" ||
            builtin_name == "atomic-fetch-add!" || builtin_name == "atomic-fetch-sub!" ||
            builtin_name == "atomic-fetch-and!" || builtin_name == "atomic-fetch-or!" ||
            builtin_name == "atomic-fetch-xor!") {
            return index == 0 || index == 3;
        }

        if (builtin_name == "atomic-compare-exchange!") {
            return index == 0 || index == 4 || index == 5;
        }

        if (builtin_name == "target-intrinsic") {
            return index == 0 || (index >= 2 && (index % 2) == 0);
        }

        return false;
    };

    // Pre-synthesize all arguments to ensure nested expressions are type-checked
    // (e.g., (display (vector-ref v -1)) must check the vector-ref even though
    // display itself doesn't need arg types for its return type)
    // A hole argument is expected at the callee's declared parameter type
    // (an arithmetic operator's operands are numbers).
    if (func_expr->type == ESHKOL_VAR && func_expr->variable.id) {
        const std::string callee_name = func_expr->variable.id;
        if (!ctx_.lookup(callee_name) && (callee_name == "+" || callee_name == "-" ||
                                          callee_name == "*" || callee_name == "/")) {
            for (size_t i = 0; i < call.num_vars; ++i) expectAt(&call.variables[i], BuiltinTypes::Number);
        }
        if (auto callee = ctx_.lookup(callee_name); callee && env_.isFunctionType(*callee)) {
            const auto params = env_.getFunctionParamTypes(*callee);
            for (size_t i = 0; i < call.num_vars && i < params.size(); ++i) {
                expectAt(&call.variables[i], params[i]);
            }
        }
    }
    std::vector<TypeCheckResult> arg_types;
    for (size_t i = 0; i < call.num_vars; ++i) {
        if (should_skip_builtin_designator_arg(i)) {
            arg_types.push_back(TypeCheckResult::ok(BuiltinTypes::Value));
            continue;
        }
        arg_types.push_back((co_await synthesizeTask(const_cast<eshkol_ast_t*>(&call.variables[i]))));
    }

    // A call to an enclosing named let's own loop binding supplies values for
    // its parameters; record their types so synthesizeLetTask() can type each
    // parameter by everything the loop carries in it. Only the innermost frame
    // of that name can be the target, and only when the name still resolves to
    // that frame's binding — an inner `let` rebinding the name shadows it.
    if (!loop_frames_.empty() && func_expr->type == ESHKOL_VAR && func_expr->variable.id) {
        const std::string callee = func_expr->variable.id;
        for (auto frame = loop_frames_.rbegin(); frame != loop_frames_.rend(); ++frame) {
            if (frame->name != callee) continue;
            auto scope = ctx_.bindingScopeOf(callee);
            auto bound = ctx_.lookup(callee);
            if (scope && *scope == frame->scope_index && bound && *bound == frame->loop_type) {
                ++frame->uses;
                size_t n = std::min(frame->args.size(), static_cast<size_t>(call.num_vars));
                for (size_t i = 0; i < n; ++i) {
                    if (arg_types[i].success) {
                        frame->args[i].push_back(arg_types[i].inferred_type);
                    }
                }
            }
            break;
        }
    }

    // Check for builtin operators first
    if (func_expr->type == ESHKOL_VAR && func_expr->variable.id) {
        std::string func_name = func_expr->variable.id;

        // Arithmetic operators: use pre-synthesized operand types and promote
        if (func_name == "+" || func_name == "-" || func_name == "*" || func_name == "/") {
            // Narrow Value-typed variable arguments to Number (backward type inference)
            for (size_t i = 0; i < call.num_vars; ++i) {
                if (call.variables[i].type == ESHKOL_VAR && call.variables[i].variable.id) {
                    auto cur_type = ctx_.lookup(call.variables[i].variable.id);
                    if (cur_type && *cur_type == BuiltinTypes::Value) {
                        ctx_.bind(call.variables[i].variable.id, BuiltinTypes::Number);
                    }
                }
            }
            if (call.num_vars >= 2 && arg_types[0].success && arg_types[1].success) {
                TypeId result_type = env_.promoteForArithmetic(
                    arg_types[0].inferred_type, arg_types[1].inferred_type);
                co_return TypeCheckResult::ok(result_type);
            }
            co_return TypeCheckResult::ok(BuiltinTypes::Number);
        }

        // Comparison operators return Boolean
        if (func_name == "<" || func_name == ">" || func_name == "<=" ||
            func_name == ">=" || func_name == "=" || func_name == "!=" ||
            func_name == "zero?" || func_name == "positive?" || func_name == "negative?" ||
            func_name == "odd?" || func_name == "even?") {
            // Narrow numeric comparison arguments to Number
            for (size_t i = 0; i < call.num_vars; ++i) {
                if (call.variables[i].type == ESHKOL_VAR && call.variables[i].variable.id) {
                    auto cur_type = ctx_.lookup(call.variables[i].variable.id);
                    if (cur_type && *cur_type == BuiltinTypes::Value) {
                        ctx_.bind(call.variables[i].variable.id, BuiltinTypes::Number);
                    }
                }
            }
            co_return TypeCheckResult::ok(BuiltinTypes::Boolean);
        }
        // Polymorphic predicates (work on any type, no narrowing)
        if (func_name == "equal?" || func_name == "eq?" || func_name == "eqv?" ||
            func_name == "null?" || func_name == "pair?" || func_name == "list?" ||
            func_name == "number?" || func_name == "string?" || func_name == "symbol?" ||
            func_name == "boolean?" || func_name == "vector?" || func_name == "procedure?" ||
            func_name == "integer?" || func_name == "real?" || func_name == "exact?" ||
            func_name == "inexact?" || func_name == "complex?" || func_name == "bignum?" ||
            func_name == "exact-integer?" || func_name == "char?" || func_name == "port?" ||
            func_name == "input-port?" || func_name == "output-port?" ||
            func_name == "eof-object?" || func_name == "bytevector?") {
            co_return TypeCheckResult::ok(BuiltinTypes::Boolean);
        }

        // List operations — with parametric pair type tracking
        if ((func_name == "car" || func_name == "first" || func_name == "cdr" ||
             func_name == "rest") &&
            call.num_vars >= 1 && arg_types[0].success &&
            env_.isTermType(arg_types[0].inferred_type)) {
            // A dependent pair (ADR-0042): the first projection has the first
            // component's type; the second has the second component's type
            // at the first component's value, (car p), when p is stable.
            TermStore& terms = env_.terms();
            const TermNode pair = terms.node(terms.normalize(env_.termOf(arg_types[0].inferred_type)));
            if (pair.kind == TermKind::Sigma) {
                if (func_name == "car" || func_name == "first") {
                    co_return TypeCheckResult::ok(env_.typeFromTerm(pair.args[0]));
                }
                if (!terms.mentionsBound(pair.args[1], 0)) {
                    co_return TypeCheckResult::ok(
                        env_.typeFromTerm(terms.instantiate(pair.args[1], {terms.intLit(0)})));
                }
                if (auto p = indexTermOf(&call.variables[0])) {
                    co_return TypeCheckResult::ok(env_.typeFromTerm(
                        terms.instantiate(pair.args[1], {terms.op("car", {*p})})));
                }
                co_return TypeCheckResult::ok(env_.eraseTerm(pair.args[1]));
            }
        }
        if (func_name == "car" || func_name == "first") {
            // If argument is a tracked Pair<A,B>, return A
            if (call.num_vars >= 1 && arg_types[0].success) {
                auto elems = env_.getPairElementTypes(arg_types[0].inferred_type);
                if (elems) {
                    co_return TypeCheckResult::ok(elems->first);
                }
            }
            co_return TypeCheckResult::ok(BuiltinTypes::Value);
        }
        if (func_name == "cdr" || func_name == "rest") {
            // If argument is a tracked Pair<A,B>, return B (precise element type)
            if (call.num_vars >= 1 && arg_types[0].success) {
                auto elems = env_.getPairElementTypes(arg_types[0].inferred_type);
                if (elems) {
                    co_return TypeCheckResult::ok(elems->second);
                }
                // cdr of a known List → List (proper list tail)
                TypeId arg_type = arg_types[0].inferred_type;
                if (arg_type == BuiltinTypes::List) {
                    co_return TypeCheckResult::ok(BuiltinTypes::List);
                }
                // cdr of bare Pair or Value → Value (could be anything)
                if (arg_type == BuiltinTypes::Value || arg_type == BuiltinTypes::Pair) {
                    co_return TypeCheckResult::ok(BuiltinTypes::Value);
                }
            }
            // Nothing above proved the argument is a proper list, so nothing
            // proves its tail is one. The tail of a dotted pair such as a
            // parser's (value . next-index) is whatever was consed there;
            // claiming List for it reported a correct index argument as
            // "expected Number, got List".
            co_return TypeCheckResult::ok(BuiltinTypes::Value);
        }
        if (func_name == "cons") {
            // R7RS: a list is either '() or (cons X list). When the cdr is
            // itself a List (or '()), (cons car cdr) is a proper List —
            // not Pair<A, List>. Otherwise it's a (potentially improper)
            // pair with distinct head/tail types.
            //
            // Quirk 1 (2026-04-24): previously always returned Pair<A, B>,
            // so the idiomatic accumulator pattern
            //   (let loop ((xs ...) (acc (list)))
            //     (loop (cdr xs) (cons (... ...) acc)))
            // produced a spurious "expected List, got Pair<List, List>"
            // warning on every run when the loop's `acc` parameter was
            // inferred as List but the recursive call passed a
            // (cons _ acc) — which the old rule typed as Pair<_, List>.
            if (call.num_vars >= 2 && arg_types[0].success && arg_types[1].success) {
                TypeId cdr_type = arg_types[1].inferred_type;
                // Narrow to List when the cdr is a List / Null.
                if (cdr_type == BuiltinTypes::List ||
                    cdr_type == BuiltinTypes::Null) {
                    co_return TypeCheckResult::ok(BuiltinTypes::List);
                }
                TypeId pair_type = env_.makePairType(
                    arg_types[0].inferred_type, cdr_type);
                co_return TypeCheckResult::ok(pair_type);
            }
            co_return TypeCheckResult::ok(BuiltinTypes::Pair);
        }
        if (func_name == "list" || func_name == "append" ||
            func_name == "reverse" || func_name == "map" || func_name == "filter" ||
            func_name == "reduce" || func_name == "for-each" ||
            func_name == "list-copy" || func_name == "list-set!") {
            co_return TypeCheckResult::ok(BuiltinTypes::List);
        }
        if (func_name == "length") {
            co_return TypeCheckResult::ok(BuiltinTypes::Int64);
        }

        // String operations — narrow Value-typed string arguments
        if (func_name == "string-append" || func_name == "substring" ||
            func_name == "string-upcase" || func_name == "string-downcase" ||
            func_name == "number->string" || func_name == "symbol->string") {
            // Narrow string arguments (not number->string which takes a number)
            if (func_name != "number->string" && func_name != "symbol->string") {
                for (size_t i = 0; i < call.num_vars; ++i) {
                    if (call.variables[i].type == ESHKOL_VAR && call.variables[i].variable.id) {
                        auto cur_type = ctx_.lookup(call.variables[i].variable.id);
                        if (cur_type && *cur_type == BuiltinTypes::Value) {
                            ctx_.bind(call.variables[i].variable.id, BuiltinTypes::String);
                        }
                    }
                }
            }
            co_return TypeCheckResult::ok(BuiltinTypes::String);
        }
        if (func_name == "string-length" || func_name == "string-byte-length" || func_name == "string->number") {
            // Narrow first arg to String
            if (call.num_vars >= 1 && call.variables[0].type == ESHKOL_VAR && call.variables[0].variable.id) {
                auto cur_type = ctx_.lookup(call.variables[0].variable.id);
                if (cur_type && *cur_type == BuiltinTypes::Value) {
                    ctx_.bind(call.variables[0].variable.id, BuiltinTypes::String);
                }
            }
            co_return TypeCheckResult::ok(BuiltinTypes::Int64);
        }
        if (func_name == "string=?" || func_name == "string<?" || func_name == "string>?") {
            // Narrow both args to String
            for (size_t i = 0; i < call.num_vars; ++i) {
                if (call.variables[i].type == ESHKOL_VAR && call.variables[i].variable.id) {
                    auto cur_type = ctx_.lookup(call.variables[i].variable.id);
                    if (cur_type && *cur_type == BuiltinTypes::Value) {
                        ctx_.bind(call.variables[i].variable.id, BuiltinTypes::String);
                    }
                }
            }
            co_return TypeCheckResult::ok(BuiltinTypes::Boolean);
        }

        // Math functions
        if (func_name == "abs" || func_name == "sqrt" || func_name == "exp" ||
            func_name == "log" || func_name == "sin" || func_name == "cos" ||
            func_name == "tan" || func_name == "asin" || func_name == "acos" ||
            func_name == "atan" || func_name == "floor" || func_name == "ceiling" ||
            func_name == "round" || func_name == "truncate" || func_name == "min" ||
            func_name == "max" || func_name == "expt" || func_name == "modulo" ||
            func_name == "remainder" || func_name == "quotient") {
            // Use pre-synthesized argument to determine if result is int or float
            if (call.num_vars >= 1 && arg_types[0].success) {
                // Most math functions return Float64, some preserve int
                if (func_name == "abs" || func_name == "min" || func_name == "max" ||
                    func_name == "modulo" || func_name == "remainder" || func_name == "quotient") {
                    co_return TypeCheckResult::ok(arg_types[0].inferred_type);
                }
            }
            co_return TypeCheckResult::ok(BuiltinTypes::Float64);
        }

        // Low-level pointer conversions
        auto resolve_low_level_type_designator =
            [&](const eshkol_ast_t& type_arg, const char* builtin,
                const char* role, bool allow_null) -> std::optional<TypeId> {
            if (type_arg.type != ESHKOL_VAR || !type_arg.variable.id) {
                reportTypeIssue(std::string(builtin) + " expects a " + role + " type name",
                                &type_arg);
                return std::nullopt;
            }

            auto type_id = env_.lookupType(type_arg.variable.id);
            if (!type_id) {
                reportTypeIssue(std::string(builtin) + " received unknown " + role + " type '" +
                                    std::string(type_arg.variable.id) + "'",
                                &type_arg);
                return std::nullopt;
            }

            switch (type_id->id) {
                case BuiltinTypes::Int8.id:
                case BuiltinTypes::Int16.id:
                case BuiltinTypes::Int32.id:
                case BuiltinTypes::Int64.id:
                case BuiltinTypes::ISize.id:
                case BuiltinTypes::UInt8.id:
                case BuiltinTypes::UInt16.id:
                case BuiltinTypes::UInt32.id:
                case BuiltinTypes::UInt64.id:
                case BuiltinTypes::USize.id:
                case BuiltinTypes::Pointer.id:
                    return *type_id;
                case BuiltinTypes::Null.id:
                    if (allow_null) {
                        return *type_id;
                    }
                    [[fallthrough]];
                default:
                    reportTypeIssue(std::string(builtin) + " does not support " + role +
                                        " type '" + std::string(type_arg.variable.id) + "'",
                                    &type_arg);
                    return std::nullopt;
            }
        };

        auto resolve_fence_ordering =
            [&](const eshkol_ast_t& ordering_arg, const char* builtin) -> bool {
            if (ordering_arg.type != ESHKOL_VAR || !ordering_arg.variable.id) {
                reportTypeIssue(std::string(builtin) +
                                    " expects a fence ordering as its first argument",
                                &ordering_arg);
                return false;
            }

            const std::string ordering_name = ordering_arg.variable.id;
            if (ordering_name == "acquire" ||
                ordering_name == "release" ||
                ordering_name == "acq-rel" ||
                ordering_name == "seq-cst") {
                return true;
            }

            reportTypeIssue(std::string(builtin) + " does not support fence ordering '" +
                                ordering_name + "'",
                            &ordering_arg);
            return false;
        };

        auto resolve_atomic_ordering =
            [&](const eshkol_ast_t& ordering_arg, const char* builtin,
                bool for_store) -> bool {
            if (ordering_arg.type != ESHKOL_VAR || !ordering_arg.variable.id) {
                reportTypeIssue(std::string(builtin) +
                                    " expects a memory ordering designator",
                                &ordering_arg);
                return false;
            }

            const std::string ordering_name = ordering_arg.variable.id;
            if (ordering_name == "relaxed" || ordering_name == "seq-cst") {
                return true;
            }
            if (!for_store && ordering_name == "acquire") {
                return true;
            }
            if (for_store && ordering_name == "release") {
                return true;
            }

            reportTypeIssue(std::string(builtin) + " does not support memory ordering '" +
                                ordering_name + "' for " +
                                (for_store ? "atomic stores" : "atomic loads"),
                            &ordering_arg);
            return false;
        };

        auto resolve_atomic_rmw_ordering =
            [&](const eshkol_ast_t& ordering_arg, const char* builtin) -> bool {
            if (ordering_arg.type != ESHKOL_VAR || !ordering_arg.variable.id) {
                reportTypeIssue(std::string(builtin) +
                                    " expects a memory ordering designator",
                                &ordering_arg);
                return false;
            }

            const std::string ordering_name = ordering_arg.variable.id;
            if (ordering_name == "relaxed" ||
                ordering_name == "acquire" ||
                ordering_name == "release" ||
                ordering_name == "acq-rel" ||
                ordering_name == "seq-cst") {
                return true;
            }

            reportTypeIssue(std::string(builtin) + " does not support memory ordering '" +
                                ordering_name + "' for atomic read-modify-write operations",
                            &ordering_arg);
            return false;
        };

        auto atomic_cmpxchg_failure_ordering_allowed =
            [](const std::string& success_name,
               const std::string& failure_name) -> bool {
            if (failure_name == "release" || failure_name == "acq-rel") {
                return false;
            }
            if (success_name == "relaxed") {
                return failure_name == "relaxed";
            }
            if (success_name == "acquire") {
                return failure_name == "relaxed" || failure_name == "acquire";
            }
            if (success_name == "release") {
                return failure_name == "relaxed";
            }
            if (success_name == "acq-rel") {
                return failure_name == "relaxed" || failure_name == "acquire";
            }
            if (success_name == "seq-cst") {
                return failure_name == "relaxed" || failure_name == "acquire" ||
                       failure_name == "seq-cst";
            }
            return false;
        };

        auto resolve_atomic_cmpxchg_failure_ordering =
            [&](const eshkol_ast_t& success_arg, const eshkol_ast_t& failure_arg,
                const char* builtin) -> bool {
            if (failure_arg.type != ESHKOL_VAR || !failure_arg.variable.id) {
                reportTypeIssue(std::string(builtin) +
                                    " expects a failure memory ordering designator",
                                &failure_arg);
                return false;
            }

            const std::string failure_name = failure_arg.variable.id;
            if (failure_name != "relaxed" && failure_name != "acquire" &&
                failure_name != "seq-cst") {
                reportTypeIssue(std::string(builtin) +
                                    " failure ordering must be relaxed, acquire, or seq-cst",
                                &failure_arg);
                return false;
            }

            if (success_arg.type != ESHKOL_VAR || !success_arg.variable.id) {
                return true;
            }

            const std::string success_name = success_arg.variable.id;
            if (success_name != "relaxed" && success_name != "acquire" &&
                success_name != "release" && success_name != "acq-rel" &&
                success_name != "seq-cst") {
                return true;
            }

            if (!atomic_cmpxchg_failure_ordering_allowed(success_name, failure_name)) {
                reportTypeIssue(std::string(builtin) +
                                    " failure ordering cannot be stronger than success ordering",
                                &failure_arg);
                return false;
            }

            return true;
        };

        if (func_name == "volatile-load") {
            auto load_type = call.num_vars >= 1
                                 ? resolve_low_level_type_designator(
                                       call.variables[0], "volatile-load", "machine", false)
                                 : std::nullopt;

            if (call.num_vars != 2) {
                reportTypeIssue("volatile-load expects exactly 2 arguments", expr);
            } else if (arg_types[1].success) {
                TypeId pointer_type = arg_types[1].inferred_type;
                if (pointer_type == BuiltinTypes::Value &&
                    call.variables[1].type == ESHKOL_VAR &&
                    call.variables[1].variable.id) {
                    ctx_.bind(call.variables[1].variable.id, BuiltinTypes::Pointer);
                } else if (pointer_type != BuiltinTypes::Pointer) {
                    reportTypeIssue("volatile-load expects a Ptr address operand",
                                    &call.variables[1]);
                }
            }

            co_return TypeCheckResult::ok(load_type.value_or(BuiltinTypes::Value));
        }

        if (func_name == "volatile-store!") {
            auto store_type = call.num_vars >= 1
                                  ? resolve_low_level_type_designator(
                                        call.variables[0], "volatile-store!", "machine", false)
                                  : std::nullopt;

            if (call.num_vars != 3) {
                reportTypeIssue("volatile-store! expects exactly 3 arguments", expr);
            } else {
                if (arg_types[1].success) {
                    TypeId pointer_type = arg_types[1].inferred_type;
                    if (pointer_type == BuiltinTypes::Value &&
                        call.variables[1].type == ESHKOL_VAR &&
                        call.variables[1].variable.id) {
                        ctx_.bind(call.variables[1].variable.id, BuiltinTypes::Pointer);
                    } else if (pointer_type != BuiltinTypes::Pointer) {
                        reportTypeIssue("volatile-store! expects a Ptr address operand",
                                        &call.variables[1]);
                    }
                }

                if (store_type && arg_types[2].success) {
                    TypeId value_type = arg_types[2].inferred_type;
                    if (*store_type == BuiltinTypes::Pointer) {
                        if (value_type == BuiltinTypes::Value &&
                            call.variables[2].type == ESHKOL_VAR &&
                            call.variables[2].variable.id) {
                            ctx_.bind(call.variables[2].variable.id, BuiltinTypes::Pointer);
                        } else if (value_type != BuiltinTypes::Pointer) {
                            reportTypeIssue("volatile-store! expects a Ptr value for pointer stores",
                                            &call.variables[2]);
                        }
                    } else if (value_type == BuiltinTypes::Value &&
                               call.variables[2].type == ESHKOL_VAR &&
                               call.variables[2].variable.id) {
                        ctx_.bind(call.variables[2].variable.id, *store_type);
                    } else if (!env_.isSubtype(value_type, BuiltinTypes::Integer)) {
                        reportTypeIssue(
                            "volatile-store! expects an integer value compatible with the machine type",
                            &call.variables[2]);
                    }
                }
            }

            co_return TypeCheckResult::ok(BuiltinTypes::Null);
        }

        if (func_name == "atomic-load") {
            auto load_type = call.num_vars >= 1
                                 ? resolve_low_level_type_designator(
                                       call.variables[0], "atomic-load", "machine", false)
                                 : std::nullopt;

            if (call.num_vars != 3) {
                reportTypeIssue("atomic-load expects exactly 3 arguments", expr);
            } else {
                if (arg_types[1].success) {
                    TypeId pointer_type = arg_types[1].inferred_type;
                    if (pointer_type == BuiltinTypes::Value &&
                        call.variables[1].type == ESHKOL_VAR &&
                        call.variables[1].variable.id) {
                        ctx_.bind(call.variables[1].variable.id, BuiltinTypes::Pointer);
                    } else if (pointer_type != BuiltinTypes::Pointer) {
                        reportTypeIssue("atomic-load expects a Ptr address operand",
                                        &call.variables[1]);
                    }
                }
                resolve_atomic_ordering(call.variables[2], "atomic-load", false);
            }

            co_return TypeCheckResult::ok(load_type.value_or(BuiltinTypes::Value));
        }

        if (func_name == "atomic-store!") {
            auto store_type = call.num_vars >= 1
                                  ? resolve_low_level_type_designator(
                                        call.variables[0], "atomic-store!", "machine", false)
                                  : std::nullopt;

            if (call.num_vars != 4) {
                reportTypeIssue("atomic-store! expects exactly 4 arguments", expr);
            } else {
                if (arg_types[1].success) {
                    TypeId pointer_type = arg_types[1].inferred_type;
                    if (pointer_type == BuiltinTypes::Value &&
                        call.variables[1].type == ESHKOL_VAR &&
                        call.variables[1].variable.id) {
                        ctx_.bind(call.variables[1].variable.id, BuiltinTypes::Pointer);
                    } else if (pointer_type != BuiltinTypes::Pointer) {
                        reportTypeIssue("atomic-store! expects a Ptr address operand",
                                        &call.variables[1]);
                    }
                }

                if (store_type && arg_types[2].success) {
                    TypeId value_type = arg_types[2].inferred_type;
                    if (*store_type == BuiltinTypes::Pointer) {
                        if (value_type == BuiltinTypes::Value &&
                            call.variables[2].type == ESHKOL_VAR &&
                            call.variables[2].variable.id) {
                            ctx_.bind(call.variables[2].variable.id, BuiltinTypes::Pointer);
                        } else if (value_type != BuiltinTypes::Pointer) {
                            reportTypeIssue("atomic-store! expects a Ptr value for pointer stores",
                                            &call.variables[2]);
                        }
                    } else if (value_type == BuiltinTypes::Value &&
                               call.variables[2].type == ESHKOL_VAR &&
                               call.variables[2].variable.id) {
                        ctx_.bind(call.variables[2].variable.id, *store_type);
                    } else if (!env_.isSubtype(value_type, BuiltinTypes::Integer)) {
                        reportTypeIssue(
                            "atomic-store! expects an integer value compatible with the machine type",
                            &call.variables[2]);
                    }
                }

                resolve_atomic_ordering(call.variables[3], "atomic-store!", true);
            }

            co_return TypeCheckResult::ok(BuiltinTypes::Null);
        }

        if (func_name == "atomic-exchange!") {
            auto exchange_type = call.num_vars >= 1
                                     ? resolve_low_level_type_designator(
                                           call.variables[0], "atomic-exchange!", "machine", false)
                                     : std::nullopt;

            if (call.num_vars != 4) {
                reportTypeIssue("atomic-exchange! expects exactly 4 arguments", expr);
            } else {
                if (arg_types[1].success) {
                    TypeId pointer_type = arg_types[1].inferred_type;
                    if (pointer_type == BuiltinTypes::Value &&
                        call.variables[1].type == ESHKOL_VAR &&
                        call.variables[1].variable.id) {
                        ctx_.bind(call.variables[1].variable.id, BuiltinTypes::Pointer);
                    } else if (pointer_type != BuiltinTypes::Pointer) {
                        reportTypeIssue("atomic-exchange! expects a Ptr address operand",
                                        &call.variables[1]);
                    }
                }

                if (exchange_type && arg_types[2].success) {
                    TypeId value_type = arg_types[2].inferred_type;
                    if (*exchange_type == BuiltinTypes::Pointer) {
                        if (value_type == BuiltinTypes::Value &&
                            call.variables[2].type == ESHKOL_VAR &&
                            call.variables[2].variable.id) {
                            ctx_.bind(call.variables[2].variable.id, BuiltinTypes::Pointer);
                        } else if (value_type != BuiltinTypes::Pointer) {
                            reportTypeIssue("atomic-exchange! expects a Ptr value for pointer exchanges",
                                            &call.variables[2]);
                        }
                    } else if (value_type == BuiltinTypes::Value &&
                               call.variables[2].type == ESHKOL_VAR &&
                               call.variables[2].variable.id) {
                        ctx_.bind(call.variables[2].variable.id, *exchange_type);
                    } else if (!env_.isSubtype(value_type, BuiltinTypes::Integer)) {
                        reportTypeIssue(
                            "atomic-exchange! expects an integer value compatible with the machine type",
                            &call.variables[2]);
                    }
                }

                resolve_atomic_rmw_ordering(call.variables[3], "atomic-exchange!");
            }

            co_return TypeCheckResult::ok(exchange_type.value_or(BuiltinTypes::Value));
        }

        if (func_name == "atomic-compare-exchange!") {
            auto cas_type = call.num_vars >= 1
                                ? resolve_low_level_type_designator(
                                      call.variables[0], "atomic-compare-exchange!",
                                      "machine", false)
                                : std::nullopt;

            if (call.num_vars != 6) {
                reportTypeIssue("atomic-compare-exchange! expects exactly 6 arguments",
                                expr);
            } else {
                if (arg_types[1].success) {
                    TypeId pointer_type = arg_types[1].inferred_type;
                    if (pointer_type == BuiltinTypes::Value &&
                        call.variables[1].type == ESHKOL_VAR &&
                        call.variables[1].variable.id) {
                        ctx_.bind(call.variables[1].variable.id, BuiltinTypes::Pointer);
                    } else if (pointer_type != BuiltinTypes::Pointer) {
                        reportTypeIssue("atomic-compare-exchange! expects a Ptr address operand",
                                        &call.variables[1]);
                    }
                }

                auto check_cas_value_operand = [&](size_t index, const char* role) {
                    if (!cas_type || !arg_types[index].success) {
                        return;
                    }

                    TypeId value_type = arg_types[index].inferred_type;
                    if (*cas_type == BuiltinTypes::Pointer) {
                        if (value_type == BuiltinTypes::Value &&
                            call.variables[index].type == ESHKOL_VAR &&
                            call.variables[index].variable.id) {
                            ctx_.bind(call.variables[index].variable.id,
                                      BuiltinTypes::Pointer);
                        } else if (value_type != BuiltinTypes::Pointer) {
                            reportTypeIssue(
                                std::string("atomic-compare-exchange! expects a Ptr ") +
                                    role + " value for pointer compare-exchanges",
                                &call.variables[index]);
                        }
                    } else if (value_type == BuiltinTypes::Value &&
                               call.variables[index].type == ESHKOL_VAR &&
                               call.variables[index].variable.id) {
                        ctx_.bind(call.variables[index].variable.id, *cas_type);
                    } else if (!env_.isSubtype(value_type, BuiltinTypes::Integer)) {
                        reportTypeIssue(
                            std::string("atomic-compare-exchange! expects an integer ") +
                                role + " value compatible with the machine type",
                            &call.variables[index]);
                    }
                };

                check_cas_value_operand(2, "expected");
                check_cas_value_operand(3, "desired");

                resolve_atomic_rmw_ordering(call.variables[4],
                                            "atomic-compare-exchange!");
                resolve_atomic_cmpxchg_failure_ordering(
                    call.variables[4], call.variables[5], "atomic-compare-exchange!");
            }

            co_return TypeCheckResult::ok(cas_type.value_or(BuiltinTypes::Value));
        }

        if (func_name == "atomic-fetch-add!" || func_name == "atomic-fetch-sub!" ||
            func_name == "atomic-fetch-and!" || func_name == "atomic-fetch-or!" ||
            func_name == "atomic-fetch-xor!") {
            const char* builtin = func_name.c_str();
            auto rmw_type = call.num_vars >= 1
                                ? resolve_low_level_type_designator(
                                      call.variables[0], builtin, "machine", false)
                                : std::nullopt;

            if (rmw_type && *rmw_type == BuiltinTypes::Pointer) {
                reportTypeIssue(func_name + " requires an integer machine type",
                                &call.variables[0]);
            }

            if (call.num_vars != 4) {
                reportTypeIssue(func_name + " expects exactly 4 arguments", expr);
            } else {
                if (arg_types[1].success) {
                    TypeId pointer_type = arg_types[1].inferred_type;
                    if (pointer_type == BuiltinTypes::Value &&
                        call.variables[1].type == ESHKOL_VAR &&
                        call.variables[1].variable.id) {
                        ctx_.bind(call.variables[1].variable.id, BuiltinTypes::Pointer);
                    } else if (pointer_type != BuiltinTypes::Pointer) {
                        reportTypeIssue(func_name + " expects a Ptr address operand",
                                        &call.variables[1]);
                    }
                }

                if (rmw_type && *rmw_type != BuiltinTypes::Pointer &&
                    arg_types[2].success) {
                    TypeId value_type = arg_types[2].inferred_type;
                    if (value_type == BuiltinTypes::Value &&
                        call.variables[2].type == ESHKOL_VAR &&
                        call.variables[2].variable.id) {
                        ctx_.bind(call.variables[2].variable.id, *rmw_type);
                    } else if (!env_.isSubtype(value_type, BuiltinTypes::Integer)) {
                        reportTypeIssue(
                            func_name + " expects an integer value compatible with the machine type",
                            &call.variables[2]);
                    }
                }

                resolve_atomic_rmw_ordering(call.variables[3], builtin);
            }

            co_return TypeCheckResult::ok(rmw_type.value_or(BuiltinTypes::Value));
        }

        if (func_name == "target-intrinsic") {
            auto return_type = call.num_vars >= 1
                                   ? resolve_low_level_type_designator(
                                         call.variables[0], "target-intrinsic", "return", true)
                                   : std::nullopt;

            if (call.num_vars < 2) {
                reportTypeIssue(
                    "target-intrinsic expects a return type, intrinsic name, and zero or more typed arguments",
                    expr);
            } else {
                if (call.variables[1].type != ESHKOL_STRING || !call.variables[1].str_val.ptr) {
                    reportTypeIssue(
                        "target-intrinsic expects an LLVM intrinsic name string as its second argument",
                        &call.variables[1]);
                }

                if ((call.num_vars % 2) != 0) {
                    reportTypeIssue(
                        "target-intrinsic expects argument type/value pairs after the intrinsic name",
                        expr);
                }

                for (size_t i = 2; i + 1 < call.num_vars; i += 2) {
                    auto arg_type = resolve_low_level_type_designator(
                        call.variables[i], "target-intrinsic", "argument", false);
                    if (!arg_type || !arg_types[i + 1].success) {
                        continue;
                    }

                    TypeId value_type = arg_types[i + 1].inferred_type;
                    if (*arg_type == BuiltinTypes::Pointer) {
                        if (value_type == BuiltinTypes::Value &&
                            call.variables[i + 1].type == ESHKOL_VAR &&
                            call.variables[i + 1].variable.id) {
                            ctx_.bind(call.variables[i + 1].variable.id, BuiltinTypes::Pointer);
                        } else if (value_type != BuiltinTypes::Pointer) {
                            reportTypeIssue(
                                "target-intrinsic expects a Ptr value for pointer-typed arguments",
                                &call.variables[i + 1]);
                        }
                    } else if (value_type == BuiltinTypes::Value &&
                               call.variables[i + 1].type == ESHKOL_VAR &&
                               call.variables[i + 1].variable.id) {
                        ctx_.bind(call.variables[i + 1].variable.id, *arg_type);
                    } else if (!env_.isSubtype(value_type, BuiltinTypes::Integer)) {
                        reportTypeIssue(
                            "target-intrinsic expects integer-compatible values for machine integer arguments",
                            &call.variables[i + 1]);
                    }
                }
            }

            co_return TypeCheckResult::ok(return_type.value_or(BuiltinTypes::Value));
        }

        if (func_name == "compiler-fence") {
            if (call.num_vars != 1) {
                reportTypeIssue("compiler-fence expects exactly 1 ordering argument", expr);
            } else {
                resolve_fence_ordering(call.variables[0], "compiler-fence");
            }
            co_return TypeCheckResult::ok(BuiltinTypes::Null);
        }

        if (func_name == "memory-fence") {
            if (call.num_vars != 1) {
                reportTypeIssue("memory-fence expects exactly 1 ordering argument", expr);
            } else {
                resolve_fence_ordering(call.variables[0], "memory-fence");
            }
            co_return TypeCheckResult::ok(BuiltinTypes::Null);
        }

        if (func_name == "addr-of") {
            if (call.num_vars != 1) {
                reportTypeIssue("addr-of expects exactly 1 argument", expr);
            } else if (call.variables[0].type != ESHKOL_VAR ||
                       !call.variables[0].variable.id) {
                reportTypeIssue("addr-of requires a variable reference", &call.variables[0]);
            }
            co_return TypeCheckResult::ok(BuiltinTypes::Pointer);
        }
        if (func_name == "null-ptr") {
            co_return TypeCheckResult::ok(BuiltinTypes::Pointer);
        }
        if (func_name == "ptr->usize") {
            if (call.num_vars >= 1 && arg_types[0].success) {
                TypeId arg_type = arg_types[0].inferred_type;
                if (arg_type == BuiltinTypes::Value &&
                    call.variables[0].type == ESHKOL_VAR &&
                    call.variables[0].variable.id) {
                    ctx_.bind(call.variables[0].variable.id, BuiltinTypes::Pointer);
                } else if (arg_type != BuiltinTypes::Pointer) {
                    reportTypeIssue("ptr->usize expects a Ptr argument", &call.variables[0]);
                }
            }
            co_return TypeCheckResult::ok(BuiltinTypes::USize);
        }
        if (func_name == "usize->ptr") {
            if (call.num_vars >= 1 && arg_types[0].success) {
                TypeId arg_type = arg_types[0].inferred_type;
                if (arg_type == BuiltinTypes::Value &&
                    call.variables[0].type == ESHKOL_VAR &&
                    call.variables[0].variable.id) {
                    ctx_.bind(call.variables[0].variable.id, BuiltinTypes::USize);
                } else if (!env_.isSubtype(arg_type, BuiltinTypes::Integer)) {
                    reportTypeIssue("usize->ptr expects an integer address value", &call.variables[0]);
                }
            }
            co_return TypeCheckResult::ok(BuiltinTypes::Pointer);
        }
        if (func_name == "ptr-add") {
            if (call.num_vars != 2) {
                reportTypeIssue("ptr-add expects exactly 2 arguments", expr);
            } else {
                if (arg_types[0].success) {
                    TypeId pointer_type = arg_types[0].inferred_type;
                    if (pointer_type == BuiltinTypes::Value &&
                        call.variables[0].type == ESHKOL_VAR &&
                        call.variables[0].variable.id) {
                        ctx_.bind(call.variables[0].variable.id, BuiltinTypes::Pointer);
                    } else if (pointer_type != BuiltinTypes::Pointer) {
                        reportTypeIssue("ptr-add expects a Ptr base operand",
                                        &call.variables[0]);
                    }
                }

                if (arg_types[1].success) {
                    TypeId offset_type = arg_types[1].inferred_type;
                    if (offset_type == BuiltinTypes::Value &&
                        call.variables[1].type == ESHKOL_VAR &&
                        call.variables[1].variable.id) {
                        ctx_.bind(call.variables[1].variable.id, BuiltinTypes::ISize);
                    } else if (!env_.isSubtype(offset_type, BuiltinTypes::Integer)) {
                        reportTypeIssue("ptr-add expects an integer byte offset",
                                        &call.variables[1]);
                    }
                }
            }
            co_return TypeCheckResult::ok(BuiltinTypes::Pointer);
        }

        // Vector operations. A vector whose length is known statically has
        // the length-indexed type (vector Value n) (ADR-0042): the length
        // never changes, the elements may (vector-set!), so only the length
        // is part of the synthesized type.
        if (func_name == "vector" || func_name == "make-vector") {
            TermStore& terms = env_.terms();
            std::optional<TermRef> length;
            if (func_name == "vector") {
                length = terms.intLit(static_cast<int64_t>(call.num_vars));
            } else if (call.num_vars >= 1) {
                length = indexTermOf(&call.variables[0]);
            }
            if (length) {
                co_return TypeCheckResult::ok(env_.typeFromTerm(
                    terms.app("vector", {env_.termOf(BuiltinTypes::Value), *length})));
            }
            co_return TypeCheckResult::ok(BuiltinTypes::Vector);
        }
        if (func_name == "vector-copy") {
            co_return TypeCheckResult::ok(BuiltinTypes::Vector);
        }
        if (func_name == "vector-ref" || func_name == "vector-set!") {
            if (call.num_vars >= 2) {
                const eshkol_ast_t& idx_arg = call.variables[1];
                // Dimension checking: if index is a literal, validate non-negative
                if (idx_arg.type == ESHKOL_INT64 && idx_arg.int64_val < 0) {
                    reportTypeIssue(func_name + ": negative index " +
                        std::to_string(idx_arg.int64_val), &idx_arg);
                } else if (arg_types[0].success && env_.isTermType(arg_types[0].inferred_type)) {
                    // A length-indexed vector: an index that is known to be
                    // past the end is a failed obligation.
                    TermStore& terms = env_.terms();
                    const TermNode vec =
                        terms.node(terms.normalize(env_.termOf(arg_types[0].inferred_type)));
                    auto index = indexTermOf(&idx_arg);
                    if (vec.kind == TermKind::App && vec.name == "vector" &&
                        vec.args.size() == 2 && index) {
                        const TermNode len = terms.node(terms.normalize(vec.args[1]));
                        const TermNode idx = terms.node(terms.normalize(*index));
                        if (len.kind == TermKind::IntLit && idx.kind == TermKind::IntLit &&
                            idx.value >= len.value && idx.value >= 0) {
                            // An index known statically to be past a
                            // length known statically: a type error of
                            // the program's own values, reported with
                            // the mode's severity (the runtime check
                            // still raises it as a catchable condition).
                            reportTypeIssue(func_name + ": index " + std::to_string(idx.value) +
                                                 " is outside " +
                                                 env_.getTypeName(arg_types[0].inferred_type),
                                             &idx_arg);
                        }
                    }
                }
            }
            if (func_name == "vector-set!") co_return TypeCheckResult::ok(BuiltinTypes::Null);
            // The element type of a length-indexed vector, when one was declared.
            if (arg_types[0].success && env_.isTermType(arg_types[0].inferred_type)) {
                TermStore& terms = env_.terms();
                const TermNode vec =
                    terms.node(terms.normalize(env_.termOf(arg_types[0].inferred_type)));
                if (vec.kind == TermKind::App && vec.name == "vector" && vec.args.size() == 2) {
                    co_return TypeCheckResult::ok(env_.typeFromTerm(vec.args[0]));
                }
            }
            co_return TypeCheckResult::ok(BuiltinTypes::Value);
        }
        if (func_name == "vector-length") {
            co_return TypeCheckResult::ok(BuiltinTypes::Int64);
        }
        if (func_name == "vector-copy!" || func_name == "vector-fill!") {
            co_return TypeCheckResult::ok(BuiltinTypes::Null);
        }
        if (func_name == "vector-append" || func_name == "list->vector") {
            co_return TypeCheckResult::ok(BuiltinTypes::Vector);
        }
        if (func_name == "vector->list") {
            co_return TypeCheckResult::ok(BuiltinTypes::List);
        }

        // Port operations
        if (func_name == "current-input-port" || func_name == "current-output-port" ||
            func_name == "current-error-port") {
            co_return TypeCheckResult::ok(BuiltinTypes::Value);
        }
        if (func_name == "input-port?" || func_name == "output-port?" ||
            func_name == "port?" || func_name == "char-ready?") {
            co_return TypeCheckResult::ok(BuiltinTypes::Boolean);
        }
        if (func_name == "read-char" || func_name == "peek-char") {
            co_return TypeCheckResult::ok(BuiltinTypes::Value);
        }
        if (func_name == "make-promise" || func_name == "%make-lazy-promise" ||
            func_name == "%make-lazy-promise-force" || func_name == "force") {
            co_return TypeCheckResult::ok(BuiltinTypes::Value);
        }
        if (func_name == "promise?") {
            co_return TypeCheckResult::ok(BuiltinTypes::Boolean);
        }
        // Bytevector operations
        if (func_name == "make-bytevector" || func_name == "bytevector" ||
            func_name == "bytevector-copy" || func_name == "bytevector-append" ||
            func_name == "string->utf8") {
            co_return TypeCheckResult::ok(BuiltinTypes::Value);
        }
        if (func_name == "bytevector-length" || func_name == "bytevector-u8-ref") {
            co_return TypeCheckResult::ok(BuiltinTypes::Int64);
        }
        if (func_name == "bytevector-u8-set!" || func_name == "bytevector-copy!") {
            co_return TypeCheckResult::ok(BuiltinTypes::Null);
        }
        if (func_name == "bytevector?") {
            co_return TypeCheckResult::ok(BuiltinTypes::Boolean);
        }
        if (func_name == "utf8->string") {
            co_return TypeCheckResult::ok(BuiltinTypes::String);
        }
        if (func_name == "tensor-save" || func_name == "model-save") {
            co_return TypeCheckResult::ok(BuiltinTypes::Boolean);
        }
        if (func_name == "tensor-load") {
            co_return TypeCheckResult::ok(BuiltinTypes::Tensor);
        }
        if (func_name == "model-load") {
            co_return TypeCheckResult::ok(BuiltinTypes::List);
        }

        // Rational operations
        if (func_name == "rational?" || func_name == "exact-rational?") {
            co_return TypeCheckResult::ok(BuiltinTypes::Boolean);
        }
        if (func_name == "numerator" || func_name == "denominator") {
            co_return TypeCheckResult::ok(BuiltinTypes::Int64);
        }
        if (func_name == "make-rational" || func_name == "rationalize") {
            co_return TypeCheckResult::ok(BuiltinTypes::Number);
        }
        if (func_name == "make-complex" || func_name == "make-rectangular" || func_name == "make-polar") {
            co_return TypeCheckResult::ok(BuiltinTypes::Complex);
        }
        if (func_name == "real-part" || func_name == "imag-part" ||
            func_name == "magnitude" || func_name == "angle") {
            co_return TypeCheckResult::ok(BuiltinTypes::Float64);
        }

        // Signal Processing Filters (stdlib: signal.filters)
        if (func_name == "fft" || func_name == "ifft" ||
            func_name == "hamming-window" || func_name == "hann-window" ||
            func_name == "blackman-window" || func_name == "kaiser-window" ||
            func_name == "apply-window" || func_name == "convolve" ||
            func_name == "fast-convolve" || func_name == "fir-filter" ||
            func_name == "iir-filter") {
            co_return TypeCheckResult::ok(BuiltinTypes::Vector);
        }
        if (func_name == "butterworth-lowpass" || func_name == "butterworth-highpass" ||
            func_name == "butterworth-bandpass" || func_name == "frequency-response") {
            co_return TypeCheckResult::ok(BuiltinTypes::Pair);
        }

        // Optimization Algorithms (stdlib: ml.optimization)
        if (func_name == "gradient-descent" || func_name == "adam" ||
            func_name == "l-bfgs" || func_name == "conjugate-gradient") {
            co_return TypeCheckResult::ok(BuiltinTypes::Vector);
        }
        if (func_name == "line-search" || func_name == "tensor-dot" ||
            func_name == "tensor-norm") {
            co_return TypeCheckResult::ok(BuiltinTypes::Float64);
        }
        if (func_name == "tensor-svd") {
            co_return TypeCheckResult::ok(BuiltinTypes::List);
        }

        // I/O operations
        if (func_name == "display" || func_name == "newline" || func_name == "write") {
            co_return TypeCheckResult::ok(BuiltinTypes::Null);
        }

        // Mutation operations — borrow check the target
        if (func_name == "set!") {
            if (call.num_vars >= 1 && call.variables[0].type == ESHKOL_VAR &&
                call.variables[0].variable.id) {
                std::string target = call.variables[0].variable.id;
                // Check borrow rules: can't mutate a shared-borrowed value
                if (!borrow_.canBorrowMut(target)) {
                    auto state = borrow_.getState(target);
                    if (state == BorrowState::BorrowedShared) {
                        reportTypeIssue("cannot set! '" + target +
                            "': value is borrowed immutably", &call.variables[0]);
                    } else if (state == BorrowState::Moved) {
                        reportTypeIssue("cannot set! '" + target +
                            "': value has been moved", &call.variables[0]);
                    }
                }
            }
            co_return TypeCheckResult::ok(BuiltinTypes::Null);
        }

        // Begin expression - returns type of last expression (already pre-synthesized)
        if (func_name == "begin") {
            if (call.num_vars == 0) {
                co_return TypeCheckResult::ok(BuiltinTypes::Null);
            }
            for (size_t i = 0; i + 1 < call.num_vars; ++i) {
                if (arg_types[i].success) reportDiscardedLinear(arg_types[i].inferred_type, &call.variables[i]);
            }
            co_return arg_types[call.num_vars - 1];
        }
        if (func_name == "read" || func_name == "read-line" || func_name == "read-string") {
            co_return TypeCheckResult::ok(BuiltinTypes::String);
        }

        // Binary I/O
        if (func_name == "open-binary-input-file" || func_name == "open-binary-output-file") {
            co_return TypeCheckResult::ok(BuiltinTypes::Value);
        }
        if (func_name == "read-u8" || func_name == "read-bytevector" || func_name == "read-bytevector!") {
            co_return TypeCheckResult::ok(BuiltinTypes::Value);
        }
        if (func_name == "write-u8" || func_name == "write-bytevector") {
            co_return TypeCheckResult::ok(BuiltinTypes::Null);
        }
        if (func_name == "u8-ready?") {
            co_return TypeCheckResult::ok(BuiltinTypes::Boolean);
        }

        // Boolean operations
        if (func_name == "not" || func_name == "and" || func_name == "or") {
            co_return TypeCheckResult::ok(BuiltinTypes::Boolean);
        }

        // `if` never reaches this point: it is routed to synthesizeIfTask()
        // before the arguments are pre-synthesized.
    }

    // Try to determine the function type from context
    TypeId func_type = BuiltinTypes::Function;

    if (func_expr->type == ESHKOL_VAR && func_expr->variable.id) {
        // Look up the function in context
        auto lookup = ctx_.lookup(func_expr->variable.id);
        if (lookup) {
            func_type = *lookup;
        }
    } else if (func_expr->type == ESHKOL_OP && func_expr->operation.op == ESHKOL_LAMBDA_OP) {
        // Inline lambda - synthesize its type
        auto lambda_result = (co_await synthesizeTask(const_cast<eshkol_ast_t*>(func_expr)));
        if (lambda_result.success) {
            func_type = lambda_result.inferred_type;
        }
    } else if (func_expr->type == ESHKOL_OP) {
        // Any other computed callee, `((if a f g) x)` or `((make-adder 1) 2)`,
        // is evaluated too, so it is checked. Its type is not used to check the
        // arguments: a callee chosen at runtime may be either branch's function.
        (co_await synthesizeTask(const_cast<eshkol_ast_t*>(func_expr)));
    }

    // A quantum signature (ADR-0048): registers unify their dimensions, the
    // result is instantiated, and every finding is fatal. A quantum signature
    // is a registered function type, never a term-backed one, so at most one
    // of this rule and the dependent rule below applies to a call.
    std::vector<TypeId> quantum_expected;
    std::optional<TypeId> quantum_result;
    if (const quantum::Signature* qsig = quantum_.signatureOf(func_type)) {
        std::vector<TypeId> actual;
        for (const auto& a : arg_types) actual.push_back(a.success ? a.inferred_type : BuiltinTypes::Value);
        auto outcome = quantum_.checkApplication(env_, *qsig, call.variables, call.num_vars,
                                                 actual, expr, quantumReporter());
        quantum_expected = std::move(outcome.expected);
        quantum_result = outcome.result;
    }

    // A dependent function: its application instantiates the telescope with
    // the arguments' index terms and solves its implicit indices (ADR-0042).
    if (env_.isTermType(func_type)) {
        const std::string callee =
            func_expr->type == ESHKOL_VAR ? eshkol_syntax_source_text(func_expr->variable.id)
                                          : "<lambda>";
        co_return TypeCheckResult::ok(applyDependent(func_type, expr, arg_types, callee));
    }

    // If we have a proper function type, return its return type
    if (env_.isFunctionType(func_type)) {
        TypeId return_type = quantum_result ? *quantum_result : env_.getFunctionReturnType(func_type);

        // Check argument count and types if we have function type info
        const PiType* pi = env_.getFunctionType(func_type);
        if (pi) {
            // Arity check — skip entirely when the callee is variadic: a
            // rest-arg accepts any number of trailing positional args, so
            // `(f a b)` on `(define (f x . rest) …)` is well-formed.
            if (!pi->is_variadic &&
                pi->params.size() > 0 && call.num_vars > pi->params.size()) {
                std::string msg = "function '" +
                    std::string(func_expr->type == ESHKOL_VAR ? func_expr->variable.id : "<lambda>") +
                    "' expects " + std::to_string(pi->params.size()) +
                    " arguments, got " + std::to_string(call.num_vars);
                reportTypeIssue(msg, expr);
            }

            // Argument type checking (use pre-synthesized arg_types)
            size_t check_count = std::min(pi->params.size(), static_cast<size_t>(call.num_vars));
            for (size_t i = 0; i < check_count; ++i) {
                if (arg_types[i].success && pi->params[i].type.id != 0) {
                    TypeId expected = i < quantum_expected.size() ? quantum_expected[i]
                                                                  : pi->params[i].type;
                    TypeId actual = arg_types[i].inferred_type;
                    // Skip check if either is Value (unknown/top type) or same type
                    if (expected != BuiltinTypes::Value && actual != BuiltinTypes::Value &&
                        expected != actual) {
                        // The argument is acceptable when it is a subtype of the
                        // parameter. isSubtype() subsumes the earlier LCS test for
                        // the ordinary hierarchy and additionally accepts a value
                        // of any arm of an explicit sum parameter (item 1) —
                        // e.g. Vector <: (+ boolean (vector any)).
                        // Consistency rather than plain subtyping, so a
                        // Value nested inside a signature (a lambda whose
                        // result is unknown) is not reported against a
                        // declared (-> Number Number) parameter.
                        bool compatible = TypeRelation(env_).isConsistentSubtype(actual, expected);

                        // Numeric-tower join (item 4) for DECLARED numeric
                        // parameters: `(define (scale (x : float64)) ...)` called
                        // with a value widened to Number through heterogeneous
                        // records must not warn — all operands are real and the
                        // tower promotes them at runtime regardless. Two numeric
                        // types are always reconcilable to their join, so accept.
                        // A non-numeric actual (e.g. String) is still rejected
                        // below. An INFERRED named-let accumulator (Float64 from a
                        // 0.0 seed, fed Number on the recursive call) no longer
                        // reaches this rule: synthesizeLetTask() types the loop
                        // parameter by the join of everything the loop carries,
                        // for every type, so the recursive argument is already a
                        // subtype. This rule remains for annotated parameters,
                        // which are contracts and are never widened.
                        if (!compatible &&
                            isNumericType(env_, expected) && isNumericType(env_, actual)) {
                            compatible = true;
                        }

                        if (!compatible) {
                            const std::string label = "argument " + std::to_string(i + 1) + " of '" +
                                std::string(func_expr->type == ESHKOL_VAR ? func_expr->variable.id : "<lambda>") +
                                "'";
                            reportFlowFailure(&call.variables[i], label, expected, actual,
                                              CheckSite{label, true, false});
                            continue;
                        }
                    }
                    // The checking direction (ADR-0042): the argument is
                    // checked against the parameter, tail by tail, and a
                    // lambda argument's body against the parameter's codomain.
                    if (expected != BuiltinTypes::Value) {
                        const CheckSite site{
                            "argument " + std::to_string(i + 1) + " of '" +
                                std::string(func_expr->type == ESHKOL_VAR ? func_expr->variable.id
                                                                          : "<lambda>") +
                                "'",
                            true, false};
                        const size_t reported = judgeTails(&call.variables[i], expected, site);
                        eshkol_ast_t* arg = const_cast<eshkol_ast_t*>(&call.variables[i]);
                        if (reported == 0 && arg->type == ESHKOL_OP &&
                            arg->operation.op == ESHKOL_LAMBDA_OP) {
                            (co_await checkLambdaAgainst(arg, expected, site));
                        }
                    }
                }
            }
        }

        co_return TypeCheckResult::ok(return_type);
    }

    // Fallback: unknown function type
    co_return TypeCheckResult::ok(BuiltinTypes::Value);
}

/**
 * @brief Synthesis rule for `define` forms, both variable and function shapes.
 *
 * External declarations (`def.is_external`, e.g. `extern` FFI bindings) are
 * bound directly from their (optional) parameter/return type annotations
 * without checking a body, since none exists.
 *
 * For a genuine function define `(define (name params...) body)`: computes
 * parameter types from annotations (defaulting to BuiltinTypes::Value), then
 * pre-binds `name` in the context to a function type built from those
 * parameter types and the declared (or Value) return type *before*
 * synthesizing the body — this makes recursive calls to `name` resolve
 * during body checking. The body is then synthesized in a fresh scope with
 * parameters bound. Because arithmetic/comparison rules in
 * synthesizeApplicationTask() can narrow a Value-typed parameter to a more
 * precise type (e.g. Number) as a side effect of checking the body, the
 * parameter types are re-read from the context immediately after body
 * synthesis but before the scope is popped, and this narrowed parameter
 * list is what the function's final type is built from. If a return type
 * annotation exists, the body's inferred type must be a subtype of it
 * (error otherwise); the final inferred function type (narrowed params +
 * resolved return) replaces the pre-binding.
 *
 * For a variable define `(define name value)`: simply synthesizes @p value's
 * type and binds `name` to it.
 * @return TypeCheckResult::ok(BuiltinTypes::Null) on success (define itself
 * has no value in this type system); an error if unnamed, if body synthesis
 * fails for a variable define, or if a function's body type violates its
 * return annotation.
 */
ContinuationTask<TypeCheckResult> TypeChecker::synthesizeDefineTask(eshkol_ast_t* expr) {
    const auto& def = expr->operation.define_op;

    if (!def.name) {
        co_return errorAt(expr, "Define without name");
    }

    if (def.is_external) {
        if (def.is_function) {
            std::vector<TypeId> param_types;
            for (size_t i = 0; i < def.num_params; i++) {
                if (def.parameters && def.parameters[i].type == ESHKOL_VAR &&
                    def.parameters[i].variable.id) {
                    TypeId param_type = BuiltinTypes::Value;
                    if (def.param_types && def.param_types[i]) {
                        param_type = resolveType(def.param_types[i]);
                    }
                    param_types.push_back(param_type);
                }
            }

            TypeId return_type = def.return_type
                ? resolveType(def.return_type)
                : BuiltinTypes::Value;
            TypeId func_type = env_.makeFunctionType(param_types, return_type,
                                                      def.is_variadic);
            ctx_.bind(def.name, func_type);
        } else {
            ctx_.bind(def.name, BuiltinTypes::Value);
        }
        co_return TypeCheckResult::ok(BuiltinTypes::Null);
    }

    TypeCheckResult value_type = TypeCheckResult::ok(BuiltinTypes::Value);

    if (def.is_function) {
        // Function define: (define (name params...) body)
        // Handle like a lambda - bind parameters and check body

        // First, collect parameter types (needed for recursive binding): a
        // telescope when the annotations use the dependent type language.
        Signature sig = resolveSignature(def.parameters, def.num_params, def.param_types,
                                         def.return_type, expr);
        const std::vector<TypeId> param_types = sig.param_types;

        // For recursive functions: if we have a return type annotation,
        // pre-bind the function name with its declared type so recursive calls resolve
        TypeId declared_return = BuiltinTypes::Value;
        if (sig.return_term) {
            declared_return = env_.typeFromTerm(*sig.return_term);
        } else if (def.return_type) {
            ResolveSiteGuard site(*this, expr);
            declared_return = resolveType(def.return_type);
        }
        // Without a return annotation the result is inferred as the least
        // fixpoint over the body's own calls, as for a named let (see
        // synthesizeLetTask()): the first pass binds the name with result
        // Never, which a join ignores, and a pass that referred to the name is
        // repeated against the join of the guess and the body type until the
        // body adds nothing. A body that never refers to its own name takes one
        // pass, as before. With an annotation the declared result is the
        // contract and the body is checked once against it.
        const bool infer_result = !def.return_type;
        TypeId recursion_result = infer_result ? BuiltinTypes::Never : declared_return;

        // A signature that mentions a quantum type is registered with its
        // dependency structure (ADR-0048) and bound under that identity, so
        // calls instantiate its register dimensions.
        std::optional<TypeId> quantum_type;
        {
            quantum::Signature qsig;
            qsig.name = def.name;
            qsig.variadic = def.is_variadic;
            // The quantum probe reads every annotation, but only quantum
            // families decide it. An annotation in the dependent type
            // language (ADR-0042) is resolved once, by resolveSignature()
            // above, where its index variables can be implicit binders; the
            // probe sees it as an unknown plain type and reports nothing.
            const auto resolve = [this](const hott_type_expr_t* t) {
                return usesDependentSyntax(t) ? BuiltinTypes::Value : resolveType(t);
            };
            const auto is_alias = [this](const std::string& n) { return ctx_.lookupTypeAlias(n).has_value(); };
            for (size_t i = 0; i < def.num_params; i++) {
                if (def.parameters && def.parameters[i].type == ESHKOL_VAR && def.parameters[i].variable.id) {
                    qsig.params.push_back({def.parameters[i].variable.id,
                                          quantum::specFromAnnotation(env_, def.param_types ? def.param_types[i] : nullptr,
                                                                      resolve, is_alias)});
                }
            }
            qsig.result = quantum::specFromAnnotation(env_, def.return_type, resolve, is_alias);
            bool mentions_quantum = false;
            for (const auto& p : qsig.params) {
                if (p.second.kind == quantum::SpecType::Kind::Indexed ||
                    (p.second.kind == quantum::SpecType::Kind::Plain &&
                     (p.second.plain == BuiltinTypes::QRegion || p.second.plain == BuiltinTypes::QRegionBody)))
                    mentions_quantum = true;
            }
            if (qsig.result.kind == quantum::SpecType::Kind::Indexed) mentions_quantum = true;
            if (mentions_quantum && !def.is_variadic) {
                qsig.quantum = true;
                quantum_type = quantum_.registerSignature(env_, qsig);
            }
        }
        const size_t define_scope = ctx_.scopeCount() - 1;
        std::vector<TypeId> narrowed_param_types;
        std::vector<std::string> linear_params;
        for (size_t pass = 0;; ++pass) {
            // The one signature dispatch of a function define: a signature
            // that mentions a quantum family is bound under its registered
            // quantum identity (ADR-0048); every other signature is closed as
            // a telescope (ADR-0042), which is the nominal function type when
            // nothing in it is dependent.
            TypeId func_type = quantum_type ? *quantum_type
                                            : closeSignature(sig, recursion_result, def.is_variadic);
            ctx_.bind(def.name, func_type);
            const SpeculationMark mark = markSpeculation();
            if (infer_result) {
                loop_frames_.push_back(LoopFrame{def.name, define_scope, func_type,
                                                 std::vector<std::vector<TypeId>>(param_types.size())});
                ++speculation_depth_;
            }
            linear_params.clear();

            // Now push scope and bind parameters (linear ones for use-once
            // checking, and each parameter's index term)
            ctx_.pushScope();
            bindSignature(sig, def.parameters, def.num_params, def.value, linear_params);

            // Type check the body if present
            if (def.value) {
                if (def.return_type) expectAt(def.value, declared_return);
                value_type = (co_await synthesizeTask(def.value));
            }

            // Re-read parameter types BEFORE popping scope — body synthesis may have
            // narrowed them via backward type inference (e.g., used in arithmetic → Number)
            narrowed_param_types.clear();
            for (size_t i = 0; i < def.num_params; i++) {
                if (def.parameters && def.parameters[i].type == ESHKOL_VAR &&
                    def.parameters[i].variable.id) {
                    auto narrowed = ctx_.lookup(def.parameters[i].variable.id);
                    narrowed_param_types.push_back(narrowed ? *narrowed : param_types[i]);
                }
            }

            // Enforce linearity for THIS define's own linear parameters, over THIS
            // define's body — see the matching comment in synthesizeLambdaTask() for
            // why the old context-wide check was both too broad and too shallow.
            enforceLinearBindings(linear_params, def.value, expr);

            ctx_.popScope();

            if (!infer_result) break;
            --speculation_depth_;
            LoopFrame frame = std::move(loop_frames_.back());
            loop_frames_.pop_back();
            const TypeId body_type =
                value_type.success ? value_type.inferred_type : BuiltinTypes::Value;
            const TypeId next = nextRecursionResult(recursion_result, body_type, pass);
            if (frame.uses == 0 || next == recursion_result) {
                releaseSpeculation(mark);
                break;
            }
            rollbackSpeculation(mark);
            recursion_result = next;
        }

        // Determine return type
        TypeId return_type = value_type.success ? value_type.inferred_type : BuiltinTypes::Value;
        if (def.return_type) {
            const TypeId annotated_return = declared_return;
            // Check that the body type is consistent with the annotation: a
            // Value body is statically unknown and satisfies any annotation, as
            // a Value argument satisfies any parameter; a concrete body must be
            // a subtype. A quantum result (ADR-0048) is judged by its register
            // dimensions first. The checking direction then judges each tail
            // of the body, which finds a branch that does not fit even when
            // the join of the branches is Value.
            const CheckSite site{"result of '" + eshkol_syntax_source_text(def.name) + "'",
                                 false, false};
            if (value_type.success) {
                if (quantum::checkDeclaredResult(env_, annotated_return, value_type.inferred_type,
                                                 "the result of '" + std::string(def.name) + "'",
                                                 expr, quantumReporter())) {
                    // reported (fatal) as a register dimension mismatch
                } else if (involvesDependentType(annotated_return) ||
                           involvesDependentType(value_type.inferred_type)) {
                    judgeTails(def.value, annotated_return, site);
                } else if (!TypeRelation(env_).isConsistentSubtype(value_type.inferred_type,
                                                                   annotated_return)) {
                    co_return errorAt(expr,
                        "Function '" + std::string(def.name) + "' body type " +
                        env_.getTypeName(value_type.inferred_type) +
                        " doesn't match return annotation " + env_.getTypeName(annotated_return));
                } else {
                    judgeTails(def.value, annotated_return, site);
                }
            }
            return_type = annotated_return;
        }

        // Create function type with narrowed param types and inferred return type
        Signature final_sig = sig;
        final_sig.param_types = narrowed_param_types;
        TypeId final_func_type = quantum_type ? *quantum_type
                                              : closeSignature(final_sig, return_type, def.is_variadic);

        // A declaration (: name type) is the contract the definition is
        // checked against; callers then see the declared signature.
        auto declared = declared_types_.find(def.name);
        if (declared != declared_types_.end()) {
            const TypeId want = declared->second;
            declared_types_.erase(declared);
            const CheckSite site{"definition of '" + eshkol_syntax_source_text(def.name) + "'",
                                 false, false};
            if (!TypeRelation(env_).isConsistentSubtype(final_func_type, want)) {
                reportFlowFailure(expr, site.label, want, final_func_type, site);
            } else {
                (co_await checkDefineAgainst(expr, want, site));
            }
            final_func_type = want;
        }
        value_type = TypeCheckResult::ok(final_func_type);

        // Re-bind function name with the full inferred type (overrides pre-binding)
        ctx_.bind(def.name, final_func_type);
    } else {
        // Variable define: (define name value)
        if (def.value) {
            value_type = (co_await synthesizeTask(def.value));
            if (!value_type.success) {
                co_return value_type;
            }
        }
        // A declaration (: name type): the value is checked against it, and
        // a dependent declaration is the type later uses see.
        auto declared = declared_types_.find(def.name);
        if (declared != declared_types_.end() && def.value) {
            const TypeId want = declared->second;
            declared_types_.erase(declared);
            const CheckSite site{"definition of '" + eshkol_syntax_source_text(def.name) + "'",
                                 false, false};
            judgeTails(def.value, want, site);
            if (def.value->type == ESHKOL_OP && def.value->operation.op == ESHKOL_LAMBDA_OP &&
                TypeRelation(env_).isConsistentSubtype(value_type.inferred_type, want)) {
                (co_await checkLambdaAgainst(def.value, want, site));
            }
            if (involvesDependentType(want) || env_.getFunctionType(want)) {
                value_type = TypeCheckResult::ok(want);
            }
        }
    }

    // Bind in context (only for non-functions - functions were pre-bound for recursion)
    if (!def.is_function) {
        ctx_.bind(def.name, value_type.inferred_type);
    }

    co_return TypeCheckResult::ok(BuiltinTypes::Null);
}

static bool exprAssignsVar(const eshkol_ast_t* e, const std::string& var);

/**
 * @brief Synthesis rule for `let`/`let*`/`letrec`/`letrec*` forms (all share this rule).
 *
 * Pushes a fresh scope, then for each binding determines its type from an
 * explicit annotation (resolveType()) or, failing that, by synthesizing the
 * bound expression, and binds the name in the (already-pushed) scope — so
 * later bindings and the body can see earlier ones, matching letrec-style
 * visibility for all four let variants. For a named let (`(let loop
 * ((i 0)) body)`), binds `loop` as a recursive function over the bindings and
 * iterates the body to a fixpoint of both its parameter types and its result
 * type (the result starts at BuiltinTypes::Never, so a recursive call does not
 * contribute to it), then re-binds it with the body's inferred return type. A
 * letrec or letrec* lambda binding gets the same result fixpoint through
 * synthesizeRecursiveLambdaTask(). The body is synthesized
 * and its result becomes the let's type; the scope is popped before
 * returning.
 *
 * One exception to inferring from the bound expression: a `letrec*` slot bound
 * to `'()` that the body then assigns is an UNSET slot, not a null-valued one
 * (this is how internal-define lowering represents an interspersed value define
 * whose initializer stays at its source position). Such a slot keeps
 * BuiltinTypes::Value — narrowing it to Null would describe the placeholder
 * rather than the value, and warn on every downstream use.
 * @return The body's TypeCheckResult (success or failure).
 */
ContinuationTask<TypeCheckResult> TypeChecker::synthesizeLetTask(eshkol_ast_t* expr) {
    const auto& let = expr->operation.let_op;

    ctx_.pushScope();

    // Collect binding types
    std::vector<TypeId> binding_types;
    std::vector<std::string> binding_names;
    // Whether each binding's type was inferred from its initialiser (and so
    // describes only the seed) rather than declared by an annotation or linear.
    std::vector<bool> binding_inferred;
    // Name plus the index it was bound at: a binding's scope runs from the next
    // binding's value through the body, so its region depends on where it sits.
    std::vector<std::pair<std::string, size_t>> linear_bindings;

    // Process each binding
    for (size_t i = 0; i < let.num_bindings; i++) {
        const auto& binding = let.bindings[i];
        if (binding.type != ESHKOL_CONS) continue;

        // Get variable name
        if (!binding.cons_cell.car) continue;
        if (binding.cons_cell.car->type != ESHKOL_VAR) continue;
        char* var_id = binding.cons_cell.car->variable.id;
        if (!var_id) continue;
        std::string name = var_id;

        // Get binding type from annotation or infer from value
        TypeId binding_type = BuiltinTypes::Value;
        if (let.binding_types && let.binding_types[i]) {
            {
                ResolveSiteGuard site(*this, &binding);
                binding_type = resolveType(let.binding_types[i]);
            }
            // The checking direction (ADR-0042): the initializer is checked
            // against the annotation. It is synthesized for the judgment
            // only -- the annotation is the binding's type, so the AST keeps
            // what it held before an annotated initializer was checked.
            if (binding.cons_cell.cdr) {
                ++ast_write_suppressed_;
                auto init = (co_await synthesizeTask(binding.cons_cell.cdr));
                --ast_write_suppressed_;
                if (init.success) {
                    const CheckSite site{"binding '" + eshkol_syntax_source_text(name) + "'",
                                         false, false};
                    if (judgeTails(binding.cons_cell.cdr, binding_type, site) == 0 &&
                        binding.cons_cell.cdr->type == ESHKOL_OP &&
                        binding.cons_cell.cdr->operation.op == ESHKOL_LAMBDA_OP) {
                        ++ast_write_suppressed_;
                        (co_await checkLambdaAgainst(binding.cons_cell.cdr, binding_type, site));
                        --ast_write_suppressed_;
                    }
                }
            }
        } else if (binding.cons_cell.cdr) {
            // A letrec lambda may call itself; its result is inferred as the
            // least fixpoint over those calls (synthesizeRecursiveLambdaTask()).
            const bool recursive_lambda =
                (expr->operation.op == ESHKOL_LETREC_OP ||
                 expr->operation.op == ESHKOL_LETREC_STAR_OP) &&
                binding.cons_cell.cdr->type == ESHKOL_OP &&
                binding.cons_cell.cdr->operation.op == ESHKOL_LAMBDA_OP;
            TypeCheckResult inferred;
            if (recursive_lambda) {
                inferred = (co_await synthesizeRecursiveLambdaTask(name, binding.cons_cell.cdr));
            } else {
                inferred = (co_await synthesizeTask(binding.cons_cell.cdr));
            }
            if (inferred.success) {
                binding_type = inferred.inferred_type;
            }
            // An UNSET letrec* slot that the body assigns carries no type
            // information: the value's real type comes from the `set!`, not from
            // the placeholder. Internal-define lowering binds an interspersed
            // value define's slot to '() in the letrec* head and assigns it at
            // its source position, so narrowing to Null here would warn on every
            // downstream numeric use of a perfectly well-typed program. Same
            // soundness rule synthesizeIfTask() applies when a guarded branch
            // reassigns the refined variable: a reassigned slot cannot be
            // narrowed to what it held before.
            if (expr->operation.op == ESHKOL_LETREC_STAR_OP &&
                binding.cons_cell.cdr->type == ESHKOL_NULL &&
                let.body && exprAssignsVar(let.body, name)) {
                binding_type = BuiltinTypes::Value;
            }
        }

        binding_names.push_back(name);
        binding_types.push_back(binding_type);
        binding_inferred.push_back(!(let.binding_types && let.binding_types[i]) &&
                                   !(binding_type.flags & TYPE_FLAG_LINEAR));
        // A linear-typed let binding is use-once checked over the let body, the
        // same way a linear parameter is over a function body. This used to be
        // skipped (#320) because the incidental usage counters were too coarse
        // to decide it; analyzeLinearUses() is not, and leaving it out left
        // `(let ((q : Qubit (alloc))) (cons q q))` as a one-line way to clone a
        // qubit that the type system had just declared unclonable.
        if (binding_type.flags & TYPE_FLAG_LINEAR) {
            ctx_.bindLinear(name, binding_type);
            linear_bindings.push_back({name, i});
        } else {
            ctx_.bind(name, binding_type);
        }
        // Its index term: a let-bound variable stands for its initializer's
        // value in types while nothing assigns it. A named let's variables
        // are loop parameters and take a new value on every iteration.
        if (!let.name) {
            bindStableTerm(name, expr,
                           binding.cons_cell.cdr ? indexTermOf(binding.cons_cell.cdr)
                                                 : std::nullopt);
        } else {
            ctx_.dropTerm(name);
        }
    }

    TypeCheckResult body_result = TypeCheckResult::ok(BuiltinTypes::Value);

    if (!let.name) {
        body_result = (co_await synthesizeTask(let.body));
    } else {
        // Named let: `(let loop ((x seed) ...) body)` binds `loop` as a
        // recursive procedure over the bindings. A loop parameter holds the
        // seed on the first iteration and whatever a recursive call passes on
        // every later one, so its type is the JOIN of all of those — not the
        // seed's synthesized type. Freezing it to the seed made a correct loop
        // warn whenever the seed was synthesized more precisely than the values
        // the loop computes: an interval accumulator seeded (cons 0.0 0.0) is
        // Pair<Float64, Float64>, the interval sum fed back is Pair, and
        // `Pair <: Pair<Float64, Float64>` rightly fails.
        //
        // The join is computed to a fixpoint over the body. Each pass binds the
        // parameters and the loop at the current signature, synthesizes the
        // body while recording the argument types of every call to this loop
        // (loop_frames_), then widens each inferred parameter to its least
        // common supertype with each recorded argument. Widening one parameter
        // can change the types computed for another's arguments, and the loop
        // may be called from several sites, hence the iteration. It terminates:
        // a parameter only ever moves strictly up its own finite supertype
        // chain. A pass that widened something is discarded — its diagnostics
        // were judged against a signature that was too narrow — and the pass
        // that widens nothing is the real check.
        //
        // Widening is to INFORMATIVE joins only. A join that reaches the
        // dynamic top type `Value` (Pair with String, Int64 with String) says
        // the loop carries unrelated kinds of value in one slot; adopting it
        // would switch the call-site check off for exactly the argument that
        // is wrong. Such an argument contributes nothing, so the parameter keeps
        // its type and the recursive call is reported against it. The one
        // exception is a Boolean slot joined with another kind: Scheme's `#f`
        // for "nothing yet" beside the value found later. That join is adopted
        // as Value, because the slot is a flag-or-value by design and reporting
        // the value against the seed's Boolean is a false positive on a correct
        // loop. A declared (annotated) or linear binding is a contract and is
        // never widened.
        //
        // The loop's RESULT is inferred by the same iteration, as the least
        // fixpoint over its own calls. A recursive call returns whatever the
        // loop eventually returns, so the first pass binds the loop with result
        // Never, the empty type, which a join ignores: (if (< i n) (loop (+ i 1)) i)
        // is then Int64 because i is, not Value because the call was not yet
        // typed. Each later pass is checked against the join of the guess and
        // the body type, until the body adds nothing. A loop no path returns
        // from, or one that exhausts the pass budget, gets Value.
        std::vector<TypeId> params = binding_types;
        TypeId loop_result = BuiltinTypes::Never;
        const size_t loop_scope = ctx_.scopeCount() - 1;
        const auto linear_before = ctx_.snapshotLinearUsage();

        for (size_t pass = 0;; ++pass) {
            // Parameters may have been narrowed as a side effect of the previous
            // pass (arithmetic narrows a Value-typed variable); start each pass
            // from the signature being tested.
            for (size_t i = 0; i < params.size(); ++i) {
                if (binding_inferred[i]) ctx_.bind(binding_names[i], params[i]);
            }
            TypeId loop_type = env_.makeFunctionType(params, loop_result);
            ctx_.bind(let.name, loop_type);

            const size_t errors_mark = errors_.size();
            const size_t deferred_mark = deferred_diagnostics_.size();
            const size_t linearity_mark = linearity_violations_;
            const size_t obligation_mark = obligation_violations_;

            loop_frames_.push_back(LoopFrame{let.name, loop_scope, loop_type,
                                             std::vector<std::vector<TypeId>>(params.size())});
            ++speculation_depth_;
            body_result = (co_await synthesizeTask(let.body));
            --speculation_depth_;
            LoopFrame frame = std::move(loop_frames_.back());
            loop_frames_.pop_back();

            bool widened = false;
            for (size_t i = 0; i < params.size(); ++i) {
                if (!binding_inferred[i]) continue;
                for (TypeId arg : frame.args[i]) {
                    const WidenResult result = TypeRelation(env_).widen(
                        params[i], arg, WidenPolicy::InferenceSlot);
                    if (result.changed) {
                        params[i] = result.type;
                        widened = true;
                    }
                }
            }

            if (frame.uses > 0) {
                const TypeId body_type =
                    body_result.success ? body_result.inferred_type : BuiltinTypes::Value;
                const TypeId next = nextRecursionResult(loop_result, body_type, pass);
                if (next != loop_result) {
                    loop_result = next;
                    widened = true;
                }
            }

            if (!widened) {
                // Fixpoint: this pass is the check. Release what it held unless
                // an enclosing loop's pass is still deciding.
                if (speculation_depth_ == 0) {
                    for (size_t d = deferred_mark; d < deferred_diagnostics_.size(); ++d) {
                        fprintf(stderr, "%s\n", deferred_diagnostics_[d].c_str());
                    }
                    deferred_diagnostics_.resize(deferred_mark);
                }
                break;
            }

            // Not yet a fixpoint: undo everything this pass recorded.
            errors_.resize(errors_mark);
            deferred_diagnostics_.resize(deferred_mark);
            linearity_violations_ = linearity_mark;
            obligation_violations_ = obligation_mark;
            ctx_.restoreLinearUsage(linear_before);
        }

        // Re-bind the loop with the body's return type for the rest of the scope.
        if (body_result.success) {
            ctx_.bind(let.name, env_.makeFunctionType(params, body_result.inferred_type));
        }
    }

    // A named let is a loop: its body runs an unknown number of times, so a
    // single-path use count says nothing about it. analyzeLinearUses() reports
    // that as undecidable; skip the enforcement call entirely rather than emit
    // a "not decidable" note for a binding nobody annotated linear on purpose.
    if (!let.name && !linear_bindings.empty()) {
        // Each linear binding's scope is the values of the bindings that FOLLOW
        // it plus the body — not the body alone. `(let* ((a q) (b a)) (h b))`
        // consumes `a` in the value of `b`, and analysing only the body counted
        // that as zero and rejected a correct program as a discard.
        std::vector<std::pair<std::string, std::vector<const eshkol_ast_t*>>> regions;
        for (const auto& entry : linear_bindings) {
            std::vector<const eshkol_ast_t*> region;
            for (size_t j = entry.second + 1; j < let.num_bindings; ++j) {
                const eshkol_ast_t& later = let.bindings[j];
                if (later.type == ESHKOL_CONS) region.push_back(later.cons_cell.cdr);
            }
            region.push_back(let.body);
            regions.push_back({entry.first, std::move(region)});
        }
        enforceLinearRegions(regions, expr);
    }

    // A let-bound index variable is not in scope where the let's value is
    // used: a result type that still mentions one (it was not unfolded to
    // its definition) is known only up to that index, so it is erased.
    if (body_result.success && env_.isTermType(body_result.inferred_type)) {
        body_result.inferred_type = closeOverScope(body_result.inferred_type);
    }
    ctx_.popScope();

    co_return body_result;
}

// ============================================================================
// PREDICATE-GUARDED NARROWING (occurrence typing, minimal viable)
// ============================================================================

/**
 * @brief Map a type-predicate builtin name to the type it proves in its
 * true branch. Returns Invalid for names that are not narrowing predicates.
 *
 * Deliberately restricted to the eight canonical single-type predicates whose
 * true-branch refinement is exact and unambiguous. Numeric sub-predicates
 * (integer?/real?) and disjunctive ones (list?) are intentionally excluded to
 * keep the refinement sound and conservative.
 */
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
static bool exprAssignsVar(const eshkol_ast_t* e, const std::string& var) {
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
bool isArrowBody(const eshkol_ast_t* body, uint64_t count) {
    return body && count == 2 && body[0].type == ESHKOL_VAR && body[0].variable.id &&
           std::strcmp(body[0].variable.id, "=>") == 0;
}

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
