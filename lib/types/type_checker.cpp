/**
 * @file type_checker.cpp
 * @brief Implementation of bidirectional type checking for Eshkol's HoTT type system
 */

#include <set>
#include "type_checker_internal.h"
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
hott_type_expr_t* substituteTypeVars(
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
TypeCheckResult storeAndReturn(eshkol_ast_t* expr, TypeCheckResult result,
                                      const TypeEnvironment* env) {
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
TypeCheckResult errorAt(const eshkol_ast_t* expr, const std::string& msg) {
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
        if (name == "error" || name == "list" || name == "vector" || name == "string" ||
            name == "format" ||
            name == "cons" || name == "car" || name == "cdr" ||
            name == "set-car!" || name == "set-cdr!" ||
            name == "caar" || name == "cadr" || name == "cdar" || name == "cddr" ||
            name == "pair?" || name == "null?" || name == "list?" ||
            name == "eq?" || name == "eqv?" || name == "equal?" || name == "not" ||
            name == "symbol?" || name == "logic-var?" ||
            name == "symbol->string" || name == "string->symbol" ||
            name == "make-vector" || name == "vector-ref" ||
            name == "vector-set!" || name == "vector-length") {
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

bool exprAssignsVar(const eshkol_ast_t* e, const std::string& var);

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
bool TypeChecker::checkDirectedOrder(const post_cubical::DirFormula& lhs,
                                     const post_cubical::DirFormula& rhs) const {
    return lhs.leq(rhs);
}

bool TypeChecker::verifyGroebnerWitness(const eshkol::types::ExactPoly& target,
                                        const std::vector<eshkol::types::ExactPoly>& generators,
                                        const std::vector<eshkol::types::ExactPoly>& cofactors) {
    auto res = eshkol::types::verify_groebner_cofactors(target, generators, cofactors);
    if (!res.valid) {
        addError("Gröbner witness verification failed: " + res.reason);
        return false;
    }
    return true;
}

bool TypeChecker::verifyFarkasWitness(const std::vector<std::vector<eshkol::types::ExactRat>>& A,
                                      const std::vector<eshkol::types::ExactRat>& b,
                                      const std::vector<eshkol::types::ExactRat>& y) {
    auto res = eshkol::types::verify_farkas_unsat(A, b, y);
    if (!res.valid) {
        addError("Farkas UNSAT witness verification failed: " + res.reason);
        return false;
    }
    return true;
}

bool TypeChecker::verifyIntervalWitness(eshkol::types::ExactRat inner_lo,
                                        eshkol::types::ExactRat inner_hi,
                                        eshkol::types::ExactRat outer_lo,
                                        eshkol::types::ExactRat outer_hi) {
    auto res = eshkol::types::verify_interval_inclusion(inner_lo, inner_hi, outer_lo, outer_hi);
    if (!res.valid) {
        addError("Interval enclosure witness verification failed: " + res.reason);
        return false;
    }
    return true;
}

} // namespace eshkol::hott
