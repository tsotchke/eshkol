/*
 * Copyright (C) tsotchke
 *
 * SPDX-License-Identifier: MIT
 *
 * BindingCodegen - Variable binding code generation
 */

#include <eshkol/backend/binding_codegen.h>
#include <eshkol/backend/static_callee_binding.h>
#include <eshkol/backend/llvm_compat.h>
#include <eshkol/llvm_backend.h>      // for eshkol_repl_mark_user_variable

#ifdef ESHKOL_LLVM_BACKEND_ENABLED

#include <eshkol/logger.h>
#include <llvm/ADT/StringRef.h>
#include <llvm/IR/Constants.h>
#include <llvm/IR/Instructions.h>
#include <cctype>
#include <cstdio>

using namespace llvm;

namespace eshkol {

/**
 * @brief Construct a BindingCodegen bound to the shared codegen context.
 *
 * @param ctx Shared LLVM codegen context (module, builder, type helpers).
 * @param tagged Tagged-value packing/unpacking helper used to normalize
 *               bound values before storing them.
 */
BindingCodegen::BindingCodegen(CodegenContext& ctx, TaggedValueCodegen& tagged)
    : ctx_(ctx), tagged_(tagged) {}

/**
 * @brief Dereference the caller-owned "current function" out-pointer, if set.
 *
 * @param ptr Pointer to the main codegen's current-function slot (may be null).
 * @return The current LLVM function being generated, or nullptr if @p ptr is
 *         null or points to null (i.e. at top level).
 */
static Function* getCurrentFunction(Function** ptr) {
    return ptr ? *ptr : nullptr;
}

/**
 * @brief Dereference the caller-owned "REPL mode" out-pointer, if set.
 *
 * @param ptr Pointer to the main codegen's REPL-mode flag (may be null).
 * @return True if REPL/hot-reload mode is active, false if @p ptr is null or
 *         points to false.
 */
static bool isReplMode(bool* ptr) {
    return ptr ? *ptr : false;
}

/**
 * @brief Return whether @p name is assigned in @p ast.
 *
 * The main LLVM code generator owns the complete AST walk because it also
 * uses the result for closure and loop capture decisions. BindingCodegen
 * asks that same analysis before choosing stack or arena storage, keeping
 * assignment conversion at the binding root instead of duplicating a
 * partial syntax walk here.
 */
static bool astSetsVar(bool (*callback)(const void*, const char*, void*),
                       const void* ast, const std::string& name, void* context) {
    return callback && callback(ast, name.c_str(), context);
}

static bool astNeedsDurableCell(bool (*callback)(const void*, void*),
                                const void* ast, void* context) {
    return callback && callback(ast, context);
}

static bool astMayBeObserved(bool (*callback)(const void*, const char*, void*),
                             const void* ast, const std::string& name,
                             void* context) {
    return callback && callback(ast, name.c_str(), context);
}

static bool astMayBeObservedInScopes(
    bool (*callback)(const void*, const char*, void*),
    const std::vector<const eshkol_ast_t*>& scopes,
    const std::string& name, void* context) {
    if (!callback) return false;
    for (const eshkol_ast_t* scope : scopes) {
        if (scope && callback(scope, name.c_str(), context)) return true;
    }
    return false;
}

static bool astNeedsDurableCellInScopes(
    bool (*callback)(const void*, void*),
    const std::vector<const eshkol_ast_t*>& scopes, void* context) {
    if (!callback) return false;
    for (const eshkol_ast_t* scope : scopes) {
        if (scope && callback(scope, context)) return true;
    }
    return false;
}

/** Allocate one tagged-value cell in the live arena.
 *
 * The arena is the one closures are allocated in (getArenaPtr): the calling
 * thread's current allocation domain, read through eshkol_current_arena(),
 * not the __global_arena slot, which with-region redirects only when it is
 * safe to (arithmetic_codegen.cpp explains the same split). Read from the
 * slot, a cell bound inside a region could land in the global arena: it was
 * never reclaimed, and the region write barrier on set! read it as outliving
 * the region and promoted every value stored into it. */
static Value* allocateMutableCell(CodegenContext& ctx, const std::string& name) {
    llvm::Module& module = ctx.module();
    llvm::FunctionCallee current_arena = module.getOrInsertFunction(
        "eshkol_current_arena", llvm::FunctionType::get(ctx.ptrType(), {}, false));
    llvm::FunctionCallee home_arena = module.getOrInsertFunction(
        "eshkol_ad_home_arena",
        llvm::FunctionType::get(ctx.ptrType(), {ctx.ptrType()}, false));
    Value* arena = ctx.builder().CreateCall(
        home_arena, {ctx.builder().CreateCall(current_arena)},
        name + ".assignment_arena");
    return ctx.builder().CreateCall(
        ctx.memory().getArenaAllocate(),
        {arena, ConstantInt::get(ctx.sizeType(), 16)},
        name + ".assignment_cell");
}

/**
 * @brief Mangle a Scheme variable name into a private REPL storage-slot symbol name.
 *
 * Produces `__repl_storage_<encoded name>`, where every character that is not
 * alphanumeric is percent-style encoded as `_XX` (two uppercase hex digits).
 * Used so REPL user variables live in a stable, collision-free LLVM global
 * name across hot-reloads.
 *
 * @param name Scheme variable name.
 * @return Encoded LLVM global symbol name.
 */
static std::string replVarStorageSymbolName(const std::string& name) {
    std::string out = "__repl_storage_";
    char encoded[4];
    for (unsigned char ch : name) {
        if (std::isalnum(ch)) {
            out.push_back(static_cast<char>(ch));
        } else {
            std::snprintf(encoded, sizeof(encoded), "_%02X", ch);
            out += encoded;
        }
    }
    return out;
}

// User-program globals must never be emitted under their raw Scheme name, or a
// name like `free`/`malloc`/`exit` collides with the C runtime symbol at
// JIT/AOT link (SIGBUS at teardown) and a name like `log`/`sin` clashes with an
// in-module libm function declaration (LLVM auto-renames, `set!` and reads end
// up on different `@log.N` slots -> lost mutations on cached-JIT/AOT). Mangle
// so the symbol can never equal a C/libm symbol. See ESH-0092/0103. Must stay
// byte-identical to llvm_codegen.cpp::userGlobalStorageName so the pre-declared
// storage and the define/store paths agree on the same GlobalVariable.
//   is_repl   -> private REPL storage (hot-reload aware)
//   is_public -> raw name (library `provide` bindings / `:external` refs that
//                bind cross-object to stdlib.o)
//   otherwise -> `eshkol_g_`-prefixed, encoded.
static std::string userGlobalStorageName(const std::string& name,
                                         bool is_repl, bool is_public) {
    if (is_repl) {
        return replVarStorageSymbolName(name);
    }
    if (is_public) {
        return name;
    }
    std::string out = "eshkol_g_";
    char encoded[4];
    for (unsigned char ch : name) {
        if (std::isalnum(ch)) {
            out.push_back(static_cast<char>(ch));
        } else {
            std::snprintf(encoded, sizeof(encoded), "_%02X", ch);
            out += encoded;
        }
    }
    return out;
}

/**
 * @brief Thin alias for userGlobalStorageName(), used by the binding call sites.
 *
 * @param name Scheme variable name.
 * @param is_repl True to use private REPL storage naming.
 * @param is_public True to keep the raw (unmangled) name for library `provide`/`:external` bindings.
 * @return LLVM global symbol name to store/load the binding under.
 */
static std::string bindingStorageName(const std::string& name, bool is_repl,
                                      bool is_public) {
    return userGlobalStorageName(name, is_repl, is_public);
}

/**
 * @brief Emit (once) a weak marker global for a REPL user variable and notify the runtime.
 *
 * Creates a `__repl_var_<name>` byte-sized WeakODR global (if not already
 * present in the module) so hot-reload tooling can enumerate user variables,
 * then calls eshkol_repl_mark_user_variable() to register the name with the
 * runtime's REPL bookkeeping.
 *
 * @param ctx Codegen context supplying the module to emit the marker global into.
 * @param name Scheme variable name being marked as a REPL user variable.
 */
static void emitReplVarMarker(CodegenContext& ctx, const std::string& name) {
    std::string marker_name = std::string("__repl_var_") + name;
    if (!ctx.module().getNamedGlobal(marker_name)) {
        new GlobalVariable(
            ctx.module(),
            ctx.int8Type(),
            true,
            GlobalValue::WeakODRLinkage,
            ConstantInt::get(ctx.int8Type(), 1),
            marker_name
        );
    }
    eshkol_repl_mark_user_variable(name.c_str());
}

/**
 * @brief Coerce a raw LLVM value into the uniform tagged_value representation.
 *
 * If @p value already has the tagged_value struct type, it is returned
 * unchanged. Otherwise it is packed according to @p value_type: doubles,
 * i1/int bools, null, chars, and int64s go through their dedicated
 * TaggedValueCodegen::pack* helpers (truncating/sign-extending narrower
 * integers as needed); every other value type (cons/string/port/etc.
 * pointers) is packed via packInt64WithType() so the type tag is preserved,
 * converting pointer values to integers first. If none of the expected LLVM
 * types match for the given @p value_type, falls back to packing as a
 * signed INT64 tagged value and logs an error.
 *
 * @param value LLVM value to coerce (double, i1/iN, or pointer), or nullptr.
 * @param value_type Eshkol value-type tag describing how to interpret @p value.
 * @return Tagged value, or nullptr if @p value was nullptr.
 */
Value* BindingCodegen::ensureTaggedValue(Value* value, eshkol_value_type_t value_type) {
    if (!value) return nullptr;

    // Already a tagged_value
    if (value->getType() == ctx_.taggedValueType()) {
        return value;
    }

    // Handle by value type
    switch (value_type) {
        case ESHKOL_VALUE_DOUBLE:
            if (value->getType()->isDoubleTy()) {
                return tagged_.packDouble(value);
            }
            break;

        case ESHKOL_VALUE_BOOL:
            if (value->getType()->isIntegerTy(1)) {
                return tagged_.packBool(value);
            } else if (value->getType()->isIntegerTy()) {
                Value* as_bool = ctx_.builder().CreateTrunc(value, ctx_.builder().getInt1Ty());
                return tagged_.packBool(as_bool);
            }
            break;

        case ESHKOL_VALUE_NULL:
            return tagged_.packNull();

        case ESHKOL_VALUE_CHAR:
            return tagged_.packChar(value);

        case ESHKOL_VALUE_INT64:
            if (value->getType()->isIntegerTy(64)) {
                return tagged_.packInt64(value, true);
            } else if (value->getType()->isIntegerTy()) {
                Value* as_i64 = ctx_.builder().CreateSExtOrTrunc(value, ctx_.int64Type());
                return tagged_.packInt64(as_i64, true);
            }
            break;

        default:
            // For pointer types (CONS_PTR, STRING_PTR, ports, etc.)
            // Use packInt64WithType to preserve the type tag
            if (value->getType()->isIntegerTy(64)) {
                return tagged_.packInt64WithType(value, value_type);
            } else if (value->getType()->isPointerTy()) {
                Value* as_int = ctx_.builder().CreatePtrToInt(value, ctx_.int64Type());
                return tagged_.packInt64WithType(as_int, value_type);
            } else if (value->getType()->isIntegerTy()) {
                Value* as_i64 = ctx_.builder().CreateZExtOrTrunc(value, ctx_.int64Type());
                return tagged_.packInt64WithType(as_i64, value_type);
            }
            break;
    }

    // Fallback: pack as INT64
    eshkol_error("ensureTaggedValue: fallback to INT64 for type %d", (int)value_type);
    if (value->getType()->isIntegerTy(64)) {
        return tagged_.packInt64(value, true);
    } else if (value->getType()->isIntegerTy()) {
        Value* as_i64 = ctx_.builder().CreateZExtOrTrunc(value, ctx_.int64Type());
        return tagged_.packInt64(as_i64, true);
    } else if (value->getType()->isPointerTy()) {
        Value* as_int = ctx_.builder().CreatePtrToInt(value, ctx_.int64Type());
        return tagged_.packInt64(as_int, true);
    }

    return value;
}

/**
 * @brief Store a value into a named binding, creating its storage if needed.
 *
 * Converts @p value to a tagged_value via ensureTaggedValue(), then either:
 * - Global (@p is_global true): finds or creates a 16-byte-aligned
 *   GlobalVariable named via bindingStorageName() (mangled unless REPL mode,
 *   in which case a `__repl_storage_*` external decl is used and a REPL
 *   variable marker is emitted), stores the tagged value into it, and
 *   registers the binding in both the local and global symbol tables.
 * - Local (@p is_global false): creates a 16-byte-aligned AllocaInst at the
 *   current insertion point, stores the tagged value into it, and registers
 *   the binding only in the local symbol table.
 *
 * @param name Scheme variable name.
 * @param value Value to store (converted to tagged_value if not already).
 * @param value_type Eshkol value-type tag used to interpret @p value.
 * @param is_global True to allocate/lookup module-level storage, false for a
 *                   local stack alloca.
 * @return The storage location (GlobalVariable* or AllocaInst*, as an LLVM
 *         Value*), or nullptr on failure.
 */
Value* BindingCodegen::storeBinding(
    const std::string& name,
    Value* value,
    eshkol_value_type_t value_type,
    bool is_global
) {
    // Convert to tagged_value
    Value* tagged_val = ensureTaggedValue(value, value_type);
    if (!tagged_val) return nullptr;

    if (is_global) {
        bool is_repl = isReplMode(repl_mode_);
        std::string storage_name = bindingStorageName(name, is_repl, /*is_public=*/false);
        // Create or get GlobalVariable
        GlobalVariable* gv = ctx_.module().getNamedGlobal(storage_name);
        if (!gv) {
            Constant* zero_init = is_repl ? nullptr : ConstantAggregateZero::get(ctx_.taggedValueType());
            gv = new GlobalVariable(
                ctx_.module(),
                ctx_.taggedValueType(),
                false,  // not constant
                GlobalValue::ExternalLinkage,
                zero_init,
                storage_name
            );
            gv->setAlignment(Align(16));
        }
        if (is_repl) {
            emitReplVarMarker(ctx_, name);
        }

        // Store the value
        ctx_.builder().CreateStore(tagged_val, gv);

        // Register in symbol tables
        if (symbol_table_) (*symbol_table_)[name] = gv;
        if (global_symbol_table_) (*global_symbol_table_)[name] = gv;

        eshkol_debug("BindingCodegen: stored global %s (type=%d)", name.c_str(), (int)value_type);
        return gv;
    } else {
        // Create AllocaInst
        AllocaInst* alloca = ctx_.builder().CreateAlloca(
            ctx_.taggedValueType(),
            nullptr,
            name
        );
        alloca->setAlignment(Align(16));

        // Store the value
        ctx_.builder().CreateStore(tagged_val, alloca);

        // Register in local symbol table
        if (symbol_table_) (*symbol_table_)[name] = alloca;

        eshkol_debug("BindingCodegen: stored local %s (type=%d)", name.c_str(), (int)value_type);
        return alloca;
    }
}

/**
 * @brief Record, or refuse, the `<var>_func` alias of a lambda binding.
 *
 * Looks up @p lambda_name in the function table and hands it to
 * bindStaticCallee() (static_callee_binding.h) together with the binding's
 * current storage. Inside a function the alias is stored under both the
 * unscoped key and a function-scoped key (`<current_func>.<var_name>_func`);
 * only the scoped key goes to the global table, so same-named nested helpers
 * in different enclosing functions don't clobber each other. At top level,
 * both tables get the unscoped key.
 *
 * A reassigned binding (the target of a set! in its scope, or a redefined
 * top-level name) gets no alias: the lambda it was created with is not what
 * the name denotes after the assignment, so every static fast path must
 * dispatch on the runtime value instead.
 *
 * @param var_name Scheme variable name the lambda is bound to.
 * @param lambda_name LLVM function name of the already-generated lambda.
 * @param reassigned Whether the binding is reassigned in its scope.
 */
void BindingCodegen::registerLambdaBinding(const std::string& var_name, const std::string& lambda_name,
                                           bool reassigned) {
    if (!function_table_) return;

    auto it = function_table_->find(lambda_name);
    Function* lambda_func = it == function_table_->end() ? nullptr : it->second;
    Function* current = getCurrentFunction(current_function_);

    Value* storage = nullptr;
    if (symbol_table_) {
        auto storage_it = symbol_table_->find(var_name);
        if (storage_it != symbol_table_->end()) storage = storage_it->second;
    }

    if (!lambda_func && !reassigned) return;
    const bool recorded = eshkol::bindStaticCallee(symbol_table_, global_symbol_table_, current,
                                                   var_name, lambda_func, storage, reassigned);
    eshkol_debug("BindingCodegen: %s static alias for %s -> %s", recorded ? "recorded" : "refused",
                 var_name.c_str(), lambda_name.c_str());
}

/**
 * @brief Generate code for a top-level or local `(define name value)` form.
 *
 * Handles both plain and self-recursive lambda defines:
 * - Determines storage scope: global storage is used at true top level, in
 *   `__global_init`/`__eshkol_lib_init*`/`main`, or under REPL mode; a local
 *   alloca is used for defines nested inside an ordinary function.
 * - For lambda-valued defines, pre-declares the binding (global or alloca)
 *   *before* evaluating the lambda body so the lambda can call itself
 *   recursively (mirrors letrec's self-reference handling), and temporarily
 *   adds the name to the letrec capture-exclusion set so the lambda does not
 *   try to capture itself as a free variable.
 * - Evaluates the value expression via the typed-AST callback, converts it
 *   to a tagged_value, and — for direct lambda values only (not closures
 *   returned from a call) — registers a `<name>_func` binding so direct
 *   calls can dispatch to it without going through the closure-call path.
 * - Stores the tagged value into the resolved global/local storage,
 *   re-declaring the REPL variable marker as needed, and updates the
 *   relevant symbol table(s).
 *
 * Library `provide` bindings compiled inside `__eshkol_lib_init*` keep their
 * raw public name (for cross-object linking); ordinary user globals are
 * mangled via bindingStorageName() so they can never collide with a C/libm
 * symbol.
 *
 * @param op `define` operation AST node (name + value expression).
 * @return The tagged value that was bound, or nullptr on error.
 */
Value* BindingCodegen::define(const eshkol_operations_t* op) {
    if (!op) return nullptr;

    const char* var_name = op->define_op.name;
    if (!var_name) {
        eshkol_error("define: missing variable name");
        return nullptr;
    }

    // Evaluate the value expression
    if (!op->define_op.value) {
        eshkol_error("define: missing value for %s", var_name);
        return nullptr;
    }

    // Check if this is a lambda expression
    bool is_lambda = op->define_op.value->type == ESHKOL_OP &&
                     op->define_op.value->operation.op == ESHKOL_LAMBDA_OP;

    // FIX FOR RECURSIVE DEFINES: Pre-declare binding for lambda expressions
    // so the lambda can reference itself (like letrec does)
    Function* current = getCurrentFunction(current_function_);
    llvm::StringRef current_name = current ? current->getName() : llvm::StringRef();
    bool is_global_init = current && current_name == "__global_init";
    bool is_lib_init = current &&
        (current_name == "__eshkol_lib_init__" ||
         current_name.starts_with("__eshkol_lib_init_chunk_"));
    bool is_repl = isReplMode(repl_mode_);
    bool is_main = current && current->getName() == "main";
    // AOT top-level initialization may be outlined into sequential internal
    // helpers to keep one generated `main` below LLVM's register-allocation
    // pressure threshold. Those helpers are still top-level binding scopes;
    // treating them as locals would leave an alloca in one helper visible to
    // the next helper and produce invalid cross-function IR.
    bool is_outlined_top_level_init = current &&
        current->getName().starts_with("__eshkol_init_chunk_");
    // Library `provide` bindings (compiled inside __eshkol_lib_init*) keep their
    // raw public name for cross-object linking; genuine user globals are mangled
    // so they can never collide with a C/libm symbol (ESH-0092/0103).
    const std::string var_storage_name =
        bindingStorageName(var_name, is_repl, is_lib_init);
    GlobalVariable* existing_global = ctx_.module().getNamedGlobal(var_storage_name);
    // Top-level defines in main should always be global, not local
    bool use_global = !current || is_global_init || is_lib_init || is_repl ||
                      is_main || is_outlined_top_level_init;
    // A top-level binding's scope is the whole compilation unit, which the
    // codegen has already scanned for set! targets and redefinitions. A
    // define nested elsewhere has no scope this function can inspect, so its
    // lambda is never given a static alias (static_callee_binding.h).
    const bool binding_reassigned =
        use_global ? isReassignedTopLevelName(var_name) : true;

    if (is_lambda) {
        if (use_global) {
            // Pre-declare global variable
            GlobalVariable* gv = ctx_.module().getNamedGlobal(var_storage_name);
            if (!gv) {
                if (is_repl) {
                    // REPL HOT RELOAD: keep user variable storage in a private
                    // namespace so variables can shadow stdlib/math symbols.
                    gv = new GlobalVariable(
                        ctx_.module(),
                        ctx_.taggedValueType(),
                        false,
                        GlobalValue::ExternalLinkage,
                        nullptr,            // no initializer = external decl
                        var_storage_name
                    );
                    gv->setAlignment(Align(16));
                    emitReplVarMarker(ctx_, var_name);
                } else {
                    Constant* zero_init = ConstantAggregateZero::get(ctx_.taggedValueType());
                    gv = new GlobalVariable(
                        ctx_.module(),
                        ctx_.taggedValueType(),
                        false,
                        is_lib_init ? GlobalValue::LinkOnceODRLinkage : GlobalValue::ExternalLinkage,
                        zero_init,
                        var_storage_name
                    );
                    gv->setAlignment(Align(16));
                }
            }
            if (symbol_table_) (*symbol_table_)[var_name] = gv;
            if (global_symbol_table_) (*global_symbol_table_)[var_name] = gv;
        } else {
            // Pre-declare local alloca
            AllocaInst* alloca = ctx_.builder().CreateAlloca(
                ctx_.taggedValueType(),
                nullptr,
                var_name
            );
            alloca->setAlignment(Align(16));
            if (symbol_table_) (*symbol_table_)[var_name] = alloca;
        }
        eshkol_debug("Pre-declared binding for recursive lambda: %s", var_name);
    }

    // RECURSIVE LAMBDA FIX: Add to exclusion set to prevent self-capture
    // This is the same mechanism letrec uses for self-recursive bindings (see lines 601-606)
    // Prevents the lambda from capturing itself while allowing recursive calls via dynamic lookup
    if (is_lambda && letrec_excluded_capture_names_) {
        letrec_excluded_capture_names_->insert(var_name);
        eshkol_debug("Added %s to letrec_excluded_capture_names for recursive define", var_name);
    }

    // Get typed value from callback (lambda generation happens here)
    if (!codegen_typed_ast_callback_ || !typed_to_tagged_callback_) {
        eshkol_error("define: callbacks not set");
        return nullptr;
    }

    void* typed_ptr = codegen_typed_ast_callback_(op->define_op.value, callback_context_);

    // RECURSIVE LAMBDA FIX: Remove from exclusion set after lambda generation
    if (is_lambda && letrec_excluded_capture_names_) {
        letrec_excluded_capture_names_->erase(var_name);
        eshkol_debug("Removed %s from letrec_excluded_capture_names after lambda generation", var_name);
    }
    if (!typed_ptr) {
        eshkol_error("define: failed to evaluate value for %s", var_name);
        return nullptr;
    }

    // Check if this is a function value (LAMBDA_SEXPR type)
    bool is_func_value = false;
    if (get_typed_value_type_callback_) {
        int value_type = get_typed_value_type_callback_(typed_ptr, callback_context_);
        is_func_value = (value_type == ESHKOL_VALUE_CALLABLE ||
                         value_type == ESHKOL_VALUE_CALLABLE);
        if (is_func_value) {
            eshkol_debug("BindingCodegen::define: %s is a function value (type=%d)", var_name, value_type);
        }
    }

    // Convert TypedValue to tagged_value
    Value* tagged_val = static_cast<Value*>(typed_to_tagged_callback_(typed_ptr, callback_context_));
    if (!tagged_val) {
        eshkol_error("define: failed to convert value for %s", var_name);
        return nullptr;
    }

    // Register function binding ONLY for direct lambda definitions
    // For closures returned from function calls (like (apply-twice double)),
    // we should NOT register a _func entry because:
    // 1. The value is a runtime closure, not a compile-time function pointer
    // 2. The actual function to call depends on the closure's captured environment
    // 3. Calls to such variables must go through codegenClosureCall at runtime
    if (is_lambda && is_func_value && !binding_reassigned && register_func_binding_callback_) {
        register_func_binding_callback_(var_name, typed_ptr, callback_context_);
    }

    // Debug: log what function we're in
    if (current) {
        eshkol_debug("BindingCodegen::define: in function %s (global_init=%d, lib_init=%d, repl=%d, main=%d, existing=%d)",
                     current->getName().str().c_str(), is_global_init, is_lib_init, is_repl, is_main,
                     existing_global != nullptr);
    } else {
        eshkol_debug("BindingCodegen::define: no current function (repl=%d)", is_repl);
    }

    // Store the binding
    if (use_global) {
        // Create or get GlobalVariable
        GlobalVariable* gv = ctx_.module().getNamedGlobal(var_storage_name);
        // REPL HOT RELOAD: every top-level variable definition (re)claims the
        // user-variable namespace, even when Step 1.5 / the lambda branch
        // already created the external decl. This handles the (define f ...)
        // following (define (f x) ...) case where `gv` is non-null but the
        // function namespace still owned `f`.
        if (is_repl) {
            emitReplVarMarker(ctx_, var_name);
        }
        if (!gv) {
            if (is_repl) {
                // REPL HOT RELOAD: see lambda branch above.
                gv = new GlobalVariable(
                    ctx_.module(),
                    ctx_.taggedValueType(),
                    false,
                    GlobalValue::ExternalLinkage,
                    nullptr,                // no initializer = external decl
                    var_storage_name
                );
                gv->setAlignment(Align(16));
                emitReplVarMarker(ctx_, var_name);
            } else {
                Constant* zero_init = ConstantAggregateZero::get(ctx_.taggedValueType());
                gv = new GlobalVariable(
                    ctx_.module(),
                    ctx_.taggedValueType(),
                    false,
                    is_lib_init ? GlobalValue::LinkOnceODRLinkage : GlobalValue::ExternalLinkage,
                    zero_init,
                    var_storage_name
                );
                gv->setAlignment(Align(16));
            }
        }

        ctx_.builder().CreateStore(tagged_val, gv);

        if (symbol_table_) (*symbol_table_)[var_name] = gv;
        if (global_symbol_table_) (*global_symbol_table_)[var_name] = gv;

        eshkol_debug("BindingCodegen::define: global %s", var_name);
    } else {
        // Local define (inside a function, not __global_init)
        // Place alloca in the entry block (standard LLVM practice) to avoid
        // dynamic allocas that can confuse backend alias analysis
        llvm::IRBuilderBase::InsertPoint saved_ip = ctx_.builder().saveIP();
        Function* parent_func = ctx_.builder().GetInsertBlock()->getParent();
        if (parent_func && !parent_func->empty()) {
            BasicBlock& entry = parent_func->getEntryBlock();
            ctx_.builder().SetInsertPoint(&entry, entry.begin());
        }
        AllocaInst* alloca = ctx_.builder().CreateAlloca(
            ctx_.taggedValueType(),
            nullptr,
            var_name
        );
        alloca->setAlignment(Align(16));
        ctx_.builder().restoreIP(saved_ip);

        ctx_.builder().CreateStore(tagged_val, alloca);

        if (symbol_table_) (*symbol_table_)[var_name] = alloca;

        eshkol_debug("BindingCodegen::define: local %s", var_name);
    }

    // Register lambda if applicable
    if (is_lambda && last_generated_lambda_name_ && !last_generated_lambda_name_->empty()) {
        registerLambdaBinding(var_name, *last_generated_lambda_name_, binding_reassigned);
    }

    return tagged_val;
}

/**
 * @brief Generate code for `(let ((var val) ...) body)` with non-recursive, parallel bindings.
 *
 * Bindings are evaluated in order but each value expression is compiled
 * against the *outer* scope (standard `let` semantics: no binding can see
 * any other binding in the same `let`). Each value is converted to a
 * tagged_value and stored into a 16-byte-aligned AllocaInst; when TCO is
 * active for the enclosing loop, the alloca is hoisted into the function's
 * entry block (via save/restore of the insertion point) so repeated loop
 * iterations don't grow the stack, while the store still happens at the
 * current position. Bails out early if a binding's value expression
 * terminates the current block (e.g. `raise`).
 *
 * After the body is evaluated, the symbol table is restored to its
 * pre-`let` snapshot, except for entries that must survive: scoped
 * `<..>._func` function aliases, GlobalVariable bindings created when an
 * inner lambda's mutable capture was promoted to global storage, and
 * arena-backed (non-alloca) storage created for arena-captured bindings.
 * Plain AllocaInst let-bindings are always discarded so they don't leak
 * outside the `let`'s scope.
 *
 * @param op `let` operation AST node (bindings array + body).
 * @return The body's result value, or a constant zero i64 if the body
 *         produced no callback result; nullptr on error.
 */
Value* BindingCodegen::let(const eshkol_operations_t* op) {
    if (!op || !op->let_op.body) {
        eshkol_error("let: missing body");
        return nullptr;
    }

    if (!symbol_table_) {
        eshkol_error("let: symbol table not set");
        return nullptr;
    }

    eshkol_debug("BindingCodegen::let: %llu bindings", (unsigned long long)op->let_op.num_bindings);

    // Save current symbol table
    std::unordered_map<std::string, Value*> saved_symbols = *symbol_table_;

    // Process bindings
    for (uint64_t i = 0; i < op->let_op.num_bindings; i++) {
        const eshkol_ast_t* binding = &op->let_op.bindings[i];

        if (binding->type != ESHKOL_CONS || !binding->cons_cell.car || !binding->cons_cell.cdr) {
            eshkol_error("let: invalid binding structure");
            continue;
        }

        // Get variable name
        const eshkol_ast_t* var_ast = binding->cons_cell.car;
        if (var_ast->type != ESHKOL_VAR || !var_ast->variable.id) {
            eshkol_error("let: binding must have variable name");
            continue;
        }
        std::string var_name = var_ast->variable.id;

        // Check if value is a lambda
        const eshkol_ast_t* val_ast = binding->cons_cell.cdr;
        bool is_lambda = val_ast && val_ast->type == ESHKOL_OP &&
                         val_ast->operation.op == ESHKOL_LAMBDA_OP;

        // Evaluate value
        void* typed_ptr = codegen_typed_ast_callback_(val_ast, callback_context_);
        if (!typed_ptr) {
            eshkol_error("let: failed to evaluate binding for '%s'", var_name.c_str());
            continue;
        }

        // NORETURN SAFETY: If the value expression terminated the block (e.g., raise),
        // we cannot emit any more instructions. Stop processing bindings.
        if (eshkol::llvm_compat::terminatorOrNull(ctx_.builder().GetInsertBlock())) {
            break;
        }

        Value* tagged_val = static_cast<Value*>(typed_to_tagged_callback_(typed_ptr, callback_context_));
        if (!tagged_val) {
            eshkol_error("let: failed to convert binding for '%s'", var_name.c_str());
            continue;
        }

        // Assignment conversion: a local whose location is mutated must not
        // live in the stack image captured by call/cc. Keep the location in
        // the arena instead; codegenSet already treats any pointer-backed
        // binding as mutable storage. This applies even when no closure
        // captures the name: re-entry itself is the store/continuation
        // boundary that requires a durable cell (SW-62).
        const bool assignment_converted = astSetsVar(
            is_var_set_callback_, op->let_op.body, var_name, callback_context_);
        const bool durable_cell = astNeedsDurableCell(
            is_continuation_escape_callback_, op->let_op.body, callback_context_);
        const bool observed_after_mutation = astMayBeObserved(
            is_var_observed_callback_, op->let_op.body, var_name, callback_context_);

        // Create storage and store
        // TCO FIX: When TCO is enabled, allocas MUST be in entry block to avoid
        // stack growth on each loop iteration. This is safe because:
        // 1. The alloca is just stack space - it doesn't capture any value
        // 2. The store happens at the current position with the correct value
        // 3. Closure captures work because we fixed codegenVariable to load from pointers
        Value* storage = nullptr;
        if (assignment_converted &&
            eshkol_mutation_may_be_observed_after_mutation(
                true, observed_after_mutation, durable_cell)) {
            storage = allocateMutableCell(ctx_, var_name);
        } else if (tco_context_.enabled) {
            // TCO path: Insert alloca in entry block
            Function* current_func = ctx_.builder().GetInsertBlock()->getParent();
            BasicBlock& entry_block = current_func->getEntryBlock();
            IRBuilderBase::InsertPoint saved_ip = ctx_.builder().saveIP();
            ctx_.builder().SetInsertPoint(&entry_block, entry_block.begin());
            storage = ctx_.builder().CreateAlloca(
                ctx_.taggedValueType(),
                nullptr,
                var_name
            );
            cast<AllocaInst>(storage)->setAlignment(Align(16));
            ctx_.builder().restoreIP(saved_ip);
        } else {
            // Non-TCO path: Create alloca at current position (original behavior)
            storage = ctx_.builder().CreateAlloca(
                ctx_.taggedValueType(),
                nullptr,
                var_name
            );
            cast<AllocaInst>(storage)->setAlignment(Align(16));
        }
        // Store happens at current position regardless of where alloca is
        ctx_.builder().CreateStore(tagged_val, storage);

        (*symbol_table_)[var_name] = storage;

        // Register lambda if applicable
        if (is_lambda && last_generated_lambda_name_ && !last_generated_lambda_name_->empty()) {
            registerLambdaBinding(var_name, *last_generated_lambda_name_, assignment_converted);
        }

        eshkol_debug("let: bound %s", var_name.c_str());
    }

    // Evaluate body
    Value* body_result = nullptr;
    if (codegen_ast_callback_) {
        body_result = static_cast<Value*>(codegen_ast_callback_(op->let_op.body, callback_context_));
    }

    // Collect names bound by this let so shadowed inner bindings (even if
    // upgraded to arena/global storage by a capturing lambda) never leak into
    // the enclosing scope when this let exits.
    std::unordered_map<std::string, bool> own_bindings;
    for (uint64_t i = 0; i < op->let_op.num_bindings; ++i) {
        const eshkol_ast_t* b = &op->let_op.bindings[i];
        if (b->type == ESHKOL_CONS && b->cons_cell.car &&
            b->cons_cell.car->type == ESHKOL_VAR && b->cons_cell.car->variable.id) {
            own_bindings[b->cons_cell.car->variable.id] = true;
        }
    }

    // Preserve _func entries and GlobalVariable captures before restoring
    // GlobalVariable captures are created by codegenLambda when a lambda captures a variable.
    // The lambda updates symbol_table[var_name] = GlobalVariable, and we must preserve this
    // so that the enclosing scope sees the modified value after set! inside the lambda.
    std::unordered_map<std::string, Value*> entries_to_preserve;
    for (auto& entry : *symbol_table_) {
        // Preserve function references (_func entries) - ONLY scoped keys
        // NESTED DEFINE COLLISION FIX: Unscoped keys like "loop_func" collide between functions
        if (entry.first.length() > 5 &&
            entry.first.substr(entry.first.length() - 5) == "_func" &&
            entry.first.find('.') != std::string::npos) {
            entries_to_preserve[entry.first] = entry.second;
            if (global_symbol_table_) {
                (*global_symbol_table_)[entry.first] = entry.second;
            }
        }
        if (own_bindings.count(entry.first)) {
            continue;
        }
        // MUTABLE CAPTURE FIX: Preserve GlobalVariable entries for actual variables
        // These are variables that were upgraded to GlobalVariables when captured by lambdas
        // We need to preserve them so set! mutations are visible in the enclosing scope
        // IMPORTANT: Skip entries with "_capture_" in the name - those are internal capture storage
        // (e.g., "lambda_0_capture_x") and should NOT be preserved in the outer scope
        if (entry.second && isa<GlobalVariable>(entry.second) &&
            entry.first.find("_capture_") == std::string::npos) {
            entries_to_preserve[entry.first] = entry.second;
        }
        // ARENA CAPTURE FIX: Preserve entries that were MODIFIED during body evaluation
        // When codegenLambda captures a let-bound variable, it allocates arena storage
        // and updates symbol_table[var_name]. This arena storage is the result of a CallInst
        // (not GlobalVariable), so we need to preserve it by detecting modification.
        // Check if the entry existed in saved_symbols with a DIFFERENT value.
        // CRITICAL: Do NOT preserve AllocaInst entries - those are let bindings that
        // should be discarded when the let scope ends. Only preserve non-alloca modifications
        // (like arena storage for captures).
        auto saved_it = saved_symbols.find(entry.first);
        if (saved_it != saved_symbols.end() && saved_it->second != entry.second) {
            // Entry was modified - preserve the new value ONLY if it's not an alloca
            // Allocas are let bindings that should NOT leak out of the let scope
            // Skip internal capture storage entries
            if (entry.first.find("_capture_") == std::string::npos &&
                !isa<AllocaInst>(entry.second)) {
                entries_to_preserve[entry.first] = entry.second;
                eshkol_debug("let: preserving modified entry %s (arena capture)", entry.first.c_str());
            }
        }
    }

    // Restore symbol table
    *symbol_table_ = saved_symbols;

    // Re-add preserved entries (function references and GlobalVariable captures)
    for (auto& entry : entries_to_preserve) {
        (*symbol_table_)[entry.first] = entry.second;
    }

    eshkol_debug("let: completed, restored scope");

    return body_result ? body_result : ConstantInt::get(ctx_.int64Type(), 0);
}

/**
 * @brief Generate code for `(letrec ((var val) ...) body)` with mutually-recursive bindings.
 *
 * Uses a two-phase, "storage-first" strategy so all bindings can see each
 * other (including forward references) regardless of definition order:
 *  1. Allocate storage for every binding up front — a per-activation
 *     16-byte-aligned AllocaInst when generating inside a function (so
 *     closures returned from separate calls don't race through one shared
 *     cell), or a module-level GlobalVariable at top level (the historical
 *     path). All names are registered in the symbol table immediately.
 *  2. Evaluate and store all *lambda* bindings first (so mutually-recursive
 *     lambdas can call each other and non-lambda bindings that reference
 *     them see fully-initialized closures), applying TCO setup when a
 *     binding is self-tail-recursive; then evaluate and store the
 *     remaining non-lambda bindings, which may safely reference the
 *     already-stored lambdas. If a captured lambda's storage cell was
 *     rewritten to arena storage by the lambda codegen (closure escape),
 *     the current symbol_table_ entry is re-consulted before storing so the
 *     final per-instance location is used, not the original alloca/global.
 *
 * Top-level lambda bindings are registered as `<var>_func` aliases
 * immediately after being stored; local (per-activation) closures are
 * deliberately left un-aliased so calls always go through their storage
 * cell (preserving capture semantics). Saves and restores the outer
 * TailCallContext around the whole form so an inner `letrec`'s TCO setup
 * cannot corrupt an enclosing tail-recursive loop's context. After the body
 * runs, restores the symbol table to its pre-`letrec` snapshot except for
 * preserved `_func` aliases, GlobalVariable captures, and arena-backed
 * (non-alloca) modified entries — mirroring let()'s scope-restoration
 * rules.
 *
 * @param op `letrec` operation AST node (bindings array + body).
 * @return The body's result value, or a constant zero i64 if the body
 *         produced no callback result; nullptr on error.
 */
Value* BindingCodegen::letrec(const eshkol_operations_t* op) {
    if (!op || !op->let_op.body) {
        eshkol_error("letrec: missing body");
        return nullptr;
    }

    if (!symbol_table_) {
        eshkol_error("letrec: symbol table not set");
        return nullptr;
    }

    eshkol_debug("BindingCodegen::letrec: %llu bindings", (unsigned long long)op->let_op.num_bindings);

    // Save TCO context — nested letrecs must not destroy outer TCO
    // Example: step (tail-recursive) → body contains inner letrec for loop →
    // without save/restore, loop's letrec overwrites step's TCO context → stack overflow
    TailCallContext saved_tco = tco_context_;

    // Save current symbol table
    std::unordered_map<std::string, Value*> saved_symbols = *symbol_table_;

    // Collect binding info for analysis
    std::vector<std::string> var_names;
    std::vector<const eshkol_ast_t*> val_asts;
    std::vector<bool> is_lambda;
    std::vector<bool> assignment_converted;

    for (uint64_t i = 0; i < op->let_op.num_bindings; i++) {
        const eshkol_ast_t* binding = &op->let_op.bindings[i];
        if (binding->type != ESHKOL_CONS || !binding->cons_cell.car) continue;

        const eshkol_ast_t* var_ast = binding->cons_cell.car;
        if (var_ast->type != ESHKOL_VAR || !var_ast->variable.id) continue;

        std::string var_name = var_ast->variable.id;
        const eshkol_ast_t* val_ast = binding->cons_cell.cdr;
        bool binding_is_lambda = val_ast && val_ast->type == ESHKOL_OP &&
                                  val_ast->operation.op == ESHKOL_LAMBDA_OP;

        var_names.push_back(var_name);
        val_asts.push_back(val_ast);
        is_lambda.push_back(binding_is_lambda);
        bool mutated = astSetsVar(
            is_var_set_callback_, op->let_op.body, var_name, callback_context_);
        for (const eshkol_ast_t* other : val_asts) {
            if (other && astSetsVar(is_var_set_callback_, other,
                                    var_name, callback_context_)) {
                mutated = true;
            }
        }
        assignment_converted.push_back(mutated);
    }
    // All letrec bindings are visible during every initializer, so include
    // the complete initializer set even when the mutation appears later than
    // the binding currently being classified.
    for (size_t i = 0; i < assignment_converted.size(); ++i) {
        for (const eshkol_ast_t* value : val_asts) {
            if (value && astSetsVar(is_var_set_callback_, value,
                                    var_names[i], callback_context_)) {
                assignment_converted[i] = true;
                break;
            }
        }
    }

    Function* current_func = getCurrentFunction(current_function_);
    bool use_local_storage = current_func != nullptr;

    // Top-level letrec keeps the historical global-cell path. Local letrec
    // needs per-activation cells so closures returned from different calls do
    // not race through one module-level slot.
    if (!use_local_storage && letrec_excluded_capture_names_) {
        for (const std::string& name : var_names) {
            letrec_excluded_capture_names_->insert(name);
            eshkol_debug("letrec: added %s to exclusion set", name.c_str());
        }
    }

    // Phase 1: Create storage for all bindings.
    //
    // Top-level/global letrec still uses module globals. Local letrec uses
    // activation-local cells. If a local lambda captures one of these cells,
    // codegenLambda's existing closure-escape logic moves that cell to arena
    // storage and rewrites symbol_table_[name] to the arena pointer. Later
    // stores intentionally consult symbol_table_ again so they write the final
    // per-instance storage, not the original stack alloca.
    std::vector<Value*> binding_storage;
    static int letrec_global_counter = 0;

    for (size_t i = 0; i < var_names.size(); i++) {
        const std::string& var_name = var_names[i];

        Value* storage = nullptr;
        std::vector<const eshkol_ast_t*> visible_scopes = val_asts;
        visible_scopes.push_back(op->let_op.body);
        const bool durable_cell = astNeedsDurableCellInScopes(
            is_continuation_escape_callback_, visible_scopes, callback_context_);
        const bool observed_after_mutation = astMayBeObservedInScopes(
            is_var_observed_callback_, visible_scopes, var_name, callback_context_);
        if (use_local_storage && assignment_converted[i] &&
            eshkol_mutation_may_be_observed_after_mutation(
                true, observed_after_mutation, durable_cell)) {
            storage = allocateMutableCell(ctx_, var_name + "_letrec");
            ctx_.builder().CreateStore(
                ConstantAggregateZero::get(ctx_.taggedValueType()), storage);
        } else if (use_local_storage) {
            AllocaInst* local = ctx_.builder().CreateAlloca(
                ctx_.taggedValueType(), nullptr, var_name + "_letrec");
            local->setAlignment(Align(16));
            ctx_.builder().CreateStore(
                ConstantAggregateZero::get(ctx_.taggedValueType()), local);
            storage = local;
            eshkol_debug("letrec: created local storage for %s", var_name.c_str());
        } else {
            std::string global_name = "letrec_" + var_name + "_" + std::to_string(letrec_global_counter++);
            GlobalVariable* global = new GlobalVariable(
                ctx_.module(),
                ctx_.taggedValueType(),
                false,
                GlobalValue::InternalLinkage,
                UndefValue::get(ctx_.taggedValueType()),
                global_name
            );
            storage = global;
            eshkol_debug("letrec: created global %s for %s", global_name.c_str(), var_name.c_str());
        }

        binding_storage.push_back(storage);
        (*symbol_table_)[var_name] = storage;

        // NOTE: We deliberately do NOT register var_name_func here.
        // This forces codegenCall to use codegenClosureCall for recursive calls,
        // which correctly handles captures.
    }

    // Phase 2: Evaluate and store values
    // CRITICAL FIX: Lambda bindings must be evaluated and stored FIRST (for mutual recursion),
    // then non-lambda bindings are evaluated (which may reference the lambdas).
    //
    // Order matters because:
    // 1. Lambda bindings may call each other (mutual recursion via GlobalVariable lookup)
    // 2. Non-lambda bindings may contain lambdas that capture/call the lambda bindings
    //    (e.g., (define result (map (lambda (i) (sibling)) list)) where sibling is a lambda)
    // 3. Non-lambda bindings need to be stored immediately so subsequent bindings can reference them

    std::vector<Value*> lambda_values;
    std::vector<std::string> lambda_names;
    std::vector<size_t> lambda_indices;

    // Phase 2a: Evaluate ALL lambda bindings first
    for (size_t i = 0; i < var_names.size(); i++) {
        if (!is_lambda[i]) continue;  // Skip non-lambda bindings for now

        const eshkol_ast_t* val_ast = val_asts[i];
        if (!val_ast) continue;

        // TCO SETUP: Check if this lambda is self-tail-recursive
        bool use_tco = false;
        if (is_tail_recursive_callback_) {
            use_tco = is_tail_recursive_callback_(&val_ast->operation, var_names[i].c_str(), callback_context_);
            if (use_tco) {
                eshkol_debug("TCO: Enabling tail call optimization for letrec lambda %s", var_names[i].c_str());
                // Set up TCO context - the main codegen will use this during lambda generation
                tco_context_.func_name = var_names[i];
                tco_context_.enabled = true;
                // LE-23: the binding's lambda does not exist yet; it claims
                // ownership when codegen creates it.
                tco_context_.owner_function = nullptr;
                tco_context_.param_allocas.clear();
                tco_context_.param_names.clear();
                tco_context_.loop_header = nullptr;  // Will be set during lambda body generation
            }
        }
        bool use_local_recursive_context = use_local_storage && !use_tco;
        if (use_local_recursive_context) {
            tco_context_.func_name = var_names[i];
            tco_context_.enabled = false;
            tco_context_.owner_function = nullptr;  // LE-23: claimed by the binding's lambda
            tco_context_.param_allocas.clear();
            tco_context_.param_names.clear();
            tco_context_.loop_header = nullptr;
        }

        // Evaluate lambda (codegen will check TCO context). The sibling group
        // is offered only to a lambda binding, as in letrecStar below: a
        // non-lambda initialiser has no body whose tail calls could transfer.
        if (is_lambda[i]) {
            pending_tail_siblings_ = var_names;
            pending_tail_self_ = var_names[i];
        }
        void* typed_ptr = codegen_typed_ast_callback_(val_ast, callback_context_);
        pending_tail_siblings_.clear();
        pending_tail_self_.clear();

        // Clear TCO context after lambda generation
        if (use_tco) {
            tco_context_.enabled = false;
            tco_context_.func_name = "";
            tco_context_.owner_function = nullptr;  // LE-23
        } else if (use_local_recursive_context) {
            tco_context_ = saved_tco;
        }

        if (!typed_ptr) {
            eshkol_error("letrec: failed to evaluate lambda binding for '%s'", var_names[i].c_str());
            continue;
        }

        // NORETURN SAFETY: If the lambda expression terminated the block (e.g., raise),
        // we cannot emit any more instructions. Stop processing bindings.
        if (eshkol::llvm_compat::terminatorOrNull(ctx_.builder().GetInsertBlock())) {
            break;
        }

        Value* tagged_val = static_cast<Value*>(typed_to_tagged_callback_(typed_ptr, callback_context_));
        lambda_values.push_back(tagged_val);
        lambda_indices.push_back(i);
        if (last_generated_lambda_name_ && !last_generated_lambda_name_->empty()) {
            lambda_names.push_back(*last_generated_lambda_name_);
        } else {
            lambda_names.push_back("");
        }
    }

    // Phase 2b: Store ALL lambda values (before evaluating non-lambdas)
    // This ensures non-lambda bindings that contain lambdas calling these lambdas work correctly
    for (size_t j = 0; j < lambda_values.size(); j++) {
        size_t i = lambda_indices[j];
        Value* storage = binding_storage[i];
        auto storage_it = symbol_table_->find(var_names[i]);
        if (storage_it != symbol_table_->end() && storage_it->second &&
            !isa<Function>(storage_it->second)) {
            storage = storage_it->second;
        }
        ctx_.builder().CreateStore(lambda_values[j], storage);
        eshkol_debug("letrec: stored lambda %s", var_names[i].c_str());
    }

    // Register top-level/global lambda bindings immediately after storing values.
    // Local letrec closures must be called through their per-activation storage
    // cell, not a raw _func alias, otherwise captures are bypassed.
    for (size_t j = 0; j < lambda_indices.size(); j++) {
        size_t i = lambda_indices[j];
        if (!use_local_storage && !lambda_names[j].empty()) {
            registerLambdaBinding(var_names[i], lambda_names[j], assignment_converted[i]);
            eshkol_debug("letrec: registered lambda binding %s -> %s", var_names[i].c_str(), lambda_names[j].c_str());
        }
    }

    // Phase 2c: Now evaluate and store non-lambda bindings
    // They can safely reference the already-stored lambda bindings
    for (size_t i = 0; i < var_names.size(); i++) {
        if (is_lambda[i]) continue;  // Already handled in phase 2a/2b

        const eshkol_ast_t* val_ast = val_asts[i];
        if (!val_ast) continue;

        // Evaluate value
        void* typed_ptr = codegen_typed_ast_callback_(val_ast, callback_context_);
        if (!typed_ptr) {
            eshkol_error("letrec: failed to evaluate binding for '%s'", var_names[i].c_str());
            continue;
        }

        // NORETURN SAFETY: If the value expression terminated the block (e.g., raise),
        // we cannot emit any more instructions. Stop processing bindings.
        if (eshkol::llvm_compat::terminatorOrNull(ctx_.builder().GetInsertBlock())) {
            break;
        }

        Value* tagged_val = static_cast<Value*>(typed_to_tagged_callback_(typed_ptr, callback_context_));

        // Store immediately so subsequent non-lambda bindings can reference it
        Value* storage = binding_storage[i];
        auto storage_it = symbol_table_->find(var_names[i]);
        if (storage_it != symbol_table_->end() && storage_it->second &&
            !isa<Function>(storage_it->second)) {
            storage = storage_it->second;
        }
        ctx_.builder().CreateStore(tagged_val, storage);
        eshkol_debug("letrec: stored non-lambda %s", var_names[i].c_str());
    }

    // Phase 4: Clear exclusion set
    if (!use_local_storage && letrec_excluded_capture_names_) {
        for (const std::string& name : var_names) {
            letrec_excluded_capture_names_->erase(name);
        }
    }

    // Note: Lambda bindings were already registered in Phase 2b (before non-lambda evaluation)

    // Evaluate body
    Value* body_result = nullptr;
    if (codegen_ast_callback_) {
        body_result = static_cast<Value*>(codegen_ast_callback_(op->let_op.body, callback_context_));
    }

    // Preserve _func entries and GlobalVariable captures
    std::unordered_map<std::string, Value*> entries_to_preserve;
    for (auto& entry : *symbol_table_) {
        // Preserve function references (_func entries) - ONLY scoped keys
        // NESTED DEFINE COLLISION FIX: Unscoped keys like "loop_func" collide between functions
        if (entry.first.length() > 5 &&
            entry.first.substr(entry.first.length() - 5) == "_func" &&
            entry.first.find('.') != std::string::npos) {
            entries_to_preserve[entry.first] = entry.second;
            if (global_symbol_table_) {
                (*global_symbol_table_)[entry.first] = entry.second;
            }
        }
        // MUTABLE CAPTURE FIX: Preserve GlobalVariable entries for actual variables
        // Skip entries with "_capture_" in the name - those are internal capture storage
        // Also never leak variables bound by this letrec itself into the enclosing scope.
        bool is_own_letrec_binding = false;
        for (uint64_t bi = 0; bi < op->let_op.num_bindings; ++bi) {
            const eshkol_ast_t* b = &op->let_op.bindings[bi];
            if (b->type == ESHKOL_CONS && b->cons_cell.car &&
                b->cons_cell.car->type == ESHKOL_VAR && b->cons_cell.car->variable.id &&
                entry.first == b->cons_cell.car->variable.id) {
                is_own_letrec_binding = true;
                break;
            }
        }
        if (is_own_letrec_binding) {
            continue;
        }
        if (entry.second && isa<GlobalVariable>(entry.second) &&
            entry.first.find("_capture_") == std::string::npos) {
            entries_to_preserve[entry.first] = entry.second;
        }
        // ARENA CAPTURE FIX: Preserve entries that were MODIFIED during body evaluation
        // When codegenLambda captures a let-bound variable, it allocates arena storage
        // and updates symbol_table[var_name]. This arena storage is the result of a CallInst
        // (not GlobalVariable), so we need to preserve it by detecting modification.
        // Check if the entry existed in saved_symbols with a DIFFERENT value.
        // CRITICAL: Do NOT preserve AllocaInst entries - those are let bindings that
        // should be discarded when the let scope ends.
        auto saved_it = saved_symbols.find(entry.first);
        if (saved_it != saved_symbols.end() && saved_it->second != entry.second) {
            // Entry was modified - preserve the new value ONLY if it's not an alloca
            // Skip internal capture storage entries
            if (entry.first.find("_capture_") == std::string::npos &&
                !isa<AllocaInst>(entry.second)) {
                entries_to_preserve[entry.first] = entry.second;
                eshkol_debug("letrec: preserving modified entry %s (arena capture)", entry.first.c_str());
            }
        }
    }

    // Restore symbol table
    *symbol_table_ = saved_symbols;

    // Re-add preserved entries
    for (auto& entry : entries_to_preserve) {
        (*symbol_table_)[entry.first] = entry.second;
    }

    eshkol_debug("letrec: completed, restored scope");

    // Restore outer TCO context (may have been corrupted by inner letrec)
    tco_context_ = saved_tco;

    return body_result ? body_result : ConstantInt::get(ctx_.int64Type(), 0);
}

/**
 * @brief Generate code for `(let* ((var val) ...) body)` with sequential bindings.
 *
 * Unlike let(), each binding's value expression is compiled and its
 * AllocaInst added to the symbol table immediately, so subsequent bindings
 * (and their initializer expressions) can see all preceding ones. Bails out
 * of the binding loop early if evaluating or converting a binding's value
 * fails, or if lambda registration is needed it happens right after that
 * binding's alloca is created.
 *
 * After the body runs, the symbol table is restored to its pre-`let*`
 * snapshot except for preserved scoped `_func` aliases and GlobalVariable
 * entries created by mutable-capture promotion — the same preservation
 * rules as let(), minus the arena-capture-modification tracking that
 * letrec()/letrecStar() perform.
 *
 * @param op `let*` operation AST node (bindings array + body).
 * @return The body's result value, or a constant zero i64 if the body
 *         produced no callback result; nullptr on error.
 */
Value* BindingCodegen::letStar(const eshkol_operations_t* op) {
    if (!op || !op->let_op.body) {
        eshkol_error("let*: missing body");
        return nullptr;
    }

    if (!symbol_table_) {
        eshkol_error("let*: symbol table not set");
        return nullptr;
    }

    eshkol_debug("BindingCodegen::let*: %llu bindings", (unsigned long long)op->let_op.num_bindings);

    // Save current symbol table
    std::unordered_map<std::string, Value*> saved_symbols = *symbol_table_;

    // Process bindings sequentially - each visible to subsequent
    for (uint64_t i = 0; i < op->let_op.num_bindings; i++) {
        const eshkol_ast_t* binding = &op->let_op.bindings[i];

        if (binding->type != ESHKOL_CONS || !binding->cons_cell.car || !binding->cons_cell.cdr) {
            eshkol_error("let*: invalid binding structure");
            continue;
        }

        const eshkol_ast_t* var_ast = binding->cons_cell.car;
        if (var_ast->type != ESHKOL_VAR || !var_ast->variable.id) {
            eshkol_error("let*: binding must have variable name");
            continue;
        }
        std::string var_name = var_ast->variable.id;

        const eshkol_ast_t* val_ast = binding->cons_cell.cdr;
        bool is_lambda = val_ast && val_ast->type == ESHKOL_OP &&
                         val_ast->operation.op == ESHKOL_LAMBDA_OP;

        // Evaluate value (can see previous bindings)
        void* typed_ptr = codegen_typed_ast_callback_(val_ast, callback_context_);
        if (!typed_ptr) {
            eshkol_error("let*: failed to evaluate binding for '%s'", var_name.c_str());
            continue;
        }

        Value* tagged_val = static_cast<Value*>(typed_to_tagged_callback_(typed_ptr, callback_context_));
        if (!tagged_val) {
            eshkol_error("let*: failed to convert binding for '%s'", var_name.c_str());
            continue;
        }

        // In let*, this binding is visible to every later initializer and the
        // body. Assignment conversion must therefore inspect both portions of
        // that scope, not just the body.
        bool assignment_converted = astSetsVar(
            is_var_set_callback_, op->let_op.body, var_name, callback_context_);
        for (uint64_t later = i + 1;
             !assignment_converted && later < op->let_op.num_bindings; ++later) {
            const eshkol_ast_t* later_binding = &op->let_op.bindings[later];
            if (later_binding->type == ESHKOL_CONS && later_binding->cons_cell.cdr) {
                assignment_converted = astSetsVar(
                    is_var_set_callback_, later_binding->cons_cell.cdr,
                    var_name, callback_context_);
            }
        }

        Value* storage = nullptr;
        std::vector<const eshkol_ast_t*> visible_scopes;
        for (uint64_t later = i + 1;
             later < op->let_op.num_bindings; ++later) {
            const eshkol_ast_t* later_binding = &op->let_op.bindings[later];
            if (later_binding->type == ESHKOL_CONS && later_binding->cons_cell.cdr)
                visible_scopes.push_back(later_binding->cons_cell.cdr);
        }
        visible_scopes.push_back(op->let_op.body);
        const bool durable_cell = astNeedsDurableCellInScopes(
            is_continuation_escape_callback_, visible_scopes, callback_context_);
        const bool observed_after_mutation = astMayBeObservedInScopes(
            is_var_observed_callback_, visible_scopes, var_name, callback_context_);
        if (assignment_converted &&
            eshkol_mutation_may_be_observed_after_mutation(
                true, observed_after_mutation, durable_cell)) {
            storage = allocateMutableCell(ctx_, var_name);
        } else {
            AllocaInst* alloca = ctx_.builder().CreateAlloca(
                ctx_.taggedValueType(),
                nullptr,
                var_name
            );
            alloca->setAlignment(Align(16));
            storage = alloca;
        }
        ctx_.builder().CreateStore(tagged_val, storage);

        // Add to symbol table immediately (visible to subsequent bindings)
        (*symbol_table_)[var_name] = storage;

        // Register lambda if applicable
        if (is_lambda && last_generated_lambda_name_ && !last_generated_lambda_name_->empty()) {
            registerLambdaBinding(var_name, *last_generated_lambda_name_, assignment_converted);
        }

        eshkol_debug("let*: bound %s", var_name.c_str());
    }

    // Evaluate body
    Value* body_result = nullptr;
    if (codegen_ast_callback_) {
        body_result = static_cast<Value*>(codegen_ast_callback_(op->let_op.body, callback_context_));
    }

    // Preserve _func entries and GlobalVariable captures
    std::unordered_map<std::string, Value*> entries_to_preserve;
    for (auto& entry : *symbol_table_) {
        // Preserve function references (_func entries) - ONLY scoped keys
        // NESTED DEFINE COLLISION FIX: Unscoped keys like "loop_func" collide between functions
        if (entry.first.length() > 5 &&
            entry.first.substr(entry.first.length() - 5) == "_func" &&
            entry.first.find('.') != std::string::npos) {
            entries_to_preserve[entry.first] = entry.second;
            if (global_symbol_table_) {
                (*global_symbol_table_)[entry.first] = entry.second;
            }
        }
        // MUTABLE CAPTURE FIX: Preserve GlobalVariable entries for actual variables
        // Skip entries with "_capture_" in the name - those are internal capture storage
        // Also never leak variables bound by this letrec itself into the enclosing scope.
        bool is_own_letrec_binding = false;
        for (uint64_t bi = 0; bi < op->let_op.num_bindings; ++bi) {
            const eshkol_ast_t* b = &op->let_op.bindings[bi];
            if (b->type == ESHKOL_CONS && b->cons_cell.car &&
                b->cons_cell.car->type == ESHKOL_VAR && b->cons_cell.car->variable.id &&
                entry.first == b->cons_cell.car->variable.id) {
                is_own_letrec_binding = true;
                break;
            }
        }
        if (is_own_letrec_binding) {
            continue;
        }
        if (entry.second && isa<GlobalVariable>(entry.second) &&
            entry.first.find("_capture_") == std::string::npos) {
            entries_to_preserve[entry.first] = entry.second;
        }
    }

    // Restore symbol table
    *symbol_table_ = saved_symbols;

    // Re-add preserved entries
    for (auto& entry : entries_to_preserve) {
        (*symbol_table_)[entry.first] = entry.second;
    }

    eshkol_debug("let*: completed, restored scope");

    return body_result ? body_result : ConstantInt::get(ctx_.int64Type(), 0);
}

/**
 * @brief Generate code for `(letrec* ((var val) ...) body)`: sequential, mutually-visible bindings.
 *
 * Combines letrec()'s mutual visibility (every binding name is declared and
 * storage-allocated up front, so any binding's initializer may reference
 * any other) with let*()'s strict left-to-right evaluation order (each
 * binding is evaluated and stored immediately, in AST order, unlike
 * letrec()'s lambdas-before-non-lambdas phasing). Storage is a
 * per-activation AllocaInst when generating inside a function, or a
 * module-level GlobalVariable at top level, matching letrec()'s
 * local-vs-global strategy (and the same re-consultation of symbol_table_
 * before each store, in case a closure-escape rewrite moved a binding to
 * arena storage). Self-tail-recursive lambda bindings get TCO context setup
 * exactly as in letrec(). Saves/restores the outer TailCallContext around
 * the whole form, and restores the symbol table afterward preserving scoped
 * `_func` aliases and non-alloca modified entries, as in the other `let`
 * variants.
 *
 * @param op `letrec*` operation AST node (bindings array + body).
 * @return The body's result value, or a constant zero i64 if the body
 *         produced no callback result; nullptr on error.
 */
Value* BindingCodegen::letrecStar(const eshkol_operations_t* op) {
    // letrec* (R7RS): Sequential recursive bindings
    // - Like letrec: all bindings are mutually visible (can call each other)
    // - Like let*: bindings are evaluated left-to-right
    // - Each binding's value is stored immediately, so subsequent bindings can use it

    if (!op || !op->let_op.body) {
        eshkol_error("letrec*: missing body");
        return nullptr;
    }

    if (!symbol_table_) {
        eshkol_error("letrec*: symbol table not set");
        return nullptr;
    }

    eshkol_debug("BindingCodegen::letrec*: %llu bindings", (unsigned long long)op->let_op.num_bindings);

    // Save TCO context — nested letrecs must not destroy outer TCO
    TailCallContext saved_tco = tco_context_;

    // Save current symbol table
    std::unordered_map<std::string, Value*> saved_symbols = *symbol_table_;

    // Collect all variable names for exclusion set
    std::vector<std::string> var_names;
    std::vector<const eshkol_ast_t*> val_asts;
    for (uint64_t i = 0; i < op->let_op.num_bindings; i++) {
        const eshkol_ast_t* binding = &op->let_op.bindings[i];
        if (binding->type == ESHKOL_CONS && binding->cons_cell.car &&
            binding->cons_cell.car->type == ESHKOL_VAR && binding->cons_cell.car->variable.id) {
            var_names.push_back(binding->cons_cell.car->variable.id);
            val_asts.push_back(binding->cons_cell.cdr);
        }
    }

    std::vector<bool> assignment_converted(var_names.size(), false);
    for (size_t i = 0; i < var_names.size(); ++i) {
        assignment_converted[i] = astSetsVar(
            is_var_set_callback_, op->let_op.body, var_names[i], callback_context_);
        for (uint64_t j = 0; !assignment_converted[i] &&
             j < op->let_op.num_bindings; ++j) {
            const eshkol_ast_t* binding = &op->let_op.bindings[j];
            if (binding->type == ESHKOL_CONS && binding->cons_cell.cdr) {
                assignment_converted[i] = astSetsVar(
                    is_var_set_callback_, binding->cons_cell.cdr,
                    var_names[i], callback_context_);
            }
        }
    }

    Function* current_func = getCurrentFunction(current_function_);
    bool use_local_storage = current_func != nullptr;

    // Top-level letrec* keeps the historical global-cell path. Local letrec*
    // must use per-activation cells so internal-define closures returned from
    // separate calls do not share one module-level slot.
    if (!use_local_storage && letrec_excluded_capture_names_) {
        for (const std::string& name : var_names) {
            letrec_excluded_capture_names_->insert(name);
            eshkol_debug("letrec*: added %s to exclusion set", name.c_str());
        }
    }

    // Create storage for all bindings upfront (enables mutual recursion).
    // Local storage may be rewritten to arena storage by codegenLambda when a
    // closure captures it, so stores below re-read symbol_table_[name].
    std::vector<Value*> binding_storage;
    static int letrec_star_global_counter = 0;

    for (size_t i = 0; i < var_names.size(); i++) {
        const std::string& var_name = var_names[i];

        Value* storage = nullptr;
        std::vector<const eshkol_ast_t*> visible_scopes = val_asts;
        visible_scopes.push_back(op->let_op.body);
        const bool durable_cell = astNeedsDurableCellInScopes(
            is_continuation_escape_callback_, visible_scopes, callback_context_);
        const bool observed_after_mutation = astMayBeObservedInScopes(
            is_var_observed_callback_, visible_scopes, var_names[i], callback_context_);
        if (use_local_storage && assignment_converted[i] &&
            eshkol_mutation_may_be_observed_after_mutation(
                true, observed_after_mutation, durable_cell)) {
            storage = allocateMutableCell(ctx_, var_name + "_letrecstar");
            ctx_.builder().CreateStore(
                ConstantAggregateZero::get(ctx_.taggedValueType()), storage);
        } else if (use_local_storage) {
            AllocaInst* local = ctx_.builder().CreateAlloca(
                ctx_.taggedValueType(), nullptr, var_name + "_letrecstar");
            local->setAlignment(Align(16));
            ctx_.builder().CreateStore(
                ConstantAggregateZero::get(ctx_.taggedValueType()), local);
            storage = local;
            eshkol_debug("letrec*: created local storage for %s", var_name.c_str());
        } else {
            std::string global_name = "letrecstar_" + var_name + "_" + std::to_string(letrec_star_global_counter++);
            GlobalVariable* global = new GlobalVariable(
                ctx_.module(),
                ctx_.taggedValueType(),
                false,
                GlobalValue::InternalLinkage,
                Constant::getNullValue(ctx_.taggedValueType()),
                global_name
            );
            storage = global;
            eshkol_debug("letrec*: created global %s for %s", global_name.c_str(), var_name.c_str());
        }

        binding_storage.push_back(storage);
        (*symbol_table_)[var_name] = storage;
    }

    // Every name the group binds: a lambda among them may tail-call any other.
    std::vector<std::string> group_names;
    for (uint64_t i = 0; i < op->let_op.num_bindings; i++) {
        const eshkol_ast_t* binding = &op->let_op.bindings[i];
        if (binding->type == ESHKOL_CONS && binding->cons_cell.car &&
            binding->cons_cell.car->type == ESHKOL_VAR && binding->cons_cell.car->variable.id) {
            group_names.push_back(binding->cons_cell.car->variable.id);
        }
    }

    // Evaluate and store bindings left-to-right (key difference from letrec)
    for (uint64_t i = 0; i < op->let_op.num_bindings; i++) {
        const eshkol_ast_t* binding = &op->let_op.bindings[i];

        if (binding->type != ESHKOL_CONS || !binding->cons_cell.car || !binding->cons_cell.cdr) {
            eshkol_error("letrec*: invalid binding structure");
            continue;
        }

        const eshkol_ast_t* var_ast = binding->cons_cell.car;
        std::string var_name = var_ast->variable.id;
        const eshkol_ast_t* val_ast = binding->cons_cell.cdr;

        bool is_lambda = val_ast && val_ast->type == ESHKOL_OP &&
                         val_ast->operation.op == ESHKOL_LAMBDA_OP;

        // Check for TCO on lambda bindings
        bool use_tco = false;
        if (is_lambda && is_tail_recursive_callback_) {
            use_tco = is_tail_recursive_callback_(&val_ast->operation, var_name.c_str(), callback_context_);
            if (use_tco) {
                eshkol_debug("TCO: Enabling tail call optimization for letrec* lambda %s", var_name.c_str());
                tco_context_.func_name = var_name;
                tco_context_.enabled = true;
                tco_context_.owner_function = nullptr;  // LE-23: claimed by the binding's lambda
                tco_context_.param_allocas.clear();
                tco_context_.param_names.clear();
            }
        }
        bool use_local_recursive_context = use_local_storage && is_lambda && !use_tco;
        if (use_local_recursive_context) {
            tco_context_.func_name = var_name;
            tco_context_.enabled = false;
            tco_context_.owner_function = nullptr;  // LE-23: claimed by the binding's lambda
            tco_context_.param_allocas.clear();
            tco_context_.param_names.clear();
            tco_context_.loop_header = nullptr;
        }

        // Evaluate value (can see ALL bindings, and VALUES of previous bindings)
        if (is_lambda) {
            pending_tail_siblings_ = group_names;
            pending_tail_self_ = var_name;
        }
        void* typed_ptr = codegen_typed_ast_callback_(val_ast, callback_context_);
        pending_tail_siblings_.clear();
        pending_tail_self_.clear();

        // Clear TCO context after lambda generation (only if we set it)
        if (use_tco) {
            tco_context_.enabled = false;
            tco_context_.func_name = "";
            tco_context_.owner_function = nullptr;  // LE-23
        } else if (use_local_recursive_context) {
            tco_context_ = saved_tco;
        }

        if (!typed_ptr) {
            eshkol_error("letrec*: failed to evaluate binding for '%s'", var_name.c_str());
            continue;
        }

        Value* tagged_val = static_cast<Value*>(typed_to_tagged_callback_(typed_ptr, callback_context_));

        // Store immediately (key for letrec* left-to-right semantics)
        Value* storage = binding_storage[i];
        auto storage_it = symbol_table_->find(var_name);
        if (storage_it != symbol_table_->end() && storage_it->second &&
            !isa<Function>(storage_it->second)) {
            storage = storage_it->second;
        }
        ctx_.builder().CreateStore(tagged_val, storage);
        eshkol_debug("letrec*: stored %s", var_name.c_str());

        // Register top-level/global lambda bindings immediately so subsequent
        // bindings can use them. Local letrec* closures must stay indirect
        // through their activation-local storage cell.
        if (!use_local_storage && is_lambda && last_generated_lambda_name_ && !last_generated_lambda_name_->empty()) {
            registerLambdaBinding(var_name, *last_generated_lambda_name_, assignment_converted[i]);
            eshkol_debug("letrec*: registered lambda binding %s -> %s", var_name.c_str(), last_generated_lambda_name_->c_str());
        }
    }

    // Clear exclusion set
    if (!use_local_storage && letrec_excluded_capture_names_) {
        for (const std::string& name : var_names) {
            letrec_excluded_capture_names_->erase(name);
        }
    }

    // Evaluate body
    Value* body_result = nullptr;
    if (codegen_ast_callback_) {
        body_result = static_cast<Value*>(codegen_ast_callback_(op->let_op.body, callback_context_));
    }

    // Preserve _func entries and GlobalVariable captures
    std::unordered_map<std::string, Value*> entries_to_preserve;
    for (auto& entry : *symbol_table_) {
        if (entry.first.length() > 5 &&
            entry.first.substr(entry.first.length() - 5) == "_func") {
            // NESTED DEFINE COLLISION FIX: Only preserve SCOPED _func keys.
            // Unscoped keys like "loop_func" would collide with other functions' same-named
            // nested helpers. Scoped keys have a "." (e.g., "outer_func.loop_func").
            if (entry.first.find('.') != std::string::npos) {
                entries_to_preserve[entry.first] = entry.second;
                if (global_symbol_table_) {
                    (*global_symbol_table_)[entry.first] = entry.second;
                }
            }
        }
        // CRITICAL: Do NOT preserve AllocaInst entries - those are let bindings
        // that should be discarded when the let scope ends.
        auto saved_it = saved_symbols.find(entry.first);
        if (saved_it != saved_symbols.end() && saved_it->second != entry.second) {
            if (entry.first.find("_capture_") == std::string::npos &&
                !isa<AllocaInst>(entry.second)) {
                entries_to_preserve[entry.first] = entry.second;
            }
        }
    }

    // Restore symbol table
    *symbol_table_ = saved_symbols;

    // Re-add preserved entries
    for (auto& entry : entries_to_preserve) {
        (*symbol_table_)[entry.first] = entry.second;
    }

    eshkol_debug("letrec*: completed, restored scope");

    // Restore outer TCO context (may have been corrupted by inner letrec)
    tco_context_ = saved_tco;

    return body_result ? body_result : ConstantInt::get(ctx_.int64Type(), 0);
}

/**
 * @brief Generate code for `(set! name value)`.
 *
 * Looks up the existing storage location for @p name via lookupVariable()
 * (local symbol table, then global symbol table, then module globals under
 * the mangled/public naming scheme) and errors if the variable is
 * undefined. Evaluates the new value expression through the typed-AST
 * callback, converts it to a tagged_value, and stores it into the existing
 * storage in place (mutation, not rebinding).
 *
 * @param op `set!` operation AST node (name + new-value expression).
 * @return The newly stored tagged value, or nullptr on error (missing name,
 *         undefined variable, or failed value evaluation/conversion).
 */
Value* BindingCodegen::set(const eshkol_operations_t* op) {
    if (!op) return nullptr;

    const char* var_name = op->set_op.name;
    if (!var_name) {
        eshkol_error("set!: missing variable name");
        return nullptr;
    }

    // Look up the variable
    Value* storage = lookupVariable(var_name);
    if (!storage) {
        eshkol_error("set!: undefined variable %s", var_name);
        return nullptr;
    }

    // Evaluate the new value
    if (!op->set_op.value) {
        eshkol_error("set!: missing value for %s", var_name);
        return nullptr;
    }

    void* typed_ptr = codegen_typed_ast_callback_(op->set_op.value, callback_context_);
    if (!typed_ptr) {
        eshkol_error("set!: failed to evaluate value for %s", var_name);
        return nullptr;
    }

    Value* tagged_val = static_cast<Value*>(typed_to_tagged_callback_(typed_ptr, callback_context_));
    if (!tagged_val) {
        eshkol_error("set!: failed to convert value for %s", var_name);
        return nullptr;
    }

    // Store the new value
    ctx_.builder().CreateStore(tagged_val, storage);

    eshkol_debug("set!: updated %s", var_name);

    return tagged_val;
}

/**
 * @brief Resolve a variable name to its LLVM storage location.
 *
 * Search order: local symbol table, then global symbol table, then module
 * globals. For the module-globals fallback, tries the mangled user-variable
 * storage name first (bindingStorageName() — `__repl_storage_*` under REPL
 * mode, otherwise `eshkol_g_*`) so a user variable can shadow a
 * runtime/libm function name without colliding with it (see ESH-0092/0103),
 * then falls back to the raw @p name, which backs library `provide` /
 * `:external` public bindings.
 *
 * @param name Scheme variable name to resolve.
 * @return The storage Value* (AllocaInst*, GlobalVariable*, or other
 *         symbol-table entry), or nullptr if the name is not bound anywhere.
 */
Value* BindingCodegen::lookupVariable(const std::string& name) {
    // Check local symbol table first
    if (symbol_table_) {
        auto it = symbol_table_->find(name);
        if (it != symbol_table_->end()) {
            return it->second;
        }
    }

    // Check global symbol table
    if (global_symbol_table_) {
        auto it = global_symbol_table_->find(name);
        if (it != global_symbol_table_->end()) {
            return it->second;
        }
    }

    // Check module globals. The user-variable LLVM symbol is deliberately
    // mangled (REPL: __repl_storage_*, otherwise: eshkol_g_*) so a user
    // variable can shadow a host/runtime function name without colliding
    // (ESH-0092/0103). Try the mangled name first, then fall back to the raw
    // name which backs library `provide` / `:external` public bindings.
    const std::string storage_name =
        bindingStorageName(name, isReplMode(repl_mode_), /*is_public=*/false);
    GlobalVariable* gv = ctx_.module().getNamedGlobal(storage_name);
    if (gv) {
        return gv;
    }

    if (storage_name != name) {
        gv = ctx_.module().getNamedGlobal(name);
        if (gv) {
            return gv;
        }
    }

    return nullptr;
}

/**
 * @brief Load the current tagged_value of a variable from its storage.
 *
 * Resolves @p name via lookupVariable() and, if found, emits a load of the
 * tagged_value type from that storage location.
 *
 * @param name Scheme variable name to load.
 * @return The loaded tagged value, or nullptr if @p name is not bound.
 */
Value* BindingCodegen::loadVariable(const std::string& name) {
    Value* storage = lookupVariable(name);
    if (!storage) return nullptr;

    // Load the tagged_value
    return ctx_.builder().CreateLoad(ctx_.taggedValueType(), storage, name + ".val");
}

} // namespace eshkol

#endif // ESHKOL_LLVM_BACKEND_ENABLED
