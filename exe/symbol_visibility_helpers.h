/*
 * symbol_visibility_helpers.h — Module symbol visibility analysis, private
 * symbol mangling, and worklist-based AST reference renaming extracted from
 * exe/eshkol-run.cpp.
 *
 * Copyright (C) tsotchke
 * SPDX-License-Identifier: MIT
 */
#ifndef ESHKOL_FRONTEND_SYMBOL_VISIBILITY_HELPERS_H
#define ESHKOL_FRONTEND_SYMBOL_VISIBILITY_HELPERS_H

#include <eshkol/eshkol.h>
#include <eshkol/frontend/ast_strings.h>
#include <eshkol/frontend/module_graph.h>
#include <eshkol/logger.h>
#include <eshkol/module_visibility.h>

#include <cstdint>
#include <map>
#include <set>
#include <string>
#include <vector>

// ===== SYMBOL VISIBILITY HELPERS =====

// Collect exported symbols from provide declarations in ASTs
static std::set<std::string> collect_module_exports(const std::vector<eshkol_ast_t>& asts) {
    std::set<std::string> exports;
    for (const auto& ast : asts) {
        if (ast.type == ESHKOL_OP && ast.operation.op == ESHKOL_PROVIDE_OP) {
            for (uint64_t i = 0; i < ast.operation.provide_op.num_exports; i++) {
                exports.insert(ast.operation.provide_op.export_names[i]);
            }
        }
    }
    return exports;
}

// Collect all defined symbols from ASTs
static std::set<std::string> collect_defined_symbols(const std::vector<eshkol_ast_t>& asts) {
    std::set<std::string> defined;
    for (const auto& ast : asts) {
        if (ast.type == ESHKOL_OP && ast.operation.op == ESHKOL_DEFINE_OP) {
            if (ast.operation.define_op.name) {
                defined.insert(ast.operation.define_op.name);
            }
        }
    }
    return defined;
}

static void register_r7rs_import_bindings(const eshkol_ast_t& require_ast,
                                          uint64_t module_index,
                                          const std::set<std::string>& exports) {
    const auto& require_op = require_ast.operation.require_op;
    if (module_index >= require_op.num_modules) return;
    std::set<std::string> excepts;
    if (require_op.import_except_names &&
        require_op.num_import_except_names &&
        require_op.import_except_names[module_index]) {
        for (uint64_t i = 0; i < require_op.num_import_except_names[module_index]; i++) {
            const char* name = require_op.import_except_names[module_index][i];
            if (name) {
                excepts.insert(name);
            }
        }
    }

    std::set<std::string> selected;
    if (require_op.import_only_names && require_op.num_import_only_names &&
        require_op.import_only_names[module_index]) {
        for (uint64_t i = 0; i < require_op.num_import_only_names[module_index]; ++i) {
            const char* name = require_op.import_only_names[module_index][i];
            if (name && exports.count(name)) selected.insert(name);
        }
    } else {
        selected = exports;
    }
    const std::string prefix = require_op.import_prefixes &&
        require_op.import_prefixes[module_index]
        ? require_op.import_prefixes[module_index] : std::string();
    for (const auto& exported : selected) {
        if (excepts.count(exported) > 0) continue;
        std::string imported = exported;
        if (require_op.import_rename_from && require_op.import_rename_to &&
            require_op.num_import_renames && require_op.import_rename_from[module_index]) {
            for (uint64_t i = 0; i < require_op.num_import_renames[module_index]; ++i) {
                if (require_op.import_rename_from[module_index][i] &&
                    std::string(require_op.import_rename_from[module_index][i]) == exported) {
                    imported = require_op.import_rename_to[module_index][i];
                    break;
                }
            }
        }
        const std::string alias = prefix + imported;
        if (alias != exported) g_import_bindings[alias] = exported;
    }
}

/**
 * @brief Resolves the module entries of one lowered `import`/`require` against
 *        the current compilation unit's own libraries, before any filesystem search.
 *
 * R7RS-small 5.6.1 makes a `define-library` form define its library for the
 * forms that follow it, so an `(import (my lib))` whose library was written
 * above it in this same unit must not be looked for on disk. Every entry the
 * frontend library registry already knows is dropped from @p require_ast in
 * place — the surviving entries are compacted to the front and `num_modules`
 * shrinks — leaving only the modules that really do have to come from a file.
 * A require whose entries were all satisfied this way ends up with zero
 * modules and loads nothing.
 *
 * Because the unit's library bodies are spliced into the top level of the same
 * program, importing one needs no code: the bindings are already there. The
 * only thing an import can still owe is its `prefix` aliases, which are
 * appended to @p aliases so the caller can place them at the import's own
 * position — after the definitions they name.
 *
 * @param require_ast An `ESHKOL_REQUIRE_OP` node, mutated in place.
 * @param aliases Receives `(define <prefix><name> <name>)` forms for any
 *   prefix import of a same-unit library.
 * @return The number of module entries left for the filesystem/precompiled path.
 */
static uint64_t resolve_unit_libraries_in_require(eshkol_ast_t& require_ast)
{
    auto& require_op = require_ast.operation.require_op;
    uint64_t kept = 0;

    for (uint64_t i = 0; i < require_op.num_modules; i++) {
        const char* raw_name = require_op.module_names[i];
        const std::set<std::string>* unit_exports =
            raw_name && !eshkol_stdlib_module_path(raw_name)
                ? eshkol::library_registry::exports(raw_name) : nullptr;

        if (unit_exports) {
            // Record the surface so a later duplicate import of the same
            // library sees the same exports a file-backed module would.
            g_symbol_table.registerModuleExports(raw_name, *unit_exports);
            register_r7rs_import_bindings(require_ast, i, *unit_exports);
            continue;
        }

        if (kept != i) {
            require_op.module_names[kept] = require_op.module_names[i];
            if (require_op.import_prefixes) {
                require_op.import_prefixes[kept] = require_op.import_prefixes[i];
            }
            if (require_op.import_except_names) {
                require_op.import_except_names[kept] = require_op.import_except_names[i];
            }
            if (require_op.num_import_except_names) {
                require_op.num_import_except_names[kept] = require_op.num_import_except_names[i];
            }
        }
        kept++;
    }

    require_op.num_modules = kept;
    return kept;
}

/**
 * @brief Registers this compilation unit's libraries and resolves its imports
 *        against them, for one top-level form.
 *
 * Walks @p form, descending through sequences because a lowered
 * `define-library` is a sequence whose own `import` clause must be resolved
 * against the libraries established before it. Registration and resolution
 * happen in the order the forms were written, which is what makes a library
 * usable below its definition and unusable above it.
 */
static void resolve_unit_libraries_in_form(eshkol_ast_t& form)
{
    if (form.type != ESHKOL_OP) return;

    if (form.operation.op == ESHKOL_SEQUENCE_OP) {
        for (uint64_t i = 0; i < form.operation.sequence_op.num_expressions; i++) {
            resolve_unit_libraries_in_form(form.operation.sequence_op.expressions[i]);
        }
        return;
    }
    if (form.operation.op == ESHKOL_PROVIDE_OP) {
        eshkol::library_registry::define(form);
        return;
    }
    if (form.operation.op == ESHKOL_REQUIRE_OP) {
        resolve_unit_libraries_in_require(form);
    }
}

// Forward declaration for recursive reference updating
static void update_ast_references(eshkol_ast_t* ast,
                                  const std::map<std::string, std::string>& rename_map);

// Renaming carries a SCOPED rename map at each level (a binder shadows the
// names below it), so this walk stays recursive while the readers do not.  It
// therefore states its own budget: it consults the shared pass-depth budget
// and the native stack headroom at every level and reports an ordinary
// diagnostic instead of descending further.  Reading, and quoted data, have no
// depth limit at all (inc/eshkol/core/reader_limits.h).
static size_t g_update_ast_references_depth = 0;
static bool   g_update_ast_references_reported = false;

static bool update_ast_references_within_budget() {
    const size_t budget = eshkol_reader_max_pass_depth();
    const bool over_budget = (budget != 0 && g_update_ast_references_depth >= budget);
    if (!over_budget && eshkol_stack_headroom_ok()) return true;
    if (!g_update_ast_references_reported) {
        g_update_ast_references_reported = true;
        char message[320];
        eshkol_reader_depth_message("renaming references in a form",
                                    budget != 0 ? budget : g_update_ast_references_depth,
                                    message, sizeof(message));
        eshkol_error("%s", message);
    }
    return false;
}

namespace {
struct UpdateAstReferencesDepth {
    UpdateAstReferencesDepth() { ++g_update_ast_references_depth; }
    ~UpdateAstReferencesDepth() { --g_update_ast_references_depth; }
};
}  // namespace

// One node's worth of reference updating.  Children that inherit the SAME
// rename map are handed to the caller's worklist rather than descended into,
// so a chain of calls, a sequence or a quoted datum -- which is where nesting
// actually gets deep -- costs one worklist entry per level and no native stack
// at all.  Only a child that needs a SCOPED map (a definition's body, a
// lambda's body, a let's bindings and body: a binder shadows the names below
// it) is descended into, and that nesting is lexical.
static void update_ast_references_node(eshkol_ast_t* ast,
                                       const std::map<std::string, std::string>& rename_map,
                                       std::vector<eshkol_ast_t*>& pending) {

    switch (ast->type) {
        case ESHKOL_VAR: {
            if (ast->variable.id) {
                auto it = rename_map.find(ast->variable.id);
                if (it != rename_map.end()) {
                    ast->variable.id = eshkol_ast_string_copy(it->second);
                }
            }
            break;
        }

        case ESHKOL_OP: {
            switch (ast->operation.op) {
                case ESHKOL_CALL_OP:
                case ESHKOL_COND_OP:  // cond uses call_op structure
                case ESHKOL_IF_OP:    // if uses call_op structure
                    if (ast->operation.call_op.func) {
                        pending.push_back(ast->operation.call_op.func);
                    }
                    for (uint64_t i = 0; i < ast->operation.call_op.num_vars; i++) {
                        pending.push_back(&ast->operation.call_op.variables[i]);
                    }
                    break;

                case ESHKOL_AND_OP:
                case ESHKOL_OR_OP:
                    // NOTE: AND_OP/OR_OP use sequence_op structure, NOT call_op!
                    for (uint64_t i = 0; i < ast->operation.sequence_op.num_expressions; i++) {
                        pending.push_back(&ast->operation.sequence_op.expressions[i]);
                    }
                    break;

                case ESHKOL_DEFINE_OP: {
                    // Don't rename the definition name itself - that's handled separately
                    // But do update references in the body
                    const auto& def = ast->operation.define_op;
                    auto scoped_renames = rename_map;
                    if (def.is_function) {
                        for (uint64_t i = 0; def.parameters && i < def.num_params; i++) {
                            if (def.parameters[i].type == ESHKOL_VAR &&
                                def.parameters[i].variable.id) {
                                scoped_renames.erase(def.parameters[i].variable.id);
                            }
                        }
                        if (def.is_variadic && def.rest_param) {
                            scoped_renames.erase(def.rest_param);
                        }
                    }
                    update_ast_references(def.value, scoped_renames);
                    break;
                }

                case ESHKOL_LAMBDA_OP: {
                    const auto& lambda = ast->operation.lambda_op;
                    auto scoped_renames = rename_map;
                    for (uint64_t i = 0; lambda.parameters && i < lambda.num_params; i++) {
                        if (lambda.parameters[i].type == ESHKOL_VAR &&
                            lambda.parameters[i].variable.id) {
                            scoped_renames.erase(lambda.parameters[i].variable.id);
                        }
                    }
                    if (lambda.is_variadic && lambda.rest_param) {
                        scoped_renames.erase(lambda.rest_param);
                    }
                    update_ast_references(lambda.body, scoped_renames);
                    break;
                }

                case ESHKOL_LET_OP:
                case ESHKOL_LET_STAR_OP:
                case ESHKOL_LETREC_OP:
                case ESHKOL_LETREC_STAR_OP: {  // R7RS letrec* - used for internal defines
                    const auto& let = ast->operation.let_op;
                    auto body_renames = rename_map;
                    auto erase_binding_name = [](auto& scoped, const eshkol_ast_t& binding) {
                        if (binding.type == ESHKOL_CONS && binding.cons_cell.car &&
                            binding.cons_cell.car->type == ESHKOL_VAR &&
                            binding.cons_cell.car->variable.id) {
                            scoped.erase(binding.cons_cell.car->variable.id);
                        }
                    };
                    const bool recursive = ast->operation.op == ESHKOL_LETREC_OP ||
                                           ast->operation.op == ESHKOL_LETREC_STAR_OP;
                    const bool sequential = ast->operation.op == ESHKOL_LET_STAR_OP;

                    if (recursive) {
                        for (uint64_t i = 0; i < let.num_bindings; ++i) {
                            erase_binding_name(body_renames, let.bindings[i]);
                        }
                        for (uint64_t i = 0; i < let.num_bindings; ++i) {
                            eshkol_ast_t* binding = &let.bindings[i];
                            if (binding->type == ESHKOL_CONS && binding->cons_cell.cdr) {
                                update_ast_references(binding->cons_cell.cdr, body_renames);
                            } else {
                                update_ast_references(binding, body_renames);
                            }
                        }
                    } else if (sequential) {
                        auto initializer_renames = rename_map;
                        for (uint64_t i = 0; i < let.num_bindings; ++i) {
                            eshkol_ast_t* binding = &let.bindings[i];
                            if (binding->type == ESHKOL_CONS && binding->cons_cell.cdr) {
                                update_ast_references(binding->cons_cell.cdr,
                                                      initializer_renames);
                            } else {
                                update_ast_references(binding, initializer_renames);
                            }
                            erase_binding_name(initializer_renames, *binding);
                        }
                        body_renames = std::move(initializer_renames);
                    } else {
                        // Ordinary and named LET initializers are outside the new scope.
                        for (uint64_t i = 0; i < let.num_bindings; ++i) {
                            eshkol_ast_t* binding = &let.bindings[i];
                            if (binding->type == ESHKOL_CONS && binding->cons_cell.cdr) {
                                pending.push_back(binding->cons_cell.cdr);
                            } else {
                                pending.push_back(binding);
                            }
                            erase_binding_name(body_renames, *binding);
                        }
                    }
                    if (let.name) body_renames.erase(let.name);
                    if (let.body) update_ast_references(let.body, body_renames);
                    break;
                }

                case ESHKOL_SEQUENCE_OP:
                    for (uint64_t i = 0; i < ast->operation.sequence_op.num_expressions; i++) {
                        pending.push_back(&ast->operation.sequence_op.expressions[i]);
                    }
                    break;

                case ESHKOL_SET_OP:
                    // Update the target variable name
                    if (ast->operation.set_op.name) {
                        auto it = rename_map.find(ast->operation.set_op.name);
                        if (it != rename_map.end()) {
                            ast->operation.set_op.name = eshkol_ast_string_copy(it->second);
                        }
                    }
                    pending.push_back(ast->operation.set_op.value);
                    break;

                // Calculus operations - function + point (or expression)
                case ESHKOL_GRADIENT_OP:
                    if (ast->operation.gradient_op.function) {
                        pending.push_back(ast->operation.gradient_op.function);
                    }
                    if (ast->operation.gradient_op.point) {
                        pending.push_back(ast->operation.gradient_op.point);
                    }
                    break;

                case ESHKOL_DERIVATIVE_OP:
                    if (ast->operation.derivative_op.function) {
                        pending.push_back(ast->operation.derivative_op.function);
                    }
                    if (ast->operation.derivative_op.point) {
                        pending.push_back(ast->operation.derivative_op.point);
                    }
                    break;

                case ESHKOL_DIRECTIONAL_DERIV_OP:
                    if (ast->operation.directional_deriv_op.function) {
                        pending.push_back(ast->operation.directional_deriv_op.function);
                    }
                    if (ast->operation.directional_deriv_op.point) {
                        pending.push_back(ast->operation.directional_deriv_op.point);
                    }
                    if (ast->operation.directional_deriv_op.direction) {
                        pending.push_back(ast->operation.directional_deriv_op.direction);
                    }
                    break;

                case ESHKOL_JACOBIAN_OP:
                    if (ast->operation.jacobian_op.function) {
                        pending.push_back(ast->operation.jacobian_op.function);
                    }
                    if (ast->operation.jacobian_op.point) {
                        pending.push_back(ast->operation.jacobian_op.point);
                    }
                    break;

                case ESHKOL_HESSIAN_OP:
                    if (ast->operation.hessian_op.function) {
                        pending.push_back(ast->operation.hessian_op.function);
                    }
                    if (ast->operation.hessian_op.point) {
                        pending.push_back(ast->operation.hessian_op.point);
                    }
                    break;

                case ESHKOL_DIVERGENCE_OP:
                    if (ast->operation.divergence_op.function) {
                        pending.push_back(ast->operation.divergence_op.function);
                    }
                    if (ast->operation.divergence_op.point) {
                        pending.push_back(ast->operation.divergence_op.point);
                    }
                    break;

                case ESHKOL_CURL_OP:
                    if (ast->operation.curl_op.function) {
                        pending.push_back(ast->operation.curl_op.function);
                    }
                    if (ast->operation.curl_op.point) {
                        pending.push_back(ast->operation.curl_op.point);
                    }
                    break;

                case ESHKOL_LAPLACIAN_OP:
                    if (ast->operation.laplacian_op.function) {
                        pending.push_back(ast->operation.laplacian_op.function);
                    }
                    if (ast->operation.laplacian_op.point) {
                        pending.push_back(ast->operation.laplacian_op.point);
                    }
                    break;

                case ESHKOL_DIFF_OP:
                    if (ast->operation.diff_op.expression) {
                        pending.push_back(ast->operation.diff_op.expression);
                    }
                    break;

                // call_op structure operations (same as CALL_OP handler)
                case ESHKOL_WHEN_OP:
                case ESHKOL_UNLESS_OP:
                case ESHKOL_DO_OP:
                case ESHKOL_CASE_OP:
                case ESHKOL_QUASIQUOTE_OP:
                case ESHKOL_UNQUOTE_OP:
                case ESHKOL_UNQUOTE_SPLICING_OP:
                    if (ast->operation.call_op.func) {
                        pending.push_back(ast->operation.call_op.func);
                    }
                    for (uint64_t i = 0; i < ast->operation.call_op.num_vars; i++) {
                        pending.push_back(&ast->operation.call_op.variables[i]);
                    }
                    break;

                case ESHKOL_QUOTE_OP:
                    // Quoted symbols are data and must retain their spelling.
                    break;

                // Control flow operations
                case ESHKOL_DYNAMIC_WIND_OP:
                    if (ast->operation.dynamic_wind_op.before) {
                        pending.push_back(ast->operation.dynamic_wind_op.before);
                    }
                    if (ast->operation.dynamic_wind_op.thunk) {
                        pending.push_back(ast->operation.dynamic_wind_op.thunk);
                    }
                    if (ast->operation.dynamic_wind_op.after) {
                        pending.push_back(ast->operation.dynamic_wind_op.after);
                    }
                    break;

                case ESHKOL_CALL_CC_OP:
                    if (ast->operation.call_cc_op.proc) {
                        pending.push_back(ast->operation.call_cc_op.proc);
                    }
                    break;

                case ESHKOL_GUARD_OP: {
                    for (uint64_t i = 0; i < ast->operation.guard_op.num_body_exprs; i++) {
                        pending.push_back(&ast->operation.guard_op.body[i]);
                    }
                    for (uint64_t i = 0; i < ast->operation.guard_op.num_clauses; i++) {
                        pending.push_back(&ast->operation.guard_op.clauses[i]);
                    }
                    break;
                }

                case ESHKOL_RAISE_OP:
                    if (ast->operation.raise_op.exception) {
                        pending.push_back(ast->operation.raise_op.exception);
                    }
                    break;

                case ESHKOL_VALUES_OP:
                    for (uint64_t i = 0; i < ast->operation.values_op.num_values; i++) {
                        pending.push_back(&ast->operation.values_op.expressions[i]);
                    }
                    break;

                case ESHKOL_CALL_WITH_VALUES_OP:
                    if (ast->operation.call_with_values_op.producer) {
                        pending.push_back(ast->operation.call_with_values_op.producer);
                    }
                    if (ast->operation.call_with_values_op.consumer) {
                        pending.push_back(ast->operation.call_with_values_op.consumer);
                    }
                    break;

                case ESHKOL_MATCH_OP: {
                    if (ast->operation.match_op.expr) {
                        pending.push_back(ast->operation.match_op.expr);
                    }
                    for (uint64_t i = 0; i < ast->operation.match_op.num_clauses; i++) {
                        if (ast->operation.match_op.clauses[i].guard) {
                            pending.push_back(ast->operation.match_op.clauses[i].guard);
                        }
                        if (ast->operation.match_op.clauses[i].body) {
                            pending.push_back(ast->operation.match_op.clauses[i].body);
                        }
                    }
                    break;
                }

                // Memory management operations - FIXED: with_region_op.body is an array
                case ESHKOL_WITH_REGION_OP:
                    for (uint64_t i = 0; i < ast->operation.with_region_op.num_body_exprs; i++) {
                        pending.push_back(&ast->operation.with_region_op.body[i]);
                    }
                    break;

                case ESHKOL_OWNED_OP:
                    pending.push_back(ast->operation.owned_op.value);
                    break;

                case ESHKOL_MOVE_OP:
                    pending.push_back(ast->operation.move_op.value);
                    break;

                // FIXED: borrow_op.body is an array
                case ESHKOL_BORROW_OP:
                    if (ast->operation.borrow_op.value) {
                        pending.push_back(ast->operation.borrow_op.value);
                    }
                    for (uint64_t i = 0; i < ast->operation.borrow_op.num_body_exprs; i++) {
                        pending.push_back(&ast->operation.borrow_op.body[i]);
                    }
                    break;

                case ESHKOL_SHARED_OP:
                    pending.push_back(ast->operation.shared_op.value);
                    break;

                case ESHKOL_WEAK_REF_OP:
                    pending.push_back(ast->operation.weak_ref_op.value);
                    break;

                // Logic/consciousness operations use call_op structure
                case ESHKOL_UNIFY_OP:
                case ESHKOL_MAKE_SUBST_OP:
                case ESHKOL_WALK_OP:
                case ESHKOL_MAKE_FACT_OP:
                case ESHKOL_MAKE_KB_OP:
                case ESHKOL_KB_ASSERT_OP:
                case ESHKOL_KB_QUERY_OP:
                case ESHKOL_LOGIC_VAR_PRED_OP:
                case ESHKOL_SUBSTITUTION_PRED_OP:
                case ESHKOL_KB_PRED_OP:
                case ESHKOL_FACT_PRED_OP:
                case ESHKOL_FACTOR_GRAPH_PRED_OP:
                case ESHKOL_WORKSPACE_PRED_OP:
                case ESHKOL_MAKE_FACTOR_GRAPH_OP:
                case ESHKOL_FG_ADD_FACTOR_OP:
                case ESHKOL_FG_INFER_OP:
                case ESHKOL_FG_UPDATE_CPT_OP:
                case ESHKOL_FREE_ENERGY_OP:
                case ESHKOL_EXPECTED_FREE_ENERGY_OP:
                case ESHKOL_MAKE_WORKSPACE_OP:
                case ESHKOL_WS_REGISTER_OP:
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
                    // Consciousness-engine ops use call_op semantics — they
                    // codegen as direct function calls with the same arg
                    // shape as ESHKOL_CALL_OP.
                    for (uint64_t i = 0; i < ast->operation.call_op.num_vars; i++) {
                        pending.push_back(&ast->operation.call_op.variables[i]);
                    }
                    break;

                case ESHKOL_EXTERN_OP:
                    // ESHKOL_EXTERN_OP uses `extern_op` in the union (name /
                    // real_name / return_type / parameters / num_params),
                    // NOT `call_op`. Reading call_op.num_vars here dereferenced
                    // extern_op.return_type (a char*) as a uint64_t length and
                    // walked off into uninitialised memory — SIGSEGV in every
                    // private-extern-bearing module under process_requires +
                    // rename_private_symbols.
                    for (uint64_t i = 0; i < ast->operation.extern_op.num_params; i++) {
                        pending.push_back(&ast->operation.extern_op.parameters[i]);
                    }
                    break;

                default:
                    eshkol_debug("update_ast_references: unhandled op type %d", ast->operation.op);
                    break;
            }
            break;
        }

        case ESHKOL_CONS:
            // Traverse cons cells
            if (ast->cons_cell.car) {
                pending.push_back(ast->cons_cell.car);
            }
            if (ast->cons_cell.cdr) {
                pending.push_back(ast->cons_cell.cdr);
            }
            break;

        default:


            // Literals, etc. - no update needed
            break;
    }
}

// Update references throughout an AST.  Same-scope children are drained from
// an explicit worklist; scoped children re-enter here with their own map, and
// that lexical nesting is what the budget above governs.
static void update_ast_references(eshkol_ast_t* ast,
                                  const std::map<std::string, std::string>& rename_map) {
    if (!ast) return;
    if (!update_ast_references_within_budget()) return;
    UpdateAstReferencesDepth depth_level;
    std::vector<eshkol_ast_t*> pending;
    pending.push_back(ast);
    while (!pending.empty()) {
        eshkol_ast_t* node = pending.back();
        pending.pop_back();
        if (node) update_ast_references_node(node, rename_map, pending);
    }
}

// Rename private (non-exported) symbols in module ASTs
static void rename_private_symbols(std::vector<eshkol_ast_t>& asts,
                                   const std::string& module_name,
                                   const std::set<std::string>& exports,
                                   bool debug_mode) {
    // Build rename map: private_name -> mangled_name
    std::map<std::string, std::string> rename_map;

    for (auto& ast : asts) {
        if (ast.type == ESHKOL_OP && ast.operation.op == ESHKOL_DEFINE_OP) {
            if (ast.operation.define_op.name) {
                std::string name = ast.operation.define_op.name;
                // Only rename if not exported
                if (exports.count(name) == 0) {
                    std::string mangled = ModuleSymbolTable::getPrivateName(module_name, name);
                    rename_map[name] = mangled;

                    if (debug_mode) {
                        eshkol_debug("  Renaming private symbol '%s' -> '%s'",
                                    name.c_str(), mangled.c_str());
                    }
                }
            }
        }
    }

    if (rename_map.empty()) {
        return;  // No private symbols to rename
    }

    // Apply renames: first rename definitions, then update all references
    for (auto& ast : asts) {
        if (ast.type == ESHKOL_OP && ast.operation.op == ESHKOL_DEFINE_OP) {
            if (ast.operation.define_op.name) {
                auto it = rename_map.find(ast.operation.define_op.name);
                if (it != rename_map.end()) {
                    ast.operation.define_op.name = eshkol_ast_string_copy(it->second);
                }
            }
        }
        // Update all references in this AST
        update_ast_references(&ast, rename_map);
    }
}

// ===== END SYMBOL VISIBILITY HELPERS =====

#endif  // ESHKOL_FRONTEND_SYMBOL_VISIBILITY_HELPERS_H
