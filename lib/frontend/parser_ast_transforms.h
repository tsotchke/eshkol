/*
 * Copyright (C) tsotchke
 *
 * SPDX-License-Identifier: MIT
 *
 * Pure AST stamping, closure capture analysis, and internal-define->letrec*
 * desugaring helpers extracted from lib/frontend/parser.cpp.
 */

#ifndef ESHKOL_PARSER_AST_TRANSFORMS_H
#define ESHKOL_PARSER_AST_TRANSFORMS_H

#include <eshkol/eshkol.h>
#include <cstdint>
#include <set>
#include <string>
#include <vector>

namespace eshkol {
namespace parser_detail {

void stamp_missing_nodes(eshkol_ast_t* root,
                         uint32_t filename_id,
                         uint32_t fallback_line,
                         uint32_t fallback_column);

void collectDefinedVariables(const eshkol_ast_t* ast,
                             std::set<std::string>& defined_vars);

void collectBodyDefinedVariables(const eshkol_ast_t* body,
                                 std::set<std::string>& defined_vars);

void collectVariableReferences(const eshkol_ast_t* ast,
                               std::set<std::string>& refs);

eshkol_ast_t transformInternalDefinesToLetrec(
    const std::vector<eshkol_ast_t>& body_exprs,
    uint32_t filename_id);

std::vector<std::string> analyzeLambdaCaptures(
    const eshkol_ast_t* lambda_body,
    const std::vector<eshkol_ast_t>& params,
    const std::set<std::string>& parent_defined_vars);

} // namespace parser_detail
} // namespace eshkol

#endif // ESHKOL_PARSER_AST_TRANSFORMS_H
