#ifndef ESHKOL_TYPES_TYPE_CHECKER_INTERNAL_H
#define ESHKOL_TYPES_TYPE_CHECKER_INTERNAL_H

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

hott_type_expr_t* substituteTypeVars(
    const hott_type_expr_t* type_expr,
    const std::map<std::string, hott_type_expr_t*>& substitutions);
TypeCheckResult storeAndReturn(eshkol_ast_t* expr, TypeCheckResult result,
                               const TypeEnvironment* env = nullptr);
TypeCheckResult errorAt(const eshkol_ast_t* expr, const std::string& msg);
bool exprAssignsVar(const eshkol_ast_t* e, const std::string& var);

inline bool isArrowBody(const eshkol_ast_t* body, uint64_t count) {
    return body && count == 2 && body[0].type == ESHKOL_VAR && body[0].variable.id &&
           std::strcmp(body[0].variable.id, "=>") == 0;
}

} // namespace eshkol::hott

#endif // ESHKOL_TYPES_TYPE_CHECKER_INTERNAL_H
