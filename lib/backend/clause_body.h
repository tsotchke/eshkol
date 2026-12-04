#ifndef ESHKOL_BACKEND_CLAUSE_BODY_H
#define ESHKOL_BACKEND_CLAUSE_BODY_H

#include <eshkol/eshkol.h>
#include <cstring>

namespace eshkol {

/* A cond or case => body evaluates its receiver before applying it to the
 * selected value. Only the application itself can inherit tail position. */
inline const eshkol_ast_t* arrowClauseReceiver(const eshkol_ast_t* body) {
    if (!body || body->type != ESHKOL_OP || body->operation.op != ESHKOL_CALL_OP)
        return nullptr;
    const auto& call = body->operation.call_op;
    if (call.num_vars != 2 || !call.variables) return nullptr;
    const auto& marker = call.variables[0];
    return marker.type == ESHKOL_VAR && marker.variable.id &&
           std::strcmp(marker.variable.id, "=>") == 0 ? &call.variables[1] : nullptr;
}

}  // namespace eshkol
#endif
