/*
 * hir_elaborator.cpp — Surface AST -> ADR-0004 Typed HIR elaborator.
 *
 * Elaborates Eshkol AST forms into Typed HIR while tracking unified FlowEnv
 * transitions, region containment, explicit Drop/Close/Promote/Cast evidence,
 * and populating the NodeId -> TypedExprSideEntry table.
 *
 * Copyright (C) tsotchke
 * SPDX-License-Identifier: MIT
 */

#include <eshkol/hir/hir.h>

#include <cstring>

namespace eshkol::hir {

namespace {

bool is_io_builtin(const std::string& name) {
    return name == "display" || name == "newline" || name == "write" ||
           name == "print" || name == "read-line" || name == "open-input-file" ||
           name == "open-output-file";
}

bool is_close_builtin(const std::string& name) {
    return name == "close-port" || name == "close-input-port" ||
           name == "close-output-port" || name == "socket-close" ||
           name == "tcp-close" || name == "tls-close";
}

bool is_ad_op(eshkol_op_t op) {
    return op == ESHKOL_DIFF_OP || op == ESHKOL_DERIVATIVE_OP ||
           op == ESHKOL_GRADIENT_OP || op == ESHKOL_JACOBIAN_OP ||
           op == ESHKOL_HESSIAN_OP || op == ESHKOL_DIVERGENCE_OP ||
           op == ESHKOL_CURL_OP || op == ESHKOL_LAPLACIAN_OP ||
           op == ESHKOL_DIRECTIONAL_DERIV_OP;
}

}  // namespace

void HirElaborator::push_lexical_scope() {
    lexical_scopes_.emplace_back();
}

PlaceId HirElaborator::lookup_name(const std::string& name) const {
    for (auto it = lexical_scopes_.rbegin(); it != lexical_scopes_.rend(); ++it) {
        auto found = it->find(name);
        if (found != it->end()) return found->second;
    }
    return kInvalidPlace;
}

void HirElaborator::pop_lexical_scope(HirModule& mod,
                                      FlowEnv& env,
                                      uint32_t scope_depth,
                                      NodeId exit_site,
                                      std::vector<HirNodeId>& cleanup_nodes) {
    const std::vector<PlaceId> live = env.live_places_at_depth(scope_depth);
    for (PlaceId pid : live) {
        const PlaceEntry* entry = env.lookup(pid);
        if (!entry) continue;
        if (entry->mode == UsageMode::Affine) {
            if (env.drop_place(pid, exit_site, mod.diagnostics())) {
                HirNodeId drop_id = mod.alloc_node(HirKind::Drop, exit_site);
                HirNode* dn = mod.node(drop_id);
                dn->place = pid;
                dn->type = mod.types().unit_type();
                dn->region = entry->region;
                dn->evidence.push_back({EvidenceKind::DropGlue, entry->type,
                                        mod.types().unit_type(), pid, entry->region, false});
                cleanup_nodes.push_back(drop_id);
            }
        } else if (entry->mode == UsageMode::Linear) {
            mod.diagnostics().push_back({exit_site, pid,
                                         "strict-linear binding '" + entry->name +
                                             "' was not consumed before scope exit"});
        }
    }
    env.pop_scope(scope_depth);
    if (!lexical_scopes_.empty()) {
        lexical_scopes_.pop_back();
    }
}

HirModule HirElaborator::elaborate(const std::vector<eshkol_ast_t>& forms) {
    HirModule mod;
    FlowEnv env;
    lexical_scopes_.clear();
    push_lexical_scope();

    for (const auto& form : forms) {
        HirNodeId root = elaborate_expr(mod, &form, env, kGlobalRegion, 0);
        if (root != kInvalidHirNode) {
            mod.roots().push_back(root);
        }
    }
    std::vector<HirNodeId> top_cleanups;
    pop_lexical_scope(mod, env, 0, ESHKOL_NODE_ID_NONE, top_cleanups);
    for (HirNodeId cid : top_cleanups) {
        mod.roots().push_back(cid);
    }
    return mod;
}

HirNodeId HirElaborator::elaborate_expr(HirModule& mod,
                                        const eshkol_ast_t* ast,
                                        FlowEnv& env,
                                        RegionVar current_region,
                                        uint32_t scope_depth) {
    if (!ast) {
        HirNodeId id = mod.alloc_node(HirKind::Unit);
        mod.node(id)->type = mod.types().unit_type();
        return id;
    }

    const NodeId src = ast->node_id;
    HirNodeId result = kInvalidHirNode;

    switch (ast->type) {
        case ESHKOL_INT64:
        case ESHKOL_INT32:
        case ESHKOL_INT16:
        case ESHKOL_INT8:
        case ESHKOL_UINT64:
        case ESHKOL_UINT32:
        case ESHKOL_UINT16:
        case ESHKOL_UINT8: {
            result = mod.alloc_node(HirKind::LiteralInt, src);
            HirNode* n = mod.node(result);
            n->type = mod.types().int64_type();
            n->region = current_region;
            n->int_val = (ast->type == ESHKOL_INT64) ? ast->int64_val : static_cast<int64_t>(ast->int32_val);
            break;
        }
        case ESHKOL_DOUBLE: {
            result = mod.alloc_node(HirKind::LiteralFloat, src);
            HirNode* n = mod.node(result);
            n->type = mod.types().f64_type();
            n->region = current_region;
            n->float_val = ast->double_val;
            break;
        }
        case ESHKOL_BOOL: {
            result = mod.alloc_node(HirKind::LiteralBool, src);
            HirNode* n = mod.node(result);
            n->type = mod.types().bool_type();
            n->region = current_region;
            n->bool_val = ast->int8_val != 0;
            break;
        }
        case ESHKOL_STRING: {
            result = mod.alloc_node(HirKind::LiteralString, src);
            HirNode* n = mod.node(result);
            n->type = mod.types().string_type();
            n->region = current_region;
            if (ast->str_val.ptr) n->text.assign(ast->str_val.ptr, ast->str_val.size);
            break;
        }
        case ESHKOL_VAR: {
            result = mod.alloc_node(HirKind::Var, src);
            HirNode* n = mod.node(result);
            n->region = current_region;
            if (ast->variable.id) n->text = ast->variable.id;
            PlaceId pid = lookup_name(n->text);
            n->place = pid;
            if (const PlaceEntry* pe = env.lookup(pid)) {
                n->type = pe->type;
                n->mode = pe->mode;
                n->region = pe->region;
                if (pe->state == PlaceState::Moved || pe->state == PlaceState::Closed ||
                    pe->state == PlaceState::Dropped) {
                    mod.diagnostics().push_back({src, pid,
                                                 "use of consumed binding '" + pe->name + "'"});
                }
            } else {
                n->type = mod.types().dyn_type();
            }
            break;
        }
        case ESHKOL_OP: {
            const auto& op = ast->operation;
            if (op.op == ESHKOL_TENSOR_OP) {
                result = mod.alloc_node(HirKind::Call, src);
                std::vector<HirNodeId> elems;
                elems.reserve(op.tensor_op.total_elements);
                uint32_t eff = EFFECT_PURE;
                for (uint64_t i = 0; i < op.tensor_op.total_elements; ++i) {
                    HirNodeId eid = elaborate_expr(mod, &op.tensor_op.elements[i], env, current_region, scope_depth);
                    elems.push_back(eid);
                    if (const HirNode* en = mod.node(eid)) eff |= en->effects;
                }
                HirNode* n = mod.node(result);
                n->text = "vector";
                n->type = mod.types().dyn_type();
                n->effects = eff;
                n->region = current_region;
                n->children = std::move(elems);
                break;
            }
            if (op.op == ESHKOL_DEFINE_OP) {
                const std::string name = op.define_op.name ? op.define_op.name : "";
                PlaceId pid = mod.fresh_place();
                /* Pre-bind for recursion */
                env.bind(pid, name, mod.types().dyn_type(), UsageMode::Unrestricted,
                         current_region, scope_depth, src);
                lexical_scopes_.back()[name] = pid;

                HirNodeId init = kInvalidHirNode;
                if (op.define_op.is_function) {
                    init = mod.alloc_node(HirKind::Lambda, src);
                    push_lexical_scope();
                    const uint32_t fn_depth = scope_depth + 1u;
                    std::vector<HirBinding> params;
                    for (uint64_t i = 0; i < op.define_op.num_params; ++i) {
                        const char* pname = (op.define_op.parameters &&
                                             op.define_op.parameters[i].type == ESHKOL_VAR &&
                                             op.define_op.parameters[i].variable.id)
                                                ? op.define_op.parameters[i].variable.id
                                                : "_";
                        PlaceId ppid = mod.fresh_place();
                        env.bind(ppid, pname, mod.types().int64_type(), UsageMode::Unrestricted,
                                 current_region, fn_depth, op.define_op.parameters[i].node_id);
                        lexical_scopes_.back()[pname] = ppid;
                        params.push_back({ppid, pname, mod.types().int64_type(),
                                          UsageMode::Unrestricted, kInvalidHirNode});
                    }
                    HirNodeId body = elaborate_expr(mod, op.define_op.value, env, current_region, fn_depth);
                    std::vector<HirNodeId> cleanups;
                    pop_lexical_scope(mod, env, fn_depth, src, cleanups);
                    HirNode* ln = mod.node(init);
                    ln->text = name;
                    ln->bindings = std::move(params);
                    ln->type = mod.types().dyn_type();
                    ln->effects = mod.node(body) ? mod.node(body)->effects : EFFECT_PURE;
                    ln->region = current_region;
                    ln->children.push_back(body);
                    for (HirNodeId cid : cleanups) ln->children.push_back(cid);
                } else {
                    init = elaborate_expr(mod, op.define_op.value, env, current_region, scope_depth);
                }

                result = mod.alloc_node(HirKind::Define, src);
                const HirNode* init_n = mod.node(init);
                const HirTypeId init_ty = init_n ? init_n->type : mod.types().dyn_type();
                const UsageMode init_mode = init_n ? init_n->mode : UsageMode::Unrestricted;
                env.bind(pid, name, init_ty, init_mode, current_region, scope_depth, src);
                HirNode* n = mod.node(result);
                n->place = pid;
                n->text = name;
                n->type = mod.types().unit_type();
                n->effects = init_n ? init_n->effects : EFFECT_PURE;
                n->children.push_back(init);
                break;
            }
            if (op.op == ESHKOL_LAMBDA_OP) {
                result = mod.alloc_node(HirKind::Lambda, src);
                push_lexical_scope();
                const uint32_t fn_depth = scope_depth + 1u;
                std::vector<HirBinding> params;
                for (uint64_t i = 0; i < op.lambda_op.num_params; ++i) {
                    const char* pname = (op.lambda_op.parameters &&
                                         op.lambda_op.parameters[i].type == ESHKOL_VAR &&
                                         op.lambda_op.parameters[i].variable.id)
                                            ? op.lambda_op.parameters[i].variable.id
                                            : "_";
                    PlaceId ppid = mod.fresh_place();
                    env.bind(ppid, pname, mod.types().int64_type(), UsageMode::Unrestricted,
                             current_region, fn_depth, op.lambda_op.parameters[i].node_id);
                    lexical_scopes_.back()[pname] = ppid;
                    params.push_back({ppid, pname, mod.types().int64_type(),
                                      UsageMode::Unrestricted, kInvalidHirNode});
                }
                HirNodeId body = elaborate_expr(mod, op.lambda_op.body, env, current_region, fn_depth);
                std::vector<HirNodeId> cleanups;
                pop_lexical_scope(mod, env, fn_depth, src, cleanups);
                HirNode* ln = mod.node(result);
                ln->bindings = std::move(params);
                ln->type = mod.types().dyn_type();
                ln->effects = mod.node(body) ? mod.node(body)->effects : EFFECT_PURE;
                ln->region = current_region;
                ln->children.push_back(body);
                for (HirNodeId cid : cleanups) ln->children.push_back(cid);
                break;
            }
            if (op.op == ESHKOL_SET_OP) {
                const std::string name = op.set_op.name ? op.set_op.name : "";
                HirNodeId val = elaborate_expr(mod, op.set_op.value, env, current_region, scope_depth);
                result = mod.alloc_node(HirKind::Set, src);
                HirNode* n = mod.node(result);
                n->text = name;
                n->place = lookup_name(name);
                n->type = mod.types().unit_type();
                n->effects = (mod.node(val) ? mod.node(val)->effects : EFFECT_PURE) | EFFECT_STATE;
                n->region = current_region;
                n->children.push_back(val);
                env.add_effect(EFFECT_STATE);
                break;
            }
            if (op.op == ESHKOL_LET_OP && op.let_op.name && op.let_op.name[0] != '\0') {
                /* Named let: (let loop ((x init) ...) body) ->
                 *   (begin (define (loop x ...) body) (loop init ...)) */
                const std::string lname = op.let_op.name;
                std::vector<std::string> pnames;
                std::vector<HirNodeId> init_args;
                uint32_t eff = EFFECT_PURE;
                for (uint64_t i = 0; i < op.let_op.num_bindings; ++i) {
                    const eshkol_ast_t* b = &op.let_op.bindings[i];
                    std::string bname = "_";
                    const eshkol_ast_t* bval = nullptr;
                    if (b->type == ESHKOL_CONS) {
                        if (b->cons_cell.car && b->cons_cell.car->type == ESHKOL_VAR &&
                            b->cons_cell.car->variable.id) {
                            bname = b->cons_cell.car->variable.id;
                        }
                        bval = b->cons_cell.cdr;
                    } else if (b->type == ESHKOL_VAR) {
                        if (b->variable.id) bname = b->variable.id;
                        bval = b->variable.data;
                    }
                    pnames.push_back(bname);
                    HirNodeId iv = elaborate_expr(mod, bval, env, current_region, scope_depth);
                    if (const HirNode* in = mod.node(iv)) eff |= in->effects;
                    init_args.push_back(iv);
                }

                push_lexical_scope();
                const uint32_t fn_depth = scope_depth + 1u;
                PlaceId fn_pid = mod.fresh_place();
                env.bind(fn_pid, lname, mod.types().dyn_type(), UsageMode::Unrestricted,
                         current_region, fn_depth, src);
                lexical_scopes_.back()[lname] = fn_pid;

                std::vector<HirBinding> params;
                for (size_t i = 0; i < pnames.size(); ++i) {
                    PlaceId ppid = mod.fresh_place();
                    env.bind(ppid, pnames[i], mod.types().int64_type(), UsageMode::Unrestricted,
                             current_region, fn_depth, src);
                    lexical_scopes_.back()[pnames[i]] = ppid;
                    params.push_back({ppid, pnames[i], mod.types().int64_type(),
                                      UsageMode::Unrestricted, kInvalidHirNode});
                }
                HirNodeId body = elaborate_expr(mod, op.let_op.body, env, current_region, fn_depth);
                const HirTypeId body_ty = mod.node(body) ? mod.node(body)->type : mod.types().dyn_type();
                const uint32_t body_eff = mod.node(body) ? mod.node(body)->effects : EFFECT_PURE;
                std::vector<HirNodeId> cleanups;
                pop_lexical_scope(mod, env, fn_depth, src, cleanups);

                HirNodeId lam_id = mod.alloc_node(HirKind::Lambda, src);
                {
                    HirNode* ln = mod.node(lam_id);
                    ln->text = lname;
                    ln->bindings = std::move(params);
                    ln->type = mod.types().dyn_type();
                    ln->effects = body_eff;
                    ln->region = current_region;
                    ln->children.push_back(body);
                    for (HirNodeId cid : cleanups) ln->children.push_back(cid);
                }
                HirNodeId def_id = mod.alloc_node(HirKind::Define, src);
                {
                    HirNode* dn = mod.node(def_id);
                    dn->place = fn_pid;
                    dn->text = lname;
                    dn->type = mod.types().unit_type();
                    dn->effects = body_eff;
                    dn->region = current_region;
                    dn->children.push_back(lam_id);
                }
                HirNodeId call_id = mod.alloc_node(HirKind::Call, src);
                {
                    HirNode* cn = mod.node(call_id);
                    cn->text = lname;
                    cn->type = body_ty;
                    cn->effects = eff | body_eff;
                    cn->region = current_region;
                    cn->children = std::move(init_args);
                }
                result = mod.alloc_node(HirKind::Seq, src);
                {
                    HirNode* sn = mod.node(result);
                    sn->type = body_ty;
                    sn->effects = eff | body_eff;
                    sn->region = current_region;
                    sn->children = {def_id, call_id};
                }
                break;
            }
            if (op.op == ESHKOL_LET_OP || op.op == ESHKOL_LET_STAR_OP ||
                op.op == ESHKOL_LETREC_OP || op.op == ESHKOL_LETREC_STAR_OP) {
                result = mod.alloc_node(HirKind::Let, src);
                push_lexical_scope();
                const uint32_t inner_depth = scope_depth + 1u;
                std::vector<HirBinding> binds;
                uint32_t eff = EFFECT_PURE;
                const bool is_rec = (op.op == ESHKOL_LETREC_OP || op.op == ESHKOL_LETREC_STAR_OP);
                std::vector<PlaceId> pre_places;
                if (is_rec) {
                    pre_places.reserve(op.let_op.num_bindings);
                    for (uint64_t i = 0; i < op.let_op.num_bindings; ++i) {
                        const eshkol_ast_t* b = &op.let_op.bindings[i];
                        std::string bname;
                        if (b->type == ESHKOL_CONS && b->cons_cell.car &&
                            b->cons_cell.car->type == ESHKOL_VAR && b->cons_cell.car->variable.id) {
                            bname = b->cons_cell.car->variable.id;
                        } else if (b->type == ESHKOL_VAR && b->variable.id) {
                            bname = b->variable.id;
                        }
                        PlaceId pid = mod.fresh_place();
                        env.bind(pid, bname, mod.types().dyn_type(), UsageMode::Unrestricted,
                                 current_region, inner_depth, b->node_id);
                        lexical_scopes_.back()[bname] = pid;
                        pre_places.push_back(pid);
                    }
                }
                for (uint64_t i = 0; i < op.let_op.num_bindings; ++i) {
                    const eshkol_ast_t* b = &op.let_op.bindings[i];
                    std::string bname;
                    const eshkol_ast_t* bval = nullptr;
                    if (b->type == ESHKOL_CONS) {
                        if (b->cons_cell.car && b->cons_cell.car->type == ESHKOL_VAR &&
                            b->cons_cell.car->variable.id) {
                            bname = b->cons_cell.car->variable.id;
                        }
                        bval = b->cons_cell.cdr;
                    } else if (b->type == ESHKOL_VAR) {
                        if (b->variable.id) bname = b->variable.id;
                        bval = b->variable.data;
                    }
                    HirNodeId init = elaborate_expr(mod, bval, env, current_region,
                                                    (op.op == ESHKOL_LET_STAR_OP || is_rec) ? inner_depth : scope_depth);
                    const HirNode* in = mod.node(init);
                    const HirTypeId ty = in ? in->type : mod.types().dyn_type();
                    const UsageMode um = in ? in->mode : UsageMode::Unrestricted;
                    eff |= in ? in->effects : EFFECT_PURE;
                    PlaceId pid = is_rec ? pre_places[i] : mod.fresh_place();
                    env.bind(pid, bname, ty, um, current_region, inner_depth, b->node_id);
                    lexical_scopes_.back()[bname] = pid;
                    binds.push_back({pid, bname, ty, um, init});
                }
                HirNodeId body = elaborate_expr(mod, op.let_op.body, env, current_region, inner_depth);
                const HirNode* bn = mod.node(body);
                eff |= bn ? bn->effects : EFFECT_PURE;
                std::vector<HirNodeId> cleanups;
                pop_lexical_scope(mod, env, inner_depth, src, cleanups);

                HirNode* n = mod.node(result);
                n->bindings = std::move(binds);
                n->type = bn ? bn->type : mod.types().unit_type();
                n->effects = eff;
                n->region = current_region;
                n->children.push_back(body);
                for (HirNodeId cid : cleanups) n->children.push_back(cid);
                break;
            }
            if (op.op == ESHKOL_IF_OP && (op.call_op.num_vars == 2 || op.call_op.num_vars == 3)) {
                HirNodeId cond = elaborate_expr(mod, &op.call_op.variables[0], env, current_region, scope_depth);
                FlowEnv env_then = env;
                FlowEnv env_else = env;
                HirNodeId t_br = elaborate_expr(mod, &op.call_op.variables[1], env_then, current_region, scope_depth);
                HirNodeId e_br = (op.call_op.num_vars == 3)
                                     ? elaborate_expr(mod, &op.call_op.variables[2], env_else, current_region, scope_depth)
                                     : mod.alloc_node(HirKind::Unit, src);
                if (op.call_op.num_vars == 2) {
                    mod.node(e_br)->type = mod.types().unit_type();
                    mod.node(e_br)->region = current_region;
                }
                env = FlowEnv::join(env_then, env_else, src, mod.diagnostics());

                result = mod.alloc_node(HirKind::If, src);
                HirNode* n = mod.node(result);
                const HirNode* cn = mod.node(cond);
                const HirNode* tn = mod.node(t_br);
                const HirNode* en = mod.node(e_br);
                n->type = (tn && en && tn->type == en->type) ? tn->type : mod.types().dyn_type();
                n->effects = (cn ? cn->effects : 0u) | (tn ? tn->effects : 0u) | (en ? en->effects : 0u);
                n->region = current_region;
                n->children = {cond, t_br, e_br};
                break;
            }
            if (op.op == ESHKOL_COND_OP) {
                /* Desugar (cond (t1 e1...) (t2 e2...) (else en...)) left-to-right so
                 * each clause's FlowEnv is isolated from sibling branches, then fold
                 * right-to-left into nested If nodes and join branch FlowEnvs. */
                auto emit_clause_body = [&](const eshkol_ast_t* clause, FlowEnv& b_env) -> HirNodeId {
                    const uint64_t nb = clause->operation.call_op.num_vars;
                    if (nb == 0) {
                        HirNodeId u = mod.alloc_node(HirKind::Unit, clause->node_id);
                        mod.node(u)->type = mod.types().unit_type();
                        mod.node(u)->region = current_region;
                        return u;
                    }
                    if (nb == 1) {
                        return elaborate_expr(mod, &clause->operation.call_op.variables[0], b_env, current_region, scope_depth);
                    }
                    HirNodeId seq = mod.alloc_node(HirKind::Seq, clause->node_id);
                    HirTypeId last_ty = mod.types().unit_type();
                    uint32_t eff = EFFECT_PURE;
                    std::vector<HirNodeId> chs;
                    for (uint64_t k = 0; k < nb; ++k) {
                        HirNodeId c = elaborate_expr(mod, &clause->operation.call_op.variables[k], b_env, current_region, scope_depth);
                        if (const HirNode* cn = mod.node(c)) { last_ty = cn->type; eff |= cn->effects; }
                        chs.push_back(c);
                    }
                    HirNode* sn = mod.node(seq);
                    sn->type = last_ty;
                    sn->effects = eff;
                    sn->region = current_region;
                    sn->children = std::move(chs);
                    return seq;
                };
                struct CondArm {
                    uint32_t src_id;
                    HirNodeId cond;
                    HirNodeId body;
                    FlowEnv env_after;
                };
                std::vector<CondArm> arms;
                FlowEnv cur_env = env;
                HirNodeId acc = mod.alloc_node(HirKind::Unit, src);
                mod.node(acc)->type = mod.types().unit_type();
                mod.node(acc)->region = current_region;
                FlowEnv acc_env = cur_env;
                bool has_else = false;
                for (uint64_t i = 0; i < op.call_op.num_vars; ++i) {
                    const eshkol_ast_t* clause = &op.call_op.variables[i];
                    if (clause->type != ESHKOL_OP || clause->operation.op != ESHKOL_CALL_OP) continue;
                    const eshkol_ast_t* test = clause->operation.call_op.func;
                    if (test && test->type == ESHKOL_VAR && test->variable.id &&
                        std::strcmp(test->variable.id, "else") == 0) {
                        acc_env = cur_env;
                        acc = emit_clause_body(clause, acc_env);
                        has_else = true;
                        break;
                    }
                    HirNodeId cond = elaborate_expr(mod, test, cur_env, current_region, scope_depth);
                    FlowEnv env_then = cur_env;
                    HirNodeId t_br = emit_clause_body(clause, env_then);
                    arms.push_back({clause->node_id, cond, t_br, std::move(env_then)});
                }
                if (!has_else) acc_env = cur_env;
                for (int64_t i = static_cast<int64_t>(arms.size()) - 1; i >= 0; --i) {
                    const auto& arm = arms[static_cast<size_t>(i)];
                    acc_env = FlowEnv::join(arm.env_after, acc_env, arm.src_id, mod.diagnostics());
                    HirNodeId if_id = mod.alloc_node(HirKind::If, arm.src_id);
                    HirNode* n = mod.node(if_id);
                    const HirNode* cn = mod.node(arm.cond);
                    const HirNode* tn = mod.node(arm.body);
                    const HirNode* en = mod.node(acc);
                    n->type = (tn && en && tn->type == en->type) ? tn->type : mod.types().dyn_type();
                    n->effects = (cn ? cn->effects : 0u) | (tn ? tn->effects : 0u) | (en ? en->effects : 0u);
                    n->region = current_region;
                    n->children = {arm.cond, arm.body, acc};
                    acc = if_id;
                }
                env = std::move(acc_env);
                result = acc;
                break;
            }
            if (op.op == ESHKOL_AND_OP || op.op == ESHKOL_OR_OP) {
                const bool is_and = (op.op == ESHKOL_AND_OP);
                const uint64_t nexpr = op.sequence_op.num_expressions;
                if (nexpr == 0) {
                    result = mod.alloc_node(HirKind::LiteralBool, src);
                    mod.node(result)->type = mod.types().bool_type();
                    mod.node(result)->region = current_region;
                    mod.node(result)->bool_val = is_and;
                    break;
                }
                HirNodeId acc = elaborate_expr(mod, &op.sequence_op.expressions[nexpr - 1], env, current_region, scope_depth);
                for (int64_t i = static_cast<int64_t>(nexpr) - 2; i >= 0; --i) {
                    HirNodeId lhs = elaborate_expr(mod, &op.sequence_op.expressions[i], env, current_region, scope_depth);
                    HirNodeId sc = mod.alloc_node(HirKind::LiteralBool, src);
                    mod.node(sc)->type = mod.types().bool_type();
                    mod.node(sc)->region = current_region;
                    mod.node(sc)->bool_val = !is_and;
                    HirNodeId if_id = mod.alloc_node(HirKind::If, src);
                    HirNode* n = mod.node(if_id);
                    n->type = mod.types().bool_type();
                    n->region = current_region;
                    const HirNode* ln = mod.node(lhs);
                    const HirNode* an = mod.node(acc);
                    n->effects = (ln ? ln->effects : 0u) | (an ? an->effects : 0u);
                    n->children = is_and ? std::vector<HirNodeId>{lhs, acc, sc}
                                         : std::vector<HirNodeId>{lhs, sc, acc};
                    acc = if_id;
                }
                result = acc;
                break;
            }
            if ((op.op == ESHKOL_WHEN_OP || op.op == ESHKOL_UNLESS_OP) && op.call_op.num_vars >= 2) {
                HirNodeId cond = elaborate_expr(mod, &op.call_op.variables[0], env, current_region, scope_depth);
                HirNodeId body = kInvalidHirNode;
                if (op.call_op.num_vars == 2) {
                    body = elaborate_expr(mod, &op.call_op.variables[1], env, current_region, scope_depth);
                } else {
                    body = mod.alloc_node(HirKind::Seq, src);
                    HirTypeId last_ty = mod.types().unit_type();
                    uint32_t eff = EFFECT_PURE;
                    std::vector<HirNodeId> chs;
                    for (uint64_t i = 1; i < op.call_op.num_vars; ++i) {
                        HirNodeId c = elaborate_expr(mod, &op.call_op.variables[i], env, current_region, scope_depth);
                        if (const HirNode* cn = mod.node(c)) { last_ty = cn->type; eff |= cn->effects; }
                        chs.push_back(c);
                    }
                    mod.node(body)->type = last_ty;
                    mod.node(body)->effects = eff;
                    mod.node(body)->region = current_region;
                    mod.node(body)->children = std::move(chs);
                }
                HirNodeId u = mod.alloc_node(HirKind::Unit, src);
                mod.node(u)->type = mod.types().unit_type();
                mod.node(u)->region = current_region;
                result = mod.alloc_node(HirKind::If, src);
                HirNode* n = mod.node(result);
                n->type = mod.types().unit_type();
                n->region = current_region;
                const HirNode* cn = mod.node(cond);
                const HirNode* bn = mod.node(body);
                n->effects = (cn ? cn->effects : 0u) | (bn ? bn->effects : 0u);
                n->children = (op.op == ESHKOL_WHEN_OP) ? std::vector<HirNodeId>{cond, body, u}
                                                        : std::vector<HirNodeId>{cond, u, body};
                break;
            }
            if (op.op == ESHKOL_CASE_OP && op.call_op.func) {
                /* (case key ((d1 d2 ...) body...) ... (else body...)) ->
                 *   (let ((__case_key key)) (if (or (= __case_key d1) ...) body ...)) */
                HirNodeId key_init = elaborate_expr(mod, op.call_op.func, env, current_region, scope_depth);
                const HirTypeId key_ty = mod.node(key_init) ? mod.node(key_init)->type : mod.types().dyn_type();
                uint32_t eff = mod.node(key_init) ? mod.node(key_init)->effects : EFFECT_PURE;

                push_lexical_scope();
                const uint32_t let_depth = scope_depth + 1u;
                PlaceId kpid = mod.fresh_place();
                env.bind(kpid, "__case_key", key_ty, UsageMode::Unrestricted, current_region, let_depth, src);
                lexical_scopes_.back()["__case_key"] = kpid;

                auto emit_call_seq = [&](const eshkol_ast_t* seq_ast, FlowEnv& b_env) -> HirNodeId {
                    if (!seq_ast || seq_ast->type != ESHKOL_OP ||
                        seq_ast->operation.op != ESHKOL_CALL_OP ||
                        seq_ast->operation.call_op.num_vars == 0) {
                        HirNodeId u = mod.alloc_node(HirKind::Unit, src);
                        mod.node(u)->type = mod.types().unit_type();
                        mod.node(u)->region = current_region;
                        return u;
                    }
                    const uint64_t nb = seq_ast->operation.call_op.num_vars;
                    if (nb == 1) {
                        return elaborate_expr(mod, &seq_ast->operation.call_op.variables[0],
                                              b_env, current_region, let_depth);
                    }
                    HirNodeId seq = mod.alloc_node(HirKind::Seq, src);
                    HirTypeId last_ty = mod.types().unit_type();
                    uint32_t seff = EFFECT_PURE;
                    std::vector<HirNodeId> chs;
                    for (uint64_t k = 0; k < nb; ++k) {
                        HirNodeId c = elaborate_expr(mod, &seq_ast->operation.call_op.variables[k],
                                                     b_env, current_region, let_depth);
                        if (const HirNode* cn = mod.node(c)) { last_ty = cn->type; seff |= cn->effects; }
                        chs.push_back(c);
                    }
                    HirNode* sn = mod.node(seq);
                    sn->type = last_ty;
                    sn->effects = seff;
                    sn->region = current_region;
                    sn->children = std::move(chs);
                    return seq;
                };

                HirNodeId acc = mod.alloc_node(HirKind::Unit, src);
                mod.node(acc)->type = mod.types().unit_type();
                mod.node(acc)->region = current_region;

                for (int64_t i = static_cast<int64_t>(op.call_op.num_vars) - 1; i >= 0; --i) {
                    const eshkol_ast_t* cl = &op.call_op.variables[i];
                    if (cl->type != ESHKOL_CONS || !cl->cons_cell.car) continue;
                    const eshkol_ast_t* datums = cl->cons_cell.car;
                    const eshkol_ast_t* body_ast = cl->cons_cell.cdr;
                    if (datums->type == ESHKOL_VAR && datums->variable.id &&
                        std::strcmp(datums->variable.id, "else") == 0) {
                        acc = emit_call_seq(body_ast, env);
                    } else if (datums->type == ESHKOL_OP &&
                               datums->operation.op == ESHKOL_CALL_OP &&
                               datums->operation.call_op.num_vars > 0) {
                        /* Build OR-chain of (= __case_key datum_j) */
                        HirNodeId cond = kInvalidHirNode;
                        for (int64_t j = static_cast<int64_t>(datums->operation.call_op.num_vars) - 1; j >= 0; --j) {
                            HirNodeId kref = mod.alloc_node(HirKind::Var, src);
                            mod.node(kref)->place = kpid;
                            mod.node(kref)->text = "__case_key";
                            mod.node(kref)->type = key_ty;
                            mod.node(kref)->region = current_region;

                            const eshkol_ast_t* datum_ast = &datums->operation.call_op.variables[j];
                            if (datum_ast->type == ESHKOL_OP &&
                                datum_ast->operation.op == ESHKOL_QUOTE_OP &&
                                datum_ast->operation.call_op.num_vars == 1 &&
                                datum_ast->operation.call_op.variables) {
                                datum_ast = &datum_ast->operation.call_op.variables[0];
                            }
                            HirNodeId dval = elaborate_expr(mod, datum_ast,
                                                            env, current_region, let_depth);
                            HirNodeId eq_call = mod.alloc_node(HirKind::Call, src);
                            mod.node(eq_call)->text = "=";
                            mod.node(eq_call)->type = mod.types().bool_type();
                            mod.node(eq_call)->region = current_region;
                            mod.node(eq_call)->children = {kref, dval};

                            if (cond == kInvalidHirNode) {
                                cond = eq_call;
                            } else {
                                HirNodeId lit_t = mod.alloc_node(HirKind::LiteralBool, src);
                                mod.node(lit_t)->type = mod.types().bool_type();
                                mod.node(lit_t)->region = current_region;
                                mod.node(lit_t)->bool_val = true;
                                HirNodeId or_if = mod.alloc_node(HirKind::If, src);
                                mod.node(or_if)->type = mod.types().bool_type();
                                mod.node(or_if)->region = current_region;
                                mod.node(or_if)->children = {eq_call, lit_t, cond};
                                cond = or_if;
                            }
                        }
                        FlowEnv env_then = env;
                        HirNodeId t_br = emit_call_seq(body_ast, env_then);
                        HirNodeId if_id = mod.alloc_node(HirKind::If, src);
                        HirNode* n = mod.node(if_id);
                        const HirNode* tn = mod.node(t_br);
                        const HirNode* en = mod.node(acc);
                        n->type = (tn && en && tn->type == en->type) ? tn->type : mod.types().dyn_type();
                        n->effects = (tn ? tn->effects : 0u) | (en ? en->effects : 0u);
                        n->region = current_region;
                        n->children = {cond, t_br, acc};
                        acc = if_id;
                    }
                }

                std::vector<HirNodeId> cleanups;
                pop_lexical_scope(mod, env, let_depth, src, cleanups);

                result = mod.alloc_node(HirKind::Let, src);
                HirNode* ln = mod.node(result);
                ln->bindings.push_back({kpid, "__case_key", key_ty, UsageMode::Unrestricted, key_init});
                ln->type = mod.node(acc) ? mod.node(acc)->type : mod.types().dyn_type();
                ln->effects = eff | (mod.node(acc) ? mod.node(acc)->effects : 0u);
                ln->region = current_region;
                ln->children.push_back(acc);
                for (HirNodeId cid : cleanups) ln->children.push_back(cid);
                break;
            }
            if (op.op == ESHKOL_DO_OP && op.call_op.func &&
                op.call_op.func->type == ESHKOL_CONS &&
                op.call_op.func->cons_cell.car &&
                op.call_op.func->cons_cell.cdr &&
                op.call_op.func->cons_cell.cdr->type == ESHKOL_CONS) {
                /* (do ((v init step) ...) (test result ...) body ...) ->
                 *   (begin (define (__do_loop_N v ...)
                 *            (if test (begin result ...) (begin body ... (__do_loop_N step ...))))
                 *          (__do_loop_N init ...)) */
                static uint64_t do_counter = 0;
                const std::string lname = "__hir_do_loop_" + std::to_string(++do_counter);
                const eshkol_ast_t* blist = op.call_op.func->cons_cell.car;
                const eshkol_ast_t* tclause = op.call_op.func->cons_cell.cdr;
                const eshkol_ast_t* test_ast = tclause->cons_cell.car;
                const eshkol_ast_t* res_list = tclause->cons_cell.cdr;

                std::vector<std::string> pnames;
                std::vector<HirNodeId> init_args;
                std::vector<const eshkol_ast_t*> step_asts;
                uint32_t eff = EFFECT_PURE;
                if (blist->type == ESHKOL_OP && blist->operation.op == ESHKOL_CALL_OP) {
                    for (uint64_t i = 0; i < blist->operation.call_op.num_vars; ++i) {
                        const eshkol_ast_t* b = &blist->operation.call_op.variables[i];
                        std::string vname = "_";
                        const eshkol_ast_t* init_a = nullptr;
                        const eshkol_ast_t* step_a = nullptr;
                        if (b->type == ESHKOL_CONS) {
                            if (b->cons_cell.car && b->cons_cell.car->type == ESHKOL_VAR &&
                                b->cons_cell.car->variable.id) {
                                vname = b->cons_cell.car->variable.id;
                            }
                            if (b->cons_cell.cdr && b->cons_cell.cdr->type == ESHKOL_CONS) {
                                init_a = b->cons_cell.cdr->cons_cell.car;
                                step_a = b->cons_cell.cdr->cons_cell.cdr;
                            }
                        }
                        pnames.push_back(vname);
                        HirNodeId iv = elaborate_expr(mod, init_a, env, current_region, scope_depth);
                        if (const HirNode* in = mod.node(iv)) eff |= in->effects;
                        init_args.push_back(iv);
                        step_asts.push_back(step_a);
                    }
                }

                push_lexical_scope();
                const uint32_t fn_depth = scope_depth + 1u;
                PlaceId lpid = mod.fresh_place();
                env.bind(lpid, lname, mod.types().dyn_type(), UsageMode::Unrestricted,
                         current_region, scope_depth, src);
                lexical_scopes_.back()[lname] = lpid;

                std::vector<HirBinding> params;
                for (size_t i = 0; i < pnames.size(); ++i) {
                    PlaceId ppid = mod.fresh_place();
                    HirTypeId pty = mod.node(init_args[i]) ? mod.node(init_args[i])->type : mod.types().int64_type();
                    env.bind(ppid, pnames[i], pty, UsageMode::Unrestricted, current_region, fn_depth, src);
                    lexical_scopes_.back()[pnames[i]] = ppid;
                    params.push_back({ppid, pnames[i], pty, UsageMode::Unrestricted, kInvalidHirNode});
                }

                HirNodeId test_id = elaborate_expr(mod, test_ast, env, current_region, fn_depth);
                FlowEnv env_then = env;
                FlowEnv env_else = env;
                /* Then branch: result expressions */
                HirNodeId then_id = kInvalidHirNode;
                if (res_list && res_list->type == ESHKOL_OP &&
                    res_list->operation.op == ESHKOL_CALL_OP &&
                    res_list->operation.call_op.num_vars > 0) {
                    const uint64_t nr = res_list->operation.call_op.num_vars;
                    if (nr == 1) {
                        then_id = elaborate_expr(mod, &res_list->operation.call_op.variables[0],
                                                 env_then, current_region, fn_depth);
                    } else {
                        then_id = mod.alloc_node(HirKind::Seq, src);
                        HirTypeId lty = mod.types().unit_type();
                        uint32_t reff = EFFECT_PURE;
                        std::vector<HirNodeId> rchs;
                        for (uint64_t k = 0; k < nr; ++k) {
                            HirNodeId c = elaborate_expr(mod, &res_list->operation.call_op.variables[k],
                                                         env_then, current_region, fn_depth);
                            if (const HirNode* cn = mod.node(c)) { lty = cn->type; reff |= cn->effects; }
                            rchs.push_back(c);
                        }
                        mod.node(then_id)->type = lty;
                        mod.node(then_id)->effects = reff;
                        mod.node(then_id)->region = current_region;
                        mod.node(then_id)->children = std::move(rchs);
                    }
                } else {
                    then_id = mod.alloc_node(HirKind::Unit, src);
                    mod.node(then_id)->type = mod.types().unit_type();
                    mod.node(then_id)->region = current_region;
                }

                /* Else branch: body expressions + recursive call with step expressions */
                std::vector<HirNodeId> else_chs;
                uint32_t eeff = EFFECT_PURE;
                for (uint64_t k = 0; k < op.call_op.num_vars; ++k) {
                    HirNodeId b = elaborate_expr(mod, &op.call_op.variables[k],
                                                 env_else, current_region, fn_depth);
                    if (const HirNode* bn = mod.node(b)) eeff |= bn->effects;
                    else_chs.push_back(b);
                }
                std::vector<HirNodeId> rec_args;
                for (const eshkol_ast_t* sa : step_asts) {
                    HirNodeId sv = elaborate_expr(mod, sa, env_else, current_region, fn_depth);
                    if (const HirNode* sn = mod.node(sv)) eeff |= sn->effects;
                    rec_args.push_back(sv);
                }
                env = std::move(env_then);
                HirNodeId rec_call = mod.alloc_node(HirKind::Call, src);
                mod.node(rec_call)->text = lname;
                mod.node(rec_call)->type = mod.node(then_id) ? mod.node(then_id)->type : mod.types().dyn_type();
                mod.node(rec_call)->effects = eeff;
                mod.node(rec_call)->region = current_region;
                mod.node(rec_call)->children = std::move(rec_args);

                HirNodeId else_id = rec_call;
                if (!else_chs.empty()) {
                    else_chs.push_back(rec_call);
                    else_id = mod.alloc_node(HirKind::Seq, src);
                    mod.node(else_id)->type = mod.node(rec_call)->type;
                    mod.node(else_id)->effects = eeff;
                    mod.node(else_id)->region = current_region;
                    mod.node(else_id)->children = std::move(else_chs);
                }

                HirNodeId body = mod.alloc_node(HirKind::If, src);
                const HirTypeId body_ty = mod.node(then_id) ? mod.node(then_id)->type : mod.types().dyn_type();
                const uint32_t body_eff = (mod.node(test_id) ? mod.node(test_id)->effects : 0u) |
                                          (mod.node(then_id) ? mod.node(then_id)->effects : 0u) | eeff;
                mod.node(body)->type = body_ty;
                mod.node(body)->effects = body_eff;
                mod.node(body)->region = current_region;
                mod.node(body)->children = {test_id, then_id, else_id};

                std::vector<HirNodeId> cleanups;
                pop_lexical_scope(mod, env, fn_depth, src, cleanups);

                HirNodeId lam = mod.alloc_node(HirKind::Lambda, src);
                {
                    HirNode* ln = mod.node(lam);
                    ln->text = lname;
                    ln->bindings = std::move(params);
                    ln->type = mod.types().dyn_type();
                    ln->effects = body_eff;
                    ln->region = current_region;
                    ln->children.push_back(body);
                    for (HirNodeId cid : cleanups) ln->children.push_back(cid);
                }

                HirNodeId def = mod.alloc_node(HirKind::Define, src);
                {
                    HirNode* dn = mod.node(def);
                    dn->place = lpid;
                    dn->text = lname;
                    dn->type = mod.types().unit_type();
                    dn->effects = body_eff;
                    dn->region = current_region;
                    dn->children.push_back(lam);
                }

                HirNodeId call = mod.alloc_node(HirKind::Call, src);
                {
                    HirNode* cn = mod.node(call);
                    cn->text = lname;
                    cn->type = body_ty;
                    cn->effects = eff | body_eff;
                    cn->region = current_region;
                    cn->children = std::move(init_args);
                }

                result = mod.alloc_node(HirKind::Seq, src);
                {
                    HirNode* sn = mod.node(result);
                    sn->type = body_ty;
                    sn->effects = eff | body_eff;
                    sn->region = current_region;
                    sn->children = {def, call};
                }
                break;
            }
            if (op.op == ESHKOL_SEQUENCE_OP) {
                result = mod.alloc_node(HirKind::Seq, src);
                HirTypeId last_ty = mod.types().unit_type();
                uint32_t eff = EFFECT_PURE;
                std::vector<HirNodeId> seq_children;
                for (uint64_t i = 0; i < op.sequence_op.num_expressions; ++i) {
                    HirNodeId ch = elaborate_expr(mod, &op.sequence_op.expressions[i], env, current_region, scope_depth);
                    if (const HirNode* cn = mod.node(ch)) {
                        last_ty = cn->type;
                        eff |= cn->effects;
                    }
                    seq_children.push_back(ch);
                }
                HirNode* n = mod.node(result);
                n->type = last_ty;
                n->effects = eff;
                n->region = current_region;
                n->children = std::move(seq_children);
                break;
            }
            if (op.op == ESHKOL_OWNED_OP) {
                HirNodeId inner = elaborate_expr(mod, op.owned_op.value, env, current_region, scope_depth);
                result = mod.alloc_node(HirKind::Owned, src);
                HirNode* n = mod.node(result);
                const HirNode* in = mod.node(inner);
                n->type = in ? in->type : mod.types().dyn_type();
                n->mode = UsageMode::Affine;
                n->region = current_region;
                n->effects = (in ? in->effects : EFFECT_PURE) | EFFECT_ALLOC;
                n->children.push_back(inner);
                break;
            }
            if (op.op == ESHKOL_MOVE_OP) {
                HirNodeId inner = elaborate_expr(mod, op.move_op.value, env, current_region, scope_depth);
                result = mod.alloc_node(HirKind::Move, src);
                HirNode* n = mod.node(result);
                const HirNode* in = mod.node(inner);
                n->type = in ? in->type : mod.types().dyn_type();
                n->mode = in ? in->mode : UsageMode::Affine;
                n->place = in ? in->place : kInvalidPlace;
                n->region = current_region;
                if (n->place != kInvalidPlace) {
                    env.move_place(n->place, src, mod.diagnostics());
                }
                n->children.push_back(inner);
                break;
            }
            if (op.op == ESHKOL_BORROW_OP) {
                HirNodeId inner = elaborate_expr(mod, op.borrow_op.value, env, current_region, scope_depth);
                const LoanVar loan = mod.fresh_loan();
                const PlaceId pid = mod.node(inner) ? mod.node(inner)->place : kInvalidPlace;
                if (pid != kInvalidPlace) {
                    env.borrow_place(pid, loan, false, src, mod.diagnostics());
                }
                HirNodeId body = op.borrow_op.body
                                     ? elaborate_expr(mod, op.borrow_op.body, env, current_region, scope_depth)
                                     : kInvalidHirNode;
                if (pid != kInvalidPlace) {
                    env.end_loan(pid, loan);
                }
                result = mod.alloc_node(HirKind::Borrow, src);
                HirNode* n = mod.node(result);
                n->place = pid;
                n->loan = loan;
                n->region = current_region;
                n->type = (body != kInvalidHirNode && mod.node(body))
                              ? mod.node(body)->type
                              : mod.types().make_borrow(mod.node(inner)->type, false, current_region, loan);
                n->children.push_back(inner);
                if (body != kInvalidHirNode) n->children.push_back(body);
                break;
            }
            if (op.op == ESHKOL_WITH_REGION_OP) {
                const RegionVar r = mod.fresh_region();
                push_lexical_scope();
                const uint32_t inner_depth = scope_depth + 1u;
                std::vector<HirNodeId> body_nodes;
                HirTypeId ret_ty = mod.types().unit_type();
                RegionVar ret_region = current_region;
                uint32_t eff = EFFECT_ALLOC;
                for (uint64_t i = 0; i < op.with_region_op.num_body_exprs; ++i) {
                    HirNodeId bn = elaborate_expr(mod, &op.with_region_op.body[i], env, r, inner_depth);
                    if (const HirNode* p = mod.node(bn)) {
                        ret_ty = p->type;
                        ret_region = p->region;
                        eff |= p->effects;
                    }
                    body_nodes.push_back(bn);
                }
                std::vector<HirNodeId> cleanups;
                pop_lexical_scope(mod, env, inner_depth, src, cleanups);

                result = mod.alloc_node(HirKind::Region, src);
                HirNode* n = mod.node(result);
                n->region = r;
                n->type = ret_ty;
                n->effects = eff;
                n->children = std::move(body_nodes);
                /* If the region's returned value lives in the dying local region `r`,
                 * insert an explicit Promote evidence node to `current_region`. */
                if (ret_region == r && !mod.node(result)->children.empty()) {
                    const HirNodeId last_child = mod.node(result)->children.back();
                    HirNodeId prom = mod.alloc_node(HirKind::Promote, src);
                    HirNode* pn = mod.node(prom);
                    pn->type = ret_ty;
                    pn->region = current_region;
                    pn->children.push_back(last_child);
                    pn->evidence.push_back({EvidenceKind::RegionPromote, ret_ty, ret_ty,
                                            kInvalidPlace, current_region, false});
                    mod.node(result)->children.back() = prom;
                }
                for (HirNodeId cid : cleanups) mod.node(result)->children.push_back(cid);
                break;
            }
            if (is_ad_op(op.op)) {
                result = mod.alloc_node(HirKind::Diff, src);
                if (op.op == ESHKOL_DERIVATIVE_OP) {
                    HirNodeId fn_id = op.derivative_op.function
                        ? elaborate_expr(mod, op.derivative_op.function, env, current_region, scope_depth)
                        : kInvalidHirNode;
                    HirNodeId pt_id = op.derivative_op.point
                        ? elaborate_expr(mod, op.derivative_op.point, env, current_region, scope_depth)
                        : kInvalidHirNode;
                    HirNode* n = mod.node(result);
                    n->text = "derivative";
                    n->type = mod.types().dyn_type();
                    n->effects = EFFECT_AD;
                    n->region = current_region;
                    if (fn_id != kInvalidHirNode) n->children.push_back(fn_id);
                    if (pt_id != kInvalidHirNode) n->children.push_back(pt_id);
                } else {
                    HirNode* n = mod.node(result);
                    n->type = mod.types().dyn_type();
                    n->effects = EFFECT_AD;
                    n->region = current_region;
                }
                break;
            }
            if (op.op == ESHKOL_CALL_OP) {
                std::string cname;
                if (op.call_op.func && op.call_op.func->type == ESHKOL_VAR && op.call_op.func->variable.id) {
                    cname = op.call_op.func->variable.id;
                }
                std::vector<HirNodeId> args;
                uint32_t eff = is_io_builtin(cname) ? EFFECT_IO : EFFECT_PURE;
                for (uint64_t i = 0; i < op.call_op.num_vars; ++i) {
                    HirNodeId a = elaborate_expr(mod, &op.call_op.variables[i], env, current_region, scope_depth);
                    if (const HirNode* an = mod.node(a)) eff |= an->effects;
                    args.push_back(a);
                }
                if (is_close_builtin(cname) && args.size() == 1) {
                    const PlaceId pid = mod.node(args[0]) ? mod.node(args[0])->place : kInvalidPlace;
                    if (pid != kInvalidPlace) {
                        env.close_place(pid, src, mod.diagnostics());
                    }
                    result = mod.alloc_node(HirKind::Close, src);
                    HirNode* n = mod.node(result);
                    n->text = cname;
                    n->place = pid;
                    n->type = mod.types().unit_type();
                    n->effects = eff | EFFECT_IO;
                    n->children = std::move(args);
                    n->evidence.push_back({EvidenceKind::CloseGlue, mod.types().dyn_type(),
                                           mod.types().unit_type(), pid, current_region, false});
                } else {
                    result = mod.alloc_node(HirKind::Call, src);
                    HirNode* n = mod.node(result);
                    n->text = cname;
                    n->type = mod.types().dyn_type();
                    n->effects = eff;
                    n->region = current_region;
                    n->children = std::move(args);
                }
                env.add_effect(eff);
                break;
            }
            result = mod.alloc_node(HirKind::Unit, src);
            mod.node(result)->type = mod.types().dyn_type();
            break;
        }
        default:
            result = mod.alloc_node(HirKind::Unit, src);
            mod.node(result)->type = mod.types().dyn_type();
            break;
    }

    if (const HirNode* rn = mod.node(result)) {
        mod.record_side_entry({src, result, rn->type, rn->effects, rn->mode});
    }
    return result;
}

}  // namespace eshkol::hir
