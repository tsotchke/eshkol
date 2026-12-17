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
            if (op.op == ESHKOL_LET_OP || op.op == ESHKOL_LET_STAR_OP) {
                result = mod.alloc_node(HirKind::Let, src);
                push_lexical_scope();
                const uint32_t inner_depth = scope_depth + 1u;
                std::vector<HirBinding> binds;
                uint32_t eff = EFFECT_PURE;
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
                                                    op.op == ESHKOL_LET_STAR_OP ? inner_depth : scope_depth);
                    const HirNode* in = mod.node(init);
                    const HirTypeId ty = in ? in->type : mod.types().dyn_type();
                    const UsageMode um = in ? in->mode : UsageMode::Unrestricted;
                    eff |= in ? in->effects : EFFECT_PURE;
                    PlaceId pid = mod.fresh_place();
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
            if (op.op == ESHKOL_IF_OP && op.call_op.num_vars == 3) {
                HirNodeId cond = elaborate_expr(mod, &op.call_op.variables[0], env, current_region, scope_depth);
                FlowEnv env_then = env;
                FlowEnv env_else = env;
                HirNodeId t_br = elaborate_expr(mod, &op.call_op.variables[1], env_then, current_region, scope_depth);
                HirNodeId e_br = elaborate_expr(mod, &op.call_op.variables[2], env_else, current_region, scope_depth);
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
                if (ret_region == r && !n->children.empty()) {
                    HirNodeId prom = mod.alloc_node(HirKind::Promote, src);
                    HirNode* pn = mod.node(prom);
                    pn->type = ret_ty;
                    pn->region = current_region;
                    pn->children.push_back(n->children.back());
                    pn->evidence.push_back({EvidenceKind::RegionPromote, ret_ty, ret_ty,
                                            kInvalidPlace, current_region, false});
                    n->children.back() = prom;
                }
                for (HirNodeId cid : cleanups) n->children.push_back(cid);
                break;
            }
            if (is_ad_op(op.op)) {
                result = mod.alloc_node(HirKind::Diff, src);
                HirNode* n = mod.node(result);
                n->type = mod.types().dyn_type();
                n->effects = EFFECT_AD;
                n->region = current_region;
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
