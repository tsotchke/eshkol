/*
 * hir_diff_net.cpp — ADR-0066 Phase 4: Unified DiLL / CRDC differentiation
 * engine over Eshkol-Core HIR and Danos-Regnier proof-net verifier.
 *
 * Copyright (C) tsotchke
 * SPDX-License-Identifier: MIT
 */
#include <eshkol/hir/hir_diff_net.h>

#include <functional>
#include <queue>
#include <unordered_set>

namespace eshkol::hir {

namespace {

HirNodeId make_zero(HirModule& out, DiffCarrier carrier) {
    if (carrier == DiffCarrier::ExactRational) {
        HirNodeId id = out.alloc_node(HirKind::LiteralInt);
        out.node(id)->int_val = 0;
        out.node(id)->type = out.types().int64_type();
        return id;
    }
    if (carrier == DiffCarrier::ZSetDBSP || carrier == DiffCarrier::SBLCResource ||
        carrier == DiffCarrier::ZXSpider) {
        HirNodeId id = out.alloc_node(HirKind::CoWeaken);
        out.node(id)->text = "zero";
        out.node(id)->type = out.types().dyn_type();
        return id;
    }
    HirNodeId id = out.alloc_node(HirKind::LiteralFloat);
    out.node(id)->float_val = 0.0;
    out.node(id)->type = out.types().f64_type();
    return id;
}

HirNodeId make_one(HirModule& out, DiffCarrier carrier) {
    if (carrier == DiffCarrier::ExactRational) {
        HirNodeId id = out.alloc_node(HirKind::LiteralInt);
        out.node(id)->int_val = 1;
        out.node(id)->type = out.types().int64_type();
        return id;
    }
    HirNodeId id = out.alloc_node(HirKind::LiteralFloat);
    out.node(id)->float_val = 1.0;
    out.node(id)->type = out.types().f64_type();
    return id;
}

HirNodeId make_binop(HirModule& out, const std::string& op, HirNodeId a, HirNodeId b, DiffCarrier carrier) {
    HirNodeId id = out.alloc_node(HirKind::Call);
    HirNode* n = out.node(id);
    n->text = op;
    n->children = {a, b};
    n->type = (carrier == DiffCarrier::ExactRational) ? out.types().int64_type() : out.types().f64_type();
    n->effects = EFFECT_PURE;
    return id;
}

HirNodeId make_neg(HirModule& out, HirNodeId a, DiffCarrier carrier) {
    HirNodeId id = out.alloc_node(HirKind::Call);
    HirNode* n = out.node(id);
    n->text = "-";
    n->children = {a};
    n->type = (carrier == DiffCarrier::ExactRational) ? out.types().int64_type() : out.types().f64_type();
    return id;
}

HirNodeId clone_primal(const HirModule& src,
                       HirModule& dst,
                       HirNodeId id,
                       std::unordered_map<HirNodeId, HirNodeId>& memo) {
    if (id == kInvalidHirNode) return kInvalidHirNode;
    auto it = memo.find(id);
    if (it != memo.end()) return it->second;
    const HirNode* n = src.node(id);
    if (!n) return kInvalidHirNode;

    HirNodeId nid = dst.alloc_node(n->kind, n->source_node);
    HirNode* dn = dst.node(nid);
    dn->type = n->type;
    dn->effects = n->effects;
    dn->region = n->region;
    dn->loan = n->loan;
    dn->place = n->place;
    dn->mode = n->mode;
    dn->polarity = n->polarity;
    dn->int_val = n->int_val;
    dn->float_val = n->float_val;
    dn->bool_val = n->bool_val;
    dn->text = n->text;
    memo[id] = nid;

    std::vector<HirNodeId> cloned_children;
    cloned_children.reserve(n->children.size());
    for (HirNodeId ch : n->children) {
        cloned_children.push_back(clone_primal(src, dst, ch, memo));
    }
    std::vector<HirBinding> cloned_bindings;
    cloned_bindings.reserve(n->bindings.size());
    for (const HirBinding& b : n->bindings) {
        HirBinding nb = b;
        nb.init = clone_primal(src, dst, b.init, memo);
        cloned_bindings.push_back(std::move(nb));
    }
    dst.node(nid)->children = std::move(cloned_children);
    dst.node(nid)->bindings = std::move(cloned_bindings);
    return nid;
}

bool is_zero_node(const HirModule& mod, HirNodeId id) {
    const HirNode* n = mod.node(id);
    if (!n) return false;
    if (n->kind == HirKind::CoWeaken) return true;
    if (n->kind == HirKind::LiteralInt && n->int_val == 0) return true;
    if (n->kind == HirKind::LiteralFloat && n->float_val == 0.0) return true;
    return false;
}

bool is_one_node(const HirModule& mod, HirNodeId id) {
    const HirNode* n = mod.node(id);
    if (!n) return false;
    if (n->kind == HirKind::LiteralInt && n->int_val == 1) return true;
    if (n->kind == HirKind::LiteralFloat && n->float_val == 1.0) return true;
    return false;
}

HirNodeId smart_add(HirModule& out, HirNodeId a, HirNodeId b, DiffCarrier carrier) {
    if (is_zero_node(out, a)) return b;
    if (is_zero_node(out, b)) return a;
    return make_binop(out, "+", a, b, carrier);
}

HirNodeId smart_mul(HirModule& out, HirNodeId a, HirNodeId b, DiffCarrier carrier) {
    if (is_zero_node(out, a) || is_zero_node(out, b)) return make_zero(out, carrier);
    if (is_one_node(out, a)) return b;
    if (is_one_node(out, b)) return a;
    return make_binop(out, "*", a, b, carrier);
}

HirNodeId diff_jvp_node(const HirModule& src,
                        HirModule& dst,
                        HirNodeId id,
                        const std::unordered_map<PlaceId, PlaceId>& tangent_map,
                        DiffCarrier carrier,
                        std::unordered_map<HirNodeId, HirNodeId>& primal_memo,
                        std::unordered_map<HirNodeId, HirNodeId>& deriv_memo,
                        std::string* error_out) {
    auto dit = deriv_memo.find(id);
    if (dit != deriv_memo.end()) return dit->second;

    const HirNode* n = src.node(id);
    if (!n) {
        if (error_out && error_out->empty()) *error_out = "hir_diff_jvp: invalid HIR node";
        return kInvalidHirNode;
    }

    HirNodeId res = kInvalidHirNode;
    switch (n->kind) {
        case HirKind::LiteralInt:
        case HirKind::LiteralFloat:
        case HirKind::LiteralBool:
        case HirKind::Unit:
        case HirKind::CoWeaken:
            /* Co-dereliction vs. Weakening -> 0 */
            res = make_zero(dst, carrier);
            break;

        case HirKind::Var: {
            auto tit = tangent_map.find(n->place);
            if (tit == tangent_map.end()) {
                res = make_zero(dst, carrier);
            } else if (tit->second == kInvalidPlace) {
                res = make_one(dst, carrier);
            } else {
                HirNodeId dv = dst.alloc_node(HirKind::Var, n->source_node);
                dst.node(dv)->place = tit->second;
                dst.node(dv)->text = "d_" + n->text;
                dst.node(dv)->type = n->type;
                res = dv;
            }
            break;
        }

        case HirKind::Call: {
            const std::string& op = n->text;
            if ((op == "+" || op == "-") && n->children.size() == 2) {
                /* Linearity of differentiation: D(u ± v) = Du ± Dv */
                HirNodeId da = diff_jvp_node(src, dst, n->children[0], tangent_map, carrier, primal_memo, deriv_memo, error_out);
                if (da == kInvalidHirNode) return kInvalidHirNode;
                HirNodeId db = diff_jvp_node(src, dst, n->children[1], tangent_map, carrier, primal_memo, deriv_memo, error_out);
                if (db == kInvalidHirNode) return kInvalidHirNode;
                if (op == "+") {
                    res = smart_add(dst, da, db, carrier);
                } else {
                    res = is_zero_node(dst, db) ? da : make_binop(dst, "-", da, db, carrier);
                }
            } else if (op == "-" && n->children.size() == 1) {
                HirNodeId da = diff_jvp_node(src, dst, n->children[0], tangent_map, carrier, primal_memo, deriv_memo, error_out);
                if (da == kInvalidHirNode) return kInvalidHirNode;
                res = is_zero_node(dst, da) ? da : make_neg(dst, da, carrier);
            } else if ((op == "*" || op == "join") && n->children.size() == 2) {
                /* DiLL Leibniz Rule (Co-dereliction vs. Contraction):
                 *   Infinitesimal: D(u * v) = Du * v + u * Dv
                 *   ZSetDBSP:      d(A ⋈ B) = (dA ⋈ B) + (A ⋈ dB) + (dA ⋈ dB) */
                HirNodeId a = clone_primal(src, dst, n->children[0], primal_memo);
                HirNodeId b = clone_primal(src, dst, n->children[1], primal_memo);
                HirNodeId da = diff_jvp_node(src, dst, n->children[0], tangent_map, carrier, primal_memo, deriv_memo, error_out);
                if (da == kInvalidHirNode) return kInvalidHirNode;
                HirNodeId db = diff_jvp_node(src, dst, n->children[1], tangent_map, carrier, primal_memo, deriv_memo, error_out);
                if (db == kInvalidHirNode) return kInvalidHirNode;
                if (carrier == DiffCarrier::ZSetDBSP) {
                    const std::string bil = (op == "join") ? "join" : "*";
                    HirNodeId t1 = make_binop(dst, bil, da, b, carrier);
                    HirNodeId t2 = make_binop(dst, bil, a, db, carrier);
                    HirNodeId t3 = make_binop(dst, bil, da, db, carrier);
                    res = make_binop(dst, "+", make_binop(dst, "+", t1, t2, carrier), t3, carrier);
                } else {
                    HirNodeId t1 = smart_mul(dst, da, b, carrier);
                    HirNodeId t2 = smart_mul(dst, a, db, carrier);
                    res = smart_add(dst, t1, t2, carrier);
                }
            } else {
                /* ADR-0067 Phase 0: never silently fabricate a zero derivative. */
                if (error_out && error_out->empty()) {
                    *error_out = "hir_diff_jvp: unsupported operation '" + op + "' (arity " +
                                 std::to_string(n->children.size()) + ")";
                }
                return kInvalidHirNode;
            }
            break;
        }

        default:
            if (error_out && error_out->empty()) {
                *error_out = "hir_diff_jvp: unsupported HIR node kind (" +
                             std::to_string(static_cast<int>(n->kind)) + ")";
            }
            return kInvalidHirNode;
    }

    deriv_memo[id] = res;
    return res;
}

}  // namespace

DiffNetResult hir_diff_jvp(const HirModule& src,
                           HirNodeId root,
                           PlaceId wrt_place,
                           PlaceId tangent_place,
                           DiffCarrier carrier) {
    DiffNetResult res;
    if (!src.node(root)) {
        res.error = "hir_diff_jvp: invalid root node";
        return res;
    }
    res.module.types() = src.types();
    res.module.set_strict_types(src.strict_types());
    std::unordered_map<PlaceId, PlaceId> tmap{{wrt_place, tangent_place}};
    std::unordered_map<HirNodeId, HirNodeId> primal_memo;
    std::unordered_map<HirNodeId, HirNodeId> deriv_memo;
    res.derivative_root = diff_jvp_node(src, res.module, root, tmap, carrier, primal_memo, deriv_memo, &res.error);
    if (res.derivative_root == kInvalidHirNode) {
        res.ok = false;
        return res;
    }
    res.module.roots().push_back(res.derivative_root);
    res.ok = true;
    return res;
}

DiffNetResult hir_diff_taylor(const HirModule& src,
                              HirNodeId root,
                              PlaceId wrt_place,
                              uint32_t order_k,
                              DiffCarrier carrier) {
    DiffNetResult cur;
    if (!src.node(root)) {
        cur.error = "hir_diff_taylor: invalid root node";
        return cur;
    }
    cur.module.types() = src.types();
    cur.module.set_strict_types(src.strict_types());
    std::unordered_map<HirNodeId, HirNodeId> pm;
    cur.derivative_root = clone_primal(src, cur.module, root, pm);
    cur.module.roots().push_back(cur.derivative_root);
    cur.ok = true;

    for (uint32_t k = 0; k < order_k; ++k) {
        DiffNetResult next = hir_diff_jvp(cur.module, cur.derivative_root, wrt_place, kInvalidPlace, carrier);
        if (!next.ok) return next;
        cur = std::move(next);
    }
    return cur;
}

DiffNetResult hir_diff_vjp(const HirModule& src,
                           HirNodeId root,
                           const std::vector<PlaceId>& wrt_places,
                           DiffCarrier carrier) {
    DiffNetResult res;
    if (!src.node(root)) {
        res.error = "hir_diff_vjp: invalid root node";
        return res;
    }
    res.module.types() = src.types();
    res.module.set_strict_types(src.strict_types());

    /* Reverse-mode linear coterm transposition (zero-tape static adjoint accumulation):
     * Push cotangent `adj` backwards from root to every contributing leaf PlaceId. */
    std::unordered_map<HirNodeId, HirNodeId> primal_memo;
    std::unordered_map<PlaceId, HirNodeId> accum;
    std::unordered_set<PlaceId> wanted(wrt_places.begin(), wrt_places.end());

    std::function<void(HirNodeId, HirNodeId)> pull = [&](HirNodeId nid, HirNodeId adj) {
        const HirNode* n = src.node(nid);
        if (!n || is_zero_node(res.module, adj)) return;

        if (n->kind == HirKind::Var) {
            if (wanted.count(n->place)) {
                auto it = accum.find(n->place);
                accum[n->place] = (it == accum.end())
                                      ? adj
                                      : smart_add(res.module, it->second, adj, carrier);
            }
            return;
        }
        if (n->kind == HirKind::Call) {
            const std::string& op = n->text;
            if (op == "+" && n->children.size() == 2) {
                pull(n->children[0], adj);
                pull(n->children[1], adj);
            } else if (op == "-" && n->children.size() == 2) {
                pull(n->children[0], adj);
                pull(n->children[1], make_neg(res.module, adj, carrier));
            } else if (op == "-" && n->children.size() == 1) {
                pull(n->children[0], make_neg(res.module, adj, carrier));
            } else if (op == "*" && n->children.size() == 2) {
                HirNodeId a = clone_primal(src, res.module, n->children[0], primal_memo);
                HirNodeId b = clone_primal(src, res.module, n->children[1], primal_memo);
                pull(n->children[0], smart_mul(res.module, adj, b, carrier));
                pull(n->children[1], smart_mul(res.module, adj, a, carrier));
            }
        }
    };

    HirNodeId seed = make_one(res.module, carrier);
    pull(root, seed);

    for (PlaceId p : wrt_places) {
        auto it = accum.find(p);
        HirNodeId adj_node = (it != accum.end()) ? it->second : make_zero(res.module, carrier);
        res.adjoints[p] = adj_node;
        res.module.roots().push_back(adj_node);
    }
    res.derivative_root = res.module.roots().empty() ? kInvalidHirNode : res.module.roots()[0];
    res.ok = true;
    return res;
}

DiffNetResult hir_diff_dbsp(const HirModule& src,
                            HirNodeId root,
                            const std::unordered_map<PlaceId, PlaceId>& delta_places) {
    DiffNetResult res;
    if (!src.node(root)) {
        res.error = "hir_diff_dbsp: invalid root node";
        return res;
    }
    res.module.types() = src.types();
    res.module.set_strict_types(src.strict_types());
    std::unordered_map<HirNodeId, HirNodeId> primal_memo;
    std::unordered_map<HirNodeId, HirNodeId> deriv_memo;
    res.derivative_root = diff_jvp_node(
        src, res.module, root, delta_places, DiffCarrier::ZSetDBSP, primal_memo, deriv_memo, &res.error);
    if (res.derivative_root == kInvalidHirNode) {
        res.ok = false;
        return res;
    }
    res.module.roots().push_back(res.derivative_root);
    res.ok = true;
    return res;
}

DanosRegnierResult verify_danos_regnier(const DillProofNet& net) {
    DanosRegnierResult res;
    if (net.nodes.empty()) {
        res.reason = "empty proof net";
        return res;
    }

    std::unordered_map<uint32_t, size_t> id_to_idx;
    std::vector<size_t> switching_nodes;
    for (size_t i = 0; i < net.nodes.size(); ++i) {
        if (id_to_idx.count(net.nodes[i].id)) {
            res.reason = "duplicate proof-net node id";
            return res;
        }
        id_to_idx[net.nodes[i].id] = i;
        const auto k = net.nodes[i].kind;
        if ((k == ProofNetLinkKind::Par || k == ProofNetLinkKind::CoContract) &&
            net.nodes[i].premises.size() == 2) {
            switching_nodes.push_back(i);
        }
    }

    /* Validate all premise references exist. */
    for (const auto& nd : net.nodes) {
        for (uint32_t p : nd.premises) {
            if (!id_to_idx.count(p)) {
                res.reason = "dangling premise reference in proof net";
                return res;
            }
        }
    }

    if (switching_nodes.size() > 20) {
        res.reason = "switching space exceeds bounded verification limit (2^20)";
        return res;
    }

    const size_t n = net.nodes.size();
    const uint32_t total_switchings = 1u << switching_nodes.size();

    for (uint32_t mask = 0; mask < total_switchings; ++mask) {
        res.switchings_checked++;
        std::vector<std::vector<size_t>> adj(n);
        size_t edge_count = 0;

        auto add_edge = [&](size_t u, size_t v) {
            adj[u].push_back(v);
            adj[v].push_back(u);
            edge_count++;
        };

        std::unordered_map<size_t, size_t> switch_pos;
        for (size_t s = 0; s < switching_nodes.size(); ++s) {
            switch_pos[switching_nodes[s]] = s;
        }

        for (size_t i = 0; i < n; ++i) {
            const auto& nd = net.nodes[i];
            auto sit = switch_pos.find(i);
            if (sit != switch_pos.end()) {
                /* Switching link: connect ONLY the chosen premise (left or right). */
                const size_t choice = (mask >> sit->second) & 1u;
                add_edge(i, id_to_idx[nd.premises[choice]]);
            } else {
                for (uint32_t p : nd.premises) {
                    add_edge(i, id_to_idx[p]);
                }
            }
        }

        /* Undirected graph is a tree iff connected AND edge_count == n - 1. */
        std::vector<bool> visited(n, false);
        std::queue<size_t> q;
        visited[0] = true;
        q.push(0);
        size_t reached = 0;
        while (!q.empty()) {
            size_t u = q.front();
            q.pop();
            reached++;
            for (size_t v : adj[u]) {
                if (!visited[v]) {
                    visited[v] = true;
                    q.push(v);
                }
            }
        }

        if (reached != n) {
            res.reason = "Danos-Regnier failure: disconnected switching graph";
            return res;
        }
        if (edge_count != n - 1) {
            res.reason = "Danos-Regnier failure: cycle detected in switching graph";
            return res;
        }
    }

    res.valid = true;
    res.reason = "all switchings acyclic and connected";
    return res;
}

}  // namespace eshkol::hir
