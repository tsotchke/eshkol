/*
 * dill_diff_net_test.cpp — ADR-0066 Phase 4 verification suite:
 *   - Forward DiLL co-dereliction (JVP / Leibniz rule)
 *   - Higher-order Taylor jets D^2(x^3) = 6x and D^3(x^3) = 6
 *   - Zero-tape static reverse VJP (linear coterm transposition)
 *   - DBSP discrete bilinear differentiation d(A ⋈ B) = dA⋈B + A⋈dB + dA⋈dB
 *   - Danos-Regnier proof-net verifier (positive + cyclic/disconnected negative controls)
 */
#include <eshkol/hir/hir_diff_net.h>
#include <eshkol/hir/hir_opt.h>

#include <cmath>
#include <cstdio>
#include <string>

using namespace eshkol::hir;

namespace {

int g_passed = 0;
int g_failed = 0;

void check(bool cond, const char* name) {
    if (cond) {
        std::printf("PASS: %s\n", name);
        ++g_passed;
    } else {
        std::printf("FAIL: %s\n", name);
        ++g_failed;
    }
}

double eval_expr(const HirModule& mod, HirNodeId id, const std::unordered_map<PlaceId, double>& env) {
    const HirNode* n = mod.node(id);
    if (!n) return 0.0;
    if (n->kind == HirKind::LiteralFloat) return n->float_val;
    if (n->kind == HirKind::LiteralInt) return static_cast<double>(n->int_val);
    if (n->kind == HirKind::Var) {
        auto it = env.find(n->place);
        return (it != env.end()) ? it->second : 0.0;
    }
    if (n->kind == HirKind::Call) {
        if (n->text == "+" && n->children.size() == 2)
            return eval_expr(mod, n->children[0], env) + eval_expr(mod, n->children[1], env);
        if (n->text == "-" && n->children.size() == 2)
            return eval_expr(mod, n->children[0], env) - eval_expr(mod, n->children[1], env);
        if (n->text == "-" && n->children.size() == 1)
            return -eval_expr(mod, n->children[0], env);
        if (n->text == "*" && n->children.size() == 2)
            return eval_expr(mod, n->children[0], env) * eval_expr(mod, n->children[1], env);
    }
    return 0.0;
}

}  // namespace

int main() {
    /* ── 1. Forward JVP (Leibniz rule) & Taylor D^2, D^3 on f(x) = x^3 + 3x ── */
    {
        HirModule mod;
        const PlaceId px = mod.fresh_place();
        auto mk_x = [&]() {
            HirNodeId id = mod.alloc_node(HirKind::Var);
            mod.node(id)->place = px;
            mod.node(id)->text = "x";
            mod.node(id)->type = mod.types().f64_type();
            return id;
        };
        auto mk_mul = [&](HirNodeId a, HirNodeId b) {
            HirNodeId id = mod.alloc_node(HirKind::Call);
            mod.node(id)->text = "*";
            mod.node(id)->children = {a, b};
            mod.node(id)->type = mod.types().f64_type();
            return id;
        };
        auto mk_add = [&](HirNodeId a, HirNodeId b) {
            HirNodeId id = mod.alloc_node(HirKind::Call);
            mod.node(id)->text = "+";
            mod.node(id)->children = {a, b};
            mod.node(id)->type = mod.types().f64_type();
            return id;
        };

        HirNodeId c3 = mod.alloc_node(HirKind::LiteralFloat);
        mod.node(c3)->float_val = 3.0;
        mod.node(c3)->type = mod.types().f64_type();

        HirNodeId x2 = mk_mul(mk_x(), mk_x());
        HirNodeId x3 = mk_mul(x2, mk_x());
        HirNodeId fx = mk_add(x3, mk_mul(c3, mk_x()));

        /* D^1(x^3 + 3x) = 3x^2 + 3; at x=2 -> 15 */
        const auto d1 = hir_diff_jvp(mod, fx, px);
        check(d1.ok, "dill-jvp-d1-ok");
        check(std::fabs(eval_expr(d1.module, d1.derivative_root, {{px, 2.0}}) - 15.0) < 1e-12,
              "dill-jvp-leibniz-x3-plus-3x-at-2-is-15");

        /* D^2(x^3 + 3x) = 6x; at x=4 -> 24 */
        const auto d2 = hir_diff_taylor(mod, fx, px, 2);
        check(d2.ok && std::fabs(eval_expr(d2.module, d2.derivative_root, {{px, 4.0}}) - 24.0) < 1e-12,
              "dill-taylor-d2-x3-at-4-is-24");

        /* D^3(x^3 + 3x) = 6; at x=99 -> 6 */
        const auto d3 = hir_diff_taylor(mod, fx, px, 3);
        check(d3.ok && std::fabs(eval_expr(d3.module, d3.derivative_root, {{px, 99.0}}) - 6.0) < 1e-12,
              "dill-taylor-d3-x3-is-6");
    }

    /* ── 2. Static Zero-Tape Reverse VJP on g(x, y) = x * y + x * x ── */
    {
        HirModule mod;
        const PlaceId px = mod.fresh_place();
        const PlaceId py = mod.fresh_place();
        auto mk_v = [&](PlaceId p, const char* name) {
            HirNodeId id = mod.alloc_node(HirKind::Var);
            mod.node(id)->place = p;
            mod.node(id)->text = name;
            mod.node(id)->type = mod.types().f64_type();
            return id;
        };
        HirNodeId xy = mod.alloc_node(HirKind::Call);
        mod.node(xy)->text = "*";
        mod.node(xy)->children = {mk_v(px, "x"), mk_v(py, "y")};
        HirNodeId xx = mod.alloc_node(HirKind::Call);
        mod.node(xx)->text = "*";
        mod.node(xx)->children = {mk_v(px, "x"), mk_v(px, "x")};
        HirNodeId g = mod.alloc_node(HirKind::Call);
        mod.node(g)->text = "+";
        mod.node(g)->children = {xy, xx};

        /* ∂g/∂x = y + 2x (at x=3, y=5 -> 11); ∂g/∂y = x (at x=3 -> 3) */
        const auto vjp = hir_diff_vjp(mod, g, {px, py});
        check(vjp.ok, "dill-vjp-static-reverse-ok");
        const std::unordered_map<PlaceId, double> pt{{px, 3.0}, {py, 5.0}};
        check(std::fabs(eval_expr(vjp.module, vjp.adjoints.at(px), pt) - 11.0) < 1e-12,
              "dill-vjp-dg-dx-is-11");
        check(std::fabs(eval_expr(vjp.module, vjp.adjoints.at(py), pt) - 3.0) < 1e-12,
              "dill-vjp-dg-dy-is-3");
    }

    /* ── 3. DBSP Bilinear Discrete Differentiation: d(A ⋈ B) = dA⋈B + A⋈dB + dA⋈dB ── */
    {
        HirModule mod;
        const PlaceId pA = mod.fresh_place(), pdA = mod.fresh_place();
        const PlaceId pB = mod.fresh_place(), pdB = mod.fresh_place();
        HirNodeId A = mod.alloc_node(HirKind::Var);
        mod.node(A)->place = pA; mod.node(A)->text = "A";
        HirNodeId B = mod.alloc_node(HirKind::Var);
        mod.node(B)->place = pB; mod.node(B)->text = "B";
        HirNodeId join = mod.alloc_node(HirKind::Call);
        mod.node(join)->text = "*"; /* evaluated numerically to verify (A+dA)(B+dB) - AB */
        mod.node(join)->children = {A, B};

        const auto dbsp = hir_diff_dbsp(mod, join, {{pA, pdA}, {pB, pdB}});
        check(dbsp.ok, "dill-dbsp-bilinear-ok");
        /* A=10, dA=2, B=7, dB=3 => (12*10 - 10*7) = 50 = (2*7) + (10*3) + (2*3) */
        const double delta = eval_expr(dbsp.module, dbsp.derivative_root,
                                       {{pA, 10.0}, {pdA, 2.0}, {pB, 7.0}, {pdB, 3.0}});
        check(std::fabs(delta - 50.0) < 1e-12, "dill-dbsp-includes-d2-cross-term-exact-50");
    }

    /* ── 4. Danos-Regnier Proof-Net Correctness Criterion (Positive & Negative) ── */
    {
        /* Valid net: Axiom(1) -> Tensor(2) <- Axiom(3), then Par(4) over (2, 3)?
         * Simple valid tree: Axiom(1), Axiom(2), Par(3, [1, 2]) + Tensor(4, [1, 2]):
         * Every switching of Par(3) picks 1 edge to {1,2}, Tensor(4) connects both -> 4 nodes, 3 edges, connected & acyclic! */
        DillProofNet valid_net;
        valid_net.nodes = {
            {1, ProofNetLinkKind::Axiom, {}},
            {2, ProofNetLinkKind::Axiom, {}},
            {3, ProofNetLinkKind::Par, {1, 2}},
            {4, ProofNetLinkKind::Tensor, {1, 2}},
        };
        const auto r_valid = verify_danos_regnier(valid_net);
        check(r_valid.valid && r_valid.switchings_checked == 2,
              "danos-regnier-valid-par-tensor-net-accepted");

        /* Negative control 1: Cycle (two Tensors over the same 2 axioms => 4 edges on 4 nodes!) */
        DillProofNet cyclic_net;
        cyclic_net.nodes = {
            {1, ProofNetLinkKind::Axiom, {}},
            {2, ProofNetLinkKind::Axiom, {}},
            {3, ProofNetLinkKind::Tensor, {1, 2}},
            {4, ProofNetLinkKind::Tensor, {1, 2}},
        };
        const auto r_cyc = verify_danos_regnier(cyclic_net);
        check(!r_cyc.valid && r_cyc.reason.find("cycle") != std::string::npos,
              "danos-regnier-cyclic-net-rejected");

        /* Negative control 2: Disconnected (two Pars over the same 2 axioms => 2 edges on 4 nodes!) */
        DillProofNet disconn_net;
        disconn_net.nodes = {
            {1, ProofNetLinkKind::Axiom, {}},
            {2, ProofNetLinkKind::Axiom, {}},
            {3, ProofNetLinkKind::Par, {1, 2}},
            {4, ProofNetLinkKind::Par, {1, 2}},
        };
        const auto r_disc = verify_danos_regnier(disconn_net);
        check(!r_disc.valid && r_disc.reason.find("disconnected") != std::string::npos,
              "danos-regnier-disconnected-net-rejected");
    }

    std::printf("Results: %d passed, %d failed\n", g_passed, g_failed);
    if (g_failed == 0) {
        std::printf("RESULT: PASS\n");
        return 0;
    }
    std::printf("RESULT: FAIL\n");
    return 1;
}
