/*
 * post_cubical_qtt_2ltt_test.cpp — ADR-0066 Phase 2 soundness & representation-
 * preserving erasure tests (positive + all 7 fail-closed negative controls).
 */
#include <eshkol/hir/hir.h>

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

bool has_error_containing(const VerificationResult& r, const char* needle) {
    if (r.ok) return false;
    for (const auto& e : r.errors) {
        if (e.message.find(needle) != std::string::npos) return true;
    }
    return false;
}

}  // namespace

int main() {
    HirVerifier verifier;
    HirEraser eraser;

    /* ── 1. Positive: Representation-preserving erasure & QTT 0 stripping ── */
    {
        HirModule mod;
        const HirTypeId erased_dim = mod.types().make_erased(mod.types().int64_type());
        const HirTypeId vec_ty = mod.types().make_tensor(mod.types().f64_type(), {64});
        const HirTypeId lin_vec_ty = [&]() {
            HirTypeTerm t = *mod.types().get(vec_ty);
            t.mode = UsageMode::Linear;
            return mod.types().intern(t);
        }();
        const HirTypeId jet2_ty = mod.types().make_jet(mod.types().f64_type(), 2);
        const HirTypeId fn_ty = mod.types().make_function({erased_dim, lin_vec_ty}, jet2_ty);

        HirNodeId lam_id = mod.alloc_node(HirKind::Lambda);
        HirNode* lam = mod.node(lam_id);
        lam->type = fn_ty;
        lam->bindings.push_back({mod.fresh_place(), "n", erased_dim, UsageMode::Erased, kInvalidHirNode});
        lam->bindings.push_back({mod.fresh_place(), "v", lin_vec_ty, UsageMode::Linear, kInvalidHirNode});

        HirNodeId body_id = mod.alloc_node(HirKind::LiteralFloat);
        mod.node(body_id)->float_val = 3.14;
        mod.node(body_id)->type = jet2_ty;
        mod.node(lam_id)->children.push_back(body_id);

        /* Call site passing an erased dimension + a linear tensor */
        HirNodeId dim_arg = mod.alloc_node(HirKind::LiteralInt);
        mod.node(dim_arg)->int_val = 64;
        mod.node(dim_arg)->type = erased_dim;
        mod.node(dim_arg)->mode = UsageMode::Erased;

        HirNodeId vec_arg = mod.alloc_node(HirKind::Var);
        mod.node(vec_arg)->place = mod.fresh_place();
        mod.node(vec_arg)->type = lin_vec_ty;
        mod.node(vec_arg)->mode = UsageMode::Linear;

        HirNodeId call_id = mod.alloc_node(HirKind::Call);
        mod.node(call_id)->type = jet2_ty;
        mod.node(call_id)->children = {lam_id, dim_arg, vec_arg};
        mod.roots().push_back(call_id);

        const auto vres = verifier.verify(mod);
        check(vres.ok, "pos-qtt-0-1-module-verifies");

        const HirModule erased = eraser.erase(mod);
        const HirNode* e_call = erased.node(erased.roots()[0]);
        check(e_call != nullptr, "pos-erased-call-exists");
        const HirTypeTerm* e_call_ty = erased.types().get(e_call->type);
        check(e_call_ty && e_call_ty->kind == HirTypeKind::Jet && e_call_ty->jet_order == 2,
              "pos-representation-preserving-jet-type");
        /* Call args: callee + vec_arg (erased dim_arg dropped!). */
        check(e_call->children.size() == 2, "pos-qtt-0-call-arg-dropped");
        const HirNode* e_lam = erased.node(e_call->children[0]);
        check(e_lam && e_lam->bindings.size() == 1 && e_lam->bindings[0].name == "v",
              "pos-qtt-0-lambda-param-dropped");
        const HirTypeTerm* e_fn_ty = erased.types().get(e_lam->type);
        check(e_fn_ty && e_fn_ty->kind == HirTypeKind::Function && e_fn_ty->children.size() == 2,
              "pos-qtt-0-function-type-param-dropped");
        const HirNode* e_vec = erased.node(e_call->children[1]);
        check(e_vec && e_vec->is_noalias && !e_vec->is_readonly,
              "pos-qtt-1-linear-stamps-noalias");
    }

    /* ── 2. Positive: Zero-copy 2LTT layout transport & valid Sequent/DiLL ── */
    {
        HirModule mod;
        const HirTypeId view_ty = mod.types().make_tensor_view(mod.types().f64_type(), {4, 4}, UsageMode::BorrowedShared);
        HirNodeId inner = mod.alloc_node(HirKind::Var);
        mod.node(inner)->place = mod.fresh_place();
        mod.node(inner)->type = view_ty;
        mod.node(inner)->mode = UsageMode::BorrowedShared;

        HirNodeId tr = mod.alloc_node(HirKind::Transport);
        mod.node(tr)->type = view_ty;
        mod.node(tr)->has_layout_bijection = true;
        mod.node(tr)->children.push_back(inner);

        /* Valid Cut(producer: f64, coterm: Coterm(f64)) */
        HirNodeId prod = mod.alloc_node(HirKind::LiteralFloat);
        mod.node(prod)->type = mod.types().f64_type();
        mod.node(prod)->polarity = Polarity::Positive;

        HirNodeId coterm = mod.alloc_node(HirKind::MuTilde);
        mod.node(coterm)->type = mod.types().make_coterm(mod.types().f64_type());
        mod.node(coterm)->polarity = Polarity::Negative;

        HirNodeId cut = mod.alloc_node(HirKind::Cut);
        mod.node(cut)->type = mod.types().unit_type();
        mod.node(cut)->children = {prod, coterm};

        /* Valid DiLL CoDerelict */
        HirNodeId cod = mod.alloc_node(HirKind::CoDerelict);
        mod.node(cod)->type = mod.types().make_bang(mod.types().f64_type());
        mod.node(cod)->effects = EFFECT_AD;
        mod.node(cod)->children.push_back(prod);

        mod.roots().push_back(tr);
        mod.roots().push_back(cut);
        mod.roots().push_back(cod);

        check(verifier.verify(mod).ok, "pos-2ltt-transport-sequent-dill-verify");
        const HirModule erased = eraser.erase(mod);
        const HirNode* e_tr = erased.node(erased.roots()[0]);
        check(e_tr && e_tr->kind == HirKind::Var && e_tr->is_noalias && e_tr->is_readonly,
              "pos-2ltt-layout-transport-zero-copy-and-readonly");
        check(!print_hir_module(mod).empty(), "pos-hir-printer-handles-new-nodes");
    }

    /* ── 3. Negative Control 1: QTT 0 erased value in runtime If branch ── */
    {
        HirModule mod;
        HirNodeId proof = mod.alloc_node(HirKind::ProofTerm);
        mod.node(proof)->type = mod.types().make_strict_eq(mod.types().int64_type(), mod.types().int64_type());
        mod.node(proof)->mode = UsageMode::Erased;
        HirNodeId t_br = mod.alloc_node(HirKind::LiteralInt);
        HirNodeId e_br = mod.alloc_node(HirKind::LiteralInt);
        HirNodeId iff = mod.alloc_node(HirKind::If);
        mod.node(iff)->children = {proof, t_br, e_br};
        mod.roots().push_back(iff);

        check(has_error_containing(verifier.verify(mod), "QTT 0 violation"),
              "neg-qtt-0-erased-branch-rejected");
    }

    /* ── 4. Negative Control 2: QTT 1 linear place aliased in single Call ── */
    {
        HirModule mod;
        const PlaceId q = mod.fresh_place();
        HirNodeId a1 = mod.alloc_node(HirKind::Var);
        mod.node(a1)->place = q;
        mod.node(a1)->mode = UsageMode::Linear;
        HirNodeId a2 = mod.alloc_node(HirKind::Var);
        mod.node(a2)->place = q;
        mod.node(a2)->mode = UsageMode::Linear;
        HirNodeId call = mod.alloc_node(HirKind::Call);
        mod.node(call)->children = {a1, a2};
        mod.roots().push_back(call);

        check(has_error_containing(verifier.verify(mod), "QTT 1 violation"),
              "neg-qtt-1-linear-aliasing-rejected");
    }

    /* ── 5. Negative Control 3: 2LTT UIP collapse (StrictJ on fibrant Path) ── */
    {
        HirModule mod;
        HirNodeId p = mod.alloc_node(HirKind::ProofTerm);
        mod.node(p)->type = mod.types().make_path(mod.types().int64_type(), mod.types().int64_type(), mod.types().int64_type());
        HirNodeId sj = mod.alloc_node(HirKind::StrictJ);
        mod.node(sj)->children.push_back(p);
        mod.roots().push_back(sj);

        check(has_error_containing(verifier.verify(mod), "2LTT violation: StrictJ"),
              "neg-2ltt-strictj-on-path-rejected");
    }

    /* ── 6. Negative Control 4: 2LTT Transport into Exo without layout bijection ── */
    {
        HirModule mod;
        HirNodeId tr = mod.alloc_node(HirKind::Transport);
        mod.node(tr)->type = mod.types().f64_type(); /* Exo */
        mod.node(tr)->has_layout_bijection = false;
        mod.roots().push_back(tr);

        check(has_error_containing(verifier.verify(mod), "layout bijection"),
              "neg-2ltt-transport-exo-without-bijection-rejected");
    }

    /* ── 7. Negative Control 5: Cohesive ♭ implicit exact->inexact under strict-types ── */
    {
        HirModule mod;
        mod.set_strict_types(true);
        HirNodeId rat = mod.alloc_node(HirKind::Var);
        mod.node(rat)->type = mod.types().rational_type(); /* DiscreteFlat */
        HirNodeId cast = mod.alloc_node(HirKind::Cast);
        mod.node(cast)->type = mod.types().f64_type();     /* Smooth */
        mod.node(cast)->children.push_back(rat);
        mod.roots().push_back(cast);

        check(has_error_containing(verifier.verify(mod), "cohesive flat violation"),
              "neg-flat-implicit-demotion-rejected-under-strict");

        /* Explicit exact->inexact is allowed. */
        mod.node(cast)->text = "exact->inexact";
        check(verifier.verify(mod).ok, "pos-flat-explicit-exact-to-inexact-accepted");
    }

    /* ── 8. Negative Control 6: Polarity mismatch & effectful DiLL CoDerelict ── */
    {
        HirModule mod;
        HirNodeId neg = mod.alloc_node(HirKind::MuTilde);
        mod.node(neg)->polarity = Polarity::Negative;
        HirNodeId su = mod.alloc_node(HirKind::ShiftUp);
        mod.node(su)->children.push_back(neg);
        mod.roots().push_back(su);
        check(has_error_containing(verifier.verify(mod), "ShiftUp"),
              "neg-shift-up-on-negative-rejected");

        HirModule mod2;
        HirNodeId cod = mod2.alloc_node(HirKind::CoDerelict);
        mod2.node(cod)->effects = EFFECT_IO;
        mod2.roots().push_back(cod);
        check(has_error_containing(verifier.verify(mod2), "DiLL co-structural"),
              "neg-dill-effectful-coderelict-rejected");
    }

    std::printf("Results: %d passed, %d failed\n", g_passed, g_failed);
    if (g_failed == 0) {
        std::printf("RESULT: PASS\n");
        return 0;
    }
    std::printf("RESULT: FAIL\n");
    return 1;
}
