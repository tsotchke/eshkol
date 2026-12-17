/*
 * hir_pipeline_test.cpp — End-to-end test of ADR-0004 Typed HIR:
 *   TypeInterner -> FlowEnv -> HirElaborator -> HirVerifier -> HirEraser.
 *
 * Copyright (C) tsotchke
 * SPDX-License-Identifier: MIT
 */

#include <eshkol/hir/hir.h>

#include <cstdio>
#include <cstring>

using namespace eshkol::hir;

namespace {

int g_pass = 0;
int g_fail = 0;

void check(bool cond, const char* msg) {
    if (cond) {
        ++g_pass;
    } else {
        ++g_fail;
        std::fprintf(stderr, "FAIL: %s\n", msg);
    }
}

eshkol_ast_t make_int_ast(int64_t v, eshkol_node_id_t nid) {
    eshkol_ast_t a{};
    a.type = ESHKOL_INT64;
    a.int64_val = v;
    a.node_id = nid;
    return a;
}

eshkol_ast_t make_var_ast(const char* name, eshkol_node_id_t nid) {
    eshkol_ast_t a{};
    a.type = ESHKOL_VAR;
    a.variable.id = const_cast<char*>(name);
    a.node_id = nid;
    return a;
}

}  // namespace

int main() {
    /* 1. TypeInterner structural hash-consing */
    {
        TypeInterner interner;
        HirTypeId f1 = interner.make_function({interner.int64_type()}, interner.f64_type(), EFFECT_PURE);
        HirTypeId f2 = interner.make_function({interner.int64_type()}, interner.f64_type(), EFFECT_PURE);
        HirTypeId f3 = interner.make_function({interner.int64_type()}, interner.f64_type(), EFFECT_IO);
        check(f1 == f2, "identical structural function types hash-cons to same HirTypeId");
        check(f1 != f3, "different effect rows get distinct HirTypeId");
    }

    /* 2. FlowEnv move, double-move refusal, borrow conflict, and branch join */
    {
        FlowEnv env;
        std::vector<FlowDiagnostic> diags;
        env.bind(1, "h", 1, UsageMode::Affine, kGlobalRegion, 0, 100);
        check(env.borrow_place(1, 10, false, 101, diags), "shared borrow succeeds");
        check(!env.move_place(1, 102, diags), "move while borrowed refused");
        check(!env.borrow_place(1, 11, true, 103, diags), "mut borrow while shared borrowed refused");
        env.end_loan(1, 10);
        FlowEnv branch_a = env;
        FlowEnv branch_b = env;
        diags.clear();
        check(branch_a.move_place(1, 104, diags), "move on branch A succeeds");
        check(!branch_a.move_place(1, 105, diags), "double move on branch A refused");
        diags.clear();
        FlowEnv joined = FlowEnv::join(branch_a, branch_b, 106, diags);
        check(joined.lookup(1)->state == PlaceState::MaybeLive, "divergent branch join -> MaybeLive");
        check(!diags.empty(), "divergent affine branch join emits diagnostic");
    }

    /* 3. HirElaborator: (with-region (owned 42)) emits Promote + verifies + erases */
    {
        eshkol_ast_t lit42 = make_int_ast(42, 0xE5000001u);
        eshkol_ast_t owned_node{};
        owned_node.type = ESHKOL_OP;
        owned_node.node_id = 0xE5000002u;
        owned_node.operation.op = ESHKOL_OWNED_OP;
        owned_node.operation.owned_op.value = &lit42;

        eshkol_ast_t reg_node{};
        reg_node.type = ESHKOL_OP;
        reg_node.node_id = 0xE5000003u;
        reg_node.operation.op = ESHKOL_WITH_REGION_OP;
        reg_node.operation.with_region_op.body = &owned_node;
        reg_node.operation.with_region_op.num_body_exprs = 1;

        HirElaborator elab;
        HirModule mod = elab.elaborate({reg_node});
        check(mod.roots().size() == 1, "one root HIR node");
        const HirNode* r = mod.node(mod.roots()[0]);
        check(r && r->kind == HirKind::Region, "root is HirKind::Region");
        check(r && !r->children.empty() && mod.node(r->children.back())->kind == HirKind::Promote,
              "escaping local-region value gets explicit Promote node");
        check(mod.lookup_side_entry(0xE5000002u) != nullptr, "NodeId side table populated");

        HirVerifier verifier;
        VerificationResult vr = verifier.verify(mod);
        check(vr.ok, "verified HIR passes HirVerifier");

        HirEraser eraser;
        HirModule erased = eraser.erase(mod);
        const HirNode* er = erased.node(erased.roots()[0]);
        check(er && er->erased && er->region == kGlobalRegion, "eraser clears static region var");
        check(er && !er->children.empty() && erased.node(er->children.back())->kind == HirKind::Promote,
              "eraser preserves runtime Promote node");
    }

    /* 4. HirElaborator: (let ((x (owned 7))) 99) emits explicit DropGlue at scope exit */
    {
        eshkol_ast_t lit7 = make_int_ast(7, 0xE5000010u);
        eshkol_ast_t owned7{};
        owned7.type = ESHKOL_OP;
        owned7.node_id = 0xE5000011u;
        owned7.operation.op = ESHKOL_OWNED_OP;
        owned7.operation.owned_op.value = &lit7;

        eshkol_ast_t x_var = make_var_ast("x", 0xE5000012u);
        eshkol_ast_t binding{};
        binding.type = ESHKOL_CONS;
        binding.node_id = 0xE5000013u;
        binding.cons_cell.car = &x_var;
        binding.cons_cell.cdr = &owned7;

        eshkol_ast_t body99 = make_int_ast(99, 0xE5000014u);
        eshkol_ast_t let_node{};
        let_node.type = ESHKOL_OP;
        let_node.node_id = 0xE5000015u;
        let_node.operation.op = ESHKOL_LET_OP;
        let_node.operation.let_op.bindings = &binding;
        let_node.operation.let_op.num_bindings = 1;
        let_node.operation.let_op.body = &body99;

        HirElaborator elab;
        HirModule mod = elab.elaborate({let_node});
        const HirNode* ln = mod.node(mod.roots()[0]);
        check(ln && ln->kind == HirKind::Let && ln->children.size() == 2,
              "let emits body + explicit Drop cleanup node");
        check(ln && mod.node(ln->children[1])->kind == HirKind::Drop,
              "second child of let is explicit HirKind::Drop");
        HirVerifier verifier;
        check(verifier.verify(mod).ok, "affine let with auto-Drop passes HirVerifier");
    }

    /* 5. HirVerifier rejects Dyn[unrestricted] boxing of linear/affine capability & effectful ProofTerm */
    {
        HirModule bad;
        HirNodeId lin = bad.alloc_node(HirKind::Owned, 0xE5000020u);
        bad.node(lin)->mode = UsageMode::Linear;
        bad.node(lin)->type = bad.types().int64_type();

        HirNodeId cast = bad.alloc_node(HirKind::Cast, 0xE5000021u);
        bad.node(cast)->type = bad.types().dyn_type();
        bad.node(cast)->children.push_back(lin);

        HirNodeId proof = bad.alloc_node(HirKind::ProofTerm, 0xE5000022u);
        bad.node(proof)->effects = EFFECT_IO;

        HirVerifier verifier;
        VerificationResult vr = verifier.verify(bad);
        check(!vr.ok && vr.errors.size() == 2, "HirVerifier catches both linear-in-Dyn and effectful ProofTerm");
    }

    /* 6. HirEraser erases pure ProofTerm to Unit */
    {
        HirModule pm;
        HirNodeId p = pm.alloc_node(HirKind::ProofTerm, 0xE5000030u);
        pm.node(p)->effects = EFFECT_PURE;
        pm.node(p)->type = pm.types().unit_type();
        pm.roots().push_back(p);

        HirVerifier verifier;
        check(verifier.verify(pm).ok, "pure ProofTerm verifies");
        HirEraser eraser;
        HirModule ep = eraser.erase(pm);
        check(ep.node(ep.roots()[0])->kind == HirKind::Unit, "pure ProofTerm erases to Unit");
    }

    std::printf("%s: hir_pipeline_test (passed=%d failed=%d)\n",
                g_fail == 0 ? "PASS" : "FAIL", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
