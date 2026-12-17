/*
 * hir_opt_test.cpp — Verifies ADR-0004 HIR optimization passes produce
 * smaller, faster LLVM 21 IR & ESKB v2 bytecode with identical semantics.
 *
 * Copyright (C) tsotchke
 * SPDX-License-Identifier: MIT
 */

#include <eshkol/hir/hir.h>
#include <eshkol/hir/hir_opt.h>
#include <eshkol/hir/hir_lower_llvm.h>
#include <eshkol/hir/hir_lower_vm.h>

#include <cstdio>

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

}  // namespace

int main() {
    /* Build: (if (< (+ 3 4) 10) (with-region (* 6 7)) (+ 1 999))
     * Optimizer must fold (+ 3 4) -> 7, (< 7 10) -> #t, eliminate else branch,
     * fold (* 6 7) -> 42, elide Promote + Region -> single LiteralInt(42)! */
    eshkol_ast_t n3{};   n3.type = ESHKOL_INT64; n3.int64_val = 3;
    eshkol_ast_t n4{};   n4.type = ESHKOL_INT64; n4.int64_val = 4;
    eshkol_ast_t n10{};  n10.type = ESHKOL_INT64; n10.int64_val = 10;
    eshkol_ast_t n6{};   n6.type = ESHKOL_INT64; n6.int64_val = 6;
    eshkol_ast_t n7{};   n7.type = ESHKOL_INT64; n7.int64_val = 7;
    eshkol_ast_t n1{};   n1.type = ESHKOL_INT64; n1.int64_val = 1;
    eshkol_ast_t n999{}; n999.type = ESHKOL_INT64; n999.int64_val = 999;

    eshkol_ast_t fn_add{}; fn_add.type = ESHKOL_VAR; fn_add.variable.id = const_cast<char*>("+");
    eshkol_ast_t fn_mul{}; fn_mul.type = ESHKOL_VAR; fn_mul.variable.id = const_cast<char*>("*");
    eshkol_ast_t fn_lt{};  fn_lt.type = ESHKOL_VAR;  fn_lt.variable.id = const_cast<char*>("<");

    eshkol_ast_t add1_args[2] = {n3, n4};
    eshkol_ast_t add1{}; add1.type = ESHKOL_OP; add1.operation.op = ESHKOL_CALL_OP;
    add1.operation.call_op.func = &fn_add; add1.operation.call_op.variables = add1_args; add1.operation.call_op.num_vars = 2;

    eshkol_ast_t lt_args[2] = {add1, n10};
    eshkol_ast_t lt{}; lt.type = ESHKOL_OP; lt.operation.op = ESHKOL_CALL_OP;
    lt.operation.call_op.func = &fn_lt; lt.operation.call_op.variables = lt_args; lt.operation.call_op.num_vars = 2;

    eshkol_ast_t mul_args[2] = {n6, n7};
    eshkol_ast_t mul{}; mul.type = ESHKOL_OP; mul.operation.op = ESHKOL_CALL_OP;
    mul.operation.call_op.func = &fn_mul; mul.operation.call_op.variables = mul_args; mul.operation.call_op.num_vars = 2;

    eshkol_ast_t reg{}; reg.type = ESHKOL_OP; reg.operation.op = ESHKOL_WITH_REGION_OP;
    reg.operation.with_region_op.body = &mul; reg.operation.with_region_op.num_body_exprs = 1;

    eshkol_ast_t add2_args[2] = {n1, n999};
    eshkol_ast_t add2{}; add2.type = ESHKOL_OP; add2.operation.op = ESHKOL_CALL_OP;
    add2.operation.call_op.func = &fn_add; add2.operation.call_op.variables = add2_args; add2.operation.call_op.num_vars = 2;

    eshkol_ast_t if_args[3] = {lt, reg, add2};
    eshkol_ast_t ifn{}; ifn.type = ESHKOL_OP; ifn.operation.op = ESHKOL_IF_OP;
    ifn.operation.call_op.variables = if_args; ifn.operation.call_op.num_vars = 3;

    HirElaborator elab;
    HirModule typed = elab.elaborate({ifn});
    HirVerifier verifier;
    check(verifier.verify(typed).ok, "typed HIR verifies");
    HirEraser eraser;
    HirModule erased = eraser.erase(typed);

    HirLowerLLVM ll;
    HirLowerVM vm;
    HirLowerLLVMResult ll_before = ll.lower_to_ir(erased, "before_opt");
    HirLowerVMResult vm_before = vm.lower_to_eskb(erased);

    HirOptimizer opt;
    HirOptStats stats{};
    HirModule optimized = opt.optimize(erased, &stats);

    check(stats.constants_folded >= 3, "folded (+ 3 4), (< 7 10), (* 6 7)");
    check(stats.branches_eliminated == 1, "eliminated dead else branch");
    check(stats.regions_elided >= 1, "elided pure scalar region/promotion");
    check(optimized.roots().size() == 1, "single root remains");
    const HirNode* root = optimized.node(optimized.roots()[0]);
    check(root && root->kind == HirKind::LiteralInt && root->int_val == 42,
          "entire program optimizes to LiteralInt(42)");
    check(stats.nodes_after < stats.nodes_before, "node count strictly reduced");

    HirLowerLLVMResult ll_after = ll.lower_to_ir(optimized, "after_opt");
    HirLowerVMResult vm_after = vm.lower_to_eskb(optimized);
    check(ll_after.ok && ll_after.instructions_emitted < ll_before.instructions_emitted,
          "LLVM IR instruction count strictly reduced");
    check(ll_after.ir_text.find("ret i64 42") != std::string::npos,
          "optimized LLVM IR directly emits `ret i64 42`");
    check(vm_after.ok && vm_after.instruction_count < vm_before.instruction_count,
          "ESKB v2 bytecode instruction count strictly reduced");
    check(vm_after.eskb_bytes.size() < vm_before.eskb_bytes.size(),
          "ESKB v2 binary size strictly reduced");

    std::printf("%s: hir_opt_test (passed=%d failed=%d | nodes %zu->%zu | llvm_insts %zu->%zu | eskb_bytes %zu->%zu)\n",
                g_fail == 0 ? "PASS" : "FAIL", g_pass, g_fail,
                stats.nodes_before, stats.nodes_after,
                ll_before.instructions_emitted, ll_after.instructions_emitted,
                vm_before.eskb_bytes.size(), vm_after.eskb_bytes.size());
    return g_fail == 0 ? 0 : 1;
}
