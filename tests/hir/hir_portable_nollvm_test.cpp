/*
 * hir_portable_nollvm_test.cpp — ADR-0067 Phase 1 verification test.
 *
 * Built and linked with ZERO LLVM headers or libraries (-DESHKOL_ENABLE_LLVM=OFF).
 * Verifies real Eshkol source -> Parser -> Typed HIR -> HirOptimizer -> HirEraser ->
 * HirLowerVM -> production ESKB -> production VM execution (eskb_reader.c + vm_run.c),
 * plus offline embedded doc query verification.
 *
 * Copyright (C) tsotchke
 * SPDX-License-Identifier: MIT
 */

#include <eshkol/eshkol.h>
#include <eshkol/backend/vm.h>
#include <eshkol/core/doc_query.h>
#include <eshkol/hir/hir.h>
#include <eshkol/hir/hir_diff_net.h>
#include <eshkol/hir/hir_opt.h>
#include <eshkol/hir/hir_lower_vm.h>

#include <cmath>
#include <cstdio>
#include <cstdint>
#include <sstream>
#include <string>
#include <vector>

using namespace eshkol::hir;

namespace {

int g_pass = 0;
int g_fail = 0;

void check(bool cond, const char* name) {
    if (cond) {
        ++g_pass;
    } else {
        ++g_fail;
        std::fprintf(stderr, "FAIL [%s]\n", name);
    }
}

std::vector<eshkol_ast_t> parse_program(const std::string& src) {
    std::istringstream iss(src);
    std::vector<eshkol_ast_t> forms;
    while (true) {
        eshkol_ast_t ast = eshkol_parse_next_ast_from_stream(iss);
        if (ast.type == ESHKOL_INVALID) break;
        forms.push_back(ast);
    }
    return forms;
}

void run_int_case(const char* name, const std::string& src, int64_t expected) {
    auto forms = parse_program(src);
    check(!forms.empty(), name);
    if (forms.empty()) return;

    HirElaborator elab;
    HirModule mod = elab.elaborate(forms);
    HirVerifier verifier;
    check(verifier.verify(mod).ok, name);

    HirOptimizer opt;
    mod = opt.optimize(mod);
    HirEraser eraser;
    mod = eraser.erase(mod);

    HirLowerVM lowerer;
    auto res = lowerer.lower_to_eskb(mod);
    check(res.ok, name);
    if (!res.ok) return;

    EshkolVmHandle* h = eshkol_vm_load_chunk(res.eskb_bytes.data(), res.eskb_bytes.size());
    check(h != nullptr, name);
    if (!h) return;
    check(eshkol_vm_run(h) == 0, name);
    int64_t got = 0;
    check(eshkol_vm_top_int64(h, &got) == 0 && got == expected, name);
    eshkol_vm_release_chunk(h);
}

void run_f64_case(const char* name, const std::string& src, double expected) {
    auto forms = parse_program(src);
    check(!forms.empty(), name);
    if (forms.empty()) return;

    HirElaborator elab;
    HirModule mod = elab.elaborate(forms);
    HirOptimizer opt;
    mod = opt.optimize(mod);
    HirEraser eraser;
    mod = eraser.erase(mod);

    HirLowerVM lowerer;
    auto res = lowerer.lower_to_eskb(mod);
    check(res.ok, name);
    if (!res.ok) return;

    EshkolVmHandle* h = eshkol_vm_load_chunk(res.eskb_bytes.data(), res.eskb_bytes.size());
    check(h != nullptr, name);
    if (!h) return;
    check(eshkol_vm_run(h) == 0, name);
    double got = 0.0;
    check(eshkol_vm_top_double(h, &got) == 0 && std::fabs(got - expected) < 1e-12, name);
    eshkol_vm_release_chunk(h);
}

}  // namespace

int main() {
    run_int_case("arith_basic", "(+ (* 6 7) (- 10 10))", 42);
    run_int_case("scheme_truthiness_zero", "(if 0 42 99)", 42);
    run_int_case("let_nested", "(let ((a 10)) (let ((b 32)) (+ a b)))", 42);
    run_int_case("cond_multi", "(let ((x 2)) (cond ((= x 1) 10) ((= x 2) 42) (else 99)))", 42);
    run_int_case("case_match", "(let ((x 2)) (case x ((1 3) 10) ((2 4) 42) (else 99)))", 42);
    run_int_case("quotient_const", "(+ (quotient 85 2) 0)", 42);
    run_int_case("remainder_const", "(+ (remainder 47 10) 35)", 42);
    run_f64_case("f64_let_branch", "(let ((x 3.5) (y 2.0)) (if (< y x) (* x y) 0.0))", 7.0);

    /* Fail-closed checks in LLVM-free build */
    {
        auto forms = parse_program("(unknown-nollvm-fn 1 2)");
        HirElaborator elab;
        HirEraser eraser;
        HirModule m = eraser.erase(elab.elaborate(forms));
        HirLowerVM vm_l;
        auto vr = vm_l.lower_to_eskb(m);
        check(!vr.ok && vr.error.find("unsupported call") != std::string::npos, "fail_closed_vm_call");
    }

    /* Offline introspective doc pack works with zero LLVM */
    const char* h = eshkol_cli_doc_pack_hash();
    check(h != nullptr && h[0] != '\0', "doc_pack_hash_present");

    if (g_fail == 0) {
        std::printf("PASS: hir_portable_nollvm_test (%d/%d checks passed — 100%% LLVM-free)\n", g_pass, g_pass);
        return 0;
    }
    std::fprintf(stderr, "FAIL: hir_portable_nollvm_test (%d failed, %d passed)\n", g_fail, g_pass);
    return 1;
}
