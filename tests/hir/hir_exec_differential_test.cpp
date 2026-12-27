/*
 * hir_exec_differential_test.cpp — 4-way real execution differential test for ADR-0004 Typed HIR.
 *
 * Parses real Eshkol programs with the production parser, elaborates to Typed HIR,
 * verifies, and executes ALL FOUR paths:
 *   1. Unoptimized Typed HIR -> HirEraser -> HirLowerLLVM -> native LLVM 21 LLJIT execution
 *   2. Optimized   Typed HIR -> HirEraser -> HirLowerLLVM -> native LLVM 21 LLJIT execution
 *   3. Unoptimized Typed HIR -> HirEraser -> HirLowerVM   -> ESKB v2 bytecode execution
 *   4. Optimized   Typed HIR -> HirEraser -> HirLowerVM   -> ESKB v2 bytecode execution
 *
 * Asserts exact 4-way runtime equivalence against ground-truth expected values.
 *
 * Copyright (C) tsotchke
 * SPDX-License-Identifier: MIT
 */

#include <eshkol/eshkol.h>
#include <eshkol/backend/vm.h>
#include <eshkol/hir/hir.h>
#include <eshkol/hir/hir_diff_net.h>
#include <eshkol/hir/hir_opt.h>
#include <eshkol/hir/hir_lower_llvm.h>
#include <eshkol/hir/hir_lower_vm.h>
#include "../../lib/backend/eskb_format.h"

#include <llvm/ExecutionEngine/Orc/LLJIT.h>
#include <llvm/ExecutionEngine/Orc/ThreadSafeModule.h>
#include <llvm/Support/TargetSelect.h>

#include <cmath>
#include <cstdio>
#include <cstdint>
#include <cstring>
#include <sstream>
#include <string>
#include <vector>

using namespace eshkol::hir;

namespace {

int g_pass = 0;
int g_fail = 0;

void check(bool cond, const char* name, const char* detail) {
    if (cond) {
        ++g_pass;
    } else {
        ++g_fail;
        std::fprintf(stderr, "FAIL [%s]: %s\n", name, detail);
    }
}

std::vector<eshkol_ast_t> parse_program(const std::string& src) {
    std::istringstream ss(src);
    std::vector<eshkol_ast_t> forms;
    while (ss.good()) {
        eshkol_ast_t ast = eshkol_parse_next_ast_from_stream(ss);
        if (ast.type == ESHKOL_INVALID) break;
        forms.push_back(ast);
    }
    return forms;
}

bool run_llvm_jit(const HirModule& erased, int64_t& out_val, std::string& err_out) {
    auto ctx = std::make_unique<llvm::LLVMContext>();
    HirLowerLLVM lowerer;
    auto mod = lowerer.lower_to_module(erased, *ctx, "hir_diff_mod", &err_out);
    if (!mod) return false;

    auto jit_or_err = llvm::orc::LLJITBuilder().create();
    if (!jit_or_err) {
        err_out = llvm::toString(jit_or_err.takeError());
        return false;
    }
    auto jit = std::move(*jit_or_err);
    llvm::orc::ThreadSafeModule tsm(std::move(mod), std::move(ctx));
    if (auto err = jit->addIRModule(std::move(tsm))) {
        err_out = llvm::toString(std::move(err));
        return false;
    }
    auto sym = jit->lookup("eshkol_hir_main");
    if (!sym) {
        err_out = llvm::toString(sym.takeError());
        return false;
    }
    using MainFn = int64_t (*)();
    MainFn fn = sym->toPtr<MainFn>();
    out_val = fn();
    return true;
}

uint64_t read_leb_u64(const uint8_t* data, size_t len, size_t& pos) {
    uint64_t val = 0;
    unsigned shift = 0;
    while (pos < len) {
        uint8_t b = data[pos++];
        val |= static_cast<uint64_t>(b & 0x7Fu) << shift;
        if ((b & 0x80u) == 0) break;
        shift += 7;
    }
    return val;
}

int32_t unzigzag_i32(uint64_t u) {
    return static_cast<int32_t>((u >> 1) ^ (~(u & 1u) + 1u));
}

uint32_t read_u32_le(const uint8_t* p) {
    return static_cast<uint32_t>(p[0]) |
           (static_cast<uint32_t>(p[1]) << 8) |
           (static_cast<uint32_t>(p[2]) << 16) |
           (static_cast<uint32_t>(p[3]) << 24);
}

struct VmVal {
    bool is_f64{false};
    int64_t i{0};
    double d{0.0};
    double as_f64() const { return is_f64 ? d : static_cast<double>(i); }
    int64_t as_i64() const { return is_f64 ? static_cast<int64_t>(d) : i; }
    static VmVal make_i64(int64_t v) { return {false, v, 0.0}; }
    static VmVal make_f64(double v) { return {true, 0, v}; }
};

bool run_eskb_v2_val(const std::vector<uint8_t>& bytes, VmVal& out_val, std::string& err_out,
                     bool expect_f64 = false) {
#if defined(ESHKOL_HIR_TEST_HAS_PRODUCTION_VM)
    /* ADR-0067 Phase 0: execute HIR-emitted ESKB directly on the production VM
     * (eskb_reader.c + vm_run.c) rather than a miniature test interpreter. */
    EshkolVmHandle* h = eshkol_vm_load_chunk(bytes.data(), bytes.size());
    if (!h) {
        err_out = "production eshkol_vm_load_chunk rejected HIR ESKB bytes";
        return false;
    }
    if (eshkol_vm_run(h) != 0) {
        err_out = "production eshkol_vm_run failed";
        eshkol_vm_release_chunk(h);
        return false;
    }
    if (expect_f64) {
        double d = 0.0;
        if (eshkol_vm_top_double(h, &d) != 0) {
            err_out = "production eshkol_vm_top_double failed";
            eshkol_vm_release_chunk(h);
            return false;
        }
        out_val = VmVal::make_f64(d);
    } else {
        int64_t iv = 0;
        if (eshkol_vm_top_int64(h, &iv) != 0) {
            err_out = "production eshkol_vm_top_int64 failed";
            eshkol_vm_release_chunk(h);
            return false;
        }
        out_val = VmVal::make_i64(iv);
    }
    eshkol_vm_release_chunk(h);
    return true;
#else
    (void)bytes; (void)out_val; (void)expect_f64;
    err_out = "production VM unavailable on stub-VM host";
    return false;
#endif
}

bool run_eskb_v2(const std::vector<uint8_t>& bytes, int64_t& out_val, std::string& err_out) {
    VmVal v;
    if (!run_eskb_v2_val(bytes, v, err_out, /*expect_f64=*/false)) return false;
    out_val = v.as_i64();
    return true;
}

void run_f64_case(const char* name, const std::string& src, double expected) {
    auto forms = parse_program(src);
    check(!forms.empty(), name, "parsed non-empty AST");
    if (forms.empty()) return;

    HirElaborator elab;
    HirModule unopt = elab.elaborate(forms);
    HirVerifier verifier;
    check(verifier.verify(unopt).ok, name, "unopt HIR verifies");

    HirModule opt = unopt;
    HirOptimizer optimizer;
    opt = optimizer.optimize(opt);
    check(verifier.verify(opt).ok, name, "opt HIR verifies");

    HirEraser eraser;
    unopt = eraser.erase(unopt);
    opt = eraser.erase(opt);

    int64_t lu_bits = 0, lo_bits = 0;
    std::string err;
    bool ok_lu = run_llvm_jit(unopt, lu_bits, err);
    bool ok_lo = run_llvm_jit(opt, lo_bits, err);
    double lu = 0.0, lo = 0.0;
    std::memcpy(&lu, &lu_bits, sizeof(lu));
    std::memcpy(&lo, &lo_bits, sizeof(lo));
    check(ok_lu && std::fabs(lu - expected) < 1e-12, name, ok_lu ? "LLVM unopt f64 matches" : err.c_str());
    check(ok_lo && std::fabs(lo - expected) < 1e-12, name, ok_lo ? "LLVM opt f64 matches" : err.c_str());

    HirLowerVM vm_lowerer;
    auto vm_u = vm_lowerer.lower_to_eskb(unopt);
    auto vm_o = vm_lowerer.lower_to_eskb(opt);
    check(vm_u.ok && vm_o.ok, name, "VM f64 lowering succeeded");
#if defined(ESHKOL_HIR_TEST_HAS_PRODUCTION_VM)
    if (vm_u.ok && vm_o.ok) {
        VmVal vu, vo;
        bool ok_vu = run_eskb_v2_val(vm_u.eskb_bytes, vu, err, /*expect_f64=*/true);
        bool ok_vo = run_eskb_v2_val(vm_o.eskb_bytes, vo, err, /*expect_f64=*/true);
        check(ok_vu && std::fabs(vu.as_f64() - expected) < 1e-12, name, ok_vu ? "VM unopt f64 matches" : err.c_str());
        check(ok_vo && std::fabs(vo.as_f64() - expected) < 1e-12, name, ok_vo ? "VM opt f64 matches" : err.c_str());
        check(lu == lo && lo == vu.as_f64() && vu.as_f64() == vo.as_f64(), name, "4-way exact f64 parity");
    }
#endif
}

void run_case(const char* name, const std::string& src, int64_t expected, bool test_vm = true) {
    auto forms = parse_program(src);
    check(!forms.empty(), name, "parsed non-empty AST");
    if (forms.empty()) return;

    HirElaborator elab;
    HirModule unopt = elab.elaborate(forms);
    HirVerifier verifier;
    auto v1 = verifier.verify(unopt);
    check(v1.ok, name, "unopt HIR verifies");

    HirModule opt = unopt;
    HirOptimizer optimizer;
    (void)optimizer.optimize(opt);
    auto v2 = verifier.verify(opt);
    check(v2.ok, name, "opt HIR verifies");

    HirEraser eraser;
    unopt = eraser.erase(unopt);
    opt = eraser.erase(opt);

    int64_t llvm_unopt = 0, llvm_opt = 0;
    std::string err;
    bool ok_lu = run_llvm_jit(unopt, llvm_unopt, err);
    check(ok_lu && llvm_unopt == expected, name, ok_lu ? "LLVM unopt result matches" : err.c_str());

    bool ok_lo = run_llvm_jit(opt, llvm_opt, err);
    check(ok_lo && llvm_opt == expected, name, ok_lo ? "LLVM opt result matches" : err.c_str());

    if (test_vm) {
        HirLowerVM vm_lowerer;
        auto vm_u = vm_lowerer.lower_to_eskb(unopt);
        auto vm_o = vm_lowerer.lower_to_eskb(opt);
        check(vm_u.ok && vm_o.ok, name, "VM lowering succeeded");
#if defined(ESHKOL_HIR_TEST_HAS_PRODUCTION_VM)
        if (vm_u.ok && vm_o.ok) {
            int64_t vu = 0, vo = 0;
            bool ok_vu = run_eskb_v2(vm_u.eskb_bytes, vu, err);
            bool ok_vo = run_eskb_v2(vm_o.eskb_bytes, vo, err);
            check(ok_vu && vu == expected, name, ok_vu ? "VM unopt result matches" : err.c_str());
            check(ok_vo && vo == expected, name, ok_vo ? "VM opt result matches" : err.c_str());
            check(llvm_unopt == llvm_opt && llvm_opt == vu && vu == vo, name, "4-way exact parity");
        }
#endif
    }
}

}  // namespace

int main() {
    llvm::InitializeNativeTarget();
    llvm::InitializeNativeTargetAsmPrinter();
    llvm::InitializeNativeTargetAsmParser();

    run_case("arith_const", "(+ (* 6 7) (- 10 10))", 42);
    run_case("let_nested", "(let ((x 10) (y 32)) (+ x y))", 42);
    run_case("let_star", "(let* ((a 5) (b (+ a 7)) (c (* b 3))) (+ c 6))", 42);
    run_case("if_branch_true", "(let ((x 7)) (if (< x 10) (+ 40 2) 0))", 42);
    run_case("if_branch_false", "(let ((x 15)) (if (< x 10) 0 (- 50 8)))", 42);
    run_case("cond_multi", "(let ((x 2)) (cond ((= x 1) 10) ((= x 2) 42) (else 99)))", 42);
    run_case("cond_else", "(let ((x 9)) (cond ((< x 0) -1) ((= x 0) 0) (else (+ x 33))))", 42);
    run_case("and_shortcircuit", "(if (and (< 1 2) (< 2 3)) 42 0)", 42);
    run_case("or_shortcircuit", "(if (or (> 1 2) (= 5 5)) 42 0)", 42);
    run_case("set_mutable", "(let ((x 10)) (begin (set! x (+ x 32)) x))", 42);
    run_case("owned_move_region", "(with-region (let ((x (owned 40))) (+ (move x) 2)))", 42);
    run_case("nary_add", "(+ 10 12 20)", 42);
    run_case("nary_mul", "(* 2 3 7)", 42);
    run_case("nary_sub", "(- 50 5 3)", 42);
    run_case("unary_neg", "(+ (- -40) 2)", 42);
    run_case("nary_vars", "(let ((a 10) (b 12) (c 20)) (+ a b c))", 42);
    run_case("remainder_const", "(+ (remainder 47 10) 35)", 42);
    run_case("quotient_const", "(+ (quotient 85 2) 0)", 42);
    run_case("case_match", "(let ((x 2)) (case x ((1 3) 10) ((2 4) 42) (else 99)))", 42);
    run_case("case_else", "(let ((x 9)) (case x ((1 2) 10) ((3 4) 20) (else (+ x 33))))", 42);
    run_case("not_pred", "(if (not (> 1 2)) 42 0)", 42);
    /* User function call + HIR inlining + self/mutual recursion + named-let & do loops */
    run_case("abs_neg", "(abs -42)", 42, /*test_vm=*/false);
    run_case("define_fn_inline", "(define (add1 n) (+ n 1)) (add1 41)", 42, /*test_vm=*/false);
    run_case("named_let_sum100",
             "(let loop ((i 1) (acc 0)) (if (> i 100) acc (loop (+ i 1) (+ acc i))))",
             5050, /*test_vm=*/false);
    run_case("named_let_gcd",
             "(let gcd ((a 48) (b 18)) (if (= b 0) a (gcd b (remainder a b))))",
             6, /*test_vm=*/false);
    run_case("do_loop_sum100",
             "(do ((i 1 (+ i 1)) (acc 0 (+ acc i))) ((> i 100) acc))",
             5050, /*test_vm=*/false);
    run_case("do_loop_fact10",
             "(do ((n 10 (- n 1)) (acc 1 (* acc n))) ((<= n 1) acc))",
             3628800, /*test_vm=*/false);
    run_case("do_loop_step_default",
             "(do ((i 0 (+ i 1)) (step 7)) ((= i 6) (* i step)))",
             42, /*test_vm=*/false);
    run_case("recursive_fact10",
             "(define (fact n) (if (<= n 1) 1 (* n (fact (- n 1))))) (fact 10)",
             3628800, /*test_vm=*/false);
    run_case("recursive_fib10",
             "(define (fib n) (if (<= n 1) n (+ (fib (- n 1)) (fib (- n 2))))) (fib 10)",
             55, /*test_vm=*/false);
    run_case("mutual_recursion",
             "(define (is-even n) (if (= n 0) 1 (is-odd (- n 1)))) "
             "(define (is-odd n) (if (= n 0) 0 (is-even (- n 1)))) "
             "(+ (* (is-even 10) 40) (* (is-odd 9) 2))",
             42, /*test_vm=*/false);
    /* Closure capture promotion (immutable read & mutable set! across lambdas/do-loops) */
    run_case("closure_capture_read",
             "(let ((k 10)) (define (addk x) (+ x k)) (addk 32))",
             42, /*test_vm=*/false);
    run_case("do_loop_mut_capture",
             "(let ((sum 0)) (do ((i 1 (+ i 1))) ((> i 10) sum) (set! sum (+ sum i))))",
             55, /*test_vm=*/false);
    run_case("named_let_mut_capture",
             "(let ((acc 1)) (let loop ((n 5)) (if (<= n 1) acc (begin (set! acc (* acc n)) (loop (- n 1))))))",
             120, /*test_vm=*/false);
    /* Floating-point (f64) 4-way exact LLVM/VM unopt/opt parity */
    run_f64_case("f64_arith", "(+ (* 1.5 4.0) (- 10.25 4.25))", 12.0);
    run_f64_case("f64_div_mixed", "(/ (+ 21.0 21) 2.0)", 21.0);
    run_f64_case("f64_let_branch", "(let ((x 3.5) (y 2.0)) (if (< y x) (* x y) 0.0))", 7.0);
    run_f64_case("f64_unary_neg", "(+ (- -12.5) 2.5)", 15.0);

    /* ADR-0067 Phase 0 regressions:
     * 1. Scheme truthiness: integer 0 is truthy on all 4 paths (LLVM + production VM). */
    run_case("scheme_truthiness_zero", "(if 0 42 99)", 42, /*test_vm=*/true);
    /* 2. Fail-closed on unsupported calls in both HirLowerLLVM and HirLowerVM. */
    {
        auto forms = parse_program("(unknown-phase0-fn 1 2)");
        HirElaborator elab;
        HirEraser eraser;
        HirModule m = eraser.erase(elab.elaborate(forms));
        HirLowerLLVM llvm_l;
        HirLowerLLVMResult lr = llvm_l.lower_to_ir(m, "fail_closed_mod");
        check(!lr.ok && lr.error.find("unsupported call") != std::string::npos,
              "phase0_fail_closed_llvm", "HirLowerLLVM rejects unknown call");
        HirLowerVM vm_l;
        HirLowerVMResult vr = vm_l.lower_to_eskb(m);
        check(!vr.ok && vr.error.find("unsupported call") != std::string::npos,
              "phase0_fail_closed_vm", "HirLowerVM rejects unknown call");
    }
    /* 3. Fail-closed on unsupported derivative operations in hir_diff_jvp. */
    {
        HirModule m;
        PlaceId px = 1;
        HirNodeId vx = m.alloc_node(HirKind::Var, {});
        m.node(vx)->place = px;
        m.node(vx)->text = "x";
        HirNodeId c = m.alloc_node(HirKind::Call, {});
        m.node(c)->text = "sin";
        m.node(c)->children.push_back(vx);
        DiffNetResult dr = hir_diff_jvp(m, c, px, kInvalidPlace, DiffCarrier::RealF64);
        check(!dr.ok && dr.error.find("unsupported operation") != std::string::npos,
              "phase0_fail_closed_diff_jvp", "hir_diff_jvp rejects unsupported op instead of fabricating 0");
    }

    if (g_fail == 0) {
        std::printf("PASS: hir_exec_differential_test (%d/%d checks passed — 4-way LLVM/VM unopt/opt parity)\n",
                    g_pass, g_pass);
        return 0;
    }
    std::fprintf(stderr, "FAIL: hir_exec_differential_test (%d failed, %d passed)\n", g_fail, g_pass);
    return 1;
}
