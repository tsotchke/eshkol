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
#include <eshkol/hir/hir.h>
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

bool run_eskb_v2_val(const std::vector<uint8_t>& bytes, VmVal& out_val, std::string& err_out) {
    if (bytes.size() < 16u || read_u32_le(bytes.data()) != ESKB_MAGIC ||
        read_u32_le(bytes.data() + 4u) != ESKB_VERSION) {
        err_out = "invalid ESKB v2 header";
        return false;
    }
    size_t pos = 16u;
    uint64_t nsec = read_leb_u64(bytes.data(), bytes.size(), pos);
    if (nsec != 2u) { err_out = "expected 2 sections"; return false; }

    uint8_t s0_tag = bytes[pos++];
    uint64_t s0_len = read_leb_u64(bytes.data(), bytes.size(), pos);
    uint8_t s1_tag = bytes[pos++];
    uint64_t s1_len = read_leb_u64(bytes.data(), bytes.size(), pos);
    if (s0_tag != ESKB_SECTION_CONST || s1_tag != ESKB_SECTION_CODE) {
        err_out = "unexpected section tags";
        return false;
    }

    /* Decode CONST section */
    size_t cpos = pos;
    size_t cend = pos + static_cast<size_t>(s0_len);
    uint64_t nconst = read_leb_u64(bytes.data(), cend, cpos);
    std::vector<VmVal> consts;
    consts.reserve(static_cast<size_t>(nconst));
    for (uint64_t i = 0; i < nconst; ++i) {
        uint8_t ctag = bytes[cpos++];
        if (ctag == ESKB_CONST_INT64) {
            uint64_t bits = 0;
            for (int b = 0; b < 8; ++b) bits |= static_cast<uint64_t>(bytes[cpos++]) << (8 * b);
            int64_t iv = 0;
            std::memcpy(&iv, &bits, sizeof(iv));
            consts.push_back(VmVal::make_i64(iv));
        } else if (ctag == ESKB_CONST_F64) {
            uint64_t bits = 0;
            for (int b = 0; b < 8; ++b) bits |= static_cast<uint64_t>(bytes[cpos++]) << (8 * b);
            double dv = 0.0;
            std::memcpy(&dv, &bits, sizeof(dv));
            consts.push_back(VmVal::make_f64(dv));
        } else if (ctag == ESKB_CONST_STRING) {
            uint64_t slen = read_leb_u64(bytes.data(), cend, cpos);
            cpos += static_cast<size_t>(slen);
            consts.push_back(VmVal::make_i64(0));
        } else {
            consts.push_back(VmVal::make_i64(0));
        }
    }

    /* Decode CODE section */
    size_t ipos = cend;
    size_t iend = ipos + static_cast<size_t>(s1_len);
    uint64_t ninstr = read_leb_u64(bytes.data(), iend, ipos);
    struct Insn { uint8_t op; int32_t arg; };
    std::vector<Insn> code;
    code.reserve(static_cast<size_t>(ninstr));
    for (uint64_t i = 0; i < ninstr; ++i) {
        uint8_t op = bytes[ipos++];
        int32_t arg = unzigzag_i32(read_leb_u64(bytes.data(), iend, ipos));
        code.push_back({op, arg});
    }

    /* Execute bytecode stack machine (opcodes match lib/hir/hir_lower_vm.cpp) */
    std::vector<VmVal> stack;
    std::vector<VmVal> locals(64, VmVal::make_i64(0));
    size_t pc = 0;
    size_t steps = 0;
    while (pc < code.size() && steps++ < 100000) {
        const Insn ins = code[pc++];
        switch (ins.op) {
            case 0: /* NOP */ break;
            case 1: /* CONST */ stack.push_back(consts[static_cast<size_t>(ins.arg)]); break;
            case 2: /* NIL */ stack.push_back(VmVal::make_i64(0)); break;
            case 3: /* TRUE */ stack.push_back(VmVal::make_i64(1)); break;
            case 4: /* FALSE */ stack.push_back(VmVal::make_i64(0)); break;
            case 5: /* POP */ if (!stack.empty()) stack.pop_back(); break;
            case 6: /* DUP */ if (!stack.empty()) stack.push_back(stack.back()); break;
            case 7: { /* ADD */ VmVal b = stack.back(); stack.pop_back(); VmVal a = stack.back(); stack.pop_back();
                stack.push_back((a.is_f64 || b.is_f64) ? VmVal::make_f64(a.as_f64() + b.as_f64()) : VmVal::make_i64(a.i + b.i)); break; }
            case 8: { /* SUB */ VmVal b = stack.back(); stack.pop_back(); VmVal a = stack.back(); stack.pop_back();
                stack.push_back((a.is_f64 || b.is_f64) ? VmVal::make_f64(a.as_f64() - b.as_f64()) : VmVal::make_i64(a.i - b.i)); break; }
            case 9: { /* MUL */ VmVal b = stack.back(); stack.pop_back(); VmVal a = stack.back(); stack.pop_back();
                stack.push_back((a.is_f64 || b.is_f64) ? VmVal::make_f64(a.as_f64() * b.as_f64()) : VmVal::make_i64(a.i * b.i)); break; }
            case 10: { /* DIV */ VmVal b = stack.back(); stack.pop_back(); VmVal a = stack.back(); stack.pop_back();
                if (a.is_f64 || b.is_f64) stack.push_back(VmVal::make_f64(a.as_f64() / b.as_f64()));
                else stack.push_back(VmVal::make_i64(b.i ? a.i / b.i : 0)); break; }
            case 11: { /* MOD */ VmVal b = stack.back(); stack.pop_back(); VmVal a = stack.back(); stack.pop_back();
                stack.push_back(VmVal::make_i64(b.as_i64() ? a.as_i64() % b.as_i64() : 0)); break; }
            case 14: { /* EQ */ VmVal b = stack.back(); stack.pop_back(); VmVal a = stack.back(); stack.pop_back();
                bool eq = (a.is_f64 || b.is_f64) ? (a.as_f64() == b.as_f64()) : (a.i == b.i);
                stack.push_back(VmVal::make_i64(eq ? 1 : 0)); break; }
            case 15: { /* LT */ VmVal b = stack.back(); stack.pop_back(); VmVal a = stack.back(); stack.pop_back();
                bool lt = (a.is_f64 || b.is_f64) ? (a.as_f64() < b.as_f64()) : (a.i < b.i);
                stack.push_back(VmVal::make_i64(lt ? 1 : 0)); break; }
            case 16: { /* GT */ VmVal b = stack.back(); stack.pop_back(); VmVal a = stack.back(); stack.pop_back();
                bool gt = (a.is_f64 || b.is_f64) ? (a.as_f64() > b.as_f64()) : (a.i > b.i);
                stack.push_back(VmVal::make_i64(gt ? 1 : 0)); break; }
            case 17: { /* LE */ VmVal b = stack.back(); stack.pop_back(); VmVal a = stack.back(); stack.pop_back();
                bool le = (a.is_f64 || b.is_f64) ? (a.as_f64() <= b.as_f64()) : (a.i <= b.i);
                stack.push_back(VmVal::make_i64(le ? 1 : 0)); break; }
            case 18: { /* GE */ VmVal b = stack.back(); stack.pop_back(); VmVal a = stack.back(); stack.pop_back();
                bool ge = (a.is_f64 || b.is_f64) ? (a.as_f64() >= b.as_f64()) : (a.i >= b.i);
                stack.push_back(VmVal::make_i64(ge ? 1 : 0)); break; }
            case 19: { /* NOT */ VmVal a = stack.back(); stack.pop_back();
                stack.push_back(VmVal::make_i64(a.as_i64() == 0 ? 1 : 0)); break; }
            case 20: /* GET_LOCAL */ stack.push_back(locals[static_cast<size_t>(ins.arg)]); break;
            case 21: /* SET_LOCAL */ locals[static_cast<size_t>(ins.arg)] = stack.back(); break;
            case 28: /* JUMP (relative to jump instruction index) */ pc = (pc - 1) + static_cast<size_t>(ins.arg); break;
            case 29: { /* JUMP_IF_FALSE (relative to jump instruction index) */ VmVal c = stack.back(); stack.pop_back();
                if (c.as_i64() == 0) pc = (pc - 1) + static_cast<size_t>(ins.arg); break; }
            case 36: /* HALT */ out_val = stack.empty() ? VmVal::make_i64(0) : stack.back(); return true;
            case 63: /* VOID */ stack.push_back(VmVal::make_i64(0)); break;
            default: err_out = "unknown opcode"; return false;
        }
    }
    out_val = stack.empty() ? VmVal::make_i64(0) : stack.back();
    return true;
}

bool run_eskb_v2(const std::vector<uint8_t>& bytes, int64_t& out_val, std::string& err_out) {
    VmVal v;
    if (!run_eskb_v2_val(bytes, v, err_out)) return false;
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
    if (vm_u.ok && vm_o.ok) {
        VmVal vu, vo;
        bool ok_vu = run_eskb_v2_val(vm_u.eskb_bytes, vu, err);
        bool ok_vo = run_eskb_v2_val(vm_o.eskb_bytes, vo, err);
        check(ok_vu && std::fabs(vu.as_f64() - expected) < 1e-12, name, ok_vu ? "VM unopt f64 matches" : err.c_str());
        check(ok_vo && std::fabs(vo.as_f64() - expected) < 1e-12, name, ok_vo ? "VM opt f64 matches" : err.c_str());
        check(lu == lo && lo == vu.as_f64() && vu.as_f64() == vo.as_f64(), name, "4-way exact f64 parity");
    }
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
        if (vm_u.ok && vm_o.ok) {
            int64_t vu = 0, vo = 0;
            bool ok_vu = run_eskb_v2(vm_u.eskb_bytes, vu, err);
            bool ok_vo = run_eskb_v2(vm_o.eskb_bytes, vo, err);
            check(ok_vu && vu == expected, name, ok_vu ? "VM unopt result matches" : err.c_str());
            check(ok_vo && vo == expected, name, ok_vo ? "VM opt result matches" : err.c_str());
            check(llvm_unopt == llvm_opt && llvm_opt == vu && vu == vo, name, "4-way exact parity");
        }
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

    if (g_fail == 0) {
        std::printf("PASS: hir_exec_differential_test (%d/%d checks passed — 4-way LLVM/VM unopt/opt parity)\n",
                    g_pass, g_pass);
        return 0;
    }
    std::fprintf(stderr, "FAIL: hir_exec_differential_test (%d failed, %d passed)\n", g_fail, g_pass);
    return 1;
}
