/*
 * mir_c11_differential_test.cpp — ADR-0067 Phase 2 + Phase 4 Verification Gate:
 *   1. Executable MIR Verifier invariants (SSA, CFG, arity, no_gc vs Managed)
 *   2. Eshkol Source -> Typed HIR -> Erased HIR -> Executable MIR -> ISO C11 AOT
 *      compiled with system C compiler (ZERO LLVM) -> native binary execution
 *   3. Differential parity against Production Hosted ESKB VM
 *   4. O(1)-stack 100,000-iteration self-tail-call verification in C11 AOT
 *
 * Copyright (C) tsotchke
 * SPDX-License-Identifier: MIT
 */

#include <eshkol/eshkol.h>
#include <eshkol/backend/vm.h>
#include <eshkol/hir/hir.h>
#include <eshkol/hir/hir_opt.h>
#include <eshkol/hir/hir_lower_vm.h>
#include <eshkol/mir/mir.h>
#include <eshkol/mir/hir_lower_mir.h>
#include <eshkol/mir/mir_lower_c11.h>
#include <eshkol/mir/mir_lower_eskb.h>
#include <eshkol/mir/mir_interactive.h>

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

using namespace eshkol::hir;
using namespace eshkol::mir;

static int g_pass = 0;
static int g_fail = 0;

#define CHECK(cond, msg)                                                      \
    do {                                                                      \
        if (cond) {                                                           \
            ++g_pass;                                                         \
        } else {                                                              \
            ++g_fail;                                                         \
            std::cerr << "FAIL [" << __LINE__ << "]: " << (msg) << "\n";      \
        }                                                                     \
    } while (0)

static std::vector<eshkol_ast_t> parse_source(const std::string& src) {
    std::istringstream iss(src);
    std::vector<eshkol_ast_t> forms;
    while (true) {
        eshkol_ast_t ast = eshkol_parse_next_ast_from_stream(iss);
        if (ast.type == ESHKOL_INVALID) break;
        forms.push_back(ast);
    }
    return forms;
}

static bool run_c11_aot(const std::string& c_src, const std::string& tag, std::string& out_stdout) {
    std::string c_path = "/tmp/eshkol_mir_c11_" + tag + ".c";
    std::string bin_path = "/tmp/eshkol_mir_c11_" + tag + ".out";
    std::string out_path = "/tmp/eshkol_mir_c11_" + tag + ".txt";
    {
        std::ofstream ofs(c_path);
        ofs << c_src;
        if (!ofs.good()) return false;
    }

    std::string inc_dir = ESHKOL_SOURCE_INC_DIR;
    std::string compile_cmd =
        "cc -std=c11 -O2 -Wall -Wextra -Werror -I\"" + inc_dir + "\" \"" +
        c_path + "\" -o \"" + bin_path + "\" -lm";
    int rc = std::system(compile_cmd.c_str());
    if (rc != 0) {
        std::cerr << "C11 compile failed (" << tag << "): " << compile_cmd << "\n";
        return false;
    }

    std::string run_cmd = "\"" + bin_path + "\" > \"" + out_path + "\"";
    rc = std::system(run_cmd.c_str());
    if (rc != 0) {
        std::cerr << "C11 native binary failed (" << tag << ") rc=" << rc << "\n";
        return false;
    }

    std::ifstream ifs(out_path);
    std::ostringstream oss;
    oss << ifs.rdbuf();
    out_stdout = oss.str();
    while (!out_stdout.empty() && (out_stdout.back() == '\n' || out_stdout.back() == '\r')) {
        out_stdout.pop_back();
    }
    std::remove(c_path.c_str());
    std::remove(bin_path.c_str());
    std::remove(out_path.c_str());
    return true;
}

static void check_differential_int(const std::string& tag, const std::string& src, int64_t expected) {
    auto forms = parse_source(src);
    CHECK(!forms.empty(), tag + ": parse non-empty");
    HirElaborator elab;
    HirModule mod = elab.elaborate(forms);
    HirVerifier hv;
    CHECK(hv.verify(mod).ok, tag + ": HIR verify");
    HirOptimizer opt;
    mod = opt.optimize(mod);
    HirEraser eraser;
    mod = eraser.erase(mod);

    /* Path 1: Executable MIR -> ISO C11 AOT -> Native binary (zero LLVM) */
    HirLowerMIR mir_lowerer;
    auto mres = mir_lowerer.lower(mod);
    CHECK(mres.ok, tag + ": HIR->MIR ok (" + mres.error + ")");
    if (!mres.ok) return;

    MirLowerC11 c11;
    auto cres = c11.emit(mres.module);
    CHECK(cres.ok, tag + ": MIR->C11 ok (" + cres.error + ")");
    if (!cres.ok) return;

    std::string c11_out;
    CHECK(run_c11_aot(cres.c_source, tag, c11_out), tag + ": C11 compile+run");
    CHECK(c11_out == std::to_string(expected),
          tag + ": C11 expected " + std::to_string(expected) + ", got '" + c11_out + "'");

    /* Path 2: Executable MIR -> Production Hosted ESKB VM (ADR-0067 Phase 3) */
    MirLowerESKB mir_eskb;
    auto vres = mir_eskb.emit(mres.module);
    CHECK(vres.ok, tag + ": MIR->ESKB ok (" + vres.error + ")");
    if (vres.ok) {
        EshkolVmHandle* h = eshkol_vm_load_chunk(vres.eskb_bytes.data(), vres.eskb_bytes.size());
        CHECK(h != nullptr && eshkol_vm_run(h) == 0, tag + ": MIR->VM run");
        if (h) {
            int64_t vm_val = -999999;
            CHECK(eshkol_vm_top_int64(h, &vm_val) == 0 && vm_val == expected,
                  tag + ": MIR->VM parity expected " + std::to_string(expected) +
                      ", got " + std::to_string(vm_val));
            eshkol_vm_release_chunk(h);
        }
    }
}

static void check_c11_float(const std::string& tag, const std::string& src, double expected) {
    auto forms = parse_source(src);
    CHECK(!forms.empty(), tag + ": parse non-empty");
    HirElaborator elab;
    HirModule mod = elab.elaborate(forms);
    HirVerifier hv;
    CHECK(hv.verify(mod).ok, tag + ": HIR verify");
    HirEraser eraser;
    mod = eraser.erase(mod);

    HirLowerMIR mir_lowerer;
    auto mres = mir_lowerer.lower(mod);
    CHECK(mres.ok, tag + ": HIR->MIR ok (" + mres.error + ")");
    if (!mres.ok) return;

    MirLowerC11 c11;
    auto cres = c11.emit(mres.module);
    CHECK(cres.ok, tag + ": MIR->C11 ok (" + cres.error + ")");
    if (!cres.ok) return;

    std::string c11_out;
    CHECK(run_c11_aot(cres.c_source, tag, c11_out), tag + ": C11 compile+run");
    double got = std::strtod(c11_out.c_str(), nullptr);
    CHECK(std::fabs(got - expected) < 1e-9,
          tag + ": C11 float expected " + std::to_string(expected) + ", got " + c11_out);

    /* Path 2: Executable MIR -> Production Hosted ESKB VM float parity */
    MirLowerESKB mir_eskb;
    auto vres = mir_eskb.emit(mres.module);
    CHECK(vres.ok, tag + ": MIR->ESKB float ok (" + vres.error + ")");
    if (vres.ok) {
        EshkolVmHandle* h = eshkol_vm_load_chunk(vres.eskb_bytes.data(), vres.eskb_bytes.size());
        CHECK(h != nullptr && eshkol_vm_run(h) == 0, tag + ": MIR->VM float run");
        if (h) {
            double vm_d = 0.0;
            CHECK(eshkol_vm_top_double(h, &vm_d) == 0 && std::fabs(vm_d - expected) < 1e-9,
                  tag + ": MIR->VM float parity expected " + std::to_string(expected) +
                      ", got " + std::to_string(vm_d));
            eshkol_vm_release_chunk(h);
        }
    }
}

static void test_interactive_runtime_phase5() {
    /* 1. Versioned BindingId dispatch table: Interactive hot-redef vs Sealed */
    MirBindingTable tbl;
    uint32_t e0 = tbl.epoch();
    BindingId b_inter = tbl.define("step", eshkol_mir_make_i64(1), BindingMode::Interactive);
    BindingId b_sealed = tbl.define("pi-int", eshkol_mir_make_i64(3), BindingMode::Sealed);
    CHECK(tbl.epoch() > e0, "Phase 5: define bumps binding epoch");
    CHECK(tbl.lookup("step") == b_inter, "Phase 5: lookup interactive binding");

    uint32_t e1 = tbl.epoch();
    std::string err;
    CHECK(tbl.redefine(b_inter, eshkol_mir_make_i64(42), nullptr, &err),
          "Phase 5: interactive hot-redef succeeds");
    CHECK(tbl.epoch() == e1 + 1 && tbl.get(b_inter)->version == 2 &&
              tbl.get(b_inter)->value.as.i64 == 42,
          "Phase 5: interactive hot-redef updates value, version, and epoch");

    CHECK(!tbl.redefine(b_sealed, eshkol_mir_make_i64(4), nullptr, &err),
          "Phase 5: sealed binding refuses hot-redef");
    CHECK(tbl.get(b_sealed)->value.as.i64 == 3, "Phase 5: sealed binding value unchanged");

    /* 2. Non-unwinding Conditions & Restarts (Common Lisp / Noesis) */
    MirConditionSystem cs;
    cs.push_restart(MirRestart{
        "use-value", "Supply replacement value",
        [](eshkol_mir_val_t arg) { return arg; }});
    cs.push_handler("division-by-zero",
                    [](const MirCondition&, MirConditionSystem& sys, MirSignalResult& out) {
                        if (sys.find_restart("use-value")) {
                            return sys.invoke_restart("use-value", eshkol_mir_make_i64(777), out);
                        }
                        return false;
                    });
    MirSignalResult sr = cs.signal(MirCondition{"division-by-zero", "divide by 0", eshkol_mir_make_i64(0)});
    CHECK(sr.handled && sr.invoked_restart == "use-value" && sr.value.as.i64 == 777,
          "Phase 5: non-unwinding signal invokes use-value restart");
    cs.pop_handler();
    cs.pop_restart();

    /* 3. Logical Activation Record stack capture */
    eshkol_mir_frame_t root_frame{0, 1, 10, 0, 1, 1, 1, 1, "__main__", nullptr};
    eshkol_mir_frame_t leaf_frame{1, 2, 42, 1, 2, 12, 4, 1, "sum-loop", &root_frame};
    eshkol_mir_ctx_t ctx{ESHKOL_MIR_ABI_VERSION, tbl.epoch(), &leaf_frame, nullptr, {false, nullptr, 0, {{0}}}, nullptr};
    auto frames = capture_logical_stack(&ctx);
    CHECK(frames.size() == 2 && frames[0].function_name == "sum-loop" &&
              frames[1].function_name == "__main__" && frames[0].no_gc,
          "Phase 5: logical activation record stack capture");
}

static void test_mir_verifier_invariants() {
    /* 1. ADR-0067 Section 4.1: no_gc function MUST reject Managed allocation */
    MirModule mod;
    MirFunction fn;
    fn.name = "bad_nogc";
    fn.no_gc = true;
    fn.return_type = MirType::I64;
    MirBlockId bb = fn.add_block("entry");
    MirInstr alloc_ins;
    alloc_ins.result = fn.fresh_value();
    alloc_ins.op = MirOp::Alloc;
    alloc_ins.type = MirType::Ptr;
    alloc_ins.alloc_domain = MirAllocDomain::Managed;
    fn.blocks[bb].instrs.push_back(alloc_ins);
    MirInstr c0;
    c0.result = fn.fresh_value();
    c0.op = MirOp::ConstI64;
    c0.type = MirType::I64;
    c0.imm_i64 = 0;
    fn.blocks[bb].instrs.push_back(c0);
    fn.blocks[bb].term.kind = MirTermKind::Return;
    fn.blocks[bb].term.values = {c0.result};
    mod.add_function(fn);

    MirVerifier verifier;
    auto vr = verifier.verify(mod);
    CHECK(!vr.ok, "MirVerifier must reject Managed allocation inside no_gc function");

    /* Flipping no_gc = false allows Managed allocation */
    mod.functions[0].no_gc = false;
    auto vr2 = verifier.verify(mod);
    CHECK(vr2.ok, "MirVerifier allows Managed allocation when no_gc=false");

    /* 2. Invalid jump target rejected */
    mod.functions[0].blocks[0].term.kind = MirTermKind::Jump;
    mod.functions[0].blocks[0].term.target_then = 999;
    auto vr3 = verifier.verify(mod);
    CHECK(!vr3.ok, "MirVerifier must reject out-of-range jump target");

    /* 3. Dialect truthiness ABI contracts (ADR-0067 Section 4.2) */
    CHECK(eshkol_mir_is_truthy_scheme(eshkol_mir_make_i64(0)) == true,
          "Scheme truthiness: 0 is truthy");
    CHECK(eshkol_mir_is_truthy_scheme(eshkol_mir_make_bool(false)) == false,
          "Scheme truthiness: #f is falsy");
    eshkol_mir_val_t cl_nil = eshkol_mir_make_unit();
    cl_nil.tag = ESHKOL_MIR_TAG_CL_NIL;
    CHECK(eshkol_mir_is_truthy_cl(cl_nil) == false, "CL truthiness: CL:NIL is falsy");
    CHECK(eshkol_mir_is_truthy_cl(eshkol_mir_make_bool(false)) == true,
          "CL truthiness: Scheme #f is distinct from CL:NIL");
    eshkol_mir_val_t clj_nil = eshkol_mir_make_unit();
    clj_nil.tag = ESHKOL_MIR_TAG_CLJ_NIL;
    CHECK(eshkol_mir_is_truthy_clj(clj_nil) == false, "Clj truthiness: nil is falsy");
    CHECK(eshkol_mir_is_truthy_clj(eshkol_mir_make_bool(false)) == false,
          "Clj truthiness: false is falsy");
}

int main() {
    test_mir_verifier_invariants();
    test_interactive_runtime_phase5();

    /* Differential tests: MIR->C11 AOT vs Production Hosted ESKB VM */
    check_differential_int("arith_basic", "(+ (* 6 7) (- 10 3))", 49);
    check_differential_int("scheme_truthy_zero", "(if 0 42 99)", 42);
    check_differential_int("scheme_falsy_false", "(if #f 42 99)", 99);
    check_differential_int("let_and_set", "(let ((x 10)) (set! x (+ x 25)) (* x 2))", 70);
    check_differential_int("quot_rem", "(+ (quotient 17 5) (remainder 17 5))", 5);
    check_differential_int("nested_if", "(let ((a 7)) (if (< a 5) 1 (if (= a 7) 100 200)))", 100);

    /* Functions, recursion & 100,000-iteration O(1)-stack self-tail-recursion in C11 AOT! */
    check_differential_int(
        "recursive_fact",
        "(define (fact n) (if (<= n 1) 1 (* n (fact (- n 1))))) (fact 10)",
        3628800);
    check_differential_int(
        "tail_rec_100k",
        "(define (sum-loop n acc) (if (= n 0) acc (sum-loop (- n 1) (+ acc n)))) (sum-loop 100000 0)",
        5000050000LL);
    /* Mutual tail recursion (100,000 depth via O(1)-stack trampoline in C11 + OP_TAIL_CALL in VM!) */
    check_differential_int(
        "mutual_tail_100k",
        "(define (my-even n) (if (= n 0) 1 (my-odd (- n 1)))) "
        "(define (my-odd n) (if (= n 0) 0 (my-even (- n 1)))) "
        "(+ (my-even 100000) (* 10 (my-odd 99999)))",
        11);

    /* Float math in C11 AOT */
    check_c11_float("float_sqrt", "(+ (sqrt 9.0) (* 2.5 4.0))", 13.0);

    if (g_fail == 0) {
        std::cout << "PASS: mir_c11_differential_test (" << g_pass << " checks)\n";
        return 0;
    }
    std::cerr << "FAIL: mir_c11_differential_test (" << g_fail << " failed, " << g_pass << " passed)\n";
    return 1;
}
