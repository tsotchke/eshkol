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

static bool run_c11_aot_ex(const std::string& c_src,
                           const std::string& tag,
                           std::string& out_stdout,
                           int& out_exit_code) {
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
#ifdef WEXITSTATUS
    out_exit_code = WIFEXITED(rc) ? WEXITSTATUS(rc) : rc;
#else
    out_exit_code = (rc >> 8) & 0xFF;
#endif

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

static bool run_c11_aot(const std::string& c_src, const std::string& tag, std::string& out_stdout) {
    int ec = -1;
    if (!run_c11_aot_ex(c_src, tag, out_stdout, ec)) return false;
    if (ec != 0) {
        std::cerr << "C11 native binary failed (" << tag << ") exit=" << ec << "\n";
        return false;
    }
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

static void test_fieldbook_compare_kernel_c11() {
    static const char* kCompareKernel = R"ESK(
(define scale-factor 1000000)
(define max-coordinate 999999999999999)
(define (refuse)
  (display "{\"schema\":\"fieldbook.compare/1\",\"status\":\"invalid\"}")
  (newline)
  (exit 2))
(define (magnitude n) (if (< n 0) (- 0 n) n))
(define (valid-micro? n)
  (and (integer? n) (<= (magnitude n) max-coordinate)))
(define n-points (vector-length x-ref))
(define (valid-grid? i)
  (if (= i n-points) #t
      (and (valid-micro? (vector-ref x-ref i))
           (valid-micro? (vector-ref x-new i))
           (= (vector-ref x-ref i) (vector-ref x-new i))
           (or (= i 0) (< (vector-ref x-ref (- i 1)) (vector-ref x-ref i)))
           (valid-micro? (vector-ref y-ref i))
           (valid-micro? (vector-ref y-new i))
           (valid-grid? (+ i 1)))))
(unless (and (>= n-points 2) (<= n-points 60)
             (= (vector-length x-new) n-points)
             (= (vector-length y-ref) n-points)
             (= (vector-length y-new) n-points)
             (valid-micro? atol) (>= atol 0)
             (integer? rtol) (>= rtol 0) (<= rtol scale-factor)
             (valid-grid? 0))
  (refuse))
(define (allowance y)
  (let ((a (magnitude y)))
    (+ atol (* (quotient a scale-factor) rtol)
       (quotient (* (remainder a scale-factor) rtol) scale-factor))))
(define (delta-at i) (- (vector-ref y-new i) (vector-ref y-ref i)))
(define (excess-at i)
  (- (magnitude (delta-at i)) (allowance (vector-ref y-ref i))))
(define (count-changes i)
  (if (= i n-points) 0
      (+ (if (> (excess-at i) 0) 1 0) (count-changes (+ i 1)))))
(define (first-change i)
  (cond ((= i n-points) -1)
        ((> (excess-at i) 0) i)
        (else (first-change (+ i 1)))))
(define (worst-change i best)
  (if (= i n-points) best
      (worst-change (+ i 1) (if (> (excess-at i) (excess-at best)) i best))))
(define (write-rows i)
  (when (< i n-points)
    (when (> i 0) (display ","))
    (display "[") (display (vector-ref x-ref i))
    (display ",") (display (vector-ref y-ref i))
    (display ",") (display (vector-ref y-new i))
    (display ",") (display (delta-at i))
    (display ",") (display (allowance (vector-ref y-ref i)))
    (display "]")
    (write-rows (+ i 1))))
(define changes (count-changes 0))
(display "{\"schema\":\"fieldbook.compare/1\",\"status\":\"")
(display (if (> changes 0) "review" "pass"))
(display "\",\"scale\":") (display scale-factor)
(display ",\"atol\":") (display atol)
(display ",\"rtol\":") (display rtol)
(display ",\"outside\":") (display changes)
(display ",\"first\":") (display (first-change 0))
(display ",\"worst\":") (display (if (> changes 0) (worst-change 1 0) -1))
(display ",\"rows\":[") (write-rows 0)
(display "]}") (newline)
(when (and enforce? (> changes 0)) (exit 1))
)ESK";

    auto run_case = [&](const std::string& tag, const std::string& header,
                        int expected_exit, const std::string& expected_substr) {
        auto forms = parse_source(header + "\n" + kCompareKernel);
        CHECK(!forms.empty(), tag + ": parse");
        HirElaborator elab;
        HirModule mod = elab.elaborate(forms);
        HirVerifier hv;
        CHECK(hv.verify(mod).ok, tag + ": HIR verify");
        HirEraser eraser;
        mod = eraser.erase(mod);
        HirLowerMIR ml;
        auto mres = ml.lower(mod);
        CHECK(mres.ok, tag + ": HIR->MIR (" + mres.error + ")");
        if (!mres.ok) return;
        MirLowerC11 c11;
        MirC11EmitOptions opts;
        opts.emit_main = true;
        opts.print_entry_result = false;
        auto cres = c11.emit(mres.module, opts);
        CHECK(cres.ok, tag + ": MIR->C11 (" + cres.error + ")");
        if (!cres.ok) return;
        std::string out;
        int ec = -1;
        CHECK(run_c11_aot_ex(cres.c_source, tag, out, ec), tag + ": C11 compile+run");
        CHECK(ec == expected_exit, tag + ": exit expected " + std::to_string(expected_exit) + ", got " + std::to_string(ec));
        CHECK(out.find(expected_substr) != std::string::npos,
              tag + ": stdout missing '" + expected_substr + "', got '" + out + "'");
    };

    /* 1. PASS case (within tolerance, exit 0) */
    run_case("fb_compare_pass",
             "(define x-ref #(1000000 2000000 3000000))\n"
             "(define x-new #(1000000 2000000 3000000))\n"
             "(define y-ref #(10000000 20000000 30000000))\n"
             "(define y-new #(10000050 20000000 30000000))\n"
             "(define atol 100) (define rtol 1000) (define enforce? #t)\n",
             0, "\"status\":\"pass\"");

    /* 2. REVIEW / ENFORCE case (outside tolerance at index 1, exit 1) */
    run_case("fb_compare_review",
             "(define x-ref #(1000000 2000000 3000000))\n"
             "(define x-new #(1000000 2000000 3000000))\n"
             "(define y-ref #(10000000 20000000 30000000))\n"
             "(define y-new #(10000000 20500000 30000000))\n"
             "(define atol 100) (define rtol 1000) (define enforce? #t)\n",
             1, "\"status\":\"review\",\"scale\":1000000,\"atol\":100,\"rtol\":1000,\"outside\":1,\"first\":1,\"worst\":1");

    /* 3. INVALID / REFUSE case (non-monotonic x-ref, exit 2) */
    run_case("fb_compare_invalid",
             "(define x-ref #(2000000 1000000 3000000))\n"
             "(define x-new #(2000000 1000000 3000000))\n"
             "(define y-ref #(10000000 20000000 30000000))\n"
             "(define y-new #(10000000 20000000 30000000))\n"
             "(define atol 100) (define rtol 1000) (define enforce? #t)\n",
             2, "\"status\":\"invalid\"");
}

static void test_fieldbook_model_kernel_and_ad_c11() {
    /* 1. Exact Dual-Number Forward-Mode AD in MIR->C11 (zero LLVM) */
    check_c11_float("ad_poly_deriv",
                    "(derivative (lambda (x) (+ (* x x x) (* 2.0 x))) 3.0)", 29.0);
    check_c11_float("ad_trig_deriv",
                    "(derivative (lambda (x) (sin (* 2.0 x))) 0.0)", 2.0);

    /* 2. Real unmodified 98-line Fieldbook src/model.esk kernel (zero LLVM) */
    static const char* kModelKernel = R"ESK(
(define loads #(0.0 10.0 20.0 30.0 40.0))
(define readings #(1.0 3.2 5.8 8.2 11.0))
(define chosen 2)
(define limit-mae 0.5)
(define include-rows? #t)
(define exit-on-review? #t)
(define (invalid-data)
  (display "{\"schema\":\"fieldbook/1\",\"status\":\"invalid\"}")
  (newline)
  (exit 2))
(define (valid-number v)
  (and (real? v) (>= v -999999999.9999999) (<= v 999999999.9999999)))
(define (valid-points i)
  (if (= i (vector-length loads)) #t
      (and (valid-number (vector-ref loads i))
           (valid-number (vector-ref readings i))
           (or (= i 0) (> (vector-ref loads i) (vector-ref loads (- i 1))))
           (valid-points (+ i 1)))))
(unless (and (>= (vector-length loads) 5)
             (<= (vector-length loads) 60)
             (= (vector-length loads) (vector-length readings))
             (integer? chosen) (>= chosen 1)
             (< chosen (- (vector-length loads) 1))
             (valid-number limit-mae)
             (or (= limit-mae -1) (>= limit-mae 0))
             (valid-points 0))
  (invalid-data))
(define last-index (- (vector-length readings) 1))
(define final-choice (- last-index 1))
(define (load-at i) (vector-ref loads i))
(define start-x (load-at 0))
(define x-range (- (load-at last-index) start-x))
(define y0 (vector-ref readings 0))
(define span (- (vector-ref readings last-index) y0))
(when (= span 0.0) (invalid-data))
(define (model i bend)
  (let ((t (/ (* 1.0 (- (load-at i) start-x)) x-range)))
    (+ y0 (* span (+ t (* bend t (- 1.0 t)))))))
(define (sensitivity i)
  (derivative (lambda (b) (model i b)) 0.0))
(define (pick i best)
  (if (> i final-choice) best
      (pick (+ i 1)
            (if (> (abs (sensitivity i))
                   (* 1.000000000001 (abs (sensitivity best))))
                i best))))
(define (infer i)
  (/ (- (vector-ref readings i) (model i 0.0)) (sensitivity i)))
(define (mae used bend)
  (let loop ((i 1) (sum 0.0))
    (if (> i final-choice) (/ sum (- final-choice 1))
        (loop (+ i 1)
              (if (= i used) sum
                  (+ sum (abs (- (model i bend) (vector-ref readings i)))))))))
(define (row i)
  (let ((b (infer i)))
    (display "[") (display (load-at i))
    (display ",") (display (sensitivity i))
    (display ",") (display b)
    (display ",") (display (mae i 0.0))
    (display ",") (display (mae i b)) (display "]")))
(define (rows i)
  (when (<= i final-choice)
    (unless (= i 1) (display ","))
    (row i)
    (rows (+ i 1))))
(define picked (pick 2 1))
(define bend (infer chosen))
(define error-fit (mae chosen bend))
(define exceeded? (and (>= limit-mae 0) (> error-fit limit-mae)))
(display "{\"schema\":\"fieldbook/1\",\"status\":\"")
(display (if (< limit-mae 0) "measured" (if exceeded? "review" "pass")))
(display "\",\"index\":") (display chosen)
(display ",\"recommended\":") (display picked)
(display ",\"holdout\":") (display (- final-choice 1))
(display ",\"load\":") (display (load-at chosen))
(display ",\"sensitivity\":") (display (sensitivity chosen))
(display ",\"bend\":") (display bend)
(display ",\"linear_mae\":") (display (mae chosen 0.0))
(display ",\"fitted_mae\":") (display error-fit)
(display ",\"max_mae\":") (if (< limit-mae 0) (display "null") (display limit-mae))
(when include-rows?
  (display ",\"rows\":[") (rows 1) (display "]"))
(display "}") (newline)
(when (and exit-on-review? exceeded?) (exit 1))
)ESK";

    auto forms = parse_source(kModelKernel);
    CHECK(!forms.empty(), "fb_model: parse");
    HirElaborator elab;
    HirModule mod = elab.elaborate(forms);
    HirVerifier hv;
    CHECK(hv.verify(mod).ok, "fb_model: HIR verify");
    HirEraser eraser;
    mod = eraser.erase(mod);
    HirLowerMIR ml;
    auto mres = ml.lower(mod);
    CHECK(mres.ok, "fb_model: HIR->MIR (" + mres.error + ")");
    if (!mres.ok) return;
    MirLowerC11 c11;
    MirC11EmitOptions opts;
    opts.emit_main = true;
    opts.print_entry_result = false;
    auto cres = c11.emit(mres.module, opts);
    CHECK(cres.ok, "fb_model: MIR->C11 (" + cres.error + ")");
    if (!cres.ok) return;
    std::string out;
    int ec = -1;
    CHECK(run_c11_aot_ex(cres.c_source, "fb_model_pass", out, ec), "fb_model: C11 compile+run");
    CHECK(ec == 0, "fb_model: exit 0");
    CHECK(out.find("\"status\":\"pass\",\"index\":2,\"recommended\":2,\"holdout\":2,\"load\":20,\"sensitivity\":2.5") != std::string::npos,
          "fb_model: exact JSON & AD sensitivity=2.5, got: " + out);
}

static void test_string_to_number_and_pred_c11() {
    const std::string src =
        "(let ((a (string->number \"42\")) (b (string->number \"3.5\")) (bad (string->number \"nope\"))) "
        "  (if (and (string? \"ok\") (not (string? a)) (integer? a) (real? b) (not bad)) "
        "      (display (+ 0.0 a b)) (display -1.0))) "
        "(newline)";
    auto forms = parse_source(src);
    CHECK(!forms.empty(), "str2num: parse");
    HirElaborator elab;
    HirModule hm = elab.elaborate(forms);
    HirVerifier hv;
    CHECK(hv.verify(hm).ok, "str2num: HIR verify");
    HirEraser eraser;
    hm = eraser.erase(hm);
    HirLowerMIR lowerer;
    auto mres = lowerer.lower(hm, MirDialect::Scheme);
    CHECK(mres.ok, "str2num: HIR->MIR (" + mres.error + ")");
    if (!mres.ok) return;
    MirLowerC11 c11;
    MirC11EmitOptions opts;
    opts.emit_main = true;
    opts.print_entry_result = false;
    auto cres = c11.emit(mres.module, opts);
    CHECK(cres.ok, "str2num: MIR->C11 (" + cres.error + ")");
    if (!cres.ok) return;
    std::string out;
    int ec = -1;
    CHECK(run_c11_aot_ex(cres.c_source, "str2num_pred", out, ec), "str2num: C11 compile+run");
    CHECK(ec == 0, "str2num: exit 0");
    CHECK(out.find("45.5") != std::string::npos, "str2num: expected 45.5, got: " + out);
}

int main() {
    test_mir_verifier_invariants();
    test_interactive_runtime_phase5();
    test_fieldbook_compare_kernel_c11();
    test_fieldbook_model_kernel_and_ad_c11();
    test_string_to_number_and_pred_c11();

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
