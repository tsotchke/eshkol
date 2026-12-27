/*
 * hir_fortran_parity_ir_test.cpp — FileCheck-style LLVM 21 IR gate for
 * ADR-0066 Phase 3: verifies cut elimination, elementwise tensor FMA fusion,
 * QTT 0 dimension erasure, unboxed f64 arithmetic, and LLVM `noalias` /
 * `readonly` / `nonnull` / `align 16` attributes on linear/borrowed tensors.
 */
#include <eshkol/hir/hir.h>
#include <eshkol/hir/hir_lower_llvm.h>
#include <eshkol/hir/hir_opt.h>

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

}  // namespace

int main() {
    HirModule mod;
    const HirTypeId erased_dim = mod.types().make_erased(mod.types().int64_type());
    const HirTypeId ro_vec = mod.types().make_tensor_view(mod.types().f64_type(), {1024}, UsageMode::BorrowedShared);
    const HirTypeId rw_vec = mod.types().make_tensor_view(mod.types().f64_type(), {1024}, UsageMode::Linear);
    const HirTypeId f64_ty = mod.types().f64_type();
    const HirTypeId fn_ty = mod.types().make_function({erased_dim, ro_vec, rw_vec, f64_ty, f64_ty, f64_ty}, f64_ty);

    /* Build a kernel function with:
     *   - 1 QTT 0 erased dimension parameter {n : Int64} (must disappear)
     *   - 1 BorrowedShared tensor view `x` (must get `noalias nonnull readonly align 16`)
     *   - 1 Linear tensor view `y` (must get `noalias nonnull align 16`, NOT readonly)
     *   - 3 unboxed f64 scalars `a`, `b`, `c`
     *   - Body: Cut(ShiftDown(ShiftUp(a)), MuTilde(t, tensor-add(tensor-mul(t, b), c)))
     */
    const PlaceId p_n = mod.fresh_place();
    const PlaceId p_x = mod.fresh_place();
    const PlaceId p_y = mod.fresh_place();
    const PlaceId p_a = mod.fresh_place();
    const PlaceId p_b = mod.fresh_place();
    const PlaceId p_c = mod.fresh_place();
    const PlaceId p_t = mod.fresh_place();

    HirNodeId var_a = mod.alloc_node(HirKind::Var);
    mod.node(var_a)->place = p_a;
    mod.node(var_a)->text = "a";
    mod.node(var_a)->type = f64_ty;
    mod.node(var_a)->polarity = Polarity::Positive;

    HirNodeId su = mod.alloc_node(HirKind::ShiftUp);
    mod.node(su)->type = mod.types().make_shift_up(f64_ty);
    mod.node(su)->polarity = Polarity::Negative;
    mod.node(su)->children.push_back(var_a);

    HirNodeId sd = mod.alloc_node(HirKind::ShiftDown);
    mod.node(sd)->type = f64_ty;
    mod.node(sd)->polarity = Polarity::Positive;
    mod.node(sd)->children.push_back(su);

    HirNodeId var_t = mod.alloc_node(HirKind::Var);
    mod.node(var_t)->place = p_t;
    mod.node(var_t)->text = "t";
    mod.node(var_t)->type = f64_ty;

    HirNodeId var_b = mod.alloc_node(HirKind::Var);
    mod.node(var_b)->place = p_b;
    mod.node(var_b)->text = "b";
    mod.node(var_b)->type = f64_ty;

    HirNodeId var_c = mod.alloc_node(HirKind::Var);
    mod.node(var_c)->place = p_c;
    mod.node(var_c)->text = "c";
    mod.node(var_c)->type = f64_ty;

    HirNodeId tmul = mod.alloc_node(HirKind::TensorOp);
    mod.node(tmul)->text = "tensor-mul";
    mod.node(tmul)->type = f64_ty;
    mod.node(tmul)->children = {var_t, var_b};

    HirNodeId tadd = mod.alloc_node(HirKind::TensorOp);
    mod.node(tadd)->text = "tensor-add";
    mod.node(tadd)->type = f64_ty;
    mod.node(tadd)->children = {tmul, var_c};

    HirNodeId coterm = mod.alloc_node(HirKind::MuTilde);
    mod.node(coterm)->type = mod.types().make_coterm(f64_ty);
    mod.node(coterm)->polarity = Polarity::Negative;
    mod.node(coterm)->bindings.push_back({p_t, "t", f64_ty, UsageMode::Unrestricted, kInvalidHirNode});
    mod.node(coterm)->children.push_back(tadd);

    HirNodeId cut = mod.alloc_node(HirKind::Cut);
    mod.node(cut)->type = f64_ty;
    mod.node(cut)->children = {sd, coterm};

    HirNodeId lam = mod.alloc_node(HirKind::Lambda);
    mod.node(lam)->text = "fortran_parity_kernel";
    mod.node(lam)->type = fn_ty;
    mod.node(lam)->bindings = {
        {p_n, "n", erased_dim, UsageMode::Erased, kInvalidHirNode},
        {p_x, "x", ro_vec, UsageMode::BorrowedShared, kInvalidHirNode},
        {p_y, "y", rw_vec, UsageMode::Linear, kInvalidHirNode},
        {p_a, "a", f64_ty, UsageMode::Unrestricted, kInvalidHirNode},
        {p_b, "b", f64_ty, UsageMode::Unrestricted, kInvalidHirNode},
        {p_c, "c", f64_ty, UsageMode::Unrestricted, kInvalidHirNode},
    };
    mod.node(lam)->children.push_back(cut);

    HirNodeId def = mod.alloc_node(HirKind::Define);
    mod.node(def)->text = "fortran_parity_kernel";
    mod.node(def)->type = fn_ty;
    mod.node(def)->children.push_back(lam);
    mod.roots().push_back(def);

    /* 1. Verify */
    HirVerifier verifier;
    const auto vres = verifier.verify(mod);
    check(vres.ok, "fortran-parity-hir-verifies");

    /* 2. Representation-preserving erasure */
    HirEraser eraser;
    const HirModule erased = eraser.erase(mod);

    /* 3. Cut-elimination & FMA tensor fusion */
    HirOptimizer opt;
    HirOptStats stats{};
    const HirModule optimized = opt.optimize(erased, &stats);
    check(stats.cuts_eliminated >= 2, "fortran-parity-cuts-and-shifts-eliminated");
    check(stats.tensor_ops_fused >= 1, "fortran-parity-tensor-fma-fused");

    /* 4. Lower to LLVM 21 IR and FileCheck-style assertions */
    HirLowerLLVM lowerer;
    HirLowerLLVMResult lr = lowerer.lower_to_ir(optimized, "fortran_parity_mod");
    check(lr.ok, "fortran-parity-llvm-lowering-ok");
    if (!lr.ok) {
        std::fprintf(stderr, "LLVM lowering error: %s\n", lr.error.c_str());
    }

    const std::string& ir = lr.ir_text;
    check(ir.find("define internal double @fortran_parity_kernel(") != std::string::npos,
          "ir-unboxed-double-return");
    check(ir.find("ptr noalias nonnull readonly align 16") != std::string::npos,
          "ir-borrowed-shared-noalias-readonly-align16");
    check(ir.find("ptr noalias nonnull align 16") != std::string::npos,
          "ir-linear-tensor-noalias-nonnull-align16");
    check(ir.find("fmul double") != std::string::npos && ir.find("fadd double") != std::string::npos,
          "ir-unboxed-f64-fma-ops");
    check(ir.find("malloc") == std::string::npos && ir.find("eshkol_alloc") == std::string::npos,
          "ir-zero-heap-alloc-or-boxing");
    /* Erased parameter `n` must not appear in the function signature. */
    const size_t sig_pos = ir.find("define internal double @fortran_parity_kernel(");
    const size_t sig_end = (sig_pos != std::string::npos) ? ir.find(')', sig_pos) : std::string::npos;
    const std::string sig = (sig_pos != std::string::npos && sig_end != std::string::npos)
                                ? ir.substr(sig_pos, sig_end - sig_pos + 1)
                                : std::string();
    check(!sig.empty() && sig.find("%n") == std::string::npos, "ir-qtt-0-dim-erased-from-signature");

    std::printf("Results: %d passed, %d failed\n", g_passed, g_failed);
    if (g_failed == 0) {
        std::printf("RESULT: PASS\n");
        return 0;
    }
    std::printf("RESULT: FAIL\n");
    return 1;
}
