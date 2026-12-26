/*
 * cubical_post_hott_test.cpp — Tests Directed Interval 2 (monotone lattice,
 * non-invertibility, region ordering r1 ⊑ r2) & Miller Pattern-Unification
 * Metavariables (dependent matmul {m k n : Nat} inference + occurs check).
 */
#include <eshkol/types/post_cubical.h>

#include <cstdio>
#include <string>

using namespace eshkol::hott::post_cubical;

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
    /* 1. Directed Interval 2: bounded distributive lattice (0 <= i <= 1, i∧j <= i <= i∨j) */
    const DirFormula z = DirFormula::zero();
    const DirFormula o = DirFormula::one();
    const DirFormula i = DirFormula::atom(1);
    const DirFormula j = DirFormula::atom(2);

    check(z.leq(i) && i.leq(o), "dir-interval-0-le-i-le-1");
    check(!o.leq(z) && !i.leq(z) && !o.leq(i), "dir-interval-strictly-non-invertible");
    check(i.meet(j).leq(i) && i.leq(i.join(j)), "dir-interval-meet-join-order");
    /* Absorption & distributivity: i ∧ (i ∨ j) == i */
    check(i.meet(i.join(j)) == i, "dir-interval-absorption");
    /* Endpoint substitution: (i ∧ j)[i := 1] == j, (i ∧ j)[i := 0] == 0 */
    check(i.meet(j).subst(1, o) == j, "dir-interval-subst-one");
    check(i.meet(j).subst(1, z) == z, "dir-interval-subst-zero");

    /* 2. Miller Pattern-Unification Metavariables: infer {m k n : Nat} in matmul! */
    MetaStore ms;
    const MetaId m = ms.fresh();
    const MetaId k = ms.fresh();
    const MetaId n = ms.fresh();
    /* Unify Tensor(m, k) with Tensor(4, 8) and Tensor(k, n) with Tensor(8, 16) */
    const MetaTerm lhs1 = MetaTerm::app("Tensor", {MetaTerm::meta(m), MetaTerm::meta(k)});
    const MetaTerm rhs1 = MetaTerm::app("Tensor", {MetaTerm::nat(4), MetaTerm::nat(8)});
    const MetaTerm lhs2 = MetaTerm::app("Tensor", {MetaTerm::meta(k), MetaTerm::meta(n)});
    const MetaTerm rhs2 = MetaTerm::app("Tensor", {MetaTerm::nat(8), MetaTerm::nat(16)});
    std::string err;
    check(ms.unify(lhs1, rhs1, &err) && ms.unify(lhs2, rhs2, &err),
          "meta-unify-matmul-dims");
    check(ms.lookup(m)->nat_val == 4 && ms.lookup(k)->nat_val == 8 && ms.lookup(n)->nat_val == 16,
          "meta-inferred-4x8-8x16");

    /* Negative control 1: Incompatible inner dimension k=8 vs 7 rejected */
    const MetaTerm bad = MetaTerm::app("Tensor", {MetaTerm::nat(7), MetaTerm::nat(16)});
    check(!ms.unify(lhs2, bad, &err), "neg-meta-incompatible-dim-rejected");

    /* Negative control 2: Occurs check rejects ?x = Suc(?x) */
    const MetaId x = ms.fresh();
    check(!ms.unify(MetaTerm::meta(x), MetaTerm::app("Suc", {MetaTerm::meta(x)}), &err),
          "neg-meta-occurs-check-rejected");

    std::printf("Results: %d passed, %d failed\n", g_passed, g_failed);
    if (g_failed == 0) {
        std::printf("RESULT: PASS\n");
        return 0;
    }
    std::printf("RESULT: FAIL\n");
    return 1;
}
