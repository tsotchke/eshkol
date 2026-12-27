/*
 * witness_reflection_test.cpp — Positive & tampered-witness negative controls
 * for TCB witness-checked reflection (Gröbner cofactors, Farkas UNSAT, exact
 * rational interval inclusion — ADR-0066 Phase 5).
 */
#include <eshkol/types/witness_reflection.h>

#include <cstdio>

using namespace eshkol::types;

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
    /* 1. Gröbner cofactor identity:
     *    target = x^2 - 1 = (-1, 0, 1)
     *    g1 = x - 1 = (-1, 1),  q1 = x + 1 = (1, 1)
     *    q1 * g1 = x^2 - 1  (exact in Q[x]) */
    const ExactPoly target = {{-1, 1}, {0, 1}, {1, 1}};
    const ExactPoly g1 = {{-1, 1}, {1, 1}};
    const ExactPoly q1 = {{1, 1}, {1, 1}};
    check(verify_groebner_cofactors(target, {g1}, {q1}).valid,
          "groebner-valid-cofactor-accepted");

    /* Negative control: forged cofactor q1_bad = x + 2 */
    const ExactPoly q1_bad = {{2, 1}, {1, 1}};
    check(!verify_groebner_cofactors(target, {g1}, {q1_bad}).valid,
          "neg-groebner-forged-cofactor-rejected");

    /* 2. Farkas UNSAT certificate:
     *    x <= 1  and  -x <= -2  (i.e. x >= 2) -> UNSAT with y = [1, 1]
     *    A^T y = 1 - 1 = 0,  b^T y = 1 + (-2) = -1 < 0 */
    const std::vector<std::vector<ExactRat>> A = {{{1, 1}}, {{-1, 1}}};
    const std::vector<ExactRat> b = {{1, 1}, {-2, 1}};
    const std::vector<ExactRat> y_ok = {{1, 1}, {1, 1}};
    check(verify_farkas_unsat(A, b, y_ok).valid, "farkas-valid-unsat-accepted");

    /* Negative controls: negative multiplier & non-contradictory b */
    const std::vector<ExactRat> y_neg = {{-1, 1}, {1, 1}};
    check(!verify_farkas_unsat(A, b, y_neg).valid, "neg-farkas-negative-y-rejected");
    const std::vector<ExactRat> b_sat = {{2, 1}, {-1, 1}};
    check(!verify_farkas_unsat(A, b_sat, y_ok).valid, "neg-farkas-sat-system-rejected");

    /* 3. Exact rational interval inclusion: [1/3, 1/2] ⊆ [0, 1] */
    check(verify_interval_inclusion({1, 3}, {1, 2}, {0, 1}, {1, 1}).valid,
          "interval-valid-inclusion-accepted");
    check(!verify_interval_inclusion({1, 3}, {3, 2}, {0, 1}, {1, 1}).valid,
          "neg-interval-escape-rejected");
    check(!verify_interval_inclusion({2, 1}, {1, 1}, {0, 1}, {3, 1}).valid,
          "neg-interval-inverted-rejected");

    std::printf("Results: %d passed, %d failed\n", g_passed, g_failed);
    if (g_failed == 0) {
        std::printf("RESULT: PASS\n");
        return 0;
    }
    std::printf("RESULT: FAIL\n");
    return 1;
}
