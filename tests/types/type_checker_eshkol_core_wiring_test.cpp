/*
 * type_checker_eshkol_core_wiring_test.cpp — End-to-end live wiring test for
 * ADR-0066 Post-Cubical MetaStore / Directed Interval 2 and TCB Witness
 * Reflection hooked directly into eshkol::hott::TypeChecker.
 */

#include <eshkol/types/type_checker.h>

#include <iostream>

int main() {
    using namespace eshkol::hott;
    using namespace eshkol::hott::post_cubical;
    using namespace eshkol::types;

    TypeEnvironment env;
    TypeChecker tc(env);

    // 1. Live Miller pattern-unification MetaStore on TypeChecker
    MetaId m_k = tc.metaStore().fresh();
    MetaId m_n = tc.metaStore().fresh();
    auto lhs = MetaTerm::app("Mat", {MetaTerm::nat(4), MetaTerm::meta(m_k)});
    auto rhs = MetaTerm::app("Mat", {MetaTerm::nat(4), MetaTerm::nat(8)});
    std::string uerr;
    if (!tc.metaStore().unify(lhs, rhs, &uerr)) {
        std::cerr << "FAIL: TypeChecker::metaStore().unify failed: " << uerr << "\n";
        return 1;
    }
    auto solved = tc.metaStore().lookup(m_k);
    if (!solved || solved->kind != MetaTermKind::ConstNat || solved->nat_val != 8) {
        std::cerr << "FAIL: expected ?k = 8\n";
        return 1;
    }
    // Occurs-check negative control: ?n = Vec(?n) must fail closed
    if (tc.metaStore().unify(MetaTerm::meta(m_n),
                             MetaTerm::app("Vec", {MetaTerm::meta(m_n)}), &uerr)) {
        std::cerr << "FAIL: occurs check failed to reject ?n = Vec(?n)\n";
        return 1;
    }

    // 2. Live Directed Interval 2 lifetime ordering r1 ⊑ r2 on TypeChecker
    auto r1 = DirFormula::atom(0);
    auto r2 = DirFormula::atom(0).join(DirFormula::atom(1));
    if (!tc.checkDirectedOrder(r1, r2) || tc.checkDirectedOrder(r2, r1)) {
        std::cerr << "FAIL: directed interval partial order violated\n";
        return 1;
    }

    // 3. Live TCB Witness Reflection on TypeChecker (positive + forged negative)
    if (!tc.verifyIntervalWitness(ExactRat::normalized(3, 2), ExactRat::normalized(5, 2),
                                  ExactRat::normalized(1, 1), ExactRat::normalized(3, 1)) ||
        tc.hasErrors()) {
        std::cerr << "FAIL: valid interval witness rejected by TypeChecker\n";
        return 1;
    }

    if (tc.verifyIntervalWitness(ExactRat::normalized(0, 1), ExactRat::normalized(4, 1),
                                 ExactRat::normalized(1, 1), ExactRat::normalized(3, 1)) ||
        !tc.hasErrors()) {
        std::cerr << "FAIL: forged interval witness was accepted by TypeChecker\n";
        return 1;
    }

    std::cout << "type_checker_eshkol_core_wiring_test: 5/5 RESULT: PASS\n";
    return 0;
}
