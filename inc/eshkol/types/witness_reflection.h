/*
 * witness_reflection.h — ADR-0066 Phase 5: Trusted Computing Base (TCB)
 * witness-checked reflection verifier for Observational hSet equality.
 *
 * Untrusted oracles (SMT, Groebner bases, validated interval arithmetic)
 * produce polynomial-time checkable certificates; this tiny, exact, fail-closed
 * verifier checks every certificate without trusting the solver.
 *
 * Copyright (C) tsotchke
 * SPDX-License-Identifier: MIT
 */
#ifndef ESHKOL_TYPES_WITNESS_REFLECTION_H
#define ESHKOL_TYPES_WITNESS_REFLECTION_H

#include <cstdint>
#include <string>
#include <vector>

namespace eshkol::types {

struct ExactRat {
    int64_t num{0};
    int64_t den{1}; /**< Always strictly > 0 after normalization. */

    static ExactRat normalized(int64_t n, int64_t d);
    bool operator==(const ExactRat& o) const noexcept;
    bool operator<=(const ExactRat& o) const noexcept;
    bool operator<(const ExactRat& o) const noexcept;
};

/** Dense univariate polynomial over Q: coeffs[k] is coefficient of x^k. */
using ExactPoly = std::vector<ExactRat>;

struct WitnessCheckResult {
    bool valid{false};
    std::string reason;
};

/**
 * Verify polynomial ideal membership certificate:
 *   target === sum_i cofactors[i] * generators[i]  in Q[x].
 */
WitnessCheckResult verify_groebner_cofactors(const ExactPoly& target,
                                             const std::vector<ExactPoly>& generators,
                                             const std::vector<ExactPoly>& cofactors);

/**
 * Verify Farkas lemma certificate of unsatisfiability for A*x <= b:
 *   y >= 0,  A^T * y == 0,  and  b^T * y < 0.
 */
WitnessCheckResult verify_farkas_unsat(const std::vector<std::vector<ExactRat>>& A,
                                       const std::vector<ExactRat>& b,
                                       const std::vector<ExactRat>& y);

/**
 * Verify exact rational interval inclusion [inner_lo, inner_hi] ⊆ [outer_lo, outer_hi]
 * with strict non-empty well-formedness (lo <= hi, den > 0).
 */
WitnessCheckResult verify_interval_inclusion(ExactRat inner_lo, ExactRat inner_hi,
                                             ExactRat outer_lo, ExactRat outer_hi);

}  // namespace eshkol::types

#endif  // ESHKOL_TYPES_WITNESS_REFLECTION_H
