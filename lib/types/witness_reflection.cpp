/*
 * witness_reflection.cpp — Fail-closed TCB witness-checked reflection verifier
 * (ADR-0066 Phase 5 / ADR-0047 / ADR-0061).
 *
 * Copyright (C) tsotchke
 * SPDX-License-Identifier: MIT
 */
#include <eshkol/types/witness_reflection.h>

#include <cstdlib>
#include <limits>
#include <numeric>

namespace eshkol::types {

namespace {

__int128 gcd128(__int128 a, __int128 b) {
    a = a < 0 ? -a : a;
    b = b < 0 ? -b : b;
    while (b != 0) {
        __int128 t = a % b;
        a = b;
        b = t;
    }
    return a == 0 ? 1 : a;
}

ExactRat rat_from_i128(__int128 n, __int128 d) {
    if (d == 0) return ExactRat{0, 0};  // invalid sentinel: fail closed
    if (d < 0) { n = -n; d = -d; }
    __int128 g = gcd128(n, d);
    n /= g;
    d /= g;
    constexpr __int128 kMaxI64 = static_cast<__int128>(std::numeric_limits<int64_t>::max());
    constexpr __int128 kMinI64 = static_cast<__int128>(std::numeric_limits<int64_t>::min());
    if (n > kMaxI64 || n < kMinI64 || d > kMaxI64 || d <= 0) {
        return ExactRat{0, 0};  // overflow: fail closed rather than wrapping at 2^63
    }
    return ExactRat::normalized(static_cast<int64_t>(n), static_cast<int64_t>(d));
}

ExactRat rat_add(ExactRat a, ExactRat b) {
    if (a.den == 0 || b.den == 0) return ExactRat{0, 0};
    __int128 n = static_cast<__int128>(a.num) * b.den + static_cast<__int128>(b.num) * a.den;
    __int128 d = static_cast<__int128>(a.den) * b.den;
    return rat_from_i128(n, d);
}

ExactRat rat_mul(ExactRat a, ExactRat b) {
    if (a.den == 0 || b.den == 0) return ExactRat{0, 0};
    __int128 n = static_cast<__int128>(a.num) * b.num;
    __int128 d = static_cast<__int128>(a.den) * b.den;
    return rat_from_i128(n, d);
}

ExactPoly poly_trim(ExactPoly p) {
    for (auto& c : p) c = ExactRat::normalized(c.num, c.den);
    while (!p.empty() && p.back().num == 0) p.pop_back();
    return p;
}

ExactPoly poly_add(const ExactPoly& a, const ExactPoly& b) {
    const size_t n = a.size() > b.size() ? a.size() : b.size();
    ExactPoly out(n, ExactRat{0, 1});
    for (size_t i = 0; i < n; ++i) {
        ExactRat ca = i < a.size() ? a[i] : ExactRat{0, 1};
        ExactRat cb = i < b.size() ? b[i] : ExactRat{0, 1};
        out[i] = rat_add(ca, cb);
    }
    return poly_trim(std::move(out));
}

ExactPoly poly_mul(const ExactPoly& a, const ExactPoly& b) {
    if (a.empty() || b.empty()) return {};
    ExactPoly out(a.size() + b.size() - 1, ExactRat{0, 1});
    for (size_t i = 0; i < a.size(); ++i) {
        for (size_t j = 0; j < b.size(); ++j) {
            out[i + j] = rat_add(out[i + j], rat_mul(a[i], b[j]));
        }
    }
    return poly_trim(std::move(out));
}

}  // namespace

ExactRat ExactRat::normalized(int64_t n, int64_t d) {
    if (d == 0) return {0, 0}; /* invalid sentinel */
    __int128 nn = n, dd = d;
    if (dd < 0) { nn = -nn; dd = -dd; }
    if (nn == 0) return {0, 1};
    __int128 g = gcd128(nn, dd);
    nn /= g;
    dd /= g;
    constexpr __int128 kMaxI64 = static_cast<__int128>(std::numeric_limits<int64_t>::max());
    constexpr __int128 kMinI64 = static_cast<__int128>(std::numeric_limits<int64_t>::min());
    if (nn > kMaxI64 || nn < kMinI64 || dd > kMaxI64 || dd <= 0) return {0, 0};
    return {static_cast<int64_t>(nn), static_cast<int64_t>(dd)};
}

bool ExactRat::operator==(const ExactRat& o) const noexcept {
    if (den <= 0 || o.den <= 0) return false;
    return static_cast<__int128>(num) * o.den == static_cast<__int128>(o.num) * den;
}

bool ExactRat::operator<=(const ExactRat& o) const noexcept {
    if (den <= 0 || o.den <= 0) return false;
    return static_cast<__int128>(num) * o.den <= static_cast<__int128>(o.num) * den;
}

bool ExactRat::operator<(const ExactRat& o) const noexcept {
    if (den <= 0 || o.den <= 0) return false;
    return static_cast<__int128>(num) * o.den < static_cast<__int128>(o.num) * den;
}

WitnessCheckResult verify_groebner_cofactors(const ExactPoly& target,
                                             const std::vector<ExactPoly>& generators,
                                             const std::vector<ExactPoly>& cofactors) {
    if (generators.size() != cofactors.size()) {
        return {false, "groebner witness: generator/cofactor count mismatch"};
    }
    for (const auto& c : target) {
        if (c.den <= 0) return {false, "groebner witness: invalid denominator in target"};
    }
    ExactPoly sum;
    for (size_t i = 0; i < generators.size(); ++i) {
        for (const auto& c : generators[i]) {
            if (c.den <= 0) return {false, "groebner witness: invalid denominator in generator"};
        }
        for (const auto& c : cofactors[i]) {
            if (c.den <= 0) return {false, "groebner witness: invalid denominator in cofactor"};
        }
        sum = poly_add(sum, poly_mul(cofactors[i], generators[i]));
    }
    const ExactPoly lhs = poly_trim(target);
    const ExactPoly rhs = poly_trim(std::move(sum));
    if (lhs.size() != rhs.size()) {
        return {false, "groebner witness: polynomial degree mismatch (forged cofactor)"};
    }
    for (size_t i = 0; i < lhs.size(); ++i) {
        if (!(lhs[i] == rhs[i])) {
            return {false, "groebner witness: coefficient mismatch (forged cofactor)"};
        }
    }
    return {true, "groebner cofactor identity verified"};
}

WitnessCheckResult verify_farkas_unsat(const std::vector<std::vector<ExactRat>>& A,
                                       const std::vector<ExactRat>& b,
                                       const std::vector<ExactRat>& y) {
    const size_t m = A.size();
    if (m == 0 || b.size() != m || y.size() != m) {
        return {false, "farkas witness: dimension mismatch"};
    }
    const size_t n = A[0].size();
    for (size_t i = 0; i < m; ++i) {
        if (A[i].size() != n) return {false, "farkas witness: ragged constraint matrix"};
        if (y[i].den <= 0 || b[i].den <= 0) return {false, "farkas witness: invalid rational"};
        if (y[i] < ExactRat{0, 1}) return {false, "farkas witness: negative multiplier y_i < 0"};
    }
    for (size_t j = 0; j < n; ++j) {
        ExactRat col_sum{0, 1};
        for (size_t i = 0; i < m; ++i) {
            if (A[i][j].den <= 0) return {false, "farkas witness: invalid matrix entry"};
            col_sum = rat_add(col_sum, rat_mul(A[i][j], y[i]));
        }
        if (col_sum.num != 0) {
            return {false, "farkas witness: A^T * y != 0"};
        }
    }
    ExactRat rhs_sum{0, 1};
    for (size_t i = 0; i < m; ++i) {
        rhs_sum = rat_add(rhs_sum, rat_mul(b[i], y[i]));
    }
    if (!(rhs_sum < ExactRat{0, 1})) {
        return {false, "farkas witness: b^T * y >= 0 (not a contradiction)"};
    }
    return {true, "farkas unsat certificate verified"};
}

WitnessCheckResult verify_interval_inclusion(ExactRat inner_lo, ExactRat inner_hi,
                                             ExactRat outer_lo, ExactRat outer_hi) {
    if (inner_lo.den <= 0 || inner_hi.den <= 0 || outer_lo.den <= 0 || outer_hi.den <= 0) {
        return {false, "interval witness: non-positive denominator"};
    }
    if (!(inner_lo <= inner_hi) || !(outer_lo <= outer_hi)) {
        return {false, "interval witness: inverted interval endpoints"};
    }
    if (!(outer_lo <= inner_lo) || !(inner_hi <= outer_hi)) {
        return {false, "interval witness: inner interval escapes outer enclosure"};
    }
    return {true, "interval inclusion verified"};
}

}  // namespace eshkol::types
