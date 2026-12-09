#!/usr/bin/env python3
"""eshkol_certcheck -- an independent checker for Eshkol certificates.

Design record: docs/design/adr/0047-certificates-and-independent-checker.md
Producer:      lib/core/certificate.esk (core.certificate)

A certificate states a mathematical fact about exact inputs together with a
witness that makes the fact cheap to confirm.  This program confirms each
fact by recomputation from the inputs and the witness alone: it multiplies
matrices, compares integers, evaluates modular powers.  It never runs an
elimination, a factorization or a search, it imports nothing from the
Eshkol tree, and its verdict never depends on a hash.

Usage:
    eshkol_certcheck.py FILE.json [FILE.json ...]
    eshkol_certcheck.py --dir DIR
    eshkol_certcheck.py --strict ...      conditional claims count as failures
    eshkol_certcheck.py --trusted-base    print the trusted-base statement
    eshkol_certcheck.py --expect-subject sha256:HEX ...
                                          every accepted claim must be about
                                          exactly this subject, or be a
                                          dependency of one that is
    eshkol_certcheck.py --memory-limit-mib N ...
                                          cap the process address space
    eshkol_certcheck.py --report-work ... also print counted work per claim
                                          and per document, refusals included

Exit status 0 iff every claim in every file is ACCEPTED (or CONDITIONAL
without --strict); 1 if any claim is REJECTED or its subject is not the
expected one; 3 if none is rejected but one is INCONCLUSIVE (the checker
ran out of a stated resource limit: nothing is asserted about the claim);
2 on a usage error.

Every document is also subject to document limits (encoded size, number of
claims, length of a JSON integer literal, and the aggregate work and term
products of its claims of the kinds that have a work counter); a document beyond one of them is
INCONCLUSIVE with an identifier resource.document-* or
resource.json-integer-digits. Malformed JSON is REJECTED.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from fractions import Fraction
from pathlib import Path

SCHEMA = "eshkol.certificate.v1"

TRUSTED_BASE = """\
Trusted base of eshkol_certcheck (eshkol.certificate.v1)

Trusted:
  * a Python 3 interpreter and four standard-library modules: json (parsing),
    fractions (exact rationals over Python's unbounded int), hashlib (sha256,
    used only to recompute content identifiers) and argparse;
  * this one file, which contains no elimination, factorization or search:
    every check is a matrix product, a comparison, a modular power or a
    polynomial expansion;
  * the mathematical theorems named per claim kind below.

Not trusted: the Eshkol compiler, its runtime, LLVM, the machine that ran the
producing program, the producing library code, and the identifiers "id" and
"hash" (a mismatch rejects a claim, a match proves nothing).

Per kind (theorem relied on):
  rank                    rank >= r from a nonzero r x r minor; rank <= r from
                          n - r independent kernel vectors (rank-nullity).
  determinant             det(P) det(A) = det(L) det(U) for P A = L U, with L
                          unit lower and U upper triangular.
  smith_normal_form       U A V = D with U, V invertible over Z (integer
                          inverses supplied), d_i > 0 and d_i | d_(i+1): the
                          d_i are the invariant factors (uniqueness of the
                          Smith form).
  linear_solution         A A^-1 = I proves A nonsingular; A x = b.
  linear_solve_enclosure  the a-posteriori bound of core.certified_solve:
                          with R an approximate inverse, theta = max_i
                          (|I - R A| + |R| dA) w / w_i < 1 gives every
                          solution of (A + E) y = b + e, |E| <= dA,
                          |e| <= db, inside x +- (f + G w eta / (1 - theta))
                          (Banach fixed point for y -> y + R(b - A y)).
  psd                     M = B^T diag(D) B with D > 0 is positive
                          semidefinite; v^T M v < 0 refutes it.
  integer_gcd, poly_gcd   s a + t b = g and g | a, g | b make g a greatest
                          common divisor (any common divisor divides g).
  polynomial_identity     equality of expanded normal forms in Q[x1..xk].
  primality               Pratt (1975) / Lehmer: if a^(n-1) = 1 mod n and
                          a^((n-1)/q) != 1 mod n for every prime q | n - 1
                          then n is prime; a Miller-Rabin base or a proper
                          factor proves n composite.
  polynomial_range        p(x) = sum q_i (x - c)^i and |x - c| <= r give
                          |p(x) - q_0| <= sum_(i>=1) |q_i| r^i.
  taylor_model_range      the same bound for P(t), |t| <= r, plus the
                          remainder interval R, which is a PREMISE (verdict
                          CONDITIONAL): it rests on a sampled derivative
                          bound, not on a proof.
  cocycle                 D z = 0 by direct product.
  cohomology_class        z = D w (coboundary); or U D V = diag(d) with U, V
                          invertible over Z and (U z)_i not divisible by d_i
                          (d_i = 0 past the rank), impossible for z in D Z^n.
  ideal_invariance        Leibniz: X(g f) = X(g) f + g X(f) for a derivation X
                          of Q[x1..xn]; so X(f_i) = sum_j C_ij f_j for every
                          generator gives X(I) inside I = <f_1..f_s>. The
                          checker differentiates the generators itself. It
                          says nothing about flows, varieties or finite steps.
  polynomial_map_invariance
                          Substitution x -> T(x) is a ring homomorphism of
                          Q[x1..xn]. The checker forms every g o T itself and
                          requires g o T - g = 0. It says nothing about
                          ideals, vector fields or maps with denominators.
  parametric_map_invariance
                          The same, in Q[theta, x]: g o T_theta - g =
                          sum_k M_k h_k with h_k in the parameters only. It
                          holds for all theta; it says g o T = g only where
                          every h_k vanishes.
  polynomial_map_invariance_instance
                          Evaluation at rational parameter values is a ring
                          homomorphism Q[theta, x] -> Q[x]. From a parent this
                          run accepted, values at which every h_k is zero, and
                          the checker's own instantiation of the parent's map,
                          g o T = g for the instantiated map. A parent is
                          trusted only because this invocation checked it
                          earlier in the same document.
  polynomial_map_invariance_compact_instance
                          The same, with the proposition derived by the
                          checker and not stated by the claim. What it is
                          about is known only from the derived subject.
  polynomial_map_invariance_composition
                          Substitution is a ring homomorphism: from
                          g o U = g, (g o U) o T = g o T; with g o T = g,
                          g o (U o T) = g. Both premises are read from this
                          run's own record of the document; the checker forms
                          U o T itself.
"""


class Reject(Exception):
    pass


def need(cond, msg):
    if not cond:
        raise Reject(msg)


# ---------------------------------------------------------------------------
# Canonical value decoding (core.transcript encoding)
# ---------------------------------------------------------------------------

def is_tagged(v, t):
    return isinstance(v, dict) and v.get("t") == t


def dec_int_text(s):
    need(isinstance(s, str), f"integer must be a decimal string, got {s!r}")
    body = s[1:] if s.startswith("-") else s
    need(body.isdigit() and body.isascii(), f"not a decimal integer: {s!r}")
    return int(s)


def dec(v):
    need(isinstance(v, dict) and "t" in v, f"not a canonical value: {v!r}")
    t = v["t"]
    if t == "z":
        return dec_int_text(v["v"])
    if t == "q":
        n, d = dec_int_text(v["n"]), dec_int_text(v["d"])
        need(d > 0, "rational with nonpositive denominator")
        return Fraction(n, d)
    if t == "dyadic":
        m, e = dec_int_text(v["m"]), dec_int_text(v["e"])
        return Fraction(m) * (Fraction(2) ** e)
    if t == "bool":
        need(isinstance(v["v"], bool), "bool value is not a JSON boolean")
        return v["v"]
    if t == "str":
        need(isinstance(v["v"], str), "str value is not a JSON string")
        return v["v"]
    if t in ("list", "vec"):
        data = v["data"]
        need(isinstance(data, list) and v.get("n") == len(data), "list length mismatch")
        return [dec(x) for x in data]
    if t == "mat":
        rows, cols, data = v["rows"], v["cols"], v["data"]
        need(isinstance(data, list) and len(data) == rows, "matrix row count mismatch")
        out = []
        for row in data:
            need(isinstance(row, list) and len(row) == cols, "matrix column count mismatch")
            out.append([dec(x) for x in row])
        return (rows, cols, out)
    if t == "poly":
        coeffs = v["coeffs"]
        need(isinstance(coeffs, list), "polynomial coefficients must be a list")
        need(v.get("deg") == max(0, len(coeffs) - 1), "polynomial degree mismatch")
        return [dec(x) for x in coeffs]
    raise Reject(f"unknown value tag {t!r}")


def mat(v):
    need(is_tagged(v, "mat"), "expected a matrix")
    return dec(v)


def integral(x):
    return isinstance(x, int) or (isinstance(x, Fraction) and x.denominator == 1)


def all_integral(m):
    return all(integral(x) for row in m[2] for x in row)


# ---------------------------------------------------------------------------
# Exact arithmetic (products and comparisons only)
# ---------------------------------------------------------------------------

def mmul(a, b):
    (ra, ca, da), (rb, cb, db) = a, b
    need(ca == rb, f"shape mismatch in product: {ra}x{ca} times {rb}x{cb}")
    return (ra, cb, [[sum((da[i][k] * db[k][j] for k in range(ca)), 0) for j in range(cb)]
                     for i in range(ra)])


def eye(n):
    return (n, n, [[1 if i == j else 0 for j in range(n)] for i in range(n)])


def same(a, b):
    return a[0] == b[0] and a[1] == b[1] and all(
        a[2][i][j] == b[2][i][j] for i in range(a[0]) for j in range(a[1]))


def matvec(a, v):
    need(a[1] == len(v), "shape mismatch in matrix-vector product")
    return [sum((a[2][i][k] * v[k] for k in range(a[1])), 0) for i in range(a[0])]


def transpose(a):
    return (a[1], a[0], [[a[2][i][j] for i in range(a[0])] for j in range(a[1])])


def det(rows):
    """Determinant of a small square matrix by cofactor-free fraction-free
    reduction (Bareiss); used only on the minors a witness names."""
    n = len(rows)
    if n == 0:
        return Fraction(1)
    m = [[Fraction(x) for x in r] for r in rows]
    sign, prev = 1, Fraction(1)
    for k in range(n - 1):
        if m[k][k] == 0:
            swap = next((i for i in range(k + 1, n) if m[i][k] != 0), None)
            if swap is None:
                return Fraction(0)
            m[k], m[swap] = m[swap], m[k]
            sign = -sign
        for i in range(k + 1, n):
            for j in range(k + 1, n):
                m[i][j] = (m[i][j] * m[k][k] - m[i][k] * m[k][j]) / prev
        prev = m[k][k]
    return sign * m[n - 1][n - 1]


def distinct_indices(xs, bound, what):
    need(all(isinstance(x, int) and 0 <= x < bound for x in xs), f"{what}: index out of range")
    need(len(set(xs)) == len(xs), f"{what}: repeated index")


# Polynomials in one variable: coefficient lists, lowest degree first.
def ptrim(p):
    p = list(p)
    while p and p[-1] == 0:
        p.pop()
    return p


def padd(a, b):
    n = max(len(a), len(b))
    return ptrim([(a[i] if i < len(a) else 0) + (b[i] if i < len(b) else 0) for i in range(n)])


def pmul(a, b):
    if not a or not b:
        return []
    out = [0] * (len(a) + len(b) - 1)
    for i, x in enumerate(a):
        for j, y in enumerate(b):
            out[i + j] += x * y
    return ptrim(out)


def peq(a, b):
    return ptrim(a) == ptrim(b)


# ---------------------------------------------------------------------------
# Claim kinds
# ---------------------------------------------------------------------------

def k_rank(inp, out, wit):
    A = mat(inp["matrix"])
    m, n, _ = A
    r = dec(out)
    need(isinstance(r, int) and 0 <= r <= min(m, n), "rank out of range")
    rows, cols, free = dec(wit["rows"]), dec(wit["cols"]), dec(wit["kernel_cols"])
    need(len(rows) == r and len(cols) == r, "minor size differs from the rank")
    distinct_indices(rows, m, "minor rows")
    distinct_indices(cols, n, "minor columns")
    need(det([[A[2][i][j] for j in cols] for i in rows]) != 0, "the named minor is singular")
    K = mat(wit["kernel"])
    need(K[0] == n - r and K[1] == n, "kernel must hold n - rank vectors of length n")
    for vec in K[2]:
        need(all(x == 0 for x in matvec(A, vec)), "a kernel vector is not in the kernel")
    distinct_indices(free, n, "kernel columns")
    need(len(free) == n - r, "kernel column count")
    need(det([[vec[j] for j in free] for vec in K[2]]) != 0, "kernel vectors are dependent")
    return f"rank={r}"


def k_determinant(inp, out, wit):
    A = mat(inp["matrix"])
    n = A[0]
    need(A[1] == n, "determinant of a non-square matrix")
    perm, L, U = dec(wit["perm"]), mat(wit["L"]), mat(wit["U"])
    need(sorted(perm) == list(range(n)), "perm is not a permutation")
    need(L[0] == L[1] == U[0] == U[1] == n, "factor shapes")
    for i in range(n):
        need(L[2][i][i] == 1, "L is not unit diagonal")
        for j in range(i + 1, n):
            need(L[2][i][j] == 0, "L is not lower triangular")
        for j in range(i):
            need(U[2][i][j] == 0, "U is not upper triangular")
    PA = (n, n, [A[2][perm[i]] for i in range(n)])
    need(same(mmul(L, U), PA), "P A != L U")
    inversions = sum(1 for i in range(n) for j in range(i + 1, n) if perm[i] > perm[j])
    d = Fraction(-1 if inversions % 2 else 1)
    for i in range(n):
        d *= U[2][i][i]
    need(d == dec(out), f"determinant {d} != claimed {dec(out)}")
    return f"det={d}"


def k_smith(inp, out, wit):
    A = mat(inp["matrix"])
    m, n, _ = A
    ds = dec(out)
    U, V, Ui, Vi = mat(wit["U"]), mat(wit["V"]), mat(wit["U_inv"]), mat(wit["V_inv"])
    for M_, what in ((A, "A"), (U, "U"), (V, "V"), (Ui, "U_inv"), (Vi, "V_inv")):
        need(all_integral(M_), f"{what} is not an integer matrix")
    need(U[0] == U[1] == m and V[0] == V[1] == n, "transform shapes")
    need(same(mmul(U, Ui), eye(m)), "U U_inv != I")
    need(same(mmul(V, Vi), eye(n)), "V V_inv != I")
    D = mmul(mmul(U, A), V)
    need(len(ds) <= min(m, n), "too many invariant factors")
    for i in range(m):
        for j in range(n):
            want = ds[i] if (i == j and i < len(ds)) else 0
            need(D[2][i][j] == want, f"(U A V)[{i}][{j}] = {D[2][i][j]}, expected {want}")
    for i, d in enumerate(ds):
        need(integral(d) and d > 0, "invariant factor must be a positive integer")
        if i + 1 < len(ds):
            need(ds[i + 1] % d == 0, "invariant factors do not divide in order")
    return f"invariant factors {ds}"


def k_linear_solution(inp, out, wit):
    A, b, x, inv = mat(inp["matrix"]), dec(inp["rhs"]), dec(out), mat(wit["inverse"])
    n = A[0]
    need(A[1] == n and inv[0] == inv[1] == n, "shapes")
    need(same(mmul(A, inv), eye(n)), "A A^-1 != I")
    need(len(x) == n and matvec(A, x) == list(b), "A x != b")
    return "unique solution"


def k_solve_enclosure(inp, out, wit):
    A, b, x, R = mat(inp["matrix"]), dec(inp["rhs"]), dec(inp["received"]), mat(inp["inverse"])
    w, dA, db = dec(inp["weights"]), mat(inp["matrix_radii"]), dec(inp["rhs_radii"])
    n = A[0]
    need(A[1] == n and R[0] == R[1] == n and dA[0] == dA[1] == n, "shapes")
    need(len(b) == len(x) == len(w) == len(db) == n, "vector lengths")
    need(all(wi > 0 for wi in w), "weights must be positive")
    need(all(r >= 0 for row in dA[2] for r in row) and all(r >= 0 for r in db), "radii must be nonnegative")
    need(dec(wit["norm"]) == "weighted-max", "unknown norm")
    a, r, da = A[2], R[2], dA[2]
    res = [b[i] - sum(a[i][j] * x[j] for j in range(n)) for i in range(n)]
    defect = [[(1 if i == j else 0) - sum(r[i][k] * a[k][j] for k in range(n)) for j in range(n)]
              for i in range(n)]
    forcing = [abs(sum(r[i][j] * res[j] for j in range(n)))
               + sum(abs(r[i][j]) * (db[j] + sum(da[j][k] * abs(x[k]) for k in range(n)))
                     for j in range(n)) for i in range(n)]
    major = [[abs(defect[i][j]) + sum(abs(r[i][k]) * da[k][j] for k in range(n)) for j in range(n)]
             for i in range(n)]
    weighted = [sum(major[i][j] * w[j] for j in range(n)) for i in range(n)]
    theta = max(weighted[i] / w[i] for i in range(n))
    eta = max(forcing[i] / w[i] for i in range(n))
    status = dec(out["status"])
    boxes = dec(out["boxes"])
    if status == "unknown":
        need(boxes == [], "an unknown result claims no boxes")
        return f"no enclosure claimed (theta={theta})"
    need(status == "proved", f"unknown status {status!r}")
    need(theta < 1, f"theta = {theta} is not below 1")
    need(len(boxes) == n, "box count")
    for i in range(n):
        rad = forcing[i] + weighted[i] * eta / (1 - theta)
        lo, hi = boxes[i]
        need(lo <= x[i] - rad and x[i] + rad <= hi, f"box {i} does not contain the proved enclosure")
    return f"enclosure proved (theta={float(theta):.3g})"


def k_psd(inp, out, wit):
    M = mat(inp["matrix"])
    n = M[0]
    need(M[1] == n, "PSD of a non-square matrix")
    need(all(M[2][i][j] == M[2][j][i] for i in range(n) for j in range(n)), "matrix is not symmetric")
    if dec(out) is True:
        B, D = mat(wit["B"]), dec(wit["D"])
        need(B[1] == n and B[0] == len(D), "factor shapes")
        need(all(d > 0 for d in D), "weights must be positive")
        BtD = (n, B[0], [[B[2][k][i] * D[k] for k in range(B[0])] for i in range(n)])
        need(same(mmul(BtD, B), M), "M != B^T diag(D) B")
        return "positive semidefinite"
    need(dec(out) is False, "output must be a boolean")
    v = dec(wit["v"])
    need(len(v) == n, "direction length")
    q = sum(v[i] * M[2][i][j] * v[j] for i in range(n) for j in range(n))
    need(q < 0, "v^T M v is not negative")
    return f"not PSD (v^T M v = {q})"


def k_integer_gcd(inp, out, wit):
    a, b, g = dec(inp["a"]), dec(inp["b"]), dec(out)
    s, t, qa, qb = (dec(wit[k]) for k in ("s", "t", "a_over_g", "b_over_g"))
    need(all(isinstance(x, int) for x in (a, b, g, s, t, qa, qb)), "integers required")
    need(g >= 0, "gcd must be nonnegative")
    need(s * a + t * b == g, "s a + t b != g")
    need(g * qa == a and g * qb == b, "g does not divide both")
    return f"gcd={g}"


def k_poly_gcd(inp, out, wit):
    a, b, g = ptrim(dec(inp["a"])), ptrim(dec(inp["b"])), ptrim(dec(out))
    s, t, qa, qb = (ptrim(dec(wit[k])) for k in ("s", "t", "a_over_g", "b_over_g"))
    need(g == [] or g[-1] == 1, "gcd must be monic")
    need(peq(padd(pmul(s, a), pmul(t, b)), g), "s a + t b != g")
    need(peq(pmul(g, qa), a) and peq(pmul(g, qb), b), "g does not divide both")
    return f"gcd degree {max(0, len(g) - 1)}"


def expand(e, vars_):
    """Sparse expansion: dict exponent-tuple -> nonzero Fraction."""
    k = len(vars_)
    if "const" in e:
        c = Fraction(dec(e["const"]))
        return {(0,) * k: c} if c != 0 else {}
    if "var" in e:
        need(e["var"] in vars_, f"variable {e['var']!r} not listed")
        ex = [0] * k
        ex[vars_.index(e["var"])] = 1
        return {tuple(ex): Fraction(1)}
    op, args = e["op"], e["args"]

    def add(p, q, sgn=1):
        r = dict(p)
        for m_, c in q.items():
            r[m_] = r.get(m_, 0) + sgn * c
            if r[m_] == 0:
                del r[m_]
        return r

    def mul(p, q):
        r = {}
        for m1, c1 in p.items():
            for m2, c2 in q.items():
                m_ = tuple(x + y for x, y in zip(m1, m2))
                r[m_] = r.get(m_, 0) + c1 * c2
                if r[m_] == 0:
                    del r[m_]
        return r

    parts = [expand(x, vars_) for x in args]
    if op == "+":
        acc = {}
        for p in parts:
            acc = add(acc, p)
        return acc
    if op == "*":
        acc = {(0,) * k: Fraction(1)}
        for p in parts:
            acc = mul(acc, p)
        return acc
    if op == "-":
        need(parts, "empty difference")
        if len(parts) == 1:
            return add({}, parts[0], -1)
        acc = parts[0]
        for p in parts[1:]:
            acc = add(acc, p, -1)
        return acc
    if op == "expt":
        n = dec(e["k"])
        need(isinstance(n, int) and 0 <= n <= 4096 and len(parts) == 1, "bad exponent")
        acc = {(0,) * k: Fraction(1)}
        for _ in range(n):
            acc = mul(acc, parts[0])
        return acc
    raise Reject(f"unknown operator {op!r}")


def collect_vars(e, acc):
    if "var" in e:
        acc.add(e["var"])
    for x in e.get("args", []):
        collect_vars(x, acc)
    return acc


def k_polynomial_identity(inp, out, wit):
    vars_ = list(wit["vars"])
    need(all(isinstance(v, str) for v in vars_) and len(set(vars_)) == len(vars_), "variable list")
    used = collect_vars(inp["lhs"], set()) | collect_vars(inp["rhs"], set())
    need(used <= set(vars_), "an expression uses an unlisted variable")
    l, r = expand(inp["lhs"], vars_), expand(inp["rhs"], vars_)
    diff = dict(l)
    for m_, c in r.items():
        diff[m_] = diff.get(m_, 0) - c
        if diff[m_] == 0:
            del diff[m_]
    claimed = {}
    for term in wit["difference"]:
        ex = tuple(dec(term["e"]))
        need(len(ex) == len(vars_) and ex not in claimed, "difference term exponents")
        c = Fraction(dec(term["c"]))
        need(c != 0, "zero coefficient in the stated difference")
        claimed[ex] = c
    need(claimed == diff, "the stated normal form of lhs - rhs is not the expansion")
    need(dec(out) == (len(diff) == 0), "output disagrees with the expansion")
    return "identity holds" if not diff else f"identity fails ({len(diff)} terms differ)"


def pratt(node, depth=0):
    need(depth < 64, "Pratt tree too deep")
    n = dec(node["n"])
    if n == 2:
        need(set(node) == {"n"}, "the base node 2 carries no data")
        return n
    a, factors = dec(node["a"]), node["factors"]
    need(n > 2 and 1 < a < n, "Pratt node range")
    prod = 1
    for f in factors:
        q, e = dec(f["q"]), dec(f["e"])
        need(isinstance(e, int) and e >= 1, "exponent")
        need(pratt(f["cert"], depth + 1) == q, "sub-certificate is for another number")
        prod *= q ** e
        need(pow(a, (n - 1) // q, n) != 1, f"a^((n-1)/{q}) = 1 mod n")
    need(prod == n - 1, "the factorization does not multiply to n - 1")
    need(pow(a, n - 1, n) == 1, "a^(n-1) != 1 mod n")
    return n


def k_primality(inp, out, wit):
    n, prime = dec(inp["n"]), dec(out)
    need(isinstance(n, int) and isinstance(prime, bool), "types")
    if prime:
        need(pratt(wit["pratt"]) == n, "the Pratt certificate is for another number")
        return f"{n} is prime (Pratt)"
    if "reason" in wit:
        need(dec(wit["reason"]) == "less-than-two" and n < 2, "n < 2 reason")
        return f"{n} < 2"
    if "factor" in wit:
        f = dec(wit["factor"])
        need(1 < f < n and n % f == 0, "not a proper factor")
        return f"{n} = {f} * {n // f}"
    a = dec(wit["miller_rabin_base"])
    need(n > 3 and n % 2 == 1 and 2 <= a <= n - 2, "Miller-Rabin base range")
    d, s = n - 1, 0
    while d % 2 == 0:
        d, s = d // 2, s + 1
    x = pow(a, d, n)
    passes = x in (1, n - 1)
    for _ in range(s - 1):
        if passes:
            break
        x = x * x % n
        passes = x == n - 1
    need(not passes, "the base does not witness compositeness")
    return f"{n} is composite (Miller-Rabin base {a})"


def centered_bound(q, r):
    return sum((abs(c) * r ** i for i, c in enumerate(q) if i >= 1), Fraction(0))


def k_polynomial_range(inp, out, wit):
    p = dec(inp["poly"])
    lo, hi = dec(inp["box"])
    need(lo <= hi, "empty box")
    c, q = dec(wit["center"]), dec(wit["shifted"])
    need(lo <= c <= hi, "centre outside the box")
    # p(x) = sum q_i (x - c)^i, checked by expanding the right side.
    acc, power = [], [Fraction(1)]
    for qi in q:
        acc = padd(acc, [qi * x for x in power])
        power = pmul(power, [-c, Fraction(1)])
    need(peq(acc, p), "the re-expansion about the centre is not the polynomial")
    r = max(hi - c, c - lo)
    s = centered_bound(q, r)
    q0 = q[0] if q else 0
    L, H = dec(out)
    need(L <= q0 - s and q0 + s <= H, "the stated range does not contain the centred-form enclosure")
    return f"range within [{L}, {H}]"


def k_taylor_model_range(inp, out, wit):
    cs, x0, r = dec(inp["coeffs"]), dec(inp["center"]), dec(inp["radius"])
    Rlo, Rhi = dec(inp["remainder"])
    need(r >= 0 and Rlo <= Rhi, "radius or remainder malformed")
    need(dec(wit["rounding"]) == "outward", "unknown rounding")
    need(dec(wit["order"]) == len(cs) - 1, "order does not match the coefficients")
    s = centered_bound(cs, r)
    c0 = cs[0] if cs else 0
    L, H = dec(out)
    need(L <= c0 - s + Rlo and c0 + s + Rhi <= H,
         "the stated range does not contain P([-r, r]) + R")
    return f"range within [{float(L):.17g}, {float(H):.17g}] given the remainder premise"


def k_cocycle(inp, out, wit):
    D, z = mat(inp["coboundary_map"]), dec(inp["cochain"])
    product = matvec(D, z)
    need(dec(wit["product"]) == product, "the stated product is not D z")
    zero = all(x == 0 for x in product)
    need(dec(out) == zero, "output disagrees with D z")
    return "cocycle" if zero else "not a cocycle"


def k_cohomology_class(inp, out, wit):
    D, z = mat(inp["coboundary_map"]), dec(inp["cocycle"])
    m, n, _ = D
    need(all_integral(D) and all(integral(x) for x in z) and len(z) == m, "integer data required")
    verdict = dec(out)
    if verdict == "coboundary":
        w = dec(wit["w"])
        need(all(integral(x) for x in w) and len(w) == n, "w must be an integer vector")
        need(matvec(D, w) == list(z), "D w != z")
        return "coboundary"
    need(verdict == "nontrivial", f"unknown verdict {verdict!r}")
    U, V, Ui, Vi = mat(wit["U"]), mat(wit["V"]), mat(wit["U_inv"]), mat(wit["V_inv"])
    for M_ in (U, V, Ui, Vi):
        need(all_integral(M_), "transforms must be integer matrices")
    need(same(mmul(U, Ui), eye(m)) and same(mmul(V, Vi), eye(n)), "transforms are not invertible over Z")
    ds = dec(wit["diagonal"])
    need(all(integral(d) and d > 0 for d in ds), "diagonal entries must be positive integers")
    S = mmul(mmul(U, D), V)
    for i in range(m):
        for j in range(n):
            need(S[2][i][j] == (ds[i] if i == j and i < len(ds) else 0), "U D V is not the stated diagonal")
    i = dec(wit["index"])
    need(isinstance(i, int) and 0 <= i < m, "index out of range")
    y = matvec(U, z)
    if i < len(ds):
        need(y[i] % ds[i] != 0, "(U z)_i is a multiple of d_i")
    else:
        need(y[i] != 0, "(U z)_i is zero past the rank")
    return "not a coboundary over Z"


# ---------------------------------------------------------------------------
# ideal_invariance (ADR-0066): X(I) inside I for I = <f_1..f_s> in Q[x_1..x_n]
#
# Subject (inputs): schema, ring (coefficients, ordered variables), generators,
# field. Witness: the cofactor matrix C. The checker computes every Lie
# derivative X(f_i) = sum_k X_k * d f_i / d x_k itself and requires
# X(f_i) - sum_j C_ij f_j to have no terms. Polynomials are canonical term
# lists; a non-canonical encoding is rejected, never normalized.
#
# Failure classes carry stable identifiers:
#   invalid.*      the claim is not a valid certificate          REJECTED
#   unsupported.*  outside the version 1 arithmetic fragment     REJECTED
#   resource.*     a stated limit was reached                    INCONCLUSIVE
#   subject.*      true, but not the proposition expected        SUBJECT-MISMATCH
# ---------------------------------------------------------------------------

class Inconclusive(Exception):
    pass


II_SCHEMA = "ideal_invariance.v1"
II_SUBJECT_DOMAIN = "eshkol.certificate.subject.v1:"
II_LIMITS = {
    "claim-bytes": 4 * 1024 * 1024,
    "variables": 16,
    "generators": 32,
    "input-terms": 4096,                    # per input polynomial
    "input-exponent": 64,                   # per variable
    "input-coefficient-bits": 4096,         # numerator and denominator, each
    "intermediate-terms": 65536,            # in the one accumulator
    "intermediate-coefficient-bits": 16384, # numerator and denominator, each
    "term-products": 1 << 22,               # per claim
    "work": 1 << 34,                        # deterministic work units per claim
    "residence": 64 * 1024 * 1024,          # estimated live bytes per claim
}

# Limits of one document, whatever kinds it holds. A document beyond one of
# them is INCONCLUSIVE (resource.document-*): nothing is asserted about it.
DOCUMENT_LIMITS = {
    "document-bytes": 64 * 1024 * 1024,     # encoded file size, tested before the file is read
    "document-claims": 4096,                # claims in one document
    "document-work": 1 << 36,               # work units over all ideal_invariance claims of one document
    "document-term-products": 1 << 25,      # term products over all ideal_invariance claims of one document
    "json-integer-digits": 4300,            # decimal digits of one JSON integer literal
}


class DocumentBudget:
    """Work and term products of every accounted claim of one document, summed, whatever the claim's
    verdict: what a refused or stopped claim consumed before its verdict is counted like any other.
    peak is the largest residence estimate any one claim of the document reached."""

    def __init__(self):
        self.work = 0
        self.products = 0
        self.peak = 0


class OversizedInteger(Exception):
    """A JSON integer literal longer than the checker converts. The text is valid JSON; it is not malformed."""


def ii_reject(ident, msg):
    raise Reject(f"{ident}: {msg}")


def ii_stop(ident, msg):
    raise Inconclusive(f"resource.{ident}: {msg} (limit {II_LIMITS[ident]})")


class IIBudget:
    """Deterministic accounting of one claim: term products, work and residence.

    Work is charged from the sizes of the operands, before the operation, so
    transient growth is paid for even when the normalized result is small.
    One unit is about one machine word of big-integer arithmetic. Charged:
    decimal conversion and lowest-terms test of every input coefficient, every
    input term, every derivative term, every operand table, and every product
    with its accumulation and renormalization. Residence is an estimate of the
    polynomial values this checker holds; it is not the memory of the process,
    which also holds the parsed document (see --memory-limit-mib)."""

    def __init__(self, document=None):
        self.products = 0
        self.work = 0
        self.live = 0
        self.peak = 0
        self.document = document

    def charge(self, units):
        self.work += units
        if self.work > II_LIMITS["work"]:
            ii_stop("work", "arithmetic work budget exhausted")
        if self.document is not None:
            self.document.work += units
            if self.document.work > DOCUMENT_LIMITS["document-work"]:
                raise Inconclusive("resource.document-work: aggregate arithmetic work of the document exhausted "
                                   f"(limit {DOCUMENT_LIMITS['document-work']})")

    def multiply(self, count):
        self.products += count
        if self.products > II_LIMITS["term-products"]:
            ii_stop("term-products", "term-product budget exhausted")
        if self.document is not None:
            self.document.products += count
            if self.document.products > DOCUMENT_LIMITS["document-term-products"]:
                raise Inconclusive("resource.document-term-products: aggregate term products of the document exhausted "
                                   f"(limit {DOCUMENT_LIMITS['document-term-products']})")

    def hold(self, nbytes):
        self.live += nbytes
        if self.live > self.peak:
            self.peak = self.live
            if self.document is not None and self.peak > self.document.peak:
                self.document.peak = self.peak
        if self.live > II_LIMITS["residence"]:
            ii_stop("residence", "aggregate live residence exhausted")

    def release(self, nbytes):
        self.live -= nbytes


def ii_bits(c):
    return c.numerator.bit_length() + c.denominator.bit_length()


def ii_term_bytes(n, c):
    return 96 + 8 * n + (ii_bits(c) + 7) // 8


def ii_poly_bytes(p, n):
    return sum(ii_term_bytes(n, c) for c in p.values())


II_DECIMAL_DIGITS = II_LIMITS["input-coefficient-bits"] * 30103 // 100000 + 2   # digits of 2^bits, and a sign


def ii_canonical_int(text, what, budget):
    if not isinstance(text, str):
        ii_reject("invalid.noncanonical", f"{what} is not a canonical decimal integer")
    if len(text) > II_DECIMAL_DIGITS:
        # Refused by length: converting an unbounded decimal string is itself unbounded work.
        ii_stop("input-coefficient-bits", f"{what} has {len(text)} characters")
    budget.charge(8 + len(text) * len(text) // 64)
    if not (text.isascii() and (text[1:] if text.startswith("-") else text).isdigit() and str(int(text)) == text):
        ii_reject("invalid.noncanonical", f"{what} is not a canonical decimal integer")
    return int(text)


def ii_coefficient(v, budget):
    c = ii_rational(v, budget)
    if c == 0:
        ii_reject("invalid.noncanonical", "a zero coefficient; the zero polynomial is the empty list")
    return c


def ii_rational(v, budget):
    """A canonical exact rational, zero included: {"t":"z","v"} or {"t":"q","n","d"} in lowest terms."""
    if not (isinstance(v, dict) and v.get("t") in ("z", "q")):
        ii_reject("unsupported.number", "a coefficient is not an exact rational (tags z and q only)")
    if v["t"] == "z":
        if list(v.keys()) != ["t", "v"]:
            ii_reject("invalid.noncanonical", "integer coefficient fields")
        num, den = ii_canonical_int(v["v"], "an integer coefficient", budget), 1
    else:
        if list(v.keys()) != ["t", "n", "d"]:
            ii_reject("invalid.noncanonical", "rational coefficient fields")
        num, den = ii_canonical_int(v["n"], "a numerator", budget), ii_canonical_int(v["d"], "a denominator", budget)
        if den <= 1:
            ii_reject("invalid.noncanonical", "a rational coefficient needs a denominator above one; an integer is encoded as z")
        budget.charge(num.bit_length() * den.bit_length() // 64)
        if math.gcd(num, den) != 1:
            ii_reject("invalid.noncanonical", "a rational coefficient is not in lowest terms")
    if max(abs(num).bit_length(), den.bit_length()) > II_LIMITS["input-coefficient-bits"]:
        ii_stop("input-coefficient-bits", "an input coefficient is too long")
    return Fraction(num, den)


def ii_polynomial(v, n, what, budget):
    """A canonical term list -> {exponent tuple: Fraction}."""
    if not isinstance(v, list):
        ii_reject("invalid.shape", f"{what} is not a term list")
    if len(v) > II_LIMITS["input-terms"]:
        ii_stop("input-terms", f"{what} has {len(v)} terms")
    poly, previous = {}, None
    for term in v:
        if not (isinstance(term, dict) and list(term.keys()) == ["e", "c"]):
            ii_reject("invalid.noncanonical", f"a term of {what} must be exactly {{e, c}}")
        e = term["e"]
        if not (isinstance(e, list) and len(e) == n and all(type(x) is int for x in e)):
            ii_reject("invalid.shape", f"an exponent list of {what} is not {n} integers")
        if any(x < 0 for x in e):
            ii_reject("unsupported.negative-exponent", f"{what} has a negative exponent")
        if any(x > II_LIMITS["input-exponent"] for x in e):
            ii_stop("input-exponent", f"{what} has an exponent above the limit")
        e = tuple(e)
        if previous is not None and not previous > e:
            ii_reject("invalid.noncanonical", f"the terms of {what} are not in strictly decreasing lexicographic order")
        previous = e
        budget.charge(8 + n)
        poly[e] = ii_coefficient(term["c"], budget)
    budget.hold(ii_poly_bytes(poly, n))
    return poly


def ii_subject_id(kind, inputs):
    return "sha256:" + hashlib.sha256(
        (II_SUBJECT_DOMAIN + canonical({"kind": kind, "inputs": inputs})).encode("utf-8")).hexdigest()


def ii_derivative(f, k, n, budget):
    out = {}
    for e, c in f.items():
        budget.charge(4 + n + ii_bits(c) // 64)
        if e[k]:
            out[e[:k] + (e[k] - 1,) + e[k + 1:]] = c * e[k]
    return out


def ii_addmul(acc, a, b, sign, n, budget):
    """acc += sign * a * b, with every product and accumulation charged."""
    if not a or not b:
        return
    budget.multiply(len(a) * len(b))
    cap = II_LIMITS["intermediate-coefficient-bits"]
    budget.charge(4 * len(b))
    table = 72 * len(b)
    budget.hold(table)
    sizes_b = [(e, c, ii_bits(c)) for e, c in b.items()]
    for ea, ca in a.items():
        la = ii_bits(ca)
        for eb, cb, lb in sizes_b:
            m = tuple(x + y for x, y in zip(ea, eb))
            old = acc.get(m)
            lo = ii_bits(old) if old is not None else 0
            # multiply (schoolbook), then add and renormalize two fractions
            budget.charge(16 + n + (la * lb) // 64 + ((la + lb + lo) ** 2) // 4096)
            value = ca * cb if sign > 0 else -(ca * cb)
            if old is not None:
                budget.release(ii_term_bytes(n, old))
                value = old + value
            if value == 0:
                if old is not None:
                    del acc[m]
                continue
            if max(value.numerator.bit_length(), value.denominator.bit_length()) > cap:
                ii_stop("intermediate-coefficient-bits", "an intermediate coefficient is too long")
            acc[m] = value
            budget.hold(ii_term_bytes(n, value))
            if len(acc) > II_LIMITS["intermediate-terms"]:
                ii_stop("intermediate-terms", "an intermediate polynomial has too many terms")
    budget.release(table)


def k_ideal_invariance(inp, out, wit, document=None):
    budget = IIBudget(document)
    try:
        return ii_check(inp, out, wit, budget)
    except (MemoryError, RecursionError, OverflowError) as e:
        raise Inconclusive(f"resource.checker-failure: {type(e).__name__}")


def ii_check(inp, out, wit, budget):
    if list(inp.keys()) != ["schema", "ring", "generators", "field"]:
        ii_reject("invalid.shape", "inputs must be exactly schema, ring, generators, field, in this order")
    if inp["schema"] != II_SCHEMA:
        ii_reject("unsupported.schema", f"schema must be {II_SCHEMA}")
    ring = inp["ring"]
    if not (isinstance(ring, dict) and list(ring.keys()) == ["coefficients", "variables"]):
        ii_reject("invalid.shape", "ring must be exactly coefficients, variables")
    if ring["coefficients"] != "Q":
        ii_reject("unsupported.coefficient-ring", "version 1 admits the rationals only")
    names = ring["variables"]
    if not (isinstance(names, list) and names and all(isinstance(v, str) and v for v in names)
            and len(set(names)) == len(names)):
        ii_reject("invalid.shape", "variables must be a non-empty list of distinct names")
    n = len(names)
    if n > II_LIMITS["variables"]:
        ii_stop("variables", f"{n} variables")
    gens, field = inp["generators"], inp["field"]
    if not (isinstance(gens, list) and gens):
        ii_reject("invalid.shape", "at least one generator is required")
    s = len(gens)
    if s > II_LIMITS["generators"]:
        ii_stop("generators", f"{s} generators")
    if not (isinstance(field, list) and len(field) == n):
        ii_reject("invalid.shape", f"the field needs one component per variable ({n})")
    if list(wit.keys()) != ["cofactors"]:
        ii_reject("invalid.shape", "the witness must be exactly cofactors")
    cof = wit["cofactors"]
    if not (isinstance(cof, list) and len(cof) == s and all(isinstance(r, list) and len(r) == s for r in cof)):
        ii_reject("invalid.shape", f"cofactors must be {s} rows of {s} polynomials")
    if out != {"t": "bool", "v": True}:
        ii_reject("invalid.output", "the output of an invariance claim is the constant true")
    F = [ii_polynomial(g, n, f"generator {i}", budget) for i, g in enumerate(gens)]
    X = [ii_polynomial(x, n, f"field component {k}", budget) for k, x in enumerate(field)]
    C = [[ii_polynomial(c, n, f"cofactor ({i},{j})", budget) for j, c in enumerate(row)] for i, row in enumerate(cof)]
    for i in range(s):
        acc = {}
        for k in range(n):
            if X[k]:
                d = ii_derivative(F[i], k, n, budget)
                held = ii_poly_bytes(d, n)
                budget.hold(held)
                ii_addmul(acc, X[k], d, 1, n, budget)
                budget.release(held)
        for j in range(s):
            ii_addmul(acc, C[i][j], F[j], -1, n, budget)
        if acc:
            ii_reject("invalid.identity-remainder",
                      f"X(f_{i}) - sum_j C_{i}j f_j has {len(acc)} remaining term(s)")
    return (f"X(I) is inside I for {s} generator(s) in {n} variable(s); "
            f"subject={ii_subject_id('ideal_invariance', inp)} "
            f"term_products={budget.products} work={budget.work} peak_residence={budget.peak}")


# ---------------------------------------------------------------------------
# polynomial_map_invariance: g_i(T(x)) = g_i(x) in Q[x_1..x_n]
#
# Subject (inputs): schema, ring, observables, map. The witness is empty: the
# checker forms every composition g_i o T itself and requires g_i o T - g_i to
# have no terms. A claim has no field in which a composition could be supplied.
# The limits, accounting and identifier classes are those of ideal_invariance,
# with one added limit for the composition. The powers of the map's components
# are held for the whole composition and count toward estimated residence.
# ---------------------------------------------------------------------------

PMI_SCHEMA = "polynomial_map_invariance.v1"
II_LIMITS["composition-degree"] = 64          # degree of an observable times degree of the map


def ii_degree(p):
    return max((sum(e) for e in p), default=0)


def ii_ring(ring, extra=()):
    """The variable names of a ring object {coefficients, [parameters,] variables}; parameters first."""
    keys = ["coefficients", *extra, "variables"]
    if not (isinstance(ring, dict) and list(ring.keys()) == keys):
        ii_reject("invalid.shape", "ring must be exactly " + ", ".join(keys))
    if ring["coefficients"] != "Q":
        ii_reject("unsupported.coefficient-ring", "version 1 admits the rationals only")
    groups = [ring[k] for k in keys[1:]]
    names = [v for g in groups if isinstance(g, list) for v in g]
    if not (all(isinstance(g, list) for g in groups) and ring["variables"]
            and all(isinstance(v, str) and v for v in names) and len(set(names)) == len(names)):
        ii_reject("invalid.shape", "ring names must be lists of distinct non-empty names, with at least one variable")
    if len(names) > II_LIMITS["variables"]:
        ii_stop("variables", f"{len(names)} variables")
    return groups


def ii_compose(g, images, n, budget):
    """g(images[0], .., images[n-1]) as {exponent tuple: Fraction}; every multiplication is charged.
    images[k] is None where variable k is mapped to itself."""
    one = {(0,) * n: Fraction(1)}
    degree = max((ii_degree(t) for t in images if t is not None), default=1)
    if ii_degree(g) * max(degree, 1) > II_LIMITS["composition-degree"]:
        ii_stop("composition-degree", f"an observable of degree {ii_degree(g)} composed with a map of degree {degree}")
    powers = {}     # (k, m) -> images[k] ** m

    def unit(k, m):
        return {tuple(m if i == k else 0 for i in range(n)): Fraction(1)}

    def power(k, m):
        if images[k] is None:
            return unit(k, m)
        if m == 1:
            return images[k]
        if (k, m) not in powers:
            acc = {}
            ii_addmul(acc, power(k, m - 1), images[k], 1, n, budget)
            powers[(k, m)] = acc       # its residence stays held until the composition is complete
        return powers[(k, m)]

    out = {}
    for e, c in g.items():
        term, owned = {(0,) * n: c}, 0
        for k in range(n):
            if e[k]:
                product = {}
                ii_addmul(product, term, power(k, e[k]), 1, n, budget)
                budget.release(owned)
                term, owned = product, ii_poly_bytes(product, n)
        ii_addmul(out, term, one, 1, n, budget)
        budget.release(owned)
    budget.release(sum(ii_poly_bytes(p, n) for p in powers.values()))
    return out


def pmi_inputs(inp, budget):
    """Shape and canonical form of a polynomial_map_invariance proposition -> (names, observables, map)."""
    if not (isinstance(inp, dict) and list(inp.keys()) == ["schema", "ring", "observables", "map"]):
        ii_reject("invalid.shape", "inputs must be exactly schema, ring, observables, map, in this order")
    if inp["schema"] != PMI_SCHEMA:
        ii_reject("unsupported.schema", f"schema must be {PMI_SCHEMA}")
    (names,) = ii_ring(inp["ring"])
    n = len(names)
    obs, tmap = inp["observables"], inp["map"]
    if not (isinstance(obs, list) and obs):
        ii_reject("invalid.shape", "at least one observable is required")
    if len(obs) > II_LIMITS["generators"]:
        ii_stop("generators", f"{len(obs)} observables")
    if not (isinstance(tmap, list) and len(tmap) == n):
        ii_reject("invalid.shape", f"the map needs one component per variable ({n})")
    for k, t in enumerate(tmap):
        if isinstance(t, dict):
            ii_reject("unsupported.rational-map", f"map component {k} is not a polynomial term list")
    G = [ii_polynomial(g, n, f"observable {i}", budget) for i, g in enumerate(obs)]
    T = [ii_polynomial(t, n, f"map component {k}", budget) for k, t in enumerate(tmap)]
    return names, G, T


def k_polynomial_map_invariance(inp, out, wit, document=None, registry=None):
    budget = IIBudget(document)
    try:
        if wit != {}:
            ii_reject("invalid.shape", "the witness of a map-invariance claim is empty; no composition is supplied")
        if out != {"t": "bool", "v": True}:
            ii_reject("invalid.output", "the output of an invariance claim is the constant true")
        names, G, T = pmi_inputs(inp, budget)
        n = len(names)
        for i, g in enumerate(G):
            acc = ii_compose(g, T, n, budget)
            ii_addmul(acc, g, {(0,) * n: Fraction(1)}, -1, n, budget)
            if acc:
                ii_reject("invalid.invariance-remainder", f"g_{i} o T - g_{i} has {len(acc)} remaining term(s)")
        subject = ii_subject_id("polynomial_map_invariance", inp)
        if registry is not None:
            registry.proposition = (names, G, T, subject, 1)
        return (f"g o T = g for {len(G)} observable(s) in {n} variable(s); "
                f"subject={subject} "
                f"term_products={budget.products} work={budget.work} peak_residence={budget.peak}")
    except (MemoryError, RecursionError, OverflowError) as e:
        raise Inconclusive(f"resource.checker-failure: {type(e).__name__}")


# ---------------------------------------------------------------------------
# parametric_map_invariance and polynomial_map_invariance_instance (ADR-0068)
#
# Parent: in Q[theta_1..theta_p, x_1..x_n],
#     g_i(T_theta(x)) - g_i(x) = sum_k M_ik(theta, x) h_k(theta),
# with assumptions h_k in the parameters only and cofactors M as witness.
# Instance: a concrete polynomial_map_invariance proposition, a reference to a
# parent already accepted in the same document, and one rational per parameter. The
# checker evaluates every assumption at the substitution, instantiates the
# parent's map itself and compares the result with the stated proposition.
# The subject of an instance is the subject of the direct claim about the same
# proposition: how a proposition was established is not part of its identity.
# ---------------------------------------------------------------------------

PAR_KIND, INST_KIND = "parametric_map_invariance", "polynomial_map_invariance_instance"
PAR_SCHEMA = "parametric_map_invariance.v1"
INST_SCHEMA = "polynomial_map_invariance_instance.v1"
INST_PARENT_SCHEMAS = (PAR_SCHEMA,)           # the parent schema versions instance v1 admits
II_LIMITS["registry-entries"] = 256           # parametric claims recorded in one document
II_LIMITS["registry-residence"] = 64 << 20    # estimated bytes of the accepted parents and propositions held for one document


class ParentRegistry:
    """The dependency record of the document being checked: its parametric claims and its concrete
    map-invariance propositions, by evidence id, with their outcomes (ADR-0071).

    An entry is written only by this checker having checked the claim in the
    current document. An accepted entry is never replaced. begin_document
    discards every entry: a claim of another document, earlier or later in the
    same invocation, is not a dependency. Nothing is read from or written to
    storage. What outlives a document is only what settling an expected
    subject needs: which claim of which document depended on which."""

    def __init__(self):
        self.entries = {}
        self.residence = 0
        self.pending = None      # parsed content of the parametric claim being checked
        self.used = None         # evidence ids the claim being checked resolved as dependencies
        self.document = 0        # ordinal of the document being checked
        self.dependencies = {}   # (document, evidence id) of an accepted claim -> the (document, evidence id) it depends on
        self.derived_subjects = {}   # evidence id of an accepted compact instance -> the subject this run derived
        self.proposition = None      # (names, G, T, subject, depth) of the concrete claim being checked, once it holds
        self.propositions = {}       # this document: evidence id of a concrete map-invariance claim -> its outcome
        self.proposition_residence = 0

    def begin_document(self):
        """Parents and premises are usable within one document only."""
        self.document += 1
        self.entries, self.propositions = {}, {}
        self.residence = self.proposition_residence = 0

    def key(self, evidence):
        return (self.document, evidence)

    def record_proposition(self, claim, verdict):
        """Enter the outcome of a concrete map-invariance claim. An accepted entry is never replaced. A true
        claim whose proposition cannot be held is still accepted; as a premise it is a limit reached."""
        evidence, parsed, self.proposition = claim.get("id"), self.proposition, None
        if not isinstance(evidence, str):
            return
        known = self.propositions.get(evidence)
        if known is not None and known["verdict"] == "ACCEPTED":
            return
        entry = {"verdict": verdict}
        if verdict == "ACCEPTED":
            names, G, T, subject, depth = parsed
            nbytes = sum(ii_poly_bytes(q, len(names)) for q in (*G, *T))
            if self.residence + nbytes > II_LIMITS["registry-residence"]:
                entry = {"verdict": "INCONCLUSIVE"}
            else:
                self.residence += nbytes
                self.proposition_residence += nbytes
                entry = {"verdict": verdict, "subject": subject, "names": names, "G": G, "T": T, "depth": depth}
        self.propositions[evidence] = entry

    def record(self, claim, verdict, detail):
        evidence, parsed, self.pending = claim.get("id"), self.pending, None
        if not isinstance(evidence, str):
            return verdict, detail
        known = self.entries.get(evidence)
        if known is not None and known["verdict"] == "ACCEPTED":
            return verdict, detail
        entry = {"verdict": verdict, "subject": None, "parsed": None}
        if verdict == "ACCEPTED":
            params, names, H, G, T = parsed
            nbytes = sum(ii_poly_bytes(q, len(params) + len(names)) for q in (*H, *G, *T))
            if known is None and len(self.entries) >= II_LIMITS["registry-entries"]:
                verdict, detail = "INCONCLUSIVE", f"resource.registry-entries: too many parametric claims in one document (limit {II_LIMITS['registry-entries']})"
            elif self.residence + nbytes > II_LIMITS["registry-residence"]:
                verdict, detail = "INCONCLUSIVE", f"resource.registry-residence: the accepted parents of this document are too large (limit {II_LIMITS['registry-residence']})"
            else:
                self.residence += nbytes
                entry = {"verdict": verdict, "subject": ii_subject_id(PAR_KIND, claim["inputs"]), "parsed": parsed}
            entry["verdict"] = verdict
        if known is not None or len(self.entries) < II_LIMITS["registry-entries"]:
            self.entries[evidence] = entry
        return verdict, detail


def par_inputs(inp, budget):
    """Shape and canonical form of a parametric proposition -> (parameters, variables, H, G, T)."""
    if not (isinstance(inp, dict) and list(inp.keys()) == ["schema", "ring", "assumptions", "observables", "map"]):
        ii_reject("invalid.shape", "inputs must be exactly schema, ring, assumptions, observables, map, in this order")
    if inp["schema"] != PAR_SCHEMA:
        ii_reject("unsupported.schema", f"schema must be {PAR_SCHEMA}")
    params, names = ii_ring(inp["ring"], extra=("parameters",))
    p, n = len(params), len(names)
    total = p + n
    assumptions, obs, tmap = inp["assumptions"], inp["observables"], inp["map"]
    if not isinstance(assumptions, list):
        ii_reject("invalid.shape", "assumptions must be a list")
    if not (isinstance(obs, list) and obs):
        ii_reject("invalid.shape", "at least one observable is required")
    if len(obs) + len(assumptions) > II_LIMITS["generators"]:
        ii_stop("generators", f"{len(obs)} observables and {len(assumptions)} assumptions")
    if not (isinstance(tmap, list) and len(tmap) == n):
        ii_reject("invalid.shape", f"the map needs one component per variable ({n})")
    for k, h in enumerate(assumptions):
        if not isinstance(h, list):
            ii_reject("unsupported.assumption", f"assumption {k} is not a polynomial equality (a term list meaning h = 0)")
    for k, t in enumerate(tmap):
        if isinstance(t, dict):
            ii_reject("unsupported.rational-map", f"map component {k} is not a polynomial term list")
    H = [ii_polynomial(h, total, f"assumption {k}", budget) for k, h in enumerate(assumptions)]
    G = [ii_polynomial(g, total, f"observable {i}", budget) for i, g in enumerate(obs)]
    T = [ii_polynomial(t, total, f"map component {k}", budget) for k, t in enumerate(tmap)]
    for k, h in enumerate(H):
        if any(any(e[p:]) for e in h):
            ii_reject("unsupported.assumption", f"assumption {k} involves a variable; assumptions are equalities in the parameters only")
    for i, g in enumerate(G):
        if any(any(e[:p]) for e in g):
            ii_reject("unsupported.parametric-observable", f"observable {i} involves a parameter")
    return params, names, H, G, T


def par_check(inp, out, wit, document=None):
    """-> (detail, parsed proposition). Raises Reject or Inconclusive."""
    budget = IIBudget(document)
    try:
        if not (isinstance(wit, dict) and list(wit.keys()) == ["cofactors"]):
            ii_reject("invalid.shape", "witness must be exactly cofactors")
        if out != {"t": "bool", "v": True}:
            ii_reject("invalid.output", "the output of an invariance claim is the constant true")
        params, names, H, G, T = par_inputs(inp, budget)
        total = len(params) + len(names)
        rows = wit["cofactors"]
        if not (isinstance(rows, list) and len(rows) == len(G)
                and all(isinstance(r, list) and len(r) == len(H) for r in rows)):
            ii_reject("invalid.shape", f"cofactors must be {len(G)} rows of {len(H)} term lists")
        M = [[ii_polynomial(c, total, f"cofactor ({i},{k})", budget) for k, c in enumerate(r)] for i, r in enumerate(rows)]
        images = [None] * len(params) + T          # a parameter is mapped to itself
        one = {(0,) * total: Fraction(1)}
        for i, g in enumerate(G):
            acc = ii_compose(g, images, total, budget)
            ii_addmul(acc, g, one, -1, total, budget)
            for k, h in enumerate(H):
                ii_addmul(acc, M[i][k], h, -1, total, budget)
            if acc:
                ii_reject("invalid.identity-remainder",
                          f"g_{i} o T - g_{i} - sum_k M_{i}k h_k has {len(acc)} remaining term(s)")
        detail = (f"g o T_theta - g = sum_k M_k h_k for {len(G)} observable(s), {len(params)} parameter(s), "
                  f"{len(H)} assumption(s); subject={ii_subject_id(PAR_KIND, inp)} "
                  f"term_products={budget.products} work={budget.work} peak_residence={budget.peak}")
        return detail, (params, names, H, G, T)
    except (MemoryError, RecursionError, OverflowError) as e:
        raise Inconclusive(f"resource.checker-failure: {type(e).__name__}")


def k_parametric_map_invariance(inp, out, wit, document=None):
    return par_check(inp, out, wit, document)[0]


def inst_evaluate(poly, values, p, budget):
    """poly(values, x) as {variable exponents: Fraction}: the parameters replaced by rationals, every product charged."""
    cap = II_LIMITS["intermediate-coefficient-bits"]
    out = {}
    for e, c in poly.items():
        value = c
        for j in range(p):
            if e[j]:
                length = ii_bits(values[j]) * e[j]
                if length > cap:
                    ii_stop("intermediate-coefficient-bits", "a power of a substituted value is too long")
                budget.charge(16 + (length * length) // 64 + (ii_bits(value) * length) // 64)
                value = value * values[j] ** e[j]
        if max(value.numerator.bit_length(), value.denominator.bit_length()) > cap:
            ii_stop("intermediate-coefficient-bits", "an instantiated coefficient is too long")
        m = e[p:]
        old = out.get(m)
        budget.charge(16 + len(m) + ((ii_bits(value) + (ii_bits(old) if old is not None else 0)) ** 2) // 4096)
        total = value if old is None else old + value
        if total == 0:
            out.pop(m, None)
        else:
            out[m] = total
    return out


def inst_parent(wit, registry):
    """The registry entry of the accepted parent an instance names. Raises the dependency outcomes."""
    if not (isinstance(wit, dict) and list(wit.keys()) == ["parent", "substitution"]):
        ii_reject("invalid.shape", "witness must be exactly parent, substitution")
    parent = wit["parent"]
    if not (isinstance(parent, dict) and list(parent.keys()) == ["evidence", "subject", "schema"]
            and all(isinstance(v, str) for v in parent.values())):
        ii_reject("invalid.shape", "parent must be exactly evidence, subject, schema, all strings")
    if parent["schema"] not in INST_PARENT_SCHEMAS:
        ii_reject("unsupported.parent-schema", f"instance v1 admits parents of {', '.join(INST_PARENT_SCHEMAS)} only")
    entry = registry.entries.get(parent["evidence"]) if registry is not None else None
    if entry is None:
        ii_reject("dependency.missing", "no parametric claim with this evidence id was checked earlier in this document; "
                                        "an identifier names evidence and does not establish it")
    if entry["verdict"] == "INCONCLUSIVE":
        raise Inconclusive("dependency.inconclusive: the check of the parent stopped at a limit")
    if entry["verdict"] != "ACCEPTED":
        ii_reject("dependency.rejected", "the parent was presented in this document and was not accepted")
    if entry["subject"] != parent["subject"]:
        ii_reject("dependency.subject-mismatch", "the accepted parent is about another subject than the one named")
    return entry


def inst_discharge(entry, sub, budget):
    """The substitution as rationals, after every assumption of the parent was found to be zero at it."""
    params, _, H, _, _ = entry["parsed"]
    p = len(params)
    if not (isinstance(sub, list) and len(sub) == p):
        ii_reject("invalid.substitution", f"the substitution needs one value per parent parameter ({p})")
    try:
        values = [ii_rational(v, budget) for v in sub]
    except Reject as e:
        ii_reject("invalid.substitution", str(e))
    for k, h in enumerate(H):
        if inst_evaluate(h, values, p, budget):
            ii_reject("invalid.assumption-undischarged", f"assumption {k} of the parent is not zero at the substitution")
    return values


def inst_check(inp, out, wit, document=None, registry=None):
    budget = IIBudget(document)
    try:
        if not (isinstance(inp, dict) and list(inp.keys()) == ["schema", "proposition"]):
            ii_reject("invalid.shape", "inputs must be exactly schema, proposition")
        if inp["schema"] != INST_SCHEMA:
            ii_reject("unsupported.schema", f"schema must be {INST_SCHEMA}")
        if out != {"t": "bool", "v": True}:
            ii_reject("invalid.output", "the output of an invariance claim is the constant true")
        names, G, T = pmi_inputs(inp["proposition"], budget)
        entry = inst_parent(wit, registry)
        values = inst_discharge(entry, wit["substitution"], budget)
        params, pnames, H, PG, PT = entry["parsed"]
        p = len(params)
        if pnames != names:
            ii_reject("invalid.instantiation-mismatch", "the variables of the proposition are not the parent's variables")
        if len(G) != len(PG):
            ii_reject("invalid.instantiation-mismatch", f"the parent has {len(PG)} observable(s), the proposition {len(G)}")
        for i, g in enumerate(PG):
            if {e[p:]: c for e, c in g.items()} != G[i]:
                ii_reject("invalid.instantiation-mismatch", f"observable {i} of the proposition is not the parent's")
        for k, t in enumerate(PT):
            if inst_evaluate(t, values, p, budget) != T[k]:
                ii_reject("invalid.instantiation-mismatch", f"map component {k} of the proposition is not the instantiated parent map")
        subject = ii_subject_id("polynomial_map_invariance", inp["proposition"])
        if registry is not None:
            registry.used = [wit["parent"]["evidence"]]
            registry.proposition = (names, G, T, subject, 1)
        return (f"instance of {wit['parent']['evidence']} at {p} parameter value(s); "
                f"subject={subject} "
                f"term_products={budget.products} work={budget.work} peak_residence={budget.peak}")
    except (MemoryError, RecursionError, OverflowError) as e:
        raise Inconclusive(f"resource.checker-failure: {type(e).__name__}")


# ---------------------------------------------------------------------------
# polynomial_map_invariance_compact_instance (ADR-0069)
#
# The same evidence as an instance without the stated proposition: a parent
# reference and a substitution. The checker derives the proposition, encodes
# it canonically and computes its subject identifier, which is that of the
# direct claim about the derived observables and map. The derived proposition
# is admitted only if it would be admissible as stated: it is read back through
# the same validation and limits as a stated one.
# ---------------------------------------------------------------------------

COMPACT_KIND = "polynomial_map_invariance_compact_instance"
COMPACT_SCHEMA = "polynomial_map_invariance_compact_instance.v1"


def ii_encode_rational(c):
    if max(abs(c.numerator).bit_length(), c.denominator.bit_length()) > II_LIMITS["input-coefficient-bits"]:
        ii_stop("input-coefficient-bits", "a coefficient of the derived proposition is too long to be stated")
    if c.denominator == 1:
        return {"t": "z", "v": str(c.numerator)}
    return {"t": "q", "n": str(c.numerator), "d": str(c.denominator)}


def ii_encode_polynomial(poly, budget):
    budget.charge(8 * len(poly) + sum(ii_bits(c) ** 2 // 64 for c in poly.values()))     # ordering and decimal conversion
    return [{"e": list(e), "c": ii_encode_rational(poly[e])} for e in sorted(poly, reverse=True)]


def pmi_encode(names, G, T, budget):
    """The canonical inputs object of the polynomial_map_invariance claim about (names, G, T)."""
    return {"schema": PMI_SCHEMA, "ring": {"coefficients": "Q", "variables": list(names)},
            "observables": [ii_encode_polynomial(g, budget) for g in G],
            "map": [ii_encode_polynomial(t, budget) for t in T]}


def compact_check(inp, out, wit, document=None, registry=None):
    """-> (detail, subject identifier of the derived proposition)."""
    budget = IIBudget(document)
    try:
        if not (isinstance(inp, dict) and list(inp.keys()) == ["schema"]):
            ii_reject("invalid.shape", "inputs must be exactly schema; a compact instance states no proposition")
        if inp["schema"] != COMPACT_SCHEMA:
            ii_reject("unsupported.schema", f"schema must be {COMPACT_SCHEMA}")
        if out != {"t": "bool", "v": True}:
            ii_reject("invalid.output", "the output of an invariance claim is the constant true")
        entry = inst_parent(wit, registry)
        values = inst_discharge(entry, wit["substitution"], budget)
        params, names, H, PG, PT = entry["parsed"]
        p = len(params)
        G = [{e[p:]: c for e, c in g.items()} for g in PG]
        T = [inst_evaluate(t, values, p, budget) for t in PT]
        proposition = pmi_encode(names, G, T, budget)
        pmi_inputs(proposition, budget)          # the limits of a stated proposition apply to a derived one
        subject = ii_subject_id("polynomial_map_invariance", proposition)
        registry.used = [wit["parent"]["evidence"]]
        registry.proposition = (names, G, T, subject, 1)
        return (f"compact instance of {wit['parent']['evidence']} at {p} parameter value(s); subject={subject} "
                f"term_products={budget.products} work={budget.work} peak_residence={budget.peak}"), subject
    except (MemoryError, RecursionError, OverflowError) as e:
        raise Inconclusive(f"resource.checker-failure: {type(e).__name__}")


def k_polynomial_map_invariance_compact_instance(inp, out, wit, document=None):
    return compact_check(inp, out, wit, document, None)[0]


def k_polynomial_map_invariance_instance(inp, out, wit, document=None):
    return inst_check(inp, out, wit, document, None)


# ---------------------------------------------------------------------------
# polynomial_map_invariance_composition (ADR-0070)
#
# From accepted evidence that g o T = g and g o U = g, the proposition
# g o W = g for W = U o T, x -> U(T(x)):  g(U(T(x))) = (g o U)(T(x)) = g(T(x)) = g(x).
# The checker reads both premises from its own record of this document, requires
# the same ring and ordered observables in all three propositions, forms
# W_k = U_k(T_1..T_n) itself and compares it with the stated map. g o W is
# never formed.
# ---------------------------------------------------------------------------

COMPOSITION_KIND = "polynomial_map_invariance_composition"
COMPOSITION_SCHEMA = "polynomial_map_invariance_composition.v1"
II_LIMITS["dependency-depth"] = 16     # direct and instantiated evidence has depth 1; a composition one more than its deeper premise


def composition_premise(ref, which, registry):
    if not (isinstance(ref, dict) and list(ref.keys()) == ["evidence", "subject"] and all(isinstance(v, str) for v in ref.values())):
        ii_reject("invalid.shape", f"{which} must be exactly evidence, subject, both strings")
    entry = registry.propositions.get(ref["evidence"]) if registry is not None else None
    if entry is None:
        ii_reject("dependency.missing", f"{which}: no concrete map-invariance claim with this evidence id was checked earlier in this "
                                        "document; an identifier names evidence and does not establish it")
    if entry["verdict"] == "INCONCLUSIVE":
        raise Inconclusive(f"dependency.inconclusive: {which}: the check of the premise stopped at a limit, or its proposition could not be held")
    if entry["verdict"] != "ACCEPTED":
        ii_reject("dependency.rejected", f"{which}: the premise was presented in this document and was not accepted")
    if entry["subject"] != ref["subject"]:
        ii_reject("dependency.subject-mismatch", f"{which}: the accepted premise is about another subject than the one named")
    return entry


def composition_check(inp, out, wit, document=None, registry=None):
    budget = IIBudget(document)
    try:
        if not (isinstance(inp, dict) and list(inp.keys()) == ["schema", "proposition"]):
            ii_reject("invalid.shape", "inputs must be exactly schema, proposition")
        if inp["schema"] != COMPOSITION_SCHEMA:
            ii_reject("unsupported.schema", f"schema must be {COMPOSITION_SCHEMA}")
        if out != {"t": "bool", "v": True}:
            ii_reject("invalid.output", "the output of an invariance claim is the constant true")
        if not (isinstance(wit, dict) and list(wit.keys()) == ["first", "second"]):
            ii_reject("invalid.shape", "witness must be exactly first, second: the premise applied first, then the one applied second")
        names, G, W = pmi_inputs(inp["proposition"], budget)
        first = composition_premise(wit["first"], "first", registry)
        second = composition_premise(wit["second"], "second", registry)
        for which, premise in (("first", first), ("second", second)):
            if premise["names"] != names:
                ii_reject("invalid.premise-mismatch", f"the variables of the {which} premise are not those of the proposition")
            if premise["G"] != G:
                ii_reject("invalid.premise-mismatch", f"the ordered observables of the {which} premise are not those of the proposition")
        depth = 1 + max(first["depth"], second["depth"])
        if depth > II_LIMITS["dependency-depth"]:
            ii_stop("dependency-depth", f"a composition at depth {depth}")
        n = len(names)
        for k, u in enumerate(second["T"]):
            component = ii_compose(u, first["T"], n, budget)       # U_k(T(x))
            if component != W[k]:
                ii_reject("invalid.composite-mismatch", f"map component {k} of the proposition is not the second map composed with the first")
            budget.release(ii_poly_bytes(component, n))
        subject = ii_subject_id("polynomial_map_invariance", inp["proposition"])
        registry.used = [wit["first"]["evidence"], wit["second"]["evidence"]]
        registry.proposition = (names, G, W, subject, depth)
        return (f"composition of {wit['second']['evidence']} after {wit['first']['evidence']} at depth {depth}; "
                f"subject={subject} term_products={budget.products} work={budget.work} peak_residence={budget.peak}")
    except (MemoryError, RecursionError, OverflowError) as e:
        raise Inconclusive(f"resource.checker-failure: {type(e).__name__}")


def k_polynomial_map_invariance_composition(inp, out, wit, document=None):
    return composition_check(inp, out, wit, document, None)


KINDS = {
    "rank": k_rank,
    "determinant": k_determinant,
    "smith_normal_form": k_smith,
    "linear_solution": k_linear_solution,
    "linear_solve_enclosure": k_solve_enclosure,
    "psd": k_psd,
    "integer_gcd": k_integer_gcd,
    "poly_gcd": k_poly_gcd,
    "polynomial_identity": k_polynomial_identity,
    "primality": k_primality,
    "polynomial_range": k_polynomial_range,
    "taylor_model_range": k_taylor_model_range,
    "cocycle": k_cocycle,
    "cohomology_class": k_cohomology_class,
    "ideal_invariance": k_ideal_invariance,
    "polynomial_map_invariance": k_polynomial_map_invariance,
    PAR_KIND: k_parametric_map_invariance,
    INST_KIND: k_polynomial_map_invariance_instance,
    COMPACT_KIND: k_polynomial_map_invariance_compact_instance,
    COMPOSITION_KIND: k_polynomial_map_invariance_composition,
}

# Kinds with stated limits, stable failure identifiers and a subject identifier.
ACCOUNTED_KINDS = ("ideal_invariance", "polynomial_map_invariance", PAR_KIND, INST_KIND, COMPACT_KIND, COMPOSITION_KIND)
# Kinds that establish g o T = g for a concrete map: each accepted claim is recorded for its document and
# may be a premise of a composition, whatever the route by which it was established.
CONCRETE_MAP_KINDS = ("polynomial_map_invariance", INST_KIND, COMPACT_KIND, COMPOSITION_KIND)
# Kinds that establish a concrete proposition: under --expect-subject each must be about the expected
# subject. Kinds whose claims other claims may depend on: under --expect-subject an accepted one is
# admitted only as a dependency, direct or indirect, of an admitted claim, and never satisfies the
# expectation itself. Any other accepted claim of these kinds fails the run.
SUBJECT_KINDS = ("ideal_invariance", "polynomial_map_invariance", INST_KIND, COMPACT_KIND, COMPOSITION_KIND)
DEPENDENCY_KINDS = (PAR_KIND, *CONCRETE_MAP_KINDS)


def subject_of(claim, registry=None):
    """The subject identifier of an accepted claim of an accounted kind: which proposition it establishes.
    A compact instance states no proposition: its subject is the one this run derived when it accepted the claim."""
    if claim["kind"] == COMPACT_KIND:
        return registry.derived_subjects[claim["id"]]
    if claim["kind"] in (INST_KIND, COMPOSITION_KIND):
        return ii_subject_id("polynomial_map_invariance", claim["inputs"]["proposition"])
    return ii_subject_id(claim["kind"], claim["inputs"])

# The premises a kind may carry: fixed here, never taken from the claim.
PREMISES = {"taylor_model_range": ["remainder_bound"]}

FIELDS = ["kind", "label", "inputs", "output", "witness", "premises", "id", "hash"]


# ---------------------------------------------------------------------------
# Identifiers and documents
# ---------------------------------------------------------------------------

def canonical(obj):
    return json.dumps(obj, separators=(",", ":"), ensure_ascii=False)


def fnv1a_64(text):
    h = 0xcbf29ce484222325
    for byte in text.encode("utf-8"):
        h = ((h ^ byte) * 0x100000001b3) & 0xFFFFFFFFFFFFFFFF
    return format(h, "016x")


def claim_id(claim):
    body = {k: claim[k] for k in FIELDS[:6]}
    return "sha256:" + hashlib.sha256(canonical(body).encode("utf-8")).hexdigest()


def claim_hash(claim):
    return fnv1a_64(canonical({k: claim[k] for k in FIELDS[:7]}))


def check_claim(claim, document=None, registry=None):
    """Returns (verdict, detail); verdict is ACCEPTED, CONDITIONAL, REJECTED or,
    for a kind with stated resource limits, INCONCLUSIVE. @p document, when
    given, is the DocumentBudget the claim's work is also charged to.
    @p registry, when given, is the ParentRegistry holding the record of the
    current document: a parametric claim and a concrete map-invariance
    proposition are recorded in it, and instances and compositions resolve
    their dependencies in it. Without one, no claim has a dependency."""
    if registry is not None:
        registry.used = registry.proposition = None
    verdict, detail = check_claim_alone(claim, document, registry)
    if registry is not None and isinstance(claim, dict):
        if claim.get("kind") == PAR_KIND:
            verdict, detail = registry.record(claim, verdict, detail)
        if claim.get("kind") in CONCRETE_MAP_KINDS:
            registry.record_proposition(claim, verdict)
        if verdict == "ACCEPTED" and registry.used:
            registry.dependencies[registry.key(claim["id"])] = [registry.key(dep) for dep in registry.used]
    return verdict, detail


def check_claim_alone(claim, document, registry):
    try:
        need(isinstance(claim, dict) and list(claim.keys()) == FIELDS, "claim fields or their order")
        need(claim["id"] == claim_id(claim), "id does not match the content")
        need(claim["hash"] == claim_hash(claim), "hash does not match the content")
        kind = claim["kind"]
        need(kind in KINDS, f"unknown kind {kind!r}")
        if kind in ACCOUNTED_KINDS and len(canonical(claim).encode("utf-8")) > II_LIMITS["claim-bytes"]:
            ii_stop("claim-bytes", "the encoded claim is too large")
        names = [p.get("name") for p in claim["premises"]] if isinstance(claim["premises"], list) else None
        need(names == PREMISES.get(kind, []), "premises differ from the kind's fixed premises")
        need(isinstance(claim["inputs"], dict) and isinstance(claim["witness"], dict), "inputs/witness")
        if kind == PAR_KIND:
            detail, parsed = par_check(claim["inputs"], claim["output"], claim["witness"], document)
            if registry is not None:
                registry.pending = parsed
        elif kind == INST_KIND:
            detail = inst_check(claim["inputs"], claim["output"], claim["witness"], document, registry)
        elif kind == COMPOSITION_KIND:
            detail = composition_check(claim["inputs"], claim["output"], claim["witness"], document, registry)
        elif kind == "polynomial_map_invariance":
            detail = k_polynomial_map_invariance(claim["inputs"], claim["output"], claim["witness"], document, registry)
        elif kind == COMPACT_KIND:
            detail, subject = compact_check(claim["inputs"], claim["output"], claim["witness"], document, registry)
            registry.derived_subjects[claim["id"]] = subject
        elif kind in ACCOUNTED_KINDS:
            detail = KINDS[kind](claim["inputs"], claim["output"], claim["witness"], document)
        else:
            detail = KINDS[kind](claim["inputs"], claim["output"], claim["witness"])
        return ("CONDITIONAL" if names else "ACCEPTED", detail)
    except Inconclusive as e:
        return ("INCONCLUSIVE", str(e))
    except Reject as e:
        return ("REJECTED", ii_classified(claim, str(e)))
    except (KeyError, TypeError, ValueError, ZeroDivisionError, IndexError, AttributeError) as e:
        return ("REJECTED", ii_classified(claim, f"malformed claim: {type(e).__name__}: {e}"))


def ii_classified(claim, detail):
    """Every rejection of a claim of an accounted kind carries a stable identifier."""
    if not (isinstance(claim, dict) and claim.get("kind") in ACCOUNTED_KINDS):
        return detail
    return detail if detail.startswith(("invalid.", "unsupported.", "dependency.")) else f"invalid.malformed: {detail}"


def no_duplicate_keys(pairs):
    keys = [k for k, _ in pairs]
    if len(set(keys)) != len(keys):
        raise ValueError("duplicate key in JSON object")
    return dict(pairs)


def reject_constant(name):
    raise ValueError(f"JSON constant {name} is not allowed")


def bounded_integer(text):
    # The interpreter refuses to convert very long decimal strings. That safeguard is kept: the length
    # is tested first, so an over-long literal is reported as a limit reached, not as malformed JSON.
    digits = len(text) - text.startswith("-")
    if digits > DOCUMENT_LIMITS["json-integer-digits"]:
        raise OversizedInteger(f"an integer literal of {digits} digits")
    return int(text)


def load(path):
    return json.loads(Path(path).read_text(encoding="utf-8"), object_pairs_hook=no_duplicate_keys,
                      parse_constant=reject_constant, parse_int=bounded_integer)


def check_document(doc, name, strict=False, out=sys.stdout, expect_subject=None, tally=None, report_work=False):
    """True iff every claim is accepted. @p tally, when given, collects
    'inconclusive' and 'subject_established' for the caller's exit status.
    @p report_work adds, after every claim and at the end of the document, the
    work the checker counted, including that of claims it refused or stopped."""
    tally = tally if tally is not None else {}
    if not (isinstance(doc, dict) and doc.get("schema") == SCHEMA and isinstance(doc.get("claims"), list)):
        print(f"{name}: REJECTED document: schema must be {SCHEMA} with a claims list", file=out)
        tally["rejected"] = True
        return False
    claims = doc["claims"]
    if len(claims) > DOCUMENT_LIMITS["document-claims"]:
        print(f"{name}: INCONCLUSIVE resource.document-claims: {len(claims)} claims "
              f"(limit {DOCUMENT_LIMITS['document-claims']})", file=out)
        tally["inconclusive"] = True
        return False
    print(f"{name}: program={doc.get('program')!r} claims={len(claims)}", file=out)
    budget = DocumentBudget()
    ok = bool(claims)
    if not claims:
        print("  REJECTED: a certificate document with no claims", file=out)
        tally["rejected"] = True
    registry = tally.setdefault("registry", ParentRegistry())
    registry.begin_document()
    held = 0
    for i, claim in enumerate(claims):
        work_before, products_before = budget.work, budget.products
        verdict, detail = check_claim(claim, budget, registry)
        held = max(held, registry.residence)
        kind = claim.get("kind", "?") if isinstance(claim, dict) else "?"
        label = claim.get("label", f"#{i}") if isinstance(claim, dict) else f"#{i}"
        if (expect_subject is not None and kind in DEPENDENCY_KINDS and verdict == "ACCEPTED"
                and (kind == PAR_KIND or subject_of(claim, registry) != expect_subject)):
            # Whether it is a necessary dependency is known only when the run ends (settle_expectation).
            tally.setdefault("pending", []).append((name, kind, label, subject_of(claim, registry), registry.key(claim["id"])))
            verdict = "DEPENDENCY"
            detail = f"holds; admitted only as a dependency of an admitted claim; {detail}"
        elif expect_subject is not None and kind in SUBJECT_KINDS and verdict == "ACCEPTED":
            subject = subject_of(claim, registry)
            if subject == expect_subject:
                tally["subject_established"] = True
                tally.setdefault("roots", []).append(registry.key(claim["id"]))
            else:
                verdict = "SUBJECT-MISMATCH"
                detail = f"subject.mismatch: the claim holds for {subject}, not for the expected {expect_subject}"
        print(f"  {verdict} kind={kind} label={label!r}: {detail}", file=out)
        if report_work:
            print(f"    WORK claim_work={budget.work - work_before} claim_term_products={budget.products - products_before} "
                  f"document_work={budget.work}", file=out)
        if verdict == "INCONCLUSIVE":
            tally["inconclusive"] = True
            ok = False
        elif verdict in ("REJECTED", "SUBJECT-MISMATCH") or (strict and verdict == "CONDITIONAL"):
            tally["rejected"] = True
            ok = False
    if report_work:
        print(f"  WORK document_work={budget.work} document_term_products={budget.products} "
              f"largest_claim_residence={budget.peak} largest_record_residence={held}", file=out)
    return ok


def settle_expectation(expect, tally, out=sys.stdout):
    """Fail closed at the end of a run under --expect-subject. True iff some accepted claim is about
    the expected subject and every accepted dependency-kind claim is needed, directly or through
    other claims of its own document, by one that is."""
    ok = True
    registry = tally.get("registry")
    necessary, frontier = set(), list(tally.get("roots", []))
    while frontier:
        for dep in (registry.dependencies.get(frontier.pop(), []) if registry is not None else []):
            if dep not in necessary:
                necessary.add(dep)
                frontier.append(dep)
    for name, kind, label, subject, evidence in tally.get("pending", []):
        if evidence not in necessary:
            print(f"  SUBJECT-MISMATCH kind={kind} label={label!r} in {name}: subject.mismatch: the claim holds for {subject}; "
                  f"it is not about the expected {expect} and no admitted claim depends on it", file=out)
            ok = False
    if not tally.get("subject_established"):
        print(f"  SUBJECT-MISMATCH subject.unestablished: no accepted claim is about {expect}", file=out)
        ok = False
    if not ok:
        tally["rejected"] = True
    return ok


def main(argv=None):
    ap = argparse.ArgumentParser(description="Independent checker for Eshkol certificates (ADR-0047).")
    ap.add_argument("files", nargs="*", type=Path)
    ap.add_argument("--dir", type=Path)
    ap.add_argument("--strict", action="store_true", help="count CONDITIONAL claims as failures")
    ap.add_argument("--trusted-base", action="store_true", help="print the trusted-base statement")
    ap.add_argument("--expect-subject", metavar="sha256:HEX",
                    help="require every claim of a kind that has a subject to be about this one, and at least one to establish it")
    ap.add_argument("--report-work", action="store_true",
                    help="print the counted work of every claim, refused and stopped claims included, and document totals")
    ap.add_argument("--memory-limit-mib", type=int, metavar="N",
                    help="cap the address space of this process (POSIX); exhaustion is INCONCLUSIVE")
    args = ap.parse_args(argv)
    if args.trusted_base:
        print(TRUSTED_BASE, end="")
        return 0
    expect = args.expect_subject
    if expect is not None:
        body = expect[len("sha256:"):] if expect.startswith("sha256:") else ""
        if not (len(body) == 64 and all(ch in "0123456789abcdef" for ch in body)):
            ap.error("--expect-subject takes sha256: followed by 64 lower-case hexadecimal digits")
    if args.memory_limit_mib is not None:
        try:
            import resource
            limit = args.memory_limit_mib * 1024 * 1024
            resource.setrlimit(resource.RLIMIT_AS, (limit, limit))
        except (ImportError, ValueError, OSError) as e:
            ap.error(f"--memory-limit-mib cannot be applied here: {e}")
    files = list(args.files) + (sorted(args.dir.glob("*.json")) if args.dir else [])
    if not files:
        ap.error("no input (FILE.json ... or --dir DIR)")
    ok = True
    tally = {}
    for f in files:
        try:
            size = f.stat().st_size
            if size > DOCUMENT_LIMITS["document-bytes"]:
                print(f"{f}: INCONCLUSIVE resource.document-bytes: {size} bytes (limit {DOCUMENT_LIMITS['document-bytes']})")
                ok = False
                tally["inconclusive"] = True
                continue
            doc = load(f)
        except OversizedInteger as e:
            print(f"{f}: INCONCLUSIVE resource.json-integer-digits: {e} (limit {DOCUMENT_LIMITS['json-integer-digits']} digits)")
            ok = False
            tally["inconclusive"] = True
            continue
        except (OSError, ValueError) as e:
            print(f"{f}: REJECTED unreadable document: {e}")
            ok = False
            tally["rejected"] = True
            continue
        except (MemoryError, RecursionError) as e:
            print(f"{f}: INCONCLUSIVE resource.checker-failure: {type(e).__name__} while reading the document")
            ok = False
            tally["inconclusive"] = True
            continue
        ok = check_document(doc, str(f), args.strict, expect_subject=expect, tally=tally, report_work=args.report_work) and ok
    if expect is not None:
        ok = settle_expectation(expect, tally) and ok
    if ok:
        print("RESULT: ALL ACCEPTED")
        return 0
    if tally.get("rejected") or not tally.get("inconclusive"):
        print("RESULT: REJECTED")
        return 1
    print("RESULT: INCONCLUSIVE")
    return 3


if __name__ == "__main__":
    try:
        sys.exit(main())
    except MemoryError:
        # Process-level containment (--memory-limit-mib or the operating system): nothing is asserted.
        sys.stdout.write("RESULT: INCONCLUSIVE resource.checker-failure: MemoryError\n")
        sys.exit(3)
