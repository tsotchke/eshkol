#!/usr/bin/env python3
"""Qualification of the ideal_invariance claim kind (checker side).

  run_ideal_invariance_qualification.py [--producer-doc FILE --producer-log FILE]
                                        [--baseline CHECKER.py] [--compat FILE.json ...]
                                        [--emit-corpus FILE.json] [--skip-boundary]

The expected verdict of every corpus claim comes from sympy, which shares no
code with the checker or with the Eshkol producer. Claims are encoded and
sealed here, not by the checker. Sections:

  corpus     accepted and rejected claims decided by the oracle
  boundary   each stated limit, at the limit and one past it
  canonical  non-canonical, unsupported and malformed encodings
  accounting what the work counter charges, against values computed by hand
  document   document limits and the classification of unreadable input
  subject    true claims about another subject under --expect-subject
  status     exit statuses 0, 1, 3
  compat     earlier documents give byte-identical output under the old and new checker
  producer   the Eshkol producer's document and its subject identifiers

Prints one line per case and "RESULT: ALL PASS" iff every case met its expectation.
sympy is a qualification-only requirement; without it the script exits 77,
which ctest reports as skipped. --emit-corpus writes the oracle-decided and
encoding cases with their expected verdicts, for run_ideal_invariance_corpus.py,
which replays them with the standard library alone.
"""
import argparse, copy, hashlib, json, random, resource, subprocess, sys, tempfile, time
from fractions import Fraction
from pathlib import Path

ORACLE_VERSION = "1.14.0"   # tests/certificates/requirements-qualification.txt
try:
    import sympy as sp
except ImportError:
    print("SKIPPED: sympy is required for the independent oracle"); sys.exit(77)
if sp.__version__ != ORACLE_VERSION:
    print(f"SKIPPED: the oracle is pinned to sympy {ORACLE_VERSION}; found {sp.__version__}"); sys.exit(77)

REPO = Path(__file__).resolve().parents[2]
CHECKER = REPO / "tools" / "certcheck" / "eshkol_certcheck.py"
sys.path.insert(0, str(CHECKER.parent))
import eshkol_certcheck as cc  # noqa: E402

FAILS = []
COUNT = [0]
CASES = []   # the cases a sympy-free replay can repeat


def record(section, name, ok, note=""):
    COUNT[0] += 1
    print(f"{'ok  ' if ok else 'FAIL'} {section:9} {name}{(' :: ' + note) if note else ''}")
    if not ok:
        FAILS.append(f"{section} {name}")


# ---- independent encoding and sealing --------------------------------------
def canon(obj):
    return json.dumps(obj, separators=(",", ":"), ensure_ascii=False)


def fnv(text):
    h = 0xcbf29ce484222325
    for b in text.encode("utf-8"):
        h = ((h ^ b) * 0x100000001b3) & 0xFFFFFFFFFFFFFFFF
    return format(h, "016x")


def seal(claim):
    body = {k: claim[k] for k in ("kind", "label", "inputs", "output", "witness", "premises")}
    body["id"] = "sha256:" + hashlib.sha256(canon(body).encode()).hexdigest()
    body["hash"] = fnv(canon(body))
    return body


def enc_coef(c):
    c = Fraction(int(c.p), int(c.q)) if hasattr(c, "p") else Fraction(c)
    return {"t": "z", "v": str(c.numerator)} if c.denominator == 1 else {"t": "q", "n": str(c.numerator), "d": str(c.denominator)}


def enc_poly(expr, syms):
    expr = sp.sympify(expr)
    if expr == 0:
        return []
    terms = sp.Poly(expr, *syms, domain="QQ").terms()
    return [{"e": list(map(int, e)), "c": enc_coef(c)} for e, c in sorted(terms, key=lambda t: t[0], reverse=True)]


def raw_claim(names, gens, field, cof, label="case", output=None):
    return seal({"kind": "ideal_invariance", "label": label,
                 "inputs": {"schema": "ideal_invariance.v1", "ring": {"coefficients": "Q", "variables": list(names)},
                            "generators": gens, "field": field},
                 "output": {"t": "bool", "v": True} if output is None else output,
                 "witness": {"cofactors": cof}, "premises": []})


def build(syms, F, X, C, label="case"):
    return raw_claim([str(s) for s in syms], [enc_poly(f, syms) for f in F], [enc_poly(x, syms) for x in X],
                     [[enc_poly(c, syms) for c in row] for row in C], label)


def oracle(syms, F, X, C):
    for i, f in enumerate(F):
        lie = sum(X[k] * sp.diff(f, syms[k]) for k in range(len(syms)))
        if sp.expand(lie - sum(C[i][j] * F[j] for j in range(len(F)))) != 0:
            return False
    return True


def subject(claim):
    return "sha256:" + hashlib.sha256(("eshkol.certificate.subject.v1:" + canon({"kind": claim["kind"], "inputs": claim["inputs"]})).encode()).hexdigest()


def verdict(claim):
    v, d = cc.check_claim(claim)
    return v, d.split(":")[0] if v != "ACCEPTED" else ""


def expect(section, name, claim, want_v, want_id=""):
    t0 = time.time()
    if section in ("corpus", "canonical"):
        CASES.append({"section": section, "name": name, "verdict": want_v, "identifier": want_id, "claim": claim})
    v, ident = verdict(claim)
    record(section, name, v == want_v and (not want_id or ident == want_id),
           f"{v} {ident} ({time.time() - t0:.2f}s)" + ("" if v == want_v and (not want_id or ident == want_id) else f", wanted {want_v} {want_id}"))


def run_cli(claims, *args, checker=CHECKER, paths=None):
    with tempfile.TemporaryDirectory() as d:
        files = []
        if paths:
            files = [str(p) for p in paths]
        else:
            f = Path(d) / "doc.json"
            f.write_text(canon({"schema": "eshkol.certificate.v1", "program": "qualification", "claims": claims}))
            files = [str(f)]
        p = subprocess.run([sys.executable, str(checker), *args, *files], capture_output=True, text=True, timeout=1800)
        return p.returncode, p.stdout.replace(d, "<tmp>") + p.stderr.replace(d, "<tmp>")


# ---- corpus ----------------------------------------------------------------
def rand_poly(rng, syms, nterms, degree):
    out = 0
    for _ in range(nterms):
        m = 1
        for _ in range(rng.randint(0, degree)):
            m *= rng.choice(syms)
        out += sp.Rational(rng.randint(-9, 9), rng.randint(1, 7)) * m
    return sp.expand(out)


def corpus():
    x, y, z = sp.symbols("x y z")
    a, b, c, d, e, f = sp.symbols("a b c d e f")
    named = [
        ("circle-rotation", (x, y), [x**2 + y**2 - 1], [-y, x], [[0]]),
        ("axis-scaling", (x, y), [x, y], [2 * x, 3 * y], [[2, 0], [0, 3]]),
        ("euler-homogeneous", (x, y, z), [(x + y + z)**10], [x, y, z], [[10]]),
        ("determinant-row-scaling", (a, b, c, d), [a * d - b * c], [a, b, 0, 0], [[1]]),
        ("minors-row-shear", (a, b, c, d, e, f), [a * e - b * d, a * f - c * d, b * f - c * e], [0, 0, 0, a, b, c], [[0] * 3] * 3),
        ("sphere-rotation-cancellation", (x, y, z), [x**2 + y**2 + z**2], [2 * z - 3 * y, 3 * x - z, y - 2 * x], [[0]]),
        ("difference-power-cancellation", (x, y), [(x - y)**16], [(x - y)**16 * (x + y), (x - y)**16 / 3],
         [[16 * (x - y)**15 * (x + y) - sp.Rational(16, 3) * (x - y)**15]]),
        ("zero-field", (x, y), [x * y + 1, x - y], [0, 0], [[0, 0], [0, 0]]),
        ("zero-generator", (x, y), [0, x], [x, y], [[0, 0], [0, 1]]),
        ("zero-generator-with-nonzero-cofactor", (x, y), [0, x], [x, y], [[x**3, 0], [y, 1]]),
        ("redundant-generators-first-witness", (x,), [x, 2 * x], [x], [[1, 0], [0, 1]]),
        ("redundant-generators-second-witness", (x,), [x, 2 * x], [x], [[-1, 1], [2, 0]]),
        ("rational-coefficients", (x, y), [x * y], [x / 2, -2 * y / 3], [[sp.Rational(-1, 6)]]),
        ("non-invariant-square", (x,), [x**2], [1], [[0]]),
        ("non-invariant-square-with-cofactor", (x,), [x**2], [1], [[2]]),
        ("swap-on-one-axis", (x, y), [x], [y, x], [[0]]),
        ("swap-on-both-axes", (x, y), [x, y], [y, x], [[0, 1], [1, 0]]),
        ("circle-wrong-cofactor", (x, y), [x**2 + y**2 - 1], [-y, x], [[1]]),
        ("euler-step-field-on-unit-circle", (x, y), [x**2 + y**2 - 1], [x, y], [[2]]),
    ]
    for name, syms, F, X, C in named:
        want = oracle(syms, F, X, C)
        expect("corpus", f"{name} [oracle {'true' if want else 'false'}]", build(syms, F, X, C, name),
               "ACCEPTED" if want else "REJECTED", "" if want else "invalid.identity-remainder")
    rng = random.Random(20261208)
    true_count = false_count = 0
    for seed in range(40):
        n, s = rng.randint(1, 4), rng.randint(1, 3)
        syms = sp.symbols("x1:%d" % (n + 1))
        F = [rand_poly(rng, syms, rng.randint(1, 4), 3) for _ in range(s)]
        Y = [[rand_poly(rng, syms, rng.randint(0, 3), 2) for _ in range(n)] for _ in range(s)]
        X = [sp.expand(sum(F[j] * Y[j][k] for j in range(s))) for k in range(n)]
        C = [[sp.expand(sum(Y[j][k] * sp.diff(F[i], syms[k]) for k in range(n))) for j in range(s)] for i in range(s)]
        variants = [("constructed", F, X, C)]
        C2 = [row[:] for row in C]; C2[rng.randrange(s)][rng.randrange(s)] += rand_poly(rng, syms, 1, 2) + 1
        variants.append(("cofactor-perturbed", F, X, C2))
        X2 = X[:]; X2[rng.randrange(n)] += rand_poly(rng, syms, 1, 2) + sp.Rational(1, 11)
        variants.append(("field-perturbed", F, X2, C))
        F2 = F[:]; F2[rng.randrange(s)] += rng.choice(syms) ** 4 + 5
        variants.append(("generator-perturbed", F2, X, C))
        for tag, f_, x_, c_ in variants:
            want = oracle(syms, f_, x_, c_)
            true_count += want; false_count += not want
            expect("corpus", f"random-{seed:02d}-{tag} [oracle {'true' if want else 'false'}]", build(syms, f_, x_, c_),
                   "ACCEPTED" if want else "REJECTED", "" if want else "invalid.identity-remainder")
    record("corpus", "random family contains both verdicts", true_count >= 40 and false_count >= 40, f"{true_count} true, {false_count} false")


# ---- boundary --------------------------------------------------------------
def T(e, n=None, d=None):
    assert d is None or Fraction(n, d).denominator == d, "test coefficient is not in lowest terms"
    c = {"t": "z", "v": str(n if n is not None else 1)} if d is None else {"t": "q", "n": str(n), "d": str(d)}
    return {"e": list(e), "c": c}


def desc(terms):
    return sorted(terms, key=lambda t: t["e"], reverse=True)


def measured(name, claim, want_v, want_id=""):
    before = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss
    t0 = time.time()
    rc, out = run_cli([claim])
    dt = time.time() - t0
    line = [l for l in out.splitlines() if "kind=ideal_invariance" in l][0].strip()
    v = line.split()[0]
    ident = line.split(": ", 1)[1].split(":")[0] if v != "ACCEPTED" else ""
    counters = " ".join(w for w in line.split() if w.startswith(("term_products=", "work=", "peak_residence=")))
    rss = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss
    ok = v == want_v and (not want_id or ident == want_id)
    record("boundary", name, ok, f"{v} {ident} wall={dt:.1f}s child_peak_rss<={rss // 1024}MiB bytes={len(canon(claim))} {counters}"
           + ("" if ok else f", wanted {want_v} {want_id}"))


def residence_claim():
    # The residence limit binds before the work limit only for operands of about 3,600 to 4,000 bits.
    r = (3 ** 1200, 5 ** 818)
    Xr = desc([T((0, i, j, 0, 0), *r) for i in range(16) for j in range(16)])
    fr = desc([T((1, 0, 0, i, j), *r) for i in range(16) for j in range(16)])
    return raw_claim(list("xyzwv"), [fr], [Xr, [], [], [], []], [[[]]])


def boundary():
    L = cc.II_LIMITS
    grid = [T((i, j)) for i in range(64) for j in range(64)]
    measured("4096 terms in one generator", raw_claim(["x", "y"], [desc(grid)], [[], []], [[[]]]), "ACCEPTED")
    measured("4097 terms in one generator", raw_claim(["x", "y"], [desc(grid + [T((64, 0))])], [[], []], [[[]]]), "INCONCLUSIVE", "resource.input-terms")
    measured("exponent 64", raw_claim(["x"], [[T((64,))]], [[T((1,))]], [[[T((0,), 64)]]]), "ACCEPTED")
    measured("exponent 65", raw_claim(["x"], [[T((65,))]], [[T((1,))]], [[[T((0,), 65)]]]), "INCONCLUSIVE", "resource.input-exponent")
    big = 2 ** 4095
    measured("4096-bit coefficient", raw_claim(["x"], [[T((1,), big)]], [[T((1,))]], [[[T((0,))]]]), "ACCEPTED")
    measured("4097-bit coefficient", raw_claim(["x"], [[T((1,), 2 * big)]], [[T((1,))]], [[[T((0,))]]]), "INCONCLUSIVE", "resource.input-coefficient-bits")
    measured("4096-bit denominator", raw_claim(["x"], [[T((1,), 1, big + 1)]], [[T((1,))]], [[[T((0,))]]]), "ACCEPTED")
    measured("4097-bit denominator", raw_claim(["x"], [[T((1,), 1, 2 * big + 1)]], [[T((1,))]], [[[T((0,))]]]), "INCONCLUSIVE", "resource.input-coefficient-bits")
    for n, want in ((16, ("ACCEPTED", "")), (17, ("INCONCLUSIVE", "resource.variables"))):
        unit = lambda k: tuple(1 if i == k else 0 for i in range(n))
        measured(f"{n} variables", raw_claim([f"v{i}" for i in range(n)], [[T(unit(0))]], [[T(unit(k))] for k in range(n)], [[[T((0,) * n)]]]), *want)
    for s, want in ((32, ("ACCEPTED", "")), (33, ("INCONCLUSIVE", "resource.generators"))):
        measured(f"{s} generators", raw_claim(["x"], [[T((k,))] for k in range(1, s + 1)], [[T((1,))]],
                 [[[T((0,), i)] if i == j else [] for j in range(1, s + 1)] for i in range(1, s + 1)]), *want)
    # term products: f has 2048 terms, 1024 of them with x; X = (f, 0, 0), C = df/dx: 2 * 2048 * 1024 = 2^22 products.
    with_x = [T((1, j, k)) for j in range(32) for k in range(32)]
    without_x = [T((0, j, k)) for j in range(32) for k in range(32)]
    dfdx = desc([T((0, j, k)) for j in range(32) for k in range(32)])
    f = desc(with_x + without_x)
    measured("2^22 term products", raw_claim(["x", "y", "z"], [f], [f, [], []], [[dfdx]]), "ACCEPTED")
    f1 = desc(with_x + without_x + [T((0, 32, 0))])
    measured("2^22 + 2048 term products", raw_claim(["x", "y", "z"], [f1], [f1, [], []], [[dfdx]]), "INCONCLUSIVE", "resource.term-products")
    # intermediate terms: 4096-term field component times a 32-term derivative with disjoint variables.
    X1 = desc([T((0, 0, i, j)) for i in range(64) for j in range(64)])
    measured("131072 intermediate terms", raw_claim(["x", "y", "z", "w"], [desc([T((1, k, 0, 0)) for k in range(32)])], [X1, [], [], []], [[[]]]),
             "INCONCLUSIVE", "resource.intermediate-terms")
    X16 = desc([T((0, 0, i, j)) for i in range(64) for j in range(32)])
    measured("65536 intermediate terms, then a remainder", raw_claim(["x", "y", "z", "w"], [desc([T((1, k, 0, 0)) for k in range(32)])], [X16, [], [], []], [[[]]]),
             "REJECTED", "invalid.identity-remainder")
    # intermediate coefficient: 1/(d1 d2) + 1/(d3 d4) + 1/(d5 d6) with pairwise coprime 4096-bit denominators.
    dens = []
    for p in (3, 5, 7, 11, 13, 17):
        v = p
        while (v * p).bit_length() <= 4096:
            v *= p
        dens.append(v)
    three = raw_claim(["x", "y", "z"], [[T((1, 0, 0), 1, dens[1]), T((0, 1, 0), 1, dens[3]), T((0, 0, 1), 1, dens[5])]],
                      [[T((0, 0, 0), 1, dens[0])], [T((0, 0, 0), 1, dens[2])], [T((0, 0, 0), 1, dens[4])]], [[[]]])
    measured("three coprime 8192-bit denominators accumulate", three, "INCONCLUSIVE", "resource.intermediate-coefficient-bits")
    one = raw_claim(["x"], [[T((1,), 1, dens[1])]], [[T((0,), 1, dens[0])]], [[[]]])
    measured("one 8192-bit denominator, then a remainder", one, "REJECTED", "invalid.identity-remainder")
    # work: 128 x 128 products of 8192-bit rationals.
    q = (dens[0], dens[1])
    Xw = desc([T((0, i, j, 0, 0), *q) for i in range(16) for j in range(9)])
    fw = desc([T((1, 0, 0, i, j), *q) for i in range(16) for j in range(8)])
    measured("18432 products of 8192-bit rationals", raw_claim(list("xyzwv"), [fw], [Xw, [], [], [], []], [[[]]]), "INCONCLUSIVE", "resource.work")
    measured("65536 retained products of 3800-bit rationals", residence_claim(), "INCONCLUSIVE", "resource.residence")
    # encoded size
    pad = "p" * (L["claim-bytes"])
    measured("claim above 4 MiB", raw_claim(["x"], [[T((1,))]], [[T((1,))]], [[[T((0,))]]], label=pad), "INCONCLUSIVE", "resource.claim-bytes")
    # determinism of the accounting
    a = cc.check_claim(raw_claim(["x", "y", "z"], [f], [f, [], []], [[dfdx]]))
    b = cc.check_claim(raw_claim(["x", "y", "z"], [f], [f, [], []], [[dfdx]]))
    record("boundary", "accounting is deterministic", a == b, a[1].split("subject=")[1].split(" ", 1)[1])


# ---- canonical form, fragment, shape ---------------------------------------
def canonical_form():
    x, y = sp.symbols("x y")
    F, X, C = [x**2 - y**2 / 3, x * y], [x / 2, y / 2], [[1, 0], [0, 1]]
    assert oracle((x, y), F, X, C)
    base = build((x, y), F, X, C, "base")
    expect("canonical", "base claim", base, "ACCEPTED")

    def mutated(name, edit, want_v, want_id):
        c = copy.deepcopy(base)
        edit(c)
        expect("canonical", name, seal(c), want_v, want_id)

    g0 = lambda c: c["inputs"]["generators"][0]
    mutated("terms in increasing order", lambda c: g0(c).reverse(), "REJECTED", "invalid.noncanonical")
    mutated("duplicate monomial", lambda c: g0(c).insert(1, copy.deepcopy(g0(c)[0])), "REJECTED", "invalid.noncanonical")
    mutated("zero coefficient", lambda c: g0(c)[0].__setitem__("c", {"t": "z", "v": "0"}), "REJECTED", "invalid.noncanonical")
    mutated("zero polynomial with a zero term", lambda c: c["witness"]["cofactors"][0].__setitem__(1, [{"e": [0, 0], "c": {"t": "z", "v": "0"}}]), "REJECTED", "invalid.noncanonical")
    mutated("unreduced rational", lambda c: g0(c)[1].__setitem__("c", {"t": "q", "n": "-2", "d": "6"}), "REJECTED", "invalid.noncanonical")
    mutated("negative denominator", lambda c: g0(c)[1].__setitem__("c", {"t": "q", "n": "1", "d": "-3"}), "REJECTED", "invalid.noncanonical")
    mutated("rational with denominator one", lambda c: g0(c)[0].__setitem__("c", {"t": "q", "n": "1", "d": "1"}), "REJECTED", "invalid.noncanonical")
    mutated("integer with a plus sign", lambda c: g0(c)[0].__setitem__("c", {"t": "z", "v": "+1"}), "REJECTED", "invalid.noncanonical")
    mutated("integer with a leading zero", lambda c: g0(c)[0].__setitem__("c", {"t": "z", "v": "01"}), "REJECTED", "invalid.noncanonical")
    mutated("integer as a JSON number", lambda c: g0(c)[0].__setitem__("c", {"t": "z", "v": 1}), "REJECTED", "invalid.noncanonical")
    mutated("coefficient with an extra field", lambda c: g0(c)[0].__setitem__("c", {"t": "z", "v": "1", "w": "1"}), "REJECTED", "invalid.noncanonical")
    mutated("term fields in the order c, e", lambda c: g0(c).__setitem__(0, {"c": g0(c)[0]["c"], "e": g0(c)[0]["e"]}), "REJECTED", "invalid.noncanonical")
    mutated("term with an extra field", lambda c: g0(c)[0].__setitem__("k", 1), "REJECTED", "invalid.noncanonical")
    mutated("exponent list too short", lambda c: g0(c)[0].__setitem__("e", [2]), "REJECTED", "invalid.shape")
    mutated("exponent list too long", lambda c: g0(c)[0].__setitem__("e", [2, 0, 0]), "REJECTED", "invalid.shape")
    mutated("exponent as a float", lambda c: g0(c)[0].__setitem__("e", [2.0, 0]), "REJECTED", "invalid.shape")
    mutated("exponent as a boolean", lambda c: g0(c)[1].__setitem__("e", [False, 2]), "REJECTED", "invalid.shape")
    mutated("exponent as a string", lambda c: g0(c)[0].__setitem__("e", ["2", "0"]), "REJECTED", "invalid.shape")
    mutated("polynomial as an expression object", lambda c: c["inputs"]["generators"].__setitem__(0, {"var": "x"}), "REJECTED", "invalid.shape")
    mutated("negative exponent", lambda c: g0(c)[1].__setitem__("e", [0, -2]), "REJECTED", "unsupported.negative-exponent")
    mutated("floating coefficient", lambda c: g0(c)[0].__setitem__("c", 1.0), "REJECTED", "unsupported.number")
    mutated("dyadic coefficient", lambda c: g0(c)[0].__setitem__("c", {"t": "dyadic", "m": "1", "e": "0"}), "REJECTED", "unsupported.number")
    mutated("prime-field coefficients", lambda c: c["inputs"]["ring"].__setitem__("coefficients", "GF(7)"), "REJECTED", "unsupported.coefficient-ring")
    mutated("schema version 2", lambda c: c["inputs"].__setitem__("schema", "ideal_invariance.v2"), "REJECTED", "unsupported.schema")
    mutated("duplicate variable name", lambda c: c["inputs"]["ring"].__setitem__("variables", ["x", "x"]), "REJECTED", "invalid.shape")
    mutated("empty variable name", lambda c: c["inputs"]["ring"].__setitem__("variables", ["x", ""]), "REJECTED", "invalid.shape")
    mutated("no generators", lambda c: (c["inputs"].__setitem__("generators", []), c["witness"].__setitem__("cofactors", [])), "REJECTED", "invalid.shape")
    mutated("field one component short", lambda c: c["inputs"]["field"].pop(), "REJECTED", "invalid.shape")
    mutated("cofactor row missing", lambda c: c["witness"]["cofactors"].pop(), "REJECTED", "invalid.shape")
    mutated("cofactor row one entry short", lambda c: c["witness"]["cofactors"][0].pop(), "REJECTED", "invalid.shape")
    mutated("extra input field", lambda c: c["inputs"].__setitem__("note", "x"), "REJECTED", "invalid.shape")
    mutated("input fields reordered", lambda c: c.__setitem__("inputs", {k: c["inputs"][k] for k in ("schema", "ring", "field", "generators")}), "REJECTED", "invalid.shape")
    mutated("extra witness field", lambda c: c["witness"].__setitem__("difference", []), "REJECTED", "invalid.shape")
    mutated("output false", lambda c: c.__setitem__("output", {"t": "bool", "v": False}), "REJECTED", "invalid.output")
    mutated("output integer one", lambda c: c.__setitem__("output", {"t": "z", "v": "1"}), "REJECTED", "invalid.output")
    mutated("a premise supplied", lambda c: c.__setitem__("premises", [{"name": "assume-invariant"}]), "REJECTED", "invalid.malformed")
    # resealed false mathematics
    mutated("field component changed", lambda c: c["inputs"]["field"][0][0].__setitem__("c", {"t": "z", "v": "1"}), "REJECTED", "invalid.identity-remainder")
    mutated("generator replaced", lambda c: c["inputs"]["generators"].__setitem__(1, [{"e": [1, 0], "c": {"t": "z", "v": "1"}}, {"e": [0, 0], "c": {"t": "z", "v": "1"}}]), "REJECTED", "invalid.identity-remainder")
    mutated("cofactor changed", lambda c: c["witness"]["cofactors"][0].__setitem__(0, [{"e": [0, 0], "c": {"t": "z", "v": "2"}}]), "REJECTED", "invalid.identity-remainder")
    mutated("variables swapped without the polynomials", lambda c: c["inputs"]["ring"]["variables"].reverse(), "ACCEPTED", "")
    # unsealed edits: the identifiers alone reject
    for name, edit in (("label", lambda c: c.__setitem__("label", "other")), ("cofactor", lambda c: c["witness"]["cofactors"][0].__setitem__(0, [])),
                       ("id", lambda c: c.__setitem__("id", "sha256:" + "0" * 64)), ("hash", lambda c: c.__setitem__("hash", "0" * 16))):
        c = copy.deepcopy(base); edit(c)
        expect("canonical", f"unsealed edit of the {name}", c, "REJECTED", "invalid.malformed")
    # derivative substitution: with X(x^2) taken as 0 the claim would hold; the checker differentiates itself.
    expect("canonical", "derivative substitution <x^2>, dx/dt = 1, C = 0", build((x,), [x**2], [1], [[0]]), "REJECTED", "invalid.identity-remainder")
    return base


# ---- accounting ------------------------------------------------------------
def counters(claim):
    v, d = cc.check_claim(claim)
    assert v == "ACCEPTED", (v, d)
    return {k: int(x) for k, x in (w.split("=") for w in d.split() if w.startswith(("term_products=", "work=", "peak_residence=")))}


def accounting():
    # <x>, dx/dt = x, cofactor 1. By hand: three one-term polynomials are read at (8 + n) + 8 each = 51;
    # one derivative term 4 + n + 0 = 5; two operand tables 4 + 4; two products 16 + n + 0 + 0 each = 34.
    unit = raw_claim(["x"], [[T((1,))]], [[T((1,))]], [[[T((0,))]]])
    got = counters(unit)
    record("accounting", "work of the smallest claim equals the value computed by hand", got["work"] == 98 and got["term_products"] == 2, str(got))
    # A product that normalizes to 1 is charged for its operands: (p/q) x times d/dx of (q/p) x, cofactor 1.
    p, q = 3 ** 2500, 5 ** 1700
    transient = raw_claim(["x"], [[T((1,), q, p)]], [[T((1,), p, q)]], [[[T((0,), p, q)]]])
    la = p.bit_length() + q.bit_length()
    got = counters(transient)
    record("accounting", "a product that cancels to a small result is charged for its operand lengths",
           got["work"] >= 2 * (la * la // 64) and got["peak_residence"] < 16384, f"{got}, operands {la} bits")
    # Differentiation is charged per term and per coefficient word, also for terms it discards.
    wide = raw_claim(["x", "y"], [desc([T((0, j), 2 ** 4000) for j in range(1, 65)])], [[T((0, 0))], []], [[[]]])
    got = counters(wide)
    record("accounting", "differentiation is charged for terms that vanish", got["term_products"] == 0 and got["work"] >= 64 * (4 + 2 + 4000 // 64), str(got))
    # Reading is charged: the same polynomial with longer decimal coefficients costs more before any product.
    short = counters(raw_claim(["x"], [[T((1,), 3)]], [[]], [[[]]]))["work"]
    long_ = counters(raw_claim(["x"], [[T((1,), 3 ** 2500, 5 ** 1700)]], [[]], [[[]]]))["work"]
    record("accounting", "reading and the lowest-terms test are charged by coefficient length", long_ - short >= (1193 * 1193 + 1189 * 1189) // 64, f"{short} against {long_}")
    # An over-long decimal string is refused by its length, before conversion.
    huge = raw_claim(["x"], [[{"e": [1], "c": {"t": "z", "v": "7" * 100000}}]], [[]], [[[]]])
    expect("accounting", "a 100000-digit coefficient is refused without conversion", huge, "INCONCLUSIVE", "resource.input-coefficient-bits")
    hugeq = raw_claim(["x"], [[{"e": [1], "c": {"t": "q", "n": "1", "d": "7" * 100000}}]], [[]], [[[]]])
    expect("accounting", "a 100000-digit denominator is refused without conversion", hugeq, "INCONCLUSIVE", "resource.input-coefficient-bits")


# ---- document limits -------------------------------------------------------
def run_file(write, *args):
    with tempfile.TemporaryDirectory() as d:
        f = Path(d) / "doc.json"
        write(f)
        p = subprocess.run([sys.executable, str(CHECKER), *args, str(f)], capture_output=True, text=True, timeout=1800)
        return p.returncode, p.stdout + p.stderr


def document(heavy):
    D = cc.DOCUMENT_LIMITS
    unit = raw_claim(["x"], [[T((1,))]], [[T((1,))]], [[[T((0,))]]])
    wrap = lambda claims: canon({"schema": "eshkol.certificate.v1", "program": "qualification", "claims": claims})

    def case(name, write, want_rc, want_text, absent="Traceback"):
        rc, out = run_file(write)
        ok = rc == want_rc and want_text in out and absent not in out
        record("document", name, ok, f"exit {rc}" + ("" if ok else f", wanted {want_rc} with {want_text!r}: {out[-200:]}"))

    case(f"{D['document-claims']} claims", lambda f: f.write_text(wrap([unit] * D["document-claims"])), 0, "RESULT: ALL ACCEPTED")
    case(f"{D['document-claims'] + 1} claims", lambda f: f.write_text(wrap([unit] * (D["document-claims"] + 1))), 3, "resource.document-claims", "ACCEPTED kind")

    def sized(n):
        def write(f):
            with open(f, "wb") as h:
                h.truncate(n)
        return write
    case("a file of exactly the size limit is read (and is not JSON)", sized(D["document-bytes"]), 1, "REJECTED unreadable document")
    case("a file one byte above the size limit is not read", sized(D["document-bytes"] + 1), 3, "resource.document-bytes", "REJECTED")
    # JSON framing: malformed text is rejected; a valid but over-long integer literal is a limit, not a malformation.
    digits = D["json-integer-digits"]
    with_exponent = lambda e: wrap([unit]).replace('"e":[1]', '"e":[' + e + ']', 1)
    case("truncated JSON", lambda f: f.write_text(wrap([unit])[:-7]), 1, "REJECTED unreadable document")
    case("duplicate key", lambda f: f.write_text(wrap([unit]).replace('{"schema"', '{"schema":"x","schema"', 1)), 1, "REJECTED unreadable document")
    case(f"an integer literal of {digits + 1} digits", lambda f: f.write_text(with_exponent("9" * (digits + 1))), 3, "resource.json-integer-digits", "REJECTED")
    case(f"a negative integer literal of {digits + 1} digits", lambda f: f.write_text(with_exponent("-" + "9" * (digits + 1))), 3, "resource.json-integer-digits", "REJECTED")
    case(f"an integer literal of {digits} digits is converted, and the claim is then refused on its own terms",
         lambda f: f.write_text(with_exponent("9" * digits)), 1, "REJECTED kind=ideal_invariance")
    # Aggregate work: each claim is far below the claim limit; eight of them exceed the document limit.
    p, q = 3 ** 2523, 5 ** 1722
    X0 = desc([T((0, i), p, q) for i in range(64)])
    g = desc([T((0, i), q, p) for i in range(64)])
    f1 = desc([T((1, i), q, p) for i in range(64)])
    costly = raw_claim(["t", "u"], [f1, g], [X0, []], [[[], X0], [[], []]])
    one = counters(costly)["work"]
    fit = D["document-work"] // one
    record("document", "the costly claim is below the claim work limit and a few of them exceed the document limit",
           one < cc.II_LIMITS["work"] and 2 <= fit <= 64, f"work {one}, {fit} fit")
    rc, out = run_file(lambda f: f.write_text(wrap([costly] * fit)))
    record("document", f"{fit} costly claims are within the aggregate work limit", rc == 0 and out.count("ACCEPTED kind") == fit, f"exit {rc}")
    rc, out = run_file(lambda f: f.write_text(wrap([costly] * (fit + 1) + [unit])))
    record("document", f"claim {fit + 1} and every later claim are inconclusive on aggregate work",
           rc == 3 and out.count("ACCEPTED kind") == fit and out.count("INCONCLUSIVE kind=ideal_invariance") == 2 and "resource.document-work" in out, f"exit {rc}")
    with tempfile.TemporaryDirectory() as d:
        for name in ("a.json", "b.json"):
            (Path(d) / name).write_text(wrap([costly] * fit))
        p2 = subprocess.run([sys.executable, str(CHECKER), "--dir", d], capture_output=True, text=True, timeout=1800)
    record("document", "aggregate accounting starts afresh for each document of one run",
           p2.returncode == 0 and p2.stdout.count("ACCEPTED kind") == 2 * fit, f"exit {p2.returncode}")
    if heavy:
        with_x = [T((1, j, k)) for j in range(32) for k in range(32)]
        without_x = [T((0, j, k)) for j in range(32) for k in range(32)]
        dfdx = desc([T((0, j, k)) for j in range(32) for k in range(32)])
        f = desc(with_x + without_x)
        full = raw_claim(["x", "y", "z"], [f], [f, [], []], [[dfdx]])
        n = D["document-term-products"] // cc.II_LIMITS["term-products"]
        rc, out = run_file(lambda h: h.write_text(wrap([full] * n + [unit])))
        record("document", f"{n} claims at the term-product limit, then one more product, exceed the aggregate",
               rc == 3 and out.count("ACCEPTED kind") == n and "resource.document-term-products" in out, f"exit {rc}")


# ---- subject binding -------------------------------------------------------
def subject_binding():
    x, y = sp.symbols("x y")
    F, X = [x**2 + y**2 - 1], [-y, x]
    original = build((x, y), F, X, [[0]], "original")
    sid = subject(original)
    relabelled = build((x, y), F, X, [[0]], "relabelled")
    permuted = build((y, x), F, [x, -y], [[0]], "permuted")           # the same geometry, variables in the other order
    doubled = build((x, y), F, [-2 * y, 2 * x], [[0]], "doubled")     # another field that preserves the same ideal
    regenerated = build((x, y), [2 * x**2 + 2 * y**2 - 2], X, [[0]], "regenerated")  # the same ideal, another generator
    red_a = build((x,), [x, 2 * x], [x], [[1, 0], [0, 1]], "witness-a")
    red_b = build((x,), [x, 2 * x], [x], [[-1, 1], [2, 0]], "witness-b")
    for name, c in (("permuted", permuted), ("doubled", doubled), ("regenerated", regenerated)):
        record("subject", f"{name} claim is mathematically accepted", verdict(c)[0] == "ACCEPTED")
        record("subject", f"{name} claim has another subject", subject(c) != sid)
    record("subject", "label does not enter the subject", subject(relabelled) == sid)
    record("subject", "cofactors do not enter the subject", subject(red_a) == subject(red_b) and red_a["id"] != red_b["id"])
    record("subject", "checker prints the subject computed here", sid in cc.check_claim(original)[1])

    def cli(name, claims, args, want_rc, want_text):
        rc, out = run_cli(claims, *args)
        record("subject", name, rc == want_rc and want_text in out, f"exit {rc}" + ("" if rc == want_rc and want_text in out else f", wanted {want_rc} with {want_text!r}: {out[-300:]}"))

    cli("expected subject, original claim", [original], ["--expect-subject", sid], 0, "RESULT: ALL ACCEPTED")
    cli("expected subject, relabelled claim", [relabelled], ["--expect-subject", sid], 0, "RESULT: ALL ACCEPTED")
    cli("expected subject, either cofactor witness", [red_a, red_b], ["--expect-subject", subject(red_a)], 0, "RESULT: ALL ACCEPTED")
    for name, c in (("permuted", permuted), ("doubled", doubled), ("regenerated", regenerated)):
        cli(f"no expectation, {name} claim", [c], [], 0, "RESULT: ALL ACCEPTED")
        cli(f"expected subject, {name} claim", [c], ["--expect-subject", sid], 1, "SUBJECT-MISMATCH")
        cli(f"expected subject, original and {name} together", [original, c], ["--expect-subject", sid], 1, "subject.mismatch")
    wrong = copy.deepcopy(original); wrong["witness"]["cofactors"] = [[[{"e": [0, 0], "c": {"t": "z", "v": "1"}}]]]
    cli("expected subject, only a rejected claim about it", [seal(wrong)], ["--expect-subject", sid], 1, "subject.unestablished")
    identity = seal({"kind": "polynomial_identity", "label": "p", "inputs": {"lhs": {"var": "x"}, "rhs": {"var": "x"}},
                     "output": {"t": "bool", "v": True}, "witness": {"vars": ["x"], "difference": []}, "premises": []})
    cli("expected subject, no invariance claim present", [identity], ["--expect-subject", sid], 1, "subject.unestablished")
    cli("expected subject, another kind beside the original", [identity, original], ["--expect-subject", sid], 0, "RESULT: ALL ACCEPTED")
    cli("malformed expectation", [original], ["--expect-subject", "sha256:xyz"], 2, "--expect-subject")
    cli("expectation in upper case", [original], ["--expect-subject", sid.upper()], 2, "--expect-subject")


# ---- exit status -----------------------------------------------------------
def status(base):
    grid = desc([T((i, j)) for i in range(64) for j in range(64)] + [T((64, 0))])
    inconclusive = raw_claim(["x", "y"], [grid], [[], []], [[[]]])
    bad = copy.deepcopy(base); bad["output"] = {"t": "bool", "v": False}; bad = seal(bad)
    for name, claims, args, want_rc, want_text in (
            ("all accepted", [base], [], 0, "RESULT: ALL ACCEPTED"),
            ("one rejected", [base, bad], [], 1, "RESULT: REJECTED"),
            ("one inconclusive", [base, inconclusive], [], 3, "RESULT: INCONCLUSIVE"),
            ("one inconclusive under --strict", [inconclusive], ["--strict"], 3, "RESULT: INCONCLUSIVE"),
            ("rejected and inconclusive", [bad, inconclusive], [], 1, "RESULT: REJECTED")):
        rc, out = run_cli(claims, *args)
        record("status", name, rc == want_rc and want_text in out, f"exit {rc}")
    rc, out = run_cli([residence_claim()], "--memory-limit-mib", "96")
    record("status", "under an address-space cap the heaviest claim is inconclusive, never accepted or rejected",
           rc == 3 and "INCONCLUSIVE" in out, f"exit {rc}: {out.strip().splitlines()[-1][:120] if out.strip() else ''}")


# ---- compatibility ---------------------------------------------------------
def compat(baseline, files):
    for f in files:
        for args in ([], ["--strict"]):
            old = run_cli(None, *args, checker=baseline, paths=[f])
            new = run_cli(None, *args, paths=[f])
            record("compat", f"{Path(f).name} {' '.join(args) or 'default'}", old == new, f"exit {new[0]}, {len(new[1].splitlines())} lines identical" if old == new else "output differs")
    old = subprocess.run([sys.executable, str(baseline), "--trusted-base"], capture_output=True, text=True).stdout
    new = subprocess.run([sys.executable, str(CHECKER), "--trusted-base"], capture_output=True, text=True).stdout
    record("compat", "trusted-base statement only gains the new kind", new.startswith(old.rstrip("\n")) and "ideal_invariance" in new[len(old) - 1:])
    tamper = CHECKER.parent / "tamper_suite.py"
    p = subprocess.run([sys.executable, str(tamper), *map(str, [f for f in files if "fixtures" in str(f)])], capture_output=True, text=True)
    record("compat", "existing tamper suite on the fixtures", p.returncode == 0 and "RESULT: ALL REJECTED" in p.stdout, p.stdout.strip().splitlines()[-1] if p.stdout.strip() else "")


# ---- producer --------------------------------------------------------------
def producer(doc, log):
    rc, out = run_cli(None, paths=[doc])
    claims = json.loads(Path(doc).read_text())["claims"]
    record("producer", "every producer claim is accepted", rc == 0 and out.count("ACCEPTED kind=ideal_invariance") == len(claims), f"{len(claims)} claims, exit {rc}")
    by_label = {}
    for c in claims:
        by_label.setdefault(c["label"], []).append(c)
    printed = dict(line.split()[1:3] for line in Path(log).read_text().splitlines() if line.startswith("SUBJECT "))
    record("producer", "producer subject identifier equals the one computed here",
           printed.get("circle-rotation") in [subject(c) for c in by_label["circle-rotation"]] and printed.get("redundant") == subject(by_label["redundant-a"][0])
           and printed.get("circle-permuted") in [subject(c) for c in by_label["circle-rotation"]] and printed["circle-rotation"] != printed["circle-permuted"], str(len(printed)))
    rc, out = run_cli(None, "--expect-subject", printed["circle-rotation"], paths=[doc])
    record("producer", "expected subject over the whole producer document reports the other subjects", rc == 1 and "subject.mismatch" in out, f"exit {rc}")
    x, y = sp.symbols("x y")
    mine = build((x, y), [x**2 + y**2 - 1], [-y, x], [[0]], "circle-rotation")
    theirs = [c for c in by_label["circle-rotation"] if c["inputs"]["ring"]["variables"] == ["x", "y"]][0]
    record("producer", "producer encoding is byte-identical to the independent encoding", canon(mine) == canon(theirs))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--producer-doc"); ap.add_argument("--producer-log"); ap.add_argument("--baseline")
    ap.add_argument("--compat", nargs="*", default=[]); ap.add_argument("--skip-boundary", action="store_true")
    ap.add_argument("--emit-corpus")
    a = ap.parse_args()
    corpus()
    base = canonical_form()
    if a.emit_corpus:
        Path(a.emit_corpus).write_text(json.dumps({"schema": "eshkol.ideal_invariance.corpus.v1",
                                                   "oracle": f"sympy {sp.__version__}", "cases": CASES}, separators=(",", ":")) + "\n")
    accounting()
    document(heavy=not a.skip_boundary)
    subject_binding()
    status(base)
    if not a.skip_boundary:
        boundary()
    if a.baseline:
        compat(Path(a.baseline), a.compat)
    if a.producer_doc:
        producer(a.producer_doc, a.producer_log)
    print(f"cases: {COUNT[0]}, failed: {len(FAILS)}")
    for f in FAILS:
        print("  FAILED", f)
    print("RESULT: ALL PASS" if not FAILS else "RESULT: FAILED")
    return 0 if not FAILS else 1


if __name__ == "__main__":
    sys.exit(main())
