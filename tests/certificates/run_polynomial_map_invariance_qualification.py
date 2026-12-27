#!/usr/bin/env python3
"""Qualification of the checker's kind polynomial_map_invariance against an independent oracle.

  run_polynomial_map_invariance_qualification.py [--producer-doc DOC --producer-log LOG] [--emit-corpus FILE]

The oracle is sympy (pinned: tests/certificates/requirements-qualification.txt):
it substitutes the map into each observable and expands the difference. It
shares no code with the checker. Exit status 77 (skipped) where the pinned
sympy is absent. Sections:
  corpus    true and false claims from seeded families, verdict decided by the oracle
  shape     encodings and fragments the checker must refuse, with identifiers
  limits    each stated limit, at and beyond its value
  subject   expected-subject admission, including true claims about another subject
  status    process exit status of each verdict
  producer  claims and subject identifiers written by lib/core/polynomial_map_invariance.esk
Prints "RESULT: ALL PASS" iff every case met its expectation.
"""
import argparse, copy, hashlib, itertools, json, random, subprocess, sys, tempfile, time
from fractions import Fraction
from pathlib import Path

ORACLE_VERSION = "1.14.0"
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

KIND, SCHEMA = "polynomial_map_invariance", "polynomial_map_invariance.v1"
FAILS, COUNT, CASES = [], [0], []


def record(section, name, ok, note=""):
    COUNT[0] += 1
    print(f"{'ok  ' if ok else 'FAIL'} {section:8} {name}{(' :: ' + note) if note else ''}")
    if not ok:
        FAILS.append(f"{section} {name}")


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
    if sp.expand(expr) == 0:
        return []
    terms = sp.Poly(expr, *syms, domain="QQ").terms()
    return [{"e": list(map(int, e)), "c": enc_coef(c)} for e, c in sorted(terms, key=lambda t: t[0], reverse=True)]


def raw_claim(names, observables, tmap, label="case", output=None, witness=None, kind=KIND):
    return seal({"kind": kind, "label": label,
                 "inputs": {"schema": SCHEMA, "ring": {"coefficients": "Q", "variables": list(names)},
                            "observables": observables, "map": tmap},
                 "output": {"t": "bool", "v": True} if output is None else output,
                 "witness": {} if witness is None else witness, "premises": []})


def build(syms, G, T, label="case"):
    return raw_claim([str(s) for s in syms], [enc_poly(g, syms) for g in G], [enc_poly(t, syms) for t in T], label)


def oracle(syms, G, T):
    sub = dict(zip(syms, T))
    return all(sp.expand(sp.sympify(g).subs(sub, simultaneous=True) - g) == 0 for g in G)


def subject(claim):
    return "sha256:" + hashlib.sha256(("eshkol.certificate.subject.v1:" + canon({"kind": claim["kind"], "inputs": claim["inputs"]})).encode()).hexdigest()


def verdict(claim):
    v, d = cc.check_claim(claim)
    return v, d.split(":")[0] if v != "ACCEPTED" else ""


def expect(section, name, claim, want_v, want_id=""):
    t0 = time.time()
    if section in ("corpus", "shape"):
        CASES.append({"section": section, "name": name, "verdict": want_v, "identifier": want_id, "claim": claim})
    v, ident = verdict(claim)
    ok = v == want_v and (not want_id or ident == want_id)
    record(section, name, ok, f"{v} {ident} ({time.time() - t0:.2f}s)" + ("" if ok else f", wanted {want_v} {want_id}"))


def run_cli(claims, *args):
    with tempfile.TemporaryDirectory() as d:
        f = Path(d) / "doc.json"
        f.write_text(canon({"schema": "eshkol.certificate.v1", "program": "qualification", "claims": claims}))
        p = subprocess.run([sys.executable, str(CHECKER), *args, str(f)], capture_output=True, text=True, timeout=1800)
        return p.returncode, p.stdout + p.stderr


# ---- corpus ----------------------------------------------------------------
def rand_poly(rng, syms, nterms, degree):
    out = 0
    for _ in range(nterms):
        m = sp.Integer(1)
        for _ in range(rng.randint(0, degree)):
            m *= rng.choice(syms)
        out += sp.Rational(rng.randint(-9, 9), rng.randint(1, 7)) * m
    return sp.expand(out)


def rotation(rng, x, y):
    m, n = rng.randint(1, 7), rng.randint(1, 7)
    c, s = sp.Rational(m * m - n * n, m * m + n * n), sp.Rational(2 * m * n, m * m + n * n)
    return c * x - s * y, s * x + c * y


def family(rng, k):
    """One claim of family k that holds by construction -> (syms, observables, map)."""
    n = rng.randint(2, 4)
    syms = list(sp.symbols(f"x0:{n}"))
    T = list(syms)
    if k == 0:    # identity map, arbitrary observables
        G = [rand_poly(rng, syms, 4, 3) for _ in range(rng.randint(1, 3))]
    elif k == 1:  # rational rotation of two coordinates, functions of the squared radius
        T[0], T[1] = rotation(rng, syms[0], syms[1])
        r2 = syms[0] ** 2 + syms[1] ** 2
        G = [r2, sp.expand(r2 ** 2 + rng.randint(1, 5) * syms[-1] * r2 if n > 2 else r2 ** 3 - 2 * r2)]
    elif k == 2:  # composition of two rotations, expanded: a third claim with its own subject
        a = rotation(rng, syms[0], syms[1])
        b = rotation(rng, syms[0], syms[1])
        T[0], T[1] = (sp.expand(e.subs({syms[0]: a[0], syms[1]: a[1]}, simultaneous=True)) for e in b)
        G = [syms[0] ** 2 + syms[1] ** 2]
    elif k == 3:  # permutation, symmetric functions
        perm = syms[:]
        while perm == syms:
            rng.shuffle(perm)
        T = perm
        G = [sum(syms), sp.expand(sp.prod(syms)), sum(s ** 2 for s in syms)]
    elif k == 4:  # reciprocal scaling of a pair, functions of the product
        a = sp.Rational(rng.randint(1, 9), rng.randint(1, 9))
        T[0], T[1] = a * syms[0], syms[1] / a
        p = syms[0] * syms[1]
        G = [p, sp.expand(p ** 3 - sp.Rational(1, 2) * p + rand_poly(rng, syms[2:], 2, 2) if n > 2 else p ** 2 + 1)]
    elif k == 5:  # shear along one coordinate, functions of the others
        T[0] = syms[0] + rand_poly(rng, syms[1:], 3, 3)
        G = [rand_poly(rng, syms[1:], 4, 3) for _ in range(2)]
    elif k == 6:  # constant and zero observables, arbitrary map
        T = [rand_poly(rng, syms, 3, 2) for _ in syms]
        G = [sp.Rational(rng.randint(-5, 5), rng.randint(1, 4)), sp.Integer(0)]
    else:         # sign change, even functions
        T[0] = -syms[0]
        G = [sp.expand(syms[0] ** 2 * rand_poly(rng, syms[1:], 2, 2) + syms[0] ** 4), syms[0] ** 2 + syms[1]]
    return syms, G, T


def corpus():
    rng = random.Random(20261209)
    seen = set()
    for k in range(8):
        for r in range(6):
            syms, G, T = family(rng, k)
            truth = oracle(syms, G, T)
            seen.add(truth)
            expect("corpus", f"family{k}-{r}-constructed", build(syms, G, T), "ACCEPTED" if truth else "REJECTED",
                   "" if truth else "invalid.invariance-remainder")
            # mutations, each decided again by the oracle
            for tag, (G2, T2) in {
                "map-coefficient": (G, [T[0] + sp.Rational(1, 97) * syms[-1]] + T[1:]),
                "map-swapped": (G, [T[-1]] + T[1:-1] + [T[0]]),
                "observable-added": (G + [syms[0] + 3 * syms[1] ** 2], T),
                "last-observable-shifted": (G[:-1] + [G[-1] + syms[0]], T),
            }.items():
                truth = oracle(syms, G2, T2)
                seen.add(truth)
                expect("corpus", f"family{k}-{r}-{tag}", build(syms, G2, T2), "ACCEPTED" if truth else "REJECTED",
                       "" if truth else "invalid.invariance-remainder")
    record("corpus", "both verdicts occur among oracle-decided cases", seen == {True, False})


# ---- shape -----------------------------------------------------------------
def T1(e, n=None, d=None):
    return {"e": e, "c": {"t": "z", "v": str(n)} if d is None else {"t": "q", "n": str(n), "d": str(d)}}


def shape():
    X, Y = [T1([1, 0], 1)], [T1([0, 1], 1)]
    R2 = [T1([2, 0], 1), T1([0, 2], 1)]
    names = ["x", "y"]
    good = raw_claim(names, [R2], [Y, X])
    expect("shape", "baseline swap preserves the squared radius", good, "ACCEPTED")
    expect("shape", "witness carrying a composition", raw_claim(names, [R2], [Y, X], witness={"compositions": [R2]}), "REJECTED", "invalid.shape")
    expect("shape", "witness carrying a boolean", raw_claim(names, [R2], [Y, X], witness={"invariant": True}), "REJECTED", "invalid.shape")
    expect("shape", "output false", raw_claim(names, [R2], [Y, X], output={"t": "bool", "v": False}), "REJECTED", "invalid.output")
    expect("shape", "false claim with output true and a supplied composition",
           raw_claim(names, [X], [Y, X], witness={"compositions": [X]}), "REJECTED", "invalid.shape")
    expect("shape", "false claim, empty witness", raw_claim(names, [X], [Y, X]), "REJECTED", "invalid.invariance-remainder")
    for key, value in (("composition", [R2]), ("inverse", [Y, X]), ("domain", "all")):
        c = copy.deepcopy(good); c["inputs"][key] = value
        expect("shape", f"extra input key {key}", seal(c), "REJECTED", "invalid.shape")
    c = copy.deepcopy(good); c["inputs"] = {k: c["inputs"][k] for k in ("schema", "ring", "map", "observables")}
    expect("shape", "inputs keys in another order", seal(c), "REJECTED", "invalid.shape")
    c = copy.deepcopy(good); c["inputs"]["schema"] = "polynomial_map_invariance.v2"
    expect("shape", "unknown schema version", seal(c), "REJECTED", "unsupported.schema")
    c = copy.deepcopy(good); c["inputs"]["ring"]["coefficients"] = "Z/7"
    expect("shape", "coefficient ring other than Q", seal(c), "REJECTED", "unsupported.coefficient-ring")
    c = copy.deepcopy(good); c["inputs"]["ring"]["variables"] = ["x", "x"]
    expect("shape", "repeated variable", seal(c), "REJECTED", "invalid.shape")
    expect("shape", "no observables", raw_claim(names, [], [Y, X]), "REJECTED", "invalid.shape")
    expect("shape", "map with too few components", raw_claim(names, [R2], [Y]), "REJECTED", "invalid.shape")
    expect("shape", "map with too many components", raw_claim(names, [R2], [Y, X, X]), "REJECTED", "invalid.shape")
    expect("shape", "rational map component as numerator and denominator",
           raw_claim(names, [R2], [{"numerator": Y, "denominator": [T1([0, 0], 1)]}, X]), "REJECTED", "unsupported.rational-map")
    expect("shape", "negative exponent in the map", raw_claim(names, [[T1([1, 1], 1)]], [[T1([2, 0], 1)], [T1([0, -1], 1)]]), "REJECTED")
    expect("shape", "observable terms out of order", raw_claim(names, [[T1([0, 2], 1), T1([2, 0], 1)]], [Y, X]), "REJECTED", "invalid.noncanonical")
    expect("shape", "map term with zero coefficient", raw_claim(names, [R2], [Y + [T1([0, 0], 0)], X]), "REJECTED", "invalid.noncanonical")
    expect("shape", "map coefficient not in lowest terms", raw_claim(names, [[]], [[T1([0, 1], 2, 4)], X]), "REJECTED", "invalid.noncanonical")
    expect("shape", "exponent vector of the wrong length", raw_claim(names, [R2], [[T1([0, 1, 0], 1)], X]), "REJECTED")
    c = copy.deepcopy(good); c["inputs"]["map"][0][0]["c"]["v"] = "2"
    expect("shape", "edited map without resealing", c, "REJECTED")
    c = raw_claim(names, [R2], [Y, X], kind="ideal_invariance")
    expect("shape", "the proposition under another kind", c, "REJECTED")
    expect("shape", "zero observable alone", raw_claim(names, [[]], [R2, R2]), "ACCEPTED")
    expect("shape", "constant map and non-constant observable", raw_claim(names, [X], [[T1([0, 0], 3)], Y]), "REJECTED", "invalid.invariance-remainder")
    expect("shape", "zero map component and observable vanishing with it", raw_claim(names, [[T1([0, 1], 1)]], [[], Y]), "ACCEPTED")


# ---- limits ----------------------------------------------------------------
def limits():
    L = cc.II_LIMITS
    names = ["x", "y"]
    X, Y = [T1([1, 0], 1)], [T1([0, 1], 1)]
    expect("limits", "composition degree at the limit is computed", raw_claim(names, [[T1([8, 0], 1)]], [[T1([8, 0], 1)], Y]),
           "REJECTED", "invalid.invariance-remainder")
    expect("limits", "composition degree beyond the limit", raw_claim(names, [[T1([9, 0], 1)]], [[T1([8, 0], 1)], Y]),
           "INCONCLUSIVE", "resource.composition-degree")
    expect("limits", "observables at the limit", raw_claim(names, [Y] * L["generators"], [[T1([1, 1], 1)], Y]), "ACCEPTED")
    expect("limits", "observables beyond the limit", raw_claim(names, [Y] * (L["generators"] + 1), [[T1([1, 1], 1)], Y]),
           "INCONCLUSIVE", "resource.generators")
    many = [f"v{i}" for i in range(L["variables"] + 1)]
    ident = [[T1([1 if i == k else 0 for i in range(len(many))], 1)] for k in range(len(many))]
    expect("limits", "variables beyond the limit", raw_claim(many, [ident[0]], ident), "INCONCLUSIVE", "resource.variables")
    expect("limits", "input exponent beyond the limit", raw_claim(names, [[T1([L["input-exponent"] + 1, 0], 1)]], [X, Y]),
           "INCONCLUSIVE", "resource.input-exponent")
    big = 1 << (L["input-coefficient-bits"] + 1)
    expect("limits", "input coefficient beyond the limit", raw_claim(names, [[T1([1, 0], big)]], [X, Y]), "INCONCLUSIVE")
    # a dense map component raised to a power: the product count or the term count stops it
    six = [f"v{i}" for i in range(6)]
    dense = [T1(list(e), 1) for e in sorted((e for e in itertools.product(range(7), repeat=6) if sum(e) <= 6), reverse=True)]
    ident6 = [[T1([1 if i == k else 0 for i in range(6)], 1)] for k in range(6)]
    t0 = time.time()
    v, ident = verdict(raw_claim(six, [[T1([8, 0, 0, 0, 0, 0], 1)]], [dense] + ident6[1:]))
    record("limits", "power of a dense map component stops at a stated limit", v == "INCONCLUSIVE" and ident.startswith("resource."),
           f"{v} {ident} ({time.time() - t0:.2f}s)")
    # coefficient growth: repeated squaring of a large rational
    q = (1 << 2000) + 1
    v, ident = verdict(raw_claim(names, [[T1([32, 0], 1)]], [[T1([2, 0], q, 3)], Y]))
    record("limits", "coefficient growth in a power stops at a stated limit", v == "INCONCLUSIVE" and ident.startswith("resource."), f"{v} {ident}")
    # aggregate: one document budget is charged by every claim of an accounted kind
    doc = cc.DocumentBudget()
    c = raw_claim(names, [[T1([2, 0], 1), T1([0, 2], 1)]], [Y, X])
    cc.check_claim(c, doc); first = doc.work
    cc.check_claim(c, doc)
    record("limits", "document budget accumulates over map-invariance claims", first > 0 and doc.work == 2 * first, f"{first} then {doc.work}")
    doc = cc.DocumentBudget(); doc.work = cc.DOCUMENT_LIMITS["document-work"]
    v, d = cc.check_claim(c, doc)
    record("limits", "exhausted document budget makes a true claim inconclusive", v == "INCONCLUSIVE" and d.startswith("resource.document-work"), f"{v} {d[:60]}")
    # residence: the powers T_k^2 .. T_k^16 of a rotation are all held while (x^2+y^2)^8 is composed.
    # T_k^m has m+1 terms, so the table alone holds 2 * (3 + .. + 17) = 300 terms.
    x, y = sp.symbols("x y")
    rot = (sp.Rational(3, 5) * x - sp.Rational(4, 5) * y, sp.Rational(4, 5) * x + sp.Rational(3, 5) * y)
    v, d = cc.check_claim(build([x, y], [sp.expand((x ** 2 + y ** 2) ** 8)], rot))
    peak = int(d.split("peak_residence=")[1].split()[0]) if v == "ACCEPTED" else -1
    floor = 300 * cc.ii_term_bytes(2, Fraction(1))
    record("limits", "estimated residence counts the held powers of the map", v == "ACCEPTED" and peak >= floor, f"peak {peak}, table alone at least {floor}")
    v1, d1 = cc.check_claim(c); v2, d2 = cc.check_claim(c)
    record("limits", "work count is deterministic", v1 == "ACCEPTED" and d1 == d2, d1[-70:])


# ---- subject ---------------------------------------------------------------
def subject_binding():
    x, y = sp.symbols("x y")
    r2 = x ** 2 + y ** 2
    rot = (sp.Rational(3, 5) * x - sp.Rational(4, 5) * y, sp.Rational(4, 5) * x + sp.Rational(3, 5) * y)
    a = build([x, y], [r2], rot, "a")
    a2 = build([x, y], [r2], rot, "relabelled")
    variants = {
        "identity map, same observable": build([x, y], [r2], [x, y]),
        "inverse rotation, same observable": build([x, y], [r2], (sp.Rational(3, 5) * x + sp.Rational(4, 5) * y, -sp.Rational(4, 5) * x + sp.Rational(3, 5) * y)),
        "same map, another invariant observable": build([x, y], [sp.expand(r2 ** 2)], rot),
        "same map, observable repeated": build([x, y], [r2, r2], rot),
        "same map, constant observable": build([x, y], [sp.Integer(1)], rot),
        "variables renamed": build(list(sp.symbols("u v")), [sp.symbols("u") ** 2 + sp.symbols("v") ** 2],
                                   [e.subs({x: sp.symbols("u"), y: sp.symbols("v")}) for e in rot]),
        "variables permuted": build([y, x], [r2], (rot[1], rot[0])),
    }
    sid = subject(a)
    record("subject", "label is outside the subject", subject(a2) == sid and a2["id"] != a["id"])
    record("subject", "checker reports the independently computed subject", f"subject={sid} " in cc.check_claim(a)[1])
    rc, out = run_cli([a], "--expect-subject", sid)
    record("subject", "expected subject admitted", rc == 0 and "RESULT: ALL ACCEPTED" in out)
    rc, out = run_cli([a, a2], "--expect-subject", sid)
    record("subject", "two claims of one subject admitted", rc == 0)
    for name, c in variants.items():
        ok_alone = cc.check_claim(c)[0] == "ACCEPTED"
        rc, out = run_cli([c], "--expect-subject", sid)
        record("subject", f"true but unexpected: {name}", ok_alone and subject(c) != sid and rc == 1 and "subject.mismatch" in out
               and "subject.unestablished" in out, f"alone={ok_alone} rc={rc}")
        rc, out = run_cli([a, c], "--expect-subject", sid)
        record("subject", f"mixed with the expected claim: {name}", rc == 1 and "subject.mismatch" in out, f"rc={rc}")
    false = build([x, y], [r2], (x - y / 10, y + x / 10))
    rc, out = run_cli([false], "--expect-subject", subject(false))
    record("subject", "false claim about the expected subject is not admitted", rc == 1 and "REJECTED" in out and "subject.unestablished" in out, f"rc={rc}")
    stopped = raw_claim(["x", "y"], [[T1([9, 0], 1)]], [[T1([8, 0], 1)], [T1([0, 1], 1)]])
    rc, out = run_cli([stopped], "--expect-subject", subject(stopped))
    record("subject", "inconclusive claim about the expected subject is not admitted", rc != 0 and "INCONCLUSIVE" in out and "subject.unestablished" in out, f"rc={rc}")
    # an ideal_invariance claim never establishes a map-invariance subject, and the reverse
    ii = seal({"kind": "ideal_invariance", "label": "circle",
               "inputs": {"schema": "ideal_invariance.v1", "ring": {"coefficients": "Q", "variables": ["x", "y"]},
                          "generators": [[T1([2, 0], 1), T1([0, 2], 1), T1([0, 0], -1)]], "field": [[T1([0, 1], -1)], [T1([1, 0], 1)]]},
               "output": {"t": "bool", "v": True}, "witness": {"cofactors": [[[]]]}, "premises": []})
    rc, out = run_cli([ii], "--expect-subject", sid)
    record("subject", "accepted claim of another kind does not establish the subject", cc.check_claim(ii)[0] == "ACCEPTED" and rc == 1 and "subject.mismatch" in out, f"rc={rc}")
    rc, out = run_cli([a], "--expect-subject", subject(ii))
    record("subject", "map-invariance claim does not establish an ideal-invariance subject", rc == 1 and "subject.mismatch" in out, f"rc={rc}")


def status():
    names = ["x", "y"]
    X, Y, R2 = [T1([1, 0], 1)], [T1([0, 1], 1)], [T1([2, 0], 1), T1([0, 2], 1)]
    good, bad = raw_claim(names, [R2], [Y, X]), raw_claim(names, [X], [Y, X])
    stop = raw_claim(names, [[T1([9, 0], 1)]], [[T1([8, 0], 1)], Y])
    for name, claims, want in (("accepted", [good], 0), ("rejected", [bad], 1), ("inconclusive", [stop], 3),
                               ("rejected dominates inconclusive", [stop, bad, good], 1), ("inconclusive with accepted", [good, stop], 3)):
        rc, out = run_cli(claims)
        record("status", f"exit status: {name}", rc == want, f"rc={rc}")


def producer(doc, log):
    claims = json.loads(Path(doc).read_text(encoding="utf-8"))["claims"]
    verdicts = [cc.check_claim(c)[0] for c in claims]
    record("producer", "every produced claim accepted", claims and all(v == "ACCEPTED" for v in verdicts), f"{len(claims)} claims")
    record("producer", "every produced claim has an empty witness", all(c["witness"] == {} for c in claims))
    printed = dict(line.split()[1:3] for line in Path(log).read_text().splitlines() if line.startswith("SUBJECT "))
    by_label = {c["label"]: subject(c) for c in claims}
    record("producer", "producer subject identifiers equal independent ones", printed and all(by_label.get(k) == v for k, v in printed.items()),
           f"{len(printed)} identifiers")
    x, y = sp.symbols("x y")
    mine = build([x, y], [x ** 2 + y ** 2], (sp.Rational(3, 5) * x - sp.Rational(4, 5) * y, sp.Rational(4, 5) * x + sp.Rational(3, 5) * y), "rational-rotation")
    theirs = next(c for c in claims if c["label"] == "rational-rotation")
    record("producer", "producer and oracle encodings of one claim are byte-identical", canon(mine) == canon(theirs))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--producer-doc"); ap.add_argument("--producer-log"); ap.add_argument("--emit-corpus")
    args = ap.parse_args()
    corpus(); shape(); limits(); subject_binding(); status()
    if args.producer_doc:
        producer(args.producer_doc, args.producer_log)
    if args.emit_corpus and not FAILS:
        Path(args.emit_corpus).write_text(json.dumps(
            {"schema": "eshkol.polynomial_map_invariance.corpus.v1", "oracle": f"sympy {sp.__version__}", "cases": CASES},
            separators=(",", ":")) + "\n")
    print(f"cases: {COUNT[0]}, failed: {len(FAILS)}")
    for f in FAILS:
        print("  FAILED", f)
    print("RESULT: ALL PASS" if not FAILS else "RESULT: FAILED")
    return 0 if not FAILS else 1


if __name__ == "__main__":
    sys.exit(main())
