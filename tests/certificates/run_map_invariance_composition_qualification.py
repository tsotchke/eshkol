#!/usr/bin/env python3
"""Qualification of the kind polynomial_map_invariance_composition.

  run_map_invariance_composition_qualification.py [--producer-doc DOC --producer-log LOG] [--emit-corpus FILE]

The oracle is sympy (pinned). It forms every composite map U o T by its own
substitution and decides every premise by expansion; it shares no code with
the checker. Exit status 77 (skipped) where the pinned sympy is absent. A
scenario is a sequence of claims checked in order as one document.
Sections:
  corpus      composites of certified maps, with exchanged, altered and mismatched variants
  premises    direct, instantiated, compact and composed premises; nesting and depth
  dependency  absent, rejected, stopped, mismatched, duplicated and later premises
  shape       encodings the checker must refuse
  limits      degree of the composite, depth, residence of the record, document budget
  accounting  --report-work: work of accepted, rejected and stopped claims, per claim and per document
  subject     expected-subject admission of a composition and of its dependencies
  status      process exit status
  producer    claims written by lib/core/map_invariance_composition.esk
Prints "RESULT: ALL PASS" iff every case met its expectation.
"""
import argparse, copy, json, subprocess, sys, tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_parametric_map_invariance_qualification as q      # claim builders and the pinned oracle (exits 77 without it)

sp, cc, canon, seal, subject_of = q.sp, q.cc, q.canon, q.seal, q.subject_of
CHECKER = q.CHECKER
FAILS, COUNT, CASES = [], [0], []
TRUE = {"t": "bool", "v": True}
KIND = "polynomial_map_invariance_composition"


def record(section, name, ok, note=""):
    COUNT[0] += 1
    print(f"{'ok  ' if ok else 'FAIL'} {section:10} {name}{(' :: ' + note) if note else ''}")
    if not ok:
        FAILS.append(f"{section} {name}")


def psubject(claim):
    """Subject of a concrete claim that states its proposition."""
    if claim["kind"] == "polynomial_map_invariance":
        return subject_of(claim["kind"], claim["inputs"])
    return subject_of("polynomial_map_invariance", claim["inputs"]["proposition"])


def composition_claim(first, second, prop, label="composition", first_subject=None, second_subject=None):
    return seal({"kind": KIND, "label": label,
                 "inputs": {"schema": "polynomial_map_invariance_composition.v1", "proposition": prop},
                 "output": TRUE,
                 "witness": {"first": {"evidence": first["id"], "subject": first_subject or psubject(first)},
                             "second": {"evidence": second["id"], "subject": second_subject or psubject(second)}},
                 "premises": []})


def compose(xs, T, U):
    """The oracle's composite: x -> U(T(x))."""
    at = dict(zip(xs, T))
    return [sp.expand(sp.sympify(u).subs(at, simultaneous=True)) for u in U]


def invariant(xs, G, T):
    at = dict(zip(xs, T))
    return all(sp.expand(sp.sympify(g).subs(at, simultaneous=True) - g) == 0 for g in G)


def scenario(section, name, steps):
    if section in ("corpus", "premises", "dependency", "shape"):
        CASES.append({"section": section, "name": name, "steps": [{"claim": c, "verdict": v, "identifier": i} for c, v, i in steps]})
    registry, got, ok = cc.ParentRegistry(), [], True
    for claim, want_v, want_id in steps:
        v, d = cc.check_claim(claim, None, registry)
        ident = "" if v == "ACCEPTED" else d.split(":")[0]
        got.append(f"{v} {ident}".strip())
        ok = ok and v == want_v and (not want_id or ident == want_id)
    record(section, name, ok, "; ".join(got) + ("" if ok else "  WANTED " + "; ".join(f"{v} {i}".strip() for _, v, i in steps)))


def run_cli(documents, *args):
    with tempfile.TemporaryDirectory() as d:
        files = []
        for k, claims in enumerate(documents):
            f = Path(d) / f"doc{k}.json"
            f.write_text(canon({"schema": "eshkol.certificate.v1", "program": "qualification", "claims": claims}))
            files.append(str(f))
        p = subprocess.run([sys.executable, str(CHECKER), *args, *files], capture_output=True, text=True, timeout=1800)
        return p.returncode, p.stdout + p.stderr


x, y, z = sp.symbols("x y z")
R = sp.Rational
r2 = x ** 2 + y ** 2


def rot(a, b):
    return [R(a) * x - R(b) * y, R(b) * x + R(a) * y]


PAIRS = {
    # name: (variables, observables, first map, second map)
    "two rotations": ([x, y], [r2], rot(R(3, 5), R(4, 5)), rot(R(5, 13), R(12, 13))),
    "rotation then reflection": ([x, y], [r2, sp.expand(r2 ** 2)], rot(R(3, 5), R(4, 5)), [x, -y]),
    "reflection then rotation": ([x, y], [r2], [x, -y], rot(R(3, 5), R(4, 5))),
    "reflection then shear": ([x, y], [y], [-x, y], [x + y ** 2, y]),
    "shear then reflection": ([x, y], [y], [x + y ** 2, y], [-x, y]),
    "two shears of degree three": ([x, y], [y, y ** 2 - 3 * y], [x + y ** 3, y], [x - 2 * y ** 3 + y, y]),
    "reciprocal scalings": ([x, y, z], [x * y, z], [R(2, 3) * x, R(3, 2) * y, z], [R(-5, 7) * x, R(-7, 5) * y, z]),
    "permutation then scaling": ([x, y, z], [x * y * z], [y, z, x], [2 * x, R(1, 4) * y, 2 * z]),
    "identity then rotation": ([x, y], [r2], [x, y], rot(R(3, 5), R(4, 5))),
    "rotation with itself": ([x, y], [r2], rot(R(3, 5), R(4, 5)), rot(R(3, 5), R(4, 5))),
    "polynomial shear into a rotation": ([x, y, z], [z], [x + z ** 2, y - z, z], [R(3, 5) * x - R(4, 5) * y, R(4, 5) * x + R(3, 5) * y, z]),
}


def corpus():
    for name, (xs, G, T, U) in PAIRS.items():
        assert invariant(xs, G, T) and invariant(xs, G, U), name
        dT, dU = q.direct_claim(xs, G, T, "first"), q.direct_claim(xs, G, U, "second")
        W = compose(xs, T, U)
        prop = q.proposition(xs, G, W)
        c = composition_claim(dT, dU, prop)
        dW = q.direct_claim(xs, G, W, "composite-direct")
        scenario("corpus", f"{name}: composition", [(dT, "ACCEPTED", ""), (dU, "ACCEPTED", ""), (c, "ACCEPTED", ""), (dW, "ACCEPTED", "")])
        record("corpus", f"{name}: composition and direct claim have one subject and two evidence ids", psubject(c) == psubject(dW) and c["id"] != dW["id"])
        # exchanged order: the oracle decides whether the maps commute
        W2 = compose(xs, U, T)
        commute = [sp.expand(a - b) for a, b in zip(W, W2)] == [0] * len(W)
        scenario("corpus", f"{name}: premises exchanged ({'maps commute' if commute else 'maps do not commute'})",
                 [(dT, "ACCEPTED", ""), (dU, "ACCEPTED", ""), (composition_claim(dU, dT, prop), "ACCEPTED" if commute else "REJECTED", "" if commute else "invalid.composite-mismatch")])
        scenario("corpus", f"{name}: composite altered in one coefficient",
                 [(dT, "ACCEPTED", ""), (dU, "ACCEPTED", ""), (composition_claim(dT, dU, q.proposition(xs, G, [W[0] + xs[-1]] + W[1:])), "REJECTED", "invalid.composite-mismatch")])
        if [sp.expand(w - v) for w, v in zip(W, xs)] != [0] * len(xs):
            scenario("corpus", f"{name}: identity stated as the composite, true and not the composite",
                     [(dT, "ACCEPTED", ""), (dU, "ACCEPTED", ""), (composition_claim(dT, dU, q.proposition(xs, G, xs)), "REJECTED", "invalid.composite-mismatch")])
        if [sp.expand(w - t) for w, t in zip(W, T)] != [0] * len(xs):
            scenario("corpus", f"{name}: first map stated as the composite, true and not the composite",
                     [(dT, "ACCEPTED", ""), (dU, "ACCEPTED", ""), (composition_claim(dT, dU, q.proposition(xs, G, T)), "REJECTED", "invalid.composite-mismatch")])
        # observables: another list in the proposition; another list in one premise
        G2 = G + [G[0]]
        scenario("corpus", f"{name}: proposition with an added observable",
                 [(dT, "ACCEPTED", ""), (dU, "ACCEPTED", ""), (composition_claim(dT, dU, q.proposition(xs, G2, W)), "REJECTED", "invalid.premise-mismatch")])
        dU2 = q.direct_claim(xs, G2, U, "second-more-observables")
        scenario("corpus", f"{name}: second premise about a longer observable list",
                 [(dT, "ACCEPTED", ""), (dU2, "ACCEPTED", ""), (composition_claim(dT, dU2, prop), "REJECTED", "invalid.premise-mismatch")])
        const = [sp.Integer(1)] * len(G)
        dTc = q.direct_claim(xs, const, T, "first-constants")
        scenario("corpus", f"{name}: first premise about other observables",
                 [(dTc, "ACCEPTED", ""), (dU, "ACCEPTED", ""), (composition_claim(dTc, dU, prop), "REJECTED", "invalid.premise-mismatch")])
        # a premise that is false: the composite is formed correctly and nothing follows
        Tf = [T[0] + xs[0]] + T[1:]
        if not invariant(xs, G, Tf):
            dTf = q.direct_claim(xs, G, Tf, "first-false")
            scenario("corpus", f"{name}: false first premise, composite formed correctly",
                     [(dTf, "REJECTED", "invalid.invariance-remainder"), (dU, "ACCEPTED", ""),
                      (composition_claim(dTf, dU, q.proposition(xs, G, compose(xs, Tf, U))), "REJECTED", "dependency.rejected")])


def family():
    c, s = sp.symbols("c s")
    args = ([c, s], [x, y], [c ** 2 + s ** 2 - 1], [r2], [c * x - s * y, s * x + c * y])
    return args, q.parent_claim(*args, [[r2]], "rotation")


def premises():
    args, parent = family()
    A, B = [R(3, 5), R(4, 5)], [R(5, 13), R(12, 13)]
    TA, TB = rot(*A), rot(*B)
    dA, dB = q.direct_claim([x, y], [r2], TA, "A-direct"), q.direct_claim([x, y], [r2], TB, "B-direct")
    iA = q.instance_claim(parent, q.proposition([x, y], [r2], TA), A, "A-instance")
    kB = q.compact_claim(parent, B, "B-compact")
    kA = q.compact_claim(parent, A, "A-compact")
    W = compose([x, y], TA, TB)
    prop = q.proposition([x, y], [r2], W)
    sidA, sidB = psubject(dA), psubject(dB)
    c_ref = lambda first, second, label, fs, ss: composition_claim(first, second, prop, label, fs, ss)
    scenario("premises", "instance then direct", [(parent, "ACCEPTED", ""), (iA, "ACCEPTED", ""), (dB, "ACCEPTED", ""), (c_ref(iA, dB, "c", sidA, sidB), "ACCEPTED", "")])
    scenario("premises", "direct then compact", [(parent, "ACCEPTED", ""), (dA, "ACCEPTED", ""), (kB, "ACCEPTED", ""), (c_ref(dA, kB, "c", sidA, sidB), "ACCEPTED", "")])
    scenario("premises", "compact then compact", [(parent, "ACCEPTED", ""), (kA, "ACCEPTED", ""), (kB, "ACCEPTED", ""), (c_ref(kA, kB, "c", sidA, sidB), "ACCEPTED", "")])
    scenario("premises", "instance then compact", [(parent, "ACCEPTED", ""), (iA, "ACCEPTED", ""), (kB, "ACCEPTED", ""), (c_ref(iA, kB, "c", sidA, sidB), "ACCEPTED", "")])
    ids = {c_ref(f, s_, "c", sidA, sidB)["id"] for f, s_ in ((dA, dB), (iA, dB), (dA, kB), (kA, kB))}
    record("premises", "the same proposition composed from different premises: one subject, four evidence ids",
           len(ids) == 4 and len({psubject(c_ref(f, s_, "c", sidA, sidB)) for f, s_ in ((dA, dB), (iA, dB))}) == 1)
    scenario("premises", "compact premise named with the subject of another substitution",
             [(parent, "ACCEPTED", ""), (dA, "ACCEPTED", ""), (kB, "ACCEPTED", ""), (c_ref(dA, kB, "c", sidA, sidA), "REJECTED", "dependency.subject-mismatch")])
    scenario("premises", "a parametric parent named as premise",
             [(parent, "ACCEPTED", ""), (dB, "ACCEPTED", ""), (c_ref(parent, dB, "c", sidA, sidB), "REJECTED", "dependency.missing")])
    # nesting: (B o A), then A o (B o A), then a chain
    c1 = composition_claim(dA, dB, prop, "BA")
    W2 = compose([x, y], W, TA)
    c2 = composition_claim(c1, dA, q.proposition([x, y], [r2], W2), "A(BA)")
    d2 = q.direct_claim([x, y], [r2], W2, "A(BA)-direct")
    scenario("premises", "a composition as premise of a composition",
             [(dA, "ACCEPTED", ""), (dB, "ACCEPTED", ""), (c1, "ACCEPTED", ""), (c2, "ACCEPTED", ""), (d2, "ACCEPTED", "")])
    record("premises", "nested composition has the subject of the direct claim about the expanded composite", psubject(c2) == psubject(d2))
    W3 = compose([x, y], W, W)
    c3 = composition_claim(c1, c1, q.proposition([x, y], [r2], W3), "(BA)(BA)")
    scenario("premises", "one composition as both premises", [(dA, "ACCEPTED", ""), (dB, "ACCEPTED", ""), (c1, "ACCEPTED", ""), (c3, "ACCEPTED", "")])
    scenario("premises", "nested composition whose inner premise order was exchanged in the stated composite",
             [(dA, "ACCEPTED", ""), (dB, "ACCEPTED", ""), (c1, "ACCEPTED", ""),
              (composition_claim(dA, c1, q.proposition([x, y], [r2], W2), "wrong-order"), "ACCEPTED" if compose([x, y], TA, W) == W2 else "REJECTED", "")])
    def power(T, k):
        W = T
        for _ in range(k - 1):
            W = compose([x, y], W, T)
        return W
    # a chain of quarter turns: every link is a composition of the previous link with the generator
    quarter = [-y, x]
    dq = q.direct_claim([x, y], [r2], quarter, "quarter")
    limit = cc.II_LIMITS["dependency-depth"]
    steps, prev, Wk = [(dq, "ACCEPTED", "")], dq, quarter
    for depth in range(2, limit + 2):
        Wk = compose([x, y], Wk, quarter)
        link = composition_claim(prev, dq, q.proposition([x, y], [r2], Wk), f"quarter^{depth}")
        steps.append((link, "ACCEPTED" if depth <= limit else "INCONCLUSIVE", "" if depth <= limit else "resource.dependency-depth"))
        prev = link
    scenario("premises", f"chain to depth {limit} accepted, depth {limit + 1} stops", steps)
    deepest = steps[-2][0]      # the link at the depth limit
    scenario("premises", "the deeper premise named second: the depth is one more than the deeper premise, whichever it is",
             steps[:-1] + [(composition_claim(dq, deepest, q.proposition([x, y], [r2], compose([x, y], quarter, power(quarter, limit))), "second-deeper"),
                            "INCONCLUSIVE", "resource.dependency-depth")])
    after = composition_claim(prev, dq, q.proposition([x, y], [r2], compose([x, y], Wk, quarter)), "past-the-stop")
    scenario("premises", "a composition on a premise that stopped at the depth limit is inconclusive",
             steps + [(after, "INCONCLUSIVE", "dependency.inconclusive")])


def dependency():
    xs, G, T, U = PAIRS["two rotations"]
    dT, dU = q.direct_claim(xs, G, T, "first"), q.direct_claim(xs, G, U, "second")
    prop = q.proposition(xs, G, compose(xs, T, U))
    c = composition_claim(dT, dU, prop)
    scenario("dependency", "identifiers without the premises", [(c, "REJECTED", "dependency.missing")])
    scenario("dependency", "second premise absent", [(dT, "ACCEPTED", ""), (c, "REJECTED", "dependency.missing")])
    scenario("dependency", "first premise absent", [(dU, "ACCEPTED", ""), (c, "REJECTED", "dependency.missing")])
    scenario("dependency", "composition before a premise", [(dT, "ACCEPTED", ""), (c, "REJECTED", "dependency.missing"), (dU, "ACCEPTED", ""), (c, "ACCEPTED", "")])
    edited = copy.deepcopy(dU); edited["inputs"]["map"][0][0]["c"] = {"t": "z", "v": "2"}
    scenario("dependency", "premise edited without resealing", [(dT, "ACCEPTED", ""), (edited, "REJECTED", ""), (c, "REJECTED", "dependency.rejected")])
    scenario("dependency", "forgery under a premise's id after the genuine premise", [(dT, "ACCEPTED", ""), (dU, "ACCEPTED", ""), (edited, "REJECTED", ""), (c, "ACCEPTED", "")])
    scenario("dependency", "forgery under a premise's id before the genuine premise", [(dT, "ACCEPTED", ""), (edited, "REJECTED", ""), (dU, "ACCEPTED", ""), (c, "ACCEPTED", "")])
    scenario("dependency", "duplicate premise evidence", [(dT, "ACCEPTED", ""), (dT, "ACCEPTED", ""), (dU, "ACCEPTED", ""), (dU, "ACCEPTED", ""), (c, "ACCEPTED", "")])
    scenario("dependency", "named subject of the first premise is that of the second",
             [(dT, "ACCEPTED", ""), (dU, "ACCEPTED", ""), (composition_claim(dT, dU, prop, first_subject=psubject(dU)), "REJECTED", "dependency.subject-mismatch")])
    stopped = q.direct_claim(xs, [x ** 9], [x ** 8, y], "stopped")
    scenario("dependency", "premise stopped at a limit",
             [(dT, "ACCEPTED", ""), (stopped, "INCONCLUSIVE", "resource.composition-degree"), (composition_claim(dT, stopped, prop), "INCONCLUSIVE", "dependency.inconclusive")])
    ideal = seal({"kind": "ideal_invariance", "label": "circle",
                  "inputs": {"schema": "ideal_invariance.v1", "ring": {"coefficients": "Q", "variables": ["x", "y"]},
                             "generators": [q.enc_poly(r2 - 1, [x, y])], "field": [q.enc_poly(-y, [x, y]), q.enc_poly(x, [x, y])]},
                  "output": TRUE, "witness": {"cofactors": [[[]]]}, "premises": []})
    fake = copy.deepcopy(c); fake["witness"]["second"] = {"evidence": ideal["id"], "subject": subject_of(ideal["kind"], ideal["inputs"])}
    scenario("dependency", "accepted claim of another kind named as premise", [(dT, "ACCEPTED", ""), (ideal, "ACCEPTED", ""), (seal(fake), "REJECTED", "dependency.missing")])
    record("dependency", "without a registry no composition has premises", cc.check_claim(c)[1].startswith("dependency.missing"))
    # document scope
    r = cc.ParentRegistry()
    for claim in (dT, dU):
        cc.check_claim(claim, None, r)
    r.begin_document()
    record("dependency", "premises of an earlier document are not premises here", cc.check_claim(c, None, r)[1].startswith("dependency.missing"))
    rc, out = run_cli([[dT, dU], [c]])
    record("dependency", "premises in an earlier document of the run: not accepted", rc == 1 and "dependency.missing" in out, f"rc={rc}")
    rc, out = run_cli([[dT, dU, c]])
    record("dependency", "premises in the same document: accepted", rc == 0, f"rc={rc}")
    doc = cc.DocumentBudget(); doc.work = cc.DOCUMENT_LIMITS["document-work"]; r = cc.ParentRegistry()
    v1, d1 = cc.check_claim(dT, doc, r); cc.check_claim(dU, None, r); v2, d2 = cc.check_claim(c, None, r)
    record("dependency", "true premise stopped by its document's aggregate work makes the composition inconclusive",
           v1 == "INCONCLUSIVE" and v2 == "INCONCLUSIVE" and d2.startswith("dependency.inconclusive"), f"{v1}; {v2}")


def shape():
    xs, G, T, U = PAIRS["two rotations"]
    dT, dU = q.direct_claim(xs, G, T, "first"), q.direct_claim(xs, G, U, "second")
    prop = q.proposition(xs, G, compose(xs, T, U))
    c = composition_claim(dT, dU, prop)
    for name, edit, ident in (
            ("composition carrying the composed observable", lambda m: m["witness"].update(composition=[]), "invalid.shape"),
            ("composition with a third premise", lambda m: m["witness"].update(third=m["witness"]["first"]), "invalid.shape"),
            ("composition with premises as a list", lambda m: m.update(witness={"premises": [m["witness"]["first"], m["witness"]["second"]]}), "invalid.shape"),
            ("premise given inline", lambda m: m["witness"].update(first=dT), "invalid.shape"),
            ("premise without a subject", lambda m: m["witness"].update(first={"evidence": dT["id"]}), "invalid.shape"),
            ("witness keys in another order", lambda m: m.update(witness={"second": m["witness"]["second"], "first": m["witness"]["first"]}), "invalid.shape"),
            ("composition without a stated proposition", lambda m: m.update(inputs={"schema": m["inputs"]["schema"]}), "invalid.shape"),
            ("composition schema of another version", lambda m: m["inputs"].update(schema="polynomial_map_invariance_composition.v2"), "unsupported.schema"),
            ("composition output false", lambda m: m.update(output={"t": "bool", "v": False}), "invalid.output"),
            ("proposition with a rational map", lambda m: m["inputs"]["proposition"]["map"].__setitem__(0, {"numerator": [], "denominator": []}), "unsupported.rational-map"),
            ("proposition over renamed variables", lambda m: m["inputs"]["proposition"]["ring"].update(variables=["u", "v"]), "invalid.premise-mismatch")):
        m = copy.deepcopy(c); edit(m)
        scenario("shape", name, [(dT, "ACCEPTED", ""), (dU, "ACCEPTED", ""), (seal(m), "REJECTED", ident)])
    m = copy.deepcopy(c); m["witness"]["first"], m["witness"]["second"] = m["witness"]["second"], m["witness"]["first"]
    scenario("shape", "composition edited without resealing", [(dT, "ACCEPTED", ""), (dU, "ACCEPTED", ""), (m, "REJECTED", "")])
    dTp = q.direct_claim([y, x], [r2], [T[1], T[0]], "first-permuted-variables")
    scenario("shape", "first premise over permuted variables",
             [(dTp, "ACCEPTED", ""), (dU, "ACCEPTED", ""), (composition_claim(dTp, dU, prop), "REJECTED", "invalid.premise-mismatch")])


def limits():
    L = cc.II_LIMITS
    hi = q.direct_claim([x, y], [y], [x + y ** 9, y], "degree-nine")
    r = cc.ParentRegistry(); cc.check_claim(hi, None, r)
    W = compose([x, y], [x + y ** 9, y], [x + y ** 9, y])
    v, d = cc.check_claim(composition_claim(hi, hi, q.proposition([x, y], [y], W)), None, r)
    record("limits", "two maps of degree nine: the composite's degree bound is beyond the limit", v == "INCONCLUSIVE" and d.startswith("resource.composition-degree"), f"{v} {d[:50]}")
    lo = q.direct_claim([x, y], [y], [x + y ** 8, y], "degree-eight"); cc.check_claim(lo, None, r)
    W = compose([x, y], [x + y ** 8, y], [x + y ** 8, y])
    v, d = cc.check_claim(composition_claim(lo, lo, q.proposition([x, y], [y], W)), None, r)
    record("limits", "two maps of degree eight: at the limit, accepted", v == "ACCEPTED", f"{v} {d[:50]}")
    # coefficient growth along a chain of linear maps: degree stays one, lengths grow
    big = (1 << 1500) + 1
    scale = [R(big) * x, y / R(big)]
    ds = q.direct_claim([x, y], [x * y], scale, "scale"); r = cc.ParentRegistry(); cc.check_claim(ds, None, r)
    prev, Wk, seen = ds, scale, []
    for k in range(2, 8):
        Wk = compose([x, y], Wk, scale)
        try:
            link = composition_claim(prev, ds, q.proposition([x, y], [x * y], Wk), f"scale^{k}")
        except ValueError:
            seen.append("oracle-cannot-state"); break
        v, d = cc.check_claim(link, None, r); seen.append(v + " " + ("" if v == "ACCEPTED" else d.split(":")[0]))
        if v != "ACCEPTED":
            break
        prev = link
    record("limits", "chain of linear maps stops on coefficient length, not on degree",
           seen[0].startswith("ACCEPTED") and seen[-1] in ("INCONCLUSIVE resource.input-coefficient-bits", "oracle-cannot-state"), "; ".join(seen))
    # the record of a document
    xs, G, T, U = PAIRS["two rotations"]
    dT, dU = q.direct_claim(xs, G, T, "first"), q.direct_claim(xs, G, U, "second")
    c = composition_claim(dT, dU, q.proposition(xs, G, compose(xs, T, U)))
    saved = L["registry-residence"]
    try:
        L["registry-residence"] = 100
        r = cc.ParentRegistry()
        v1, _ = cc.check_claim(dT, None, r); v2, _ = cc.check_claim(dU, None, r); v3, d3 = cc.check_claim(c, None, r)
        record("limits", "a true premise that cannot be held stays accepted and makes its composition inconclusive",
               (v1, v2, v3) == ("ACCEPTED", "ACCEPTED", "INCONCLUSIVE") and d3.startswith("dependency.inconclusive"), f"{v1}; {v2}; {v3} {d3[:40]}")
    finally:
        L["registry-residence"] = saved
    r = cc.ParentRegistry(); cc.check_claim(dT, None, r); cc.check_claim(dU, None, r); held = r.residence
    r.begin_document()
    record("limits", "the record of concrete propositions is released at the end of a document", held > 0 and r.residence == 0 and not r.propositions, f"{held} -> {r.residence}")
    doc = cc.DocumentBudget(); r = cc.ParentRegistry()
    cc.check_claim(dT, doc, r); cc.check_claim(dU, doc, r); before = doc.work
    v, d = cc.check_claim(c, doc, r)
    record("limits", "a composition charges its document's aggregate work", v == "ACCEPTED" and doc.work > before, f"{before} -> {doc.work}")
    doc = cc.DocumentBudget(); r = cc.ParentRegistry(); cc.check_claim(dT, None, r); cc.check_claim(dU, None, r)
    doc.work = cc.DOCUMENT_LIMITS["document-work"]
    v, d = cc.check_claim(c, doc, r)
    record("limits", "exhausted document budget makes a true composition inconclusive", v == "INCONCLUSIVE" and d.startswith("resource.document-work"), f"{v} {d[:40]}")
    def once():
        r = cc.ParentRegistry(); cc.check_claim(dT, None, r); cc.check_claim(dU, None, r)
        return cc.check_claim(c, None, r)[1]
    a1, a2 = once(), once()
    record("limits", "composition work count is deterministic", a1 == a2 and "work=" in a1, a1[-55:])
    # composition does not expand the observable: its work does not grow with the degree of g
    works = []
    for k in (1, 8):
        g = sp.expand(r2 ** k)
        a, b = q.direct_claim(xs, [g], T, "a"), q.direct_claim(xs, [g], U, "b")
        W = compose(xs, T, U)
        cK = composition_claim(a, b, q.proposition(xs, [g], W))
        dK = q.direct_claim(xs, [g], W, "direct")
        r = cc.ParentRegistry(); cc.check_claim(a, None, r); cc.check_claim(b, None, r)
        wc = int(cc.check_claim(cK, None, r)[1].split("work=")[1].split()[0]); wd = int(cc.check_claim(dK)[1].split("work=")[1].split()[0])
        works.append((wc, wd))
    record("limits", "work of a composition grows far less with the observable's degree than a direct claim's",
           works[1][1] / works[0][1] > 10 * works[1][0] / works[0][0], f"composition {works[0][0]} -> {works[1][0]}; direct {works[0][1]} -> {works[1][1]}")


def subject_cli():
    xs, G, T, U = PAIRS["two rotations"]
    dT, dU = q.direct_claim(xs, G, T, "first"), q.direct_claim(xs, G, U, "second")
    W = compose(xs, T, U)
    c = composition_claim(dT, dU, q.proposition(xs, G, W))
    dW = q.direct_claim(xs, G, W, "composite-direct")
    sid = psubject(dW)
    rc, out = run_cli([[dT, dU, c]], "--expect-subject", sid)
    record("subject", "composition admitted under the subject of the direct claim; premises admitted as dependencies",
           rc == 0 and out.count("  DEPENDENCY") == 2 and out.count("  ACCEPTED") == 1, f"rc={rc}")
    rc, out = run_cli([[dT, dU, c, dW]], "--expect-subject", sid)
    record("subject", "composed and direct evidence of one subject admitted together", rc == 0 and out.count("  ACCEPTED") == 2, f"rc={rc}")
    rc, out = run_cli([[dT, dU]], "--expect-subject", sid)
    record("subject", "premises alone establish nothing", rc == 1 and out.count("subject.mismatch") == 2 and "subject.unestablished" in out, f"rc={rc}")
    extra = q.direct_claim(xs, G, [x, -y], "unrelated")
    rc, out = run_cli([[dT, dU, extra, c]], "--expect-subject", sid)
    record("subject", "an unrelated accepted concrete claim fails the run", rc == 1 and out.count("subject.mismatch") == 1 and "label='unrelated'" in out.split("subject.mismatch")[0].splitlines()[-1], f"rc={rc}")
    W2 = compose(xs, U, T)
    other = composition_claim(dT, dU, q.proposition(xs, [G[0]], compose(xs, T, U)), "same")
    U2 = [x, -y]
    dU2 = q.direct_claim(xs, G, U2, "reflection")
    unexpected = composition_claim(dT, dU2, q.proposition(xs, G, compose(xs, T, U2)), "unexpected")
    rc, out = run_cli([[dT, dU2, unexpected]])
    record("subject", "another composition is accepted as mathematics", rc == 0, f"rc={rc}")
    rc, out = run_cli([[dT, dU2, unexpected]], "--expect-subject", sid)
    record("subject", "valid but unexpected composed subject: not admitted, and neither are its premises",
           rc == 1 and out.count("subject.mismatch") == 3 and "subject.unestablished" in out, f"rc={rc}")
    rc, out = run_cli([[dT, dU, dU2, c, unexpected]], "--expect-subject", sid)
    record("subject", "expected composition beside an unexpected one sharing a premise: not admitted", rc == 1 and "subject.mismatch" in out and "subject.unestablished" not in out, f"rc={rc}")
    # nesting: dependencies of dependencies are admitted; nothing else is
    W3 = compose(xs, W, T)
    c2 = composition_claim(c, dT, q.proposition(xs, G, W3), "nested")
    sid3 = psubject(c2)
    rc, out = run_cli([[dT, dU, c, c2]], "--expect-subject", sid3)
    record("subject", "nested composition: premises of a premise are admitted as dependencies", rc == 0 and out.count("  DEPENDENCY") == 3, f"rc={rc}")
    rc, out = run_cli([[dT, dU, c, c2]], "--expect-subject", sid)
    record("subject", "the inner composition expected: the outer one is unrelated and fails the run", rc == 1 and out.count("subject.mismatch") == 1, f"rc={rc}")
    args, parent = family()
    A = [R(3, 5), R(4, 5)]
    kA = q.compact_claim(parent, A, "A-compact")
    cmix = composition_claim(kA, dU, q.proposition(xs, G, W), "mixed", first_subject=psubject(dT))
    rc, out = run_cli([[parent, kA, dU, cmix]], "--expect-subject", sid)
    record("subject", "composition on a compact premise: the parent is admitted through two levels of dependency", rc == 0 and out.count("  DEPENDENCY") == 3, f"rc={rc}")
    rc, out = run_cli([[kA, dU, cmix]], "--expect-subject", sid)
    record("subject", "the same without the parent: nothing admitted", rc == 1 and "dependency.missing" in out and "subject.unestablished" in out, f"rc={rc}")
    bad = composition_claim(dT, dU, q.proposition(xs, G, [W[0] + y, W[1]]), "bad")
    rc, out = run_cli([[dT, dU, bad]], "--expect-subject", psubject(bad))
    record("subject", "a rejected composition about the expected subject: not admitted", rc == 1 and "invalid.composite-mismatch" in out and "subject.unestablished" in out, f"rc={rc}")


def accounting():
    """--report-work: what a refused or stopped claim consumed is counted and reported."""
    xs, G, T, U = PAIRS["two shears of degree three"]
    dT, dU = q.direct_claim(xs, G, T, "first"), q.direct_claim(xs, G, U, "second")
    good = composition_claim(dT, dU, q.proposition(xs, G, compose(xs, T, U)))
    false = composition_claim(dT, dU, q.proposition(xs, G, xs), "false-composite")
    hi = q.direct_claim([x, y], [y], [x + y ** 9, y], "degree-nine")
    stopped = composition_claim(hi, hi, q.proposition([x, y], [y], [x + 2 * y ** 9, y]), "stopped")

    def works(out):
        claim = [int(l.split()[1].split("=")[1]) for l in out.splitlines() if l.startswith("    WORK ")]
        total = [dict(w.split("=") for w in l.split()[1:]) for l in out.splitlines() if l.startswith("  WORK ")]
        return claim, [{k: int(v) for k, v in t.items()} for t in total]
    rc, out = run_cli([[dT, dU, good]], "--report-work")
    claim, total = works(out)
    stated = [int(l.split("work=")[1].split()[0]) for l in out.splitlines() if "  ACCEPTED" in l]
    record("accounting", "work reported for an accepted claim is the work its verdict line states", rc == 0 and claim == stated and len(claim) == 3, str(claim))
    record("accounting", "document work is the sum over its claims", len(total) == 1 and total[0]["document_work"] == sum(claim), str(total))
    record("accounting", "record and claim residence are reported", total[0]["largest_record_residence"] > 0 and total[0]["largest_claim_residence"] > 0, str(total))
    rc, out = run_cli([[dT, dU, false]], "--report-work")
    claim, total = works(out)
    record("accounting", "a rejected composition reports the work spent before its rejection", rc == 1 and "invalid.composite-mismatch" in out and claim[2] > 0
           and total[0]["document_work"] == sum(claim), str(claim))
    rc, out = run_cli([[hi, stopped]], "--report-work")
    claim, total = works(out)
    record("accounting", "a stopped composition reports the work spent before it stopped", rc == 3 and "resource.composition-degree" in out and claim[1] > 0
           and total[0]["document_work"] == sum(claim), str(claim))
    rc, out = run_cli([[dT, false], [dT, dU, good]], "--report-work")
    claim, total = works(out)
    record("accounting", "each document reports its own totals", len(total) == 2 and total[0]["document_work"] == sum(claim[:2]) and total[1]["document_work"] == sum(claim[2:]), str(total))
    rc, out = run_cli([[dT, dU, false]])
    record("accounting", "without the option no work line is printed", "WORK" not in out)
    doc = cc.DocumentBudget(); r = cc.ParentRegistry(); r.begin_document()
    for claim_ in (dT, dU):
        cc.check_claim(claim_, doc, r)
    before = doc.work
    v, d = cc.check_claim(false, doc, r)
    record("accounting", "a rejected claim's work is charged to the aggregate budget of its document", v == "REJECTED" and doc.work > before, f"{before} -> {doc.work}")
    doc.work = cc.DOCUMENT_LIMITS["document-work"] - 1
    v, d = cc.check_claim(false, doc, r)
    record("accounting", "a false claim cannot be rejected past an exhausted document budget: it is inconclusive", v == "INCONCLUSIVE" and d.startswith("resource.document-work"), f"{v} {d[:40]}")


def status():
    xs, G, T, U = PAIRS["two rotations"]
    dT, dU = q.direct_claim(xs, G, T, "first"), q.direct_claim(xs, G, U, "second")
    c = composition_claim(dT, dU, q.proposition(xs, G, compose(xs, T, U)))
    stopped = q.direct_claim(xs, [x ** 9], [x ** 8, y], "stopped")
    for name, docs, want in (("premises and composition accepted", [[dT, dU, c]], 0), ("missing premise", [[dT, c]], 1),
                             ("composition on a stopped premise", [[dT, stopped, composition_claim(dT, stopped, q.proposition(xs, G, T))]], 3)):
        rc, out = run_cli(docs)
        record("status", f"exit status: {name}", rc == want, f"rc={rc}")


def producer(doc, log):
    claims = json.loads(Path(doc).read_text(encoding="utf-8"))["claims"]
    r = cc.ParentRegistry()
    verdicts = [cc.check_claim(c, None, r)[0] for c in claims]
    kinds = [c["kind"] for c in claims]
    record("producer", "every produced claim accepted in document order", claims and all(v == "ACCEPTED" for v in verdicts),
           f"{len(claims)} claims, {kinds.count(KIND)} compositions")
    comps = [c for c in claims if c["kind"] == KIND]
    record("producer", "a nested composition was produced", any(e["witness"]["first"]["evidence"] in {c["id"] for c in comps} or e["witness"]["second"]["evidence"] in {c["id"] for c in comps} for e in comps))
    record("producer", "a composition on a compact premise was produced", any(c["kind"].endswith("_compact_instance") and any(c["id"] in (e["witness"]["first"]["evidence"], e["witness"]["second"]["evidence"]) for e in comps) for c in claims))
    printed = [line.split()[1:] for line in Path(log).read_text().splitlines() if line.startswith("SUBJECT ")]
    mine = {c["label"]: (r.derived_subjects[c["id"]] if c["kind"].endswith("_compact_instance") else psubject(c)) for c in claims if c["kind"] != "parametric_map_invariance"}
    record("producer", "producer subject identifiers equal independent ones", printed and all(mine.get(k) == v for k, v in printed), f"{len(printed)} identifiers")
    directs = {psubject(c) for c in claims if c["kind"] == "polynomial_map_invariance"}
    record("producer", "a composition and a direct claim of one subject were both produced", any(psubject(c) in directs for c in comps))
    xs, G, T, U = PAIRS["two rotations"]
    dT, dU = q.direct_claim(xs, G, T, "A-direct"), q.direct_claim(xs, G, U, "B-direct")
    theirs = next((c for c in claims if c["label"] == "B-after-A"), None)
    record("producer", "producer and oracle encodings of one composition are byte-identical",
           theirs is not None and canon(theirs) == canon(composition_claim(dT, dU, q.proposition(xs, G, compose(xs, T, U)), "B-after-A")))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--producer-doc"); ap.add_argument("--producer-log"); ap.add_argument("--emit-corpus")
    a = ap.parse_args()
    corpus(); premises(); dependency(); shape(); limits(); accounting(); subject_cli(); status()
    if a.producer_doc:
        producer(a.producer_doc, a.producer_log)
    if a.emit_corpus and not FAILS:
        Path(a.emit_corpus).write_text(json.dumps(
            {"schema": "eshkol.parametric_map_invariance.corpus.v1", "oracle": f"sympy {sp.__version__}", "cases": CASES},
            separators=(",", ":")) + "\n")
    print(f"cases: {COUNT[0]}, failed: {len(FAILS)}")
    for f in FAILS:
        print("  FAILED", f)
    print("RESULT: ALL PASS" if not FAILS else "RESULT: FAILED")
    return 0 if not FAILS else 1


if __name__ == "__main__":
    sys.exit(main())
