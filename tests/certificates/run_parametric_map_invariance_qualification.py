#!/usr/bin/env python3
"""Qualification of the kinds parametric_map_invariance and polynomial_map_invariance_instance.

  run_parametric_map_invariance_qualification.py [--producer-doc DOC --producer-log LOG] [--emit-corpus FILE]

The oracle is sympy (pinned: tests/certificates/requirements-qualification.txt).
It decides every parametric identity by expansion and builds every expected
instance by its own substitution; it shares no code with the checker. Exit
status 77 (skipped) where the pinned sympy is absent. A scenario is a sequence
of claims checked in order in one run, with the verdict expected of each.
Sections:
  corpus      parents decided by the oracle, each with instances and their mutations
  dependency  absent, rejected, stopped, mismatched, duplicated and reordered parents
  compact     compact instances: derived subject, dependency outcomes, encodings, expansion limits
  scope       parents are dependencies within one document only (ADR-0071)
  shape       encodings and fragments the checker must refuse
  limits      stated limits, including the registry of a run
  subject     one subject by two routes; expected-subject admission through the command line
  status      process exit status
  producer    claims written by lib/core/parametric_map_invariance.esk
Prints "RESULT: ALL PASS" iff every case met its expectation.
"""
import argparse, copy, hashlib, json, random, subprocess, sys, tempfile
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

FAILS, COUNT, CASES = [], [0], []
TRUE = {"t": "bool", "v": True}


def record(section, name, ok, note=""):
    COUNT[0] += 1
    print(f"{'ok  ' if ok else 'FAIL'} {section:10} {name}{(' :: ' + note) if note else ''}")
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


def enc_rat(c):
    c = sp.Rational(c)
    c = Fraction(int(c.p), int(c.q))
    return {"t": "z", "v": str(c.numerator)} if c.denominator == 1 else {"t": "q", "n": str(c.numerator), "d": str(c.denominator)}


def enc_poly(expr, syms):
    expr = sp.expand(sp.sympify(expr))
    if expr == 0:
        return []
    terms = sp.Poly(expr, *syms, domain="QQ").terms()
    return [{"e": list(map(int, e)), "c": enc_rat(c)} for e, c in sorted(terms, key=lambda t: t[0], reverse=True)]


def subject_of(kind, inputs):
    return "sha256:" + hashlib.sha256(("eshkol.certificate.subject.v1:" + canon({"kind": kind, "inputs": inputs})).encode()).hexdigest()


# ---- claims ----------------------------------------------------------------
def parent_claim(params, xs, H, G, T, M, label="parent"):
    syms = list(params) + list(xs)
    return seal({"kind": "parametric_map_invariance", "label": label,
                 "inputs": {"schema": "parametric_map_invariance.v1",
                            "ring": {"coefficients": "Q", "parameters": [str(s) for s in params], "variables": [str(s) for s in xs]},
                            "assumptions": [enc_poly(h, syms) for h in H],
                            "observables": [enc_poly(g, syms) for g in G],
                            "map": [enc_poly(t, syms) for t in T]},
                 "output": TRUE, "witness": {"cofactors": [[enc_poly(c, syms) for c in row] for row in M]}, "premises": []})


def proposition(xs, G, T):
    return {"schema": "polynomial_map_invariance.v1", "ring": {"coefficients": "Q", "variables": [str(s) for s in xs]},
            "observables": [enc_poly(g, xs) for g in G], "map": [enc_poly(t, xs) for t in T]}


def direct_claim(xs, G, T, label="direct"):
    return seal({"kind": "polynomial_map_invariance", "label": label, "inputs": proposition(xs, G, T),
                 "output": TRUE, "witness": {}, "premises": []})


def instance_claim(parent, prop, values, label="instance", parent_subject=None, parent_schema="parametric_map_invariance.v1", raw_values=None):
    return seal({"kind": "polynomial_map_invariance_instance", "label": label,
                 "inputs": {"schema": "polynomial_map_invariance_instance.v1", "proposition": prop},
                 "output": TRUE,
                 "witness": {"parent": {"evidence": parent["id"],
                                        "subject": parent_subject or subject_of(parent["kind"], parent["inputs"]),
                                        "schema": parent_schema},
                             "substitution": raw_values if raw_values is not None else [enc_rat(v) for v in values]},
                 "premises": []})


def compact_claim(parent, values, label="compact", parent_subject=None, parent_schema="parametric_map_invariance.v1", raw_values=None):
    return seal({"kind": "polynomial_map_invariance_compact_instance", "label": label,
                 "inputs": {"schema": "polynomial_map_invariance_compact_instance.v1"},
                 "output": TRUE,
                 "witness": {"parent": {"evidence": parent["id"],
                                        "subject": parent_subject or subject_of(parent["kind"], parent["inputs"]),
                                        "schema": parent_schema},
                             "substitution": raw_values if raw_values is not None else [enc_rat(v) for v in values]},
                 "premises": []})


def derived_subject(claim, *parents):
    """(verdict, subject the checker derived for a compact instance) in a run holding the given parents."""
    r = registry_with(*parents)
    v, d = cc.check_claim(claim, None, r)
    return v, (d.split("subject=")[1].split()[0] if v == "ACCEPTED" else d.split(":")[0])


def oracle_parent(params, xs, H, G, T, M):
    sub = dict(zip(xs, T))
    return all(sp.expand(sp.sympify(g).subs(sub, simultaneous=True) - g - sum(M[i][k] * H[k] for k in range(len(H)))) == 0
               for i, g in enumerate(G))


def instantiate(params, xs, G, T, values):
    """The oracle's own instantiation: (observables, map) over the variables."""
    at = dict(zip(params, values))
    return list(G), [sp.expand(sp.sympify(t).subs(at)) for t in T]


def scenario(section, name, steps):
    """steps: [(claim, verdict, identifier)], checked in order with one registry and one document budget."""
    if section in ("corpus", "dependency", "compact", "shape"):
        CASES.append({"section": section, "name": name,
                      "steps": [{"claim": c, "verdict": v, "identifier": i} for c, v, i in steps]})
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


# ---- families --------------------------------------------------------------
def gauge(R):
    a = sp.symbols(f"a0:{R}"); b = sp.symbols(f"b0:{R}")
    q = [[sp.Symbol(f"q{i}{r}") for r in range(R)] for i in range(2)]
    k = [[sp.Symbol(f"k{j}{r}") for r in range(R)] for j in range(2)]
    xs = [q[i][r] for i in range(2) for r in range(R)] + [k[j][r] for j in range(2) for r in range(R)]
    H = [a[r] * b[r] - 1 for r in range(R)]
    G = [sum(q[i][r] * k[j][r] for r in range(R)) for i in range(2) for j in range(2)]
    T = [a[r] * q[i][r] for i in range(2) for r in range(R)] + [b[r] * k[j][r] for j in range(2) for r in range(R)]
    M = [[q[i][r] * k[j][r] for r in range(R)] for i in range(2) for j in range(2)]
    return list(a) + list(b), xs, H, G, T, M


def families(rng):
    x, y, z, c, s, t, a, b = sp.symbols("x y z c s t a b")
    out = {}
    out["gauge-2"] = gauge(2) + ([sp.Rational(1, 3), sp.Rational(16, 3), 3, sp.Rational(3, 16)], [sp.Rational(1, 3), sp.Rational(16, 3), 3, sp.Rational(1, 5)])
    r2 = x ** 2 + y ** 2
    out["rotation"] = ([c, s], [x, y], [c ** 2 + s ** 2 - 1], [r2], [c * x - s * y, s * x + c * y], [[r2]],
                       [sp.Rational(3, 5), sp.Rational(4, 5)], [sp.Rational(3, 5), sp.Rational(3, 5)])
    out["rotation-squared-radius-squared"] = ([c, s], [x, y], [c ** 2 + s ** 2 - 1], [sp.expand(r2 ** 2)], [c * x - s * y, s * x + c * y],
                                              [[sp.expand(r2 ** 2 * (c ** 2 + s ** 2 + 1))]],
                                              [sp.Rational(-5, 13), sp.Rational(12, 13)], [sp.Rational(5, 13), sp.Rational(11, 13)])
    out["shear-unconditional"] = ([t], [x, y], [], [y, y ** 3 - 2 * y], [x + t * y ** 2, y], [[], []], [sp.Rational(7, 2)], None)
    out["no-parameters"] = ([], [x, y], [], [x + y, x * y], [y, x], [[], []], [], None)
    out["two-assumptions"] = ([a, b, c], [x, y, z], [a * b - 1, c - 1], [x * y * z], [a * x, b * y, c * z], [[c * x * y * z, x * y * z]],
                              [sp.Rational(2, 3), sp.Rational(3, 2), 1], [sp.Rational(2, 3), sp.Rational(3, 2), 2])
    out["scaling-with-unused-parameter"] = ([a, b, t], [x, y], [a * b - 1], [x * y], [a * x, b * y], [[x * y]],
                                            [5, sp.Rational(1, 5), sp.Rational(-9, 11)], [5, sp.Rational(1, 6), 0])
    return out


def corpus():
    rng = random.Random(20261209)
    seen = set()
    for name, (params, xs, H, G, T, M, good, bad) in families(rng).items():
        truth = oracle_parent(params, xs, H, G, T, M)
        seen.add(truth)
        parent = parent_claim(params, xs, H, G, T, M, name)
        pv = "ACCEPTED" if truth else "REJECTED"
        scenario("corpus", f"{name}: parent", [(parent, pv, "" if truth else "invalid.identity-remainder")])
        # parent mutations, each decided by the oracle
        x0 = xs[0]
        mutants = {"map-coefficient": (H, G, [T[0] + sp.Rational(1, 89) * xs[-1]] + T[1:], M),
                   "observable-shifted": (H, [G[0] + x0] + G[1:], T, M)}
        if H:
            mutants["cofactor-altered"] = (H, G, T, [[M[0][0] + x0] + M[0][1:]] + M[1:])
            mutants["assumption-sign"] = ([H[0] + 2] + H[1:], G, T, M)
            mutants["cofactor-zeroed"] = (H, G, T, [[0 for _ in row] for row in M])
        for tag, (H2, G2, T2, M2) in mutants.items():
            truth2 = oracle_parent(params, xs, H2, G2, T2, M2)
            seen.add(truth2)
            scenario("corpus", f"{name}: parent {tag}",
                     [(parent_claim(params, xs, H2, G2, T2, M2, tag), "ACCEPTED" if truth2 else "REJECTED", "" if truth2 else "invalid.identity-remainder")])
        if not truth:
            continue
        # the valid instance, built by the oracle's substitution, and the direct claim about the same proposition
        Gi, Ti = instantiate(params, xs, G, T, good)
        prop = proposition(xs, Gi, Ti)
        inst = instance_claim(parent, prop, good)
        direct = direct_claim(xs, Gi, Ti)
        scenario("corpus", f"{name}: instance", [(parent, "ACCEPTED", ""), (inst, "ACCEPTED", ""), (direct, "ACCEPTED", "")])
        record("corpus", f"{name}: instance and direct claim have one subject and two evidence ids",
               subject_of("polynomial_map_invariance", prop) == subject_of(direct["kind"], direct["inputs"]) and inst["id"] != direct["id"]
               and f"subject={subject_of('polynomial_map_invariance', prop)} " in cc.check_claim(inst, None, registry_with(parent))[1])
        # compact evidence: no proposition is stated; the subject the checker derives is that of the oracle's instantiation
        compact = compact_claim(parent, good)
        scenario("corpus", f"{name}: compact instance", [(parent, "ACCEPTED", ""), (compact, "ACCEPTED", "")])
        record("corpus", f"{name}: direct, expanded and compact evidence have one subject and three evidence ids",
               derived_subject(compact, parent) == ("ACCEPTED", subject_of(direct["kind"], direct["inputs"]))
               and len({compact["id"], inst["id"], direct["id"]}) == 3)
        if bad is not None:
            scenario("corpus", f"{name}: compact instance at a substitution violating an assumption",
                     [(parent, "ACCEPTED", ""), (compact_claim(parent, bad), "REJECTED", "invalid.assumption-undischarged")])
        if params:
            scenario("corpus", f"{name}: compact instance one value short",
                     [(parent, "ACCEPTED", ""), (compact_claim(parent, good[:-1]), "REJECTED", "invalid.substitution")])
        if bad is not None:   # values at which an assumption fails; the proposition is the oracle's instantiation there
            Gb, Tb = instantiate(params, xs, G, T, bad)
            scenario("corpus", f"{name}: substitution violating an assumption",
                     [(parent, "ACCEPTED", ""), (instance_claim(parent, proposition(xs, Gb, Tb), bad), "REJECTED", "invalid.assumption-undischarged")])
            scenario("corpus", f"{name}: violating substitution, proposition of the valid one",
                     [(parent, "ACCEPTED", ""), (instance_claim(parent, prop, bad), "REJECTED", "invalid.assumption-undischarged")])
        if params:
            scenario("corpus", f"{name}: substitution one value short",
                     [(parent, "ACCEPTED", ""), (instance_claim(parent, prop, good[:-1]), "REJECTED", "invalid.substitution")])
            scenario("corpus", f"{name}: substitution one value long",
                     [(parent, "ACCEPTED", ""), (instance_claim(parent, prop, good + [1]), "REJECTED", "invalid.substitution")])
        scenario("corpus", f"{name}: map of the proposition altered in one coefficient",
                 [(parent, "ACCEPTED", ""), (instance_claim(parent, proposition(xs, Gi, [Ti[0] + xs[-1]] + Ti[1:]), good), "REJECTED", "invalid.instantiation-mismatch")])
        scenario("corpus", f"{name}: observable of the proposition replaced by another invariant",
                 [(parent, "ACCEPTED", ""), (instance_claim(parent, proposition(xs, [sp.expand(Gi[0] ** 2)] + Gi[1:], Ti), good), "REJECTED", "invalid.instantiation-mismatch")])
        scenario("corpus", f"{name}: observable dropped from the proposition",
                 [(parent, "ACCEPTED", ""), (instance_claim(parent, proposition(xs, Gi + [Gi[0]], Ti), good), "REJECTED", "invalid.instantiation-mismatch")])
        scenario("corpus", f"{name}: identity map as proposition, true and not the instance",
                 [(parent, "ACCEPTED", ""), (instance_claim(parent, proposition(xs, Gi, xs), good),
                                             "REJECTED" if [sp.expand(t) for t in Ti] != list(xs) else "ACCEPTED", "")])
    record("corpus", "both verdicts occur among oracle-decided parents", seen == {True, False})


def registry_with(*parents):
    r = cc.ParentRegistry()
    for p in parents:
        cc.check_claim(p, None, r)
    return r


def base():
    x, y, c, s = sp.symbols("x y c s")
    r2 = x ** 2 + y ** 2
    args = ([c, s], [x, y], [c ** 2 + s ** 2 - 1], [r2], [c * x - s * y, s * x + c * y])
    parent = parent_claim(*args, [[r2]], "rotation")
    values = [sp.Rational(3, 5), sp.Rational(4, 5)]
    Gi, Ti = instantiate(args[0], args[1], args[3], args[4], values)
    prop = proposition([x, y], Gi, Ti)
    return args, parent, values, prop, (x, y, c, s, r2)


# ---- dependency ------------------------------------------------------------
def dependency():
    args, parent, values, prop, (x, y, c, s, r2) = base()
    inst = instance_claim(parent, prop, values)
    scenario("dependency", "identifier without the parent", [(inst, "REJECTED", "dependency.missing")])
    scenario("dependency", "instance before its parent", [(inst, "REJECTED", "dependency.missing"), (parent, "ACCEPTED", ""), (inst, "ACCEPTED", "")])
    false_parent = parent_claim(*args, [[r2 + x]], "rotation")
    scenario("dependency", "parent with a false identity",
             [(false_parent, "REJECTED", "invalid.identity-remainder"), (instance_claim(false_parent, prop, values), "REJECTED", "dependency.rejected")])
    no_assumption = parent_claim(args[0], args[1], [], args[3], args[4], [[]], "rotation")
    scenario("dependency", "parent sealed without its assumption",
             [(no_assumption, "REJECTED", "invalid.identity-remainder"), (instance_claim(no_assumption, prop, values), "REJECTED", "dependency.rejected")])
    edited = copy.deepcopy(parent); edited["inputs"]["assumptions"] = [[]]
    scenario("dependency", "parent edited without resealing, presented alone",
             [(edited, "REJECTED", ""), (inst, "REJECTED", "dependency.rejected")])
    scenario("dependency", "forgery under the parent's id before the genuine parent",
             [(edited, "REJECTED", ""), (parent, "ACCEPTED", ""), (inst, "ACCEPTED", "")])
    scenario("dependency", "forgery under the parent's id after the genuine parent",
             [(parent, "ACCEPTED", ""), (edited, "REJECTED", ""), (inst, "ACCEPTED", "")])
    revised = parent_claim(*args, [[r2]], "rotation-revised")
    scenario("dependency", "stale reference: only a revised parent is supplied", [(revised, "ACCEPTED", ""), (inst, "REJECTED", "dependency.missing")])
    scenario("dependency", "two parents of one subject: either is a valid reference",
             [(parent, "ACCEPTED", ""), (revised, "ACCEPTED", ""), (inst, "ACCEPTED", ""), (instance_claim(revised, prop, values), "ACCEPTED", "")])
    record("dependency", "two parents of one subject have two evidence ids",
           parent["id"] != revised["id"] and subject_of(parent["kind"], parent["inputs"]) == subject_of(revised["kind"], revised["inputs"]))
    scenario("dependency", "duplicate parent", [(parent, "ACCEPTED", ""), (parent, "ACCEPTED", ""), (inst, "ACCEPTED", "")])
    r = registry_with(parent, parent)
    record("dependency", "a duplicate parent is one registry entry", len(r.entries) == 1)
    other = parent_claim([c, s], [x, y], [c * s - 1], [x * y], [c * x, s * y], [[x * y]], "scaling")
    scenario("dependency", "named parent subject is that of another accepted parent",
             [(parent, "ACCEPTED", ""), (other, "ACCEPTED", ""),
              (instance_claim(parent, prop, values, parent_subject=subject_of(other["kind"], other["inputs"])), "REJECTED", "dependency.subject-mismatch")])
    scenario("dependency", "reference to another accepted parent than the one instantiated",
             [(parent, "ACCEPTED", ""), (other, "ACCEPTED", ""), (instance_claim(other, prop, values), "REJECTED", "")])
    scenario("dependency", "parent of an unknown schema version",
             [(parent, "ACCEPTED", ""), (instance_claim(parent, prop, values, parent_schema="parametric_map_invariance.v2"), "REJECTED", "unsupported.parent-schema")])
    direct = direct_claim([x, y], [r2], [sp.Rational(3, 5) * x - sp.Rational(4, 5) * y, sp.Rational(4, 5) * x + sp.Rational(3, 5) * y])
    scenario("dependency", "accepted claim of another kind named as parent",
             [(direct, "ACCEPTED", ""), (instance_claim(direct, prop, values), "REJECTED", "dependency.missing")])
    scenario("dependency", "instance named as parent",
             [(parent, "ACCEPTED", ""), (inst, "ACCEPTED", ""), (instance_claim(inst, prop, values), "REJECTED", "dependency.missing")])
    # a parent whose check stops at a limit: its instances are inconclusive, never rejected and never accepted
    stopped = parent_claim([c], [x, y], [], [x ** 9], [c * x ** 8, y], [[]], "stopped")
    scenario("dependency", "parent stopped at a per-claim limit",
             [(stopped, "INCONCLUSIVE", "resource.composition-degree"), (instance_claim(stopped, prop, values), "INCONCLUSIVE", "dependency.inconclusive")])
    doc = cc.DocumentBudget(); doc.work = cc.DOCUMENT_LIMITS["document-work"]
    r = cc.ParentRegistry()
    v1, d1 = cc.check_claim(parent, doc, r)
    v2, d2 = cc.check_claim(inst, None, r)
    record("dependency", "true parent stopped by its document's aggregate work makes its instance inconclusive",
           v1 == "INCONCLUSIVE" and d1.startswith("resource.document-work") and v2 == "INCONCLUSIVE" and d2.startswith("dependency.inconclusive"), f"{v1}; {v2}")
    v3, _ = cc.check_claim(parent, None, r); v4, _ = cc.check_claim(inst, None, r)
    record("dependency", "the same parent checked again within limits restores admission", (v3, v4) == ("ACCEPTED", "ACCEPTED"))
    record("dependency", "without a registry no instance has a parent", cc.check_claim(inst)[1].startswith("dependency.missing"))
    record("dependency", "a registry is not shared between runs", cc.check_claim(inst, None, cc.ParentRegistry())[0] == "REJECTED")


# ---- compact instances -----------------------------------------------------
def compact():
    args, parent, values, prop, (x, y, c, s, r2) = base()
    cmp_ = compact_claim(parent, values)
    inst = instance_claim(parent, prop, values)
    rot = [sp.Rational(3, 5) * x - sp.Rational(4, 5) * y, sp.Rational(4, 5) * x + sp.Rational(3, 5) * y]
    direct = direct_claim([x, y], [r2], rot)
    sid = subject_of(direct["kind"], direct["inputs"])
    record("compact", "derived subject equals the subject of the direct claim", derived_subject(cmp_, parent) == ("ACCEPTED", sid))
    record("compact", "a compact instance is smaller than an expanded one", len(canon(cmp_)) < len(canon(inst)), f"{len(canon(cmp_))} against {len(canon(inst))} bytes")
    # dependency outcomes are those of an expanded instance
    scenario("compact", "identifier without the parent", [(cmp_, "REJECTED", "dependency.missing")])
    scenario("compact", "compact instance before its parent", [(cmp_, "REJECTED", "dependency.missing"), (parent, "ACCEPTED", ""), (cmp_, "ACCEPTED", "")])
    no_assumption = parent_claim(args[0], args[1], [], args[3], args[4], [[]], "rotation")
    scenario("compact", "parent sealed without its assumption",
             [(no_assumption, "REJECTED", "invalid.identity-remainder"), (compact_claim(no_assumption, values), "REJECTED", "dependency.rejected")])
    revised = parent_claim(*args, [[r2]], "rotation-revised")
    scenario("compact", "stale reference: only a revised parent is supplied", [(revised, "ACCEPTED", ""), (cmp_, "REJECTED", "dependency.missing")])
    stopped = parent_claim([c], [x, y], [], [x ** 9], [c * x ** 8, y], [[]], "stopped")
    scenario("compact", "parent stopped at a limit", [(stopped, "INCONCLUSIVE", ""), (compact_claim(stopped, [1]), "INCONCLUSIVE", "dependency.inconclusive")])
    other = parent_claim([c, s], [x, y], [c * s - 1], [x * y], [c * x, s * y], [[x * y]], "scaling")
    scenario("compact", "named parent subject is that of another accepted parent",
             [(parent, "ACCEPTED", ""), (other, "ACCEPTED", ""),
              (compact_claim(parent, values, parent_subject=subject_of(other["kind"], other["inputs"])), "REJECTED", "dependency.subject-mismatch")])
    scenario("compact", "parent of an unknown schema version",
             [(parent, "ACCEPTED", ""), (compact_claim(parent, values, parent_schema="parametric_map_invariance.v2"), "REJECTED", "unsupported.parent-schema")])
    scenario("compact", "an instance named as parent", [(parent, "ACCEPTED", ""), (inst, "ACCEPTED", ""), (compact_claim(inst, values), "REJECTED", "dependency.missing")])
    # substituting the subject: the same parent at other values is true mathematics about another subject
    v, sub2 = derived_subject(compact_claim(parent, [sp.Rational(5, 13), sp.Rational(12, 13)]), parent)
    record("compact", "another substitution derives another subject", v == "ACCEPTED" and sub2 != sid)
    v, sub3 = derived_subject(compact_claim(parent, [sp.Rational(4, 5), sp.Rational(3, 5)]), parent)
    record("compact", "exchanged values derive another subject", v == "ACCEPTED" and sub3 not in (sid, sub2))
    v, sub4 = derived_subject(compact_claim(other, [sp.Rational(3, 5), sp.Rational(5, 3)]), parent, other)
    record("compact", "the same values under another parent derive another subject", v == "ACCEPTED" and sub4 != sid)
    # malformed encodings
    M = lambda: copy.deepcopy(cmp_)
    for name, edit, ident in (
            ("compact instance stating a proposition", lambda m: m["inputs"].update(proposition=prop), "invalid.shape"),
            ("compact instance stating a subject", lambda m: m["inputs"].update(subject=sid), "invalid.shape"),
            ("compact instance carrying a derived proposition in the witness", lambda m: m["witness"].update(proposition=prop), "invalid.shape"),
            ("compact instance carrying an assumptions-hold flag", lambda m: m["witness"].update(assumptions_hold=True), "invalid.shape"),
            ("compact instance of another schema version", lambda m: m["inputs"].update(schema="polynomial_map_invariance_compact_instance.v2"), "unsupported.schema"),
            ("compact instance with the schema of an expanded one", lambda m: m["inputs"].update(schema="polynomial_map_invariance_instance.v1"), "unsupported.schema"),
            ("compact instance output false", lambda m: m.update(output={"t": "bool", "v": False}), "invalid.output"),
            ("compact substitution value as a float", lambda m: m["witness"].update(substitution=[0.6, 0.8]), "invalid.substitution"),
            ("compact substitution value not in lowest terms", lambda m: m["witness"].update(substitution=[{"t": "q", "n": "6", "d": "10"}, enc_rat(sp.Rational(4, 5))]), "invalid.substitution"),
            ("compact substitution one value long", lambda m: m["witness"]["substitution"].append(enc_rat(1)), "invalid.substitution"),
            ("compact parent given inline", lambda m: m["witness"].update(parent=parent), "invalid.shape")):
        m = M(); edit(m)
        scenario("compact", name, [(parent, "ACCEPTED", ""), (seal(m), "REJECTED", ident)])
    m = M(); m["witness"]["substitution"][0] = enc_rat(sp.Rational(5, 13))
    scenario("compact", "compact instance edited without resealing", [(parent, "ACCEPTED", ""), (m, "REJECTED", "")])
    m = copy.deepcopy(inst); m["kind"] = "polynomial_map_invariance_compact_instance"
    scenario("compact", "an expanded instance relabelled as compact", [(parent, "ACCEPTED", ""), (seal(m), "REJECTED", "invalid.shape")])
    # resource exhaustion during expansion
    L = cc.II_LIMITS
    shear = parent_claim([c], [x, y], [], [y], [x + c ** 16 * y, y], [[]], "shear")
    r = registry_with(shear)
    v, d = cc.check_claim(compact_claim(shear, [1 << (L["intermediate-coefficient-bits"] // 16 + 1)]), None, r)
    record("compact", "power of a substituted value beyond the intermediate coefficient limit", v == "INCONCLUSIVE" and d.startswith("resource.intermediate-coefficient-bits"), f"{v} {d[:50]}")
    v, d = cc.check_claim(compact_claim(shear, [1 << (L["input-coefficient-bits"] // 16 + 1)]), None, r)
    record("compact", "derived coefficient too long to be a stated proposition", v == "INCONCLUSIVE" and d.startswith("resource.input-coefficient-bits"), f"{v} {d[:50]}")
    v, d = cc.check_claim(compact_claim(shear, [1 << 900]), None, r)     # 14,400 bits: within the intermediate limit, beyond decimal conversion
    record("compact", "derived coefficient beyond the interpreter's decimal conversion is a limit, not a malformed claim",
           v == "INCONCLUSIVE" and d.startswith("resource.input-coefficient-bits"), f"{v} {d[:50]}")
    v, d = cc.check_claim(compact_claim(shear, [1 << (L["input-coefficient-bits"] // 16 - 1)]), None, r)
    record("compact", "derived coefficient just within the limit is accepted", v == "ACCEPTED", f"{v} {d[:50]}")
    v, d = cc.check_claim(compact_claim(shear, [3]), None, r)
    record("compact", "a later compact instance of the same parent within limits is accepted", v == "ACCEPTED", v)
    doc = cc.DocumentBudget(); doc.work = cc.DOCUMENT_LIMITS["document-work"]
    v, d = cc.check_claim(cmp_, doc, registry_with(parent))
    record("compact", "exhausted document budget makes a true compact instance inconclusive", v == "INCONCLUSIVE" and d.startswith("resource.document-work"), f"{v} {d[:40]}")
    a1 = cc.check_claim(cmp_, None, registry_with(parent))[1]; a2 = cc.check_claim(cmp_, None, registry_with(parent))[1]
    record("compact", "compact work count is deterministic", a1 == a2 and "work=" in a1, a1[-55:])
    record("compact", "without a registry no compact instance has a parent", cc.check_claim(cmp_)[1].startswith("dependency.missing"))
    # admission through the command line
    rc, out = run_cli([[parent, cmp_]], "--expect-subject", sid)
    record("compact", "compact instance admitted under the subject of the direct claim", rc == 0 and "RESULT: ALL ACCEPTED" in out, f"rc={rc}")
    rc, out = run_cli([[parent, cmp_, inst, direct]], "--expect-subject", sid)
    record("compact", "direct, expanded and compact evidence of one subject admitted together", rc == 0 and out.count("  ACCEPTED") == 3 and out.count("  DEPENDENCY") == 1, f"rc={rc}")
    rc, out = run_cli([[cmp_]], "--expect-subject", sid)
    record("compact", "compact instance without its parent: not admitted", rc == 1 and "dependency.missing" in out and "subject.unestablished" in out, f"rc={rc}")
    rc, out = run_cli([[parent, compact_claim(parent, [sp.Rational(5, 13), sp.Rational(12, 13)])]], "--expect-subject", sid)
    record("compact", "valid compact instance of another subject: not admitted, and its parent is not a necessary dependency",
           rc == 1 and out.count("subject.mismatch") == 2 and "subject.unestablished" in out, f"rc={rc}")
    rc, out = run_cli([[parent, compact_claim(parent, [sp.Rational(3, 5), sp.Rational(3, 5)])]], "--expect-subject", sid)
    record("compact", "undischarged assumption: not admitted", rc == 1 and "invalid.assumption-undischarged" in out and "subject.unestablished" in out, f"rc={rc}")
    rc, out = run_cli([[parent, cmp_]], "--expect-subject", subject_of(parent["kind"], parent["inputs"]))
    record("compact", "the parent's own subject is not established by its compact instance", rc == 1 and "subject.unestablished" in out, f"rc={rc}")


# ---- document scope --------------------------------------------------------
def scope():
    args, parent, values, prop, (x, y, c, s, r2) = base()
    inst, cmp_ = instance_claim(parent, prop, values), compact_claim(parent, values)
    rot = [sp.Rational(3, 5) * x - sp.Rational(4, 5) * y, sp.Rational(4, 5) * x + sp.Rational(3, 5) * y]
    sid = subject_of("polynomial_map_invariance", prop)
    L = cc.II_LIMITS

    def documents(*docs):
        """Verdict and identifier of every claim of consecutive documents of one invocation."""
        r, got = cc.ParentRegistry(), []
        for doc in docs:
            r.begin_document()
            got.append([(lambda v, d: f"{v} {'' if v == 'ACCEPTED' else d.split(':')[0]}".strip())(*cc.check_claim(c_, None, r)) for c_ in doc])
        return got, r
    got, r = documents([parent], [inst, cmp_])
    record("scope", "a parent accepted in an earlier document is not a parent here", got == [["ACCEPTED"], ["REJECTED dependency.missing"] * 2], str(got))
    got, r = documents([inst, cmp_], [parent])
    record("scope", "a parent in a later document is not a parent", got == [["REJECTED dependency.missing"] * 2, ["ACCEPTED"]], str(got))
    got, r = documents([parent, inst], [parent, inst, cmp_], [inst])
    record("scope", "the parent repeated in each document serves that document only",
           got == [["ACCEPTED"] * 2, ["ACCEPTED"] * 3, ["REJECTED dependency.missing"]], str(got))
    # outcomes of an earlier document do not carry either way
    no_assumption = parent_claim(args[0], args[1], [], args[3], args[4], [[]], "rotation")
    bad_inst = instance_claim(no_assumption, prop, values)
    got, r = documents([no_assumption, bad_inst], [parent, inst], [bad_inst])
    record("scope", "a rejected parent of an earlier document leaves no entry", got == [["REJECTED invalid.identity-remainder", "REJECTED dependency.rejected"],
                                                                                  ["ACCEPTED"] * 2, ["REJECTED dependency.missing"]], str(got))
    r = cc.ParentRegistry(); r.begin_document()
    doc = cc.DocumentBudget(); doc.work = cc.DOCUMENT_LIMITS["document-work"]
    first = [cc.check_claim(parent, doc, r)[0], cc.check_claim(inst, None, r)[1].split(":")[0]]
    r.begin_document()
    second = [cc.check_claim(parent, None, r)[0], cc.check_claim(inst, None, r)[0]]
    record("scope", "a parent stopped in an earlier document does not make a later document inconclusive",
           first == ["INCONCLUSIVE", "dependency.inconclusive"] and second == ["ACCEPTED", "ACCEPTED"], f"{first}; {second}")
    r = cc.ParentRegistry(); r.begin_document()
    cc.check_claim(parent, None, r); held = r.residence
    r.begin_document()
    record("scope", "the record of parents is released at the end of a document", held > 0 and r.residence == 0 and not r.entries, f"{held} -> {r.residence}")
    r = cc.ParentRegistry(); r.begin_document()
    tiny = lambda k: parent_claim([c], [x, y], [], [y], [x + c * y, y], [[]], f"tiny-{k}")
    full = [cc.check_claim(tiny(k), None, r)[0] for k in range(L["registry-entries"])]
    over = cc.check_claim(tiny("over"), None, r)
    r.begin_document()
    again = cc.check_claim(tiny("next-document"), None, r)[0]
    record("scope", "the parent entry limit is per document", set(full) == {"ACCEPTED"} and over[1].startswith("resource.registry-entries") and again == "ACCEPTED",
           f"{over[0]} {over[1][:30]}; {again}")
    # the command line: several documents in one invocation
    rc, out = run_cli([[parent], [inst]])
    record("scope", "parent and instance in separate files: rejected", rc == 1 and "dependency.missing" in out, f"rc={rc}")
    rc, out = run_cli([[parent, inst], [parent, cmp_]])
    record("scope", "each file carrying its own parent: accepted", rc == 0, f"rc={rc}")
    rc, out = run_cli([[parent, inst], [parent, cmp_]], "--expect-subject", sid)
    record("scope", "each file carrying its own parent: admitted, each parent a dependency in its own file", rc == 0 and out.count("  DEPENDENCY") == 2, f"rc={rc}")
    rc, out = run_cli([[parent], [parent, inst]], "--expect-subject", sid)
    record("scope", "a file holding only the parent beside a file that needs its own copy: the lone parent is unrelated",
           rc == 1 and out.count("subject.mismatch") == 1 and "subject.unestablished" not in out, f"rc={rc}")
    other = parent_claim([c, s], [x, y], [c * s - 1], [x * y], [c * x, s * y], [[x * y]], "scaling")
    rc, out = run_cli([[other], [parent, inst]], "--expect-subject", sid)
    record("scope", "an unrelated parent in another file fails the run", rc == 1 and out.count("subject.mismatch") == 1, f"rc={rc}")
    rc, out = run_cli([[parent, parent, inst]], "--expect-subject", sid)
    record("scope", "duplicate parent in one file: admitted", rc == 0, f"rc={rc}")
    stopped = parent_claim([c], [x, y], [], [x ** 9], [c * x ** 8, y], [[]], "stopped")
    rc, out = run_cli([[stopped], [parent, inst]])
    record("scope", "a stopped parent in another file: the run is inconclusive, the instance accepted", rc == 3 and out.count("  ACCEPTED") == 2, f"rc={rc}")
    rc, out = run_cli([[stopped, instance_claim(stopped, prop, [1])], [parent, inst]], "--expect-subject", sid)
    record("scope", "an instance of a stopped parent in another file: reported inconclusive there; nothing rejected", rc == 3 and "dependency.inconclusive" in out, f"rc={rc}")


# ---- shape -----------------------------------------------------------------
def shape():
    args, parent, values, prop, (x, y, c, s, r2) = base()
    P = lambda: copy.deepcopy(parent)
    m = P(); m["inputs"]["assumptions"] = [{"relation": "positive", "polynomial": m["inputs"]["assumptions"][0]}]
    scenario("shape", "sign condition as assumption", [(seal(m), "REJECTED", "unsupported.assumption")])
    scenario("shape", "assumption involving a variable",
             [(parent_claim([c, s], [x, y], [c * x - 1], [r2], [x, y], [[0]]), "REJECTED", "unsupported.assumption")])
    scenario("shape", "observable involving a parameter",
             [(parent_claim([c, s], [x, y], [], [c * x], [x, y], [[]]), "REJECTED", "unsupported.parametric-observable")])
    m = P(); m["inputs"]["ring"]["parameters"] = ["c", "x"]
    scenario("shape", "name shared by a parameter and a variable", [(seal(m), "REJECTED", "invalid.shape")])
    m = P(); m["inputs"]["ring"] = {"coefficients": "Q", "variables": ["x", "y"], "parameters": ["c", "s"]}
    scenario("shape", "ring keys in another order", [(seal(m), "REJECTED", "invalid.shape")])
    m = P(); m["witness"] = {}
    scenario("shape", "parent without cofactors", [(seal(m), "REJECTED", "invalid.shape")])
    m = P(); m["witness"]["cofactors"] = [[]]
    scenario("shape", "cofactor row of the wrong length", [(seal(m), "REJECTED", "invalid.shape")])
    m = P(); m["inputs"]["map"][0] = {"numerator": m["inputs"]["map"][0], "denominator": [{"e": [0, 0, 0, 0], "c": {"t": "z", "v": "1"}}]}
    scenario("shape", "rational map component in a parent", [(seal(m), "REJECTED", "unsupported.rational-map")])
    m = P(); m["inputs"]["schema"] = "parametric_map_invariance.v2"
    scenario("shape", "unknown parent schema version", [(seal(m), "REJECTED", "unsupported.schema")])
    m = P(); m["output"] = {"t": "bool", "v": False}
    scenario("shape", "parent output false", [(seal(m), "REJECTED", "invalid.output")])
    inst = instance_claim(parent, prop, values)
    I = lambda: copy.deepcopy(inst)
    for name, edit, ident in (
            ("instance carrying an instantiated parent", lambda m: m["witness"].update(instantiated=prop), "invalid.shape"),
            ("instance carrying an assumptions-hold flag", lambda m: m["witness"].update(assumptions_hold=True), "invalid.shape"),
            ("instance carrying a composition", lambda m: m["inputs"].update(composition=[]), "invalid.shape"),
            ("instance with the parent given inline", lambda m: m["witness"].update(parent=parent), "invalid.shape"),
            ("instance schema of another version", lambda m: m["inputs"].update(schema="polynomial_map_invariance_instance.v2"), "unsupported.schema"),
            ("instance output false", lambda m: m.update(output={"t": "bool", "v": False}), "invalid.output"),
            ("substitution not a list", lambda m: m["witness"].update(substitution={"c": 1}), "invalid.substitution"),
            ("substitution value as a float", lambda m: m["witness"].update(substitution=[0.6, 0.8]), "invalid.substitution"),
            ("substitution value not in lowest terms", lambda m: m["witness"].update(substitution=[{"t": "q", "n": "6", "d": "10"}, enc_rat(sp.Rational(4, 5))]), "invalid.substitution"),
            ("substitution values exchanged", lambda m: m["witness"]["substitution"].reverse(), "invalid.instantiation-mismatch"),
            ("proposition with a rational map", lambda m: m["inputs"]["proposition"]["map"].__setitem__(0, {"numerator": [], "denominator": []}), "unsupported.rational-map"),
            ("proposition of another schema", lambda m: m["inputs"]["proposition"].update(schema="ideal_invariance.v1"), "unsupported.schema")):
        m = I(); edit(m)
        scenario("shape", name, [(parent, "ACCEPTED", ""), (seal(m), "REJECTED", ident)])
    m = I(); m["witness"]["substitution"][0] = {"t": "z", "v": "1"}
    scenario("shape", "instance edited without resealing", [(parent, "ACCEPTED", ""), (m, "REJECTED", "")])
    u, v = sp.symbols("u v")
    renamed = proposition([u, v], [u ** 2 + v ** 2], [sp.Rational(3, 5) * u - sp.Rational(4, 5) * v, sp.Rational(4, 5) * u + sp.Rational(3, 5) * v])
    scenario("shape", "proposition over renamed variables", [(parent, "ACCEPTED", ""), (instance_claim(parent, renamed, values), "REJECTED", "invalid.instantiation-mismatch")])
    zero_value = instance_claim(parent_claim([c], [x, y], [], [y], [x + c * y, y], [[]], "shear"), proposition([x, y], [y], [x, y]), [0])
    scenario("shape", "a parameter value of zero is admitted",
             [(parent_claim([c], [x, y], [], [y], [x + c * y, y], [[]], "shear"), "ACCEPTED", ""), (zero_value, "ACCEPTED", "")])


# ---- limits ----------------------------------------------------------------
def limits():
    args, parent, values, prop, (x, y, c, s, r2) = base()
    L = cc.II_LIMITS
    shear = parent_claim([c], [x, y], [], [y], [x + c ** 16 * y, y], [[]], "shear")
    def shear_instance(value):
        return instance_claim(shear, proposition([x, y], [y], [x + sp.Integer(value) ** 16 * y, y]), [value])
    big = 1 << (L["intermediate-coefficient-bits"] // 16 + 1)
    r = registry_with(shear)
    # the proposition is small; the power the checker must form from the substituted value is not
    v, d = cc.check_claim(instance_claim(shear, proposition([x, y], [y], [x + y, y]), [big]), None, r)
    record("limits", "power of a substituted value beyond the coefficient limit", v == "INCONCLUSIVE" and d.startswith("resource.intermediate-coefficient-bits"), f"{v} {d[:50]}")
    v, d = cc.check_claim(shear_instance(3), None, r)
    record("limits", "a later instance of the same parent within limits is accepted", v == "ACCEPTED", v)
    huge = instance_claim(shear, proposition([x, y], [y], [x, y]), None, raw_values=[{"t": "z", "v": str(1 << (L["input-coefficient-bits"] + 1))}])
    v, d = cc.check_claim(huge, None, r)
    record("limits", "substitution value beyond the input coefficient limit", v == "INCONCLUSIVE" and d.startswith("resource.input-coefficient-bits"), f"{v} {d[:50]}")
    v, d = cc.check_claim(parent_claim(*gauge(3)), None, cc.ParentRegistry())
    record("limits", "gauge family with three columns (6 parameters, 12 variables) is beyond the variable limit",
           v == "INCONCLUSIVE" and d.startswith("resource.variables"), f"{v} {d[:40]}")
    many = [sp.Symbol(f"p{i}") for i in range(L["variables"] - 1)]
    v, d = cc.check_claim(parent_claim(many, [x, y], [], [y], [x, y], [[]]), None, cc.ParentRegistry())
    record("limits", "parameters and variables together beyond the variable limit", v == "INCONCLUSIVE" and d.startswith("resource.variables"), f"{v} {d[:40]}")
    v, d = cc.check_claim(parent_claim([c], [x, y], [c] * 31, [y, y], [x, y], [[0] * 31, [0] * 31]), None, cc.ParentRegistry())
    record("limits", "observables and assumptions together beyond the limit", v == "INCONCLUSIVE" and d.startswith("resource.generators"), f"{v} {d[:40]}")
    # the record of one document
    r, verdicts = cc.ParentRegistry(), []
    tiny = lambda k: parent_claim([c], [x, y], [], [y], [x + c * y, y], [[]], f"tiny-{k}")
    for k in range(L["registry-entries"] + 1):
        last = tiny(k)
        verdicts.append(cc.check_claim(last, None, r))
    ok = all(v == "ACCEPTED" for v, _ in verdicts[:-1]) and verdicts[-1][0] == "INCONCLUSIVE" and verdicts[-1][1].startswith("resource.registry-entries")
    record("limits", "parametric claims beyond the registry limit are inconclusive", ok, f"{verdicts[-1][0]} {verdicts[-1][1][:40]}")
    v, d = cc.check_claim(instance_claim(last, proposition([x, y], [y], [x + y, y]), [1]), None, r)
    record("limits", "an instance of a parent that could not be recorded is not accepted", v != "ACCEPTED", f"{v} {d[:40]}")
    v, d = cc.check_claim(instance_claim(tiny(0), proposition([x, y], [y], [x + y, y]), [1]), None, r)
    record("limits", "recorded parents remain usable at the registry limit", v == "ACCEPTED", v)
    saved = L["registry-residence"]
    try:
        L["registry-residence"] = 100
        v, d = cc.check_claim(parent, None, cc.ParentRegistry())
        record("limits", "registry residence limit makes a true parent inconclusive", v == "INCONCLUSIVE" and d.startswith("resource.registry-residence"), f"{v} {d[:40]}")
    finally:
        L["registry-residence"] = saved
    inst = instance_claim(parent, prop, values)
    doc = cc.DocumentBudget(); r = cc.ParentRegistry()
    cc.check_claim(parent, doc, r); after_parent = doc.work
    cc.check_claim(inst, doc, r); after_instance = doc.work
    record("limits", "parent and instance both charge their document's aggregate work", 0 < after_parent < after_instance, f"{after_parent}, {after_instance}")
    doc = cc.DocumentBudget(); doc.work = cc.DOCUMENT_LIMITS["document-work"]
    v, d = cc.check_claim(inst, doc, registry_with(parent))
    record("limits", "exhausted document budget makes a true instance inconclusive", v == "INCONCLUSIVE" and d.startswith("resource.document-work"), f"{v} {d[:40]}")
    a1 = cc.check_claim(inst, None, registry_with(parent))[1]; a2 = cc.check_claim(inst, None, registry_with(parent))[1]
    record("limits", "instance work count is deterministic", a1 == a2 and "work=" in a1, a1[-60:])
    direct = direct_claim([x, y], [r2], [sp.Rational(3, 5) * x - sp.Rational(4, 5) * y, sp.Rational(4, 5) * x + sp.Rational(3, 5) * y])
    wi = int(a1.split("work=")[1].split()[0]); wd = int(cc.check_claim(direct)[1].split("work=")[1].split()[0])
    record("limits", "instance and direct claim report their own work", wi > 0 and wd > 0, f"instance {wi}, direct {wd}")


# ---- subject through the command line --------------------------------------
def subject_cli():
    args, parent, values, prop, (x, y, c, s, r2) = base()
    inst = instance_claim(parent, prop, values)
    rot = [sp.Rational(3, 5) * x - sp.Rational(4, 5) * y, sp.Rational(4, 5) * x + sp.Rational(3, 5) * y]
    direct = direct_claim([x, y], [r2], rot)
    sid = subject_of(direct["kind"], direct["inputs"])
    rc, out = run_cli([[parent, inst]], "--expect-subject", sid)
    record("subject", "instance admitted under the subject of the direct claim", rc == 0 and "RESULT: ALL ACCEPTED" in out, f"rc={rc}")
    rc, out = run_cli([[parent], [inst]], "--expect-subject", sid)
    record("subject", "parent in an earlier document of the run: not admitted", rc == 1 and "dependency.missing" in out and "subject.unestablished" in out, f"rc={rc}")
    rc, out = run_cli([[inst], [parent]], "--expect-subject", sid)
    record("subject", "parent in a later document: not admitted", rc == 1 and "dependency.missing" in out and "subject.unestablished" in out, f"rc={rc}")
    rc, out = run_cli([[inst]], "--expect-subject", sid)
    record("subject", "instance without its parent document: not admitted", rc == 1 and "dependency.missing" in out, f"rc={rc}")
    rc, out = run_cli([[parent, inst, direct]], "--expect-subject", sid)
    record("subject", "direct and instantiated evidence of one subject admitted together",
           rc == 0 and out.count("  ACCEPTED") == 2 and out.count("  DEPENDENCY kind=parametric_map_invariance") == 1, f"rc={rc}")
    rc, out = run_cli([[direct]], "--expect-subject", sid)
    record("subject", "direct evidence alone admitted under the same subject", rc == 0, f"rc={rc}")
    rc, out = run_cli([[parent]], "--expect-subject", sid)
    record("subject", "a parent alone is neither admitted nor establishes a subject", rc == 1 and "subject.unestablished" in out and "subject.mismatch" in out, f"rc={rc}")
    rc, out = run_cli([[parent]], "--expect-subject", subject_of(parent["kind"], parent["inputs"]))
    record("subject", "a parent does not establish its own subject under an expectation", rc == 1 and "subject.unestablished" in out, f"rc={rc}")
    other_values = [sp.Rational(5, 13), sp.Rational(12, 13)]
    Go, To = instantiate(args[0], args[1], args[3], args[4], other_values)
    other = instance_claim(parent, proposition([x, y], Go, To), other_values)
    rc, out = run_cli([[parent, other]])
    record("subject", "another instantiation is accepted as mathematics", rc == 0, f"rc={rc}")
    rc, out = run_cli([[parent, other]], "--expect-subject", sid)
    record("subject", "valid but unexpected instantiation is not admitted", rc == 1 and "subject.mismatch" in out and "subject.unestablished" in out, f"rc={rc}")
    rc, out = run_cli([[parent, inst, other]], "--expect-subject", sid)
    record("subject", "expected instance mixed with an unexpected one is not admitted", rc == 1 and "subject.mismatch" in out, f"rc={rc}")
    # dependency claims and root claims
    scaling = parent_claim([c, s], [x, y], [c * s - 1], [x * y], [c * x, s * y], [[x * y]], "scaling")
    rc, out = run_cli([[parent, scaling, inst]], "--expect-subject", sid)
    record("subject", "an unrelated accepted parent fails the run although the instance is admitted",
           rc == 1 and "subject.mismatch" in out and "label='scaling'" in out.split("subject.mismatch")[0].splitlines()[-1] and "subject.unestablished" not in out, f"rc={rc}")
    rc, out = run_cli([[scaling], [parent, inst]], "--expect-subject", sid)
    record("subject", "an unrelated accepted parent in another document fails the run", rc == 1 and "subject.mismatch" in out, f"rc={rc}")
    revised = parent_claim(*args, [[r2]], "rotation-revised")
    rc, out = run_cli([[parent, revised, inst]], "--expect-subject", sid)
    record("subject", "a second parent of the same family that no admitted claim names fails the run", rc == 1 and "label='rotation-revised'" in out and "subject.mismatch" in out, f"rc={rc}")
    rc, out = run_cli([[parent, revised, inst, instance_claim(revised, prop, values, "by-revised")]], "--expect-subject", sid)
    record("subject", "two parents each named by an admitted instance are both admitted as dependencies", rc == 0 and out.count("  DEPENDENCY") == 2, f"rc={rc}")
    rc, out = run_cli([[parent, other]], "--expect-subject", sid)
    record("subject", "the parent of an unexpected instance is not a necessary dependency",
           rc == 1 and out.count("subject.mismatch") == 2 and "subject.unestablished" in out, f"rc={rc}")
    false_parent = parent_claim(*args, [[r2 + x]], "rotation")
    rc, out = run_cli([[false_parent, instance_claim(false_parent, prop, values)]], "--expect-subject", sid)
    record("subject", "rejected dependency: nothing admitted", rc == 1 and "dependency.rejected" in out and "subject.unestablished" in out and "DEPENDENCY" not in out, f"rc={rc}")
    stopped = parent_claim([c], [x, y], [], [x ** 9], [c * x ** 8, y], [[]], "stopped")
    rc, out = run_cli([[stopped, instance_claim(stopped, prop, values)]], "--expect-subject", sid)
    record("subject", "exhausted dependency: nothing admitted", rc != 0 and "dependency.inconclusive" in out and "subject.unestablished" in out and "RESULT: ALL ACCEPTED" not in out, f"rc={rc}")
    rc, out = run_cli([[parent, inst, stopped]], "--expect-subject", sid)
    record("subject", "an exhausted unrelated parent beside an admitted instance is not ALL ACCEPTED", rc == 3 and "RESULT: INCONCLUSIVE" in out, f"rc={rc}")
    rc, out = run_cli([[parent, scaling, inst]])
    record("subject", "without an expectation unrelated accepted claims are accepted", rc == 0 and "DEPENDENCY" not in out, f"rc={rc}")
    bad = instance_claim(parent, prop, [sp.Rational(3, 5), sp.Rational(3, 5)])
    rc, out = run_cli([[parent, bad]], "--expect-subject", sid)
    record("subject", "expected proposition with an undischarged assumption is not admitted", rc == 1 and "invalid.assumption-undischarged" in out and "subject.unestablished" in out, f"rc={rc}")


def status():
    args, parent, values, prop, (x, y, c, s, r2) = base()
    inst = instance_claim(parent, prop, values)
    stopped = parent_claim([c], [x, y], [], [x ** 9], [c * x ** 8, y], [[]], "stopped")
    for name, docs, want in (("parent and instance accepted", [[parent, inst]], 0), ("missing parent", [[inst]], 1),
                             ("instance of a stopped parent", [[stopped, instance_claim(stopped, prop, values)]], 3),
                             ("stopped parent with a rejected instance elsewhere", [[stopped, instance_claim(stopped, prop, values), inst]], 1)):
        rc, out = run_cli(docs)
        record("status", f"exit status: {name}", rc == want, f"rc={rc}")


def producer(doc, log):
    claims = json.loads(Path(doc).read_text(encoding="utf-8"))["claims"]
    r = cc.ParentRegistry()
    verdicts = [cc.check_claim(c, None, r)[0] for c in claims]
    kinds = [c["kind"] for c in claims]
    record("producer", "every produced claim accepted in document order", claims and all(v == "ACCEPTED" for v in verdicts),
           f"{len(claims)} claims: {kinds.count('parametric_map_invariance')} parents, {kinds.count('polynomial_map_invariance_instance')} instances, {kinds.count('polynomial_map_invariance')} direct")
    record("producer", "all three kinds are present", {"parametric_map_invariance", "polynomial_map_invariance_instance", "polynomial_map_invariance"} <= set(kinds))
    printed = [line.split()[1:] for line in Path(log).read_text().splitlines() if line.startswith("SUBJECT ")]
    derived = r.derived_subjects
    mine = {c["label"]: derived[c["id"]] if c["kind"].endswith("_compact_instance")
            else subject_of("polynomial_map_invariance", c["inputs"]["proposition"]) if c["kind"].endswith("_instance")
            else subject_of(c["kind"], c["inputs"]) for c in claims}
    compacts = [c for c in claims if c["kind"].endswith("_compact_instance")]
    record("producer", "a compact instance was produced and derives the subject of an expanded instance in the document",
           compacts and all(derived[c["id"]] in {subject_of("polynomial_map_invariance", e["inputs"]["proposition"]) for e in claims if e["kind"] == "polynomial_map_invariance_instance"} for c in compacts),
           f"{len(compacts)} compact")
    theirs = next((c for c in claims if c["label"] == "rotation-3-4-5-compact"), None)
    record("producer", "producer and oracle encodings of one compact instance are byte-identical",
           theirs is not None and canon(theirs) == canon(compact_claim(base()[1], base()[2], "rotation-3-4-5-compact")))
    record("producer", "producer subject identifiers equal independent ones", printed and all(mine.get(k) == v for k, v in printed), f"{len(printed)} identifiers")
    pairs = [(a, b) for a in claims for b in claims if a["kind"] == "polynomial_map_invariance_instance" and b["kind"] == "polynomial_map_invariance"
             and canon(a["inputs"]["proposition"]) == canon(b["inputs"])]
    record("producer", "an instance and a direct claim of one proposition were both produced", bool(pairs), f"{len(pairs)} pair(s)")
    args, parent, values, prop, _ = base()
    theirs = next((c for c in claims if c["label"] == "rotation"), None)
    record("producer", "producer and oracle encodings of one parent are byte-identical", theirs is not None and canon(theirs) == canon(parent))
    theirs = next((c for c in claims if c["label"] == "rotation-3-4-5"), None)
    record("producer", "producer and oracle encodings of one instance are byte-identical",
           theirs is not None and canon(theirs) == canon(instance_claim(parent, prop, values, "rotation-3-4-5")))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--producer-doc"); ap.add_argument("--producer-log"); ap.add_argument("--emit-corpus")
    a = ap.parse_args()
    corpus(); dependency(); compact(); scope(); shape(); limits(); subject_cli(); status()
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
