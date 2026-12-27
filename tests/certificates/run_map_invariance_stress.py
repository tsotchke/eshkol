#!/usr/bin/env python3
"""Resource stress campaign for the map-invariance kinds of the checker (standard library only).

  run_map_invariance_stress.py [--memory-limit-mib N] [--only FAMILY]

Kinds: polynomial_map_invariance, parametric_map_invariance,
polynomial_map_invariance_instance, polynomial_map_invariance_compact_instance,
polynomial_map_invariance_composition.

Not a correctness suite and not registered with ctest: it measures. Each case
is one document; its last claim is the one measured, the claims before it are
the evidence it depends on. The document is checked in a child process with
--report-work. For each case: the verdict and identifier of the last claim;
the work the checker counted for it and for the whole document, in both cases
including what refused and stopped claims consumed before their verdict; the
largest residence estimate of any claim and of the dependency record; the size
of the document and of the last claim; the wall time and peak resident set of
the child.

Two memory figures are reported and they measure different runs. "Peak RSS,
uncapped" is the resident set the unconstrained check actually reached. The
second run repeats the check with the address space of the process capped
(--memory-limit-mib). A case whose uncapped resident set exceeds the cap
cannot complete under it: containment means the capped run then ends as
INCONCLUSIVE with exit status 3, never as a different verdict and never by an
uncontrolled failure, and its own resident set stays below the cap. Parsing
the document is the largest resident cost of large documents; it is bounded by
the document byte limit, not by the checker's residence estimates, which count
polynomial arithmetic only.

Families:
  direct-degree        g = (x^2+y^2)^k under a rational rotation, to the composition degree limit
  direct-mixing        g = (sum of four squares)^k under a rational rotation of four variables
  direct-coefficients  g = (xy)^k under reciprocal scalings with long coefficients
  direct-terms         observables with up to the input term limit, and one beyond it
  parent               rotation family modulo c^2+s^2-1 for g = (x^2+y^2)^k, to the input term limit of the cofactor
  instance             expanded instances at substitutions of increasing length, to the coefficient limit
  compact              the same substitutions as compact instances
  composition          composites of long-coefficient rotations under observables of increasing degree, with direct
                       premises and with compact members of a family as premises; the direct claims for comparison
  chain                compositions nested to the depth limit with coefficient lengths growing along the chain
  forced-work          a short claim whose stated composite is false: work until refusal or limit
  record               many premises of the term limit held for one composition; the record residence limit reached
  registry             the parent entry limit of one document reached with real parents
  document             the claim-count and byte limits of one document reached with real claims

It is a sample, not a search: the globally worst admissible claim is not claimed.
Prints "RESULT: CAMPAIGN COMPLETE" iff every case gave its expected verdict
class and every capped run was contained.
"""
import argparse
import hashlib
import json
import subprocess
import sys
import tempfile
import time
from fractions import Fraction
from math import comb
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
CHECKER = REPO / "tools" / "certcheck" / "eshkol_certcheck.py"
TRUE = {"t": "bool", "v": True}
CASES = []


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


def subject_of(kind, inputs):
    return "sha256:" + hashlib.sha256(("eshkol.certificate.subject.v1:" + canon({"kind": kind, "inputs": inputs})).encode()).hexdigest()


# ---- polynomials as {exponent tuple: Fraction}, for building claims only ----
def enc(c):
    c = Fraction(c)
    return {"t": "z", "v": str(c.numerator)} if c.denominator == 1 else {"t": "q", "n": str(c.numerator), "d": str(c.denominator)}


def poly(p):
    return [{"e": list(e), "c": enc(p[e])} for e in sorted(p, reverse=True)]


def var(i, n):
    return {tuple(1 if j == i else 0 for j in range(n)): Fraction(1)}


def const(c, n):
    return {(0,) * n: Fraction(c)} if c else {}


def add(a, b, scale=1):
    out = dict(a)
    for e, c in b.items():
        v = out.get(e, 0) + scale * c
        if v:
            out[e] = v
        else:
            out.pop(e, None)
    return out


def mul(a, b):
    out = {}
    for ea, ca in a.items():
        for eb, cb in b.items():
            e = tuple(i + j for i, j in zip(ea, eb))
            v = out.get(e, 0) + ca * cb
            if v:
                out[e] = v
            else:
                out.pop(e, None)
    return out


def power(a, k, n):
    out = const(1, n)
    for _ in range(k):
        out = mul(out, a)
    return out


def scaled(a, c):
    return {e: v * c for e, v in a.items()} if c else {}


def substitute(g, images, n):
    """g(images): the composite, by the builder's own arithmetic."""
    out = {}
    for e, c in g.items():
        term = const(c, n)
        for i, k in enumerate(e):
            if k:
                term = mul(term, power(images[i], k, n))
        out = add(out, term)
    return out


def lift(p, shift, n):
    """A polynomial in fewer variables placed at variable positions shift.. of an n-variable ring."""
    return {(0,) * shift + e + (0,) * (n - shift - len(e)): c for e, c in p.items()}


# ---- claims ----------------------------------------------------------------
def proposition(names, G, T):
    return {"schema": "polynomial_map_invariance.v1", "ring": {"coefficients": "Q", "variables": list(names)},
            "observables": [poly(g) for g in G], "map": [poly(t) for t in T]}


def direct(names, G, T, label="direct"):
    return seal({"kind": "polynomial_map_invariance", "label": label, "inputs": proposition(names, G, T),
                 "output": TRUE, "witness": {}, "premises": []})


def parent(params, names, H, G, T, M, label="parent"):
    return seal({"kind": "parametric_map_invariance", "label": label,
                 "inputs": {"schema": "parametric_map_invariance.v1",
                            "ring": {"coefficients": "Q", "parameters": list(params), "variables": list(names)},
                            "assumptions": [poly(h) for h in H], "observables": [poly(g) for g in G], "map": [poly(t) for t in T]},
                 "output": TRUE, "witness": {"cofactors": [[poly(c) for c in row] for row in M]}, "premises": []})


def reference(p):
    return {"evidence": p["id"], "subject": subject_of(p["kind"], p["inputs"]), "schema": "parametric_map_invariance.v1"}


def instance(p, prop, values, label="instance"):
    return seal({"kind": "polynomial_map_invariance_instance", "label": label,
                 "inputs": {"schema": "polynomial_map_invariance_instance.v1", "proposition": prop}, "output": TRUE,
                 "witness": {"parent": reference(p), "substitution": [enc(v) for v in values]}, "premises": []})


def compact(p, values, label="compact"):
    return seal({"kind": "polynomial_map_invariance_compact_instance", "label": label,
                 "inputs": {"schema": "polynomial_map_invariance_compact_instance.v1"}, "output": TRUE,
                 "witness": {"parent": reference(p), "substitution": [enc(v) for v in values]}, "premises": []})


def composition(first, first_prop, second, second_prop, prop, label="composition"):
    ref = lambda c, pr: {"evidence": c["id"], "subject": subject_of("polynomial_map_invariance", pr)}
    return seal({"kind": "polynomial_map_invariance_composition", "label": label,
                 "inputs": {"schema": "polynomial_map_invariance_composition.v1", "proposition": prop}, "output": TRUE,
                 "witness": {"first": ref(first, first_prop), "second": ref(second, second_prop)}, "premises": []})


# ---- material --------------------------------------------------------------
def pythagorean(bits, twist=0):
    """Exact (c, s) with c^2 + s^2 = 1 and numerators of about 2*bits bits."""
    m, n = (1 << bits) + 2 * twist, (1 << (bits - 1)) + 1
    return Fraction(m * m - n * n, m * m + n * n), Fraction(2 * m * n, m * m + n * n)


def rotation(c, s, n=2, i=0, j=1):
    T = [var(k, n) for k in range(n)]
    T[i] = add(scaled(var(i, n), c), scaled(var(j, n), s), -1)
    T[j] = add(scaled(var(i, n), s), scaled(var(j, n), c))
    return T


def radius_power(k, n=2):
    r2 = {}
    for i in range(n):
        r2 = add(r2, mul(var(i, n), var(i, n)))
    return power(r2, k, n)


def rotation_family(k):
    """Parent: rotations (c, s) modulo c^2+s^2-1 leave (x^2+y^2)^k unchanged.
    g o T - g = ((c^2+s^2)^k - 1) r2^k = (c^2+s^2-1) * sum_{j<k} (c^2+s^2)^j * r2^k."""
    n = 4                                                     # c, s, x, y
    c, s, x, y = (var(i, n) for i in range(4))
    cs = add(mul(c, c), mul(s, s))
    g = lift(radius_power(k), 2, n)
    series, term = {}, const(1, n)
    for _ in range(k):
        series = add(series, term)
        term = mul(term, cs)
    T = [add(mul(c, x), mul(s, y), -1), add(mul(s, x), mul(c, y))]
    return parent(["c", "s"], ["x", "y"], [add(cs, const(1, n), -1)], [g], T, [[mul(series, g)]], f"rotation-family-{k}")


def case(family, name, builder, want):
    CASES.append((family, name, builder, want))


def build_cases():
    XY = ["x", "y"]
    c0, s0 = Fraction(3, 5), Fraction(4, 5)
    for k in (4, 8, 16, 32):
        case("direct-degree", f"(x^2+y^2)^{k}, degree {2 * k}", lambda k=k: [direct(XY, [radius_power(k)], rotation(c0, s0))], "ACCEPTED")
    case("direct-degree", "(x^2+y^2)^33, degree 66: beyond the input exponent limit",
         lambda: [direct(XY, [radius_power(33)], rotation(c0, s0))], "INCONCLUSIVE")
    W4 = ["x", "y", "z", "w"]

    def mixing(k):
        T = rotation(c0, s0, 4, 0, 1)
        U = rotation(Fraction(5, 13), Fraction(12, 13), 4, 1, 2)
        V = rotation(Fraction(8, 17), Fraction(15, 17), 4, 2, 3)
        W = [substitute(v, [substitute(u, T, 4) for u in U], 4) for v in V]
        return [direct(W4, [radius_power(k, 4)], W)]
    for k in (2, 4, 8, 12):
        case("direct-mixing", f"(x^2+y^2+z^2+w^2)^{k} under a dense rotation, {comb(k + 3, 3)} terms", lambda k=k: mixing(k), "ACCEPTED|INCONCLUSIVE")
    for bits in (64, 512, 2048, 4096):
        for k in (4, 16):
            a = Fraction((1 << bits) + 1, 3)
            case("direct-coefficients", f"(xy)^{k}, scaling by a {bits}-bit rational",
                 lambda a=a, k=k: [direct(XY, [power(mul(var(0, 2), var(1, 2)), k, 2)], [scaled(var(0, 2), a), scaled(var(1, 2), 1 / a)])], "ACCEPTED|INCONCLUSIVE")

    def spread(count, coefficient):
        """count terms in y, z, w of a four-variable ring, by increasing total degree (4096 terms reach degree 28)."""
        out, degree = {}, 0
        while len(out) < count:
            for i in range(degree + 1):
                for j in range(degree - i + 1):
                    if len(out) < count:
                        out[(0, i, j, degree - i - j)] = coefficient(len(out))
            degree += 1
        return out

    def many_terms(count, long_bits=0):
        # g in y, z, w only; the map changes x only
        g = spread(count, lambda i: Fraction((1 << long_bits) + i + 1, 7))
        return [direct(W4, [g], [add(var(0, 4), var(1, 4)), var(1, 4), var(2, 4), var(3, 4)])]
    for count in (256, 2048, 4096):
        case("direct-terms", f"observable of {count} terms", lambda count=count: many_terms(count), "ACCEPTED")
    case("direct-terms", "observable of 4096 terms with 2048-bit coefficients", lambda: many_terms(4096, 2048), "ACCEPTED|INCONCLUSIVE")
    case("direct-terms", "observable of 4097 terms: beyond the input term limit", lambda: many_terms(4097), "INCONCLUSIVE")

    for k in (4, 8, 16, 24):
        case("parent", f"rotation family, (x^2+y^2)^{k}", lambda k=k: [rotation_family(k)], "ACCEPTED|INCONCLUSIVE")
    case("parent", "rotation family, (x^2+y^2)^32: cofactor beyond the input term limit", lambda: [rotation_family(32)], "INCONCLUSIVE")

    def instances(k, bits, kind):
        p = rotation_family(k)
        c, s = pythagorean(bits)
        if kind == "compact":
            return [p, compact(p, [c, s])]
        return [p, instance(p, proposition(XY, [radius_power(k)], rotation(c, s)), [c, s])]
    for kind in ("instance", "compact"):
        for k, bits in ((8, 16), (8, 256), (8, 1024), (8, 2040), (16, 1024)):
            case(kind, f"member of the degree-{2 * k} family at a substitution of about {2 * bits + 1} bits",
                 lambda k=k, bits=bits, kind=kind: instances(k, bits, kind), "ACCEPTED")
        case(kind, "substitution of about 4201 bits: beyond the input coefficient limit",
             lambda kind=kind: instances(8, 2100, kind), "INCONCLUSIVE")

    def composite(k, bits):
        G = [radius_power(k)]
        T, U = rotation(*pythagorean(bits)), rotation(*pythagorean(bits, 1))
        pT, pU = proposition(XY, G, T), proposition(XY, G, U)
        W = [substitute(u, T, 2) for u in U]
        return [direct(XY, G, T, "first"), direct(XY, G, U, "second"), composition(seal_of(pT, "first"), pT, seal_of(pU, "second"), pU, proposition(XY, G, W))]

    def seal_of(prop, label):
        return seal({"kind": "polynomial_map_invariance", "label": label, "inputs": prop, "output": TRUE, "witness": {}, "premises": []})
    for k, bits in ((1, 16), (16, 16), (32, 16), (1, 500), (16, 500), (32, 500), (1, 1000)):
        case("composition", f"two rotations of about {2 * bits + 1}-bit coefficients, observable of degree {2 * k}",
             lambda k=k, bits=bits: composite(k, bits), "ACCEPTED|INCONCLUSIVE")

    def composite_of_members(k, bits):
        # premises by compact instances of the family: no premise expands g under long coefficients
        p = rotation_family(k)
        G = [radius_power(k)]
        (cT, sT), (cU, sU) = pythagorean(bits), pythagorean(bits, 1)
        T, U = rotation(cT, sT), rotation(cU, sU)
        first, second = compact(p, [cT, sT], "first"), compact(p, [cU, sU], "second")
        W = [substitute(u, T, 2) for u in U]
        return [p, first, second, composition(first, proposition(XY, G, T), second, proposition(XY, G, U), proposition(XY, G, W))]
    for k, bits in ((8, 500), (16, 500), (16, 1000)):
        case("composition", f"the same with both premises compact members of the degree-{2 * k} family, about {2 * bits + 1}-bit coefficients",
             lambda k=k, bits=bits: composite_of_members(k, bits), "ACCEPTED")

    def direct_composite(k, bits):
        T, U = rotation(*pythagorean(bits)), rotation(*pythagorean(bits, 1))
        return [direct(XY, [radius_power(k)], [substitute(u, T, 2) for u in U])]
    for k, bits in ((16, 16), (32, 16), (16, 500), (32, 500)):
        case("composition", f"for comparison, the direct claim about the same composite, degree {2 * k}, about {4 * bits + 2}-bit coefficients",
             lambda k=k, bits=bits: direct_composite(k, bits), "ACCEPTED|INCONCLUSIVE")

    def chain(depth, bits, k=4):
        G = [radius_power(k)]
        T = rotation(*pythagorean(bits))
        pT = proposition(XY, G, T)
        claims = [direct(XY, G, T, "generator")]
        prev, pprev, W = claims[0], pT, T
        for d in range(2, depth + 1):
            W = [substitute(u, W, 2) for u in T]
            p = proposition(XY, G, W)
            link = composition(prev, pprev, claims[0], pT, p, f"power-{d}")
            claims.append(link)
            prev, pprev = link, p
        return claims
    case("chain", "16 links of 8-bit rotations (depth limit)", lambda: chain(16, 4), "ACCEPTED")
    case("chain", "17 links: beyond the depth limit", lambda: chain(17, 4), "INCONCLUSIVE")
    case("chain", "16 links of about 241-bit rotations: coefficient lengths grow to about 3860 bits", lambda: chain(16, 120), "ACCEPTED")
    case("chain", "16 links of about 301-bit rotations: a link's coefficients pass the input limit", lambda: chain(16, 150), "INCONCLUSIVE")

    def forced(degree, n):
        # any map that fixes the last variable leaves g = that variable unchanged; the stated composite is false and short
        names = [f"v{i}" for i in range(n)]
        dense, k = {}, 0
        def walk(prefix, left):
            nonlocal k
            if len(prefix) == n:
                k += 1
                dense[tuple(prefix)] = Fraction(k % 7 + 1, k % 5 + 1)
                return
            for i in range(left + 1):
                walk(prefix + [i], left - i)
        walk([], degree)
        T = [dense] * (n - 1) + [var(n - 1, n)]
        G = [var(n - 1, n)]
        p = proposition(names, G, T)
        d = direct(names, G, T, "dense")
        return [d, composition(d, p, d, p, proposition(names, G, [var(i, n) for i in range(n)]), "false-composite")]
    for degree, n in ((4, 3), (8, 3), (8, 4), (3, 8), (2, 16)):
        case("forced-work", f"dense map of degree {degree} in {n} variables composed with itself, identity stated",
             lambda degree=degree, n=n: forced(degree, n), "REJECTED|INCONCLUSIVE")

    def monomials(count, free, n):
        """The first count exponent tuples over variables 1..free of an n-variable ring, by increasing total degree."""
        out, degree = [], 0

        def walk(prefix, left):
            if len(out) >= count:
                return
            if len(prefix) == free - 1:
                out.append((0,) + tuple(prefix) + (left,) + (0,) * (n - free - 1))
                return
            for i in range(left, -1, -1):
                walk(prefix + [i], left - i)
        while len(out) < count:
            walk([], degree)
            degree += 1
        return out

    def record(count):
        # sixteen variables: 4095 terms are reached at degree 4, so the degree bound of a composite stays within the limit
        n, names = 16, [f"v{i}" for i in range(16)]
        G, claims, props, shape = [var(n - 1, n)], [], [], monomials(4095, n - 1, n)
        fixed = [var(i, n) for i in range(1, n)]
        for i in range(count):
            T = [add(var(0, n), {e: Fraction(i * 4096 + t + 1) for t, e in enumerate(shape)})] + fixed
            props.append((proposition(names, G, T), T))
            claims.append(direct(names, G, T, f"premise-{i}"))
        W = [add(add(props[0][1][0], props[1][1][0]), var(0, n), -1)] + fixed       # v0 + h0 + h1: the second map applied to the first
        return claims + [composition(claims[0], props[0][0], claims[1], props[1][0], proposition(names, G, W))]
    for count in (2, 32, 200):
        case("record", f"{count} premises of 4096 terms held, one composition of the first two", lambda count=count: record(count), "ACCEPTED|INCONCLUSIVE")

    def record_last(count):
        claims = record(count)
        n, names = 16, [f"v{i}" for i in range(16)]
        last, before = claims[count - 1], claims[count - 2]
        fixed = [var(i, n) for i in range(1, n)]
        hx = lambda c: {tuple(t["e"]): Fraction(int(t["c"]["v"])) for t in c["inputs"]["map"][0]}
        W = [add(add(hx(before), hx(last)), var(0, n), -1)] + fixed
        return claims[:-1] + [composition(before, before["inputs"], last, last["inputs"], proposition(names, [var(n - 1, n)], W))]
    case("record", "200 premises of 4096 terms, composition of the last two: their propositions are beyond the record residence limit",
         lambda: record_last(200), "INCONCLUSIVE")

    def parents(count):
        n = 3                                                # c, x, y
        return [parent(["c"], ["x", "y"], [], [var(2, n)], [add(var(1, n), scaled(mul(var(0, n), var(2, n)), i + 1)), var(2, n)], [[]], f"shear-{i}")
                for i in range(count)]
    case("registry", "256 parametric parents in one document (entry limit)", lambda: parents(256), "ACCEPTED")
    case("registry", "257 parametric parents in one document: beyond the entry limit", lambda: parents(257), "INCONCLUSIVE")

    def small_claims(count):
        return [direct(XY, [var(1, 2)], [add(var(0, 2), scaled(var(1, 2), i + 1)), var(1, 2)], f"shear-{i}") for i in range(count)]
    case("document", "4096 direct claims in one document (claim-count limit)", lambda: small_claims(4096), "ACCEPTED")
    case("document", "4097 direct claims: beyond the claim-count limit", lambda: small_claims(4097), "INCONCLUSIVE")
    case("document", "245 premises of 4096 terms: document beyond the 64 MiB byte limit", lambda: record(245)[:-1], "INCONCLUSIVE")
    case("document", "232 premises of 4096 terms: document just within the byte limit", lambda: record(232)[:-1], "ACCEPTED|INCONCLUSIVE")


def run(claims, extra=()):
    """One child process over the document. -> dict of what the checker and the operating system reported."""
    with tempfile.TemporaryDirectory() as d:
        f = Path(d) / "doc.json"
        f.write_text(canon({"schema": "eshkol.certificate.v1", "program": "stress", "claims": claims}))
        size = f.stat().st_size
        code = ("import resource,subprocess,sys,time;t=time.time();p=subprocess.run([sys.executable,*sys.argv[1:]],capture_output=True,text=True);"
                "print(p.stdout+p.stderr);print('CHILD',p.returncode,time.time()-t,resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss)")
        out = subprocess.run([sys.executable, "-c", code, str(CHECKER), "--report-work", *extra, str(f)], capture_output=True, text=True, timeout=7200).stdout
    child = [l for l in out.splitlines() if l.startswith("CHILD ")][-1].split()
    r = {"status": int(child[1]), "wall": float(child[2]), "rss": int(child[3]) // 1024, "size": size, "counters": {}, "claim_work": None, "document": {}}
    lines = [l.strip() for l in out.splitlines() if " kind=" in l and l.strip().split()[0] in ("ACCEPTED", "REJECTED", "INCONCLUSIVE")]
    works = [l.split() for l in out.splitlines() if l.startswith("    WORK ")]
    total = [l.split() for l in out.splitlines() if l.startswith("  WORK ")]
    if total:
        r["document"] = {k: int(v) for k, v in (w.split("=") for w in total[-1][1:])}
    if len(lines) == len(claims):
        line = lines[-1]
        r["verdict"] = line.split()[0]
        r["ident"] = "" if r["verdict"] == "ACCEPTED" else line.split(": ", 1)[1].split(":")[0]
        r["counters"] = {k: int(v) for k, v in (w.split("=") for w in line.split() if w.startswith(("term_products=", "work=", "peak_residence=")))}
        r["claim_work"] = int(works[-1][1].split("=")[1])          # counted for the last claim whatever its verdict
    else:                                   # the document itself was refused, or the process was stopped by the cap
        r["verdict"] = "INCONCLUSIVE" if r["status"] == 3 else "REJECTED"
        r["ident"] = "document: " + next((l.split(": ", 1)[1].split(":")[0][:48] for l in out.splitlines() if "resource." in l), "no claim verdict")
    return r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--memory-limit-mib", type=int, default=512)
    ap.add_argument("--only")
    a = ap.parse_args()
    build_cases()
    bad = 0
    print("family | case | claims | document bytes | last claim bytes | build s | verdict | last claim work | document work | "
          "largest claim residence MiB | record residence MiB | wall s | peak RSS MiB, uncapped | ns per work unit | "
          f"verdict under a {a.memory_limit_mib} MiB address-space cap | peak RSS MiB, capped")
    for family, name, builder, want in CASES:
        if a.only and a.only != family:
            continue
        t0 = time.time()
        claims = builder()
        built = time.time() - t0
        r = run(claims)
        c = run(claims, ("--memory-limit-mib", str(a.memory_limit_mib)))
        expected_status = 1 if r["verdict"] == "REJECTED" else 3 if r["verdict"] == "INCONCLUSIVE" else 0
        contained = (c["verdict"] == r["verdict"] and c["status"] == r["status"]) or (c["verdict"] == "INCONCLUSIVE" and c["status"] == 3)
        ok = r["verdict"] in want.split("|") and contained and r["status"] == expected_status
        bad += not ok
        doc = r["document"]
        mib = lambda key: f"{doc[key] / 1048576:.2f}" if key in doc else "-"
        total = doc.get("document_work")
        cells = [family, name, str(len(claims)), str(r["size"]), str(len(canon(claims[-1]))), f"{built:.2f}", f"{r['verdict']} {r['ident']}".strip(),
                 str(r["claim_work"]) if r["claim_work"] is not None else "-", str(total) if total is not None else "-",
                 mib("largest_claim_residence"), mib("largest_record_residence"), f"{r['wall']:.2f}", str(r["rss"]),
                 f"{r['wall'] * 1e9 / total:.1f}" if total else "-",
                 f"{c['verdict']} {c['ident']}".strip() + f" exit {c['status']}" + ("" if ok else "  <-- UNEXPECTED"), str(c["rss"])]
        print(" | ".join(cells), flush=True)
    print("RESULT: CAMPAIGN COMPLETE" if not bad else f"RESULT: {bad} UNEXPECTED")
    return 0 if not bad else 1


if __name__ == "__main__":
    sys.exit(main())
