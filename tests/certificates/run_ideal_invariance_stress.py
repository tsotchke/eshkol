#!/usr/bin/env python3
"""Resource stress campaign for the ideal_invariance checker (standard library only).

  run_ideal_invariance_stress.py [--memory-limit-mib N] [--only FAMILY]

Not a correctness suite and not registered with ctest: it measures. Each case
is one claim built to load one part of the arithmetic, checked in a child
process. For each it records the verdict and identifier, the checker's own
counters (term products, work units, estimated peak residence), the wall time
of the child, its peak resident set, and wall time per work unit. A second run
of every case under an address-space cap must give the same verdict or
INCONCLUSIVE; anything else is a containment failure.

Families:
  large-coefficients     products of long integers, lengths 64 to 4096 bits
  transient              products of long rationals that normalize to 1
  coprime-denominators   accumulation of fractions with pairwise coprime denominators
  accumulation           many products onto few monomials, common denominator
  cancellation           an accumulator built to full size and cancelled to zero
  expansion              products onto distinct monomials, to the term and residence limits
  mid-length             2^22 products with coefficient lengths chosen near the work limit
  refusal                inputs beyond a limit: time until the deterministic refusal

It is a sample, not a search: the globally worst admissible claim is not claimed.
Prints "RESULT: CAMPAIGN COMPLETE" iff every case gave its expected verdict
class and every capped run was contained.
"""
import argparse
import hashlib
import json
import resource
import subprocess
import sys
import tempfile
import time
from fractions import Fraction
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
CHECKER = REPO / "tools" / "certcheck" / "eshkol_certcheck.py"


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


def claim(names, gens, field, cof, label="stress"):
    return seal({"kind": "ideal_invariance", "label": label,
                 "inputs": {"schema": "ideal_invariance.v1", "ring": {"coefficients": "Q", "variables": list(names)},
                            "generators": gens, "field": field},
                 "output": {"t": "bool", "v": True}, "witness": {"cofactors": cof}, "premises": []})


def enc(c):
    c = Fraction(c)
    return {"t": "z", "v": str(c.numerator)} if c.denominator == 1 else {"t": "q", "n": str(c.numerator), "d": str(c.denominator)}


def poly(terms):
    """{exponent tuple: Fraction} -> canonical term list."""
    return [{"e": list(e), "c": enc(c)} for e, c in sorted(terms.items(), reverse=True) if c != 0]


def prime_power(p, bits):
    v = p
    while (v * p).bit_length() <= bits:
        v *= p
    return v


def true_claim(X0, g):
    """A true claim whose check multiplies X0 by g twice. Variables (t, ...), with t absent from X0 and g:
    generators f = t * g and g, field (X0, 0, ...), cofactors [[0, X0], [0, 0]]. X(f) = X0 * g, so the checker
    first accumulates X0 * g to its full size and then cancels all of it against the cofactor product X0 * g.
    Nothing is multiplied here, so a case costs the checker, not this script."""
    n = len(next(iter(g)))
    f = {(1,) + e[1:]: c for e, c in g.items()}
    zero = []
    return claim([f"v{i}" for i in range(n)], [poly(f), poly(g)], [poly(X0)] + [zero] * (n - 1),
                 [[zero, poly(X0)], [zero, zero]])


CASES = []


def case(family, name, builder, want):
    CASES.append((family, name, builder, want))


def grid(n, shape, coefficient, offset=1):
    """Terms over variables offset.., exponents below shape, in an n-variable ring; variable 0 is unused."""
    out = {}

    def walk(prefix, rest):
        if not rest:
            e = (0,) * offset + tuple(prefix)
            e = e + (0,) * (n - len(e))
            out[e] = coefficient(len(out))
            return
        for i in range(rest[0]):
            walk(prefix + [i], rest[1:])
    walk([], list(shape))
    return out


def build_cases():
    # large-coefficients: 64 x 64 products, distinct monomials, integer coefficients of the stated length.
    for bits in (64, 1024, 4096):
        c = (1 << (bits - 1)) + 12345
        case("large-coefficients", f"4096 products of {bits}-bit integers",
             lambda c=c: true_claim(grid(3, (64,), lambda k: c + k, 1), grid(3, (1, 64), lambda k: c - k, 1)), "ACCEPTED")
    # transient: (p/q) * (q/p) products; every product is 1 and they accumulate on shared monomials.
    for bits in (1024, 4000):
        p, q = prime_power(3, bits), prime_power(5, bits)
        case("transient", f"4096 products of {bits}-bit rationals that normalize to 1",
             lambda p=p, q=q: true_claim(grid(2, (64,), lambda k: Fraction(p, q), 1), grid(2, (64,), lambda k: Fraction(q, p), 1)), "ACCEPTED")
    # coprime-denominators: eight denominators each side, every pair coprime, all on one variable.
    primes = [3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41, 43, 47, 53, 59]
    for bits in (256, 900):
        da = [prime_power(p, bits) for p in primes[:8]]
        db = [prime_power(p, bits) for p in primes[8:]]
        case("coprime-denominators", f"8 x 8 products, pairwise coprime {bits}-bit denominators, sums of up to 8",
             lambda da=da, db=db: true_claim(grid(2, (8,), lambda k: Fraction(1, da[k]), 1), grid(2, (8,), lambda k: Fraction(1, db[k]), 1)), "ACCEPTED")
    da = [prime_power(p, 2000) for p in primes[:8]]
    db = [prime_power(p, 2000) for p in primes[8:]]
    case("coprime-denominators", "8 x 8 products, pairwise coprime 2000-bit denominators: sums exceed 16384 bits",
         lambda: true_claim(grid(2, (8,), lambda k: Fraction(1, da[k]), 1), grid(2, (8,), lambda k: Fraction(1, db[k]), 1)), "INCONCLUSIVE")
    # accumulation: two variables, 1024 x 1024 terms with one 512-bit denominator: 2^20 products onto 3969 monomials, twice.
    d = prime_power(7, 512)
    case("accumulation", "2 x 2^20 products onto 3969 monomials, 512-bit common denominator",
         lambda: true_claim(grid(3, (32, 32), lambda k: Fraction(2 * k + 1, d), 1), grid(3, (32, 32), lambda k: Fraction(3 * k + 2, d), 1)), "ACCEPTED")
    # cancellation: 65536 distinct monomials are accumulated and then every one is cancelled.
    case("cancellation", "65536 accumulated terms with 1024-bit coefficients, all cancelled by the cofactor product",
         lambda: true_claim(grid(5, (16, 16), lambda k: (1 << 1023) + k, 1), grid(5, (16, 16), lambda k: (1 << 1023) - k, 3)), "ACCEPTED")
    # expansion: 65536 distinct monomials at the intermediate-term limit, small and long coefficients.
    case("expansion", "65536 intermediate terms, small coefficients",
         lambda: true_claim(grid(5, (16, 16), lambda k: k + 1, 1), grid(5, (16, 16), lambda k: k + 2, 3)), "ACCEPTED")
    r = Fraction(prime_power(3, 1900), prime_power(5, 1900))
    case("expansion", "65536 retained products of 3800-bit rationals",
         lambda: true_claim(grid(5, (16, 16), lambda k: r, 1), grid(5, (16, 16), lambda k: r, 3)), "INCONCLUSIVE")
    # mid-length: 2^21 + 2^21 products at the term-product limit, coefficient lengths rising toward the work limit.
    for bits in (16, 64, 128, 180, 256):
        c = (1 << (bits - 1)) + 977
        dd = prime_power(11, bits)
        case("mid-length", f"2^22 products of rationals with {bits}-bit numerators and denominators onto 5985 monomials",
             lambda c=c, dd=dd: true_claim(grid(3, (64, 32), lambda k: Fraction(c + 11 * k + 1, dd), 1), grid(3, (32, 32), lambda k: Fraction(c - 11 * k - 1, dd), 1)),
             "ACCEPTED|INCONCLUSIVE")
    # mid-length with coprime denominators: every product has a new denominator, so every accumulation renormalizes.
    case("mid-length", "2^22 products, 48-bit numerators over distinct odd 48-bit denominators",
         lambda: true_claim(grid(3, (64, 32), lambda k: Fraction((1 << 47) + 2 * k + 1, (1 << 47) + 4 * k + 3), 1),
                            grid(3, (32, 32), lambda k: Fraction((1 << 47) - 2 * k - 1, (1 << 47) + 4 * k + 5), 1)), "ACCEPTED|INCONCLUSIVE")
    # refusal: far beyond a limit.
    case("refusal", "2 x 65536 products of 8192-bit rationals (work limit)",
         lambda: true_claim(grid(5, (16, 16), lambda k: Fraction(prime_power(3, 4090), prime_power(5, 4090)), 1),
                            grid(5, (16, 16), lambda k: Fraction(prime_power(7, 4090), prime_power(11, 4090)), 3)), "INCONCLUSIVE")
    case("refusal", "one coefficient of 1,000,000 digits",
         lambda: claim(["x"], [[{"e": [1], "c": {"t": "z", "v": "9" * 1000000}}]], [[]], [[[]]]), "INCONCLUSIVE")
    case("refusal", "a claim of 16 MiB",
         lambda: claim(["x"], [[{"e": [1], "c": {"t": "z", "v": "1"}}]], [[]], [[[]]], label="p" * (16 << 20)), "INCONCLUSIVE")


def run(c, extra=()):
    with tempfile.TemporaryDirectory() as d:
        f = Path(d) / "doc.json"
        f.write_text(canon({"schema": "eshkol.certificate.v1", "program": "stress", "claims": [c]}))
        size = f.stat().st_size
        t0 = time.time()
        p = subprocess.Popen([sys.executable, str(CHECKER), *extra, str(f)], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        out = p.communicate(timeout=3600)[0]
        wall = time.time() - t0
        status = p.returncode
    lines = [l.strip() for l in out.splitlines() if "kind=ideal_invariance" in l]
    line = lines[0] if lines else out.strip().splitlines()[-1]
    verdict = line.split()[0] if lines else ("INCONCLUSIVE" if "INCONCLUSIVE" in line else "REJECTED")
    ident = "" if verdict == "ACCEPTED" else (line.split(": ", 1)[1].split(":")[0] if lines else line[:70])
    counters = {k: int(v) for k, v in (w.split("=") for w in line.split() if w.startswith(("term_products=", "work=", "peak_residence=")))}
    return verdict, ident, counters, wall, status, size


def child_rss_mib(c):
    """Peak resident set of one uncapped check, from a fresh intermediate process so earlier children do not mask it."""
    code = ("import resource,subprocess,sys;subprocess.run([sys.executable,sys.argv[1],sys.argv[2]],stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL);"
            "print(resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss)")
    with tempfile.TemporaryDirectory() as d:
        f = Path(d) / "doc.json"
        f.write_text(canon({"schema": "eshkol.certificate.v1", "program": "stress", "claims": [c]}))
        return int(subprocess.run([sys.executable, "-c", code, str(CHECKER), str(f)], capture_output=True, text=True).stdout.strip()) // 1024


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--memory-limit-mib", type=int, default=512)
    ap.add_argument("--only")
    a = ap.parse_args()
    build_cases()
    bad = 0
    print("family | case | bytes | verdict | products | work | est. residence MiB | wall s | peak RSS MiB | ns per work unit | capped verdict")
    for family, name, builder, want in CASES:
        if a.only and a.only != family:
            continue
        t0 = time.time()
        c = builder()
        built = time.time() - t0
        verdict, ident, k, wall, status, size = run(c)
        rss = child_rss_mib(c)
        cv, ci, _, _, cstatus, _ = run(c, ("--memory-limit-mib", str(a.memory_limit_mib)))
        contained = (cv == verdict and cstatus == status) or (cv == "INCONCLUSIVE" and cstatus == 3)
        ok = verdict in want.split("|") and contained and status == {"ACCEPTED": 0, "REJECTED": 1, "INCONCLUSIVE": 3}[verdict]
        bad += not ok
        work = k.get("work")
        cells = [family, name, str(size), f"{verdict} {ident}".strip(), str(k.get("term_products", "-")), str(work if work is not None else "-"),
                 f"{k['peak_residence'] / 1048576:.2f}" if "peak_residence" in k else "-", f"{wall:.2f}", str(rss),
                 f"{wall * 1e9 / work:.1f}" if work else "-", f"{cv} {ci}".strip() + f" exit {cstatus}" + ("" if ok else "  <-- UNEXPECTED")]
        print(" | ".join(cells), flush=True)
    print("RESULT: CAMPAIGN COMPLETE" if not bad else f"RESULT: {bad} UNEXPECTED")
    return 0 if not bad else 1


if __name__ == "__main__":
    sys.exit(main())
