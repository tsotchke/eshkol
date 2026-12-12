#!/usr/bin/env python3
"""Round trip for core.polynomial_map_invariance: produce -> independent check -> subject admission -> substitution.

  run_polynomial_map_invariance_roundtrip.py ESHKOL_RUN WORK_DIR [--aot BINARY LINK_DIR]

1. Runs tests/stdlib/polynomial_map_invariance_test.esk with ESHKOL_MAP_INVARIANCE_DOC
   set (JIT, or compiled ahead of time), so it writes its certificate document.
2. The checker accepts every claim, and every claim has an empty witness.
3. Every subject identifier the producer printed equals one computed here from
   the claim's inputs, with no code shared with the producer or the checker.
4. For every subject: the claims about it are admitted under --expect-subject;
   a claim about another subject, though accepted as mathematics, is refused.
5. Substitution: a component of the map of each claim is altered and the
   claim sealed again. Under the original expected subject it is never admitted.
Standard library only. Prints "RESULT: ALL PASS" on success.
"""
import copy
import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
CHECKER = REPO / "tools" / "certcheck" / "eshkol_certcheck.py"
SOURCE = REPO / "tests" / "stdlib" / "polynomial_map_invariance_test.esk"


def run(cmd, env=None):
    p = subprocess.run(cmd, env=env, capture_output=True, text=True, errors="replace", timeout=1200)
    return p.returncode, p.stdout + p.stderr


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


def subject(claim):
    text = "eshkol.certificate.subject.v1:" + canon({"kind": claim["kind"], "inputs": claim["inputs"]})
    return "sha256:" + hashlib.sha256(text.encode()).hexdigest()


def check(work, name, claims, *args):
    f = work / name
    f.write_text(canon({"schema": "eshkol.certificate.v1", "program": "polynomial_map_invariance_roundtrip", "claims": claims}))
    return run([sys.executable, str(CHECKER), *args, str(f)])


def fail(step, text=""):
    print(text[-3000:])
    print(f"RESULT: FAIL ({step})")
    return 1


def main():
    if len(sys.argv) < 3:
        print("usage: run_polynomial_map_invariance_roundtrip.py ESHKOL_RUN WORK_DIR [--aot BINARY LINK_DIR]")
        return 2
    eshkol_run, work = sys.argv[1], Path(sys.argv[2])
    work.mkdir(parents=True, exist_ok=True)
    document = work / "polynomial_map_invariance.json"
    started = time.time() - 1
    env = dict(os.environ)
    env.update({"ESHKOL_MAP_INVARIANCE_DOC": str(document), "ESHKOL_PATH": str(REPO / "lib"), "ESHKOL_JIT_CACHE": "0"})
    if "--aot" in sys.argv:
        i = sys.argv.index("--aot")
        binary, link_dir = sys.argv[i + 1], sys.argv[i + 2]
        rc, out = run([eshkol_run, "-O", "1", "-o", binary, str(SOURCE), f"-L{link_dir}"], env)
        if rc != 0:
            return fail("AOT compile", out)
        cmd = [binary]
    else:
        cmd = [eshkol_run, "-r", str(SOURCE)]
    rc, out = run(cmd, env)
    if not (rc == 0 and "PASS: polynomial_map_invariance_test" in out and document.exists() and document.stat().st_mtime >= started):
        return fail("produce", out)
    print(f"[1] produce: ok (exit {rc})")

    claims = json.loads(document.read_text(encoding="utf-8"))["claims"]
    rc, text = run([sys.executable, str(CHECKER), str(document)])
    if not (rc == 0 and "RESULT: ALL ACCEPTED" in text and text.count("  ACCEPTED kind=polynomial_map_invariance") == len(claims) and claims
            and all(c["witness"] == {} for c in claims)):
        return fail("independent check", text)
    print(f"[2] independent check: {len(claims)} claims accepted")

    by_subject = {}
    for c in claims:
        by_subject.setdefault(subject(c), []).append(c)
    printed = [line.split()[2] for line in out.splitlines() if line.startswith("SUBJECT ") and len(line.split()) == 3]
    if not printed or any(s not in by_subject for s in printed) or len(by_subject) < 2:
        return fail("subject identifiers", f"printed {printed}; computed {sorted(by_subject)}")
    print(f"[3] subject identifiers: {len(printed)} printed by the producer, all recomputed; {len(by_subject)} distinct subjects")

    for sid, own in by_subject.items():
        rc, text = check(work, "own.json", own, "--expect-subject", sid)
        if not (rc == 0 and "RESULT: ALL ACCEPTED" in text):
            return fail("admission of the expected subject", text)
        other = next(c for s, cs in by_subject.items() if s != sid for c in cs)
        rc, text = check(work, "other.json", [other], "--expect-subject", sid)
        if not (rc == 1 and "SUBJECT-MISMATCH" in text and "ACCEPTED" not in text.replace("RESULT: ALL ACCEPTED", "")):
            return fail("refusal of another subject", text)
        rc, text = check(work, "mixed.json", own + [other], "--expect-subject", sid)
        if not (rc == 1 and "subject.mismatch" in text):
            return fail("refusal of a mixed document", text)
    print(f"[4] expected-subject admission: {len(by_subject)} subjects admitted, substituted subjects refused")

    altered = 0
    for c in claims:
        sid = subject(c)
        m = copy.deepcopy(c)
        component = next(t for t in m["inputs"]["map"] if t)
        component[0]["c"] = {"t": "z", "v": "7919"}
        rc, text = check(work, "resealed.json", [seal(m)], "--expect-subject", sid)
        if rc != 1 or "RESULT: ALL ACCEPTED" in text:
            return fail("resealed substitution", text)
        rc, text = check(work, "unsealed.json", [m])
        if not (rc == 1 and "REJECTED" in text):
            return fail("unsealed edit", text)
        altered += 1
    print(f"[5] substitution: {altered} resealed and {altered} unsealed alterations, none admitted")
    print("RESULT: ALL PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
