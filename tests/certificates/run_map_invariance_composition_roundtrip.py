#!/usr/bin/env python3
"""Round trip for core.map_invariance_composition: produce -> independent check -> admission.

  run_map_invariance_composition_roundtrip.py ESHKOL_RUN WORK_DIR [--aot BINARY LINK_DIR]

1. Runs tests/stdlib/map_invariance_composition_test.esk with
   ESHKOL_COMPOSITION_DOC set (JIT, or compiled ahead of time).
2. The checker accepts every claim of the document, in document order.
3. Every subject identifier the producer printed equals the one the checker
   reports for the claim of that label.
4. For every composition: with the claims it depends on, directly or through
   its premises, it is admitted under its subject; without one premise it is
   not; with its premises in an earlier document it is not; a direct claim
   about the same proposition, where the producer wrote one, is admitted
   under the same subject.
5. Another accepted composition is not admitted under that subject, whether
   or not it is built on evidence of that subject.
6. The premises of each composition are exchanged and the claim sealed again:
   it is admitted only if the checker itself accepts the exchanged claim
   (the maps commute); one coefficient of the stated composite is altered and
   the claim sealed again: never admitted.
Standard library only. Prints "RESULT: ALL PASS" on success.
"""
import copy
import hashlib
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
CHECKER = REPO / "tools" / "certcheck" / "eshkol_certcheck.py"
SOURCE = REPO / "tests" / "stdlib" / "map_invariance_composition_test.esk"
KIND, DIRECT = "polynomial_map_invariance_composition", "polynomial_map_invariance"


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
    inputs = claim["inputs"] if claim["kind"] == DIRECT else claim["inputs"]["proposition"]
    return "sha256:" + hashlib.sha256(("eshkol.certificate.subject.v1:" + canon({"kind": DIRECT, "inputs": inputs})).encode()).hexdigest()


def needs(claim):
    w = claim["witness"]
    if claim["kind"] == KIND:
        return [w["first"]["evidence"], w["second"]["evidence"]]
    return [w["parent"]["evidence"]] if isinstance(w, dict) and "parent" in w else []


def closure(claim, by_id, order):
    """The claims a claim depends on, in document order, then the claim."""
    seen, stack = set(), [claim["id"]]
    while stack:
        i = stack.pop()
        if i not in seen:
            seen.add(i)
            stack.extend(needs(by_id[i]))
    return [c for c in order if c["id"] in seen]


def check(work, documents, *args):
    files = []
    for k, claims in enumerate(documents):
        f = work / f"check{k}.json"
        f.write_text(canon({"schema": "eshkol.certificate.v1", "program": "map_invariance_composition_roundtrip", "claims": claims}))
        files.append(str(f))
    return run([sys.executable, str(CHECKER), *args, *files])


def fail(step, text=""):
    print(text[-3000:])
    print(f"RESULT: FAIL ({step})")
    return 1


def main():
    if len(sys.argv) < 3:
        print("usage: run_map_invariance_composition_roundtrip.py ESHKOL_RUN WORK_DIR [--aot BINARY LINK_DIR]")
        return 2
    eshkol_run, work = sys.argv[1], Path(sys.argv[2])
    work.mkdir(parents=True, exist_ok=True)
    document = work / "map_invariance_composition.json"
    started = time.time() - 1
    env = dict(os.environ)
    env.update({"ESHKOL_COMPOSITION_DOC": str(document), "ESHKOL_PATH": str(REPO / "lib"), "ESHKOL_JIT_CACHE": "0"})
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
    if not (rc == 0 and "PASS: map_invariance_composition_test" in out and document.exists() and document.stat().st_mtime >= started):
        return fail("produce", out)
    print(f"[1] produce: ok (exit {rc})")

    claims = json.loads(document.read_text(encoding="utf-8"))["claims"]
    by_id = {c["id"]: c for c in claims}
    comps = [c for c in claims if c["kind"] == KIND]
    directs = {subject(c): c for c in claims if c["kind"] == DIRECT}
    rc, text = run([sys.executable, str(CHECKER), str(document)])
    if not (rc == 0 and "RESULT: ALL ACCEPTED" in text and text.count("  ACCEPTED kind=") == len(claims) and len(comps) >= 4):
        return fail("independent check", text)
    nested = sum(1 for c in comps if any(by_id[i]["kind"] == KIND for i in needs(c)))
    if nested < 1:
        return fail("a nested composition")
    print(f"[2] independent check: {len(claims)} claims accepted ({len(comps)} compositions, {nested} nested)")

    reported = {}
    for line in text.splitlines():
        m = re.search(r"label='([^']*)'.*subject=(sha256:[0-9a-f]{64})", line)
        if m:
            reported[m.group(1)] = m.group(2)
    printed = [line.split()[1:] for line in out.splitlines() if line.startswith("SUBJECT ") and len(line.split()) == 3]
    if not printed or any(reported.get(label) != sid for label, sid in printed):
        return fail("subject identifiers", f"printed {printed} reported {reported}")
    if any(reported.get(c["label"]) != subject(c) for c in comps):
        return fail("reported subject of a composition is that of its stated proposition")
    print(f"[3] subject identifiers: {len(printed)} printed by the producer, all equal to the checker's")

    both = 0
    for c in comps:
        sid, chain = subject(c), closure(c, by_id, claims)
        rc, text = check(work, [chain], "--expect-subject", sid)
        if not (rc == 0 and "RESULT: ALL ACCEPTED" in text):
            return fail("admission with its dependencies", text)
        rc, text = check(work, [chain[:-1], [c]], "--expect-subject", sid)
        if not (rc == 1 and "dependency.missing" in text):
            return fail("refusal with the premises in an earlier document", text)
        for premise in set(needs(c)):
            rc, text = check(work, [[x for x in chain if x["id"] != premise]], "--expect-subject", sid)
            if not (rc == 1 and "dependency.missing" in text and "subject.unestablished" in text):
                return fail("refusal without a premise", text)
        if sid in directs:
            rc, text = check(work, [chain + [directs[sid]]], "--expect-subject", sid)
            if rc != 0:
                return fail("admission of the direct claim under the same subject", text)
            both += 1
    if both < 1:
        return fail("a subject established by composition and directly")
    print(f"[4] admission: {len(comps)} compositions admitted with their dependencies and refused without; {both} subjects also admitted directly")

    others = within = 0
    for c in comps:
        for other in comps:
            if subject(other) != subject(c):
                chain = closure(other, by_id, claims)
                rc, text = check(work, [chain], "--expect-subject", subject(c))
                # Where the other composition is built on evidence about the expected subject, that subject
                # is established by the premise; the run still fails, because the other composition is unrelated.
                established = any(reported.get(x["label"]) == subject(c) for x in chain)
                if not (rc == 1 and "subject.mismatch" in text and ("subject.unestablished" in text) != established):
                    return fail("refusal of another composition", text)
                others += 1
                within += established
    if others < 1:
        return fail("two compositions of different subjects")
    if within < 1 or within == others:
        return fail("both an unrelated composition and one built on the expected subject")
    print(f"[5] valid but unexpected: {others} other compositions accepted as mathematics and refused admission "
          f"({within} of them built on evidence of the expected subject)")

    exchanged = commuting = altered = 0
    for c in comps:
        sid, chain = subject(c), closure(c, by_id, claims)
        m = copy.deepcopy(c)
        m["witness"] = {"first": c["witness"]["second"], "second": c["witness"]["first"]}
        m = seal(m)
        if m["id"] != c["id"]:
            rc, text = check(work, [chain[:-1] + [m]], "--expect-subject", sid)
            rc0, text0 = check(work, [chain[:-1] + [m]])
            if (rc == 0) != (rc0 == 0) or (rc != 0 and "invalid.composite-mismatch" not in text):
                return fail("exchanged premises", text + text0)
            exchanged += 1
            commuting += rc == 0
        m = copy.deepcopy(c)
        m["inputs"]["proposition"]["map"][0][0]["c"] = {"t": "z", "v": "7919"}
        m = seal(m)
        rc, text = check(work, [chain[:-1] + [m]], "--expect-subject", sid)
        rc1, text1 = check(work, [chain[:-1] + [m]], "--expect-subject", subject(m))
        if not (rc == 1 and rc1 == 1 and "invalid.composite-mismatch" in text1):
            return fail("altered composite", text + text1)
        altered += 1
    if exchanged - commuting < 1:
        return fail("an exchanged composition of non-commuting maps")
    print(f"[6] order and composite: {exchanged} exchanged ({commuting} commute and are accepted, {exchanged - commuting} refused); {altered} altered composites, none admitted")
    print("RESULT: ALL PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
