#!/usr/bin/env python3
"""Round trip for core.parametric_map_invariance: produce -> independent check -> admission by either route.

  run_parametric_map_invariance_roundtrip.py ESHKOL_RUN WORK_DIR [--aot BINARY LINK_DIR]

1. Runs tests/stdlib/parametric_map_invariance_test.esk with
   ESHKOL_PARAMETRIC_INVARIANCE_DOC set (JIT, or compiled ahead of time).
2. The checker accepts every claim of the document, in document order.
3. Every subject identifier the producer printed equals one computed here.
   A compact instance states no proposition; for it the identifier the
   producer printed is taken as the expectation that steps 4 to 6 test.
4. For every instance, expanded or compact: with its parent it is admitted under the subject of its
   proposition; without its parent it is not; with the parent in another
   document of the same invocation, earlier or later, it is not; a direct claim about the same proposition, where the
   producer wrote one, is admitted under the same subject.
5. Another instance of the same parent, though accepted, is not admitted under
   that subject.
6. Substitution: one value of each instance is altered and the claim sealed
   again. It is never admitted.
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
SOURCE = REPO / "tests" / "stdlib" / "parametric_map_invariance_test.esk"
PARENT, INSTANCE, DIRECT = "parametric_map_invariance", "polynomial_map_invariance_instance", "polynomial_map_invariance"
COMPACT = "polynomial_map_invariance_compact_instance"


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


SUBJECTS = {}   # evidence id of a compact instance -> the subject its producer stated


def subject(claim):
    if claim["kind"] == COMPACT:
        return SUBJECTS[claim["id"]]
    kind, inputs = (DIRECT, claim["inputs"]["proposition"]) if claim["kind"] == INSTANCE else (claim["kind"], claim["inputs"])
    return "sha256:" + hashlib.sha256(("eshkol.certificate.subject.v1:" + canon({"kind": kind, "inputs": inputs})).encode()).hexdigest()


def check(work, documents, *args):
    files = []
    for k, claims in enumerate(documents):
        f = work / f"check{k}.json"
        f.write_text(canon({"schema": "eshkol.certificate.v1", "program": "parametric_map_invariance_roundtrip", "claims": claims}))
        files.append(str(f))
    return run([sys.executable, str(CHECKER), *args, *files])


def fail(step, text=""):
    print(text[-3000:])
    print(f"RESULT: FAIL ({step})")
    return 1


def main():
    if len(sys.argv) < 3:
        print("usage: run_parametric_map_invariance_roundtrip.py ESHKOL_RUN WORK_DIR [--aot BINARY LINK_DIR]")
        return 2
    eshkol_run, work = sys.argv[1], Path(sys.argv[2])
    work.mkdir(parents=True, exist_ok=True)
    document = work / "parametric_map_invariance.json"
    started = time.time() - 1
    env = dict(os.environ)
    env.update({"ESHKOL_PARAMETRIC_INVARIANCE_DOC": str(document), "ESHKOL_PATH": str(REPO / "lib"), "ESHKOL_JIT_CACHE": "0"})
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
    if not (rc == 0 and "PASS: parametric_map_invariance_test" in out and document.exists() and document.stat().st_mtime >= started):
        return fail("produce", out)
    print(f"[1] produce: ok (exit {rc})")

    claims = json.loads(document.read_text(encoding="utf-8"))["claims"]
    parents = {c["id"]: c for c in claims if c["kind"] == PARENT}
    instances = [c for c in claims if c["kind"] in (INSTANCE, COMPACT)]
    compact = [c for c in claims if c["kind"] == COMPACT]
    directs = {subject(c): c for c in claims if c["kind"] == DIRECT}
    rc, text = run([sys.executable, str(CHECKER), str(document)])
    if not (rc == 0 and "RESULT: ALL ACCEPTED" in text and text.count("  ACCEPTED kind=") == len(claims) and parents and len(instances) >= 2 and directs):
        return fail("independent check", text)
    print(f"[2] independent check: {len(claims)} claims accepted ({len(parents)} parents, {len(instances)} instances, {len(directs)} direct)")

    printed = [line.split()[1:] for line in out.splitlines() if line.startswith("SUBJECT ") and len(line.split()) == 3]
    stated = dict(printed)
    # A compact instance states no proposition, so nothing here can recompute its subject from the claim.
    # The producer's statement is used as the expectation, and steps 4 and 5 show the checker derives exactly it.
    SUBJECTS.update({c["id"]: stated.get(c["label"]) for c in compact})
    if not compact or any(SUBJECTS[c["id"]] is None for c in compact):
        return fail("a subject printed for every compact instance", f"printed {printed}")
    computed = {c["label"]: subject(c) for c in claims}
    if not printed or any(computed.get(label) != sid for label, sid in printed):
        return fail("subject identifiers", f"printed {printed}")
    if not any(SUBJECTS[c["id"]] == subject(e) for c in compact for e in claims if e["kind"] == INSTANCE):
        return fail("a compact and an expanded instance of one subject")
    print(f"[3] subject identifiers: {len(printed)} printed by the producer, all recomputed")

    both = 0
    for inst in instances:
        sid, parent = subject(inst), parents.get(inst["witness"]["parent"]["evidence"])
        if parent is None:
            return fail("instance names a parent of the document", canon(inst["witness"]["parent"]))
        rc, text = check(work, [[parent, inst]], "--expect-subject", sid)
        if not (rc == 0 and "RESULT: ALL ACCEPTED" in text):
            return fail("admission with the parent", text)
        rc, text = check(work, [[parent], [inst]], "--expect-subject", sid)
        if not (rc == 1 and "dependency.missing" in text):
            return fail("refusal with the parent in an earlier document", text)
        rc, text = check(work, [[inst]], "--expect-subject", sid)
        if not (rc == 1 and "dependency.missing" in text and "subject.unestablished" in text):
            return fail("refusal without the parent", text)
        rc, text = check(work, [[inst], [parent]], "--expect-subject", sid)
        if not (rc == 1 and "dependency.missing" in text):
            return fail("refusal with the parent in a later document", text)
        if sid in directs:
            rc, text = check(work, [[directs[sid]]], "--expect-subject", sid)
            rc2, text2 = check(work, [[parent, inst, directs[sid]]], "--expect-subject", sid)
            if not (rc == 0 and rc2 == 0):
                return fail("admission of the direct claim under the same subject", text + text2)
            both += 1
    if both < 1:
        return fail("a subject established by both routes")
    print(f"[4] admission: {len(instances)} instances admitted with their parent and refused without; {both} subjects admitted by both routes")

    siblings = 0
    for inst in instances:
        for other in instances:
            if (other is not inst and subject(other) != subject(inst)
                    and other["witness"]["parent"]["evidence"] == inst["witness"]["parent"]["evidence"]):
                parent = parents[inst["witness"]["parent"]["evidence"]]
                rc, text = check(work, [[parent, other]], "--expect-subject", subject(inst))
                if not (rc == 1 and "subject.mismatch" in text):
                    return fail("refusal of another instance of the same parent", text)
                siblings += 1
    if siblings < 1:
        return fail("two instances of one parent")
    print(f"[5] valid but unexpected: {siblings} sibling instances accepted as mathematics and refused admission")

    altered = 0
    for inst in instances:
        if not inst["witness"]["substitution"]:
            continue
        parent = parents[inst["witness"]["parent"]["evidence"]]
        m = copy.deepcopy(inst)
        m["witness"]["substitution"][0] = {"t": "z", "v": "7919"}
        rc, text = check(work, [[parent, seal(m)]], "--expect-subject", subject(inst))
        if rc != 1 or "RESULT: ALL ACCEPTED" in text:
            return fail("resealed substitution", text)
        rc, text = check(work, [[parent, m]])
        if not (rc == 1 and "REJECTED" in text):
            return fail("unsealed edit", text)
        altered += 1
    print(f"[6] substitution: {altered} resealed and {altered} unsealed alterations, none admitted")
    print("RESULT: ALL PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
