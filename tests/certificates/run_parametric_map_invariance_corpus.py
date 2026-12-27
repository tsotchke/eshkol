#!/usr/bin/env python3
"""Replay of the stored corpus of parametric map-invariance scenarios (standard library only).

  run_parametric_map_invariance_corpus.py [CORPUS.json]

Every case of tests/certificates/parametric_map_invariance/corpus.json is a
sequence of claims checked in order in one run (one registry of accepted
parents), with the verdict and failure identifier expected of each. The
expectations were decided by sympy when the file was written
(run_parametric_map_invariance_qualification.py --emit-corpus); this replay
needs no oracle. Prints "RESULT: ALL PASS" iff every step met its expectation
and accepted and rejected steps both occur.
"""
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "tools" / "certcheck"))
import eshkol_certcheck as cc  # noqa: E402


def main():
    path = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).parent / "parametric_map_invariance" / "corpus.json"
    doc = json.loads(path.read_text(encoding="utf-8"))
    if doc.get("schema") != "eshkol.parametric_map_invariance.corpus.v1":
        print("RESULT: FAILED (corpus schema)")
        return 1
    failed, steps, seen = 0, 0, set()
    for case in doc["cases"]:
        registry = cc.ParentRegistry()
        for k, step in enumerate(case["steps"]):
            verdict, detail = cc.check_claim(step["claim"], None, registry)
            identifier = "" if verdict == "ACCEPTED" else detail.split(":")[0]
            ok = verdict == step["verdict"] and (not step["identifier"] or identifier == step["identifier"])
            seen.add(verdict)
            steps += 1
            failed += not ok
            if not ok:
                print(f"FAIL {case['section']} {case['name']} step {k}: {verdict} {identifier}, wanted {step['verdict']} {step['identifier']}")
    print(f"corpus: {path.name}, oracle: {doc.get('oracle')}, cases: {len(doc['cases'])}, steps: {steps}, failed: {failed}")
    if failed or not {"ACCEPTED", "REJECTED", "INCONCLUSIVE"} <= seen:
        print("RESULT: FAILED")
        return 1
    print("RESULT: ALL PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
