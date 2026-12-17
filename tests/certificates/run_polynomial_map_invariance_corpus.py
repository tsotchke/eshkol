#!/usr/bin/env python3
"""Replay of the stored polynomial_map_invariance corpus (standard library only).

  run_polynomial_map_invariance_corpus.py [CORPUS.json]

Every case of tests/certificates/polynomial_map_invariance/corpus.json carries a claim
and the verdict and failure identifier expected of the checker. The expected
verdicts of the "corpus" section were decided by sympy when the file was
written (run_polynomial_map_invariance_qualification.py --emit-corpus); this replay
needs no oracle, so it runs wherever python3 does. Prints "RESULT: ALL PASS"
iff every case met its expectation and both verdicts occur.
"""
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "tools" / "certcheck"))
import eshkol_certcheck as cc  # noqa: E402


def main():
    path = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).parent / "polynomial_map_invariance" / "corpus.json"
    doc = json.loads(path.read_text(encoding="utf-8"))
    if doc.get("schema") != "eshkol.polynomial_map_invariance.corpus.v1":
        print("RESULT: FAILED (corpus schema)")
        return 1
    failed, seen = 0, set()
    for case in doc["cases"]:
        verdict, detail = cc.check_claim(case["claim"])
        identifier = "" if verdict == "ACCEPTED" else detail.split(":")[0]
        ok = verdict == case["verdict"] and (not case["identifier"] or identifier == case["identifier"])
        seen.add(verdict)
        failed += not ok
        if not ok:
            print(f"FAIL {case['section']} {case['name']}: {verdict} {identifier}, wanted {case['verdict']} {case['identifier']}")
    print(f"corpus: {path.name}, oracle: {doc.get('oracle')}, cases: {len(doc['cases'])}, failed: {failed}")
    if failed or not {"ACCEPTED", "REJECTED"} <= seen:
        print("RESULT: FAILED")
        return 1
    print("RESULT: ALL PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
