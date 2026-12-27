#!/usr/bin/env python3
"""Negative controls for a qualification suite: every listed wrong checker must make the suite fail.

  run_negative_controls.py KIND [--jobs N] [--only NAME]

A qualification suite that passes says the checker agrees with the oracle on
the suite's cases. It does not say the cases would notice a wrong checker.
tests/certificates/KIND/negative_controls.json lists wrong checkers, each a
replacement of one passage of tools/certcheck/eshkol_certcheck.py by another.
For each, this script writes the altered checker and the qualification suites
to a temporary directory and runs run_KIND_qualification.py there.

  convicted  the suite exits 1 and reports at least one failing case
  ESCAPED    the suite passes: its cases do not detect that fault
  STALE      the passage does not occur exactly once in the checker: the
             control no longer describes the checker and must be revised in
             the change that altered the passage

Prints "RESULT: ALL CONVICTED" iff every control is convicted; otherwise
"RESULT: FAILED" and exit status 1. Exit status 77 (skipped) where the pinned
sympy of the suites is absent. Nothing is written inside the source tree.
"""
import argparse, json, shutil, subprocess, sys, tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ORACLE_VERSION = "1.14.0"
try:
    import sympy as sp
except ImportError:
    print("SKIPPED: sympy is required by the qualification suites"); sys.exit(77)
if sp.__version__ != ORACLE_VERSION:
    print(f"SKIPPED: the suites are pinned to sympy {ORACLE_VERSION}; found {sp.__version__}"); sys.exit(77)

REPO = Path(__file__).resolve().parents[2]
CHECKER = REPO / "tools" / "certcheck" / "eshkol_certcheck.py"
SUITES = REPO / "tests" / "certificates"


def judge(control, kind, source, work):
    """Return (verdict, detail) for one wrong checker."""
    if source.count(control["old"]) != 1:
        return "STALE", f"the passage occurs {source.count(control['old'])} times in the checker"
    d = Path(work) / control["name"]
    (d / "tools" / "certcheck").mkdir(parents=True)
    (d / "tests" / "certificates").mkdir(parents=True)
    (d / "tools" / "certcheck" / "eshkol_certcheck.py").write_text(source.replace(control["old"], control["new"]))
    shutil.copy(CHECKER.parent / "tamper_suite.py", d / "tools" / "certcheck")
    for suite in SUITES.glob("run_*_qualification.py"):
        shutil.copy(suite, d / "tests" / "certificates")
    run = subprocess.run([sys.executable, "-B", str(d / "tests" / "certificates" / f"run_{kind}_qualification.py")],
                         capture_output=True, text=True)
    failing = [line for line in run.stdout.splitlines() if line.startswith("FAIL ")]
    if run.returncode == 1 and failing:
        return "convicted", f"{len(failing)} failing case(s); first: {failing[0][5:100]}"
    last = (run.stdout.strip().splitlines() or run.stderr.strip().splitlines() or ["no output"])[-1]
    return "ESCAPED", f"exit status {run.returncode}; {last[:100]}"


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("kind")
    ap.add_argument("--jobs", type=int, default=4, help="wrong checkers judged at a time (each run holds about 100 MiB)")
    ap.add_argument("--only", metavar="NAME", help="judge this control alone")
    args = ap.parse_args()
    listing = json.loads((SUITES / args.kind / "negative_controls.json").read_text())
    controls = [c for c in listing["controls"] if args.only in (None, c["name"])]
    names = [c["name"] for c in listing["controls"]]
    if len(set(names)) != len(names) or not controls:
        print("RESULT: FAILED (no control selected, or a control name is repeated)"); return 1
    source = CHECKER.read_text()
    with tempfile.TemporaryDirectory(prefix="negative-controls-") as work, ThreadPoolExecutor(max(1, args.jobs)) as pool:
        verdicts = list(pool.map(lambda c: judge(c, args.kind, source, work), controls))
    for control, (verdict, detail) in zip(controls, verdicts):
        print(f"{verdict:9} {control['name']}: {detail}")
    convicted = sum(v == "convicted" for v, _ in verdicts)
    print(f"controls: {len(controls)}, convicted: {convicted}")
    print("RESULT: ALL CONVICTED" if convicted == len(controls) else "RESULT: FAILED")
    return 0 if convicted == len(controls) else 1


if __name__ == "__main__":
    sys.exit(main())
