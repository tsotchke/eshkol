"""Replay the BLC linking and framing proofs. Requires Lean 4.35.0."""
import argparse
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile

HERE = Path(__file__).resolve().parent
MODEL = HERE.parent / "blc-memo"
# Expected results for the core.blc_link gate, which runs without Lean.
ROWS = HERE.parents[1] / "tests/fixtures/blc/link-rows.txt"
# Syntax imports Correspondence, which needs the preceding machine modules.
MODEL_MODULES = ("Lazy", "Heap", "Publication", "Lookup", "Observation", "Dispatch",
                 "Readback", "Correspondence", "Syntax")
# The axiom report is pinned per theorem. Any difference fails the replay.
THEOREMS = {
    "closedLink": ["Quot.sound", "propext"],
    "composition": ["Quot.sound", "propext"],
    "compositionResult": ["Quot.sound", "propext"],
    "linkBits": ["Quot.sound", "propext"],
    "framing": ["Quot.sound", "propext"],
    "aligned": ["Quot.sound", "propext"],
    "packedRoundTrip": ["Quot.sound", "propext"],
    "unpack_encode": ["Classical.choice", "Quot.sound", "propext"],
    "byteFraming": ["Classical.choice", "Quot.sound", "propext"],
    "standalone": ["Quot.sound", "propext"],
    "rejectTrailing": ["Quot.sound", "propext"],
    "linkBytes_correct": ["Classical.choice", "Quot.sound", "propext"],
}
# Each change makes one control false. Lean must refuse every altered file.
FALSE_CONTROLS = (
    ("a changed octet of the linked artifact", "[0x10, 0xC9, 0x40]", "[0x10, 0xC8, 0x40]"),
    ("accepting a trailing octet",
     "artifact (unpackBytes [0x20, 0x00]) = none",
     "artifact (unpackBytes [0x20, 0x00]) = some identity"),
    ("accepting an open term",
     "artifact (unpackBytes [0x80]) = none",
     "artifact (unpackBytes [0x80]) = some (.var 0)"),
    ("a link costing seven bits", ".length = 19", ".length = 18"),
)


def fail(message):
    sys.exit(f"blc-link replay: {message}")


def run(lean, arguments, work):
    return subprocess.run([lean, *arguments], cwd=work, text=True, capture_output=True,
                          env={**os.environ, "LEAN_PATH": str(work)}, timeout=1800)


def build(lean, work, module):
    done = run(lean, ["-DwarningAsError=true", "-o", module + ".olean", module + ".lean"], work)
    if done.returncode:
        fail(f"Lean rejected {module}:\n{done.stdout[-2000:]}{done.stderr[-2000:]}")
    return done.stdout


def axiom_report(lean, work):
    lines = ["import Link"] + [f"#print axioms Verificatum.Link.{name}" for name in THEOREMS]
    (work / "Axioms.lean").write_text("\n".join(lines) + "\n")
    done = run(lean, ["Axioms.lean"], work)
    if done.returncode:
        fail(f"axiom report failed:\n{done.stdout[-2000:]}{done.stderr[-2000:]}")
    text = " ".join(done.stdout.split())
    report = {}
    for name in THEOREMS:
        full = re.escape(f"Verificatum.Link.{name}")
        if re.search(rf"'{full}' does not depend on any axioms", text):
            report[name] = []
            continue
        found = re.search(rf"'{full}' depends on axioms: \[([^\]]*)\]", text)
        if not found:
            fail(f"no axiom report for {name}")
        report[name] = sorted(a.strip() for a in found.group(1).split(","))
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lean", default="lean", help="Lean 4.35.0 executable")
    opts = parser.parse_args()
    lean = shutil.which(opts.lean)
    if not lean:
        parser.error(f"Lean executable unavailable: {opts.lean}")
    version = subprocess.check_output([lean, "--version"], text=True).strip()
    if "version 4.35.0," not in version:
        fail(f"requires Lean 4.35.0, found: {version}")
    with tempfile.TemporaryDirectory(prefix="blc-link-") as tmp:
        work = Path(tmp)
        for module in MODEL_MODULES:
            shutil.copyfile(MODEL / f"{module}.lean", work / f"{module}.lean")
            # The model is checked as blc-memo ships it; its own replay owns its warnings.
            done = run(lean, ["-o", module + ".olean", module + ".lean"], work)
            if done.returncode:
                fail(f"Lean rejected the blc-memo module {module}:\n{done.stderr[-2000:]}")
        for module in ("Link", "Controls", "Rows"):
            shutil.copyfile(HERE / f"{module}.lean", work / f"{module}.lean")
            build(lean, work, module)
        print(f"Lean accepted Link, Controls and Rows over {len(MODEL_MODULES)} blc-memo modules.")

        for name, axioms in axiom_report(lean, work).items():
            if axioms != THEOREMS[name]:
                fail(f"{name} depends on {axioms}; the reviewed report is {THEOREMS[name]}")
            print(f"{name}: {', '.join(axioms) if axioms else 'no axioms'}")

        controls = (HERE / "Controls.lean").read_text()
        for reason, original, altered in FALSE_CONTROLS:
            if controls.count(original) != 1:
                fail(f"control site changed: {original}")
            (work / "False.lean").write_text(controls.replace(original, altered))
            done = run(lean, ["False.lean"], work)
            if done.returncode == 0:
                fail(f"Lean accepted {reason}")
            # The refusal must come from evaluating the proposition.
            if "is false" not in done.stdout + done.stderr:
                fail(f"{reason} failed for another cause:\n{done.stdout[-1000:]}{done.stderr[-1000:]}")
            print(f"Rejected {reason}.")

        # The Eshkol gate trusts the committed rows. They must be exactly what
        # the Lean definitions produce.
        (work / "Emit.lean").write_text("import Rows\n#eval Verificatum.Link.Rows.emit\n")
        done = run(lean, ["Emit.lean"], work)
        if done.returncode:
            fail(f"row generation failed:\n{done.stdout[-2000:]}{done.stderr[-2000:]}")
        if done.stdout != ROWS.read_text():
            fail(f"{ROWS.relative_to(HERE.parents[1])} differs from the Lean definitions")
        print(f"Committed codec rows match the Lean definitions: {len(done.stdout.splitlines())}.")
    print("BLC-LINK REPLAY: PASS")


if __name__ == "__main__":
    main()
