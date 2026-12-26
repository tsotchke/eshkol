"""Replay the CRC-32 checkpoint observability proofs. Requires Lean 4.35.0."""
import argparse
import hashlib
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import zlib

HERE = Path(__file__).resolve().parent
FIXTURES = HERE.parents[1] / "tests" / "fixtures" / "blc"
ROWS = FIXTURES / "crc-rows.txt"
RESIDUAL_BITS = FIXTURES / "crc-residual.txt"
# The residual receiver is a fixed input, compiled from residual.esk by an
# external compiler.
RESIDUAL_SHA256 = "21bdf421dae5894a91020286056a9ee5a52b1576776f8dc9929537f9ab660be2"
# The histories of Rows.lean, for the independent checksum comparison.
HISTORIES = (bytes(4), bytes.fromhex("6e2bacd8"), b"", b"123456789", bytes(range(256)))
CORE = ["Quot.sound", "propext"]
CLASSICAL = ["Classical.choice", "Quot.sound", "propext"]
# The axiom report is pinned per theorem. Any difference fails the replay.
THEOREMS = {
    "CRCCheckpoint.System.run_difference": CORE,
    "CRCCheckpoint.System.output_difference": CORE,
    "CRCCheckpoint.System.equivalent_iff_kernel": CORE,
    "CRCCheckpoint.System.eof_checkpoint": CORE,
    "CRCCheckpoint.System.equivalent_iff_checkpoint": CORE,
    "CRCCheckpoint.System.advance_checkpoint": CORE,
    "CRCCheckpoint.System.reconstruct": CORE,
    "CRCCheckpoint.System.fixed_width_minimum": CLASSICAL,
    "CRCCheckpoint.IEEE.ticks_linear": CORE,
    "CRCCheckpoint.IEEE.byte_recurrence": CORE,
    "CRCCheckpoint.IEEE.same_at_seven": CORE,
    "CRCCheckpoint.IEEE.separated_at_eight": CORE,
    "CRCCheckpoint.IEEE.register_units": CORE,
    "CRCCheckpoint.IEEE.future_units": CORE,
    "CRCCheckpoint.IEEE.reach_xor": CLASSICAL,
    "CRCCheckpoint.IEEE.shift_xor": CLASSICAL,
    "CRCCheckpoint.IEEE.shift_zero": CORE,
    "CRCCheckpoint.IEEE.future_unit": CORE,
    "CRCCheckpoint.IEEE.select_shift": CLASSICAL,
    "CRCCheckpoint.IEEE.realized": CLASSICAL,
    "CRCCheckpoint.IEEE.width_lower": CLASSICAL,
    "CRCCheckpoint.IEEE.width_attained": CORE,
    "CRCCheckpoint.IEEE.checkpoint_width": CLASSICAL,
    "CRCCheckpoint.Widening.width_exact": CLASSICAL,
    "CRCCheckpoint.Widening.project_join": CORE,
    "CRCCheckpoint.Widening.discarded_join": CORE,
    "CRCCheckpoint.Widening.join_project": CORE,
    "CRCCheckpoint.Widening.fiber_minimum": CLASSICAL,
}


def fail(message):
    sys.exit(f"crc-checkpoint replay: {message}")


def run(lean, arguments, work):
    return subprocess.run([lean, *arguments], cwd=work, text=True, capture_output=True,
                          env={**os.environ, "LEAN_PATH": str(work)}, timeout=3600)


def build(lean, work, module):
    shutil.copyfile(HERE / f"{module}.lean", work / f"{module}.lean")
    done = run(lean, ["-DwarningAsError=true", "-o", module + ".olean", module + ".lean"], work)
    if done.returncode:
        fail(f"Lean rejected {module}:\n{done.stdout[-2000:]}{done.stderr[-2000:]}")


def axiom_report(lean, work):
    lines = ["import Observability"] + [f"#print axioms {name}" for name in THEOREMS]
    (work / "Axioms.lean").write_text("\n".join(lines) + "\n")
    done = run(lean, ["Axioms.lean"], work)
    if done.returncode:
        fail(f"axiom report failed:\n{done.stdout[-2000:]}{done.stderr[-2000:]}")
    text = " ".join(done.stdout.split())
    report = {}
    for name in THEOREMS:
        full = re.escape(name)
        if re.search(rf"'{full}' does not depend on any axioms", text):
            report[name] = []
            continue
        found = re.search(rf"'{full}' depends on axioms: \[([^\]]*)\]", text)
        if not found:
            fail(f"no axiom report for {name}")
        report[name] = sorted(a.strip() for a in found.group(1).split(","))
    return report


def term_bits(data):
    """The bits of the one term at the start of a packed file."""
    bits = "".join(f"{octet:08b}" for octet in data)
    position, pending = 0, 1
    while pending:
        if bits[position] == "1":
            position = bits.index("0", position) + 1
            pending -= 1
        elif bits[position + 1] == "0":
            position += 2
        else:
            position += 2
            pending += 1
    if len(bits) - position >= 8 or "1" in bits[position:]:
        fail("residual.blc8 has trailing input")
    return bits[:position]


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
    with tempfile.TemporaryDirectory(prefix="crc-checkpoint-") as tmp:
        work = Path(tmp)
        build(lean, work, "Observability")
        build(lean, work, "Rows")
        print("Lean accepted Observability and Rows.", flush=True)

        report = axiom_report(lean, work)
        for name, axioms in report.items():
            print(f"{name}: {', '.join(axioms) if axioms else 'no axioms'}")
        changed = [name for name in THEOREMS if report[name] != THEOREMS[name]]
        if changed:
            fail(f"axiom reports differ from the reviewed ones: {changed}")

        head = ("import Observability\nopen CRCCheckpoint CRCCheckpoint.IEEE\n"
                "set_option maxRecDepth 8192\n")
        # A sound encoder of w bits for allowance B, obtained from the width theorem.
        sound = ("example : ∃ encode : List Byte → Fin (2^{w}), ∀ u v, encode u = encode v →\n"
                 "    crc.Equivalent {B} (crc.run initial u) (crc.run initial v) :=\n"
                 "  (checkpoint_width {B} {w}).mpr (by decide)\n")
        # The true counterparts must be accepted, so a refusal is about the claim.
        (work / "True.lean").write_text(
            head + "example : crc.probe leftHistory 8 ≠ crc.probe rightHistory 8 := by decide\n"
            "example : crc.probe leftHistory 7 = crc.probe rightHistory 7 := by decide\n"
            "example : Widening.width 7 = 8 := by decide\n"
            "example : Widening.width 40 = 32 := by decide\n"
            + sound.format(B=7, w=8) + sound.format(B=40, w=32))
        done = run(lean, ["True.lean"], work)
        if done.returncode:
            fail(f"Lean refused the true counterparts:\n{done.stdout[-2000:]}{done.stderr[-2000:]}")
        for reason, statement in (
            ("the two histories as equal at allowance eight",
             "example : crc.probe leftHistory 8 = crc.probe rightHistory 8 := by decide\n"),
            ("the two histories as separated within allowance seven",
             "example : crc.probe leftHistory 7 ≠ crc.probe rightHistory 7 := by decide\n"),
            ("a seven-bit checkpoint at allowance seven",
             "example : Widening.width 7 = 7 := by decide\n"),
            ("a checkpoint wider than the register",
             "example : Widening.width 40 = 41 := by decide\n"),
            ("a sound seven-bit encoder at allowance seven", sound.format(B=7, w=7)),
            ("a sound 31-bit encoder at allowance forty", sound.format(B=40, w=31)),
        ):
            (work / "False.lean").write_text(head + statement)
            if run(lean, ["False.lean"], work).returncode == 0:
                fail(f"Lean accepted {reason}")
            print(f"Rejected {reason}.", flush=True)

        # The Eshkol gate trusts the committed rows. They must be exactly what
        # the Lean model produces.
        (work / "Emit.lean").write_text("import Rows\n#eval CRCCheckpoint.Rows.emit\n")
        done = run(lean, ["Emit.lean"], work)
        if done.returncode:
            fail(f"row generation failed:\n{done.stdout[-2000:]}{done.stderr[-2000:]}")
        if done.stdout != ROWS.read_text():
            fail(f"{ROWS.relative_to(HERE.parents[1])} differs from the Lean model")
        rows = done.stdout.splitlines()
        print(f"Committed checkpoint rows match the Lean model: {len(rows)}.")

    # An independent CRC-32 must give the same checkpoint and the same answer.
    for row in rows:
        found = re.fullmatch(r"\(crc (\d+) (\d+) (\d+) \(([\d ]*)\) ([01])\)", row)
        if not found:
            fail(f"malformed row: {row}")
        history = HISTORIES[int(found[1])]
        suffix = bytes(map(int, found[4].split()))
        checkpoint = sum((zlib.crc32(history + bytes(k)) & 1) << k
                         for k in range(int(found[2]) + 1))
        if checkpoint != int(found[3]) or zlib.crc32(history + suffix) & 1 != int(found[5]):
            fail(f"zlib disagrees with the Lean model: {row}")
    print(f"zlib CRC-32 agrees with the Lean model on every row: {len(rows)}.")

    data = (HERE / "residual.blc8").read_bytes()
    if hashlib.sha256(data).hexdigest() != RESIDUAL_SHA256:
        fail("residual.blc8 differs from the reviewed file")
    if RESIDUAL_BITS.read_text() != f'"{term_bits(data)}"\n':
        fail(f"{RESIDUAL_BITS.relative_to(HERE.parents[1])} differs from residual.blc8")
    print(f"Committed residual term equals residual.blc8: {len(term_bits(data))} bits.")
    print("CRC-CHECKPOINT REPLAY: PASS")


if __name__ == "__main__":
    main()
