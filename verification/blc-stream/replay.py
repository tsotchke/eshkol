"""Replay the source-to-BLC8 stream correspondence proofs. Requires Lean 4.35.0."""
import argparse
import hashlib
import json
import os

import lowering
import plans
import realizers
from pathlib import Path
import re
import shutil
import substitution
import subprocess
import sys
import tempfile

import resolution
import selective

HERE = Path(__file__).resolve().parent
MODEL = HERE.parent / "blc-memo"
LINK = HERE.parent / "blc-link"
ROWS = HERE.parents[1] / "tests" / "fixtures" / "blc" / "stream-rows.txt"
# Syntax imports Correspondence, which needs the preceding machine modules.
MODEL_MODULES = ("Lazy", "Heap", "Publication", "Lookup", "Observation", "Dispatch",
                 "Readback", "Correspondence", "Syntax")
MODULES = ("Stream", "Core", "Interaction", "Residual", "Filters", "Cursor", "Normalizer")
# The packed files are fixed inputs. Lean relates them to the resolved sources.
FILES = {
    "record0": ("2cfd588b12a7eb32434cabc47e3f499b335da4942a7abfc3af0af7073ae4868a", 1002),
    "p": ("ed8a5bfb86582b0ce06726a11534ef53697921df4c35c07cc02e6287c7fc164b", 1225),
    "q": ("3fa485559aa1d64851c2dbb691b99b3e42aaac58bfbfb6498c4449aa4d6550c1", 1000),
    "pq": ("f1cbc74c5c0a8e5c2e6ec420c6171bd47457fed7c804bfbce49c854f7fee7f42", 2233),
    "qp": ("c08a62b8072ef64484cf82971b3cb860661a5b915335473492374b1d22b13d65", 2233),
}
CORE = ["Quot.sound", "propext"]
CLASSICAL = ["Classical.choice", "Quot.sound", "propext"]
# The axiom report is pinned per theorem. Any difference fails the replay.
THEOREMS = {
    "DelayedStream.streaming_correct": ["propext"],
    "DelayedStream.cr_finishes_without_eof": CLASSICAL,
    "StreamCore.lowerScoped": CORE,
    "StreamCore.compileClosed": CORE,
    "StreamLink.completed_outputs_insufficient": CLASSICAL,
    "Residual.linkedResidual": CLASSICAL,
    "Residual.interactions": CLASSICAL,
    "Residual.lookTerminates": CLASSICAL,
    "Residual.productiveCursor": CLASSICAL,
    "Residual.requestCursor": CLASSICAL,
    "Residual.writeCursor": CLASSICAL,
    "Residual.internalResidual": CLASSICAL,
    "Residual.Normalizer.pCorrect": CLASSICAL,
    "Residual.Normalizer.qCorrect": CLASSICAL,
    "Residual.Normalizer.linkedCorrect": CLASSICAL,
    "pqArtifact": CLASSICAL,
    "qpArtifact": CLASSICAL,
    "pFileCorrect": CLASSICAL,
    "qFileCorrect": CLASSICAL,
    "pqFileCorrect": CLASSICAL,
    "pFileCursor": CLASSICAL,
    "qFileCursor": CLASSICAL,
    "pqFileCursor": CLASSICAL,
    "packedCorrespondence": CLASSICAL,
    "ModuleResolution.complete": CLASSICAL,
    "ModuleResolution.exportCorrespondence": CLASSICAL,
    "ModuleResolution.lowerLocal": CLASSICAL,
    "ModuleResolution.definitionSite": ["propext"],
    "ModuleResolution.importedBinding": ["propext"],
    "ModuleResolution.Controls.distinctProviders": ["propext"],
    "ModuleResolution.Controls.refusesWrongCapture": CLASSICAL,
    "ModuleResolution.Controls.moduleRefusals": ["propext"],
    "ModuleResolution.Controls.shadowAndDelay": ["propext"],
    "ModuleResolution.firstBinder": ["propext"],
    "ModuleResolution.uniqueGraph": CLASSICAL,
    "ModuleResolution.entrySound": CORE,
    "ModuleResolution.entryClosed": CORE,
    "record0FromModules": CLASSICAL,
    "record0Dependencies": CLASSICAL,
    "pFromModules": CLASSICAL,
    "pDependencies": CLASSICAL,
    "qFromModules": CLASSICAL,
    "qDependencies": CLASSICAL,
    "staleRefused": ["propext"],
    "missingTransitive": ["propext"],
    "renamePreservesCode": ["propext"],
    "changedImportedCode": ["propext"],
}


def fail(message):
    sys.exit(f"blc-stream replay: {message}")


def run(lean, arguments, work):
    return subprocess.run([lean, "-s", "65536", *arguments], cwd=work, text=True,
                          capture_output=True, env={**os.environ, "LEAN_PATH": str(work)},
                          timeout=3600)


def build(lean, work, module):
    done = run(lean, ["-o", module + ".olean", module + ".lean"], work)
    if done.returncode:
        fail(f"Lean rejected {module}:\n{done.stdout[-2000:]}{done.stderr[-2000:]}")


def read_files():
    files = {}
    for name, (digest, _) in FILES.items():
        data = (HERE / f"{name}.blc8").read_bytes()
        if hashlib.sha256(data).hexdigest() != digest:
            fail(f"{name}.blc8 differs from the reviewed file")
        files[name] = data
    return files


def artifact_proofs(files):
    """State every claim about the packed files. Lean checks each one in its kernel."""
    lines = ["import Normalizer",
             "open Verificatum.Link Verificatum.Syntax Verificatum.Lazy",
             "set_option maxRecDepth 40000", "set_option maxHeartbeats 4000000"]
    for name, data in files.items():
        lines.append(f"def {name}File : List UInt8 := {list(data)}")
        if name in ("p", "q", "record0"):
            lines.append(f"def {name} : Term := "
                         f"StreamCore.compileEntry StreamCore.source{name.capitalize()}")
            lines.append(f"theorem {name}Closed : inScope 0 {name} = true := rfl")
            lines.append(f"example : (wire {name}).length = {FILES[name][1]} := rfl")
        body = {"pq": "(link p q)", "qp": "(link q p)"}.get(name, name)
        if name in ("pq", "qp"):
            lines.append(f"example : (wire {body}).length = {FILES[name][1]} := rfl")
        lines.append(f"theorem {name}Bytes : {name}File = encodeBytes {body} := rfl")
    for first, second in (("p", "q"), ("q", "p")):
        linked = first + second
        lines.extend([
            f"theorem {linked}Artifact : linkBytes {first}File {second}File = some {linked}File := by",
            f"  rw [{first}Bytes, {second}Bytes, {linked}Bytes]",
            f"  exact linkBytes_correct {first}Closed {second}Closed"])
    for file, transform, theorem in (
        ("p", "DelayedStream.mapCut StreamLink.cr", "pCorrect"),
        ("q", "DelayedStream.throughCut StreamLink.lf", "qCorrect"),
        ("pq", "DelayedStream.denote DelayedStream.firstLine", "linkedCorrect"),
    ):
        term = "(link p q)" if file == "pq" else file
        closed = "(closedLink pClosed qClosed)" if file == "pq" else f"{file}Closed"
        lines.extend([
            f"theorem {file}FileCorrect : ∃ t, artifact (unpackBytes {file}File) = some t ∧",
            f"    StreamCore.StreamCorrect ({transform}) t := by",
            f"  refine ⟨{term}, ?_, Residual.Normalizer.{theorem}⟩",
            f"  rw [{file}Bytes, unpack_encode, packedRoundTrip {closed}]",
            f"theorem {file}FileCursor : ∃ t, artifact (unpackBytes {file}File) = some t ∧",
            f"    Residual.Related .{file} {{}} (StreamLink.subject t [] false) ∧",
            f"    ∀ port cursor, Residual.Related .{file} port cursor → ∀ r,",
            f"      StreamLink.Next 0 cursor r ↔ r = Residual.replyAt .{file} port := by",
            f"  refine ⟨{term}, ?_, Residual.initialCursor .{file}, "
            f"fun _ _ h => Residual.productiveCursor h⟩",
            f"  rw [{file}Bytes, unpack_encode, packedRoundTrip {closed}]"])
    lines.extend([
        "theorem packedCorrespondence : ∃ t, artifact (unpackBytes pqFile) = some t ∧",
        "    StreamLink.observation t = StreamLink.source StreamLink.cr StreamLink.lf := by",
        "  refine ⟨link p q, ?_, Residual.observations⟩",
        "  rw [pqBytes, unpack_encode, packedRoundTrip (closedLink pClosed qClosed)]"])
    return "\n".join(lines) + "\n"


def axiom_report(lean, work):
    lines = ["import ModuleArtifacts"] + [f"#print axioms {name}" for name in THEOREMS]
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


def must_reject(lean, work, reason, source):
    (work / "False.lean").write_text(source)
    if run(lean, ["False.lean"], work).returncode == 0:
        fail(f"Lean accepted {reason}")
    print(f"Rejected {reason}.", flush=True)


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
    files = read_files()
    with tempfile.TemporaryDirectory(prefix="blc-stream-") as tmp:
        work = Path(tmp)
        for directory, modules in ((MODEL, MODEL_MODULES), (LINK, ("Link",)), (HERE, MODULES)):
            for module in modules:
                shutil.copyfile(directory / f"{module}.lean", work / f"{module}.lean")
                build(lean, work, module)
        proofs = artifact_proofs(files)
        (work / "Artifacts.lean").write_text(proofs)
        build(lean, work, "Artifacts")
        print(f"Lean accepted {len(MODULES)} stream modules and the packed-file statements.",
              flush=True)

        # Resolve the named module sources and relate them to the same files.
        shutil.copyfile(HERE / "Resolution.lean", work / "Resolution.lean")
        build(lean, work, "Resolution")
        statements, digests = resolution.statements(work)
        (work / "ModuleArtifacts.lean").write_text(statements)
        build(lean, work, "ModuleArtifacts")
        for module, digest in sorted(digests.items()):
            print(f"module {module}: {digest}")
        (work / "Changed.lean").write_text(
            "import ModuleArtifacts\n#eval changedBytes.map (·.toNat)\n")
        done = run(lean, ["Changed.lean"], work)
        if done.returncode:
            fail(f"changed-predicate bytes unavailable:\n{done.stdout[-1000:]}{done.stderr[-1000:]}")
        changed_bytes = bytes(json.loads(done.stdout))
        if hashlib.sha256(changed_bytes).hexdigest() != resolution.CHANGED_Q_SHA256:
            fail("Lean's bytes for the changed predicate differ from the recorded compiler build")
        print(f"Lean accepted the resolver and all three module-to-file statements; the changed "
              f"predicate gives the recorded {len(changed_bytes)}-byte file.", flush=True)

        report = axiom_report(lean, work)
        for name, axioms in report.items():
            print(f"{name}: {', '.join(axioms) if axioms else 'no axioms'}")
        changed = [name for name in THEOREMS if report[name] != THEOREMS[name]]
        if changed:
            fail(f"axiom reports differ from the reviewed ones: {changed}")

        # Each altered statement is false. The kernel must refuse it.
        head = ("import Artifacts\nopen Verificatum.Link Verificatum.Syntax Verificatum.Lazy\n"
                "set_option maxRecDepth 40000\nset_option maxHeartbeats 4000000\n")
        changed = bytearray(files["p"])
        changed[40] ^= 1
        must_reject(lean, work, "a changed bit in the packed mapper", head +
                    f"example : ({list(changed)} : List UInt8) = encodeBytes p := rfl\n")
        must_reject(lean, work, "the two link orders as one artifact", head +
                    "example : linkBytes pFile qFile = some qpFile := by\n"
                    "  rw [pBytes, qBytes, qpBytes]\n"
                    "  exact linkBytes_correct pClosed qClosed\n")
        must_reject(lean, work, "a mapper one bit shorter", head +
                    f"example : (wire p).length = {FILES['p'][1] - 1} := rfl\n")
        modules = head.replace("import Artifacts", "import ModuleArtifacts")
        must_reject(lean, work, "the line reader as the NUL-record lowering", modules +
                    "open ModuleResolution StreamCore\n"
                    'example : encodeBytes (compileEntry (expand ((entry modules "record0" '
                    '"first-nul-record" 48).get (by decide)) [])) = qFile := by decide\n')
        must_reject(lean, work, "a stale import as resolved", modules +
                    "example : (qEntry stale).isSome = true := by decide\n")
        must_reject(lean, work, "a renamed export as the same graph", modules +
                    "example : qEntry modules = qEntry renamed := by decide\n")

        lowering.check(lean, work, build, run, must_reject, fail)
        selective.check(lean, work, build, run, must_reject, fail)

        # The native Eshkol gate trusts the committed rows. They must be exactly
        # what the specification produces.
        shutil.copyfile(HERE / "Rows.lean", work / "Rows.lean")
        build(lean, work, "Rows")
        (work / "Emit.lean").write_text("import Rows\n#eval StreamRows.emit\n")
        done = run(lean, ["Emit.lean"], work)
        if done.returncode:
            fail(f"row generation failed:\n{done.stdout[-2000:]}{done.stderr[-2000:]}")
        if done.stdout != ROWS.read_text():
            fail(f"{ROWS.relative_to(HERE.parents[1])} differs from the specification")
        print(f"Committed native rows match the specification: {len(done.stdout.splitlines())}.")
        realizers.check(lean, work, build, run, must_reject, fail)
        plans.check(lean, work, build, run, must_reject, fail)
        substitution.check(lean, work, build, run, must_reject, fail)
    print("BLC-STREAM REPLAY: PASS")


if __name__ == "__main__":
    main()
