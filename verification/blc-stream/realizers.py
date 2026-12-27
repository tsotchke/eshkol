"""Statements about the packed higher-order stream constructors and callbacks.

Binds the files in realizers/ to the Lean terms the realization theorems are
about, has Lean apply constructor files to callback files, and states the
all-prefix correspondence of each application.
"""
import hashlib
import json
from pathlib import Path
import re
import shutil

HERE = Path(__file__).resolve().parent
FILES = HERE / "realizers"
ROWS = HERE.parents[1] / "tests" / "fixtures" / "blc" / "realizer-rows.txt"
# Fixed inputs. The constructors are the packed Lean definitions. The callbacks
# other than zero were compiled separately. Zero encodes the constant byte 0.
DELIVERED = {
    "map": ("Map", "9f0fe205cc84f66314468871613e05b4407a77cfb656047ea334ff1e3490522b"),
    "through": ("Through", "90f45e96195a53099599e1486317f6903acab0010b8f5e31a525e6f245332121"),
    "compose": ("Compose", "bcd20a749203f6b662b472f95f21af627500660f5d8e4e84cdfc546c9bcce1f8"),
    "identity": ("Providers.identity",
                 "36a9e7f1c95b82ffb99743e0c5c4ce95d83c9a430aac59f84ef3cbfab6145068"),
    "flip-high": ("Providers.flipHigh",
                  "58e612db34c070c210706e369c72000daf93fd42d4f444f616894ecb7ede0c2a"),
    "low-half": ("Providers.lowHalf",
                 "d35ae90059bb78cbd3c17caf71f627736f5b44b03b72e30b660c7ba62963fa71"),
    "diverge": ("Providers.diverge",
                "fcf81d3132e128ac91fcc90529863db0e31d4523c4cd1e4026a15cc13ad66b59"),
    "zero": ("Providers.zero", "c523534d8fa34a3ed6a26487f864ca9eba37199950df6a071271fcb55afb8e29"),
}
# Operator file, operand file, and the digest of the application Lean must produce.
APPLICATIONS = {
    "mapped-id": ("map", "identity",
                  "07b42861d0592fed663fe3dc70cf366e596a6da298229aa305f26ad89566c573"),
    "mapped-flip": ("map", "flip-high",
                    "ec70e6f213b280d64797b303f1da87d38a876c954581e01a65fe95fb7a4c90d7"),
    "prefix-low": ("through", "low-half",
                   "3ede85d2e3f848d65469e839d279514557d4050761f0b8c576f0876c9345e4a8"),
    "compose-flip": ("compose", "flip-high",
                     "54dff6aa2ced4fbf9a3f3ad0185b1791464c77506387f1970cff83a82ab77a09"),
    "double-flip": ("compose-flip", "flip-high",
                    "5859a92e792732320fcaf65b755c8ba3703be47cf7268e89e4b194f0707fe584"),
    "mapped-double": ("map", "double-flip",
                      "3f8a9ac73d6e17434a2ccc7fe8984a48fd52ff8a3f44d2225d5235ad67d7e5f2"),
    "mapped-diverge": ("map", "diverge",
                       "1a51b82fff06753ebc090eb8e5e323eefa4f90e99f7821c7082c9b0f1b0b1352"),
    "compose-zero": ("compose", "zero",
                     "356a40a903590fe865085d19ce2ab967f27c4208c28d638ec44a340d16496d3a"),
    "zero-then-flip": ("compose-flip", "zero",
                       "70478e4792d1a5b50c253629cac3a15c5fc3064c4f044ef93e93fd88d1e99096"),
    "flip-then-zero": ("compose-zero", "flip-high",
                       "39fbc15af96001755ece7d1212f72ddf136a926565aaf61005bb215dbb929d10"),
    "mapped-zero-then-flip": ("map", "zero-then-flip",
                              "f18df87ad59cdd4e4a8b83eb326afca38c9ed307a95a450415be4c4a4dad0be7"),
    "mapped-flip-then-zero": ("map", "flip-then-zero",
                              "293e0c2a6984749d82b21cb104f048246722baa1c9cd388db09df1bb1c35c4e9"),
}
CORRECT = (
    ("mapped_id", "mapCut id", "map_realizes id _ (by rfl) (fun _ => Providers.idOK)"),
    ("mapped_flip", "mapCut Providers.flip",
     "map_realizes _ _ (by rfl) (fun _ => Providers.flipOK)"),
    ("prefix_low", "throughCut Providers.low",
     "through_realizes _ _ (by rfl) (fun _ => Providers.lowOK)"),
    ("mapped_double", "mapCut (Providers.flip ∘ Providers.flip)",
     "map_realizes _ _ (by rfl) (fun _ => composeCallback _ _ "
     "(fun _ => Providers.flipOK) (fun _ => Providers.flipOK))"),
    ("mapped_zero_then_flip", "mapCut (Providers.flip ∘ (fun _ => 0))",
     "map_realizes _ _ (by rfl) (fun _ => composeCallback _ _ "
     "(fun _ => Providers.zeroOK) (fun _ => Providers.flipOK))"),
    ("mapped_flip_then_zero", "mapCut ((fun _ => 0) ∘ Providers.flip)",
     "map_realizes _ _ (by rfl) (fun _ => composeCallback _ _ "
     "(fun _ => Providers.flipOK) (fun _ => Providers.zeroOK))"),
)
CORE = ["Quot.sound", "propext"]
CLASSICAL = ["Classical.choice", "Quot.sound", "propext"]
# The axiom report is pinned per name. Any difference fails the replay. The
# first four are executable definitions; the rest are theorems.
AXIOMS = {
    "StreamRealizers.Map": [],
    "StreamRealizers.Through": [],
    "StreamRealizers.Compose": [],
    "StreamRealizers.applyFiles": ["propext"],
    "StreamRealizers.applyFiles_correct": CLASSICAL,
    "StreamRealizers.mapOperator": ["propext"],
    "StreamRealizers.throughOperator": ["propext"],
    "StreamRealizers.map_realizes": CLASSICAL,
    "StreamRealizers.through_realizes": CLASSICAL,
    "StreamRealizers.apply_map_file": CLASSICAL,
    "StreamRealizers.composeOperator": ["propext"],
    "StreamRealizers.composeCallback": ["propext"],
    "StreamRealizers.map_composition": CLASSICAL,
    "StreamRealizers.Providers.idOK": ["propext"],
    "StreamRealizers.Providers.flipOK": CORE,
    "StreamRealizers.Providers.lowOK": CORE,
    "StreamRealizers.Providers.zeroOK": ["propext"],
    "StreamRealizers.Providers.diverge_rejected": ["propext"],
    "RealizerFiles.mapDecode": CLASSICAL,
    "RealizerFiles.throughDecode": CLASSICAL,
    "RealizerFiles.composeDecode": CLASSICAL,
    "RealizerFiles.identityDecode": CLASSICAL,
    "RealizerFiles.flip_highDecode": CLASSICAL,
    "RealizerFiles.low_halfDecode": CLASSICAL,
    "RealizerFiles.divergeDecode": CLASSICAL,
    "RealizerFiles.zeroDecode": CLASSICAL,
    "RealizerFiles.mapped_idApplied": CLASSICAL,
    "RealizerFiles.mapped_flipApplied": CLASSICAL,
    "RealizerFiles.prefix_lowApplied": CLASSICAL,
    "RealizerFiles.compose_flipApplied": CLASSICAL,
    "RealizerFiles.double_flipApplied": CLASSICAL,
    "RealizerFiles.mapped_doubleApplied": CLASSICAL,
    "RealizerFiles.mapped_divergeApplied": CLASSICAL,
    "RealizerFiles.compose_zeroApplied": CLASSICAL,
    "RealizerFiles.zero_then_flipApplied": CLASSICAL,
    "RealizerFiles.flip_then_zeroApplied": CLASSICAL,
    "RealizerFiles.mapped_zero_then_flipApplied": CLASSICAL,
    "RealizerFiles.mapped_flip_then_zeroApplied": CLASSICAL,
    "RealizerFiles.mapped_idCorrect": CLASSICAL,
    "RealizerFiles.mapped_flipCorrect": CLASSICAL,
    "RealizerFiles.prefix_lowCorrect": CLASSICAL,
    "RealizerFiles.mapped_doubleCorrect": CLASSICAL,
    "RealizerFiles.mapped_zero_then_flipCorrect": CLASSICAL,
    "RealizerFiles.mapped_flip_then_zeroCorrect": CLASSICAL,
    "RealizerFiles.rejected": CLASSICAL,
}


def key(name):
    return name.replace("-", "_")


def file_proofs(delivered, applied):
    terms = {name: term for name, (term, _) in DELIVERED.items()}
    for name, (op, arg, _) in APPLICATIONS.items():
        terms[name] = f"(.app {terms[op]} {terms[arg]})"
    lines = ["import Realizers", "namespace RealizerFiles",
             "open StreamRealizers Verificatum.Lazy Verificatum.Syntax Verificatum.Link "
             "DelayedStream",
             "set_option maxRecDepth 64000", "set_option maxHeartbeats 12000000"]
    for name, data in {**delivered, **applied}.items():
        k, term = key(name), terms[name]
        lines.extend([
            f"def {k}File : List UInt8 := {list(data)}",
            f"theorem {k}Bytes : {k}File = encodeBytes {term} := rfl",
            f"theorem {k}Decode : artifact (unpackBytes {k}File) = some {term} := by",
            f"  rw [{k}Bytes, unpack_encode, packedRoundTrip (show inScope 0 {term} by rfl)]",
        ])
    for name, (op, arg, _) in APPLICATIONS.items():
        k = key(name)
        lines.extend([
            f"theorem {k}Applied : applyFiles {key(op)}File {key(arg)}File = some {k}File := by",
            f"  rw [{key(op)}Bytes, {key(arg)}Bytes, {k}Bytes]",
            "  exact applyFiles_correct (by rfl) (by rfl)",
        ])
    for name, transform, proof in CORRECT:
        lines.extend([
            f"theorem {name}Correct : ∃ term, artifact (unpackBytes {name}File) = some term ∧",
            f"    Eager.Correspondence ({transform}) term := ⟨_, {name}Decode, ({proof}).2⟩",
        ])
    lines += [
        "theorem rejected : ∀ cb, artifact (unpackBytes divergeFile) = some cb →",
        "    ∀ f e, ¬ Residual.mapper f (.code cb e) := by",
        "  intro cb h; rw [divergeDecode] at h; cases h; exact Providers.diverge_rejected",
        "end RealizerFiles",
    ]
    return "\n".join(lines) + "\n"


def check(lean, work, build, run, must_reject, fail):
    """Build the realizer proofs in `work`, which already holds the eager modules."""
    delivered = {}
    for name, (_, digest) in DELIVERED.items():
        data = (FILES / f"{name}.blc8").read_bytes()
        if hashlib.sha256(data).hexdigest() != digest:
            fail(f"realizers/{name}.blc8 differs from the reviewed file")
        delivered[name] = data
    shutil.copyfile(HERE / "Realizers.lean", work / "Realizers.lean")
    build(lean, work, "Realizers")

    # Lean applies the files in order. Each result must be the recorded application.
    lines = ["import Realizers", "open StreamRealizers",
             "def show_ (name : String) (bytes : Option (List UInt8)) : IO Unit :=",
             '  IO.println s!"{name} {(bytes.getD []).map (·.toNat)}"',
             "#eval show IO Unit from do"]
    for name, data in delivered.items():
        lines.append(f"  let {key(name)} : List UInt8 := {list(data)}")
    for name, (op, arg, _) in APPLICATIONS.items():
        lines.append(f"  let some {key(name)} := applyFiles {key(op)} {key(arg)}"
                     f' | throw (IO.userError "unframed application {name}")')
        lines.append(f'  show_ "{name}" (some {key(name)})')
    (work / "Apply.lean").write_text("\n".join(lines) + "\n")
    done = run(lean, ["Apply.lean"], work)
    if done.returncode:
        fail(f"file application failed:\n{done.stdout[-2000:]}{done.stderr[-2000:]}")
    applied = {}
    for row in done.stdout.splitlines():
        name, values = row.split(" ", 1)
        applied[name] = bytes(json.loads(values))
    for name, (_, _, digest) in APPLICATIONS.items():
        if hashlib.sha256(applied.get(name, b"")).hexdigest() != digest:
            fail(f"Lean's application {name} differs from the recorded file")

    (work / "RealizerFiles.lean").write_text(file_proofs(delivered, applied))
    build(lean, work, "RealizerFiles")
    print(f"Lean accepted the realizer theorems, {len(delivered)} delivered files and "
          f"{len(applied)} applications.", flush=True)

    # The Eshkol gate reads the terms as bit strings. They must be exactly the
    # Lean terms the theorems are about.
    emit = ["import Realizers", "open StreamRealizers Verificatum.Syntax",
            "#eval show IO Unit from do"]
    for name, (term, _) in DELIVERED.items():
        emit.append(f'  IO.println ("({name} \\"" ++ String.ofList (wire {term}) ++ "\\")")')
    (work / "TermRows.lean").write_text("\n".join(emit) + "\n")
    done = run(lean, ["TermRows.lean"], work)
    if done.returncode:
        fail(f"term rows failed:\n{done.stdout[-2000:]}{done.stderr[-2000:]}")
    if done.stdout != ROWS.read_text():
        fail(f"{ROWS.relative_to(HERE.parents[1])} differs from the Lean terms")
    print(f"Committed realizer term rows match the Lean terms: {len(DELIVERED)}.", flush=True)

    names = (["StreamRealizers." + n for n in (
        "Map", "Through", "Compose", "applyFiles", "applyFiles_correct", "mapOperator",
        "throughOperator", "map_realizes", "through_realizes", "apply_map_file",
        "composeOperator", "composeCallback", "map_composition", "Providers.idOK",
        "Providers.flipOK", "Providers.lowOK", "Providers.zeroOK", "Providers.diverge_rejected")]
             + [f"RealizerFiles.{key(n)}Decode" for n in DELIVERED]
             + [f"RealizerFiles.{key(n)}Applied" for n in APPLICATIONS]
             + [f"RealizerFiles.{n}Correct" for n, _, _ in CORRECT]
             + ["RealizerFiles.rejected"])
    (work / "RealizerAxioms.lean").write_text("\n".join(
        ["import RealizerFiles"] + [f"#print axioms {n}" for n in names]) + "\n")
    done = run(lean, ["RealizerAxioms.lean"], work)
    if done.returncode:
        fail(f"axiom report failed:\n{done.stdout[-2000:]}{done.stderr[-2000:]}")
    text = " ".join(done.stdout.split())
    report = {}
    for name in names:
        full = re.escape(name)
        if re.search(rf"'{full}' does not depend on any axioms", text):
            report[name] = []
            continue
        found = re.search(rf"'{full}' depends on axioms: \[([^\]]*)\]", text)
        if not found:
            fail(f"no axiom report for {name}")
        report[name] = sorted(a.strip() for a in found.group(1).split(","))
    for name, axioms in report.items():
        print(f"{name}: {', '.join(axioms) if axioms else 'no axioms'}")
    if report != AXIOMS:
        fail("axiom reports differ from the reviewed ones: "
             f"{sorted(n for n in set(report) | set(AXIOMS) if report.get(n) != AXIOMS.get(n))}")

    head = ("import RealizerFiles\nopen StreamRealizers RealizerFiles Verificatum.Lazy "
            "Verificatum.Syntax Verificatum.Link DelayedStream\n"
            "set_option maxRecDepth 64000\nset_option maxHeartbeats 12000000\n")
    # The true counterparts must be accepted, so a refusal below is about the claim.
    (work / "True.lean").write_text(
        head + "example : mapFile ++ flip_highFile ≠ mapped_flipFile := by decide\n"
        "example : applyFiles mapFile flip_highFile = some mapped_flipFile := mapped_flipApplied\n"
        "example : ∃ term, artifact (unpackBytes mapped_flipFile) = some term ∧\n"
        "    Eager.Correspondence (mapCut Providers.flip) term := mapped_flipCorrect\n"
        f"example : ({list(delivered['map'])} : List UInt8) = encodeBytes Map := rfl\n")
    done = run(lean, ["True.lean"], work)
    if done.returncode:
        fail(f"Lean refused the true counterparts:\n{done.stdout[-2000:]}{done.stderr[-2000:]}")
    must_reject(lean, work, "concatenation of two files as their application", head +
                "example : mapFile ++ flip_highFile = mapped_flipFile := by decide\n")
    must_reject(lean, work, "a callback applied to the constructor", head +
                "example : applyFiles flip_highFile mapFile = some mapped_flipFile := by\n"
                "  rw [flip_highBytes, mapBytes, mapped_flipBytes]\n"
                "  exact applyFiles_correct (by rfl) (by rfl)\n")
    must_reject(lean, work, "the identity callback's file as the high-bit mapper", head +
                "example : ∃ term, artifact (unpackBytes mapped_idFile) = some term ∧\n"
                "    Eager.Correspondence (mapCut Providers.flip) term :=\n"
                "  ⟨_, mapped_idDecode, (map_realizes _ _ (by rfl) "
                "(fun _ => Providers.flipOK)).2⟩\n")
    must_reject(lean, work, "the diverging callback as a realizer", head +
                "example : ∃ term, artifact (unpackBytes mapped_divergeFile) = some term ∧\n"
                "    Eager.Correspondence (mapCut id) term :=\n"
                "  ⟨_, mapped_divergeDecode, (map_realizes id _ (by rfl) "
                "(fun _ => Providers.idOK)).2⟩\n")
    changed = bytearray(delivered["map"])
    changed[20] ^= 1
    must_reject(lean, work, "a changed bit in the map constructor", head +
                f"example : ({list(changed)} : List UInt8) = encodeBytes Map := rfl\n")
