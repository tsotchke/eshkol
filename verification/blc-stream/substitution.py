"""Substitution of Church words by one packed combinator.

Binds substitution/sub.blc8 to the Lean term, states what each nested
application represents and the all-prefix correspondence of its mapped form,
and emits the rows the Eshkol gate reads.
"""
import hashlib
from pathlib import Path
import re
import shutil

HERE = Path(__file__).resolve().parent
ROWS = HERE.parents[1] / "tests" / "fixtures" / "blc" / "substitution-rows.txt"
# The packed combinator, a fixed input: λw u v a b x. w (u a b) (v a b) x.
SUB_SHA256 = "5d003aa213b380470da7a12809bf51bbaa84a3b75624f7e8cbb2af2983be3266"
WORDS = {"word-a": "a", "word-b": "b", "word-ab": "ab", "word-ba": "ba", "empty": "",
         "aab": "aab"}
# Name: word operand, image of a, image of b. Operands may be earlier nodes.
NODES = {
    "order": ("aab", "word-a", "word-ab"),
    "swapped": ("aab", "word-ab", "word-a"),
    "erased": ("aab", "empty", "empty"),
    "identity-law": ("aab", "word-a", "word-b"),
    "lhs": ("order", "word-ab", "word-ba"),
    "image-a": ("word-a", "word-ab", "word-ba"),
    "image-b": ("word-ab", "word-ab", "word-ba"),
    "rhs": ("aab", "image-a", "image-b"),
    "tm1": ("word-a", "word-ab", "word-ba"),
    "tm2": ("tm1", "word-ab", "word-ba"),
    "tm3": ("tm2", "word-ab", "word-ba"),
    "tm4": ("tm3", "word-ab", "word-ba"),
}
# The word each node must represent. Lean decides these by evaluation.
EXPECTED = {"order": "aaab", "swapped": "ababa", "erased": "", "identity-law": "aab",
            "lhs": "abababba", "rhs": "abababba", "tm1": "ab", "tm2": "abba",
            "tm3": "abbabaab", "tm4": "abbabaabbaababba"}
CORE = ["Quot.sound", "propext"]
CLASSICAL = ["Classical.choice", "Quot.sound", "propext"]
# The axiom report is pinned per name. Any difference fails the replay.
# Reviewed axiom reports: only Lean's standard axioms (propext, Quot.sound,
# Classical.choice); no sorryAx and no native-code trust axioms.
AXIOMS = {
    "WordSub.Subst": [],
    "WordSub.applySub": [],
    "WordSub.iterateCode": [],
    "WordSub.replace": [],
    "WordSub.identityLaw": ["propext"],
    "WordSub.compositionLaw": ["Quot.sound", "propext"],
    "WordSub.actionReplace": [],
    "WordSub.closedSub": [],
    "WordSub.appliedClosed": ["propext"],
    "WordSub.canonical": ["Quot.sound", "propext"],
    "WordSub.encoded": ["propext"],
    "WordSub.application": ["propext"],
    "WordSub.identityCanonical": ["Quot.sound", "propext"],
    "WordSub.compositionSquare": ["Quot.sound", "propext"],
    "WordSub.composed": ["Quot.sound", "propext"],
    "WordSub.mappedCorrect": ["Classical.choice", "Quot.sound", "propext"],
    "WordSub.mappedAgreement": ["Classical.choice", "Quot.sound", "propext"],
    "WordSub.iterateOK": ["propext"],
    "WordSub.iterateClosed": ["propext"],
    "SubFiles.subRead": ["Classical.choice", "Quot.sound", "propext"],
    "SubFiles.orderWord": [],
    "SubFiles.orderStream": ["Classical.choice", "Quot.sound", "propext"],
    "SubFiles.swappedWord": [],
    "SubFiles.swappedStream": ["Classical.choice", "Quot.sound", "propext"],
    "SubFiles.erasedWord": [],
    "SubFiles.erasedStream": ["Classical.choice", "Quot.sound", "propext"],
    "SubFiles.identity_lawWord": [],
    "SubFiles.identity_lawStream": ["Classical.choice", "Quot.sound", "propext"],
    "SubFiles.lhsWord": [],
    "SubFiles.lhsStream": ["Classical.choice", "Quot.sound", "propext"],
    "SubFiles.rhsWord": [],
    "SubFiles.rhsStream": ["Classical.choice", "Quot.sound", "propext"],
    "SubFiles.tm1Word": [],
    "SubFiles.tm1Stream": ["Classical.choice", "Quot.sound", "propext"],
    "SubFiles.tm2Word": [],
    "SubFiles.tm2Stream": ["Classical.choice", "Quot.sound", "propext"],
    "SubFiles.tm3Word": [],
    "SubFiles.tm3Stream": ["Classical.choice", "Quot.sound", "propext"],
    "SubFiles.tm4Word": [],
    "SubFiles.tm4Stream": ["Classical.choice", "Quot.sound", "propext"],
    "SubFiles.compositeStream": ["Classical.choice", "Quot.sound", "propext"],
}
NAMES = ("Subst", "applySub", "iterateCode", "replace", "identityLaw", "compositionLaw",
         "actionReplace", "closedSub", "appliedClosed", "canonical", "encoded", "application",
         "identityCanonical", "compositionSquare", "composed", "mappedCorrect",
         "mappedAgreement", "iterateOK", "iterateClosed")


def key(name):
    return name.replace("-", "_")


def literal(word):
    return "[" + ", ".join("." + c for c in word) + "]"


def check(lean, work, build, run, must_reject, fail):
    """Build the substitution proofs in `work`, which already holds the plan modules."""
    data = (HERE / "substitution" / "sub.blc8").read_bytes()
    if hashlib.sha256(data).hexdigest() != SUB_SHA256:
        fail("substitution/sub.blc8 differs from the reviewed file")
    shutil.copyfile(HERE / "Substitution.lean", work / "Substitution.lean")
    build(lean, work, "Substitution")

    lines = ["import Substitution", "namespace SubFiles",
             "open WordSub WordPlan StreamRealizers Verificatum.Lazy Verificatum.Syntax "
             "Verificatum.Link DelayedStream",
             "set_option maxRecDepth 64000", "set_option maxHeartbeats 12000000",
             f"def subFile : List UInt8 := {list(data)}",
             "theorem subBytes : subFile = encodeBytes Subst := rfl",
             "theorem subRead : artifact (unpackBytes subFile) = some Subst := by",
             "  rw [subBytes, unpack_encode, packedRoundTrip closedSub]"]
    for name, word in WORDS.items():
        k = key(name)
        lines += [f"def {k}W : Word := {literal(word)}",
                  f"def {k}T : Term := church {k}W",
                  f"theorem {k}OK : Represents {k}T {k}W := encoded _"]
    for name, operands in NODES.items():
        k = key(name)
        a, b, c = map(key, operands)
        lines += [f"def {k}W := replace {a}W {b}W {c}W",
                  f"def {k}T : Term := applySub {a}T {b}T {c}T",
                  f"theorem {k}OK : Represents {k}T {k}W := application {a}OK {b}OK {c}OK"]
    for name, word in EXPECTED.items():
        k = key(name)
        lines += [
            f"theorem {k}Word : {k}W = {literal(word)} := rfl",
            f"theorem {k}Stream : Eager.Correspondence (mapCut (action functions {k}W))",
            f"    (mapped {k}T zero Providers.flipHigh) :=",
            f"  mappedCorrect {k}OK (by rfl) functions generators generatorsClosed generatorsOK"]
    # A composite callback as a letter: flip after flip for a, flip for b.
    lines += [
        "def doubleFlip : Term := two Compose Providers.flipHigh Providers.flipHigh",
        "def code : Letter → Term | .a => doubleFlip | .b => Providers.flipHigh",
        "def byteFn : Letter → UInt8 → UInt8",
        "  | .a => Providers.flip ∘ Providers.flip | .b => Providers.flip",
        "theorem compositeOK (s : Letter) (e : List StreamLink.C) :",
        "    Residual.mapper (byteFn s) (.code (code s) e) := by",
        "  cases s with",
        "  | a => exact composeCallback Providers.flip Providers.flip "
        "(fun _ => Providers.flipOK) (fun _ => Providers.flipOK)",
        "  | b => exact Providers.flipOK",
        "theorem compositeStream : Eager.Correspondence (mapCut (action byteFn orderW))",
        "    (mapped orderT doubleFlip Providers.flipHigh) :=",
        "  mappedCorrect orderOK (by rfl) byteFn code (by intro s; cases s <;> rfl) compositeOK",
        "end SubFiles"]
    (work / "SubFiles.lean").write_text("\n".join(lines) + "\n")
    build(lean, work, "SubFiles")
    print(f"Lean accepted the substitution theorems, the packed combinator and "
          f"{len(EXPECTED)} substituted words.", flush=True)

    # The Eshkol gate reads the combinator and the expected words. They must be
    # exactly what Lean computes.
    emit = ["import SubFiles", "open WordSub WordPlan SubFiles Verificatum.Syntax",
            "def spelling (w : Word) : String :=",
            '  String.ofList (w.map fun | .a => \'a\' | .b => \'b\')',
            "#eval show IO Unit from do",
            '  IO.println ("(sub \\"" ++ String.ofList (wire Subst) ++ "\\")")']
    for name, operands in NODES.items():
        fields = " ".join(operands)
        emit.append(f'  IO.println ("(node {name} {fields} \\"" ++ spelling {key(name)}W ++ "\\")")')
    (work / "SubRows.lean").write_text("\n".join(emit) + "\n")
    done = run(lean, ["SubRows.lean"], work)
    if done.returncode:
        fail(f"substitution rows failed:\n{done.stdout[-2000:]}{done.stderr[-2000:]}")
    if done.stdout != ROWS.read_text():
        fail(f"{ROWS.relative_to(HERE.parents[1])} differs from the Lean model")
    print(f"Committed substitution rows match the Lean model: {len(NODES) + 1}.", flush=True)

    names = (["WordSub." + n for n in NAMES] + ["SubFiles.subRead"]
             + [f"SubFiles.{key(n)}{suffix}" for n in EXPECTED for suffix in ("Word", "Stream")]
             + ["SubFiles.compositeStream"])
    (work / "SubAxioms.lean").write_text(
        "import SubFiles\n" + "".join(f"#print axioms {n}\n" for n in names))
    done = run(lean, ["SubAxioms.lean"], work)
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

    head = ("import SubFiles\nopen WordSub WordPlan SubFiles Verificatum.Link\n"
            "set_option maxRecDepth 64000\n")
    must_reject(lean, work, "exchanged images as the same word", head +
                "example : swappedW = orderW := by decide\n")
    must_reject(lean, work, "erasure leaving a letter", head +
                "example : erasedW = [.a] := by decide\n")
    must_reject(lean, work, "a second iteration that repeats the first", head +
                "example : thueMorse 2 = [.a, .b, .a, .b] := by decide\n")
    must_reject(lean, work, "a changed bit in the packed combinator", head +
                "example : encodeBytes Subst = [0, 5, 127, 47, 221, 151, 221, 161] := by decide\n")
