"""A plan evaluated to a free word, and its packed Church form.

Binds the files in plans/ to the Lean terms of Plan.lean, states the all-prefix
correspondence of each consumer of the word, and emits the terms the Eshkol
gate decodes.
"""
import hashlib
from pathlib import Path
import re
import shutil

HERE = Path(__file__).resolve().parent
FILES = HERE / "plans"
ROWS = HERE.parents[1] / "tests" / "fixtures" / "blc" / "plan-rows.txt"
# Fixed inputs. plan.esk is the source Lean compares with its admitted
# expression; the packed files are the Lean terms named in TERMS.
SHA256 = {
    "plan.esk": "89128d358a9a0e71085066758afff3ff1783d8ac2fa4371cae8509b526ac3167",
    "zero.blc8": "c523534d8fa34a3ed6a26487f864ca9eba37199950df6a071271fcb55afb8e29",
    "church-aab.blc8": "c0e4cf200e598c77e52d60c0db15520ddec961ccaff6f333938ef0e513dbdeb4",
    "callback-aab.blc8": "8baedd55d736fce9d69d250d637aff18880ce70c27c2054a848843d94c543515",
    "mapped-aab.blc8": "8febe462fa108497da7696c2b7f17ada35909252fc2f2d3b7c4f908d59f304d7",
    "spell-aab.blc8": "88467495fa9d0dade37a5498e492154b943138526f65434d314e8ae50bc31267",
}
FORWARD = "(reify plan)"
FOLD = f"(callback generators {FORWARD})"
DIRECT = "(direct generators plan)"
CHURCH = f"(supply {FORWARD} zero Providers.flipHigh)"
REVERSE = f"(callback generators {FORWARD}.reverse)"
TERMS = {
    "zero": "zero",
    "church-aab": f"(church {FORWARD})",
    "callback-aab": FOLD,
    "mapped-aab": f"(.app Map {FOLD})",
    "spell-aab": f"(spell {FORWARD})",
}
# Terms the gate decodes in addition to the packed files.
ROW_TERMS = {**TERMS, "push-a": "(pushLetter .a)", "push-b": "(pushLetter .b)"}
GOAL = f"(mapCut (action functions {FORWARD}))"
# Name, stream function, term, proof of the all-prefix correspondence.
CORRECT = (
    ("mapped_aab", GOAL, TERMS["mapped-aab"],
     "by rw [actionRecovery]; exact mappedPlan _ _ generatorsClosed generatorsOK plan"),
    ("mapped_direct", GOAL, f"(.app Map {DIRECT})",
     f"by rw [actionRecovery]; exact (map_realizes _ {DIRECT} (by rfl) "
     "(directOK _ _ generatorsOK plan)).2"),
    ("mapped_church", GOAL, f"(.app Map {CHURCH})",
     f"mappedChurch _ _ generatorsClosed generatorsOK {FORWARD}"),
    ("mapped_reverse", f"(mapCut (action functions {FORWARD}.reverse))", f"(.app Map {REVERSE})",
     f"(map_realizes _ {REVERSE} (by rfl) (callbackOK _ _ generatorsOK _)).2"),
    ("spell_aab", f"(prepend {FORWARD})", TERMS["spell-aab"], f"spellCorrect {FORWARD}"),
)
CORE = ["Quot.sound", "propext"]
CLASSICAL = ["Classical.choice", "Quot.sound", "propext"]
# The axiom report is pinned per name. Any difference fails the replay.
AXIOMS = {
    "WordPlan.eval": [],
    "WordPlan.reify": [],
    "WordPlan.plan": [],
    "WordPlan.liftWord": [],
    "WordPlan.action": [],
    "WordPlan.callback": [],
    "WordPlan.direct": [],
    "WordPlan.church": [],
    "WordPlan.supply": [],
    "WordPlan.zero": ["propext"],
    "WordPlan.pushLetter": ["propext"],
    "WordPlan.spell": ["propext"],
    "WordPlan.recoverWord": [],
    "WordPlan.admittedSource": ["propext"],
    "WordPlan.aab": [],
    "WordPlan.natural": ["propext"],
    "WordPlan.liftAppend": [],
    "WordPlan.recovery": CORE,
    "WordPlan.liftUnique": [],
    "WordPlan.actionRecovery": CORE,
    "WordPlan.callbackClosed": ["propext"],
    "WordPlan.callbackOK": ["propext"],
    "WordPlan.directOK": ["propext"],
    "WordPlan.directClosed": ["propext"],
    "WordPlan.equalWords": CLASSICAL,
    "WordPlan.associationDistinct": [],
    "WordPlan.mappedPlan": CLASSICAL,
    "WordPlan.churchClosed": ["propext"],
    "WordPlan.churchOperator": ["propext"],
    "WordPlan.churchOK": ["propext"],
    "WordPlan.mappedChurch": CLASSICAL,
    "WordPlan.zeroOK": ["propext"],
    "WordPlan.orderControl": CORE,
    "WordPlan.recoverEncoded": ["propext"],
    "WordPlan.parametricWord": [],
    "WordPlan.churchAab": [],
    "WordPlan.spellCorrect": CLASSICAL,
    "WordFiles.zeroRead": CLASSICAL,
    "WordFiles.church_aabRead": CLASSICAL,
    "WordFiles.callback_aabRead": CLASSICAL,
    "WordFiles.mapped_aabRead": CLASSICAL,
    "WordFiles.spell_aabRead": CLASSICAL,
    "WordFiles.mapped_aabCorrect": CLASSICAL,
    "WordFiles.mapped_directCorrect": CLASSICAL,
    "WordFiles.mapped_churchCorrect": CLASSICAL,
    "WordFiles.mapped_reverseCorrect": CLASSICAL,
    "WordFiles.spell_aabCorrect": CLASSICAL,
}
PLAN_NAMES = (
    "eval", "reify", "plan", "liftWord", "action", "callback", "direct", "church", "supply",
    "zero", "pushLetter", "spell", "recoverWord", "admittedSource", "aab", "natural",
    "liftAppend", "recovery", "liftUnique", "actionRecovery", "callbackClosed", "callbackOK",
    "directOK", "directClosed", "equalWords", "associationDistinct", "mappedPlan",
    "churchClosed", "churchOperator", "churchOK", "mappedChurch", "zeroOK", "orderControl",
    "recoverEncoded", "parametricWord", "churchAab", "spellCorrect")


def key(name):
    return name.replace("-", "_")


def check(lean, work, build, run, must_reject, fail):
    """Build the plan proofs in `work`, which already holds the realizer modules."""
    files = {}
    for name, digest in SHA256.items():
        data = (FILES / name).read_bytes()
        if hashlib.sha256(data).hexdigest() != digest:
            fail(f"plans/{name} differs from the reviewed file")
        files[name.removesuffix(".blc8")] = data
    shutil.copyfile(FILES / "plan.esk", work / "plan.esk")
    shutil.copyfile(HERE / "Plan.lean", work / "Plan.lean")
    # include_str resolves plan.esk beside the module, so the path is explicit.
    build(lean, work, "./Plan")

    lines = ["import Plan", "namespace WordFiles",
             "open WordPlan StreamRealizers Verificatum.Lazy Verificatum.Syntax "
             "Verificatum.Link DelayedStream",
             "set_option maxRecDepth 64000", "set_option maxHeartbeats 12000000"]
    for name, term in TERMS.items():
        k = key(name)
        lines += [
            f"def {k}File : List UInt8 := {list(files[name])}",
            f"theorem {k}Bytes : {k}File = encodeBytes {term} := rfl",
            f"theorem {k}Read : artifact (unpackBytes {k}File) = some {term} := by",
            f"  rw [{k}Bytes, unpack_encode, packedRoundTrip (show inScope 0 {term} by rfl)]"]
    for name, transform, term, proof in CORRECT:
        lines += [f"theorem {name}Correct : Eager.Correspondence {transform} {term} :=",
                  f"  {proof}"]
    lines += ["end WordFiles"]
    (work / "WordFiles.lean").write_text("\n".join(lines) + "\n")
    build(lean, work, "WordFiles")
    print(f"Lean accepted the plan theorems, {len(TERMS)} packed files and "
          f"{len(CORRECT)} consumers of the word.", flush=True)

    # The Eshkol gate reads the terms as bit strings. They must be exactly the
    # Lean terms the theorems are about.
    emit = ["import Plan", "open WordPlan StreamRealizers Verificatum.Syntax",
            "#eval show IO Unit from do"]
    for name, term in ROW_TERMS.items():
        emit.append(f'  IO.println ("({name} \\"" ++ String.ofList (wire {term}) ++ "\\")")')
    (work / "PlanRows.lean").write_text("\n".join(emit) + "\n")
    done = run(lean, ["PlanRows.lean"], work)
    if done.returncode:
        fail(f"plan rows failed:\n{done.stdout[-2000:]}{done.stderr[-2000:]}")
    if done.stdout != ROWS.read_text():
        fail(f"{ROWS.relative_to(HERE.parents[1])} differs from the Lean terms")
    print(f"Committed plan term rows match the Lean terms: {len(ROW_TERMS)}.", flush=True)

    names = (["WordPlan." + n for n in PLAN_NAMES]
             + [f"WordFiles.{key(n)}Read" for n in TERMS]
             + [f"WordFiles.{n}Correct" for n, *_ in CORRECT])
    (work / "PlanAxioms.lean").write_text(
        "import WordFiles\n" + "".join(f"#print axioms {n}\n" for n in names))
    done = run(lean, ["PlanAxioms.lean"], work)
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

    head = "import WordFiles\nopen WordPlan WordFiles StreamRealizers\n"
    must_reject(lean, work, "the plan as the word aba", head +
                "example : reify plan = [.a, .b, .a] := by decide\n")
    must_reject(lean, work, "the reversed word as the same Church term", head +
                "example : church (reify plan).reverse = church (reify plan) := by decide\n")
    must_reject(lean, work, "the reversed word as the same byte action", head +
                "example : action functions (reify plan).reverse 37 = 128 := by decide\n")
    must_reject(lean, work, "the two associations as one term", head +
                "example : direct generators plan = callback generators (reify plan) := by decide\n")
