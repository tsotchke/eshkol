"""Certified erasure of unused eager initializers.

An untrusted producer proposes a rewritten packed file and a certificate. Lean
decides each proposal with `Selective.check`; `Selective.checked` turns an
acceptance into observational equality of the two files.
"""
import hashlib
from pathlib import Path
import re
import shutil

import lowering
import select_unused

HERE = Path(__file__).resolve().parent
FILES = HERE / "selective"
# Eager lowerings of the entries in selective/controls.esk, fixed inputs.
SHA256 = {
    "plain": "2670867748c5c6c5f17215779383b0babf986140095bd17af12464c9819796fe",
    "pure": "b14993a49774aa7f36f11ae1b1c0d8ad0572430c001e4ca2ddb3c1da1e4ca205",
    "deferred": "9f3aed3696965685d2e3aea70711a0ef0f8f848f05b3af0290dffd3a203b9716",
    "computed": "ce5739eb01166cdca113bd82f15a6f73b9c7201013083504da74b186794b4a4b",
    "guarded-p": "caac309da309a8263c53637bf180493f826e56a1ffa521dd5083d1b6b7593e6e",
    "guarded-q": "093865ae8be56d38ed15acf32f737bf75ae5aaf4d804cb1d4d33e98f3a7d8766",
    "requesting": "d33b42e32b66ce74af0f5d6e46af932fd6e1a57e1719e8b2bdcc98ef245d18bf",
    "divergent": "26b8921e99f1641ded1799801a23843ed452204391c48fdc9db4cff8964f58d7",
    "callback": "f3a3e49da55f601786ccad8e9d285925e502eaa3acf9bd546f01ddcda805f225",
    "benign-callback": "0ec309f04658d64e42a13675e3267d7af6149699ba4c00df1f1db95240159617",
    "live": "c9ec5a2e1503ae72a2a54843f2020dc3d0f57a71a61670b2e0c90fafd2e39df2",
}
# Entry, stage, certificate evidence: the rewrites that must be accepted.
ACCEPTED = (
    ("pure", "identity", 65),
    ("deferred", "identity", "closure"),
    ("computed", "identity", {"identity_octet": 65}),
    ("guarded-p", "mapper", 19),
    ("guarded-q", "through", "closure"),
)
# Entries whose initializer must stay: it requests input, diverges, calls an
# unknown callback, or is used.
RETAINED = ("requesting", "divergent", "callback", "benign-callback", "live")
CORE = ["Quot.sound", "propext"]
CLASSICAL = ["Classical.choice", "Quot.sound", "propext"]
# The axiom report is pinned per theorem. Any difference fails the replay.
AXIOMS = {
    "Selective.administrative": ["propext"],
    "Selective.identityAdministrative": ["propext"],
    "Selective.discharge": ["propext"],
    "Selective.valueReturns": ["propext"],
    "Selective.valueErasure": CORE,
    "noFiniteHead": CORE,
    "Selective.checked": CLASSICAL,
    "EagerCursor.mapper": CLASSICAL,
    "EagerCursor.through": CLASSICAL,
    "EagerCursor.linked": CLASSICAL,
    "decoded_p": CLASSICAL,
    "decoded_q": CLASSICAL,
    "decoded_pq": CLASSICAL,
    "accept_pure": CLASSICAL,
    "sound_pure": CLASSICAL,
    "accept_deferred": CLASSICAL,
    "sound_deferred": CLASSICAL,
    "accept_computed": CLASSICAL,
    "sound_computed": CLASSICAL,
    "accept_guarded_p": CLASSICAL,
    "sound_guarded_p": CLASSICAL,
    "accept_guarded_q": CLASSICAL,
    "sound_guarded_q": CLASSICAL,
    "refuse_requesting": CLASSICAL,
    "refuse_divergent": CLASSICAL,
    "refuse_callback": CLASSICAL,
    "refuse_benign_callback": CLASSICAL,
    "refuse_live": CLASSICAL,
    "refuse_other_stage": CLASSICAL,
    "refuse_other_octet": CLASSICAL,
    "refuse_longer_candidate": CLASSICAL,
    "refuse_longer_original": CLASSICAL,
    "refuse_unchanged": CLASSICAL,
    "refuse_wrong_body": CLASSICAL,
}


def evidence_term(value):
    if value == "closure":
        return ".closure"
    if isinstance(value, dict):
        return f"(.identityOctet {value['identity_octet']})"
    return f"(.octet {value})"


def key(name):
    return name.replace("-", "_")


def check(lean, work, build, run, must_reject, fail):
    """Build the selective-evaluation proofs in `work`, which holds the eager modules."""
    files = {}
    for name, digest in SHA256.items():
        data = (FILES / f"{name}.blc8").read_bytes()
        if hashlib.sha256(data).hexdigest() != digest:
            fail(f"selective/{name}.blc8 differs from the reviewed file")
        files[name] = data
    reference = {"identity": files["plain"], "mapper": (HERE / "eager-p.blc8").read_bytes(),
                 "through": (HERE / "eager-q.blc8").read_bytes()}
    for module in ("EagerCursor", "Selective"):
        shutil.copyfile(HERE / f"{module}.lean", work / f"{module}.lean")
        build(lean, work, module)

    # After any emitted prefix the eager files have a finite next reply.
    lines = ["import EagerCursor", "import EagerFiles", "open Verificatum.Link EagerFiles",
             "set_option maxRecDepth 64000", "set_option maxHeartbeats 12000000"]
    for suffix, function, law in (
            ("p", "(DelayedStream.mapCut StreamLink.cr)", "mapper"),
            ("q", "(DelayedStream.throughCut StreamLink.lf)", "through"),
            ("pq", "(DelayedStream.denote DelayedStream.firstLine)", "linked")):
        lines += [
            f"theorem decoded_{suffix} : ∃ t, artifact (unpackBytes eager_{suffix}) = some t ∧",
            f"    StreamCore.StreamCorrect {function} t ∧ EagerCursor.Productive t {function} :=",
            f"  ⟨_, eager_{suffix}_decode, Eager.{suffix}Correct.normalized, EagerCursor.{law}⟩"]
    (work / "DecodedCursors.lean").write_text("\n".join(lines) + "\n")
    build(lean, work, "DecodedCursors")

    # The producer is untrusted. Its proposals must be the separately compiled
    # bodies, and it must decline every retained entry.
    for name, stage, evidence in ACCEPTED:
        try:
            candidate, certificate = select_unused.propose(files[name], stage)
        except select_unused.Inapplicable as problem:
            fail(f"the producer declined {name}: {problem}")
        if candidate != reference[stage] or certificate != {"stage": stage, "evidence": evidence}:
            fail(f"the producer's proposal for {name} differs from the reviewed one")
    for name in RETAINED:
        try:
            select_unused.propose(files[name], "identity")
        except select_unused.Inapplicable:
            continue
        fail(f"the producer proposed a rewrite of {name}")

    lines = ["import Selective", "open Selective",
             "set_option maxRecDepth 64000", "set_option maxHeartbeats 12000000"]
    for name, data in files.items():
        lines.append(f"def {key(name)}File : List UInt8 := {list(data)}")
    lines += [f"def eagerPFile : List UInt8 := {list(reference['mapper'])}",
              f"def eagerQFile : List UInt8 := {list(reference['through'])}"]
    target = {"identity": "plainFile", "mapper": "eagerPFile", "through": "eagerQFile"}
    theorems = []
    for name, stage, evidence in ACCEPTED:
        k, term = key(name), evidence_term(evidence)
        lines += [f"theorem accept_{k} : check .{stage} {term} {k}File {target[stage]} = true"
                  " := rfl",
                  f"def sound_{k} := checked accept_{k}"]
        theorems += [f"accept_{k}", f"sound_{k}"]
    for name in RETAINED:
        k = key(name)
        lines.append(f"theorem refuse_{k} : check .identity .closure {k}File plainFile = false"
                     " := rfl")
        theorems.append(f"refuse_{k}")
    # The first accepted rewrite with one part of the submission changed.
    lines += [
        "theorem refuse_other_stage : check .mapper (.octet 65) pureFile plainFile = false := rfl",
        "theorem refuse_other_octet : check .identity (.octet 66) pureFile plainFile = false := rfl",
        "theorem refuse_longer_candidate :",
        "    check .identity (.octet 65) pureFile (plainFile ++ [0]) = false := rfl",
        "theorem refuse_longer_original :",
        "    check .identity (.octet 65) (pureFile ++ [0]) plainFile = false := rfl",
        "theorem refuse_unchanged : check .identity (.octet 65) pureFile pureFile = false := rfl",
        "theorem refuse_wrong_body : check .identity (.octet 65) pureFile eagerPFile = false := rfl",
    ]
    theorems += ["refuse_other_stage", "refuse_other_octet", "refuse_longer_candidate",
                 "refuse_longer_original", "refuse_unchanged", "refuse_wrong_body"]
    (work / "Decisions.lean").write_text("\n".join(lines) + "\n")
    build(lean, work, "Decisions")

    # The diverging initializer has no finite head: an exact repeated residual.
    hints = lowering.Certificates()
    term = hints.parse(files["divergent"])
    _, cycle, prefix, period = lowering.loop_hint(hints, term)
    (work / "DivergentControl.lean").write_text("\n".join([
        "import Strict", "open Verificatum.Lazy StreamStrict",
        "set_option maxRecDepth 64000", "set_option maxHeartbeats 12000000", *hints.lines,
        f"example : Verificatum.Link.encodeBytes {term} = {list(files['divergent'])} := rfl",
        "theorem noFiniteHead : ∀ fuel, ∃ v, "
        f"advance fuel (.app {term} (.lam (.lam (.var 0)))) = some v :=",
        f"  cycle_diverges (m:={prefix}) (k:={period - 1}) (u:={cycle}) rfl rfl"]) + "\n")
    build(lean, work, "DivergentControl")
    print(f"Lean accepted {len(ACCEPTED)} certified rewrites and refused "
          f"{sum(n.startswith('refuse_') for n in theorems)}; the diverging initializer repeats after {prefix} "
          f"contractions with period {period}.", flush=True)

    names = (["Selective." + n for n in ("administrative", "identityAdministrative", "discharge",
                                         "valueReturns", "valueErasure", "checked")]
             + ["EagerCursor." + n for n in ("mapper", "through", "linked")]
             + ["decoded_p", "decoded_q", "decoded_pq"] + theorems + ["noFiniteHead"])
    (work / "SelectiveAxioms.lean").write_text("\n".join(
        ["import Decisions", "import DecodedCursors", "import DivergentControl"]
        + [f"#print axioms {n}" for n in names]) + "\n")
    done = run(lean, ["SelectiveAxioms.lean"], work)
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

    head = ("import Decisions\nopen Selective\n"
            "set_option maxRecDepth 64000\nset_option maxHeartbeats 12000000\n")
    must_reject(lean, work, "an initializer that requests input as erasable", head +
                "example : check .identity .closure requestingFile plainFile = true := rfl\n")
    must_reject(lean, work, "a diverging initializer as erasable", head +
                "example : check .identity .closure divergentFile plainFile = true := rfl\n")
    must_reject(lean, work, "an unknown callback as erasable", head +
                "example : check .identity .closure benign_callbackFile plainFile = true := rfl\n")
    must_reject(lean, work, "a certificate for another stage", head +
                "example : check .mapper (.octet 65) pureFile plainFile = true := rfl\n")
    must_reject(lean, work, "a rewrite to a different body", head +
                "example : check .identity (.octet 65) pureFile eagerPFile = true := rfl\n")
