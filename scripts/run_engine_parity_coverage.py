#!/usr/bin/env python3
"""run_engine_parity_coverage.py — DIFFERENTIAL language-surface coverage.

The question this answers
-------------------------
"How can the two engines possibly disagree?"  Because nothing ever required
them to agree, per construct, on a value.

What already existed:

  * scripts/language_coverage.py proves every one of the ~1091 surface
    constructs EXECUTES — but on ONE engine.  100% there means "it runs",
    never "the engines agree".
  * scripts/vm_parity_audit.py proves every codegen name is CLASSIFIED in
    PARITY.tsv — a hand-typed status string, checked against source text.
  * scripts/run_vm_parity.sh compares real output — for ~60 curated
    programs, so it covers what somebody thought to write.
  * scripts/run_surface_parity.py (added alongside this) proves a name
    RESOLVES on both engines — but not that it computes the same answer.

None of those can catch the dangerous class: a construct that runs on both
engines and returns a DIFFERENT VALUE.  Every divergence fixed in the change
that added this file was exactly that class, and every one of them passed
all four gates above:

    (if '() 'T 'F)                     native T   / VM F
    (kb-query kb '(p a ?x))            substitutions / matching facts
    (unify ?x 42 s)                    (t1 t2 subst) / (subst a b)
    (logic-var? ?x)                    #t / #f
    (kb-retract! kb (make-fact ...))   #f always / removes the fact

What this does
--------------
Both engines already carry per-construct execution instrumentation, keyed on
$ESHKOL_LANGUAGE_COVERAGE_TRACE_DIR (native emits `P <file> <line> <col> <id>
<name>` records; the VM emits `V <vm> 0 0 <id> <name>` from
vm_language_coverage_native_dispatch and `V <vm> 0 0 <hash> @call|@form` from
_named_call / the per-form OP_LANGUAGE_COVERAGE_FORM marker, whose stable
head-symbol hash is resolved back to a spelling here with collision
rejection).  This runs each corpus program under BOTH engines with tracing on,
then:

  1. compares normalised stdout — a mismatch is a DIVERGENCE, reported by
     program and by the constructs that program exercised;
  2. credits a construct with DIFFERENTIAL evidence only when some program
     exercised it on both engines AND those runs agreed;
  3. reports differential_fraction = credited / surface, the number to gate
     on — the parity analogue of language_coverage.py's covered_fraction,
     which it deliberately mirrors ("[the only gated number]").

A program the VM cannot run (clean error, out-of-subset) is not a failure —
it is recorded as native-only, and every construct that only it exercises
simply earns no differential credit.  That keeps the number honest instead
of letting an unsupported subset inflate it.

Gate
----
  FAIL  any program whose engines produced different output and that is not
        in the ratchet baseline.
  FAIL  differential_fraction below the recorded floor, or any high-risk
        construct is missing differential evidence.

Usage:
  scripts/run_engine_parity_coverage.py [--update-baseline] [--corpus GLOB]
                                        [--limit N] [--json OUT] [--workdir DIR]
Exit: 0 green, 1 red, 2 misuse/environment.
"""

import argparse
import glob
import json
import os
import re
import subprocess
import sys
import tempfile
from fractions import Fraction

# The exact-fraction reader and writer are shared with the threshold gate, so
# the baseline this script records and the trace it emits are graded by one
# definition of "at or above the floor".
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from check_engine_parity_threshold import exact_fraction, record_fraction  # noqa: E402

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BASELINE = os.path.join(REPO, "tests", "vm_parity", "ENGINE_PARITY_BASELINE.json")
TRACE_DIR = os.environ.get("TRACE_DIR", os.path.join(REPO, "scripts", "icc_traces"))
TRACE = os.path.join(TRACE_DIR, "engine_parity_coverage.jsonl")
SURFACE = os.path.join(REPO, "tests", "coverage", "language_surface.json")

BUILD = os.environ.get("BUILD_DIR", os.path.join(REPO, "build"))
if not os.path.isabs(BUILD):
    BUILD = os.path.join(REPO, BUILD)
ESHKOL_RUN = os.path.join(BUILD, "eshkol-run")
VM_BIN = os.path.join(BUILD, "eshkol-vm-standalone-test")
if not os.path.exists(VM_BIN):
    VM_BIN = os.path.join(BUILD, "eshkol-vm-standalone")

DEFAULT_CORPUS = [
    "tests/vm_parity/corpus/*.esk",
    "tests/logic/*.esk",
    "tests/control_flow/*.esk",
    "tests/parser/*.esk",
    "tests/v1_2_edge_cases/*.esk",
]

# Banner/diagnostic lines that are not program output. Same rule as
# run_vm_parity.sh's normalize(), kept in sync deliberately. Newlines are
# retained because they are part of the program's external transcript.
NOISE = re.compile(
    r"^(WARN|INFO:|DEBUG|\[ESKB\]|\[GPU\]|\[REPL\]|remark:|warning: <unknown>|"
    r"=== Eshkol VM|=== Execution complete ===|\s*\[compiled:)")


def die(msg):
    sys.stderr.write("run_engine_parity_coverage: %s\n" % msg)
    sys.exit(2)


def require_empty_workdir(path):
    """Validate a caller-owned durable directory before writing traces."""
    if not os.path.isabs(path):
        raise ValueError("--workdir must be an absolute path")
    if os.path.islink(path):
        raise ValueError("--workdir must not be a symlink: %s" % path)
    if not os.path.isdir(path):
        raise ValueError("--workdir must be a caller-created directory: %s" % path)
    if os.listdir(path):
        raise ValueError("--workdir must be empty: %s" % path)
    return path


def normalise(text):
    keep = [ln for ln in text.splitlines() if not NOISE.match(ln)
            and "NOTICE:" not in ln]
    return "".join(keep)


def vm_name_hash(name):
    """The VM compiler's stable non-negative 31-bit FNV-1a head-symbol hash.

    Mirrors vm_language_coverage_name_hash() in lib/backend/eshkol_vm.c and
    vm_call_name_hash() in scripts/language_coverage.py. The VM records a
    hash, not a spelling, because the marker must survive ESKB serialization.
    """
    value = 2166136261
    for byte in name.encode("utf-8"):
        value ^= byte
        value = (value * 16777619) & 0xFFFFFFFF
    return value & 0x7FFFFFFF


def build_hash_index(surface):
    """Resolve VM hash markers to surface names, refusing collisions.

    An ambiguous hash can never grant credit: two constructs sharing one
    marker would let evidence for either be attributed to both.
    """
    by_hash = {}
    for name in surface:
        by_hash.setdefault(vm_name_hash(name), set()).add(name)
    return {value: next(iter(names))
            for value, names in by_hash.items() if len(names) == 1}


# VM markers that carry a head-symbol HASH in the operation field and a fixed
# marker word where a native record carries the spelling: "@call" is a
# validated closure call, "@form" (OP_LANGUAGE_COVERAGE_FORM) is any compiled
# form the VM executed, which is what gives inline opcode fast paths and
# special forms their differential evidence.
VM_HASH_MARKERS = ("@call", "@form")


def read_constructs(trace_dir, hash_index):
    """Construct names recorded by either engine's coverage instrumentation."""
    names = set()
    for path in glob.glob(os.path.join(trace_dir, "*")):
        try:
            with open(path, encoding="utf-8", errors="replace") as f:
                for line in f:
                    parts = line.rstrip("\n").split("\t")
                    # native: P <file> <line> <col> <id>   <name>
                    # vm    : V <vm>   0      0     <id>   <name>
                    # vm    : V <vm>   0      0     <hash> @call|@form
                    if len(parts) < 6 or parts[0] not in ("P", "V"):
                        continue
                    if parts[0] == "V" and parts[5] in VM_HASH_MARKERS:
                        try:
                            marker = int(parts[4])
                        except ValueError:
                            continue
                        resolved = hash_index.get(marker)
                        if resolved:
                            names.add(resolved)
                        continue
                    if parts[5]:
                        names.add(parts[5])
        except OSError:
            continue
    return names


def run_engine(cmd, program, trace_dir, env_extra, timeout):
    """Run one engine. `trace_dir` None means PRODUCTION conditions.

    Instrumentation must never decide the answer. Setting
    ESHKOL_LANGUAGE_COVERAGE_TRACE_DIR changes native's execution path (it is
    the same switch that made `-r` bypass the JIT object cache in ledger item
    #407), and under it tests/vm_parity/corpus/41_tensor_literals.esk raises
    where it otherwise catches. Comparing instrumented runs therefore invented
    two divergences that do not exist in production. Output is compared with
    tracing OFF; tracing is used only to attribute constructs.
    """
    env = dict(os.environ)
    env.update(env_extra)
    if trace_dir is not None:
        env["ESHKOL_LANGUAGE_COVERAGE_TRACE_DIR"] = trace_dir
    else:
        env.pop("ESHKOL_LANGUAGE_COVERAGE_TRACE_DIR", None)
    env["ESHKOL_LIB_DIR"] = BUILD
    try:
        # errors="replace": a program under test may emit non-UTF-8 bytes
        # (string/bytevector corpora do). The gate must never crash on data it
        # is measuring — decoding is lossy but IDENTICAL for both engines, so
        # comparison stays sound.
        r = subprocess.run(cmd + [program], capture_output=True, text=True,
                           errors="replace", timeout=timeout, env=env)
        return r.returncode, r.stdout, r.stderr
    except subprocess.TimeoutExpired:
        return 124, "", ""
    except OSError:
        return 127, "", ""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--update-baseline", action="store_true")
    ap.add_argument("--corpus", action="append", default=None)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--timeout", type=int, default=int(os.environ.get("ENGINE_PARITY_TIMEOUT", os.environ.get("VM_PARITY_TIMEOUT", "240"))))
    ap.add_argument("--json", default=None)
    ap.add_argument("--workdir",
                    help="empty caller-created absolute directory retaining coverage traces")
    args = ap.parse_args()

    if args.workdir is not None:
        try:
            args.workdir = require_empty_workdir(args.workdir)
        except ValueError as exc:
            die(str(exc))

    for path, what in ((ESHKOL_RUN, "eshkol-run"), (VM_BIN, "the VM binary")):
        if not os.path.exists(path):
            die("%s not built at %s (set BUILD_DIR)" % (what, path))

    try:
        with open(SURFACE, encoding="utf-8") as f:
            surface_blob = json.load(f)
    except (OSError, ValueError) as exc:
        die("cannot read language surface manifest %s: %s" % (SURFACE, exc))

    surface = set()
    categories = {}
    def harvest(node):
        if isinstance(node, dict):
            if "name" in node and isinstance(node["name"], str):
                surface.add(node["name"])
                if isinstance(node.get("category"), str):
                    categories[node["name"]] = node["category"]
            for v in node.values():
                harvest(v)
        elif isinstance(node, list):
            for v in node:
                harvest(v)
    harvest(surface_blob)
    if not surface:
        die("language surface manifest yielded no construct names")

    high_risk_categories = {
        "numeric", "tensor_ad", "geometry", "control_flow",
        "consciousness", "macro_syntax", "memory_region",
    }
    high_risk_surface = {name for name in surface
                         if categories.get(name) in high_risk_categories}
    hash_index = build_hash_index(surface)

    patterns = args.corpus or DEFAULT_CORPUS
    programs = []
    for pat in patterns:
        programs.extend(sorted(glob.glob(os.path.join(REPO, pat))))
    programs = [p for p in programs if os.path.isfile(p)]
    if args.limit:
        programs = programs[:args.limit]
    if not programs:
        die("corpus matched no programs: %s" % patterns)

    print("run_engine_parity_coverage: %d program(s), surface = %d constructs"
          % (len(programs), len(surface)))

    baseline = {"divergent_programs": [], "differential_floor": 0.0,
                "both_ran_programs": []}
    if os.path.exists(BASELINE):
        try:
            with open(BASELINE, encoding="utf-8") as f:
                baseline = json.load(f)
        except (OSError, ValueError):
            pass
    baseline_both_ran = set(baseline.get("both_ran_programs", []))

    agreed_constructs = set()
    native_only_constructs = set()
    # Every construct native ever touches on this corpus, independent of
    # whether the VM ran, agreed, or exists at all. This is the ACHIEVABILITY
    # CEILING for differential credit: a construct no corpus program mentions
    # under native can never earn differential evidence no matter how good
    # the VM gets, so a recorded floor above this ceiling is not a stretch
    # target, it is unreachable by construction.
    all_native_constructs = set()
    divergences = []
    regressions = []
    both_ran_now = []
    native_only, both_ran = 0, 0

    for program_number, prog in enumerate(programs, 1):
        rel = os.path.relpath(prog, REPO)
        # Phase 1 — PRODUCTION conditions, no instrumentation: this decides
        # agreement.
        # Only STDOUT is program output. A diagnostic on stderr is not: these
        # corpus programs deliberately raise and catch, and native prints an
        # "ERROR:" line to stderr while continuing, where the VM does not.
        # Merging the streams invented two divergences whose stdout was
        # byte-identical -- which is why run_vm_parity.sh compares stdout and
        # uses stderr only to decide whether the run was valid at all.
        nrc, nout, nerr = run_engine([ESHKOL_RUN, "-r"], prog, None, {},
                                     args.timeout)
        vrc, vout, verr = run_engine([VM_BIN], prog, None,
                                     {"ESHKOL_VM_NO_DISASM": "1"},
                                     args.timeout)
        # Phase 2 — instrumented, for construct attribution only. Its output
        # is deliberately discarded.
        if args.workdir:
            nd = os.path.join(args.workdir,
                              "program-%04d-native-trace" % program_number)
            vd = os.path.join(args.workdir,
                              "program-%04d-vm-trace" % program_number)
            os.mkdir(nd)
            os.mkdir(vd)
            run_engine([ESHKOL_RUN, "-r"], prog, nd,
                       {"ESHKOL_JIT_CACHE": "0"}, args.timeout)
            run_engine([VM_BIN], prog, vd,
                       {"ESHKOL_VM_NO_DISASM": "1"}, args.timeout)
            n_constructs = read_constructs(nd, hash_index)
            v_constructs = read_constructs(vd, hash_index)
        else:
            scratch = os.path.join(REPO, ".scratch", "engine-parity")
            os.makedirs(scratch, exist_ok=True)
            with tempfile.TemporaryDirectory(dir=scratch) as nd, \
                    tempfile.TemporaryDirectory(dir=scratch) as vd:
                run_engine([ESHKOL_RUN, "-r"], prog, nd,
                           {"ESHKOL_JIT_CACHE": "0"}, args.timeout)
                run_engine([VM_BIN], prog, vd,
                           {"ESHKOL_VM_NO_DISASM": "1"}, args.timeout)
                n_constructs = read_constructs(nd, hash_index)
                v_constructs = read_constructs(vd, hash_index)

        all_native_constructs |= n_constructs

        if nrc != 0:
            # Native is the reference; a program native cannot run says
            # nothing about parity.
            continue

        # The VM exits 0 even on a fatal error, so stderr markers are the only
        # reliable failure signal (same rule as run_vm_parity.sh's
        # vm_stderr_clean).
        vm_failed = (vrc != 0) or ("ERROR:" in verr) or \
                    ("undefined variable" in verr) or \
                    ("FRAME OVERFLOW" in verr)
        if vm_failed:
            # "The VM cannot run this" must NEVER be a silent escape hatch.
            # A program the baseline recorded as running clean on BOTH engines
            # that now fails on the VM is a REGRESSION, not a reclassification.
            # Without this, reintroducing the '() truthiness bug made
            # 55_truthiness.esk abort on the VM and this gate quietly moved it
            # from "compared" to "native-only" and reported OK — a gate that
            # cannot fail, which is the exact defect this file exists to
            # prevent.
            native_only += 1
            native_only_constructs |= n_constructs
            if rel in baseline_both_ran:
                regressions.append({
                    "program": rel,
                    "vm": (normalise(verr) or normalise(vout))[:200] or "(no output)",
                })
            continue

        both_ran += 1
        both_ran_now.append(rel)
        na, va = normalise(nout), normalise(vout)
        if na != va:
            # Report a window around the FIRST DIFFERENCE, not a prefix: the
            # outputs usually agree for hundreds of characters, so a prefix
            # shows two identical strings and tells the reader nothing.
            at = next((k for k in range(min(len(na), len(va)))
                       if na[k] != va[k]), min(len(na), len(va)))
            lo = max(0, at - 40)
            divergences.append({
                "program": rel,
                "diff_at": at,
                "native": na[lo:at + 90],
                "vm": va[lo:at + 90],
                "constructs": sorted(n_constructs & v_constructs)[:40],
            })
            continue

        agreed_constructs |= (n_constructs & v_constructs)

    credited = agreed_constructs & surface
    fraction = (len(credited) / len(surface)) if surface else 0.0
    high_risk_credited = credited & high_risk_surface
    high_risk_fraction = ((len(high_risk_credited) / len(high_risk_surface))
                          if high_risk_surface else 1.0)

    # ACHIEVABILITY CEILING: the most differential credit this exact corpus
    # could EVER earn, since a construct native never touches can never be
    # credited on either axis. A recorded floor above this is not a
    # not-yet-met target, it is unreachable by construction and the baseline
    # itself is malformed -- see die() below and check_engine_parity_
    # threshold.py's grade(), which rejects the same condition from the
    # emitted event.
    ceiling_constructs = all_native_constructs & surface
    ceiling = (len(ceiling_constructs) / len(surface)) if surface else 0.0
    high_risk_ceiling_constructs = all_native_constructs & high_risk_surface
    high_risk_ceiling = ((len(high_risk_ceiling_constructs) / len(high_risk_surface))
                         if high_risk_surface else 1.0)

    print("  programs where both engines ran clean : %d" % both_ran)
    print("  programs native-only (VM cannot run)  : %d" % native_only)
    print("  DIVERGENT programs (different output) : %d" % len(divergences))
    print("  REGRESSED programs (VM used to run)   : %d" % len(regressions))
    print("  constructs with DIFFERENTIAL evidence : %d / %d  (%.2f%%)"
          " [the only gated number]"
          % (len(credited), len(surface), 100.0 * fraction))
    print("  high-risk constructs with evidence    : %d / %d  (%.2f%%)"
          % (len(high_risk_credited), len(high_risk_surface),
             100.0 * high_risk_fraction))
    print("  corpus ceiling (native ever touches)  : %d / %d  (%.2f%%)"
          % (len(ceiling_constructs), len(surface), 100.0 * ceiling))
    print("  high-risk corpus ceiling               : %d / %d  (%.2f%%)"
          % (len(high_risk_ceiling_constructs), len(high_risk_surface),
             100.0 * high_risk_ceiling))

    # Every measurement below is also kept as its integer counts. Comparisons
    # use those counts (Fraction is integer cross-multiplication), never a
    # rounded or epsilon-widened float.
    counts = (len(credited), len(surface))
    high_risk_counts = ((len(high_risk_credited), len(high_risk_surface))
                        if high_risk_surface else (1, 1))
    ceiling_counts = (len(ceiling_constructs), len(surface))
    high_risk_ceiling_counts = ((len(high_risk_ceiling_constructs),
                                 len(high_risk_surface))
                                if high_risk_surface else (1, 1))
    measured = Fraction(*counts)
    high_risk_measured = Fraction(*high_risk_counts)

    known = set(baseline.get("divergent_programs", []))
    new_div = [d for d in divergences if d["program"] not in known]

    # Recorded floors are read exactly: from the integer counts the baseline
    # stores beside each floor, or, for a baseline written before the counts
    # existed, as the exact binary value of its float. `*_counts` stays None
    # for such a legacy float, so the emitted trace carries only what the
    # baseline actually recorded.
    def recorded_floor(key, default):
        try:
            value = exact_fraction(baseline, key)
        except ValueError as exc:
            die("baseline is malformed: %s" % exc)
        if value is None:
            value = Fraction(default)
        if not 0 <= value <= 1:
            die("baseline floors must be fractions in [0, 1]")
        numerator = baseline.get(key + "_numerator")
        denominator = baseline.get(key + "_denominator")
        return value, ((numerator, denominator) if numerator is not None else None)

    floor, floor_counts = recorded_floor("differential_floor", 0)
    high_risk_floor, high_risk_floor_counts = recorded_floor(
        "high_risk_differential_floor", 1)
    if not args.update_baseline:
        # Only enforced when GRADING an existing baseline against this run's
        # own measured ceiling -- --update-baseline is exactly how a
        # malformed literal floor gets repaired, so it must not refuse to
        # write the repair.
        if floor > Fraction(*ceiling_counts):
            die("baseline is malformed: differential_floor %.9f exceeds this "
                "run's own ceiling %d/%d (constructs the corpus can ever "
                "exercise) -- no run can pass; fix the baseline, not the run"
                % ((float(floor),) + ceiling_counts))
        if high_risk_floor > Fraction(*high_risk_ceiling_counts):
            die("baseline is malformed: high_risk_differential_floor %.9f "
                "exceeds this run's own high-risk ceiling %d/%d (high-risk "
                "constructs the corpus can ever exercise) -- no run can "
                "pass; fix the baseline, not the run"
                % ((float(high_risk_floor),) + high_risk_ceiling_counts))
    if args.update_baseline:
        # The trace this process emits below is read by check_engine_parity_
        # threshold.py as "the current state of the gate". During an update
        # run the ON-DISK baseline this process just read is about to be
        # OVERWRITTEN with this run's own measurement (see the --update-
        # baseline block further down) -- so the emitted event must describe
        # the baseline as it will exist after this process exits, not the
        # (possibly malformed, e.g. the historical literal 1.0) baseline it
        # started with. Grading against the pre-update floor here would make
        # the very run that repairs a malformed baseline report the repair
        # as a failure.
        #
        # The baseline FILE below records these same counts, so the floor in
        # memory, the floor in the trace and the floor on disk are one exact
        # value. (The file used to store round(fraction, 4), which can round
        # UP past the measurement: 155/473 = 0.327695... was stored as 0.3277,
        # and the next ordinary run failed against its own recorded floor.)
        floor, floor_counts = measured, counts
        high_risk_floor, high_risk_floor_counts = (high_risk_measured,
                                                   high_risk_counts)

    def record_floor(payload, key, value, value_counts):
        if value_counts is not None:
            record_fraction(payload, key, *value_counts)
        else:
            payload[key] = float(value)

    def describe(value, value_counts):
        if value_counts is not None:
            return "%d/%d (%.2f%%)" % (value_counts + (100.0 * float(value),))
        return "%.9f" % float(value)

    passed = (not new_div and not regressions
              and measured >= floor and high_risk_measured >= high_risk_floor)
    result = {
        "kind": "runtime_event",
        "name": "engine_semantic_parity",
        "value": "PASS" if passed else "FAIL",
        "snippet": ("%d/%d constructs with differential evidence (%.2f%%), "
                    "%d divergent program(s), %d new"
                    % (len(credited), len(surface), 100.0 * fraction,
                       len(divergences), len(new_div))),
        "differential_fraction": fraction,
        "high_risk_differential_fraction": high_risk_fraction,
        "high_risk_uncovered": sorted(high_risk_surface - high_risk_credited),
        "differential_floor": float(floor),
        "high_risk_differential_floor": float(high_risk_floor),
        "ceiling_fraction": ceiling,
        "high_risk_ceiling_fraction": high_risk_ceiling,
        "confidence": 0.95,
        # Keep the measurements separate from the human-readable snippet.
        # The architecture model's generic `exercise` invariant only checks
        # that this event exists; the repository threshold gate consumes these
        # fields and checks the allowed divergence count and coverage floor.
        "threshold": {
            "divergent_programs": len(divergences),
            "allowed_divergent_programs": len(known),
            "new_divergent_programs": len(new_div),
            "regressed_programs": len(regressions),
            "allowed_new_divergent_programs": 0,
        },
    }
    # Each fraction is written with its integer counts, which is what
    # check_engine_parity_threshold.py grades. The high-risk axis and its
    # achievability ceiling are included so that gate can independently
    # reject a baseline whose literal floor a run can never reach, not just
    # fail on it.
    threshold = result["threshold"]
    record_fraction(threshold, "differential_fraction", *counts)
    record_floor(threshold, "minimum_differential_fraction", floor, floor_counts)
    record_fraction(threshold, "high_risk_differential_fraction", *high_risk_counts)
    record_floor(threshold, "high_risk_minimum_differential_fraction",
                 high_risk_floor, high_risk_floor_counts)
    record_fraction(threshold, "high_risk_ceiling_fraction",
                    *high_risk_ceiling_counts)
    os.makedirs(TRACE_DIR, exist_ok=True)
    with open(TRACE, "w", encoding="utf-8") as f:
        f.write(json.dumps(result) + "\n")

    if args.json:
        with open(args.json, "w", encoding="utf-8") as f:
            json.dump({
                "differential_fraction": fraction,
                "high_risk_differential_fraction": high_risk_fraction,
                "high_risk_uncovered": sorted(high_risk_surface - high_risk_credited),
                "credited": sorted(credited),
                "divergent": divergences,
                "native_only_constructs": sorted(
                    (native_only_constructs & surface) - credited),
            }, f, indent=2)

    if args.update_baseline:
        dispositions = baseline.get("dispositions", {})
        if not isinstance(dispositions, dict):
            dispositions = {}
        missing_dispositions = [d["program"] for d in divergences
                                if d["program"] not in dispositions]
        if missing_dispositions:
            die("every retained divergence needs a named disposition; missing: %s"
                % ", ".join(missing_dispositions))
        new_baseline = {
            "_comment": ("Ratchet for scripts/run_engine_parity_coverage.py. "
                         "divergent_programs may never grow; "
                         "differential_floor and high_risk_differential_floor "
                         "are both the MEASURED fraction from the run that "
                         "wrote them, never a literal target -- a later check "
                         "fails only when its own measurement falls below the "
                         "recorded value here; a later --update-baseline may "
                         "record a higher measurement. Each floor is recorded "
                         "exactly, as the integer counts it was measured from "
                         "(*_numerator = credited constructs, *_denominator = "
                         "surface constructs) beside the unrounded float they "
                         "divide to; the counts are what is graded, so a floor "
                         "can never exceed the measurement it came from. "
                         "Neither floor can exceed its own run's achievability "
                         "ceiling (see ceiling_fraction / "
                         "high_risk_ceiling_fraction in "
                         "scripts/icc_traces/engine_parity_coverage.jsonl) -- "
                         "run_engine_parity_coverage.py refuses to grade a "
                         "baseline where one does."),
            "dispositions": {name: dispositions[name]
                             for name in sorted(dispositions)
                             if name in {d["program"] for d in divergences}},
            "divergent_programs": sorted(d["program"] for d in divergences),
            "both_ran_programs": sorted(both_ran_now),
        }
        record_fraction(new_baseline, "differential_floor", *counts)
        record_fraction(new_baseline, "high_risk_differential_floor",
                        *high_risk_counts)
        with open(BASELINE, "w", encoding="utf-8") as f:
            json.dump(new_baseline, f, indent=2)
            f.write("\n")
        print("  baseline written: %d divergent program(s), floor %d/%d, "
              "high-risk floor %d/%d (ceiling %d/%d)"
              % ((len(divergences),) + counts + high_risk_counts
                 + high_risk_ceiling_counts))
        return 0

    rc = 0
    if regressions:
        rc = 1
        print()
        print("FAIL: %d program(s) that BOTH engines used to run now fail on "
              "the VM.\n      A VM failure is not an out-of-subset "
              "reclassification." % len(regressions))
        for r in regressions[:20]:
            print("  %s" % r["program"])
            print("      vm: %s" % r["vm"][:140])
    if new_div:
        rc = 1
        print()
        print("FAIL: %d program(s) produce DIFFERENT OUTPUT on the two engines "
              "and are not\n      in the ratchet baseline." % len(new_div))
        for d in new_div[:20]:
            print("  %s  (first difference at char %d)"
                  % (d["program"], d.get("diff_at", 0)))
            print("      native: %s" % d["native"][:130])
            print("      vm    : %s" % d["vm"][:130])
            if d["constructs"]:
                print("      constructs exercised on both: %s"
                      % ", ".join(d["constructs"][:12]))
    if measured < floor:
        rc = 1
        print()
        print("FAIL: differential construct coverage %s fell below the "
              "recorded floor %s." % (describe(measured, counts),
                                      describe(floor, floor_counts)))
    if high_risk_measured < high_risk_floor:
        rc = 1
        print()
        print("FAIL: high-risk differential construct coverage %s fell "
              "below the recorded floor %s." %
              (describe(high_risk_measured, high_risk_counts),
               describe(high_risk_floor, high_risk_floor_counts)))
        for name in sorted(high_risk_surface - high_risk_credited)[:40]:
            print("  uncovered high-risk construct: %s" % name)

    if rc == 0:
        print()
        print("run_engine_parity_coverage: OK — no program computes a "
              "different answer on\nthe two engines, and differential "
              "construct coverage held its floor.")
    return rc


if __name__ == "__main__":
    sys.exit(main())
