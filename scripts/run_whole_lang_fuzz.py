#!/usr/bin/env python3
r"""run_whole_lang_fuzz.py — whole-language 8-way differential, metamorphic and
resilience harness with SDNC-guided adaptive sampling and automatic
S-expression delta-shrinking.

The suite answers one question per generated program: do ALL available
execution paths of the language agree about what the program prints? Eight
oracles participate, each of which can disagree with the others for a reason no
other pair can expose:

  jit-cached    <build>/eshkol-run -r PROG.esk
  jit-uncached  the same with the compiled-artifact cache disabled, which
                separates a genuine result from a reused one
  aot-o0        <build>/eshkol-run -O0 PROG.esk -o BIN && BIN
  aot-o2        <build>/eshkol-run -O2 PROG.esk -o BIN && BIN  (optimisation
                level is a metamorphic axis: O0 and O2 must agree with no
                reference implementation involved at all)
  vm-src        <build>/eshkol-vm-standalone-test PROG.esk
  vm-eskb       the same program through emitted bytecode, which separates a
                compile-time result from a bytecode-execution result
  wasm-node     tests/fuzz/browser_wasm_oracle.mjs in this Node process
  wasm-chrome   the same WebAssembly image inside real headless Google Chrome,
                served over an ephemeral loopback HTTP server

Beyond cross-oracle agreement, most generated programs carry METAMORPHIC laws
(automatic differentiation against a central finite difference, the chart
distance's symmetry and triangle inequality, exp/log round-trip, attention
weights summing to one, hygiene non-capture, promise memoisation). A law that
prints #f is a finding on a single oracle, with no comparison needed.

ADAPTIVE SAMPLING. The suite runs in rounds. After each round the per-family
reward vector (execution-coverage novelty, newly reached language surface,
divergences, timeouts, and an optional external weakness map) is handed to
tests/fuzz/sdnc_fuzz_guide.esk -- an Eshkol program executed by Eshkol -- which
keeps an associative memory across rounds and returns the sampling distribution
for the next round. The controller runs under the engine, so the adaptive policy
is itself a differential subject.

SHRINKING. Any divergent program is reduced by S-expression delta debugging
(drop a top-level form, collapse a subexpression to a same-shaped literal,
simplify a literal) with the ORIGINAL oracle disagreement as the invariant, so
every reported finding is a minimal reproducer.

RESILIENCE. Three out-of-band probes run alongside the differential:
  * cache-key framing: programs differing only in a constant, and the same
    program under different flags and environments, must never collide in the
    compiled-artifact cache or reuse one another's result;
  * bytecode resilience: truncated and byte-mutated .eskb images must be
    refused cleanly -- a non-zero status with a diagnostic, never a signal and
    never a wedge;
  * WebAssembly fail-closed: host operations the WebAssembly image cannot
    provide must refuse cleanly rather than fault.

EVIDENCE. Minimised findings land in <out-dir>/findings/NNN_<family>_<kind>.esk
with a per-oracle header, and every event is emitted as ICC-ingestible
JSON-Lines (kind "runtime_event") to scripts/icc_traces/whole_lang_fuzz.jsonl.

Usage:
  scripts/run_whole_lang_fuzz.py --build-dir DIR [--rounds R] [--per-round N]
      [--seed S] [--oracles a,b,c] [--chrome] [--icc-priorities FILE]
      [--out-dir DIR] [--trace-file FILE] [--timeout SECS] [--jobs N]
      [--shrink-limit N] [--strict-floats] [--no-resilience] [--smoke]

Exit status: 0 when no divergence and no failed law survived verification,
1 otherwise (the "constantly red while anything disagrees" contract the other
differential lanes in this repository use).

Copyright (C) Tsotchke Corporation. MIT License.
SPDX-License-Identifier: MIT
"""

from __future__ import annotations

import argparse
import datetime
import json
import os
import re
import shutil
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(HERE, "lib"))
sys.path.insert(0, HERE)

import normalize_scheme_output as _norm            # noqa: E402
import gen_whole_lang_fuzz as gen                  # noqa: E402

DEFAULT_TRACE = os.path.join(REPO_ROOT, "scripts", "icc_traces", "whole_lang_fuzz.jsonl")
DEFAULT_OUT = os.path.join(REPO_ROOT, "artifacts", "whole-lang-fuzz")
GUIDE = os.path.join(REPO_ROOT, "tests", "fuzz", "sdnc_fuzz_guide.esk")
WASM_ORACLE = os.path.join(REPO_ROOT, "tests", "fuzz", "browser_wasm_oracle.mjs")
WASM_MODULE = os.path.join(REPO_ROOT, "site", "static", "eshkol-vm.js")
SCRATCH_ROOT = os.path.join(REPO_ROOT, ".scratch")

DEFAULT_ORACLES = ("jit-cached", "jit-uncached", "aot-o0", "aot-o2", "vm-src", "vm-eskb", "wasm-node")
BROWSER_ORACLES = ("wasm-chrome", "wasm-edge", "wasm-firefox", "wasm-webkit", "wasm-safari")
ALL_ORACLES = DEFAULT_ORACLES + BROWSER_ORACLES

# Oracles whose `display` appends a newline per call (a filed framing quirk of
# the bytecode VM, tests/vm_parity/found/display_newline_per_call.esk). Any
# comparison involving one of these drops ALL newlines from both sides -- the
# strongest comparison the quirk permits. Values still diverge visibly.
NEWLINE_QUIRK_ORACLES = frozenset(("vm-src", "vm-eskb", "wasm-node", *BROWSER_ORACLES))

# The WebAssembly image reports a fatal program error on stdout/stderr but
# exits 0, because its host shim has no process status to set. Treating that as
# a status divergence would bury every real finding, so an error MARKER in the
# output is what makes a WebAssembly run unusable for comparison.
ERROR_MARKERS = ("ERROR:", "Unhandled exception", "fatal signal", "Assertion",
                 "Segmentation", "OVERFLOW", "unhandled native call",
                 "WASM-ORACLE-ABORT", "WASM-ORACLE-EXCEPTION",
                 "WASM-ORACLE-CHROME")

_VM_NOISE_PREFIXES = ("WARN", "INFO:", "DEBUG", "[ESKB]", "[GPU]",
                      "=== Eshkol VM", "=== Execution complete ===",
                      "remark:", "warning: <unknown>", "[compiled:")

_ANSI = re.compile(r"\x1b\[[0-9;]*[A-Za-z]")
_NUMBER = re.compile(r"[-+]?(?:\d+\.\d*(?:[eE][-+]?\d+)?|\.\d+(?:[eE][-+]?\d+)?"
                     r"|\d+[eE][-+]?\d+|\d+)")


def now():
    return datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def canonicalize(text):
    """Cosmetic canonicalisation that preserves every digit.

    The reference differential lane normalises through
    scripts/lib/normalize_scheme_output.py, which rounds floats to six
    significant digits. That is the right choice there -- it compares against
    an external Scheme whose printer is allowed to differ -- but it is the
    WRONG choice here: this suite's whole point includes automatic
    differentiation and Riemannian geometry, where a difference in the
    seventh significant digit is a finding, not a rendering detail. So the
    numbers are left exactly as printed and a difference between them is
    classified explicitly, against a tolerance the caller controls.

    What is canonicalised: terminal colouring (diagnostics only), the two
    permitted boolean spellings, the quoting of strings inside compound data
    (one engine writes a display'd nested string bare, another quotes it),
    and trailing whitespace. Each maps two already-equal outputs to the same
    text, so none can manufacture an agreement.
    """
    text = _ANSI.sub("", text)
    text = text.replace("#true", "#t").replace("#false", "#f")
    text = _norm.CHAR_IN_DATUM_RE.sub(r"\1", text)
    text = text.replace('"', "")
    lines = [line.rstrip() for line in text.split("\n")]
    while lines and lines[-1] == "":
        lines.pop()
    return "\n".join(lines) + ("\n" if lines else "")


def strip_banner(text):
    keep = []
    for line in _ANSI.sub("", text).split("\n"):
        stripped = line.lstrip()
        if any(stripped.startswith(p) for p in _VM_NOISE_PREFIXES):
            continue
        keep.append(line)
    return "\n".join(keep)


# ───────────────────────────── oracle results ─────────────────────────────

class Result:
    __slots__ = ("oracle", "rc", "out", "err", "timed_out", "compile_failed",
                 "available", "elapsed")

    def __init__(self, oracle):
        self.oracle = oracle
        self.rc = None
        self.out = ""
        self.err = ""
        self.timed_out = False
        self.compile_failed = False
        self.available = True
        self.elapsed = 0.0

    @property
    def errored(self):
        joined = self.out + "\n" + self.err
        return any(m in joined for m in ERROR_MARKERS)

    def usable(self):
        """The oracle produced a value trustworthy enough to compare."""
        if not self.available or self.timed_out or self.compile_failed:
            return False
        if self.errored:
            return False
        return self.rc == 0

    def state(self):
        if not self.available:
            return "unavailable"
        if self.timed_out:
            return "timeout"
        if self.compile_failed:
            return "compile-refused"
        if self.errored:
            return "runtime-error"
        if self.rc != 0:
            return "status-%s" % self.rc
        return "ok"

    def normalized(self, newline_free):
        text = canonicalize(strip_banner(self.out))
        return text.replace("\n", "") if newline_free else text


def run_cmd(cmd, timeout, env=None, cwd=None, stdin_data=None):
    import time
    started = time.time()
    try:
        proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                              timeout=timeout, env=env, cwd=cwd,
                              input=stdin_data.encode() if stdin_data else None)
        return (proc.returncode, proc.stdout.decode("utf-8", "replace"),
                proc.stderr.decode("utf-8", "replace"), False, time.time() - started)
    except subprocess.TimeoutExpired as exc:
        out = (exc.stdout or b"").decode("utf-8", "replace")
        err = (exc.stderr or b"").decode("utf-8", "replace")
        return None, out, err, True, time.time() - started
    except OSError as exc:
        return None, "", "launch refused: %s" % exc, False, time.time() - started


# ───────────────────────────── the harness ─────────────────────────────

class Harness:
    def __init__(self, args):
        self.args = args
        self.build = os.path.abspath(args.build_dir)
        self.eshkol = os.path.join(self.build, "eshkol-run")
        vm = os.path.join(self.build, "eshkol-vm-standalone-test")
        if not os.path.exists(vm):
            vm = os.path.join(self.build, "eshkol-vm-standalone")
        self.vm_bin = vm
        self.timeout = args.timeout
        self.out_dir = os.path.abspath(args.out_dir)
        self.findings_dir = os.path.join(self.out_dir, "findings")
        self.work = os.path.join(self.out_dir, "work")
        for path in (self.out_dir, self.findings_dir, self.work):
            os.makedirs(path, exist_ok=True)
        self.trace_path = os.path.abspath(args.trace_file)
        os.makedirs(os.path.dirname(self.trace_path), exist_ok=True)
        self.trace_handle = open(self.trace_path, "a", encoding="utf-8")
        self.surface = (gen.Surface.load(args.surface)
                        if os.path.exists(args.surface) else gen.Surface.empty())
        self.requested_oracles = None
        self.explicit_oracle_selection = False
        self.main_comparison_count = 0
        self.main_compared_oracles = set()
        self.oracles = self._select_oracles(args)
        self.finding_index = 0
        self.findings = []
        self.events = 0
        self.seen_heads = set()
        self.capabilities = {}
        self.node = shutil.which("node")

    # ---- plumbing ------------------------------------------------------
    def _select_oracles(self, args):
        explicit_oracles = args.oracles is not None
        self.explicit_oracle_selection = explicit_oracles
        if explicit_oracles:
            wanted = [o.strip() for o in args.oracles.split(",") if o.strip()]
            unknown = [o for o in wanted if o not in ALL_ORACLES]
            if unknown:
                raise SystemExit("unknown oracle(s): %s" % ", ".join(unknown))
            wanted = list(dict.fromkeys(wanted))
        else:
            wanted = list(DEFAULT_ORACLES)
        if args.chrome and "wasm-chrome" not in wanted:
            wanted.append("wasm-chrome")
        if explicit_oracles:
            self.requested_oracles = tuple(wanted)
        elif args.chrome:
            # Default discovery remains optional, but --chrome explicitly
            # opts into this engine and must not be silently dropped.
            self.requested_oracles = ("wasm-chrome",)
        present = []
        for name in wanted:
            if name.startswith("jit") or name.startswith("aot"):
                ok = os.path.exists(self.eshkol)
            elif name == "vm-src" or name == "vm-eskb":
                ok = os.path.exists(self.vm_bin) and (
                    name == "vm-src" or os.path.exists(self.eshkol))
            else:
                ok = os.path.exists(WASM_MODULE) and os.path.exists(WASM_ORACLE)
            if ok:
                present.append(name)
            else:
                self.emit("oracle_unavailable", {"oracle": name}, status="SKIP")
        return present

    def emit(self, probe, payload, status="INFO"):
        record = {
            "schema": "icc.runtime_event.v1",
            "kind": "runtime_event",
            "producer": "run_whole_lang_fuzz",
            "probe": probe,
            "status": status,
            "timestamp": now(),
        }
        record.update(payload)
        self.trace_handle.write(json.dumps(record, sort_keys=True) + "\n")
        self.trace_handle.flush()
        self.events += 1

    def close(self):
        self.trace_handle.close()

    def _write(self, path, text):
        with open(path, "w", encoding="utf-8") as handle:
            handle.write(text)
        return path

    # ---- individual oracles --------------------------------------------
    def _jit(self, source, cached):
        name = "jit-cached" if cached else "jit-uncached"
        r = Result(name)
        esk = self._write(os.path.join(self.work, "%s.esk" % name), source)
        env = dict(os.environ)
        cache_dir = os.path.join(self.work, "jit-cache")
        os.makedirs(cache_dir, exist_ok=True)
        env["ESHKOL_JIT_CACHE_DIR"] = cache_dir
        env["ESHKOL_JIT_CACHE"] = "1" if cached else "0"
        env.pop("ESHKOL_LANGUAGE_COVERAGE_TRACE_DIR", None)
        r.rc, r.out, r.err, r.timed_out, r.elapsed = run_cmd(
            [self.eshkol, "-r", esk], self.timeout, env=env)
        return r

    def _aot(self, source, level):
        r = Result("aot-%s" % level.lower())
        esk = self._write(os.path.join(self.work, "aot-%s.esk" % level), source)
        binary = os.path.join(self.work, "aot-%s.bin" % level)
        if os.path.exists(binary):
            os.remove(binary)
        crc, cout, cerr, cto, _ = run_cmd(
            [self.eshkol, "-%s" % level, esk, "-o", binary], self.timeout)
        if cto:
            r.timed_out = True
            r.err = cerr
            return r
        if crc != 0 or not os.path.exists(binary):
            r.compile_failed = True
            r.rc = crc
            r.err = cerr + cout
            return r
        r.rc, r.out, r.err, r.timed_out, r.elapsed = run_cmd([binary], self.timeout)
        return r

    def _vm_src(self, source, coverage_dir=None):
        r = Result("vm-src")
        esk = self._write(os.path.join(self.work, "vm-src.esk"), source)
        env = dict(os.environ, ESHKOL_VM_NO_DISASM="1")
        if coverage_dir:
            env["ESHKOL_LANGUAGE_COVERAGE_TRACE_DIR"] = coverage_dir
        else:
            env.pop("ESHKOL_LANGUAGE_COVERAGE_TRACE_DIR", None)
        r.rc, r.out, r.err, r.timed_out, r.elapsed = run_cmd(
            [self.vm_bin, esk], self.timeout, env=env)
        return r

    def _vm_eskb(self, source):
        r = Result("vm-eskb")
        esk = self._write(os.path.join(self.work, "vm-eskb.esk"), source)
        eskb = os.path.join(self.work, "vm-eskb.eskb")
        if os.path.exists(eskb):
            os.remove(eskb)
        crc, cout, cerr, cto, _ = run_cmd(
            [self.eshkol, "--profile", "hosted-vm", "--emit-eskb", eskb, esk],
            self.timeout)
        if cto:
            r.timed_out = True
            r.err = cerr
            return r
        if crc != 0 or not os.path.exists(eskb):
            r.compile_failed = True
            r.rc = crc
            r.err = cerr + cout
            return r
        env = dict(os.environ, ESHKOL_VM_NO_DISASM="1")
        r.rc, r.out, r.err, r.timed_out, r.elapsed = run_cmd(
            [self.vm_bin, eskb], self.timeout, env=env)
        return r

    def _wasm(self, source, engine):
        r = Result("wasm-" + engine)
        if not self.node:
            r.available = False
            r.err = "node is not on PATH"
            return r
        esk = self._write(os.path.join(self.work, "%s.esk" % r.oracle), source)
        cmd = [self.node, WASM_ORACLE, "--wasm", WASM_MODULE,
               "--timeout", str(int(self.timeout * 1000)), "--jsonl"]
        if engine != "node":
            cmd += ["--browser", engine]
            if engine == "chrome" and self.args.chrome_binary:
                cmd += ["--chrome-binary", self.args.chrome_binary]
            if self.args.python:
                cmd += ["--python", self.args.python]
        cmd.append(esk)
        budget = self.timeout + (120 if engine != "node" else 30)
        rc, out, err, timed_out, elapsed = run_cmd(cmd, budget)
        r.elapsed = elapsed
        if timed_out:
            r.timed_out = True
            r.err = err
            return r
        record = None
        for line in out.split("\n"):
            line = line.strip()
            if not line:
                continue
            try:
                record = json.loads(line)
            except ValueError:
                continue
        if record is None:
            r.compile_failed = True
            r.rc = rc
            r.err = err or "the oracle produced no record"
            return r
        if record.get("unavailable"):
            r.available = False
            r.err = record.get("stderr", "")
            return r
        r.out = record.get("stdout", "")
        r.err = record.get("stderr", "")
        r.rc = 1 if record.get("trapped") else int(record.get("exit", 0))
        return r

    def run_oracles(self, source, oracles=None, coverage_dir=None):
        wanted = oracles if oracles is not None else self.oracles
        results = {}
        for name in wanted:
            if name == "jit-cached":
                results[name] = self._jit(source, True)
            elif name == "jit-uncached":
                results[name] = self._jit(source, False)
            elif name == "aot-o0":
                results[name] = self._aot(source, "O0")
            elif name == "aot-o2":
                results[name] = self._aot(source, "O2")
            elif name == "vm-src":
                results[name] = self._vm_src(source, coverage_dir=coverage_dir)
            elif name == "vm-eskb":
                results[name] = self._vm_eskb(source)
            elif name == "wasm-node" or name in BROWSER_ORACLES:
                results[name] = self._wasm(source, name.removeprefix("wasm-"))
        return results

    # ---- comparison -----------------------------------------------------
    def compare(self, results, oracles=None):
        """Return (divergences, agreement, usable_names).

        A pair is compared newline-free whenever either side carries the
        documented per-call newline framing. A difference that survives that
        normalisation but consists only of numbers agreeing to a relative
        tolerance is reported separately as a numeric-precision observation,
        because an engine compiled to a different floating-point backend may
        legitimately land one unit in the last place away; it becomes a hard
        divergence under --strict-floats.
        """
        names = [n for n in (oracles or self.oracles) if n in results]
        usable = [n for n in names if results[n].usable()]
        divergences = []
        agreement = {}

        for i, a in enumerate(usable):
            for b in usable[i + 1:]:
                newline_free = (a in NEWLINE_QUIRK_ORACLES or b in NEWLINE_QUIRK_ORACLES)
                left = results[a].normalized(newline_free)
                right = results[b].normalized(newline_free)
                if left == right:
                    agreement[(a, b)] = "agree"
                    continue
                kind = classify_difference(left, right, self.args.float_tolerance)
                if kind == "numeric" and not self.args.strict_floats:
                    agreement[(a, b)] = "numeric"
                    divergences.append({
                        "kind": "NUMERIC_PRECISION", "oracles": [a, b],
                        "left": left, "right": right, "gating": False,
                    })
                    continue
                agreement[(a, b)] = "differ"
                divergences.append({
                    "kind": "VALUE_DIVERGENCE", "oracles": [a, b],
                    "left": left, "right": right, "gating": True,
                })

        # An oracle that refuses or faults while another one runs the same
        # program cleanly is itself a divergence: the program is closed and
        # deterministic, so there is no legitimate reason for exactly one path
        # to be unable to execute it.
        if usable:
            for n in names:
                r = results[n]
                if r.usable() or not r.available:
                    continue
                divergences.append({
                    "kind": "ORACLE_%s" % r.state().upper().replace("-", "_"),
                    "oracles": [n, usable[0]],
                    "left": r.state(), "right": "ok",
                    "detail": (r.err or r.out)[-400:],
                    "gating": not (r.timed_out and not self.args.strict_timeouts),
                })

        return divergences, agreement, usable

    def record_main_comparisons(self, agreement):
        """Count only comparisons from generated programs in the main loop."""
        self.main_comparison_count += len(agreement)
        for a, b in agreement:
            self.main_compared_oracles.update((a, b))

    def failed_laws(self, results):
        """Metamorphic laws that printed #f, per oracle. These need no
        comparison at all: the program asserts a property that must hold."""
        failures = []
        for name, r in results.items():
            if not r.available or r.timed_out:
                continue
            for line in strip_banner(r.out).split("\n"):
                text = line.strip()
                if not text.startswith("law-"):
                    continue
                if text.endswith(":#f") or text.endswith(": #f") or ":#f" in text:
                    failures.append({"oracle": name, "law": text})
        return failures

    # ---- capability probing --------------------------------------------
    def probe_capabilities(self):
        """Decide whether the gated families can run. A gated family is enabled
        only when at least two oracles execute its probe cleanly, so the corpus
        is never filled with programs whose only output is a refusal, and the
        family turns itself on the moment the surface lands in a second
        engine."""
        probes = {
            "hott": '(display (hott-eval (quote x)))',
            "dnc": '(define m (make-dnc-memory 8 4))(display (dnc-memory? m))',
            "sdnc": '(define t (sdnc-program "fib"))(display (sdnc? t))',
        }
        enabled = {}
        for key, body in probes.items():
            supporting = []
            for name in self.oracles:
                results = self.run_oracles(body + "\n", oracles=[name])
                if results[name].usable():
                    supporting.append(name)
            enabled[key] = supporting
            self.emit("capability_probe", {"capability": key,
                                           "supporting_oracles": supporting},
                      status="PASS" if len(supporting) >= 2 else "SKIP")
        self.capabilities = enabled
        return enabled

    def gated_families(self):
        supported = [k for k, v in self.capabilities.items() if len(v) >= 2]
        return ("cognitive_hott",) if supported else ()

    def capability_oracles(self, program):
        """Oracles that may participate for this program. A gated template is
        compared only across the oracles whose capability probe passed."""
        if program.family != "cognitive_hott":
            return self.oracles
        key = {"hott_path_algebra": "hott", "dnc_memory": "dnc",
               "sdnc_program": "sdnc"}.get(program.template)
        supporting = self.capabilities.get(key, [])
        return [n for n in self.oracles if n in supporting]

    # ---- shrinking ------------------------------------------------------
    def signature(self, divergences):
        """The invariant a shrink must preserve: which oracle pairs disagree and
        in what way, ignoring the values themselves (which shrink by design)."""
        return sorted({(d["kind"], tuple(d["oracles"])) for d in divergences
                       if d.get("gating")})

    def shrink(self, program, target_signature, oracles):
        """Delta-debug `program` down while the disagreement signature holds."""
        current = program
        budget = self.args.shrink_limit
        improved = True
        rounds = 0
        while improved and budget > 0:
            improved = False
            rounds += 1
            for candidate in gen.shrink_candidates(current):
                if budget <= 0:
                    break
                budget -= 1
                source = candidate.source
                if not source.strip():
                    continue
                results = self.run_oracles(source, oracles=oracles)
                divergences, _, _ = self.compare(results, oracles=oracles)
                if self.signature(divergences) == target_signature:
                    current = candidate
                    improved = True
                    break
        self.emit("shrink", {"program": program.name,
                             "original_bytes": len(program.source),
                             "minimized_bytes": len(current.source),
                             "passes": rounds,
                             "probes_used": self.args.shrink_limit - budget})
        return current

    # ---- finding records ------------------------------------------------
    def record_finding(self, program, kind, divergences, laws, results, oracles,
                       minimized=None):
        self.finding_index += 1
        minimized = minimized or program
        path = os.path.join(
            self.findings_dir,
            "%03d_%s_%s.esk" % (self.finding_index, program.family,
                                kind.lower().replace("_", "-")))
        header = [
            ";;; Minimised reproducer %03d" % self.finding_index,
            ";;; family   : %s" % program.family,
            ";;; template : %s" % program.template,
            ";;; origin   : %s" % program.origin,
            ";;; kind     : %s" % kind,
            ";;; original : %d bytes -> minimised: %d bytes"
            % (len(program.source), len(minimized.source)),
            ";;;",
            ";;; Per-oracle result on the ORIGINAL program:",
        ]
        for name in oracles:
            r = results.get(name)
            if r is None:
                continue
            first = (strip_banner(r.out).strip().split("\n") or [""])[0][:110]
            header.append(";;;   %-13s %-16s %s" % (name, r.state(), first))
        if divergences:
            header.append(";;;")
            header.append(";;; Disagreements:")
            for d in divergences:
                header.append(";;;   %-20s %s" % (d["kind"], " vs ".join(d["oracles"])))
                header.append(";;;     left : %s" % str(d.get("left"))[:160])
                header.append(";;;     right: %s" % str(d.get("right"))[:160])
        if laws:
            header.append(";;;")
            header.append(";;; Metamorphic laws that did not hold:")
            for law in laws:
                header.append(";;;   %-13s %s" % (law["oracle"], law["law"]))
        header.append(";;;")
        header.append(";;; Reproduce: scripts/run_whole_lang_fuzz.py --build-dir DIR \\")
        header.append(";;;   --seed %d --per-round %d --rounds %d"
                      % (self.args.seed, self.args.per_round, self.args.rounds))
        header.append("")
        self._write(path, "\n".join(header) + minimized.source)
        self.emit("divergence", {
            "program": program.name,
            "family": program.family,
            "template": program.template,
            "divergence_kind": kind,
            "oracles": oracles,
            "divergences": [{k: v for k, v in d.items() if k != "detail"}
                            for d in divergences],
            "failed_laws": laws,
            "reproducer": os.path.relpath(path, REPO_ROOT),
        }, status="FAIL")
        self.findings.append({
            "index": self.finding_index, "program": program.name,
            "family": program.family, "kind": kind,
            "path": os.path.relpath(path, REPO_ROOT),
            "divergences": divergences, "laws": laws,
            "minimized_bytes": len(minimized.source),
        })
        return path


def classify_difference(left, right, tolerance):
    """"numeric" when the two texts differ ONLY in numbers that agree to a
    relative tolerance; "value" otherwise."""
    left_nums = _NUMBER.findall(left)
    right_nums = _NUMBER.findall(right)
    if len(left_nums) != len(right_nums) or not left_nums:
        return "value"
    if _NUMBER.sub("#", left) != _NUMBER.sub("#", right):
        return "value"
    for a, b in zip(left_nums, right_nums):
        try:
            x, y = float(a), float(b)
        except ValueError:
            return "value"
        scale = max(abs(x), abs(y), 1.0)
        if abs(x - y) / scale > tolerance:
            return "value"
    return "numeric"


# ───────────────────────────── coverage novelty ─────────────────────────────

def read_coverage_heads(trace_dir):
    """Union of every head name recorded in a runtime coverage trace directory.
    The trace format is JSON-Lines with a name field; anything unparseable is
    skipped rather than guessed at."""
    heads = set()
    if not trace_dir or not os.path.isdir(trace_dir):
        return heads
    for root, _dirs, files in os.walk(trace_dir):
        for base in files:
            path = os.path.join(root, base)
            try:
                with open(path, "r", encoding="utf-8", errors="replace") as handle:
                    for line in handle:
                        line = line.strip()
                        if not line:
                            continue
                        if line.startswith("{"):
                            try:
                                obj = json.loads(line)
                            except ValueError:
                                continue
                            for key in ("name", "head", "builtin", "symbol"):
                                value = obj.get(key)
                                if isinstance(value, str):
                                    heads.add(value)
                        else:
                            heads.add(line.split()[0])
            except OSError:
                continue
    return heads


# ───────────────────────────── resilience probes ─────────────────────────────

class Resilience:
    """The three framing probes. Each returns a list of finding dicts; an empty
    list is a pass."""

    def __init__(self, harness):
        self.h = harness

    # -- cache-key framing --------------------------------------------
    def cache_key_framing(self):
        h = self.h
        findings = []
        if not os.path.exists(h.eshkol):
            return findings
        # Two sources that differ only in a constant, and one source run under
        # two different optimisation levels and two different cache settings.
        variants = []
        for marker in (11, 22):
            variants.append((
                "constant-%d" % marker,
                '(display %d)(newline)\n' % marker,
                str(marker)))
        for label, source, expected in variants:
            for cached in (True, False):
                r = h._jit(source, cached)
                got = canonicalize(strip_banner(r.out)).strip()
                if got != expected:
                    findings.append({
                        "probe": "cache_key_framing", "variant": label,
                        "cached": cached, "expected": expected, "got": got,
                        "state": r.state(),
                    })
        # The same program compiled at both optimisation levels must produce
        # the same value, and neither may serve the other's binary.
        source = '(define (f n) (* n 3))(display (f 7))(newline)\n'
        o0 = h._aot(source, "O0")
        o2 = h._aot(source, "O2")
        if o0.usable() and o2.usable():
            if (canonicalize(strip_banner(o0.out)).strip()
                    != canonicalize(strip_banner(o2.out)).strip()):
                findings.append({
                    "probe": "cache_key_framing", "variant": "opt-level-pair",
                    "expected": canonicalize(strip_banner(o0.out)).strip(),
                    "got": canonicalize(strip_banner(o2.out)).strip(),
                })
        # A distinct environment must not hand back the previous result.
        env_source = '(display (+ 1 2))(newline)\n'
        esk = h._write(os.path.join(h.work, "cache-env.esk"), env_source)
        for cache_flag in ("0", "1"):
            env = dict(os.environ, ESHKOL_JIT_CACHE=cache_flag,
                       ESHKOL_JIT_CACHE_DIR=os.path.join(h.work, "cache-env-%s" % cache_flag))
            os.makedirs(env["ESHKOL_JIT_CACHE_DIR"], exist_ok=True)
            rc, out, err, timed_out, _ = run_cmd([h.eshkol, "-r", esk], h.timeout, env=env)
            got = canonicalize(strip_banner(out)).strip()
            if timed_out or rc != 0 or got != "3":
                findings.append({
                    "probe": "cache_key_framing", "variant": "env-%s" % cache_flag,
                    "expected": "3", "got": got, "rc": rc, "timed_out": timed_out,
                })
        h.emit("cache_key_framing", {"findings": findings},
               status="PASS" if not findings else "FAIL")
        return findings

    # -- bytecode resilience ------------------------------------------
    def eskb_resilience(self, seed):
        """Feed truncated and byte-mutated bytecode to the standalone engine.
        Required behaviour: a clean refusal. A non-zero status with a
        diagnostic is a PASS; a signal, an assertion or a wedge is a finding.
        A status of 0 with no diagnostic is also a finding -- silently
        accepting a mutated image is the dangerous case."""
        import random
        h = self.h
        findings = []
        if not (os.path.exists(h.eshkol) and os.path.exists(h.vm_bin)):
            return findings
        source = ('(define (fact n) (if (= n 0) 1 (* n (fact (- n 1)))))\n'
                  '(display (fact 6))(newline)\n')
        esk = h._write(os.path.join(h.work, "eskb-base.esk"), source)
        eskb = os.path.join(h.work, "eskb-base.eskb")
        if os.path.exists(eskb):
            os.remove(eskb)
        rc, _out, err, timed_out, _ = run_cmd(
            [h.eshkol, "--profile", "hosted-vm", "--emit-eskb", eskb, esk], h.timeout)
        if timed_out or rc != 0 or not os.path.exists(eskb):
            h.emit("eskb_resilience", {"note": "bytecode emission unavailable",
                                       "stderr": err[-300:]}, status="SKIP")
            return findings
        with open(eskb, "rb") as handle:
            image = handle.read()

        rng = random.Random(seed)
        cases = []
        for fraction in (0.0, 0.05, 0.25, 0.5, 0.75, 0.95):
            cut = int(len(image) * fraction)
            cases.append(("truncated-%d" % int(fraction * 100), image[:cut]))
        for index in range(8):
            if not image:
                break
            data = bytearray(image)
            for _ in range(rng.randint(1, 6)):
                position = rng.randrange(len(data))
                data[position] = rng.randrange(256)
            cases.append(("mutated-%d" % index, bytes(data)))
        # A header that is right about its own size but wrong about everything
        # after it is the case a length check alone would wave through.
        if len(image) > 64:
            data = bytearray(image)
            for position in range(32, min(len(data), 512)):
                data[position] = 0xFF
            cases.append(("header-kept-body-filled", bytes(data)))

        for label, payload in cases:
            path = os.path.join(h.work, "eskb-%s.eskb" % label)
            with open(path, "wb") as handle:
                handle.write(payload)
            env = dict(os.environ, ESHKOL_VM_NO_DISASM="1")
            rc, out, err, timed_out, elapsed = run_cmd(
                [h.vm_bin, path], min(h.timeout, 30), env=env)
            joined = out + "\n" + err
            signalled = rc is not None and rc < 0
            assertion = ("Assertion" in joined or "Segmentation" in joined
                         or "abort" in joined.lower())
            accepted_silently = (rc == 0 and not any(
                m in joined for m in ("ERROR", "error", "refus", "invalid",
                                      "malformed", "truncat")))
            if timed_out or signalled or assertion or (
                    accepted_silently and label != "truncated-0"):
                findings.append({
                    "probe": "eskb_resilience", "case": label,
                    "bytes": len(payload), "rc": rc, "timed_out": timed_out,
                    "signalled": signalled, "assertion": assertion,
                    "accepted_silently": accepted_silently,
                    "detail": joined[-300:], "elapsed": round(elapsed, 3),
                })
        h.emit("eskb_resilience", {"cases": len(cases), "findings": findings},
               status="PASS" if not findings else "FAIL")
        return findings

    # -- WebAssembly fail-closed --------------------------------------
    def wasm_fail_closed(self):
        """Host operations the WebAssembly image cannot provide must refuse
        cleanly: a diagnostic and no further output, never a trap that takes the
        whole instance down."""
        h = self.h
        findings = []
        wasm_lanes = [lane for lane in ("wasm-node", *BROWSER_ORACLES) if lane in h.oracles]
        if not wasm_lanes:
            return findings
        oracle = wasm_lanes[0]
        probes = {
            "file-read": '(display "before")(newline)'
                         '(define p (open-input-file "no-such-source-file"))'
                         '(display "after")(newline)\n',
            "file-write": '(display "before")(newline)'
                          '(define p (open-output-file "no-such-sink-file"))'
                          '(display "after")(newline)\n',
            "process-exit-status": '(display "before")(newline)(exit 3)\n',
            "deep-recursion": ('(define (down n) (if (= n 0) 0 (+ 1 (down (- n 1)))))'
                               '(display "before")(newline)(display (down 200000))(newline)\n'),
        }
        for label, source in probes.items():
            results = h.run_oracles(source, oracles=[oracle])
            r = results[oracle]
            joined = r.out + "\n" + r.err
            trapped_hard = ("WASM-ORACLE-ABORT" in joined
                            or "RuntimeError" in joined
                            or "memory access out of bounds" in joined)
            lost_prior_output = "before" not in r.out
            if r.timed_out or trapped_hard or lost_prior_output:
                findings.append({
                    "probe": "wasm_fail_closed", "case": label,
                    "state": r.state(), "timed_out": r.timed_out,
                    "trapped": trapped_hard, "lost_prior_output": lost_prior_output,
                    "detail": joined[-300:],
                })
        h.emit("wasm_fail_closed", {"oracle": oracle, "findings": findings},
               status="PASS" if not findings else "FAIL")
        return findings


# ───────────────────────────── the adaptive controller ───────────────────────

SDNC_BACKEND_REGION = (
    ";;; MEMORY-BACKEND-BEGIN",
    ";;; MEMORY-BACKEND-END",
)

SDNC_BACKEND_BODY = """;;; MEMORY-BACKEND-BEGIN
;;; Substituted by scripts/run_whole_lang_fuzz.py: the capability probe found
;;; the deterministic cognitive memory builtins in this engine, so the
;;; controller's cross-round store becomes the engine's own addressed memory.
;;; A family writes and reads at its own location address under a sharp
;;; addressing factor, which is exact for distinct families -- the same
;;; guarantee the pure backend gives -- so the policy above the store is
;;; unchanged and only the mechanism differs.
(define memory-backend "cognitive-dnc")
(define memory-sharpness 10000.0)
(define (memory-make slots width) (make-dnc-memory slots key-width))
(define (memory-write mem index key value)
  (let ((address (dnc-loc-address (modulo index memory-slots)
                                  memory-sharpness memory-slots)))
    (dnc-write! mem address (make-vector key-width 1.0)
                (make-vector key-width value))
    mem))
(define (memory-read mem index key)
  (vector-ref (dnc-read mem (dnc-loc-address (modulo index memory-slots)
                                             memory-sharpness memory-slots))
              0))
;;; MEMORY-BACKEND-END"""


def guide_source(use_cognitive_memory):
    with open(GUIDE, "r", encoding="utf-8") as handle:
        text = handle.read()
    if not use_cognitive_memory:
        return text
    begin, end = SDNC_BACKEND_REGION
    start = text.find(begin)
    stop = text.find(end)
    if start < 0 or stop < 0:
        return text
    return text[:start] + SDNC_BACKEND_BODY + text[stop + len(end):]


def esk_string(text):
    out = ['"']
    for ch in str(text):
        if ch == "\\":
            out.append("\\\\")
        elif ch == '"':
            out.append('\\"')
        else:
            out.append(ch)
    out.append('"')
    return "".join(out)


def esk_float(value):
    text = repr(float(value))
    if "e" not in text and "E" not in text and "." not in text:
        text += ".0"
    return text


def build_guide_program(round_index, metrics, weights, decay, floor, exploration,
                        use_cognitive_memory=False):
    """Render the single `define` the controller consumes, prepended to the
    controller's own source. Concatenation (rather than a file read inside the
    controller) keeps the controller a closed program, which is what lets it be
    executed by every oracle as a differential subject in its own right."""
    records = []
    for family in sorted(metrics):
        m = metrics[family]
        records.append("      (%s %s %d %d %d %d %d %s)" % (
            esk_string(family),
            esk_float(weights.get(family, 0.0)),
            int(m.get("novelty", 0)),
            int(m.get("new_surface", 0)),
            int(m.get("divergences", 0)),
            int(m.get("timeouts", 0)),
            int(m.get("programs", 0)),
            esk_float(m.get("icc_weakness", 0.0)),
        ))
    prelude = (
        "(define fuzz-round-input\n"
        "  '((round . %d)\n"
        "    (decay . %s)\n"
        "    (floor . %s)\n"
        "    (exploration . %s)\n"
        "    (families\n%s)))\n"
    ) % (round_index, esk_float(decay), esk_float(floor), esk_float(exploration),
         "\n".join(records))
    return prelude + guide_source(use_cognitive_memory)


WEIGHT_LINE = re.compile(r"SDNC-WEIGHTS-JSON\s*(\{.*\})")


def parse_guide_output(text):
    """Pull the weight map and the controller's own self-check out of its
    output. A controller run whose distribution does not sum to one is reported
    as a finding rather than silently used."""
    weights = None
    total = None
    rows = []
    for line in text.split("\n"):
        line = line.strip()
        match = WEIGHT_LINE.search(line)
        if match:
            try:
                weights = json.loads(match.group(1))
            except ValueError:
                weights = None
        elif line.startswith("SDNC-SUM "):
            try:
                total = float(line.split()[1])
            except (IndexError, ValueError):
                total = None
        elif line.startswith("SDNC-FAMILY "):
            rows.append(line)
    return weights, total, rows


def comparison_gate_failures(requested_oracles, discovered_oracles,
                             compared_oracles, comparison_count,
                             require_two_requested=False):
    """Return hard failures for a differential run with no real comparison.

    ``requested_oracles`` is ``None`` for ordinary default discovery;
    discovery may therefore omit unavailable engines without turning that
    omission into a requested-engine failure.  Explicitly selected engines
    (including ``--chrome``) must be discovered and must appear in at least one
    actual usable pair comparison.  Only an explicit ``--oracles`` selection
    enables the minimum-two-engine check; ``--chrome`` alone augments default
    discovery and still requires Chrome participation.
    """
    failures = []
    if requested_oracles is not None:
        requested = tuple(dict.fromkeys(requested_oracles))
        if require_two_requested and len(requested) < 2:
            failures.append({
                "kind": "TOO_FEW_REQUESTED_ENGINES",
                "detail": "at least two distinct engines are required",
                "engines": list(requested),
            })
        missing = sorted(set(requested) - set(discovered_oracles))
        if missing:
            failures.append({
                "kind": "REQUESTED_ENGINE_MISSING",
                "detail": "explicitly requested engine was not available",
                "engines": missing,
            })
        untested = sorted(set(requested) - set(compared_oracles))
        if not missing and untested:
            failures.append({
                "kind": "REQUESTED_ENGINE_NOT_COMPARED",
                "detail": "explicitly requested engine never joined a real comparison",
                "engines": untested,
            })
    if comparison_count == 0:
        failures.append({
            "kind": "ZERO_COMPARISONS",
            "detail": "the run produced no actual engine-to-engine comparison",
        })
    return failures


# ───────────────────────────── round orchestration ───────────────────────────

def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--build-dir", default=os.path.join(REPO_ROOT, "build"))
    parser.add_argument("--seed", type=int, default=20261127)
    parser.add_argument("--rounds", type=int, default=2)
    parser.add_argument("--per-round", type=int, default=20)
    parser.add_argument("--oracles", default=None,
                        help="comma-separated subset of: %s" % ", ".join(ALL_ORACLES))
    parser.add_argument("--chrome", action="store_true",
                        help="add the real headless Google Chrome oracle")
    parser.add_argument("--chrome-binary", default=None)
    parser.add_argument("--python", default=None,
                        help="interpreter the browser oracle uses for Playwright")
    parser.add_argument("--timeout", type=float, default=90.0)
    parser.add_argument("--out-dir", default=DEFAULT_OUT)
    parser.add_argument("--trace-file", default=DEFAULT_TRACE)
    parser.add_argument("--surface", default=gen.DEFAULT_SURFACE)
    parser.add_argument("--icc-priorities", default=None,
                        help="JSON weakness / contract-gap priority map per family")
    parser.add_argument("--weights", default=None,
                        help="JSON starting weight map (otherwise uniform)")
    parser.add_argument("--mutation-rate", type=float, default=0.25)
    parser.add_argument("--shrink-limit", type=int, default=120,
                        help="oracle probes a single shrink may spend")
    parser.add_argument("--float-tolerance", type=float, default=1e-9)
    parser.add_argument("--strict-floats", action="store_true",
                        help="treat a last-place numeric difference as gating")
    parser.add_argument("--strict-timeouts", action="store_true",
                        help="treat a single-oracle timeout as gating")
    parser.add_argument("--no-resilience", action="store_true")
    parser.add_argument("--no-coverage-trace", action="store_true")
    parser.add_argument("--smoke", action="store_true",
                        help="one short round, for a quick confidence check")
    parser.add_argument("--json-summary", default=None)
    args = parser.parse_args(argv)

    if args.smoke:
        args.rounds = 1
        args.per_round = min(args.per_round, 6)
        args.shrink_limit = min(args.shrink_limit, 30)

    harness = Harness(args)
    if not harness.oracles:
        print("no execution oracle is available under %s" % harness.build,
              file=sys.stderr)
        return 2

    requested_setup_failures = comparison_gate_failures(
        harness.requested_oracles, harness.oracles, (), 0,
        require_two_requested=harness.explicit_oracle_selection)
    requested_setup_failures = [failure for failure in requested_setup_failures
                                if failure["kind"] in (
                                    "TOO_FEW_REQUESTED_ENGINES",
                                    "REQUESTED_ENGINE_MISSING")]
    if requested_setup_failures:
        for failure in requested_setup_failures:
            print("comparison gate: %s: %s" %
                  (failure["kind"], failure["detail"]), file=sys.stderr)
        harness.emit("comparison_gate", {"failures": requested_setup_failures},
                     status="FAIL")
        harness.close()
        return 2

    print("=== whole-language differential suite ===")
    print("build    : %s" % harness.build)
    print("oracles  : %s" % ", ".join(harness.oracles))
    print("seed     : %d   rounds: %d   per round: %d"
          % (args.seed, args.rounds, args.per_round))
    print("evidence : %s" % os.path.relpath(harness.out_dir, REPO_ROOT))
    print("trace    : %s" % os.path.relpath(harness.trace_path, REPO_ROOT))

    harness.emit("suite_start", {
        "oracles": harness.oracles, "seed": args.seed, "rounds": args.rounds,
        "per_round": args.per_round, "build_dir": os.path.basename(harness.build),
    })

    print("\n-- capability probe --")
    capabilities = harness.probe_capabilities()
    for key in sorted(capabilities):
        support = capabilities[key]
        print("  %-6s %s" % (key, ", ".join(support) if support else "(no oracle)"))
    gated = harness.gated_families()
    use_cognitive_memory = len(capabilities.get("dnc", [])) >= 2
    if gated:
        print("  gated families enabled: %s" % ", ".join(gated))
    print("  controller memory backend: %s"
          % ("cognitive-dnc" if use_cognitive_memory else "pure-associative"))

    icc_priorities = gen.load_weights(args.icc_priorities)
    if icc_priorities:
        print("  external priority map: %d families" % len(icc_priorities))

    families = gen.enabled_families(include_gated=gated)
    if args.weights:
        weights = gen.normalize_weights(gen.load_weights(args.weights), families)
    else:
        weights = gen.normalize_weights({}, families)

    totals = {
        "programs": 0, "divergences": 0, "gating_divergences": 0,
        "numeric_observations": 0, "failed_laws": 0, "timeouts": 0,
    }
    round_reports = []
    resilience_findings = []

    for round_index in range(1, args.rounds + 1):
        print("\n== round %d/%d ==" % (round_index, args.rounds))
        round_seed = args.seed * 1000 + round_index
        programs = gen.generate(round_seed, args.per_round, weights=weights,
                                families=families, surface=harness.surface,
                                prefix="wlf%d" % round_index,
                                mutation_rate=args.mutation_rate,
                                include_gated=gated)
        coverage_dir = None
        if not args.no_coverage_trace:
            coverage_dir = os.path.join(harness.out_dir,
                                        "coverage-round-%d" % round_index)
            os.makedirs(coverage_dir, exist_ok=True)

        metrics = {fam: {"programs": 0, "novelty": 0, "new_surface": 0,
                         "divergences": 0, "timeouts": 0,
                         "icc_weakness": float(icc_priorities.get(fam, 0.0))}
                   for fam in families}
        agreement_counts = {}
        before_heads = set(harness.seen_heads)

        for program in programs:
            oracles = harness.capability_oracles(program)
            if len(oracles) < 2:
                harness.emit("program_skipped", {
                    "program": program.name, "family": program.family,
                    "reason": "fewer than two capable oracles"}, status="SKIP")
                continue
            results = harness.run_oracles(program.source, oracles=oracles,
                                          coverage_dir=coverage_dir)
            divergences, agreement, usable = harness.compare(results, oracles=oracles)
            harness.record_main_comparisons(agreement)
            laws = harness.failed_laws(results)

            totals["programs"] += 1
            metrics[program.family]["programs"] += 1
            for pair, verdict in agreement.items():
                key = "%s|%s" % pair
                bucket = agreement_counts.setdefault(key, {"agree": 0, "numeric": 0,
                                                           "differ": 0})
                bucket[verdict] += 1

            fresh = program.surface_heads - harness.seen_heads
            harness.seen_heads |= program.surface_heads
            metrics[program.family]["new_surface"] += len(fresh)
            metrics[program.family]["novelty"] += 1 if fresh else 0

            timed_out = sum(1 for r in results.values() if r.timed_out)
            metrics[program.family]["timeouts"] += timed_out
            totals["timeouts"] += timed_out

            gating = [d for d in divergences if d.get("gating")]
            numeric = [d for d in divergences if not d.get("gating")]
            totals["numeric_observations"] += len(numeric)
            totals["divergences"] += len(divergences)
            totals["failed_laws"] += len(laws)

            if gating or laws:
                metrics[program.family]["divergences"] += 1
                kind = gating[0]["kind"] if gating else "LAW_VIOLATION"
                minimized = program
                if gating:
                    minimized = harness.shrink(program, harness.signature(gating),
                                               oracles)
                totals["gating_divergences"] += len(gating)
                path = harness.record_finding(program, kind, divergences, laws,
                                              results, oracles, minimized=minimized)
                print("  FINDING %-22s %-18s -> %s"
                      % (program.name, kind, os.path.basename(path)))

        runtime_heads = read_coverage_heads(coverage_dir)
        declared_hit = runtime_heads & harness.surface.all_names
        print("  programs executed      : %d" % sum(
            m["programs"] for m in metrics.values()))
        print("  surface heads (static) : %d total, %d new this round"
              % (len(harness.seen_heads), len(harness.seen_heads - before_heads)))
        if runtime_heads:
            print("  surface heads (runtime trace): %d declared names observed"
                  % len(declared_hit))

        print("  oracle agreement matrix:")
        for key in sorted(agreement_counts):
            bucket = agreement_counts[key]
            left, right = key.split("|")
            print("    %-13s vs %-13s agree=%-4d numeric=%-3d differ=%d"
                  % (left, right, bucket["agree"], bucket["numeric"], bucket["differ"]))

        # ---- hand the round to the Eshkol controller -----------------
        previous = dict(weights)
        guide_program = build_guide_program(
            round_index, metrics, previous, decay=0.7, floor=0.02,
            exploration=0.15, use_cognitive_memory=use_cognitive_memory)
        guide_path = os.path.join(harness.out_dir,
                                  "sdnc_round_%d.esk" % round_index)
        harness._write(guide_path, guide_program)
        guide_oracle = ("jit-cached" if "jit-cached" in harness.oracles
                        else harness.oracles[0])
        guide_results = harness.run_oracles(guide_program, oracles=[guide_oracle])
        guide_result = guide_results[guide_oracle]
        new_weights, total, rows = parse_guide_output(strip_banner(guide_result.out))
        controller_ok = (new_weights is not None and total is not None
                         and abs(total - 1.0) < 1e-6)
        harness.emit("adaptive_round", {
            "round": round_index, "oracle": guide_oracle,
            "controller_state": guide_result.state(),
            "metrics": metrics, "weights_in": previous,
            "weights_out": new_weights, "distribution_sum": total,
            "program": os.path.relpath(guide_path, REPO_ROOT),
        }, status="PASS" if controller_ok else "FAIL")

        print("  adaptive controller (%s, %s):" % (guide_oracle, guide_result.state()))
        if controller_ok:
            for row in rows:
                print("    %s" % row)
            shifts = []
            for fam in sorted(new_weights):
                delta = new_weights[fam] - previous.get(fam, 0.0)
                shifts.append("%s %+0.4f" % (fam, delta))
            print("    weight shift: %s" % ", ".join(shifts))
            weights = gen.normalize_weights(new_weights, families)
        else:
            print("    the controller did not return a usable distribution "
                  "(%s); the previous weights stay in force"
                  % guide_result.state())
            print("    %s" % (guide_result.err or guide_result.out)[-300:].replace("\n", " "))

        round_reports.append({
            "round": round_index, "metrics": metrics,
            "agreement": agreement_counts, "weights_out": weights,
            "controller_ok": controller_ok,
            "runtime_surface_heads": len(declared_hit),
        })

    # ---- resilience ---------------------------------------------------
    if not args.no_resilience:
        print("\n== resilience probes ==")
        probes = Resilience(harness)
        for label, findings in (
                ("cache-key framing", probes.cache_key_framing()),
                ("bytecode resilience", probes.eskb_resilience(args.seed)),
                ("WebAssembly fail-closed", probes.wasm_fail_closed())):
            status = "PASS" if not findings else "FAIL (%d)" % len(findings)
            print("  %-26s %s" % (label, status))
            for finding in findings:
                print("    %s" % json.dumps(finding, sort_keys=True)[:300])
            resilience_findings.extend(findings)

    # ---- summary ------------------------------------------------------
    comparison_failures = comparison_gate_failures(
        harness.requested_oracles, harness.oracles,
        harness.main_compared_oracles, harness.main_comparison_count,
        require_two_requested=harness.explicit_oracle_selection)
    print("\n=== summary ===")
    print("programs executed    : %d" % totals["programs"])
    print("real comparisons     : %d" % harness.main_comparison_count)
    print("gating divergences   : %d" % totals["gating_divergences"])
    print("numeric observations : %d" % totals["numeric_observations"])
    print("laws not holding     : %d" % totals["failed_laws"])
    print("oracle timeouts      : %d" % totals["timeouts"])
    print("resilience findings  : %d" % len(resilience_findings))
    print("distinct surface heads exercised: %d of %d declared"
          % (len(harness.seen_heads), len(harness.surface.all_names) or 0))
    if harness.findings:
        print("\nminimised reproducers:")
        for finding in harness.findings:
            print("  %-3d %-22s %-24s %5d bytes  %s"
                  % (finding["index"], finding["family"], finding["kind"],
                     finding["minimized_bytes"], finding["path"]))
    else:
        print("\nno differential finding survived verification")

    failed = (totals["gating_divergences"] > 0 or totals["failed_laws"] > 0
              or bool(resilience_findings) or bool(comparison_failures))
    if comparison_failures:
        print("comparison gate      : FAIL")
        for failure in comparison_failures:
            print("  %s: %s" % (failure["kind"], failure["detail"]))
    else:
        print("comparison gate      : PASS")
    harness.emit("whole_lang_fuzz_oracle", {
        "totals": totals, "rounds": round_reports,
        "resilience_findings": resilience_findings,
        "comparison_gate_failures": comparison_failures,
        "comparison_count": harness.main_comparison_count,
        "compared_oracles": sorted(harness.main_compared_oracles),
        "findings": [{k: v for k, v in f.items() if k != "divergences"}
                     for f in harness.findings],
        "surface_heads": len(harness.seen_heads),
    }, status="FAIL" if failed else "PASS")

    if args.json_summary:
        with open(args.json_summary, "w", encoding="utf-8") as handle:
            json.dump({"totals": totals, "rounds": round_reports,
                       "findings": harness.findings,
                       "resilience": resilience_findings,
                       "oracles": harness.oracles}, handle, indent=2, default=str)

    harness.close()
    print("\ngate: %s" % ("FAIL" if failed else "PASS"))
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
