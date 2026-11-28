#!/usr/bin/env python3
"""Compare the shipping VM in real browsers with the native runner and known answers."""
import argparse
import base64
import binascii
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

from check_self_verdicts import offending_lines

ROOT = Path(__file__).resolve().parents[1]
SUITE = ROOT / "tests" / "vm_parity"
STDLIB = ROOT / "tests" / "stdlib"
EXIT_PROBE = SUITE / "exit" / "emergency_seven.esk"
NO_STDLIB = {"17_guard_raise", "18_call_cc", "73_guard_return_cleanup"}
BROWSERS = ("chrome", "firefox", "safari", "edge")
VERDICTS = {
    "include_project_tree.esk": ("PASS: multiple source-relative includes",),
    "quotient_adjoint_range.esk": ("PASS: common quotient adjoint over the binary64 range",),
    "cond_expand_libraries.esk": ("PASS: library availability and empty feature combinations",),
    "gradient_vector_dispatch.esk": ("PASS: vector gradient dispatch preserves the argument",),
    "complex_loss_coordinates.esk": ("PASS: complex intermediate coordinate derivatives",),
    "tensor_storage_matrix.esk": ("PASS: dense matrix and scoped tensor derivatives",),
    "tensor_dot_reverse_operands.esk": ("PASS: tensor dot reverse operands",),
    "gradient_empty_vector.esk": ("PASS: empty vector gradient preserves shape",),
    "sleep_seconds_deadline.esk": ("PASS: fractional sleep observes deadline",),
    "sleep_ms_deadline.esk": ("PASS: sleep-ms observes the deadline",),
    "forward_global_locations.esk": ("PASS: late global locations and self-referential promises",),
    "variable_branch_counts.esk": ("PASS: all cond and case branches, datums and receivers",),
    "mutable_heap_identity.esk": ("PASS: heap object identity and numeric equivalence",),
    "named_procedure_identity.esk": ("PASS: named procedure identity, arity and independent captures",),
    "procedure_operand_contracts.esk": ("PASS: promise identity, hash failure thunk and removal predicates",),
    "unicode_casefold_contract_test.esk": ("unicode-casefold: PASS",),
    "sblc_relax_test.esk": ("SBLC RELAX checks: 126", "SBLC RELAX RESULT: PASS"),
}


def file_hash(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=True) + "\n", encoding="utf-8")


def all_programs():
    return [*sorted((SUITE / "corpus").glob("*.esk")), *sorted((SUITE / "fatal").glob("*.esk")),
            STDLIB / "unicode_casefold_contract_test.esk", STDLIB / "sblc_relax_test.esk", EXIT_PROBE]


def capture_native(executable, path, env, timeout):
    flags = ["-n"] if path.parent == SUITE / "fatal" or path.stem in NO_STDLIB else []
    for attempt in range(1, 3):
        try:
            proc = subprocess.run([str(executable), *flags, "-r", str(path)], cwd=ROOT, env=env,
                                  capture_output=True, timeout=timeout)
        except subprocess.TimeoutExpired as exc:
            if attempt == 1:
                continue
            return {"unavailable": True, "stderr": str(exc), "attempts": attempt}
        except OSError as exc:
            return {"unavailable": True, "stderr": str(exc), "attempts": attempt}
        return {"exit": proc.returncode, "stdout_b64": base64.b64encode(proc.stdout).decode("ascii"),
                "stdout_exact": True, "stderr": proc.stderr.decode("utf-8", errors="replace"),
                "attempts": attempt}


def grade_record(path, record):
    if not record or record.get("unavailable"):
        return None, ["unavailable"]
    if record.get("trapped"):
        return None, ["runtime trap"]
    if record.get("stdout_exact") is not True or not isinstance(record.get("stdout_b64"), str):
        return None, ["lossless stdout unavailable"]
    try:
        output = base64.b64decode(record["stdout_b64"], validate=True)
    except (ValueError, binascii.Error):
        return None, ["invalid base64 stdout"]
    code = record.get("exit")
    reasons = []
    if type(code) is not int:
        return output, ["missing exit status"]
    if path.parent == SUITE / "fatal":
        if not (0 < code <= 255) or not record.get("stderr", "").strip():
            reasons.append("expected a diagnosed nonzero exit")
        if path.name == "explicit_syntax_error.esk" and "syntax-error" not in record.get("stderr", ""):
            reasons.append("missing explicit syntax-error diagnostic")
        if path.name == "sleep_type_error.esk" and "sleep" not in record.get("stderr", ""):
            reasons.append("missing sleep type error")
        if b"MUST-NOT-PRINT" in output or b"UNREACHABLE" in output:
            reasons.append("continued past a fatal error")
        return output, reasons
    if path == EXIT_PROBE:
        if code != 7 or output:
            reasons.append("expected status 7 and empty stdout")
        return output, reasons
    if code != 0:
        reasons.append(f"unexpected exit {code}")
    text = output.decode("utf-8", errors="replace")
    reasons.extend("self-reported failure: " + line for line in offending_lines(text, limit=3))
    reasons.extend("stderr failure: " + line for line in offending_lines(record.get("stderr", ""), limit=3))
    lines = text.splitlines()
    for required in VERDICTS.get(path.name, ()):
        if required not in lines:
            reasons.append("missing known answer: " + required)
    return output, reasons


def browser_records(engine, cmd, paths, evidence, env, timeout):
    args = cmd + ([] if engine == "node" else ["--browser", engine]) + [str(p) for p in paths]
    output = evidence / (engine + ".jsonl")
    try:
        with output.open("wb") as out, (evidence / (engine + ".err")).open("wb") as err:
            proc = subprocess.run(args, cwd=ROOT, env=env, stdout=out, stderr=err,
                                  timeout=timeout * (len(paths) + 2) +
                                  int(env.get("ESHKOL_BROWSER_LAUNCH_TIMEOUT_MS", 180000)) / 1000 + 40)
    except (OSError, subprocess.TimeoutExpired) as exc:
        return {}, [str(exc)]
    indexed = {}
    problems = [] if proc.returncode == 0 else [f"oracle exit {proc.returncode}"]
    for line in output.read_text(encoding="utf-8").splitlines():
        try:
            row = json.loads(line)
            key = Path(row["file"]).resolve()
            if row.get("mode") != engine or key not in paths or key in indexed:
                raise ValueError("unexpected engine, path or duplicate record")
            indexed[key] = row
        except (TypeError, KeyError, ValueError) as exc:
            problems.append(str(exc))
    return indexed, problems


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--native", required=True, type=Path)
    parser.add_argument("--wasm", required=True, type=Path, help="shipping JavaScript loader")
    parser.add_argument("--evidence-dir", required=True, type=Path, help="parent of the new run directory")
    parser.add_argument("--browser", choices=(*BROWSERS, "webkit", "node"), action="append")
    parser.add_argument("--program", action="append", type=Path, help="focused run using these source files")
    parser.add_argument("--timeout", type=int, default=180, help="per-program budget in seconds")
    args = parser.parse_args()
    paths = [p.resolve() for p in args.program] if args.program else all_programs()
    engines = args.browser or list(BROWSERS)
    if args.timeout <= 0 or len(set(paths)) != len(paths) or len(set(engines)) != len(engines):
        parser.error("supply a positive timeout and distinct programs and browsers")
    if not paths or not all(p.is_file() for p in paths):
        parser.error("missing program sources")
    native, loader = args.native.resolve(), args.wasm.resolve()
    assets = [native, loader, loader.with_suffix(".wasm"), loader.with_name("eshkol-vm-modules.js")]
    for name in ("eshkol-vm-asyncify.js", "eshkol-vm-asyncify.wasm", "eshkol-webgpu.js"):
        asset = loader.with_name(name)
        if asset.is_file() and asset not in assets:
            assets.append(asset)
    if not all(p.is_file() for p in assets):
        parser.error("missing native runner, WASM binary, JavaScript loader or module pack")
    project_paths = [SUITE / "corpus" / "include_ci_fixture.scm",
                     *sorted((SUITE / "corpus" / "fixtures").rglob("*"))]
    fixtures = {p.relative_to(ROOT).as_posix(): p.read_text(encoding="utf-8")
                for p in project_paths if p.is_file() and p.suffix in (".esk", ".scm", ".ss", ".sld")}
    args.evidence_dir.mkdir(parents=True, exist_ok=True)
    evidence = Path(tempfile.mkdtemp(prefix="browser-vm-", dir=args.evidence_dir.resolve()))
    print(evidence, flush=True)
    state = {str(p): file_hash(p) for p in dict.fromkeys([*assets, *paths, *(ROOT / p for p in fixtures)])}
    manifest = {"git_commit_at_start": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
                "scope": "selected" if args.program else "entire corpus, fatal and known-answer probes",
                "engines": engines, "programs": [str(p) for p in paths], "sha256": state}
    write_json(evidence / "manifest.json", manifest)
    project = evidence / "project.json"
    write_json(project, fixtures)
    scratch = evidence / "scratch"
    scratch.mkdir()
    env = {**os.environ, "ESHKOL_WASM_ORACLE_SCRATCH": str(scratch),
           "TMPDIR": str(scratch), "TMP": str(scratch), "TEMP": str(scratch)}
    env.setdefault("ESHKOL_PYTHON", sys.executable)
    env.setdefault("ESHKOL_JIT_CACHE_DIR", str(evidence / "jit-cache"))
    native_outputs = {}
    command = ["node", str(ROOT / "tests/fuzz/browser_wasm_oracle.mjs"), "--wasm", str(loader),
               "--product", "--raw-bytes", "--jsonl", "--timeout", str(1000 * args.timeout), "--project", str(project)]

    def collect_browsers():
        return {engine: browser_records(engine, command, paths, evidence, env, args.timeout)
                for engine in engines}

    # The native reference and one serial browser lane can run independently.
    with ThreadPoolExecutor(max_workers=1) as pool:
        pending = pool.submit(collect_browsers)
        with (evidence / "native.jsonl").open("w", encoding="utf-8") as out:
            for path in paths:
                row = capture_native(native, path, env, args.timeout)
                out.write(json.dumps({**row, "file": str(path)}) + "\n")
                out.flush()
                native_outputs[path] = (row.get("exit"), *grade_record(path, row))
        browser_results = pending.result()
    counts, details, errors = Counter(), [], {}
    for engine in engines:
        records, issues = browser_results[engine]
        if issues:
            errors[engine] = issues
        for path in paths:
            row = records.get(path) or {}
            output, problems = grade_record(path, row)
            if engine != "node" and row.get("invocation") not in ("jspi", "asyncify"):
                problems.append("public browser entry point unavailable")
            native_code, reference, native_errors = native_outputs[path]
            problems += ["native " + message for message in native_errors]
            if output is not None and reference is not None and output != reference:
                problems.append("stdout bytes differ")
            if native_code is not None and row.get("exit") != native_code:
                problems.append("exit status differs")
            passed = not problems and not issues
            counts["passed" if passed else "failed"] += 1
            details.append({"engine": engine, "file": str(path), "passed": passed, "problems": problems})
    changed = [p for p, digest in state.items() if not Path(p).is_file() or file_hash(Path(p)) != digest]
    passed = not changed and not errors and counts["passed"] == len(paths) * len(engines)
    totals = {"programs": len(paths), "engine_program_pairs": len(paths) * len(engines),
              "passed": counts["passed"], "failed": counts["failed"], "inputs_changed": changed,
              "oracle_errors": errors, "all_requested_passed": passed,
              "all_required_browsers_passed": (
                  passed and not args.program and set(BROWSERS).issubset(engines))}
    write_json(evidence / "results.json", {**totals, "results": details})
    print(json.dumps(totals), flush=True)
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
