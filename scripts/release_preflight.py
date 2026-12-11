#!/usr/bin/env python3
"""Fail-fast preflight for Eshkol release-readiness-gate.

Runs in <10s before any multi-hour build to catch static contract, notes,
environment, CTest-count, and unconditional-fail producer defects up front.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
import release_publication_contract as rpc  # noqa: E402
import release_target  # noqa: E402
import verify_v1_3_release_evidence as release_verifier  # noqa: E402

SUPPORTED_PAYLOAD_PREDICATES = frozenset({"georefine_canonical_six_gate_v1"})


def check_oracle_producer_wiring() -> list[str]:
    """Validate oracle-to-producer wiring for the active project release target."""
    errors: list[str] = []
    _, target = release_target.project_identity()

    oracle_path = ROOT / ".icc/completion-oracles.yaml"
    data = yaml.safe_load(oracle_path.read_text(encoding="utf-8"))
    oracle = next(
        (item for item in data.get("oracles", []) if item.get("name") == target),
        None,
    )
    if oracle is None:
        return [f"oracle target {target!r} missing from .icc/completion-oracles.yaml"]

    criteria = oracle.get("requires", [])

    # Parse CTEST_GATE_GROUPS from scripts/run_ctest_gate.sh
    ctest_src = (ROOT / "scripts/run_ctest_gate.sh").read_text(encoding="utf-8")
    m_groups = re.search(
        r"CTEST_GATE_GROUPS=\$\(cat <<'GROUPS'\n(.*?)\nGROUPS\n\)",
        ctest_src,
        re.S,
    )
    defined_ctest_groups: set[str] = set()
    if not m_groups:
        errors.append("scripts/run_ctest_gate.sh missing CTEST_GATE_GROUPS block")
    else:
        for line in m_groups.group(1).splitlines():
            stripped = line.strip()
            if not stripped:
                continue
            defined_ctest_groups.add(stripped.split("\t", 1)[0])

    # (b) Every ctest-group::<group> value in TEST_ACTIONS must be defined in CTEST_GATE_GROUPS
    for action, receipt_name in release_verifier.TEST_ACTIONS.items():
        if receipt_name.startswith("ctest-group::"):
            group_name = receipt_name.removeprefix("ctest-group::")
            if group_name not in defined_ctest_groups:
                errors.append(
                    f"TEST_ACTIONS maps {action!r} to {receipt_name!r}, "
                    f"but {group_name!r} is absent from CTEST_GATE_GROUPS in scripts/run_ctest_gate.sh"
                )

    # Parse final-evidence `for producer in ...; do` loop from scripts/run_v1_3_readiness.sh
    readiness_src = (ROOT / "scripts/run_v1_3_readiness.sh").read_text(encoding="utf-8")
    m_loop = re.search(r"for producer in (.*?);\s*do", readiness_src, re.S)
    readiness_producers: set[str] = set()
    if not m_loop:
        errors.append("scripts/run_v1_3_readiness.sh missing `for producer in ...; do` loop")
    else:
        cleaned = m_loop.group(1).replace("\\\n", " ")
        readiness_producers = set(cleaned.split())

    outside_loop_gate_actions = {
        "./scripts/run_ctest_gate.sh",
        "scripts/run_ctest_gate.sh",
        "./scripts/run_vm_parity.sh",
        "scripts/run_vm_parity.sh",
        "./scripts/run_nlab_conformance.sh",
        "scripts/run_nlab_conformance.sh",
    }

    for idx, criterion in enumerate(criteria, 1):
        action = (criterion.get("action") or "").strip()

        # (e) Reject unsupported payload_predicate plugins
        predicates: list[object] = []
        if "payload_predicate" in criterion and criterion["payload_predicate"] is not None:
            predicates.append(criterion["payload_predicate"])
        re_block = criterion.get("runtime_event")
        if isinstance(re_block, dict) and re_block.get("payload_predicate") is not None:
            predicates.append(re_block["payload_predicate"])
        for pred in predicates:
            if pred not in SUPPORTED_PAYLOAD_PREDICATES:
                errors.append(
                    f"oracle {target} criterion #{idx}: unsupported payload_predicate {pred!r} "
                    f"(supported: {sorted(SUPPORTED_PAYLOAD_PREDICATES)})"
                )

        if "test_evidence" in criterion:
            # (a) Every test_evidence criterion action must be mapped in TEST_ACTIONS
            if action not in release_verifier.TEST_ACTIONS:
                errors.append(
                    f"oracle {target} criterion #{idx}: test_evidence action missing from "
                    f"verify_v1_3_release_evidence.TEST_ACTIONS: {action!r}"
                )
            # (c) Every ctest --test-dir build test_evidence criterion must use ctest-full:: on every required_names entry
            if action.startswith("ctest --test-dir build"):
                req_names = criterion.get("required_names")
                if not isinstance(req_names, list) or not req_names:
                    errors.append(
                        f"oracle {target} criterion #{idx}: ctest test_evidence must declare non-empty required_names"
                    )
                else:
                    bad_names = [
                        n for n in req_names
                        if not isinstance(n, str) or not n.startswith("ctest-full::")
                    ]
                    if bad_names:
                        errors.append(
                            f"oracle {target} criterion #{idx}: required_names entries must start with "
                            f"'ctest-full::': {bad_names}"
                        )
        elif "runtime_event" in criterion:
            # (d) Every ./scripts/run_<X>_gate.sh action (outside explicit exclusions) must be in readiness loop
            if action not in outside_loop_gate_actions:
                m_gate = re.fullmatch(r"(?:\./)?scripts/run_([A-Za-z0-9_]+)_gate\.sh", action)
                if m_gate:
                    producer_name = m_gate.group(1)
                    if producer_name not in readiness_producers:
                        errors.append(
                            f"oracle {target} criterion #{idx}: producer {producer_name!r} "
                            f"(from {action!r}) is not invoked in scripts/run_v1_3_readiness.sh"
                        )
            elif "run_nlab_conformance.sh" in action:
                if "scripts/run_nlab_conformance.sh" not in readiness_src:
                    errors.append(
                        f"oracle {target} criterion #{idx}: scripts/run_nlab_conformance.sh "
                        "is not invoked in scripts/run_v1_3_readiness.sh"
                    )

    if "scripts/run_nlab_conformance.sh" not in readiness_src:
        errors.append("scripts/run_v1_3_readiness.sh does not invoke scripts/run_nlab_conformance.sh")

    return errors


def check_static(tag: str, role: str) -> list[str]:
    errors: list[str] = []

    record_path = ROOT / "tests/coverage/release_record.json"
    notes_path = ROOT / "RELEASE_NOTES.md"
    record = json.loads(record_path.read_text(encoding="utf-8"))

    # 1. Strict release_record.json + RELEASE_NOTES.md contract
    try:
        rpc.validate_notes(notes_path.read_text(encoding="utf-8"), record, tag, role=role)
    except Exception as exc:
        errors.append(f"publication contract ({role}): {exc}")

    # 2. Single env contract check
    env_sh = (ROOT / "scripts/lib/release_env.sh").read_text(encoding="utf-8")
    for var in ("ICC_REPO", "ICC_REPO_NAME", "VM_PARITY_TIMEOUT", "ENGINE_PARITY_TIMEOUT"):
        if var not in env_sh:
            errors.append(f"scripts/lib/release_env.sh missing export for {var}")

    # 3. Connection gate must not contain top-level unconditional probe_unverified / probe_external_ci_evidence calls
    gate_src = (ROOT / "scripts/run_v14_connection_gate.sh").read_text(encoding="utf-8")
    for lineno, line in enumerate(gate_src.splitlines(), 1):
        if re.match(r"^(probe_unverified|probe_external_ci_evidence)\s+", line):
            errors.append(f"scripts/run_v14_connection_gate.sh:{lineno}: unconditional failing {line.split()[0]} call")

    # 4. Five-way surface agreement check (catches clean-checkout baseline drift in <1s)
    fw = subprocess.run(
        [sys.executable, "-B", str(ROOT / "scripts/p8/five_way_surface.py"), "--report"],
        cwd=ROOT, capture_output=True, text=True,
    )
    if fw.returncode != 0:
        errors.append(f"five_way_surface.py failed:\n{(fw.stdout + fw.stderr).strip()}")

    # 5. Build-free Step 23 release checks (catch changelog/doc/oracle drift in seconds).
    # Each script is invoked via its own helper call so static command-graph
    # analysis binds every CLI flag strictly to its owning script.
    def _run_check(rel_script: str, *flags: str) -> None:
        r = subprocess.run(
            [sys.executable, str(ROOT / rel_script), *flags],
            cwd=ROOT, capture_output=True, text=True,
        )
        if r.returncode != 0:
            errors.append(f"{rel_script} failed:\n{(r.stdout + r.stderr).strip()[:500]}")

    _run_check("scripts/check_changelog_completeness.py", "--no-trace")
    _run_check("scripts/check_ledger_integrity.py", "--no-trace")
    _run_check("scripts/check_oracle_schema.py", "--no-trace")
    _run_check("scripts/check_ps1_encoding.py", "--no-trace")
    _run_check("scripts/check_public_api_docs.py", "--no-trace")
    _run_check("scripts/check_required_context_consistency.py", "--offline", "--no-trace")
    _run_check("scripts/check_doc_front_matter.py", "--no-trace")
    _run_check("scripts/audit_oracle_false_green.py", "--no-trace")
    _run_check("scripts/gen_api_docs.py", "--check", "--no-trace")
    _run_check("scripts/check_test_coverage.py")
    _run_check("scripts/check_self_verdicts.py", "--self-test")
    # Release-record totals against every registered doc. A preparation tree
    # may still carry null totals; every certifying role must be complete.
    if role == "preparation":
        _run_check("scripts/check_surface_counts.py", "--no-trace")
    else:
        _run_check("scripts/check_surface_counts.py", "--require-complete", "--no-trace")
    # Build-free half of verify_v1_3_release_evidence.py: oracle identity,
    # pinned criterion count, and every test_evidence action mapped.
    _, target = release_target.project_identity()
    errors.extend(
        f"verify_v1_3_release_evidence (static): {err}"
        for err in release_verifier.static_errors(ROOT, target)
    )

    # 6. Oracle-to-producer wiring contract (ctest-full::, CTEST_GATE_GROUPS, readiness loop, payload_predicate)
    errors.extend(check_oracle_producer_wiring())

    return errors


def check_doc_claims(icc_bin: str, icc_repo: str, reindex: bool) -> list[str]:
    """Early copy of the final-evidence doc-claims residual gate.

    The final-evidence phase refreshes the ICC index and grades
    `icc doc-typed-claims` against .icc/doc-claims-allowlist.yaml hours into
    a release run. Neither step needs a build, so the readiness job runs this
    right after binding ICC to the checkout.
    """
    if not (os.path.isfile(icc_bin) and os.access(icc_bin, os.X_OK)):
        return [f"ICC binary {icc_bin!r} is not an executable file"]
    if reindex:
        r = subprocess.run([icc_bin, "reindex", "--repo", icc_repo, "--full"],
                           cwd=ROOT, capture_output=True, text=True)
        if r.returncode != 0:
            return [f"icc reindex --repo {icc_repo} --full failed (rc={r.returncode}):\n"
                    f"{(r.stdout + r.stderr).strip()[-1500:]}"]
    r = subprocess.run(
        [sys.executable, str(ROOT / "scripts/check_doc_claims_residual.py"),
         "--icc-bin", icc_bin, "--repo", icc_repo, "--no-trace"],
        cwd=ROOT, capture_output=True, text=True,
    )
    if r.returncode != 0:
        return [f"scripts/check_doc_claims_residual.py failed (rc={r.returncode}):\n"
                f"{(r.stdout + r.stderr).strip()[-3000:]}"]
    return []


def check_ctest_count(build_dir: Path) -> list[str]:
    errors: list[str] = []
    record = json.loads((ROOT / "tests/coverage/release_record.json").read_text(encoding="utf-8"))
    out = subprocess.check_output(["ctest", "--test-dir", str(build_dir), "-N"], text=True)
    m = re.search(r"Total Tests:\s*(\d+)", out)
    if not m:
        return [f"could not parse Total Tests from ctest -N in {build_dir}"]
    actual = int(m.group(1))
    expected = record.get("ctest_total")
    if actual != expected:
        errors.append(f"ctest -N count mismatch: build={actual} vs release_record.json={expected}")
    return errors


POST_BUILD_SMOKE_CTESTS = (
    "node_identity_test",
    "semantic_identity_test",
    "platform_x11",
    "v1_3_jit_cache_runtime_smoke",
    "qubit_linearity_engine_parity_gate",
    "closure_upvalue_capacity_overflow_gate",
    "abi_layout_pin_test",
)
POST_BUILD_SMOKE_CTEST_REGEX = "^(" + "|".join(POST_BUILD_SMOKE_CTESTS) + ")$"


def check_post_build(post_build_dir: Path) -> list[str]:
    errors: list[str] = []
    resolved_dir = post_build_dir.resolve()
    eshkol_run = resolved_dir / "eshkol-run"
    if not eshkol_run.is_file() or not os.access(eshkol_run, os.X_OK):
        return [f"post-build eshkol-run missing or not executable: {eshkol_run}"]

    with tempfile.TemporaryDirectory(prefix="eshkol-post-build-preflight-") as tmpdir:
        env = dict(os.environ)
        env.pop("ESHKOL_DURABLE_WORK_ROOT", None)
        env["BUILD_DIR"] = str(resolved_dir)
        env["TRACE_DIR"] = tmpdir
        env["ESH0103_TRACE_DIR"] = tmpdir

        for label, cmd in (
            (
                "scripts/run_node_identity_gate.py",
                [sys.executable, str(ROOT / "scripts/run_node_identity_gate.py")],
            ),
            (
                "tests/perf/nested_expr_compile_time_test.sh",
                ["bash", str(ROOT / "tests/perf/nested_expr_compile_time_test.sh"), str(eshkol_run)],
            ),
        ):
            r = subprocess.run(cmd, cwd=ROOT, env=env, capture_output=True, text=True)
            if r.returncode != 0:
                combined = (r.stdout + r.stderr).strip()
                errors.append(f"{label} failed (rc={r.returncode}):\n{combined[-1500:]}")

        junit_path = os.path.join(tmpdir, "post_build_smoke.junit.xml")
        ctest_cmd = [
            "ctest",
            "--test-dir",
            str(resolved_dir),
            "--output-on-failure",
            "--output-junit",
            junit_path,
            "-R",
            POST_BUILD_SMOKE_CTEST_REGEX,
        ]
        r = subprocess.run(ctest_cmd, cwd=ROOT, env=env, capture_output=True, text=True)
        combined = (r.stdout + r.stderr).strip()
        if r.returncode != 0:
            errors.append(f"post-build critical smoke CTests failed (rc={r.returncode}):\n{combined[-1500:]}")

        # Inspect JUnit outcomes directly so skipped or partially missing smoke
        # tests cannot slip past ctest exit 0. On Linux (including the release
        # runner), all 7 tests including platform_x11 must execute and pass with
        # 0 skips; on non-Linux hosts without X11/Xlib, platform_x11 may skip
        # (exit 77) while all other 6 tests remain strictly required.
        required_tests = set(POST_BUILD_SMOKE_CTESTS)
        allow_platform_x11_skip = not sys.platform.startswith("linux")
        if not os.path.isfile(junit_path):
            if r.returncode == 0:
                errors.append(
                    f"post-build critical smoke CTests produced no JUnit report at {junit_path}:\n{combined[-1500:]}"
                )
        else:
            try:
                outcomes = rpc.junit_outcomes(junit_path)
            except Exception as exc:
                errors.append(
                    f"post-build critical smoke CTests JUnit unreadable ({exc}):\n{combined[-1500:]}"
                )
            else:
                missing = sorted(required_tests - set(outcomes))
                if missing:
                    errors.append(
                        "post-build critical smoke CTests missing required test(s): "
                        + ", ".join(missing)
                    )
                bad = []
                for name in sorted(required_tests & set(outcomes)):
                    verdict = outcomes[name]
                    if verdict == "passed":
                        continue
                    if verdict == "skipped" and name == "platform_x11" and allow_platform_x11_skip:
                        continue
                    bad.append(f"{name}={verdict}")
                if bad:
                    errors.append(
                        "post-build critical smoke CTests did not pass: " + ", ".join(bad)
                    )

    return errors


def main() -> int:
    ap = argparse.ArgumentParser(description="Fail-fast Eshkol release preflight")
    ap.add_argument("--tag", required=True)
    ap.add_argument("--role", default="tag-publication",
                    choices=["preparation", "candidate-proof", "tag-publication"])
    ap.add_argument("--build-dir", default=None)
    ap.add_argument("--post-build-dir", default=None)
    ap.add_argument("--icc-bin", default=None,
                    help="ICC binary; when given with --icc-repo, also grade doc claims")
    ap.add_argument("--icc-repo", default=None, help="ICC repository alias bound to this checkout")
    ap.add_argument("--reindex", action="store_true",
                    help="refresh the ICC index (full) before grading doc claims")
    ap.add_argument("--only-doc-claims", action="store_true",
                    help="skip the static battery; run only the ICC doc-claims residual check")
    args = ap.parse_args()
    if bool(args.icc_bin) != bool(args.icc_repo):
        ap.error("--icc-bin and --icc-repo must be given together")
    if args.only_doc_claims and not args.icc_bin:
        ap.error("--only-doc-claims requires --icc-bin and --icc-repo")

    errors = [] if args.only_doc_claims else check_static(args.tag, args.role)
    if args.icc_bin:
        errors.extend(check_doc_claims(args.icc_bin, args.icc_repo, args.reindex))
    if args.build_dir:
        errors.extend(check_ctest_count(Path(args.build_dir)))
    if args.post_build_dir:
        errors.extend(check_post_build(Path(args.post_build_dir)))

    if errors:
        print("FAIL: release preflight detected blocking defects:", file=sys.stderr)
        for err in errors:
            print(f"  - {err}", file=sys.stderr)
        return 1

    print(f"PASS: release preflight ({args.tag}, role={args.role}) clean")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
