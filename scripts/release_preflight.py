#!/usr/bin/env python3
"""Fail-fast preflight for Eshkol release-readiness-gate.

Runs in <10s before any multi-hour build to catch static contract, notes,
environment, CTest-count, and unconditional-fail producer defects up front.
"""
from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
import release_publication_contract as rpc  # noqa: E402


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

    # 5. Build-free Step 23 release checks (catch changelog/doc/oracle drift in seconds)
    for script_args in (
        ["scripts/check_changelog_completeness.py"],
        ["scripts/check_ledger_integrity.py"],
        ["scripts/check_oracle_schema.py"],
        ["scripts/check_ps1_encoding.py"],
        ["scripts/check_public_api_docs.py"],
        ["scripts/check_required_context_consistency.py", "--offline"],
    ):
        r = subprocess.run(
            [sys.executable, str(ROOT / script_args[0]), *script_args[1:]],
            cwd=ROOT, capture_output=True, text=True,
        )
        if r.returncode != 0:
            errors.append(f"{script_args[0]} failed:\n{(r.stdout + r.stderr).strip()[:500]}")

    return errors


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


def main() -> int:
    ap = argparse.ArgumentParser(description="Fail-fast Eshkol release preflight")
    ap.add_argument("--tag", required=True)
    ap.add_argument("--role", default="tag-publication",
                    choices=["preparation", "candidate-proof", "tag-publication"])
    ap.add_argument("--build-dir", default=None)
    args = ap.parse_args()

    errors = check_static(args.tag, args.role)
    if args.build_dir:
        errors.extend(check_ctest_count(Path(args.build_dir)))

    if errors:
        print("FAIL: release preflight detected blocking defects:", file=sys.stderr)
        for err in errors:
            print(f"  - {err}", file=sys.stderr)
        return 1

    print(f"PASS: release preflight ({args.tag}, role={args.role}) clean")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
