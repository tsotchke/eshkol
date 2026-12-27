#!/usr/bin/env python3
"""Fail-closed verifier for CTest subsets against a bound ctest_gate.jsonl receipt.

When run inside a release readiness pipeline that has already executed the full
CTest suite (baseline phase) and verified the build cohort manifest, individual
domain gates can verify that their exact CTest subset passed in ctest_gate.jsonl
for the exact current git HEAD instead of re-executing identical tests and
racing on shared build/*_aot output paths.

Fail-closed guarantees:
  - Missing or unreadable ctest_gate.jsonl -> exit 1
  - Any matched record with missing or mismatched git_head -> exit 1
  - Any matched record with passed != True -> exit 1
  - Count of unique matched tests != --expected -> exit 1
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
from pathlib import Path


def resolve_git_head(repo_root: Path) -> str:
    proc = subprocess.run(
        ["git", "-C", str(repo_root), "rev-parse", "HEAD"],
        capture_output=True,
        text=True,
        check=True,
    )
    return proc.stdout.strip()


def verify_ctest_subset(
    trace_file: Path,
    pattern: str,
    expected: int,
    expected_head: str,
) -> tuple[bool, int, int, list[str]]:
    if not trace_file.is_file():
        return False, 0, 0, [f"receipt not found: {trace_file}"]

    rx = re.compile(pattern)
    matched: dict[str, bool] = {}
    errors: list[str] = []

    with trace_file.open("r", encoding="utf-8") as fh:
        for lineno, raw in enumerate(fh, start=1):
            raw = raw.strip()
            if not raw:
                continue
            try:
                rec = json.loads(raw)
            except json.JSONDecodeError as exc:
                errors.append(f"line {lineno}: invalid JSON ({exc})")
                continue
            if rec.get("kind") != "test_result":
                continue
            name = rec.get("name")
            if not isinstance(name, str) or not name.startswith("ctest-full::"):
                continue
            test_name = name[len("ctest-full::") :]
            if not rx.search(test_name):
                continue
            val = rec.get("value")
            if not isinstance(val, dict):
                errors.append(f"{test_name}: malformed value payload")
                matched[test_name] = False
                continue
            rec_head = val.get("git_head")
            if expected_head and rec_head != expected_head:
                errors.append(
                    f"{test_name}: git_head mismatch (receipt={rec_head!r}, expected={expected_head!r})"
                )
                matched[test_name] = False
                continue
            passed = val.get("passed") is True
            if not passed:
                errors.append(f"{test_name}: failed ({val.get('summary', 'failed')})")
            # If a test appears multiple times, any failure poisons it.
            if test_name in matched:
                matched[test_name] = matched[test_name] and passed
            else:
                matched[test_name] = passed

    ran = len(matched)
    passed_count = sum(1 for ok in matched.values() if ok)
    if ran != expected:
        errors.append(f"expected {expected} matched tests, found {ran}")
    ok = (not errors) and ran == expected and passed_count == expected
    return ok, ran, passed_count, errors


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Verify a CTest regex subset from ctest_gate.jsonl")
    parser.add_argument("--trace", required=True, help="Path to ctest_gate.jsonl")
    parser.add_argument("--pattern", required=True, help="Regex matching CTest names")
    parser.add_argument("--expected", required=True, type=int, help="Exact number of expected tests")
    parser.add_argument("--repo-root", default=".", help="Repository root for git rev-parse HEAD")
    parser.add_argument("--git-head", default="", help="Override expected git HEAD SHA (for tests)")
    parser.add_argument("--log", default="", help="Optional log file path")
    args = parser.parse_args(argv)

    expected_head = args.git_head or resolve_git_head(Path(args.repo_root))
    ok, ran, passed_count, errors = verify_ctest_subset(
        Path(args.trace), args.pattern, args.expected, expected_head
    )

    lines = [
        f"ctest_subset_verify: {'PASS' if ok else 'FAIL'} "
        f"({passed_count}/{args.expected} passed, ran={ran}, git_head={expected_head[:12]})",
        f"receipt: {args.trace}",
        f"pattern: {args.pattern}",
    ]
    for err in errors:
        lines.append(f"ERROR: {err}")
    report = "\n".join(lines) + "\n"

    if args.log:
        Path(args.log).write_text(report, encoding="utf-8")

    # Machine-readable single-line summary on stdout for shell callers.
    print(f"{ran} {passed_count} {0 if ok else 1}")
    if not ok:
        sys.stderr.write(report)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
