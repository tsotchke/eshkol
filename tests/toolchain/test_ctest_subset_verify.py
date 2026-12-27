#!/usr/bin/env python3
"""Unit tests for scripts/lib/ctest_subset_verify.py and ctest_subset_gate.sh."""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "scripts" / "lib"))
import ctest_subset_verify  # noqa: E402


def _write_receipt(path: Path, records: list[dict]) -> None:
    with path.open("w", encoding="utf-8") as fh:
        for rec in records:
            fh.write(json.dumps(rec) + "\n")


class TestCtestSubsetVerify(unittest.TestCase):
    def test_exact_match_passes(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            trace = Path(td) / "ctest_gate.jsonl"
            head = "a" * 40
            _write_receipt(
                trace,
                [
                    {"kind": "test_result", "name": "ctest-full::sheaf_jit", "value": {"passed": True, "git_head": head}},
                    {"kind": "test_result", "name": "ctest-full::sheaf_aot", "value": {"passed": True, "git_head": head}},
                    {"kind": "test_result", "name": "ctest-full::unrelated_test", "value": {"passed": True, "git_head": head}},
                ],
            )
            ok, ran, passed, errors = ctest_subset_verify.verify_ctest_subset(
                trace, r"^(sheaf_jit|sheaf_aot)$", 2, head
            )
            self.assertTrue(ok, errors)
            self.assertEqual((ran, passed), (2, 2))
            self.assertEqual(errors, [])

    def test_stale_git_head_fails_closed(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            trace = Path(td) / "ctest_gate.jsonl"
            _write_receipt(
                trace,
                [
                    {"kind": "test_result", "name": "ctest-full::sheaf_jit", "value": {"passed": True, "git_head": "b" * 40}},
                    {"kind": "test_result", "name": "ctest-full::sheaf_aot", "value": {"passed": True, "git_head": "b" * 40}},
                ],
            )
            ok, ran, passed, errors = ctest_subset_verify.verify_ctest_subset(
                trace, r"^(sheaf_jit|sheaf_aot)$", 2, "a" * 40
            )
            self.assertFalse(ok)
            self.assertEqual(passed, 0)
            self.assertTrue(any("git_head mismatch" in e for e in errors))

    def test_failed_test_fails_closed(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            trace = Path(td) / "ctest_gate.jsonl"
            head = "a" * 40
            _write_receipt(
                trace,
                [
                    {"kind": "test_result", "name": "ctest-full::sheaf_jit", "value": {"passed": True, "git_head": head}},
                    {"kind": "test_result", "name": "ctest-full::sheaf_aot", "value": {"passed": False, "summary": "failed", "git_head": head}},
                ],
            )
            ok, ran, passed, errors = ctest_subset_verify.verify_ctest_subset(
                trace, r"^(sheaf_jit|sheaf_aot)$", 2, head
            )
            self.assertFalse(ok)
            self.assertEqual((ran, passed), (2, 1))

    def test_missing_test_fails_closed(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            trace = Path(td) / "ctest_gate.jsonl"
            head = "a" * 40
            _write_receipt(
                trace,
                [
                    {"kind": "test_result", "name": "ctest-full::sheaf_jit", "value": {"passed": True, "git_head": head}},
                ],
            )
            ok, ran, passed, errors = ctest_subset_verify.verify_ctest_subset(
                trace, r"^(sheaf_jit|sheaf_aot)$", 2, head
            )
            self.assertFalse(ok)
            self.assertEqual((ran, passed), (1, 1))
            self.assertTrue(any("expected 2 matched tests" in e for e in errors))

    def test_missing_receipt_fails_closed(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            ok, ran, passed, errors = ctest_subset_verify.verify_ctest_subset(
                Path(td) / "nope.jsonl", r"^sheaf_jit$", 1, "a" * 40
            )
            self.assertFalse(ok)
            self.assertEqual((ran, passed), (0, 0))

    def test_shell_syntax_all_wired_gates(self) -> None:
        scripts = [
            REPO_ROOT / "scripts/lib/ctest_subset_gate.sh",
            REPO_ROOT / "scripts/run_v1_3_readiness.sh",
            REPO_ROOT / "scripts/run_nlab_conformance.sh",
            *sorted((REPO_ROOT / "scripts").glob("run_*_gate.sh")),
        ]
        for script in scripts:
            proc = subprocess.run(
                ["bash", "-n", str(script)],
                capture_output=True,
                text=True,
            )
            self.assertEqual(proc.returncode, 0, f"bash -n failed for {script.name}: {proc.stderr}")


if __name__ == "__main__":
    unittest.main()
