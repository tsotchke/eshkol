"""Exercise the input boundaries of release evidence producers."""
from contextlib import redirect_stderr
import io
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import yaml

ROOT = Path(__file__).resolve().parents[2]
SCRIPTS = ROOT / "scripts"
sys.path.insert(0, str(SCRIPTS))


class ReleaseGateInputs(unittest.TestCase):
    def test_candidate_cannot_select_readiness_target(self):
        workflow = yaml.safe_load((ROOT / ".github/workflows/release.yml").read_text())
        target = workflow["env"]["RELEASE_TARGET"]
        self.assertEqual(target, "v1.4-connection")
        for tag, oracle, expected in (
            ("v1.4.0-connection", target, 0),
            ("v1.3.6-evolve", target, 1),
            ("v1.3.6-evolve", "v1.3.6-evolve", 1),
            ("v1.4.0-connection", "v1.4.0-connection", 1),
        ):
            with self.subTest(tag=tag, oracle=oracle):
                result = subprocess.run([sys.executable, SCRIPTS / "release_target.py",
                                         "--tag", tag, "--target", oracle], capture_output=True)
                self.assertEqual(result.returncode, expected, result.stderr)

    def test_connection_sweep_cannot_accept_partial_or_foreign_evidence(self):
        import json
        from check_connection_sweep import evaluate

        target = "v1.4-connection"
        contracts = {"oracles": [{"name": target, "requires": [
            {"action": "run_v14_connection_gate", "runtime_event": {"event_names": [name]}}
            for name in ("network", "memory", "v14_connection_sweep_clean")
        ]}]}
        network = {"name": "network", "kind": "v1_4_connection", "value": "PASS", "run_id": "current"}
        memory = dict(network, name="memory")

        def grade(rows):
            return evaluate(target, map(json.dumps, rows), "current", contracts)

        self.assertEqual(grade([network, memory]), 2)
        for rows in ([], [network], [network, network, memory],
                     [network, dict(memory, value="FAIL")], [network, dict(memory, value="SKIP")],
                     [network, dict(memory, run_id="previous")],
                     [network, dict(memory, kind="another-producer")],
                     [network, memory, dict(memory, name="v14_connection_sweep_clean")]):
            with self.subTest(rows=rows), self.assertRaises(ValueError):
                grade(rows)

    def test_abi_stage_criteria_belong_to_their_own_oracle(self):
        data = yaml.safe_load((ROOT / ".icc/completion-oracles.yaml").read_text())
        names = {oracle["name"]: {name for row in oracle["requires"]
                                 for name in row.get("runtime_event", {}).get("event_names", [])}
                 for oracle in data["oracles"] if oracle["name"] in
                 ("v1.4-connection", "v1.4.1-abi-stage")}
        stage = {"v14_1_oalr_abi_v2_header", "v14_1_portable_tail_transfer"}
        self.assertEqual(names["v1.4.1-abi-stage"], stage)
        self.assertTrue(names["v1.4-connection"].isdisjoint(stage))
        self.assertIn("v14_connection_sweep_clean", names["v1.4-connection"])

    def test_criterion_count_matches_oracle_requires(self):
        from verify_v1_3_release_evidence import EXPECTED_CRITERION_COUNTS
        data = yaml.safe_load((ROOT / ".icc/completion-oracles.yaml").read_text(encoding="utf-8"))
        for target, expected_count in EXPECTED_CRITERION_COUNTS.items():
            with self.subTest(target=target):
                oracle = next((item for item in data["oracles"] if item.get("name") == target), None)
                self.assertIsNotNone(oracle, f"{target} oracle is absent")
                self.assertEqual(len(oracle.get("requires", [])), expected_count,
                                  f"{target} pinned criterion count has drifted from the oracle file")

    @unittest.skipIf(os.name == "nt", "connection probe uses bash")
    def test_qubit_probe_requires_control_and_specific_refusal(self):
        gate = (SCRIPTS / "run_v14_connection_gate.sh").read_text()
        start = gate.index("probe_run v14_linear_consume_exactly_once_static ")
        invocation = gate[start:gate.index("\n\n", start)]
        harness = """
. scripts/lib/connection_gate_probe.sh
PROBE_TOTAL=0
PROBE_FAILURES=0
emit_event() { printf '%s %s\\n' "$1" "$2"; }
""" + invocation + '\ntest "$PROBE_FAILURES" -eq 0'

        scratch = ROOT / ".scratch"
        scratch.mkdir(exist_ok=True)
        with tempfile.TemporaryDirectory(dir=scratch) as directory:
            runner = Path(directory) / "eshkol-run"
            runner.write_text("""#!/usr/bin/env python3
import os, sys
from pathlib import Path
out = Path(sys.argv[sys.argv.index('-o') + 1])
mode = os.environ['PROBE_MODE']
if '--strict-types' not in sys.argv:
    sys.exit(2)
if any(arg.endswith('qubit_linear_valid_test.esk') for arg in sys.argv):
    if mode == 'refuse-control':
        sys.exit(1)
    out.write_text('#!/bin/sh\\nexit 0\\n')
    out.chmod(0o755)
    sys.exit(0)
if mode == 'artifact':
    out.write_text('clone')
print("parser error" if mode == 'parse' else "linear variable 'q' was consumed more than once",
      file=sys.stderr)
sys.exit(0 if mode == 'accept' else 1)
""")
            runner.chmod(0o755)
            for mode in ("valid", "parse", "refuse-control", "artifact", "accept"):
                with self.subTest(mode=mode):
                    result = subprocess.run(["bash", "-c", harness], cwd=ROOT, capture_output=True,
                                            env={**os.environ, "PROBE_MODE": mode, "ESHKOL_RUN": str(runner),
                                                 "WORK": directory, "TMPDIR": directory})
                    self.assertEqual(result.returncode == 0, mode == "valid", result.stderr)

    def test_wasm_checker_accepts_build_dir_and_rejects_unknown_override(self):
        command = [sys.executable, SCRIPTS / "check_wasm_imports.py", "--selftest", "--build-dir", "build"]
        self.assertEqual(subprocess.run(command, capture_output=True).returncode, 0)
        result = subprocess.run(command + ["--server", "absent"], capture_output=True)
        self.assertEqual(result.returncode, 2)
        self.assertIn(b"unrecognized arguments: --server", result.stderr)

    def test_package_version_requires_exact_compiler_and_staged_tag(self):
        from verify_release_package import verify_version
        scratch = ROOT / ".scratch"
        scratch.mkdir(exist_ok=True)
        tag = "v1.4.0-connection"
        with tempfile.TemporaryDirectory(dir=scratch) as directory:
            package = Path(directory)
            stamp = package / "share/eshkol/release-tag"
            stamp.parent.mkdir(parents=True)
            stamp.write_text(tag + "\n")
            verify_version(package, tag, f"Eshkol Compiler {tag}\n", "")
            old_tag = "v1.3.6-evolve"
            for staged, expected, reported in (
                (tag, tag, tag + "-other"),
                (tag, tag, "v1.4.0-evolve"),
                (old_tag, old_tag, old_tag),
                (old_tag, tag, tag),
            ):
                with self.subTest(staged=staged, expected=expected, reported=reported):
                    stamp.write_text(staged + "\n")
                    diagnostic = io.StringIO()
                    with redirect_stderr(diagnostic), self.assertRaises(SystemExit) as refusal:
                        verify_version(package, expected, f"Eshkol Compiler {reported}\n", tag)
                    self.assertEqual(refusal.exception.code, 1)
                    self.assertIn("expected package and compiler version", diagnostic.getvalue())



class ReleasePreflightFailFast(unittest.TestCase):
    """Static release checks run before any compile step (release_preflight.py)."""

    def _fixture_oracles(self, root: Path, criteria: list) -> None:
        (root / ".icc").mkdir()
        (root / ".icc/completion-oracles.yaml").write_text(yaml.safe_dump(
            {"oracles": [{"name": "fixture-target", "requires": criteria}]}))

    def test_static_verifier_rejects_count_drift_and_unmapped_actions(self):
        import verify_v1_3_release_evidence as verifier
        mapped = next(iter(verifier.TEST_ACTIONS))
        criteria = [
            {"test_evidence": {}, "action": mapped},
            {"test_evidence": {}, "action": "./scripts/not_a_mapped_action.sh"},
            {"runtime_event": {"event_kinds": ["test_result"], "event_names": []}},
            {"something_else": True},
        ]
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self._fixture_oracles(root, criteria)
            saved = dict(verifier.EXPECTED_CRITERION_COUNTS)
            try:
                verifier.EXPECTED_CRITERION_COUNTS["fixture-target"] = len(criteria) + 1
                errors = verifier.static_errors(root, "fixture-target")
                self.assertEqual(len(errors), 1)
                self.assertIn("expected 5 authored criteria", errors[0])
                verifier.EXPECTED_CRITERION_COUNTS["fixture-target"] = len(criteria)
                errors = verifier.static_errors(root, "fixture-target")
            finally:
                verifier.EXPECTED_CRITERION_COUNTS.clear()
                verifier.EXPECTED_CRITERION_COUNTS.update(saved)
        self.assertEqual(len(errors), 3, errors)
        self.assertIn("unmapped test_evidence action", errors[0])
        self.assertIn("declares no event_names", errors[1])
        self.assertIn("unsupported criterion shape", errors[2])

    def test_static_verifier_passes_on_this_tree(self):
        import release_target
        import verify_v1_3_release_evidence as verifier
        _, target = release_target.project_identity()
        self.assertEqual(verifier.static_errors(ROOT, target), [])

    def _fake_icc(self, root: Path, claims: list, reindex_rc: int = 0) -> Path:
        payload = {"claims": claims, "claims_truncated": False}
        script = root / "icc"
        script.write_text(
            "#!" + sys.executable + "\n"
            "import json, sys\n"
            f"if sys.argv[1] == 'reindex': sys.exit({reindex_rc})\n"
            f"print(json.dumps({payload!r}))\n")
        script.chmod(0o755)
        return script

    def test_doc_claims_preflight_grades_icc_result(self):
        import release_preflight
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            clean = self._fake_icc(root, [])
            self.assertEqual(release_preflight.check_doc_claims(str(clean), "fixture", True), [])
            wrong = self._fake_icc(root, [{
                "claim_id": "fixture-unexplained-claim", "status": "wrong",
                "path": "docs/FIXTURE.md", "line": 1, "claim_type": "line_count",
                "subject": "fixture", "value": 1}])
            errors = release_preflight.check_doc_claims(str(wrong), "fixture", False)
            self.assertEqual(len(errors), 1)
            self.assertIn("check_doc_claims_residual.py failed", errors[0])
            broken = self._fake_icc(root, [], reindex_rc=3)
            errors = release_preflight.check_doc_claims(str(broken), "fixture", True)
            self.assertEqual(len(errors), 1)
            self.assertIn("reindex", errors[0])
        self.assertTrue(release_preflight.check_doc_claims(str(root / "missing"), "fixture", False))

    def test_release_workflow_runs_doc_claims_before_any_build(self):
        workflow = yaml.safe_load((ROOT / ".github/workflows/release.yml").read_text())
        steps = workflow["jobs"]["release-readiness-gate"]["steps"]
        names = [step.get("name", "") for step in steps]
        early = names.index("Release preflight (ICC doc-claims residual, before any build)")
        bind = names.index("Bind ICC to this release checkout and commit")
        build = next(i for i, name in enumerate(names) if name.startswith("Configure and build"))
        self.assertLess(bind, early)
        self.assertLess(early, build)
        self.assertIn("--only-doc-claims", steps[early]["run"])
        self.assertIn("--reindex", steps[early]["run"])
        # The late copy stays in final-evidence.
        producers = (ROOT / "scripts/run_v1_3_release_producers.sh").read_text()
        self.assertIn("scripts/check_doc_claims_residual.py", producers)

    def test_master_drift_workflow_runs_static_release_checks(self):
        workflow = yaml.safe_load((ROOT / ".github/workflows/release-drift.yml").read_text())
        triggers = workflow.get("on", workflow.get(True))
        for event in ("push", "pull_request"):
            self.assertEqual(triggers[event]["branches"], ["master"])
            # Doc-only commits must still be graded.
            self.assertNotIn("paths-ignore", triggers[event])
            self.assertNotIn("paths", triggers[event])
        static = workflow["jobs"]["release-static-preflight"]
        self.assertEqual(static["runs-on"], "ubuntu-latest")
        self.assertLessEqual(static["timeout-minutes"], 10)
        runs = "\n".join(step.get("run", "") for step in static["steps"])
        self.assertIn("scripts/release_preflight.py", runs)
        self.assertIn("--role preparation", runs)
        self.assertIn("--static-only", runs)
        doc = workflow["jobs"]["release-doc-claims"]
        self.assertIn("head.repo.full_name == github.repository", doc["if"])
        doc_runs = "\n".join(step.get("run", "") for step in doc["steps"])
        self.assertIn("--only-doc-claims", doc_runs)
        self.assertNotIn("eshkol_lang", doc_runs)


class ConfigureNetworkRetry(unittest.TestCase):
    def test_retry_wrapper_self_test(self):
        result = subprocess.run([sys.executable, SCRIPTS / "cmake_configure_retry.py", "--self-test"],
                                capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertNotIn("self-test: FAIL", result.stdout)

    def test_every_release_configure_is_wrapped(self):
        import re
        text = (ROOT / ".github/workflows/release.yml").read_text()
        configures = [line.strip() for line in text.splitlines()
                      if re.search(r"(^|\s|&\s)cmake (-S|@cmakeArgs)", line.strip())]
        self.assertGreaterEqual(len(configures), 5, configures)
        for line in configures:
            self.assertIn("cmake_configure_retry.py --", line)

if __name__ == "__main__":
    unittest.main()
