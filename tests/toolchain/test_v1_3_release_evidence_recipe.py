#!/usr/bin/env python3
"""Failure-injection checks for the release evidence manifest and CTest receipts."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import unittest
import xml.etree.ElementTree as ET
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
import verify_v1_3_release_evidence as verifier  # noqa: E402
sys.path.insert(0, str(Path(__file__).resolve().parent))
from release_publication_fixtures import verifier_fixture
import check_release_build_cohort as cohort  # noqa: E402


RELEASE_PATH_ENV = (
    "ESHKOL_DURABLE_WORK_ROOT", "ESHKOL_RELEASE_TRACE_ARCHIVE_ROOT", "TRACE_DIR",
    "ICC_TRACE_DIR", "ESHKOL_TRACE_DIR", "ESH0103_TRACE_DIR", "ESHKOL_RELEASE_PHASE_ID",
    "GITHUB_RUN_ID", "GITHUB_RUN_ATTEMPT", "READINESS_JSON", "BUILD_DIR", "QUANTUM_BUILD_DIR",
)

def isolated_release_env(**overrides):
    """Give readiness shell probes private paths despite an active outer release run."""
    env = dict(os.environ)
    for name in RELEASE_PATH_ENV:
        env.pop(name, None)
    env.update(overrides)
    return env


class ReleaseEvidenceRecipeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.workflow = (ROOT / ".github/workflows/release.yml").read_text(encoding="utf-8")
        cls.readiness = (ROOT / "scripts/run_v1_3_readiness.sh").read_text(encoding="utf-8")
        cls.smoke = (ROOT / "scripts/run_icc_smoke.sh").read_text(encoding="utf-8")

    def test_interval_receipts_are_real_and_independently_mapped(self):
        producers = (ROOT / "scripts/run_v1_3_release_producers.sh").read_text(encoding="utf-8")
        oracle = next(item for item in yaml.safe_load((ROOT / ".icc/completion-oracles.yaml").read_text(encoding="utf-8"))["oracles"] if item["name"] == "v1.3.6-evolve")
        test_actions = [item["action"] for item in oracle["requires"] if item.get("test_evidence")]
        self.assertEqual(len(oracle["requires"]), verifier.EXPECTED_CRITERION_COUNTS["v1.3.6-evolve"])
        self.assertTrue(all(action in verifier.TEST_ACTIONS for action in test_actions))
        self.assertIn('verify_v1_3_release_evidence.py --target "$RELEASE_TARGET"', self.readiness)
        self.assertIn("certified_enclosures_runtime_smoke", producers)
        self.assertIn("certified_enclosures_aot_smoke", producers)
        self.assertEqual(
            verifier.TEST_ACTIONS[
                "ctest --test-dir build --output-on-failure -R '^certified_enclosures_runtime_smoke$'"
            ],
            "certified_enclosures_runtime_smoke",
        )
        self.assertEqual(
            verifier.TEST_ACTIONS[
                "ctest --test-dir build --output-on-failure -R '^certified_enclosures_aot_smoke$'"
            ],
            "certified_enclosures_aot_smoke",
        )
        self.assertEqual(
            verifier.TEST_ACTIONS["python3 tests/toolchain/test_v1_3_release_evidence_recipe.py"],
            "release_evidence_recipe_self_test",
        )

    def test_readiness_owns_one_trace_cohort_and_runs_producers_before_grading(self):
        capture = self.readiness.index("check_release_build_cohort.py capture")
        archive = self.readiness.index("archive_release_trace_cohort.py")
        coverage_start = self.readiness.index("run_baseline_coverage_phase() {")
        measurements_start = self.readiness.index("run_baseline_measurements_phase() {")
        combined = self.readiness.split("run_baseline_phase() {", 1)[1].split("\n}\n", 1)[0]
        self.assertLess(combined.index("run_baseline_coverage_phase"),
                        combined.index("run_baseline_measurements_phase"))
        coverage_body = self.readiness[coverage_start:].split("\n}\n", 1)[0]
        measurements_body = self.readiness[measurements_start:].split("\n}\n", 1)[0]
        coverage = coverage_start + coverage_body.index("scripts/run_language_coverage.sh")
        parity = measurements_start + measurements_body.index("run_full_measurements")
        smoke = self.readiness.index("scripts/run_icc_smoke.sh")
        reindex = self.readiness.index('"$ICC_BIN" reindex')
        producers = self.readiness.index("scripts/run_v1_3_release_producers.sh")
        cohort_verify = self.readiness.index("check_release_build_cohort.py verify")
        verify = self.readiness.index("scripts/verify_v1_3_release_evidence.py")
        architecture = self.readiness.index('"$ICC_BIN" architecture-verify')
        self.assertLess(archive, capture)
        self.assertLess(capture, coverage)
        self.assertLess(coverage, parity)
        self.assertLess(parity, smoke)
        self.assertLess(smoke, reindex)
        self.assertLess(reindex, producers)
        self.assertLess(producers, cohort_verify)
        self.assertLess(cohort_verify, verify)
        self.assertLess(verify, architecture)
        self.assertEqual(self.readiness.count("scripts/run_language_coverage.sh"), 1)
        self.assertNotIn("scripts/run_all_tests.sh", self.smoke)
        self.assertIn('export ICC_TRACE_DIR="$TRACE_DIR" ESHKOL_TRACE_DIR="$TRACE_DIR"', self.readiness)

    def test_workflow_provisions_python_bindings_and_delegates_one_readiness_recipe(self):
        job = self.workflow[self.workflow.index("  release-readiness-gate:"):]
        self.assertIn("fetch-depth: 0", job)
        self.assertIn("Prepare isolated Python binding test environment", job)
        self.assertIn(
            "pip install --disable-pip-version-check pybind11==3.1.0 numpy==2.5.3 pyyaml==6.0.3",
            job,
        )
        self.assertIn("command -v sbcl", job)
        self.assertIn("command -v prlimit", job)
        self.assertIn("-DESHKOL_PYTHON_BINDINGS=ON", job)
        self.assertIn("-Dpybind11_DIR=", job)
        parsed = yaml.load(self.workflow, Loader=yaml.BaseLoader)
        commands = "\n".join(step.get("run", "") for step in parsed["jobs"]["release-readiness-gate"]["steps"])
        self.assertNotIn("scripts/run_language_coverage.sh", commands)
        self.assertNotIn('architecture-verify \\\n', commands)
        self.assertIn("scripts/run_v1_3_readiness.sh --phase readiness", job)
        positions = [commands.index(f"scripts/run_v1_3_readiness.sh --phase {phase}")
                     for phase in ("coverage", "baseline-measurements", "smoke", "final-evidence")]
        self.assertEqual(positions, sorted(positions))
        phase_steps = {step["name"]: step for step in parsed["jobs"]["release-readiness-gate"]["steps"] if "name" in step}
        for name in ("Release language coverage", "Release baseline measurements (CTest and VM parity)", "Release smoke evidence",
                     "Remaining release producers and architecture verification"):
            self.assertEqual(phase_steps[name]["timeout-minutes"], "360")
        for phase in ("coverage", "baseline-measurements", "smoke", "final-evidence"):
            self.assertIn(f"scripts/run_v1_3_readiness.sh --phase {phase}", commands)
        producer = (ROOT / "scripts/run_v1_3_release_producers.sh").read_text(encoding="utf-8")
        self.assertIn("tests/toolchain/test_v1_3_release_evidence_recipe.py", producer)


    def test_measurements_phase_is_isolated_nonqualifying_and_shared(self):
        self.assertIn("all|baseline|coverage|baseline-measurements|measurements|smoke|final-evidence|readiness)", self.readiness)
        dispatch = self.readiness.split("    measurements)\n", 1)[1].split("    smoke)\n", 1)[0]
        calls = [line.strip() for line in dispatch.splitlines() if line.strip() and not line.strip().startswith(";;")]
        self.assertEqual(calls, ["start_cohort", "run_full_measurements", "check_cohort"])
        self.assertEqual(self.readiness.count("run_full_measurements"), 3)  # definition plus the two deliberate callers
        self.assertNotIn("mark_phase", dispatch)
        self.assertNotIn("run_readiness_phase", dispatch)
        self.assertNotIn("ICC_BIN", dispatch)

    def test_exactly_one_shared_full_ctest_vm_measurement_block(self):
        baseline = self.readiness.split('run_baseline_measurements_phase() {', 1)[1].split('\n}\n', 1)[0]
        shared = self.readiness.split('run_full_measurements() {', 1)[1].split('run_baseline_phase() {', 1)[0]
        measurements = self.readiness.split('    measurements)\n', 1)[1].split('    smoke)\n', 1)[0]
        self.assertEqual(self.readiness.count('scripts/run_ctest_gate.sh'), 1)
        self.assertEqual(baseline.count('run_full_measurements'), 1)
        self.assertIn('scripts/run_ctest_gate.sh', shared)
        self.assertNotIn('run_ctest_gate.sh --', shared)
        self.assertIn('scripts/run_vm_parity.sh > "$PUBLICATION_BUNDLE/vm/raw.log" 2>&1', shared)
        self.assertIn('validate_measurements', shared)
        self.assertIn('start_cohort', measurements)
        self.assertIn('run_full_measurements', measurements)
        self.assertIn('check_cohort', measurements)
        self.assertNotIn('mark_phase', measurements)
        self.assertNotIn('run_readiness_phase', measurements)
        self.assertNotIn('ICC_BIN', measurements)
        ctest = (ROOT / 'scripts/run_ctest_gate.sh').read_text()
        for artifact in ('inventory.json', 'junit.xml', 'exit.json', 'source-start.json', 'receipt-validation.log'):
            self.assertIn(artifact, ctest)
        self.assertNotIn('rm -rf -- "$RUN_DIR"', ctest)
        self.assertNotIn('eshkol_checked_rm "$RESULTS"', ctest)

    def test_smoke_has_no_in_place_stdlib_mutation_or_duplicate_coverage(self):
        self.assertNotIn("touch lib/stdlib.esk", self.smoke)
        self.assertIn("compile_stdlib_isolated.py", self.smoke)
        isolated = (ROOT / "scripts/compile_stdlib_isolated.py").read_text()
        self.assertIn('compiler = build_dir / "eshkol-run"', isolated)
        self.assertIn('"--shared-lib",', isolated)
        self.assertNotIn("FETCHCONTENT_BASE_DIR", self.smoke + isolated)
        self.assertIn("language_surface_coverage.jsonl", self.smoke)
        self.assertIn('ESHKOL_LANGUAGE_COVERAGE_ALREADY_RUN:-0', self.smoke)
        self.assertIn('ICC_TRACE_DIR="$TRACE_DIR" ./scripts/run_language_coverage.sh', self.smoke)
        self.assertIn('--trace-file "$TRACE_DIR/engine_parity_coverage.jsonl"', self.smoke)
        parity = (ROOT / "scripts/run_engine_parity_coverage.py").read_text()
        self.assertIn('os.environ.get("TRACE_DIR",', parity)

    def test_release_producers_use_approved_lsan_suppressions_and_offline_context_mode(self):
        producers = (ROOT / "scripts/run_v1_3_release_producers.sh").read_text()
        self.assertIn("ASAN_OPTIONS=detect_leaks=1", producers)
        self.assertIn("LSAN_OPTIONS=\"suppressions=$REPO_ROOT/.icc/lsan-suppressions.txt:print_suppressions=0\"", producers)
        self.assertNotIn("detect_leaks=0", producers)
        self.assertIn("check_required_context_consistency.py --offline", producers)
        self.assertIn('ESHKOL_BUILD_JOBS="${ESHKOL_BUILD_JOBS:-4}" BUILD_DIR=build-asan-ubsan', producers)
        self.assertIn("run_sanitizer_fuzz.sh --skip-build", producers)
        sanitizer = (ROOT / "scripts/run_sanitizer_fuzz.sh").read_text()
        self.assertIn("sanitizer build failed; refusing to run a stale binary", sanitizer)
        build_script = (ROOT / "scripts/build-sanitizer.sh").read_text()
        self.assertIn('"-DLLVM_CONFIG_EXECUTABLE=${LLVM_CONFIG}"', build_script)

    def test_prior_trace_cohort_is_archived_outside_active_root(self):
        with tempfile.TemporaryDirectory(dir=ROOT / ".scratch") as temp:
            root = Path(temp)
            trace, archive = root / "icc_traces", root / "history"
            trace.mkdir()
            old_trace = trace / "old-pass.jsonl"
            old_trace.write_text('{"kind":"eshkol_smoke","name":"example","value":"PASS"}\n')
            old_trace_contents = old_trace.read_text()
            (trace / "release-build-cohort.json").write_text('{"sha256":"old"}\n')
            (trace / "release-phase-state.json").write_text('{"phase_id":"old"}\n')
            nested = trace / "nested" / "older-pass.jsonl"
            nested.parent.mkdir()
            nested.write_text('{"kind":"runtime_event","name":"example","value":"PASS"}\n')
            nested_contents = nested.read_text()
            stale_pub = trace / "publication" / "ctest" / "raw.log"
            stale_pub.parent.mkdir(parents=True)
            stale_pub.write_text("stale ctest log\n")
            result = subprocess.run(
                [sys.executable, str(ROOT / "scripts/archive_release_trace_cohort.py"),
                 "--trace-dir", str(trace), "--archive-root", str(archive)],
                capture_output=True, text=True)
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            self.assertEqual(list(trace.rglob("*.jsonl")), [])
            self.assertFalse((trace / "release-build-cohort.json").exists())
            self.assertFalse((trace / "release-phase-state.json").exists())
            self.assertFalse((trace / "publication").exists())
            archived = list(archive.glob("*"))
            self.assertEqual(len(archived), 1)
            self.assertEqual((archived[0] / old_trace.name).read_text(), old_trace_contents)
            self.assertEqual((archived[0] / "nested" / nested.name).read_text(), nested_contents)
            self.assertTrue((archived[0] / "release-build-cohort.json").is_file())
            self.assertTrue((archived[0] / "release-phase-state.json").is_file())
            self.assertEqual((archived[0] / "publication" / "ctest" / "raw.log").read_text(), "stale ctest log\n")

    def test_coverage_receipts_are_partial_and_bound_to_source_run(self):
        with tempfile.TemporaryDirectory(dir=ROOT / ".scratch") as temp:
            trace = Path(temp)
            head = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
            state = {"schema": "eshkol.release-evidence-phases.v1", "head": head,
                     "phase_id": "coverage-run-1", "completed": []}
            events = [{"kind": "runtime_event", "name": "language_surface_coverage", "value": "PASS"},
                      {"kind": "language_coverage_prereq", "name": "core_suite", "value": "PASS"}]
            def grade(phase="coverage", records=None, changes=None):
                (trace / "events.jsonl").write_text("".join(json.dumps(e) + "\n" for e in (events if records is None else records)))
                (trace / "release-phase-state.json").write_text(json.dumps({**state, **(changes or {})}))
                return subprocess.run([sys.executable, str(ROOT / "scripts/check_release_phase_receipts.py"),
                                       phase, "--trace-dir", str(trace)], capture_output=True, text=True,
                                      env=isolated_release_env(ESHKOL_RELEASE_PHASE_ID="coverage-run-1"))
            self.assertEqual(grade().returncode, 0)
            self.assertNotEqual(grade("baseline").returncode, 0)  # full measurements remain mandatory
            self.assertNotEqual(grade(records=events[:1]).returncode, 0)
            self.assertNotEqual(grade(records=events + events[:1]).returncode, 0)
            self.assertNotEqual(grade(records=[{**events[0], "value": "FAIL"}, events[1]]).returncode, 0)
            self.assertNotEqual(grade(changes={"head": "0" * 40}).returncode, 0)
            self.assertNotEqual(grade(changes={"phase_id": "other-run"}).returncode, 0)

    def test_split_phase_state_is_bound_to_head_run_and_order(self):
        with tempfile.TemporaryDirectory(dir=ROOT / ".scratch") as temp:
            state = Path(temp) / "phase-state.json"

            def invoke(action: str, phase: str | None = None, phase_id: str = "run-7-1"):
                command = [sys.executable, str(ROOT / "scripts/release_phase_state.py"), action,
                           "--repo-root", str(ROOT), "--state", str(state), "--phase-id", phase_id]
                if phase is not None:
                    command.extend(("--phase", phase))
                return subprocess.run(command, capture_output=True, text=True)

            self.assertEqual(invoke("begin").returncode, 0)
            self.assertNotEqual(invoke("require", "smoke").returncode, 0)
            self.assertNotEqual(invoke("mark", "smoke").returncode, 0)
            self.assertNotEqual(invoke("mark", "baseline", phase_id="other-run").returncode, 0)
            self.assertNotEqual(invoke("mark", "baseline").returncode, 0)
            self.assertNotEqual(invoke("mark", "coverage", phase_id="other-run").returncode, 0)
            self.assertEqual(invoke("mark", "coverage").returncode, 0)
            self.assertEqual(invoke("require", "coverage").returncode, 0)
            self.assertNotEqual(invoke("require", "baseline").returncode, 0)
            self.assertEqual(invoke("mark", "baseline").returncode, 0)
            self.assertEqual(invoke("require", "baseline").returncode, 0)
            self.assertNotEqual(invoke("require", "smoke").returncode, 0)
            self.assertEqual(invoke("mark", "smoke").returncode, 0)
            self.assertNotEqual(invoke("require", "final-evidence").returncode, 0)
            self.assertEqual(invoke("mark", "final-evidence").returncode, 0)
            self.assertEqual(invoke("require", "final-evidence").returncode, 0)

    def test_readiness_wrapper_rejects_bad_phase_and_missing_main_build_before_work(self):
        bad_phase = subprocess.run(
            ["bash", str(ROOT / "scripts/run_v1_3_readiness.sh"), "--phase", "unsupported"],
            capture_output=True, text=True,
            env=isolated_release_env(GITHUB_RUN_ID="", GITHUB_RUN_ATTEMPT="", ESHKOL_RELEASE_PHASE_ID=""))
        self.assertEqual(bad_phase.returncode, 2)
        with tempfile.TemporaryDirectory(dir=ROOT / ".scratch") as temp:
            root = Path(temp)
            trace_dir = root / "traces"
            archive_root = root / "trace-history"
            missing_build = subprocess.run(
                ["bash", str(ROOT / "scripts/run_v1_3_readiness.sh"), "--phase", "baseline"],
                capture_output=True, text=True,
                env=isolated_release_env(TRACE_DIR=str(trace_dir), BUILD_DIR=str(root / "absent"),
                     ESHKOL_RELEASE_PHASE_ID="negative-plumbing-test", GITHUB_RUN_ID="", GITHUB_RUN_ATTEMPT="",
                     ESHKOL_RELEASE_TRACE_ARCHIVE_ROOT=str(archive_root)))
            self.assertNotEqual(missing_build.returncode, 0)
            self.assertIn("required main-build artifact missing", missing_build.stdout + missing_build.stderr)

    def test_readiness_preflight_probe_isolated_from_inherited_active_release_roots(self):
        with tempfile.TemporaryDirectory(dir=ROOT / ".scratch") as temp:
            root = Path(temp)
            outer_durable = root / "active-release" / "final-evidence"
            existing_child = outer_durable / "v1-3-readiness"
            existing_child.mkdir(parents=True)
            (existing_child / "sentinel.json").write_text('{"owner":"outer release"}\n')
            outer_trace = root / "active-traces"
            outer_trace.mkdir()
            (outer_trace / "keep.jsonl").write_text('{"kind":"sentinel"}\n')
            outer_archive = root / "outer-history"
            outer_archive.mkdir()
            (outer_archive / "retain.txt").write_text("retain\n")
            def snapshot():
                return {p.relative_to(root).as_posix(): p.read_bytes() for p in root.rglob("*") if p.is_file()}
            before = snapshot()
            env = dict(os.environ, ESHKOL_DURABLE_WORK_ROOT=str(outer_durable),
                       ESHKOL_RELEASE_TRACE_ARCHIVE_ROOT=str(outer_archive), TRACE_DIR=str(outer_trace),
                       ESHKOL_RELEASE_PHASE_ID="outer-run-9", GITHUB_RUN_ID="888", GITHUB_RUN_ATTEMPT="9",
                       READINESS_JSON=str(root / "outer-readiness.json"))
            result = subprocess.run(
                [sys.executable, str(Path(__file__).resolve()), "-v",
                 "ReleaseEvidenceRecipeTests.test_readiness_wrapper_rejects_bad_phase_and_missing_main_build_before_work"],
                cwd=ROOT, capture_output=True, text=True, env=env, timeout=30)
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            self.assertIn("test_readiness_wrapper_rejects_bad_phase_and_missing_main_build_before_work", result.stderr)
            self.assertIn("Ran 1 test", result.stderr)
            self.assertEqual(snapshot(), before, "the nested preflight test modified the inherited outer release evidence")

    def test_verifier_rejects_missing_duplicate_failed_and_unmapped_evidence(self):
        for target_name in ("v1.3.5-evolve", "v1.4-connection"):
            with self.subTest(target=target_name):
                self.check_verifier_evidence(target_name)

    def check_verifier_evidence(self, target_name):
        with tempfile.TemporaryDirectory(dir=ROOT / ".scratch") as temp:
            temp_root = Path(temp)
            repo = temp_root / "repo"
            trace = repo / "trace"
            (repo / ".icc").mkdir(parents=True)
            trace.mkdir()
            (repo / ".icc/completion-oracles.yaml").write_bytes((ROOT / ".icc/completion-oracles.yaml").read_bytes())
            records = []
            for criterion in __import__("yaml").safe_load((repo / ".icc/completion-oracles.yaml").read_text())["oracles"]:
                if criterion["name"] == target_name:
                    target = criterion
                    break
            for criterion in target["requires"]:
                if "runtime_event" in criterion:
                    event = criterion["runtime_event"]
                    records.extend({"kind": kind, "name": name, "value": "PASS"} for kind in event["event_kinds"] for name in event["event_names"])
                elif "test_evidence" in criterion:
                    records.append({
                        "kind": "test_result",
                        "name": verifier.TEST_ACTIONS[criterion["action"]],
                        "value": {"passed": True, "summary": "fixture"},
                    })
            (trace / "evidence.jsonl").write_text("".join(json.dumps(record) + "\n" for record in records), encoding="utf-8")
            with (trace / "evidence.jsonl").open("a", encoding="utf-8") as handle:
                handle.write(json.dumps({"kind": "release_build_cohort", "name": "release_build_cohort_clean", "value": "PASS"}) + "\n")

            def check() -> subprocess.CompletedProcess[str]:
                return subprocess.run(
                    [sys.executable, str(ROOT / "scripts/verify_v1_3_release_evidence.py"),
                     "--repo-root", str(repo), "--trace-dir", str(trace), "--target", target_name],
                    capture_output=True, text=True,
                    # scripts/ goes in front of the caller's module path, which
                    # may be where this interpreter's PyYAML lives.
                    env={**os.environ, "PYTHONPATH": os.pathsep.join(
                        [str(ROOT / "scripts")] +
                        [p for p in [os.environ.get("PYTHONPATH", "")] if p])})

            verifier_fixture(repo, trace, target_name)
            result = check()
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            original = (trace / "evidence.jsonl").read_text(encoding="utf-8")
            lines = original.splitlines()
            (trace / "evidence.jsonl").write_text("\n".join(lines[1:]) + "\n", encoding="utf-8")
            self.assertNotEqual(check().returncode, 0)
            (trace / "evidence.jsonl").write_text(original + lines[0] + "\n", encoding="utf-8")
            self.assertNotEqual(check().returncode, 0)
            (trace / "evidence.jsonl").write_text(original.replace('"passed": true', '"passed": false', 1), encoding="utf-8")
            self.assertNotEqual(check().returncode, 0)

    def test_v136_verifier_requires_separate_jit_and_aot_receipts(self):
        oracle_file = ROOT / ".icc/completion-oracles.yaml"
        oracle = next(item for item in yaml.safe_load(oracle_file.read_text(encoding="utf-8"))["oracles"]
                      if item["name"] == "v1.3.6-evolve")
        with tempfile.TemporaryDirectory(dir=ROOT / ".scratch") as temp:
            root = Path(temp)
            (root / ".icc").mkdir()
            (root / ".icc/completion-oracles.yaml").write_bytes(oracle_file.read_bytes())
            trace = root / "trace"
            trace.mkdir()
            records = [{"kind": "release_build_cohort", "name": "release_build_cohort_clean", "value": "PASS"}]
            for criterion in oracle["requires"]:
                if "runtime_event" in criterion:
                    event = criterion["runtime_event"]
                    records.extend({"kind": event["event_kinds"][0], "name": name, "value": "PASS"}
                                   for name in event["event_names"])
                elif criterion.get("test_evidence"):
                    records.append({"kind": "test_result", "name": verifier.TEST_ACTIONS[criterion["action"]],
                                    "value": {"passed": True}})
            evidence = trace / "evidence.jsonl"

            def check(current):
                evidence.write_text("".join(json.dumps(record) + "\n" for record in current), encoding="utf-8")
                return subprocess.run([sys.executable, str(ROOT / "scripts/verify_v1_3_release_evidence.py"),
                                       "--repo-root", str(root), "--trace-dir", str(trace),
                                       "--target", "v1.3.6-evolve"], capture_output=True, text=True)

            verifier_fixture(root, trace, "v1.3.6-evolve")
            result = check(records)
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            for name in ("certified_enclosures_runtime_smoke", "certified_enclosures_aot_smoke"):
                without_one = [record for record in records if record.get("name") != name]
                result = check(without_one)
                self.assertNotEqual(result.returncode, 0)
                self.assertIn(name, result.stdout)

    def test_main_build_fingerprint_covers_runtime_artifacts_and_detects_mutation(self):
        with tempfile.TemporaryDirectory(dir=ROOT / ".scratch") as temp:
            root = Path(temp)
            build, manifest, trace = root / "build", root / "cohort.json", root / "cohort.jsonl"
            build.mkdir()
            for name in cohort.ARTIFACTS:
                (build / name).write_bytes(name.encode("utf-8"))
            capture = subprocess.run(
                [sys.executable, str(ROOT / "scripts/check_release_build_cohort.py"), "capture",
                 "--build-dir", str(build), "--manifest", str(manifest), "--trace", str(trace)],
                capture_output=True, text=True)
            self.assertEqual(capture.returncode, 0, capture.stdout + capture.stderr)
            (build / "stdlib.o").write_bytes(b"changed")
            verify = subprocess.run(
                [sys.executable, str(ROOT / "scripts/check_release_build_cohort.py"), "verify",
                 "--build-dir", str(build), "--manifest", str(manifest), "--trace", str(trace)],
                capture_output=True, text=True)
            self.assertNotEqual(verify.returncode, 0)
            self.assertIn("stdlib.o", verify.stdout)
            self.assertEqual(set(cohort.ARTIFACTS), {
                "eshkol-run", "eshkol-vm-standalone-test", "stdlib.o", "stdlib.bc",
                "libeshkol-runtime.a", "libeshkol-static.a", "libeshkol-agent-ffi.a"})

    def test_ctest_junit_recorder_requires_every_named_action_once_and_green(self):
        with tempfile.TemporaryDirectory(dir=ROOT / ".scratch") as temp:
            root = Path(temp)
            junit, trace = root / "results.xml", root / "results.jsonl"
            suite = ET.Element("testsuite", tests="5", failures="0", errors="0")
            for name in verifier.TEST_ACTIONS.values():
                if name.startswith("ctest::"):
                    ET.SubElement(suite, "testcase", name=name.removeprefix("ctest::"))
            ET.ElementTree(suite).write(junit, encoding="utf-8", xml_declaration=True)
            result = subprocess.run(
                [sys.executable, str(ROOT / "scripts/record_release_ctest_evidence.py"),
                 "--junit", str(junit), "--trace", str(trace), "--ctest-exit-code", "0"],
                capture_output=True, text=True)
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            receipts = [json.loads(line) for line in trace.read_text().splitlines()]
            self.assertEqual(sum(record["value"]["passed"] for record in receipts), 5)

            suite.find("testcase[@name='python_bindings_capsule_lifetime']").append(ET.Element("failure"))
            ET.ElementTree(suite).write(junit, encoding="utf-8", xml_declaration=True)
            result = subprocess.run(
                [sys.executable, str(ROOT / "scripts/record_release_ctest_evidence.py"),
                 "--junit", str(junit), "--trace", str(trace), "--ctest-exit-code", "0"],
                capture_output=True, text=True)
            self.assertNotEqual(result.returncode, 0)
            self.assertNotIn("Traceback", result.stderr)

            suite.remove(suite.find("testcase[@name='python_bindings_capsule_lifetime']"))
            ET.ElementTree(suite).write(junit, encoding="utf-8", xml_declaration=True)
            result = subprocess.run(
                [sys.executable, str(ROOT / "scripts/record_release_ctest_evidence.py"),
                 "--junit", str(junit), "--trace", str(trace), "--ctest-exit-code", "0"],
                capture_output=True, text=True)
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("missing from JUnit report", result.stdout)

            ET.SubElement(suite, "testcase", name="python_bindings_capsule_lifetime")
            ET.SubElement(suite, "testcase", name="python_bindings_capsule_lifetime")
            ET.ElementTree(suite).write(junit, encoding="utf-8", xml_declaration=True)
            result = subprocess.run(
                [sys.executable, str(ROOT / "scripts/record_release_ctest_evidence.py"),
                 "--junit", str(junit), "--trace", str(trace), "--ctest-exit-code", "8"],
                capture_output=True, text=True)
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("appeared 2 times", result.stdout)
            self.assertIn("ctest exited 8", result.stdout)


    def test_every_environment_supplied_evidence_path_is_made_absolute(self):
        """A gate that reads TRACE_DIR from its environment normalises it first.

        `ctest --test-dir build --output-junit P` resolves a relative P inside
        build/, so a relative TRACE_DIR made the release recorder look for the
        JUnit report in one place while ctest wrote it in another, and five
        passing required tests were graded as not executed.
        """
        import re
        reads_env = re.compile(r"TRACE_DIR=.*\$\{(TRACE_DIR|ICC_TRACE_DIR):-")
        tracked = subprocess.run(
            ["git", "ls-files", "scripts/*.sh", "scripts/**/*.sh", "tests/*.sh", "tests/**/*.sh"],
            cwd=ROOT, capture_output=True, text=True, check=True).stdout.split()
        consumers = []
        for rel in sorted(set(tracked)):
            lines = (ROOT / rel).read_text(encoding="utf-8", errors="replace").splitlines()
            reads = [i for i, line in enumerate(lines) if reads_env.search(line)]
            if not reads:
                continue
            consumers.append(rel)
            normalised = [i for i, line in enumerate(lines)
                          if line.strip().startswith("eshkol_evidence_abs_var TRACE_DIR ")]
            self.assertTrue(normalised, f"{rel}: reads TRACE_DIR from the environment without normalising it")
            self.assertGreater(normalised[0], reads[-1], f"{rel}: normalises TRACE_DIR before its last assignment")
            between = lines[reads[-1] + 1:normalised[0]]
            uses = [line for line in between
                    if "TRACE_DIR" in line and not line.strip().startswith(("#", "mkdir -p", "."))]
            self.assertEqual(uses, [], f"{rel}: uses TRACE_DIR before it is absolute: {uses}")
            self.assertTrue(any("scripts/lib/evidence_paths.sh" in line for line in lines[:normalised[0]]),
                            f"{rel}: does not source scripts/lib/evidence_paths.sh")
        self.assertGreaterEqual(len(consumers), 19, consumers)
        self.assertIn("scripts/run_v1_3_release_producers.sh", consumers)
        for line in self.workflow.splitlines():
            if line.strip().startswith("TRACE_DIR:"):
                self.assertIn("${{ github.workspace }}/", line, "release.yml passes a relative TRACE_DIR")

    def test_evidence_path_helper_contract(self):
        helper = ROOT / "scripts/lib/evidence_paths.sh"

        def run(script):
            return subprocess.run(["bash", "-c", f'. "{helper}"; {script}'],
                                  capture_output=True, text=True)

        cases = {
            'eshkol_abs_path scripts/icc_traces /repo': "/repo/scripts/icc_traces",
            'eshkol_abs_path ./scripts/icc_traces /repo/': "/repo/scripts/icc_traces",
            'eshkol_abs_path /already/abs /repo': "/already/abs",
            'T=rel/dir; eshkol_evidence_abs_var T /base; printf "%s\\n" "$T"': "/base/rel/dir",
            'T=/abs/dir; eshkol_evidence_abs_var T /base; printf "%s\\n" "$T"': "/abs/dir",
        }
        for script, expected in cases.items():
            result = run(script)
            self.assertEqual(result.returncode, 0, script + result.stderr)
            self.assertEqual(result.stdout.strip(), expected, script)
        for script in ('eshkol_abs_path "" /repo', 'eshkol_abs_path rel relative-base',
                       'T=; eshkol_evidence_abs_var T /base', 'eshkol_evidence_abs_var "bad name" /base'):
            result = run(script)
            self.assertNotEqual(result.returncode, 0, script)
            self.assertEqual(result.stdout, "", script)

    def test_relative_trace_dir_reaches_ctest_as_an_absolute_junit_path(self):
        """Run the producers' own prologue with a relative TRACE_DIR and a stub ctest."""
        with tempfile.TemporaryDirectory(dir=ROOT / ".scratch") as temp:
            stub_dir = Path(temp) / "bin"
            stub_dir.mkdir()
            seen = Path(temp) / "junit-argument"
            stub = stub_dir / "ctest"
            stub.write_text(
                "#!/usr/bin/env bash\n"
                "while [ $# -gt 0 ]; do\n"
                "  if [ \"$1\" = --output-junit ]; then printf '%s' \"$2\" > \"$SEEN\"; fi\n"
                "  shift\n"
                "done\n", encoding="utf-8")
            stub.chmod(0o755)
            producers = (ROOT / "scripts/run_v1_3_release_producers.sh").read_text(encoding="utf-8")
            start = producers.index('ctest_junit="$TRACE_DIR/v1_3_required_ctest.junit.xml"')
            end = producers.index("python3 scripts/record_release_ctest_evidence.py")
            prologue = producers[:producers.index(". scripts/lib/harness_outcome.sh")]
            script = prologue + producers[start:end]
            relative = Path(temp).relative_to(ROOT) / "traces"
            result = subprocess.run(
                ["bash", "-c", script, str(ROOT / "scripts/run_v1_3_release_producers.sh")],
                cwd=ROOT, capture_output=True, text=True,
                env=isolated_release_env(PATH=f"{stub_dir}:{os.environ['PATH']}", SEEN=str(seen),
                     TRACE_DIR=str(relative), BUILD_DIR="build"))
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            self.assertEqual(seen.read_text(), str(ROOT / relative / "v1_3_required_ctest.junit.xml"))

    def test_verifier_accepts_structured_runtime_event_status_and_rejects_fail(self):
        with tempfile.TemporaryDirectory(dir=ROOT / ".scratch") as temp:
            temp_root = Path(temp)
            repo = temp_root / "repo"
            trace = repo / "trace"
            (repo / ".icc").mkdir(parents=True)
            trace.mkdir()
            (repo / ".icc/completion-oracles.yaml").write_bytes((ROOT / ".icc/completion-oracles.yaml").read_bytes())
            target = next(
                item for item in yaml.safe_load((repo / ".icc/completion-oracles.yaml").read_text(encoding="utf-8"))["oracles"]
                if item["name"] == "v1.4-connection"
            )
            records = [{"kind": "release_build_cohort", "name": "release_build_cohort_clean", "value": "PASS"}]
            for criterion in target["requires"]:
                if "runtime_event" in criterion:
                    event = criterion["runtime_event"]
                    for kind in event["event_kinds"]:
                        for name in event["event_names"]:
                            if name == "v14_http_server_roundtrip":
                                records.append({
                                    "schema": "icc.test_execution.v1",
                                    "kind": kind,
                                    "name": name,
                                    "status": "PASS",
                                    "value": {"status": "PASS", "source": {"dirty": False}},
                                })
                            else:
                                records.append({"kind": kind, "name": name, "value": "PASS"})
                elif "test_evidence" in criterion:
                    records.append({
                        "kind": "test_result",
                        "name": verifier.TEST_ACTIONS[criterion["action"]],
                        "value": {"passed": True, "summary": "fixture"},
                    })
            evidence = trace / "evidence.jsonl"
            verifier_fixture(repo, trace, "v1.4-connection")

            def check(rows):
                evidence.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
                return subprocess.run(
                    [sys.executable, str(ROOT / "scripts/verify_v1_3_release_evidence.py"),
                     "--repo-root", str(repo), "--trace-dir", str(trace), "--target", "v1.4-connection"],
                    capture_output=True, text=True,
                    env={**os.environ, "PYTHONPATH": os.pathsep.join(
                        [str(ROOT / "scripts")] +
                        [p for p in [os.environ.get("PYTHONPATH", "")] if p])},
                )

            ok = check(records)
            self.assertEqual(ok.returncode, 0, ok.stdout + ok.stderr)

            for bad_value in ({"status": "FAIL"}, {"other": "PASS"}, {"status": "PASS", "passed": False}, "FAIL"):
                with self.subTest(bad_value=bad_value):
                    mutated = [
                        ({**r, "value": bad_value} if r.get("name") == "v14_http_server_roundtrip" else r)
                        for r in records
                    ]
                    bad = check(mutated)
                    self.assertNotEqual(bad.returncode, 0)
                    self.assertIn("v14_http_server_roundtrip", bad.stdout)

            # Top-level status disagreeing with value.status must fail closed.
            mismatched_outer = [
                ({**r, "status": "FAIL"} if r.get("name") == "v14_http_server_roundtrip" else r)
                for r in records
            ]
            bad_outer = check(mismatched_outer)
            self.assertNotEqual(bad_outer.returncode, 0)
            self.assertIn("v14_http_server_roundtrip", bad_outer.stdout)

    def test_test_result_emitters_stamp_value_git_head(self):
        import re
        head = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
        self.assertRegex(head, r"^[0-9a-f]{40}$")

        with tempfile.TemporaryDirectory(dir=ROOT / ".scratch") as temp:
            root = Path(temp)

            # 1. scripts/lib/harness_outcome.sh: eshkol_outcome_emit_test_result
            harness_trace = root / "harness.jsonl"
            res = subprocess.run(
                ["bash", "-c",
                 '. "$REPO_ROOT/scripts/lib/harness_outcome.sh"; '
                 'eshkol_outcome_emit_test_result "$TRACE" sample_pass PASS "ok"; '
                 'eshkol_outcome_emit_test_result "$TRACE" sample_fail FAIL "bad"'],
                cwd=ROOT,
                env={**os.environ, "REPO_ROOT": str(ROOT), "TRACE": str(harness_trace)},
                capture_output=True, text=True,
            )
            self.assertEqual(res.returncode, 0, res.stderr)
            harness_rows = [json.loads(line) for line in harness_trace.read_text(encoding="utf-8").splitlines()]
            self.assertEqual(len(harness_rows), 2)
            for row in harness_rows:
                self.assertEqual(row["kind"], "test_result")
                self.assertEqual(row["value"]["git_head"], head)

            # 2. scripts/record_release_ctest_evidence.py
            junit = root / "required.junit.xml"
            rec_trace = root / "required.jsonl"
            suite = ET.Element("testsuite", tests="5", failures="0", errors="0")
            for name in verifier.TEST_ACTIONS.values():
                if name.startswith("ctest::"):
                    ET.SubElement(suite, "testcase", name=name.removeprefix("ctest::"))
            ET.ElementTree(suite).write(junit, encoding="utf-8", xml_declaration=True)
            res2 = subprocess.run(
                [sys.executable, str(ROOT / "scripts/record_release_ctest_evidence.py"),
                 "--junit", str(junit), "--trace", str(rec_trace), "--ctest-exit-code", "0"],
                cwd=ROOT, capture_output=True, text=True,
            )
            self.assertEqual(res2.returncode, 0, res2.stdout + res2.stderr)
            rec_rows = [json.loads(line) for line in rec_trace.read_text(encoding="utf-8").splitlines()]
            self.assertEqual(len(rec_rows), 5)
            for row in rec_rows:
                self.assertEqual(row["kind"], "test_result")
                self.assertEqual(row["value"]["git_head"], head)

            # 3. scripts/run_ctest_gate.sh: PYEMIT + emit_test_result
            ctest_src = (ROOT / "scripts/run_ctest_gate.sh").read_text(encoding="utf-8")
            m_pyemit = re.search(r"<<'PYEMIT' \|\| exit 1\n(.*?)\nPYEMIT\n", ctest_src, re.S)
            self.assertIsNotNone(m_pyemit)
            results_tsv = root / "results.tsv"
            ctest_trace = root / "ctest.jsonl"
            counts_tsv = root / "counts.tsv"
            results_tsv.write_text(
                "pass_one\tPASS\tpassed\n"
                "fail_one\tFAIL\tfailed\n"
                "skip_one\tSKIP\toptional\n"
                "infra_one\tINFRA\ttimeout\n",
                encoding="utf-8",
            )
            res3 = subprocess.run(
                [sys.executable, "-c", m_pyemit.group(1),
                 str(results_tsv), str(ctest_trace), str(counts_tsv), head],
                capture_output=True, text=True,
            )
            self.assertEqual(res3.returncode, 0, res3.stderr)
            emitted = [json.loads(line) for line in ctest_trace.read_text(encoding="utf-8").splitlines()]
            tr_rows = [r for r in emitted if r["kind"] == "test_result"]
            self.assertEqual([r["name"] for r in tr_rows], ["ctest-full::pass_one", "ctest-full::fail_one"])
            for r in tr_rows:
                self.assertEqual(r["value"]["git_head"], head)

            m_emit_fn = re.search(r"(emit_test_result\(\) \{.*?\n\})", ctest_src, re.S)
            self.assertIsNotNone(m_emit_fn)
            fn_trace = root / "emit_fn.jsonl"
            res4 = subprocess.run(
                ["bash", "-c",
                 f'TRACE_FILE="{fn_trace}"; GIT_HEAD="{head}"\n'
                 + m_emit_fn.group(1)
                 + '\nemit_test_result "ctest-group::v14_merkle_domain_separation" PASS "2 measured PASS"\n'],
                capture_output=True, text=True,
            )
            self.assertEqual(res4.returncode, 0, res4.stderr)
            fn_row = json.loads(fn_trace.read_text(encoding="utf-8").strip())
            self.assertEqual(fn_row["kind"], "test_result")
            self.assertEqual(fn_row["value"]["git_head"], head)

    def test_v14_ctest_group_actions_match_ctest_gate_groups(self):
        import re
        ctest_src = (ROOT / "scripts/run_ctest_gate.sh").read_text(encoding="utf-8")
        match = re.search(r"CTEST_GATE_GROUPS=\$\(cat <<'GROUPS'\n(.*?)\nGROUPS\n\)", ctest_src, re.S)
        self.assertIsNotNone(match)
        defined = {
            line.strip().split("\t", 1)[0]
            for line in match.group(1).splitlines()
            if line.strip()
        }
        expected_v14_groups = {
            "v14_http_request_grammar",
            "v14_websocket_handshake",
            "v14_server_request_limits",
            "v14_merkle_domain_separation",
        }
        self.assertTrue(expected_v14_groups.issubset(defined), defined)
        mapped_groups = {
            name.removeprefix("ctest-group::")
            for name in verifier.TEST_ACTIONS.values()
            if name.startswith("ctest-group::")
        }
        self.assertTrue(expected_v14_groups.issubset(mapped_groups), mapped_groups)
        self.assertTrue(mapped_groups.issubset(defined), f"undefined ctest-group(s): {mapped_groups - defined}")

    def test_final_evidence_phase_invokes_capability_policy_and_manifold_atlas(self):
        import re
        match = re.search(r"for producer in (.*?);\s*do", self.readiness, re.S)
        self.assertIsNotNone(match)
        producers = set(match.group(1).replace("\\\n", " ").split())
        for required in ("capability_policy", "manifold_atlas"):
            self.assertIn(required, producers)
            script = ROOT / f"scripts/run_{required}_gate.sh"
            self.assertTrue(script.is_file() and os.access(script, os.X_OK), script)

    @unittest.skipIf(os.name == "nt", "connection gate probe uses bash")
    def test_sanitizer_step_propagates_each_suite_exit(self):
        ci = yaml.safe_load((ROOT / ".github/workflows/ci.yml").read_text(encoding="utf-8"))
        job = ci["jobs"]["unix-matrix"]
        lane = next(m for m in job["strategy"]["matrix"]["include"]
                    if m["name"] == "linux-x64-asan-ubsan")
        command = next(s["run"] for s in job["steps"] if s.get("name") == "Run Tests")
        for key, value in lane.items():
            command = command.replace("${{ matrix." + key + " }}", str(value))
        suites = ["run_v1_2_edge_cases_tests.sh", "run_ml_tests.sh", "run_ad_oracle.sh"]
        with tempfile.TemporaryDirectory(dir=ROOT / ".scratch") as temp:
            root = Path(temp)
            scripts = root / "scripts"
            build = root / lane["build_dir"]
            scripts.mkdir()
            build.mkdir()
            for path in ([scripts / name for name in suites] +
                         [build / f"eshkol-agent-{name}-test" for name in ("http", "sse", "capabilities")]):
                path.write_text('#!/bin/sh\necho "${0##*/}"\n'
                                'if [ "${0##*/}" = "$FAIL_SUITE" ]; then exit 23; fi\n')
                path.chmod(0o755)
            for fail in ["", *suites]:
                with self.subTest(fail=fail):
                    env = isolated_release_env(RUNNER_TEMP=temp, GITHUB_WORKSPACE=temp,
                                               BUILD_DIR=lane["build_dir"], FAIL_SUITE=fail)
                    result = subprocess.run(["bash", "-c", command], cwd=root, env=env,
                                            capture_output=True, text=True, timeout=15)
                    self.assertEqual(result.returncode, 23 if fail else 0, result.stderr)
                    ran = [s for s in result.stdout.splitlines() if s in suites]
                    self.assertEqual(ran, suites[:suites.index(fail) + 1] if fail else suites)

    def test_probe_ci_workflow_receipt_uses_rest_api_without_gh_and_fails_closed(self):
        from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
        import re
        import shutil
        import threading
        import urllib.parse

        gate_src = (ROOT / "scripts/run_v14_connection_gate.sh").read_text(encoding="utf-8")
        fn_match = re.search(r"(probe_ci_workflow_receipt\(\) \{.*?\n\})", gate_src, re.S)
        self.assertIsNotNone(fn_match)
        fn_src = fn_match.group(1)
        a12 = next(line for line in gate_src.replace("\\\n", " ").splitlines()
                   if line.startswith("probe_ci_workflow_receipt v14_assurance_a12_lsan_lane "))

        target_sha = "1234567890abcdef1234567890abcdef12345678"
        wrong_sha = "fedcba0987654321fedcba0987654321fedcba09"
        mode = {"current": "pass"}

        class MockGitHubHandler(BaseHTTPRequestHandler):
            def log_message(self, format, *args):
                pass

            def do_GET(self):
                if self.headers.get("Authorization") != "Bearer mock-gh-token":
                    self.send_response(401)
                    self.end_headers()
                    return
                parsed = urllib.parse.urlparse(self.path)
                qs = urllib.parse.parse_qs(parsed.query)
                if parsed.path == "/repos/tsotchke/eshkol/actions/workflows/ci.yml/runs":
                    run_sha = wrong_sha if mode["current"] == "wrong_sha" else target_sha
                    body = {"workflow_runs": [{
                        "id": 4242,
                        "head_sha": run_sha,
                        "html_url": "https://github.com/tsotchke/eshkol/actions/runs/4242",
                    }]}
                elif parsed.path == "/repos/tsotchke/eshkol/actions/runs/4242/jobs":
                    page = int(qs.get("page", ["1"])[0])
                    if isinstance(mode["current"], list):
                        jobs = mode["current"]
                    elif mode["current"] == "pass":
                        if page == 1:
                            jobs = [{"name": None, "conclusion": "success"}] + [
                                {"name": f"other-job-{i}", "conclusion": "success"} for i in range(99)
                            ]
                        else:
                            jobs = [{"name": "linux-asan-lsan", "conclusion": "success"}]
                    else:
                        jobs = [{"name": "linux-asan-lsan", "conclusion": "failure"}]
                    body = {"jobs": jobs}
                else:
                    self.send_response(404)
                    self.end_headers()
                    return
                raw = json.dumps(body).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

        server = ThreadingHTTPServer(("127.0.0.1", 0), MockGitHubHandler)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            api_base = f"http://127.0.0.1:{server.server_port}"
            with tempfile.TemporaryDirectory(dir=ROOT / ".scratch") as temp:
                bash_bin = shutil.which("bash") or "/bin/bash"
                no_gh_bin = Path(temp) / "bin"
                no_gh_bin.mkdir()
                (no_gh_bin / "python3").symlink_to(sys.executable)
                for tool in ("basename", "git"):
                    resolved = shutil.which(tool)
                    if resolved:
                        (no_gh_bin / tool).symlink_to(resolved)

                def invoke(run_mode, token="mock-gh-token", *, cli=False):
                    mode["current"] = run_mode
                    probe = (a12 if isinstance(run_mode, list) else
                             'probe_ci_workflow_receipt test_probe .github/workflows/ci.yml "asan-lsan"')
                    script = (
                        'PROBE_TOTAL=0; PROBE_FAILURES=0\n'
                        f'REPO_ROOT="{ROOT}"\n'
                        'emit_event() { printf "EVENT|%s|%s|%s\\n" "$1" "$2" "$3"; }\n'
                        + fn_src
                        + f'\n{probe}\n'
                        + 'printf "COUNTS|%s|%s\\n" "$PROBE_TOTAL" "$PROBE_FAILURES"\n'
                    )
                    env = {
                        "PATH": str(no_gh_bin),
                        "GITHUB_REPOSITORY": "tsotchke/eshkol",
                        "ESHKOL_RELEASE_COMMIT_SHA": target_sha,
                        "ESHKOL_GITHUB_API_BASE": api_base,
                    }
                    if cli:
                        env["PATH"] = str(gh_bin) + os.pathsep + env["PATH"]
                        env["MOCK_JOBS"] = json.dumps({"jobs": run_mode})
                    elif token is not None:
                        env["GH_TOKEN"] = token
                    return subprocess.run([bash_bin, "-c", script], capture_output=True, text=True, env=env, timeout=15)

                # 1. Passing job on page 2 with no gh on PATH -> PASS
                r_pass = invoke("pass")
                self.assertEqual(r_pass.returncode, 0, r_pass.stderr)
                self.assertIn("EVENT|test_probe|PASS|verified run=4242 job='linux-asan-lsan'", r_pass.stdout)
                self.assertIn("COUNTS|1|0", r_pass.stdout)

                # 2. Wrong head_sha -> FAIL
                r_sha = invoke("wrong_sha")
                self.assertEqual(r_sha.returncode, 0, r_sha.stderr)
                self.assertIn("EVENT|test_probe|FAIL|", r_sha.stdout)
                self.assertIn("COUNTS|1|1", r_sha.stdout)

                # 3. Failed job conclusion -> FAIL
                r_fail = invoke("fail")
                self.assertEqual(r_fail.returncode, 0, r_fail.stderr)
                self.assertIn("EVENT|test_probe|FAIL|", r_fail.stdout)
                self.assertIn("COUNTS|1|1", r_fail.stdout)

                # 4. Neither token nor gh on PATH -> FAIL closed
                r_none = invoke("pass", token=None)
                self.assertEqual(r_none.returncode, 0, r_none.stderr)
                self.assertIn("EVENT|test_probe|FAIL|neither GH_TOKEN/GITHUB_TOKEN nor gh CLI available", r_none.stdout)
                self.assertIn("COUNTS|1|1", r_none.stdout)

                gh_bin = Path(temp) / "cli"
                gh_bin.mkdir()
                gh = gh_bin / "gh"
                gh.write_text("""#!/bin/sh
case "$1 $2" in
    "run list") echo '[{"databaseId":4242}]' ;;
    "run view") printf '%s\\n' "$MOCK_JOBS" ;;
    *) exit 2 ;;
esac
""", encoding="utf-8")
                gh.chmod(0o755)
                self.check_sanitizer_receipts(invoke)
        finally:
            server.shutdown()
            server.server_close()

    def check_sanitizer_receipts(self, invoke):
        success = {"status": "completed", "conclusion": "success"}
        build = dict(success, name="Build")
        tests = dict(success, name="Run Tests")
        job = dict(success, name="linux-x64-asan-ubsan", steps=[build, tests])
        cases = {
            "complete": ([job], True),
            "stub": ([dict(job, steps=[dict(success, name="Docs-only")])], False),
            "no steps": ([dict(success, name=job["name"])], False),
            "skipped tests": ([dict(job, steps=[build, dict(tests, conclusion="skipped")])], False),
            "failed build": ([dict(job, steps=[dict(build, conclusion="failure"), tests])], False),
            "incomplete": ([dict(job, steps=[build, dict(tests, status="in_progress")])], False),
            "separate jobs": ([dict(job, steps=[build]), dict(job, steps=[tests])], False),
            "stub and real": ([dict(job, steps=[]), job], True),
        }
        for cli in (False, True):
            for label, (jobs, passes) in cases.items():
                with self.subTest(case=label, cli=cli):
                    result = invoke(jobs, cli=cli)
                    self.assertEqual(result.returncode, 0, result.stderr)
                    verdict = "PASS" if passes else "FAIL"
                    self.assertIn(f"EVENT|v14_assurance_a12_lsan_lane|{verdict}|", result.stdout)
                    self.assertIn(f"COUNTS|1|{int(not passes)}", result.stdout)


if __name__ == "__main__":
    (ROOT / ".scratch").mkdir(exist_ok=True)
    unittest.main()
