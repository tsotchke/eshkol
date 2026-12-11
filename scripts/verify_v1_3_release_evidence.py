#!/usr/bin/env python3
"""Fail closed unless every selected v1.3 release criterion has fresh evidence."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import yaml
from release_target import project_identity
from release_publication_contract import ContractError, load_measurements, read_json, source_snapshot, sha256


TEST_ACTIONS = {
    "ctest --test-dir build --output-on-failure -R '^exact_tensor_jit$'": "ctest-full::exact_tensor_jit",
    "ctest --test-dir build --output-on-failure -R '^exact_tensor_aot$'": "ctest-full::exact_tensor_aot",
    "BUILD_DIR=build ./tests/memory/vm_region_flat_rss_test.sh": "vm_region_flat_rss",
    "BUILD_DIR=build ./tests/memory/vm_region_evac_subtype_coverage_test.sh": "vm_region_evac_subtype_coverage",
    "cd build && cmake --build . && ctest -R qubit_linearity_engine_parity_gate": "ctest::qubit_linearity_engine_parity_gate",
    "./scripts/run_ad_exactness_gate.sh": "ad_exactness_gate",
    "./scripts/run_dense_tensor_ad_gate.sh": "dense_tensor_ad_gate",
    "BUILD_DIR=build ./scripts/run_tco_tests.sh": "release_action::run_tco_tests",
    "cd build && cmake --build . && ctest -R closure_upvalue_capacity_overflow_gate": "ctest::closure_upvalue_capacity_overflow_gate",
    "python3 scripts/abi_header_inventory.py && cd build && cmake --build . && ctest -R abi_layout_pin_test": "ctest::abi_layout_pin_test",
    "ASAN_OPTIONS=detect_leaks=1 LSAN_OPTIONS= ./scripts/run_sanitizer_fuzz.sh --quick": "sanitizer_fuzz_quick",
    "BUILD_DIR=build ./scripts/run_control_flow_tests.sh": "release_action::run_control_flow_tests",
    "python3 scripts/check_self_verdicts.py --self-test": "self_verdict_gate_self_test",
    "ctest -R v1_3_quoted_datum_kinds_runtime_smoke": "ctest::v1_3_quoted_datum_kinds_runtime_smoke",
    "cd build && cmake --build . && ctest -R python_bindings_capsule_lifetime": "ctest::python_bindings_capsule_lifetime",
    "python3 scripts/check_test_coverage.py": "test_coverage_inventory",
    "ctest --test-dir build --output-on-failure -R '^certified_enclosures_runtime_smoke$'": "certified_enclosures_runtime_smoke",
    "ctest --test-dir build --output-on-failure -R '^certified_enclosures_aot_smoke$'": "certified_enclosures_aot_smoke",
    "python3 tests/toolchain/test_v1_3_release_evidence_recipe.py": "release_evidence_recipe_self_test",
    "ctest --test-dir build --output-on-failure -R '^and_or_operand_kinds_jit$'": "ctest-full::and_or_operand_kinds_jit",
    "ctest --test-dir build --output-on-failure -R '^and_or_operand_kinds_aot$'": "ctest-full::and_or_operand_kinds_aot",
    "ctest --test-dir build --output-on-failure -R '^and_or_operand_kinds_vm$'": "ctest-full::and_or_operand_kinds_vm",
    "ctest --test-dir build --output-on-failure -R '^noreturn_blocks$'": "ctest-full::noreturn_blocks",
    "ctest --test-dir build --output-on-failure -R '^noreturn_position_engine_test$'": "ctest-full::noreturn_position_engine_test",
    "ctest --test-dir build --output-on-failure -R '^(http_protocol_syntax_test|http_hostile_input_(jit|aot|vm)|http_wrapper_hostile_input_(jit|aot))$'": "ctest-group::v14_http_request_grammar",
    "ctest --test-dir build --output-on-failure -R '^(websocket_handshake_test|http_hostile_input_(jit|vm))$'": "ctest-group::v14_websocket_handshake",
    "ctest --test-dir build --output-on-failure -R '^eshkol_server_(request_handling|handle_client)_test$'": "ctest-group::v14_server_request_limits",
    "ctest --test-dir build --output-on-failure -R '^merkle_domain_separation_(jit|aot)$'": "ctest-group::v14_merkle_domain_separation",
}

EXPECTED_CRITERION_COUNTS = {
    "v1.4-connection": 73,
    "v1.3.5-evolve": 37,
    "v1.3.6-evolve": 12,
}


def load_events(trace_dir: Path) -> list[dict]:
    records: list[dict] = []
    for path in sorted(trace_dir.glob("*.jsonl")):
        try:
            lines = path.read_text(encoding="utf-8").splitlines()
        except OSError as exc:
            raise RuntimeError(f"cannot read {path}: {exc}") from exc
        for line_no, line in enumerate(lines, 1):
            if not line.strip():
                continue
            try:
                record = json.loads(line)
            except ValueError as exc:
                raise RuntimeError(f"invalid JSONL at {path}:{line_no}: {exc}") from exc
            if isinstance(record, dict):
                record["_trace_path"] = str(path)
                records.append(record)
    return records


def load_target_criteria(repo_root: Path, target: str) -> list[dict]:
    """Static, build-free part of the verifier: the authored oracle shape.

    Raises SystemExit with the same messages the full verifier always used, so
    release_preflight.py can run exactly this check before any compile step.
    """
    oracle_file = repo_root / ".icc" / "completion-oracles.yaml"
    data = yaml.safe_load(oracle_file.read_text(encoding="utf-8"))
    oracle = next((item for item in data.get("oracles", []) if item.get("name") == target), None)
    if oracle is None:
        raise SystemExit(f"{target} completion oracle is absent")
    tag, current_target = project_identity()
    if target == current_target:
        owners = [item for item in data["oracles"] if item.get("name") == tag or tag in item.get("aliases", [])]
        if owners != [oracle]:
            raise SystemExit(f"{tag} must identify exactly the {current_target} oracle")
    criteria = oracle.get("requires", [])
    expected_count = EXPECTED_CRITERION_COUNTS.get(target)
    if expected_count is None:
        raise SystemExit(f"{target} has no pinned release-evidence criterion count")
    if len(criteria) != expected_count:
        raise SystemExit(f"expected {expected_count} authored criteria for {target}; found {len(criteria)}")
    return criteria


def static_errors(repo_root: Path, target: str) -> list[str]:
    """Every verifier failure that needs no trace, measurement or build."""
    try:
        criteria = load_target_criteria(repo_root, target)
    except SystemExit as exc:
        return [str(exc)]
    errors: list[str] = []
    for index, criterion in enumerate(criteria, 1):
        if "runtime_event" in criterion:
            payload = criterion["runtime_event"]
            if not isinstance(payload, dict) or not payload.get("event_names"):
                errors.append(f"criterion {index}: runtime_event declares no event_names")
        elif "test_evidence" in criterion:
            action = criterion.get("action", "")
            if action not in TEST_ACTIONS:
                errors.append(f"criterion {index}: unmapped test_evidence action: {action}")
        elif "no_stubbed_paths" in criterion:
            continue
        else:
            errors.append(f"criterion {index}: unsupported criterion shape")
    return errors


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo-root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--trace-dir", type=Path)
    parser.add_argument("--target", default=project_identity()[1],
                        help="completion-oracle target to verify")
    parser.add_argument("--static-only", action="store_true",
                        help="check only the build-free oracle shape (no traces needed)")
    args = parser.parse_args()
    if args.static_only:
        errors = static_errors(args.repo_root, args.target)
        for error in errors:
            print(f"release evidence verification (static): FAIL: {error}")
        if not errors:
            print(f"release evidence verification (static): PASS (target={args.target})")
        return 1 if errors else 0
    if args.trace_dir is None:
        parser.error("--trace-dir is required unless --static-only is given")
    criteria = load_target_criteria(args.repo_root, args.target)

    records = load_events(args.trace_dir)
    errors: list[str] = []
    try:
        state = read_json(args.trace_dir / "release-phase-state.json")
        load_measurements(args.trace_dir / "publication", source_snapshot(args.repo_root)["sha"], args.target,
                          state.get("phase_id"), sha256(args.trace_dir / "release-build-cohort.json"))
    except (ContractError, OSError, ValueError) as exc:
        errors.append(f"full release measurements: {exc}")
    checked_runtime = checked_tests = 0
    cohort = [r for r in records if r.get("kind") == "release_build_cohort" and r.get("name") == "release_build_cohort_clean"]
    if len(cohort) != 1 or cohort[0].get("value") != "PASS":
        errors.append("main compiler/runtime fingerprint cohort did not produce exactly one PASS")
    for index, criterion in enumerate(criteria, 1):
        if "runtime_event" in criterion:
            payload = criterion["runtime_event"]
            kinds = payload.get("event_kinds", [])
            names = payload.get("event_names", [])
            values = payload.get("event_values", [])
            for name in names:
                matched = [r for r in records if r.get("kind") in kinds and r.get("name") == name]
                if len(matched) != 1:
                    errors.append(f"criterion {index} {name}: expected one current producer event, found {len(matched)}")
                else:
                    record = matched[0]
                    raw_value = record.get("value")
                    if isinstance(raw_value, dict):
                        inner_status = raw_value.get("status")
                        outer_status = record.get("status")
                        if raw_value.get("passed") is False:
                            errors.append(f"criterion {index} {name}: producer value has passed=False ({raw_value!r})")
                        elif outer_status is not None and outer_status != inner_status:
                            errors.append(
                                f"criterion {index} {name}: top-level status {outer_status!r} disagrees with value.status {inner_status!r}"
                            )
                        elif inner_status not in values:
                            errors.append(f"criterion {index} {name}: producer value is {raw_value!r}, expected one of {values}")
                    elif raw_value not in values:
                        errors.append(f"criterion {index} {name}: producer value is {raw_value!r}, expected one of {values}")
                checked_runtime += 1
        elif "test_evidence" in criterion:
            action = criterion.get("action", "")
            receipt_name = TEST_ACTIONS.get(action)
            if not receipt_name:
                errors.append(f"criterion {index}: unmapped test_evidence action: {action}")
                continue
            matched = [r for r in records if r.get("kind") == "test_result" and r.get("name") == receipt_name]
            passed = len(matched) == 1 and isinstance(matched[0].get("value"), dict) and matched[0]["value"].get("passed") is True
            if not passed:
                errors.append(f"criterion {index} {receipt_name}: expected exactly one passing test_result, found {len(matched)}")
            checked_tests += 1
        elif "no_stubbed_paths" in criterion:
            # ICC evaluates this criterion directly against the bound source.
            continue
        else:
            errors.append(f"criterion {index}: unsupported criterion shape")

    if errors:
        for error in errors:
            print(f"release evidence verification: FAIL: {error}")
        return 1
    print(f"release evidence verification: PASS ({checked_runtime} runtime events, {checked_tests} named test actions, {len(criteria)} criteria, target={args.target})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
