#!/usr/bin/env bash
# Collect release evidence for the configured project and ask ICC for readiness.
set -euo pipefail

cd "$(dirname "$0")/.."
REPO_ROOT="$(pwd)"
export PYTHONPATH="$REPO_ROOT/scripts${PYTHONPATH:+:$PYTHONPATH}"
identity_args=()
if [ "${RELEASE_TAG+x}" ]; then identity_args+=(--tag "$RELEASE_TAG"); fi
if [ "${RELEASE_TARGET+x}" ]; then identity_args+=(--target "$RELEASE_TARGET"); fi
RELEASE_TARGET="$(python3 scripts/release_target.py ${identity_args+"${identity_args[@]}"})"
export RELEASE_TARGET
. "$REPO_ROOT/scripts/lib/durable_work_root.sh"

PHASE=all
if [ "$#" -eq 2 ] && [ "$1" = "--phase" ]; then
    PHASE="$2"
elif [ "$#" -ne 0 ]; then
    echo "usage: $0 [--phase baseline|coverage|baseline-measurements|measurements|smoke|final-evidence|readiness]" >&2
    exit 2
fi
case "$PHASE" in
    all|baseline|coverage|baseline-measurements|measurements|smoke|final-evidence|readiness) ;;
    *) echo "unknown release readiness phase: $PHASE" >&2; exit 2 ;;
esac

. "$REPO_ROOT/scripts/lib/release_env.sh"
if eshkol_durable_enabled; then
    READINESS_WORK="$(eshkol_durable_prepare_dir v1-3-readiness)" || exit $?
    TRACE_DIR="${TRACE_DIR:-$READINESS_WORK/traces}"
    mkdir -p "$TRACE_DIR"
else
    TRACE_DIR="${TRACE_DIR:-scripts/icc_traces}"
fi
# Evidence paths are absolute before first use (scripts/lib/evidence_paths.sh).
. "$REPO_ROOT/scripts/lib/evidence_paths.sh"
eshkol_evidence_abs_var TRACE_DIR "$REPO_ROOT" || exit $?
ARCH_MODEL="${ARCH_MODEL:-.icc/architecture-model.yaml}"
ARCH_TRACE_GLOB="${ARCH_TRACE_GLOB:-.icc/runtime-traces-oracle-view/*architecture-model-verify-*.jsonl}"
if eshkol_durable_enabled; then
    READINESS_JSON="$(eshkol_durable_file "$READINESS_WORK" readiness.json)" || exit $?
else
    mkdir -p "$REPO_ROOT/.scratch"
    READINESS_JSON="$(mktemp "$REPO_ROOT/.scratch/eshkol-v135-readiness.XXXXXX.json")"
fi
: "${READINESS_JSON:?READINESS_JSON must be set}"
if ! eshkol_durable_enabled; then trap 'rm -f -- "${READINESS_JSON:?}"' EXIT; fi

BUILD_DIR="${BUILD_DIR:-build}"
QUANTUM_BUILD_DIR="${QUANTUM_BUILD_DIR:-build-quantum}"
export BUILD_DIR QUANTUM_BUILD_DIR TRACE_DIR ICC_BIN ICC_REPO
export ICC_TRACE_DIR="$TRACE_DIR" ESHKOL_TRACE_DIR="$TRACE_DIR"
export ESH0103_TRACE_DIR="$TRACE_DIR"

PHASE_ID="${ESHKOL_RELEASE_PHASE_ID:-}"
if [ -z "$PHASE_ID" ] && [ -n "${GITHUB_RUN_ID:-}" ]; then
    PHASE_ID="${GITHUB_RUN_ID}-${GITHUB_RUN_ATTEMPT:-1}"
fi
if [ -z "$PHASE_ID" ] && [ "$PHASE" = "all" ]; then
    PHASE_ID="$(python3 -c 'import uuid; print(uuid.uuid4().hex)')"
fi
if [ -z "$PHASE_ID" ]; then
    echo "split readiness phases require ESHKOL_RELEASE_PHASE_ID" >&2
    exit 2
fi
export ESHKOL_RELEASE_PHASE_ID="$PHASE_ID"
PUBLICATION_BUNDLE="$TRACE_DIR/publication"
PHASE_STATE="$TRACE_DIR/release-phase-state.json"
COHORT_MANIFEST="$TRACE_DIR/release-build-cohort.json"

start_cohort() {
    mkdir -p "$TRACE_DIR"
    # Preserve a previous run outside ICC's active trace root. It cannot
    # provide PASS evidence for this release attempt.
    TRACE_ARCHIVE_ROOT="${ESHKOL_RELEASE_TRACE_ARCHIVE_ROOT:-$REPO_ROOT/.scratch/release-readiness-history}"
    python3 scripts/archive_release_trace_cohort.py --trace-dir "$TRACE_DIR" --archive-root "$TRACE_ARCHIVE_ROOT"
    python3 scripts/check_release_build_cohort.py capture --build-dir "$BUILD_DIR" --manifest "$COHORT_MANIFEST" --trace "$TRACE_DIR/release-build-cohort.jsonl"
    python3 scripts/release_phase_state.py begin --repo-root "$REPO_ROOT" --state "$PHASE_STATE" --phase-id "$PHASE_ID"
}

check_cohort() {
    python3 scripts/check_release_build_cohort.py check --build-dir "$BUILD_DIR" --manifest "$COHORT_MANIFEST" --trace "$TRACE_DIR/release-build-cohort.jsonl"
}

require_phase() {
    python3 scripts/release_phase_state.py require --repo-root "$REPO_ROOT" --state "$PHASE_STATE" --phase-id "$PHASE_ID" --phase "$1"
    check_cohort
    validate_measurements
}

mark_phase() {
    python3 scripts/release_phase_state.py mark --repo-root "$REPO_ROOT" --state "$PHASE_STATE" --phase-id "$PHASE_ID" --phase "$1"
}

run_full_measurements() {
    # One canonical, unfiltered CTest and full serialized-bytecode VM producer block.
    mkdir "$PUBLICATION_BUNDLE"
    cp "$COHORT_MANIFEST" "$PUBLICATION_BUNDLE/build-cohort.json"
    RELEASE_MEASUREMENT_DIR="$PUBLICATION_BUNDLE/ctest" scripts/run_ctest_gate.sh
    mkdir "$PUBLICATION_BUNDLE/vm"
    python3 scripts/release_publication_contract.py source --workspace "$REPO_ROOT" --output "$PUBLICATION_BUNDLE/vm/source-start.json"
    set +e
    scripts/run_vm_parity.sh > "$PUBLICATION_BUNDLE/vm/raw.log" 2>&1
    parity_rc=$?
    set -e
    cat "$PUBLICATION_BUNDLE/vm/raw.log"
    cp "$TRACE_DIR/vm_parity.jsonl" "$PUBLICATION_BUNDLE/vm/trace.jsonl"
    printf '{"exit_code":%s}\n' "$parity_rc" > "$PUBLICATION_BUNDLE/vm/exit.json"
    python3 scripts/release_publication_contract.py measure --root "$PUBLICATION_BUNDLE/vm" \
        --producer run_vm_parity --workspace "$REPO_ROOT" --start "$PUBLICATION_BUNDLE/vm/source-start.json" \
        --cohort "$COHORT_MANIFEST" --phase-id "$PHASE_ID" --target "$RELEASE_TARGET" --exit-code "$parity_rc"
    [ "$parity_rc" -eq 0 ] || return "$parity_rc"
    python3 - "$PUBLICATION_BUNDLE" <<'PYMANIFEST'
import hashlib, json, sys
from pathlib import Path
root = Path(sys.argv[1])
receipts = ["ctest/measurement.json", "vm/measurement.json"]
(root / "manifest.json").write_text(json.dumps({"schema": "eshkol.release-measurements.v1", "receipts": receipts,
    "receipt_sha256": {name: hashlib.sha256((root / name).read_bytes()).hexdigest() for name in receipts}}, sort_keys=True, indent=2) + "\n")
PYMANIFEST
    validate_measurements
}

run_baseline_coverage_phase() {
    # Coverage runs the complete suite once and records its prerequisite result.
    scripts/run_language_coverage.sh
    python3 - "$TRACE_DIR/language_surface_coverage_prereq.jsonl" <<'PY'
import json, sys
found = []
with open(sys.argv[1], encoding="utf-8") as handle:
    for line in handle:
        try:
            event = json.loads(line)
        except ValueError:
            continue
        if event.get("kind") == "language_coverage_prereq" and event.get("name") == "core_suite":
            found.append(event)
if len(found) != 1 or found[0].get("value") != "PASS":
    raise SystemExit("run_all_tests.sh prerequisite did not produce exactly one PASS")
PY
    . scripts/lib/harness_outcome.sh
    eshkol_outcome_emit_test_result "$TRACE_DIR/release_test_actions.jsonl" release_action::run_tco_tests PASS "run_all_tests.sh completed all suites including run_tco_tests.sh"
    eshkol_outcome_emit_test_result "$TRACE_DIR/release_test_actions.jsonl" release_action::run_control_flow_tests PASS "run_all_tests.sh completed all suites including run_control_flow_tests.sh"
    check_cohort
    python3 scripts/check_release_phase_receipts.py coverage --trace-dir "$TRACE_DIR"
    mark_phase coverage
}

run_baseline_measurements_phase() {
    # Coverage-only state is not a baseline verdict. Validate it against this
    # source/run and unchanged binaries before creating the measurement bundle.
    python3 scripts/release_phase_state.py require --repo-root "$REPO_ROOT" --state "$PHASE_STATE" --phase-id "$PHASE_ID" --phase coverage
    check_cohort
    python3 scripts/check_release_phase_receipts.py coverage --trace-dir "$TRACE_DIR"
    run_full_measurements
    python3 scripts/check_release_phase_receipts.py baseline --trace-dir "$TRACE_DIR"
    mark_phase baseline
}

run_baseline_phase() {
    run_baseline_coverage_phase
    run_baseline_measurements_phase
}

validate_measurements() {
    python3 scripts/release_publication_contract.py measurements --root "$PUBLICATION_BUNDLE" \
        --sha "$(git rev-parse HEAD)" --target "$RELEASE_TARGET" --phase-id "$PHASE_ID" --cohort "$COHORT_MANIFEST"
}

run_smoke_phase() {
    export ESHKOL_LANGUAGE_COVERAGE_ALREADY_RUN=1
    BUILD_DIR="$BUILD_DIR" TRACE_DIR="$TRACE_DIR" scripts/run_mono_equiv_ad_taylor_gate.sh
    python3 scripts/run_eskm_model_fuzz.py --smoke --self-test --probe "${ESKM_FUZZ_BUILD_DIR:-build-fuzz}/tests/fuzz/eskm_model_fuzz_probe" --trace-file "$TRACE_DIR/eskm_model_fuzz.jsonl"
    scripts/run_icc_smoke.sh
    python3 scripts/check_release_phase_receipts.py smoke --trace-dir "$TRACE_DIR"
    mark_phase smoke
}

run_final_evidence_phase() {
    # Doc-claims grading queries the ICC index; refresh it before that producer.
    "$ICC_BIN" reindex --repo "$ICC_REPO" --full
    scripts/run_v1_3_release_producers.sh
    # CTest and smoke already contributed their events in the preceding phases.
    # Each gate script owns its own isolated build/test-work/<gate> directory and
    # its own $TRACE_DIR/<gate>.jsonl file, so they can safely run in a bounded
    # parallel pool (heaviest first) when ESHKOL_PRODUCER_JOBS > 1.
    # Baseline ctest_gate + cohort verification already ran and passed on this
    # exact build and git HEAD; domain gates may verify their CTest subsets
    # fail-closed against ctest_gate.jsonl so parallel producers never race on
    # shared build/*_aot output paths.
    export ESHKOL_REUSE_CTEST_RECEIPT=1
    producer_jobs="${ESHKOL_PRODUCER_JOBS:-1}"
    producer_log_dir="${ESHKOL_DURABLE_WORK_ROOT:-$REPO_ROOT/.scratch/v1-3-readiness}/producer-logs"
    mkdir -p "$producer_log_dir"
    failed_producers=()
    active_pids=()
    active_names=()
    reap_producer() {
        local idx pid name rc=0
        while true; do
            for idx in "${!active_pids[@]}"; do
                pid="${active_pids[$idx]}"
                if ! kill -0 "$pid" 2>/dev/null; then
                    name="${active_names[$idx]}"
                    wait "$pid" || rc=$?
                    if [ "$rc" -ne 0 ]; then
                        echo "ERROR: producer gate '$name' failed (exit $rc); tail of $producer_log_dir/$name.log:" >&2
                        tail -n 60 "$producer_log_dir/$name.log" >&2 || true
                        failed_producers+=("$name")
                    else
                        echo "PASS: producer gate '$name'"
                    fi
                    unset 'active_pids[idx]' 'active_names[idx]'
                    active_pids=(${active_pids[@]+"${active_pids[@]}"})
                    active_names=(${active_names[@]+"${active_names[@]}"})
                    return 0
                fi
            done
            sleep 1
        done
    }
    launch_producer() {
        local name="$1" script="$2"
        if [ "$producer_jobs" -le 1 ]; then
            if ! bash "$script"; then
                failed_producers+=("$name")
            fi
            return 0
        fi
        while [ "${#active_pids[@]}" -ge "$producer_jobs" ]; do
            reap_producer
        done
        local log="$producer_log_dir/$name.log"
        echo "START: producer gate '$name' (log: $log)"
        bash "$script" >"$log" 2>&1 &
        active_pids+=("$!")
        active_names+=("$name")
    }
    for producer in ad_exact_taylor ad_exact_coefficients ad_numerics symbolic_fields \
        sympy_exact_ad_oracle ad_nested signed_curvature v14_connection sblc sheaf \
        topos ring transcript simplicial effective category monoidal groebner theory \
        capability_policy manifold_atlas; do
        launch_producer "$producer" "scripts/run_${producer}_gate.sh"
    done
    launch_producer "nlab_conformance" "scripts/run_nlab_conformance.sh"
    while [ "${#active_pids[@]}" -gt 0 ]; do
        reap_producer
    done
    if [ "${#failed_producers[@]}" -gt 0 ]; then
        echo "ERROR: final-evidence producers failed: ${failed_producers[*]}" >&2
        return 1
    fi
    python3 scripts/check_release_build_cohort.py verify --build-dir "$BUILD_DIR" --manifest "$COHORT_MANIFEST" --trace "$TRACE_DIR/release-build-cohort.jsonl"
    python3 scripts/verify_v1_3_release_evidence.py --target "$RELEASE_TARGET" --trace-dir "$TRACE_DIR"
    "$ICC_BIN" architecture-verify --repo "$ICC_REPO" --model "$ARCH_MODEL" --trace-dir "$TRACE_DIR" --emit-trace --format markdown
    mark_phase final-evidence
    cp "$PHASE_STATE" "$PUBLICATION_BUNDLE/phase-state.json"
    python3 - "$PUBLICATION_BUNDLE" <<'PYSTATE'
import hashlib, json, sys
from pathlib import Path
root = Path(sys.argv[1])
manifest = json.loads((root / "manifest.json").read_text())
manifest["phase_state_sha256"] = hashlib.sha256((root / "phase-state.json").read_bytes()).hexdigest()
(root / "manifest.json").write_text(json.dumps(manifest, sort_keys=True, indent=2) + "\n")
PYSTATE
}

run_readiness_phase() {
    validate_measurements
    python3 scripts/verify_v1_3_release_evidence.py --target "$RELEASE_TARGET" --trace-dir "$TRACE_DIR"
    "$ICC_BIN" readiness --repo "$ICC_REPO" --target "$RELEASE_TARGET" --trace-dir "$TRACE_DIR" --trace-latest "$ARCH_TRACE_GLOB" --format json > "${READINESS_JSON:?}"
    "$ICC_BIN" readiness --repo "$ICC_REPO" --target "$RELEASE_TARGET" --trace-dir "$TRACE_DIR" --trace-latest "$ARCH_TRACE_GLOB" --format markdown

    python3 - "$READINESS_JSON" "$RELEASE_TARGET" <<'PYVERDICT'
import json, sys
from release_readiness_guard import check_verdict
with open(sys.argv[1], encoding="utf-8") as verdict:
    check_verdict(json.load(verdict), sys.argv[2])
PYVERDICT
}

case "$PHASE" in
    all)
        start_cohort
        run_baseline_phase
        run_smoke_phase
        run_final_evidence_phase
        run_readiness_phase
        ;;
    baseline)
        start_cohort
        run_baseline_phase
        ;;
    coverage)
        start_cohort
        run_baseline_coverage_phase
        ;;
    baseline-measurements)
        run_baseline_measurements_phase
        ;;
    measurements)
        start_cohort
        run_full_measurements
        check_cohort
        ;;
    smoke)
        require_phase baseline
        python3 scripts/check_release_phase_receipts.py baseline --trace-dir "$TRACE_DIR"
        run_smoke_phase
        ;;
    final-evidence)
        require_phase smoke
        python3 scripts/check_release_phase_receipts.py baseline --trace-dir "$TRACE_DIR"
        python3 scripts/check_release_phase_receipts.py smoke --trace-dir "$TRACE_DIR"
        run_final_evidence_phase
        ;;
    readiness)
        require_phase final-evidence
        python3 scripts/verify_v1_3_release_evidence.py --target "$RELEASE_TARGET" --trace-dir "$TRACE_DIR"
        run_readiness_phase
        ;;
esac
