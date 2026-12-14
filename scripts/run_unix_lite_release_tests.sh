#!/usr/bin/env bash
# Cross-platform Unix lite release verification suite for hosted ARM64 / Intel-macOS
# runners (mirrors Windows's `-Mode windows-lite` budget so hosted jobs stay well
# under GitHub Actions' 6-hour hard timeout while linux-x64-lite runs the full
# 46-suite run_all_tests.sh and release-readiness-gate runs full CTest + VM parity).

set -uo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(dirname "$SCRIPT_DIR")"
cd "$PROJECT_DIR"

BUILD_DIR="${BUILD_DIR:-build}"
export BUILD_DIR

if [ ! -x "$BUILD_DIR/eshkol-run" ]; then
    echo "ERROR: $BUILD_DIR/eshkol-run not found or not executable" >&2
    exit 1
fi

SUITES=(
    "run_features_tests.sh"
    "run_stdlib_tests.sh"
    "run_list_tests.sh"
    "run_memory_tests.sh"
    "run_modules_tests.sh"
    "run_autodiff_tests.sh"
    "run_bignum_tests.sh"
    "run_rational_tests.sh"
    "run_complex_tests.sh"
    "run_continuation_tests.sh"
    "run_tco_tests.sh"
    "run_json_tests.sh"
    "run_ffi_tests.sh"
    "run_vm_tests.sh"
)

JOBS="${ESHKOL_ALL_TESTS_JOBS:-2}"
if [ "$JOBS" -lt 1 ]; then
    JOBS=1
fi

TMP_LOG_DIR="$(mktemp -d "${TMPDIR:-/tmp}/eshkol-unix-lite-release.XXXXXX")"
trap 'rm -rf "$TMP_LOG_DIR"' EXIT

echo "========================================="
echo "  Eshkol Unix Lite Release Test Suite"
echo "  Suites: ${#SUITES[@]} | Parallel jobs: $JOBS"
echo "========================================="

PASSED=0
FAILED=0
FAILED_NAMES=()

run_one() {
    local suite="$1"
    local log="$TMP_LOG_DIR/$suite.log"
    local t0
    t0="$(date +%s)"
    if "$SCRIPT_DIR/$suite" >"$log" 2>&1; then
        local dt=$(( $(date +%s) - t0 ))
        echo "[PASS] $suite (${dt}s)"
        return 0
    else
        local rc=$?
        local dt=$(( $(date +%s) - t0 ))
        echo "[FAIL] $suite (exit $rc, ${dt}s)"
        tail -n 60 "$log" || true
        return "$rc"
    fi
}

pids=()
names=()
for suite in "${SUITES[@]}"; do
    while [ "${#pids[@]}" -ge "$JOBS" ]; do
        pid="${pids[0]}"
        name="${names[0]}"
        pids=("${pids[@]:1}")
        names=("${names[@]:1}")
        if wait "$pid"; then
            PASSED=$((PASSED + 1))
        else
            FAILED=$((FAILED + 1))
            FAILED_NAMES+=("$name")
        fi
    done
    run_one "$suite" &
    pids+=("$!")
    names+=("$suite")
done

for idx in "${!pids[@]}"; do
    if wait "${pids[$idx]}"; then
        PASSED=$((PASSED + 1))
    else
        FAILED=$((FAILED + 1))
        FAILED_NAMES+=("${names[$idx]}")
    fi
done

echo ""
echo "========================================="
echo "  Unix Lite Release Summary"
echo "  Passed: $PASSED / ${#SUITES[@]}"
echo "  Failed: $FAILED"
echo "========================================="

if [ "$FAILED" -ne 0 ]; then
    echo "Failed suites: ${FAILED_NAMES[*]}" >&2
    exit 1
fi
exit 0
