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

ESHKOL_RUN="$PROJECT_DIR/$BUILD_DIR/eshkol-run"

# Fast full suites (each completes in seconds to a few minutes on hosted ARM64).
# Giant suites (features=51, lists=130, stdlib=184, autodiff=63) each link the
# full prebuilt stdlib.o per .esk test (~50-88s/test on hosted ARM64), so they
# run as bounded representative smoke groups below (matching windows-lite),
# while full coverage remains enforced on linux-x64-lite and release-readiness-gate.
TASKS=(
    "suite:run_memory_tests.sh"
    "suite:run_modules_tests.sh"
    "suite:run_bignum_tests.sh"
    "suite:run_rational_tests.sh"
    "suite:run_complex_tests.sh"
    "suite:run_continuation_tests.sh"
    "suite:run_tco_tests.sh"
    "suite:run_json_tests.sh"
    "suite:run_ffi_tests.sh"
    "suite:run_vm_tests.sh"
    "smoke:features"
    "smoke:stdlib"
    "smoke:lists"
    "smoke:autodiff"
)

JOBS="${ESHKOL_ALL_TESTS_JOBS:-2}"
if [ "$JOBS" -lt 1 ]; then
    JOBS=1
fi

TMP_LOG_DIR="$(mktemp -d "${TMPDIR:-/tmp}/eshkol-unix-lite-release.XXXXXX")"
trap 'rm -rf "$TMP_LOG_DIR"' EXIT

echo "========================================="
echo "  Eshkol Unix Lite Release Test Suite"
echo "  Tasks: ${#TASKS[@]} | Parallel jobs: $JOBS"
echo "========================================="

PASSED=0
FAILED=0
FAILED_NAMES=()

run_smoke_group() {
    local group="$1"
    local log="$TMP_LOG_DIR/smoke_${group}.log"
    local workdir="$TMP_LOG_DIR/work_${group}"
    mkdir -p "$workdir"

    local files=()
    case "$group" in
        features)
            files=(
                "tests/features/bitwise_ops_test.esk"
                "tests/features/bytevector_test.esk"
                "tests/features/exception_test.esk"
                "tests/features/r7rs_wave3_test.esk"
                "tests/features/type_predicates_test.esk"
            )
            ;;
        stdlib)
            files=(
                "tests/stdlib/atomic_file_test.esk"
                "tests/stdlib/logging_test.esk"
                "tests/stdlib/metrics_test.esk"
                "tests/stdlib/minimal_test.esk"
                "tests/stdlib/strings_closure_test.esk"
            )
            ;;
        lists)
            files=(
                "tests/lists/basic_operations_test.esk"
                "tests/lists/assoc_test.esk"
                "tests/lists/apply_closure_test.esk"
                "tests/lists/arena_cons_test.esk"
                "tests/lists/advanced_mixed_type_test.esk"
            )
            ;;
        autodiff)
            files=(
                "tests/autodiff/autodiff_edge_test.esk"
                "tests/autodiff/gradient_scalar_test.esk"
                "tests/autodiff/phase3_real_ad_test.esk"
                "tests/autodiff/simple_diff_test.esk"
                "tests/autodiff/validation_01_type_detection.esk"
            )
            ;;
        *)
            echo "Unknown smoke group: $group" >&2
            return 1
            ;;
    esac

    local t0
    t0="$(date +%s)"
    local group_rc=0
    : >"$log"

    local f base exe out_file
    for f in "${files[@]}"; do
        if [ ! -f "$f" ]; then
            echo "MISSING test file: $f" >>"$log"
            group_rc=1
            continue
        fi
        base="$(basename "$f" .esk)"
        exe="$workdir/$base"
        out_file="$workdir/${base}.out"
        echo "--- $f ---" >>"$log"
        if ! "$ESHKOL_RUN" -L "$PROJECT_DIR/$BUILD_DIR" -o "$exe" "$f" >>"$log" 2>&1; then
            echo "COMPILE FAIL: $f" >>"$log"
            group_rc=1
            continue
        fi
        if ! "$exe" >"$out_file" 2>&1; then
            cat "$out_file" >>"$log"
            echo "RUNTIME FAIL: $f" >>"$log"
            group_rc=1
            continue
        fi
        cat "$out_file" >>"$log"
        if grep -E "(^FAIL:|Failed:[[:space:]]+[1-9])" "$out_file" >/dev/null 2>&1; then
            echo "ASSERTION FAIL: $f" >>"$log"
            group_rc=1
            continue
        fi
        rm -f "$exe" "$out_file"
    done

    local dt=$(( $(date +%s) - t0 ))
    if [ "$group_rc" -eq 0 ]; then
        echo "[PASS] smoke:$group (${#files[@]} tests, ${dt}s)"
        return 0
    else
        echo "[FAIL] smoke:$group (exit $group_rc, ${dt}s)"
        tail -n 60 "$log" || true
        return "$group_rc"
    fi
}

run_one_suite() {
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

run_task() {
    local spec="$1"
    local kind="${spec%%:*}"
    local target="${spec#*:}"
    if [ "$kind" = "suite" ]; then
        run_one_suite "$target"
    else
        run_smoke_group "$target"
    fi
}

pids=()
names=()

# Reap any finished worker PID (portable across macOS bash 3.2 and Linux bash 5;
# avoids head-of-line blocking when one suite runs longer than its peers).
reap_any() {
    while [ "${#pids[@]}" -gt 0 ]; do
        local i
        for i in "${!pids[@]}"; do
            if ! kill -0 "${pids[$i]}" 2>/dev/null; then
                local pid="${pids[$i]}"
                local name="${names[$i]}"
                if wait "$pid"; then
                    PASSED=$((PASSED + 1))
                else
                    FAILED=$((FAILED + 1))
                    FAILED_NAMES+=("$name")
                fi
                unset "pids[$i]"
                unset "names[$i]"
                pids=(${pids[@]+"${pids[@]}"})
                names=(${names[@]+"${names[@]}"})
                return 0
            fi
        done
        sleep 1
    done
}

for task in "${TASKS[@]}"; do
    while [ "${#pids[@]}" -ge "$JOBS" ]; do
        reap_any
    done
    run_task "$task" &
    pids+=("$!")
    names+=("$task")
done

while [ "${#pids[@]}" -gt 0 ]; do
    reap_any
done

echo ""
echo "========================================="
echo "  Unix Lite Release Summary"
echo "  Passed: $PASSED / ${#TASKS[@]}"
echo "  Failed: $FAILED"
echo "========================================="

if [ "$FAILED" -ne 0 ]; then
    echo "Failed tasks: ${FAILED_NAMES[*]}" >&2
    exit 1
fi
exit 0
