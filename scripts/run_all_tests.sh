#!/usr/bin/env bash

# Eshkol Complete Test Suite
# Runs all test suites and reports aggregate results
# Shows all individual failing tests at the bottom

# DO NOT use set -e — we need to continue after suite failures

# Colors for output
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
BOLD='\033[1m'
NC='\033[0m' # No Color

# Get script directory
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(dirname "$SCRIPT_DIR")"

# Change to project directory
cd "$PROJECT_DIR"

# Per-run, per-repo-root isolation. This aggregator owns its own EXIT trap, so
# it opts out of the helper's and calls the cleanup from its own.
ESHKOL_TEST_ISOLATION_NO_TRAP=1
# Sourcing must be checked *before* the fact: bash 3.2 (macOS) exits the
# shell when `source` cannot find its file, so a trailing `|| {...}` never
# runs there. A suite with no prelude has no failure detection and no
# scratch isolation, and must refuse to run rather than report a PASS.
ESHKOL_TEST_LIB="$SCRIPT_DIR/lib/test_isolation.sh"
if [ ! -r "$ESHKOL_TEST_LIB" ]; then
    echo "FATAL: cannot read $ESHKOL_TEST_LIB" >&2
    echo "       (the shared test isolation and failure-detection prelude)." >&2
    echo "       Refusing to run: without it this suite would report a" >&2
    echo "       meaningless PASS." >&2
    exit 2
fi
source "$ESHKOL_TEST_LIB"
eshkol_test_isolation_init "all"
# shellcheck source=lib/test_failure_attribution.sh
. "$SCRIPT_DIR/lib/test_failure_attribution.sh"

# Counters
SUITES_PASS=0
SUITES_FAIL=0
SUITES_SKIP=0
TOTAL_TESTS_PASS=0
TOTAL_TESTS_FAIL=0

# Results arrays
declare -a PASSED_SUITES
declare -a FAILED_SUITES
declare -a SKIPPED_SUITES
declare -a ALL_FAILURES  # "suite: test_name (reason)" entries

ACTIVE_SUITE_PIDS=()
ACTIVE_SUITE_DONE=()
_ALL_TESTS_CLEANUP_DONE=0

terminate_pid_tree() {
    local sig="$1"
    local root_pid="$2"
    local child
    if command -v pgrep >/dev/null 2>&1; then
        for child in $(pgrep -P "$root_pid" 2>/dev/null || true); do
            [ -n "$child" ] && [ "$child" != "$root_pid" ] || continue
            terminate_pid_tree "$sig" "$child"
        done
    fi
    pkill "-$sig" -P "$root_pid" 2>/dev/null || true
    kill "-$sig" "$root_pid" 2>/dev/null || true
}

terminate_worker_pids() {
    local pid
    if [ "$#" -eq 0 ]; then
        return 0
    fi
    for pid in "$@"; do
        [ -n "$pid" ] || continue
        terminate_pid_tree TERM "$pid"
    done
    sleep 0.2 2>/dev/null || sleep 1
    for pid in "$@"; do
        [ -n "$pid" ] || continue
        terminate_pid_tree KILL "$pid"
    done
    for pid in "$@"; do
        [ -n "$pid" ] || continue
        wait "$pid" 2>/dev/null || true
    done
}

cleanup_tests_tmpdir() {
    local rc="${1:-$?}"
    if [ "${_ALL_TESTS_CLEANUP_DONE:-0}" -ne 0 ]; then
        return "$rc"
    fi
    _ALL_TESTS_CLEANUP_DONE=1
    if [ "${#ACTIVE_SUITE_PIDS[@]}" -gt 0 ]; then
        terminate_worker_pids "${ACTIVE_SUITE_PIDS[@]}"
        ACTIVE_SUITE_PIDS=()
        ACTIVE_SUITE_DONE=()
    fi
    # TMPDIR_TESTS lives inside this run's private scratch directory, which the
    # shared helper owns and removes; nothing here reaches outside it.
    eshkol_test_isolation_cleanup
    return "$rc"
}

on_all_tests_int() {
    trap - INT TERM
    cleanup_tests_tmpdir 130
    exit 130
}

on_all_tests_term() {
    trap - INT TERM
    cleanup_tests_tmpdir 143
    exit 143
}

require_regular_executable() {
    local label="$1"
    local path="$2"

    if [ -L "$path" ] || ! test -f "$path" || ! test -s "$path" || ! test -x "$path"; then
        echo -e "${RED}Error: $label missing, empty, symlinked, or not executable: $path${NC}"
        exit 1
    fi
}

validate_suite_script() {
    local path="$1"

    if ! test -e "$path"; then
        return 1
    fi

    if [ -L "$path" ] || ! test -f "$path" || ! test -s "$path"; then
        echo -e "${RED}Error: suite script missing, empty, symlinked, or not a regular file: $path${NC}"
        return 2
    fi

    return 0
}

run_suite_script() {
    local path="$1"
    local status

    validate_suite_script "$path"
    status=$?
    if [ "$status" -ne 0 ]; then
        return 126
    fi

    bash "$path"
}

# Temp directory for captured output — inside this run's scratch dir, so two
# aggregators (two worktrees, or CI beside a local run) cannot read each other's
# suite logs.
TMPDIR_TESTS="$ESHKOL_TEST_TMPDIR/suite-logs"
mkdir -p "$TMPDIR_TESTS"
trap cleanup_tests_tmpdir EXIT
trap on_all_tests_int INT
trap on_all_tests_term TERM

# Test scripts to run (in order)
TEST_SCRIPTS=(
    "run_features_tests.sh"
    "run_stdlib_tests.sh"
    "run_list_tests.sh"
    "run_memory_tests.sh"
    "run_modules_tests.sh"
    "run_types_tests.sh"
    "run_typesystem_tests.sh"
    "run_autodiff_tests.sh"
    "run_qllm_oracle_tests.sh"
    "run_manifold_tests.sh"
    "run_ml_tests.sh"
    "run_neural_tests.sh"
    "run_json_tests.sh"
    "run_system_tests.sh"
    "run_complex_tests.sh"
    "run_cpp_type_tests.sh"
    "run_vm_tests.sh"
    "run_vm_surface_tests.sh"
    "run_r7rs_tests.sh"
    "run_surface_extension_tests.sh"
    "run_parser_tests.sh"
    "run_control_flow_tests.sh"
    "run_continuation_tests.sh"
    "run_logic_tests.sh"
    "run_bignum_tests.sh"
    "run_rational_tests.sh"
    "run_parallel_tests.sh"
    "run_signal_tests.sh"
    "run_optimization_tests.sh"
    "run_examples_tests.sh"
    "run_xla_tests.sh"
    "run_gpu_tests.sh"
    "run_error_handling_tests.sh"
    "run_macros_tests.sh"
    "run_repl_tests.sh"
    "run_web_tests.sh"
    "run_tco_tests.sh"
    "run_io_tests.sh"
    "run_ffi_tests.sh"
    "run_benchmark_tests.sh"
    "run_migration_tests.sh"
    "run_codegen_tests.sh"
    "run_codegen_optlevel_tests.sh"
    "run_numeric_tests.sh"
    "test_run_sicp_smoke_gate.sh"
    "run_v1_2_edge_cases_tests.sh"
)

echo ""
echo -e "${BLUE}=========================================${NC}"
echo -e "${BLUE}   Eshkol Complete Test Suite${NC}"
echo -e "${BLUE}=========================================${NC}"
echo ""

# Honour $BUILD_DIR (CI passes it via the matrix); fall back to "build" for plain local runs.
BUILD_DIR="${BUILD_DIR:-build}"

# Ensure build directory exists
if [ ! -d "$BUILD_DIR" ]; then
    echo -e "${RED}Error: build directory not found. Run cmake first.${NC}"
    exit 1
fi

# Check if compiler exists
require_regular_executable "eshkol-run" "$BUILD_DIR/eshkol-run"

# Pin the compiler for the duration of the run.
#
# This aggregator runs for tens of minutes and delegates to sub-suites whose
# BUILD_DIR contract is repository-relative (`./$BUILD_DIR/eshkol-run`), so we
# cannot redirect them at a private copy without changing that interface. What
# we can do is refuse to report results gathered across a rebuild: a run that
# straddled two relinks once reported "93% pass, 6 failures including SEGFAULT
# in examples/autodiff.esk" — every one of which passes on a stable build. The
# crash was the harness inventing a failure, and a harness that can do that
# cannot certify anything. Fingerprint the relinkable artifacts now, re-check
# at the end, and if they moved, say so instead of printing a verdict.
eshkol_test_toolchain_snapshot "$BUILD_DIR"

# Bounded parallel execution across TEST_SCRIPTS (default 1 = serial).
ALL_TESTS_JOBS="${ESHKOL_ALL_TESTS_JOBS:-1}"
case "$ALL_TESTS_JOBS" in
    ''|*[!0-9]*)
        echo -e "${RED}Error: ESHKOL_ALL_TESTS_JOBS must be a positive integer (got '$ALL_TESTS_JOBS')${NC}" >&2
        exit 2
        ;;
esac
if [ "$ALL_TESTS_JOBS" -lt 1 ]; then
    echo -e "${RED}Error: ESHKOL_ALL_TESTS_JOBS must be >= 1 (got '$ALL_TESTS_JOBS')${NC}" >&2
    exit 2
fi

if [ "$ALL_TESTS_JOBS" -gt 1 ]; then
    echo "Running all test suites (parallel jobs: $ALL_TESTS_JOBS)..."
else
    echo "Running all test suites..."
fi
echo ""

# Extract individual test failures from captured suite output
extract_failures() {
    local suite_name="$1"
    local output_file="$2"

    # Strip ANSI escape codes once into a clean temp file
    local clean_file="$TMPDIR_TESTS/${suite_name}_clean.log"
    sed 's/\x1b\[[0-9;]*m//g' "$output_file" > "$clean_file"

    # Only records with an explicit test name are added to ALL_FAILURES.
    # The helper permits the one safe split-line crash form; ordinary bare
    # FAIL lines cannot inherit a stale filename from an earlier PASS.
    local failure_record record_suite record_test record_type
    while IFS="$(printf '\t')" read -r record_suite record_test record_type; do
        [ -n "$record_test" ] || continue
        failure_record="$record_suite: $record_test ($record_type)"
        ALL_FAILURES+=("$failure_record")
    done < <(eshkol_extract_failure_records "$suite_name" "$clean_file")

    # Count passes and fails from suite summary lines.
    # Handles:
    #   "Passed: N"
    #   "Working: N"
    #   "Failed: N"
    #   "Results: N passed, M failed"
    local suite_passed=$(grep -oE '(Passed|Working):[[:space:]]+[0-9]+' "$clean_file" | tail -1 | grep -oE '[0-9]+' || echo 0)
    local suite_failed=$(grep -oE 'Failed:[[:space:]]+[0-9]+' "$clean_file" | tail -1 | grep -oE '[0-9]+' || echo 0)
    if [ -z "$suite_passed" ]; then suite_passed=0; fi
    if [ -z "$suite_failed" ]; then suite_failed=0; fi

    if [ "$suite_passed" -eq 0 ]; then
        local results_passed=$(grep -oE 'Results:[[:space:]]+[0-9]+[[:space:]]+passed' "$clean_file" | tail -1 | grep -oE '[0-9]+' || echo 0)
        if [ -n "$results_passed" ]; then
            suite_passed=$results_passed
        fi
    fi

    if [ "$suite_failed" -eq 0 ]; then
        local results_failed=$(grep -oE 'Results:[[:space:]]+[0-9]+[[:space:]]+passed,[[:space:]]+[0-9]+[[:space:]]+failed' "$clean_file" | tail -1 | sed -E 's/.*passed,[[:space:]]+([0-9]+)[[:space:]]+failed.*/\1/' || echo 0)
        if [ -n "$results_failed" ]; then
            suite_failed=$results_failed
        fi
    fi

    TOTAL_TESTS_PASS=$(( TOTAL_TESTS_PASS + suite_passed ))
    TOTAL_TESTS_FAIL=$(( TOTAL_TESTS_FAIL + suite_failed ))
}

record_suite_result() {
    local suite_name="$1"
    local output_file="$2"
    local suite_exit="$3"

    # Absence of output is not a pass. Every suite prints a banner, so an empty
    # log means the script died before it produced any evidence — and a suite
    # that reported nothing must not be scored as one that reported success.
    if [ "$suite_exit" -eq 0 ] && eshkol_test_output_is_silent "$output_file"; then
        echo -e "${RED}>>> $suite_name: FAILED (exited 0 but produced no output)${NC}"
        FAILED_SUITES+=("$suite_name")
        ALL_FAILURES+=("$suite_name: <no output> (SILENT SUITE)")
        ((SUITES_FAIL++)) || true
        echo ""
        return 0
    fi

    if [ "$suite_exit" -eq 0 ]; then
        echo -e "${GREEN}>>> $suite_name: PASSED${NC}"
        PASSED_SUITES+=("$suite_name")
        ((SUITES_PASS++)) || true
    else
        echo -e "${RED}>>> $suite_name: FAILED${NC}"
        FAILED_SUITES+=("$suite_name")
        ((SUITES_FAIL++)) || true
    fi

    # Always extract — captures individual test results and counts for ALL suites
    extract_failures "$suite_name" "$output_file"
    echo ""
}

# Portable bounded worker pool (compatible with macOS Bash 3.2 and Linux Bash 5;
# does not depend on `wait -n`).
wait_for_suite_slot() {
    local max_jobs="$1"
    local jobs_file="$TMPDIR_TESTS/.active-jobs"
    local i pid done_file running_pids rc
    local -a next_pids next_done

    while [ "${#ACTIVE_SUITE_PIDS[@]}" -ge "$max_jobs" ]; do
        jobs >/dev/null 2>&1 || true
        jobs -pr > "$jobs_file" 2>/dev/null || true
        if [ -f "$jobs_file" ]; then
            running_pids=" $(tr '\n' ' ' < "$jobs_file" 2>/dev/null || true) "
        else
            running_pids=" "
        fi
        next_pids=()
        next_done=()
        i=0
        while [ "$i" -lt "${#ACTIVE_SUITE_PIDS[@]}" ]; do
            pid="${ACTIVE_SUITE_PIDS[$i]}"
            done_file="${ACTIVE_SUITE_DONE[$i]}"
            if [ -f "$done_file" ]; then
                wait "$pid" 2>/dev/null || true
            else
                case "$running_pids" in
                    *" $pid "*)
                        next_pids+=("$pid")
                        next_done+=("$done_file")
                        ;;
                    *)
                        rc=0
                        wait "$pid" 2>/dev/null || rc=$?
                        if [ ! -f "$done_file" ]; then
                            printf '%s\n' "$rc" > "$done_file"
                        fi
                        ;;
                esac
            fi
            i=$((i + 1))
        done
        if [ "${#next_pids[@]}" -eq 0 ]; then
            ACTIVE_SUITE_PIDS=()
            ACTIVE_SUITE_DONE=()
        else
            ACTIVE_SUITE_PIDS=("${next_pids[@]}")
            ACTIVE_SUITE_DONE=("${next_done[@]}")
        fi
        if [ "${#ACTIVE_SUITE_PIDS[@]}" -ge "$max_jobs" ]; then
            sleep 0.1 2>/dev/null || sleep 1
        fi
    done
}

wait_all_suite_workers() {
    local i=0 pid done_file rc
    while [ "$i" -lt "${#ACTIVE_SUITE_PIDS[@]}" ]; do
        pid="${ACTIVE_SUITE_PIDS[$i]}"
        done_file="${ACTIVE_SUITE_DONE[$i]}"
        rc=0
        wait "$pid" 2>/dev/null || rc=$?
        if [ ! -f "$done_file" ]; then
            printf '%s\n' "$rc" > "$done_file"
        fi
        i=$((i + 1))
    done
    ACTIVE_SUITE_PIDS=()
    ACTIVE_SUITE_DONE=()
}

if [ "$ALL_TESTS_JOBS" -le 1 ]; then
    # Serial mode (default)
    for script in "${TEST_SCRIPTS[@]}"; do
        script_path="$SCRIPT_DIR/$script"
        suite_name="${script%.sh}"
        suite_name="${suite_name#run_}"
        suite_name="${suite_name%_tests}"

        validate_suite_script "$script_path"
        suite_script_status=$?
        if [ "$suite_script_status" -eq 1 ]; then
            echo -e "${YELLOW}-- Skipping $script (not found)${NC}"
            SKIPPED_SUITES+=("$suite_name")
            ((SUITES_SKIP++)) || true
            continue
        fi
        if [ "$suite_script_status" -ne 0 ]; then
            FAILED_SUITES+=("$suite_name")
            ((SUITES_FAIL++)) || true
            continue
        fi

        echo -e "${BLUE}─────────────────────────────────────────${NC}"
        echo -e "${BLUE}Running: $suite_name tests${NC}"
        echo -e "${BLUE}─────────────────────────────────────────${NC}"

        # Capture output while still displaying it
        output_file="$TMPDIR_TESTS/${suite_name}.log"
        run_suite_script "$script_path" 2>&1 | tee "$output_file"
        suite_exit=${PIPESTATUS[0]}

        record_suite_result "$suite_name" "$output_file" "$suite_exit"
    done
else
    # Parallel mode: run valid suites in a bounded worker pool, then replay and
    # aggregate in the exact original TEST_SCRIPTS order.
    for script in "${TEST_SCRIPTS[@]}"; do
        script_path="$SCRIPT_DIR/$script"
        suite_name="${script%.sh}"
        suite_name="${suite_name#run_}"
        suite_name="${suite_name%_tests}"

        validate_suite_script "$script_path" >/dev/null 2>&1
        if [ "$?" -ne 0 ]; then
            continue
        fi

        output_file="$TMPDIR_TESTS/${suite_name}.log"
        rc_file="$TMPDIR_TESTS/${suite_name}.rc"
        wait_for_suite_slot "$ALL_TESTS_JOBS"
        (
            run_suite_script "$script_path" >"$output_file" 2>&1
            worker_rc=$?
            printf '%s\n' "$worker_rc" > "${rc_file}.tmp" && mv "${rc_file}.tmp" "$rc_file" || exit 1
            exit 0
        ) &
        ACTIVE_SUITE_PIDS+=("$!")
        ACTIVE_SUITE_DONE+=("$rc_file")
    done
    wait_all_suite_workers

    for script in "${TEST_SCRIPTS[@]}"; do
        script_path="$SCRIPT_DIR/$script"
        suite_name="${script%.sh}"
        suite_name="${suite_name#run_}"
        suite_name="${suite_name%_tests}"

        validate_suite_script "$script_path"
        suite_script_status=$?
        if [ "$suite_script_status" -eq 1 ]; then
            echo -e "${YELLOW}-- Skipping $script (not found)${NC}"
            SKIPPED_SUITES+=("$suite_name")
            ((SUITES_SKIP++)) || true
            continue
        fi
        if [ "$suite_script_status" -ne 0 ]; then
            FAILED_SUITES+=("$suite_name")
            ((SUITES_FAIL++)) || true
            continue
        fi

        echo -e "${BLUE}─────────────────────────────────────────${NC}"
        echo -e "${BLUE}Running: $suite_name tests${NC}"
        echo -e "${BLUE}─────────────────────────────────────────${NC}"

        output_file="$TMPDIR_TESTS/${suite_name}.log"
        rc_file="$TMPDIR_TESTS/${suite_name}.rc"
        if [ -f "$output_file" ]; then
            cat "$output_file"
        fi
        if [ -f "$rc_file" ]; then
            suite_exit="$(cat "$rc_file" 2>/dev/null || true)"
        else
            suite_exit=1
        fi
        case "$suite_exit" in
            ''|*[!0-9]*) suite_exit=1 ;;
        esac

        record_suite_result "$suite_name" "$output_file" "$suite_exit"
    done
fi

# Deduplicate ALL_FAILURES (a suite may repeat a named failure in its result
# line and its summary list)
# Use a newline-delimited seen list (bash 3.2 compatible — no associative arrays)
declare -a UNIQUE_FAILURES
_SEEN_LIST=""
for f in "${ALL_FAILURES[@]}"; do
    # Sanitize to a comparable key
    key="${f//[^a-zA-Z0-9_]/_}"
    case "$_SEEN_LIST" in
        *"|$key|"*) ;;  # already seen
        *)
            _SEEN_LIST="${_SEEN_LIST}|${key}|"
            UNIQUE_FAILURES+=("$f")
            ;;
    esac
done

echo ""
echo -e "${BLUE}=========================================${NC}"
echo -e "${BLUE}   Complete Test Suite Summary${NC}"
echo -e "${BLUE}=========================================${NC}"
echo ""
TOTAL_SUITES=$(( SUITES_PASS + SUITES_FAIL ))
TOTAL_INDIVIDUAL=$(( TOTAL_TESTS_PASS + TOTAL_TESTS_FAIL ))
echo -e "Total Suites Run:   $TOTAL_SUITES"
echo -e "Suites Skipped:     $SUITES_SKIP"
echo -e "${GREEN}Suites Passed:      $SUITES_PASS${NC}"
echo -e "${RED}Suites Failed:      $SUITES_FAIL${NC}"
echo ""
if [ $TOTAL_INDIVIDUAL -gt 0 ]; then
    INDIVIDUAL_RATE=$(( TOTAL_TESTS_PASS * 100 / TOTAL_INDIVIDUAL ))
    echo -e "Individual Tests:   $TOTAL_INDIVIDUAL"
    echo -e "${GREEN}  Passed:           $TOTAL_TESTS_PASS${NC}"
    echo -e "${RED}  Failed:           $TOTAL_TESTS_FAIL${NC}"
    echo -e "  Pass Rate:        ${INDIVIDUAL_RATE}%"
    echo ""
fi

if [ ${#PASSED_SUITES[@]} -gt 0 ]; then
    echo -e "${GREEN}Passed Suites:${NC}"
    for suite in "${PASSED_SUITES[@]}"; do
        echo -e "  ${GREEN}+ $suite${NC}"
    done
    echo ""
fi

if [ ${#SKIPPED_SUITES[@]} -gt 0 ]; then
    echo -e "${YELLOW}Skipped Suites (script not found):${NC}"
    for suite in "${SKIPPED_SUITES[@]}"; do
        echo -e "  ${YELLOW}~ $suite${NC}"
    done
    echo ""
fi

if [ ${#FAILED_SUITES[@]} -gt 0 ]; then
    echo -e "${RED}Failed Suites:${NC}"
    for suite in "${FAILED_SUITES[@]}"; do
        echo -e "  ${RED}X $suite${NC}"
    done
    echo ""
fi

# Calculate pass rate
TOTAL=$(( SUITES_PASS + SUITES_FAIL ))
if [ $TOTAL -gt 0 ]; then
    PASS_RATE=$(( SUITES_PASS * 100 / TOTAL ))
    echo "Suite Pass Rate: ${PASS_RATE}%"
    echo ""
fi

# ===== THE KEY PART: Individual failing tests at the bottom =====
if [ ${#UNIQUE_FAILURES[@]} -gt 0 ]; then
    echo -e "${RED}${BOLD}=========================================${NC}"
    echo -e "${RED}${BOLD}   ALL FAILING TESTS (${#UNIQUE_FAILURES[@]} total)${NC}"
    echo -e "${RED}${BOLD}=========================================${NC}"
    echo ""
    for failure in "${UNIQUE_FAILURES[@]}"; do
        echo -e "  ${RED}X $failure${NC}"
    done
    echo ""
    echo -e "${RED}Fix these ${#UNIQUE_FAILURES[@]} test(s) to reach 100% pass rate.${NC}"
else
    if [ $SUITES_FAIL -eq 0 ]; then
        echo -e "${GREEN}${BOLD}All test suites passed!${NC}"
    else
        echo -e "${RED}Some suites failed but no individual test failures were extracted.${NC}"
        echo -e "${RED}Check the suite output above for details.${NC}"
    fi
fi

echo ""

# The compiler must not have changed underneath the run. If it did, no verdict
# from this run is trustworthy — including the pass count printed above — so
# exit on a distinct code rather than letting either 0 or 1 be believed.
if ! eshkol_test_toolchain_verify "$BUILD_DIR"; then
    exit 3
fi

# Exit with appropriate code.
#
# SUITES_FAIL comes from child exit codes. UNIQUE_FAILURES comes from scraping
# the suite output. When those two disagree — individual failures were printed
# yet every suite exited 0 — the aggregator used to print "ALL FAILING TESTS
# (N total)" and then exit 0, which is the exact false-PASS this pass exists to
# remove. Treat the contradiction as a failure of the suite that produced it.
if [ $SUITES_FAIL -eq 0 ] && [ ${#UNIQUE_FAILURES[@]} -gt 0 ]; then
    echo -e "${RED}${BOLD}Harness contradiction: ${#UNIQUE_FAILURES[@]} individual test failure(s) were" \
            "reported above, but every suite exited 0.${NC}"
    echo -e "${RED}A suite is printing failures and returning success. Failing the run:" \
            "an unreported failure is worse than a red build.${NC}"
    echo ""
    exit 1
fi

if [ $SUITES_FAIL -eq 0 ]; then
    exit 0
else
    exit 1
fi
