#!/usr/bin/env bash
# Run the deterministic language-surface tracker and publish fresh ICC evidence.
# The committed policy is a one-way ratchet: callers may raise the threshold,
# but language_coverage.py will never accept a value below the policy floor.
set -euo pipefail

REPO_ROOT=$(cd "$(dirname "$0")/.." && pwd)
. "$REPO_ROOT/scripts/lib/durable_work_root.sh"
. "$REPO_ROOT/scripts/lib/harness_outcome.sh"
if eshkol_durable_enabled; then
    LANGUAGE_COVERAGE_WORK="$(eshkol_durable_prepare_dir language-coverage)" || exit $?
    TRACE_DIR=${ICC_TRACE_DIR:-"$LANGUAGE_COVERAGE_WORK/traces"}
    mkdir -p "$TRACE_DIR"
else
    TRACE_DIR=${ICC_TRACE_DIR:-"$REPO_ROOT/scripts/icc_traces"}
fi
# Evidence paths are absolute before first use (scripts/lib/evidence_paths.sh).
. "$REPO_ROOT/scripts/lib/evidence_paths.sh"
eshkol_evidence_abs_var TRACE_DIR "$REPO_ROOT" || exit $?
TRACE_FILE=${LANGUAGE_COVERAGE_TRACE:-"$TRACE_DIR/language_surface_coverage.jsonl"}
# Informational only — never read by language_coverage.py, never gates the
# floor computation below. Records whether the full-suite/quantum-probe
# PREREQUISITE runs that generate execution-trace evidence were themselves
# clean, so a genuine full-suite regression stays visible even though (see
# "Fresh core/native/VM execution evidence" below) it no longer aborts the
# coverage measurement itself.
PREREQ_TRACE="$TRACE_DIR/language_surface_coverage_prereq.jsonl"
mkdir -p "$TRACE_DIR"
: > "${PREREQ_TRACE:?}"
RUNTIME_TRACE_DIRS=${LANGUAGE_COVERAGE_RUNTIME_TRACE_DIRS:-}
EXTRA_RUNTIME_TRACE_DIRS=${LANGUAGE_COVERAGE_EXTRA_RUNTIME_TRACE_DIRS:-}
BUILD_DIR=${BUILD_DIR:-build}
QUANTUM_BUILD_DIR=${QUANTUM_BUILD_DIR:-build-quantum}
GENERATED_TRACE_ROOT=

resolve_build_dir() {
    case "$1" in
        /*) printf '%s\n' "$1" ;;
        *)  printf '%s/%s\n' "$REPO_ROOT" "$1" ;;
    esac
}

BUILD_DIR_PATH=$(resolve_build_dir "$BUILD_DIR")
QUANTUM_BUILD_DIR_PATH=$(resolve_build_dir "$QUANTUM_BUILD_DIR")
ESHKOL_RUN="$BUILD_DIR_PATH/eshkol-run"
ESHKOL_VM="$BUILD_DIR_PATH/eshkol-vm-standalone-test"
QUANTUM_RUN="$QUANTUM_BUILD_DIR_PATH/eshkol-run"

# The complete-suite harness delegates to older scripts whose BUILD_DIR
# contract is repository-relative (they invoke ./$BUILD_DIR/eshkol-run).
# Accept either spelling at this boundary, but normalize an absolute path
# beneath the repository before crossing into that legacy interface.
case "$BUILD_DIR_PATH" in
    "$REPO_ROOT"/*)
        BUILD_DIR_FOR_TESTS=${BUILD_DIR_PATH#"$REPO_ROOT"/}
        ;;
    *)
        echo "BUILD_DIR must resolve inside the repository for the fresh full-suite run:" >&2
        echo "  $BUILD_DIR_PATH" >&2
        exit 2
        ;;
esac

if [ -z "$RUNTIME_TRACE_DIRS" ]; then
    if [ ! -x "$ESHKOL_RUN" ] || [ ! -x "$ESHKOL_VM" ]; then
        echo "Missing $BUILD_DIR_PATH/eshkol-run or eshkol-vm-standalone-test." >&2
        echo "Configure with -DESHKOL_BUILD_TESTS=ON and build both targets first." >&2
        exit 2
    fi
    if [ ! -x "$QUANTUM_RUN" ]; then
        echo "Missing quantum-enabled runner: $QUANTUM_RUN" >&2
        echo "100% language coverage includes agent.quantum/agent.pqc; configure" >&2
        echo "  cmake -S . -B $QUANTUM_BUILD_DIR -DESHKOL_QUANTUM_ENABLED=ON -DESHKOL_BUILD_TESTS=ON" >&2
        exit 2
    fi

    # Pin the compiler for the duration of the run. This script drives the whole
    # test corpus twice over (core, then quantum) for tens of minutes; a rebuild
    # of either tree mid-run makes the coverage evidence a mixture of two
    # compilers, and a single relink was enough to manufacture a SEGFAULT
    # verdict for a test that passes on a stable build. run_all_tests.sh is
    # invoked with a repository-relative BUILD_DIR (its interface), so the guard
    # here is a start/end fingerprint of every relinkable artifact in both trees
    # rather than a redirect at a private copy.
    ESHKOL_TEST_ISOLATION_NO_TRAP=1
    # shellcheck source=lib/test_isolation.sh
    # Sourcing must be checked *before* the fact: bash 3.2 (macOS) exits the
    # shell when `source` cannot find its file, so a trailing `|| {...}` never
    # runs there. A suite with no prelude has no failure detection and no
    # scratch isolation, and must refuse to run rather than report a PASS.
    ESHKOL_TEST_LIB="$REPO_ROOT/scripts/lib/test_isolation.sh"
    if [ ! -r "$ESHKOL_TEST_LIB" ]; then
        echo "FATAL: cannot read $ESHKOL_TEST_LIB" >&2
        echo "       (the shared test isolation and failure-detection prelude)." >&2
        echo "       Refusing to run: without it this suite would report a" >&2
        echo "       meaningless PASS." >&2
        exit 2
    fi
    source "$ESHKOL_TEST_LIB"
    eshkol_test_isolation_init "language-coverage"
    eshkol_test_toolchain_snapshot "$BUILD_DIR_PATH" core
    eshkol_test_toolchain_snapshot "$QUANTUM_BUILD_DIR_PATH" quantum

    if eshkol_durable_enabled; then
        GENERATED_TRACE_ROOT="$LANGUAGE_COVERAGE_WORK/generated-traces"
        mkdir "$GENERATED_TRACE_ROOT"
    else
        GENERATED_TRACE_ROOT=$(mktemp -d "${TMPDIR:-/tmp}/eshkol-language-coverage.XXXXXX")
    fi
    Q_ACTIVE_PIDS=()
    Q_ACTIVE_DONE=()
    _Q_CLEANUP_DONE=0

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

    cleanup() {
        local rc="${1:-$?}"
        if [ "${_Q_CLEANUP_DONE:-0}" -ne 0 ]; then
            return "$rc"
        fi
        _Q_CLEANUP_DONE=1
        if [ "${#Q_ACTIVE_PIDS[@]}" -gt 0 ]; then
            terminate_worker_pids "${Q_ACTIVE_PIDS[@]}"
            Q_ACTIVE_PIDS=()
            Q_ACTIVE_DONE=()
        fi
        if eshkol_durable_enabled; then
            echo "Kept durable language-coverage traces: $GENERATED_TRACE_ROOT"
        elif [ "${KEEP_LANGUAGE_COVERAGE_TRACES:-0}" = 1 ] || [ "$rc" -ne 0 ]; then
            echo "Kept fresh language-coverage traces: $GENERATED_TRACE_ROOT"
        else
            rm -rf "$GENERATED_TRACE_ROOT"
        fi
        eshkol_test_isolation_cleanup
        return "$rc"
    }
    on_lc_int() { trap - INT TERM; cleanup 130 || true; exit 130; }
    on_lc_term() { trap - INT TERM; cleanup 143 || true; exit 143; }
    trap cleanup EXIT
    trap on_lc_int INT
    trap on_lc_term TERM
    CORE_TRACE="$GENERATED_TRACE_ROOT/core"
    QUANTUM_TRACE="$GENERATED_TRACE_ROOT/quantum"
    mkdir -p "$CORE_TRACE" "$QUANTUM_TRACE"

    # 2026-08-25 architecture audit, section 3 (case b): under this script's
    # top-level `set -euo pipefail`, a bare nonzero exit from either
    # prerequisite below used to abort the WHOLE script immediately — before
    # gen_language_surface.py / language_coverage.py ever ran — even though
    # run_all_tests.sh (see its own header: "DO NOT use set -e — we need to
    # continue after suite failures") had already run every suite to
    # completion and every trace file was already fully written. One
    # environment-driven flake in one suite, among thousands of tests, made
    # the coverage-floor probe report exit 1 while a direct re-run gave exit
    # 0 with 1106/1106 (100.0%), 0 uncovered — the SAME evidence either way,
    # just never reached the first time. Coverage measurement and full-suite
    # correctness are different questions answered by different gates
    # (this vs. scripts/run_ctest_gate.sh / scripts/run_all_tests.sh's own
    # exit code in CI); capturing the exit code here instead of dying on it
    # lets this script answer only the one it owns, using whatever execution
    # evidence the prerequisite already produced. A REAL regression is not
    # hidden: it is still visible in run_all_tests.sh's own console summary
    # above, in $PREREQ_TRACE below, and (independently) in the CI-required
    # ctest gate — this script's job is coverage, not suite health.
    echo "== Fresh core/native/VM execution evidence =="
    core_rc=0
    ESHKOL_LANGUAGE_COVERAGE_TRACE_DIR="$CORE_TRACE" \
        BUILD_DIR="$BUILD_DIR_FOR_TESTS" "$REPO_ROOT/scripts/run_all_tests.sh" || core_rc=$?
    if [ "$core_rc" -ne 0 ]; then
        core_class=$(eshkol_outcome_classify_exit "$core_rc")
        echo "run_language_coverage: run_all_tests.sh prerequisite exited $core_rc" \
             "(classified $core_class) — continuing to measure coverage from the" \
             "execution evidence it already produced; see run_ctest_gate.sh / CI for" \
             "full-suite pass/fail." >&2
        eshkol_outcome_emit_event "$PREREQ_TRACE" language_coverage_prereq core_suite "$core_class" \
            "run_all_tests.sh exited $core_rc"
    else
        eshkol_outcome_emit_event "$PREREQ_TRACE" language_coverage_prereq core_suite PASS \
            "run_all_tests.sh exited 0"
    fi

    # run_all_tests.sh's suite list (line ~110 above) does not include the
    # ctest-registered tests/rng/seed_parity_test.sh (CMakeLists.txt's
    # rng_seed_parity_cross_engine): that driver is ctest-only, so a plain
    # `run_all_tests.sh` pass never executes srand48/random/set-random-seed!
    # and this script would then legitimately (and correctly) refuse
    # --write-execution-deficit for those constructs as uncovered — not a
    # staleness bug, a real evidence gap discovered regenerating the ledger
    # for SW-113. Run the driver here, under the same trace dir, so JIT/AOT/VM
    # execution of the cross-engine RNG corpus counts as real evidence
    # instead of silently going uncovered every time this script runs fresh.
    echo "== Fresh RNG cross-engine execution evidence =="
    rng_rc=0
    ESHKOL_LANGUAGE_COVERAGE_TRACE_DIR="$CORE_TRACE" \
        bash "$REPO_ROOT/tests/rng/seed_parity_test.sh" \
        "$ESHKOL_RUN" "$ESHKOL_VM" "$REPO_ROOT" || rng_rc=$?
    if [ "$rng_rc" -ne 0 ]; then
        rng_class=$(eshkol_outcome_classify_exit "$rng_rc")
        echo "run_language_coverage: seed_parity_test.sh prerequisite exited $rng_rc" \
             "(classified $rng_class) — continuing to measure coverage from the" \
             "execution evidence it already produced." >&2
        eshkol_outcome_emit_event "$PREREQ_TRACE" language_coverage_prereq rng_seed_parity "$rng_class" \
            "seed_parity_test.sh exited $rng_rc"
    else
        eshkol_outcome_emit_event "$PREREQ_TRACE" language_coverage_prereq rng_seed_parity PASS \
            "seed_parity_test.sh exited 0"
    fi

    echo "== Fresh quantum/PQC execution evidence =="
    QUANTUM_JOBS="${ESHKOL_ALL_TESTS_JOBS:-1}"
    case "$QUANTUM_JOBS" in
        ''|*[!0-9]*)
            echo "run_language_coverage: ESHKOL_ALL_TESTS_JOBS must be a positive integer (got '$QUANTUM_JOBS')" >&2
            exit 2
            ;;
    esac
    if [ "$QUANTUM_JOBS" -lt 1 ]; then
        echo "run_language_coverage: ESHKOL_ALL_TESTS_JOBS must be >= 1 (got '$QUANTUM_JOBS')" >&2
        exit 2
    fi

    QUANTUM_TESTS=()
    while IFS= read -r q_test; do
        [ -n "$q_test" ] && QUANTUM_TESTS+=("$q_test")
    done < <(for q_candidate in "$REPO_ROOT"/tests/quantum/*.esk; do
                 [ -e "$q_candidate" ] && printf '%s\n' "$q_candidate"
             done | LC_ALL=C sort)

    quantum_issues=0
    if [ "$QUANTUM_JOBS" -le 1 ]; then
        if [ "${#QUANTUM_TESTS[@]}" -gt 0 ]; then
            for test in "${QUANTUM_TESTS[@]}"; do
                echo "== ${test#"$REPO_ROOT"/} =="
                q_rc=0
                ESHKOL_LANGUAGE_COVERAGE_TRACE_DIR="$QUANTUM_TRACE" \
                    "$QUANTUM_RUN" -r "$test" "-L$QUANTUM_BUILD_DIR_PATH" || q_rc=$?
                if [ "$q_rc" -ne 0 ]; then
                    q_class=$(eshkol_outcome_classify_exit "$q_rc")
                    quantum_issues=$((quantum_issues + 1))
                    echo "run_language_coverage: ${test#"$REPO_ROOT"/} exited $q_rc" \
                         "(classified $q_class) — continuing; other quantum probes still" \
                         "contribute their own execution evidence." >&2
                    eshkol_outcome_emit_event "$PREREQ_TRACE" language_coverage_prereq \
                        "quantum_${test##*/}" "$q_class" "exited $q_rc"
                fi
            done
        fi
    else
        QUANTUM_LOG_DIR="$ESHKOL_TEST_TMPDIR/quantum-logs"
        mkdir -p "$QUANTUM_LOG_DIR"
        Q_ACTIVE_PIDS=()
        Q_ACTIVE_DONE=()
        q_wait_slot() {
            local max_jobs="$1"
            local jobs_file="$QUANTUM_LOG_DIR/.active-jobs"
            local i pid done_file running_pids rc
            local -a next_pids next_done
            while [ "${#Q_ACTIVE_PIDS[@]}" -ge "$max_jobs" ]; do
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
                while [ "$i" -lt "${#Q_ACTIVE_PIDS[@]}" ]; do
                    pid="${Q_ACTIVE_PIDS[$i]}"
                    done_file="${Q_ACTIVE_DONE[$i]}"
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
                    Q_ACTIVE_PIDS=()
                    Q_ACTIVE_DONE=()
                else
                    Q_ACTIVE_PIDS=("${next_pids[@]}")
                    Q_ACTIVE_DONE=("${next_done[@]}")
                fi
                if [ "${#Q_ACTIVE_PIDS[@]}" -ge "$max_jobs" ]; then
                    sleep 0.1 2>/dev/null || sleep 1
                fi
            done
        }
        q_wait_all() {
            local i=0 pid done_file rc
            while [ "$i" -lt "${#Q_ACTIVE_PIDS[@]}" ]; do
                pid="${Q_ACTIVE_PIDS[$i]}"
                done_file="${Q_ACTIVE_DONE[$i]}"
                rc=0
                wait "$pid" 2>/dev/null || rc=$?
                if [ ! -f "$done_file" ]; then
                    printf '%s\n' "$rc" > "$done_file"
                fi
                i=$((i + 1))
            done
            Q_ACTIVE_PIDS=()
            Q_ACTIVE_DONE=()
        }

        if [ "${#QUANTUM_TESTS[@]}" -gt 0 ]; then
            for test in "${QUANTUM_TESTS[@]}"; do
                q_name="${test##*/}"
                q_log="$QUANTUM_LOG_DIR/${q_name}.log"
                q_rc_file="$QUANTUM_LOG_DIR/${q_name}.rc"
                q_wait_slot "$QUANTUM_JOBS"
                (
                    set +e
                    ESHKOL_LANGUAGE_COVERAGE_TRACE_DIR="$QUANTUM_TRACE" \
                        "$QUANTUM_RUN" -r "$test" "-L$QUANTUM_BUILD_DIR_PATH" \
                        >"$q_log" 2>&1
                    w_rc=$?
                    printf '%s\n' "$w_rc" > "${q_rc_file}.tmp" && mv "${q_rc_file}.tmp" "$q_rc_file" || exit 1
                    exit 0
                ) &
                Q_ACTIVE_PIDS+=("$!")
                Q_ACTIVE_DONE+=("$q_rc_file")
            done
            q_wait_all

            for test in "${QUANTUM_TESTS[@]}"; do
                q_name="${test##*/}"
                q_log="$QUANTUM_LOG_DIR/${q_name}.log"
                q_rc_file="$QUANTUM_LOG_DIR/${q_name}.rc"
                echo "== ${test#"$REPO_ROOT"/} =="
                if [ -f "$q_log" ]; then
                    cat "$q_log"
                fi
                if [ -f "$q_rc_file" ]; then
                    q_rc="$(cat "$q_rc_file" 2>/dev/null || true)"
                else
                    q_rc=1
                fi
                case "$q_rc" in
                    ''|*[!0-9]*) q_rc=1 ;;
                esac
                if [ "$q_rc" -ne 0 ]; then
                    q_class=$(eshkol_outcome_classify_exit "$q_rc")
                    quantum_issues=$((quantum_issues + 1))
                    echo "run_language_coverage: ${test#"$REPO_ROOT"/} exited $q_rc" \
                         "(classified $q_class) — continuing; other quantum probes still" \
                         "contribute their own execution evidence." >&2
                    eshkol_outcome_emit_event "$PREREQ_TRACE" language_coverage_prereq \
                        "quantum_${test##*/}" "$q_class" "exited $q_rc"
                fi
            done
        fi
    fi
    if [ "$quantum_issues" -eq 0 ]; then
        eshkol_outcome_emit_event "$PREREQ_TRACE" language_coverage_prereq quantum_suite PASS \
            "all quantum probes exited 0"
    fi

    # Refuse to publish coverage evidence gathered across a rebuild.
    if ! eshkol_test_toolchain_verify "$BUILD_DIR_PATH" core; then
        echo "run_language_coverage: refusing to publish coverage evidence from an invalid run." >&2
        exit 3
    fi
    if ! eshkol_test_toolchain_verify "$QUANTUM_BUILD_DIR_PATH" quantum; then
        echo "run_language_coverage: refusing to publish coverage evidence from an invalid run." >&2
        exit 3
    fi

    RUNTIME_TRACE_DIRS="$CORE_TRACE:$QUANTUM_TRACE"
fi

if [ -n "$EXTRA_RUNTIME_TRACE_DIRS" ]; then
    if [ -n "$RUNTIME_TRACE_DIRS" ]; then
        RUNTIME_TRACE_DIRS="$RUNTIME_TRACE_DIRS:$EXTRA_RUNTIME_TRACE_DIRS"
    else
        RUNTIME_TRACE_DIRS="$EXTRA_RUNTIME_TRACE_DIRS"
    fi
fi

OLD_IFS=$IFS
IFS=:
read -r -a RUNTIME_DIR_ARRAY <<< "$RUNTIME_TRACE_DIRS"
IFS=$OLD_IFS

RUNTIME_ARGS=()
for runtime_dir in "${RUNTIME_DIR_ARRAY[@]}"; do
    if [ -z "$runtime_dir" ] || [ ! -d "$runtime_dir" ]; then
        echo "Runtime language-coverage trace directory missing: $runtime_dir" >&2
        exit 2
    fi
    RUNTIME_ARGS+=(--runtime-trace-dir "$runtime_dir")
done

cd "$REPO_ROOT"
python3 scripts/gen_language_surface.py --check
# Build-free guard: name-presence earns no credit and the deficit ratchet is
# monotonic. Runs anywhere (no compiler needed) so the A1 property is enforced
# even when the instrumented binaries are unavailable.
python3 scripts/test_language_coverage_gate.py
python3 scripts/test_runtime_language_coverage.py \
    --eshkol-run "$ESHKOL_RUN" \
    --eshkol-vm "$ESHKOL_VM"
# Instrumentation cost guard: a covered site in a loop must reach the runtime
# hook once, not once per iteration, or instrumented corpus runs blow the
# gate's time budget.
python3 scripts/test_language_coverage_hook_guard.py \
    --eshkol-run "$ESHKOL_RUN" \
    --eshkol-vm "$ESHKOL_VM" \
    --lib-dir "$BUILD_DIR_PATH"
# Evidence must be reproducible: identical record sets across identical runs,
# and no record naming a position outside its source file.
python3 scripts/test_language_coverage_determinism.py \
    --eshkol-run "$ESHKOL_RUN" \
    --lib-dir "$BUILD_DIR_PATH" \
    --work-dir "$REPO_ROOT/.scratch/language-coverage-determinism"
rc=0
python3 scripts/language_coverage.py \
    "${RUNTIME_ARGS[@]}" \
    --trace "$TRACE_FILE" \
    "$@" || rc=$?

eshkol_durable_mirror_trace "$TRACE_FILE" language_surface_coverage.jsonl

exit "$rc"
