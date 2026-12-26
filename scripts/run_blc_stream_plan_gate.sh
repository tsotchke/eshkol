#!/usr/bin/env bash
# One Eshkol plan evaluated in the free monoid, in byte functions and in
# packed BLC terms, on JIT and AOT with identical output.
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
RUN="${ESHKOL_BIN:-${BUILD_DIR:-build}/eshkol-run}"
[[ "$RUN" = /* ]] || RUN="$PROJECT_ROOT/$RUN"
[[ -x "$RUN" ]] || { echo "ERROR: set ESHKOL_BIN or BUILD_DIR" >&2; exit 2; }
[[ $# -eq 0 ]] || { echo "usage: $0" >&2; exit 2; }
source "$SCRIPT_DIR/lib/test_isolation.sh"
eshkol_test_isolation_init blc-stream-plan-gate
export ESHKOL_PATH="$PROJECT_ROOT/lib${ESHKOL_PATH:+:$ESHKOL_PATH}"
export ESHKOL_LIB_DIR="$PROJECT_ROOT/lib"
export ESHKOL_JIT_CACHE=0 ESHKOL_JIT_COMPILE_THREADS=1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
export ESHKOL_BLC_REALIZER_ROWS="$PROJECT_ROOT/tests/fixtures/blc/realizer-rows.txt"
export ESHKOL_BLC_PLAN_ROWS="$PROJECT_ROOT/tests/fixtures/blc/plan-rows.txt"
ARGS=(--no-stdlib -I "$PROJECT_ROOT/lib" -L "$PROJECT_ROOT/lib" -O0)
WORK="$ESHKOL_TEST_TMPDIR"
# The plan source is the file Lean compares with its admitted expression.
TEST="$WORK/blc_stream_plan_driver.esk"
cat "$PROJECT_ROOT/verification/blc-stream/plans/plan.esk" \
    "$PROJECT_ROOT/tests/stdlib/blc_stream_plan_test.esk" > "${TEST:?}"
if ! eshkol_test_timeout 900 "$RUN" "${ARGS[@]}" -r "$TEST" > "$WORK/jit.out" 2> "$WORK/jit.err"; then
    cat "$WORK/jit.out" "$WORK/jit.err" >&2; exit 1
fi
if ! eshkol_test_timeout 900 "$RUN" "${ARGS[@]}" -o "$WORK/unit-aot" "$TEST" > "$WORK/compile.out" 2> "$WORK/compile.err"; then
    cat "$WORK/compile.out" "$WORK/compile.err" >&2; exit 1
fi
if ! eshkol_test_timeout 900 "$WORK/unit-aot" > "$WORK/aot.out" 2> "$WORK/aot.err"; then
    cat "$WORK/aot.out" "$WORK/aot.err" >&2; exit 1
fi
for mode in jit aot; do
    grep -Fxq 'BLC-STREAM-PLAN RESULT: PASS' "$WORK/$mode.out"
    if eshkol_test_output_has_failure "$WORK/$mode.out"; then cat "$WORK/$mode.out" >&2; exit 1; fi
done
cmp "$WORK/jit.out" "$WORK/aot.out"
cat "$WORK/jit.out"
echo 'BLC-STREAM-PLAN GATE: PASS'
