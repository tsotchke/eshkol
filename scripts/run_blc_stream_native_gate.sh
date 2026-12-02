#!/usr/bin/env bash
# Native evaluation of the stream filter sources: hand-written cases and the Lean
# row corpus, on JIT and AOT with identical output.
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
RUN="${ESHKOL_BIN:-${BUILD_DIR:-build}/eshkol-run}"
[[ "$RUN" = /* ]] || RUN="$PROJECT_ROOT/$RUN"
[[ -x "$RUN" ]] || { echo "ERROR: set ESHKOL_BIN or BUILD_DIR" >&2; exit 2; }
[[ $# -eq 0 ]] || { echo "usage: $0" >&2; exit 2; }
source "$SCRIPT_DIR/lib/test_isolation.sh"
eshkol_test_isolation_init blc-stream-native-gate
SOURCES="$PROJECT_ROOT/verification/blc-stream"
export ESHKOL_PATH="$SOURCES/sources:$SOURCES:$PROJECT_ROOT/lib${ESHKOL_PATH:+:$ESHKOL_PATH}"
export ESHKOL_LIB_DIR="$PROJECT_ROOT/lib"
export ESHKOL_JIT_CACHE=0 ESHKOL_JIT_COMPILE_THREADS=1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
export ESHKOL_BLC_STREAM_ROWS="$PROJECT_ROOT/tests/fixtures/blc/stream-rows.txt"
ROWS="$(wc -l < "$ESHKOL_BLC_STREAM_ROWS" | tr -d '[:space:]')"
ARGS=(--no-stdlib -I "$PROJECT_ROOT/lib" -L "$PROJECT_ROOT/lib" -O0)
TEST="$PROJECT_ROOT/tests/stdlib/blc_stream_native_test.esk"
WORK="$ESHKOL_TEST_TMPDIR"
if ! eshkol_test_timeout 300 "$RUN" "${ARGS[@]}" -r "$TEST" > "$WORK/jit.out" 2> "$WORK/jit.err"; then
    cat "$WORK/jit.out" "$WORK/jit.err" >&2; exit 1
fi
if ! eshkol_test_timeout 300 "$RUN" "${ARGS[@]}" -o "$WORK/unit-aot" "$TEST" > "$WORK/compile.out" 2> "$WORK/compile.err"; then
    cat "$WORK/compile.out" "$WORK/compile.err" >&2; exit 1
fi
if ! eshkol_test_timeout 300 "$WORK/unit-aot" > "$WORK/aot.out" 2> "$WORK/aot.err"; then
    cat "$WORK/aot.out" "$WORK/aot.err" >&2; exit 1
fi
for mode in jit aot; do
    grep -Fxq 'BLC-STREAM-NATIVE RESULT: PASS' "$WORK/$mode.out"
    # Every committed row must have been read and checked.
    grep -Fxq "BLC-STREAM-NATIVE rows: $ROWS" "$WORK/$mode.out"
    if eshkol_test_output_has_failure "$WORK/$mode.out"; then cat "$WORK/$mode.out" >&2; exit 1; fi
done
cmp "$WORK/jit.out" "$WORK/aot.out"
cat "$WORK/jit.out"
echo 'BLC-STREAM-NATIVE GATE: PASS'
