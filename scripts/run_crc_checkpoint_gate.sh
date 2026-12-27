#!/usr/bin/env bash
# A CRC-32 receiver resumed from a checkpoint: hand-written cases and the Lean
# row corpus, on JIT and AOT with identical output.
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
RUN="${ESHKOL_BIN:-${BUILD_DIR:-build}/eshkol-run}"
[[ "$RUN" = /* ]] || RUN="$PROJECT_ROOT/$RUN"
[[ -x "$RUN" ]] || { echo "ERROR: set ESHKOL_BIN or BUILD_DIR" >&2; exit 2; }
[[ $# -eq 0 ]] || { echo "usage: $0" >&2; exit 2; }
source "$SCRIPT_DIR/lib/test_isolation.sh"
eshkol_test_isolation_init crc-checkpoint-gate
export ESHKOL_PATH="$PROJECT_ROOT/lib${ESHKOL_PATH:+:$ESHKOL_PATH}"
export ESHKOL_LIB_DIR="$PROJECT_ROOT/lib"
export ESHKOL_JIT_CACHE=0 ESHKOL_JIT_COMPILE_THREADS=1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
export ESHKOL_CRC_ROWS="$PROJECT_ROOT/tests/fixtures/blc/crc-rows.txt"
export ESHKOL_CRC_RESIDUAL="$PROJECT_ROOT/tests/fixtures/blc/crc-residual.txt"
ROWS="$(wc -l < "$ESHKOL_CRC_ROWS" | tr -d '[:space:]')"
ARGS=(--no-stdlib -I "$PROJECT_ROOT/lib" -L "$PROJECT_ROOT/lib" -O0)
TEST="$PROJECT_ROOT/tests/stdlib/crc_checkpoint_test.esk"
WORK="$ESHKOL_TEST_TMPDIR"
if ! eshkol_test_timeout 1800 "$RUN" "${ARGS[@]}" -r "$TEST" > "$WORK/jit.out" 2> "$WORK/jit.err"; then
    cat "$WORK/jit.out" "$WORK/jit.err" >&2; exit 1
fi
if ! eshkol_test_timeout 1800 "$RUN" "${ARGS[@]}" -o "$WORK/unit-aot" "$TEST" > "$WORK/compile.out" 2> "$WORK/compile.err"; then
    cat "$WORK/compile.out" "$WORK/compile.err" >&2; exit 1
fi
if ! eshkol_test_timeout 1800 "$WORK/unit-aot" > "$WORK/aot.out" 2> "$WORK/aot.err"; then
    cat "$WORK/aot.out" "$WORK/aot.err" >&2; exit 1
fi
for mode in jit aot; do
    grep -Fxq 'CRC-CHECKPOINT RESULT: PASS' "$WORK/$mode.out"
    # Every committed row must have been read and checked.
    grep -Fxq "CRC-CHECKPOINT rows: $ROWS" "$WORK/$mode.out"
    if eshkol_test_output_has_failure "$WORK/$mode.out"; then cat "$WORK/$mode.out" >&2; exit 1; fi
done
cmp "$WORK/jit.out" "$WORK/aot.out"
cat "$WORK/jit.out"
echo 'CRC-CHECKPOINT GATE: PASS'
