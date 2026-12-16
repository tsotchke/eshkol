#!/usr/bin/env bash
#
# core.manifold.atlas acceptance gate (ADR-0018 amendment "Charts as gluing
# data", v1.4.0-connection).
#
# Runs, from an existing CMake build:
#   1. the CTest entries that own the behaviour, in native JIT and AOT:
#        manifold_atlas_jit / manifold_atlas_aot
#          (tests/manifold/manifold_atlas_test.esk: the cocycle, chain rule
#          and isometry checks, the sphere and space-form atlases against
#          core.manifold and core.curvature, the K = 0 contract, transport,
#          gluing, w1 and the cohomology of eight triangulated surfaces);
#        signed_curvature_jit / signed_curvature_aot
#          (tests/geometry/signed_curvature_test.esk, the ADR-0018 chart the
#          atlases are built on, unchanged);
#   2. every fenced example in the documentation gate's `reference` scope
#      (docs/reference/stdlib/manifold.md with the core.sheaf pages it builds
#      on) through the documentation example harness, on the JIT and as AOT binaries,
#      comparing each example's output block with what the build printed.
#
# It writes one event to $TRACE_DIR/v14_manifold_atlas.jsonl:
#   {"kind": "v1_4_connection", "name": "v14_manifold_atlas", "value": PASS|FAIL}
# PASS only when all four CTest entries ran and passed and every
# documentation example in the scope ran and matched. Absence of a test is a
# FAIL, never a skip.
#
#   BUILD_DIR  (env, default "build")   the CMake build directory
#   TRACE_DIR  (env, default scripts/icc_traces)
#   JOBS       (env, default 2)          parallel CTest jobs

set -u
set -o pipefail
export LC_ALL=C LC_CTYPE=C LANG=C
cd "$(dirname "$0")/.."
REPO_ROOT="$(pwd)"

BUILD_DIR="${BUILD_DIR:-build}"
case "$BUILD_DIR" in
    /*) BUILD_DIR_PATH="$BUILD_DIR" ;;
    *)  BUILD_DIR_PATH="$REPO_ROOT/$BUILD_DIR" ;;
esac
if [ ! -x "$BUILD_DIR_PATH/eshkol-run" ]; then
    echo "run_manifold_atlas_gate.sh: $BUILD_DIR_PATH/eshkol-run not found; build first" >&2
    exit 2
fi
BUILD_DIR_PATH="$(cd "$BUILD_DIR_PATH" && pwd -P)" || exit 2

TRACE_DIR="${TRACE_DIR:-$REPO_ROOT/scripts/icc_traces}"
. "$REPO_ROOT/scripts/lib/evidence_paths.sh"
eshkol_evidence_abs_var TRACE_DIR "$REPO_ROOT" || exit $?
mkdir -p "$TRACE_DIR"
TRACE_FILE="$TRACE_DIR/v14_manifold_atlas.jsonl"

WORK="$BUILD_DIR_PATH/test-work/manifold-atlas-gate"
mkdir -p "$WORK"
export ESHKOL_PATH="$REPO_ROOT/lib${ESHKOL_PATH:+:$ESHKOL_PATH}"

TESTS='^(manifold_atlas_jit|manifold_atlas_aot|signed_curvature_jit|signed_curvature_aot)$'
EXPECTED=4
PAGE=docs/reference/stdlib/manifold.md

emit_event() { # PASS|FAIL snippet
    python3 - "$TRACE_FILE" "$1" "$2" <<'PY'
import json, os, sys
path, value, snippet = sys.argv[1], sys.argv[2], sys.argv[3]
tmp = path + ".tmp"
with open(tmp, "w", encoding="utf-8") as f:
    f.write(json.dumps({"kind": "v1_4_connection", "name": "v14_manifold_atlas", "value": value,
                        "snippet": snippet[:2000], "confidence": 0.95}, ensure_ascii=False) + "\n")
os.replace(tmp, path)
PY
}

status=0
summary=""

. "$REPO_ROOT/scripts/lib/ctest_subset_gate.sh"
ctest_log="$WORK/ctest.log"
# CTest also runs the fixture the suites require; count the four suites only.
NAMES='(manifold_atlas_jit|manifold_atlas_aot|signed_curvature_jit|signed_curvature_aot)'
if [ "${ESHKOL_REUSE_CTEST_RECEIPT:-0}" = "1" ] && [ -f "$TRACE_DIR/ctest_gate.jsonl" ]; then
    eshkol_run_ctest_subset "$BUILD_DIR_PATH" "$TRACE_DIR" "^${NAMES}$" "$EXPECTED" "$ctest_log" "$REPO_ROOT"
else
    (cd "$BUILD_DIR_PATH" && ctest -R "$TESTS" --output-on-failure -j "${JOBS:-${CTEST_PARALLEL_LEVEL:-4}}") > "$ctest_log" 2>&1
    ctest_status=$?
    ran=$(grep -cE "^ *[0-9]+/[0-9]+ Test +#[0-9]+: ${NAMES} " "$ctest_log" || true)
    passed=$(grep -cE "^ *[0-9]+/[0-9]+ Test +#[0-9]+: ${NAMES} .* Passed" "$ctest_log" || true)
    summary="ctest ${passed}/${EXPECTED} passed (ran ${ran}, exit ${ctest_status})"
fi
if [ "$ctest_status" -ne 0 ] || [ "$ran" -ne "$EXPECTED" ] || [ "$passed" -ne "$EXPECTED" ]; then
    status=1
fi

doc_log="$WORK/doc-examples.log"
python3 "$REPO_ROOT/scripts/doc_audit/check_doc_examples.py" \
    --eshkol-run "$BUILD_DIR_PATH/eshkol-run" \
    --engines jit,aot \
    --scope reference \
    --only docs/reference/stdlib/manifold.md,docs/reference/stdlib/sheaf.md,docs/reference/stdlib/integer_linalg.md \
    --timeout "${DOC_TIMEOUT:-360}" \
    --work-dir "$WORK/doc-examples" \
    --no-trace > "$doc_log" 2>&1
doc_status=$?
# The harness reports "examples=N executed=E passed=P failed=F" for the whole
# `reference` scope while executing only these pages; count the examples on the
# owned pages via the same extractor (as run_topos_gate.sh/run_ring_gate.sh do)
# so every example on the owned pages must run and pass.
doc_counts=$(grep -oE 'examples=[0-9]+ executed=[0-9]+ passed=[0-9]+' "$doc_log" | tail -n 1)
doc_examples=$(python3 - "$REPO_ROOT" <<'PY'
import sys
sys.path.insert(0, sys.argv[1] + "/scripts/doc_audit")
import extract_examples
records = extract_examples.extract(
    sys.argv[1],
    [
        "docs/reference/stdlib/manifold.md",
        "docs/reference/stdlib/sheaf.md",
        "docs/reference/stdlib/integer_linalg.md",
    ],
)
print(sum(1 for r in records if r.get("klass") != "data-file"))
PY
)
doc_executed=$(printf '%s' "$doc_counts" | sed -E 's/.*executed=([0-9]+).*/\1/')
doc_passed=$(printf '%s' "$doc_counts" | sed -E 's/.*passed=([0-9]+).*/\1/')
summary="$summary; reference documentation examples on manifold/sheaf/integer_linalg ${doc_examples:-?}, harness ${doc_counts:-none reported} (exit ${doc_status})"
if [ "$doc_status" -ne 0 ] || [ -z "$doc_counts" ] || [ "${doc_examples:-0}" -eq 0 ] \
   || [ "$doc_executed" -ne "$doc_examples" ] || [ "$doc_passed" -ne "$doc_examples" ]; then
    status=1
fi

if [ "$status" -eq 0 ]; then
    emit_event PASS "$summary"
    echo "core.manifold.atlas gate: PASS ($summary)"
else
    emit_event FAIL "$summary"
    echo "core.manifold.atlas gate: FAIL ($summary)"
    tail -n 40 "$ctest_log"
    tail -n 40 "$doc_log"
fi
exit "$status"
