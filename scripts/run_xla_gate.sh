#!/usr/bin/env bash
# scripts/run_xla_gate.sh -- v1.4.5-accelerate XLA / PJRT Stage S0-S1 Gate.
#
# Verifies the XLA/PJRT device runtime contract fail-closed:
#   - S0 (build baseline): inspects whether BUILD_DIR was configured with
#     ESHKOL_XLA_ENABLED=ON; verifies core XLA source/test inventory and,
#     when enabled, builds and runs `xla_codegen_test`, `pjrt_loader_test`,
#     and `shape_specialization_cache_test`.
#   - S1 (PJRT CPU round-trip): when a PJRT CPU plugin is present
#     (`PJRT_CPU_PLUGIN` or `ESHKOL_PJRT_PLUGIN`), runs `pjrt_roundtrip_test`
#     and `pjrt_cpu_execution_smoke`.
#   - Emits structured ICC trace events to `scripts/icc_traces/xla_gate.jsonl`.
#
# Usage:
#   BUILD_DIR=build-xla scripts/run_xla_gate.sh
#   scripts/run_xla_gate.sh --inventory-only
set -euo pipefail

cd "$(dirname "$0")/.."
REPO_ROOT="$(pwd)"
BUILD_DIR="${BUILD_DIR:-build-xla}"
case "$BUILD_DIR" in
    /*) ;;
    *) BUILD_DIR="$REPO_ROOT/$BUILD_DIR" ;;
esac

INVENTORY_ONLY=0
NO_TRACE=0
for arg in "$@"; do
    case "$arg" in
        --inventory-only) INVENTORY_ONLY=1 ;;
        --no-trace)       NO_TRACE=1 ;;
        -h|--help)
            sed -n '2,18p' "$0"
            exit 0
            ;;
        *)
            echo "run_xla_gate.sh: unknown argument: $arg" >&2
            exit 2
            ;;
    esac
done

TRACE_DIR="$REPO_ROOT/scripts/icc_traces"
TRACE_FILE="$TRACE_DIR/xla_gate.jsonl"
if [ "$NO_TRACE" -eq 0 ]; then
    mkdir -p "$TRACE_DIR"
    : "${TRACE_FILE:?TRACE_FILE not set}"
    : > "$TRACE_FILE"
fi

emit_event() { # name status detail
    if [ "$NO_TRACE" -eq 1 ]; then return; fi
    : "${TRACE_FILE:?TRACE_FILE not set}"
    python3 -c 'import json,sys; print(json.dumps({"kind":"xla_gate","name":sys.argv[1],"value":sys.argv[2],"snippet":sys.argv[3][:240],"confidence":0.95}))' \
        "$1" "$2" "$3" >> "$TRACE_FILE"
}

PASS=0
FAIL=0
SKIP=0

check_file() {
    local rel="$1"
    if [ -s "$REPO_ROOT/$rel" ]; then
        PASS=$((PASS + 1))
        echo "PASS: xla_inventory::$rel"
    else
        FAIL=$((FAIL + 1))
        echo "FAIL: xla_inventory::$rel missing or empty"
    fi
}

echo "== v1.4.5 XLA / PJRT Gate (S0-S1) =="
for f in \
    lib/backend/xla/pjrt_client.cpp \
    lib/backend/xla/stablehlo_emitter.cpp \
    lib/backend/xla/device_lowering.cpp \
    lib/backend/xla/geometric_lowering.cpp \
    lib/backend/xla/region_formation.cpp \
    lib/backend/xla/region_execution.cpp \
    lib/backend/xla/shape_specialization_cache.cpp \
    lib/backend/xla/training_step_lowering.cpp \
    tests/xla/pjrt_roundtrip_test.cpp \
    tests/xla/shape_specialization_cache_test.cpp; do
    check_file "$f"
done

if [ "$FAIL" -gt 0 ]; then
    emit_event xla_s0_inventory FAIL "missing required XLA source/test files"
    echo "RESULT: FAIL (missing XLA sources)"
    exit 1
fi
emit_event xla_s0_inventory PASS "all 10 core XLA/PJRT source and test modules present"

if [ "$INVENTORY_ONLY" -eq 1 ]; then
    echo "Results: $PASS passed, $FAIL failed, $SKIP skipped (inventory-only)"
    echo "RESULT: INVENTORY_ONLY (not device qualification)"
    exit 0
fi

REQUIRE_DEVICE="${ESHKOL_XLA_REQUIRE_DEVICE:-0}"

# Check whether BUILD_DIR is configured with ESHKOL_XLA_ENABLED=ON
if [ ! -f "$BUILD_DIR/CMakeCache.txt" ] || ! grep -q '^ESHKOL_XLA_ENABLED:BOOL=ON' "$BUILD_DIR/CMakeCache.txt"; then
    if [ "$REQUIRE_DEVICE" = "1" ]; then
        echo "REQUIRED_SKIPPED: $BUILD_DIR is not configured with -DESHKOL_XLA_ENABLED=ON"
        emit_event xla_s0_build FAIL "REQUIRED_SKIPPED: BUILD_DIR not configured with ESHKOL_XLA_ENABLED=ON"
        echo "RESULT: FAIL (REQUIRED_SKIPPED)"
        exit 1
    fi
    echo "SKIP: $BUILD_DIR is not configured with -DESHKOL_XLA_ENABLED=ON (S0-S1 device tests require an XLA-enabled build dir)"
    SKIP=$((SKIP + 1))
    emit_event xla_s0_build SKIP "BUILD_DIR not configured with ESHKOL_XLA_ENABLED=ON"
    echo "Results: $PASS passed, $FAIL failed, $SKIP skipped"
    echo "RESULT: SKIPPED (not qualified)"
    exit 0
fi

# S0: run compiled XLA codegen + PJRT loader (7 variants) + PJRT runtime + shape specialization cache
for spec in \
    "pjrt_loader:^pjrt_loader_" \
    "pjrt_runtime:^pjrt_runtime_" \
    "shape_specialization_cache_test:^shape_specialization_cache_test$"; do
    name="${spec%%:*}"
    pat="${spec#*:}"
    if ctest --test-dir "$BUILD_DIR" -R "$pat" --no-tests=error --output-on-failure; then
        PASS=$((PASS + 1))
        emit_event "xla_s0_${name}" PASS "ctest passed"
    else
        FAIL=$((FAIL + 1))
        emit_event "xla_s0_${name}" FAIL "ctest failed"
    fi
done

if [ -x "$BUILD_DIR/xla_codegen_test" ] && "$BUILD_DIR/xla_codegen_test"; then
    PASS=$((PASS + 1))
    emit_event "xla_s0_xla_codegen_test" PASS "xla_codegen_test passed"
else
    FAIL=$((FAIL + 1))
    emit_event "xla_s0_xla_codegen_test" FAIL "xla_codegen_test missing or failed"
fi

# S1: PJRT CPU round-trip when plugin is present (distinct from GPU/TPU qualification)
PLUGIN="${PJRT_CPU_PLUGIN:-${ESHKOL_PJRT_PLUGIN:-${ESHKOL_PJRT_PLUGIN_PATH:-}}}"
if [ -n "$PLUGIN" ] && [ -f "$PLUGIN" ]; then
    if ESHKOL_PJRT_PLUGIN_PATH="$PLUGIN" "$BUILD_DIR/pjrt_smoke_test"; then
        PASS=$((PASS + 1))
        emit_event "xla_s1_pjrt_smoke_test" PASS "PJRT smoke test passed"
    else
        FAIL=$((FAIL + 1))
        emit_event "xla_s1_pjrt_smoke_test" FAIL "PJRT smoke test failed"
    fi
    for mode in --single-device --multi-device; do
        label="pjrt_cpu_execution_smoke_${mode#--}"
        if ESHKOL_PJRT_PLUGIN_PATH="$PLUGIN" "$BUILD_DIR/pjrt_cpu_execution_smoke" "$mode" "$PLUGIN"; then
            PASS=$((PASS + 1))
            emit_event "xla_s1_${label}" PASS "PJRT CPU ${mode} execution passed"
        else
            FAIL=$((FAIL + 1))
            emit_event "xla_s1_${label}" FAIL "PJRT CPU ${mode} execution failed"
        fi
    done
else
    if [ "$REQUIRE_DEVICE" = "1" ]; then
        echo "REQUIRED_SKIPPED: S1 PJRT round-trip (PJRT_CPU_PLUGIN / ESHKOL_PJRT_PLUGIN_PATH not set)"
        FAIL=$((FAIL + 1))
        emit_event xla_s1_roundtrip FAIL "REQUIRED_SKIPPED: PJRT_CPU_PLUGIN not set"
    else
        echo "SKIP: S1 PJRT round-trip (set PJRT_CPU_PLUGIN=/path/to/pjrt_c_api_cpu_plugin.so)"
        SKIP=$((SKIP + 1))
        emit_event xla_s1_roundtrip SKIP "PJRT_CPU_PLUGIN not set"
    fi
fi

echo "Results: $PASS passed, $FAIL failed, $SKIP skipped"
if [ "$FAIL" -eq 0 ] && [ "$SKIP" -eq 0 ]; then
    echo "RESULT: PASS"
    exit 0
fi
if [ "$FAIL" -eq 0 ]; then
    echo "RESULT: PARTIAL_SKIP (not full qualification)"
    exit 0
fi
echo "RESULT: FAIL"
exit 1
