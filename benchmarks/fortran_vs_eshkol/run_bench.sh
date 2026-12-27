#!/usr/bin/env bash
# benchmarks/fortran_vs_eshkol/run_bench.sh -- Reproducible gfortran -O3 vs
# Eshkol -O 3 DAXPY, zero-copy tensor_view, and 512x512 DGEMM benchmarks (ADR-0066).
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"
BUILD_DIR="${1:-$REPO_ROOT/build-verify-v2}"
ESHKOL_RUN="$BUILD_DIR/eshkol-run"

WORK="$(mktemp -d "${TMPDIR:-/tmp}/eshkol_fortran_bench.XXXXXX")"
trap 'rm -rf "$WORK"' EXIT

if [ ! -x "$ESHKOL_RUN" ]; then
    echo "FAIL: eshkol-run not found at $ESHKOL_RUN" >&2
    exit 2
fi

echo "=== 1. DAXPY (N=1,000,000, 50 iters) ==="
ESHKOL_PATH="$REPO_ROOT/lib" "$ESHKOL_RUN" -O 3 -L"$BUILD_DIR" \
    "$SCRIPT_DIR/daxpy.esk" -o "$WORK/daxpy_eshkol"
"$WORK/daxpy_eshkol"

clang -O3 -march=native -I"$REPO_ROOT/inc" \
    "$SCRIPT_DIR/daxpy_view.c" "$REPO_ROOT/lib/core/tensor_view.c" \
    -o "$WORK/daxpy_view"
"$WORK/daxpy_view"

if command -v gfortran >/dev/null 2>&1; then
    gfortran -O3 -march=native "$SCRIPT_DIR/daxpy.f90" -o "$WORK/daxpy_fortran"
    "$WORK/daxpy_fortran"
fi

echo "=== 2. DGEMM (512x512, 5 iters) ==="
ESHKOL_PATH="$REPO_ROOT/lib" "$ESHKOL_RUN" -O 3 -L"$BUILD_DIR" \
    "$SCRIPT_DIR/dgemm.esk" -o "$WORK/dgemm_eshkol"
"$WORK/dgemm_eshkol"

if command -v gfortran >/dev/null 2>&1; then
    gfortran -O3 -march=native "$SCRIPT_DIR/dgemm.f90" -o "$WORK/dgemm_fortran"
    "$WORK/dgemm_fortran"
fi
