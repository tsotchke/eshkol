#!/usr/bin/env bash
# benchmarks/fortran_vs_eshkol/run_bench.sh -- Reproducible gfortran -O3 vs
# Eshkol -O 3 DAXPY benchmark (ADR-0066 Phase 3).
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"
BUILD_DIR="${1:-$REPO_ROOT/build-verify}"
ESHKOL_RUN="$BUILD_DIR/eshkol-run"

WORK="$(mktemp -d "${TMPDIR:-/tmp}/eshkol_fortran_bench.XXXXXX")"
trap 'rm -rf "$WORK"' EXIT

if [ ! -x "$ESHKOL_RUN" ]; then
    echo "FAIL: eshkol-run not found at $ESHKOL_RUN" >&2
    exit 2
fi

echo "=== Eshkol (-O 3) ==="
ESHKOL_PATH="$REPO_ROOT/lib" "$ESHKOL_RUN" -O 3 -L"$BUILD_DIR" \
    "$SCRIPT_DIR/daxpy.esk" -o "$WORK/daxpy_eshkol"
/usr/bin/time -p "$WORK/daxpy_eshkol"

if command -v gfortran >/dev/null 2>&1; then
    echo "=== gfortran (-O3 -march=native) ==="
    gfortran -O3 -march=native "$SCRIPT_DIR/daxpy.f90" -o "$WORK/daxpy_fortran"
    /usr/bin/time -p "$WORK/daxpy_fortran"
else
    echo "INFO: gfortran not installed; skipped Fortran baseline"
fi
