#!/usr/bin/env bash
# tests/toolchain/cli_eski_interop_test.sh -- End-to-end CLI verification for
#   --emit-interface (.eski), --emit-c-header (.h), and --emit-fortran-mod (.f90).
set -euo pipefail

ESHKOL_RUN="${1:?usage: cli_eski_interop_test.sh <eshkol-run> <repo-root>}"
REPO_ROOT="${2:?usage: cli_eski_interop_test.sh <eshkol-run> <repo-root>}"

WORK="$(mktemp -d "${TMPDIR:-/tmp}/eshkol_cli_eski.XXXXXX")"
trap 'rm -rf "$WORK"' EXIT

SRC="$WORK/sample_kernel.esk"
SRC_TMP="$WORK/sample_kernel.esk.tmp"
ESKI="$WORK/sample_kernel.eski"
HDR="$WORK/sample_kernel.h"
F90="$WORK/sample_kernel.f90"
OBJ="$WORK/sample_kernel.o"

cat > "$SRC_TMP" <<'EOF'
(provide scale_add)
(define (scale_add a x)
  (+ (* a x) 1.0))
EOF
mv "$SRC_TMP" "$SRC"

ESHKOL_PATH="$REPO_ROOT/lib" "$ESHKOL_RUN" --no-stdlib -c \
    --emit-interface "$ESKI" \
    --emit-c-header "$HDR" \
    --emit-fortran-mod "$F90" \
    -o "$OBJ" "$SRC"

[ -s "$ESKI" ] || { echo "FAIL: .eski not emitted" >&2; exit 1; }
[ -s "$HDR" ] || { echo "FAIL: C header not emitted" >&2; exit 1; }
[ -s "$F90" ] || { echo "FAIL: Fortran module not emitted" >&2; exit 1; }

grep -q "eshkol_tagged_value_t scale_add(" "$HDR" || { echo "FAIL: C header missing scale_add" >&2; exit 1; }
grep -q "eshkol/core/tensor_view.h" "$HDR" || { echo "FAIL: C header missing tensor_view.h" >&2; exit 1; }
grep -q "use, intrinsic :: iso_c_binding" "$F90" || { echo "FAIL: Fortran mod missing iso_c_binding" >&2; exit 1; }
grep -q 'bind(C, name="scale_add")' "$F90" || { echo "FAIL: Fortran mod missing bind(C) scale_add" >&2; exit 1; }

# Live --use-interface consumption + --hir-verify Danos-Regnier proof-net check
ESHKOL_PATH="$REPO_ROOT/lib" "$ESHKOL_RUN" --no-stdlib --hir-verify --use-interface "$ESKI" -c -o "$WORK/sample_use.o" "$SRC"

# Negative control: corrupted .eski checksum must fail closed
cp "$ESKI" "$WORK/corrupt.eski"
printf '\xff\xff\xff\xff' >> "$WORK/corrupt.eski"
if ESHKOL_PATH="$REPO_ROOT/lib" "$ESHKOL_RUN" --no-stdlib --use-interface "$WORK/corrupt.eski" -c -o "$WORK/bad.o" "$SRC" 2>/dev/null; then
    echo "FAIL: corrupted .eski was accepted by --use-interface" >&2
    exit 1
fi

echo "PASS: cli-emit-eski-c-header-fortran-mod-and-use-interface"
echo "RESULT: PASS"
