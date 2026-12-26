#!/usr/bin/env bash
# scripts/run_pgo_build.sh -- Canonical One-Shot PGO Training + llvm-profdata Merge
# (ROADMAP.md v1.4.1).
#
# Usage:
#   bash scripts/run_pgo_build.sh <eshkol-run-bin> <build-dir> [out-profdata]
set -euo pipefail

ESHKOL_RUN="${1:-build-verify/eshkol-run}"
BUILD_DIR="${2:-build-verify}"
OUT_PROFDATA="${3:-${BUILD_DIR}/eshkol_pgo.profdata}"
WORKLOAD="benchmarks/pgo_workload.esk"

if [[ ! -x "${ESHKOL_RUN}" ]]; then
  echo "ERROR: eshkol-run not executable at ${ESHKOL_RUN}" >&2
  exit 1
fi

LLVM_PROFDATA=""
for cand in /opt/homebrew/opt/llvm@21/bin/llvm-profdata llvm-profdata-21 llvm-profdata; do
  if command -v "${cand}" >/dev/null 2>&1; then
    LLVM_PROFDATA="$(command -v "${cand}")"
    break
  fi
done
if [[ -z "${LLVM_PROFDATA}" ]]; then
  echo "ERROR: llvm-profdata not found in PATH or Homebrew LLVM 21" >&2
  exit 1
fi

TMP_DIR="$(mktemp -d)"
cleanup() {
  rm -rf -- "${TMP_DIR}"
}
trap cleanup EXIT

PROFRAW_PATTERN="${TMP_DIR}/eshkol-%p.profraw"
OUT_BIN="${TMP_DIR}/pgo_workload_bin"

echo "[pgo] Compiling canonical workload: ${WORKLOAD}"
ESHKOL_PATH="${PWD}/lib" "${ESHKOL_RUN}" -I "${PWD}/lib" -O 2 \
  -o "${OUT_BIN}" -L"${BUILD_DIR}" "${WORKLOAD}"

echo "[pgo] Running canonical workload under LLVM_PROFILE_FILE"
LLVM_PROFILE_FILE="${PROFRAW_PATTERN}" "${OUT_BIN}"

shopt -s nullglob
PROFRAWS=("${TMP_DIR}"/*.profraw)
if (( ${#PROFRAWS[@]} > 0 )); then
  "${LLVM_PROFDATA}" merge -output="${OUT_PROFDATA}" "${PROFRAWS[@]}"
  echo "[pgo] Merged ${#PROFRAWS[@]} profraw file(s) -> ${OUT_PROFDATA}"
else
  echo "[pgo] Workload verified (compiler not instrumented with -fprofile-instr-generate; pass -DESHKOL_PGO_GENERATE=ON to emit .profraw)"
fi
echo "PASS: run_pgo_build"
