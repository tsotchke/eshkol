#!/usr/bin/env bash
#
# run_pgo_pipeline.sh — Canonical one-shot PGO train/merge/use pipeline (ADR-0007 / v1.4.1).
#
# Orchestrates the complete Profile-Guided Optimization lifecycle over
# bench/pgo_corpus/*.esk:
#   1. Configure + build instrumented compiler (`-DESHKOL_PGO=generate`)
#   2. Execute canonical training workload (`bench/pgo_corpus/*.esk`, JIT + AOT)
#      collecting LLVM `.profraw` files
#   3. Merge raw profiles via `llvm-profdata merge -output=<profdata>`
#   4. Configure + build optimized compiler (`-DESHKOL_PGO=use -DESHKOL_PGO_PROFILE=<profdata>`)
#   5. Verify byte-identical JIT/AOT parity on `bench/pgo_corpus/*.esk`
#
# Usage:
#   scripts/run_pgo_pipeline.sh [--dry-run] [--work-dir DIR] [--jobs N] [--llvm-profdata PATH]
#
# In --dry-run mode, validates the corpus, toolchain discovery, and prints the
# exact deterministic command sequence without invoking cmake or ninja.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
CORPUS_DIR="$PROJECT_ROOT/bench/pgo_corpus"

DRY_RUN=0
WORK_DIR="${ESHKOL_PGO_WORK_DIR:-$PROJECT_ROOT/build-pgo}"
JOBS="${ESHKOL_PGO_JOBS:-4}"
LLVM_PROFDATA="${LLVM_PROFDATA:-}"
GENERATOR="${ESHKOL_PGO_GENERATOR:-Ninja}"

while [ "$#" -gt 0 ]; do
    case "$1" in
        --dry-run)
            DRY_RUN=1
            shift
            ;;
        --work-dir)
            WORK_DIR="$2"
            shift 2
            ;;
        --jobs)
            JOBS="$2"
            shift 2
            ;;
        --llvm-profdata)
            LLVM_PROFDATA="$2"
            shift 2
            ;;
        --generator)
            GENERATOR="$2"
            shift 2
            ;;
        -h|--help)
            sed -n '2,22p' "$0"
            exit 0
            ;;
        *)
            echo "error: unknown argument: $1" >&2
            exit 2
            ;;
    esac
done

if [ ! -d "$CORPUS_DIR" ]; then
    echo "error: canonical PGO corpus directory missing: $CORPUS_DIR" >&2
    exit 2
fi

CORPUS_FILES=()
while IFS= read -r -d '' f; do
    CORPUS_FILES+=("$f")
done < <(find "$CORPUS_DIR" -maxdepth 1 -name '*.esk' -print0 | sort -z)

if [ "${#CORPUS_FILES[@]}" -eq 0 ]; then
    echo "error: no .esk workload files found in $CORPUS_DIR" >&2
    exit 2
fi

find_llvm_profdata() {
    if [ -n "$LLVM_PROFDATA" ]; then
        printf '%s\n' "$LLVM_PROFDATA"
        return 0
    fi
    for cand in llvm-profdata llvm-profdata-21 llvm-profdata-20 llvm-profdata-19 /opt/homebrew/opt/llvm/bin/llvm-profdata /usr/local/opt/llvm/bin/llvm-profdata; do
        if command -v -- "$cand" >/dev/null 2>&1; then
            command -v -- "$cand"
            return 0
        fi
        if [ -x "$cand" ]; then
            printf '%s\n' "$cand"
            return 0
        fi
    done
    if [ "$DRY_RUN" -eq 1 ]; then
        printf '%s\n' "llvm-profdata"
        return 0
    fi
    echo "error: llvm-profdata not found (pass --llvm-profdata or set LLVM_PROFDATA)" >&2
    return 2
}

PROFDATA_BIN="$(find_llvm_profdata)"
GEN_DIR="$WORK_DIR/gen"
USE_DIR="$WORK_DIR/use"
RAW_DIR="$WORK_DIR/profraw"
MERGED_PROFDATA="$WORK_DIR/eshkol.profdata"

run_cmd() {
    if [ "$DRY_RUN" -eq 1 ]; then
        printf '[dry-run]'
        printf ' %q' "$@"
        printf '\n'
    else
        "$@"
    fi
}

echo "=== Eshkol PGO Pipeline (ADR-0007 / v1.4.1) ==="
echo "  corpus_files : ${#CORPUS_FILES[@]} (${CORPUS_DIR})"
echo "  work_dir     : ${WORK_DIR}"
echo "  profdata_bin : ${PROFDATA_BIN}"
echo "  dry_run      : ${DRY_RUN}"

# Stage 1: Configure & build instrumented compiler
run_cmd cmake -S "$PROJECT_ROOT" -B "$GEN_DIR" -G "$GENERATOR" \
    -DCMAKE_BUILD_TYPE=Release \
    -DESHKOL_PGO=generate
run_cmd cmake --build "$GEN_DIR" --target eshkol-run -j "$JOBS"

# Stage 2: Run canonical training workload (JIT + AOT)
run_cmd mkdir -p "$RAW_DIR"
for esk_file in "${CORPUS_FILES[@]}"; do
    base="$(basename "$esk_file" .esk)"
    if [ "$DRY_RUN" -eq 1 ]; then
        echo "[dry-run] LLVM_PROFILE_FILE=$RAW_DIR/${base}_jit_%p.profraw $GEN_DIR/eshkol-run -r $esk_file"
        echo "[dry-run] LLVM_PROFILE_FILE=$RAW_DIR/${base}_aot_%p.profraw $GEN_DIR/eshkol-run -O2 -o $RAW_DIR/${base}_aot $esk_file"
    else
        LLVM_PROFILE_FILE="$RAW_DIR/${base}_jit_%p.profraw" \
            ESHKOL_PATH="$PROJECT_ROOT/lib" \
            "$GEN_DIR/eshkol-run" -r "$esk_file" >/dev/null
        LLVM_PROFILE_FILE="$RAW_DIR/${base}_aot_%p.profraw" \
            ESHKOL_PATH="$PROJECT_ROOT/lib" \
            "$GEN_DIR/eshkol-run" -O2 -o "$RAW_DIR/${base}_aot" "$esk_file"
        "$RAW_DIR/${base}_aot" >/dev/null
    fi
done

# Stage 3: Merge raw profiles into a single indexed profdata file
if [ "$DRY_RUN" -eq 1 ]; then
    echo "[dry-run] $PROFDATA_BIN merge -output=$MERGED_PROFDATA $RAW_DIR/*.profraw"
else
    "$PROFDATA_BIN" merge -output="$MERGED_PROFDATA" "$RAW_DIR"/*.profraw
    if [ ! -s "$MERGED_PROFDATA" ]; then
        echo "error: merged profdata is empty: $MERGED_PROFDATA" >&2
        exit 1
    fi
fi

# Stage 4: Configure & build PGO-optimized compiler
run_cmd cmake -S "$PROJECT_ROOT" -B "$USE_DIR" -G "$GENERATOR" \
    -DCMAKE_BUILD_TYPE=Release \
    -DESHKOL_PGO=use \
    -DESHKOL_PGO_PROFILE="$MERGED_PROFDATA"
run_cmd cmake --build "$USE_DIR" --target eshkol-run -j "$JOBS"

# Stage 5: Verify byte-identical JIT/AOT parity on the PGO-optimized build
if [ "$DRY_RUN" -eq 1 ]; then
    echo "[dry-run] BUILD_DIR=$USE_DIR bash $PROJECT_ROOT/scripts/run_pgo_corpus_smoke.sh"
else
    BUILD_DIR="$USE_DIR" bash "$PROJECT_ROOT/scripts/run_pgo_corpus_smoke.sh"
fi

echo "PASS: run_pgo_pipeline"
