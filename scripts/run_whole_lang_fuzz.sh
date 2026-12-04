#!/usr/bin/env bash
# run_whole_lang_fuzz.sh — whole-language 8-way differential + metamorphic +
# resilience suite with SDNC-guided adaptive sampling.
#
# Thin wrapper, so the suite can be an ICC `action:` and a
# scripts/run_icc_smoke.sh probe with a stable command line. All logic lives in
# scripts/run_whole_lang_fuzz.py; the generator is scripts/gen_whole_lang_fuzz.py
# and the adaptive controller is tests/fuzz/sdnc_fuzz_guide.esk.
#
# With no arguments this runs the short confidence check (one round, the native
# and WebAssembly-in-Node oracles). Any argument is passed straight through, so
# every harness flag stays available.
#
# Usage:
#   scripts/run_whole_lang_fuzz.sh                       # smoke
#   scripts/run_whole_lang_fuzz.sh --rounds 4 --per-round 50
#   scripts/run_whole_lang_fuzz.sh --chrome               # add real-browser WASM
#   BUILD_DIR=/path/to/build scripts/run_whole_lang_fuzz.sh
#
# Environment:
#   BUILD_DIR   build tree holding eshkol-run and eshkol-vm-standalone-test
#               (default: ./build)
#   SEED        corpus seed (default: 20261127)
#
# Trace: scripts/icc_traces/whole_lang_fuzz.jsonl (kind=runtime_event)
# Evidence + minimised reproducers: artifacts/whole-lang-fuzz/
set -u

cd "$(dirname "$0")/.."
REPO_ROOT="$(pwd)"

BUILD_DIR="${BUILD_DIR:-build}"
SEED="${SEED:-20261127}"
HARNESS="$REPO_ROOT/scripts/run_whole_lang_fuzz.py"

if [ ! -x "$BUILD_DIR/eshkol-run" ] && [ ! -x "$BUILD_DIR/eshkol-vm-standalone-test" ]; then
    echo "run_whole_lang_fuzz.sh: no engine found under '$BUILD_DIR'" >&2
    echo "  build the project first, or set BUILD_DIR to a tree that has one" >&2
    exit 2
fi

if [ "$#" -eq 0 ]; then
    exec python3 "$HARNESS" --build-dir "$BUILD_DIR" --seed "$SEED" --smoke
fi

exec python3 "$HARNESS" --build-dir "$BUILD_DIR" --seed "$SEED" "$@"
