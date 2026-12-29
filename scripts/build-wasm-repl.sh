#!/usr/bin/env bash
# build-wasm-repl.sh — build the browser REPL bundle,
# site/static/eshkol-vm.{js,wasm}, from lib/backend/vm_wasm_repl.c with the
# Emscripten SDK.
#
# The same source list and floating-point settings are used by the differential
# lane. Undefined runtime dependencies fail the link.
#
# Usage:
#   scripts/build-wasm-repl.sh                  # -> site/static/eshkol-vm.js
#   OUT=/tmp/x/eshkol-vm.js scripts/build-wasm-repl.sh
#   BUILD_DIR=build-site scripts/build-wasm-repl.sh
#
# Requires: an activated emsdk (`. $EMSDK/emsdk_env.sh`) and a CONFIGURED
# CMake build dir, whose generated/ holds eshkol/build_config.h.  Configuring
# is enough — nothing from the native build is linked.
#
# Exit: 0 built, 1 build failed or an unexpected undefined symbol, 2 misuse.

set -uo pipefail

cd "$(dirname "$0")/.." || exit 2
REPO_ROOT="$(pwd)"

# shellcheck source=./scripts/lib/wasm_vm_sources.sh
# shellcheck disable=SC1091
. "$REPO_ROOT/scripts/lib/wasm_vm_sources.sh"

BUILD_DIR="${BUILD_DIR:-build}"
case "$BUILD_DIR" in
    /*) : ;;
    *) BUILD_DIR="$REPO_ROOT/$BUILD_DIR" ;;
esac

# The normal bundle stays synchronous/JSPI-compatible.  A second
# browser bundle uses Emscripten Asyncify only on the concrete VM path that can
# reach the guest wait import.  Selective instrumentation preserves the normal asset
# size and avoids instrumenting the whole interpreter.  Callers must use
# `ccall(..., {async: true})` with the Asyncify factory.
ASYNCIFY="${ASYNCIFY:-0}"
if [[ "$ASYNCIFY" == 1 ]]; then
    EXPORT_NAME="${EXPORT_NAME:-EshkolVMAsyncify}"
    OUT="${OUT:-$REPO_ROOT/site/static/eshkol-vm-asyncify.js}"

else
    EXPORT_NAME="${EXPORT_NAME:-EshkolVM}"
    OUT="${OUT:-$REPO_ROOT/site/static/eshkol-vm.js}"
fi
MODULE_PACK_OUT="${MODULE_PACK_OUT:-$(dirname "$OUT")/eshkol-vm-modules.js}"

if ! command -v emcc >/dev/null 2>&1; then
    if [ -n "${EMSDK:-}" ] && [ -f "$EMSDK/emsdk_env.sh" ]; then
        # shellcheck disable=SC1091
        . "$EMSDK/emsdk_env.sh" >/dev/null 2>&1 || true
    fi
fi
if ! command -v emcc >/dev/null 2>&1; then
    echo "build-wasm-repl.sh: emcc not on PATH — activate emsdk first:" >&2
    echo "  . \$EMSDK/emsdk_env.sh" >&2
    exit 2
fi

if [ ! -f "$BUILD_DIR/generated/eshkol/build_config.h" ]; then
    echo "build-wasm-repl.sh: $BUILD_DIR/generated/eshkol/build_config.h not found." >&2
    echo "  lib/core/platform_runtime.cpp includes it; configure a build dir first:" >&2
    echo "  cmake -S . -B ${BUILD_DIR#$REPO_ROOT/}" >&2
    exit 2
fi

# The external pack contains the complete installed Scheme source inventory.
if ! python3 "$REPO_ROOT/scripts/generate_wasm_module_pack.py" \
        --output "$MODULE_PACK_OUT" \
        --loader-config "$BUILD_DIR/generated/vm_module_pack_identity.js"; then
    echo "build-wasm-repl.sh: failed to generate external module pack" >&2
    exit 1
fi

LOG="$(mktemp "${TMPDIR:-/var/tmp}/eshkol-wasm-repl-emcc.XXXXXX")"
trap 'rm -f -- "${LOG}"' EXIT

build_variant() {
    local OUT="$1" EXPORT_NAME="$2" variant="$3"
    local -a ASYNCIFY_FLAGS
    if [[ "$variant" == 1 ]]; then
        ASYNCIFY_FLAGS=(
            -sASYNCIFY=1
            -sASYNCIFY_STACK_SIZE=65536
            -sASYNCIFY_IMPORTS='["env.eshkol_guest_wait_ms"]'
            -sASYNCIFY_ONLY='["repl_eval","repl_session_eval","vm_run","vm_dispatch_native","vm_dispatch_native_slow","compile_and_run","run_program","run_program_at"]'
        )
    else
        ASYNCIFY_FLAGS=(-sASYNCIFY=0)
    fi
    echo "== building browser REPL bundle (emcc) -> $OUT"

    # -ffp-contract=off mirrors the project-wide setting in CMakeLists.txt and the
    #   execute-and-diff lane: native must not fuse `a*b + c` into a singly-rounded
    #   multiply-add that WebAssembly cannot reproduce, and this side states the
    #   rule rather than relying on the wasm backend's inability to contract.
    # -s STACK_SIZE=8MB because Emscripten's default C stack is 64KB while the
    #   VM's recursive parser/compiler expects the ~8MB an OS stack gives it
    #   natively.  Under-provisioning does not fail cleanly — it overflows into
    #   linear memory and corrupts results — so provision to parity.  Same value,
    #   same reason, as scripts/run_wasm_differential.sh.
    # -s ALLOW_MEMORY_GROWTH so a REPL session that outgrows the initial heap
    #   grows instead of aborting the page.
    if ! emcc -O2 -ffp-contract=off \
            --pre-js "$BUILD_DIR/generated/vm_module_pack_identity.js" \
            --pre-js "$REPO_ROOT/scripts/lib/wasm_product_modules.js" \
            --pre-js "$REPO_ROOT/scripts/lib/wasm_guest_files.js" \
            -DESHKOL_VM_PRODUCT_EMBEDDED_MODULES -DESHKOL_VM_EXTERNAL_MODULE_PACK \
            -s WASM=1 -s MODULARIZE=1 -s EXPORT_NAME="$EXPORT_NAME" \
            -s ERROR_ON_UNDEFINED_SYMBOLS=1 \
            -s EXPORTED_RUNTIME_METHODS='["ccall","cwrap","UTF8ToString","stringToNewUTF8"]' \
            -s EXPORTED_FUNCTIONS='["_malloc","_free"]' \
            -s ALLOW_MEMORY_GROWTH=1 -s INITIAL_MEMORY=67108864 -s STACK_SIZE=8388608 \
            "${ASYNCIFY_FLAGS[@]}" \
            "${ESHKOL_WASM_VM_FLAGS[@]}" \
            --js-library "$REPO_ROOT/scripts/lib/wasm_guest_wait.js" \
            -I "$REPO_ROOT/inc" -I "$BUILD_DIR/generated" -I "$REPO_ROOT/lib/backend" \
            "${ESHKOL_WASM_VM_SOURCES[@]}" \
            -o "$OUT" -lm 2> "$LOG"; then
        echo "build-wasm-repl.sh: emcc FAILED:" >&2
        tail -30 "$LOG" >&2
        exit 1
    fi

    echo "   built: $OUT ($(wc -c < "${OUT%.js}.wasm" | tr -d ' ') bytes of wasm)"
}

build_variant "$OUT" "$EXPORT_NAME" "$ASYNCIFY"

if [[ "$ASYNCIFY" == 0 ]]; then
    browser_dir="$(dirname "$OUT")"
    if [[ ! "$REPO_ROOT/web/eshkol-webgpu.js" -ef "$browser_dir/eshkol-webgpu.js" ]] &&
            ! cmp -s "$REPO_ROOT/web/eshkol-webgpu.js" "$browser_dir/eshkol-webgpu.js"; then
        cp "$REPO_ROOT/web/eshkol-webgpu.js" "$browser_dir/eshkol-webgpu.js"
    fi
    build_variant "$browser_dir/eshkol-vm-asyncify.js" EshkolVMAsyncify 1
fi
