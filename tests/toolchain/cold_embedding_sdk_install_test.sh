#!/usr/bin/env bash
# cold_embedding_sdk_install_test.sh — v1.4.1 Packaged Embedding SDK gate.
#
# Installs the built Eshkol tree into an isolated temporary prefix via
# `cmake --install`, verifies all required headers, archives, CMake modules,
# and pkg-config descriptors are staged, then configures, builds, and executes
# a completely independent cold downstream CMake consumer project using
# `find_package(Eshkol REQUIRED)` against BOTH `Eshkol::eshkol` (tensor_view C
# ABI) and `Eshkol::ffi` (in-process JIT embedding).

set -euo pipefail

BUILD_DIR="${1:?usage: $0 <build-dir>}"
WORK_DIR="$(mktemp -d "${TMPDIR:-/tmp}/eshkol-cold-sdk-XXXXXX")"
trap 'rm -rf "$WORK_DIR"' EXIT

PREFIX="$WORK_DIR/prefix"
CONSUMER_SRC="$WORK_DIR/consumer"
CONSUMER_BLD="$WORK_DIR/consumer-build"

echo "[cold-sdk] installing $BUILD_DIR -> $PREFIX"
cmake --install "$BUILD_DIR" --prefix "$PREFIX" >/dev/null

# 1. Verify required installed SDK surface
required_files=(
    "bin/eshkol-run"
    "include/eshkol/eshkol_ffi.h"
    "include/eshkol/core/tensor_view.h"
    "include/eshkol/frontend/module_interface.h"
    "include/eshkol/frontend/interop_emit.h"
    "include/eshkol/types/witness_reflection.h"
    "include/eshkol/types/post_cubical.h"
    "include/eshkol/backend/vm.h"
    "lib/eshkol/libeshkol-runtime.a"
    "lib/eshkol/libeshkol-evaluator-compiler.a"
    "lib/eshkol/libeshkol-repl-lib.a"
    "lib/eshkol/libeshkol-vm.a"
    "lib/eshkol/stdlib.o"
    "lib/eshkol/stdlib.bc"
    "share/eshkol/cmake/FindEshkol.cmake"
    "share/eshkol/cmake/EshkolCompile.cmake"
    "share/eshkol/cmake/EshkolFfiLink.cmake"
    "lib/pkgconfig/eshkol.pc"
    "lib/pkgconfig/eshkol-ffi.pc"
)
for rel in "${required_files[@]}"; do
    if [[ ! -f "$PREFIX/$rel" ]]; then
        echo "FAIL: missing installed SDK artifact: $rel" >&2
        exit 1
    fi
done
echo "[cold-sdk] PASS: all ${#required_files[@]} SDK artifacts installed"

# 2. Build & run an isolated cold consumer using find_package(Eshkol REQUIRED)
mkdir -p "$CONSUMER_SRC"
cat > "$CONSUMER_SRC/CMakeLists.txt" <<'CMAKE_EOF'
cmake_minimum_required(VERSION 3.20)
project(cold_eshkol_sdk_consumer LANGUAGES C CXX)
set(CMAKE_C_STANDARD 11)
set(CMAKE_CXX_STANDARD 20)

find_package(Eshkol REQUIRED)
if(NOT Eshkol_FFI_FOUND)
  message(FATAL_ERROR "Eshkol_FFI_FOUND is FALSE — Embedding SDK incomplete")
endif()

add_executable(cold_tensor_view_consumer tensor_view_consumer.c)
target_link_libraries(cold_tensor_view_consumer PRIVATE Eshkol::eshkol)

add_executable(cold_ffi_consumer ffi_consumer.c)
target_link_libraries(cold_ffi_consumer PRIVATE Eshkol::ffi)
CMAKE_EOF

cat > "$CONSUMER_SRC/tensor_view_consumer.c" <<'C_EOF'
#include <eshkol/core/tensor_view.h>
#include <math.h>
#include <stdio.h>

int main(void) {
    double x[4] = {1.0, 2.0, 3.0, 4.0};
    double y[4] = {10.0, 20.0, 30.0, 40.0};
    int64_t shape[1] = {4};
    eshkol_tensor_view_t vx, vy;
    if (!eshkol_view_init_c_order(&vx, x, ESHKOL_VIEW_F64, 1, shape, ESHKOL_VIEW_FLAG_READONLY)) return 1;
    if (!eshkol_view_init_c_order(&vy, y, ESHKOL_VIEW_F64, 1, shape, 0)) return 2;
    if (!eshkol_view_daxpy_1d(2.0, &vx, &vy)) return 3;
    double dot = eshkol_view_dot_1d(&vx, &vy);
    /* y = [12, 24, 36, 48], dot(x, y) = 12 + 48 + 108 + 192 = 360 */
    if (fabs(dot - 360.0) > 1e-12) {
        fprintf(stderr, "FAIL: unexpected dot=%.12g\n", dot);
        return 5;
    }
    printf("PASS: cold_tensor_view_consumer dot=%.1f\n", dot);
    return 0;
}
C_EOF

cat > "$CONSUMER_SRC/ffi_consumer.c" <<'C_EOF'
#include <eshkol/eshkol_ffi.h>
#include <math.h>
#include <stdio.h>

int main(void) {
    eshkol_ffi_context_t* ctx = eshkol_ffi_init();
    if (!ctx) {
        fprintf(stderr, "FAIL: eshkol_ffi_init() returned NULL: %s\n",
                eshkol_ffi_last_error() ? eshkol_ffi_last_error() : "(none)");
        return 1;
    }
    double val = 0.0;
    if (eshkol_ffi_eval_double(ctx, "(+ 20 22)", &val) != 0) {
        fprintf(stderr, "FAIL: eshkol_ffi_eval_double failed: %s\n",
                eshkol_ffi_last_error());
        eshkol_ffi_shutdown(ctx);
        return 2;
    }
    eshkol_ffi_shutdown(ctx);
    if (fabs(val - 42.0) > 1e-12) {
        fprintf(stderr, "FAIL: expected 42.0, got %.12g\n", val);
        return 3;
    }
    printf("PASS: cold_ffi_consumer eval=%.1f\n", val);
    return 0;
}
C_EOF

cmake -S "$CONSUMER_SRC" -B "$CONSUMER_BLD" \
    -DCMAKE_MODULE_PATH="$PREFIX/share/eshkol/cmake" \
    -DEshkol_ROOT="$PREFIX" >/dev/null
cmake --build "$CONSUMER_BLD" -j2 >/dev/null

"$CONSUMER_BLD/cold_tensor_view_consumer"
(
    cd "$WORK_DIR"
    FFI_ERR="$WORK_DIR/cold_ffi_consumer.stderr"
    if ! ESHKOL_LIB_DIR="$PREFIX/lib/eshkol" \
         ESHKOL_PATH="$PREFIX/share/eshkol/lib" \
         ESHKOL_STDLIB_PATH="$PREFIX/lib/eshkol/stdlib.bc" \
         "$CONSUMER_BLD/cold_ffi_consumer" 2>"$FFI_ERR"; then
        rc=$?
        echo "FAIL: cold_ffi_consumer exited with status $rc:" >&2
        cat "$FFI_ERR" >&2
        exit "$rc"
    fi
    if grep -E "error:|Module not found:|Cellar/eshkol/1\.4\.0" "$FFI_ERR" >/dev/null 2>&1; then
        echo "FAIL: cold_ffi_consumer emitted unexpected errors or resolved stale system stdlib:" >&2
        cat "$FFI_ERR" >&2
        exit 1
    fi
)
echo "RESULT: PASS (cold_embedding_sdk_install_test)"
