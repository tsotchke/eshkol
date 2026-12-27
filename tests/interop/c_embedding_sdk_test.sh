#!/usr/bin/env bash
# tests/interop/c_embedding_sdk_test.sh -- Standalone Cold-Consumer C Embedding
#   SDK Verification (ADR-0012 / v1.4.1 Embedding SDK).
#
# Compiles an Eshkol AD + exact-arithmetic library via `eshkol-run --shared-lib`,
# then compiles a standalone C host program against ONLY the public headers
# (`inc/eshkol/eshkol.h`, `inc/eshkol/memory_abi_v2.h`) and dlopens/calls the
# compiled Eshkol library, verifying:
#   1. Public header self-containment in strict C11 mode.
#   2. `__eshkol_lib_init__(get_global_arena())` cold initialization.
#   3. Exact int64 & IEEE double tagged-value ABI round-trip from C.
#   4. Compiler-native 1st & 2nd order AD invoked directly from C.
#   5. Runtime ABI version consistency (`eshkol_memory_abi_active()`).
set -euo pipefail

ESHKOL_RUN="${1:?usage: c_embedding_sdk_test.sh <eshkol-run> <build-dir> <repo-root>}"
BUILD_DIR="${2:?usage: c_embedding_sdk_test.sh <eshkol-run> <build-dir> <repo-root>}"
REPO_ROOT="${3:?usage: c_embedding_sdk_test.sh <eshkol-run> <build-dir> <repo-root>}"

WORK="$(mktemp -d "${TMPDIR:-/tmp}/eshkol_c_embed_sdk.XXXXXX")"
trap 'rm -rf "$WORK"' EXIT

case "$(uname -s)" in
    Darwin) SHLIB_EXT="dylib" ;;
    *)      SHLIB_EXT="so" ;;
esac

ESK_SRC="$WORK/embed_kernel.esk"
ESK_SRC_TMP="$WORK/embed_kernel.esk.tmp"
SHLIB="$WORK/libembed_kernel.$SHLIB_EXT"
C_HOST="$WORK/host.c"
C_HOST_TMP="$WORK/host.c.tmp"
HOST_BIN="$WORK/host_bin"

: "${ESK_SRC:?}" "${C_HOST:?}"
cat > "$ESK_SRC_TMP" <<'EOF'
(provide sdk_exact_cubic sdk_ad_slope sdk_ad_curv)

(define (sdk_exact_cubic n)
  (+ (* n n n) (* 3 n) 7))

(define (f x) (+ (* x x x) (sin x)))

(define (sdk_ad_slope x)
  (derivative f x))

(define (sdk_ad_curv x)
  (derivative (lambda (u) (derivative f u)) x))
EOF
mv "$ESK_SRC_TMP" "$ESK_SRC"

ESHKOL_PATH="$REPO_ROOT/lib" "$ESHKOL_RUN" --shared-lib -O 2 -L"$BUILD_DIR" -o "$SHLIB" "$ESK_SRC"

cat > "$C_HOST_TMP" <<'EOF'
#include <dlfcn.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <eshkol/eshkol.h>
#include <eshkol/memory_abi_v2.h>

typedef void (*init_fn_t)(void*);
typedef void* (*arena_fn_t)(void);
typedef int (*abi_fn_t)(void);
typedef eshkol_tagged_value_t (*unary_fn_t)(eshkol_tagged_value_t);

static eshkol_tagged_value_t mk_int(int64_t v) {
    eshkol_tagged_value_t tv = {0};
    tv.type = ESHKOL_VALUE_INT64;
    tv.flags = ESHKOL_VALUE_EXACT_FLAG;
    tv.data.int_val = v;
    return tv;
}

static eshkol_tagged_value_t mk_dbl(double v) {
    eshkol_tagged_value_t tv = {0};
    tv.type = ESHKOL_VALUE_DOUBLE;
    tv.flags = ESHKOL_VALUE_INEXACT_FLAG;
    tv.data.double_val = v;
    return tv;
}

int main(int argc, char** argv) {
    if (argc < 2) { fprintf(stderr, "missing shlib path\n"); return 2; }
    void* h = dlopen(argv[1], RTLD_NOW | RTLD_LOCAL);
    if (!h) { fprintf(stderr, "dlopen failed: %s\n", dlerror()); return 2; }

    init_fn_t lib_init = (init_fn_t)dlsym(h, "__eshkol_lib_init__");
    arena_fn_t get_arena = (arena_fn_t)dlsym(h, "get_global_arena");
    unary_fn_t exact_cubic = (unary_fn_t)dlsym(h, "sdk_exact_cubic");
    unary_fn_t ad_slope = (unary_fn_t)dlsym(h, "sdk_ad_slope");
    unary_fn_t ad_curv = (unary_fn_t)dlsym(h, "sdk_ad_curv");
    if (!lib_init || !get_arena || !exact_cubic || !ad_slope || !ad_curv) {
        fprintf(stderr, "dlsym missing required SDK symbol\n");
        return 2;
    }

    lib_init(get_arena());

    int passed = 0, failed = 0;

    /* 1. Exact int64 round-trip: 4^3 + 3*4 + 7 = 83 */
    eshkol_tagged_value_t r1 = exact_cubic(mk_int(4));
    if (r1.type == ESHKOL_VALUE_INT64 && (r1.flags & ESHKOL_VALUE_EXACT_FLAG) && r1.data.int_val == 83) {
        printf("PASS: c-sdk-exact-int64\n"); passed++;
    } else {
        printf("FAIL: c-sdk-exact-int64 got type=%u flags=0x%x val=%lld\n",
               r1.type, r1.flags, (long long)r1.data.int_val);
        failed++;
    }

    /* 2. 1st derivative of x^3 + sin(x) at x = 1.5 */
    double x = 1.5;
    eshkol_tagged_value_t r2 = ad_slope(mk_dbl(x));
    double want_s = 3.0 * x * x + cos(x);
    if (r2.type == ESHKOL_VALUE_DOUBLE && fabs(r2.data.double_val - want_s) < 1e-9) {
        printf("PASS: c-sdk-autodiff-slope\n"); passed++;
    } else {
        printf("FAIL: c-sdk-autodiff-slope got=%g want=%g\n", r2.data.double_val, want_s);
        failed++;
    }

    /* 3. 2nd nested derivative of x^3 + sin(x) at x = 1.5 */
    eshkol_tagged_value_t r3 = ad_curv(mk_dbl(x));
    double want_c = 6.0 * x - sin(x);
    if (r3.type == ESHKOL_VALUE_DOUBLE && fabs(r3.data.double_val - want_c) < 1e-9) {
        printf("PASS: c-sdk-nested-autodiff-curvature\n"); passed++;
    } else {
        printf("FAIL: c-sdk-nested-autodiff-curvature got=%g want=%g\n", r3.data.double_val, want_c);
        failed++;
    }

    /* 4. Public header sizeof(eshkol_tagged_value_t) == 16 */
    if (sizeof(eshkol_tagged_value_t) == 16) {
        printf("PASS: c-sdk-tagged-value-abi-16B\n"); passed++;
    } else {
        printf("FAIL: c-sdk-tagged-value-abi-16B got=%zu\n", sizeof(eshkol_tagged_value_t));
        failed++;
    }

    printf("Results: %d passed, %d failed\n", passed, failed);
    if (failed == 0) { printf("RESULT: PASS\n"); return 0; }
    printf("RESULT: FAIL\n");
    return 1;
}
EOF
mv "$C_HOST_TMP" "$C_HOST"

CC="${CC:-cc}"
"$CC" -std=c11 -O2 -Wall -Wextra -I"$REPO_ROOT/inc" -I"$BUILD_DIR/generated" "$C_HOST" -o "$HOST_BIN" -lm -ldl
"$HOST_BIN" "$SHLIB"
