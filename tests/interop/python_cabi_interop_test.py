#!/usr/bin/env python3
"""
tests/interop/python_cabi_interop_test.py -- End-to-End Verification of the
Python / C-ABI Kernel Interop Bridge (`tools/python/eshkol_cabi.py`).

Verifies:
  1. Compiling an Eshkol AD + exact-arithmetic kernel via `eshkol-run --shared-lib`
     and calling it in-process via `ctypes`.
  2. Exact int64 round-trip (`require_exact=True`) with zero silent demotion.
  3. Explicit `ExactnessDemotionError` refusal when an inexact double is returned
     under `require_exact=True`.
  4. Compiler-native `derivative` and 2nd-order nested `derivative` kernels called
     directly from Python over scalar arrays.
  5. SHA-256 + ABI disk cache hit on second load (`cache_hit == True`).
"""

import argparse
import math
import sys
import tempfile
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "tools" / "python"))

from eshkol_cabi import EshkolKernelLibrary, ExactnessDemotionError  # noqa: E402

KERNEL_SRC = """
(provide exact_poly slope_cubic_sin curvature_cubic_sin inexact_half)

(define (exact_poly n)
  (+ (* n n n) (* 2 n) 1))

(define (inexact_half x)
  (* 0.5 x))

(define (f x)
  (+ (* x x x) (sin x)))

(define (slope_cubic_sin x)
  (derivative f x))

(define (curvature_cubic_sin x)
  (derivative (lambda (u) (derivative f u)) x))
"""


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--eshkol-run", required=True)
    ap.add_argument("--build-dir", required=True)
    ap.add_argument("--lib-dir", default=str(REPO_ROOT / "lib"))
    args = ap.parse_args()

    passed = 0
    failed = 0

    def check(name: str, ok: bool, detail: str = "") -> None:
        nonlocal passed, failed
        if ok:
            print(f"PASS: {name}")
            passed += 1
        else:
            print(f"FAIL: {name} {detail}")
            failed += 1

    with tempfile.TemporaryDirectory(prefix="eshkol_cabi_test_") as td:
        lib = EshkolKernelLibrary.compile(
            KERNEL_SRC,
            eshkol_run=args.eshkol_run,
            build_dir=args.build_dir,
            lib_dir=args.lib_dir,
            cache_dir=td,
        )
        check("cabi-compile-first-miss", not lib.cache_hit)

        # 1. Exact int64 arithmetic with require_exact=True
        v_exact = lib.call("exact_poly", 5, require_exact=True)
        check("cabi-exact-int64-roundtrip", isinstance(v_exact, int) and v_exact == 136, f"got={v_exact!r}")

        # 2. Silent-demotion refusal gate
        demotion_caught = False
        try:
            lib.call("inexact_half", 3.0, require_exact=True)
        except ExactnessDemotionError:
            demotion_caught = True
        check("cabi-silent-demotion-refused", demotion_caught)

        # 3. Compiler-native 1st & 2nd derivative kernels called directly from Python
        xs = [0.25, 0.5, 1.0, 2.0]
        slopes = lib.map_scalar("slope_cubic_sin", xs)
        curvs = lib.map_scalar("curvature_cubic_sin", xs)
        ok_slope = all(abs(g - (3.0 * x * x + math.cos(x))) < 1e-9 for x, g in zip(xs, slopes))
        ok_curv = all(abs(g - (6.0 * x - math.sin(x))) < 1e-9 for x, g in zip(xs, curvs))
        check("cabi-native-autodiff-slope", ok_slope, f"got={slopes}")
        check("cabi-native-nested-autodiff-curvature", ok_curv, f"got={curvs}")

        # 4. SHA-256 + ABI disk cache hit
        lib2 = EshkolKernelLibrary.compile(
            KERNEL_SRC,
            eshkol_run=args.eshkol_run,
            build_dir=args.build_dir,
            lib_dir=args.lib_dir,
            cache_dir=td,
        )
        check("cabi-sha256-cache-hit", lib2.cache_hit and lib2.call("exact_poly", 3, require_exact=True) == 34)

    print(f"Results: {passed} passed, {failed} failed")
    if failed == 0:
        print("RESULT: PASS")
        return 0
    print("RESULT: FAIL")
    return 1


if __name__ == "__main__":
    sys.exit(main())
