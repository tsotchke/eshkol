#!/usr/bin/env python3
"""End-to-end test for bindings/python/eshkol_cabi.py (ADR-0012 / v1.4.1)."""

from __future__ import annotations

from decimal import Decimal
from fractions import Fraction
import math
import os
import pathlib
import sys
import tempfile
import unittest

REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "bindings" / "python"))

import eshkol_cabi as esk  # noqa: E402


KERNEL_SRC = r"""
(define (cabi-add a b) (+ a b))

(define (cabi-cube-deriv x)
  (derivative (lambda (t) (* t (* t t))) x))

(define (cabi-rosenbrock-grad x y)
  (gradient
    (lambda (v)
      (let ((a (vref v 0))
            (b (vref v 1)))
        (+ (* (- 1.0 a) (- 1.0 a))
           (* 100.0 (* (- b (* a a)) (- b (* a a)))))))
    (vector x y)))

(define (cabi-greeting) "eshkol-python-cabi")

(define (cabi-make-matrix a b c d)
  (reshape (vector a b c d) 2 2))

(define (cabi-rational-sum a b) (+ a b))

(define (cabi-exact-third) (/ 1 3))

(define (cabi-exact-bignum) (expt 2 100))

(define (cabi-exact-big-rational) (/ 1 (expt 2 100)))
"""


class PythonCabiBridgeTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.compiler = esk.find_eshkol_run()
        cls.tmp = tempfile.TemporaryDirectory(prefix="eshkol_py_cabi_test_")
        cls.cache_dir = pathlib.Path(cls.tmp.name)

    @classmethod
    def tearDownClass(cls) -> None:
        cls.tmp.cleanup()

    def test_compile_call_ad_tensor_and_cache(self) -> None:
        lib = esk.compile_library(
            KERNEL_SRC,
            eshkol_run=self.compiler,
            opt_level=0,
            cache_dir=self.cache_dir,
        )
        self.assertFalse(lib.cache_hit)

        # 1. Exact integer & float roundtrip
        self.assertEqual(lib.call("cabi-add", 19, 23), 42)
        self.assertAlmostEqual(lib.call("cabi-add", 1.25, 2.5), 3.75, places=12)

        # 2. Native exact forward-mode derivative: d/dx (x^3) at x = 3.0 -> 27.0
        cube_deriv = lib.bind("cabi-cube-deriv", 1)
        self.assertAlmostEqual(cube_deriv(3.0), 27.0, places=9)
        self.assertAlmostEqual(cube_deriv(-2.0), 12.0, places=9)

        # 3. Native reverse-mode gradient returning an Eshkol tensor unpacked to Python/NumPy
        grad = lib.call("cabi-rosenbrock-grad", 1.0, 1.0, as_numpy=False)
        self.assertEqual(len(grad), 2)
        self.assertAlmostEqual(grad[0], 0.0, places=9)
        self.assertAlmostEqual(grad[1], 0.0, places=9)

        grad2 = lib.call("cabi-rosenbrock-grad", 0.0, 0.0, as_numpy=False)
        # d/dx [(1-x)^2 + 100(y-x^2)^2] at (0,0) = -2, d/dy = 0
        self.assertAlmostEqual(grad2[0], -2.0, places=9)
        self.assertAlmostEqual(grad2[1], 0.0, places=9)

        # 4. String return unpacking
        self.assertEqual(lib.call("cabi-greeting"), "eshkol-python-cabi")

        # 5. 2D tensor shape preservation
        mat = lib.call("cabi-make-matrix", 1.0, 2.0, 3.0, 4.0, as_numpy=False)
        self.assertEqual(mat, [[1.0, 2.0], [3.0, 4.0]])

        # 6. Second compile of identical source is an instant SHA-256 + ABI cache hit
        lib_cached = esk.compile_library(
            KERNEL_SRC,
            eshkol_run=self.compiler,
            opt_level=0,
            cache_dir=self.cache_dir,
        )
        self.assertTrue(lib_cached.cache_hit)
        self.assertEqual(lib_cached.path, lib.path)
        self.assertAlmostEqual(lib_cached.call("cabi-cube-deriv", 4.0), 48.0, places=9)

    def test_w5_exactness_and_silent_demotion_refusal(self) -> None:
        lib = esk.compile_library(
            KERNEL_SRC,
            eshkol_run=self.compiler,
            opt_level=0,
            cache_dir=self.cache_dir,
        )

        # 1. Exact rational return from Eshkol -> Python Fraction (0 precision loss)
        third = lib.call("cabi-exact-third")
        self.assertIsInstance(third, Fraction)
        self.assertEqual(third, Fraction(1, 3))

        # 2. Exact Fraction roundtrip Python -> Eshkol -> Python: 1/3 + 1/6 == 1/2
        half = lib.call("cabi-rational-sum", Fraction(1, 3), Fraction(1, 6))
        self.assertIsInstance(half, Fraction)
        self.assertEqual(half, Fraction(1, 2))

        # 3. Exact arbitrary-precision bignum return & roundtrip: 2^100
        big = lib.call("cabi-exact-bignum")
        self.assertIsInstance(big, int)
        self.assertEqual(big, 1 << 100)
        big_sum = lib.call("cabi-add", 1 << 100, (1 << 100) + 7)
        self.assertIsInstance(big_sum, int)
        self.assertEqual(big_sum, (1 << 101) + 7)

        # 4. Exact big rational return: 1 / 2^100
        big_rat = lib.call("cabi-exact-big-rational")
        self.assertIsInstance(big_rat, Fraction)
        self.assertEqual(big_rat, Fraction(1, 1 << 100))

        # 5. Silent-demotion refusal gate on raw pack_value
        with self.assertRaises(esk.ExactnessDemotionError):
            esk.pack_value(Fraction(1, 3))
        with self.assertRaises(esk.ExactnessDemotionError):
            esk.pack_value(Decimal("0.1"))
        with self.assertRaises(esk.ExactnessDemotionError):
            esk.pack_value(1 << 100)

        # 6. Explicit opt-in demotion succeeds cleanly
        tv_demoted = esk.pack_value(Fraction(1, 4), allow_inexact_demotion=True)
        self.assertEqual(esk.unpack_value(tv_demoted), 0.25)

        # 7. Exact NumPy boundary preserves Fraction without float64 demotion
        exact_arr = esk.to_numpy_exact([Fraction(1, 3), Fraction(2, 3)])
        if esk._np is not None:
            self.assertEqual(exact_arr.dtype, object)
            self.assertEqual(exact_arr[0], Fraction(1, 3))
        else:
            self.assertEqual(exact_arr, [Fraction(1, 3), Fraction(2, 3)])


if __name__ == "__main__":
    unittest.main(verbosity=2)
