#!/usr/bin/env python3
"""End-to-end test for bindings/python/eshkol_cabi.py (ADR-0012 / v1.4.1)."""

from __future__ import annotations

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


if __name__ == "__main__":
    unittest.main(verbosity=2)
