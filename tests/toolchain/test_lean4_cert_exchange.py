#!/usr/bin/env python3
"""Tests for verification/lean-kernel/cert_exchange.py (v1.4.1 / v2.0)."""

from __future__ import annotations

import copy
import pathlib
import sys
import unittest

REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "verification" / "lean-kernel"))

import cert_exchange as ce  # noqa: E402


class Lean4CertExchangeTest(unittest.TestCase):
    def _maybe_verify(self, cert: dict, expect_ok: bool) -> dict | None:
        lean_src = ce.export_to_lean(cert)
        self.assertIn("import Init", lean_src)
        self.assertNotIn("sorry", lean_src)
        self.assertNotIn("axiom", lean_src)
        if ce.find_lean() is None:
            return None
        receipt = ce.verify_certificate(cert)
        self.assertEqual(receipt["ok"], expect_ok, receipt)
        return receipt

    def test_exact_linear_solve_positive_and_negative(self) -> None:
        # [2  1] [1/3] = [5/3]
        # [1  3] [ 1 ]   [10/3]
        cert = {
            "schema": ce.SCHEMA,
            "kind": "exact_linear_solve",
            "theorem_name": "lin_solve_2x2",
            "A": [[[2, 1], [1, 1]], [[1, 1], [3, 1]]],
            "x": [[1, 3], [1, 1]],
            "b": [[5, 3], [10, 3]],
        }
        receipt = self._maybe_verify(cert, True)
        if receipt is not None:
            self.assertTrue(ce.verify_imported_receipt(receipt, cert))
            tampered = copy.deepcopy(cert)
            tampered["b"][0] = [6, 3]
            self.assertFalse(ce.verify_imported_receipt(receipt, tampered))
            self._maybe_verify(tampered, False)

    def test_interval_enclosure_positive_and_negative(self) -> None:
        cert = {
            "schema": ce.SCHEMA,
            "kind": "interval_enclosure",
            "theorem_name": "ode_exp_enclosure",
            "lo": "271828/100000",
            "value": "27182818/10000000",
            "hi": "271829/100000",
        }
        receipt = self._maybe_verify(cert, True)
        if receipt is not None:
            self.assertTrue(ce.verify_imported_receipt(receipt, cert))
            bad = copy.deepcopy(cert)
            bad["value"] = "3/1"
            self._maybe_verify(bad, False)

    def test_groebner_cofactor_identity_positive_and_negative(self) -> None:
        # Target: x^2 - y^2 = (x - y) * (x + y)
        cert = {
            "schema": ce.SCHEMA,
            "kind": "groebner_cofactor_identity",
            "theorem_name": "diff_of_squares_cofactor",
            "target": [
                {"coeff": [1, 1], "exps": [2, 0]},
                {"coeff": [-1, 1], "exps": [0, 2]},
            ],
            "cofactors": [
                [
                    {"coeff": [1, 1], "exps": [1, 0]},
                    {"coeff": [-1, 1], "exps": [0, 1]},
                ]
            ],
            "generators": [
                [
                    {"coeff": [1, 1], "exps": [1, 0]},
                    {"coeff": [1, 1], "exps": [0, 1]},
                ]
            ],
        }
        receipt = self._maybe_verify(cert, True)
        if receipt is not None:
            self.assertTrue(ce.verify_imported_receipt(receipt, cert))
            bad = copy.deepcopy(cert)
            bad["target"][1]["coeff"] = [1, 1]  # x^2 + y^2 != (x-y)(x+y)
            self._maybe_verify(bad, False)


if __name__ == "__main__":
    unittest.main(verbosity=2)
