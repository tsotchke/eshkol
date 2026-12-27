#!/usr/bin/env python3
"""Bidirectional Lean 4 certificate exchange for Eshkol (v1.4.1 / v2.0).

Exports exact algebraic and validated-enclosure witnesses produced by Eshkol
(`core.exact_linalg`, `core.groebner`, `math.validated_ode`,
`core.ad.rigorous_interval`) as standalone Lean 4 theorems over `Init` with
zero `sorry` and zero custom axioms, kernel-checks them with `lean`, and
verifies imported certificate receipts by canonical SHA-256 digest.

Supported certificate kinds (`schema = "eshkol-lean4-cert-v1"`):
  - `exact_linear_solve`: exact rational matrix-vector identity A * x = b
  - `interval_enclosure`: exact rational containment lo <= val <= hi
  - `groebner_cofactor_identity`: exact sparse polynomial identity f = sum_i q_i * g_i
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import pathlib
import re
import shutil
import subprocess
import sys
import tempfile
from fractions import Fraction
from typing import Any, Mapping, Sequence

SCHEMA = "eshkol-lean4-cert-v1"
RECEIPT_SCHEMA = "eshkol-lean4-receipt-v1"

_IDENT_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
_FORBIDDEN_LEAN_TOKENS = (
    re.compile(r"\bsorry\b"),
    re.compile(r"\badmit\b"),
    re.compile(r"\baxiom\b"),
    re.compile(r"\bunsafe\b"),
)


def _to_fraction(val: Any) -> Fraction:
    if isinstance(val, Fraction):
        return val
    if isinstance(val, int):
        return Fraction(val, 1)
    if isinstance(val, str):
        return Fraction(val)
    if isinstance(val, Sequence) and len(val) == 2:
        return Fraction(int(val[0]), int(val[1]))
    raise TypeError(f"Cannot convert {val!r} to exact rational")


def _lean_int(n: int) -> str:
    return f"({n} : Int)"


def _lean_rat(q: Fraction) -> str:
    return f"({_lean_int(q.numerator)}, {_lean_int(q.denominator)})"


def canonical_cert_sha256(cert: Mapping[str, Any]) -> str:
    blob = json.dumps(cert, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(blob).hexdigest()


def _validate_theorem_name(name: str) -> str:
    if not _IDENT_RE.match(name):
        raise ValueError(f"Invalid Lean theorem identifier: {name!r}")
    return name


_LEAN_RAT_PRELUDE = """\
import Init

namespace EshkolCert

abbrev Q := Int × Int

def qNorm (a : Q) : Q :=
  if a.2 < 0 then (-a.1, -a.2) else a

def qAdd (a b : Q) : Q :=
  (a.1 * b.2 + b.1 * a.2, a.2 * b.2)

def qMul (a b : Q) : Q :=
  (a.1 * b.1, a.2 * b.2)

def qEq (a b : Q) : Bool :=
  let na := qNorm a
  let nb := qNorm b
  decide (na.2 > 0 ∧ nb.2 > 0 ∧ na.1 * nb.2 = nb.1 * na.2)

def qLe (a b : Q) : Bool :=
  let na := qNorm a
  let nb := qNorm b
  decide (na.2 > 0 ∧ nb.2 > 0 ∧ na.1 * nb.2 ≤ nb.1 * na.2)

def qDot : List Q → List Q → Q
  | [], _ => (0, 1)
  | _, [] => (0, 1)
  | a :: as, b :: bs => qAdd (qMul a b) (qDot as bs)

def matVecEq : List (List Q) → List Q → List Q → Bool
  | [], _, [] => true
  | row :: rows, x, b :: bs => qEq (qDot row x) b && matVecEq rows x bs
  | _, _, _ => false

abbrev Mono := List Nat
abbrev Term := Q × Mono
abbrev Poly := List Term

def monoMul : Mono → Mono → Mono
  | [], ys => ys
  | xs, [] => xs
  | x :: xs, y :: ys => (x + y) :: monoMul xs ys

def polyMul (p q : Poly) : Poly :=
  p.foldr (fun t acc =>
    q.foldr (fun u acc2 => (qMul t.1 u.1, monoMul t.2 u.2) :: acc2) acc) []

def polyCoeffAt (p : Poly) (m : Mono) : Q :=
  p.foldr (fun t acc => if t.2 == m then qAdd t.1 acc else acc) (0, 1)

def polyMonos (p : Poly) : List Mono :=
  p.map Prod.snd

def polyEq (p q : Poly) : Bool :=
  let monos := polyMonos p ++ polyMonos q
  monos.all (fun m => qEq (polyCoeffAt p m) (polyCoeffAt q m))

def polyLinComb : List Poly → List Poly → Poly
  | [], _ => []
  | _, [] => []
  | q :: qs, g :: gs => polyMul q g ++ polyLinComb qs gs

"""


def _render_q_list(vals: Sequence[Any]) -> str:
    return "[" + ", ".join(_lean_rat(_to_fraction(v)) for v in vals) + "]"


def _render_poly(terms: Sequence[Mapping[str, Any]]) -> str:
    rendered = []
    for t in terms:
        c = _lean_rat(_to_fraction(t["coeff"]))
        exps = "[" + ", ".join(str(int(e)) for e in t["exps"]) + "]"
        rendered.append(f"({c}, {exps})")
    return "[" + ", ".join(rendered) + "]"


def export_to_lean(cert: Mapping[str, Any]) -> str:
    """Render an Eshkol certificate dict to a self-contained Lean 4 source file."""
    if cert.get("schema") != SCHEMA:
        raise ValueError(f"Unsupported certificate schema: {cert.get('schema')!r}")
    kind = cert.get("kind")
    thm = _validate_theorem_name(str(cert.get("theorem_name", "eshkol_cert")))
    digest = canonical_cert_sha256(cert)

    header = f"-- Eshkol Lean 4 Certificate ({SCHEMA})\n-- sha256: {digest}\n\n"

    if kind == "exact_linear_solve":
        A = cert["A"]
        x = cert["x"]
        b = cert["b"]
        a_str = "[" + ", ".join(_render_q_list(row) for row in A) + "]"
        x_str = _render_q_list(x)
        b_str = _render_q_list(b)
        body = (
            f"def certA : List (List Q) := {a_str}\n"
            f"def certX : List Q := {x_str}\n"
            f"def certB : List Q := {b_str}\n\n"
            f"theorem {thm} : matVecEq certA certX certB = true := by decide\n"
            f"end EshkolCert\n"
        )
        return header + _LEAN_RAT_PRELUDE + body

    if kind == "interval_enclosure":
        lo = _lean_rat(_to_fraction(cert["lo"]))
        hi = _lean_rat(_to_fraction(cert["hi"]))
        val = _lean_rat(_to_fraction(cert["value"]))
        body = (
            f"def certLo : Q := {lo}\n"
            f"def certVal : Q := {val}\n"
            f"def certHi : Q := {hi}\n\n"
            f"theorem {thm} : (qLe certLo certVal && qLe certVal certHi) = true := by decide\n"
            f"end EshkolCert\n"
        )
        return header + _LEAN_RAT_PRELUDE + body

    if kind == "groebner_cofactor_identity":
        f_str = _render_poly(cert["target"])
        qs_str = "[" + ", ".join(_render_poly(q) for q in cert["cofactors"]) + "]"
        gs_str = "[" + ", ".join(_render_poly(g) for g in cert["generators"]) + "]"
        body = (
            f"def certTarget : Poly := {f_str}\n"
            f"def certCofactors : List Poly := {qs_str}\n"
            f"def certGenerators : List Poly := {gs_str}\n\n"
            f"theorem {thm} : polyEq certTarget (polyLinComb certCofactors certGenerators) = true := by decide\n"
            f"end EshkolCert\n"
        )
        return header + _LEAN_RAT_PRELUDE + body

    raise ValueError(f"Unsupported certificate kind: {kind!r}")


def find_lean(explicit: str | None = None) -> pathlib.Path | None:
    if explicit:
        p = pathlib.Path(explicit)
        return p if p.is_file() else None
    env_lean = os.environ.get("LEAN_BIN")
    if env_lean and pathlib.Path(env_lean).is_file():
        return pathlib.Path(env_lean)
    found = shutil.which("lean")
    if found:
        return pathlib.Path(found)
    elan_lean = pathlib.Path.home() / ".elan" / "bin" / "lean"
    if elan_lean.is_file():
        return elan_lean
    return None


def verify_certificate(
    cert: Mapping[str, Any],
    *,
    lean_bin: str | None = None,
) -> dict[str, Any]:
    """Export `cert` to Lean 4, assert zero sorry/axioms, and kernel-check with `lean`."""
    lean_src = export_to_lean(cert)
    for pat in _FORBIDDEN_LEAN_TOKENS:
        if pat.search(lean_src):
            raise RuntimeError(f"Forbidden token matched in generated Lean source: {pat.pattern}")

    lean_path = find_lean(lean_bin)
    if lean_path is None:
        raise FileNotFoundError("Lean 4 binary not found in PATH or ~/.elan/bin/lean")

    ver_proc = subprocess.run([str(lean_path), "--version"], capture_output=True, text=True, check=False)
    lean_version = ver_proc.stdout.strip().splitlines()[0] if ver_proc.stdout.strip() else "unknown"

    with tempfile.TemporaryDirectory(prefix="eshkol_lean_cert_") as tmp:
        lean_file = pathlib.Path(tmp) / "Cert.lean"
        lean_file.write_text(lean_src, encoding="utf-8")
        proc = subprocess.run(
            [str(lean_path), str(lean_file)],
            capture_output=True,
            text=True,
            check=False,
        )
        ok = proc.returncode == 0
        return {
            "schema": RECEIPT_SCHEMA,
            "ok": ok,
            "kind": cert["kind"],
            "theorem_name": cert.get("theorem_name", "eshkol_cert"),
            "cert_sha256": canonical_cert_sha256(cert),
            "lean_sha256": hashlib.sha256(lean_src.encode("utf-8")).hexdigest(),
            "lean_version": lean_version,
            "stdout": proc.stdout,
            "stderr": proc.stderr,
        }


def verify_imported_receipt(receipt: Mapping[str, Any], cert: Mapping[str, Any]) -> bool:
    """Validate that an imported Lean 4 receipt binds cryptographically to `cert`."""
    if receipt.get("schema") != RECEIPT_SCHEMA:
        return False
    if receipt.get("ok") is not True:
        return False
    if receipt.get("kind") != cert.get("kind"):
        return False
    if receipt.get("cert_sha256") != canonical_cert_sha256(cert):
        return False
    expected_lean = export_to_lean(cert)
    expected_lean_sha = hashlib.sha256(expected_lean.encode("utf-8")).hexdigest()
    return receipt.get("lean_sha256") == expected_lean_sha


def main(argv: Sequence[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Eshkol <-> Lean 4 certificate exchange.")
    p.add_argument("cert_json", help="Path to eshkol-lean4-cert-v1 JSON file")
    p.add_argument("--emit-lean", help="Write generated .lean file to this path")
    p.add_argument("--verify", action="store_true", help="Kernel-check with Lean 4")
    p.add_argument("--lean-bin", default=None, help="Explicit path to lean binary")
    args = p.parse_args(argv)

    cert = json.loads(pathlib.Path(args.cert_json).read_text(encoding="utf-8"))
    lean_src = export_to_lean(cert)
    if args.emit_lean:
        pathlib.Path(args.emit_lean).write_text(lean_src, encoding="utf-8")
    if args.verify:
        receipt = verify_certificate(cert, lean_bin=args.lean_bin)
        print(json.dumps(receipt, indent=2))
        return 0 if receipt["ok"] else 1
    if not args.emit_lean:
        sys.stdout.write(lean_src)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
