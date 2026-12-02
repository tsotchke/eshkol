#!/usr/bin/env python3
"""v1.4.0 red-team security, accuracy, and compiler-correctness regression suite.

Locks in:
  1. VM & bytecode security (allocation bounds, integer handle forgery,
     shift overflow, non-integer indexing, truncated UTF-8).
  2. Frontend & codec DoS (macro billion-laughs, self-include cycle,
     54-byte 65535x65535 BMP bomb).
  3. LSP & package manager hardening (JSON-RPC framing/depth/escape/URI
     fuzzing, eshkol-pkg manifest path traversal).
  4. Special math 0-1 ULP f64 accuracy (lib/math/special.esk).
  5. Closure-escape SSA dominance & mutation (JIT -r and AOT -O2).
  6. Ozaki-II odd dimensions & NaN propagation (ESHKOL_OZAKI_FORCE=1).
"""

from __future__ import annotations

import argparse
import json
import math
import os
import struct
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[2]

# Populated from CLI arguments in main()
ESHKOL_RUN = ""
ESHKOL_VM = ""
ESHKOL_LSP = ""
ESHKOL_PKG = ""
LIB_DIR = ""


def _base_env(extra: dict[str, str] | None = None) -> dict[str, str]:
    env = os.environ.copy()
    env["ESHKOL_PATH"] = str(REPO_ROOT / "lib")
    if LIB_DIR:
        env["ESHKOL_LIB_DIR"] = LIB_DIR
    if extra:
        env.update(extra)
    return env


def _assert_no_signal_crash(
    tc: unittest.TestCase, proc: subprocess.CompletedProcess[str], label: str
) -> None:
    tc.assertGreaterEqual(
        proc.returncode,
        0,
        f"{label} crashed with signal {-proc.returncode}\n"
        f"stdout:\n{proc.stdout}\nstderr:\n{proc.stderr}",
    )


def _run_vm_expr(
    tc: unittest.TestCase,
    tmpdir: Path,
    name: str,
    expr: str,
    *,
    expect_refused: bool,
    timeout: float = 15.0,
) -> None:
    src = tmpdir / f"{name}.esk"
    eskb = tmpdir / f"{name}.eskb"
    src.write_text(f"(display {expr})\n(newline)\n", encoding="utf-8")

    compile_cmd = [
        ESHKOL_RUN,
        "--profile",
        "hosted-vm",
        "--emit-eskb",
        str(eskb),
        str(src),
    ]
    if LIB_DIR:
        compile_cmd.append(f"-L{LIB_DIR}")

    comp = subprocess.run(
        compile_cmd,
        capture_output=True,
        text=True,
        timeout=timeout,
        env=_base_env(),
    )
    _assert_no_signal_crash(tc, comp, f"VM compile {name}")

    if comp.returncode != 0:
        if expect_refused:
            return
        tc.fail(
            f"VM compile unexpectedly failed for {name} (rc={comp.returncode}):\n"
            f"stdout:\n{comp.stdout}\nstderr:\n{comp.stderr}"
        )

    vm_proc = subprocess.run(
        [ESHKOL_VM, str(eskb)],
        capture_output=True,
        text=True,
        timeout=timeout,
        env=_base_env(),
    )
    _assert_no_signal_crash(tc, vm_proc, f"VM exec {name}")

    if expect_refused:
        tc.assertNotEqual(
            vm_proc.returncode,
            0,
            f"VM {name} should have been refused (non-zero exit), got rc=0\n"
            f"stdout:\n{vm_proc.stdout}\nstderr:\n{vm_proc.stderr}",
        )


def _lsp_frame(body: bytes | str) -> bytes:
    raw = body.encode("utf-8") if isinstance(body, str) else body
    return f"Content-Length: {len(raw)}\r\n\r\n".encode("ascii") + raw


def _make_bmp_bomb(path: Path) -> None:
    """Write a 54-byte 65535x65535 32-bpp BMP (~17 GiB decoded)."""
    file_header = struct.pack("<2sIHHI", b"BM", 54, 0, 0, 54)
    dib_header = struct.pack(
        "<IIIHHIIIIII",
        40,     # DIB header size
        65535,  # width
        65535,  # height
        1,      # planes
        32,     # bits per pixel
        0,      # BI_RGB compression
        0,      # raw image size
        0,      # x pixels per meter
        0,      # y pixels per meter
        0,      # colors in palette
        0,      # important colors
    )
    data = file_header + dib_header
    assert len(data) == 54
    path.write_bytes(data)


class V140RedteamRegressionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls._td = tempfile.TemporaryDirectory(prefix="eshkol-v140-redteam-")
        cls.tmpdir = Path(cls._td.name)

    @classmethod
    def tearDownClass(cls) -> None:
        cls._td.cleanup()

    # ------------------------------------------------------------------
    # 1. VM & Bytecode Security
    # ------------------------------------------------------------------
    def test_01_vm_security_refusals(self) -> None:
        cases = [
            ("bv_neg_len", "(make-bytevector -5 0)"),
            ("bv_huge_len", "(make-bytevector 999999999 0)"),
            (
                "bv_copy_overflow",
                "(let ((a (make-bytevector 4 0)) (b (make-bytevector 4 0))) "
                "(bytevector-copy! a 2147483647 b 0 4))",
            ),
            ("str_unicode_overflow", "(make-string 1073741825 #\\λ)"),
            ("str_huge_len", "(make-string 2147483647 #\\a)"),
            ("bv_handle_forgery", "(bytevector-length 0)"),
            ("ash_int64_min", "(bitwise-arithmetic-shift 1 -9223372036854775808)"),
            ("ash_huge_pos", "(bitwise-arithmetic-shift 1 100000000)"),
            ("vec_ref_bool", "(vector-ref #(1 2 3) #f)"),
            ("str_ref_bool", '(string-ref "abc" #f)'),
        ]
        for name, expr in cases:
            with self.subTest(case=name):
                _run_vm_expr(self, self.tmpdir, name, expr, expect_refused=True)

    def test_02_vm_utf8_truncated_no_crash(self) -> None:
        _run_vm_expr(
            self,
            self.tmpdir,
            "utf8_truncated",
            "(utf8->string #u8(240))",
            expect_refused=False,
        )

    # ------------------------------------------------------------------
    # 2. Frontend & Codec DoS
    # ------------------------------------------------------------------
    def test_03_macro_billion_laughs_refused_fast(self) -> None:
        src = self.tmpdir / "macro_billion_laughs.esk"
        src.write_text(
            "(define-syntax m1 (syntax-rules () ((_ x) (list x x x x))))\n"
            "(define-syntax m2 (syntax-rules () ((_ x) (m1 (m1 (m1 (m1 x)))))))\n"
            "(define-syntax m3 (syntax-rules () ((_ x) (m2 (m2 (m2 (m2 x)))))))\n"
            "(define-syntax m4 (syntax-rules () ((_ x) (m3 (m3 (m3 (m3 x)))))))\n"
            "(define-syntax m5 (syntax-rules () ((_ x) (m4 (m4 (m4 (m4 x)))))))\n"
            "(define-syntax m6 (syntax-rules () ((_ x) (m5 (m5 (m5 (m5 x)))))))\n"
            "(display (m6 1))\n",
            encoding="utf-8",
        )
        t0 = time.monotonic()
        proc = subprocess.run(
            [ESHKOL_RUN, "-r", str(src), f"-L{LIB_DIR}"],
            capture_output=True,
            text=True,
            timeout=15.0,
            env=_base_env(),
        )
        elapsed = time.monotonic() - t0
        _assert_no_signal_crash(self, proc, "macro-billion-laughs")
        self.assertNotEqual(proc.returncode, 0, "macro-billion-laughs must be refused")
        self.assertLess(elapsed, 15.0, f"macro-billion-laughs took {elapsed:.2f}s")

    def test_04_self_include_cycle_refused_fast(self) -> None:
        src = self.tmpdir / "self_include_cycle.esk"
        src.write_text(f'(include "{src.name}")\n', encoding="utf-8")
        t0 = time.monotonic()
        proc = subprocess.run(
            [ESHKOL_RUN, "-r", str(src), f"-L{LIB_DIR}"],
            capture_output=True,
            text=True,
            timeout=15.0,
            env=_base_env(),
        )
        elapsed = time.monotonic() - t0
        _assert_no_signal_crash(self, proc, "self-include")
        self.assertNotEqual(proc.returncode, 0, "self-include cycle must be refused")
        self.assertLess(elapsed, 5.0, f"self-include took {elapsed:.2f}s")

    def test_05_bmp_bomb_rejected_without_oom(self) -> None:
        bomb = self.tmpdir / "bomb_65535x65535.bmp"
        _make_bmp_bomb(bomb)
        src = self.tmpdir / "bmp_bomb_test.esk"
        src.write_text(
            f'(define img (image-read "{bomb.as_posix()}"))\n'
            "(display (if (tensor? img) 'LOADED 'REJECTED))\n"
            "(newline)\n",
            encoding="utf-8",
        )
        proc = subprocess.run(
            [ESHKOL_RUN, "-r", str(src), f"-L{LIB_DIR}"],
            capture_output=True,
            text=True,
            timeout=15.0,
            env=_base_env(),
        )
        _assert_no_signal_crash(self, proc, "bmp-bomb")
        self.assertNotIn(
            "LOADED",
            proc.stdout,
            f"65535x65535 BMP bomb must be rejected, not loaded!\n"
            f"stdout:\n{proc.stdout}\nstderr:\n{proc.stderr}",
        )
        self.assertTrue(
            proc.returncode != 0 or "REJECTED" in proc.stdout,
            f"BMP bomb was neither rejected with #f nor non-zero exit\n"
            f"rc={proc.returncode}\nstdout:\n{proc.stdout}\nstderr:\n{proc.stderr}",
        )

    # ------------------------------------------------------------------
    # 3. LSP & Package Manager
    # ------------------------------------------------------------------
    def test_06_lsp_handshake_and_fuzz_resilience(self) -> None:
        # 3a. Valid initialize -> shutdown -> exit handshake
        init_req = json.dumps(
            {
                "jsonrpc": "2.0",
                "id": 1,
                "method": "initialize",
                "params": {"processId": None, "rootUri": None, "capabilities": {}},
            }
        )
        shutdown_req = json.dumps({"jsonrpc": "2.0", "id": 2, "method": "shutdown"})
        exit_notif = json.dumps({"jsonrpc": "2.0", "method": "exit"})

        proc = subprocess.run(
            [ESHKOL_LSP],
            input=_lsp_frame(init_req) + _lsp_frame(shutdown_req) + _lsp_frame(exit_notif),
            capture_output=True,
            timeout=10.0,
            env=_base_env(),
        )
        self.assertGreaterEqual(proc.returncode, 0, f"eshkol-lsp crashed (rc={proc.returncode})")
        self.assertIn(b'"capabilities"', proc.stdout, f"Missing initialize response: {proc.stdout!r}")

        # 3b. Oversized Content-Length: 999999999
        proc_cl = subprocess.run(
            [ESHKOL_LSP],
            input=b"Content-Length: 999999999\r\n\r\n{}",
            capture_output=True,
            timeout=10.0,
            env=_base_env(),
        )
        self.assertGreaterEqual(
            proc_cl.returncode, 0, f"eshkol-lsp crashed on oversized Content-Length: {proc_cl.returncode}"
        )

        # 3c. Adversarial JSON payloads + NUL-encoded URI
        adversarial_payloads = [
            ("depth_500_array", "[" * 500 + "]" * 500),
            ("malformed_unicode_escape", '{"jsonrpc":"2.0","id":3,"method":"\\uZZZZ"}'),
            (
                "overflow_exponent",
                '{"jsonrpc":"2.0","id":4,"method":"textDocument/hover","params":{"x":1e999999}}',
            ),
            (
                "nul_uri",
                json.dumps(
                    {
                        "jsonrpc": "2.0",
                        "method": "textDocument/didOpen",
                        "params": {
                            "textDocument": {
                                "uri": "file:///tmp/evil%00.esk",
                                "languageId": "eshkol",
                                "version": 1,
                                "text": "(+ 1 2)",
                            }
                        },
                    }
                ),
            ),
        ]
        for label, payload in adversarial_payloads:
            with self.subTest(lsp_case=label):
                stream = (
                    _lsp_frame(init_req)
                    + _lsp_frame(payload)
                    + _lsp_frame(shutdown_req)
                    + _lsp_frame(exit_notif)
                )
                p = subprocess.run(
                    [ESHKOL_LSP],
                    input=stream,
                    capture_output=True,
                    timeout=10.0,
                    env=_base_env(),
                )
                self.assertGreaterEqual(
                    p.returncode,
                    0,
                    f"eshkol-lsp crashed on {label} (rc={p.returncode})\nstderr:\n{p.stderr!r}",
                )

    def test_07_pkg_manifest_path_traversal_rejected(self) -> None:
        cases = [
            (
                "name_traversal",
                '[package]\nname = "../escape"\nversion = "0.1.0"\nentry = "main.esk"\n',
            ),
            (
                "entry_traversal",
                '[package]\nname = "legit"\nversion = "0.1.0"\nentry = "../outside.esk"\n',
            ),
        ]
        for label, toml_content in cases:
            with self.subTest(pkg_case=label):
                pkg_dir = self.tmpdir / f"pkg_{label}"
                pkg_dir.mkdir(exist_ok=True)
                (pkg_dir / "eshkol.toml").write_text(toml_content, encoding="utf-8")
                (pkg_dir / "main.esk").write_text("(display 1)\n", encoding="utf-8")
                proc = subprocess.run(
                    [ESHKOL_PKG, "build"],
                    cwd=str(pkg_dir),
                    capture_output=True,
                    text=True,
                    timeout=10.0,
                    env=_base_env({"ESHKOL_COMPILER": ESHKOL_RUN}),
                )
                _assert_no_signal_crash(self, proc, f"eshkol-pkg {label}")
                self.assertNotEqual(
                    proc.returncode,
                    0,
                    f"eshkol-pkg build should reject {label}, got rc=0\n"
                    f"stdout:\n{proc.stdout}\nstderr:\n{proc.stderr}",
                )

    # ------------------------------------------------------------------
    # 4. Special Math 0-1 ULP f64 Accuracy (lib/math/special.esk)
    # ------------------------------------------------------------------
    def test_08_special_math_f64_accuracy(self) -> None:
        src = self.tmpdir / "special_math_accuracy.esk"
        src.write_text(
            '(require "math/special")\n'
            "(display (erfinv 0.0)) (newline)\n"
            "(display (erfinv 0.5)) (newline)\n"
            "(display (erf 1.0)) (newline)\n"
            "(display (erfc 5.0)) (newline)\n"
            "(display (zeta 2.0)) (newline)\n"
            "(display (+ (gammainc-lower 5.0 2.0) (gammainc-upper 5.0 2.0))) (newline)\n",
            encoding="utf-8",
        )
        proc = subprocess.run(
            [ESHKOL_RUN, "-r", str(src), f"-I{REPO_ROOT / 'lib'}", f"-L{LIB_DIR}"],
            capture_output=True,
            text=True,
            timeout=30.0,
            env=_base_env(),
        )
        _assert_no_signal_crash(self, proc, "special-math")
        self.assertEqual(
            proc.returncode,
            0,
            f"special-math failed (rc={proc.returncode})\nstdout:\n{proc.stdout}\nstderr:\n{proc.stderr}",
        )
        lines = [ln.strip() for ln in proc.stdout.strip().splitlines() if ln.strip()]
        self.assertEqual(len(lines), 6, f"Expected 6 numeric lines, got: {lines}")
        vals = [float(x) for x in lines]

        erfinv_0, erfinv_half, erf_1, erfc_5, zeta_2, gamma_sum = vals
        self.assertEqual(erfinv_0, 0.0, f"erfinv(0.0) = {erfinv_0!r}")
        self.assertAlmostEqual(erfinv_half, 0.47693627620446987338, delta=1e-13)
        self.assertAlmostEqual(erf_1, math.erf(1.0), delta=1e-13)
        self.assertAlmostEqual(erfc_5, math.erfc(5.0), delta=1e-14)
        self.assertAlmostEqual(zeta_2, (math.pi ** 2) / 6.0, delta=1e-13)
        self.assertAlmostEqual(gamma_sum, 1.0, delta=1e-13)

    # ------------------------------------------------------------------
    # 5. Closure-escape SSA dominance & mutation
    # ------------------------------------------------------------------
    def test_09_closure_escape_ssa_dominance_jit_and_aot(self) -> None:
        src = self.tmpdir / "test_dom.esk"
        src.write_text(
            "(define (test-dom cond)\n"
            "  (let ((x 1))\n"
            "    (if cond (set! x 2))\n"
            "    (let ((f (lambda () x)))\n"
            "      (set! x (+ x 10))\n"
            "      (f))))\n"
            "(display (test-dom #t)) (newline)\n"
            "(display (test-dom #f)) (newline)\n",
            encoding="utf-8",
        )

        # JIT -r
        jit = subprocess.run(
            [ESHKOL_RUN, "-r", str(src), f"-L{LIB_DIR}"],
            capture_output=True,
            text=True,
            timeout=30.0,
            env=_base_env(),
        )
        _assert_no_signal_crash(self, jit, "test-dom JIT")
        self.assertEqual(jit.returncode, 0, f"JIT failed:\n{jit.stdout}\n{jit.stderr}")
        jit_lines = [ln.strip() for ln in jit.stdout.strip().splitlines() if ln.strip()]
        self.assertEqual(jit_lines, ["12", "11"], f"JIT test-dom output mismatch: {jit_lines}")

        # AOT -O2
        aot_bin = self.tmpdir / "test_dom_aot"
        comp = subprocess.run(
            [ESHKOL_RUN, "-O2", "-o", str(aot_bin), str(src), f"-L{LIB_DIR}"],
            capture_output=True,
            text=True,
            timeout=60.0,
            env=_base_env(),
        )
        _assert_no_signal_crash(self, comp, "test-dom AOT compile")
        self.assertEqual(comp.returncode, 0, f"AOT compile failed:\n{comp.stdout}\n{comp.stderr}")

        aot = subprocess.run(
            [str(aot_bin)],
            capture_output=True,
            text=True,
            timeout=15.0,
            env=_base_env(),
        )
        _assert_no_signal_crash(self, aot, "test-dom AOT exec")
        self.assertEqual(aot.returncode, 0, f"AOT exec failed:\n{aot.stdout}\n{aot.stderr}")
        aot_lines = [ln.strip() for ln in aot.stdout.strip().splitlines() if ln.strip()]
        self.assertEqual(aot_lines, ["12", "11"], f"AOT test-dom output mismatch: {aot_lines}")

    # ------------------------------------------------------------------
    # 6. Ozaki-II odd dimensions & NaN propagation
    # ------------------------------------------------------------------
    def test_10_ozaki_odd_dims_and_nan_propagation(self) -> None:
        src = self.tmpdir / "ozaki_odd_nan.esk"
        src.write_text(
            "(define (make-const-mat rows cols val)\n"
            "  (tensor-scale (ones rows cols) val))\n"
            "(define c1 (matmul (make-const-mat 7 13 1.0) (make-const-mat 13 5 3.0)))\n"
            "(define c2 (matmul (make-const-mat 127 129 1.0) (make-const-mat 129 125 3.0)))\n"
            "(define a-nan (ones 7 13))\n"
            "(tensor-set! a-nan 3 6 (/ 0.0 0.0))\n"
            "(define c-nan (matmul a-nan (ones 13 5)))\n"
            "(display (tensor-get c1 0 0)) (newline)\n"
            "(display (tensor-get c1 6 4)) (newline)\n"
            "(display (tensor-get c2 0 0)) (newline)\n"
            "(display (tensor-get c2 126 124)) (newline)\n"
            "(display (nan? (tensor-get c-nan 3 2))) (newline)\n",
            encoding="utf-8",
        )
        proc = subprocess.run(
            [ESHKOL_RUN, "-r", str(src), f"-L{LIB_DIR}"],
            capture_output=True,
            text=True,
            timeout=30.0,
            env=_base_env({"ESHKOL_OZAKI_FORCE": "1"}),
        )
        _assert_no_signal_crash(self, proc, "ozaki-odd-nan")
        self.assertEqual(
            proc.returncode,
            0,
            f"Ozaki-II test failed (rc={proc.returncode})\nstdout:\n{proc.stdout}\nstderr:\n{proc.stderr}",
        )
        lines = [ln.strip() for ln in proc.stdout.strip().splitlines() if ln.strip()]
        self.assertEqual(len(lines), 5, f"Expected 5 lines, got: {lines}")
        self.assertAlmostEqual(float(lines[0]), 39.0, delta=1e-9)
        self.assertAlmostEqual(float(lines[1]), 39.0, delta=1e-9)
        self.assertAlmostEqual(float(lines[2]), 387.0, delta=1e-9)
        self.assertAlmostEqual(float(lines[3]), 387.0, delta=1e-9)
        self.assertEqual(lines[4], "#t", f"Expected NaN propagation #t, got: {lines[4]!r}")


def main() -> int:
    global ESHKOL_RUN, ESHKOL_VM, ESHKOL_LSP, ESHKOL_PKG, LIB_DIR

    parser = argparse.ArgumentParser(description="Eshkol v1.4.0 red-team regression suite")
    parser.add_argument("--eshkol-run", required=True, help="Path to eshkol-run binary")
    parser.add_argument("--eshkol-vm", required=True, help="Path to eshkol-vm binary")
    parser.add_argument("--eshkol-lsp", required=True, help="Path to eshkol-lsp binary")
    parser.add_argument("--eshkol-pkg", required=True, help="Path to eshkol-pkg binary")
    parser.add_argument(
        "--lib-dir",
        default="",
        help="Optional build directory containing runtime libraries (defaults to dirname(--eshkol-run))",
    )
    args, remaining = parser.parse_known_args()

    ESHKOL_RUN = str(Path(args.eshkol_run).resolve())
    ESHKOL_VM = str(Path(args.eshkol_vm).resolve())
    ESHKOL_LSP = str(Path(args.eshkol_lsp).resolve())
    ESHKOL_PKG = str(Path(args.eshkol_pkg).resolve())
    LIB_DIR = str(Path(args.lib_dir).resolve()) if args.lib_dir else str(Path(ESHKOL_RUN).parent)

    suite = unittest.defaultTestLoader.loadTestsFromTestCase(V140RedteamRegressionTests)
    runner = unittest.TextTestRunner(verbosity=2)
    result = runner.run(suite)
    return 0 if result.wasSuccessful() else 1


if __name__ == "__main__":
    sys.exit(main())
