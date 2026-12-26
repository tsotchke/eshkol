#!/usr/bin/env python3
"""
benchmarks/head_to_head_bench.py -- Reproducible Head-to-Head Benchmark Suite:
  Eshkol (Native AOT -O2) vs Python (in-process compute time, apples-to-apples).

Measures three axes directly addressing external comparative critiques:
  1. Compiler-Native Forward-Mode AD (200,000 evals vs Python Dual-number AD)
  2. Deterministic Memory (500,000 OALR region iterations vs Python GC list allocs)
  3. Exact Rational Telescoping Sum (2,000 steps vs Python fractions.Fraction)

Emits JSON + Markdown summary table. Zero external dependencies required.
"""
import argparse
import json
import math
import os
import subprocess
import tempfile
import time
from fractions import Fraction
from pathlib import Path


ESHKOL_AD_SRC = """
(define (f x) (+ (* x x x) (* -2.0 x x) (* 3.0 x) (sin x)))
(define t0 (current-jiffy))
(define res
  (let loop ((i 0) (acc 0.0))
    (if (= i 200000)
        acc
        (let ((x (* 0.00001 (+ i 1))))
          (loop (+ i 1) (+ acc (derivative f x)))))))
(define t1 (current-jiffy))
(display (* (/ (- t1 t0) (exact->inexact (jiffies-per-second))) 1000.0)) (display " ") (display res) (newline)
"""

ESHKOL_RSS_SRC = """
(define t0 (current-jiffy))
(define res
  (let loop ((i 0) (acc 0))
    (if (= i 500000)
        acc
        (let ((v (with-region
                   (let ((xs (list i (+ i 1) (+ i 2) (+ i 3))))
                     (+ (car xs) (cadr xs))))))
          (loop (+ i 1) (+ acc v))))))
(define t1 (current-jiffy))
(display (* (/ (- t1 t0) (exact->inexact (jiffies-per-second))) 1000.0)) (display " ") (display res) (newline)
"""

ESHKOL_RAT_SRC = """
(define t0 (current-jiffy))
(define res
  (let loop ((i 1) (acc 0))
    (if (> i 2000)
        acc
        (loop (+ i 1) (+ acc (/ 1 (* i (+ i 1))))))))
(define t1 (current-jiffy))
(display (* (/ (- t1 t0) (exact->inexact (jiffies-per-second))) 1000.0)) (display " ") (display res) (newline)
"""


def run_timed(cmd, env=None):
    t0 = time.perf_counter()
    res = subprocess.run(cmd, capture_output=True, text=True, env=env, check=True)
    dt_ms = (time.perf_counter() - t0) * 1000.0
    return dt_ms, res.stdout.strip()


def bench_eshkol(eshkol_run: Path, build_dir: Path, lib_dir: Path, tmp: Path):
    env = os.environ.copy()
    env["ESHKOL_PATH"] = str(lib_dir)
    results = {}
    for name, src in [
        ("ad_200k", ESHKOL_AD_SRC),
        ("oalr_500k", ESHKOL_RSS_SRC),
        ("exact_rat_2k", ESHKOL_RAT_SRC),
    ]:
        src_p = tmp / f"{name}.esk"
        bin_p = tmp / f"{name}_bin"
        src_p.write_text(src)
        comp_ms, _ = run_timed(
            [str(eshkol_run), "-I", str(lib_dir), "-O", "2", "-o", str(bin_p), f"-L{build_dir}", str(src_p)],
            env=env,
        )
        times = []
        out_val = ""
        for _ in range(3):
            _, stdout = run_timed([str(bin_p)], env=env)
            parts = stdout.strip().split(None, 1)
            times.append(float(parts[0]))
            out_val = parts[1] if len(parts) > 1 else ""
        times.sort()
        results[name] = {
            "compile_ms": round(comp_ms, 2),
            "median_ms": round(times[1], 3),
            "output": out_val,
        }
    return results


class Dual:
    __slots__ = ("v", "d")

    def __init__(self, v: float, d: float = 0.0):
        self.v = v
        self.d = d

    def __add__(self, o):
        if isinstance(o, Dual):
            return Dual(self.v + o.v, self.d + o.d)
        return Dual(self.v + o, self.d)

    def __mul__(self, o):
        if isinstance(o, Dual):
            return Dual(self.v * o.v, self.v * o.d + self.d * o.v)
        return Dual(self.v * o, self.d * o)

    def __rmul__(self, o):
        return Dual(o * self.v, o * self.d)


def dual_sin(x: Dual) -> Dual:
    return Dual(math.sin(x.v), math.cos(x.v) * x.d)


def bench_python():
    def py_ad():
        acc = 0.0
        for i in range(200000):
            x = Dual(0.00001 * (i + 1), 1.0)
            y = (x * x * x) + (-2.0 * (x * x)) + (3.0 * x) + dual_sin(x)
            acc += y.d
        return acc

    def py_alloc():
        acc = 0
        for i in range(500000):
            xs = [i, i + 1, i + 2, i + 3]
            acc += xs[0] + xs[1]
        return acc

    def py_rat():
        acc = Fraction(0, 1)
        for i in range(1, 2001):
            acc += Fraction(1, i * (i + 1))
        return f"{acc.numerator}/{acc.denominator}"

    out = {}
    for name, fn in [("ad_200k", py_ad), ("oalr_500k", py_alloc), ("exact_rat_2k", py_rat)]:
        times = []
        val = None
        for _ in range(3):
            t0 = time.perf_counter()
            val = fn()
            times.append((time.perf_counter() - t0) * 1000.0)
        times.sort()
        out[name] = {"median_ms": round(times[1], 3), "output": str(val)}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--eshkol-run", default="build-verify/eshkol-run")
    ap.add_argument("--build-dir", default="build-verify")
    ap.add_argument("--lib-dir", default="lib")
    ap.add_argument("--json-out", default="")
    args = ap.parse_args()

    repo = Path.cwd()
    eshkol_run = (repo / args.eshkol_run).resolve()
    build_dir = (repo / args.build_dir).resolve()
    lib_dir = (repo / args.lib_dir).resolve()

    with tempfile.TemporaryDirectory(prefix="eshkol_h2h_") as td:
        esh = bench_eshkol(eshkol_run, build_dir, lib_dir, Path(td))
    py = bench_python()

    summary = {"eshkol_aot_O2": esh, "python": py}
    if args.json_out:
        Path(args.json_out).write_text(json.dumps(summary, indent=2) + "\n")

    print("| Benchmark | Eshkol AOT -O2 (ms) | Python (ms) | Speedup |")
    print("|---|---:|---:|---:|")
    for k in ["ad_200k", "oalr_500k", "exact_rat_2k"]:
        em = esh[k]["median_ms"]
        pm = py[k]["median_ms"]
        sp = pm / em if em > 0 else 0.0
        print(f"| {k} | {em:.3f} | {pm:.3f} | {sp:.2f}x |")


if __name__ == "__main__":
    main()
