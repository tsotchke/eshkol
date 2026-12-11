#!/usr/bin/env python3
"""Macro expansion budgets count expansion work, not source size.

Forms and macro uses written in the source are bounded by the source size
limit. A program with more than 200000 source nodes and more than 4000 source
macro uses must compile and run under JIT and AOT, while a template-driven
blowup (one source use, exponential expansion) is still refused quickly.
"""
import argparse
import subprocess
import sys
import tempfile
import time
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--eshkol-run", required=True)
    parser.add_argument("--lib-dir", required=True)
    parser.add_argument("--work-root", type=Path, required=True)
    args = parser.parse_args()
    args.work_root.mkdir(parents=True, exist_ok=True)
    work = Path(tempfile.mkdtemp(prefix="macro-budget-", dir=args.work_root))
    failures = []

    def check(label, condition, detail=""):
        print(("PASS " if condition else "FAIL ") + label)
        if not condition:
            failures.append(label + ": " + detail[-1500:])

    body = " ".join(str(i) for i in range(1, 101))
    lines = ["(define-syntax twice (syntax-rules () ((_ e) (+ e e))))"]
    lines += [f"(define (f{n}) (list {body}))" for n in range(2000)]
    lines.append("(define total (+ " + " ".join(["(twice 1)"] * 4500) + "))")
    lines.append("(display total) (newline) (display (length (f1999))) (newline)")
    large = work / "large_source_program.esk"
    large.write_text("\n".join(lines) + "\n", encoding="utf-8")

    jit = subprocess.run([args.eshkol_run, "-r", str(large), "-L" + args.lib_dir],
                         capture_output=True, text=True, timeout=900)
    check("large source program under JIT", jit.returncode == 0 and jit.stdout.split()[-2:] == ["9000", "100"],
          jit.stdout + jit.stderr)
    binary = work / "large_source_program"
    built = subprocess.run([args.eshkol_run, "-o", str(binary), str(large), "-L" + args.lib_dir],
                           capture_output=True, text=True, timeout=900)
    check("large source program compiles AOT", built.returncode == 0, built.stderr)
    if built.returncode == 0:
        ran = subprocess.run([str(binary)], capture_output=True, text=True, timeout=120)
        check("large source program runs AOT",
              ran.returncode == 0 and ran.stdout.split()[-2:] == ["9000", "100"], ran.stdout + ran.stderr)

    blowup = work / "template_blowup.esk"
    blowup.write_text(
        "(define-syntax m1 (syntax-rules () ((_ x) (list x x x x))))\n"
        "(define-syntax m2 (syntax-rules () ((_ x) (m1 (m1 (m1 (m1 x)))))))\n"
        "(define-syntax m3 (syntax-rules () ((_ x) (m2 (m2 (m2 (m2 x)))))))\n"
        "(define-syntax m4 (syntax-rules () ((_ x) (m3 (m3 (m3 (m3 x)))))))\n"
        "(define-syntax m5 (syntax-rules () ((_ x) (m4 (m4 (m4 (m4 x)))))))\n"
        "(define-syntax m6 (syntax-rules () ((_ x) (m5 (m5 (m5 (m5 x)))))))\n"
        "(display (m6 1))\n", encoding="utf-8")
    start = time.monotonic()
    refused = subprocess.run([args.eshkol_run, "-r", str(blowup), "-L" + args.lib_dir],
                             capture_output=True, text=True, timeout=60)
    check("template blowup refused by the node budget",
          refused.returncode != 0 and refused.returncode > 0 and "budget exceeded" in refused.stderr
          and time.monotonic() - start < 30, refused.stderr)
    if failures:
        print("\n".join(failures), file=sys.stderr)
        return 1
    print("PASS macro budgets count expansion work only")
    return 0


if __name__ == "__main__":
    sys.exit(main())
