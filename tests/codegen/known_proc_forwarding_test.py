"""Reproduce the native behavior and inspect each forwarded edge before LLVM optimization."""
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile


PROGRAM = """
(define touches 0)
(define (read-once x) (set! touches (+ touches 1)) x)
(define (step x) (+ x 1))
(define (ten x) (+ x 10))
(define (apply-op f x) (f (read-once x)))
(define (relay-one f x) (+ 0 (apply-op f x)))
(define (relay-two f x) (+ 0 (relay-one f x)))
(define (swap-loop f n x)
  (if (= n 0) x (swap-loop ten (- n 1) (relay-two f x))))
(define (make-shift d) (lambda (x) (+ x d)))
(display (relay-two step 5)) (newline)
(display (swap-loop step 3 0)) (newline)
(let ((a (make-shift 4)) (b (make-shift 7)))
  (display (relay-two a 10)) (newline)
  (display (relay-two b 10)) (newline))
(display touches) (newline)
"""
EXPECTED = "6\n21\n14\n17\n6\n"


def body(ir, name):
    found = re.search(r"^define [^\n]* @" + re.escape(name) + r"\([^\n]*\{\n(.*?)^\}",
                      ir, re.S | re.M)
    if not found:
        raise ValueError(f"missing helper {name}")
    return found[1]


def verify(compiler, work):
    source = work / "probe.esk"
    source.write_text(PROGRAM)
    env = dict(os.environ, ESHKOL_PATH=os.environ.get("ESHKOL_PATH", str(compiler.parent.parent / "lib")))
    for mode in ("off", "on"):
        flags = ["--specialize-known-procs"] if mode == "on" else []
        exe = work / mode
        subprocess.run([compiler, *flags, "-O0", "--dump-ir", "-L" + str(compiler.parent),
                        "-o", exe, source], cwd=work, env=env, check=True, timeout=90)
        out = subprocess.check_output([exe], cwd=work, env=env, text=True, timeout=30)
        if out != EXPECTED:
            raise ValueError(f"{mode} native result {out!r}")
        ir = exe.with_suffix(".ll").read_text()
        if mode == "off":
            if "@relay-two.callback.step(" in ir:
                raise ValueError("forwarding active without flag")
            continue
        chain = ["relay-two.callback.step", "relay-one.callback.step", "apply-op.callback.step"]
        for caller, callee in zip(chain, chain[1:]):
            if f"@{callee}(" not in body(ir, caller):
                raise ValueError(f"{caller} did not forward to {callee}")
        target = body(ir, chain[-1])
        if not all(token in target for token in ("icmp eq ptr", ", @step", ", null",
                                                 "br i1 %known.callback", " @step(",
                                                 " @__eshkol_native_closure_call_1(")):
            raise ValueError("missing guarded direct call or generic fallback")
        if " @__eshkol_native_closure_call_1(" not in body(ir, "apply-op"):
            raise ValueError("generic helper lost its closure fallback")
    print("two forwarded helper edges, guarded leaf, generic fallback and ordered native effects passed")


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as directory:
        verify(Path(sys.argv[1]).resolve(), Path(directory))
