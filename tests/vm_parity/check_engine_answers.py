"""Run one program on the JIT, AOT and bytecode VM engines and check each
engine against its own expected answer.

usage: check_engine_answers.py RUNNER VM SOURCE WORKDIR
           --jit ANSWER --aot ANSWER --vm ANSWER

ANSWER is either `out:TEXT`, the complete standard output with `\\n` for
newlines, or `raise:TEXT`, a nonzero exit whose diagnostic contains TEXT.
The VM answer is checked on both VM entry points: the source compiler and an
`.eskb` image emitted by the native driver.
"""
import argparse
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile

parser = argparse.ArgumentParser()
parser.add_argument("runner")
parser.add_argument("vm")
parser.add_argument("source")
parser.add_argument("workdir")
parser.add_argument("--jit", required=True)
parser.add_argument("--aot", required=True)
parser.add_argument("--vm", dest="vm_answer", required=True)
parser.add_argument("--timeout", type=int, default=300)
opts = parser.parse_args()

env = dict(os.environ, ESHKOL_VM_NO_DISASM="1", ESHKOL_JIT_CACHE="0")
framing = re.compile(r"^(?:\[ESKB\]|\[REPL\]|=== Eshkol VM|=== Execution complete ===|\s*\[compiled:)")
failures = []


def parse(answer):
    kind, _, text = answer.partition(":")
    if kind not in ("out", "raise"):
        sys.exit(f"bad answer {answer!r}: expected out:TEXT or raise:TEXT")
    return kind, text.replace("\\n", "\n")


def run(args):
    return subprocess.run([str(a) for a in args], env=env, stdout=subprocess.PIPE,
                          stderr=subprocess.PIPE, timeout=opts.timeout)


def check(engine, result, answer):
    kind, text = parse(answer)
    stdout = result.stdout.decode("utf-8", "replace")
    stderr = result.stderr.decode("utf-8", "replace")
    out = "".join(line for line in stdout.splitlines(keepends=True) if not framing.match(line))
    if kind == "out":
        ok = result.returncode == 0 and out == text
    else:
        ok = result.returncode != 0 and (text in stderr or text in stdout)
    status = "PASS" if ok else "FAIL"
    print(f"{status}: {engine}: exit {result.returncode}")
    if not ok:
        failures.append(engine)
        print(f"  expected {kind}: {text!r}")
        print(f"  stdout: {out[-1500:]!r}")
        print(f"  stderr: {stderr[-1500:]!r}")


def compile_step(engine, args):
    result = run(args)
    if result.returncode != 0:
        failures.append(engine)
        print(f"FAIL: {engine}: compile exit {result.returncode}")
        print(f"  stderr: {result.stderr.decode('utf-8', 'replace')[-1500:]!r}")
        return False
    return True


source = Path(opts.source).resolve()
os.makedirs(opts.workdir, exist_ok=True)
with tempfile.TemporaryDirectory(prefix=source.stem + "-", dir=opts.workdir) as work:
    lib = "-L" + str(Path(opts.runner).parent)
    check("jit", run([opts.runner, "-r", source, lib]), opts.jit)
    binary = Path(work) / "program"
    if compile_step("aot", [opts.runner, source, lib, "-o", binary]):
        check("aot", run([binary]), opts.aot)
    check("vm", run([opts.vm, source]), opts.vm_answer)
    image = Path(work) / "program.eskb"
    if compile_step("vm-eskb", [opts.runner, "--profile", "hosted-vm", "--emit-eskb", image, source, lib]):
        check("vm-eskb", run([opts.vm, image]), opts.vm_answer)

if failures:
    print("FAIL: " + ", ".join(failures))
    sys.exit(1)
print("PASS: every engine gave its expected answer")
