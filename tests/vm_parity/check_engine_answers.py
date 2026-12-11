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
# A program that declares thousands of parameters takes minutes to compile,
# and the AOT leg compiles it twice over; the CTest timeout is the outer bound.
parser.add_argument("--timeout", type=int, default=1200)
opts = parser.parse_args()

env = dict(os.environ, ESHKOL_VM_NO_DISASM="1", ESHKOL_JIT_CACHE="0")
framing = re.compile(r"^(?:\[ESKB\]|\[REPL\]|=== Eshkol VM|=== Execution complete ===|\s*\[compiled:)")
failures = []


def run_in_own_group(args, timeout, **kwargs):
    """subprocess.run, but the child leads its own process group and the whole
    group is stopped when the time is up.

    subprocess.run's own timeout kills the direct child only, so an engine
    that forked -- an AOT compile driving the linker, a program with children
    of its own -- left the rest reparented to init, holding a core each until
    someone noticed. The group is signalled, the leader is reaped so it leaves
    the group, and the remainder is waited for."""
    import errno as _errno
    import os as _os
    import signal as _signal
    import subprocess as _subprocess
    import time as _time

    process = _subprocess.Popen(args, start_new_session=True, **kwargs)
    pgid = process.pid

    def group_alive():
        try:
            _os.killpg(pgid, 0)
            return True
        except OSError as e:
            return e.errno != _errno.ESRCH

    def stop_group():
        try:
            _os.killpg(pgid, _signal.SIGKILL)
        except OSError as e:
            if e.errno != _errno.ESRCH:
                raise

    try:
        out, err = process.communicate(timeout=timeout)
        timed_out = False
    except _subprocess.TimeoutExpired:
        stop_group()
        out, err = process.communicate()
        timed_out = True
    finally:
        stop_group()
        deadline = _time.time() + 10.0
        while group_alive() and _time.time() < deadline:
            stop_group()
            _time.sleep(0.05)
    result = _subprocess.CompletedProcess(args, process.returncode, out, err)
    if timed_out:
        result.returncode = result.returncode or -9
    return result



def parse(answer):
    kind, _, text = answer.partition(":")
    if kind not in ("out", "raise"):
        sys.exit(f"bad answer {answer!r}: expected out:TEXT or raise:TEXT")
    return kind, text.replace("\\n", "\n")


def run(args):
    return run_in_own_group([str(a) for a in args], opts.timeout, env=env,
                            stdout=subprocess.PIPE, stderr=subprocess.PIPE)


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
    # A program the compiler refuses is expected to fail at the AOT COMPILE,
    # not at a binary that was never produced: for a `raise:` answer the
    # compile is the step whose diagnostic is checked.
    binary = Path(work) / "program"
    aot_compile = [opts.runner, source, lib, "-o", binary]
    if parse(opts.aot)[0] == "raise":
        # A refusal can come from either step: the compiler rejects the
        # program, or the compiled program raises when it runs. Whichever
        # happens, that step's diagnostic is the one checked.
        compiled = run(aot_compile)
        if compiled.returncode != 0 or not os.path.exists(binary):
            check("aot", compiled, opts.aot)
        else:
            check("aot", run([binary]), opts.aot)
    elif compile_step("aot", aot_compile):
        check("aot", run([binary]), opts.aot)
    check("vm", run([opts.vm, source]), opts.vm_answer)
    image = Path(work) / "program.eskb"
    emit = [opts.runner, "--profile", "hosted-vm", "--emit-eskb", image, source, lib]
    if parse(opts.vm_answer)[0] == "raise":
        # The bytecode engine may refuse either at emission or at execution;
        # whichever happens, the diagnostic has to carry the expected text.
        emitted = run(emit)
        if emitted.returncode != 0:
            check("vm-eskb", emitted, opts.vm_answer)
        else:
            check("vm-eskb", run([opts.vm, image]), opts.vm_answer)
    elif compile_step("vm-eskb", emit):
        check("vm-eskb", run([opts.vm, image]), opts.vm_answer)

if failures:
    print("FAIL: " + ", ".join(failures))
    sys.exit(1)
print("PASS: every engine gave its expected answer")
