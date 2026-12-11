"""Compile a procedure with many parameters and hold the compiler to a budget.

usage: check_compile_budget.py RUNNER WORKDIR --params N [N ...]
           --max-seconds S --max-rss-mb M [--expect-refusal TEXT]

A call through a procedure value dispatches on the callee's arity, one arm per
arity, so the cost of a wide call is quadratic in the number of arms and linear
in everything else. This check pins that: for each parameter count it compiles
a program that both defines and applies a procedure of that width, and fails if
its peak resident set passes --max-rss-mb. --max-seconds is a reference time
that is reported when exceeded rather than asserted, because these compiles
share a machine with the rest of the suite. With --expect-refusal the compile must instead fail with that
text in its diagnostic, and the budget still applies -- a refusal has to be
cheap too.

Peak memory is measured with getrusage(RUSAGE_CHILDREN), which counts the
compiler process this check waits for.
"""
import argparse
import os
import resource
import subprocess
import sys
import time
from pathlib import Path

parser = argparse.ArgumentParser()
parser.add_argument("runner")
parser.add_argument("workdir")
parser.add_argument("--params", type=int, nargs="+", required=True)
parser.add_argument("--max-seconds", type=float, required=True)
parser.add_argument("--max-rss-mb", type=float, required=True)
parser.add_argument("--expect-refusal", default="")
opts = parser.parse_args()

RSS_SCALE = 1.0 if sys.platform == "darwin" else 1024.0  # ru_maxrss: bytes vs KiB


def peak_rss_mb():
    return resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss * RSS_SCALE / (1024.0 * 1024.0)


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


def program(n):
    params = " ".join(f"p{i}" for i in range(n))
    args = " ".join(str(i) for i in range(n))
    return (f"(define wide (lambda ({params}) (+ p0 p{n - 1})))\n"
            f"(display (wide {args}))\n(newline)\n")


work = Path(opts.workdir)
work.mkdir(parents=True, exist_ok=True)
# CTest shows a passing test's output only in Testing/Temporary/LastTest.log,
# so the measurements are also written where they can be read directly.
report = (work / "compile-budget-report.txt").open("w")
env = dict(os.environ, ESHKOL_JIT_CACHE="0")
failures = []

for n in opts.params:
    source = work / f"params{n}.esk"
    source.write_text(program(n))
    before = peak_rss_mb()
    start = time.time()
    done = run_in_own_group([opts.runner, "-c", "-o", str(work / f"params{n}.o"), str(source)],
                            max(60.0, opts.max_seconds * 4), env=env,
                            stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    secs = time.time() - start
    rss = max(peak_rss_mb(), before)
    text = done.stdout.decode("utf-8", "replace")
    measurement = (f"params={n}: exit {done.returncode} in {secs:.1f}s, peak RSS "
                   f"{rss:.0f} MiB (reference {opts.max_seconds:.0f}s / budget "
                   f"{opts.max_rss_mb:.0f} MiB)")
    print(measurement)
    report.write(measurement + "\n")
    report.flush()
    if secs > opts.max_seconds:
        # Reported, not asserted: these compiles run beside the rest of the
        # suite, and the same program has been measured five times slower
        # under load than idle. The runaway bound is the test's own timeout;
        # the assertion here is the memory one below, which does not move
        # with load.
        note = (f"NOTE: params={n}: compile took {secs:.1f}s, over the "
                f"{opts.max_seconds:.0f}s reference time")
        print(note)
        report.write(note + "\n")
        report.flush()
    if rss > opts.max_rss_mb:
        failures.append(f"params={n}: peak RSS {rss:.0f} MiB, over the {opts.max_rss_mb:.0f} MiB budget")
    if opts.expect_refusal:
        if done.returncode == 0:
            failures.append(f"params={n}: the compiler accepted a declaration it must refuse")
        elif opts.expect_refusal not in text:
            failures.append(f"params={n}: refused without the expected diagnostic: {text[-400:]!r}")
    elif done.returncode != 0:
        failures.append(f"params={n}: compile failed: {text[-400:]!r}")

if failures:
    for f in failures:
        print("FAIL: " + f)
    sys.exit(1)
report.write("PASS\n")
report.close()
print(f"measurements written to {work / 'compile-budget-report.txt'}")
print("PASS: every parameter count compiled within its memory budget")
