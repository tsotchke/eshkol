#!/usr/bin/env python3
"""Memory guard for a `do` loop whose body builds a procedure per iteration.

Every iteration of `do` binds fresh locations (R7RS 4.2.4), so a procedure made
in the body captures that iteration's variables through a cell of its own. This
check runs such a loop under a hard memory cap and a watchdog, so a change that
makes each iteration cost materially more fails here instead of taking the
machine down.

What it does NOT yet assert is flat memory. A `do` loop has no per-iteration
arena reclamation at all: the procedure each iteration allocates is never
freed, so memory grows with the iteration count whatever the capture costs
(measured on this corpus: 2 million iterations 604 MiB, 4 million 1073 MiB; ten
million passes 2 GiB, and did so before the capture work too -- 2064 MiB at the
v1.4.0 tag). Giving `do` the iteration scope the TCO and named-let loops use
held ten million iterations at 492 MiB, but that facility's escape analysis
admits a mutating store of an iteration value into a structure its promotion
does not reach, which then reads freed arena; `--iterations 10000000` with a
small cap is the check to run once that is fixed.
"""

import argparse
import os
import platform
import resource
import subprocess
import sys
import tempfile
import threading
import time

PROGRAM = """\
;; A closure per iteration that is applied at once and never stored: it cannot
;; outlive its iteration, so the loop must run in bounded memory. The value it
;; returns is carried in a loop variable, which the iteration's scope promotes
;; out; a `set!` of a variable outside the loop would be a leak the promotion
;; does not cover, and the compiler then keeps the iteration's allocations.
(define n {iterations})
(do ((i 0 (+ i 1))
     (last 0 ((lambda () i))))
    ((= i n) (display last) (newline)))
"""


def read_rss_kb(pid):
    """Resident set size of @p pid in KiB, or None when it cannot be read."""
    if platform.system() == "Linux":
        try:
            with open("/proc/%d/statm" % pid, "r") as handle:
                pages = int(handle.read().split()[1])
            return pages * (resource.getpagesize() // 1024)
        except (OSError, ValueError, IndexError):
            return None
    try:
        out = subprocess.run(["ps", "-o", "rss=", "-p", str(pid)],
                             capture_output=True, text=True, timeout=10)
        text = out.stdout.strip()
        return int(text) if text else None
    except (OSError, ValueError, subprocess.SubprocessError):
        return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runner", required=True, help="eshkol-run executable")
    ap.add_argument("--work-dir", required=True,
                    help="durable directory for the generated program (never /tmp)")
    ap.add_argument("--iterations", type=int, default=2_000_000)
    ap.add_argument("--max-rss-mb", type=int, default=1280)
    ap.add_argument("--timeout", type=int, default=1800)
    ap.add_argument("--library-dir", default=None)
    args = ap.parse_args()

    if not os.path.isdir(args.work_dir):
        os.makedirs(args.work_dir, exist_ok=True)
    real_work = os.path.realpath(args.work_dir)
    if real_work.startswith("/tmp/") or real_work.startswith("/private/tmp/"):
        print("FAIL: --work-dir must not be in /tmp: %s" % real_work)
        return 2

    source = os.path.join(real_work, "do_closure_memory.esk")
    with open(source, "w") as handle:
        handle.write(PROGRAM.format(iterations=args.iterations))

    cap_bytes = args.max_rss_mb * 1024 * 1024
    env = dict(os.environ)
    env["ESHKOL_JIT_CACHE"] = "0"
    env["ESHKOL_MAX_HEAP"] = "%dM" % args.max_rss_mb
    env["OMP_NUM_THREADS"] = env.get("OMP_NUM_THREADS", "4")
    env["TMPDIR"] = real_work

    def limit_address_space():
        # The OS enforces the cap even if the watchdog is starved of CPU.
        # A generous multiple of the RSS cap: the JIT reserves address space
        # it never faults in, so RLIMIT_AS alone cannot be the RSS cap.
        hard_as = cap_bytes * 8
        try:
            soft, hard = resource.getrlimit(resource.RLIMIT_AS)
            if hard == resource.RLIM_INFINITY or hard > hard_as:
                resource.setrlimit(resource.RLIMIT_AS, (hard_as, hard))
        except (ValueError, OSError):
            pass

    cmd = [args.runner, "-r", source]
    if args.library_dir:
        cmd.append("-L" + args.library_dir)

    started = time.time()
    proc = subprocess.Popen(cmd, cwd=real_work, env=env,
                            stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                            text=True, preexec_fn=limit_address_space)

    peak = {"kb": 0, "capped": False}

    def watchdog():
        while proc.poll() is None:
            rss = read_rss_kb(proc.pid)
            if rss is not None:
                peak["kb"] = max(peak["kb"], rss)
                if rss > args.max_rss_mb * 1024:
                    peak["capped"] = True
                    proc.kill()
                    return
            time.sleep(0.25)

    watcher = threading.Thread(target=watchdog, daemon=True)
    watcher.start()

    try:
        output = proc.communicate(timeout=args.timeout)[0] or ""
    except subprocess.TimeoutExpired:
        proc.kill()
        output = proc.communicate()[0] or ""
        print("FAIL: timeout after %ds (%d iterations)" % (args.timeout, args.iterations))
        return 1

    watcher.join(timeout=5)
    elapsed = time.time() - started
    peak_mb = peak["kb"] / 1024.0

    if peak["capped"]:
        print("FAIL: memory-cap — peak RSS %.0f MiB passed the %d MiB cap at %d iterations"
              % (peak_mb, args.max_rss_mb, args.iterations))
        print(output[-2000:])
        return 1
    if proc.returncode != 0:
        print("FAIL: exit %s at %d iterations (peak RSS %.0f MiB)"
              % (proc.returncode, args.iterations, peak_mb))
        print(output[-2000:])
        return 1
    expected = str(args.iterations - 1)
    if expected not in output:
        print("FAIL: expected the last iteration's value %s in the output" % expected)
        print(output[-2000:])
        return 1

    print("PASS: do-loop closure memory within budget — %d iterations, peak RSS %.0f MiB "
          "(cap %d MiB), %.1fs" % (args.iterations, peak_mb, args.max_rss_mb, elapsed))
    return 0


if __name__ == "__main__":
    sys.exit(main())
