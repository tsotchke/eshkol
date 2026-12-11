#!/usr/bin/env python3
"""run_vm_diff_sweep.py: generative JIT / AOT / VM differential sweep.

Generates programs with scripts/gen_vm_diff_sweep.py (pure function of
(seed, index)) and runs each one on four engine paths:

  jit      eshkol-run -r prog.esk
  aot      eshkol-run prog.esk -o prog.bin && ./prog.bin
  vm-src   eshkol-vm-standalone-test prog.esk
  vm-eskb  eshkol-run --profile hosted-vm --emit-eskb prog.eskb prog.esk
           && eshkol-vm-standalone-test prog.eskb

Each program is classified as one of
  agree        every engine printed the same result lines
  vm-differs   jit == aot, one or both VM paths printed different values
  aot-differs  jit == VM paths, aot differs
  jit-differs  aot == VM paths, jit differs
  native-error jit and aot fail the same way while the VM paths complete
  crash        an engine died on a signal while another engine completed
  timeout      an engine exceeded the per-run time limit while another finished
  invalid      no engine completed (a generator defect; counted, not a finding)
  memory-cap   an engine passed the --max-rss-mb ceiling and was killed
  vm-error / aot-error / jit-error  that engine failed while the others agreed
  mixed        any other disagreement pattern

For every non-agreeing program the harness isolates the first disagreeing
result line, delta-reduces that expression (keeping the prelude) while the
same classification still holds (and the reference engine still prints only
integers), and files the original program, the minimal program and each
engine's output under <workdir>/raw/s<seed>-i<index>/. Findings are grouped
by a signature: the classification plus the sorted set of special-form heads
left in the minimal program; summary.json lists each signature with its
smallest example.

Disk use: every worker overwrites its own prog.* files, failing cases are
copied to findings/ before the next program reuses the slot, and the run stops
early if the work directory grows beyond --max-disk-mb.

Modes
  --quick           fixed seed set for the CTest gate (vm_differential_fuzz_quick):
                    exits non-zero on any new disagreement (not matching a
                    known signature listed with --known).
  default           long run; writes summary.json and findings/ under --workdir.

Copyright (C) Tsotchke Corporation. MIT License.
SPDX-License-Identifier: MIT
"""

from __future__ import annotations

import argparse
import atexit
import errno
import json
import os
import re
import resource
import shutil
import signal
import subprocess
import sys
import threading
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import gen_vm_diff_sweep as gen  # noqa: E402

ENGINES = ("jit", "aot", "vm-src", "vm-eskb")
FRAMING = re.compile(r"^(?:WARN|INFO:|DEBUG:|\[ESKB\]|\[GPU\]|\s*\[compiled:|=== Eshkol VM|"
                     r"=== Execution complete ===|remark:|warning: <unknown>)")
VM_FATAL = re.compile(r"ERROR|OVERFLOW|unhandled native call|Assertion|Segmentation|abort")

CFG = {}

# Default memory ceiling for one generated program, in MiB. A program that
# needs more than this is a finding to report, not a run to widen the cap
# for: an unbounded generated program can exhaust the host it runs on.
DEFAULT_MAX_RSS_MB = 4096
# Most workers any generated-program harness runs at once. The ceiling is an
# aggregate memory bound as much as a load one: each worker is allowed
# --max-rss-mb on its own.
MAX_HARNESS_JOBS = 6
# Address space a JIT reserves without faulting it in. RLIMIT_AS counts
# reservations, so it is set this much above the cap; the RSS watchdog below
# enforces the cap itself, including on systems that do not enforce
# RLIMIT_AS at all.
AS_HEADROOM_MB = 2048
RSS_POLL_SECONDS = 0.5


def max_rss_mb() -> int:
    return int(CFG.get("max_rss_mb") or DEFAULT_MAX_RSS_MB)


# Every process group this worker has started and not yet reaped. A run's
# child is a group leader (start_new_session), so the group is the unit that
# has to be stopped: an engine may fork (an AOT compile drives the linker, a
# program may spawn its own children), and killing only the child leaves the
# rest reparented to init, holding a core each.
_live_groups = set()
_live_groups_lock = threading.Lock()


def _group_is_alive(pgid: int) -> bool:
    try:
        os.killpg(pgid, 0)
        return True
    except OSError as e:
        return e.errno != errno.ESRCH


def signal_group(pgid: int) -> None:
    """SIGKILL every process in @pgid, ignoring a group that is already gone."""
    try:
        os.killpg(pgid, signal.SIGKILL)
    except OSError as e:
        if e.errno != errno.ESRCH:
            raise


def wait_group_gone(pgid: int, deadline: float = 10.0) -> bool:
    """Wait until nothing in @pgid is left, re-signalling as it goes.

    Returns False if anything outlived the deadline, which the caller reports
    rather than ignores: a surviving grandchild is what turns a finished sweep
    into a machine with stuck processes on it. The group leader must already
    have been reaped -- a zombie stays in its group until someone waits for
    it, and would look alive here."""
    end = time.time() + deadline
    while time.time() < end:
        if not _group_is_alive(pgid):
            return True
        signal_group(pgid)
        time.sleep(0.05)
    return not _group_is_alive(pgid)


def kill_group(pgid: int, deadline: float = 10.0) -> bool:
    """Stop a group this process is not waiting on (the exit path)."""
    signal_group(pgid)
    return wait_group_gone(pgid, deadline)


def _reap_live_groups():
    """Stop everything this process started. Runs at exit and on a signal."""
    with _live_groups_lock:
        groups = list(_live_groups)
        _live_groups.clear()
    for pgid in groups:
        kill_group(pgid, deadline=5.0)


def _install_cleanup_handlers():
    if CFG.get("_cleanup_installed"):
        return
    CFG["_cleanup_installed"] = True
    atexit.register(_reap_live_groups)
    for sig in (signal.SIGTERM, signal.SIGINT, signal.SIGHUP):
        previous = signal.getsignal(sig)

        def handler(signum, frame, _previous=previous):
            _reap_live_groups()
            if callable(_previous) and _previous not in (signal.SIG_DFL, signal.SIG_IGN):
                _previous(signum, frame)
            else:
                signal.signal(signum, signal.SIG_DFL)
                os.kill(os.getpid(), signum)

        try:
            signal.signal(sig, handler)
        except (ValueError, OSError):
            pass  # not the main thread, or the platform refuses this signal


def capped_env(env=None) -> dict:
    """The child environment with the heap ceiling the cap implies.

    The runtime raises its own clean, catchable error at ESHKOL_MAX_HEAP, so a
    runaway allocation is normally reported by the engine rather than killed;
    RLIMIT_AS and the watchdog are what happens when it is not."""
    out = dict(os.environ if env is None else env)
    out.setdefault("ESHKOL_MAX_HEAP", f"{max_rss_mb()}MB")
    return out


def group_rss_mb(pgid: int) -> float:
    """Resident size of every process in @pgid, in MiB, or 0.0 if unknown.

    `ps -ax -o rss=,pgid=` is the one spelling every supported host accepts,
    and the whole group is measured because an engine run may fork (an AOT
    compile drives the system linker)."""
    try:
        out = subprocess.run(["ps", "-ax", "-o", "rss=,pgid="], stdout=subprocess.PIPE,
                             stderr=subprocess.DEVNULL, timeout=20).stdout.decode()
    except (OSError, subprocess.SubprocessError):
        return 0.0
    total_kb = 0
    for line in out.splitlines():
        parts = line.split()
        if len(parts) >= 2:
            try:
                if int(parts[-1]) == pgid:
                    total_kb += int(parts[-2])
            except ValueError:
                continue
    return total_kb / 1024.0


def limited_command(cmd, fsize_mb: int, as_limit_mb: int) -> list:
    """@p cmd wrapped so the child starts with its resource limits already set.

    The limits are applied by the shell that execs the engine, not by a
    preexec_fn in this process: these harnesses run their engines from worker
    processes that also run a watchdog thread, and fork handlers in a
    multithreaded process may deadlock."""
    cmd = [str(c) for c in cmd]
    script = (f"ulimit -f {fsize_mb * 1024} 2>/dev/null; "
              "ulimit -c 0 2>/dev/null; "
              f"ulimit -v {as_limit_mb * 1024} 2>/dev/null; "
              'exec "$@"')
    return ["/bin/sh", "-c", script, "sh"] + cmd


def run(cmd, timeout, cwd, env=None, fsize_mb=8):
    """Return (status, rc, stdout, stderr); status in ok/error/signal/timeout/memory-cap.

    Output goes to files in the slot under RLIMIT_FSIZE, so a program that
    prints without end is stopped by SIGXFSZ (reported as a signal) instead of
    filling memory or disk. Memory is bounded three ways: ESHKOL_MAX_HEAP in
    the environment, RLIMIT_AS (where the OS enforces it) and an RSS watchdog
    that kills the process group and reports `memory-cap`."""
    out_p, err_p = os.path.join(cwd, "run.out"), os.path.join(cwd, "run.err")
    limit = fsize_mb * 1024 * 1024
    cap_mb = max_rss_mb()
    env = capped_env(env)

    launch = limited_command(cmd, fsize_mb=fsize_mb, as_limit_mb=cap_mb + AS_HEADROOM_MB)

    _install_cleanup_handlers()
    with open(out_p, "wb") as fo, open(err_p, "wb") as fe:
        try:
            p = subprocess.Popen(launch, cwd=cwd, env=env, stdin=subprocess.DEVNULL, stdout=fo, stderr=fe,
                                 start_new_session=True)
        except OSError as e:
            return "error", -1, "", str(e)
        with _live_groups_lock:
            _live_groups.add(p.pid)   # start_new_session: pid is the pgid
        survivors = False
        status = None
        over_cap = threading.Event()
        finished = threading.Event()

        def watch():
            # start_new_session makes the child its own group leader, so its
            # pid is the pgid and only this run's processes are counted.
            while not finished.wait(RSS_POLL_SECONDS):
                if group_rss_mb(p.pid) > cap_mb:
                    over_cap.set()
                    signal_group(p.pid)   # the main thread reaps and confirms
                    return

        watchdog = threading.Thread(target=watch, daemon=True)
        watchdog.start()
        try:
            p.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            # The group created for this run only: signal it, reap the leader
            # so it leaves the group, then wait for the rest. A program that
            # forked leaves nothing behind when its time is up.
            signal_group(p.pid)
            status = "timeout"
        finished.set()
        watchdog.join(timeout=30)
        if over_cap.is_set():
            status = "memory-cap"
        p.wait()
        # The run is over either way: nothing of its group may outlive it.
        signal_group(p.pid)
        survivors = not wait_group_gone(p.pid)
        with _live_groups_lock:
            _live_groups.discard(p.pid)

    def tail(path, n=1 << 20):
        with open(path, "rb") as fh:
            data = fh.read(n)
        return data.decode("utf-8", "replace")

    out, err = tail(out_p), tail(err_p)
    if survivors:
        err += "\nHARNESS: a process of this run outlived its group kill\n"
    if status == "memory-cap":
        return "memory-cap", None, out, err + f"\nMEMORY-CAP: killed over {cap_mb} MiB resident\n"
    if status == "timeout":
        return "timeout", None, out, err
    if p.returncode < 0:
        return "signal", p.returncode, out, err
    return ("ok" if p.returncode == 0 else "error"), p.returncode, out, err


def normalize(out: str) -> str:
    lines = [ln.rstrip() for ln in out.splitlines() if not FRAMING.match(ln)]
    return "\n".join(ln for ln in lines if ln != "")


class Result:
    def __init__(self, status, rc, out, err):
        self.status, self.rc, self.raw, self.err = status, rc, out, err
        self.out = normalize(out)

    def key(self):
        return (self.status, self.out)

    def to_json(self):
        return {"status": self.status, "rc": self.rc, "out": self.out[-2000:], "err": self.err[-2000:]}


def run_engines(slot: str, text: str, engines=ENGINES) -> dict:
    os.makedirs(slot, exist_ok=True)
    esk = os.path.join(slot, "prog.esk")
    with open(esk, "w") as fh:
        fh.write(text)
    t = CFG["timeout"]
    env = capped_env(dict(os.environ, ESHKOL_VM_NO_DISASM="1", ESHKOL_JIT_CACHE="0"))
    res = {}
    run_bin, vm = CFG["eshkol_run"], CFG["vm"]
    cwd = slot
    if "jit" in engines:
        res["jit"] = Result(*run([run_bin, "-r", esk], t, cwd, env))
    if "aot" in engines:
        binp = os.path.join(slot, "prog.bin")
        st, rc, o, e = run([run_bin, esk, "-o", binp], t * 2, cwd, env, fsize_mb=1024)
        if st != "ok" or not os.path.exists(binp):
            res["aot"] = Result("error" if st == "ok" else st, rc, "", "AOT-COMPILE: " + e + o)
        else:
            res["aot"] = Result(*run([binp], t, cwd, env))
            os.replace(binp, binp + ".last")  # never reuse a stale binary
    if "vm-src" in engines:
        r = Result(*run([vm, esk], t, cwd, env))
        if r.status == "ok" and VM_FATAL.search(r.err):
            r.status = "error"
        res["vm-src"] = r
    if "vm-eskb" in engines:
        eskb = os.path.join(slot, "prog.eskb")
        st, rc, o, e = run([run_bin, "--profile", "hosted-vm", "--emit-eskb", eskb, esk], t * 2, cwd, env, fsize_mb=1024)
        if st != "ok" or not os.path.exists(eskb):
            res["vm-eskb"] = Result("error" if st == "ok" else st, rc, "", "ESKB-EMIT: " + e + o)
        else:
            r = Result(*run([vm, eskb], t, cwd, env))
            if r.status == "ok" and VM_FATAL.search(r.err):
                r.status = "error"
            res["vm-eskb"] = r
            os.replace(eskb, eskb + ".last")
    return res


def classify(res: dict) -> str:
    keys = {k: r.key() for k, r in res.items()}
    if len(set(keys.values())) == 1:
        st = next(iter(res.values())).status
        return "agree" if st == "ok" else "invalid"
    statuses = {k: r.status for k, r in res.items()}
    if all(s != "ok" for s in statuses.values()):
        return "invalid"
    if any(s == "memory-cap" for s in statuses.values()):
        return "memory-cap"
    if any(s == "timeout" for s in statuses.values()):
        return "timeout"
    if any(s == "signal" for s in statuses.values()):
        return "crash"
    j = keys.get("jit")
    a = keys.get("aot", j)  # the shrinker drops aot when it is not involved
    vms = [keys[k] for k in ("vm-src", "vm-eskb") if k in keys]
    if (j == a and res["jit"].status != "ok" and vms and all(v == vms[0] for v in vms)
            and all(res[k].status == "ok" for k in ("vm-src", "vm-eskb") if k in res)):
        return "native-error"  # jit and aot fail the same way, the VM completes
    if j == a and j is not None and any(v != j for v in vms):
        return "vm-differs" if all(res[k].status == "ok" for k in res) else "vm-error"
    if vms and all(v == vms[0] for v in vms) and j == vms[0] and a != j:
        return "aot-differs" if res["aot"].status == "ok" else "aot-error"
    if vms and all(v == vms[0] for v in vms) and a == vms[0] and j != a:
        return "jit-differs" if res["jit"].status == "ok" else "jit-error"
    return "mixed"  # several engines disagree with each other


def engines_for(cls: str):
    if cls in ("vm-differs", "vm-error", "native-error"):
        return ("jit", "vm-src", "vm-eskb")
    return ENGINES


def first_bad_line(res: dict):
    ref = res["jit"].out.split("\n") if res["jit"].status == "ok" else res["aot"].out.split("\n")
    for k, r in res.items():
        lines = r.out.split("\n")
        for i in range(max(len(ref), len(lines))):
            a = ref[i] if i < len(ref) else None
            b = lines[i] if i < len(lines) else None
            if a != b:
                return i
    return 0


# ── s-expression shrinking ──────────────────────────────────────────────
TOKEN = re.compile(r'\s*("(?:\\.|[^"\\])*"|\(|\)|\'|[^\s()\']+)')


def parse(s: str):
    toks = TOKEN.findall(s)
    pos = 0

    def rd():
        nonlocal pos
        t = toks[pos]
        pos += 1
        if t == "(":
            lst = []
            while toks[pos] != ")":
                lst.append(rd())
            pos += 1
            return lst
        if t == "'":
            return ["quote", rd()]
        return t

    return rd()


def show(x) -> str:
    if isinstance(x, list):
        if len(x) == 2 and x[0] == "quote":
            return "'" + show(x[1])
        return "(" + " ".join(show(e) for e in x) + ")"
    return x


def paths(x, p=()):
    yield p
    if isinstance(x, list):
        for i, c in enumerate(x):
            yield from paths(c, p + (i,))


def get(x, p):
    for i in p:
        x = x[i]
    return x


def put(x, p, v):
    if not p:
        return v
    x = list(x)
    x[p[0]] = put(x[p[0]], p[1:], v)
    return x


def candidates(tree, min_path=0):
    """Smaller variants: replace a subtree by a literal or by one of its children.

    Paths shorter than `min_path` are kept (the head and name of a definition)."""
    ps = sorted((p for p in paths(tree) if len(p) >= min_path), key=len)
    for p in ps:
        if p and p[-1] == 0:
            continue  # operator position
        node = get(tree, p)
        if isinstance(node, list) and node and node[0] != "quote":
            for lit in ("0", "1"):
                yield put(tree, p, lit)
            for c in node[1:]:
                if isinstance(c, list) or re.fullmatch(r"-?\d+", c or ""):
                    yield put(tree, p, c)
            # drop list elements in variadic arithmetic / list / begin
            if node[0] in ("list", "+", "begin", "max", "min") and len(node) > 2:
                for i in range(1, len(node)):
                    yield put(tree, p, node[:i] + node[i + 1:])
        elif isinstance(node, str) and re.fullmatch(r"-?\d+", node) and node not in ("0", "1"):
            yield put(tree, p, "1")


HEADS = {"let", "let*", "letrec", "lambda", "define", "do", "call/cc", "call-with-current-continuation",
         "dynamic-wind", "set!", "with-region", "map", "for-each", "fold-left", "sort", "filter", "apply",
         "make-vector", "vector-set!", "make-hash-table", "open-input-string", "open-output-string", "read",
         "write", "derivative", "gradient", "exact", "round", "sqrt", "assoc", "string->number",
         "number->string", "case", "cond", "quotient", "modulo"}


def heads(tree, acc=None):
    acc = set() if acc is None else acc
    if isinstance(tree, list) and tree:
        h = tree[0]
        if isinstance(h, str):
            if h in HEADS:
                # distinguish named let
                if h == "let" and len(tree) > 2 and isinstance(tree[1], str):
                    acc.add("named-let")
                else:
                    acc.add(h)
            elif re.fullmatch(r"fn\d+", h):
                acc.add("global-fn")
        for c in tree:
            heads(c, acc)
    return acc


def program_for(prelude, stmts_before, expr_text):
    items = [("stmt", s) for s in stmts_before] + [("line", expr_text)]
    return gen.render(prelude, items)


INT_LINES = re.compile(r"^(-?\d+)(\n-?\d+)*$")
REF_DIAG = re.compile(r"error|warning|undefined|unbound", re.I)


def well_formed(res):
    """A reduced program stays in the generated language: the reference engine
    (jit, else aot) completes cleanly and prints only exact integers. This
    keeps the shrinker from sliding into ill-typed programs whose error paths
    differ for unrelated reasons."""
    for k in ("jit", "aot", "vm-src"):
        r = res.get(k)
        if r is not None and r.status == "ok":
            err = "\n".join(ln for ln in r.err.splitlines()
                            if not ln.startswith(("[REPL]", "[ESKB]", "=== ")))
            return bool(INT_LINES.match(r.out)) and not REF_DIAG.search(err)
    return False


def shrink(slot, prelude, stmts, expr, cls, budget):
    """Greedy delta reduction of `expr` (and of the prelude) preserving `cls`."""
    eng = engines_for(cls)

    def still(prel, st, tree_text):
        res = run_engines(slot, program_for(prel, st, tree_text), eng)
        return classify(res) == cls and well_formed(res), res

    ok, best_res = still(prelude, stmts, expr)
    if not ok:
        return prelude, stmts, expr, None, 1
    steps = 1
    # drop top-level statements and unused prelude definitions
    for lst_name in ("stmts", "prelude"):
        i = 0
        while steps < budget:
            cur = stmts if lst_name == "stmts" else prelude
            if i >= len(cur):
                break
            trial = cur[:i] + cur[i + 1:]
            if lst_name == "prelude":
                # never drop a definition the rest of the program still names
                m = re.match(r"\(define \(?([^\s()]+)", cur[i])
                rest = " ".join(trial + stmts + [expr])
                if m and re.search(r"(?<![\w-])" + re.escape(m.group(1)) + r"(?![\w-])", rest):
                    i += 1
                    continue
            p2, s2 = (prelude, trial) if lst_name == "stmts" else (trial, stmts)
            steps += 1
            good, r = still(p2, s2, expr)
            if good:
                prelude, stmts, best_res = p2, s2, r
            else:
                i += 1
    def reduce_tree(tree, test, min_path):
        nonlocal steps
        improved = True
        while improved and steps < budget:
            improved = False
            for cand in candidates(tree, min_path):
                if steps >= budget:
                    break
                if len(show(cand)) >= len(show(tree)):
                    continue
                steps += 1
                good, r = test(cand)
                if good:
                    tree, improved = cand, True
                    break
        return tree

    best = {"res": best_res}

    def test_expr(cand):
        good, r = still(prelude, stmts, show(cand))
        if good:
            best["res"] = r
        return good, r

    tree = reduce_tree(parse(expr), test_expr, 0)
    expr = show(tree)
    # then the bodies of the remaining definitions and statements
    for which in ("prelude", "stmts"):
        cur = prelude if which == "prelude" else stmts
        for i in range(len(cur)):
            def test_item(cand, i=i, which=which):
                lst = list(prelude if which == "prelude" else stmts)
                lst[i] = show(cand)
                p2, s2 = (lst, stmts) if which == "prelude" else (prelude, lst)
                good, r = still(p2, s2, expr)
                if good:
                    best["res"] = r
                return good, r
            t = reduce_tree(parse(cur[i]), test_item, 2)
            if which == "prelude":
                prelude = prelude[:i] + [show(t)] + prelude[i + 1:]
            else:
                stmts = stmts[:i] + [show(t)] + stmts[i + 1:]
    return prelude, stmts, expr, best["res"], steps


def known_match(expr: str, cls: str, known):
    for k in known:
        if k["class"] == cls and re.search(k["pattern"], expr):
            return k["id"]
    return None


def check_one(args):
    seed, index, worker = args
    slot = os.path.join(CFG["workdir"], "slots", f"pid{os.getpid()}")  # one slot per worker process
    prelude, items = gen.generate(seed, index, max_depth=CFG["depth"])
    text = gen.render(prelude, items)
    t0 = time.time()
    res = run_engines(slot, text)
    cls = classify(res)
    out = {"seed": seed, "index": index, "class": cls, "secs": round(time.time() - t0, 2)}
    base_id = CFG.get("baseline", {}).get(f"{seed}:{index}")
    if base_id:
        out["baseline"] = base_id
    if cls in ("agree", "invalid") or base_id:
        if base_id and cls not in ("agree", "invalid"):
            out.update({"signature": "baseline:" + base_id, "minimal": text, "known": base_id})
        if cls == "invalid":
            out["detail"] = {k: r.to_json() for k, r in res.items()}
        return out
    # Archive the original failing program before the slot is reused.
    case_dir = os.path.join(CFG["workdir"], "raw", f"s{seed}-i{index}")
    os.makedirs(case_dir, exist_ok=True)
    with open(os.path.join(case_dir, "prog.esk"), "w") as fh:
        fh.write(text)
    with open(os.path.join(case_dir, "results.json"), "w") as fh:
        json.dump({k: r.to_json() for k, r in res.items()}, fh, indent=1)
    # Isolate the first disagreeing result line.
    li = first_bad_line(res)
    lines = [t for k, t in items if k == "line"]
    li = min(li, len(lines) - 1)
    stmts, n = [], -1
    for k, t in items:
        if k == "line":
            n += 1
            if n == li:
                break
        else:
            stmts.append(t)
    expr = lines[li]
    if CFG["shrink_budget"] > 0:
        prel, st, mexpr, mres, steps = shrink(slot, prelude, stmts, expr, cls, CFG["shrink_budget"])
    else:
        prel, st, mexpr, mres, steps = prelude, stmts, expr, None, 0
    if mres is None:
        # the isolated line does not reproduce alone: keep the whole program
        prel, st, mexpr = prelude, [], None
    minimal = program_for(prel, st, mexpr) if mexpr else text
    sig_heads = (sorted(heads(parse("(begin " + " ".join(prel + st + [mexpr]) + ")")) - {"define"})
                 if mexpr else ["whole-program"])
    sig = cls + ":" + "+".join(sig_heads)
    out.update({"signature": sig, "minimal": minimal, "shrink_steps": steps,
                "known": known_match(minimal, cls, CFG["known"])})
    if mres is not None:
        out["minimal_results"] = {k: r.to_json() for k, r in mres.items()}
    with open(os.path.join(case_dir, "minimal.esk"), "w") as fh:
        fh.write(minimal)
    with open(os.path.join(case_dir, "finding.json"), "w") as fh:
        json.dump(out, fh, indent=1)
    return out


def init_cfg(cfg):
    """Pool initializer: workers may be spawned, so the configuration is passed explicitly."""
    CFG.update(cfg)


def du_mb(path):
    total = 0
    for root, _dirs, files in os.walk(path):
        for f in files:
            try:
                total += os.path.getsize(os.path.join(root, f))
            except OSError:
                pass
    return total / 1e6


def self_test_memory_cap(workdir: str) -> int:
    """Run a program that allocates without end on every engine and require
    each one to be stopped.

    The cap holds whether the runtime refuses the allocation itself (its
    ESHKOL_MAX_HEAP error, reported as `error`) or the watchdog kills the
    process (`memory-cap`). What must never happen is the program running to
    completion, or the harness waiting out a timeout while the host fills: the
    check fails on `ok` and on `timeout`. JIT, AOT and the bytecode VM are all
    checked, because each reaches the allocator by a different path.
    """
    cap_mb = max_rss_mb()
    slot = os.path.join(workdir, "memory-cap-self-test")
    os.makedirs(slot, exist_ok=True)
    # One live, growing list: every cell stays reachable, so no arena reset or
    # region exit can give the memory back.
    program = ("(define (grow acc n)\n"
               "  (if (= n 0) (length acc) (grow (cons (make-vector 65536 n) acc) (- n 1))))\n"
               "(display (grow '() 1000000))\n(newline)\n")
    esk = os.path.join(slot, "prog.esk")
    with open(esk, "w") as fh:
        fh.write(program)
    timeout = max(60.0, CFG["timeout"])
    env = dict(os.environ, ESHKOL_JIT_CACHE="0", ESHKOL_VM_NO_DISASM="1")
    binary = os.path.join(slot, "prog.bin")
    runs = [("jit", [CFG["eshkol_run"], "-r", esk]), ("vm", [CFG["vm"], esk])]
    # The AOT compiler writes a linked executable, not the bounded
    # stdout of a test program. Use the same file budget as run_engines.
    st, rc, out, err = run([CFG["eshkol_run"], esk, "-o", binary], timeout * 2, slot, env,
                           fsize_mb=1024)
    if st == "ok" and os.path.exists(binary):
        runs.insert(1, ("aot", [binary]))
    else:
        print(f"FAIL: memory-cap self-test: AOT compile failed ({st}, rc={rc}): "
              f"{(err + out)[-500:]}", file=sys.stderr)
        return 1

    failures = []
    for engine, cmd in runs:
        t0 = time.time()
        status, rc, out, err = run(cmd, timeout, slot, env)
        secs = time.time() - t0
        print(f"memory-cap self-test: {engine}: status={status} rc={rc} "
              f"secs={secs:.1f} cap={cap_mb}MiB")
        if status == "ok":
            failures.append(f"{engine}: ran to completion; nothing bounded it")
        elif status == "timeout":
            failures.append(f"{engine}: stopped by the timeout, not by the memory cap")
        elif status == "memory-cap":
            print(f"  {engine}: the watchdog killed the program at the cap")
        elif any(w in (err + out).lower() for w in ("heap", "memory", "allocation", "out of")):
            print(f"  {engine}: the runtime refused the allocation at its ceiling")
        else:
            failures.append(f"{engine}: stopped for an unrelated reason: {err[-300:]!r}")
    if failures:
        for f in failures:
            print("FAIL: " + f, file=sys.stderr)
        return 1
    print("PASS: the watchdog killed the program at the cap on every engine, or the "
          "runtime refused the allocation first")
    return 0


def self_test_timeout_cleanup(workdir: str) -> int:
    """A program that outlives its timeout must leave nothing behind.

    The child ignores SIGTERM and starts a grandchild of its own, which is the
    shape that used to survive: the harness stopped the child it knew about and
    the rest was reparented to init, holding a core each until someone noticed.
    The check fails unless both are gone once the run returns.
    """
    slot = os.path.join(workdir, "timeout-cleanup-self-test")
    os.makedirs(slot, exist_ok=True)
    child = os.path.join(slot, "stubborn.py")
    with open(child, "w") as fh:
        fh.write(
            "import os, signal, subprocess, sys, time\n"
            "signal.signal(signal.SIGTERM, signal.SIG_IGN)\n"
            "g = subprocess.Popen([sys.executable, '-c',\n"
            "                      'import signal,time\\n"
            "signal.signal(signal.SIGTERM, signal.SIG_IGN)\\n"
            "time.sleep(600)'])\n"
            "print(os.getpid(), g.pid, flush=True)\n"
            "time.sleep(600)\n")
    status, rc, out, err = run([sys.executable, child], 3.0, slot)
    pids = out.split()
    print(f"timeout-cleanup self-test: status={status} reported={' '.join(pids)}")
    if status != "timeout":
        print(f"FAIL: the program was expected to hit its timeout, got {status}", file=sys.stderr)
        return 1
    if len(pids) != 2:
        print(f"FAIL: the child did not report its pids: {out!r} {err[-300:]!r}", file=sys.stderr)
        return 1
    time.sleep(0.5)
    alive = []
    for pid in pids:
        try:
            os.kill(int(pid), 0)
            alive.append(pid)
        except OSError as e:
            if e.errno != errno.ESRCH:
                alive.append(pid)
    if alive:
        for pid in alive:   # never leave the self-test's own strays behind
            try:
                os.kill(int(pid), signal.SIGKILL)
            except OSError:
                pass
        print(f"FAIL: processes survived the timeout: {' '.join(alive)}", file=sys.stderr)
        return 1
    if "HARNESS:" in err:
        print(f"FAIL: the harness reported a survivor: {err[-200:]!r}", file=sys.stderr)
        return 1
    print("PASS: the timeout left no process of the run alive")
    return 0


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--build-dir", required=True)
    ap.add_argument("--workdir", required=True)
    ap.add_argument("--seeds", default="1", help="comma list or a-b range")
    ap.add_argument("--count", type=int, default=50, help="programs per seed")
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--jobs", type=int, default=min(MAX_HARNESS_JOBS, os.cpu_count() or 4),
                    help=f"parallel workers, at most {MAX_HARNESS_JOBS}; each is allowed --max-rss-mb")
    ap.add_argument("--timeout", type=float, default=30.0)
    ap.add_argument("--depth", type=int, default=4)
    ap.add_argument("--shrink-budget", type=int, default=120)
    ap.add_argument("--max-disk-mb", type=float, default=5000)
    ap.add_argument("--max-rss-mb", type=int, default=DEFAULT_MAX_RSS_MB,
                    help="per-program memory ceiling: sets ESHKOL_MAX_HEAP and RLIMIT_AS, and "
                         "kills a program whose resident set passes it (outcome `memory-cap`)")
    ap.add_argument("--self-test-memory-cap", action="store_true",
                    help="check that a deliberately allocating program is killed under the cap, and exit")
    ap.add_argument("--self-test-timeout-cleanup", action="store_true",
                    help="check that a timed-out program leaves no process of its group alive, and exit")
    ap.add_argument("--known", default=os.path.join(HERE, "..", "tests", "vm_parity", "diff_sweep_known.json"))
    ap.add_argument("--quick", action="store_true",
                    help="gate mode: fail on any disagreement not matched by a known signature")
    a = ap.parse_args()
    a.build_dir = os.path.abspath(a.build_dir)

    if "-" in a.seeds:
        lo, hi = a.seeds.split("-")
        seeds = list(range(int(lo), int(hi) + 1))
    else:
        seeds = [int(s) for s in a.seeds.split(",")]
    workdir = os.path.abspath(a.workdir)
    os.makedirs(workdir, exist_ok=True)
    known, baseline = [], {}
    if a.known and os.path.exists(a.known):
        with open(a.known) as fh:
            kj = json.load(fh)
        known, baseline = kj["known"], kj.get("quick_baseline", {})
    CFG.update(eshkol_run=os.path.join(a.build_dir, "eshkol-run"), workdir=workdir, timeout=a.timeout,
               depth=a.depth, shrink_budget=a.shrink_budget, known=known,
               max_rss_mb=a.max_rss_mb, baseline=baseline if a.quick else {})
    vm = os.path.join(a.build_dir, "eshkol-vm-standalone-test")
    CFG["vm"] = vm if os.path.exists(vm) else os.path.join(a.build_dir, "eshkol-vm-standalone")
    for b in (CFG["eshkol_run"], CFG["vm"]):
        if not os.access(b, os.X_OK):
            print(f"missing engine binary: {b}", file=sys.stderr)
            return 2

    if a.jobs > MAX_HARNESS_JOBS:
        print(f"--jobs {a.jobs} exceeds the {MAX_HARNESS_JOBS}-job ceiling for "
              "generated-program harnesses", file=sys.stderr)
        return 2

    if a.self_test_timeout_cleanup:
        return self_test_timeout_cleanup(workdir)

    if a.self_test_memory_cap:
        return self_test_memory_cap(workdir)

    jobs = [(s, i) for s in seeds for i in range(a.start, a.start + a.count)]
    counts, findings, log = {}, {}, os.path.join(workdir, "results.jsonl")
    still_failing = set()
    t0 = time.time()
    stopped = None
    with open(log, "w") as logf, ProcessPoolExecutor(max_workers=a.jobs, initializer=init_cfg,
                                                     initargs=(dict(CFG),)) as ex:
        futs = {}
        for n, (s, i) in enumerate(jobs):
            futs[ex.submit(check_one, (s, i, n % a.jobs))] = (s, i)
        done = 0
        for fut in as_completed(futs):
            r = fut.result()
            done += 1
            counts[r["class"]] = counts.get(r["class"], 0) + 1
            logf.write(json.dumps({k: v for k, v in r.items() if k != "minimal_results"}) + "\n")
            logf.flush()
            if r["class"] not in ("agree", "invalid"):
                still_failing.add(f"{r['seed']}:{r['index']}")
            if "signature" in r:
                f = findings.setdefault(r["signature"], {"count": 0, "known": r["known"], "class": r["class"],
                                                         "example": None, "example_len": 1 << 30})
                f["count"] += 1
                if len(r["minimal"]) < f["example_len"]:
                    f["example"], f["example_len"] = r["minimal"], len(r["minimal"])
                    f["seed_index"] = [r["seed"], r["index"]]
            if done % 200 == 0:
                mb = du_mb(workdir)
                print(f"[{done}/{len(jobs)}] {time.time() - t0:.0f}s {counts} disk={mb:.0f}MB", flush=True)
                if mb > a.max_disk_mb:
                    stopped = f"disk cap {a.max_disk_mb} MB reached"
                    for fu in futs:
                        fu.cancel()
                    break
    summary = {"programs": sum(counts.values()), "counts": counts, "secs": round(time.time() - t0, 1),
               "stopped": stopped,
               "findings": {k: {kk: vv for kk, vv in v.items() if kk != "example_len"} for k, v in findings.items()}}
    with open(os.path.join(workdir, "summary.json"), "w") as fh:
        json.dump(summary, fh, indent=1)
    print(json.dumps({"programs": summary["programs"], "counts": counts, "signatures": len(findings)}))
    for sig, f in sorted(findings.items(), key=lambda kv: -kv[1]["count"]):
        print(f"  {f['count']:5d}  {sig}  known={f['known']}")
    if a.quick:
        new = [s for s, f in findings.items() if not f["known"]]
        bad = counts.get("invalid", 0)
        if new:
            print("NEW DISAGREEMENTS:")
            for s in new:
                print("----", s)
                print(findings[s]["example"])
            return 1
        if bad:
            print(f"{bad} generated programs failed on every engine (generator defect)")
            return 1
        print("PASS: every engine agreed on every non-baselined program")
        # baselined programs that now agree: the tracked behaviour changed
        fixed = sorted(k for k in CFG["baseline"] if k not in still_failing)
        for k in fixed:
            print(f"note: baselined program {k} ({CFG['baseline'][k]}) now agrees on every engine; "
                  "remove it from quick_baseline in tests/vm_parity/diff_sweep_known.json")
    return 0


if __name__ == "__main__":
    sys.exit(main())
