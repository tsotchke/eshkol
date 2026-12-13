"""Check a corpus program's complete transcript or its compile-time refusal."""
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile

runner, vm, filename, work_root = sys.argv[1:]
source = Path(filename).resolve()
text = source.read_text()
expected = "".join(line + "\n" for line in re.findall(r"^;; OUTPUT: (.*)$", text, re.M))
diagnostic = re.search(r"^;; EXPECT-COMPILE: fail$", text, re.M)
# Programs that use standard-library procedures (variadic append, reverse)
# say so; the native runs then load the standard library.
native_mode = [] if re.search(r"^;; STDLIB: yes$", text, re.M) else ["-n"]
# A program that exercises a bytecode-VM capability the native engine does
# not provide names the reason; only the two VM paths run it.
vm_only = re.search(r"^;; VM-ONLY: .+$", text, re.M)
# A sanitizer run sets this: the instrumented native engine needs far more
# arena than an ordinary run, more than a capped lane allows, and the VM is
# what such a run is checking. The engines are compared without it.
if os.environ.get("ESHKOL_PARITY_VM_ONLY") == "1":
    vm_only = True
# A program whose bytecode image would exceed ESHKOL_VM_MAX_CODE says so;
# only the VM source path runs it.
vm_source_only = re.search(r"^;; VM-SOURCE-ONLY: .+$", text, re.M)
env = dict(os.environ, ESHKOL_VM_NO_DISASM="1", ESHKOL_JIT_CACHE="0")
# Seconds allowed per engine run. A sanitizer build is an order of magnitude
# slower, so such a run raises this rather than reporting a timeout.
TIMEOUT = int(os.environ.get("ESHKOL_PARITY_TIMEOUT", "120"))
framing = re.compile(rb"^(?:\[ESKB\]|=== Eshkol VM|=== Execution complete ===|\s*\[compiled:)")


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


def run(args, compile_only=False, can_refuse=True):
    result = run_in_own_group(args, TIMEOUT, env=env, stdout=subprocess.PIPE,
                              stderr=subprocess.PIPE)
    if diagnostic and can_refuse:
        detail = re.search(r"^;; EXPECT-ERROR: (.+)$", text, re.M)
        message = detail.group(1).encode() if detail else b"consumed more than once"
        if result.returncode != 1 or message not in result.stderr:
            raise SystemExit(
                f"{args!r}: expected exit 1 and diagnostic {message!r}, "
                f"got exit {result.returncode}, stderr {result.stderr[-2000:]!r}")
        return
    if result.returncode != 0:
        raise SystemExit(f"{args!r}: exit {result.returncode}, stderr {result.stderr[-2000:]!r}")
    if not compile_only:
        output = b"".join(line for line in result.stdout.splitlines(keepends=True)
                          if not framing.match(line))
        if output != expected.encode():
            raise SystemExit(f"{args!r}: expected stdout {expected!r}, got {output!r}")


with tempfile.TemporaryDirectory(prefix=source.stem + "-", dir=work_root) as work:
    artifact = Path(work) / "program"
    bytecode = Path(work) / "program.eskb"
    lib = "-L" + str(Path(runner).parent)
    if not vm_only:
        run([runner, *native_mode, "-O0", "-r", source, lib])
        run([runner, *native_mode, "-O0", source, lib, "-o", artifact], compile_only=True)
    run([vm, source])
    if not vm_source_only:
        run([runner, "--profile", "hosted-vm", "--emit-eskb", bytecode, source, lib],
            compile_only=True)
    if diagnostic:
        for path in (artifact, bytecode):
            if path.exists():
                raise SystemExit(f"{source}: compilation was refused but produced {path}")
    else:
        if not vm_only:
            run([artifact], can_refuse=False)
        if not vm_source_only:
            run([vm, bytecode], can_refuse=False)
