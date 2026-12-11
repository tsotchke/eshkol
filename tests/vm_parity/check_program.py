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
env = dict(os.environ, ESHKOL_VM_NO_DISASM="1", ESHKOL_JIT_CACHE="0")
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
    result = run_in_own_group(args, 120, env=env, stdout=subprocess.PIPE,
                              stderr=subprocess.PIPE)
    if diagnostic and can_refuse:
        assert result.returncode == 1 and b"consumed more than once" in result.stderr, (
            args, result.returncode, result.stderr[-2000:])
        return
    assert result.returncode == 0, (args, result.returncode, result.stderr[-2000:])
    if not compile_only:
        output = b"".join(line for line in result.stdout.splitlines(keepends=True)
                          if not framing.match(line))
        assert output == expected.encode(), (args, output, expected)


with tempfile.TemporaryDirectory(prefix=source.stem + "-", dir=work_root) as work:
    artifact = Path(work) / "program"
    bytecode = Path(work) / "program.eskb"
    lib = "-L" + str(Path(runner).parent)
    run([runner, "-n", "-O0", "-r", source, lib])
    run([runner, "-n", "-O0", source, lib, "-o", artifact], compile_only=True)
    run([vm, source])
    run([runner, "--profile", "hosted-vm", "--emit-eskb", bytecode, source, lib],
        compile_only=True)
    if diagnostic:
        assert not artifact.exists() and not bytecode.exists()
    else:
        run([artifact], can_refuse=False)
        run([vm, bytecode], can_refuse=False)
