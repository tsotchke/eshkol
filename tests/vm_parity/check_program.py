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


def run(args, compile_only=False, can_refuse=True):
    result = subprocess.run(args, env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                            timeout=TIMEOUT)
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
    if not vm_only:
        run([runner, *native_mode, "-O0", "-r", source, lib])
        run([runner, *native_mode, "-O0", source, lib, "-o", artifact], compile_only=True)
    run([vm, source])
    if not vm_source_only:
        run([runner, "--profile", "hosted-vm", "--emit-eskb", bytecode, source, lib],
            compile_only=True)
    if diagnostic:
        assert not artifact.exists() and not bytecode.exists()
    else:
        if not vm_only:
            run([artifact], can_refuse=False)
        if not vm_source_only:
            run([vm, bytecode], can_refuse=False)
