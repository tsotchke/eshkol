"""Bytecode for a literal longer than one packed piece declares the version
whose features it uses.

A string or symbol literal over ESHKOL_VM_PACKED_LITERAL_PIECE_BYTES is built
with the packed-append native ids, which a build that predates them has no
handler for. Such bytecode therefore declares ESKB_VERSION_PACKED_APPEND (3),
a program without one keeps declaring ESKB_VERSION (2) so older builds go on
reading it, and a file that claims version 2 while using the newer ids is
refused with the loader's ordinary diagnostic.

Usage: eskb_packed_literal_version_test.py <eshkol-run> <vm> <workdir>
"""
import os
import struct
import subprocess
import sys

runner, vm, workdir = sys.argv[1:4]
os.makedirs(workdir, exist_ok=True)
env = dict(os.environ, ESHKOL_VM_NO_DISASM="1", ESHKOL_JIT_CACHE="0")


def emit(name, program):
    source = os.path.join(workdir, name + ".esk")
    output = os.path.join(workdir, name + ".eskb")
    with open(source, "w") as handle:
        handle.write(program)
    done = subprocess.run([runner, "--profile", "hosted-vm", "--emit-eskb", output, source],
                          capture_output=True, timeout=600, env=env)
    if done.returncode != 0 or not os.path.exists(output):
        raise SystemExit(f"{name}: emission failed: {done.stderr.decode(errors='replace')[-800:]}")
    return output


def version_of(path):
    with open(path, "rb") as handle:
        return struct.unpack("<II", handle.read(8))[1]


def set_version(path, version):
    with open(path, "r+b") as handle:
        handle.seek(4)
        handle.write(struct.pack("<I", version))


short = emit("packed_short", '(display (string-length "short literal"))\n')
long_ = emit("packed_long", '(display (string-length "%s"))\n' % ("s" * 5000))

if version_of(short) != 2:
    raise SystemExit(f"a program with no long literal declared version {version_of(short)}, expected 2")
if version_of(long_) != 3:
    raise SystemExit(f"a program with a long literal declared version {version_of(long_)}, expected 3")

ran = subprocess.run([vm, long_], capture_output=True, timeout=600, env=env)
if ran.returncode != 0 or ran.stdout.decode(errors="replace").strip() != "5000":
    raise SystemExit(f"version 3 bytecode did not run: status {ran.returncode}, "
                     f"out {ran.stdout.decode(errors='replace')[:200]!r}")

# The checksum covers the payload, not the header, so claiming the older
# version leaves an otherwise valid file. A reader that trusted the version
# would execute ids it has no handler for, so it must refuse the file.
set_version(long_, 2)
refused = subprocess.run([vm, long_], capture_output=True, timeout=600, env=env)
message = refused.stderr.decode(errors="replace")
if refused.returncode == 0 or "failed to load ESKB file" not in message:
    raise SystemExit("bytecode claiming version 2 while using version 3 ids was not refused: "
                     f"status {refused.returncode}, stderr {message[-400:]!r}")

print("PASS: long-literal bytecode declares version 3 and a version-2 claim is refused")
