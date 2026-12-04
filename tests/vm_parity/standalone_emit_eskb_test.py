#!/usr/bin/env python3
"""Standalone VM --emit-eskb writes a real metadata-carrying module."""
import os
import struct
import subprocess
import sys
import tempfile
from pathlib import Path


def main() -> int:
    if len(sys.argv) != 2:
        print("usage: standalone_emit_eskb_test.py VM", file=sys.stderr)
        return 2
    vm = Path(sys.argv[1])
    with tempfile.TemporaryDirectory(prefix="standalone-eskb-") as d:
        root = Path(d)
        source = root / "forward.esk"
        output = root / "forward.eskb"
        source.write_text(
            "(define (read-later) later)\n"
            "(define later 5)\n"
            "(display (read-later))\n(newline)\n"
        )
        env = {**os.environ, "ESHKOL_VM_NO_DISASM": "1"}
        result = subprocess.run(
            [str(vm), "--emit-eskb", str(output), str(source)],
            capture_output=True, text=True, check=False, timeout=120, env=env,
        )
        if result.returncode != 0 or not output.is_file():
            print(f"FAIL: rc={result.returncode} output={result.stdout!r} "
                  f"stderr={result.stderr!r}", file=sys.stderr)
            return 1
        if output.read_bytes()[:4] != struct.pack("<I", 0x45534B42):
            print("FAIL: emitted file has no ESKB magic", file=sys.stderr)
            return 1
        if result.stdout != "5\n":
            print(f"FAIL: forward-reference output={result.stdout!r}", file=sys.stderr)
            return 1
        replay = subprocess.run(
            [str(vm), str(output)], capture_output=True, text=True, check=False, timeout=120, env=env,
        )
        if replay.returncode != 0 or replay.stdout != result.stdout:
            print(f"FAIL: saved ESKB replay returned {replay.returncode} and {replay.stdout!r}",
                  file=sys.stderr)
            return 1
    print("PASS: standalone VM emitted ESKB with forward reference")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
