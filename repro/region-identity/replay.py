"""Check object identity on all three engines. No failed assertion counts as a pass."""
import argparse
import os
from pathlib import Path
import re
import subprocess
import tempfile

SOURCE = Path(__file__).with_name("identity.esk").resolve()
NAMES = re.findall(r'^\(report "([^"]+)"', SOURCE.read_text(), re.M)


def check(name, command, env):
    result = subprocess.run(command, env=env, text=True, stdout=subprocess.PIPE,
                            timeout=600, check=True)
    lines = result.stdout.splitlines()
    print(name, flush=True)
    if len(lines) != len(NAMES) + 2 or lines[-2] != "":
        raise SystemExit(f"{name}: incomplete transcript: {lines!r}")
    failures = []
    for key, line in zip(NAMES, lines):
        if not line.startswith(key + " "):
            raise SystemExit(f"{name}: missing observation {key}")
        if " FAIL expected " in line:
            failures.append(key)
            print("  " + line)
        elif not line.endswith(" ok"):
            raise SystemExit(f"{name}: invalid observation {line!r}")
    verdict = "FAILURES " + str(len(failures)) if failures else "ALL PASS"
    if lines[-1] != "region store identity: " + verdict:
        raise SystemExit(f"{name}: inconsistent verdict {lines[-1]!r}")
    print(f"{len(failures)} of {len(NAMES)} failed", flush=True)
    return failures


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--compiler", type=Path, required=True)
    parser.add_argument("--vm", type=Path)
    args = parser.parse_args()
    exe = args.compiler.resolve()
    vm = args.vm or exe.with_name("eshkol-vm-standalone-test")
    link = "-L" + str(exe.parent)
    env = dict(os.environ, ESHKOL_ARENA_POISON="1", ESHKOL_JIT_CACHE="0")
    if len(NAMES) != 22 or len(set(NAMES)) != 22:
        raise SystemExit("fixture names changed")
    with tempfile.TemporaryDirectory() as work:
        native = Path(work) / "native"
        image = Path(work) / "identity.eskb"
        subprocess.run([exe, "-o", native, SOURCE, link], check=True, timeout=600)
        subprocess.run([exe, "--profile", "hosted-vm", "--emit-eskb", image,
                        SOURCE, link], check=True, timeout=600)
        results = [check("VM", [vm, image], env),
                   check("JIT", [exe, "-r", SOURCE, link], env),
                   check("AOT", [native], env)]
    if any(results):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
