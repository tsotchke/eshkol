"""Require every tensor edge case to report a verdict in each execution mode."""
from pathlib import Path
import subprocess
import sys

runner, vm, build = sys.argv[1:]
source = Path(__file__).with_name("tensor_edge_cases_test.esk")
binary = Path(build) / "tensor_edge_cases_aot"
subprocess.run([runner, "-O", "1", "-o", binary, source, "-L" + build],
               timeout=300, check=True)
for mode, cmd in (("jit", [runner, "-r", source, "-L" + build]),
                  ("aot", [binary]), ("vm", [vm, source])):
    result = subprocess.run(cmd, stdout=subprocess.PIPE, text=True,
                            timeout=180, check=True)
    checks = [line for line in result.stdout.splitlines() if line.startswith("PASS: ")]
    if "FAIL" in result.stdout or len(set(checks)) != 26 or len(checks) != 26:
        raise SystemExit(f"{mode} expected 26 distinct passing checks, got {result.stdout!r}")
    print(f"{mode} passed all {len(checks)} tensor edge cases")
