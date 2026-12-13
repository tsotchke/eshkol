"""Verify the exit status contract in a small, deliberately failing CTest project."""
import pathlib
import subprocess
import sys

cmake, ctest, build = sys.argv[1:]
src = pathlib.Path(__file__).resolve().parent
subprocess.run([cmake, "-S", str(src), "-B", build], check=True)
command = [ctest, "--verbose"]
cache = pathlib.Path(build, "CMakeCache.txt").read_text(encoding="utf-8")
for line in cache.splitlines():
    if line.startswith("CMAKE_CONFIGURATION_TYPES:"):
        command.extend(["-C", line.partition("=")[2].split(";")[0]])
        break
run = subprocess.run(command, cwd=build,
                     stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
failures = pathlib.Path(build, "Testing/Temporary/LastTestsFailed.log")
if run.returncode != 8 or not failures.is_file():
    raise SystemExit(run.stdout)
failed = {}
for line in failures.read_text().splitlines():
    number, name = line.split(":", 1)
    failed[name] = number
exit_mismatches = {
    "false_positive": (1, 0),
    "false_positive_stderr": (17, 0),
    "unexpected_success": (0, 1),
    "wrong_status": (2, 1),
}
if set(failed) != set(exit_mismatches) | {"no_marker"} or "Skipped" not in run.stdout:
    raise SystemExit(run.stdout)
# Verbose CTest prefixes each output line with its test number. Require
# both lines from the same child even when the tests run in parallel.
lines = set(run.stdout.splitlines())
for name, (actual, expected) in exit_mismatches.items():
    prefix = failed[name] + ": "
    marker = f"ESHKOL_TEST_COMMAND_FAILED={actual} expected={expected}"
    if prefix + f"PASS {name}!" not in lines or prefix + marker not in lines:
        raise SystemExit(f"Missing output or exit status for {name}\n{run.stdout}")
print("Verified CTest exits, stdout and stderr matching, skipping, inversion and argument forwarding.")
