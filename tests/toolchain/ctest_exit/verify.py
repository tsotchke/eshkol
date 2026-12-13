"""Verify the exit status contract in a small, deliberately failing CTest project."""
import pathlib
import subprocess
import sys

cmake, ctest, build = sys.argv[1:]
src = pathlib.Path(__file__).resolve().parent
subprocess.run([cmake, "-S", str(src), "-B", build], check=True)
run = subprocess.run([ctest, "--output-on-failure"], cwd=build,
                     stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
failures = pathlib.Path(build, "Testing/Temporary/LastTestsFailed.log")
if run.returncode != 8 or not failures.is_file():
    raise SystemExit(run.stdout)
failed = {line.split(":", 1)[1] for line in failures.read_text().splitlines()}
if (failed != {"false_positive", "no_marker", "unexpected_success", "wrong_status"} or
        "ESHKOL_TEST_COMMAND_FAILED=1" not in run.stdout or
        "Skipped" not in run.stdout):
    raise SystemExit(run.stdout)
print("Verified CTest exit codes, output matching, skipping, inversion and argument forwarding.")
