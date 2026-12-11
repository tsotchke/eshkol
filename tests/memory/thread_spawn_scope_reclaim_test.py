"""Exercise worker allocation during parent scope rewind in JIT and AOT."""
import os
from pathlib import Path
import signal
import subprocess
import sys

runner, build = sys.argv[1:]
source = Path(__file__).with_suffix(".esk")
binary = Path(build) / "thread_scope_reclaim"
subprocess.run([runner, "-O", "1", "-o", binary, source, "-L" + build],
               timeout=300, check=True)
for command in ([runner, "-r", source, "-L" + build], [binary]):
    for workers in (1, 8):
        for variant in ("idle", "spin"):
            env = dict(os.environ, W=str(workers), V=variant)
            proc = subprocess.Popen(command, env=env, start_new_session=True,
                                    stdout=subprocess.PIPE, text=True)
            try:
                output, _ = proc.communicate(timeout=120)
            except subprocess.TimeoutExpired:
                os.killpg(proc.pid, signal.SIGKILL)
                proc.communicate()
                raise
            expected = "RESULT (" + " ".join(["20000"] * workers) + ")"
            if proc.returncode or output.strip() != expected:
                raise SystemExit(f"{command[0]} {workers} {variant} exited {proc.returncode}, got {output!r}")
            print(command[0], variant, workers, output.strip(), flush=True)
