"""Check complete concurrent records on three stable sinks with a native Eshkol build."""
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile


def distinct_fields(pairs):
    fields = dict(pairs)
    if len(fields) != len(pairs):
        raise ValueError("duplicate JSON field")
    return fields


def check_records(data):
    expected = {(worker, seq) for worker in range(1, 5) for seq in range(1, 51)}
    for line in data.splitlines():
        row = json.loads(line, object_pairs_hook=distinct_fields)
        if row["msg"] != "record" or row["level"] != "info":
            raise ValueError("incorrect log record")
        expected.remove((row["owner"], row["seq"]))
    if expected:
        raise ValueError(f"{len(expected)} missing records")


def main():
    runner = Path(sys.argv[1]).resolve()
    fixture = Path(__file__).with_name("logging_concurrent.esk").resolve()
    with tempfile.TemporaryDirectory() as work:
        exe = Path(work) / "writers"
        subprocess.run([runner, "-o", exe, fixture], cwd=work, check=True, timeout=120)
        failures = []
        for sink in ("stdout", "file", "string"):
            result = subprocess.run([exe], cwd=work, capture_output=True, timeout=60,
                                    env={**os.environ, "LOG_TEST_SINK": sink})
            try:
                result.check_returncode()
                data = result.stdout
                if sink == "file":
                    if data:
                        raise ValueError("file sink wrote to stdout")
                    data = (Path(work) / "records.jsonl").read_bytes()
                if sink == "string":
                    marker = b"captured string port\n"
                    if not data.startswith(marker):
                        raise ValueError("records escaped the string port")
                    data = data[len(marker):]
                check_records(data)
                print(f"{sink}: 200 complete records")
            except (ValueError, KeyError, OSError, subprocess.CalledProcessError) as error:
                failures.append(f"{sink}: {error}")
        if failures:
            raise SystemExit("\n".join(failures))


if __name__ == "__main__":
    main()
