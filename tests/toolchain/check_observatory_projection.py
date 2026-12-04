"""Offline cross-check of an AOT reader against the compiler's existing raw receipts."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile


def digest(b):
    return hashlib.sha256(b).hexdigest()


def wire(rows):
    return b"".join(json.dumps(row).encode("ascii") + b"\n" for row in rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reader", type=Path)
    parser.add_argument("source", type=Path)
    parser.add_argument("--cohort", type=Path)
    parser.add_argument("--reference", type=Path, help="independent Python comparison if available")
    args = parser.parse_args()
    root = args.source.resolve()
    sys.path.insert(0, str(root / "scripts"))
    from run_compiler_assurance import execution_event, validate

    cohort = args.cohort or root / ".icc/evidence/compiler-assurance"
    paths = sorted((cohort / "raw").glob("*.json"))
    def snapshot():
        return {p.name: digest(p.read_bytes()) for p in paths}

    before = snapshot()
    raw = [json.loads(p.read_bytes()) for p in paths]
    assert validate(raw)["status"] == "PASS"
    events = [execution_event(row) for row in raw]
    data = wire([{"kind": "compiler_assurance", "evidence": "PRIVATE"}] +
                [dict(e, diagnostics=["PRIVATE", {"argv": [True, None]}]) for e in events])
    reader = args.reader.resolve()
    def run(buf):
        return subprocess.run([reader], input=buf, capture_output=True, timeout=15)

    def decode(buf):
        p = run(buf)
        assert p.returncode == 0, (p.returncode, p.stderr[:200])
        scopes = json.loads(p.stdout)["resourceLogs"][0]["scopeLogs"]
        assert len(scopes) == 1 and scopes[0]["scope"] == {"name": "eshkol.compiler_assurance"}
        return [{a["key"]: a["value"] for a in log["attributes"]} for log in scopes[0]["logRecords"]]

    output = run(data).stdout
    assert b"PRIVATE" not in output and run(data).stdout == output
    logs = decode(data)
    assert len(logs) == 12 and len({e["execution_id"] for e in events}) == 12
    for log, event, receipt in zip(logs, events, raw):
        assert log == {"eshkol." + k: ({"intValue": str(v)} if type(v) is int else {"stringValue": v})
                       for k, v in event.items() if k != "kind" and v is not None}
        assert log["eshkol.execution_id"]["stringValue"] == receipt["execution_id"]
    assert sum(e["raw_gate_verdict"] == "FAIL" and e["value"] == "PASS" and
               e["actual_exit_code"] == e["expected_exit_code"] == 1 for e in events) == 8

    if args.reference:
        with tempfile.TemporaryDirectory() as td:
            f = Path(td) / "trace.jsonl"
            f.write_bytes(data)
            reference = subprocess.check_output([sys.executable, "-I", "-S", args.reference, f])
            assert json.loads(reference) == json.loads(output)

    sample = events[1]
    variations = [dict(sample, actual_exit_code=v) for v in [None, -11, -(2**63), 2**63-1]]
    for v, record in zip(variations, decode(wire(variations))):
        if v["actual_exit_code"] is None:
            assert "eshkol.actual_exit_code" not in record
        else:
            assert record["eshkol.actual_exit_code"] == {"intValue": str(v["actual_exit_code"])}
    assert decode(wire([dict(sample, raw_gate_verdict="PASS", value="FAIL", actual_exit_code=0)]))[0][
        "eshkol.value"] == {"stringValue": "FAIL"}
    assert decode(b'') == [] and decode(wire([{}, {"kind": "other"}])) == []
    assert decode(wire([sample]).replace(b'"kind"', b'"k\\u0069nd"')) == decode(wire([sample]))
    invalid = [wire([dict(sample, **{k: v})]) for k, v in (
        ("execution_id", "PRIVATE"), ("control", "PRIVATE"),
        ("raw_gate_verdict", "true"), ("value", True), ("dose", False),
        ("expected_exit_code", 0.1), ("actual_exit_code", []), ("actual_exit_code", 2**63),
        ("actual_exit_code", -2**63-1))]
    invalid += [wire([{k: v for k, v in sample.items() if k != "actual_exit_code"}]),
                b'{} trailing', b'{"a":1,}', b'{"a":01}', b'{"a":[1,]}',
                b'{"a":"\\q"}', b'{"a":1e}', b'{"kind":"a","kind":"b"}',
                b'{"a":' + b'['*40 + b']'*40 + b'}', b'{}\n'*257, b' '*65537]
    for i, bad in enumerate(invalid):
        p = run(wire([sample]) + bad)
        assert p.returncode and not p.stdout and b"PRIVATE" not in p.stderr, (i, p)
    read_fd, write_fd = os.pipe()
    os.close(read_fd)
    with os.fdopen(write_fd, "wb") as broken:
        unplug = subprocess.run([reader], input=data, stdout=broken, stderr=subprocess.PIPE, timeout=15)
    assert unplug.returncode != 0
    assert snapshot() == before and validate(raw)["status"] == "PASS"
    print(json.dumps(dict(records=len(logs), injected_detected=8, invalid_refused=len(invalid),
                          unplug_exit=unplug.returncode, raw_sha256=before,
                          reader_sha256=digest(reader.read_bytes()), trace_sha256=digest(data),
                          projection_sha256=digest(output), reference_equal=True if args.reference else None)))


if __name__ == "__main__":
    main()
