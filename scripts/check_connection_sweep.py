"""Grade the events emitted by one invocation of the Connection producer."""
import json
from pathlib import Path
import sys

import yaml


ACTIONS = {
    "v1.4-connection": "run_v14_connection_gate",
    "v1.4.1-connection-stage": "./scripts/run_v14_connection_gate.sh --v1.4.1-stage",
}
AGGREGATE = "v14_connection_sweep_clean"


def evaluate(target, trace, run_id, contracts):
    oracle, = [row for row in contracts["oracles"] if row["name"] == target]
    expected = set()
    for row in oracle["requires"]:
        if row.get("action") != ACTIONS[target]:
            continue
        name, = row["runtime_event"]["event_names"]
        if name == AGGREGATE:
            continue
        if name in expected:
            raise ValueError(f"duplicate criterion {name}")
        expected.add(name)
    if not expected or not run_id:
        raise ValueError("empty required probe set or missing run ID")

    seen = set()
    errors = []
    for line_number, line in enumerate(trace, 1):
        event = json.loads(line)
        if not isinstance(event, dict):
            raise ValueError(f"line {line_number} is not an event")
        name = event.get("name")
        if name not in expected or name in seen:
            errors.append(f"unexpected or duplicate {name!r}")
        seen.add(name)
        if event.get("run_id") != run_id or event.get("kind") != "v1_4_connection":
            errors.append(f"foreign event {name!r}")
        if event.get("value") != "PASS":
            errors.append(f"{name!r} returned {event.get('value')!r}")
    errors.extend(f"missing {name}" for name in sorted(expected - seen))
    if errors:
        raise ValueError(", ".join(errors))
    return len(expected)


def main():
    target, path, run_id = sys.argv[1:]
    config = Path(__file__).resolve().parents[1] / ".icc" / "completion-oracles.yaml"
    try:
        with open(path, encoding="utf-8") as stream:
            count = evaluate(target, stream, run_id, yaml.safe_load(config.read_text()))
    except (KeyError, TypeError, OSError, ValueError, yaml.YAMLError) as exc:
        print(exc, file=sys.stderr)
        return 1
    print(f"all {count} required probes passed once")
    return 0


if __name__ == "__main__":
    sys.exit(main())
