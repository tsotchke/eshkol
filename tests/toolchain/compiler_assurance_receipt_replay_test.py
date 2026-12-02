"""Regrade real receipts after changing one evidence property at a time."""
from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'scripts'))
import run_compiler_assurance as assurance


def check(condition, message):
    if not condition:
        raise AssertionError(message)


def verify(output, source=None):
    args = [sys.executable, '-B', str(ROOT / 'scripts/run_compiler_assurance.py'),
            '--verify', '--output', str(output)]
    if source:
        args += ['--verify-source', str(source)]
    proc = subprocess.run(args, capture_output=True, text=True, timeout=60)
    status = json.loads(proc.stdout)['status']
    check((proc.returncode, status) in ((0, 'PASS'), (1, 'FAIL')), proc.stderr)
    return status


def rewrite(rows, transform):
    for row in rows.values():
        raw = json.loads(row['execution']['stdout'])
        transform(row, raw)
        row['execution']['stdout'] = json.dumps(raw)


def move_finding(row, raw):
    if row['dose']:
        target = next(item for item in raw['results'] if item['findings'])
        other = next(item for item in raw['results'] if not item['findings'])
        other['findings'], target['findings'] = target['findings'], []


def replace_member(row, raw):
    if row['dose']:
        findings = next(item['findings'] for item in raw['results'] if item['findings'])
        findings[0] = 'does not name enum member: AD_NODE_UNRELATED'


def run(evidence, source):
    rows = {p.name: json.loads(p.read_text()) for p in (evidence / 'raw').glob('*.json')}
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        raw_dir = root / 'raw'
        raw_dir.mkdir()

        def exercise(name, changed, expected, reference=None):
            for file in raw_dir.glob('*.json'):
                file.unlink()
            for filename, row in changed.items():
                (raw_dir / filename).write_text(json.dumps(row))
            check(verify(root, reference) == expected, name)

        exercise('original', rows, 'PASS', source)
        event = assurance.execution_event(rows['0-1.json'])
        check((event['raw_gate_verdict'], event['value']) == ('FAIL', 'PASS'), 'injection verdict')
        for label in ('wrong site', 'wrong verdict', 'duplicate seed', 'empty baseline',
                      'unknown schema', 'unknown mutation', 'missing receipt', 'exchanged filenames',
                      'duplicate identity', 'mixed gate', 'mixed source', 'wrong repeat'):
            changed = copy.deepcopy(rows)
            row = changed['0-1.json']
            if label == 'wrong site':
                rewrite(changed, move_finding)
                check(assurance.execution_event(row)['value'] == 'FAIL', 'misattributed event')
            elif label == 'wrong verdict':
                raw = json.loads(row['execution']['stdout'])
                raw['status'] = 'PASS'
                row['execution']['stdout'] = json.dumps(raw)
                check(assurance.execution_event(row)['value'] == 'FAIL', 'contradictory event')
            elif label == 'duplicate seed':
                changed['1-1.json']['frame']['python_hash_seed'] = 0
            elif label == 'empty baseline':
                raw = json.loads(changed['0-0.json']['execution']['stdout'])
                raw['results'] = []
                changed['0-0.json']['execution']['stdout'] = json.dumps(raw)
            elif label == 'unknown schema':
                row['schema'] += '.unknown'
            elif label == 'unknown mutation':
                row['mutation'] = 'unrelated-treatment'
            elif label == 'missing receipt':
                del changed['1-2.json']
            elif label == 'exchanged filenames':
                changed['0-0.json'], changed['0-1.json'] = row, changed['0-0.json']
            elif label == 'duplicate identity':
                row['execution_id'] = changed['0-0.json']['execution_id']
            elif label == 'mixed gate':
                row['gate_sha256'] = 'f' * 64
            elif label == 'mixed source':
                row['source_sha256'] = changed['0-2.json']['source_sha256']
            else:
                rewrite({'one repeat': row}, replace_member)
            exercise(label, changed, 'FAIL')

        if source:
            for label in ('wrong member', 'changed site metadata', 'different revision', 'different source digest'):
                changed = copy.deepcopy(rows)
                if label == 'wrong member':
                    rewrite(changed, replace_member)
                elif label == 'changed site metadata':
                    def change_count(row, raw):
                        raw['results'][0]['members'] += 1
                    rewrite(changed, change_count)
                elif label == 'different revision':
                    for row in changed.values():
                        row['git_sha'] = 'f' * 40
                else:
                    for row in changed.values():
                        if row['dose'] == 1:
                            row['source_sha256'] = 'f' * 64
                exercise(label + ' internally consistent', changed, 'PASS')
                exercise(label + ' contradicted by source', changed, 'FAIL', source)
    print('Stored receipt and event controls passed.' if source is None
          else 'Stored receipt, event and independent source replay controls passed.')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--evidence', type=Path, default=ROOT / '.icc/evidence/compiler-assurance')
    parser.add_argument('--source-tree', type=Path, help='trusted checkout which generated the supplied evidence')
    args = parser.parse_args()
    run(args.evidence, args.source_tree)
