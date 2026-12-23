#!/usr/bin/env python3
"""Execute compiler gate treatments and record ICC-consumable, raw evidence.

Dose is the number of closed-enum cases removed from real compiler source in
an isolated source projection. Each observation runs the unmodified production
gate in a fresh process. Baselines are independent executions, not copied rows.
The optional runtime lane separately executes real compiler capability probes.
No mutation of the user's checkout or toolchain is performed.
"""
from __future__ import annotations
import argparse
import hashlib
import json
import os
import re
from pathlib import Path
import shutil
import statistics
import subprocess
import sys
import tempfile
import time
import uuid

ROOT = Path(__file__).resolve().parents[1]


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2) + '\n')


def execute(argv, cwd, env=None):
    start = time.time()
    try:
        proc = subprocess.run(argv, cwd=cwd, env=env, text=True, capture_output=True, timeout=120)
        return {'argv': argv, 'exit_code':proc.returncode, 'stdout':proc.stdout,
                'stderr':proc.stderr, 'started_at':start, 'elapsed_s':time.time()-start}
    except subprocess.TimeoutExpired as exc:
        return {'argv':argv, 'exit_code':124, 'stdout':str(exc.stdout or ''),
                'stderr':str(exc.stderr or ''), 'started_at':start, 'elapsed_s':time.time()-start}


TARGET_PATH = 'lib/backend/tensor_backward.cpp'
TARGET_FUNCTION = 'eshkol_tensor_backward_dispatch'
TARGET_SITE = f'{TARGET_PATH}:{TARGET_FUNCTION}'
SCHEMA = 'eshkol.compiler_assurance.observation.v1'


def parse_report(stdout):
    report = json.loads(stdout)
    if not isinstance(report['results'], list):
        raise ValueError('invalid dispatch site list')
    for item in report['results']:
        item['site'] = item['site'].replace('\\', '/')
    return report


def grade_observation(row):
    """Independently grade the raw gate report against this experiment's treatment."""
    dose = row['dose']
    if (row['schema'] != SCHEMA or row['mutation'] != 'remove-closed-enum-case'
            or type(dose) is not int or dose not in (0, 1, 2)):
        raise ValueError('unknown closed-enum observation')
    raw = row['execution']
    report = parse_report(raw['stdout'])
    if (row.get('parse_error') or report['error'] is not None
            or report['status'] != ('FAIL' if dose else 'PASS')
            or type(raw['exit_code']) is not int or raw['exit_code'] != int(dose > 0)):
        raise ValueError('raw verdict or exit disagrees with the control')
    members = None
    sites = set()
    for result in report['results']:
        site = result['site']
        findings = result['findings']
        if not site or site in sites or not isinstance(findings, list):
            raise ValueError('duplicate or malformed dispatch site')
        sites.add(site)
        if site == TARGET_SITE:
            if result['enum'] != 'ad_node_type_t':
                raise ValueError('wrong target enum')
            members = set()
            for finding in findings:
                match = re.fullmatch(r'does not name enum member: (AD_NODE_\w+)', finding)
                if not match or match[1] in members:
                    raise ValueError('unexpected or duplicate finding on the target switch')
                members.add(match[1])
        elif findings:
            raise ValueError(f'finding outside the target switch: {site}')
    if (members is None or len(members) != dose or type(row['score']) is not int
            or row['score'] != len(members)):
        raise ValueError('target findings disagree with dose or score')
    return members, sites, report


def validate(rows, reference=None):
    errors = []
    scores = {dose: [] for dose in (0, 1, 2)}
    ids, frames = set(), set()
    treatments = {}
    common = None
    if len(rows) != 12:
        errors.append('expected twelve distinct process executions')
    for index, row in enumerate(rows):
        try:
            members, sites, report = grade_observation(row)
            dose, seed = row['dose'], row['frame']['python_hash_seed']
            eid = row['execution_id']
            if not isinstance(eid, str) or not eid or eid in ids:
                raise ValueError('missing or duplicate execution identity')
            if type(seed) is not int or seed not in range(4) or (seed, dose) in frames:
                raise ValueError('missing or duplicate seed/dose combination')
            if (not re.fullmatch('[0-9a-f]{40}(?:[0-9a-f]{24})?', row['git_sha'])
                    or not re.fullmatch('[0-9a-f]{64}', row['gate_sha256'])
                    or not re.fullmatch('[0-9a-f]{64}', row['source_sha256'])):
                raise ValueError('invalid revision or source digest')
            cohort = (row['git_sha'], row['gate_sha256'], sites)
            if common is not None and common != cohort:
                raise ValueError('revision, gate or observed site set changed across repeats')
            identity = (row['source_sha256'], members)
            if dose in treatments and treatments[dose] != identity:
                raise ValueError('source or removed members changed within dose')
            if reference is not None:
                gate_digest, expected = reference
                digests, expected_members, replayed = expected[dose]
                if (row['gate_sha256'] != gate_digest or row['source_sha256'] not in digests
                        or members != expected_members
                        or json.dumps(report, sort_keys=True) != json.dumps(replayed, sort_keys=True)):
                    raise ValueError('recorded evidence disagrees with the supplied source')
            common = cohort
            ids.add(eid)
            frames.add((seed, dose))
            treatments[dose] = identity
            scores[dose].append(row['score'])
        except (AttributeError, KeyError, TypeError, ValueError) as exc:
            errors.append(f'observation {index}: {exc}')
    if not errors:
        if len({item[0] for item in treatments.values()}) != 3:
            errors.append('different doses share a source digest')
        if not treatments[1][1] < treatments[2][1]:
            errors.append('two-case treatment does not extend the one-case treatment')
    if errors:
        return {'status': 'FAIL', 'errors': errors}
    noise = max(max(v)-min(v) for v in scores.values())
    margin = min(min(scores[1]),min(scores[2])) - max(scores[0])
    return {'status':'PASS','errors':[],
            'scores':scores,'measured_noise_range':noise,'treatment_margin':margin,
            'instrument_resolution':1,'decision_threshold':0.5,
            'noise_method':'maximum within-dose range of four fresh process observations; findings are integer counts'}


def source_reference(root, revision):
    """Replay the explicitly selected checkout. Receipt argv and paths are never used."""
    import gate_exhaustive_dispatch as gate

    if not (root / '.git').exists():
        raise ValueError('--verify-source requires a Git checkout at the recorded revision')
    head = subprocess.run(['git', 'rev-parse', '--verify', 'HEAD'], cwd=root,
                          capture_output=True, text=True)
    if head.returncode or head.stdout.strip() != revision:
        raise ValueError('recorded revision disagrees with the supplied checkout')
    source_path = root / TARGET_PATH
    source = source_path.read_text(encoding='utf-8')
    try:
        body = gate.function_body(source, TARGET_FUNCTION)
    except gate.GateError as exc:
        raise ValueError(str(exc)) from exc
    labels = list(re.finditer(r'case\s+(AD_NODE_\w+)\s*:', body))[:2]
    if len({label[1] for label in labels}) != 2:
        raise ValueError('cannot identify two distinct treatment labels')

    script = Path('scripts/gate_exhaustive_dispatch.py')
    reference = {}
    with tempfile.TemporaryDirectory(prefix='eshkol-assurance-replay-') as tmp:
        tree = Path(tmp)
        # Historical gates registered different translation units. Give the
        # selected gate its own source layout, including its registry inputs.
        for directory in ('inc', 'lib', 'cmake'):
            if (root / directory).exists():
                shutil.copytree(root / directory, tree / directory)
        shutil.copyfile(root / 'CMakeLists.txt', tree / 'CMakeLists.txt')
        (tree / script.parent).mkdir()
        shutil.copyfile(root / script, tree / script)
        for dose in (0, 1, 2):
            altered = body
            for label in reversed(labels[:dose]):
                altered = altered[:label.start()] + altered[label.end():]
            treatment = source.replace(body, altered, 1)
            (tree / TARGET_PATH).write_text(treatment, encoding='utf-8')
            raw = execute([sys.executable, '-IBS', str(script), '--format', 'json', '--no-trace'], tree)
            if raw['exit_code'] != int(dose > 0):
                raise ValueError(f'source replay at dose {dose} exited {raw["exit_code"]}')
            report = parse_report(raw['stdout'])
            # The producer writes text using its host newline convention.
            digests = {hashlib.sha256(treatment.replace('\n', nl).encode('utf-8')).hexdigest()
                       for nl in ('\n', '\r\n')}
            reference[dose] = digests, {label[1] for label in labels[:dose]}, report
    return digest(root / script), reference


def corpus(root, out):
    import gate_exhaustive_dispatch as gate
    rows=[]
    head=subprocess.check_output(['git','rev-parse','HEAD'],cwd=root,text=True).strip()
    with tempfile.TemporaryDirectory(prefix='eshkol-assurance-') as temp:
        projection=Path(temp)
        files={s['file'] for s in gate.SITES}|{s['enum_file'] for s in gate.SITES}|{
            gate.AD_REGISTRY,gate.BRIDGE_IMPL,gate.CMAKELISTS,'scripts/gate_exhaustive_dispatch.py'}
        files.update(str(p.relative_to(root)) for p in (root/'cmake').glob('Eshkol*.cmake'))
        for rel in files:
            target=projection/rel
            target.parent.mkdir(parents=True,exist_ok=True)
            shutil.copy2(root/rel,target)
        target=projection/TARGET_PATH
        original=target.read_text()
        # Mutate actual cases in the actual first registered dispatcher.
        body=gate.function_body(original,TARGET_FUNCTION)
        cases=re.findall(r'case\s+(AD_NODE_\w+)\s*:',body)
        if len(cases)<2: raise RuntimeError('cannot find two mutation anchors')
        for repeat in range(4):
            for dose in (0,1,2):
                altered=body
                for member in cases[:dose]:
                    altered=re.sub(r'case\s+'+member+r'\s*:', '', altered, count=1)
                target.write_text(original.replace(body,altered,1))
                raw=execute([sys.executable,str(projection/'scripts/gate_exhaustive_dispatch.py'),
                             '--format','json','--no-trace'],projection,dict(os.environ,PYTHONHASHSEED=str(repeat)))
                row={'schema':SCHEMA,'execution_id':str(uuid.uuid4()),
                     'git_sha':head,'gate_sha256':digest(root/'scripts/gate_exhaustive_dispatch.py'),
                     'source_sha256':digest(target),'dose':dose,'execution':raw,
                     'mutation':'remove-closed-enum-case','score':None,
                     'frame':{'python_hash_seed':repeat,'interpreter':sys.executable}}
                try:
                    report=json.loads(raw['stdout'])
                    if report.get('error'): raise ValueError(report['error'])
                    row['score']=sum(len(x['findings']) for x in report['results'])
                except (ValueError,KeyError,TypeError) as exc: row['parse_error']=str(exc)
                rows.append(row)
                # The full raw execution lives separately so constant process
                # metadata is not misrepresented as treatment-response metrics.
                write(out/'raw'/f'{repeat}-{dose}.json',row)
                write(out/'closed-enum'/f'{repeat}-{dose}.json',{
                    'schema':row['schema'],'execution_id':row['execution_id'],'dose':dose,
                    'gate_score':row['score'],'raw_receipt':str(out/'raw'/f'{repeat}-{dose}.json'),
                    'source_sha256':row['source_sha256'],'git_sha':head})
    # ICC's generic stated-criteria schema accepts compiler gates as ratchet
    # observations. Only equivalent source hashes pair for noise; treatment
    # sources remain distinct. Frames are real PYTHONHASHSEED perturbations.
    certificates=[]
    for row in rows:
        frame_hash=hashlib.sha256(json.dumps(row['frame'],sort_keys=True).encode()).hexdigest()
        certificates.append({'id':row['execution_id'],'frame_hash':frame_hash,
            'certificate_path':str(out/'gate_frame_observations.jsonl'),
            'certificate':{'schema':'icc.gate_frame_certificate.v1',
                'weights_hash':row['source_sha256'],'gate':'compiler_closed_enum',
                'frame':row['frame'],'icc_ratchet_verification':{'latest':{
                    'frame_hash':frame_hash,'passed':row['execution']['exit_code']==0,
                    'criteria':[{'metric':'missing_cases','score':row['score'],
                                 'threshold':0.5,'direction':'max'}]}}}})
    (out/'gate_frame_observations.jsonl').write_text(''.join(json.dumps(c)+'\n' for c in certificates))
    report=validate(rows)
    write(out/'sensitivity.json',report)
    return report,rows


PROBES = {
    'captured-closure': ('(let ((x 40)) (display ((lambda (y) (+ x y)) 2)))','42'),
    'case-lambda': ('(display ((case-lambda (() 0) ((x) (+ x 1))) 41))','42'),
    'parameter-call': ('(define p (make-parameter 42)) (display (p))','42'),
    'apply-capture': ('(let ((x 40)) (display (apply (lambda (y) (+ x y)) (list 2))))','42'),
}


def runtime(root, binary, out):
    rows=[]
    if not binary.is_file(): return {'status':'FAIL','errors':[f'missing compiler {binary}']}
    before=digest(binary)
    with tempfile.TemporaryDirectory(prefix='eshkol-capability-') as temp:
        env=dict(os.environ,ESHKOL_JIT_CACHE_DIR=str(Path(temp)/'cache'))
        for name,(program,expected) in PROBES.items():
            raw=execute([str(binary),'-e',program],root,env)
            row={'name':name,'program':program,'expected':expected,'execution':raw,
                 'binary_sha256':before,'status':'PASS' if raw['exit_code']==0 and raw['stdout'].strip()==expected else 'FAIL'}
            rows.append(row)
    report={'status':'PASS' if all(r['status']=='PASS' for r in rows) and before==digest(binary) else 'FAIL',
            'binary':str(binary),'binary_sha256':before,'probes':rows}
    write(out/'runtime.json',report)
    return report


def execution_event(row):
    """Grade a control against its expected exit while retaining the raw result."""
    dose = row.get('dose')
    expected_exit = int(dose > 0) if type(dose) is int and dose in (0, 1, 2) else None
    raw = row.get('execution')
    raw = raw if isinstance(raw, dict) else {}
    try:
        grade_observation(row)
        passed = True
    except (AttributeError, KeyError, TypeError, ValueError):
        passed = False
    return {'kind':'compiler_assurance_execution','name':'closed_enum_dispatch',
            'value':'PASS' if passed else 'FAIL','execution_id':row.get('execution_id'),
            'dose':dose,'expected_exit_code':expected_exit,
            'actual_exit_code':raw.get('exit_code'),
            'raw_gate_verdict':'PASS' if raw.get('exit_code')==0 else 'FAIL',
            'control':'baseline' if dose==0 else 'removed-enum-case'}


def self_test():
    rows = []
    for dose in (0, 1, 2):
        findings = ['does not name enum member: AD_NODE_' + name for name in ('A', 'B')[:dose]]
        report = {'status': 'FAIL' if dose else 'PASS', 'error': None, 'results': [
            {'site': TARGET_SITE, 'enum': 'ad_node_type_t', 'findings': findings}]}
        for seed in range(4):
            rows.append({'schema': SCHEMA, 'mutation': 'remove-closed-enum-case',
                         'dose': dose, 'score': dose, 'execution_id': str(uuid.uuid4()),
                         'gate_sha256': 'a'*64, 'source_sha256': str(dose)*64, 'git_sha': 'b'*40,
                         'frame': {'python_hash_seed': seed},
                         'execution': {'exit_code': int(dose > 0), 'stdout': json.dumps(report)}})
    if validate(rows)['status']!='PASS': raise AssertionError('valid controls rejected')
    if any(execution_event(row)['value']!='PASS' for row in rows):
        raise AssertionError('expected control outcomes rejected')
    import copy
    for defect in ('empty','constant','noise','duplicates','failed-baseline','parse-error','forged-score'):
        bad=copy.deepcopy(rows)
        if defect=='empty': bad=[]
        elif defect=='constant':
            for row in bad: row['score']=0
        elif defect=='noise':
            bad[4]['score']=20
            bad[4]['execution']['stdout']=json.dumps({'results':[{'findings':['missing']*20}]})
        elif defect=='duplicates': bad[1]['execution_id']=bad[0]['execution_id']
        elif defect=='failed-baseline': bad[0]['execution']['exit_code']=1
        elif defect=='parse-error': bad[0]['parse_error']='malformed output'
        else: bad[0]['score']=8
        if validate(bad)['status']!='FAIL': raise AssertionError(f'{defect} survived')
    for defect in ('baseline-exit','surviving-treatment','signal','timeout',
                   'parse-error','forged-score','missing-findings'):
        bad=copy.deepcopy(next(row for row in rows if row['dose']==1))
        if defect=='baseline-exit':
            bad=copy.deepcopy(rows[0]);bad['execution']['exit_code']=1
        elif defect=='surviving-treatment': bad['execution']['exit_code']=0
        elif defect=='signal': bad['execution']['exit_code']=-11
        elif defect=='timeout': bad['execution']['exit_code']=124
        elif defect=='parse-error': bad['execution']['stdout']='not JSON'
        elif defect=='forged-score': bad['score']=8
        else: bad['execution']['stdout']=json.dumps({'results':[]});bad['score']=0
        if execution_event(bad)['value']!='FAIL':
            raise AssertionError(f'{defect} event reported success')
    event=execution_event(next(row for row in rows if row['dose']==1))
    if (event['expected_exit_code'],event['actual_exit_code'],event['raw_gate_verdict'])!=(1,1,'FAIL'):
        raise AssertionError('raw rejection evidence was lost')
    return {'status':'PASS','controls':7,'event_controls':7}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,default=ROOT)
    p.add_argument('--output',type=Path,default=ROOT/'.icc/evidence/compiler-assurance')
    p.add_argument('--binary',type=Path)
    p.add_argument('--runtime-only',action='store_true')
    p.add_argument('--self-test',action='store_true')
    p.add_argument('--verify',action='store_true',help='fail closed on missing, incomplete, or vacuous stored executions')
    p.add_argument('--verify-source', type=Path, metavar='TREE',
                   help='with --verify, replay the gate from trusted checkout TREE and compare each complete raw report')
    a=p.parse_args()
    if a.verify_source and not a.verify:
        p.error('--verify-source requires --verify')
    if a.self_test:
        print(json.dumps(self_test())); return 0
    if a.verify:
        try:
            rows = []
            for path in sorted((a.output/'raw').glob('*.json')):
                row = json.loads(path.read_text())
                if path.name != f"{row['frame']['python_hash_seed']}-{row['dose']}.json":
                    raise ValueError(f'{path.name}: filename disagrees with frame or dose')
                rows.append(row)
            report = validate(rows)
            if report['status'] == 'PASS' and a.verify_source:
                if rows[0]['gate_sha256'] != digest(a.verify_source / 'scripts/gate_exhaustive_dispatch.py'):
                    raise ValueError('gate digest disagrees with the supplied source')
                report = validate(rows, source_reference(a.verify_source, rows[0]['git_sha']))
                if report['status'] == 'PASS':
                    report['source_replay'] = {'revision': rows[0]['git_sha'], 'doses': 3, 'receipts': len(rows)}
        except (OSError, KeyError, TypeError, ValueError, RuntimeError) as exc:
            report = {'status': 'FAIL', 'errors': [str(exc)]}
        print(json.dumps(report,indent=2))
        return report['status']!='PASS'
    # Replace only this runner's own evidence tree; never union stale passes.
    if a.output.exists():
        if not (a.output/'assurance-owner').is_file():
            p.error('output exists without assurance-owner; choose a fresh directory')
        shutil.rmtree(a.output)
    a.output.mkdir(parents=True)
    (a.output/'assurance-owner').write_text('run_compiler_assurance.py\n')
    report,rows=({'status':'PASS'},[]) if a.runtime_only else corpus(a.root,a.output)
    if a.runtime_only and not a.binary: p.error('--runtime-only requires --binary')
    if a.binary:
        report['runtime']=runtime(a.root,a.binary.resolve(),a.output)
        if report['runtime']['status']!='PASS': report['status']='FAIL'
    trace=a.root/('.icc/runtime-traces/compiler-capabilities.jsonl' if a.runtime_only else '.icc/runtime-traces/compiler-assurance.jsonl')
    trace.parent.mkdir(parents=True,exist_ok=True)
    events=[{'kind':'compiler_assurance','name':'compiler_gate_sensitivity','value':report['status'],
             'evidence':str(a.output),'timestamp':time.time()}] if not a.runtime_only else []
    events += [execution_event(r) for r in rows]
    if a.binary: events.append({'kind':'compiler_assurance','name':'compiler_runtime_capabilities','value':report['runtime']['status']})
    text=''.join(json.dumps(e)+'\n' for e in events)
    trace.write_text(text)
    oracle_trace=a.root/'scripts/icc_traces'/trace.name
    oracle_trace.parent.mkdir(parents=True,exist_ok=True)
    oracle_trace.write_text(text)
    print(json.dumps(report,indent=2))
    return report['status']!='PASS'

if __name__=='__main__': sys.exit(main())
