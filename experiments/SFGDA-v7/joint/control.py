"""Joint tier-1 approvals, launch identity and role access lists."""
from pathlib import Path
import re
import sys
import tempfile

HERE = Path(__file__).resolve().parent
EXP = HERE.parent
ROOT = EXP.parents[1]
IMPORTS = (HERE, EXP/'scripts', EXP, ROOT)
sys.path[:0] = list(map(str, IMPORTS))

import common as v7
from common import (FREEZE, LARGE_ABOVE, MAX_LARGE, blind, canonical, check, digest, external_record,
                    gpu_metadata, is_pin, label_file, read, sha, shard_file, source)
from inherit_v7 import inherited, parent_pins, scope
from joint_roster import HIST, KEYS, PIN

ID = dict(version='SFGDA-v3.1-v7-joint', revision='R1')
BUDGET = dict(sources=220, transfers=660, logical_rows=3385140)
SYNTHETIC = ('SyntheticMutagenicity_node', 'SyntheticFRANKENSTEIN_node', 'Syntheticogbg-molhiv_node')
SYNTHETIC_BUDGET = dict(sources=len(SYNTHETIC), transfers=len(SYNTHETIC),
                        logical_rows=len(SYNTHETIC)*len(KEYS))
SUCCESS = 'SUCCESS.json'
WORKERS_PER_GPU = 12
MAX_WORKERS = 2 * WORKERS_PER_GPU
check(len(KEYS) == 5129 and len(HIST) == 4647 and MAX_LARGE == 8, 'wrong registration')


def snapshot(synthetic=False):
    files = v7.snapshot(synthetic)
    extra = [HERE/'PLAN.md', *sorted(HERE.rglob('*.py'))]
    for version in ('3.1', '4', '5', '6', '6.1'):
        folder = EXP.parent / ('SFGDA-v' + version)
        extra.extend([folder/'configs/plan.json', *sorted((folder/'src').rglob('*.py'))])
    files.update({str(path.relative_to(ROOT)): sha(path) for path in extra})
    return files


def _policy(run_id, out, gpus, workers, parent, synthetic, freeze_sha256, run_sha256):
    physical = gpu_metadata(gpus)
    check(synthetic or (len(physical) == len(gpus) and all(d.get('uuid') for d in physical.values())),
          'cannot verify approved devices')
    rule = dict(**ID, run_id=run_id, output=str(out), snapshot=snapshot(synthetic),
                synthetic=synthetic, parent=parent, gpu_indices=gpus, workers=workers,
                physical=physical, versions=v7.VERSIONS, max_large=MAX_LARGE,
                large_above=LARGE_ABOVE, main_key=v7.DEFAULT, roster_sha256=PIN,
                budget=SYNTHETIC_BUDGET if synthetic else BUDGET,
                actions=['train_source', 'adapt_target', 'resume_interrupted', 'freeze'])
    if freeze_sha256 is not None or run_sha256 is not None:
        check(is_pin(freeze_sha256) and is_pin(run_sha256), 'missing signed scoring pins')
        rule.update(freeze_sha256=freeze_sha256, run_sha256=run_sha256,
                    actions=['score', 'rescore', 'verify'], scoring_authorized=True)
    return rule


def policy(run_id, out, gpus, workers, parent, *, freeze_sha256=None, run_sha256=None):
    """Unsigned fields for the independent controller to check before approval."""
    return _policy(run_id, out, gpus, workers, parent_pins(parent, False), False,
                   freeze_sha256, run_sha256)


def verify_approval(record, rule):
    roles = [record.get(key) for key in ('author', 'reviewer', 'controller', 'runner')]
    if (not all(type(k) is str and k.strip() for k in roles) or len(set(roles)) != len(roles)
            or not record.get('test_evidence') or record.get('review') != 'PASS'
            or record.get('controller_approved') is not True or record.get('user_authorized') is not True
            or any(canonical(record.get(k)) != canonical(v) for k, v in rule.items())
            or ('score' not in rule['actions'] and record.get('scoring_authorized'))):
        raise PermissionError('invalid or stale joint approval')


def arguments(parser):
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--run-id', required=True)
    parser.add_argument('--workers', type=int, required=True)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument('--gpu-indices', nargs='+', type=int)
    group.add_argument('--synthetic', action='store_true')
    for name in ('approval', 'score-approval'):
        parser.add_argument('--'+name, type=Path)
        parser.add_argument('--'+name+'-sha256')


def validate_args(a):
    root = a.out = a.out.absolute()
    check(root.resolve() == root and not root.is_relative_to(ROOT) and not root.is_relative_to(v7.RAW)
          and 1 <= a.workers <= MAX_WORKERS and re.fullmatch('[A-Za-z0-9_-]+', a.run_id),
          'invalid path, worker count or run ID')
    if a.synthetic:
        check(root.is_relative_to(Path(tempfile.gettempdir()).resolve())
              and not any((a.approval, a.approval_sha256, a.score_approval, a.score_approval_sha256)),
              'isolated temporary synthetic run required')
        a.gpus = [None]
    else:
        a.gpus = a.gpu_indices
        check(1 <= len(a.gpus) <= 2 and len(set(a.gpus)) == len(a.gpus)
              and all(i >= 0 for i in a.gpus), 'invalid GPU indices')
        check(a.workers <= WORKERS_PER_GPU * len(a.gpus), 'too many workers per GPU')


def authorize(a, freeze_pin=None, run_pin=None, *, launcher=True):
    validate_args(a)
    if a.synthetic:
        a.parent = a.out/'fixture'
    else:
        record = external_record(a.approval, a.approval_sha256)
        a.parent = Path(record['parent']['path'])
        check(not a.out.is_relative_to(a.parent) and not a.parent.is_relative_to(a.out),
              'output overlaps inherited run')
    if launcher:
        pin = parent_pins(a.parent, a.synthetic)
    else:
        # The label-blind coordinator and scorers consume authenticated pins only.
        pin = (read(a.out/'launch.json')['parent'] if a.synthetic else record['parent'])
        check(pin['path'] == str(a.parent) and a.parent.resolve(strict=True) == a.parent
              and not (a.parent/'HOLD.json').exists(), 'invalid inherited path')
        if not a.synthetic:
            check(is_pin(pin['approval']) and is_pin(pin['scoring_approval'])
                  and is_pin(pin['report']) and is_pin(pin['files']['summary.json']),
                  'missing inherited approval chain')
    rule = _policy(a.run_id, a.out, a.gpus, a.workers, pin, a.synthetic, None, None)
    if not a.synthetic:
        verify_approval(record, rule)
        if freeze_pin is not None:
            check(a.score_approval_sha256 != a.approval_sha256, 'separate scoring release required')
            scoring = external_record(a.score_approval, a.score_approval_sha256)
            verify_approval(scoring, _policy(a.run_id, a.out, a.gpus, a.workers, pin, False,
                                             freeze_pin, run_pin))
        else:
            check(not (a.score_approval or a.score_approval_sha256), 'premature scoring approval')
    a.identity = dict(**rule, approval=a.approval_sha256)
    a.launch = digest(canonical(a.identity))
    a.regs, a.sources, a.evals = scope(a.synthetic)
    if a.synthetic:
        a.regs = {b: a.regs[b] for b in SYNTHETIC}
        a.sources, a.evals = ((0, 0),), ((0, 1, 0),)
    a.v7 = inherited(pin, a.synthetic)
    a.devices = {b: rule['physical'].get(str(a.gpus[i % len(a.gpus)]))
                 for i, b in enumerate(a.regs)}
    check(not (a.out/'HOLD.json').exists() and not (a.out/'summary.json').exists(), 'run closed')


def denials(parent, root, b, s, seed, t=None, provider=None):
    folder = parent/b
    files = [shard_file(folder, i) for i in range(4) if i != (s if t is None else t)]
    files += [label_file(folder, i) for i in range(4) if i != s or t is not None]
    ref = blind(s, (s+1) % 4 if t is None else t, seed)
    files += [folder/'inputs/roster.json', folder/ref/'pred.npz', folder/source(s, seed)/'main.bin',
              parent/'summary.json', parent/'score/report.json', parent/FREEZE]
    if provider is not None:
        files += [provider/'receipt.json', provider/'resource.json']
    return files, [root/'score', root/'rescore', parent/'rescore']


def attempts(task):
    paths = sorted(task.glob('attempt_*'))
    check(all(path.name == f'attempt_{i:04d}' and path.is_dir()
              and path.resolve() == path and not (path/'failure.json').exists()
              for i, path in enumerate(paths)), f'failed or invalid attempt in {task}')
    return paths


def payload(task, record):
    i = record['attempt']
    check(type(i) is int and 0 <= i <= 9999, 'invalid attempt number')
    return task/f'attempt_{i:04d}'


def task_binding(task, launch, record):
    check(record['launch'] == launch and record['benchmark'] == task.parent.name
          and record['task'] == task.name and record['exit'] == 0
          and is_pin(record['receipt']) and is_pin(record['resource']), 'stale task binding')
    return payload(task, record)
