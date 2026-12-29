"""Fixed schedule, identities, approval boundary and child process environment."""
import hashlib
import itertools
import json
import os
from pathlib import Path
import re
import subprocess
import sys

HERE = Path(__file__).resolve().parent
EXP = HERE.parent
ROOT = EXP.parents[1]
sys.path[:0] = [str(ROOT), str(EXP)]
PLAN = json.loads((EXP/'configs/plan.json').read_bytes())
MAIN = PLAN['primary_method']
VARIANTS = PLAN['variants']
PAIRS = [list(pair) for pair in itertools.permutations(range(4), 2)]
FIXED = {'v2_frozen_full': '0', 'v2_arm_inv_only': 'inv', 'v2_arm_ext_var': 'var',
         'v2_arm_ext_both': 'both'}
SHUFFLED = 'ctrl_p3_shuffled_h'
SHUFFLES = PLAN['architecture_and_hyperparams']['shuffle_seeds']
# Frozen adapters emit all needed candidate margins in one encoder pass.
# A restricted selector gets only its own package and this blind target table.
FAMILIES = {
    'plain': {'frozen': {'ref_plain_gin': '0', 'plain_var': 'var', 'plain_both': 'both'},
              'plain': ['ref_plain_p3']},
    'joint': {'frozen': {'ref_frozen_joint': '0'}},
    'sum2_bn': {'frozen': {'ctrl_sum2_bn_matched': '0'}},
    'sum2_ln': {'frozen': {'ctrl_sum2_ln_matched': '0'}},
    'inv_bn': {'frozen': {'ctrl_inv_bn_matched': '0'}},
    'jk': {'frozen': {'ctrl_jk_fixed_frozen': '0'}, 'full': ['ctrl_jk_fixed_p3']},
    'no_aux': {'frozen': {'v2_no_aux_frozen': '0'}, 'full': ['v2_no_aux_p3']},
    'v2': {'frozen': {**FIXED, 'v2_arm_ext_only': 'ext_only', 'mean_only': 'mean_only',
                      'inv_copy4': 'copy4'},
           'full': [MAIN, SHUFFLED, 'ctrl_p3_fixed_prior', 'ctrl_p3_mle_point',
                    'ctrl_p3_no_rank_guard', 'ctrl_p3_direct_h'],
           'signed': ['ctrl_p3_signed_only'], 'm0': ['ctrl_p3_m0_only']},
}
EXTRA = ['plain_var', 'plain_both', 'mean_only', 'inv_copy4']


def outputs(kind, mode):
    for variant in FAMILIES[kind][mode]:
        for seed in (SHUFFLES if variant == SHUFFLED else [None]):
            yield variant, seed, variant if seed is None else f'{variant}_{seed}'


def unit(grid_id, s, t, seed, key):
    return f'{grid_id}_{s}_{t}_{seed}_{key}'


def denials(root, s, t, seed, kind, mode):
    inputs = root/'inputs'
    folder = root/f'source_{s}_{seed}_{kind}'
    return [inputs/f'{s}.npz', inputs/f'{s}.txt', inputs/f'{t}.txt', folder/'audit.json',
            *(folder/f'{m}.pt' for m in FAMILIES[kind] if m != mode)]


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def save(path, obj):
    with Path(path).open('x', encoding='utf8', newline='\n') as f:
        json.dump(obj, f, sort_keys=True, allow_nan=False, separators=(',', ':'))
        f.write('\n')


def read(path):
    def unique(pairs):
        d = dict(pairs)
        if len(d) != len(pairs):
            raise ValueError("duplicate JSON field")
        return d
    def invalid(value):
        raise ValueError(f"invalid JSON constant {value}")
    return json.loads(Path(path).read_bytes(), object_pairs_hook=unique, parse_constant=invalid)


def run(name, *args, cwd=None):
    env = dict(os.environ, OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='1',
               NUMEXPR_NUM_THREADS='1', MKL_NUM_THREADS='1', CUBLAS_WORKSPACE_CONFIG=':4096:8')
    if name not in ('train_source', 'run_experiment'):
        env['CUDA_VISIBLE_DEVICES'] = ''
    subprocess.run([sys.executable, '-B', str(HERE/(name+'.py')), *map(str, args)],
                   check=True, cwd=cwd, env=env)


def registrations(phase):
    if phase == 'synthetic':
        return [dict(dataset='Synthetic', classes=[0, 1], shifts=['node', 'edge'],
                     tu_fields=['node_labels'])]
    if phase not in ('phase1', 'phase2'):
        raise ValueError("unknown phase")
    return [r for r in PLAN['dataset_registrations'] if r['stage'].startswith(phase)]


def grid(run_id, phase, dataset, shift, approval, roster, gpu):
    fixture = phase == 'synthetic'
    return dict(id=f'{run_id}_{dataset}_{shift}', dataset=dataset, shift=shift, phase=phase,
                pairs=[[0, 1]] if fixture else PAIRS, seeds=[0] if fixture else PLAN['seeds'],
                variants=VARIANTS, approval=approval, roster=roster, gpu_index=gpu)


def snapshot():
    files = [EXP/'docs/DESIGN_DRAFT_CN.md', EXP/'configs/plan.json',
             EXP/'docs/EXPERIMENT_DESIGN.md', EXP/'datasets/README.md', ROOT/'AGENTS.md',
             ROOT/'docs/source_free_protocol.md', ROOT/'docs/experiment_sop.md',
             ROOT/'sfgda/index_sha256.json']
    for directory in (EXP/'src', EXP/'scripts', EXP/'tests', ROOT/'sfgda'):
        files.extend(directory.glob('*.py'))
    return {str(p.relative_to(ROOT)): sha(p) for p in files}


def external_record(path):
    path = Path(path).resolve(strict=True)
    if (path.is_relative_to(ROOT) or not path.is_file() or path.stat().st_mode & 0o222
            or os.geteuid() in (0, path.stat().st_uid) or os.access(path, os.W_OK)
            or path.stat().st_nlink != 1):
        raise PermissionError("require external approval immutable to runner")
    return read(path)


def validate_devices(indices):
    if (type(indices) is not list or not 1 <= len(indices) <= 2
            or any(type(g) is not int or g < 0 for g in indices)
            or len(set(indices)) != len(indices)):
        raise PermissionError("specify one or two distinct nonnegative GPU indices")


def verify_approval(record, run_id, phase, out, indices, workers):
    validate_devices(indices)
    if ('gpu_index' in record) == ('gpu_indices' in record):
        raise PermissionError("require exactly one device declaration")
    approved = record.get('gpu_indices', [record.get('gpu_index')])
    validate_devices(approved)
    if approved != indices:
        raise PermissionError("approved device mismatch")
    if (phase not in ('phase1', 'phase2') or type(workers) is not int or workers < 1
            or Path(out).resolve().is_relative_to(ROOT)):
        raise PermissionError("invalid formal phase")
    expected = dict(id=run_id, phase=phase, review='PASS', primary_method=MAIN,
                    snapshot=snapshot(), output=str(out),
                    actions=['prepare_shards', 'train_source', 'adapt_target', 'freeze_and_score'])
    roles = [record.get(k) for k in ('author', 'reviewer', 'controller', 'runner')]
    if (record.get('user_authorized') is not True or record.get('controller_approved') is not True
            or any(record.get(k) != v for k, v in expected.items())
            or type(record.get('workers')) is not int or record['workers'] != workers
            or not record.get('test_evidence') or any(type(x) is not str or not x.strip() for x in roles)
            or roles[1] in (roles[0], roles[3]) or roles[0] == roles[2]):
        raise PermissionError("missing or stale approval")
    for reg in registrations(phase):
        pins = record.get('raw', {}).get(reg['dataset'], {})
        if (set(pins) != {'graph_indicator', 'A', 'graph_labels', *reg['tu_fields']}
                or not all(re.fullmatch('[0-9a-f]{64}', p) for p in pins.values())):
            raise PermissionError("missing raw pins")
    if phase == 'phase2':
        prior = Path(record['phase1_summary'])
        if record.get('phase1_gate') != 'PASS' or sha(prior) != record['phase1_sha256']:
            raise PermissionError("untrusted Phase 1 summary")
        summary = read(prior)
        gate = summary.get('phase1_gate_report', {})
        if (summary.get('phase') != 'phase1' or summary.get('rescored') is not True
                or gate.get('passed') is not True or gate.get('decision') != 'ADVANCE'
                or gate.get('simplicity_veto') is not False
                or any(gate.get('gates', {}).get(f'gate{i}') is not True for i in range(1, 5))):
            raise PermissionError("Phase 1 gate failed")


def authorize(a):
    record = external_record(a.approval_file)
    verify_approval(record, a.run_id, a.phase, a.out, a.gpu_indices, a.workers)
    return sha(a.approval_file)
