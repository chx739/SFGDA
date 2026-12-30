"""R2 registrations, immutable approvals and the five Linux file boundaries."""
import ctypes as c
import encodings.utf_32_le  # preload NumPy string-array codecs before Landlock
import errno
from fractions import Fraction
import hashlib
import itertools
import json
import os
from pathlib import Path
import re
import resource
import stat
import subprocess
import sys
import tempfile
from time import perf_counter

HERE = Path(__file__).resolve().parent
EXP = HERE.parent
ROOT = EXP.parents[1]
sys.path[:0] = [str(ROOT), str(EXP)]
for key in ('OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'OMP_NUM_THREADS', 'NUMEXPR_NUM_THREADS',
            'PYTHONDONTWRITEBYTECODE'):
    os.environ[key] = '1'

import numpy as np
import scipy

from sfgda import isolation as ll
from sfgda._arrays import checked_bytes, read_npz
from sfgda.graphs import OGB_FILES
from src.preprocessing import class_codes
from src.edge_adapt import DEFAULT, parse, roster

LOCK = {
    'README.md': '2dd2b5af550f723de20949bb939ec1a53fecd98fc5619dc1da179b30c1cd15e7',
    'docs/DESIGN_DRAFT_CN.md': '52b2e58a54832d5a0c2c1b192f5935aa208ac9fe903e61261b4d2b4213e79aa0',
    'docs/EXPERIMENT_DESIGN.md': 'de847a4301a0867ede06c2895ea4c42a459a8cd245a3a9a77696858a6396f78a',
    'configs/plan.json': '9a742fa921938dc0171b57df1728a8ddb3007c8365fbc4c0a6798b23db814493',
    'datasets/README.md': '7de82e29199218761fb2a4acb83dd62dc262629888d889429fb10e01f8ed2219',
}
INDEX = ROOT/'sfgda/index_sha256.json'
INDEX_SHA = '63a6cf4f7b6af6eaf07225b3a0b3f9c753db9747bf6c7b1ecb7869e8b849eadd'
RAW = Path('/root/autodl-tmp/datasets')
PLAN = parse(checked_bytes(EXP/'configs/plan.json', LOCK['configs/plan.json']))
ID = dict(version=PLAN['version'], revision=PLAN['revision'])
VERSIONS = dict(numpy=np.__version__, scipy=scipy.__version__)
FREEZE = 'BLIND FREEZE.json'
CELLS = tuple((s, t, r) for s, t in itertools.permutations(range(4), 2) for r in range(5))
SOURCES = tuple(itertools.product(range(4), range(5)))
EVALS = CELLS
def check(ok, message):
    if not ok:
        raise ValueError(message)


def digest(data):
    return hashlib.sha256(data).hexdigest()


def sha(path):
    with Path(path).open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def is_pin(value):
    return type(value) is str and re.fullmatch('[0-9a-f]{64}', value) is not None


def canonical(obj):
    def exact(v):
        if isinstance(v, Fraction):
            return str(v)
        raise TypeError(type(v))
    return (json.dumps(obj, sort_keys=True, allow_nan=False, separators=(',', ':'),
                       ensure_ascii=True, default=exact)+'\n').encode('ascii')


def save(path, obj):
    raw = canonical(obj)
    with Path(path).open('xb') as stream:
        stream.write(raw)
    return digest(raw)


def read(path, pin=None):
    return parse(checked_bytes(path, pin) if pin is not None else Path(path).read_bytes())


def snapshot(synthetic=False):
    for file, pin in LOCK.items():
        checked_bytes(EXP/file, pin)
    files = [EXP/file for file in LOCK]
    if not synthetic:
        checked_bytes(INDEX, INDEX_SHA)
        files.append(INDEX)
    for folder in (EXP/'src', HERE, EXP/'tests', ROOT/'sfgda'):
        files.extend(sorted(folder.rglob('*.py')))
    return {str(p.relative_to(ROOT)): sha(p) for p in files}


def registrations(synthetic, phase=1, official_codes=None):
    if synthetic and phase != 1:
        raise PermissionError('synthetic runs use development fixtures only')
    section = {1: 'phase1_dev', 2: 'phase2_confirm_sealed'}[phase]
    result = {}
    for i, reg in enumerate(PLAN['dataset_registrations'][section]):
        name = f'Synthetic{i}' if synthetic else reg['dataset']
        for shift in reg['shifts']:
            result[f'{name}_{shift}'] = dict(name=name, shift=shift, loader=reg['loader'],
                field=reg['fields'][0], kind=reg['attribute_kind'], classes=class_codes(reg, official_codes))
    return result


def raw_paths(raw, reg):
    name = reg['name']
    if reg['loader'] == 'load_ogb':
        return {k: raw/name/k for k in (*OGB_FILES, 'graph-label.csv.gz')}
    return {k: raw/name/f'{name}_{k}.txt' for k in ('A', 'graph_indicator', reg['field'], 'graph_labels')}


def indices(raw, reg, synthetic):
    prefix = {'node': 'node', 'edge': 'idx'}[reg['shift']]
    base = raw/'indices' if synthetic else ROOT/'data'
    stem = 'molhiv' if reg['loader'] == 'load_ogb' else reg['name']
    return [base/f'{prefix}_{stem}_{i}.npy' for i in range(4)]


def external_record(path, pin):
    if not path or not is_pin(pin) or os.geteuid() == 0:
        raise PermissionError('pinned external approval and non-root runner required')
    path = Path(path).absolute()
    if path.is_relative_to(ROOT) or path.is_relative_to(RAW) or path.resolve(strict=True) != path:
        raise PermissionError('canonical external approval required')
    info, parent = path.lstat(), path.parent.stat()
    if (not stat.S_ISREG(info.st_mode) or info.st_nlink != 1
            or (info.st_uid, info.st_gid, stat.S_IMODE(info.st_mode)) != (0, 0, 0o444)
            or (parent.st_uid, parent.st_gid, stat.S_IMODE(parent.st_mode)) != (0, 0, 0o755)
            or os.access(path, os.W_OK)
            or any(os.access(p, os.W_OK) and not (p.stat().st_mode & stat.S_ISVTX and p.stat().st_uid == 0)
                   for p in path.parents)):
        raise PermissionError('approval must be external, root-owned and immutable to runner')
    return read(path, pin)


def confirm_lock(record):
    """An execution release pins a real, valid summary and its original evidence."""
    from src.decisions import BUDGET, DEV, REQUIRED, aggregate, decide

    pin = record.get('phase1_summary_sha256')
    if not is_pin(pin) or not record.get('phase1_summary'):
        raise PermissionError('pinned Phase 1 summary required')
    path = Path(record['phase1_summary']).absolute()
    if (path.name != 'summary.json' or path.is_relative_to(ROOT) or path.is_relative_to(RAW)
            or path.resolve(strict=True) != path):
        raise PermissionError('external summary required')
    result = read(path, pin)
    decision = result.get('decision', {})
    candidate = record.get('candidate')
    counts = result.get('counts', {})
    evidence = result.get('evidence', {})
    required = dict.fromkeys(REQUIRED, True)
    codes = record.get('official_codes')
    if (result.get('synthetic') is not False or result.get('rescored') is not True
            or type(result.get('phase')) is not int or result['phase'] != 1
            or any(result.get(k) != v for k, v in ID.items())
            or decision.get('valid') is not True or decision.get('status') not in [r['verdict'] for r in PLAN['phase1_release_gate']['decision_table'][1:4]]
            or (candidate is not None and canonical(candidate) != canonical(decision.get('V5_DevBest_Eligible1526')))
            or canonical(counts) != canonical(BUDGET[1]) or canonical(evidence) != canonical(required)
            or record.get('confirm_authorized') is not True
            or type(codes) is not list or codes != class_codes(
                PLAN['dataset_registrations']['phase2_confirm_sealed'][0], codes)
            or any(not is_pin(result.get(k)) for k in ('freeze', 'report', 'analysis'))):
        raise PermissionError('Phase 2 sealed')
    root = path.parent
    frozen = read(root/FREEZE, result['freeze'])
    if (stat.S_IMODE((root/FREEZE).stat().st_mode) != 0o444
            or not is_pin(frozen.get('run_pin')) or not is_pin(frozen.get('prepared_sha256'))):
        raise PermissionError('missing inner Phase 1 digest')
    run = read(root/'run.json', frozen['run_pin'])
    report = read(root/'score/report.json', result['report'])
    if (any(obj.get(k) != v for obj in (frozen, run, report) for k, v in ID.items())
            or any(type(obj.get('phase')) is not int or obj['phase'] != 1 for obj in (run, frozen))
            or run.get('synthetic') is not False
            or run.get('run_id') != result.get('run_id') or not is_pin(run.get('approval'))
            or run.get('approval') == result.get('scoring_approval')
            or not is_pin(result.get('scoring_approval')) or report.get('freeze') != result['freeze']
            or frozen.get('v3_parity') is not True or frozen.get('status') != 'BLIND FREEZE'
            or frozen.get('synthetic') is not False or frozen.get('run_id') != result.get('run_id')
            or canonical(frozen.get('counts')) != canonical(counts)
            or run.get('prepared_sha256') != frozen['prepared_sha256']
            or sha(root/'prepared.json') != frozen['prepared_sha256']
            or run.get('snapshot') != snapshot()
            or sha(root/'rescore/report.json') != result['report']
            or sha(root/'analysis.json') != result['analysis'] or (root/'HOLD.json').exists()):
        raise PermissionError('inconsistent Phase 1 artifacts')
    # Validate the actual keyed roster, not just the totals claimed by the summary.
    workers, shifts, cells = run.get('receipts', {}), frozen.get('shifts', {}), report.get('results', {})
    evaluations = {blind(*task) for task in EVALS}
    expected = {source(*task) for task in SOURCES} | evaluations
    if (not set(workers) == set(shifts) == set(cells) == set(DEV)
            or any(set(workers[b]) != expected or not all(map(is_pin, workers[b].values()))
                   or set(shifts[b].get('evaluations', {})) != evaluations for b in DEV)):
        raise PermissionError('incomplete Phase 1 roster')
    try:
        tables = {b: aggregate(cells[b], 1) for b in DEV}
    except (KeyError, TypeError, ValueError) as exc:
        raise PermissionError('incomplete Phase 1 cells') from exc
    actual = decide(tables, phase=1, synthetic=False, counts=counts, evidence=evidence)
    if canonical(actual) != canonical(decision):
        raise PermissionError('Phase 1 report contradicts the release decision')
    return pin


def gpu_metadata(indices):
    if indices == [None]:
        return {}
    devices = {}
    for index in indices:
        try:
            row = subprocess.check_output(['nvidia-smi', '-i', str(index),
                '--query-gpu=index,name,pci.bus_id,uuid,memory.total', '--format=csv,noheader,nounits'],
                timeout=10, text=True).strip()
            i, name, pci, uuid, memory = (x.strip() for x in row.split(','))
            check(int(i) == index and pci and uuid, 'wrong GPU')
            devices[str(index)] = dict(index=index, name=name, pci=pci, uuid=uuid, memory_mib=int(memory))
        except (OSError, subprocess.SubprocessError, ValueError) as exc:
            devices[str(index)] = dict(index=index, unavailable=type(exc).__name__)
    return devices


def verify_approval(record, run_id, out, gpu, workers, *, phase=1, joint_pin=None, run_pin=None):
    actions = ['prepare_shards', 'train_source', 'adapt_target', 'freeze']
    if joint_pin is not None:
        actions = ['score', 'rescore', 'verify']
        if (not is_pin(joint_pin) or not is_pin(run_pin) or record.get('scoring_authorized') is not True
                or record.get('freeze_sha256') != joint_pin or record.get('run_sha256') != run_pin):
            raise PermissionError('independent scoring release required')
    expected = dict(**ID, run_id=run_id, output=str(out), snapshot=snapshot(), phase=phase,
                    main_key=DEFAULT, actions=actions, review='PASS',
                    user_authorized=True, controller_approved=True, gpu_indices=gpu,
                    workers=workers, versions=VERSIONS, allowed_retries=0)
    author, reviewer, controller, runner = (record.get(k) for k in ('author','reviewer','controller','runner'))
    if ('gpu_index' in record or type(workers) is not int or not 1 <= workers <= 24
            or not gpu or any(type(g) is not int or g < 0 for g in gpu) or len(set(gpu)) != len(gpu)
            or not record.get('test_evidence') or out.is_relative_to(ROOT) or out.is_relative_to(RAW)
            or any(canonical(record.get(k)) != canonical(v) for k, v in expected.items())
            or not all(type(k) is str and k.strip() for k in (author, reviewer, controller, runner))
            or reviewer in (author, runner) or controller in (author, runner, reviewer)):
        raise PermissionError('stale or incomplete control record')
    if 'physical' in record and record['physical'] != gpu_metadata(gpu):
        raise PermissionError('approved GPU identity changed')
    phase1_pin = confirm_lock(record) if phase == 2 else None
    regs = registrations(False, phase, record.get('official_codes'))
    check(set(record['raw']) == {r['name'] for r in regs.values()}, 'raw roster changed')
    for reg in regs.values():
        pins = record['raw'][reg['name']]
        check(set(pins) == set(raw_paths(RAW, reg)) and all(map(is_pin, pins.values())), 'raw pins')
    index = read(INDEX, INDEX_SHA)
    expected = {p.name: index[p.name] for r in regs.values() for p in indices(RAW, r, False)}
    check(record.get('split_sha256') == expected, 'split parity not established')
    return phase1_pin


def arguments(p):
    p.add_argument('--phase', type=int, choices=(1, 2), required=True)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--run-id', required=True)
    p.add_argument('--synthetic', action='store_true')
    group = p.add_mutually_exclusive_group(required=True)
    group.add_argument('--gpu-index', type=int)
    group.add_argument('--gpu-indices', type=int, nargs='+')
    group.add_argument('--cpu-fixture', action='store_true')
    p.add_argument('--workers', type=int, default=12)
    for prefix in ('approval', 'score-approval'):
        p.add_argument('--'+prefix, type=Path)
        p.add_argument('--'+prefix+'-sha256')


def authorize(a, joint_pin=None, run_pin=None):
    root = a.out = a.out.absolute()
    gpu = a.gpu_indices or [a.gpu_index]
    check(not root.is_relative_to(ROOT) and not root.is_relative_to(RAW)
          and root.resolve() == root and re.fullmatch('[A-Za-z0-9_-]+', a.run_id)
          and 1 <= a.workers <= 24 and len(set(gpu)) == len(gpu) and len(gpu) <= 2
          and (a.cpu_fixture or all(g >= 0 for g in gpu)), 'invalid run path, ID or device count')
    phase1_pin = codes = candidate = None
    if a.synthetic:
        check(a.cpu_fixture and a.phase == 1 and not any((a.approval, a.approval_sha256, a.score_approval,
              a.score_approval_sha256)) and root.is_relative_to(Path(tempfile.gettempdir()).resolve()),
              'synthetic fixtures require a temporary Phase 1 directory')
        raw, pins = root/'fixture', None
    else:
        check(not a.cpu_fixture, 'CPU fixtures require synthetic mode')
        record = external_record(a.approval, a.approval_sha256)
        phase1_pin = verify_approval(record, a.run_id, root, gpu, a.workers, phase=a.phase)
        candidate = record.get("candidate")
        check(a.phase != 2 or a.workers <= 8, "Confirm worker limit")
        raw, pins, codes = RAW, record['raw'], record.get('official_codes')
        if joint_pin is not None:
            auth = external_record(a.score_approval, a.score_approval_sha256)
            check(a.approval_sha256 != a.score_approval_sha256, 'separate release required')
            locked = verify_approval(auth, a.run_id, root, gpu, a.workers, phase=a.phase,
                                     joint_pin=joint_pin, run_pin=run_pin)
            check(auth['raw'] == pins and auth.get('official_codes') == codes and locked == phase1_pin
                  and canonical(candidate) == canonical(auth.get('candidate')),
                  'scoring approval changed the roster')
    a.keys = roster(a.phase, candidate)
    a.gpus, a.raw, a.pins = gpu, raw, pins
    a.regs = registrations(a.synthetic, a.phase, codes)
    a.identity = dict(**ID, versions=VERSIONS, candidate=candidate, phase=a.phase, phase1_summary_sha256=phase1_pin, run_id=a.run_id,
                      gpu_indices=gpu, workers=a.workers, synthetic=a.synthetic,
                      snapshot=snapshot(a.synthetic), approval=a.approval_sha256)


def source(s, seed):
    return f'source_{s}_{seed}'


def blind(s, t, seed):
    return f'blind_{s}_{t}_{seed}'


def label_file(root, dom):
    return root/'inputs/labels'/f'{dom}.npz'


def shard_file(root, dom):
    return root/'inputs/shards'/f'{dom}.npz'


def load_labels(path, pin, ids):
    z = read_npz(path, pin, ('ids', 'y'))
    y = z['y']
    check(z['ids'].dtype == np.int64 and np.array_equal(z['ids'], ids)
          and y.dtype == np.int64 and y.shape == (len(ids),) and np.isin(y, (0, 1)).all(),
          'label roster mismatch')
    return y


def deny_path_truncate():
    """Landlock ABI 1/2 do not mediate truncate(path)."""
    lib = c.CDLL('libseccomp.so.2')
    lib.seccomp_init.restype = c.c_void_p
    ctx = c.c_void_p(lib.seccomp_init(0x7fff0000))
    check(ctx.value, 'cannot initialize seccomp')
    try:
        syscall = lib.seccomp_syscall_resolve_name(b'truncate')
        denied = 0x00050000 | errno.EACCES
        check(syscall >= 0 and lib.seccomp_rule_add(ctx, denied, syscall, 0) == 0
              and lib.seccomp_load(ctx) == 0, 'truncate protection unavailable')
    finally:
        lib.seccomp_release(ctx)


def confine(role, reads, out, denied, dirs=(), *, anchor=None):
    """Restrict file opens and also demonstrate directory denials. Never serialize PIDs."""
    libc = c.CDLL(None, use_errno=True)
    abi = ll._checked(libc.syscall(ll._CREATE_RULESET, 0, 0, 1))
    if abi < 3:
        deny_path_truncate()
    audit = ll.restrict(read_files=reads, write_dirs=[out] if out else [], denied_files=denied)
    for path in dirs:
        try:
            fd = os.open(path, os.O_RDONLY | os.O_DIRECTORY)
        except PermissionError as exc:
            if exc.errno != errno.EACCES:
                raise
        else:
            os.close(fd)
            raise PermissionError(f'opened forbidden directory {path.name}')
    return dict(role=role, abi=audit['abi'], truncate_protected=True, seccomp=abi < 3,
                denied=[os.path.relpath(p, anchor or out) for p in (*denied, *dirs)])


def denials(folder, s, seed, t=None):
    files = [shard_file(folder, i) for i in range(4) if i != (s if t is None else t)]
    files += [label_file(folder, i) for i in range(4) if i != s or t is not None]
    files.append(folder/'inputs/roster.json')
    dirs = [folder.parent/'score', folder.parent/'rescore', folder/source((s+1) % 4, seed)]
    if t is not None:
        own = folder/source(s, seed)
        other = (seed+1) % 5
        files += [own/'receipt.json', own/'resource.json', folder/source(s, other)/'model.bin',
                  folder/source(s, other)/'controls.bin']
        dirs += [folder/blind(s, t, other)]
    return files, dirs


def resource_receipt(out, start, gpu):
    save(out/'resource.json', dict(gpu=gpu, seconds=perf_counter()-start,
         peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss))
