"""SFGDA-v7 registrations, immutable approvals and five Linux access boundaries."""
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
from src.methods import KEYS, MODEL_FILES


def parse(raw):
    def unique(pairs):
        value = dict(pairs)
        if len(pairs) != len(value):
            raise ValueError('duplicate JSON key')
        return value

    obj = json.loads(raw, object_pairs_hook=unique)
    json.dumps(obj, allow_nan=False)
    return obj


LOCK = {
    'docs/DESIGN_DRAFT_CN.md': 'ae99ca1de5c3365677110d5c99b3b2284b53af18c9ac69ac64a845aeb0c19bae',
    'docs/EXPERIMENT_DESIGN.md': '909326166b57d171defb36c6e340cfaada9474e0d0954c02ebc654e06772b2ab',
    'docs/EXECUTION.md': 'ba75809f875817cc08dc32ec1f1bf27e54fdcb3eb0799fec26787981fa1771c0',
    'configs/plan.json': 'b5b072c672100b7f0d6bb93fdec51cf01252a65f88d9e4b5b4b8cb7282c0d597',
    'configs/run.json': '917b086b3a87042fde7b6b5e8f71e0127540c8c367e5b9cacabe8d9fbd8bbd1d',
    'datasets/README.md': '21edbe9a3da719013e2fe278533288547edc81c3a67dbad4df30604d4d52c9fb',
    'reports/SEARCH_ROSTER.csv': '96d4967ed42275796a3683fda092a69a476f58d05b0a2192f2190d6e96649268',
}
INDEX = ROOT/'sfgda/index_sha256.json'
INDEX_SHA = '63a6cf4f7b6af6eaf07225b3a0b3f9c753db9747bf6c7b1ecb7869e8b849eadd'
RAW = Path('/root/autodl-tmp/sfgda-v7-20261231/raw')
PLAN = parse(checked_bytes(EXP/'configs/plan.json', LOCK['configs/plan.json']))
RUN = parse(checked_bytes(EXP/'configs/run.json', LOCK['configs/run.json']))
DEFAULT = RUN['primary']
if (RUN['version'] != PLAN['version'] or RUN['version'] != 'SFGDA-v7' or RUN['phase'] != 1
        or DEFAULT != PLAN['search']['roster']['anchors']['V7_default']
        or DEFAULT not in KEYS or len(KEYS) != 485 or len(set(KEYS)) != 485
        or PLAN['seeds'] != list(range(5)) or RUN['seeds'] != PLAN['seeds']
        or RUN['roster_sha256'] != LOCK['reports/SEARCH_ROSTER.csv']
        or RUN['frankenstein_codes'] != [-1, 1] or RUN['budget']['large_worker_cap'] != 8):
    raise ValueError('v7 registration mismatch')
ID = dict(version=RUN['version'], revision=RUN['revision'])
VERSIONS = dict(numpy=np.__version__, scipy=scipy.__version__)
FREEZE = 'BLIND FREEZE.json'
MAX_LARGE = RUN['budget']['large_worker_cap']
LARGE_ABOVE = 4000
SYNTHETIC_SHIFTS = ('SyntheticMutagenicity_node', 'SyntheticMutagenicity_edge',
                    'SyntheticFRANKENSTEIN_node', 'Syntheticogbg-molhiv_node')
SYNTHETIC_BUDGET = dict(sources=16, transfers=48, logical_rows=48 * len(KEYS))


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
    prior = ROOT/'experiments/SFGDA-v6'
    files.append(prior/'configs/plan.json')
    files.extend(sorted((prior/'src').rglob('*.py')))
    for folder in (EXP/'src', HERE, EXP/'tests', ROOT/'sfgda'):
        files.extend(sorted(folder.rglob('*.py')))
    return {str(p.relative_to(ROOT)): sha(p) for p in files}


def registrations(synthetic, phase=1):
    check(phase == 1, 'only the current v7 search is authorized')
    result = {}
    for reg in PLAN['dataset_registrations']:
        name = ('Synthetic' if synthetic else '') + reg['dataset']
        classes = RUN['frankenstein_codes'] if reg['dataset'] == 'FRANKENSTEIN' else reg['classes']
        check(type(classes) is list and len(classes) == 2 and all(type(c) is int for c in classes)
              and classes[0] < classes[1], 'invalid registered class codes')
        for shift in reg['shifts']:
            benchmark = f'{name}_{shift}'
            check(benchmark not in result, 'duplicate registration')
            result[benchmark] = dict(name=name, shift=shift, loader=reg['loader'],
                                     field=reg['fields'][0], kind=reg['attribute_kind'], classes=classes)
    check(len(result) == 11, 'incorrect number of benchmarks')
    if synthetic:
        return {name: result[name] for name in SYNTHETIC_SHIFTS}
    return result


def raw_paths(raw, reg):
    name = reg['name']
    if reg['loader'] == 'load_ogb':
        return {key: raw/name/key for key in (*OGB_FILES, 'graph-label.csv.gz')}
    check(reg['loader'] == 'load_tu', 'unknown loader')
    return {k: raw/name/f'{name}_{k}.txt' for k in ('A', 'graph_indicator', reg['field'], 'graph_labels')}


def indices(raw, reg, synthetic):
    prefix = {'node': 'node', 'edge': 'idx'}[reg['shift']]
    base = raw/'indices' if synthetic else ROOT/'data'
    stem = 'molhiv' if reg['name'] == 'ogbg-molhiv' else reg['name']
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
    check(phase == 1, 'only v7 real production and its independent scoring release')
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
            or len({author, reviewer, controller, runner}) != 4):
        raise PermissionError('stale or incomplete control record')
    devices = gpu_metadata(gpu)
    if record.get('physical') != devices or not all(d.get('uuid') for d in devices.values()):
        raise PermissionError('approved GPU identity changed')
    regs = registrations(False, phase)
    check(set(record['raw']) == {r['name'] for r in regs.values()}, 'raw roster changed')
    for reg in regs.values():
        pins = record['raw'][reg['name']]
        check(set(pins) == set(raw_paths(RAW, reg)) and all(map(is_pin, pins.values())), 'raw pins')
    index = read(INDEX, INDEX_SHA)
    expected = {p.name: index[p.name] for r in regs.values() for p in indices(RAW, r, False)}
    check(record.get('split_sha256') == expected, 'split parity not established')


def arguments(p):
    p.add_argument('--phase', type=int, choices=(1,), required=True)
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
    if a.synthetic:
        check(a.cpu_fixture and a.phase == 1 and not any((a.approval, a.approval_sha256, a.score_approval,
              a.score_approval_sha256)) and root.is_relative_to(Path(tempfile.gettempdir()).resolve()),
              'synthetic fixtures require a temporary Phase 1 directory')
        raw, pins = root/'fixture', None
    else:
        check(not a.cpu_fixture, 'CPU fixtures require synthetic mode')
        record = external_record(a.approval, a.approval_sha256)
        verify_approval(record, a.run_id, root, gpu, a.workers, phase=a.phase)
        raw, pins = RAW, record['raw']
        if joint_pin is not None:
            auth = external_record(a.score_approval, a.score_approval_sha256)
            check(a.approval_sha256 != a.score_approval_sha256, 'separate release required')
            verify_approval(auth, a.run_id, root, gpu, a.workers, phase=a.phase,
                            joint_pin=joint_pin, run_pin=run_pin)
            check(auth['raw'] == pins,
                  'scoring approval changed the roster')
    a.keys = tuple(KEYS)
    a.gpus, a.raw, a.pins = gpu, raw, pins
    a.regs = registrations(a.synthetic, a.phase)
    seeds = (0,) if a.synthetic else PLAN['seeds']
    a.sources = tuple(itertools.product(range(4), seeds))
    a.evals = tuple((s, t, seed) for s, t in itertools.permutations(range(4), 2) for seed in seeds)
    a.identity = dict(**ID, versions=VERSIONS, phase=a.phase, run_id=a.run_id,
                      gpu_indices=gpu, workers=a.workers, synthetic=a.synthetic,
                      snapshot=snapshot(a.synthetic), approval=a.approval_sha256,
                      max_large=MAX_LARGE, large_above=LARGE_ABOVE)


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
        other = (s+1) % 4
        files += [own/'receipt.json', own/'resource.json']
        files += [folder/source(other, seed)/name for name in MODEL_FILES]
        dirs += [folder/blind(s, next(i for i in range(4) if i not in (s, t)), seed)]
    return files, dirs


def resource_receipt(out, start, gpu):
    usage = resource.getrusage(resource.RUSAGE_SELF)
    save(out/'resource.json', dict(gpu=gpu, seconds=perf_counter()-start,
         cpu_seconds=usage.ru_utime + usage.ru_stime, peak_rss_kib=usage.ru_maxrss))
