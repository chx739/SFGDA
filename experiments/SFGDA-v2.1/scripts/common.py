"""Shared identities, controller checks and least-privilege Linux workers."""
import ctypes as c
import encodings.utf_32_le
import errno
from fractions import Fraction
import hashlib
import itertools
import json
import os
from pathlib import Path
import re
import stat
import subprocess
import sys

HERE = Path(__file__).resolve().parent
EXP = HERE.parent
ROOT = EXP.parents[1]
sys.path[:0] = [str(ROOT), str(EXP)]
for key in ('OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'OMP_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[key] = '1'
os.environ.update(CUBLAS_WORKSPACE_CONFIG=':4096:8', CUDA_CACHE_DISABLE='1')

from sfgda import isolation as ll
from sfgda._arrays import checked_bytes

LOCK = {
    'docs/DESIGN_DRAFT_CN.md': '8a8281fc9db35b427cfbc253af73c43ec627a6a733bd2dc88b48bff001b0584c',
    'docs/EXPERIMENT_DESIGN.md': '4168523add41650c58cd3bf5cc0e85fd4398b79c460667d0e46b08ab4b77870e',
    'configs/plan.json': 'dc5cc53967f4ac999d7cb98bfb4ccb48bda2a45a41eca3f50bad21364e3a2987',
    'datasets/README.md': '3e3cbd7168692be89eb6b4b7b3fabfab5eb76e1de54110588409a3b633a84d90'}
PLAN = json.loads(checked_bytes(EXP/'configs/plan.json', LOCK['configs/plan.json']))
TRAINED = PLAN['trained_models']
BRIDGE, = PLAN['bridge_exports']
MODELS = [*TRAINED, BRIDGE]
SOURCES = tuple(itertools.product(range(4), range(3), TRAINED))
CELLS = tuple((s, t, r) for s, t in itertools.permutations(range(4), 2) for r in range(3))
EVALS = tuple((*cell, k) for cell in CELLS for k in MODELS)
RAW = Path('/root/autodl-tmp/datasets')
INDEX = ROOT/'sfgda/index_sha256.json'
FREEZE = 'BLIND FREEZE.json'
ID = dict(version=PLAN['version'], revision=PLAN['revision'])
PROBES = PLAN['architecture_and_hyperparams']['copy_probe_models']


def check(ok, message):
    if not ok:
        raise ValueError(message)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def digest(payload):
    return hashlib.sha256(payload).hexdigest()


def canonical(obj):
    def number(v):
        if isinstance(v, Fraction):
            return float(v)
        raise TypeError(type(v))
    return (json.dumps(obj, sort_keys=True, allow_nan=False, separators=(',', ':'),
                       default=number) + '\n').encode('utf8')


def save(path, obj):
    with Path(path).open('xb') as stream:
        stream.write(canonical(obj))
    return sha(path)


def parse(raw):
    def unique(pairs):
        d = dict(pairs)
        check(len(d) == len(pairs), "duplicate JSON key")
        return d
    obj = json.loads(raw, object_pairs_hook=unique)
    canonical(obj)  # reject nonfinite numbers including overflowing literals
    return obj


def read(path, pin=None):
    return parse(checked_bytes(path, pin) if pin is not None else Path(path).read_bytes())


def run(script, *args):
    subprocess.run([sys.executable, '-B', str(HERE/(script+'.py')), *map(str, args)], check=True)


def snapshot():
    for file, pin in LOCK.items():
        checked_bytes(EXP/file, pin)
    files = [EXP/file for file in LOCK] + [INDEX]
    for folder in (EXP/'src', HERE, EXP/'tests', ROOT/'sfgda'):
        files.extend(sorted(folder.glob('*.py')))
    return {str(p.relative_to(ROOT)): sha(p) for p in files}


def registrations(synthetic):
    return {f'{name}_{shift}': (name, shift, r['classes'])
            for i, r in enumerate(PLAN['dataset_registrations'])
            for name in [f'Synthetic{i}' if synthetic else r['dataset']] for shift in r['shifts']}


def raw_paths(raw, name):
    return {key: raw/name/f'{name}_{key}.txt' for key in ('A', 'graph_indicator', 'node_labels', 'graph_labels')}


def indices(raw, name, shift, synthetic):
    prefix = {'node': 'node', 'edge': 'idx'}[shift]
    folder = raw/'indices' if synthetic else ROOT/'data'
    return [folder/f'{prefix}_{name}_{i}.npy' for i in range(4)]


def raw_dirs(raw, synthetic):
    return sorted({raw/name for name, _, _ in registrations(synthetic).values()})


def validate_devices(indices):
    if (type(indices) is not list or not 1 <= len(indices) <= 2
            or any(type(x) is not int or x < 0 for x in indices) or len(set(indices)) != len(indices)):
        raise PermissionError("one or two distinct integer GPU indices required")


def device_args(p):
    group = p.add_mutually_exclusive_group(required=True)
    group.add_argument('--gpu-index', type=int)
    group.add_argument('--gpu-indices', type=int, nargs='+')
    group.add_argument('--cpu-fixture', action='store_true')
    p.add_argument('--workers', type=int, default=12)


def devices(a, synthetic):
    if not 1 <= a.workers <= 12:
        raise PermissionError("invalid worker count")
    if a.cpu_fixture and synthetic:
        return [None]
    gpu = a.gpu_indices if a.gpu_indices is not None else [a.gpu_index]
    validate_devices(gpu)
    return gpu


def external_record(path, pin):
    path = Path(path).absolute()
    info = path.lstat()
    if (path.resolve(strict=True) != path or path.is_relative_to(ROOT)
            or not stat.S_ISREG(info.st_mode) or info.st_nlink != 1
            or (info.st_uid, info.st_gid, stat.S_IMODE(info.st_mode)) != (0, 0, 0o444)
            or os.geteuid() == 0 or os.access(path, os.W_OK)
            or any(os.access(p, os.W_OK) and not (p.stat().st_mode & stat.S_ISVTX and p.stat().st_uid == 0)
                   for p in path.parents)):
        raise PermissionError("require an external root:root 0444 approval immutable to the runner")
    return read(path, pin)


def verify_approval(record, run_id, out, gpu_indices, workers, *, joint_pin=None, run_pin=None):
    validate_devices(gpu_indices)
    if ('gpu_index' in record) == ('gpu_indices' in record):
        raise PermissionError("require exactly one GPU declaration")
    approved = record.get('gpu_indices', [record.get('gpu_index')])
    validate_devices(approved)
    actions = ['prepare_shards', 'train_source', 'infer_target', 'freeze']
    if joint_pin is not None:
        actions = ['score', 'rescore', 'verify']
        if (record.get('scoring_authorized') is not True or record.get('freeze_sha256') != joint_pin
                or record.get('run_sha256') != run_pin or not run_pin):
            raise PermissionError("missing independent scoring release")
    expected = dict(**ID, run_id=run_id, output=str(out), snapshot=snapshot(),
                    actions=actions, review='PASS', user_authorized=True, controller_approved=True)
    author, reviewer, controller, runner = (record.get(k) for k in ('author', 'reviewer', 'controller', 'runner'))
    if (approved != gpu_indices or type(workers) is not int or not 1 <= workers <= 12
            or type(record.get('workers')) is not int or workers != record['workers']
            or Path(out).resolve().is_relative_to(ROOT) or not record.get('test_evidence')
            or any(canonical(record.get(k)) != canonical(v) for k, v in expected.items())
            or not all(type(k) is str and k.strip() for k in (author, reviewer, controller, runner))
            or reviewer in (author, runner) or controller in (author, runner)):
        raise PermissionError("stale approval or device mismatch")
    for reg in PLAN['dataset_registrations']:
        pins = record['raw'][reg['dataset']]
        if set(pins) != set(reg['pin_raw_tu_files']) or not all(
                type(h) is str and re.fullmatch('[a-f0-9]{64}', h) for h in pins.values()):
            raise PermissionError("raw TU pins required")


def source(s, seed, kind):
    return f"source_{s}_{seed}_{TRAINED[0] if kind == BRIDGE else kind}"


def blind(s, t, seed, kind):
    return f'blind_{s}_{t}_{seed}_{kind}'


def unit(run_id, name, s, t, seed, kind):
    return f'{run_id}/{name}/{s}/{t}/{seed}/{kind}'


def package(kind):
    return 'bridge_running_bn.pt' if kind == BRIDGE else 'frozen.pt'


def config(kind, seed):
    bridge = kind == BRIDGE
    return dict(kind=TRAINED[0] if bridge else kind, seed=seed,
                variant_role='bridge_running_bn' if bridge else 'trained')


def denies(root, s, seed, kind, t=None):
    inputs = root/'inputs'
    paths = [inputs/f'{i}.txt' for i in range(4) if i != s or t is not None]
    paths += [inputs/f'{i}.npz' for i in range(4) if i != (s if t is None else t)]
    if t is None:
        paths += [root/source((s+1) % 4, seed, kind)]
    else:
        own = root/source(s, seed, kind)
        paths += [own/'source_diagnostics.json', own/'receipt.json',
                  root/source((s+1) % 4, seed, kind)/'frozen.pt']
        if kind in (BRIDGE, TRAINED[0]):
            paths.append(own/package(TRAINED[0] if kind == BRIDGE else BRIDGE))
    return paths


def confine(role, reads, out, denied, *, list_dirs=(), gpu=False):
    """Install an inode allowlist before CUDA starts threads or any business input is opened.

    Additional rights beyond sfgda.isolation.restrict are directory enumeration
    (no file reads) for manifest validation and CUDA device/driver access.
    """
    check(sys.platform == 'linux' and os.uname().machine == 'x86_64'
          and len(os.listdir('/proc/self/task')) == 1, "single-threaded Linux required")
    reads = ll._paths(reads)
    outputs = ll._paths([out] if out else [], output=True)
    check(denied and not set(denied).intersection(reads), "invalid denial policy")
    libc = c.CDLL(None, use_errno=True)
    libc.syscall.restype = c.c_long
    abi = ll._checked(libc.syscall(ll._CREATE_RULESET, 0, 0, 1))
    check(abi >= 1, "Landlock required")
    mask = c.c_uint64((1 << min(12+abi, 15))-1)
    fd = ll._checked(libc.syscall(ll._CREATE_RULESET, c.byref(mask), c.sizeof(mask), 0))

    def allow(path, rights):
        inode = os.open(path, os.O_PATH | os.O_CLOEXEC)
        try:
            rule = ll._PathRule(rights & mask.value, inode)
            ll._checked(libc.syscall(ll._ADD_RULE, fd, 1, c.byref(rule), 0))
        finally:
            os.close(inode)

    try:
        for p in reads:
            allow(p, ll._READ_FILE)
        for p in outputs:
            allow(p, ll._OUTPUT)
        for p in list_dirs:
            allow(p, ll._READ_DIR)
        if gpu:
            # CUDA names its helper threads via /proc/self/task/<tid>/comm.
            allow('/proc/self/task', ll._WRITE_FILE)
            for p in ('/proc/self/maps', '/proc/devices', '/proc/driver/nvidia/params'):
                allow(p, ll._READ_FILE)
            for p in Path('/dev').glob('nvidia*'):
                if p.is_char_device() and not p.is_symlink():
                    allow(p, ll._READ_FILE | ll._WRITE_FILE)
        ll._checked(libc.prctl(ll._PR_SET_NO_NEW_PRIVS, 1, 0, 0, 0))
        ll._checked(libc.syscall(ll._RESTRICT_SELF, fd, 0))
    finally:
        os.close(fd)
    for p in denied:
        try:
            opened = os.open(p, os.O_RDONLY | os.O_CLOEXEC)
        except PermissionError as exc:
            if exc.errno != errno.EACCES:
                raise
        else:
            os.close(opened)
            raise PermissionError(f"forbidden path opened: {p}")
    return dict(role=role, abi=abi, truncate_protected=abi >= 3, denied=list(map(str, denied)))
