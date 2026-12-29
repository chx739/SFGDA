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

from src.preprocessing import class_codes, LABELS
from sfgda.graphs import OGB_FILES

LOCK = {
    'docs/DESIGN_DRAFT_CN.md': 'e08810c43911d0266b47d017165045555c4f48c32c0b14fbae238e282aa8949c',
    'docs/EXPERIMENT_DESIGN.md': 'af1e04c0633854299dc80c6f7b1503fff21ce94263b651f56e45933fd2ca2ad7',
    'configs/plan.json': '9bfae68bd1cdebd1b8d5b4dada217c049ad0e7eead95e1ce77755a66153579a7',
    'datasets/README.md': 'a234b5789f91e442e961a13d2a9162da2d5a300469e8bc1a2860d8850f5099d0',
    'README.md': 'afb3268edb6ddc313c4ab90c987e6f6c04a9a8ac4863b0b16a1a2d6da913905a',
}
PLAN = json.loads(checked_bytes(EXP/'configs/plan.json', LOCK['configs/plan.json']))
CELLS = tuple((s, t, r) for s, t in itertools.permutations(range(4), 2) for r in range(5))
RAW = Path('/root/autodl-tmp/datasets')
INDEX = ROOT/'sfgda/index_sha256.json'
FREEZE = 'BLIND FREEZE.json'
ID = dict(version=PLAN['version'], revision=PLAN['revision'])


def sources(phase):
    return itertools.product(range(4), range(5), PLAN['trained_models'][f'phase{phase}'])


def evals(phase):
    return ((*c, k) for c in CELLS for k in PLAN['trained_models'][f'phase{phase}'])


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
        files.extend(sorted(folder.rglob('*.py')))
    return {str(p.relative_to(ROOT)): sha(p) for p in files}


def registrations(synthetic, phase=1, official_codes=None):
    if synthetic and phase != 1:
        raise PermissionError('fixtures use the development roster')
    key = {1: 'phase1_dev', 2: 'phase2_confirm_sealed'}[phase]
    return {f'{name}_{shift}': (name, shift, class_codes(reg, official_codes),
                                reg.get('attribute_kind', LABELS))
            for i, reg in enumerate(PLAN['dataset_registrations'][key])
            for name in [f'Synthetic{i}' if synthetic else reg['dataset']] for shift in reg['shifts']}


def raw_paths(raw, name, modality=LABELS):
    if name == 'ogbg-molhiv':
        return {k: raw/name/k for k in (*OGB_FILES, 'graph-label.csv.gz')}
    field = 'node_labels' if modality == LABELS else 'node_attributes'
    return {k: raw/name/f'{name}_{k}.txt' for k in ('A', 'graph_indicator', field, 'graph_labels')}


def indices(raw, name, shift, synthetic):
    prefix = {'node': 'node', 'edge': 'idx'}[shift]
    folder = raw/'indices' if synthetic else ROOT/'data'
    stem = 'molhiv' if name == 'ogbg-molhiv' else name
    return [folder/f'{prefix}_{stem}_{i}.npy' for i in range(4)]


def raw_dirs(raw, regs):
    return sorted({raw/name for name, *_ in regs.values()})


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
    if type(a.workers) is not int or not 1 <= a.workers <= 12:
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


def require_rescored(record):
    if record.get('rescored') is not True:
        raise PermissionError('exact rescored=True required')


def confirm_lock(record):
    """The Phase 2 controller must pin a successful, non-fixture Phase 1 summary."""
    from src.specshift_adapt import GRID
    pin = record.get('phase1_summary_sha256')
    if type(pin) is not str or not re.fullmatch('[0-9a-f]{64}', pin):
        raise PermissionError('valid phase1_summary_sha256 required')
    path = Path(record['phase1_summary']).absolute()
    if (path.resolve(strict=True) != path or path.is_relative_to(ROOT)
            or path.is_relative_to(RAW) or path.name != 'summary.json'):
        raise PermissionError('external Phase 1 summary required')
    result = parse(checked_bytes(path, pin))
    require_rescored(result)
    if (result.get('synthetic') is not False or result.get('phase') != 1
            or any(result.get(k) != v for k, v in ID.items())
            or result['decision']['status'] != 'RELEASE_TO_PHASE2'
            or canonical(result['decision']['predicates']) != canonical(dict.fromkeys(
                PLAN['phase1_release_gate']['predicates_all_true_for_release'], True))
            or result['counts']['grid'] != 52920 or result['counts']['fits'] != 2640
            or sha(path.parent/FREEZE) != result['freeze']
            or sha(path.parent/'score/report.json') != result['report']
            or sha(path.parent/'rescore/report.json') != result['report']
            or canonical(record['dev_best']) != canonical(result['decision']['V3_DevBest'])
            or canonical(record['dev_best']) not in {canonical(key) for key in GRID}):
        raise PermissionError('Phase 2 sealed')
    return record['dev_best']


def verify_approval(record, run_id, out, gpu_indices, workers, *, phase=1, joint_pin=None, run_pin=None):
    validate_devices(gpu_indices)
    approved = record.get('gpu_indices')
    validate_devices(approved)
    actions = ['prepare_shards', 'train_source', 'adapt_target', 'freeze']
    if joint_pin is not None:
        actions = ['score', 'rescore', 'verify']
        if (record.get('scoring_authorized') is not True or record.get('freeze_sha256') != joint_pin
                or record.get('run_sha256') != run_pin or not run_pin):
            raise PermissionError('missing independent scoring release')
    expected = dict(**ID, run_id=run_id, output=str(out), snapshot=snapshot(), phase=phase,
                    main_key=PLAN['primary_method_default'], actions=actions, review='PASS',
                    user_authorized=True, controller_approved=True)
    author, reviewer, controller, runner = (record.get(k) for k in ('author', 'reviewer', 'controller', 'runner'))
    if ('gpu_index' in record or approved != gpu_indices or type(workers) is not int
            or not 1 <= workers <= 12 or type(record.get('workers')) is not int
            or workers != record['workers'] or Path(out).resolve().is_relative_to(ROOT)
            or Path(out).resolve().is_relative_to(RAW) or not record.get('test_evidence')
            or any(canonical(record.get(k)) != canonical(v) for k, v in expected.items())
            or not all(type(k) is str and k.strip() for k in (author, reviewer, controller, runner))
            or reviewer in (author, runner) or controller in (author, runner, reviewer)):
        raise PermissionError('stale approval or device mismatch')
    regs = registrations(False, phase, record.get('official_codes'))
    if set(record.get('raw', {})) != {r[0] for r in regs.values()}:
        raise PermissionError('wrong raw registration')
    for name, _, _, modality in regs.values():
        pins = record['raw'][name]
        if set(pins) != set(raw_paths(RAW, name, modality)) or not all(
                type(h) is str and re.fullmatch('[a-f0-9]{64}', h) for h in pins.values()):
            raise PermissionError('raw pins required')
    if phase == 2:
        return confirm_lock(record)


def source(s, seed, kind):
    return f'source_{s}_{seed}_{kind}'


def blind(s, t, seed, kind):
    return f'blind_{s}_{t}_{seed}_{kind}'


def unit(run_id, name, s, t, seed, kind):
    return f'{run_id}/{name}/{s}/{t}/{seed}/{kind}'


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
    return paths


def activate(gpu):
    if gpu is None:
        return 'cpu', None
    import torch
    torch.cuda.set_device(gpu)
    p = torch.cuda.get_device_properties(gpu)
    pci = f'{p.pci_domain_id:08X}:{p.pci_bus_id:02X}:{p.pci_device_id:02X}.0'
    return f'cuda:{gpu}', dict(index=gpu, name=p.name, uuid=str(p.uuid), pci=pci,
                               memory=p.total_memory)


def deny_path_truncate():
    """Landlock ABI 1/2 do not mediate truncate(path). Block that syscall as well."""
    lib = c.CDLL('libseccomp.so.2')
    lib.seccomp_init.restype = c.c_void_p
    ctx = c.c_void_p(lib.seccomp_init(0x7fff0000))  # SCMP_ACT_ALLOW
    check(ctx.value, 'cannot initialize seccomp')
    try:
        syscall = lib.seccomp_syscall_resolve_name(b'truncate')
        denied = 0x00050000 | errno.EACCES  # SCMP_ACT_ERRNO
        check(syscall >= 0 and lib.seccomp_rule_add(ctx, denied, syscall, 0) == 0
              and lib.seccomp_load(ctx) == 0, 'truncate protection unavailable')
    finally:
        lib.seccomp_release(ctx)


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
        if abi < 3:
            deny_path_truncate()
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
    return dict(role=role, abi=abi, truncate_protected=True, seccomp=abi < 3, denied=list(map(str, denied)))
