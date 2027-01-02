"""Clean CUDA forkserver workers. Install the file allowlist before initializing CUDA."""
import ctypes as c
import errno
import os
from pathlib import Path
import resource
import sys
from time import perf_counter

from common import check, deny_path_truncate, save
from sfgda import isolation as ll
import torch


def restrict_gpu(role, reads, out, denied, gpu):
    check(os.geteuid() != 0 and sys.platform == 'linux' and os.uname().machine == 'x86_64',
          'unprivileged Linux x86_64 required')
    check(not torch.cuda.is_initialized() and not torch.cuda._is_in_bad_fork(),
          'inherited CUDA context')
    os.environ['CUDA_VISIBLE_DEVICES'] = gpu['uuid']
    reads, denied = ll._paths(reads), ll._paths(denied)
    ll._paths([out], output=True)
    check(denied and set(reads).isdisjoint(denied), 'invalid denial policy')
    # Resolve libcuda only. Loading the lazy linalg module can start driver threads.
    c.CDLL('libcuda.so.1')
    package = Path(torch.__file__).resolve().parent
    runtime = list((package/'lib').glob('*.so*'))
    runtime.extend((package.parent/'nvidia').glob('*/lib/*.so*'))
    check(len(os.listdir('/proc/self/task')) == 1 and not torch.cuda.is_initialized(),
          'Landlock must precede worker threads and CUDA')
    libc = c.CDLL(None, use_errno=True)
    libc.syscall.restype = c.c_long
    abi = ll._checked(libc.syscall(ll._CREATE_RULESET, 0, 0, 1))
    check(abi >= 1, 'Landlock unavailable')
    mask = c.c_uint64((1 << min(12 + abi, 15)) - 1)
    rules = ll._checked(libc.syscall(ll._CREATE_RULESET, c.byref(mask), c.sizeof(mask), 0))

    def allow(path, rights):
        fd = os.open(path, os.O_PATH | os.O_CLOEXEC)
        try:
            entry = ll._PathRule(rights & mask.value, fd)
            ll._checked(libc.syscall(ll._ADD_RULE, rules, 1, c.byref(entry), 0))
        finally:
            os.close(fd)

    try:
        for path in reads:
            allow(path, ll._READ_FILE)
        for library in runtime:
            if library.is_file():
                allow(library, ll._READ_FILE)
        allow(out, ll._OUTPUT)
        # SFGDA-v3 device policy. No directory grants for data, libraries or procfs.
        allow('/proc/self/task', ll._WRITE_FILE)
        for path in ('/proc/self/maps', '/proc/cpuinfo', '/proc/devices', '/proc/driver/nvidia/params'):
            allow(path, ll._READ_FILE)
        for path in Path('/dev').glob('nvidia*'):
            if path.is_char_device() and not path.is_symlink():
                allow(path, ll._READ_FILE | ll._WRITE_FILE)
        ll._checked(libc.prctl(ll._PR_SET_NO_NEW_PRIVS, 1, 0, 0, 0))
        if abi < 3:
            deny_path_truncate()
        ll._checked(libc.syscall(ll._RESTRICT_SELF, rules, 0))
    finally:
        os.close(rules)
    for path in denied:
        try:
            fd = os.open(path, os.O_RDONLY | os.O_CLOEXEC)
        except PermissionError as exc:
            if exc.errno != errno.EACCES:
                raise
        else:
            os.close(fd)
            raise PermissionError(f'forbidden input opened: {path}')
    return dict(role=role, abi=abi, denied=list(map(str, denied)), truncate_protected=True)


def activate(gpu):
    torch.cuda.set_device(0)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    p = torch.cuda.get_device_properties(0)
    pci = f'{p.pci_domain_id:08X}:{p.pci_bus_id:02X}:{p.pci_device_id:02X}.0'
    check(p.name == gpu['name'] and pci == gpu['pci'].upper()
          and str(p.uuid).lower().removeprefix('gpu-') == gpu['uuid'].lower().removeprefix('gpu-')
          and torch.get_num_threads() == 1, f'wrong physical GPU or thread count: {p!s}')
    return 'cuda:0'


def resources(gpu, started):
    torch.cuda.synchronize()
    r = resource.getrusage(resource.RUSAGE_SELF)
    return dict(physical=gpu, cuda=torch.version.cuda, seconds=perf_counter()-started,
                cpu_seconds=r.ru_utime+r.ru_stime, peak_rss_kib=r.ru_maxrss)


def smoke(gpu, root, with_model, capacity):
    """Synthetic smoke test only. Never consume records or publish experimental scores."""
    if with_model or capacity:
        from test_model71 import gpu_capacity, gpu_smoke
    started = perf_counter()
    out = root / str(gpu['index'])
    print('Landlock', gpu['uuid'], flush=True)
    audit = restrict_gpu('smoke', [root/'allowed'], out, [root/'forbidden'], gpu)
    check((root/'allowed').read_bytes() == b'public', 'allowlist failure')
    print('Activating device', gpu['index'], flush=True)
    device = activate(gpu)
    print('FP64 GEMM', gpu['index'], flush=True)
    x = torch.eye(256, dtype=torch.float64, device=device)
    gram = x @ x.T
    torch.cuda.synchronize()
    print('FP64 Cholesky + solve', gpu['index'], flush=True)
    value = torch.cholesky_solve(x, torch.linalg.cholesky(gram))
    check(torch.equal(x, value), 'linalg mismatch')
    torch.cuda.synchronize()
    detail = gpu_smoke(device) if with_model else {}
    if capacity:
        print('Peak synthetic workloads', capacity, flush=True)
        detail['capacity'] = gpu_capacity(device, capacity)
    save(out/'smoke.json', dict(audit=audit, resources=resources(gpu, started), model=detail,
                                peak_reserved_bytes=torch.cuda.max_memory_reserved()))
