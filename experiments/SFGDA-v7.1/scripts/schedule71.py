"""Per-device pilots and two weighted queues. Only zero-exit commits can be resumed."""
from collections import deque
import fcntl
from multiprocessing import get_context
from multiprocessing.connection import wait
import os
from pathlib import Path
from time import perf_counter
from uuid import uuid4

from common import canonical, check, read, save, sha
from protocol71 import computation, jobs, unit, worker


def commit(path, value):
    temp = path.with_name('.partial-'+uuid4().hex)
    pin = save(temp, value)
    temp.chmod(0o444)
    check(not path.exists(), 'refusing to replace a committed result')
    temp.rename(path)
    return pin


def validate(job, success, devices):
    folder = unit(job.root, job.key, success)
    row = read(folder/'receipt.json', success['receipt'])
    check(canonical(row['binding']) == canonical(job.binding())
          and row['output'] == success['output'], 'task or output mismatch')
    gpu = row['resources']['physical']
    cost = row['resources']
    audit = row['audit']
    check(devices.get(str(gpu['index'])) == gpu and cost['peak_rss_kib'] > 0
          and cost['cpu_seconds'] >= 0 and cost['seconds'] > 0 and cost['cuda']
          and audit['role'] == job.role and audit['abi'] >= 1 and audit['truncate_protected'] is True
          and audit['denied'] == list(map(str, job.paths()[1])), 'invalid resource or isolation record')
    diag = row['diag']
    compute = computation(diag)
    ops = compute['products']
    check(all(type(v) is int and v > 0 for v in ops.values())
          and sum(ops.values()) == compute['matmul_count']
          and {'hop', 'rff', 'sketch'} <= set(ops)
          and compute['peak_reserved_bytes'] >= compute['peak_allocated_bytes'],
          'missing CUDA projections or invalid memory evidence')
    if job.t is None:
        check(all(ops[k] == 4 for k in ('gram', 'residual', 'ridge_w', 'intercept'))
              and diag['fits'] == 5 and len(diag['ridge_residuals']) == 4
              and all(0 <= v <= 1e-7 for v in diag['ridge_residuals'])
              and 0 <= diag['size_grad_inf'] <= 1e-7, 'invalid fit receipt')
    else:
        check(ops['cosine'] > 0 and ops['auxiliary'] == 4, 'incomplete CUDA adaptation')
    return row


def checkpoint(job, success, devices):
    folder = unit(job.root, job.key, success)
    name = 'aux.bin' if job.t is None else 'pred.npz'
    check({p.name for p in folder.iterdir()} == {'receipt.json', name}
          and sha(folder/name) == success['output'], 'changed checkpoint')
    return validate(job, success, devices)


def previous(task):
    """Preserve incomplete attempts. Never retry a recorded failure or a live process."""
    attempts = sorted(task.glob('attempt_*'))
    for i, path in enumerate(attempts):
        check(path.name == f'attempt_{i:04d}' and path.resolve(strict=True) == path,
              'invalid attempt directory')
        fd = os.open(path, os.O_DIRECTORY | os.O_RDONLY)
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            check(not (path/'failure.json').exists(), 'failed attempt requires HOLD')
        finally:
            os.close(fd)
    return len(attempts)


def limits():
    cpus = len(os.sched_getaffinity(0))
    quota = Path('/sys/fs/cgroup/cpu.max')
    if quota.exists():
        q, period = quota.read_text().split()
        if q != 'max':
            cpus = min(cpus, int(q)//int(period))
    available = next(int(line.split()[1]) for line in Path('/proc/meminfo').read_text().splitlines()
                     if line.startswith('MemAvailable:')) // 1024
    cap = Path('/sys/fs/cgroup/memory.max')
    if cap.exists() and cap.read_text().strip() != 'max':
        available = min(available, (int(cap.read_text()) -
                                    int(cap.with_name('memory.current').read_text())) >> 20)
    return max(1, cpus*4//5), available*4//5


def costs(rows):
    peak = [[0, 0], [0, 0]]
    for heavy, row in rows:
        x = computation(row['diag'])
        gpu = (x['peak_reserved_bytes'] >> 20)*6//5 + 1024
        host = row['resources']['peak_rss_kib']*5//4096 + 256
        peak[heavy] = [max(peak[heavy][0], gpu), max(peak[heavy][1], host)]
    return peak


def fits(a, gpu, live, heavy, peak, ram):
    same = [size for index, size in live if index == gpu['index']] + [heavy]
    tokens = sum(min(a.heavy_cost, a.workers_per_gpu) if h else 1 for h in same)
    return (tokens <= a.workers_per_gpu and sum(same) <= a.heavy_per_gpu
            and sum(peak[h][0] for h in same) <= gpu['memory_mib']*9//10
            and sum(peak[h][1] for _, h in live) + peak[heavy][1] <= ram)


def dispatch(a, pending, records, rows, pilot):
    queues = (deque(), deque())
    for job, attempt in pending:
        queues[job.heavy].append((job, attempt))
    ctx = get_context('forkserver')
    slots, ram = limits()
    live = {}
    devices = list(a.physical.values())
    while live or any(queues):
        try:
            peak = costs(rows)
            while len(live) < slots:
                before = len(live)
                for gpu in devices:
                    if len(live) >= slots:
                        break
                    occupants = [(p[3]['index'], p[1].heavy) for p in live.values()]
                    if pilot and any(i == gpu['index'] for i, _ in occupants):
                        continue
                    for heavy in (True, False):
                        if not queues[heavy] or not fits(a, gpu, occupants, heavy, peak, ram):
                            continue
                        job, attempt = queues[heavy].popleft()
                        out = a.out/job.key/f'attempt_{attempt:04d}'
                        out.mkdir()
                        p = ctx.Process(target=worker, args=(job, out, gpu))
                        p.start()
                        live[p.sentinel] = (p, job, attempt, gpu, out)
                        break
                if len(live) == before:
                    break
            check(live, 'no task fits measured resource budget')
            for fd in wait(list(live)):
                p, job, attempt, gpu, out = live.pop(fd)
                p.join()
                code = p.exitcode
                p.close()
                check(code == 0, f'{job.key} failed with exit {code}')
                name = 'aux.bin' if job.t is None else 'pred.npz'
                rec = dict(attempt=attempt, receipt=sha(out/'receipt.json'), output=sha(out/name), exit=0)
                row = checkpoint(job, rec, a.physical)
                for file in out.iterdir():
                    file.chmod(0o444)
                commit(out.parent/'SUCCESS.json', rec)
                records[job.key] = rec
                rows.append((job.heavy, row))
                if pilot:
                    print('Pilot', job.key, row['resources'], computation(row['diag']), flush=True)
                elif len(rows) % 10 == 0:
                    print(job.role, len(rows), 'done', job.key, 'live', len(live), flush=True)
        except BaseException:
            for p, *_ in live.values():
                p.terminate()
                p.join()
                p.close()
            raise


def phase(a, shifts, records, source_stage):
    started = perf_counter()
    pending, rows = [], []
    for job in jobs(a, shifts, records, source_stage):
        task = a.out/job.key
        task.mkdir(parents=True, exist_ok=a.resume)
        count = previous(task)
        if (task/'SUCCESS.json').exists():
            rec = read(task/'SUCCESS.json')
            check(a.resume and rec['attempt'] == count-1, 'unexpected committed attempt')
            rows.append((job.heavy, checkpoint(job, rec, a.physical)))
            records[job.key] = rec
        else:
            pending.append((job, count))
    resumed = len(rows)
    # First complete light and heavy units count once and calibrate mixed concurrency.
    pilots = []
    for heavy in (False, True):
        group = [p for p in pending if p[0].heavy == heavy]
        if group and not any(h == heavy for h, row in rows):
            item = max(group, key=lambda p: p[0].n)
            pilots.append(item)
            pending.remove(item)
    dispatch(a, pilots, records, rows, True)
    print('Observed GPU and host MiB budgets per light/heavy task', costs(rows), flush=True)
    dispatch(a, pending, records, rows, False)
    return dict(seconds=perf_counter()-started, reused=resumed, units=len(rows),
                heavy=sum(h for h, _ in rows), estimated_mib=costs(rows))
