"""Independent source/target workers and resumable, signed joint production."""
import argparse
from collections import Counter, deque
from contextlib import contextmanager
import fcntl
from multiprocessing import get_context, set_forkserver_preload
from multiprocessing.connection import wait
import os
import signal
import subprocess
import sys
from time import perf_counter
from uuid import uuid4

import control as c
from common import (FREEZE, blind, canonical, check, confine, label_file, load_labels, read,
                    resource_receipt, save, sha, shard_file, source)
from freeze_and_score import exact
from sfgda.domain import load_domain
import predict
import source as provider


@contextmanager
def exclusive(folder):
    fd = os.open(folder, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield
    finally:
        os.close(fd)


def sync(path):
    fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def commit(path, record):
    """One writer holding the run lock. Publish only fully persisted metadata."""
    check(not path.exists(), 'cannot replace a completed record')
    staged = path.with_name('.partial-' + uuid4().hex)
    pin = save(staged, record)
    staged.chmod(0o444)
    sync(staged)
    staged.rename(path)
    sync(path.parent)
    return pin


def worker(parent, out, launch, s, seed, shard_pin, gpu, *, kind=None, labels=None,
           t=None, src=None, pins=None):
    task = out.parent
    b = task.parent.name
    root = task.parents[1]
    with exclusive(out):
        try:
            start = perf_counter()
            row = dict(launch=launch, benchmark=b, task=task.name, shard=shard_pin)
            denied = c.denials(parent, root, b, s, seed, t, src)
            if t is None:
                shard, yfile = shard_file(parent/b, s), label_file(parent/b, s)
                audit = confine('source_provider', [shard, yfile], out, *denied)
                graphs = load_domain(shard, sha256=shard_pin)
                y = load_labels(yfile, labels, [g.gid for g in graphs])
                logs = provider.train(graphs, y, seed, kind, f'{b}/{s}', out)
                row.update(labels=labels, models=[sha(out/k) for k in provider.MODEL_FILES],
                           n=len(graphs), logs=logs)
            else:
                check(t != s, 'self-transfer')
                shard = shard_file(parent/b, t)
                audit = confine('blind_adapter', [shard, *(src/k for k in provider.MODEL_FILES)],
                                out, *denied)
                models = provider.load_models(src, tuple(pins), f'{b}/{s}', seed)
                graphs = load_domain(shard, sha256=shard_pin)
                stats = predict.predict(graphs, models, out/'pred.npz')
                row.update(models=pins, stats=stats)
            save(out/'receipt.json', dict(**row, audit=audit))
            resource_receipt(out, start, gpu)
        except Exception as exc:
            save(out/'failure.json', dict(type=type(exc).__name__, error=str(exc)))
            raise


def validate_unit(task, launch, record):
    out = c.task_binding(task, launch, record)
    check(c.attempts(task)[-1] == out, 'unexpected later attempt')
    row = read(out/'receipt.json', record['receipt'])
    resource = read(out/'resource.json', record['resource'])
    check(row['launch'] == launch and row['benchmark'] == task.parent.name
          and row['task'] == task.name and resource['peak_rss_kib'] > 0
          and resource['seconds'] >= 0, 'invalid checkpoint')
    if task.name.startswith('source_'):
        names = provider.MODEL_FILES
        check(row['models'] == [sha(out/k) for k in names], 'model checkpoint changed')
    else:
        names = ('pred.npz',)
        check(row['stats']['prediction'] == sha(out/'pred.npz'), 'prediction checkpoint changed')
    exact(out, ['receipt.json', 'resource.json', *names])
    return row


def finished(out, launch):
    task = out.parent
    record = dict(launch=launch, benchmark=task.parent.name, task=task.name, exit=0,
                  attempt=int(out.name.split('_')[1]), receipt=sha(out/'receipt.json'),
                  resource=sha(out/'resource.json'))
    validate_unit(task, launch, record)
    for path in out.iterdir():
        path.chmod(0o444)
        sync(path)
    sync(out)
    commit(task/c.SUCCESS, record)
    return record


def schedule(a, jobs, records, slots):
    """Dispatch heavy and ordinary jobs across devices with a single shared heavy limit."""
    ctx = get_context('forkserver')
    queues = {}
    for item in jobs:
        device, heavy = item[:2]
        queues.setdefault(device, (deque(), deque()))[heavy].append(item)
    live, active = {}, Counter()
    per_gpu = min(c.WORKERS_PER_GPU, (slots + len(queues) - 1) // len(queues))
    done = large = 0
    try:
        while done < len(jobs):
            while len(live) < slots:
                before = len(live)
                for device, (light, heavy) in queues.items():
                    if active[device] >= per_gpu or len(live) == slots:
                        continue
                    queue = heavy if heavy and large < c.MAX_LARGE else light
                    if not queue:
                        continue
                    _, big, task, args, kwargs = queue.popleft()
                    out = task/f'attempt_{len(c.attempts(task)):04d}'
                    out.mkdir()
                    p = ctx.Process(target=worker, args=(a.parent, out, a.launch, *args), kwargs=kwargs)
                    p.start()
                    live[p.sentinel] = p, out, device, big
                    active[device] += 1
                    large += big
                if len(live) == before:
                    break
            check(live, 'empty dispatch')
            for fd in wait(list(live)):
                p, out, device, big = live.pop(fd)
                p.join()
                code = p.exitcode
                p.close()
                if code in (-signal.SIGKILL, -signal.SIGTERM):
                    raise InterruptedError(f'{out} interrupted with exit {code}')
                check(code == 0, f'{out} failed with exit {code}')
                success = finished(out, a.launch)
                records[success['benchmark']][success['task']] = success
                large -= big
                active[device] -= 1
                done += 1
                print('Committed', done, '/', len(jobs), success['benchmark'], success['task'], flush=True)
    finally:
        for p, _, _, _ in live.values():
            p.terminate()
            p.join()
            p.close()


def phase(a, records, train):
    jobs = []
    tasks = a.sources if train else a.evals
    for b, reg in a.regs.items():
        gpu = a.devices[b]
        domains = a.v7['shifts'][b]['roster']['domains']
        for cell in tasks:
            s, seed = cell[0], cell[-1]
            name = source(*cell) if train else blind(*cell)
            task = a.out/b/name
            task.mkdir(exist_ok=True)
            check(task.resolve() == task, 'unsafe unit directory')
            if (task/c.SUCCESS).exists():
                row = read(task/c.SUCCESS)
                validate_unit(task, a.launch, row)
                records[b][name] = row
                continue
            # Uncommitted attempts stay untouched. Never reuse their output.
            for old in c.attempts(task):
                try:
                    with exclusive(old):
                        check(not (old/'failure.json').exists(), 'failed unit')
                except BlockingIOError as exc:
                    raise InterruptedError(f'prior worker still active in {old}') from exc
            dom = domains[s if train else cell[1]]
            if train:
                kwargs = dict(kind=reg['kind'], labels=dom['labels'])
            else:
                provider_id = source(s, seed)
                success = records[b][provider_id]
                src = c.payload(a.out/b/provider_id, success)
                pins = read(src/'receipt.json', success['receipt'])['models']
                kwargs = dict(t=cell[1], src=src, pins=pins)
            jobs.append((None if gpu is None else gpu['index'], len(dom['ids']) > c.LARGE_ABOVE,
                         task, (s, seed, dom['shard'], gpu), kwargs))
    print('Training' if train else 'Adapting', len(jobs), 'pending of', len(tasks)*len(a.regs), flush=True)
    if train and jobs:
        check(not any(any((a.out/b).glob('blind_*')) for b in a.regs),
              'source checkpoint lost after adapter handoff')
    if jobs:
        check(not (a.out/'run.json').exists(), 'checkpoint lost from completed run')
    if len(jobs) == len(tasks)*len(a.regs):
        schedule(a, jobs[:1], records, 1)
        jobs = jobs[1:]
    if jobs:
        schedule(a, jobs, records, a.workers)


def role(a, name, run_pin, freeze_pin=None):
    args = [sys.executable, '-B', str(c.HERE/'seal.py'), name,
            '--out', str(a.out), '--workers', str(a.workers), '--run-id', a.run_id, '--run-pin', run_pin]
    if a.synthetic:
        args += ['--synthetic']
    else:
        args += ['--gpu-indices', *map(str, a.gpus), '--approval', str(a.approval),
                 '--approval-sha256', a.approval_sha256]
        if freeze_pin:
            args += ['--score-approval', str(a.score_approval), '--score-approval-sha256',
                     a.score_approval_sha256]
    if freeze_pin:
        args += ['--freeze-pin', freeze_pin]
    subprocess.run(args, check=True)


def production(a):
    root = a.out
    records = {b: {} for b in a.regs}
    phase(a, records, True)
    phase(a, records, False)
    run = dict(identity=a.identity, launch=a.launch, jobs=records)
    if (root/'run.json').exists():
        check((root/'run.json').read_bytes() == canonical(run), 'changed completed run')
        run_pin = sha(root/'run.json')
    else:
        run_pin = commit(root/'run.json', run)
    stage = root/'.seal'
    if stage.exists():
        stage.rename(root/('.interrupted-seal-' + uuid4().hex))
    role(a, 'freeze', run_pin)
    exact(stage, [FREEZE])
    check(not (root/FREEZE).exists(), 'run already sealed')
    sync(stage/FREEZE)
    (stage/FREEZE).rename(root/FREEZE)
    stage.rmdir()
    sync(root)
    print('BLIND FREEZE', sha(root/FREEZE), 'run', run_pin, flush=True)


def release(a):
    root = a.out
    run_pin, freeze_pin = sha(root/'run.json'), sha(root/FREEZE)
    role(a, 'verify', run_pin, freeze_pin)
    stage = root/'.verified'
    files = ([] if a.synthetic else ['report.md', 'GRID.csv', 'analysis.json']) + ['summary.json']
    exact(stage, files)
    for name in files:
        check(not (root/name).exists(), 'cannot replace verified output')
        (stage/name).rename(root/name)
    stage.rmdir()
    print('INDEPENDENT VERIFY rescored=True', sha(root/'summary.json'), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    c.arguments(parser)
    parser.add_argument('--stage', required=True, choices=('blind', 'resume', 'score', 'all'))
    a = parser.parse_args()
    os.umask(0o077)
    c.validate_args(a)
    os.environ['PYTHONPATH'] = os.pathsep.join(map(str, c.IMPORTS))
    set_forkserver_preload(['control', 'source', 'predict'])
    root = a.out
    fresh = a.stage in ('blind', 'all')
    check(a.synthetic or a.stage != 'all', 'joint score requires post-freeze approval')
    if fresh and a.synthetic:
        root.mkdir()
        subprocess.run([sys.executable, '-B', str(c.EXP/'scripts/run_experiment.py'),
                        '--synthetic', '--cpu-fixture', '--phase', '1', '--workers', str(a.workers),
                        '--out', str(root/'fixture'), '--run-id', 'parent-qa', '--stage', 'all'], check=True)
    if a.stage == 'score':
        c.authorize(a, sha(root/FREEZE), sha(root/'run.json'))
    else:
        c.authorize(a)
    if fresh and not a.synthetic:
        root.mkdir()
    with exclusive(root):
        check(not (root/'HOLD.json').exists() and not (root/'summary.json').exists(), 'run closed')
        if fresh:
            for name in ['score', 'rescore', *a.regs]:
                (root/name).mkdir()
            check(commit(root/'launch.json', a.identity) == a.launch, 'incorrect launch identity')
        else:
            read(root/'launch.json', a.launch)
        if a.stage != 'score':
            check(not (root/FREEZE).exists(), 'run already sealed')
        try:
            if a.stage != 'score':
                production(a)
            if a.stage in ('score', 'all'):
                release(a)
        except (KeyboardInterrupt, InterruptedError) as exc:
            save(root/('interrupted-' + uuid4().hex + '.json'), dict(stage=a.stage, error=str(exc)))
            raise
        except Exception as exc:
            save(root/'HOLD.json', dict(error=str(exc), stage=a.stage, rescored=False))
            raise


if __name__ == '__main__':
    main()
