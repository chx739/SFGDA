"""Schedule independent v7 workers. Real scoring requires a post-freeze approval."""
import argparse
from collections import Counter, deque
from multiprocessing import get_context, set_forkserver_preload
from multiprocessing.connection import wait
import os
import subprocess
import sys

from common import (EXP, FREEZE, HERE, LARGE_ABOVE, MAX_LARGE, ROOT, arguments, authorize, blind,
                    canonical, check, gpu_metadata, is_pin, read, save, sha, shard_file, source)
from prepare_shards import fixture_pins, prepare, synthetic_inputs
from sfgda import isolation
from train_source import train
from adapt_target import predict


def worker(function, args, out):
    try:
        function(*args)
    except Exception as exc:
        save(out/'failure.json', dict(type=type(exc).__name__, error=str(exc), task=out.name))
        raise


def schedule(jobs, workers, large=()):
    """Fork fresh tasks. Interleave large and small queues without changing their inputs."""
    context = get_context('forkserver')
    queues = {}
    for job in jobs:
        gpu = job[1][-1]
        index = None if gpu is None else gpu['index']
        queues.setdefault(index, (deque(), deque()))[job[-1] in large].append(job)
    per_device = (workers + len(queues) - 1) // len(queues)
    active, live = Counter(), {}
    large_live = completed = 0
    try:
        while completed < len(jobs):
            # Fill one slot per device per round, so long jobs start on both devices.
            while len(live) < workers:
                before = len(live)
                for index, (regular, heavy) in queues.items():
                    if len(live) >= workers or active[index] >= per_device:
                        continue
                    if heavy and large_live < MAX_LARGE:
                        job = heavy.popleft()
                        large_live += 1
                    elif regular:
                        job = regular.popleft()
                    else:
                        continue
                    p = context.Process(target=worker, args=job)
                    p.start()
                    live[p.sentinel] = p, job[-1], index
                    active[index] += 1
                if len(live) == before:
                    break
            check(live, 'scheduler could not dispatch remaining jobs')
            for fd in wait(list(live)):
                p, out, index = live.pop(fd)
                active[index] -= 1
                large_live -= int(out in large)
                p.join()
                code = p.exitcode
                p.close()
                check(code == 0, f'{out} failed with exit {code}')
                completed += 1
                if completed % 4 == 0 or completed == len(jobs):
                    print('Finished', completed, '/', len(jobs), out.parent.name, out.name, flush=True)
    finally:
        for p, _, _ in live.values():
            p.terminate()
            p.join()
            p.close()


def pilot_and_schedule(jobs, workers, large):
    """The first locked unit is a pilot, and counts towards the joint freeze."""
    schedule(jobs[:1], 1, large)
    out = jobs[0][-1]
    receipt = read(out/'resource.json')
    check(receipt['peak_rss_kib'] > 0 and receipt['seconds'] >= 0, 'invalid pilot receipt')
    print('Pilot', out.name, receipt, flush=True)

    def dispatch_key(job):
        # Preserve source / direction order and stable benchmark ties within each queue.
        function, args, _ = job
        seed_pos = 2 if function is train else 3
        return args[1:seed_pos], (4, 0, 1, 2, 3).index(args[seed_pos])

    schedule(sorted(jobs[1:], key=dispatch_key), workers, large)


def prepare_run(a):
    root = a.out
    (root/'score').mkdir()
    (root/'rescore').mkdir()
    if a.synthetic:
        for path, data in synthetic_inputs(a.raw).items():
            path.parent.mkdir(exist_ok=True, parents=True)
            with path.open('xb') as f:
                f.write(data)
        a.pins, _ = fixture_pins(a.raw, a.regs)
    physical = gpu_metadata(a.gpus)
    assignments = {b: a.gpus[i % len(a.gpus)] for i, b in enumerate(a.regs)}
    jobs = []
    for b, reg in a.regs.items():
        folder = root/b
        out = folder/'inputs'
        out.mkdir(parents=True)
        both = all(reg['name']+'_'+s in a.regs for s in ('node', 'edge'))
        jobs.append((prepare, (folder, a.raw, reg, a.synthetic, a.pins[reg['name']], both,
                               physical.get(str(assignments[b]))), out))
    schedule(jobs, a.workers)
    receipts = {b: sha(root/b/'inputs/receipt.json') for b in a.regs}
    return save(root/'prepared.json', dict(identity=a.identity, raw=a.pins, receipts=receipts,
                                           assignments=assignments, physical=physical))


def blind_run(a, prepared_sha256):
    root = a.out
    check(is_pin(prepared_sha256), 'original preparation digest required')
    prepared = read(root/'prepared.json', prepared_sha256)
    check(canonical(prepared['identity']) == canonical(a.identity)
          and gpu_metadata(a.gpus) == prepared['physical'], 'prepared run changed')
    jobs, domains, large = [], {}, set()
    devices = {b: prepared['physical'].get(str(prepared['assignments'][b])) for b in a.regs}
    for b, reg in a.regs.items():
        folder = root/b
        prep = read(folder/'inputs/receipt.json', prepared['receipts'][b])
        domains[b] = read(folder/'inputs/roster.json', prep['roster'])['domains']
        shards = isolation._paths([shard_file(folder, i) for i in range(4)])
        for path, dom in zip(shards, domains[b], strict=True):
            check(sha(path) == dom['shard'], 'prepared shard changed')
        for s, seed in a.sources:
            out = folder/source(s, seed)
            out.mkdir()
            dom = domains[b][s]
            if len(dom['ids']) > LARGE_ABOVE:
                large.add(out)
            jobs.append((train, (folder, s, seed, dom['shard'], dom['labels'],
                                 reg['kind'], devices[b]), out))
    print('Training', len(jobs), flush=True)
    pilot_and_schedule(jobs, a.workers, large)
    jobs, receipts, large = [], {}, set()
    for b in a.regs:
        folder = root/b
        receipts[b] = {}
        packages = {}
        for args in a.sources:
            key = source(*args)
            path = folder/key/'receipt.json'
            receipts[b][key] = sha(path)
            receipt = read(path, receipts[b][key])
            packages[key] = receipt['models']
        for s, t, seed in a.evals:
            out = folder/blind(s, t, seed)
            out.mkdir()
            if len(domains[b][t]['ids']) > LARGE_ABOVE:
                large.add(out)
            jobs.append((predict, (folder, s, t, seed, packages[source(s, seed)],
                                   domains[b][t]['shard'], devices[b]), out))
    print('Adapting', len(jobs), flush=True)
    pilot_and_schedule(jobs, a.workers, large)
    for b in a.regs:
        for args in a.evals:
            key = blind(*args)
            receipts[b][key] = sha(root/b/key/'receipt.json')
    # Volatile resource measurements are authenticated separately from scientific bytes.
    resources = {b: {k: sha(root/b/k/'resource.json') for k in ['inputs', *receipts[b]]}
                 for b in a.regs}
    resources_pin = save(root/'resources.json', resources)
    return save(root/'run.json', dict(**a.identity, prepared_sha256=prepared_sha256,
                                      receipts=receipts, physical=prepared['physical'],
                                      resources=None if a.synthetic else resources_pin))


def run_role(role, context, run_pin, *extra):
    subprocess.run([sys.executable, '-B', str(HERE/'freeze_and_score.py'), role, *context,
                    '--run-pin', run_pin, *extra], check=True)


def publish(path, files):
    for name in files:
        os.link(path/name, path.parent/name)
        (path/name).unlink()
    path.rmdir()


def release(a, context, run_pin, joint):
    authorize(a, joint, run_pin)
    run_role('verify', context, run_pin, '--joint-pin', joint)
    files = ['summary.json'] if a.synthetic else ['analysis.json', 'report.md', 'GRID.csv', 'summary.json']
    publish(a.out/'.verified', files)


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    arguments(parser)
    parser.add_argument('--stage', required=True, choices=('prepare', 'blind', 'score', 'all'),
                        help='prepare is standalone. blind and all always prepare a fresh run.')
    a = parser.parse_args()
    os.umask(0o077)
    authorize(a)
    context = ['--phase', str(a.phase), '--run-id', a.run_id, '--out', str(a.out),
               '--workers', str(a.workers),
               *(['--cpu-fixture'] if a.cpu_fixture else ['--gpu-indices', *map(str, a.gpus)])]
    if a.synthetic:
        context.append('--synthetic')
    else:
        context += ['--approval', str(a.approval), '--approval-sha256', a.approval_sha256]
    if a.stage == 'score' and not a.synthetic:
        check(a.score_approval and a.score_approval_sha256, 'separate post-freeze approval required')
        context += ['--score-approval', str(a.score_approval), '--score-approval-sha256', a.score_approval_sha256]
    else:
        check(not a.score_approval and not a.score_approval_sha256, 'premature scoring approval')
    root = a.out
    check(not (root/'HOLD.json').exists() and not (root/'summary.json').exists(), 'run closed')
    if a.stage != 'score':
        check(not root.exists(), 'fresh output directory required, preparation cannot be resumed')
        root.mkdir()
    else:
        check((root/FREEZE).is_file(), 'missing blind freeze')
    os.environ['PYTHONPATH'] = os.pathsep.join(map(str, (HERE, EXP, ROOT)))
    set_forkserver_preload(['common', 'prepare_shards', 'train_source', 'adapt_target'])
    try:
        if a.stage == 'score':
            run_pin = sha(root/'run.json')
        else:
            prepared_sha256 = prepare_run(a)
            if a.stage == 'prepare':
                return
            run_pin = blind_run(a, prepared_sha256)
            run_role('freeze', context, run_pin, '--prepared-sha256', prepared_sha256)
            publish(root/'.seal', [FREEZE])
            print('BLIND FREEZE', sha(root/FREEZE), flush=True)
            if a.stage == 'blind' or not a.synthetic:
                return  # Controller must bind the completed real freeze before scoring.
        release(a, context, run_pin, sha(root/FREEZE))
    except Exception as exc:
        save(root/'HOLD.json', dict(error=str(exc), stage=a.stage, rescored=False))
        raise


if __name__ == '__main__':
    main()
