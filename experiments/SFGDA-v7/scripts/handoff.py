"""One-time R2 handoff. Inspect the stopped source stage, then authorize a fresh blind run.

The controller checks the producer's zero-exit barrier (Adapting 660) and signs
the entire inspect JSON as source_handoff in the new external blind approval.
The original run identity, source receipts and resources are never rewritten.
Scoring uses the ordinary run_experiment.py --stage score after a separate grant.
"""
import argparse
from itertools import permutations, product
from multiprocessing import set_forkserver_preload
import os
from pathlib import Path
import subprocess
import sys
import tempfile

import common as c
from common import canonical, check, read, sha, source
from freeze_and_score import evidence, exact, providers
from prepare_shards import fixture_pins
import run_experiment as run
from sfgda._arrays import checked_bytes, graph_ids
from src.methods import MODEL_FILES

PARENT = 'sfgda-v7-all-02'
CHILD = 'sfgda-v7-all-03'
ADDED = ('experiments/SFGDA-v7/scripts/handoff.py', 'experiments/SFGDA-v7/tests/test_handoff.py')
FILES = ('receipt.json', 'resource.json', *MODEL_FILES)


def old_snapshot(current):
    base = current.copy()
    for name in ADDED:
        check(c.is_pin(base.pop(name)), 'missing handoff code')
    return base


def parent_policy(path, pin, fixture):
    """Validate the original signed policy against the unchanged R2 science."""
    if fixture is not None:
        root = fixture.absolute()
        check(path is pin is None and root.is_relative_to(Path(tempfile.gettempdir()).resolve()),
              'temporary synthetic parent required')
        raw, splits = fixture_pins(root/'fixture', c.registrations(True))
        return root, [None], {}, raw, splits, c.snapshot(True)
    record = c.external_record(path, pin)
    root = Path(record['output'])
    gpu = record['gpu_indices']
    check(len(gpu) == len(set(gpu)) == 2 and all(type(i) is int and i >= 0 for i in gpu),
          'two parent devices required')
    physical = c.gpu_metadata(gpu)
    snapshot = old_snapshot(c.snapshot())
    expected = dict(**c.ID, run_id=PARENT, output=str(root), snapshot=snapshot, phase=1,
                    main_key=c.DEFAULT, actions=['prepare_shards', 'train_source', 'adapt_target', 'freeze'],
                    review='PASS', user_authorized=True, controller_approved=True, workers=20,
                    versions=c.VERSIONS, allowed_retries=0, physical=physical)
    roles = [record[k] for k in ('author', 'reviewer', 'controller', 'runner')]
    check(all(canonical(record.get(k)) == canonical(v) for k, v in expected.items())
          and all(d.get('uuid') for d in physical.values()) and record.get('test_evidence')
          and all(type(r) is str and r.strip() for r in roles) and len(set(roles)) == 4
          and 'gpu_index' not in record and 'source_handoff' not in record
          and not record.get('scoring_authorized') and root.name == PARENT
          and not root.is_relative_to(c.ROOT) and not root.is_relative_to(c.RAW),
          'wrong parent approval or scientific snapshot')
    regs = c.registrations(False)
    index = read(c.INDEX, c.INDEX_SHA)
    splits = {p.name: index[p.name] for r in regs.values() for p in c.indices(c.RAW, r, False)}
    raw = record['raw']
    check(record['split_sha256'] == splits and set(raw) == {r['name'] for r in regs.values()},
          'parent input roster')
    for reg in regs.values():
        pins = raw[reg['name']]
        check(set(pins) == set(c.raw_paths(c.RAW, reg)) and all(map(c.is_pin, pins.values())),
              'parent raw pins')
    return root, gpu, physical, raw, splits, snapshot


def inventory(root, regs, sources, seeds, synthetic):
    exact(root, ['prepared.json', 'score', 'rescore', *regs, *(['fixture'] if synthetic else [])])
    for name in ('score', 'rescore'):
        exact(root/name, [])
    reads = [root/'prepared.json']
    tasks = {source(*pair) for pair in sources}
    optional = {c.blind(s, t, i) for s, t in permutations(range(4), 2) for i in seeds}
    for b in regs:
        folder = root/b
        names = {p.name for p in folder.iterdir()}
        check(names - optional == tasks | {'inputs'}, 'incomplete parent source roster')
        for name in names & optional:
            path = folder/name
            check(path.is_dir() and not path.is_symlink() and not (path/'failure.json').exists(),
                  'failed parent adaptation')
        reads.extend(folder/'inputs'/name for name in ('receipt.json', 'roster.json'))
        for task in tasks:
            exact(folder/task, FILES)
            reads.extend(folder/task/name for name in FILES)
    return reads


def parent_block(approval, approval_sha256, fixture=None, *, stage=None, expected=None):
    """Terminal, label-denied role. No old shards, predictions or labels are granted."""
    synthetic = fixture is not None
    root, gpu, physical, raw, splits, snapshot = parent_policy(approval, approval_sha256, fixture)
    check(root.resolve(strict=True) == root and (stage is None) == (expected is None),
          'invalid handoff context')
    regs = c.registrations(synthetic)
    seeds = (0,) if synthetic else c.PLAN['seeds']
    sources = tuple(product(range(4), seeds))
    reads = inventory(root, regs, sources, seeds, synthetic)
    labels = [c.label_file(root/b, i) for b in regs for i in range(4)]
    audit = c.confine('source_handoff', reads, stage, labels, (root/'score', root/'rescore'), anchor=root)
    prepared_pin = sha(root/'prepared.json')
    prepared = read(root/'prepared.json', prepared_pin)
    identity = dict(**c.ID, versions=c.VERSIONS, phase=1, run_id=PARENT, gpu_indices=gpu,
                    workers=20, synthetic=synthetic, snapshot=snapshot, approval=approval_sha256,
                    max_large=c.MAX_LARGE, large_above=c.LARGE_ABOVE)
    assignments = {b: gpu[i % len(gpu)] for i, b in enumerate(regs)}
    check(canonical(identity) == canonical(prepared['identity']) and prepared['raw'] == raw
          and set(prepared['receipts']) == set(regs) and prepared['assignments'] == assignments
          and all(map(c.is_pin, prepared['receipts'].values()))
          and prepared['physical'] == physical, 'stale parent preparation')
    rosters, receipts, resources = {}, {}, {}
    for b, reg in regs.items():
        folder = root/b
        out = folder/'inputs'
        prep = read(out/'receipt.json', prepared['receipts'][b])
        denied = root/'fixture/sealed' if synthetic else c.ROOT.parent/'rc3/sfgda/graphs.py'
        evidence(prep['audit'], 'preparer', out, [denied], (root/'score', root/'rescore'))
        rosters[b] = prep['roster']
        check(c.is_pin(rosters[b]), 'parent roster pin missing')
        meta = read(out/'roster.json', rosters[b])
        domains = meta['domains']
        check(meta['reg'] == reg and meta['raw'] == raw[reg['name']] and len(domains) == 4
              and len(graph_ids([g for d in domains for g in d['ids']], meta['n'])) == meta['n'],
              'parent domain mismatch')
        for d, index in zip(domains, c.indices(root/'fixture', reg, synthetic), strict=True):
            check(d['ids'] == sorted(d['ids']) and d['index'] == splits[index.name]
                  and c.is_pin(d['shard']) and c.is_pin(d['labels']), 'parent split mismatch')
        receipts[b], resources[b] = {}, {}
        for pair in sources:
            key = source(*pair)
            receipts[b][key] = sha(folder/key/'receipt.json')
            resource = folder/key/'resource.json'
            resources[b][key] = sha(resource)
            row = read(resource, resources[b][key])
            check(row['gpu'] == physical.get(str(assignments[b])) and row['seconds'] >= 0
                  and row['cpu_seconds'] >= 0 and row['peak_rss_kib'] > 0, 'parent resource mismatch')
        providers(folder, receipts[b], meta, argparse.Namespace(sources=sources))
    count = sum(map(len, receipts.values()))
    check(count == (16 if synthetic else 220) and not (root/'HOLD.json').exists(),
          'incomplete or blocked parent')
    block = dict(run_id=PARENT, output=str(root), workers=20, gpu_indices=gpu, physical=physical,
                 approval=None if synthetic else str(approval.absolute()), approval_sha256=approval_sha256,
                 prepared_sha256=prepared_pin, sources=count, rosters=rosters, receipts=receipts,
                 resources=resources, audit=audit)
    if stage is not None:
        check(canonical(block) == canonical(expected), 'parent differs from signed handoff')
        for b in regs:
            for task, receipt in receipts[b].items():
                src = root/b/task
                dst = stage/b/task
                dst.mkdir(parents=True)
                pins = [receipt, resources[b][task], *read(src/'receipt.json', receipt)['models']]
                for name, pin in zip(FILES, pins, strict=True):
                    with (dst/name).open('xb') as stream:
                        stream.write(checked_bytes(src/name, pin))
    return block


def transfer(block, fixture, stage, gpu):
    path = None if fixture else Path(block['approval'])
    parent_block(path, block['approval_sha256'], fixture, stage=stage, expected=block)


def adapt(a, prepared_pin, block):
    root = a.out
    prepared = read(root/'prepared.json', prepared_pin)
    check(canonical(prepared['identity']) == canonical(a.identity) and prepared['raw'] == a.pins
          and a.gpus == block['gpu_indices'] and prepared['physical'] == block['physical']
          == c.gpu_metadata(a.gpus), 'new preparation or devices changed')
    domains = {}
    for i, b in enumerate(a.regs):
        folder = root/b
        prep = read(folder/'inputs/receipt.json', prepared['receipts'][b])
        check(prep['roster'] == block['rosters'][b]
              and prepared['assignments'][b] == a.gpus[i % len(a.gpus)], 'new roster differs')
        domains[b] = read(folder/'inputs/roster.json', prep['roster'])['domains']
        for j, dom in enumerate(domains[b]):
            check(sha(c.shard_file(folder, j)) == dom['shard'], 'new shard changed')

    stage = root/'.handoff'
    stage.mkdir()
    run.schedule([(transfer, (block, a.fixture_parent, stage, None), stage)], 1)
    jobs, large, receipts = [], set(), {}
    for b in a.regs:
        folder = root/b
        receipts[b] = dict(block['receipts'][b])
        packages = {}
        for task, pin in receipts[b].items():
            (stage/b/task).rename(folder/task)
            packages[task] = read(folder/task/'receipt.json', pin)['models']
        (stage/b).rmdir()
        device = prepared['physical'].get(str(prepared['assignments'][b]))
        for s, t, seed in a.evals:
            out = folder/c.blind(s, t, seed)
            out.mkdir()
            dom = domains[b][t]
            if len(dom['ids']) > c.LARGE_ABOVE:
                large.add(out)
            jobs.append((run.predict, (folder, s, t, seed, packages[source(s, seed)],
                                      dom['shard'], device), out))
    stage.rmdir()
    check(len(jobs) == (48 if a.synthetic else 660), 'incomplete blind queue')
    print('Adapting', len(jobs), flush=True)
    run.pilot_and_schedule(jobs, a.workers, large)
    resources = {}
    for b in a.regs:
        for args in a.evals:
            key = c.blind(*args)
            receipts[b][key] = sha(root/b/key/'receipt.json')
        resources[b] = {k: sha(root/b/k/'resource.json') for k in ['inputs', *receipts[b]]}
        check(all(resources[b][k] == v for k, v in block['resources'][b].items()),
              'inherited resource changed')
    resources_pin = c.save(root/'resources.json', resources)
    # The signed approval in a.identity commits the complete source_handoff block.
    return c.save(root/'run.json', dict(**a.identity, prepared_sha256=prepared_pin, receipts=receipts,
                  physical=prepared['physical'], resources=None if a.synthetic else resources_pin))


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    subs = parser.add_subparsers(dest='stage', required=True)
    inspect = subs.add_parser('inspect', allow_abbrev=False)
    inspect.add_argument('--parent-approval', type=Path)
    inspect.add_argument('--parent-approval-sha256')
    blind = subs.add_parser('blind', allow_abbrev=False)
    c.arguments(blind)
    for sub in (inspect, blind):
        sub.add_argument('--fixture-parent', type=Path)
    a = parser.parse_args()
    os.umask(0o077)
    if a.stage == 'inspect':
        block = parent_block(a.parent_approval, a.parent_approval_sha256, a.fixture_parent)
        sys.stdout.buffer.write(canonical(block))
        return
    c.authorize(a)
    check(a.run_id == CHILD and a.workers == 24 and a.synthetic == bool(a.fixture_parent)
          and not (a.score_approval or a.score_approval_sha256), 'only the fresh blind handoff')
    context = ['--phase', '1', '--run-id', CHILD, '--out', str(a.out), '--workers', '24']
    if a.synthetic:
        context += ['--synthetic', '--cpu-fixture']
        block = c.parse(subprocess.check_output([sys.executable, '-B', __file__, 'inspect',
                                                '--fixture-parent', str(a.fixture_parent)]))
    else:
        auth = c.external_record(a.approval, a.approval_sha256)
        block = auth['source_handoff']
        check(len(a.gpus) == 2 and not auth.get('scoring_authorized'), 'blind dual-device grant required')
        context += ['--gpu-indices', *map(str, a.gpus), '--approval', str(a.approval),
                    '--approval-sha256', a.approval_sha256]
    parent = Path(block['output'])
    check(not a.out.exists() and a.out.parent == parent.parent and a.out.name == CHILD
          and a.out != parent, 'fresh sibling run required')
    os.environ['PYTHONPATH'] = os.pathsep.join(map(str, (c.HERE, c.EXP, c.ROOT)))
    set_forkserver_preload(['common', 'prepare_shards', 'adapt_target'])
    a.out.mkdir()
    try:
        prepared_pin = run.prepare_run(a)
        run_pin = adapt(a, prepared_pin, block)
        run.run_role('freeze', context, run_pin, '--prepared-sha256', prepared_pin)
        run.publish(a.out/'.seal', [c.FREEZE])
        print('BLIND FREEZE', sha(a.out/c.FREEZE), flush=True)
    except Exception as exc:
        c.save(a.out/'HOLD.json', dict(error=str(exc), stage='handoff', rescored=False))
        raise


if __name__ == '__main__':
    main()
