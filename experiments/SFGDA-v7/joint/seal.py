"""Joint blind replay, two isolated scorers and byte-verified publication."""
import argparse
from collections import Counter
import os
import stat
import subprocess
import sys

import control as c
from common import (FREEZE, blind, canonical, check, confine, digest, is_pin, label_file,
                    load_labels, read, save, sha, shard_file, source)
from freeze_and_score import FIELDS, evidence, exact
import numpy as np
from sfgda._arrays import checked_bytes, read_npz
from sfgda.domain import load_domain
from src import methods as v7
from src.roster import ANCHORS, ROW
import source as provider
import transport


def parent_array(parent, b, key, ids, pins, *, replay):
    folder = parent/b/key
    z = read_npz(folder/'pred.npz', pins['prediction'], FIELDS)
    check(z['task'].item() == key and z['benchmark'].item() == b
          and z['ids'].dtype == np.int64 and np.array_equal(z['ids'], ids)
          and np.array_equal(z['keys'], v7.KEYS) and z['scores'].dtype == np.float64
          and z['scores'].shape == z['hard'].shape == (len(v7.KEYS), len(ids))
          and z['hard'].dtype == np.uint8 and np.isfinite(z['scores']).all()
          and (z['hard'] <= 1).all(), 'misaligned inherited prediction')
    if replay:
        diag = read(folder/'diagnostics.json', pins['diagnostics'])
        v7.replay_decisions(z['ids'], z['scores'], z['hard'], diag)
    return z


def load_run(a):
    run = read(a.out/'run.json', a.run_pin)
    check(canonical(run['identity']) == canonical(a.identity) and run['launch'] == a.launch
          and set(run['jobs']) == set(a.regs), 'stale run')
    expected = {source(*x) for x in a.sources} | {blind(*x) for x in a.evals}
    for b in a.regs:
        check(set(run['jobs'][b]) == expected, 'missing or extra job')
    return run


def unit(a, b, key, run):
    task = a.out/b/key
    return c.task_binding(task, a.launch, run['jobs'][b][key])


def inventory(a, run):
    reads = [a.out/'run.json', a.out/'launch.json', a.parent/FREEZE]
    for b in a.regs:
        exact(a.out/b, run['jobs'][b])
        reads.extend(shard_file(a.parent/b, i) for i in range(4))
        for key in run['jobs'][b]:
            task = a.out/b/key
            out = unit(a, b, key, run)
            check(c.attempts(task)[-1] == out, 'missing or inconsistent committed output')
            if key.startswith('source_'):
                names = provider.MODEL_FILES
            else:
                names = ('pred.npz',)
                reads.extend(a.parent/b/key/n for n in ('pred.npz', 'diagnostics.json'))
            names = [*names, 'receipt.json', 'resource.json']
            exact(out, names)
            reads.extend(out/n for n in names)
            reads.append(task/c.SUCCESS)
    return reads


def receipt(a, b, key, run):
    out = unit(a, b, key, run)
    success = run['jobs'][b][key]
    check((out.parent/c.SUCCESS).read_bytes() == canonical(success), 'unbound checkpoint')
    row = read(out/'receipt.json', success['receipt'])
    cost = read(out/'resource.json', success['resource'])
    check(cost['gpu'] == a.devices[b] and cost['seconds'] >= 0 and cost['cpu_seconds'] >= 0
          and cost['peak_rss_kib'] > 0 and row['launch'] == a.launch
          and row['benchmark'] == b and row['task'] == key, 'invalid unit receipt')
    return out, row, cost


def verify_source(a, run, b, s, seed, roster):
    key = source(s, seed)
    out, row, cost = receipt(a, b, key, run)
    evidence(row['audit'], 'source_provider', out, *c.denials(a.parent, a.out, b, s, seed))
    dom = roster['domains'][s]
    pins = row['models']
    check(row['shard'] == dom['shard'] and row['labels'] == dom['labels']
          and row['n'] == len(dom['ids']) and len(pins) == len(provider.MODEL_FILES)
          and all(map(is_pin, pins)), 'wrong source inputs')
    packages = provider.load_models(out, tuple(pins), f'{b}/{s}', seed)
    logs = row['logs']
    provider.validate_logs(logs, packages, roster['reg']['kind'], row['n'])
    record = dict(models=pins, fits=logs['fits'], skipped=logs['skipped'], heads=logs['heads'],
                  degenerate=logs['degenerate'], fallback=sum(bool(x.get('fallback')) for x in logs['full']),
                  receipt=run['jobs'][b][key]['receipt'])
    return out, packages, record, cost


def verify_transfer(a, run, b, cell, member, src, models, pins):
    s, t, seed = cell
    key = blind(*cell)
    out, row, cost = receipt(a, b, key, run)
    evidence(row['audit'], 'blind_adapter', out, *c.denials(a.parent, a.out, b, s, seed, t, src))
    dom = member['roster']['domains'][t]
    check(s != t and row['shard'] == dom['shard'] and row['models'] == pins, 'wrong transfer inputs')
    ids = np.asarray(dom['ids'], dtype=np.int64)
    parent = member['evaluations'][key]
    z = parent_array(a.parent, b, key, ids, parent, replay=True)
    anchors = {k: (z['scores'][ROW[k]], z['hard'][ROW[k]]) for k in ANCHORS}
    pin = row['stats']['prediction']
    stats = transport.verify(out/'pred.npz', ids, models, pin, anchors=anchors)
    check(canonical(row['stats']) == canonical(stats) and stats['rows'] == len(c.HIST)
          and stats['n'] == len(ids), 'invalid historical predictions')
    return dict(prediction=pin, parent=parent, receipt=run['jobs'][b][key]['receipt']), cost


def freeze(a, audit):
    run = load_run(a)
    read(a.out/'launch.json', a.launch)
    parent = read(a.parent/FREEZE, a.identity['parent']['files'][FREEZE])
    shifts, costs = {}, {'train': [], 'adapt': []}
    fits = skipped = sources = transfers = fallback = 0
    heads = Counter()
    for b in a.regs:
        member = parent['shifts'][b]
        roster = member['roster']
        for i, dom in enumerate(roster['domains']):
            graphs = load_domain(shard_file(a.parent/b, i), sha256=dom['shard'])
            check([g.gid for g in graphs] == dom['ids'], 'parent shard order changed')
            del graphs
        providers, evaluations = {}, {}
        for s, seed in a.sources:
            src, models, record, cost = verify_source(a, run, b, s, seed, roster)
            providers[source(s, seed)] = record
            fits += record['fits']
            skipped += record['skipped']
            heads.update(record['heads'].values())
            fallback += record['fallback']
            sources += 1
            costs['train'].append(cost)
            for cell in a.evals:
                if (cell[0], cell[2]) != (s, seed):
                    continue
                entry, cost = verify_transfer(a, run, b, cell, member, src, models, record['models'])
                evaluations[blind(*cell)] = entry
                costs['adapt'].append(cost)
                transfers += 1
            del models
        shifts[b] = dict(roster=roster, providers=providers, evaluations=evaluations)
        print('Replayed', b, len(providers), len(evaluations), flush=True)
    counts = dict(sources=sources, transfers=transfers, logical_rows=transfers*len(c.KEYS))
    check(counts == a.identity['budget'] and fits + skipped == 132*sources
          and sum(heads.values()) == 18*sources, 'incomplete joint coverage')
    profile = {phase: dict(seconds=sum(r['seconds'] for r in rows),
                           cpu_seconds=sum(r['cpu_seconds'] for r in rows),
                           peak_rss_kib=max(r['peak_rss_kib'] for r in rows))
               for phase, rows in costs.items()}
    interrupted = sum(x['attempt'] for group in run['jobs'].values() for x in group.values())
    return dict(**c.ID, run_id=a.run_id, synthetic=a.synthetic, status='BLIND FREEZE',
                launch=a.launch, run_pin=a.run_pin, parent=a.identity['parent'],
                counts=counts, keys=c.KEYS, shifts=shifts, audit=audit, interrupted=interrupted,
                fits=fits, skipped=skipped, heads=dict(heads), fallback=fallback, resources=profile,
                parent_fits=parent['fits'], parent_skipped=parent['skipped'])


def coordinator(a, labels):
    root = a.out
    reads = inventory(a, load_run(a))
    stage = None
    if a.freeze_pin:
        reads.append(root/FREEZE)
        check(stat.S_IMODE((root/FREEZE).stat().st_mode) == 0o444, 'writable seal')
    else:
        stage = root/'.seal'
        stage.mkdir()
    audit = confine('coordinator', reads, stage, labels + [a.parent/'summary.json',
                    a.parent/'score/report.json'], (root/'score', root/'rescore'), anchor=root)
    joint = freeze(a, audit)
    if a.freeze_pin:
        check(checked_bytes(root/FREEZE, a.freeze_pin) == canonical(joint), 'joint replay mismatch')
    else:
        save(stage/FREEZE, joint)
        (stage/FREEZE).chmod(0o444)


def score_denials(a, run, role):
    denied = [a.parent/'score/report.json', a.parent/'rescore/report.json', a.parent/'summary.json']
    for b in a.regs:
        denied.extend((shard_file(a.parent/b, 0), unit(a, b, source(0, 0), run)/provider.MODEL_FILES[0]))
    if role == 'rescore':
        denied.append(a.out/'score/report.json')
    return denied


def read_joint(a):
    joint = read(a.out/FREEZE, a.freeze_pin)
    check(joint['status'] == 'BLIND FREEZE' and joint['run_pin'] == a.run_pin
          and joint['run_id'] == a.run_id and joint['launch'] == a.launch
          and joint['synthetic'] is a.synthetic and joint['counts'] == a.identity['budget']
          and joint['parent'] == a.identity['parent'] and tuple(joint['keys']) == c.KEYS
          and set(joint['shifts']) == set(a.regs), 'wrong joint seal')
    return joint


def scorer(a, labels):
    import scoring
    root, out = a.out, a.out/a.role
    run = load_run(a)
    reads = [root/FREEZE, root/'run.json', *labels]
    for b in a.regs:
        for cell in a.evals:
            key = blind(*cell)
            reads += [unit(a, b, key, run)/'pred.npz', a.parent/b/key/'pred.npz']
    audit = confine('independent_scorer', reads, out, score_denials(a, run, a.role))
    joint = read_joint(a)
    report = {}
    for b, member in joint['shifts'].items():
        domains = member['roster']['domains']
        ys = {t: load_labels(label_file(a.parent/b, t), domains[t]['labels'], domains[t]['ids'])
              for t in sorted({x[1] for x in a.evals})}
        cells = []
        for s, t, seed in a.evals:
            y, ids = ys[t], np.asarray(domains[t]['ids'], dtype=np.int64)
            key = blind(s, t, seed)
            pins = member['evaluations'][key]
            z = parent_array(a.parent, b, key, ids, pins['parent'], replay=False)
            path = unit(a, b, key, run)/'pred.npz'
            ranks, hard, raw = transport.load(path, ids, pins['prediction'])
            counts = scoring.score_counts(y, ranks, hard, raw, z)
            del ranks, hard, raw, z
            cells.append(dict(cell=[s, t, seed], n=len(y), positive=int(y.sum()), counts=counts))
        report[b] = cells
        print(a.role, b, len(cells), flush=True)
    pin = save(out/'report.json', dict(**c.ID, results=report, freeze=a.freeze_pin))
    save(out/'receipt.json', dict(role=a.role, approval=a.score_approval_sha256,
                                  freeze=a.freeze_pin, report=pin, audit=audit))


def verify(a, labels):
    import scoring
    root, out = a.out, a.out/'.verified'
    roles = ('score', 'rescore')
    for role in roles:
        exact(root/role, [])
    out.mkdir()
    pins = {}
    # One fresh unlabeled replay, then two new interpreters with separate write grants.
    for role in ('freeze', *roles):
        subprocess.run([sys.executable, '-B', __file__, role, *sys.argv[2:]], check=True)
        if role in roles:
            exact(root/role, ['report.json', 'receipt.json'])
            pins[role] = sha(root/role/'receipt.json')
    reads = [root/FREEZE, root/'run.json',
             *(root/r/f for r in roles for f in ('report.json', 'receipt.json'))]
    audit = confine('coordinator', reads, out, labels + [a.parent/'score/report.json'])
    joint = read_joint(a)
    run = load_run(a)
    blobs = []
    for role in roles:
        folder = root/role
        row = read(folder/'receipt.json', pins[role])
        evidence(row['audit'], 'independent_scorer', folder, score_denials(a, run, role))
        check(row['role'] == role and row['approval'] == a.score_approval_sha256
              and row['freeze'] == a.freeze_pin, 'stale scoring receipt')
        blobs.append(checked_bytes(folder/'report.json', row['report']))
    check(blobs[0] == blobs[1], 'rescore bytes differ')
    pin = digest(blobs[0])
    del blobs
    result = read(root/'score/report.json', pin)
    report = result['results']
    check(result['freeze'] == a.freeze_pin and set(report) == set(a.regs)
          and all([row['cell'] for row in cells] == [list(cell) for cell in a.evals]
                  for cells in report.values()), 'incomplete scoring')
    decision = dict(valid=False, status='INVALID')
    artifacts = {}
    if not a.synthetic:
        decision = scoring.finish(report, joint, out)
        check(decision['valid'] is True and decision['primary'] == c.v7.DEFAULT,
              'invalid scientific release')
        artifacts = {f: sha(out/f) for f in ('analysis.json', 'report.md', 'GRID.csv')}
    fields = ('fits', 'skipped', 'parent_fits', 'parent_skipped', 'heads', 'fallback',
              'resources', 'parent', 'interrupted', 'counts')
    save(out/'summary.json', dict(**c.ID, run_id=a.run_id, synthetic=a.synthetic, rescored=True,
         launch=a.launch, run_pin=a.run_pin, freeze=a.freeze_pin, report=pin, artifacts=artifacts,
         receipts=pins, evidence=dict(fresh_success=True, byte_identical=True, joint_replay=True,
                                      parent_verified=True, approved=not a.synthetic, rescored=True),
         audit=audit, scoring_approval=a.score_approval_sha256, approval=a.approval_sha256,
         decision=decision, **{k: joint[k] for k in fields}))


def main():
    p = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    p.add_argument('role', choices=('freeze', 'score', 'rescore', 'verify'))
    p.add_argument('--run-pin', required=True)
    p.add_argument('--freeze-pin')
    c.arguments(p)
    a = p.parse_args()
    os.umask(0o077)
    check(is_pin(a.run_pin) and (is_pin(a.freeze_pin) or a.role == 'freeze'), 'missing release')
    c.authorize(a, a.freeze_pin, a.run_pin, launcher=False)
    if a.freeze_pin:
        check(stat.S_IMODE((a.out/FREEZE).stat().st_mode) == 0o444, 'writable freeze')
        read_joint(a)
    else:
        check(not (a.out/FREEZE).exists(), 'sealed run')
    labels = [label_file(a.parent/b, i) for b in a.regs for i in range(4)]
    if a.role == 'freeze':
        coordinator(a, labels)
    elif a.role == 'verify':
        verify(a, labels)
    else:
        scorer(a, labels)


if __name__ == '__main__':
    main()
