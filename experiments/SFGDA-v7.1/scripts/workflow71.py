"""Blind verification, separately released scoring, and byte-for-byte adjudication."""
import os
import stat
from time import perf_counter
from uuid import uuid4

from common import (FREEZE, blind, canonical, check, confine, digest, external_record, label_file,
                    load_labels, parse, read, save, sha, shard_file, source)
import metrics71
from protocol71 import (BENCHMARKS, CELLS, KEYS, PARENT, PLAN, ROLES, SOURCES, authorize,
                        computation, jobs, main_model, parent_roster, predictions, unit)
from schedule71 import commit, phase, validate
from sfgda._arrays import checked_bytes
from sfgda.domain import load_domain
import v71model

ARTIFACTS = ('analysis.json', 'report.md', 'GRID.csv', 'DIRECTIONS.csv')
check(metrics71.KEYS == KEYS and metrics71.BENCHMARKS == BENCHMARKS, 'scoring roster mismatch')


def exact(path, names):
    check(path.resolve(strict=True) == path and {p.name for p in path.iterdir()} == set(names),
          f'unexpected or missing outputs in {path}')


def labels(a):
    return [label_file(a.parent/b, i) for b in BENCHMARKS for i in range(4)]


def task_paths(a, records, sealing):
    paths = []
    expected = set()
    for b in BENCHMARKS:
        tasks = [source(*x) for x in SOURCES] + [blind(*x) for x in CELLS]
        exact(a.out/b, tasks)
        for task in tasks:
            key = b+'/'+task
            expected.add(key)
            src = task.startswith('source_')
            if src and not sealing:
                continue
            folder = unit(a.out, key, records[key])
            names = ('receipt.json', 'aux.bin' if src else 'pred.npz')
            exact(folder, names)
            paths.extend(folder/p for p in names)
            if sealing:
                paths.append(folder.parent/'SUCCESS.json')
                if src:
                    paths.append(a.parent/key/'main.bin')
    check(set(records) == expected, 'invalid task inventory')
    return paths


def costs(rows):
    if not rows:
        return dict(tasks=0)
    return dict(tasks=len(rows), worker_seconds=sum(x['resources']['seconds'] for x in rows),
                cpu_seconds=sum(x['resources']['cpu_seconds'] for x in rows),
                cuda_ms=sum(computation(x['diag'])['cuda_ms'] for x in rows),
                peak_rss_kib=max(x['resources']['peak_rss_kib'] for x in rows),
                peak_reserved_bytes=max(computation(x['diag'])['peak_reserved_bytes'] for x in rows),
                peak_allocated_bytes=max(computation(x['diag'])['peak_allocated_bytes'] for x in rows))


def coordinator(a, records, stage):
    root = a.out
    allow = [a.parent/FREEZE, root/'run.json', root/'launch.json', *task_paths(a, records, True)]
    allow.extend(shard_file(a.parent/b, i) for b in BENCHMARKS for i in range(4))
    if stage is None:
        allow.append(root/FREEZE)
    audit = confine('coordinator', allow, stage, labels(a),
                    tuple(root/role for role in ROLES), anchor=root)
    run = read(root/'run.json', a.run_pin)
    check(canonical(read(root/'launch.json', a.launch)) == canonical(a.identity)
          and run['launch'] == a.launch and run['records'] == records, 'run identity changed')
    shifts = read(a.parent/FREEZE, PARENT['freeze_sha256'])['shifts']
    domains = {b: shifts[b]['roster']['domains'] for b in BENCHMARKS}
    for b, members in domains.items():
        for i, dom in enumerate(members):
            graphs = load_domain(shard_file(a.parent/b, i), sha256=dom['shard'])
            check([g.gid for g in graphs] == dom['ids'], 'changed domain order')
    summaries, fits = {}, 0
    for is_source in (True, False):
        rows = ([], [])
        for job in jobs(a, shifts, records, is_source):
            rec = records[job.key]
            path = unit(root, job.key, rec)
            check(read(path.parent/'SUCCESS.json') == rec, 'success marker changed')
            row = validate(job, rec, a.physical)
            check(row['resources']['cuda'] == a.identity['versions']['cuda'], 'CUDA version mismatch')
            if is_source:
                aux = checked_bytes(path/'aux.bin', rec['output'])
                v71model.validate_aux(aux, main_model(job), f'{job.b}/{job.s}', job.seed)
                fits += row['diag']['fits']
            else:
                predictions(path, rec['output'], row['diag'], domains[job.b][job.t]['ids'])
            rows[job.heavy].append(row)
        role = 'source' if is_source else 'blind'
        summaries[role] = dict(light=costs(rows[0]), heavy=costs(rows[1]), total=costs(rows[0]+rows[1]))
    src, dst = summaries['source']['total']['tasks'], summaries['blind']['total']['tasks']
    counts = dict(sources=src, transfers=dst, conditions=len(KEYS), rows=dst*len(KEYS),
                  new_fits=fits, inherited_models=src)
    check(counts == PLAN['budget'], 'incomplete experiment')
    joint = dict(status='BLIND FREEZE', run_id=a.run_id, launch=a.launch, run_pin=a.run_pin,
                 approval=a.approval_sha256, parent=PARENT, counts=counts, keys=KEYS,
                 domains=domains, audit=audit, resources=summaries, timing=run['timing'])
    if stage is not None:
        save(stage/FREEZE, joint)
        (stage/FREEZE).chmod(0o444)
    else:
        check(checked_bytes(root/FREEZE, a.freeze_pin) == canonical(joint), 'blind freeze changed')


def blind_stage(a, child):
    root = a.out
    shifts = parent_roster(a)
    if a.resume:
        checked_bytes(root/'launch.json', a.launch)
        for role in ROLES:
            exact(root/role, ())
    else:
        for role in ROLES:
            (root/role).mkdir()
        check(commit(root/'launch.json', a.identity) == a.launch, 'launch binding')
    records, timing = {}, {}
    for role in ('source', 'blind'):
        timing[role] = phase(a, shifts, records, role == 'source')
        print(role, timing[role], flush=True)
    # Revalidate policy and parent at the sealing boundary, including after a restart.
    previous_launch = a.launch
    authorize(a)
    check(a.launch == previous_launch, 'approval changed during run')
    if (root/'run.json').exists():
        check(a.resume, 'unexpected existing manifest')
        a.run_pin = sha(root/'run.json')
    else:
        a.run_pin = commit(root/'run.json', dict(launch=a.launch, records=records, timing=timing))
    stage = root/('.seal-'+uuid4().hex)
    stage.mkdir()
    child(coordinator, a, records, stage)
    exact(stage, [FREEZE])
    publish(stage, FREEZE)


def publish(stage, name):
    os.link(stage/name, stage.parent/name)
    (stage/name).unlink()


def denied_scoring(a, role):
    denied = [a.parent/b/source(0, 0)/'main.bin' for b in BENCHMARKS]
    denied.extend(shard_file(a.parent/b, 0) for b in BENCHMARKS)
    denied.append(a.parent/'score/report.json')
    if role == 'rescore':
        denied.append(a.out/'score/report.json')
    return denied


def signed_joint(a):
    root = a.out
    external_record(a.approval, a.approval_sha256)
    external_record(a.score_approval, a.score_approval_sha256)
    check(stat.S_IMODE((root/FREEZE).stat().st_mode) == 0o444, 'writable freeze')
    joint = read(root/FREEZE, a.freeze_pin)
    check(joint['launch'] == a.launch and joint['status'] == 'BLIND FREEZE'
          and joint['approval'] == a.approval_sha256 and joint['run_pin'] == a.run_pin
          and joint['counts'] == PLAN['budget'] and joint['run_id'] == a.run_id
          and tuple(joint['keys']) == KEYS, 'wrong frozen experiment')
    return joint


def scorer(a, records, role):
    root, out = a.out, a.out/role
    allow = [a.approval, a.score_approval, root/FREEZE, root/'run.json',
             *labels(a), *task_paths(a, records, False)]
    audit = confine(role, allow, out, denied_scoring(a, role))
    joint = signed_joint(a)
    check(read(root/'run.json', a.run_pin)['records'] == records, 'wrong scoring input')
    results = {}
    for b in BENCHMARKS:
        domains = joint['domains'][b]
        ys = [load_labels(label_file(a.parent/b, i), dom['labels'], dom['ids'])
              for i, dom in enumerate(domains)]
        cells = []
        for s, t, seed in CELLS:
            key = b+'/'+blind(s, t, seed)
            rec = records[key]
            path = unit(root, key, rec)
            diag = read(path/'receipt.json', rec['receipt'])['diag']
            arrays = predictions(path, rec['output'], diag, domains[t]['ids'])
            cells.append(metrics71.score_cell(ys[t], arrays, diag, s, t, seed))
        results[b] = cells
    report = save(out/'report.json', dict(freeze=a.freeze_pin, results=results))
    save(out/'receipt.json', dict(role=role, audit=audit, report=report, freeze=a.freeze_pin,
                                  approval=a.score_approval_sha256))


def compare(a, pins):
    reports = []
    for role in ROLES:
        path = a.out/role
        row = read(path/'receipt.json', pins[role])
        audit = row['audit']
        check(row['role'] == audit['role'] == role and audit['abi'] >= 1
              and audit['denied'] == [os.path.relpath(p, path) for p in denied_scoring(a, role)]
              and row['freeze'] == a.freeze_pin and row['approval'] == a.score_approval_sha256,
              'wrong scoring receipt')
        reports.append(checked_bytes(path/'report.json', row['report']))
    check(reports[0] == reports[1], 'independent reports differ')
    report = parse(reports[0])
    check(report['freeze'] == a.freeze_pin and canonical(report) == reports[0], 'wrong report')
    return digest(reports[0]), report['results']


def verify(a, pins, stage, durations):
    root = a.out
    allow = [root/FREEZE, root/'run.json', a.approval, a.score_approval,
             *(root/role/n for role in ROLES for n in ('report.json', 'receipt.json'))]
    audit = confine('verify', allow, stage, labels(a), anchor=root)
    joint = signed_joint(a)
    run = read(root/'run.json', a.run_pin)
    report, results = compare(a, pins)
    analysis, markdown, grid, detail = metrics71.finish(results, a.run_id)
    check(analysis['decision']['valid'] is True and run['launch'] == a.launch, 'invalid decision')
    artifacts = {}
    for name, data in zip(ARTIFACTS, (canonical(analysis), markdown.encode(), grid.encode(),
                                     detail.encode()), strict=True):
        with (stage/name).open('xb') as stream:
            stream.write(data)
        artifacts[name] = digest(data)
    save(stage/'summary.json', dict(version=PLAN['version'], run_id=a.run_id,
         approval=a.approval_sha256, scoring_approval=a.score_approval_sha256,
         launch=a.launch, run=a.run_pin, freeze=a.freeze_pin, report=report,
         receipts=pins, artifacts=artifacts, counts=joint['counts'], resources=joint['resources'],
         timing=dict(**joint['timing'], **durations), decision=analysis['decision'],
         resumed_attempts=sum(x['attempt'] for x in run['records'].values()),
         audit=audit, rescored=True))


def score_stage(a, child):
    root = a.out
    for role in ROLES:
        exact(root/role, ())
    signed_joint(a)
    records = read(root/'run.json', a.run_pin)['records']
    durations, pins = {}, {}
    started = perf_counter()
    child(coordinator, a, records, None)
    durations['replay_seconds'] = perf_counter()-started
    for role in ROLES:
        started = perf_counter()
        child(scorer, a, records, role)
        durations[role+'_seconds'] = perf_counter()-started
        exact(root/role, ('receipt.json', 'report.json'))
        pins[role] = sha(root/role/'receipt.json')
        print(role, 'exit 0', pins[role], flush=True)
    stage = root/'.verified'
    stage.mkdir()
    child(verify, a, pins, stage, durations)
    names = (*ARTIFACTS, 'summary.json')
    exact(stage, names)
    summary = read(stage/'summary.json')
    check(summary['rescored'] is True and all(sha(stage/n) == summary['artifacts'][n] for n in ARTIFACTS),
          'invalid publication')
    for name in names:
        publish(stage, name)
    stage.rmdir()
