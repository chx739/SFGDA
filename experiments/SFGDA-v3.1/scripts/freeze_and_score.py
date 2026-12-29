"""Label-blind joint verification, independently authorized scoring and fresh rescore."""
import argparse
import os
import stat
import subprocess
import sys

from common import (CELLS, EVALS, FREEZE, ID, INDEX, INDEX_SHA, PLAN, SOURCES, arguments,
                    authorize, blind, canonical, check, confine, denials, digest, external_record,
                    indices, is_pin, label_file, load_labels, parse, read, save, sha, shard_file, source)
from prepare_shards import fixture_pins, overlap, prep_denied
import numpy as np

from sfgda._arrays import checked_bytes, graph_ids, read_npz
from sfgda.domain import load_domain
from src.decisions import BUDGET, aggregate, complete_metrics, decide, group_means, hypothesis_tables
from src.diagnostics import diagnostic_summary, markdown, score_counts
from src.specrff_adapt import FROZEN, LINEAR, MAIN, MODELS, grid_name, load_package, variants

FIELDS = ('ids', 'names', 'scores', 'task', 'benchmark', 'checkpoint')


def inventory(folder):
    yield folder/'inputs', ['receipt.json', 'roster.json', 'resource.json', 'shards', 'labels']
    for group in ('labels', 'shards'):
        yield folder/'inputs'/group, [f'{i}.npz' for i in range(4)]
    for args in SOURCES:
        yield folder/source(*args), ['receipt.json', 'resource.json', 'model.bin']
    for args in EVALS:
        yield folder/blind(*args), ['receipt.json', 'resource.json', 'pred.npz', 'diagnostics.json']


def exact(folder, names):
    check(not folder.is_symlink() and {p.name for p in folder.iterdir()} == set(names),
          f'missing or extra files in {folder}')


def evidence(audit, role, out, files, dirs=()):
    check(audit['role'] == role and type(audit['abi']) is int and audit['abi'] >= 1
          and audit['denied'] == [os.path.relpath(p, out) for p in (*files, *dirs)]
          and audit['truncate_protected'] is True and audit['seccomp'] is (audit['abi'] < 3),
          f'invalid isolation evidence for {role}')


def roster(folder, reg, prepared, raw, synthetic, split_pins):
    out = folder/'inputs'
    prep = read(out/'receipt.json', prepared['receipts'][folder.name])
    evidence(prep['audit'], 'preparer', out, prep_denied(raw, synthetic),
             (folder.parent/'score', folder.parent/'rescore'))
    meta = read(out/'roster.json', prep['roster'])
    domains, n = meta['domains'], meta['n']
    check(meta['reg'] == reg and len(domains) == 4 and meta['raw'] == prepared['raw'][reg['name']],
          'roster identity mismatch')
    check(len(graph_ids([x for d in domains for x in d['ids']], n)) == n, 'incomplete split')
    for i, path in enumerate(indices(raw, reg, synthetic)):
        dom = domains[i]
        graphs = load_domain(shard_file(folder, i), sha256=dom['shard'])
        check([g.gid for g in graphs] == dom['ids'] == sorted(dom['ids'])
              and dom['index'] == split_pins[path.name] and is_pin(dom['labels']), 'invalid split pins')
    return meta


def providers(folder, receipts, meta):
    packages, scales = {}, {}
    for s, seed, model in SOURCES:
        task = source(s, seed, model)
        out = folder/task
        row = read(out/'receipt.json', receipts[task])
        dom = meta['domains'][s]
        evidence(row['audit'], 'source_provider', out, *denials(folder, s, seed, model))
        diag = row['convergence']
        check(row['task'] == task and row['shard'] == dom['shard'] and row['labels'] == dom['labels']
              and row['n'] == len(dom['ids']) and row['fits'] == 1 and row['retries'] == 0
              and 0 <= diag['grad_inf'] <= 1e-10 and 0 <= diag['max_block_residual'] <= 1e-6
              and 0 <= diag['updates'] == len(diag['halvings']) <= 100 and diag['objective'] >= 0
              and all(type(j) is int and 0 <= j <= 30 for j in diag['halvings']), 'invalid provider')
        pkg = load_package(out/'model.bin', row['model'])
        enc = pkg['target_encoder_spec' if model == LINEAR else 'encoder_spec']
        p = len(pkg['primal_w'])
        check(pkg['model_id'] == model and pkg['config']['seed'] == seed
              and pkg['input_spec']['kind'] == meta['reg']['kind'] and p+1 == row['active_parameters']
              and diag['branch'] == ('primal' if p <= row['n'] else 'woodbury')
              and scales.setdefault((s, seed), enc['scales']) == enc['scales'], 'wrong package')
        packages[task] = row['model'], pkg['sha256_manifest']
    return packages


def transport(out, row, ids, inner, roster):
    data = read_npz(out/'pred.npz', row['prediction'], FIELDS)
    scores = data['scores']
    check(data['ids'].dtype == np.int64 and np.array_equal(data['ids'], ids)
          and data['task'].shape == data['benchmark'].shape == data['checkpoint'].shape == ()
          and data['task'].item() == out.name and data['benchmark'].item() == out.parent.name
          and data['checkpoint'].item() == inner and data['names'].tolist() == list(roster)
          and row['rows'] == len(roster) and scores.shape == (len(roster), len(ids))
          and scores.dtype == np.float64 and np.isfinite(scores).all(), 'wrong prediction identity')
    seen = {}
    for i, key in enumerate(roster.values()):
        check(scores[i].tobytes() == scores[seen.setdefault(key, i)].tobytes(), 'alias mismatch')
    diag = read(out/'diagnostics.json', row['diagnostics'])
    check(set(diag) == {'mechanism'} | {grid_name(k) for k in roster.values() if k != FROZEN},
          'missing diffusion evidence')
    for key in set(roster.values())-{FROZEN}:
        item = diag[grid_name(key)]
        check(0 <= item['residual'] <= 1e-12 and type(item['iterations']) is int
              and 0 <= item['iterations'] <= 500 and 0 <= item['gamma'] <= 4, 'failed PPR')
        if key[-1].startswith('ray_'):
            check(0 <= item['rho'] <= 2 and item['gamma'] <= 3, 'invalid Rayleigh')
        else:
            check(item['rho'] is None and item['gamma'] == float(key[-1]), 'fixed gamma changed')


def freeze(a, audit, split_pins):
    root = a.out
    data = read(root/'run.json', a.run_pin)
    # Initial seal uses the launcher's in-memory digest. Replay uses the approved seal.
    prepared_sha256 = (read(root/FREEZE, a.joint_pin).get('prepared_sha256')
                       if a.joint_pin else a.prepared_sha256)
    check(is_pin(prepared_sha256) and data.get('prepared_sha256') == prepared_sha256,
          'preparation digest mismatch')
    prepared = read(root/'prepared.json', prepared_sha256)
    resources = read(root/'resources.json', data['resources'])
    check(canonical(prepared['identity']) == canonical(a.identity) and prepared['raw'] == a.pins
          and all(canonical(data[k]) == canonical(v) for k, v in a.identity.items())
          and data['physical'] == prepared['physical'] and set(data['receipts']) == set(a.regs)
          == set(prepared['receipts']) == set(resources) == set(prepared['assignments']), 'stale run')
    counts = dict(fits=0, logical_rows=0, grid=0)
    shifts = {}
    best = a.identity['dev_best']
    for i, (b, reg) in enumerate(a.regs.items()):
        folder = root/b
        receipts = data['receipts'][b]
        gpu = a.gpus[i % len(a.gpus)]
        check(gpu == prepared['assignments'][b] and set(resources[b]) == set(receipts) | {'inputs'}
              and set(receipts) == {source(*x) for x in SOURCES} | {blind(*x) for x in EVALS},
              'wrong worker roster')
        for task, pin in resources[b].items():
            r = read(folder/task/'resource.json', pin)
            check(r['gpu'] == prepared['physical'].get(str(gpu)) and r['seconds'] >= 0
                  and r['peak_rss_kib'] > 0, 'missing resource receipt')
        meta = roster(folder, reg, prepared, a.raw, a.synthetic, split_pins)
        packages = providers(folder, receipts, meta)
        counts['fits'] += len(packages)
        evaluations = {}
        for s, t, seed, model in EVALS:
            task = blind(s, t, seed, model)
            out = folder/task
            row = read(out/'receipt.json', receipts[task])
            dom = meta['domains'][t]
            outer, inner = packages[source(s, seed, model)]
            evidence(row['audit'], 'blind_adapter', out, *denials(folder, s, seed, model, t))
            check(row['task'] == task and row['model'] == outer and row['shard'] == dom['shard']
                  and row['retries'] == 0, 'blind task binding failed')
            names = variants(model, a.phase, best)
            transport(out, row, dom['ids'], inner, names)
            evaluations[task] = {k: row[k] for k in ('prediction', 'diagnostics')}
            counts['logical_rows'] += len(names)
            if a.phase == 1 and model == MAIN:
                counts['grid'] += len(names)
        shifts[b] = dict(roster=meta, evaluations=evaluations)
    for b, reg in a.regs.items():
        other = reg['name']+'_edge'
        if reg['shift'] == 'node' and other in shifts:
            left, right = shifts[b]['roster'], shifts[other]['roster']
            matrix = overlap([d['ids'] for d in left['domains']], [d['ids'] for d in right['domains']])
            check(matrix == left['overlap'] == right['overlap'], 'overlap mismatch')
    check(counts == BUDGET[a.phase], 'incomplete coverage')
    parity = {b: [d['index'] for d in m['roster']['domains']] for b, m in shifts.items()}
    return dict(**ID, status='BLIND FREEZE', run_id=a.run_id, run_pin=a.run_pin, phase=a.phase,
                prepared_sha256=prepared_sha256,
                synthetic=a.synthetic, dev_best=best, counts=counts, shifts=shifts, audit=audit,
                split_sha256=parity, v3_parity=a.phase == 1 and not a.synthetic)


def coordinator(a, labels):
    root = a.out
    if a.synthetic:
        a.pins, split_pins = fixture_pins(a.raw, a.regs)
    else:
        split_pins = read(INDEX, INDEX_SHA)
    stage = root/'.seal'
    reads = [root/f for f in ('run.json', 'prepared.json', 'resources.json')]
    if a.joint_pin:
        reads.append(root/FREEZE)
        check(stat.S_IMODE((root/FREEZE).stat().st_mode) == 0o444, 'writable freeze')
    else:
        stage.mkdir()
    for b in a.regs:
        folder = root/b
        exact(folder, ['inputs', *(source(*x) for x in SOURCES), *(blind(*x) for x in EVALS)])
        for path, names in inventory(folder):
            exact(path, names)
            if path.name != 'labels':
                reads.extend(path/n for n in names if n not in ('labels', 'shards'))
    audit = confine('coordinator', reads, None if a.joint_pin else stage, labels,
                    (root/'score', root/'rescore'), anchor=root)
    joint = freeze(a, audit, split_pins)
    if a.joint_pin:
        check(checked_bytes(root/FREEZE, a.joint_pin) == canonical(joint), 'joint freeze changed')
    else:
        save(stage/FREEZE, joint)
        (stage/FREEZE).chmod(0o444)


def scoring_denied(root, regs, role):
    files = [root/b/source(0, 0, MAIN)/'model.bin' for b in regs]
    files += [shard_file(root/b, 0) for b in regs]
    if role == 'rescore':
        files.append(root/'score/report.json')
    return files


def scorer(a, labels):
    # A separate label-blind process replays every check before either label grant.
    subprocess.run([sys.executable, '-B', __file__, 'freeze', *sys.argv[2:]], check=True)
    root, out = a.out, a.out/a.role
    reads = [root/FREEZE, root/'run.json', *labels]
    if not a.synthetic:
        reads += [a.approval, a.score_approval]
    reads += [root/b/blind(*task)/filename for b in a.regs for task in EVALS
              for filename in ('pred.npz', 'diagnostics.json')]
    audit = confine('independent_scorer', reads, out, scoring_denied(root, a.regs, a.role))
    joint = read(root/FREEZE, a.joint_pin)
    check(joint['run_pin'] == sha(root/'run.json') == a.run_pin, 'stale run')
    report = {}
    for b, member in joint['shifts'].items():
        folder = root/b
        check(sha(root/FREEZE) == a.joint_pin, 'freeze changed')
        if not a.synthetic:
            external_record(a.approval, a.approval_sha256)
            external_record(a.score_approval, a.score_approval_sha256)
        domains = member['roster']['domains']
        ys = [load_labels(label_file(folder, i), dom['labels'], dom['ids'])
              for i, dom in enumerate(domains)]
        cells = []
        for s, t, seed in CELLS:
            y, counts = ys[t], {}
            for model in MODELS:
                task = blind(s, t, seed, model)
                pins = member['evaluations'][task]
                arrays = read_npz(folder/task/'pred.npz', pins['prediction'], FIELDS)
                check(np.array_equal(arrays['ids'], domains[t]['ids']), 'misaligned prediction')
                counts.update(score_counts(y, arrays))
                if model == MAIN:
                    mechanism = read(folder/task/'diagnostics.json', pins['diagnostics'])['mechanism']
            cells.append(dict(cell=[s, t, seed], n=len(y), positive=int(y.sum()),
                              counts=counts, mechanism=mechanism))
        report[b] = cells
    pin = save(out/'report.json', dict(**ID, results=report, freeze=a.joint_pin,
               counts_order=['correct', 'wins2', 'zero_ties', 'predicted_positive']))
    save(out/'receipt.json', dict(role=a.role, freeze=a.joint_pin, report=pin, audit=audit,
                                  approval=a.score_approval_sha256))


def verify(a, labels):
    root, out = a.out, a.out/'.verified'
    # Only this process observes both successful exits. Never accept earlier receipts.
    roles = ('score', 'rescore')
    for role in roles:
        exact(root/role, [])
    out.mkdir()
    pins = {}
    for role in roles:
        subprocess.run([sys.executable, '-B', __file__, role, *sys.argv[2:]], check=True)
        exact(root/role, ['report.json', 'receipt.json'])
        pins[role] = sha(root/role/'receipt.json')
    reads = [root/FREEZE, root/'run.json', root/'resources.json',
             *(root/r/f for r in roles for f in ('report.json', 'receipt.json'))]
    reads += [root/b/k/'resource.json' for b in a.regs
              for k in ('inputs', *(source(*x) for x in SOURCES), *(blind(*x) for x in EVALS))]
    audit = confine('coordinator', reads, out, labels)
    joint = read(root/FREEZE, a.joint_pin)
    run = read(root/'run.json', a.run_pin)
    check(joint['run_pin'] == a.run_pin and joint['phase'] == a.phase
          and joint['synthetic'] is a.synthetic and joint['run_id'] == a.run_id, 'stale freeze')
    reports = []
    for role, pin in pins.items():
        folder = root/role
        receipt = read(folder/'receipt.json', pin)
        evidence(receipt['audit'], 'independent_scorer', folder, scoring_denied(root, a.regs, role))
        check(receipt['role'] == role and receipt['freeze'] == a.joint_pin
              and receipt['approval'] == a.score_approval_sha256, 'wrong scoring approval')
        reports.append(checked_bytes(folder/'report.json', receipt['report']))
    check(reports[0] == reports[1], 'fresh rescore byte mismatch')
    report = parse(reports[0])
    check(report['freeze'] == a.joint_pin and set(report['results']) == set(a.regs)
          and canonical(report) == reports[0], 'report changed')
    results = {b: aggregate(cells, a.phase, joint['dev_best']) for b, cells in report['results'].items()}
    complete = complete_metrics(results, a.phase, joint['dev_best'])
    proof = dict(approved=not a.synthetic and is_pin(a.score_approval_sha256), roster_verified=True,
                 authenticated=True, numerically_clean=True, no_retries=True,
                 joint_complete=joint['status'] == 'BLIND FREEZE', fresh_success=True,
                 byte_identical=True, rescored=complete)
    decision = decide(results, phase=a.phase, synthetic=a.synthetic, counts=joint['counts'],
                      evidence=proof, dev_best=joint['dev_best'])
    hypotheses = hypothesis_tables(results)
    diagnostics = {b: diagnostic_summary(cells) for b, cells in report['results'].items()}
    means = group_means(results, a.phase)
    pin = save(out/'analysis.json', dict(benchmarks=results, hypotheses=hypotheses, group_means=means,
                                         mechanisms=diagnostics, exact_numbers='numerator/denominator'))
    resources = read(root/'resources.json', run['resources'])
    costs = [read(root/b/k/'resource.json', p) for b, rows in resources.items() for k, p in rows.items()]
    profile = dict(peak_worker_rss_kib=max(x['peak_rss_kib'] for x in costs),
                   worker_seconds=sum(x['seconds'] for x in costs))
    with (out/'report.md').open('xb') as f:
        f.write(markdown(results, decision, joint, PLAN, hypotheses, means, profile).encode('utf-8'))
    save(out/'summary.json', dict(**ID, run_id=a.run_id, phase=a.phase, synthetic=a.synthetic,
         freeze=a.joint_pin, report=digest(reports[0]), rescored=complete, evidence=proof,
         analysis=pin, counts=joint['counts'], decision=decision, audit=audit,
         scoring_approval=a.score_approval_sha256, resources=sha(root/'resources.json'), **profile))


def main():
    p = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    p.add_argument('role', choices=('freeze', 'score', 'rescore', 'verify'))
    p.add_argument('--run-pin', required=True)
    p.add_argument('--joint-pin')
    p.add_argument('--prepared-sha256')
    arguments(p)
    a = p.parse_args()
    initial = a.role == 'freeze' and a.joint_pin is None
    check(is_pin(a.run_pin) and (is_pin(a.prepared_sha256) if initial else
          is_pin(a.joint_pin) and a.prepared_sha256 is None), 'missing or unexpected pins')
    authorize(a, a.joint_pin, a.run_pin)
    check(not (a.out/'HOLD.json').exists(), 'run blocked')
    labels = [label_file(a.out/b, i) for b in a.regs for i in range(4)]
    if a.role == 'freeze':
        coordinator(a, labels)
    elif a.role == 'verify':
        verify(a, labels)
    else:
        scorer(a, labels)


if __name__ == '__main__':
    main()
