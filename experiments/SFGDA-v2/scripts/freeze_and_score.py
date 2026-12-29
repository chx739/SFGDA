"""Validate all shifts together. Scoring and rescoring run in fresh restricted processes."""
import argparse
import encodings.utf_32_le
import itertools
from pathlib import Path

from common import (EXTRA, FAMILIES, MAIN, PLAN, ROOT, SHUFFLED, VARIANTS, denials,
                    external_record, grid, outputs, read, registrations, save, sha, unit,
                    validate_devices, verify_approval)
import numpy as np
from scipy.special import expit

from sfgda._arrays import graph_ids, read_npz
from sfgda.evaluation import read_binary_labels, report_bytes
from sfgda.isolation import restrict
from sfgda.predictions import check_predictions
from src.decisions import phase1_gate_report, phase2_confirm
from src.diagnostics import arm_audit, mean, metrics, oracle_ceiling, summarize
from src.p3_gate import response, select
from src.source_trainer import load_bundle, manifest


def check(condition, reason):
    if not condition:
        raise ValueError(reason)


def validate_source(root, s, seed, kind, plan, meta, receipts):
    folder = root/f'source_{s}_{seed}_{kind}'
    path = folder/'receipt.json'
    check(sha(path) == receipts[folder.name], "untrusted source receipt")
    record = read(path)
    dom = meta['domains'][s]
    source = root/'inputs'/f'{s}.json'
    count = 8 if len(FAMILIES[kind]) > 1 else 2
    device = 'cpu' if plan['gpu_index'] is None else f"cuda:{plan['gpu_index']}"
    epochs = 1 if plan['phase'] == 'synthetic' else 100
    check(record['source_pin'] == sha(source) and record['source_labels'] == dom['labels']
          and read(source) == dict(domain=dom, n=meta['n'], classes=meta['classes'])
          and record['classes'] == meta['classes'] and record['shard'] == dom['pin']
          and record['kind'] == kind and record['seed'] == seed and record['source'] == s
          and record['device'] == device and record['epochs'] == epochs and record['fits'] == count
          and set(record['pins']) == set(FAMILIES[kind])
          and record['audit'] == sha(folder/'audit.json'), "source provenance mismatch")
    audit = read(folder/'audit.json')
    log = audit['trajectories']
    check(audit['fits'] == len(log) == count and log[-1]['epochs'] == log[-2]['best']
          and all(t['epochs'] == epochs and 1 <= t['best'] <= epochs for t in log[:-1])
          and [t['stage'] for t in log] == ['oof']*(count-2) + ['selection', 'refit']
          and all(t['reused_validation'] is True and t['fold'] == i % 3 and
                  t['axis'] == ('num_nodes' if i < 3 else 'num_edges') for i, t in enumerate(log[:-2]))
          and audit['oof_rows'] == (2*len(dom['ids']) if count == 8 else 0), "wrong fit budget")
    checkpoint, heads = None, {}
    for mode in FAMILIES[kind]:
        package = folder/f'{mode}.pt'
        check(package.stat().st_size == record['sizes'][mode], "delivery size mismatch")
        _, bundle = load_bundle(package, record['pins'][mode])
        check(bundle['config'] == dict(kind=kind, mode=mode, seed=seed), "wrong package role")
        bundle['config']['mode'] = 'frozen'
        if mode != 'frozen':
            heads[mode] = bundle.pop('p3_head')
        if checkpoint is None:
            checkpoint = manifest(bundle)
        check(checkpoint == manifest(bundle), "shared checkpoint mismatch")
    return dict(receipt=record, audit=audit, checkpoint=checkpoint), heads


def vectors(folder, row, expected_ids, key, kind, mode):
    if mode == 'frozen':
        names = {'0'}
        if len(FAMILIES[kind]) > 1:
            names.update(('var', 'both'))
            if kind != 'plain':
                names.update(('inv', 'ext_only'))
        if kind == 'v2':
            names.update(('mean_only', 'copy4'))
    else:
        names = {'h', *(name for _, _, name in outputs(kind, mode))}
    data = read_npz(folder/'table.npz', row['table'], ('ids', 'unit', 'checkpoint', *names))
    check(np.array_equal(graph_ids(data['ids']), expected_ids)
          and data['unit'].shape == () and data['unit'].item() == key
          and data['checkpoint'].shape == () and data['checkpoint'].item() == row['checkpoint'],
          "blind table identity mismatch")
    for name in names:
        x = data[name]
        check(x.shape == (len(expected_ids),) and x.dtype == np.float64 and np.isfinite(x).all(),
              "invalid raw margin or response")
    return {k: data[k] for k in names}


def verify_cell(root, plan, meta, providers, receipts, s, t, seed, *, scoring=False, heads=None):
    """Recheck alignment and predictions both before release and inside each scorer."""
    target = meta['domains'][t]
    ids = target['ids']
    predictions, rows, files = {}, {}, []
    for kind, modes in FAMILIES.items():
        task = root/f'blind_{s}_{t}_{seed}_{kind}'
        provider = providers[f'{s}_{seed}_{kind}']
        shard = target['pin']
        key = unit(plan['id'], s, t, seed, kind)
        for mode in modes:
            folder = task/mode
            receipt = folder/'receipt.json'
            check(sha(receipt) == receipts[f'{task.name}/{mode}'], "changed adapter receipt")
            row = read(receipt)
            files.extend([receipt, folder/'table.npz'])
            expected = {name for _, _, name in outputs(kind, mode)}
            if not scoring:
                check({p.name for p in folder.iterdir()} ==
                      {'receipt.json', 'table.npz', *(f'{v}.npz' for v in expected)},
                      "unexpected blind files")
            check(row['config'] == dict(kind=kind, mode=mode, seed=seed)
                  and row['model'] == provider['receipt']['pins'][mode]
                  and row['shard'] == shard and row['checkpoint'] == provider['checkpoint']
                  and set(row['results']) == expected and row['audit']['abi'] >= 1
                  and row['audit']['denied'] == list(map(str, denials(root, s, t, seed, kind, mode))),
                  "incomplete denial evidence or wrong model/shard")
            data = vectors(folder, row, ids, key, kind, mode)
            if mode == 'frozen':
                frozen = data
                shard = row['table']
                if kind == 'v2':
                    primary = frozen
            else:
                if not scoring:
                    head = heads[f'{s}_{seed}_{kind}'][mode]
                    check(np.array_equal(data['h'], response(frozen, head)), "unbound response head")
                if kind == 'v2' and mode == 'full':
                    h = data['h']
            for v, shuffle, name in outputs(kind, mode):
                info = row['results'][name]
                tag = unit(plan['id'], s, t, seed, name)
                check(info['unit'] == tag, "prediction identity mismatch")
                path = folder/f'{name}.npz'
                files.append(path)
                prob = check_predictions(path, sha256=info['pin'], unit=tag, expected_ids=ids)
                if mode == 'frozen':
                    check(info['arm'] == modes[mode][v], "wrong fixed arm")
                    raw = data[info['arm']]
                else:
                    raw = data[name]
                    choice = select(frozen, data['h'], v, ids=ids, shuffle_seed=shuffle)
                    check(info['arm'] == choice.arm and info['reasons'] == choice.reasons
                          and info['bounds'] == {k: list(b) for k, b in choice.bounds.items()}
                          and np.array_equal(raw, choice.margin), "selector mismatch")
                check(np.array_equal(prob, expit(raw)), "margin and probability disagree")
                predictions.setdefault(v, []).append(raw)
            rows[f'{task.name}/{mode}'] = dict(seconds=row['seconds'], peak_gpu_bytes=row['peak_gpu_bytes'])
    check(set(predictions) == set(VARIANTS + EXTRA)
          and all(len(v) == (5 if k == SHUFFLED else 1) for k, v in predictions.items()),
          "incomplete variant coverage")
    return files, rows, predictions, primary, h


def verify_shift(root, plan, reg, receipts):
    meta = read(root/'inputs'/'roster.json')
    domains = meta['domains']
    ids = graph_ids([i for d in domains for i in d['ids']], meta['n'])
    check(len(ids) == meta['n'] and meta['classes'] == reg['classes']
          and len(domains) == (2 if plan['phase'] == 'synthetic' else 4), "invalid domain cover")
    for i, dom in enumerate(domains):
        check(sha(root/'inputs'/f'{i}.npz') == dom['pin'], "changed graph shard")
    providers, costs, files, heads = {}, {}, [], {}
    for s, seed, kind in itertools.product(sorted({s for s, _ in plan['pairs']}), plan['seeds'], FAMILIES):
        key = f'{s}_{seed}_{kind}'
        providers[key], heads[key] = validate_source(root, s, seed, kind, plan, meta, receipts)
    for (s, t), seed in itertools.product(plan['pairs'], plan['seeds']):
        paths, times, *_ = verify_cell(root, plan, meta, providers, receipts, s, t, seed, heads=heads)
        files.extend(paths)
        costs.update(times)
    check(set(receipts) == {*(f'source_{k}' for k in providers), *costs}, "extra receipts")
    fits = {kind: sum(p['receipt']['fits'] for p in providers.values()
                      if p['receipt']['kind'] == kind) for kind in FAMILIES}
    return dict(plan=plan, roster=meta, providers=providers, costs=costs,
                fits=fits, total_fits=sum(fits.values())), files


def verify_release(root, record, run_pin, approval_file):
    """No target scoring label files are opened anywhere in this verification."""
    phase, indices = record['phase'], record['gpu_indices']
    if phase == 'synthetic':
        check(not approval_file and record['approval'] is None, "fixture mixed with formal inputs")
        if indices != [None]:
            validate_devices(indices)
    else:
        check(approval_file and sha(approval_file) == record['approval'], "missing approval")
        verify_approval(external_record(approval_file), record['run_id'], phase, root,
                        indices, record['workers'])
    tasks = {f"{r['dataset']}_{shift}": (r, shift, indices[i % len(indices)])
             for r in registrations(phase) for i, shift in enumerate(r['shifts'])}
    check(set(record['shifts']) == set(tasks), "incomplete joint freeze cohort")
    shifts, files = {}, []
    for name, (reg, shift, gpu) in tasks.items():
        folder, pins = root/name, record['shifts'][name]
        plan = grid(record['run_id'], phase, reg['dataset'], shift, record['approval'],
                    sha(folder/'inputs'/'roster.json'), gpu)
        check(sha(folder/'grid.json') == pins['grid'] and report_bytes(read(folder/'grid.json')) == report_bytes(plan),
              "grid or roster changed")
        shifts[name], paths = verify_shift(folder, plan, reg, pins['receipts'])
        files.extend(paths)
    return dict(status='BLIND FREEZE', run_pin=run_pin, shifts=shifts), files


def score_shift(root, member, receipts):
    meta, plan = member['roster'], member['plan']
    cells = []
    for (s, t), seed in itertools.product(plan['pairs'], plan['seeds']):
        _, _, preds, m, h = verify_cell(root, plan, meta, member['providers'], receipts,
                                        s, t, seed, scoring=True)
        dom = meta['domains'][t]
        labels = root/'inputs'/f'{t}.txt'
        check(sha(labels) == dom['labels'], "target label digest mismatch")
        y = read_binary_labels(labels, dom['ids'], n_graphs=meta['n'], classes=meta['classes'])
        table = {}
        for v, values in preds.items():
            scores = [metrics(y, raw) for raw in values]
            table[v] = {k: mean(score[k] for score in scores) for k in scores[0]}
            if v == SHUFFLED:
                individual = dict(zip(map(str, PLAN['architecture_and_hyperparams']['shuffle_seeds']),
                                      scores, strict=True))
        diagnostics = arm_audit(y, m, h, dom['ids'])
        if plan['phase'] != 'phase2':
            diagnostics['dev_oracle_ceiling'] = {v: oracle_ceiling(y, preds[v][0])
                                                  for v in ('ref_plain_gin', 'v2_frozen_full')}
        cells.append(dict(source=s, target=t, seed=seed, metrics=table, shuffled=individual,
                          diagnostics=diagnostics))
    return summarize(cells, plan, VARIANTS + EXTRA, MAIN)


def score(root, joint, files, record, role):
    out = root/role
    out.mkdir()
    for name, member in joint['shifts'].items():
        files.extend(root/name/'inputs'/f'{t}.txt' for t in sorted({t for _, t in member['plan']['pairs']}))
    restrict(read_files=files, write_dirs=[out],
             denied_files=[root/name/'inputs'/'0.npz' for name in joint['shifts']])
    reports = {name: score_shift(root/name, member, record['shifts'][name]['receipts'])
               for name, member in joint['shifts'].items()}
    report = dict(results=reports, run_pin=joint['run_pin'])
    if record['phase'] == 'phase1':
        # Preview the numerical tests only. A release requires the verifier.
        preview = phase1_gate_report(reports, PLAN, rescored=False, integrity=True, authorized=False)
        report['numeric'] = {k: v for k, v in preview.items() if k not in ('decision', 'passed')}
    elif record['phase'] == 'phase2':
        report['confirm'] = phase2_confirm(reports, PLAN)
    with (out/'report.json').open('xb') as stream:
        stream.write(report_bytes(report))


def verify_reports(root, record, pin, joint):
    a, b = (root/name/'report.json' for name in ('score', 'rescore'))
    check(a.read_bytes() == b.read_bytes(), "rescore byte mismatch")
    reports = read(a)
    check(reports['run_pin'] == joint['run_pin'] and set(reports['results']) == set(joint['shifts']),
          "report provenance mismatch")
    phase = record['phase']
    summary = dict(phase=phase, freeze=pin, rescored=True, report=sha(a),
                   fits=sum(m['total_fits'] for m in joint['shifts'].values()),
                   results={name: {k: row[k] for k in ('metrics', 'mechanisms', 'main_minus_control_points')}
                            for name, row in reports['results'].items()})
    if phase == 'phase1':
        summary['phase1_gate_report'] = phase1_gate_report(
            reports['results'], PLAN, rescored=True, integrity=True, authorized=bool(record['approval']))
    elif phase == 'phase2':
        summary['phase2_confirm'] = phase2_confirm(reports['results'], PLAN)
    else:
        summary['phase1_gate_report'] = dict(passed=False, synthetic=True, decision='HOLD')
    save(root/'summary.json', summary)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('root', type=Path)
    p.add_argument('role', choices=('freeze', 'score', 'rescore', 'verify'))
    p.add_argument('--run-pin', required=True)
    p.add_argument('--joint-pin')
    p.add_argument('--approval-file', type=Path)
    a = p.parse_args()
    root = a.root.resolve()
    check(not root.is_relative_to(ROOT) and not (root/'HOLD.json').exists(), "blocked run")
    check(sha(root/'run.json') == a.run_pin, "run receipt changed")
    record = read(root/'run.json')
    frozen = root/'BLIND FREEZE.json'
    if a.role != 'freeze':
        check(a.joint_pin and sha(frozen) == a.joint_pin, "missing joint release")
    joint, files = verify_release(root, record, a.run_pin, a.approval_file)
    if a.role == 'freeze':
        save(frozen, joint)
        return
    check(sha(frozen) == a.joint_pin and report_bytes(read(frozen)) == report_bytes(joint), "joint identity changed")
    if a.role == 'verify':
        verify_reports(root, record, a.joint_pin, joint)
    else:
        score(root, joint, files, record, a.role)


if __name__ == '__main__':
    main()
