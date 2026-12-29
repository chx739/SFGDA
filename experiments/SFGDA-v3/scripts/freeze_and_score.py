"""Joint label-blind barrier, independent scorers, then byte-verified decisions."""
import argparse
from pathlib import Path
import re
import sys
import tempfile

from common import (CELLS, FREEZE, ID, INDEX, RAW, ROOT, blind, canonical, check, confine,
                    denies, device_args, devices, digest, evals, external_record, indices,
                    parse, raw_dirs, read, registrations, run, save, sha,
                    snapshot, source, sources, unit, verify_approval)
from prepare_shards import fixture_pins, preparation_denials, synthetic_inputs
import numpy as np
import torch

from sfgda._arrays import checked_bytes, graph_ids, read_npz
from sfgda.domain import load_domain
from src.decisions import aggregate, decide, hypothesis_tables
from src.diagnostics import comparison_table, diagnostic_cell, fallback_counts, score_counts
from src.model import SHARED, DUAL, LAST, JK
from src.source_trainer import load_bundle, median_epoch
from src.specshift_adapt import adapt, variants

FIELDS = ('ids', 'unit', 'checkpoint', 'raw', 'names', 'ranks', 'index', 'slopes',
          'offsets', 'shifts', 'ties', 'bits')


def inventory(root, phase):
    yield root/'inputs', ['receipt.json', 'roster.json', *(f'{i}.{ext}' for i in range(4)
                                                        for ext in ('npz', 'txt'))]
    for args in sources(phase):
        yield root/source(*args), ['receipt.json', 'source_diagnostics.json', 'frozen.pt']
    for args in evals(phase):
        yield root/blind(*args), ['receipt.json', 'pred.npz', 'diagnostics.json']


def exact(folder, names):
    check(not folder.is_symlink() and {p.name for p in folder.iterdir()} == set(names),
          f'missing or extra files in {folder}')


def evidence(audit, role, paths):
    check(audit['role'] == role and type(audit['abi']) is int and audit['abi'] >= 1
          and audit['denied'] == list(map(str, paths)) and audit['truncate_protected'] is True
          and audit['seccomp'] is (audit['abi'] < 3), f'invalid {role} evidence')


def roster(folder, reg, receipts, record, raw, split_pins):
    name, shift, _, _ = reg
    inputs = folder/'inputs'
    prep = read(inputs/'receipt.json', receipts['inputs'])
    synthetic = record['synthetic']
    evidence(prep['audit'], 'prepare_shards', preparation_denials(raw, synthetic))
    meta = read(inputs/'roster.json', prep['roster'])
    domains, n = meta['domains'], meta['n']
    check(canonical(meta['reg']) == canonical(reg) and len(domains) == 4
          and meta['raw'] == record['raw'][name], 'roster identity mismatch')
    flat = graph_ids([gid for d in domains for gid in d['ids']], n)
    check(len(flat) == n, 'incomplete coverage')
    for i, path in enumerate(indices(raw, name, shift, synthetic)):
        dom = domains[i]
        graphs = load_domain(inputs/f'{i}.npz', sha256=dom['shard'])
        check([g.gid for g in graphs] == dom['ids'] and dom['index'] == split_pins[path.name]
              and re.fullmatch('[a-f0-9]{64}', dom['labels']), 'invalid ordered roster')
    return meta


def providers(folder, record, receipts, meta, physical, blocked, options):
    packages, fits = {}, 0
    for s, seed, kind in sources(record['phase']):
        key = source(s, seed, kind)
        path = folder/key
        row = read(path/'receipt.json', receipts[key])
        dom = meta['domains'][s]
        evidence(row['audit'], 'train_source', [*blocked, *denies(folder, s, seed, kind)])
        check(canonical([row[k] for k in ('source', 'seed', 'kind', 'gpu', 'shard', 'labels')])
              == canonical([s, seed, kind, physical, dom['shard'], dom['labels']]),
              'wrong source provenance')
        diag = read(path/'source_diagnostics.json', row['diagnostics'])
        expected = {SHARED: 6, LAST: 2, JK: 2, DUAL: 12}[kind]
        check(diag['fits'] == expected and diag['selection_epochs'] == record['epochs']
              and len(diag['branches']) == (2 if kind == DUAL else 1), 'wrong fit budget')
        for branch in diag['branches']:
            choices = branch['selected']
            check(len(choices) == (1 if kind in (LAST, JK) else 5)
                  and branch['refit_epochs'] == median_epoch(c['epoch'] for c in choices)
                  and sum(c['oof_n'] for c in choices) == (0 if kind in (LAST, JK) else len(dom['ids']))
                  and all(c['train_n']+c['val_n']+c['oof_n'] == len(dom['ids'])
                          and 1 <= c['epoch'] <= record['epochs'] for c in choices),
                  'incomplete source selection')
        model, bundle = load_bundle(path/'frozen.pt', row['model'], **options)
        check(bundle['config'] == dict(kind=kind, seed=seed)
              and bundle['input_spec']['kind'] == meta['reg'][3]
              and sum(p.numel() for p in model.parameters()) == diag['active_parameters'],
              'delivery role or capacity')
        packages[key] = row['model'], bundle['sha256_manifest'], bundle.get('calibration_descriptor')
        fits += expected
    return packages, fits


def transport(folder, row, ids, key, checkpoint, kind, descriptor, options):
    arrays = read_npz(folder/'pred.npz', row['prediction'], FIELDS)
    diag = read(folder/'diagnostics.json', row['diagnostics'])
    check(arrays['ids'].dtype == np.int64 and np.array_equal(arrays['ids'], ids)
          and arrays['unit'].shape == arrays['checkpoint'].shape == ()
          and arrays['unit'].item() == key and arrays['checkpoint'].item() == checkpoint
          and arrays['names'].tolist() == list(variants(kind, **options))
          and len(arrays['raw']) == len(ids), 'wrong prediction identity')
    ttbn = arrays['ranks'][1] if kind == LAST and options['phase'] == 1 else None
    expected, audit = adapt(arrays['raw'], kind, descriptor, ttbn=ttbn, **options)
    check(canonical(audit) == canonical(diag)
          and all(arrays[k].dtype == v.dtype and np.array_equal(arrays[k], v)
                  for k, v in expected.items()), 'frozen rule mismatch')


def freeze(root, record, run_pin, raw, regs, split_pins, audit, options):
    phase, gpu = record['phase'], record['gpu_indices']
    blocked = raw_dirs(raw, regs)
    check(set(record['receipts']) == set(regs) == set(record['assignments']), 'joint cohort mismatch')
    counts = dict(benchmarks=len(regs), cells=len(regs)*len(CELLS), fits=0, models=0,
                  predictions=0, grid=0)
    shifts = {}
    for i, (name, reg) in enumerate(regs.items()):
        folder = root/name
        receipts = record['receipts'][name]
        g = gpu[i % len(gpu)]
        physical = record['physical'][str(g)]
        check(canonical(g) == canonical(record['assignments'][name]) and
              (physical is None if g is None else physical['index'] == g and physical['pci']
               and physical['uuid'] and physical['memory'] > 0), 'wrong device')
        expected = {p.name for p, files in inventory(folder, phase)}
        check(set(receipts) == expected, 'missing or extra tasks')
        exact(folder, expected)
        for path, files in inventory(folder, phase):
            exact(path, files)
        meta = roster(folder, reg, receipts, record, raw, split_pins)
        packages, fits = providers(folder, record, receipts, meta, physical, blocked, options)
        counts['models'] += len(packages)
        counts['fits'] += fits
        evaluations = {}
        for s, t, seed, kind in evals(phase):
            task = blind(s, t, seed, kind)
            row = read(folder/task/'receipt.json', receipts[task])
            key = unit(record['run_id'], name, s, t, seed, kind)
            target = meta['domains'][t]
            pin, checkpoint, descriptor = packages[source(s, seed, kind)]
            evidence(row['audit'], 'adapt_target', [*blocked, *denies(folder, s, seed, kind, t)])
            check(row['unit'] == key and row['model'] == pin and row['shard'] == target['shard']
                  and canonical(row['gpu']) == canonical(physical), 'blind binding mismatch')
            transport(folder/task, row, target['ids'], key, checkpoint, kind, descriptor, options)
            evaluations[task] = {k: row[k] for k in ('prediction', 'diagnostics')}
            counts['predictions'] += 1
            if kind == SHARED and phase == 1:
                counts['grid'] += 147
        shifts[name] = dict(roster=meta, evaluations=evaluations)
    expected = ((6, 360, 2640, 480, 1440, 52920) if phase == 1 else (5, 300, 1000, 300, 900, 0))
    check(tuple(counts.values()) == expected, 'incomplete R3 phase')
    return dict(**ID, **options, status='BLIND FREEZE', run_id=record['run_id'], run_pin=run_pin,
                synthetic=record['synthetic'], counts=counts, shifts=shifts, audit=audit)


def scoring_denials(root, role, blocked, regs):
    paths = blocked + [root/b/'inputs/0.npz' for b in regs]
    paths += [root/b/source(0, 0, SHARED)/'frozen.pt' for b in regs]
    if role == 'rescore':
        paths += [root/'score', root/'score/report.json']
    return paths


def score(root, joint, guard):
    # Verify the complete prediction set in memory before opening any labels.
    inputs = {}
    phase = joint['phase']
    for name, member in joint['shifts'].items():
        tables = {}
        for args in evals(phase):
            task = blind(*args)
            pins = member['evaluations'][task]
            tables[args] = (read_npz(root/name/task/'pred.npz', pins['prediction'], FIELDS),
                            read(root/name/task/'diagnostics.json', pins['diagnostics']))
        inputs[name] = tables
    report = {}
    for name, member in joint['shifts'].items():
        meta = member['roster']
        mapping = {str(v).encode(): i for i, v in enumerate(meta['reg'][2])}
        labels = []
        for t, dom in enumerate(meta['domains']):
            guard()
            data = checked_bytes(root/name/'inputs'/f'{t}.txt', dom['labels'])
            y = np.array([mapping[x] for x in data.splitlines()])
            check(len(y) == len(dom['ids']), 'label count mismatch')
            labels.append(y)
        cells = []
        for s, t, seed in CELLS:
            y = labels[t]
            counts = {}
            for kind in ((SHARED, LAST, JK, DUAL) if phase == 1 else (SHARED, LAST, JK)):
                arrays, diag = inputs[name][s, t, seed, kind]
                counts.update(score_counts(y, arrays))
                if kind == SHARED:
                    mae, details = diagnostic_cell(y, arrays['raw'], diag)
            cells.append(dict(cell=[s, t, seed], n=len(y), positive=int(y.sum()),
                              counts=counts, prior_mae=mae, diagnostics=details))
        report[name] = cells
    tables = {b: aggregate(cells, phase, joint['dev_best']) for b, cells in report.items()}
    return dict(**ID, run_id=joint['run_id'], run_pin=joint['run_pin'], results=report,
                tables=tables, counts_order=['correct', 'twice_auc_wins', 'ties', 'predicted_positive'])


def verify_reports(root, pins, joint, joint_pin, blocked, regs, out, audit):
    reports = []
    for role, pin in zip(('score', 'rescore'), pins, strict=True):
        folder = root/role
        receipt = read(folder/'receipt.json', pin)
        evidence(receipt['audit'], role, scoring_denials(root, role, blocked, regs))
        check(receipt['freeze'] == joint_pin, 'scoring release mismatch')
        reports.append(checked_bytes(folder/'report.json', receipt['report']))
    check(reports[0] == reports[1], 'rescore byte mismatch')
    report = parse(reports[0])
    check(canonical(report) == reports[0] and report['run_pin'] == joint['run_pin']
          and set(report['results']) == set(regs), 'wrong report')
    results = {b: aggregate(cells, joint['phase'], joint['dev_best'])
               for b, cells in report['results'].items()}
    check(canonical(results) == canonical(report['tables']), 'paired metric mismatch')
    decision = decide(results, phase=joint['phase'], synthetic=joint['synthetic'],
                      joint_complete=joint['status'] == 'BLIND FREEZE', rescored=True)
    diagnostics = dict(hypotheses=hypothesis_tables(results),
                       fallbacks={b: fallback_counts(c) for b, c in report['results'].items()},
                       benchmarks=results)
    if 'V3_DevBest' in decision:
        diagnostics['tables'] = {metric: comparison_table(results, decision['V3_DevBest'], metric=metric)
                                 for metric in ('accuracy', 'roc_auc')}
    pin = save(out/'analysis.json', diagnostics)
    save(out/'summary.json', dict(**ID, run_id=joint['run_id'], phase=joint['phase'],
         synthetic=joint['synthetic'], freeze=joint_pin, rescored=True, report=digest(reports[0]),
         analysis=pin, counts=joint['counts'], decision=decision, audit=audit))


def main():
    p = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    p.add_argument('root', type=Path)
    p.add_argument('role', choices=('freeze', 'score', 'rescore', 'verify'))
    p.add_argument('--phase', type=int, choices=(1, 2), default=1)
    p.add_argument('--synthetic', action='store_true')
    p.add_argument('--run-pin', required=True)
    p.add_argument('--joint-pin')
    p.add_argument('--approval-file', type=Path)
    p.add_argument('--scoring-approval', type=Path)
    p.add_argument('--successful-receipts', nargs=2)
    device_args(p)
    a = p.parse_args()
    root, role = a.root.absolute(), a.role
    gpu = devices(a, a.synthetic)
    check(root.resolve(strict=True) == root and not root.is_relative_to(ROOT)
          and not root.is_relative_to(RAW) and not (root/'HOLD.json').exists(), 'invalid run')
    raw = root.parent/(root.name+'_synthetic') if a.synthetic else RAW
    code = snapshot()
    approval = release = best = codes = None
    if a.synthetic:
        check(not a.approval_file and not a.scoring_approval and a.phase == 1
              and root.is_relative_to(Path(tempfile.gettempdir()).resolve()), 'mixed registrations')
        files = synthetic_inputs(raw)
        raw_pins = fixture_pins(raw, files)
        split_pins = {p.name: digest(data) for p, data in files.items() if p.suffix == '.npy'}
    else:
        approval = sha(a.approval_file)
        record = external_record(a.approval_file, approval)
        best = verify_approval(record, record['run_id'], root, gpu, a.workers, phase=a.phase)
        codes = record.get('official_codes')
        raw_pins, split_pins = record['raw'], read(INDEX)
        if a.joint_pin:
            release = sha(a.scoring_approval)
            check(release != approval, 'separate approval required')
            auth = external_record(a.scoring_approval, release)
            verify_approval(auth, record['run_id'], root, gpu, a.workers, phase=a.phase,
                            joint_pin=a.joint_pin, run_pin=a.run_pin)
            check(auth['raw'] == raw_pins and auth.get('official_codes') == codes
                  and auth.get('dev_best') == record.get('dev_best'), 'release identity changed')
    regs = registrations(a.synthetic, a.phase, codes)
    blocked = raw_dirs(raw, regs)
    options = dict(phase=a.phase, dev_best=best)
    check(role == 'freeze' or a.joint_pin, 'controller freeze pin required')
    run_path, frozen = root/'run.json', root/FREEZE
    labels = [root/b/'inputs'/f'{i}.txt' for b in regs for i in range(4)]
    if role == 'freeze':
        torch.backends.cpu.get_cpu_capability()
        stage = None
        if not a.joint_pin:
            stage = root/'.seal'
            stage.mkdir()
        reads = [run_path] + ([frozen] if a.joint_pin else [])
        reads += [folder/name for b in regs for folder, names in inventory(root/b, a.phase)
                  for name in names if not name.endswith('.txt')]
        audit = confine('freeze', reads, stage, [*blocked, *labels], list_dirs=[root])
        allowed = [*regs, 'run.json', FREEZE if a.joint_pin else '.seal']
        if a.joint_pin:
            allowed += [k for k in ('score', 'rescore', 'summary.json', 'analysis.json')
                        if (root/k).exists()]
        exact(root, allowed)
        data = read(run_path, a.run_pin)
        check(data['synthetic'] is a.synthetic and data['snapshot'] == code
              and canonical(data['gpu_indices']) == canonical(gpu) and data['approval'] == approval
              and type(data['workers']) is int and data['workers'] == a.workers
              and all(canonical(data[k]) == canonical(v) for k, v in {**ID, **options}.items())
              and data['raw'] == raw_pins and re.fullmatch('[A-Za-z0-9_-]+', data['run_id'])
              and type(data['epochs']) is int and 1 <= data['epochs'] <= 100
              and (a.synthetic or data['epochs'] == 100 and data['run_id'] == record['run_id']),
              'run provenance mismatch')
        joint = freeze(root, data, a.run_pin, raw, regs, split_pins, audit, options)
        if a.joint_pin:
            check(checked_bytes(frozen, a.joint_pin) == canonical(joint), 'joint freeze changed')
        else:
            save(stage/FREEZE, joint)
        return

    if role == 'verify':
        check(a.successful_receipts, 'both successful scorer receipts required')
        out = root/'.verified'
        out.mkdir()
        reads = [run_path, frozen, *(root/r/f for r in ('score', 'rescore')
                                     for f in ('report.json', 'receipt.json'))]
        audit = confine(role, reads, out, [*blocked, *labels])
        joint = read(frozen, a.joint_pin)
        check(joint['run_pin'] == a.run_pin and sha(run_path) == a.run_pin
              and joint['synthetic'] is a.synthetic and joint['phase'] == a.phase, 'stale run')
        verify_reports(root, a.successful_receipts, joint, a.joint_pin, blocked, regs, out, audit)
        return

    # Each scorer starts with a separate blind verifier, with no access to labels.
    run('freeze_and_score', root, 'freeze', *sys.argv[3:])
    out = root/role
    out.mkdir()
    reads = [frozen, run_path, *labels]
    if release:
        reads.extend([a.approval_file, a.scoring_approval])
    reads += [folder/name for b in regs for folder, names in inventory(root/b, a.phase)
              if folder.name.startswith('blind_') for name in names if name != 'receipt.json']
    audit = confine(role, reads, out, scoring_denials(root, role, blocked, regs))
    joint = read(frozen, a.joint_pin)

    def guard():
        check(sha(frozen) == a.joint_pin and sha(run_path) == joint['run_pin'] == a.run_pin,
              'release changed')
        if release:
            external_record(a.approval_file, approval)
            external_record(a.scoring_approval, release)

    result = score(root, joint, guard)
    pin = save(out/'report.json', result)
    save(out/'receipt.json', dict(report=pin, freeze=a.joint_pin, audit=audit))


if __name__ == '__main__':
    main()
