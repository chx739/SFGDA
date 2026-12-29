"""Blind completeness barrier and two separate, independently verified scoring runs."""
import argparse
from pathlib import Path
import re
import statistics
import sys

from common import (BRIDGE, CELLS, EVALS, FREEZE, ID, INDEX, MODELS, PLAN, PROBES, RAW, ROOT,
                    SOURCES, TRAINED, blind, canonical, check, config, confine, device_args,
                    devices, digest, external_record, indices, package, raw_dirs, raw_paths,
                    read, registrations, run, save, sha, snapshot, source, unit, verify_approval)
from prepare_shards import preparation_denials, synthetic_inputs
import numpy as np
from scipy.special import expit
import torch

from sfgda._arrays import checked_bytes, graph_ids, read_npz
from sfgda.domain import load_domain
from sfgda.predictions import check_predictions
from src.decisions import FAMILIES, best_frozen, decide
from src.diagnostics import DRIFT, centered, polarity, probe_summary, screen, structure
from src.model import SOLO
from src.oracles import (PAIRS, SINGLE, benchmark, combine, direction, finite, mean, metrics)
from src.source_trainer import load_bundle, scale_ratio
from common import denies


def inventory(root):
    """Enumerate from the fixed design, never from untrusted receipt filenames."""
    yield root/'inputs', ['receipt.json', 'roster.json', *(f'{i}.{ext}' for i in range(4)
                                                        for ext in ('npz', 'txt'))]
    for s, seed, k in SOURCES:
        files = ['receipt.json', 'source_diagnostics.json', 'frozen.pt']
        if k == TRAINED[0]:
            files.append(package(BRIDGE))
        yield root/source(s, seed, k), files
    for args in EVALS:
        files = ['receipt.json', 'pred.npz', 'margins.npz', 'diagnostics.json']
        if args[-1] in PROBES:
            files.append('copy_probe.npz')
        yield root/blind(*args), files


def exact(folder, names):
    check(not folder.is_symlink() and {p.name for p in folder.iterdir()} == set(names),
          f"missing or extra files in {folder}")


def evidence(audit, role, paths):
    check(audit['role'] == role and type(audit['abi']) is int and audit['abi'] >= 1
          and audit['denied'] == list(map(str, paths))
          and audit['truncate_protected'] is (audit['abi'] >= 3), f"invalid {role} evidence")


def roster(root, reg, receipts, record, raw, raw_pins, split_pins):
    name, shift, classes = reg
    inputs = root/'inputs'
    prep = read(inputs/'receipt.json', receipts['inputs'])
    synthetic = record['synthetic']
    evidence(prep['audit'], 'prepare_shards', preparation_denials(raw, synthetic))
    meta = read(inputs/'roster.json', prep['roster'])
    domains, n = meta['domains'], meta['n']
    check((meta['dataset'], meta['shift'], meta['classes']) == reg and len(domains) == 4
          and meta['raw_tu_pins'] == raw_pins[name] == record['raw_tu_pins'][name],
          "roster identity mismatch")
    flat = graph_ids([gid for d in domains for gid in d['ids']], n)
    check(len(flat) == n, "incomplete coverage")
    for i, path in enumerate(indices(raw, name, shift, synthetic)):
        dom = domains[i]
        graphs = load_domain(inputs/f'{i}.npz', sha256=dom['shard'])
        check([g.gid for g in graphs] == dom['ids'] and dom['structure'] == structure(graphs)
              and dom['index'] == split_pins[path.name] and re.fullmatch('[a-f0-9]{64}', dom['labels']),
              "invalid ordered roster or geometry")
    return meta


def validate_diagnostics(diag, kind, n, epochs):
    selected = diag['val_selected']
    cut = max(1, round(0.1*n))
    check(diag['selection_epochs'] == epochs and diag['refit_epochs'] == selected['epoch']
          and 1 <= selected['epoch'] <= epochs and diag['val_n'] == cut and diag['train_n'] == n-cut
          and 0 <= selected['val_correct'] <= cut and selected['val_ce'] >= 0,
          "invalid source trajectory")
    heads = ({'unif', 'head_1', 'head_2', 'head_3'} if kind.startswith('hop3_') else
             {'primary', 'ext', 'inv'} if kind.startswith('dual_') else {'primary'})
    for stage in (selected, diag['refit_full_source']):
        check(set(stage['heads']) == heads, "missing source heads")
        for h in stage['heads'].values():
            check(h['margin_rms'] >= 0, "negative RMS")
            if stage is selected:
                check(0 <= h['accuracy'] <= 1 and (
                    0 <= h['roc_auc'] <= 1 if h['roc_auc'] is not None else
                    h['null_reason'] == 'single_class_validation'), "invalid validation metrics")
        if 'unif' in heads:
            ratio = scale_ratio([stage['heads'][f'head_{i}']['margin_rms'] for i in (1, 2, 3)])
            check(all(stage[k] == v for k, v in ratio.items()), "source scale ratio")


def providers(root, meta, receipts, gpu, epochs, denied):
    sources, scales = {}, {}
    for s, seed, kind in SOURCES:
        key = source(s, seed, kind)
        folder = root/key
        row = read(folder/'receipt.json', receipts[key])
        dom = meta['domains'][s]
        evidence(row['audit'], 'train_source', [*denied, *denies(root, s, seed, kind)])
        kinds = [kind, BRIDGE] if kind == TRAINED[0] else [kind]
        check(canonical([row[k] for k in ('source', 'seed', 'kind', 'gpu', 'shard', 'labels')])
              == canonical([s, seed, kind, gpu, dom['shard'], dom['labels']])
              and set(row['pins']) == {package(k) for k in kinds}, "wrong source provenance")
        diag = read(folder/'source_diagnostics.json', row['diagnostics'])
        validate_diagnostics(diag, kind, len(dom['ids']), epochs)
        charts = {}
        for k in kinds:
            pin = row['pins'][package(k)]
            model, bundle = load_bundle(folder/package(k), pin)
            check(bundle['config'] == config(k, seed)
                  and bundle['input_spec']['input_dim'] == diag['full_input_dim']
                  and sum(p.numel() for p in model.parameters()) == diag['active_parameters'],
                  "delivery role or capacity")
            charts[k] = dict(config=bundle['config'], pin=pin, checkpoint=bundle['sha256_manifest'])
            if k == BRIDGE:
                check(trained['input_spec'] == bundle['input_spec'] and all(
                    torch.equal(value, trained['model_state_dict'][name])
                    for name, value in bundle['model_state_dict'].items()
                    if name not in ('head.bn.running_mean', 'head.bn.running_var')), "unpaired bridge")
            elif k == TRAINED[0]:
                trained = bundle
        sources[key] = dict(models=charts, diagnostics=diag, diagnostic_pin=row['diagnostics'])
    for s in range(4):
        for seed in range(3):
            scales[f'{s}_{seed}'] = {
                stage: scale_ratio([sources[source(s, seed, k)]['diagnostics'][stage]['heads']
                                    ['primary']['margin_rms'] for k in SOLO])
                for stage in ('val_selected', 'refit_full_source')}
    return sources, scales


def aligned(path, pin, ids, meta, names):
    data = read_npz(path, pin, ('ids', *meta, *names))
    check(data['ids'].dtype == np.int64 and np.array_equal(graph_ids(data['ids']), ids)
          and all(data[k].shape == () and data[k].dtype.kind == 'U' and data[k].item() == value
                  for k, value in meta.items()), "wrong margin identity")
    return data


def transport(folder, pins, ids, key, checkpoint, kind):
    expected = {'pred.npz', 'margins.npz', 'diagnostics.json'}
    if kind in PROBES:
        expected.add('copy_probe.npz')
    check(set(pins) == expected, "wrong blind file set")
    meta = dict(unit=key, checkpoint=checkpoint, kind=kind)
    data = aligned(folder/'margins.npz', pins['margins.npz'], ids, meta, ('hop_order', 'margins'))
    hop = kind.startswith('hop3_')
    raw = data['margins']
    finite(raw, 2 if hop else 1)
    check(data['hop_order'].dtype == np.int64 and np.array_equal(
        data['hop_order'], [1, 2, 3] if hop else [0]) and len(raw) == len(ids), "hop order or shape")
    prob = check_predictions(folder/'pred.npz', sha256=pins['pred.npz'], unit=key, expected_ids=ids)
    check(np.array_equal(prob, expit(combine(raw) if hop else raw)), "probability disagreement")
    diag = read(folder/'diagnostics.json', pins['diagnostics.json'])
    check(0 <= diag['token_oov_rate'] <= 1, "invalid OOV")
    if kind in DRIFT:
        depth = {SOLO[0]: 1, SOLO[1]: 2}.get(kind, 3)
        check(len(diag['nodes']) == depth and set(diag['graph']) ==
              {f'head_{i+1}' for i in range(3 if hop else 1)}, "missing drift")
        for layer in diag['nodes']:
            check(all(layer[k] >= 0 for k in ('mu_l', 'med_clip_l', 'mean_clip_l', 'med_raw_l',
                                              'mean_raw_l', 'zero_var_channels'))
                  and min(layer['r_geom_l'], layer['r_agg_l']) > 0, "invalid drift")
        if depth == 3:
            check([r['e_l'] for r in diag['nodes']] == centered([r['med_clip_l'] for r in diag['nodes']]),
                  "incorrect drift centering")
        for g in diag['graph'].values():
            check(g['r_G'] > 0 and min(g['mu_G'], g['abs_log_r_G']) >= 0, "invalid graph drift")
            for name in ('scatter_leverage_top1pct', 'size_leverage_top1pct'):
                check(0 <= g[name] <= 1 if g[name] is not None else g['null_reason'] == 'zero_total_scatter',
                      "invalid scatter")
    if kind in PROBES:
        names = ('m', 'copied', 'norm')
        copy = aligned(folder/'copy_probe.npz', pins['copy_probe.npz'], ids, meta, names)
        for name in names:
            finite(copy[name], 1)
            check(len(copy[name]) == len(ids), "probe length")
        check(probe_summary(*(copy[k] for k in names)) == diag['copy_probe']
              and (kind.startswith('dual') or np.array_equal(copy['m'], raw)), "probe mismatch")
    return raw, diag


def freeze(root, record, run_pin, raw, raw_pins, split_pins, audit):
    regs = registrations(record['synthetic'])
    denied = raw_dirs(raw, record['synthetic'])
    check(set(record['receipts']) == set(regs) == set(record['assignments'])
          and record['raw_tu_pins'] == raw_pins, "joint cohort mismatch")
    shifts = {}
    counts = dict.fromkeys(PLAN['joint_freeze_barrier']['logical_counts'], 0)
    for i, (name, reg) in enumerate(regs.items()):
        folder = root/name
        receipts = record['receipts'][name]
        gpu = record['gpu_indices'][i % len(record['gpu_indices'])]
        check(canonical(gpu) == canonical(record['assignments'][name]), "wrong device")
        expected = {p.name for p, files in inventory(folder)}
        check(set(receipts) == expected, "missing or extra tasks")
        exact(folder, expected)
        for path, files in inventory(folder):
            exact(path, files)
        meta = roster(folder, reg, receipts, record, raw, raw_pins, split_pins)
        src, scales = providers(folder, meta, receipts, gpu, record['epochs'], denied)
        evaluations = {}
        for s, t, seed, kind in EVALS:
            task = blind(s, t, seed, kind)
            row = read(folder/task/'receipt.json', receipts[task])
            key = unit(record['run_id'], name, s, t, seed, kind)
            target = meta['domains'][t]
            model = src[source(s, seed, kind)]['models'][kind]
            evidence(row['audit'], 'infer_target', [*denied, *denies(folder, s, seed, kind, t)])
            check(row['unit'] == key and row['model'] == model['pin'] and row['shard'] == target['shard']
                  and row['checkpoint'] == model['checkpoint'], "blind binding mismatch")
            transport(folder/task, row['pins'], target['ids'], key, row['checkpoint'], kind)
            evaluations[task] = row['pins']
        shifts[name] = dict(roster=meta, sources=src, solo_scale_ratios=scales, evaluations=evaluations,
                            polarity=polarity([d['structure'] for d in meta['domains']], reg[1]))
        counts['benchmarks'] += 1
        counts['source_seed_units'] += len(scales)
        counts['trained_models'] += len(src)
        counts['bridge_exports'] += sum(BRIDGE in v['models'] for v in src.values())
        counts['transfer_cells'] += len(CELLS)
        counts['model_by_cell_evaluations'] += len(evaluations)
    counts['total_model_packages'] = counts['trained_models'] + counts['bridge_exports']
    check(counts == PLAN['joint_freeze_barrier']['logical_counts'], "joint R3 barrier failed")
    return dict(**ID, status='BLIND FREEZE', run_id=record['run_id'], run_pin=run_pin,
                exact_grid_counts=counts, shifts=shifts, audit=audit)


def average(rows):
    return {k: None if any(r[k] is None for r in rows) else mean(r[k] for r in rows) for k in rows[0]}


def summarize(rows, poles):
    directions = {direction(d): average([rows[*d, r] for r in range(3)]) for d in PAIRS}
    seeds = [average([rows[*d, r] for d in PAIRS]) for r in range(3)]
    sd = {k: None if any(r[k] is None for r in seeds) else statistics.stdev(float(r[k]) for r in seeds)
          for k in seeds[0]}
    return dict(overall=average(list(directions.values())), directions=directions,
                seed_means=seeds, seed_sd=sd,
                zero_to_123=average([directions[direction((0, i))] for i in (1, 2, 3)]),
                extremes={name: directions.get(poles[name])
                          for name in ('compression_extreme', 'expansion_extreme')})


def analyze(member, data, labels):
    poles = member['polarity']
    cells, audits = {}, {}
    families = {f: {} for f in FAMILIES}
    for s, t, seed in CELLS:
        key = s, t, seed
        y = labels[t]
        raw = {k: data[blind(*key, k)][0] for k in MODELS}
        audits[key] = {k: data[blind(*key, k)][1] for k in MODELS}
        raw['solo_hop_sum'] = np.column_stack([raw[k] for k in SOLO])
        rows = {}
        for k, m in raw.items():
            if m.ndim == 2:
                families[k][key] = y, m
                for i in range(3):
                    rows[f'{k}/head_{i+1}'] = metrics(y, m[:, i])
                m = combine(m)
            rows[k] = metrics(y, m)
        cells[key] = rows
    tables = {k: summarize({c: row[k] for c, row in cells.items()}, poles)
              for k in cells[CELLS[0]]}
    contrast = {}
    for cell, rows in cells.items():
        a, b = rows['plain_jk_sum'], rows['plain_last_sum']
        contrast[cell] = {k: a[k]-b[k] if a[k] is not None else None for k in ('accuracy', 'roc_auc')}
    result = dict(polarity=poles, metrics=tables, primary_fixed_contrast=summarize(contrast, poles),
                  cells=[dict(source=s, target=t, seed=r, metrics=cells[s, t, r],
                              diagnostics=audits[s, t, r],
                              solo_terminal_e_l=centered([audits[s, t, r][k]['nodes'][-1]['med_clip_l']
                                                         for k in SOLO])) for s, t, r in CELLS],
                  solo_scale_ratios=member['solo_scale_ratios'],
                  source_diagnostics={k: v['diagnostics'] for k, v in member['sources'].items()})
    if any(len(np.unique(y)) < 2 for y in labels):
        return dict(result, status=SINGLE), dict(status=SINGLE)
    overall = {k: v['overall'] for k, v in tables.items()}
    best = best_frozen(overall, PLAN['best_frozen_candidates_order'])
    oracles, decision = {}, {}
    for family, values in families.items():
        oracle = benchmark(values, poles)
        oracle['exploratory_direction_screen'] = screen(family, values, audits, oracle)
        summary = oracle['summary']
        summary.update(V=summary['dom_cellsafe_acc']-overall[best]['accuracy'], polarity=poles['status'])
        oracles[family] = oracle
        decision[family] = summary
    return dict(result, BestFrozen=best, oracles=oracles), decision


def score(root, joint, guard):
    # Materialize and check every blind array before allowing the first label read.
    inputs = {}
    for name, member in joint['shifts'].items():
        tables = {}
        for s, t, seed, k in EVALS:
            task = blind(s, t, seed, k)
            ids = member['roster']['domains'][t]['ids']
            model = member['sources'][source(s, seed, k)]['models'][k]
            key = unit(joint['run_id'], name, s, t, seed, k)
            tables[task] = transport(root/name/task, member['evaluations'][task], ids,
                                     key, model['checkpoint'], k)
        inputs[name] = tables
    reports, decision = {}, {}
    for name, member in joint['shifts'].items():
        roster = member['roster']
        mapping = {str(v).encode(): i for i, v in enumerate(roster['classes'])}
        labels = []
        for t, dom in enumerate(roster['domains']):
            guard()
            data = checked_bytes(root/name/'inputs'/f'{t}.txt', dom['labels'])
            y = np.array([mapping[x] for x in data.splitlines()])
            check(len(y) == len(dom['ids']), "label count mismatch")
            labels.append(y)
        reports[name], decision[name] = analyze(member, inputs[name], labels)
    return dict(**ID, run_id=joint['run_id'], run_pin=joint['run_pin'], results=reports,
                decision_inputs=decision, decision=decide(decision))


def verify_reports(root, pins, joint, joint_pin):
    reports = []
    for role, pin in zip(('score', 'rescore'), pins, strict=True):
        folder = root/role
        receipt = read(folder/'receipt.json', pin)
        evidence(receipt['audit'], role, scoring_denials(root, role, joint['shifts']))
        check(receipt['freeze'] == joint_pin, "scoring release mismatch")
        reports.append(checked_bytes(folder/'report.json', receipt['report']))
    check(reports[0] == reports[1], "rescore byte mismatch")
    report = read(root/'score/report.json', digest(reports[0]))
    check(canonical(report) == reports[0] and report['run_pin'] == joint['run_pin']
          and set(report['results']) == set(joint['shifts']), "wrong report")
    save(root/'summary.json', dict(**ID, run_id=joint['run_id'], freeze=joint_pin, rescored=True,
         report=digest(reports[0]), counts=joint['exact_grid_counts'], decision=report['decision']))


def scoring_denials(root, role, regs):
    regs = sorted(regs)
    synthetic = all(b.startswith('Synthetic') for b in regs)
    raw = root.parent/(root.name+'_synthetic') if synthetic else RAW
    paths = raw_dirs(raw, synthetic) + [root/name/'inputs/0.npz' for name in regs]
    paths += [root/name/source(0, 0, TRAINED[0])/'frozen.pt' for name in regs]
    if role == 'rescore':
        paths += [root/'score', root/'score/report.json']
    return paths


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('root', type=Path)
    p.add_argument('role', choices=('freeze', 'score', 'rescore', 'verify'))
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
    regs = registrations(a.synthetic)
    check(root.resolve(strict=True) == root and not root.is_relative_to(ROOT)
          and not root.is_relative_to(RAW) and not (root/'HOLD.json').exists(), "invalid run")
    raw = root.parent/(root.name+'_synthetic') if a.synthetic else RAW
    code = snapshot()
    approval = release = None
    if a.synthetic:
        check(not a.approval_file and not a.scoring_approval, "mixed registrations")
        files = synthetic_inputs(raw)
        raw_pins = {name: {k: digest(files[p]) for k, p in raw_paths(raw, name).items()}
                    for name, _, _ in regs.values()}
        split_pins = {p.name: digest(data) for p, data in files.items() if p.suffix == '.npy'}
    else:
        approval = sha(a.approval_file)
        record = external_record(a.approval_file, approval)
        verify_approval(record, record['run_id'], root, gpu, a.workers)
        raw_pins = record['raw']
        split_pins = read(INDEX)
        if a.joint_pin:
            release = sha(a.scoring_approval)
            check(release != approval, "separate approval required")
            auth = external_record(a.scoring_approval, release)
            verify_approval(auth, record['run_id'], root, gpu, a.workers,
                            joint_pin=a.joint_pin, run_pin=a.run_pin)
            check(auth['raw'] == raw_pins, "data identity changed")
    check(role == 'freeze' or a.joint_pin, "controller freeze pin required")
    run_path, frozen = root/'run.json', root/FREEZE
    labels = [root/b/'inputs'/f'{i}.txt' for b in regs for i in range(4)]
    if role == 'freeze':
        torch.backends.cpu.get_cpu_capability()
        stage = None
        if not a.joint_pin:
            stage = root/'.seal'
            stage.mkdir()
        reads = [run_path] + ([frozen] if a.joint_pin else [])
        reads += [folder/name for b in regs for folder, names in inventory(root/b)
                  for name in names if not name.endswith('.txt')]
        audit = confine('freeze', reads, stage, [*raw_dirs(raw, a.synthetic), *labels], list_dirs=[root])
        allowed = [*regs, 'run.json', FREEZE if a.joint_pin else '.seal']
        if a.joint_pin and (root/'score').exists():
            allowed.append('score')
        exact(root, allowed)
        data = read(run_path, a.run_pin)
        check(data['synthetic'] is a.synthetic and data['snapshot'] == code
              and canonical(data['gpu_indices']) == canonical(gpu) and data['approval'] == approval
              and type(data['workers']) is int and data['workers'] == a.workers
              and all(data[k] == v for k, v in ID.items())
              and re.fullmatch('[A-Za-z0-9_-]+', data['run_id'])
              and type(data['epochs']) is int and 1 <= data['epochs'] <= 100
              and (a.synthetic or data['epochs'] == 100 and data['run_id'] == record['run_id']),
              "run provenance mismatch")
        joint = freeze(root, data, a.run_pin, raw, raw_pins, split_pins, audit)
        if a.joint_pin:
            check(checked_bytes(frozen, a.joint_pin) == canonical(joint), "joint freeze changed")
        else:
            save(stage/FREEZE, joint)
        return

    if role == 'verify':
        check(a.successful_receipts, "both successful scorer receipts required")
        joint = read(frozen, a.joint_pin)
        check(joint['run_pin'] == a.run_pin and sha(run_path) == a.run_pin, "stale run")
        verify_reports(root, a.successful_receipts, joint, a.joint_pin)
        return

    # A fresh blind verifier can inspect the packages. The label reader cannot.
    run('freeze_and_score', root, 'freeze', *sys.argv[3:])
    out = root/role
    out.mkdir()
    reads = [frozen, run_path, *labels]
    if release:
        reads.extend([a.approval_file, a.scoring_approval])
    reads += [folder/name for b in regs for folder, names in inventory(root/b)
              if folder.name.startswith('blind_') for name in names if name != 'receipt.json']
    audit = confine(role, reads, out, scoring_denials(root, role, regs))
    joint = read(frozen, a.joint_pin)

    def guard():
        check(sha(frozen) == a.joint_pin and sha(run_path) == joint['run_pin'] == a.run_pin,
              "release changed")
        if release:
            external_record(a.approval_file, approval)
            external_record(a.scoring_approval, release)

    result = score(root, joint, guard)
    pin = save(out/'report.json', result)
    save(out/'receipt.json', dict(report=pin, freeze=a.joint_pin, audit=audit))


if __name__ == '__main__':
    main()
