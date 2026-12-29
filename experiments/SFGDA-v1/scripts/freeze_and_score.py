"""Freeze every registered cell before launching two independent scorers."""
import argparse
import itertools
from pathlib import Path
import numpy as np
from common import read, save, run, sha, kind, unit, source_curve_path, PLAN
from src.gain import gain_curve
from sfgda._arrays import read_npz, graph_ids
from sfgda.predictions import check_predictions
from sfgda.evaluation import score_frozen, report_bytes, read_binary_labels
from sfgda.metrics import aggregate
from sfgda.isolation import restrict


def load_diagnostic(row, ids):
    fields = ('f0_margin', 'delta_margin', 'coverage_residual', 'weak_dir_factor')
    data = read_npz(row['diagnostic_path'], row['diagnostic_sha256'],
                    ('ids', 'unit', 'zero_q', *fields))
    if (not np.array_equal(graph_ids(data['ids']), ids)
            or data['unit'].shape != () or data['unit'].item() != row['unit']
            or data['zero_q'].dtype.kind != 'b' or data['zero_q'].shape != (len(ids),)):
        raise ValueError('diagnostic binding mismatch')
    for name in fields:
        a = data[name]
        if a.shape != (len(ids),) or a.dtype.kind != 'f' or not np.isfinite(a).all():
            raise ValueError('invalid diagnostic vector')
    if (data['coverage_residual'] < 0).any() or (data['weak_dir_factor'] < 0).any():
        raise ValueError('negative diagnostic norm')
    return data


def grouped_rates(values, zero, initial, final, labels):
    """Keep ties together at quantile boundaries. Empty groups have undefined rates."""
    groups = {}
    if zero.any():
        groups['zero_q'] = zero
    if (~zero).any():
        cuts = np.quantile(values[~zero], [1/3, 2/3])
        bucket = np.searchsorted(cuts, values, side='left')
        for i, name in enumerate(('low', 'mid', 'high')):
            groups[name] = ~zero & (bucket == i)
    result = {}
    for name, mask in groups.items():
        before = initial[mask] == labels[mask]
        after = final[mask] == labels[mask]
        n = len(before)
        fixed = int((~before & after).sum())
        broken = int((before & ~after).sum())
        result[name] = dict(count=n, correction_rate=fixed/n if n else None,
                            mis_correction_rate=broken/n if n else None,
                            net_correction_rate=(fixed-broken)/n if n else None,
                            flip_rate=(fixed+broken)/n if n else None)
    return result


def analyze(row, data, labels, scores):
    margin, delta = data['f0_margin'], data['delta_margin']
    initial, final = margin >= 0, scores >= .5
    h2 = {field: grouped_rates(data[field], data['zero_q'], initial, final, labels)
          for field in ('coverage_residual', 'weak_dir_factor')}
    h3 = gain_curve(margin, delta, labels, row['rho_hat'], row['rho_ce'])
    return dict(H2=h2, J_T=h3, diagnostic_sha256=row['diagnostic_sha256'], rho=row['rho'])


def verify_diagnostic(row, ids):
    data = load_diagnostic(row, ids)
    scores = check_predictions(row['path'], sha256=row['sha256'], unit=row['unit'],
                               expected_ids=ids)
    margin = data['f0_margin'] + row['rho']*data['delta_margin']
    expected = np.exp(-np.logaddexp(0., -margin))
    if not np.allclose(expected, scores, rtol=1e-13, atol=1e-15):
        raise ValueError('prediction and margin mismatch')
    return data, scores


def freeze(root, plan):
    roster = root/'inputs'/'roster.json'
    if sha(roster)!=plan['roster']:
        raise ValueError('roster changed')
    meta = read(roster)
    if plan.get('approval'):
        reg = next(r for r in PLAN['dataset_registrations'] if r['dataset']==plan['dataset'])
        if reg['classes'] != meta['classes']:
            raise ValueError('class registration mismatch')
    rows = []
    for (s,t),seed,d in itertools.product(plan['pairs'],plan['seeds'],plan['dims']):
        target = meta['domains'][t]
        variants = plan['variants'] if d==4 else ['ig_full_netcorr']
        for k in sorted(set(map(kind,variants))):
            model = root/f'{s}_{seed}_{d}_{k}.pt'
            receipt = read(model.with_suffix('.json'))
            source = meta['domains'][s]
            source_meta = root/'inputs'/f'{s}.json'
            curve = source_curve_path(model)
            if (receipt['source_pin'] != sha(source_meta)
                    or read(source_meta) != dict(domain=source, n=meta['n'], classes=meta['classes'])
                    or receipt['source_labels_sha256'] != source['labels']
                    or receipt['classes'] != meta['classes']
                    or receipt['config']!=dict(seed=seed,d=d,kind=k) or receipt['source']!=s
                    or receipt['shard']!=meta['domains'][s]['pin']
                    or (plan.get('approval') and receipt['epochs']!=100)):
                raise ValueError('source receipt mismatch')
            pin = receipt['pin']
            folder = root/f'{s}_{t}_{seed}_{d}_{k}'
            diag = read(folder/'diagnostics.json')
            expected = {v for v in variants if kind(v)==k}
            probes = {str(root/'inputs'/f) for f in (f'{s}.npz',f'{s}.txt',f'{t}.txt')}
            probes.add(str(curve))
            if (sha(model)!=pin or diag['model']!=pin or diag['shard']!=target['pin']
                    or not probes.issubset(diag['audit']['denied'])
                    or set(diag['results'])!=expected
                    or {p.stem for p in folder.glob('*.npz')}!=expected | {v+'.diagnostics' for v in expected}):
                raise ValueError('incomplete or inconsistent adapter receipt')
            for variant in sorted(expected):
                record = diag['results'][variant]
                key = unit(plan['id'],s,t,seed,d,variant)
                path = folder/(variant+'.npz')
                if record['unit']!=key:
                    raise ValueError('unit mismatch')
                if (any(type(record[x]) is not float or not 0 <= record[x] <= 1
                        for x in ('rho_hat','rho_ce','rho'))
                        or any(record[x]!=receipt[x] for x in ('rho_hat','rho_ce'))):
                    raise ValueError('invalid rho binding')
                expected_rho = {'joint_frozen_id': 0., 'unit': 0., 'plain_source_gin': 0.,
                                'ig_direct_rho1': 1., 'ig_source_ce_rho': receipt['rho_ce']}
                if record['rho'] != expected_rho.get(variant, receipt['rho_hat']):
                    raise ValueError('incorrect prediction coefficient')
                row = dict(path=str(path),unit=key,sha256=record['pin'],source=s,
                           target=t,seed=seed,variant=variant,d=d,model=pin,
                           source_labels_sha256=source['labels'],classes=meta['classes'],
                           curve_sha256=receipt['curve_sha256'],
                           rho_hat=record['rho_hat'],rho_ce=record['rho_ce'],rho=record['rho'],
                           diagnostic_path=str(folder/(variant+'.diagnostics.npz')),
                           diagnostic_sha256=record['diagnostic_sha256'],
                           diagnostics=sha(folder/'diagnostics.json'))
                verify_diagnostic(row,target['ids'])
                rows.append(row)
    frozen = root/'BLIND FREEZE.json'
    save(frozen,dict(status='BLIND FREEZE',plan=plan,roster=meta,rows=rows))
    return sha(frozen)


def score(root, pin, out):
    path = root/'BLIND FREEZE.json'
    if sha(path)!=pin:
        raise ValueError('freeze digest')
    frozen = read(path)
    if frozen['status']!='BLIND FREEZE':
        raise ValueError('missing freeze')
    meta,rows = frozen['roster'],frozen['rows']
    labels = {r['target']:root/'inputs'/f"{r['target']}.txt" for r in rows}
    restrict(read_files=[*labels.values(),*(r['path'] for r in rows),
                         *(r['diagnostic_path'] for r in rows)],write_dirs=[out],
             denied_files=[root/'inputs'/'0.npz'])
    for t,label in labels.items():
        if sha(label)!=meta['domains'][t]['labels']:
            raise ValueError('label identity')
    reports = []
    for row in rows:
        t = row['target']
        ids = meta['domains'][t]['ids']
        data,scores = verify_diagnostic(row,ids)
        reports.append(score_frozen(row['path'],sha256=row['sha256'],unit=row['unit'],
                       expected_ids=meta['domains'][t]['ids'],n_graphs=meta['n'],
                       label_path=labels[t],classes=meta['classes']))
        y = read_binary_labels(labels[t],ids,n_graphs=meta['n'],classes=meta['classes'])
        reports[-1].update(analyze(row,data,y,scores))
    with (out/'report.json').open('xb') as f:
        f.write(report_bytes(reports))


def main():
    p = argparse.ArgumentParser()
    p.add_argument('root',type=Path)
    p.add_argument('--score',nargs=2,metavar=('PIN','OUTPUT'))
    p.add_argument('--grid-pin')
    args = p.parse_args()
    root = args.root.resolve()
    if args.score:
        return score(root,args.score[0],Path(args.score[1]))
    plan = read(root/'grid.json')
    if sha(root/'grid.json')!=args.grid_pin:
        raise ValueError('grid mismatch')
    pin = freeze(root,plan)
    payloads = []
    for name in ('score','rescore'):
        out = root/name
        out.mkdir()
        run('freeze_and_score',root,'--score',pin,out,cwd=out)
        payloads.append((out/'report.json').read_bytes())
    if payloads[0]!=payloads[1] or sha(root/'BLIND FREEZE.json')!=pin:
        raise ValueError('rescore mismatch')
    rows = read(root/'BLIND FREEZE.json')['rows']
    reports = read(root/'score'/'report.json')
    # Read the retained source-only diagnostics only after both scorers agree.
    curves = {}
    for row in rows:
        model = root/f"{row['source']}_{row['seed']}_{row['d']}_{kind(row['variant'])}.pt"
        path = source_curve_path(model)
        if model.stem not in curves:
            if sha(path) != row['curve_sha256']:
                raise ValueError('source curve changed')
            curve = read(path)
            if (curve['grid'] != [i/20 for i in range(21)] or len(curve['net_correction']) != 21
                    or any(curve[k] != row[k] for k in ('rho_hat','rho_ce'))):
                raise ValueError('source curve metadata mismatch')
            curves[model.stem] = curve
    summary = {}
    for d,v in sorted({(r['d'],r['variant']) for r in rows}):
        cells = [(r['source'],r['target'],r['seed'],rep['metrics'])
                 for r,rep in zip(rows,reports,strict=True) if (r['d'],r['variant'])==(d,v)]
        summary[f'{d}_{v}'] = aggregate(cells,directions=plan['pairs'],seeds=plan['seeds'])
        subset = [pair for pair in plan['pairs'] if pair[0]==0]
        if subset:
            summary[f'{d}_{v}_usbd'] = aggregate([c for c in cells if c[0]==0],
                                                 directions=subset,seeds=plan['seeds'])
    save(root/'summary.json',dict(rescored=True,freeze=pin,report=sha(root/'score'/'report.json'),
                                   plan=plan,metrics=summary,J_S=curves))


if __name__=='__main__':
    main()
