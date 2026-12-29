"""Freeze every registered cell before launching two independent scorers."""
import argparse
import itertools
from pathlib import Path
import numpy as np
from common import read, save, run, sha, kind, unit, source_curve_path, PLAN
from common import MAIN, VARIANTS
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
    return dict(H2=h2,diagnostic_sha256=row['diagnostic_sha256'],rho_hat=row['rho_hat'])


def verify_diagnostic(row, ids):
    data = load_diagnostic(row, ids)
    scores = check_predictions(row['path'], sha256=row['sha256'], unit=row['unit'],
                               expected_ids=ids)
    margin = data['f0_margin'] + data['delta_margin']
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
        variants = plan['variants'] if d==4 else [MAIN]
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
                rho = record['rho_hat']
                if type(rho) is not float or not 0<=rho<=1 or rho!=receipt['rho_hat']:
                    raise ValueError('invalid rho binding')
                row = dict(path=str(path),unit=key,sha256=record['pin'],source=s,
                           target=t,seed=seed,variant=variant,d=d,model=pin,
                           source_labels_sha256=source['labels'],classes=meta['classes'],
                           curve_sha256=receipt['curve_sha256'],
                           rho_hat=rho,
                           diagnostic_path=str(folder/(variant+'.diagnostics.npz')),
                           diagnostic_sha256=record['diagnostic_sha256'],
                           diagnostics=sha(folder/'diagnostics.json'))
                verify_diagnostic(row,target['ids'])
                rows.append(row)
    frozen = root/'BLIND FREEZE.json'
    save(frozen,dict(status='BLIND FREEZE',plan=plan,roster=meta,rows=rows))
    return sha(frozen)


def summarize(plan,rows,reports):
    summary = {}
    for d,v in sorted({(r['d'],r['variant']) for r in rows}):
        cells = [(r['source'],r['target'],r['seed'],rep['metrics'])
                 for r,rep in zip(rows,reports,strict=True) if (r['d'],r['variant'])==(d,v)]
        summary[f'{d}_{v}'] = aggregate(cells,directions=plan['pairs'],seeds=plan['seeds'])
        subset = [pair for pair in plan['pairs'] if pair[0]==0]
        if subset:
            summary[f'{d}_{v}_usbd'] = aggregate([c for c in cells if c[0]==0],
                                                 directions=subset,seeds=plan['seeds'])
    def acc(v):
        return summary['4_'+v]['overall']['accuracy']
    hypotheses = dict(H1=acc('ttbn_source_gin')-acc('plain_source_gin'),
                      H2=acc('ig_v11_geom_only')-acc('ig_v11_geom_raw_M'),
                      H3={v:acc(MAIN)-acc(v) for v in ('ttbn_im_uniform_geom',
                          'ctrl_conf_gate_im','ctrl_random_gate_im','ctrl_reverse_gate_im')})
    return dict(metrics=summary,hypotheses=hypotheses)


def phase1_gate_report(metrics):
    gates = PLAN['phase1_numeric_gates']
    matched = gates['per_shift_nonnegative_vs']
    reverse = 'ctrl_reverse_gate_im'
    gains = {v:[] for v in [*matched,reverse]}
    stable,better = True,True
    low,high = gates['positive_rate_bounds']
    for shift,old in [('node',58.14),('edge',57.44)]:
        table = metrics[shift]
        main = table['4_'+MAIN]['overall']
        for v in gains:
            gains[v].append(100*(main['accuracy']-table['4_'+v]['overall']['accuracy']))
        bal = table['4_ttbn_source_gin']['overall']['balanced_accuracy']
        stable &= (low<=main['positive_rate']<=high and bal is not None and
                   main['balanced_accuracy'] is not None and main['balanced_accuracy']>bal)
        better &= 100*main['accuracy']-old>=gates['min_gain_pts_over_v1_best_per_shift']-1e-12
    checks = dict(nonnegative=all(min(gains[v])>=0 for v in matched),
                  mean_gain=all(sum(x)/2>=gates['mean_two_shift_min_gain_pts_vs_'+
                                ('reverse' if v==reverse else 'matched')]-1e-12
                                for v,x in gains.items()),stable=stable,over_v1=better)
    return dict(passed=all(checks.values()),checks=checks,node_edge_gain_pts=gains)


def verify_release(root, plan, pin, joint_path, joint_pin):
    """Check the entire confirmation cohort in each scorer before opening labels."""
    confirm = {r['dataset']:r['shifts'] for r in PLAN['dataset_registrations']
               if r['stage']=='phase2_joint_confirm_after_phase1_gate'}
    if plan['dataset'] not in confirm:
        return
    expected = {f'{dataset}_{shift}':(dataset,shift)
                for dataset,shifts in confirm.items() for shift in shifts}
    current = f"{plan['dataset']}_{plan['shift']}"
    if (not joint_path or not joint_pin or current not in expected
            or root.name!=current or joint_path.resolve()!=root.parent/'BLIND FREEZE.json'
            or sha(joint_path)!=joint_pin):
        raise PermissionError('missing or untrusted joint Confirm freeze')
    joint = read(joint_path)
    if (joint.get('status')!='BLIND FREEZE' or not plan.get('approval')
            or joint.get('approval')!=plan['approval'] or set(joint.get('pins',{}))!=set(expected)
            or joint['pins'][current][1]!=pin):
        raise PermissionError('incomplete or inconsistent joint Confirm freeze')
    run_id = plan['id'].removesuffix('_'+current)
    for name,(dataset,shift) in expected.items():
        folder = root.parent/name
        grid = folder/'grid.json'
        frozen = folder/'BLIND FREEZE.json'
        grid_sha,freeze_sha = joint['pins'][name]
        if (not grid.is_file() or not frozen.is_file()
                or sha(grid)!=grid_sha or sha(frozen)!=freeze_sha):
            raise PermissionError('Confirm grid or freeze digest mismatch')
        member = read(frozen)
        cfg = read(grid)
        if (member.get('status')!='BLIND FREEZE' or member.get('plan')!=cfg
                or cfg.get('dataset')!=dataset or cfg.get('shift')!=shift
                or cfg.get('id')!=f'{run_id}_{name}' or cfg.get('approval')!=plan['approval']):
            raise PermissionError('Confirm run identity mismatch')
        units = {unit(cfg['id'],s,t,seed,d,v) for s,t in itertools.permutations(range(4),2)
                 for seed in PLAN['seeds'] for d in (4,8)
                 for v in (VARIANTS if d==4 else [MAIN])}
        rows = member.get('rows',[])
        if len(rows)!=len(units) or {r['unit'] for r in rows}!=units:
            raise PermissionError('incomplete Confirm freeze coverage')


def score(root, pin, out, joint_path=None, joint_pin=None):
    path = root/'BLIND FREEZE.json'
    if sha(path)!=pin:
        raise ValueError('freeze digest')
    frozen = read(path)
    if frozen['status']!='BLIND FREEZE':
        raise ValueError('missing freeze')
    verify_release(root,frozen['plan'],pin,joint_path,joint_pin)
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
        f.write(report_bytes(dict(rows=reports,**summarize(frozen['plan'],rows,reports))))


def main():
    p = argparse.ArgumentParser()
    p.add_argument('root',type=Path)
    p.add_argument('--score',nargs=2,metavar=('PIN','OUTPUT'))
    p.add_argument('--phase1',choices=('score','rescore'))
    p.add_argument('--grid-pin')
    p.add_argument('--frozen-pin')
    p.add_argument('--joint-confirm-freeze',type=Path)
    p.add_argument('--joint-confirm-pin')
    args = p.parse_args()
    root = args.root.resolve()
    if args.phase1:
        joint = root/'BLIND FREEZE.json'
        if sha(joint)!=args.frozen_pin:
            raise ValueError('joint freeze mismatch')
        manifest = read(joint)
        metrics = {}
        for name,(_,pin) in manifest['pins'].items():
            folder = root/name
            summary = read(folder/'summary.json')
            path = folder/args.phase1/'report.json'
            if summary['freeze']!=pin or not summary['rescored'] or sha(path)!=summary['report']:
                raise ValueError('unverified report')
            metrics[summary['plan']['shift']] = read(path)['metrics']
        gate = phase1_gate_report(metrics)
        if manifest['approval'] is None:
            gate.update(passed=False,synthetic=True)
        save(root/(args.phase1+'_gate.json'),gate)
        return
    if args.score:
        return score(root,args.score[0],Path(args.score[1]),
                     args.joint_confirm_freeze,args.joint_confirm_pin)
    plan = read(root/'grid.json')
    if sha(root/'grid.json')!=args.grid_pin:
        raise ValueError('grid mismatch')
    if not args.frozen_pin:
        freeze(root,plan)
        return
    pin = args.frozen_pin
    if sha(root/'BLIND FREEZE.json')!=pin or read(root/'BLIND FREEZE.json')['plan']!=plan:
        raise ValueError('invalid frozen grid')
    verify_release(root,plan,pin,args.joint_confirm_freeze,args.joint_confirm_pin)
    joint_args = (['--joint-confirm-freeze',args.joint_confirm_freeze.resolve(),
                   '--joint-confirm-pin',args.joint_confirm_pin] if args.joint_confirm_freeze else [])
    payloads = []
    for name in ('score','rescore'):
        out = root/name
        out.mkdir()
        run('freeze_and_score',root,'--score',pin,out,*joint_args,cwd=out)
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
            if curve['rho_hat']!=row['rho_hat'] or len(curve['grid'])!=len(curve['net_correction']):
                raise ValueError('source curve changed')
            curves[model.stem] = curve
    save(root/'summary.json',dict(rescored=True,freeze=pin,report=sha(root/'score'/'report.json'),
                                   plan=plan,metrics=reports['metrics'],hypotheses=reports['hypotheses'],J_S=curves))


if __name__=='__main__':
    main()
