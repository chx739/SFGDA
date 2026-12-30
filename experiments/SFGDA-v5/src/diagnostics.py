"""Post-freeze metrics. Only the independent scorer receives target labels."""
from fractions import Fraction as Q

import numpy as np

from .decisions import DEV, SYNTHETIC, DIRECTIONS, mean, group_means
from .edge_adapt import ALIASES, DEFAULT, SRC_GRID, TGT_GRID, PLAN, layout


# USBD KDD 2026 (Tables 2, 5 and 4), and per-cell maxima over all fifteen rows
# of arXiv 2602.08431 Tables 13–16. Integer per thousand in PAIRS order.
PUBLISHED = {'Mutagenicity_node': (751, 720, 651), 'Mutagenicity_edge': (732, 719, 642),
             'NCI1_node': (621, 580, 676), 'NCI1_edge': (634, 577, 694)}
ENVELOPE = {
    'Mutagenicity_node': (751, 720, 652, 726, 738, 669, 735, 776, 652, 674, 776, 751),
    'Mutagenicity_edge': (732, 719, 642, 739, 727, 671, 737, 776, 668, 728, 787, 750),
    'NCI1_node': (621, 587, 685, 743, 657, 685, 748, 655, 672, 737, 610, 652),
    'NCI1_edge': (634, 577, 694, 762, 657, 713, 759, 659, 706, 754, 643, 652),
}


def wins2(y, scores):
    y = np.asarray(y, bool)
    if not y.any() or y.all():
        raise ValueError('single class')
    levels, group = np.unique(scores, return_inverse=True)
    pos = np.bincount(group[y], minlength=len(levels))
    neg = np.bincount(group[~y], minlength=len(levels))
    return int(pos @ (2*np.cumsum(neg)-neg))


def score_counts(y, arrays):
    hard = np.unpackbits(arrays['hard'],axis=1,count=len(y),bitorder='little')
    return [np.sum(hard == y,axis=1).tolist(), [wins2(y,s) for s in arrays['scores']]]


def mechanism(diag):
    main = next(g for g in diag['geometries'] if tuple(g['key']) == DEFAULT[:7])
    j = [x for x in main['jaccard'] if x is not None]
    return dict(norm_quantiles=main['norm_quantiles'], share=main['share'],
                active_degree=float(np.mean(diag['active_degree'])),
                jaccard=float(np.mean(j)) if j else None, boundary_ties=main['boundary_ties'],
                floor_hits=diag['floor_hits'], near_floor=diag['near_floor'],
                spectrum=next(x for x in diag['spectra'] if tuple(x['model']) == DEFAULT[:4]),
                diffusion=diag['diffusion'][diag['default_track']], k0_tie=diag['default_tie'])


def summarize(report, results, keys, decision):
    means = group_means(results)
    idx = {k:i for i,k in enumerate(keys)}
    aliases = {n:means[idx[k]] for n,k in ALIASES.items() if k in idx}
    def delta(a,b):
        return tuple(x-y for x,y in zip(a,b))
    contrasts, marginal, factorial = {}, {}, {}
    for policy, base in [('k0','ctrl_v31_fixed_k0'),('zero','ctrl_v31_single_g')]:
        full = 'V5_default' if policy == 'k0' else 'V5_default_zero'
        if 'ctrl_edge_aff_only_'+policy in aliases:
            factorial[policy] = [aliases[name] for name in
                                 (base,'ctrl_edge_aff_only_'+policy,'ctrl_edge_cls_only_'+policy,full)]
            contrasts['DiD '+policy] = delta(delta(aliases[full],aliases['ctrl_edge_cls_only_'+policy]),
                delta(aliases['ctrl_edge_aff_only_'+policy],aliases[base]))
        if 'ctrl_sym_lap_'+policy in aliases:
            contrasts['sym_1.0 minus rw_1.0 '+policy] = delta(aliases['ctrl_sym_lap_'+policy],
                                                               aliases['ctrl_rw_fixed1_'+policy])
        contrasts['vs k15 '+policy] = delta(aliases[full], aliases['ctrl_v31_k15_'+policy])
    if 'V5_DevBest_All1528' in decision:
        for scope,grid,axes in [('source',SRC_GRID,range(4)),('target',TGT_GRID,range(4,11))]:
            for i in axes:
                for value in sorted({k[i] for k in grid}):
                    rows = [means[idx[k]] for k in grid if k[i] == value]
                    marginal[f"{scope} {PLAN['canonical_key_schema'][i]}={value}"] = tuple(map(mean,zip(*rows)))
    a,b = idx[DEFAULT], idx[ALIASES['ctrl_v31_fixed_k0']]
    track = layout(keys)[2]
    paired = {}
    for seed in range(5):
        diffs = []
        for cells in report.values():
            for c in cells[seed::5]:
                acc,auc = c['counts']
                p,n = c['positive'],c['n']
                diffs.append((Q(acc[a]-acc[b],n),Q(auc[track[a]]-auc[track[b]],2*p*(n-p))))
        paired[f'seed {seed}'] = tuple(map(mean,zip(*diffs)))
    for name in sorted({k.split('_')[0] for k in results}):
        rows = group_means({k:v for k,v in results.items() if k.split('_')[0] != name})
        paired['omit '+name] = delta(rows[a],rows[b])
    return dict(aliases=aliases, factorial=factorial, contrasts=contrasts, marginal=marginal, paired=paired,
                directions={k:[r['mechanism'] for r in cells] for k,cells in report.items()},
                k0_tie_fraction=Q(sum(c['mechanism']['k0_tie'] for cells in report.values()
                                      for c in cells),60*len(report)), published=PUBLISHED, envelope=ENVELOPE)


def markdown(results, decision, joint, diag, means, profile):
    keys = list(map(tuple,joint['keys']))
    primary = keys.index(DEFAULT)
    best = decision.get('V5_DevBest_All1528')
    names = SYNTHETIC if joint['synthetic'] else DEV if joint['phase']==1 else tuple(results)
    lines = ['# EdgeSpecRFF-GDA',decision['status'],
             'Shared domains and seeds. Descriptive paired differences only. Synthetic runs cannot release.',
             'USBD (KDD 2026, K=20) and arXiv Tables 13–16 (15-method envelope) are separate background tracks.']
    def row(label, vals):
        lines.append('| '+' | '.join([label,*vals])+' |')
    def pct(x):
        return '—' if x is None else f'{float(x)*100:.3f}'
    for m, metric in enumerate(('Accuracy','ROC-AUC')):
        lines.extend(['','## '+metric+' (%)',''])
        row('Direction',names)
        row('---',['---']*len(names))
        for i,d in enumerate(DIRECTIONS):
            row(d,[pct(results[b][i][primary][m]) for b in names])
        for label,key in [('V5 unified exploratory best',best),('V5 default',DEFAULT)]:
            row(label,[pct(mean(r[keys.index(key)][m] for r in results[b])) if key else '—' for b in names])
        for label in ('USBD','Relative to USBD','Wins /12'):
            row(label,['—']*len(names))
    for title,ref in [('USBD 0→{1,2,3}',PUBLISHED),('48-task 15-method envelope',ENVELOPE)]:
        lines.extend(['','## '+title,''])
        row('Direction',DEV)
        row('---',['---']*6)
        count = len(next(iter(ref.values())))
        for i,d in enumerate(DIRECTIONS):
            row(d,[pct(Q(ref[b][i],1000)) if b in ref and i<count else '—' for b in DEV])
        row('Background mean',[pct(Q(sum(ref[b]),1000*count)) if b in ref else '—' for b in DEV])
        for label in ('V5 default subset','Delta','Wins'):
            vals = []
            for b in DEV:
                if b not in results or b not in ref:
                    vals.append('—')
                    continue
                x = [r[primary][0] for r in results[b][:count]]
                diff = [v-Q(y,1000) for v,y in zip(x,ref[b])]
                vals.append({'V5 default subset':pct(mean(x)), 'Delta':pct(mean(diff)),
                             'Wins':f'{sum(d>0 for d in diff)}/{count}'}[label])
            row(label,vals)
    for policy, cells in diag['factorial'].items():
        lines.extend(['', '## Classifier × affinity, '+policy+' (Acc / AUC %)', '',
                      '|Classifier|RFF4|RFF4 + main edge|','|---|---|---|'])
        for label, pair in [('Base',cells[:2]),('Edge',cells[2:])]:
            row(label,[' / '.join(map(pct,vals)) for vals in pair])
    for section in ('aliases','contrasts','paired','marginal'):
        lines.extend(['','## '+section,'','|Comparison|Acc (%)|AUC (%)|','|---|---|---|'])
        for label,vals in diag[section].items():
            row(label,list(map(pct,vals)))
    lines.extend(['','## Default mechanism by transfer (seed means)','',
                  '|Benchmark|Direction|R p05|R p50|R p95|Degree|Edge share|Jaccard|ρ|γ|K0 ties|',
                  '|---|---|---|---|---|---|---|---|---|---|---|'])
    def display(values):
        valid = [v for v in values if v is not None]
        return f'{sum(valid)/len(valid):.5g}' if valid else '—'
    for b in names:
        for i,d in enumerate(DIRECTIONS):
            items = diag['directions'][b][5*i:5*i+5]
            row(b,[d,*[display(x['norm_quantiles'][j] for x in items) for j in range(3)],
                   *[display(x[k] for x in items) for k in ('active_degree','share','jaccard')],
                   *[display(x['diffusion'][k] for x in items) for k in ('rho','gamma')],
                   display(x['k0_tie'] for x in items)])
    lines.extend(['',f"Default K0 boundary ties {diag['k0_tie_fraction']}",
                  f"Peak worker RSS {profile['peak_worker_rss_kib']} KiB",''])
    return '\n'.join(lines)
