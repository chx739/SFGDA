"""Independent scoring only. No label-derived values enter the blind workers."""
from fractions import Fraction as Q

import numpy as np

from .decisions import DEFAULT, DEV, FIXED, FROZEN, LINEAR, NARROW, OGB, PAIRS, SYNTHETIC, SYM, TU, mean
from .specrff_adapt import grid_name

# USBD (KDD '26), Tables 2, 5 and 4. Accuracy per thousand, context only.
PUBLISHED = {'Mutagenicity_node': (751, 720, 651), 'Mutagenicity_edge': (732, 719, 642),
             'NCI1_node': (621, 580, 676), 'NCI1_edge': (634, 577, 694)}
DIRECTIONS = [f'{s}→{t}' for s, t in PAIRS]


def wins2(y, scores):
    y = np.asarray(y, bool)
    if not y.any() or y.all():
        return None
    levels, group = np.unique(scores, return_inverse=True)
    pos = np.bincount(group[y], minlength=len(levels))
    neg = np.bincount(group[~y], minlength=len(levels))
    return int(pos @ (2*np.cumsum(neg)-neg))


def score_counts(y, arrays):
    y = np.asarray(y)
    scores, names = arrays['scores'], arrays['names'].tolist()
    if (y.ndim != 1 or not len(y) or not np.isin(y, (0, 1)).all() or len(names) != len(set(names))
            or scores.shape != (len(names), len(y)) or scores.dtype != np.float64
            or not np.isfinite(scores).all()):
        raise ValueError('invalid scoring inputs')
    pred = scores >= 0.
    correct = (pred == y).sum(1)
    ties, positives = (scores == 0.).sum(1), pred.sum(1)
    return {name: [int(correct[i]), wins2(y, scores[i]), int(ties[i]), int(positives[i])]
            for i, name in enumerate(names)}


def diagnostic_summary(cells):
    rows = [c['mechanism'] for c in cells]
    flags = [x['gamma_zero_and_saturation_flags'] for x in rows]
    return dict(gamma_zero=sum(int(x[0]) for x in flags), saturated=sum(int(x[1]) for x in flags),
                cells=len(rows), max_components=max(x['active_connected_components'] for x in rows),
                mean_isolate_fraction=sum(x['isolate_fraction'] for x in rows)/len(rows))


def pct(x):
    return '—' if x is None else f'{float(100*x):.2f}'


def comparison_table(results, roster, winner, metric, *, reproduced=None):
    """Only same-split measured values may occupy the primary USBD row."""
    lines = []
    reproduced = reproduced or {}
    titles = [b.rsplit('_', 1)[0]+' '+b.rsplit('_', 1)[1].title() for b in roster]

    def row(title, values):
        lines.append('| '+' | '.join([title, *values])+' |')

    def header(title):
        row(title, titles)
        lines.append('|---|'+'---:|'*len(roster))

    def values(b, method):
        if not method:
            return [None]*12
        return [results[b][method]['directions'][k][metric] for k in DIRECTIONS]

    def compare(b, base, method=DEFAULT):
        scores = values(b, method)[:len(base)]
        if not base or None in base or None in scores:
            return ['—', '—']
        delta = [a-r for a, r in zip(scores, base)]
        return [f'{float(100*mean(delta)):+.2f}', f'{sum(x > 0 for x in delta)}/{len(base)}']

    header('方向')
    refs = {b: [reproduced.get(b, {}).get(k) for k in DIRECTIONS] for b in roster}
    for i, key in enumerate(DIRECTIONS):
        cells = []
        for b in roster:
            score, ref = values(b, DEFAULT)[i], refs[b][i]
            cells.append(f'**{pct(score)}**' if None not in (score, ref) and score > ref else pct(score))
        row(key, cells)
    row('V31 统一最优', [pct(mean(values(b, winner))) for b in roster])
    row('V31 默认', [pct(mean(values(b, DEFAULT))) for b in roster])
    row('USBD', [pct(mean(refs[b])) for b in roster])
    for i, title in enumerate(('相对 USBD', '胜出方向')):
        row(title, [compare(b, refs[b])[i] for b in roster])
    lines += ['', '方向、点差与胜出方向均归属 V31 默认。统一最优为开发集事后探索，确认期沿用锁定键。'
              '同划分 USBD 缺测项与未发表项均以 — 表示。', '']
    if metric == 'accuracy' and tuple(roster) == DEV:
        header('USBD 原文背景（K=20，独立协议）')
        published = {b: [Q(x, 1000) for x in PUBLISHED.get(b, ())] for b in roster}
        for i, key in enumerate(DIRECTIONS[:3]):
            row(key, [pct(published[b][i]) if published[b] else '—' for b in roster])
        row('USBD 0→{1,2,3}', [pct(mean(published[b])) if published[b] else '—' for b in roster])
        for title, method in [('V31 默认', DEFAULT), ('V31 统一最优', winner)]:
            row(title+' 0→{1,2,3}', [pct(mean(values(b, method)[:3])) for b in roster])
            for i, suffix in enumerate(('点差', '胜出方向')):
                row(title+' '+suffix, [compare(b, published[b], method)[i] for b in roster])
    return '\n'.join(lines)


def markdown(results, decision, joint, plan, hypotheses, means, costs):
    phase = joint['phase']
    best = decision.get('V31_DevBest')
    winner = (grid_name(best) if best else None) if phase == 1 else 'V31_DevBest'
    lines = ['# SFGDA-v3.1 · SpecRFF-GDA', '', decision['status'], '',
             f"Phase {phase} · {joint['counts']['fits']} 次拟合 · {joint['counts']['logical_rows']} 条评测 · "
             f"{joint['counts']['grid']} 条网格评测。种子、方向与基准依次等权。", '']
    if joint['synthetic']:
        lines += ['仅用于合成验证，不构成正式科学证据。资源实测见 summary.json。', '']
    else:
        lines += [f"单进程峰值 RSS {costs['peak_worker_rss_kib']/1024:.1f} MiB，"
                  f"准备、训练和盲适配累计 {costs['worker_seconds']:.2f} 进程秒。未重试。", '']
    if phase == 1:
        lines += ['109 组目标端配置，额外拟合为零。仅在有效正式运行中按六基准平均准确率、'
                  '平均 ROC-AUC 降序及类型化键升序选取统一最优。', '']
        groups = [('TU', SYNTHETIC if joint['synthetic'] else DEV, ('accuracy', 'roc_auc'))]
    else:
        groups = [('TU', TU, ('accuracy',)), ('OGB', OGB, ('roc_auc',))]
        lines += ['DD Edge unavailable。TU 与 OGB 分组独立比较。', '']
    for group, roster, metrics in groups:
        for metric in metrics:
            lines += [f'## {group} {metric} (%)', '', comparison_table(results, roster, winner, metric), '']
    if best:
        lines += [f'统一最优锁定键 `{tuple(best)}`。', '']
    for group, methods in means.items():
        lines += [f'## {group} 基准等权均值 (%)', '',
                  '| 方法 | Accuracy | ROC-AUC |', '|---|---:|---:|']
        for name in [DEFAULT, winner, FROZEN, FIXED, SYM, 'ctrl_rff_only_aff',
                     'ctrl_rff_narrow/raw', NARROW, *LINEAR]:
            if name in methods:
                row = methods[name]
                label = 'V31 统一最优' if name == winner else name
                lines.append(f"| {label} | {pct(row.get('accuracy'))} | {pct(row.get('roc_auc'))} |")
        lines.append('')
    if phase == 1 and not joint['synthetic']:
        hist = plan['historical_same_split_gnn_reference']
        lines += ['## SFGDA-v3 历史 GNN 描述性参考（六基准均值）', '',
                  '已核对划分摘要。架构与预算不同，未作显著性检验。', '',
                  '| 方法 | Accuracy % | ROC-AUC % |', '|---|---:|---:|']
        for name, row in hist['pinned_6bench_means'].items():
            lines.append(f"| {name} | {row['accuracy']*100:.4f} | {row['roc_auc']*100:.4f} |")
    lines += ['', '## 假设与消融（点差）', '', 'H2 分列联合变化、固定强度算子变化与自适应变化。'
              '线性原始预测可跨种子完全相同。窄核对照同时移除了线性通道。', '',
              '| 基准 | 假设 | 比较 | Δ Accuracy | Δ ROC-AUC |', '|---|---|---|---:|---:|']
    for bench, table in hypotheses.items():
        for hypothesis, data in table.items():
            for name, gap in ({'frozen': data} if hypothesis == 'H1' else data).items():
                lines.append(f"| {bench} | {hypothesis} | {name} | {pct(gap['accuracy'])} | "
                             f"{pct(gap['roc_auc'])} |")
    return '\n'.join(lines)+'\n'
