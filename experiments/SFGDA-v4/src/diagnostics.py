"""Post-freeze metrics. Only the independent scorer receives target labels."""
from fractions import Fraction as Q
import math

import numpy as np

from .controls import DEFAULT, FROZEN, SINGLE, GROUPED, legal_cuts
from .decisions import DEV, DIRECTIONS, OGB, SYNTHETIC, TU, mean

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
        return None
    levels, group = np.unique(scores, return_inverse=True)
    pos = np.bincount(group[y], minlength=len(levels))
    neg = np.bincount(group[~y], minlength=len(levels))
    return int(pos @ (2*np.cumsum(neg)-neg))


def score_counts(y, arrays):
    y = np.asarray(y)
    scores, hard, names = arrays['scores'], arrays['hard'], arrays['names'].tolist()
    if (y.ndim != 1 or not len(y) or not np.isin(y, (0, 1)).all() or len(names) != len(set(names))
            or scores.shape != (len(names), len(y)) or scores.dtype != np.float64
            or hard.shape != scores.shape or hard.dtype != np.bool_ or not np.isfinite(scores).all()):
        raise ValueError('invalid scoring inputs')
    correct = (hard == y).sum(1)
    ties, positives = (scores == 0.).sum(1), hard.sum(1)
    counts = {name: [int(correct[i]), wins2(y, scores[i]), int(ties[i]), int(positives[i])]
              for i, name in enumerate(names)}
    if (counts[DEFAULT][1] != counts[SINGLE][1] or
            scores[names.index(DEFAULT)].tobytes() != scores[names.index(SINGLE)].tobytes()):
        raise ValueError('V4 and single-g ranking or AUC mismatch')
    return counts


def mechanism(y, arrays, diag):
    """All oracle quantities remain here. No label-selected cut is exported."""
    y = np.asarray(y, np.int64)
    n = len(y)
    names = arrays['names'].tolist()
    f, g = (arrays['scores'][names.index(k)] for k in (FROZEN, SINGLE))
    selected = arrays['hard'][names.index(DEFAULT)]
    k0, k1, k = (int(v.sum()) for v in (f >= 0, g >= 0, selected))
    order = np.argsort(-g, kind='stable')
    acc = int((y == 0).sum())+np.r_[0, np.cumsum(2*y[order]-1)]
    A00 = Q(int(np.sum((f >= 0) == y)), n)
    A01 = Q(int((y == 0).sum()+(2*y[np.argsort(-f, kind='stable')[:k1]]-1).sum()), n)
    A10, A11 = Q(int(acc[k0]), n), Q(int(acc[k1]), n)
    grouped = Q(int((arrays['hard'][names.index(GROUPED)] == y).sum()), n)
    legal = legal_cuts(g)
    ceilings = {}
    for alpha in (.10, .20, .40, 1.):
        cuts = legal[np.abs(legal-k1) <= int(alpha*n)]
        ceilings[f'ceiling_{alpha:.2f}'] = Q(int(acc[cuts].max()), n)
    cuts = np.array(diag['cuts'])
    pred = np.asarray(diag['gain_curve'])
    actual = (acc[cuts]-acc[k1])/n
    rt = float(np.ptp(pred-actual))
    gain, best = Q(int(acc[k]-acc[k1]), n), ceilings['ceiling_0.20']-A11
    optimism = float(pred[cuts == k][0])-float(gain)
    changed = selected != (g >= 0)
    flips, fixed = int(changed.sum()), int(np.sum(changed & (selected == y)))
    if (flips != abs(k-k1) or gain != Q(2*fixed-flips, n) or best < gain
            or float(best-gain) > rt+1.01e-12):
        raise ValueError('inconsistent regret or cut')
    return dict(A00=A00, A01=A01, A10_stable=A10, A10_grouped=grouped, A11=A11,
                d_rank=(A10-A00+A11-A01)/2, d_count=(A01-A00+A11-A10)/2,
                **ceilings, K0=k0, K1=k1, k_sel=k, candidates=len(cuts), moved=int(k != k1),
                all_positive=int(k == n), all_negative=int(k == 0), no_alternative=int(len(cuts) == 1),
                flip_count=flips, corrected=fixed, harmed=flips-fixed, net_correct=2*fixed-flips,
                flip_fraction=Q(flips, n), flip_precision=Q(fixed, flips) if flips else None,
                flip_error_rate=Q(flips-fixed, flips) if flips else None,
                D=gain, D_star=best, regret=best-gain, R_T=rt, optimism_bias=optimism,
                feature_rms=diag['feature_rms'], tie_blocks=diag['tie_blocks'],
                largest_block=diag['largest_block'], has_ties=int(diag['tie_blocks'] > 0))


def diagnostic_summary(cells, providers):
    rows = [c['mechanism'] for c in cells]
    fields = ('A00', 'A01', 'A10_stable', 'A10_grouped', 'A11', 'd_rank', 'd_count',
              'D', 'D_star', 'regret', 'flip_fraction', 'moved', 'all_positive', 'all_negative',
              'no_alternative', 'has_ties', 'tie_blocks', 'candidates', 'K0', 'K1', 'k_sel')
    out = {k: mean(Q(r[k]) for r in rows) for k in (*fields, *(k for k in rows[0] if k.startswith('ceiling_')))}
    out['move_rate'] = out.pop('moved')
    flips = sum(r['flip_count'] for r in rows)
    ratios = [p['margin_ratio'] for p in providers if p['margin_ratio'] is not None]
    out.update(cells=len(rows), recovery=out['D']/out['D_star'] if out['D_star'] > 0 else None,
               flip_count=flips, largest_block=max(r['largest_block'] for r in rows),
               feature_rms=[math.sqrt(sum(r['feature_rms'][j]**2 for r in rows)/len(rows))
                            for j in range(10)],
               margin_ratio=math.fsum(ratios)/len(ratios) if ratios else None,
               degenerate_sources=sum(DEFAULT in p['degenerate'] for p in providers))
    for k in ('corrected', 'harmed', 'net_correct'):
        out[k] = sum(r[k] for r in rows)
    for k in ('R_T', 'optimism_bias'):
        out[k] = math.fsum(r[k] for r in rows)/len(rows)
    for k in ('isotonic_bytes', 'isotonic_knots', 'skipped', 'fits'):
        out[k] = sum(p[k] for p in providers)
    out['flip_precision'] = Q(out['corrected'], flips) if flips else None
    out['flip_error_rate'] = Q(out['harmed'], flips) if flips else None
    return out


def summarize(report, shifts, phase):
    def group(benches):
        return diagnostic_summary([c for b in benches for c in report[b]],
                                  [v for b in benches for v in shifts[b]['providers'].values()])
    out = {b: group([b]) for b in report}
    if phase == 1:
        out['overall'] = group(report)
        out['paired_gain_by_seed'] = [mean(Q(c['mechanism']['D']) for cells in report.values()
                                             for c in cells if c['cell'][2] == i) for i in range(5)]
        out['leave_one_out'] = {d: mean(out[b]['D'] for b in report if b.rsplit('_', 1)[0] != d)
                                for d in sorted({b.rsplit('_', 1)[0] for b in report})}
    else:
        out['TU'], out['OGB'] = group(TU), group(OGB)
    return out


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
    row('V4 统一最优', [pct(mean(values(b, winner))) for b in roster])
    row('V4 默认', [pct(mean(values(b, DEFAULT))) for b in roster])
    row('USBD', [pct(mean(refs[b])) for b in roster])
    for i, title in enumerate(('相对 USBD', '胜出方向')):
        row(title, [compare(b, refs[b])[i] for b in roster])
    lines += ['', '方向、点差与胜出方向均归属 V4 默认。统一最优仅作开发集事后探索。'
              '同划分 USBD 缺测项与未发表项均以 — 表示。', '']
    if metric == 'accuracy' and tuple(roster) in (DEV, SYNTHETIC):
        row('USBD 原文背景（K=20，独立协议）', [b.split('_')[0]+' '+b.split('_')[1].title() for b in DEV])
        lines.append('|---|'+'---:|'*len(DEV))
        published = {b: [Q(x, 1000) for x in PUBLISHED.get(b, ())] for b in DEV}
        for i, key in enumerate(DIRECTIONS[:3]):
            row(key, [pct(published[b][i]) if published[b] else '—' for b in DEV])
        row('USBD 0→{1,2,3}', [pct(mean(published[b])) if published[b] else '—' for b in DEV])
        for title, method in [('V4 默认', DEFAULT), ('V4 统一最优', winner)]:
            if tuple(roster) != DEV:
                continue
            row(title+' 0→{1,2,3}', [pct(mean(values(b, method)[:3])) for b in roster])
            for i, suffix in enumerate(('点差', '胜出方向')):
                row(title+' '+suffix, [compare(b, published[b], method)[i] for b in roster])
        lines += ['', '## 48 项外部包络线', '',
                  '[USBD 长版表 13–16](https://arxiv.org/pdf/2602.08431#page=19) 每项取 15 个方法的最高均值。'
                  '公开协议与本项目不同，以下仅作研发参照。合成数据不与公开论文比较。', '']
        row('方向', ['Mutagenicity Node', 'Mutagenicity Edge', 'NCI1 Node', 'NCI1 Edge'])
        lines.append('|---|'+'---:|'*4)
        gaps = []
        for i, key in enumerate(DIRECTIONS):
            entries = []
            for b, published in ENVELOPE.items():
                ref = Q(published[i], 1000)
                value = values(b, DEFAULT)[i] if b in roster else None
                item = pct(value)
                if value is not None:
                    gaps.append(value-ref)
                    if value > ref:
                        item = '**'+item+'**'
                entries.append(item+' / '+pct(ref))
            row(key, entries)
        row('公开包络线平均', [pct(Q(sum(v), 12000)) for v in ENVELOPE.values()])
        if len(gaps) == 48:
            row('V4 默认平均', [pct(mean(values(b, DEFAULT))) for b in ENVELOPE])
            row('胜出方向', [compare(b, [Q(x, 1000) for x in ref])[1] for b, ref in ENVELOPE.items()])
        lines += ['', '各格为 V4 默认 / 公开包络线，粗体表示严格胜出。']
        if len(gaps) == 48:
            for tolerance in (0, 5, 10):
                wins = sum(d > Q(tolerance, 1000) for d in gaps)
                lines.append(f'- 高出 {tolerance/10:.1f} 个百分点以上的方向为 {wins}/48。')
    return '\n'.join(lines)


def markdown(results, decision, joint, diagnostics, means, costs):
    phase, synth = joint['phase'], joint['synthetic']
    lines = ['# SFGDA-v4 · CutGain-SpecRFF-GDA', '', decision['status'], '',
             f"Phase {phase} · {joint['counts']['sources']} 份源模型 · "
             f"{joint['counts']['transfers']} 次迁移 · {joint['counts']['logical_rows']} 条评测。"
             '方向内先平均五个配对种子，再按方向、基准等权。', '',
             '主方法为 V4_default。Accuracy 按离散类别计算，ROC-AUC 按连续分数计算。'
             'V4 与单图排序的 ROC-AUC 逐迁移一致。', '']
    if synth:
        lines += ['仅供合成验证。资源实测见 summary.json。', '']
    else:
        lines += ['| 阶段 | 累计进程秒 | 单进程峰值 MiB |', '|---|---:|---:|']
        for role in ('prepare', 'train', 'adapt'):
            r = costs[role]
            lines.append(f"| {role} | {r['seconds']:.2f} | {r['peak_rss_kib']/1024:.1f} |")
        lines += ['']
    winner = None
    if phase == 1:
        methods = means['development']
        eligible = [k for k in methods if k == DEFAULT or k.startswith('sens_')]
        winner = max(eligible, key=lambda k: methods[k]['accuracy'])
        lines += [f'统一最优仅比较默认与四项单因素开发探索，按全局平均 Accuracy 选择 {winner}。'
                  '此事后结果不参与放行。', '']
        groups = [('development', SYNTHETIC if synth else DEV, ('accuracy', 'roc_auc'))]
    else:
        groups = [('TU', TU, ('accuracy',)), ('OGB', OGB, ('roc_auc',))]
        lines += ['DD Edge 无可用划分。确认期不再选参。', '']
    for group, roster, metrics in groups:
        for metric in metrics:
            lines += [f'## {group} {metric} (%)', '', comparison_table(results, roster, winner, metric), '']
        lines += ['## 基准等权结果 (%)', '', '| 方法 | Accuracy | ROC-AUC |', '|---|---:|---:|']
        for key, row in means[group].items():
            tag = '开发探索' if key.startswith('sens_') else ''
            lines.append(f"| {key} {tag} | {pct(row.get('accuracy'))} | {pct(row.get('roc_auc'))} |")
        lines += ['', '## 排序、数量与事后上限 (%)', '',
                  '| 基准 | A00 | A01 | A10 稳定 | A10 整组 | A11 | 排序差 | 数量差 | 0.10 | 0.20 | 0.40 | 1.00 |',
                  '|---|'+'---:|'*11]
        benches = (*roster, 'overall' if phase == 1 else group)
        for bench in benches:
            row = diagnostics[bench]
            keys = ('A00', 'A01', 'A10_stable', 'A10_grouped', 'A11', 'd_rank', 'd_count',
                    'ceiling_0.10', 'ceiling_0.20', 'ceiling_0.40', 'ceiling_1.00')
            lines.append('| '+bench+' | '+' | '.join(pct(row[k]) for k in keys)+' |')
        lines += ['', '## 收益与机制 (%)', '',
                  '| 基准 | 净收益 | 受限最优增益 | 兑现比 | 遗憾 | R_T | 乐观偏差 | 移动率 | 改对率 | 误改率 | 同分批次 |',
                  '|---|'+'---:|'*10]
        for bench in benches:
            row = diagnostics[bench]
            keys = ('D', 'D_star', 'recovery', 'regret', 'R_T', 'optimism_bias', 'move_rate',
                    'flip_precision', 'flip_error_rate', 'has_ties')
            lines.append('| '+bench+' | '+' | '.join(pct(row[k]) for k in keys)+' |')
        row = diagnostics[benches[-1]]
        lines += ['', f"共拟合 {row['fits']} 次，跳过 {row['skipped']} 折，"
                  f"主方法退化 {row['degenerate_sources']} 次。每份主模型新增 80 字节，"
                  f"单调回归共 {row['isotonic_knots']} 个节点、{row['isotonic_bytes']} 字节。"
                  '改对率与误改率以全部改判图为分母，分母为零时显示 —。', '',
                  '折外与全源边际尺度比、十维特征 RMS 和逐基准统计见 analysis.json。', '']
    if phase == 1:
        lines += ['## 配对增益（百分点）', '',
                  '种子 0–4 依次为 '+', '.join(map(pct, diagnostics['paired_gain_by_seed']))+'。', '']
        for name, gain in diagnostics['leave_one_out'].items():
            lines.append(f'- 去掉 {name} 后为 {pct(gain)}。')
    return '\n'.join(lines)+'\n'
