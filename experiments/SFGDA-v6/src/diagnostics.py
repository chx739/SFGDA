"""Post-freeze metrics. Only the independent scorer receives target labels."""
from fractions import Fraction as Q

import numpy as np

from .decisions import DEV, SYNTHETIC, DIRECTIONS, mean, group_means
from .grid import ALIASES, DEFAULT, FULL_GRID, PLAN, layout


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
    """Count correct decisions and twice the number of positive-negative AUC wins."""
    hard = np.unpackbits(arrays['hard'], axis=1, count=len(y), bitorder='little')
    positive = y.astype(bool)
    auc = []
    for scores in arrays['scores']:
        numerator = wins2(positive, scores)
        # Independently locate the ranks of each positive among the negatives.
        neg = np.sort(scores[~positive])
        pos = scores[positive]
        less = np.searchsorted(neg, pos, side='left')
        less_equal = np.searchsorted(neg, pos, side='right')
        if int(less.sum() + less_equal.sum()) != numerator:
            raise ValueError('AUC count mismatch')
        auc.append(numerator)
    return [np.sum(hard == y, axis=1).tolist(), auc]


def mechanism(diag):
    geometry = next(g for g in diag['geometries'] if tuple(g['key']) == DEFAULT[:4])
    return dict(**diag['main'], neighbor_ties=geometry['boundary_ties'][str(DEFAULT[6])])


def difference(left, right):
    return tuple(x - y for x, y in zip(left, right, strict=True))


def paired_deltas(report, results, keys, a, b):
    """Matched differences for all seeds and leave-one-dataset-out sensitivity."""
    track = layout(keys)[2]
    paired = {}
    for seed in range(5):
        diffs = []
        for cells in report.values():
            for cell in cells[seed::5]:
                acc, auc = cell['counts']
                p, n = cell['positive'], cell['n']
                diffs.append((Q(acc[a] - acc[b], n),
                              Q(auc[track[a]] - auc[track[b]], 2 * p * (n - p))))
        paired[f'seed {seed}'] = tuple(map(mean, zip(*diffs)))
    for name in sorted({k.split('_')[0] for k in results}):
        keep = [row for k, table in results.items() if k.split('_')[0] != name for row in table]
        paired['omit ' + name] = tuple(map(mean, zip(*(difference(row[a], row[b]) for row in keep))))
    return paired


def summarize(report, results, keys, decision):
    index = {key: i for i, key in enumerate(keys)}
    means = group_means(results)
    aliases = {name: means[index[key]] for name, key in ALIASES.items()}
    contrasts = {}
    for left, right in [
        ('V6_default', 'ctrl_overlap'), ('V6_default', 'ctrl_ordinary'),
        ('V6_default', 'ctrl_edge'), ('V6_default', 'ctrl_global'),
        ('V6_default', 'ctrl_reverse'), ('V6_default', 'ctrl_half'),
        ('V6_default', 'ctrl_v5_best'), ('V6_default', 'ctrl_frozen'),
        ('V6_default', 'ctrl_zero'), ('ctrl_overlap', 'ctrl_ordinary'),
        ('ctrl_frozen', 'ctrl_v5_frozen'), ('ctrl_ordinary', 'ctrl_v5_best'),
        ('ctrl_v5_shared', 'ctrl_v5_overlap'), ('ctrl_v5_overlap', 'ctrl_v5_best'),
        ('ctrl_release_shared', 'ctrl_release_overlap'),
    ]:
        contrasts[f'{left} − {right}'] = difference(aliases[left], aliases[right])
    contrasts['Δ(shared − overlap), V6 − V5'] = difference(
        contrasts['V6_default − ctrl_overlap'], contrasts['ctrl_v5_shared − ctrl_v5_overlap'])
    factorial = {}
    for groups, width in ((1, 24), (4, 12)):
        for delta in (0.5, 1.):
            key = (groups, width, delta, *DEFAULT[3:])
            factorial[f'L={groups}, p={width}, δ={delta}'] = means[index[key]]
    marginal = {}
    for i, name in enumerate(PLAN['canonical_key_schema']):
        if i == 1:
            continue  # width and groups are paired in the factorial roster
        for value in sorted({k[i] for k in FULL_GRID}):
            rows = [means[index[k]] for k in FULL_GRID if k[i] == value]
            label = f'{name}={value}'
            if i == 0:
                width = next(k[1] for k in FULL_GRID if k[0] == value)
                label += f', width={width}'
            marginal[label] = tuple(map(mean, zip(*rows)))
    paired = paired_deltas(report, results, keys, index[DEFAULT], index[ALIASES['ctrl_overlap']])
    selected = {**ALIASES, 'V6_DevBest': decision['V6_DevBest']}
    names = SYNTHETIC if set(results) == set(SYNTHETIC) else DEV
    subsets = {}
    for name, benchmarks in [('MN48', names[:4]), ('PROTEINS24', names[4:])]:
        for label, key in selected.items():
            scores = [row[index[key]] for b in benchmarks for row in results[b]]
            subsets[name + ' ' + label] = tuple(map(mean, zip(*scores)))
    references = {}
    if decision['valid']:
        for name, ref in [('USBD', PUBLISHED), ('envelope', ENVELOPE)]:
            references[name] = {}
            for label, key in selected.items():
                scores = [results[b][j][index[key]][0] for b in ref for j in range(len(ref[b]))]
                diffs = [s - Q(v, 1000) for s, v in zip(scores, (v for vs in ref.values() for v in vs), strict=True)]
                references[name][label] = dict(accuracy=mean(scores), delta=mean(diffs),
                                               wins=sum(d > 0 for d in diffs), count=len(diffs))
    return dict(aliases=aliases, contrasts=contrasts, marginal=marginal, paired=paired,
                factorial=factorial, subsets=subsets,
                directions={k: [r['mechanism'] for r in cells] for k, cells in report.items()},
                references=references, published=PUBLISHED, envelope=ENVELOPE)


def pct(x):
    return f'{float(x * 100):.2f}'


def delta_pp(delta):
    return f'{float(delta * 100):+.2f}'


def comparison(value, base, suffix=''):
    score = pct(value)
    if value > base:
        score = '**' + score + '**'
    return f'{score} ({delta_pp(value - base)}{suffix})'


def markdown(results, decision, joint, diag, means, profile):
    keys = list(map(tuple, joint['keys']))
    primary = keys.index(DEFAULT)
    best = keys.index(decision['V6_DevBest'])
    names = SYNTHETIC if joint['synthetic'] else DEV
    configs = {'V6 默认': primary, 'V6 统一最优（事后探索）': best}
    lines = ['# Shared Edge Contexts · Phase 1', '',
             f"运行 {joint['run_id']}，裁决 {decision['status']}，双进程评分逐字节相同。", '',
             f'预注册主配置 `{DEFAULT}`。开发搜索在全部 {len(keys)} 项上依次按 72 项等权 Accuracy 降序、'
             f'ROC-AUC 降序和规范键升序选出 `{keys[best]}`。所有方向共用同一配置。', '',
             '先方向内平均 5 个配对种子，再等权平均方向。每组 Node 和 Edge 共享样本。']
    if joint['synthetic']:
        lines += ['', '**合成测试，仅核验流程。**']

    def row(label, values):
        lines.append('| ' + ' | '.join([label, *values]) + ' |')

    for metric, title in enumerate(('Accuracy', 'ROC-AUC')):
        lines += ['', f'## {title} (%)', '']
        for label, i in configs.items():
            lines += [f'### {label}', '']
            row('方向', [name.replace('_', ' ').replace('node', 'Node').replace('edge', 'Edge') for name in names])
            row('---', ['---:'] * len(names))
            for j, direction in enumerate(DIRECTIONS):
                row(direction, [pct(results[b][j][i][metric]) for b in names])
            for tag, column in reversed(list(configs.items())):
                row(tag, [pct(mean(r[column][metric] for r in results[b])) for b in names])
            for tag in ('USBD 同划分复现', '相对 USBD (pp)', '胜出方向 x/12'):
                row(tag, ['—'] * len(names))
            lines.append('')
    if decision['valid']:
        lines += ["## 与 USBD（KDD '26 原文 `0→{1,2,3}`）逐方向对比（Accuracy %）", '',
                  '原文采用合成基图和目标反传。V6 仅交付冻结模型参数与编码配置，目标端零反传。'
                  '以下跨协议数据单列，括号内为点差（pp）及胜出方向数。', '']
        row('方向 / 配置', ['Mutagenicity Node', 'Mutagenicity Edge', 'NCI1 Node', 'NCI1 Edge',
                         '12 格均值', '相对 USBD (pp)', '胜出格数'])
        row('---', ['---:'] * 7)
        for j, direction in enumerate(DIRECTIONS[:3]):
            row('USBD ' + direction, [pct(Q(v[j], 1000)) for v in PUBLISHED.values()] + ['—'] * 3)
            for label, i in configs.items():
                vals = [comparison(results[b][j][i][0], Q(v[j], 1000)) for b, v in PUBLISHED.items()]
                row(label + ' ' + direction, vals + ['—'] * 3)
        bases = [Q(sum(v), 3000) for v in PUBLISHED.values()]
        row('USBD 三方向', [*map(pct, bases), pct(mean(bases)), '—', '—'])
        for label, i in configs.items():
            vals, scores, wins = [], [], 0
            for b, base in zip(PUBLISHED, bases):
                subset = [r[i][0] for r in results[b][:3]]
                count = sum(x > Q(y, 1000) for x, y in zip(subset, PUBLISHED[b]))
                vals.append(comparison(mean(subset), base, f', {count}/3'))
                scores.extend(subset)
                wins += count
            row(label, [*vals, pct(mean(scores)), delta_pp(mean(scores) - mean(bases)), f'{wins}/12'])
        lines += ['', '## 48 项外部 15 方法包络线（USBD arXiv 表 13–16）', '',
                  '|配置|Accuracy (%)|点差 (pp)|胜出方向|', '|---|---:|---:|---:|']
        for name, cell in diag['references']['envelope'].items():
            row(name, [pct(cell['accuracy']), delta_pp(cell['delta']), f"{cell['wins']}/48"])
    for section, label in [('aliases', '注册配置 (%)'), ('contrasts', '配对差值 (pp)'),
                           ('subsets', '分子图 48 项与 PROTEINS 24 项 (%)'),
                           ('factorial', '分组与同跳修正的 2×2 对照 (%)'),
                           ('paired', 'V6 默认减 ctrl_overlap 的稳定性 (pp)'),
                           ('marginal', '全因子网格边际均值 (%)')]:
        lines += ['', '## ' + label, '', '|项目|Accuracy|ROC-AUC|', '|---|---:|---:|']
        fmt = delta_pp if section in ('contrasts', 'paired') else pct
        for tag, pair in diag[section].items():
            row(tag, [fmt(v) for v in pair])
        if section == 'aliases':
            row('V6 统一最优（事后探索）', list(map(pct, means[best])))
    lines += ['', '## 默认机制诊断（方向内种子均值）', '',
              '|划分|方向|平均重叠|零重叠比例|绝对偏移|绝对分数变化|γ|K0 边界平局率|',
              '|---|---|---:|---:|---:|---:|---:|---:|']
    fields = ('mean_overlap', 'zero_overlap_fraction', 'mean_abs_offset', 'mean_shift', 'gamma', 'k0_tie')
    for b in names:
        for j, direction in enumerate(DIRECTIONS):
            items = diag['directions'][b][5*j:5*j+5]
            row(b, [direction, *(f'{sum(x[k] for x in items)/5:.6g}' for k in fields)])
    lines += ['', f"单进程峰值 RSS {profile['peak_worker_rss_kib']} KiB，"
                  f"准备、训练与适配累计 CPU 用时 {profile['cpu_seconds']:.2f} 秒。", '']
    return '\n'.join(lines)
