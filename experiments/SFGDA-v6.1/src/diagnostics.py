"""Scoring, paired comparisons and presentation of predeclared held-out variants."""
from fractions import Fraction as Q
import json
from pathlib import Path
from statistics import stdev

import numpy as np

from .decisions import (BENCHMARKS, CONTROL, DIRECTIONS, GROUPS, PRIMARY, SAME_RANKING,
                        benchmark_order, cell_metrics, mean)
from .methods import KEYS

PLAN = json.loads((Path(__file__).resolve().parents[1] / 'configs/plan.json').read_bytes())
if (tuple(PLAN['keys']) != KEYS or PLAN['primary'] != PRIMARY or PLAN['paired_control'] != CONTROL):
    raise ValueError('scoring plan and fixed comparison disagree')
PUBLISHED = {name: tuple(Q(v) / 100 for v in PLAN['usbd_published'][name]) for name in BENCHMARKS}
if any(len(row) != 12 or any(not 0 <= x <= 1 for x in row) for row in PUBLISHED.values()):
    raise ValueError('USBD reference requires twelve percentages per benchmark')

VERSIONS = (
    ('V31_default', 'V31_devbest'),
    ('V4_default', 'V4_fixed_k0'),
    ('V5_default', 'V5_devbest'),
    ('V6_default', 'V6_devbest'),
)
DISPLAY = tuple(key for pair in VERSIONS for key in pair) + ('V5_release',)
CONTRASTS = (
    (PRIMARY, CONTROL),
    ('V6_devbest', 'V6_devbest_overlap'),
    ('V6_default', 'V5_default'),
    ('V6_default', 'V5_release'),
    ('V6_devbest', 'V5_devbest'),
    ('V5_release', 'V4_fixed_k0'),
    ('V4_default', 'V31_devbest'),
    ('V4_fixed_k0', 'V31_devbest'),
    ('V31_default', 'V31_frozen'),
    ('V5_release', 'V5_release_frozen'),
    ('V6_default', 'V6_frozen'),
)


def wins2(y, scores):
    """Positive-negative wins counted twice, with ties counted once."""
    levels, group = np.unique(scores, return_inverse=True)
    pos = np.bincount(group[y], minlength=len(levels))
    neg = np.bincount(group[~y], minlength=len(levels))
    return int(pos @ (2 * np.cumsum(neg) - neg))


def score_counts(y, arrays):
    y = np.asarray(y)
    scores, hard = arrays['scores'], arrays['hard']
    if y.ndim != 1 or not np.array_equal(np.unique(y), [0, 1]):
        raise ValueError('both binary classes required')
    if (scores.shape != (len(KEYS), len(y)) or hard.shape != scores.shape
            or scores.dtype != np.float64 or not np.isfinite(scores).all()
            or hard.dtype != np.uint8 or not np.isin(hard, (0, 1)).all()):
        raise ValueError('invalid score or hard-decision array')
    for key in SAME_RANKING[1:]:
        if not np.array_equal(scores[KEYS.index(key)], scores[KEYS.index(SAME_RANKING[0])]):
            raise ValueError('V4 ranking mismatch')
    positive = y.astype(bool)
    auc = []
    for row in scores:
        value = wins2(positive, row)
        # Independent rank counting, without grouping tied values.
        neg = np.sort(row[~positive])
        pos = row[positive]
        less = np.searchsorted(neg, pos, side='left')
        less_equal = np.searchsorted(neg, pos, side='right')
        if int(less.sum() + less_equal.sum()) != value:
            raise ValueError('AUC count mismatch')
        auc.append(value)
    return [np.sum(hard == y, axis=1).tolist(), auc]


def mechanism(diag):
    return {name: diag[name] for name in ('v4_k', 'v4_k1', 'v4_k0', 'v4_gain', 'v6_main')}


def seed_means(cells, metric):
    """Keep paired seed vectors for the descriptive sample SD of each contrast."""
    rates = [cell_metrics(c) for c in cells]
    return {key: [mean(row[i][metric] for row in rates[seed::5]) for seed in range(5)]
            for i, key in enumerate(KEYS)}


def paired(left, right, seed_vectors, rows):
    i, j = KEYS.index(left), KEYS.index(right)
    changes = [x - y for x, y in zip(seed_vectors[left], seed_vectors[right], strict=True)]
    diffs = [row[i] - row[j] for row in rows]
    if mean(changes) != mean(diffs):
        raise ValueError('paired aggregation mismatch')
    return dict(delta=mean(changes), by_seed=changes,
                wins=sum(d > 0 for d in diffs), ties=sum(d == 0 for d in diffs),
                losses=sum(d < 0 for d in diffs))


def summarize(report, results, keys, decision):
    names = benchmark_order(results)
    if set(report) != set(names) or tuple(keys) != KEYS:
        raise ValueError('summary roster mismatch')
    splits, seeds, contrasts = {}, {}, {}
    for group, (subset, metric) in GROUPS.items():
        members = names[subset]
        rows = []
        for name in members:
            table = results[name]
            rows.extend([[v[metric] for v in row] for row in table])
            splits[name] = {
                key: tuple(map(mean, zip(*(row[i] for row in table))))
                for i, key in enumerate(KEYS)
            }
            seeds[name] = seed_means(report[name], metric)
        seeds[group] = {
            key: [mean(seeds[name][key][s] for name in members) for s in range(5)]
            for key in KEYS
        }
        for key in KEYS:
            if mean(seeds[group][key]) != decision['metrics'][key][group]:
                raise ValueError('seed means do not match the exact group score')
        contrasts[group] = {f'{a} − {b}': paired(a, b, seeds[group], rows) for a, b in CONTRASTS}
    mechanisms = {b: [r['mechanism'] for r in report[b]] for b in names}
    return dict(split_means=splits, primary_by_seed=seeds, contrasts=contrasts,
                mechanisms=mechanisms, published=PUBLISHED if decision['valid'] else {})


def pct(value):
    return f'{float(100 * value):.2f}'


def pp(value):
    return f'{float(100 * value):+.2f}'


def benchmark_label(name):
    dataset, shift = name.rsplit('_', 1)
    return dataset + ' ' + shift.title()


def table(lines, headers, rows):
    lines.extend(['', '| ' + ' | '.join(headers) + ' |',
                  '|---|' + '---:|' * (len(headers) - 1)])
    for name, values in rows:
        if len(values) != len(headers) - 1:
            raise ValueError('incomplete report table')
        lines.append('| ' + ' | '.join([name, *values]) + ' |')
    lines.append('')


def with_reference(value, reference):
    score = pct(value)
    return '**' + score + '**' if value > reference else score


def compared_scores(values, baseline):
    wins = sum(x > y for x, y in zip(values, baseline, strict=True))
    x, y = mean(values), mean(baseline)
    return f'{with_reference(x, y)} ({pp(x - y)}, {wins}/{len(values)})'


def direction_tables(lines, names, rates, references):
    for key in DISPLAY:
        lines.append(f'### {key}')
        rows = []
        for i, direction in enumerate(DIRECTIONS):
            cells = [with_reference(rates[key][b][i], references[b][i])
                     if references else pct(rates[key][b][i]) for b in names]
            rows.append((direction, cells))
        default, representative = next((p for p in VERSIONS if key in p), VERSIONS[2])
        if key == 'V5_release':
            rows.append((key, [pct(mean(rates[key][b])) for b in names]))
        for label in (representative, default):
            rows.append((label, [pct(mean(rates[label][b])) for b in names]))
        if references:
            rows.extend([
                ('USBD 原文', [pct(mean(references[b])) for b in names]),
                (key + ' 相对原文（pp）',
                 [pp(mean(rates[key][b]) - mean(references[b])) for b in names]),
                (key + ' 胜出方向',
                 [f'{sum(x > y for x, y in zip(rates[key][b], references[b], strict=True))}/12'
                  for b in names]),
            ])
        table(lines, ['方向', *map(benchmark_label, names)], rows)


def published_tables(lines, rates, references):
    lines.append('## 与 USBD 原文 0→{1,2,3} 的逐方向比较')
    lines.append('')
    lines.append('每格括号内为相对原文的百分点差。三方向均值另列胜数。TU 与 OGB 按各自主指标单列。')
    for subset, metric in GROUPS.values():
        names = BENCHMARKS[subset]
        title = 'Accuracy' if metric == 0 else 'ROC-AUC'
        lines.extend(['', f'### {title}（%）'])
        rows = []
        for i, direction in enumerate(DIRECTIONS[:3]):
            base = [references[b][i] for b in names]
            rows.append(('USBD ' + direction, [*map(pct, base), pct(mean(base))]))
            for key in DISPLAY:
                cells = []
                for b in names:
                    x, y = rates[key][b][i], references[b][i]
                    cells.append(f'{with_reference(x, y)} ({pp(x - y)})')
                cells.append(compared_scores([rates[key][b][i] for b in names], base))
                rows.append((key + ' ' + direction, cells))
        base = [v for b in names for v in references[b][:3]]
        rows.append(('USBD 三方向', [pct(mean(references[b][:3])) for b in names] + [pct(mean(base))]))
        for key in DISPLAY:
            cells = [compared_scores(rates[key][b][:3], references[b][:3]) for b in names]
            cells.append(compared_scores([v for b in names for v in rates[key][b][:3]], base))
            rows.append((key + ' 三方向', cells))
        table(lines, ['配置 / 方向', *map(benchmark_label, names), '组均值与胜数'], rows)


def markdown(results, decision, joint, diag, means, profile):
    names = benchmark_order(results)
    if tuple(joint['keys']) != KEYS or decision['metrics'] != means:
        raise ValueError('report and frozen roster disagree')
    lines = ['# SFGDA-v6.1 · 四版本盲测', '',
             f"运行 `{joint['run_id']}`，裁决 **{decision['status']}**。评分与独立复算逐字节一致。",
             f"源端实际拟合 {joint['fits']} 次，跳过 {joint['skipped']} 个单类支持折。",
             '主比较为 V6_default 减 V6_overlap，TU 的 36 个方向平均 Accuracy 和 OGB 的 24 个方向平均 ROC-AUC '
             '均须严格提高。每个方向先平均 5 个配对种子，再对方向等权平均。不同划分可共享原图。',
             '', 'default 为各版本默认设置，devbest 为开发集已选定的统一配置，'
             'V4_fixed_k0 为开发阶段的固定正例数对照，V5_release 为 v5 门控放行配置。'
             '全部配置在本轮评分前锁定。']
    if joint['synthetic']:
        lines.extend(['', '**合成测试，仅核验流程。**'])
    lines.extend(['', '## 主指标与配对种子波动（%）', '',
                  '每列先在每个种子内等权平均全部相应方向，再报告 5 个种子的均值 ± 样本标准差。'
                  'TU 使用 Accuracy，ogbg-molhiv 使用 ROC-AUC。'])
    seeds = diag['primary_by_seed']
    rows = []
    for key in KEYS:
        fields = [f'{pct(mean(seeds[b][key]))} ± {pct(stdev(seeds[b][key]))}'
                  for b in (*names, *GROUPS)]
        rows.append((key, fields))
    table(lines, ['配置', *map(benchmark_label, names), 'TU 36', 'OGB 24'], rows)
    lines.append('### TU 辅助 ROC-AUC（%）')
    table(lines, ['配置', *map(benchmark_label, names[:3])],
          [(key, [pct(diag['split_means'][b][key][1]) for b in names[:3]]) for key in KEYS])
    lines.extend(['## 配对比较（pp）', '',
                  '胜 / 平 / 负按未舍入的方向均值统计。标准差基于五个种子的配对点差，表示种子波动。'])
    for group, title in zip(GROUPS, ('TU Accuracy', 'OGB ROC-AUC'), strict=True):
        lines.append('### ' + title)
        rows = []
        for pair, record in diag['contrasts'][group].items():
            values = record['by_seed']
            counts = f"{record['wins']} / {record['ties']} / {record['losses']}"
            rows.append((pair, [pp(record['delta']), pct(stdev(values)), counts, *map(pp, values)]))
        table(lines, ['左减右', '均值', '标准差', '胜 / 平 / 负', *[f'种子 {i}' for i in range(5)]], rows)
    lines.extend(['## 主指标十二方向（%）', '',
                  'FRANKENSTEIN 和 DD 报 Accuracy，ogbg-molhiv 报 ROC-AUC。仓库仅提供 DD 的 Node 划分。'])
    references = diag['published']
    if references:
        lines.extend(['', 'USBD 原文来自 [arXiv 2602.08431](https://arxiv.org/pdf/2602.08431) '
                      '表 12、11、10、18、17，依次对应下表五列。USBD 允许带标签的合成基图和目标端训练，'
                      '本实验仅传冻结参数并进行无标签推断。交付权限与评估范围存在差异，'
                      '原文结果只作跨协议参照。粗体表示严格超过原文对应值。'])
    else:
        lines.extend(['', '合成流程省略 USBD 文献比较。'])
    lines.append('')
    rates = {key: {name: [row[i][int(j >= 3)] for row in results[name]]
                   for j, name in enumerate(names)} for i, key in enumerate(KEYS)}
    direction_tables(lines, names, rates, references)
    if references:
        published_tables(lines, rates, references)
    lines.extend([f"单进程峰值 RSS {profile['peak_worker_rss_kib']} KiB，"
                  f"准备、训练与适配累计 CPU 用时 {profile['cpu_seconds']:.2f} 秒。", ''])
    return '\n'.join(lines)
