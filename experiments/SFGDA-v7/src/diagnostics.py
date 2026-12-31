"""Post-freeze scoring and paired development diagnostics for the V7 run."""
import csv
from fractions import Fraction as Q
from io import StringIO
import json
from pathlib import Path
from statistics import stdev

import numpy as np

from .config import CONTROLS, Config
from .decisions import (AUC_SOURCE, BEFORE, BENCHMARKS, BUDGET, CONTROL, DIRECTIONS,
                        FROZEN, GROUPS, INDEX, MAIN_GROUPS, PRIMARY, PROFILES, ROW_ID,
                        SHARED, SUPERVISION, mean, ranking, typed_key)
from .roster import ELIGIBLE, KEYS, V7_ROWS

RUN = json.loads((Path(__file__).resolve().parents[1] / 'configs/run.json').read_bytes())
if (RUN['primary'] != PRIMARY or RUN['comparator'] != CONTROL or RUN['reference'] != SHARED
        or RUN['frozen'] != FROZEN or any(RUN['budget'][k] != n for k, n in BUDGET.items())):
    raise ValueError('scoring contract does not match run.json')


def reference(field, names, length):
    raw = RUN[field]
    if set(raw) != set(names):
        raise ValueError('incorrect reference benchmarks')
    rows = {name: tuple(Q(v) / 100 for v in raw[name]) for name in names}
    if any(len(row) != length or any(not 0 <= v <= 1 for v in row) for row in rows.values()):
        raise ValueError('incorrect reference column')
    return rows


KDD = reference('usbd_kdd', BENCHMARKS[:4], 3)
PUBLISHED = reference('usbd_published', BENCHMARKS[6:], 12)
ENVELOPE = reference('envelope', BENCHMARKS[:4], 12)
CROSS = (ROW_ID[Config(), 'rank_g0_count_f'], ROW_ID[Config(), 'rank_g_count_f0'])
ABLATIONS = tuple(ROW_ID[Config(feature=name), 'g_fixed_k0'] for name in CONTROLS)
UNSHRUNK = ROW_ID[Config(tau=0), 'g_fixed_k0']
ZERO = ROW_ID[Config(), 'g_zero']
PAIRED = (CONTROL, SHARED, BEFORE, ZERO, UNSHRUNK, *CROSS, *ABLATIONS, *SUPERVISION)


def wins2(y, scores):
    """Twice the number of positive-negative wins, counting each tie once."""
    levels, group = np.unique(scores, return_inverse=True)
    pos = np.bincount(group[y], minlength=len(levels))
    neg = np.bincount(group[~y], minlength=len(levels))
    return int(pos @ (2 * np.cumsum(neg) - neg))


def score_counts(y, arrays):
    """Score each distinct continuous track and every registered hard decision."""
    y = np.asarray(y)
    scores, hard = arrays['scores'], arrays['hard']
    if y.ndim != 1 or not np.array_equal(np.unique(y), [0, 1]):
        raise ValueError('both binary classes required')
    if (scores.shape != (len(KEYS), len(y)) or hard.shape != scores.shape
            or scores.dtype != np.float64 or not np.isfinite(scores).all()
            or hard.dtype != np.uint8 or not np.isin(hard, (0, 1)).all()):
        raise ValueError('invalid score or hard-decision array')

    positive = y.astype(bool)
    numerators = {}
    for key, source in AUC_SOURCE.items():
        row = scores[INDEX[key]]
        if key != source:
            if not np.array_equal(row, scores[INDEX[source]]):
                raise ValueError('readout changed its assigned continuous track')
            continue
        value = wins2(positive, row)
        # Independent rank counting, without quantizing scores or grouping tied values.
        neg = np.sort(row[~positive])
        pos = row[positive]
        less = np.searchsorted(neg, pos, side='left')
        less_equal = np.searchsorted(neg, pos, side='right')
        if int(less.sum() + less_equal.sum()) != value:
            raise ValueError('AUC count mismatch')
        numerators[key] = value
    return [np.sum(hard == y, axis=1).tolist(), [numerators[AUC_SOURCE[k]] for k in KEYS]]


def mechanism(diag):
    return diag['main']


def primary_vectors(report, names, metric):
    """Reconstruct paired seed rates for each selected key from integer counts."""
    out = {k: [Q(0)] * 5 for k in (PRIMARY, *PAIRED)}
    for name in names:
        for cell in report[name]:
            n, p = cell['n'], cell['positive']
            den = n if metric == 0 else 2 * p * (n - p)
            seed = cell['cell'][2]
            for key, values in out.items():
                values[seed] += Q(cell['counts'][metric][INDEX[key]], den * len(names) * 12)
    return out


def paired(report, results, group):
    subset, metric, count = GROUPS[group]
    names = BENCHMARKS[subset]
    vectors = primary_vectors(report, names, metric)
    contrasts = {}
    for target in PAIRED:
        changes = [a - b for a, b in zip(vectors[PRIMARY], vectors[target], strict=True)]
        diffs = [row[INDEX[PRIMARY]][metric] - row[INDEX[target]][metric]
                 for name in names for row in results[name][:count]]
        if mean(changes) != mean(diffs):
            raise ValueError('seed and direction means disagree')
        contrasts[target] = dict(delta=mean(changes), by_seed=changes,
                                 wins=sum(d > 0 for d in diffs), ties=sum(d == 0 for d in diffs),
                                 losses=sum(d < 0 for d in diffs))
    return contrasts


def marginal(metrics):
    """Use only the balanced 144-combination factorial grid."""
    grouped = {}
    for key in ELIGIBLE:
        config, _ = V7_ROWS[key]
        for field in ('bins', 'tau', 'rank_cap', 'lambda_R',
                      'direction_prop_weight', 'fit_prop_weight'):
            label = f'{field}={getattr(config, field)}'
            grouped.setdefault(label, []).append(key)
    return {label: {g: mean(metrics[k][g] for k in members) for g in MAIN_GROUPS}
            for label, members in grouped.items()}


def comparison_keys(decision):
    return tuple(dict.fromkeys((PRIMARY, CONTROL, SHARED, *decision['winners'].values())))


def summarize(report, results, keys, decision):
    if (tuple(keys) != KEYS or set(report) != set(BENCHMARKS)
            or set(results) != set(BENCHMARKS) or not decision['valid']):
        raise ValueError('invalid run or summary roster')
    metrics = decision['metrics']
    comparisons = comparison_keys(decision)
    split_means = {}
    for b in BENCHMARKS:
        split_means[b] = {k: tuple(map(mean, zip(*(row[i] for row in results[b]))))
                          for k, i in INDEX.items()}
    # Dataset-level leave-one-out, omitting both shifts together where present.
    omit = {}
    for dataset in sorted({name.split('_')[0] for name in BENCHMARKS[:9]}):
        keep = [b for b in BENCHMARKS[:9] if b.split('_')[0] != dataset]
        omit[dataset] = mean(split_means[b][PRIMARY][0] - split_means[b][CONTROL][0] for b in keep)
    references = {}
    for label, baseline in [('KDD12', KDD), ('envelope48', ENVELOPE)]:
        references[label] = {}
        for key in comparisons:
            diff = [results[b][i][INDEX[key]][0] - v
                    for b, values in baseline.items() for i, v in enumerate(values)]
            references[label][key] = dict(delta=mean(diff), wins=sum(x > 0 for x in diff))
    mechanisms = {b: [r['mechanism'] for r in cells] for b, cells in report.items()}
    return dict(split_means=split_means, mechanisms=mechanisms, references=references,
                contrasts={g: paired(report, results, g) for g in MAIN_GROUPS},
                marginal=marginal(metrics), omit_TU=omit)


def pct(value):
    return f'{float(100 * value):.2f}'


def pp(value):
    return f'{float(100 * value):+.2f}'


def table(lines, headers, rows):
    lines.extend(['', '| ' + ' | '.join(headers) + ' |', '|---|' + '---:|' * (len(headers) - 1)])
    for row in rows:
        if len(row) != len(headers):
            raise ValueError('incomplete report table')
        lines.append('| ' + ' | '.join(row) + ' |')
    lines.append('')


def label(name):
    dataset, shift = name.rsplit('_', 1)
    return dataset + ' ' + shift.title()


def marked(x, ref):
    return '**' + pct(x) + '**' if x > ref else pct(x)


def direction_tables(lines, results, decision, diag):
    for key in comparison_keys(decision):
        lines.append(f'### {key}')
        for names, metric in [(BENCHMARKS[:6], 0), (BENCHMARKS[6:9], 0), (BENCHMARKS[9:], 1)]:
            lines.append('')
            lines.append('ROC-AUC（%）' if metric else 'Accuracy（%）')
            rows = []
            for i, direction in enumerate(DIRECTIONS):
                values = []
                for b in names:
                    x = results[b][i][INDEX[key]][metric]
                    values.append(marked(x, PUBLISHED[b][i]) if b in PUBLISHED else pct(x))
                rows.append([direction, *values])
            for title, ref in [('V7 统一最优（72 项事后）', decision['winners']['legacy72']),
                               ('V7 默认', PRIMARY)]:
                rows.append([title, *[pct(diag['split_means'][b][ref][metric]) for b in names]])
            base, delta, wins = [], [], []
            for b in names:
                if b not in PUBLISHED:
                    base.append('—')
                    delta.append('—')
                    wins.append('—')
                    continue
                baseline = PUBLISHED[b]
                count = sum(row[INDEX[key]][metric] > v
                            for row, v in zip(results[b], baseline, strict=True))
                base.append(pct(mean(baseline)))
                delta.append(pp(diag['split_means'][b][key][metric] - mean(baseline)))
                wins.append(f'{count}/12')
            rows.extend([['USBD 十二方向原文', *base], [key + ' 相对 USBD（pp）', *delta],
                         [key + ' 胜出方向', *wins]])
            table(lines, ['方向', *map(label, names)], rows)


def kdd_table(lines, results, decision):
    lines.extend(["## 与 USBD（KDD '26 原文 0→{1,2,3}）逐方向对比（Accuracy %）", '',
                  '分数后附带符号的百分点差，三方向均值另附严格胜出格数。'])
    rows = []
    keys = comparison_keys(decision)
    for i, direction in enumerate(DIRECTIONS[:3]):
        rows.append(['USBD ' + direction, *[pct(v[i]) for v in KDD.values()], '—', '—', '—'])
        for key in keys:
            values = []
            for b, baseline in KDD.items():
                score = results[b][i][INDEX[key]][0]
                values.append(f'{marked(score, baseline[i])} ({pp(score - baseline[i])})')
            rows.append([key + ' ' + direction, *values, '—', '—', '—'])
    reference12 = mean(v for row in KDD.values() for v in row)
    rows.append(['USBD 三方向', *[pct(mean(v)) for v in KDD.values()], pct(reference12), '—', '—'])
    for key in keys:
        values, wins = [], 0
        for b, baseline in KDD.items():
            group = [row[INDEX[key]][0] for row in results[b][:3]]
            count = sum(x > y for x, y in zip(group, baseline, strict=True))
            score, ref = mean(group), mean(baseline)
            values.append(f'{marked(score, ref)} ({pp(score - ref)}, {count}/3)')
            wins += count
        overall = decision['metrics'][key]['USBD12_accuracy']
        rows.append([key + ' 三方向', *values, pct(overall), pp(overall - reference12), f'{wins}/12'])
    table(lines, ['配置 / 方向', *map(label, KDD), '12 格均值', '相对 USBD（pp）', '胜出格数'], rows)


def grid_csv(means, decision):
    """Machine-readable macro metrics with independent ranks for each global profile."""
    if not decision['valid'] or decision['metrics'] != means:
        raise ValueError('unverified search table')
    ranks = {p: {k: i for i, k in enumerate(ranking(means, p), 1)} for p in PROFILES}
    buf = StringIO()
    writer = csv.writer(buf, lineterminator='\n')
    writer.writerow(['condition_id', 'eligible', *[name + '_rank' for name in PROFILES], *GROUPS])
    for key in KEYS:
        writer.writerow([key, int(key in ELIGIBLE), *[r.get(key, '') for r in ranks.values()],
                         *[f'{float(100 * means[key][g]):.8f}' for g in GROUPS]])
    return buf.getvalue()


def markdown(results, decision, joint, diag, means, profile):
    if (joint['synthetic'] or not decision['valid'] or tuple(joint['keys']) != KEYS
            or decision['metrics'] != means):
        raise ValueError('report and frozen roster disagree')
    lines = ['# SFGDA-v7 · 六数据集开发实验', '',
             f"运行 `{joint['run_id']}`，预注册 H1 裁决 **{decision['status']}**，"
             '评分与全新进程复算逐字节相同。', '',
             '每个方向先平均五个配对种子，再按方向等权汇总。TU 主报 Accuracy，ogbg-molhiv 单独报告连续分数 ROC-AUC。'
             'DD 仅含 Node。各分组有重复样本，配对波动按种子描述。', '',
             '## 预注册检验', '',
             f"H1（两组均须严格提高）为 {decision['H1']}。{PRIMARY} 减 {CONTROL} 的 TU108 Accuracy "
             f"为 {pp(decision['primary_delta']['TU108_accuracy'])} pp，OGB24 ROC-AUC "
             f"为 {pp(decision['primary_delta']['OGB24_roc_auc'])} pp。"
             f"H2（原 72 项 Accuracy 同时超过 v6 普通传播和历史开发最优）为 {decision['H2']}。", '',
             'H3 在各组内分别检验是否严格超过等容量、计数及计数加均值三个对照，'
             '以及是否严格超过另三种监督组合。交互项取传播后相对底座的增益减传播前相对底座的增益。']
    table(lines, ['指标', '结构', '监督', '传播交互（pp）'],
          [[g, str(row['structural']), str(row['supervision']), pp(row['propagation_interaction'])]
           for g, row in decision['H3'].items()])
    lines.extend(['## 事后统一选优', '',
                  '仅在 144 个主族配置中按各自视图选择，每项覆盖全部划分。'
                  '原 72 项与 TU108 先按 Accuracy 降序，再按同组 AUC 降序。'
                  'OGB24 仅按 ROC-AUC 降序，最后均按类型化配置键升序。'])
    for name, key in decision['winners'].items():
        lines.append(f'- {name} 事后探索 `{key}`，参数 `{typed_key(key)}`。')
    lines.extend(['', 'OGB24 首位精确同分组为 ' + '、'.join(decision['OGB24_exact_ties']) + '。', '',
                  '## 核心配置（%）', '',
                  f'主方法 {PRIMARY}，主基线 {CONTROL}，开发最优锚点 {SHARED}，冻结底座 {FROZEN}。'
                  f'传播前 {BEFORE}，零阈值 {ZERO}，无收缩 {UNSHRUNK}。'])
    display = tuple(dict.fromkeys((*comparison_keys(decision), FROZEN, *PAIRED)))
    table(lines, ['配置', *MAIN_GROUPS, 'legacy72_roc_auc', 'MN48_accuracy', 'PROTEINS24_accuracy'],
          [[k, *[pct(means[k][g]) for g in (*MAIN_GROUPS, 'legacy72_roc_auc',
                                            'MN48_accuracy', 'PROTEINS24_accuracy')]] for k in display])
    for g, pairs in diag['contrasts'].items():
        lines.append('### 配对差值（pp） · ' + g)
        rows = []
        for other, values in pairs.items():
            by_seed = values['by_seed']
            counts = f"{values['wins']} / {values['ties']} / {values['losses']}"
            rows.append([f'{PRIMARY} − {other}', pp(values['delta']), pct(stdev(by_seed)),
                         counts, *map(pp, by_seed)])
        table(lines, ['左减右', '均差', '样本标准差', '胜 / 平 / 负', *map(str, range(5))], rows)
    lines.append('## 全因子边际均值（%）')
    table(lines, ['轴', *MAIN_GROUPS], [[k, *map(pct, row.values())] for k, row in diag['marginal'].items()])
    lines.append('## 固定数量决策下的图参数敏感性（%）')
    graph_rows = []
    for key, (config, readout) in V7_ROWS.items():
        if readout == 'g_fixed_k0' and (key == PRIMARY or (config.neighbors, config.ray_scale) != (10, 2)):
            graph_rows.append([key, str(config.neighbors), str(config.ray_scale),
                               *[pct(means[key][group]) for group in MAIN_GROUPS]])
    table(lines, ['配置', '近邻数', '瑞利系数', *MAIN_GROUPS], graph_rows)
    lines.append('## TU 留一数据集敏感性（主方法减主基准，pp）')
    table(lines, ['略去', 'Accuracy 差'], [[k, pp(v)] for k, v in diag['omit_TU'].items()])
    lines.extend(['## 主指标十二方向（%）', '',
                  'USBD 允许合成基图和目标训练，评测口径存在差异，原文仅作背景参照。'
                  '外部五列采用 [USBD arXiv](https://arxiv.org/pdf/2602.08431) 表 12、11、10、18、17，'
                  '严格胜出加粗。原开发六列的十二方向同划分复现缺项用 —，原文子集另列。', ''])
    direction_tables(lines, results, decision, diag)
    kdd_table(lines, results, decision)
    lines.append('## 48 格文献包络线（USBD arXiv 表 13–16）')
    table(lines, ['配置', 'Accuracy（%）', '相对包络线（pp）', '严格胜出'],
          [[k, pct(means[k]['MN48_accuracy']), pp(v['delta']), f"{v['wins']}/48"]
           for k, v in diag['references']['envelope48'].items()])
    lines.append('## 默认机制诊断（各迁移平均）')
    fields = ('k0', 'base_k0', 'k0_tie', 'gamma', 'zero_supported_fraction',
              'mean_abs_delta', 'mean_abs_delta_g')
    table(lines, ['划分', *fields], [
        [label(b), *[f'{float(mean(item[field] for item in rows)):.6g}' for field in fields]]
        for b, rows in diag['mechanisms'].items()])
    lines.extend([f"单进程峰值 RSS {profile['peak_worker_rss_kib']} KiB。", ''])
    return '\n'.join(lines)
