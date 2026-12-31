"""Aggregate-only reports for the registered joint development grid."""
import csv
from io import StringIO
import json

from joint_roster import ANCHORS, GROUPS as FAMILIES, ROW, ROWS, VERSIONS
from src.decisions import (BEFORE, BENCHMARKS, CONTROL, DIRECTIONS, FROZEN, MAIN_GROUPS,
                           PRIMARY, PROFILES, SHARED, mean)
from src.diagnostics import (CROSS, ENVELOPE, KDD, PAIRED, PUBLISHED, ZERO, label, marked,
                             pct, pp, table)


def grid_csv(metrics, ranks, tied_at, splits):
    """One row per identity. Non-eligible rows receive no ranks or tie-group labels."""
    buf = StringIO()
    writer = csv.writer(buf, lineterminator='\n')
    groups = list(metrics[PRIMARY])
    split_cols = [(b, i, b + '_' + m) for b in BENCHMARKS
                  for i, m in enumerate(('accuracy', 'roc_auc')) if i or b in BENCHMARKS[:9]]
    writer.writerow(['condition_id', 'version', 'block', 'eligible_for_family_selection',
                     'aliases', 'key_json', *(p+'_rank' for p in PROFILES), 'OGB24_tie_group',
                     *groups, *(c for _, _, c in split_cols)])
    for k, row in ROWS.items():
        scores = [metrics[k][g] for g in groups] + [splits[b][ROW[k]][m] for b, m, _ in split_cols]
        writer.writerow([k, row.version, row.block, int(row.eligible), '|'.join(row.aliases),
                         json.dumps(row.key, separators=(',', ':')), *(ranks[p].get(k, '') for p in PROFILES),
                         tied_at.get(k, ''), *(f'{float(100*x):.8f}' for x in scores)])
    return buf.getvalue()


def references(results, keys):
    out = {}
    for name, ref in [('KDD12', KDD), ('envelope48', ENVELOPE),
                      ('arXiv_TU36', {b: PUBLISHED[b] for b in BENCHMARKS[6:9]}),
                      ('arXiv_OGB24', {b: PUBLISHED[b] for b in BENCHMARKS[9:]})]:
        m = int(name == 'arXiv_OGB24')
        out[name] = {}
        for k in keys:
            diffs = [results[b][i][ROW[k]][m] - target
                     for b, values in ref.items() for i, target in enumerate(values)]
            out[name][k] = dict(delta=mean(diffs), wins=sum(d > 0 for d in diffs),
                                ties=diffs.count(0), total=len(diffs))
    return out


def fixed_tests(lines, summary):
    decision = summary['decision']
    metrics = summary['metrics']
    lines.extend(['## 预注册比较与历史锚点', '',
                  f"唯一主方法 {PRIMARY}，普通传播对照 {CONTROL}，v6 历史开发最优 {SHARED}。"
                  f"扩展检验 H1 为 **{decision['status']}**。"
                  f"默认方法减普通传播的 TU108 Accuracy 差为 {pp(decision['primary_delta']['TU108_accuracy'])} pp，"
                  f"OGB24 ROC-AUC 差为 {pp(decision['primary_delta']['OGB24_roc_auc'])} pp。"
                  '两项都须严格为正。', '',
                  '原稿检验 H2 要求原 72 方向 Accuracy 同时超过两个 v6 锚点。'
                  + ('两项均通过。' if decision['H2'] else '未满足该条件。')])
    groups = ['legacy72_accuracy', 'MN48_accuracy', 'PROTEINS24_accuracy', 'USBD12_accuracy']
    table(lines, ['主方法相对差（pp）', *groups],
          [[k, *(pp(metrics[PRIMARY][g]-metrics[k][g]) for g in groups)] for k in (CONTROL, SHARED)])
    lines.append('H3 结构检验要求同时超过等容量旧投影、计数和计数加端点均值。'
                 '监督检验要求混合选方向及混合拟合超过其余三种组合。'
                 f'传播交互为传播后差值减传播前差值，即 ({PRIMARY} − {CONTROL}) − ({BEFORE} − {FROZEN})。'
                 '只有传播前存在的优势仅归于表示。')
    table(lines, ['分组', '结构通过', '监督通过', '传播前差（pp）', '传播后差（pp）', '交互（pp）'],
          [[g, '是' if x['structural'] else '否', '是' if x['supervision'] else '否',
            pp(x['before']), pp(x['after']), pp(x['propagation_interaction'])]
           for g, x in decision['H3'].items()])
    lines.append('### 固定配置与 v6.1 的 17 项对照（%）')
    lines.extend(['', 'TU36 为 FRANKENSTEIN 和 DD，OGB24 为 ogbg-molhiv。'
                  '这 17 项沿用 v6.1 固定身份，本轮为搜索中的配对观察。原版裁决不变。'])
    columns = ['legacy72_accuracy', 'legacy72_roc_auc', 'TU36_accuracy', 'TU36_roc_auc',
               'TU108_accuracy', 'TU108_roc_auc', 'OGB24_roc_auc']
    table(lines, ['固定条件', 'ID', *columns],
          [[name, ANCHORS[name], *(pct(metrics[ANCHORS[name]][g]) for g in columns)]
           for name in ('V7_default', 'V6_rank22', *summary['v61'])])
    lines.extend(['### 机制与补充对照（%）', '',
                  f'完整模型的零阈值为 {ZERO}。{CROSS[0]} 固定底座排序并换用完整数量，'
                  f'{CROSS[1]} 固定完整排序并换用底座数量。排序与数量交互等于完整与底座之和减去两项交叉对照之和。'
                  '同一排序的硬判改变不产生 ROC-AUC 增益。'])
    controls = [k for k in metrics if ROWS[k].version == 'v3.1' and not ROWS[k].eligible]
    graph = [k for k in metrics if ROWS[k].block == 'graph']
    table(lines, ['ID', '配置', *MAIN_GROUPS],
          [[k, str(ROWS[k].key), *(pct(metrics[k][g]) for g in MAIN_GROUPS)]
           for k in [PRIMARY, *PAIRED, *controls, *graph]])


def search(lines, summary):
    metrics = summary['metrics']
    decision = summary['decision']
    lines.extend(['## 各版本事后统一选优', '',
                  '仅在各版本登记的候选中排序。legacy72 和 TU108 先按各自 Accuracy，再按同组 ROC-AUC 降序。'
                  'OGB24 只按 ROC-AUC 降序。最后均按原始类型键升序，v4 半径和岭系数保留规范字符串。'
                  '每个视图的一项配置覆盖全部 11 列。不得把这些视图拼接为一项方法。'
                  '旧版对照若入选，按原键解读。所有名次和胜数均在舍入前计算。'])
    cols = ['legacy72_accuracy', 'legacy72_roc_auc', 'TU108_accuracy', 'TU108_roc_auc',
            'OGB24_roc_auc', 'MN48_accuracy', 'PROTEINS24_accuracy']
    rows = []
    for v, winners in decision['winners'].items():
        for profile, k in winners.items():
            rows.append([v, profile, k, *(pct(metrics[k][g]) for g in cols)])
    table(lines, ['版本', '选优范围', 'ID', *cols], rows)
    table(lines, ['版本', '全部', '候选', 'OGB24 首位精确同分组'],
          [[v, str(len(group)), str(sum(ROWS[k].eligible for k in group)),
            '、'.join(decision['OGB24_exact_ties'][v])] for v, group in FAMILIES.items()])
    table(lines, ['统一配置', '原始类型键', '登记块及别名'],
          [[k, str(ROWS[k].key), '、'.join([ROWS[k].block.replace('|', '、'), *ROWS[k].aliases])]
           for k in decision['winner_keys']])
    lines.extend(['GRID.csv 给出每个配置各划分与分组的百分数。三列名次均限于同版本合格候选。'
                  'OGB24_tie_group 为该版本同分组按类型键排列的首个 ID。均值相同不保证逐图分数相同。', ''])


def paired_tables(lines, summary):
    lines.extend(['## 配对差与敏感性（pp）', '',
                  '先按方向平均五个配对种子。标准差为五个种子各自汇总后差值的样本标准差。'
                  'TU 略去同一数据集的全部划分，列出各次留一差值的范围。OGB 只按 Node 和 Edge 分列。'
                  '方向共享源、目标或原图，波动仅作描述。完整逐种子与留一差值见 analysis.json。'])
    for g in (*MAIN_GROUPS, 'TU36_accuracy'):
        lines.append('### ' + g)
        rows = []
        for name, groups in summary['contrasts'].items():
            if g in groups:
                rows.append([name, *_stats(groups[g])])
        table(lines, ['左减右或交互', '均差', '标准差', '胜 / 平 / 负',
                      'Node / Edge' if g == 'OGB24_roc_auc' else '留一范围'], rows)
    lines.extend(['### 各轴配对差', '',
                  '仅在对应完整交叉网格内对齐其他轴，按同一上下文的配置对等权汇总。'
                  'v7 输出对照以全部 160 个修正为配对单位。每格依次给出均差、标准差、方向胜平负，'
                  '以及 TU 留一差值范围或 OGB 的 Node / Edge 差值。'])
    table(lines, ['轴', '水平减参照', '配置对数', *MAIN_GROUPS],
          [[row['axis'], f"{row['level']} − {row['reference']}", str(row['pairs']),
            *['，'.join(_stats(row['contrasts'][g])) for g in MAIN_GROUPS]]
           for row in summary['sensitivity']])


def _stats(x):
    omit = list(x['omit'].values())
    robustness = (pp(min(omit)) + ' 至 ' + pp(max(omit)) if omit
                  else ' / '.join(pp(x['by_split'][b]) for b in BENCHMARKS[9:]))
    return [pp(x['delta']), pct(x['seed_sd']), f"{x['wins']} / {x['ties']} / {x['losses']}", robustness]


def direction_tables(lines, summary):
    data = summary['primary_direction_means']
    lines.extend(['## 十二方向主指标（%）', '',
                  'USBD 交付合成基图并在目标端训练，测试范围也有差异。原文仅作背景对照，尚无同划分复现。'
                  '前六列的十二方向 USBD 复现值缺失，记为 —。后五列为 '
                  '[USBD arXiv](https://arxiv.org/pdf/2602.08431) 表 12、11、10、18、17。'
                  '严格超过对应原文值的得分加粗。表尾差值和胜数对应标题中的配置。', ''])
    shown = []
    for version in VERSIONS:
        default = summary['defaults'][version]
        selected = summary['decision']['winners'][version]
        labels = {default: ['默认']}
        for profile, k in selected.items():
            labels.setdefault(k, []).append(profile+' 事后统一最优')
        for name in ('V5_release', 'V6_rank22', 'V6_devbest'):
            k = ANCHORS[name]
            if ROWS[k].version == version:
                labels.setdefault(k, []).append(name)
        for key, descriptions in labels.items():
            shown.append(key)
            lines.append(f"### {version} · {key} · " + '、'.join(descriptions))
            profile = next((p for p in PROFILES if selected[p] == key), 'legacy72')
            for names, title in [(BENCHMARKS[:6], 'Accuracy'), (BENCHMARKS[6:9], 'Accuracy'),
                                 (BENCHMARKS[9:], 'ROC-AUC')]:
                rows = []
                for i, direction in enumerate(DIRECTIONS):
                    cells = []
                    for b in names:
                        x = data[b][key][i]
                        cells.append(marked(x, PUBLISHED[b][i]) if b in PUBLISHED else pct(x))
                    rows.append([direction, *cells])
                for name, k in [(f'{version} 统一最优（{profile}）', selected[profile]),
                                (version + ' 默认', default)]:
                    rows.append([name, *(pct(mean(data[b][k])) for b in names)])
                base, deltas, wins = [], [], []
                for b in names:
                    if b not in PUBLISHED:
                        base.append('—')
                        deltas.append('—')
                        wins.append('—')
                        continue
                    ref = PUBLISHED[b]
                    values = data[b][key]
                    count = sum(x > v for x, v in zip(values, ref, strict=True))
                    base.append(pct(mean(ref)))
                    deltas.append(pp(mean(values) - mean(ref)))
                    wins.append(f'{count}/12')
                rows.extend([['USBD（十二方向原文）', *base], ['相对 USBD（pp）', *deltas],
                             ['胜出方向', *wins]])
                table(lines, [title, *map(label, names)], rows)
    return shown


def published_tables(lines, summary, shown):
    data = summary['primary_direction_means']
    lines.extend(["## 与 USBD（KDD '26 原文 0→{1,2,3}）逐方向对比（Accuracy %）", '',
                  '沿用全表配置，未按 12 格选参。括号内为相对原文点差（pp），均值行另列严格胜数。'])
    rows = []
    for i, direction in enumerate(DIRECTIONS[:3]):
        rows.append(['USBD '+direction, *(pct(v[i]) for v in KDD.values()), '—', '—', '—'])
        for k in shown:
            cells = []
            for b, ref in KDD.items():
                x = data[b][k][i]
                cells.append(f'{marked(x, ref[i])} ({pp(x-ref[i])})')
            rows.append([k+' '+direction, *cells, '—', '—', '—'])
    baseline = mean(v for col in KDD.values() for v in col)
    rows.append(['USBD 三方向', *(pct(mean(col)) for col in KDD.values()), pct(baseline), '—', '—'])
    for k in shown:
        cells = []
        for b, ref in KDD.items():
            values = data[b][k][:3]
            count = sum(x > y for x, y in zip(values, ref, strict=True))
            x, y = mean(values), mean(ref)
            cells.append(f'{marked(x, y)} ({pp(x-y)}, {count}/3)')
        score = summary['metrics'][k]['USBD12_accuracy']
        wins = summary['references']['KDD12'][k]['wins']
        rows.append([k+' 三方向', *cells, marked(score, baseline), pp(score-baseline), f'{wins}/12'])
    table(lines, ['配置 / 方向', *map(label, KDD), '12 格均值', '相对 USBD（pp）', '胜出'], rows)
    lines.append('## 48 格文献包络线（USBD arXiv 表 13–16）')
    rows = []
    for k in shown:
        ref = summary['references']['envelope48'][k]
        rows.append([k, pct(summary['metrics'][k]['MN48_accuracy']), pp(ref['delta']),
                     f"{ref['wins']}/48"])
    table(lines, ['配置', 'Accuracy（%）', '相对包络线（pp）', '严格胜出'], rows)


def markdown(summary, joint):
    lines = ['# SFGDA v3.1 至 v7 · 六数据集联合开发搜索', '',
             f"运行 {joint['run_id']} 已完成联合盲封存与双进程评分，复算结果逐字节一致。"
             '旧四版每次重新生成 4,647 项，三个 v6 重叠锚点只计一次。'
             'v7 的 482 项复用首轮预测并重新计分，属于同一次观测。', '',
             '覆盖 220 个源单元、660 个迁移、5,129 项配置和 3,385,140 条逻辑评测。'
             '每方向先平均五个种子，再按方向等权汇总。TU 主报 Accuracy、辅助报告 ROC-AUC。'
             'ogbg-molhiv 按连续分数 ROC-AUC 单独判定。DD 仅有 Node。'
             '各划分均用于过往开发或本轮搜索，结果只作开发探索。', '']
    fixed_tests(lines, summary)
    paired_tables(lines, summary)
    search(lines, summary)
    shown = direction_tables(lines, summary)
    published_tables(lines, summary, shown)
    lines.extend(['## 执行成本与退化记录', '',
                  f"旧四版完整拟合 23,540 次，留折拟合 {joint['fits']-23540:,} 次，"
                  f"跳过单类支持折 {joint['skipped']:,} 次。Gram 求解回退原生路径 {joint['fallback']} 次。"
                  f"v4 头状态为 {joint['heads']}。父实验拟合 {joint['parent_fits']:,} 次"
                  f"（含 220 次底座拟合），跳过 {joint['parent_skipped']:,} 个残差槽位。", '',
                  f"中断尝试共 {joint['interrupted']} 次。下表仅统计本轮旧四版成功单元的工作进程累计时间，"
                  '不含中断成本、父实验与评分。多个配置共用拟合和传播，未将耗时重复摊入各配置。'])
    table(lines, ['阶段', '累计进程秒', 'CPU 秒', '单进程峰值 RSS（KiB）'],
          [[phase, f"{r['seconds']:.2f}", f"{r['cpu_seconds']:.2f}", str(r['peak_rss_kib'])]
           for phase, r in joint['resources'].items()])
    return '\n'.join(lines)
