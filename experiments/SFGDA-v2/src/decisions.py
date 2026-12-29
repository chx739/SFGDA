"""Locked R3 §5.3. Pair first, then average seeds within direction, then directions."""
from decimal import Decimal
import itertools
import math

MAIN, PLAIN, BASE = 'v2_full', 'ref_plain_gin', 'v2_frozen_full'
SHUFFLED = 'ctrl_p3_shuffled_h'
FIXED = (BASE, 'v2_arm_inv_only', 'v2_arm_ext_var', 'v2_arm_ext_both')
EXTREME = ('0->3', '3->0')
METRIC = dict(acc='accuracy', auc='roc_auc', bacc='balanced_accuracy', ece='ece')


def paired(cells, plan):
    rows = {}
    for c in cells:
        s, t, seed = c['source'], c['target'], c['seed']
        if any(type(i) is not int for i in (s, t, seed)) or (s, t, seed) in rows:
            raise ValueError("duplicate or invalid cell")
        if c['diagnostics']['selected'] not in ('0', 'inv', 'var', 'both'):
            raise ValueError("unknown arm")
        for name in plan['variants']:
            metrics = c['metrics'][name]
            if (not set(METRIC.values()).issubset(metrics)
                    or any(type(v) not in (int, float) or not math.isfinite(v)
                           for v in metrics.values())):
                raise ValueError("undefined paired metric")
        rows[s, t, seed] = c
    expected = {(s, t, seed) for s, t in itertools.permutations(range(4), 2)
                for seed in plan['seeds']}
    if set(rows) != expected:
        raise ValueError("incomplete paired grid")
    return {f'{s}->{t}': [rows[s, t, seed] for seed in plan['seeds']]
            for s, t in itertools.permutations(range(4), 2)}


def delta(c, other, metric='acc'):
    key = METRIC[metric]
    # Use the full serialized precision, including equality at decimal gates.
    return 100*(Decimal(str(c['metrics'][MAIN][key])) - Decimal(str(c['metrics'][other][key])))


def avg(xs):
    values = list(xs)
    return sum(values)/len(values)


def gain(table, other, metric='acc', directions=None):
    return avg(avg(delta(c, other, metric) for c in table[d]) for d in directions or table)


def decision(gates, veto, *, rescored, integrity, authorized):
    if rescored is not True or integrity is not True:
        return 'HOLD'
    if not all(gates[f'gate{i}'] is True for i in range(1, 5)):
        return 'STOP'
    if veto:
        return 'STOP_SIMPLICITY'
    return 'ADVANCE' if authorized is True else 'HOLD'


def phase1_gate_report(results, plan, *, rescored, integrity, authorized):
    if set(results) != {'Mutagenicity_node', 'Mutagenicity_edge'}:
        raise ValueError("incomplete development tasks")
    tables = {k: paired(v['cells'], plan) for k, v in results.items()}
    limits = plan['phase1_numeric_gates']
    checks = {f'gate{i}': {} for i in range(1, 5)}

    def check(i, name, actual, threshold, upper=False):
        limit = Decimal(str(threshold))
        ok = actual <= limit if upper else actual >= limit
        checks[f'gate{i}'][name] = dict(value=float(actual), threshold=threshold, passed=ok)

    def both(other, metric='acc'):
        return avg(gain(t, other, metric) for t in tables.values())

    for name, table in tables.items():
        for other, key in [(PLAIN, 'plain'), ('ref_frozen_joint', 'joint'),
                           ('ctrl_sum2_bn_matched', 'sum2_bn')]:
            rule = 'gate1_min_vs_'+('ref_' if key != 'sum2_bn' else '')+key+'_per_shift'
            for m, limit in limits[rule].items():
                check(1, f'{name}/{other}/{m}', gain(table, other, m), limit)
        for other in FIXED:
            check(1, f'{name}/{other}', gain(table, other),
                  limits['gate1_min_vs_all_fixed_arms_per_shift_acc'])
        for d in EXTREME:
            for m, limit in limits['gate2_extreme_each_min_vs_plain'].items():
                check(2, f'{name}/{d}/{m}', gain(table, PLAIN, m, [d]), limit)
            joint = sum(delta(c, PLAIN) > 0 and delta(c, PLAIN, 'auc') > 0 for c in table[d])
            check(2, f'{name}/{d}/positive_seeds', joint, limits['gate2_extreme_each_min_sync_seeds_of_5'])
        for m, limit in limits['gate2_extreme_mean_min_vs_plain'].items():
            check(2, f'{name}/extreme/{m}', gain(table, PLAIN, m, EXTREME), limit)
        near = limits['gate3_near_max_drop_vs_plain']
        for d in table:
            for m, limit in limits['gate3_any_dir_max_drop_vs_plain'].items():
                value = gain(table, PLAIN, m, [d])
                check(3, f'{name}/{d}/{m}', value, limit)
                if d in near['directions']:
                    check(3, f'{name}/{d}/near/{m}', value, near[m])
            check(3, f'{name}/{d}/frozen', gain(table, BASE, directions=[d]),
                  limits['gate3_any_dir_max_drop_vs_v2_frozen_acc'])
        check(3, f'{name}/bacc', gain(table, PLAIN, 'bacc'), 0)
        check(3, f'{name}/ece', gain(table, PLAIN, 'ece'),
              limits['gate3_max_ece_increase_vs_plain'], upper=True)
        triggers = {d: [c for c in rows if c['diagnostics']['selected'] != '0']
                    for d, rows in table.items()}
        for d in EXTREME:
            check(4, f'{name}/{d}/triggers', len(triggers[d]), limits['gate4_min_extreme_triggers_of_5'])
        active = list(itertools.chain.from_iterable(triggers.values()))
        check(4, f'{name}/triggers', len(active), limits['gate4_min_triggers_per_shift'])
        success = sum(delta(c, BASE) >= 0 and delta(c, BASE, 'auc') >= 0 for c in active)
        check(4, f'{name}/joint_nonnegative', Decimal(success)/max(1, len(active)),
              limits['gate4_min_joint_nonnegative_rate'])
        check(4, f'{name}/worst', min((delta(c, BASE) for c in active), default=0),
              -limits['gate4_max_single_trigger_acc_loss'])
    for other in FIXED:
        check(1, other, both(other), limits['gate1_min_vs_all_fixed_arms_two_shift_mean_acc'])
    for other in (SHUFFLED, 'ctrl_p3_fixed_prior'):
        check(4, other, both(other), limits['gate4_min_vs_shuffled_and_fixed_prior_two_shift_acc'])
    check(4, 'direct_h', both('ctrl_p3_direct_h'), limits['gate4_min_vs_direct_h_two_shift_acc'])
    claims = {v: both(v) >= Decimal('.15') for v in ('ctrl_p3_signed_only', 'ctrl_p3_mle_point',
                                                      'ctrl_p3_no_rank_guard', 'ctrl_p3_m0_only')}
    gates = {g: all(x['passed'] for x in rows.values()) for g, rows in checks.items()}
    veto = all(both('ref_plain_p3', m) <= 0 for m in ('acc', 'auc'))
    action = decision(gates, veto, rescored=rescored, integrity=integrity, authorized=authorized)
    return dict(checks=checks, gates=gates, simplicity_veto=veto, component_claims=claims,
                passed=action == 'ADVANCE', decision=action)


def phase2_confirm(results, plan):
    expected = {f"{reg['dataset']}_{shift}" for reg in plan['dataset_registrations']
                if reg['stage'].startswith('phase2') for shift in reg['shifts']}
    if set(results) != expected or len(results) != 4:
        raise ValueError("incomplete confirmation tasks")
    tables = {k: paired(v['cells'], plan) for k, v in results.items()}
    limits = plan['phase2_confirm_criteria']
    checks = dict(
        positive=sum(gain(t, PLAIN) > 0 and gain(t, PLAIN, 'auc') > 0 for t in tables.values())
                 >= limits['min_tasks_positive_acc_and_auc_vs_plain'],
        protected=min(gain(t, PLAIN) for t in tables.values())
                  >= Decimal(str(limits['max_single_task_acc_drop_vs_plain'])),
        shuffled_nonnegative=sum(gain(t, SHUFFLED) >= 0 for t in tables.values())
                             >= limits['min_tasks_nonnegative_acc_vs_shuffled_h'])
    for other, key in ((BASE, 'v2_frozen'), (SHUFFLED, 'shuffled_h')):
        for m, limit in limits['min_4task_mean_vs_'+key].items():
            checks[f'{key}_{m}'] = avg(gain(t, other, m) for t in tables.values()) >= limit
    return dict(passed=all(checks.values()), checks=checks,
                task_deltas={k: {other: {m: float(gain(t, other, m)) for m in ('acc', 'auc')}
                                   for other in (PLAIN, BASE, SHUFFLED)} for k, t in tables.items()})
