"""Post-freeze developer diagnostics in exact rate units."""
from fractions import Fraction as Q

from .oracles import SINGLE, mean

FAMILIES = ('hop3_shared_sum', 'hop3_shared_mean', 'solo_hop_sum')
BRANCHES = ('PATH_1_DOMAIN_HOP_TTA', 'PATH_1_INSTANCE_HOP_ROUTING',
            'KILL_DISCRETE_HOP_MENU_PIVOT', 'MIXED_SIGNAL_INSPECT')


def best_frozen(overall, order):
    return max(order, key=lambda k: (overall[k]['accuracy'], overall[k]['roc_auc']))


def instance(row):
    return (row['G'] >= Q(5, 100) and row['polarity'] != 'flat_unsupported'
            and all(x is not None and x >= Q(3, 100)
                    for d in ('compression_extreme', 'expansion_extreme')
                    for i in (0, 2) for x in [row['ex_rate'][d][i]]))


def decide(benchmarks):
    if len(benchmarks) != 6:
        raise ValueError("six benchmarks required")
    if any(b.get('status') == SINGLE for b in benchmarks.values()):
        return dict(decision='INDETERMINATE', reason=SINGLE)
    domain, routing, details = [], [], {}
    for name in FAMILIES:
        rows = [b[name] for b in benchmarks.values()]
        averages = {k: mean(r[k] for r in rows) for k in ('S', 'A', 'C', 'U_adapt')}
        count_s = sum(r['S'] >= Q(2, 100) for r in rows)
        wins = sum(r['V'] > 0 for r in rows)
        if ((count_s >= 4 or averages['S'] >= Q(2, 100))
                and averages['U_adapt'] >= Q(1, 100) and averages['A'] >= Q(1, 100)
                and averages['C'] >= Q(5, 1000) and wins >= 4):
            domain.append(name)
        count_i = sum(map(instance, rows))
        if count_i >= 4:
            routing.append(name)
        count_k = sum(r['U_adapt'] < Q(1, 200) or
                      (r['R_src_share'] is not None and r['R_src_share'] >= Q(4, 5)) for r in rows)
        details[name] = dict(means=averages, s_count=count_s, wins=wins,
                             instance_count=count_i, kill_count=count_k)
    kill_a = all(x['kill_count'] >= 4 for x in details.values())
    kill_b = sum(all(b[f]['V'] <= 0 for f in FAMILIES) for b in benchmarks.values()) >= 4
    branch = 0 if domain else 1 if routing else 2 if kill_a or kill_b else 3
    winners = domain or routing
    return dict(decision=BRANCHES[branch], qualifying=winners, details=details,
                representative=winners[0] if winners else None, kill_a=kill_a, kill_b=kill_b,
                scope='development only, tested frozen experts and 232 float64 menu points')
