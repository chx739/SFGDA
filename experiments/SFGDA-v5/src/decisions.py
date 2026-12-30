"""Exact paired aggregation and the predeclared R2 release decision."""
from fractions import Fraction as Q
from itertools import permutations

from .edge_adapt import ALIASES, PLAN, roster, layout, ELIGIBLE_KEYS

PAIRS = tuple(permutations(range(4), 2))
DIRECTIONS = [f'{s}→{t}' for s, t in PAIRS]
DEV = tuple(f'{d}_{s}' for d in ('Mutagenicity', 'NCI1', 'PROTEINS') for s in ('node', 'edge'))
SYNTHETIC = tuple(f'Synthetic{i}_{s}' for i in range(3) for s in ('node', 'edge'))
TU = ('FRANKENSTEIN_node', 'FRANKENSTEIN_edge', 'DD_node')
OGB = ('ogbg-molhiv_node', 'ogbg-molhiv_edge')
METRICS = ('accuracy', 'roc_auc')
REQUIRED = ('approved', 'roster_verified', 'authenticated', 'numerically_clean', 'no_retries',
            'joint_complete', 'fresh_success', 'byte_identical', 'auc_parity', 'rescored')


def mean(values):
    values = list(values)
    return None if not values or None in values else sum(values, Q(0))/len(values)



BUDGET = {1: dict(sources=120, transfers=360, logical_rows=550080),
          2: dict(sources=100, transfers=300, logical_rows=6900)}


def aggregate(cells, phase, keys=None):
    keys = keys or roster(phase)
    _, tracks, index = layout(keys)
    if [r['cell'] for r in cells] != [[s,t,i] for s,t in PAIRS for i in range(5)]:
        raise ValueError('missing or repeated transfer')
    rows = []
    for cell in cells:
        n, p = cell['n'], cell['positive']
        den = 2*p*(n-p)
        acc, auc = cell['counts']
        if (type(n) is not int or type(p) is not int or not 0 < p < n
                or len(acc) != len(keys) or len(auc) != len(tracks)
                or any(type(v) is not int or not 0 <= v <= n for v in acc)
                or any(type(v) is not int or not 0 <= v <= den for v in auc)):
            raise ValueError('invalid counts')
        rows.append(([Q(v,n) for v in acc], [Q(v,den) for v in auc]))
    return [[(mean(a[i] for a,u in rows[j:j+5]), mean(u[int(t)] for a,u in rows[j:j+5]))
             for i,t in enumerate(index)] for j in range(0,60,5)]


def group_means(results):
    return [tuple(mean(col) for col in zip(*rows)) for rows in
            zip(*(row for table in results.values() for row in table))]


def gate(metrics, valid):
    table = PLAN['phase1_release_gate']['decision_table']
    if valid is not True:
        return table[0]['verdict']
    fixed = metrics['ctrl_v31_fixed_k0']
    ref = (max(metrics['ctrl_v31_single_g'][0],fixed[0]), *fixed[1:])
    for row in table[1:-1]:
        scores = metrics[row['candidate']]
        if (all(v-r >= Q(d,10000) for v,r,d in zip(scores,ref,(25,20,-50),strict=True))
                and all(scores[0] > metrics[k][0] for k in row['strict_acc_greater_than'])):
            return row['verdict']
    return table[-1]['verdict']


def decide(results, phase, synthetic, counts, evidence):
    if phase == 2:
        return dict(status='CONFIRM_ONLY')
    keys = roster(1)
    valid = (not synthetic and set(results) == set(DEV) and counts == BUDGET[1]
             and all(evidence.get(k) is True for k in REQUIRED))
    means = dict(zip(keys,group_means(results),strict=True))
    prot = group_means({b:results[b] for b in (SYNTHETIC if synthetic else DEV)[-2:]})
    metrics = {name:(*means[key],prot[keys.index(key)][0]) for name,key in ALIASES.items()}
    def rank(k):
        a,u = means[k]
        return -a,-u,k
    return dict(valid=valid, status=gate(metrics,valid), metrics=metrics,
                V5_DevBest_All1528=min(keys,key=rank),
                V5_DevBest_Eligible1526=min(ELIGIBLE_KEYS,key=rank))
