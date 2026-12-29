import json
import math
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from fractions import Fraction
from pathlib import Path

os.environ['OPENBLAS_NUM_THREADS'] = '1'
os.environ['OMP_NUM_THREADS'] = '1'
os.environ['MKL_NUM_THREADS'] = '1'
os.environ['NUMEXPR_NUM_THREADS'] = '1'

REPO = Path('/root/autodl-tmp/sfgda-v1-dev')
EXP = REPO / 'experiments' / 'SFGDA-v3.1'
sys.path.insert(0, str(EXP))
sys.path.insert(0, str(REPO))

import numpy as np
from scipy import sparse

from sfgda._arrays import graph_ids, read_npz
from sfgda.domain import load_domain
from src import features as ft
from src import specrff_adapt as sa
from src.diagnostics import score_counts

RUN_DIR = Path('/root/autodl-tmp/sfgda-v31-runs/phase1-02')
BENCHES = [
    'Mutagenicity_node', 'Mutagenicity_edge',
    'NCI1_node', 'NCI1_edge',
    'PROTEINS_node', 'PROTEINS_edge',
]
B4 = BENCHES[:4]
B2 = BENCHES[4:]
PAIRS = [(s, t) for s in range(4) for t in range(4) if s != t]
SEEDS = list(range(5))


def extract_target_decomposed(graphs, pkg):
    """Exact copy of features._encode for target inference, returning phi, r_hops, ell, z_global, z_hops."""
    spec = pkg['input_spec']
    enc = pkg['encoder_spec']
    seed = enc['seed']
    phi, _, blocks, direct = ft._encode(
        graphs, spec, ft.MAIN, seed, enc, True, ft.GRAPH_CAP, ft.NODE_CAP
    )
    w = pkg['primal_w']
    b = pkg['primal_b']
    r_hops = [phi[:, h * 1024:(h + 1) * 1024] @ w[h * 1024:(h + 1) * 1024] for h in range(4)]
    ell = phi[:, 4096:] @ w[4096:]
    s0_direct = phi @ w + b
    s0_decomp = b + ell + sum(r_hops)
    max_err = float(np.max(np.abs(s0_direct - s0_decomp)))
    if max_err > 1e-11:
        raise AssertionError(f'Score decomposition mismatch: {max_err}')
    z_global = ft.unit(np.hstack(blocks))
    z_hops = [ft.unit(np.hstack([blocks[2 * h], blocks[2 * h + 1]])) for h in range(4)]
    return s0_direct, b, ell, r_hops, z_global, z_hops


def build_shared_hop_graphs(W, z_hops):
    """Sec 4.4: W^{(h)}_{ij} = H * q_{ijh} * W_{ij} on support of W."""
    coo = W.tocoo(copy=False)
    rows, cols, vals = coo.row, coo.col, coo.data
    n = W.shape[0]
    a_list = []
    for h in range(4):
        c = np.einsum('ij,ij->i', z_hops[h][rows], z_hops[h][cols])
        a_list.append(np.maximum(0.0, c))
    A = np.vstack(a_list)  # (4, nnz)
    denom = A.sum(axis=0)
    Q = np.where(denom > 1e-12, A / np.where(denom > 1e-12, denom, 1.0), 0.25)
    Ws = []
    for h in range(4):
        Wh = sparse.csr_matrix((4.0 * Q[h] * vals, (rows, cols)), shape=(n, n))
        Wh = ((Wh + Wh.T) * 0.5).tocsr()
        Wh.eliminate_zeros()
        Ws.append(Wh)
    return Ws


def trans_matrix(W):
    d = np.asarray(W.sum(axis=1)).ravel()
    inv_d = np.zeros_like(d)
    mask = d > 0
    inv_d[mask] = 1.0 / d[mask]
    return sparse.diags(inv_d) @ W


def run_config_variant(W, s0, b, ell, r_hops, z_hops, top_hops, k, power):
    n = len(s0)
    Ps0, info = sa.smooth(W, s0, 'rw', 'ray_2.0')
    gamma = info['gamma']
    g_rule = repr(gamma)
    P_ell, _ = sa.smooth(W, ell, 'rw', g_rule)
    r_sum = r_hops[0] + r_hops[1] + r_hops[2] + r_hops[3]

    # Shared support hop graphs (Sec 4.4)
    W_shared = build_shared_hop_graphs(W, z_hops)
    ph_rh_s, ph_rsum_s = [], []
    for h in range(4):
        f1, _ = sa.smooth(W_shared[h], r_hops[h], 'rw', g_rule)
        f2, _ = sa.smooth(W_shared[h], r_sum, 'rw', g_rule)
        ph_rh_s.append(f1)
        ph_rsum_s.append(f2)
    s_avg_s = b + P_ell + 0.25 * sum(ph_rsum_s)
    s_match_s = b + P_ell + sum(ph_rh_s)

    # Independent per-hop kNN support (diagnostic bonus)
    W_indep = [sa.affinity(top_hops[h], k, power) for h in range(4)]
    ph_rh_i, ph_rsum_i = [], []
    for h in range(4):
        f1, _ = sa.smooth(W_indep[h], r_hops[h], 'rw', g_rule)
        f2, _ = sa.smooth(W_indep[h], r_sum, 'rw', g_rule)
        ph_rh_i.append(f1)
        ph_rsum_i.append(f2)
    s_avg_i = b + P_ell + 0.25 * sum(ph_rsum_i)
    s_match_i = b + P_ell + sum(ph_rh_i)

    # Diagnostics
    T = trans_matrix(W)
    l1_shared = float(np.mean([np.abs((trans_matrix(Wh) - T).data).sum() / n for Wh in W_shared]))
    l1_indep = float(np.mean([np.abs((trans_matrix(Wh) - T).data).sum() / n for Wh in W_indep]))
    rms_s = float(np.sqrt(np.mean((s_match_s - s_avg_s) ** 2)))
    rms_i = float(np.sqrt(np.mean((s_match_i - s_avg_i) ** 2)))
    rms_s0 = float(np.sqrt(np.mean((s0 - np.mean(s0)) ** 2)))
    hop_stds = [float(np.std(r)) for r in r_hops]
    hop_rhos_s = [sa.rayleigh(W_shared[h], r_hops[h], np.asarray(W_shared[h].sum(axis=1)).ravel()) for h in range(4)]
    hop_rhos_i = [sa.rayleigh(W_indep[h], r_hops[h], np.asarray(W_indep[h].sum(axis=1)).ravel()) for h in range(4)]

    scores = {
        's0_frozen': s0,
        'Ps0_single': Ps0,
        's_avg_shared': s_avg_s,
        's_match_shared': s_match_s,
        's_avg_indep': s_avg_i,
        's_match_indep': s_match_i,
    }
    diag = {
        'gamma': gamma,
        'rho_global': info['rho'],
        'l1_T_shared': l1_shared,
        'l1_T_indep': l1_indep,
        'rms_diff_shared': rms_s,
        'rms_diff_indep': rms_i,
        'rms_s0': rms_s0,
        'hop_stds': hop_stds,
        'hop_rhos_shared': hop_rhos_s,
        'hop_rhos_indep': hop_rhos_i,
    }
    return scores, diag


def synthetic_self_check():
    """Verify exact identities in Sec 4.4-4.5 before touching any real files."""
    from itertools import permutations
    rng = np.random.default_rng(2026)
    n = 40
    z_hops = [ft.unit(rng.standard_normal((n, 32))) for _ in range(4)]
    z_glob = ft.unit(np.hstack(z_hops))
    ids = np.arange(n, dtype=np.int64)
    W = sa.affinity(sa.neighbors(z_glob, ids), 10, 'cos2')
    Ws = build_shared_hop_graphs(W, z_hops)
    # 1) Average edge weight identity
    W_mean = (Ws[0] + Ws[1] + Ws[2] + Ws[3]) * 0.25
    err_w = float(np.max(np.abs((W_mean - W).toarray())))
    assert err_w < 1e-14, f'W mean error {err_w}'
    # 2) Constant preservation
    ones = np.ones(n)
    for Wh in Ws:
        f1, _ = sa.smooth(Wh, ones, 'rw', '1.5')
        assert np.max(np.abs(f1 - ones)) < 1e-13
    # 3) 24-permutation mean == s_avg and covariance identity
    r_hops = [rng.standard_normal(n) for _ in range(4)]
    ell = rng.standard_normal(n)
    b = 0.37
    g = '1.5'
    P_ell, _ = sa.smooth(W, ell, 'rw', g)
    r_sum = sum(r_hops)
    r_bar = 0.25 * r_sum
    # Exact operator application matrix
    Ph_r = [[sa.smooth(Ws[p], r_hops[h], 'rw', g)[0] for h in range(4)] for p in range(4)]
    s_match = b + P_ell + sum(Ph_r[h][h] for h in range(4))
    s_avg = b + P_ell + 0.25 * sum(sa.smooth(Ws[h], r_sum, 'rw', g)[0] for h in range(4))
    perm_scores = [b + P_ell + sum(Ph_r[pi[h]][h] for h in range(4)) for pi in permutations(range(4))]
    err_perm = float(np.max(np.abs(np.mean(perm_scores, axis=0) - s_avg)))
    # Covariance identity: sum_h (P_h - P_bar)(r_h - r_bar)
    P_bar_rh = [0.25 * sum(Ph_r[p][h] for p in range(4)) for h in range(4)]
    P_bar_rbar = 0.25 * sum(P_bar_rh)
    cov_rhs = sum((Ph_r[h][h] - P_bar_rh[h]) - (0.25 * sum(Ph_r[h][u] for u in range(4)) - P_bar_rbar) for h in range(4))
    err_cov = float(np.max(np.abs((s_match - s_avg) - cov_rhs)))
    assert err_perm < 1e-11 and err_cov < 1e-11, (err_perm, err_cov)
    print(f'[SELF-CHECK PASS] err_w={err_w:.2e}, err_perm={err_perm:.2e}, err_cov={err_cov:.2e}', flush=True)


def parity_check_one_cell():
    """Verify our Ps0_single matches archived official sfgda-v31-phase1-02 pred.npz to <1e-12."""
    bname = 'Mutagenicity_node'
    folder = RUN_DIR / bname
    pkg = sa.load_package(folder / 'source_0_0_specrff_main/model.bin',
                          json.loads((folder / 'source_0_0_specrff_main/receipt.json').read_text())['model'])
    roster = json.loads((folder / 'inputs/roster.json').read_text())
    graphs = load_domain(folder / 'inputs/shards/1.npz', sha256=roster['domains'][1]['shard'])
    ids = graph_ids(sorted(g.gid for g in graphs))
    s0, b, ell, r_hops, z_global, z_hops = extract_target_decomposed(graphs, pkg)
    top = sa.neighbors(z_global, ids)
    W10 = sa.affinity(top, 10, 'cos2')
    Ps0, _ = sa.smooth(W10, s0, 'rw', 'ray_2.0')
    pred = np.load(folder / 'blind_0_1_0_specrff_main/pred.npz', allow_pickle=False)
    names = pred['names'].tolist()
    idx_f = names.index('grid/none/0/none/none/0.0')
    idx_10 = names.index('grid/rff_only/10/cos2/rw/ray_2.0')
    err_f = float(np.max(np.abs(s0 - pred['scores'][idx_f])))
    err_10 = float(np.max(np.abs(Ps0 - pred['scores'][idx_10])))
    assert err_f < 1e-13 and err_10 < 1e-12, (err_f, err_10)
    print(f'[PARITY PASS] Mutagenicity_node 0->1 s0 err_frozen={err_f:.2e}, err_k10cos2={err_10:.2e}', flush=True)


def eval_task(args):
    bname, s, t, seed = args
    folder = RUN_DIR / bname
    mpath = folder / f'source_{s}_{seed}_specrff_main/model.bin'
    mpin = json.loads((folder / f'source_{s}_{seed}_specrff_main/receipt.json').read_text())['model']
    pkg = sa.load_package(mpath, mpin)
    roster = json.loads((folder / 'inputs/roster.json').read_text())
    graphs = load_domain(folder / f'inputs/shards/{t}.npz', sha256=roster['domains'][t]['shard'])
    ids = graph_ids(sorted(g.gid for g in graphs))
    s0, b, ell, r_hops, z_global, z_hops = extract_target_decomposed(graphs, pkg)
    top = sa.neighbors(z_global, ids)
    top_hops = [sa.neighbors(zh, ids) for zh in z_hops]

    # Load target labels ONLY for final scoring (zero access above!)
    lbl = np.load(folder / f'inputs/labels/{t}.npz', allow_pickle=False)
    assert np.array_equal(lbl['ids'], ids)
    y = lbl['y']

    out = {'bench': bname, 's': s, 't': t, 'seed': seed, 'n': int(len(y)), 'pos': int(y.sum())}
    for tag, k, power in [('k10c2', 10, 'cos2'), ('k15c1', 15, 'cos1')]:
        W = sa.affinity(top, k, power)
        scores, diag = run_config_variant(W, s0, b, ell, r_hops, z_hops, top_hops, k, power)
        names = np.array(list(scores.keys()))
        mat = np.stack([scores[m] for m in names])
        counts = score_counts(y, {'names': names, 'scores': mat})
        out[tag] = {'counts': counts, 'diag': diag}
    return out


def aggregate_metrics(rows, tag):
    """Exact same aggregation as SFGDA-v3.1 decisions.py: seed-pooled within direction, equal-weighted across directions."""
    mnames = ['s0_frozen', 'Ps0_single', 's_avg_shared', 's_match_shared', 's_avg_indep', 's_match_indep']
    by_bd = {}
    for r in rows:
        key = (r['bench'], r['s'], r['t'])
        by_bd.setdefault(key, []).append(r)

    res = {m: {} for m in mnames}
    for b in BENCHES:
        for m in mnames:
            res[m][b] = {}
        for s, t in PAIRS:
            group = by_bd[(b, s, t)]
            assert len(group) == 5
            tot_n = sum(x['n'] for x in group)
            tot_pairs2 = sum(2 * x['pos'] * (x['n'] - x['pos']) for x in group)
            for m in mnames:
                c_sum = sum(x[tag]['counts'][m][0] for x in group)
                w2_sum = sum(x[tag]['counts'][m][1] for x in group)
                acc = float(Fraction(c_sum, tot_n)) * 100.0
                auc = float(Fraction(w2_sum, tot_pairs2)) * 100.0
                res[m][b][(s, t)] = (acc, auc)
    return res


def load_ext_max():
    data = json.loads((RUN_DIR / 'analysis.json').read_text())
    mkey = 'grid/rff_plus_lin/15/cos1/rw/ray_2.0'
    sdirs = data['benchmarks'][BENCHES[0]][mkey]['directions']
    kmap = {tuple(int(c) for c in k if c.isdigit()): k for k in sdirs}
    diffs_sec23 = {
        (0,1): [6.08, 5.05, 8.71, 4.97],
        (0,2): [0.18, -0.68, 9.09, 7.27],
        (0,3): [1.16, 3.23, -7.78, -16.47],
        (1,0): [3.43, 1.45, 2.16, 1.15],
        (1,2): [3.82, 4.83, 1.51, -2.90],
        (1,3): [-6.81, -3.10, -0.98, -1.39],
        (2,0): [-1.53, -1.76, -2.12, -3.09],
        (2,1): [5.70, 3.23, -0.73, -3.80],
        (2,3): [5.73, 3.91, 3.47, 2.11],
        (3,0): [2.47, -1.14, -1.65, -10.32],
        (3,1): [0.32, -1.97, 4.51, -3.58],
        (3,2): [3.20, 3.71, 6.93, 3.08],
    }
    ext_max = {b: {} for b in B4}
    for p in PAIRS:
        for idx, b in enumerate(B4):
            vdef = round(float(Fraction(data['benchmarks'][b][mkey]['directions'][kmap[p]]['accuracy'])) * 100.0, 2)
            ext_max[b][p] = round(vdef - diffs_sec23[p][idx], 2)
    return ext_max


def report(rows, tag, ext_max):
    res = aggregate_metrics(rows, tag)
    mnames = ['s0_frozen', 'Ps0_single', 's_avg_shared', 's_match_shared', 's_avg_indep', 's_match_indep']
    print(f'\n================ {tag.upper()} (UNREVIEWED DEV PROBE, 72 TASKS / 360 TRANSFERS) ================')
    print(f'{"Method":15s} | {"72 Acc/AUC":13s} | {"48(MN) Acc/AUC":14s} | {"24(P) Acc/AUC":13s} | {"MutN/E":11s} | {"NCI1N/E":11s} | {"PROTN/E":11s} | {"vs_ext15":14s}')
    for m in mnames:
        b_acc = [np.mean([res[m][b][p][0] for p in PAIRS]) for b in BENCHES]
        b_auc = [np.mean([res[m][b][p][1] for p in PAIRS]) for b in BENCHES]
        a72, u72 = np.mean(b_acc), np.mean(b_auc)
        a48, u48 = np.mean(b_acc[:4]), np.mean(b_auc[:4])
        a24, u24 = np.mean(b_acc[4:]), np.mean(b_auc[4:])
        w48 = sum(1 for b in B4 for p in PAIRS if res[m][b][p][0] > ext_max[b][p] + 1e-9)
        print(f'{m:15s} | {a72:6.2f}/{u72:6.2f} | {a48:6.2f}/{u48:6.2f}  | {a24:6.2f}/{u24:6.2f} | {b_acc[0]:5.2f}/{b_acc[1]:5.2f} | {b_acc[2]:5.2f}/{b_acc[3]:5.2f} | {b_acc[4]:5.2f}/{b_acc[5]:5.2f} | {w48:2d}/48 ({w48/4:.2f})')

    print(f'\n--- PAIRED COMPARISONS [{tag}] (72 tasks) ---')
    comps = [
        ('s_match_shared', 'Ps0_single'),
        ('s_match_shared', 's_avg_shared'),
        ('s_avg_shared', 'Ps0_single'),
        ('s_match_indep', 'Ps0_single'),
        ('s_match_indep', 's_avg_indep'),
        ('s_avg_indep', 'Ps0_single'),
        ('s_match_indep', 's_match_shared'),
    ]
    for a, bname in comps:
        for scope, bs in [('72_all', BENCHES), ('48_MN', B4), ('24_PROT', B2)]:
            da = [res[a][b][p][0] - res[bname][b][p][0] for b in bs for p in PAIRS]
            du = [res[a][b][p][1] - res[bname][b][p][1] for b in bs for p in PAIRS]
            wa = sum(x > 1e-12 for x in da); ta = sum(abs(x) <= 1e-12 for x in da); la = sum(x < -1e-12 for x in da)
            wu = sum(x > 1e-12 for x in du); tu = sum(abs(x) <= 1e-12 for x in du); lu = sum(x < -1e-12 for x in du)
            if scope == '72_all' or (a, bname) in [('s_match_shared', 'Ps0_single'), ('s_match_shared', 's_avg_shared'), ('s_match_indep', 'Ps0_single'), ('s_match_indep', 's_avg_indep')]:
                print(f'  {a:15s} - {bname:14s} [{scope:7s}]: dAcc={np.mean(da):+6.3f} (W/T/L={wa:2d}/{ta:2d}/{la:2d}) | dAUC={np.mean(du):+6.3f} (W/T/L={wu:2d}/{tu:2d}/{lu:2d})')

    print(f'\n--- MECHANISM DIAGNOSTICS [{tag}] (mean across 360 transfers) ---')
    ds = [r[tag]['diag'] for r in rows]
    print(f'  mean |T_h - T|_L1/node : shared={np.mean([d["l1_T_shared"] for d in ds]):.4f} | indep={np.mean([d["l1_T_indep"] for d in ds]):.4f}')
    print(f'  mean RMS(s_match-s_avg): shared={np.mean([d["rms_diff_shared"] for d in ds]):.4f} | indep={np.mean([d["rms_diff_indep"] for d in ds]):.4f} | mean RMS(s0)={np.mean([d["rms_s0"] for d in ds]):.4f}')
    print(f'  ratio RMS(diff)/RMS(s0): shared={np.mean([d["rms_diff_shared"]/max(d["rms_s0"],1e-12) for d in ds]):.4f} | indep={np.mean([d["rms_diff_indep"]/max(d["rms_s0"],1e-12) for d in ds]):.4f}')
    h_stds = np.mean([d['hop_stds'] for d in ds], axis=0)
    h_rhos_s = np.mean([d['hop_rhos_shared'] for d in ds], axis=0)
    h_rhos_i = np.mean([d['hop_rhos_indep'] for d in ds], axis=0)
    print(f'  per-hop std(r_h)       : {[round(float(x), 3) for x in h_stds]}')
    print(f'  per-hop rho_h (shared) : {[round(float(x), 3) for x in h_rhos_s]} (global rho={np.mean([d["rho_global"] for d in ds]):.3f}, gamma={np.mean([d["gamma"] for d in ds]):.3f})')
    print(f'  per-hop rho_h (indep)  : {[round(float(x), 3) for x in h_rhos_i]}')


def main():
    t0 = time.perf_counter()
    synthetic_self_check()
    parity_check_one_cell()
    ext_max = load_ext_max()
    jobs = [(b, s, t, seed) for b in BENCHES for s, t in PAIRS for seed in SEEDS]
    print(f'Running {len(jobs)} transfers across 16 CPU workers...', flush=True)
    with ProcessPoolExecutor(max_workers=16) as ex:
        rows = list(ex.map(eval_task, jobs))
    dt = time.perf_counter() - t0
    print(f'Finished {len(rows)} transfers in {dt:.1f}s', flush=True)
    for tag in ('k10c2', 'k15c1'):
        report(rows, tag, ext_max)
    Path('/tmp/v4_decomp_probe_rows.json').write_text(json.dumps(rows))
    print('ALL_V4_PROBE_DONE', flush=True)


if __name__ == '__main__':
    main()