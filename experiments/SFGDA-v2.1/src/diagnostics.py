"""Label-free measurements, plus a complete-case direction screen for the scorer."""
import math

import numpy as np
from scipy.stats import rankdata
import torch

from .model import EPS, SOLO, capture, margin, margins, pack, primary
from .oracles import PAIRS, direction, metrics
from .preprocessing import canonicalize, encode, replicate, tokens

DRIFT = ('plain_last_sum', 'plain_jk_sum', 'hop3_shared_sum', 'hop3_shared_mean', *SOLO[:2])
PROBES = ('plain_jk_homog_sum', 'dual_last_aux', 'dual_jk_aux')


def structure(graphs):
    sizes = [(g.num_nodes, len(canonicalize(g)[0])) for g in graphs]
    if not sizes:
        raise ValueError("empty domain")
    n = len(sizes)
    return dict(num_graphs=n, mean_num_nodes=sum(v for v, _ in sizes)/n,
                mean_canonical_edges=sum(e for _, e in sizes)/n,
                mean_degree=math.fsum(2*e/v for v, e in sizes)/n,
                mean_density=math.fsum(2*e/(v*(v-1)) if v > 1 else 0. for v, e in sizes)/n)


def polarity(domains, shift):
    field = {'node': 'mean_num_nodes', 'edge': 'mean_canonical_edges'}[shift]
    if len(domains) != 4:
        raise ValueError("expected four domains")
    order = sorted(range(4), key=lambda i: (domains[i][field], i))
    low, high = order[0], order[-1]
    flat = domains[low][field] == domains[high][field]
    return dict(status='flat_unsupported' if flat else 'supported', order=order,
                compression_extreme=None if flat else direction((high, low)),
                expansion_extreme=None if flat else direction((low, high)))


def centered(values):
    x = np.log(np.array(values, dtype=np.float64) + 1e-6)
    return (x - np.median(x)).tolist()


def moments(a, bn):
    a = a.double()
    var, mu = torch.var_mean(a, dim=0, correction=0)
    src, ref = bn.running_mean.double(), bn.running_var.double()
    if not torch.isfinite(mu).all() or not torch.isfinite(var).all():
        raise ValueError("invalid activation moments")
    shift = float(((mu-src).square()/(ref+bn.eps)).mean().sqrt())
    ratio = float(((var.sum()+bn.eps)/(ref.sum()+bn.eps)).sqrt())
    return shift, ratio, var, mu, src, ref


def node_drift(a, bn, sizes):
    shift, ratio, var, _, src, ref = moments(a, bn)
    geom = float((((var+bn.eps)/(ref+bn.eps)).log().mean()/2).exp())
    row = dict(mu_l=shift, r_geom_l=geom, r_agg_l=ratio, zero_var_channels=int((var == 0).sum()))
    sq = ((a.double()-src)/(ref+bn.eps).sqrt()).square()
    for key, x in [('clip', sq.clamp_max(25.0)), ('raw', sq)]:
        rms = np.array([float(v.mean().sqrt()) for v in x.split(sizes)])
        row[f'med_{key}_l'] = float(np.median(rms))
        row[f'mean_{key}_l'] = float(rms.mean())
    return row


def graph_drift(a, bn, graphs, items):
    shift, ratio, _, mu, _, _ = moments(a, bn)
    row = dict(mu_G=shift, r_G=ratio, abs_log_r_G=abs(math.log(ratio)))
    scatter = (a.double()-mu).square().sum(dim=1).tolist()
    total = math.fsum(scatter)
    k = max(1, math.ceil(len(graphs)/100))
    if total == 0:
        row['null_reason'] = 'zero_total_scatter'
    for name, key in [('scatter', lambda i: (-scatter[i], graphs[i].gid)),
                      ('size', lambda i: (-graphs[i].num_nodes, -len(items[i][1]), graphs[i].gid))]:
        indices = sorted(range(len(graphs)), key=key)[:k]
        row[f'{name}_leverage_top1pct'] = math.fsum(scatter[i] for i in indices)/total if total else None
    return row


def probe_summary(m, copied, norm):
    if not all(np.isfinite(x).all() for x in (m, copied, norm)) or (norm < 0).any():
        raise ValueError("invalid probe")
    return dict(n=len(m), flip_count=int(np.count_nonzero((m >= 0) != (copied >= 0))),
                min_abs_margin=float(np.abs(m).min()), max_abs_delta=float(np.abs(m-copied).max()),
                sub_eps_count=int(((norm > 0) & (norm < EPS)).sum()))


@torch.no_grad()
def infer(model, spec, graphs, kind, device='cpu'):
    model.eval()
    items = [encode(g, spec, device) for g in graphs]
    sizes = [g.num_nodes for g in graphs]
    vocab = set(spec['vocab_tokens'])
    oov = sum(int(v) not in vocab for g in graphs for v in tokens(g))
    audit = dict(token_oov_rate=oov/sum(sizes))
    nodes = [layer[-1] for layer in model.encoder.layers]
    bns = model.graph_bns()
    taps = nodes + bns if kind in DRIFT else []
    if kind in PROBES:
        l2 = model.head.inv.l2 if kind.startswith('dual') else model.head.l2
        taps.append(l2)
    with capture(taps) as activations:
        z = model.outputs(pack(items))
    ms = margins(z)
    raw = (torch.stack([ms[f'head_{i}'] for i in (1, 2, 3)], dim=1)
           if 'unif' in ms else primary(ms)).cpu().numpy()
    probe = None
    if kind in DRIFT:
        layers = [node_drift(activations[m], m, sizes) for m in nodes]
        if len(layers) == 3:
            for row, e in zip(layers, centered([r['med_clip_l'] for r in layers]), strict=True):
                row['e_l'] = e
        audit['nodes'] = layers
        audit['graph'] = {f'head_{i}': graph_drift(activations[m], m, graphs, items)
                          for i, m in enumerate(bns, 1)}
    if kind in PROBES:
        key = 'inv' if kind.startswith('dual') else 'primary'
        copy = model.outputs(pack([replicate(item, 4) for item in items]))
        probe = dict(m=ms[key].cpu().numpy(), copied=margin(copy[key]).cpu().numpy(),
                     norm=activations[l2].double().norm(dim=1).cpu().numpy())
        audit['copy_probe'] = probe_summary(**probe)
    return raw, audit, probe


def spearman(rows):
    """Each row contains all three paired observations for one direction."""
    valid = []
    for xs, ys in rows:
        if len(xs) == len(ys) == 3 and None not in xs and None not in ys:
            valid.append((float(sum(xs)/3), float(sum(ys)/3)))
    out = dict(valid_count=len(valid), rho=None)
    if len(valid) < 3:
        return dict(out, null_reason='insufficient_directions')
    x, y = np.asarray(valid).T
    if not np.isfinite(valid).all():
        raise ValueError("nonfinite screen")
    if np.ptp(x) == 0 or np.ptp(y) == 0:
        return dict(out, null_reason='constant_vector')
    out['rho'] = float(np.corrcoef(rankdata(x, method='average'), rankdata(y, method='average'))[0, 1])
    return out


def screen(family, data, audits, oracle):
    """Exploratory only. Direction correlations cannot establish graph-level routing."""
    result = {}
    for i in range(3):
        observations = []
        for d in PAIRS:
            rows = []
            for seed in range(3):
                key = (*d, seed)
                y, raw = data[key]
                record = oracle['directions'][direction(d)]['cells'][seed]
                if family == 'solo_hop_sum':
                    members = [audits[key][name] for name in SOLO]
                    node = members[i]['nodes'][-1]
                    graph = members[i]['graph']['head_1']
                    e = centered([a['nodes'][-1]['med_clip_l'] for a in members])[i]
                    relative = dict(solo_terminal_e_l=e)
                else:
                    node = audits[key][family]['nodes'][i]
                    graph = audits[key][family]['graph'][f'head_{i+1}']
                    relative = dict(e_l=node['e_l'])
                signals = dict(med_clip_l=node['med_clip_l'], **relative,
                               hop_disagree=record['hop_disagree'])
                for k in ('mu_G', 'abs_log_r_G', 'scatter_leverage_top1pct', 'size_leverage_top1pct'):
                    signals[k] = graph[k]
                scores = metrics(y, raw[:, i])
                outcomes = dict(hop_error=1-scores['accuracy'], hop_auc=scores['roc_auc'],
                                dom_cellsafe_weight=record['dom_cellsafe'][i], u_adapt=record['u_adapt'])
                rows.append((signals, outcomes))
            observations.append(rows)
        result[f'hop_{i+1}'] = {
            a: {b: spearman([([x[a] for x, _ in rows], [y[b] for _, y in rows])
                             for rows in observations]) for b in outcomes} for a in signals}
    return result
