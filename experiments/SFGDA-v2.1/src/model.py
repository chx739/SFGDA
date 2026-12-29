"""R3 models. All stochastic initialization happens on CPU, before device transfer."""
import math
import os
from contextlib import contextmanager

import torch
from torch import nn
from torch.nn import functional as F

from .oracles import combine
from .preprocessing import directed

TRAINED_MODELS = (
    'plain_last_sum', 'plain_jk_sum', 'dual_last_noaux', 'dual_jk_noaux',
    'dual_last_aux', 'dual_jk_aux', 'plain_jk_sqrt_n', 'plain_jk_mean',
    'plain_jk_mean_sum', 'plain_jk_homog_sum', 'hop3_shared_sum', 'hop3_shared_mean',
    'solo_hop1_sum', 'solo_hop2_sum')
BRIDGE = 'bridge_plain_running_bn'
SOLO = ('solo_hop1_sum', 'solo_hop2_sum', 'plain_last_sum')
EPS = 1e-12


def deterministic():
    os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def streams(seed):
    if type(seed) is not int or seed not in range(3):
        raise ValueError("invalid seed")
    return tuple(seed * 10007 + k for k in (101, 202, 303))


def pack(graphs):
    owners, pairs = [], []
    for i, (x, edges) in enumerate(graphs):
        if not len(x):
            raise ValueError("empty graph")
        offset = len(owners)
        pairs.extend((u+offset, v+offset) for u, v in edges)
        owners.extend([i]*len(x))
    if not owners:
        raise ValueError("empty batch")
    x = torch.cat([x for x, _ in graphs])
    return x, directed(pairs, x.device), torch.tensor(owners, device=x.device), len(graphs)


def total(x, group, n):
    return x.new_zeros(n, *x.shape[1:]).index_add_(0, group, x)


def invariant_pool(h, group, n, attention):
    # pack() makes each segment contiguous. Segment max has no implicit zero.
    lengths = total(group.new_ones(len(group)), group, n)

    def maximum(x):
        return torch.segment_reduce(x, 'max', lengths=lengths, initial=-math.inf)

    scores = (h @ attention).unsqueeze(1) / math.sqrt(128)
    weights = (scores - maximum(scores).detach()[group]).exp()
    mean = total(h, group, n) / lengths[:, None]
    attn = total(h*weights, group, n) / total(weights, group, n)
    return torch.cat((mean, attn, maximum(h)), dim=1)


def margin(logits):
    m = logits[:, 1].double() - logits[:, 0].double()
    if not torch.isfinite(m).all():
        raise ValueError("nonfinite margin")
    return m


def pool_nodes(h, owner, n, mode):
    pooled = total(h, owner, n)
    if mode == 'sum':
        return pooled
    counts = total(h.new_ones((len(h), 1)), owner, n)
    if mode == 'sqrt_n':
        return pooled / counts.sqrt()
    if mode == 'mean':
        return pooled / counts
    raise ValueError("unknown pooling")


class Encoder(nn.Module):
    def __init__(self, inputs, num_layers=3, jk_fixed=False):
        super().__init__()
        if num_layers not in (1, 2, 3) or (jk_fixed and num_layers != 3):
            raise ValueError("invalid depth")
        self.jk_fixed = jk_fixed
        self.layers = nn.ModuleList(
            nn.Sequential(nn.Linear(inputs if i == 0 else 128, 128), nn.ReLU(),
                          nn.Linear(128, 128), nn.ReLU(), nn.BatchNorm1d(128, eps=1e-5))
            for i in range(num_layers))

    def hops(self, batch):
        h, (src, dst), _, _ = batch
        out = []
        for layer in self.layers:
            h = layer(h + total(h[src], dst, len(h)))
            out.append(h)
        return out

    def forward(self, batch):
        h = self.hops(batch)
        return (h[0] + h[1] + h[2]) / 3 if self.jk_fixed else h[-1]


class GraphBN(nn.BatchNorm1d):
    def forward(self, x):
        if not self.training and self.running_mean.dtype == torch.float64:
            z = (x.double() - self.running_mean) / torch.sqrt(self.running_var + self.eps)
            return (z * self.weight + self.bias).to(x.dtype)
        return super().forward(x)


class L2(nn.Module):
    def forward(self, x):
        return F.normalize(x, dim=1, eps=EPS)


class Projection(nn.Module):
    def finish(self, bias=True):
        self.second = nn.Linear(128, 128, bias=bias)
        self.l2 = L2()
        self.classifier = nn.Linear(128, 2)

    def project(self, x):
        return self.classifier(self.l2(self.second(F.relu(x))))


class StdHead(Projection):
    def __init__(self, inputs=128, pool='sum'):
        super().__init__()
        self.pool = pool
        self.first = nn.Linear(inputs, 128)
        self.bn = GraphBN(128, eps=1e-5)
        self.finish()

    def forward(self, h, owner, n):
        return self.project(self.bn(self.first(pool_nodes(h, owner, n, self.pool))))


class MeanSumHead(Projection):
    def __init__(self):
        super().__init__()
        self.mean = nn.Sequential(nn.Linear(128, 64), GraphBN(64, eps=1e-5))
        self.sum = nn.Sequential(nn.Linear(128, 64), GraphBN(64, eps=1e-5))
        self.finish()

    def forward(self, h, owner, n):
        mean = self.mean(pool_nodes(h, owner, n, 'mean'))
        return self.project(torch.cat((mean, self.sum(total(h, owner, n))), dim=1))


class HomogSumHead(Projection):
    def __init__(self):
        super().__init__()
        self.first = nn.Linear(128, 128, bias=False)
        self.finish(bias=False)

    def forward(self, h, owner, n):
        return self.project(self.first(total(h, owner, n)))


class InvHead(Projection):
    def __init__(self):
        super().__init__()
        self.q = nn.Parameter(torch.randn(128))
        self.first = nn.Linear(384, 128)
        self.ln = nn.LayerNorm(128, eps=1e-5)
        self.finish()

    def forward(self, h, owner, n):
        return self.project(self.ln(self.first(invariant_pool(h, owner, n, self.q))))


class DualHead(nn.Module):
    def __init__(self):
        super().__init__()
        self.ext = StdHead()
        self.inv = InvHead()

    def forward(self, h, owner, n):
        ext, inv = self.ext(h, owner, n), self.inv(h, owner, n)
        return dict(primary=ext + inv, ext=ext, inv=inv)


class Hop3Shared(nn.Module):
    def __init__(self, pool):
        super().__init__()
        self.heads = nn.ModuleList(StdHead(pool=pool) for _ in range(3))

    def forward(self, hops, owner, n):
        a, b, c = [head(h, owner, n) for head, h in zip(self.heads, hops, strict=True)]
        return dict(head_1=a, head_2=b, head_3=c, unif=(a + b + c) / 3)


class GIN(nn.Module):
    def __init__(self, inputs, kind, seed):
        super().__init__()
        if kind not in TRAINED_MODELS:
            raise ValueError("unregistered architecture")
        self.kind = kind
        trunk, head, _ = streams(seed)
        torch.manual_seed(trunk)
        depth = {SOLO[0]: 1, SOLO[1]: 2}.get(kind, 3)
        self.encoder = Encoder(inputs, depth, '_jk_' in kind)
        torch.manual_seed(head)
        if kind.startswith('dual_'):
            self.head = DualHead()
        elif kind.startswith('hop3_'):
            self.head = Hop3Shared(kind.rsplit('_', 1)[1])
        elif kind == 'plain_jk_mean_sum':
            self.head = MeanSumHead()
        elif kind == 'plain_jk_homog_sum':
            self.head = HomogSumHead()
        else:
            mode = {'plain_jk_sqrt_n': 'sqrt_n', 'plain_jk_mean': 'mean'}.get(kind, 'sum')
            self.head = StdHead(pool=mode)

    def outputs(self, batch):
        h = self.encoder.hops(batch) if isinstance(self.head, Hop3Shared) else self.encoder(batch)
        z = self.head(h, *batch[2:])
        return z if isinstance(z, dict) else dict(primary=z)

    def forward(self, batch):
        return primary(self.outputs(batch))

    def graph_bns(self):
        return [m for m in self.modules() if isinstance(m, GraphBN)]


def primary(z):
    return z['unif'] if 'unif' in z else z['primary']


@torch.no_grad()
def margins(z):
    result = {k: margin(v) for k, v in z.items() if k != 'unif'}
    if 'unif' in z:
        # A CUDA scalar division may multiply by a rounded reciprocal. Reuse
        # the exact CPU float64 transport path for selection and RMS as well.
        raw = torch.stack([result[f'head_{i}'] for i in (1, 2, 3)], dim=1)
        result['unif'] = torch.from_numpy(combine(raw.cpu().numpy())).to(raw.device)
    return result


@contextmanager
def capture(modules):
    """Capture inputs by module identity for one forward, without persistent state."""
    activations = {}
    handles = [m.register_forward_pre_hook(
        lambda layer, args: activations.__setitem__(layer, args[0].detach())) for m in modules]
    try:
        yield activations
    finally:
        for handle in handles:
            handle.remove()


@torch.no_grad()
def recompute_graph_bn_moments(model, batch):
    model.eval()
    norms = model.graph_bns()
    if not norms:
        return
    with capture(norms) as inputs:
        model(batch)
    for bn in norms:
        var, mean = torch.var_mean(inputs[bn].double(), dim=0, correction=0)
        if not torch.isfinite(mean).all() or not torch.isfinite(var).all():
            raise ValueError("nonfinite population moments")
        bn.running_mean, bn.running_var = mean, var
