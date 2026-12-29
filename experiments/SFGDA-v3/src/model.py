"""R3 biased GIN. CPU initialization and pooling follow SFGDA-v2.1."""
import os

import torch
from torch import nn
from torch.nn import functional as F

from .preprocessing import directed

SHARED = 'specshift_shared'
DUAL = 'dualenc_scalehop'
LAST = 'plain_last_sum'
JK = 'plain_jk_mean_sum'
TRAINED_MODELS = (SHARED, LAST, JK, DUAL)
HEADS = tuple(f'{pool}_hop{i}' for pool in ('sum', 'mean') for i in range(1, 4))


def deterministic():
    os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cuda.matmul.allow_tf32 = False


def streams(seed):
    if type(seed) is not int or seed not in range(5):
        raise ValueError('invalid seed')
    return tuple(seed * 10007 + k for k in (101, 202, 303, 404))


def pack(graphs):
    owners, pairs = [], []
    for i, (x, edges) in enumerate(graphs):
        offset = len(owners)
        pairs.extend((u+offset, v+offset) for u, v in edges)
        owners.extend([i]*len(x))
    x = torch.cat([x for x, _ in graphs])
    return x, directed(pairs, x.device), torch.tensor(owners, device=x.device), len(graphs)


def total(x, group, n):
    return x.new_zeros(n, *x.shape[1:]).index_add_(0, group, x)


def pool_nodes(h, owner, n, mode):
    pooled = total(h, owner, n)
    if mode == 'sum':
        return pooled
    return pooled / total(h.new_ones((len(h), 1)), owner, n)


class PopulationBN(nn.BatchNorm1d):
    refresh = False

    def forward(self, x):
        if not self.training and self.refresh:
            var, mean = torch.var_mean(x.double(), dim=0, correction=0)
            if not torch.isfinite(mean).all() or not torch.isfinite(var).all():
                raise ValueError('nonfinite population moments')
            self.running_mean, self.running_var = mean, var
        if not self.training and self.running_mean.dtype == torch.float64:
            z = (x.double() - self.running_mean) / torch.sqrt(self.running_var + self.eps)
            return (z * self.weight + self.bias).to(x.dtype)
        return super().forward(x)


class GraphBN(PopulationBN):
    """Only these norms are recomputed on the source."""


class Encoder(nn.Module):
    def __init__(self, inputs, jk_fixed=False):
        super().__init__()
        self.jk_fixed = jk_fixed
        self.layers = nn.ModuleList(
            nn.Sequential(nn.Linear(inputs if i == 0 else 128, 128), nn.ReLU(),
                          nn.Linear(128, 128), nn.ReLU(), PopulationBN(128, eps=1e-5))
            for i in range(3))

    def forward(self, batch):
        h, (src, dst), _, _ = batch
        out = []
        for layer in self.layers:
            h = layer(h + total(h[src], dst, len(h)))
            out.append(h)
        if self.jk_fixed:
            out[-1] = sum(out) / 3
        return out


class Projection(nn.Module):
    def finish(self):
        self.second = nn.Linear(128, 128)
        self.classifier = nn.Linear(128, 2)

    def project(self, x):
        return self.classifier(F.normalize(self.second(F.relu(x)), dim=1, eps=1e-12))


class StdHead(Projection):
    def __init__(self, pool):
        super().__init__()
        self.pool = pool
        self.first = nn.Linear(128, 128)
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


class GIN(nn.Module):
    """Return (graphs, heads, classes). Dual branches are fitted independently."""
    def __init__(self, inputs, kind, seed):
        super().__init__()
        self.kind = kind
        trunk, head, _, _ = streams(seed)
        if kind == DUAL:
            self.branches = nn.ModuleList(GIN(inputs, k, seed) for k in ('hop3_sum', 'hop3_mean'))
            return
        torch.manual_seed(trunk)
        self.encoder = Encoder(inputs, jk_fixed=kind == JK)
        torch.manual_seed(head)
        if kind in (LAST, JK):
            self.head = MeanSumHead() if kind == JK else StdHead('sum')
        elif kind in (SHARED, 'hop3_sum', 'hop3_mean'):
            names = HEADS if kind == SHARED else HEADS[:3] if kind == 'hop3_sum' else HEADS[3:]
            self.heads = nn.ModuleDict({k: StdHead(k.split('_')[0]) for k in names})
        else:
            raise ValueError('unknown model')

    def forward(self, batch):
        if self.kind == DUAL:
            return torch.cat([branch(batch) for branch in self.branches], dim=1)
        hops = self.encoder(batch)
        if self.kind in (LAST, JK):
            return self.head(hops[-1], *batch[2:])[:, None, :]
        return torch.stack([head(hops[i % 3], *batch[2:])
                            for i, head in enumerate(self.heads.values())], dim=1)

    def graph_bns(self):
        return [m for m in self.modules() if isinstance(m, GraphBN)]


@torch.no_grad()
def recompute(model, batch, *, ttbn=False):
    """One full-domain pass, propagating refreshed moments to downstream layers."""
    model.eval()
    norms = [m for m in model.modules() if isinstance(m, PopulationBN if ttbn else GraphBN)]
    try:
        for bn in norms:
            bn.refresh = True
        model(batch)
    finally:
        for bn in norms:
            bn.refresh = False


@torch.no_grad()
def margins(model, batch):
    z = model.eval()(batch)
    m = z[..., 1].double() - z[..., 0].double()
    if not torch.isfinite(m).all():
        raise ValueError('nonfinite margin')
    return m.cpu().numpy()
