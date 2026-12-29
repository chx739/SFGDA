"""R3 GINs. Only source fitting mutates normalization buffers."""
import math

import torch
from torch import nn
from torch.nn import functional as F

from .preprocessing import directed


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


def moments(a):
    var, mean = torch.var_mean(a.double(), dim=0, correction=0)
    if not torch.isfinite(mean).all() or not torch.isfinite(var).all():
        raise ValueError("nonfinite graph moments")
    return mean, var


def normalize_graph(a, bn, mean, var):
    # Keep calibrated population buffers in float64 even for float32 weights.
    return ((a - mean) / torch.sqrt(var + bn.eps) * bn.weight + bn.bias).to(a.dtype)


class Head(nn.Module):
    def __init__(self, inputs, width, bn, bias=True, historical_inputs=None):
        super().__init__()
        self.first = nn.Linear(inputs, width, bias=bias)
        self.norm = (nn.BatchNorm1d if bn else nn.LayerNorm)(width, eps=1e-5)
        self.second = nn.Linear(width, 128)
        if historical_inputs is not None:
            historical_heads(historical_inputs)
        self.classifier = nn.Linear(128, 2)

    def suffix(self, a, stats=None):
        if stats is not None:
            x = normalize_graph(a, self.norm, *stats)
        elif (isinstance(self.norm, nn.BatchNorm1d) and not self.training
              and self.norm.running_mean.dtype != a.dtype):
            x = normalize_graph(a, self.norm, self.norm.running_mean, self.norm.running_var)
        else:
            x = self.norm(a)
        return self.classifier(F.normalize(self.second(F.relu(x)), dim=1, eps=1e-12))

    def forward(self, x):
        return self.suffix(self.first(x))


class Encoder(nn.Module):
    def __init__(self, inputs, jk_fixed=False):
        super().__init__()
        self.jk_fixed = jk_fixed
        self.layers = nn.ModuleList(
            nn.Sequential(nn.Linear(w, 128), nn.ReLU(), nn.Linear(128, 128),
                          nn.ReLU(), nn.BatchNorm1d(128, eps=1e-5))
            for w in (inputs, 128, 128))

    def encode_nodes(self, batch):
        h, (src, dst), _, _ = batch
        outputs = []
        for layer in self.layers:
            h = layer(h + total(h[src], dst, len(h)))
            outputs.append(h)
        return sum(outputs)/3 if self.jk_fixed else h


class ReadoutGIN(Encoder):
    def __init__(self, inputs, jk_fixed=False):
        super().__init__(inputs, jk_fixed)
        self.ext = Head(128, 128, True)
        self.inv = None

    def readouts(self, batch):
        _, _, group, n = batch
        h = self.encode_nodes(batch)
        pooled = total(h, group, n)
        other = invariant_pool(h, group, n, self.attention) if hasattr(self, 'attention') else pooled
        return self.ext.first(pooled), self.inv.first(other) if self.inv else None

    def branches(self, batch):
        a, b = self.readouts(batch)
        return self.ext.suffix(a), self.inv.suffix(b) if self.inv else None

    def forward(self, batch):
        ext, inv = self.branches(batch)
        return ext if inv is None else ext + inv

    @torch.no_grad()
    def margins(self, batch, *, mean_only=False):
        """Eq. 9, with a separate optional mean-only diagnostic. No persistent updates."""
        if self.training:
            raise ValueError("frozen inference requires eval()")
        a, b = self.readouts(batch)
        mu, var = moments(a)
        bn = self.ext.norm
        ext = margin(self.ext.suffix(a))
        inv = margin(self.inv.suffix(b)) if self.inv else torch.zeros_like(ext)
        result = {'0': inv + ext, 'var': inv + margin(self.ext.suffix(a, (bn.running_mean, var))),
                  'both': inv + margin(self.ext.suffix(a, (mu, var)))}
        if self.inv:
            result.update(inv=inv, ext_only=ext)
        if mean_only:
            result['mean_only'] = inv + margin(self.ext.suffix(a, (mu, bn.running_var)))
        return result


def margin(logits):
    m = logits[:, 1].double() - logits[:, 0].double()
    if not torch.isfinite(m).all():
        raise ValueError("nonfinite margin")
    return m


class ScaleDecoupledGIN(ReadoutGIN):
    def __init__(self, inputs, jk_fixed=False, inv_bn=False):
        super().__init__(inputs, jk_fixed)
        self.attention = nn.Parameter(torch.randn(128))
        self.inv = Head(384, 128, inv_bn)


class MatchedSum2GIN(ReadoutGIN):
    def __init__(self, inputs, *, ln=False):
        super().__init__(inputs)
        self.inv = Head(128, 256, not ln, bias=False)


def historical_heads(inputs):
    return (nn.Sequential(nn.Linear(inputs, 128), nn.ReLU(), nn.Linear(128, 4)),
            nn.Sequential(nn.Linear(256, 128), nn.ReLU(), nn.Linear(128, 4)))


class PlainGIN(ReadoutGIN):
    def __init__(self, inputs):
        # v1.1 initialized two unused modules before the classifier and W after
        # it. Preserve both draws (including subsequent randperm) without
        # storing, training or delivering an inactive parameter.
        Encoder.__init__(self, inputs)
        self.ext = Head(128, 128, True, historical_inputs=inputs)
        nn.init.xavier_uniform_(torch.empty(2, 4))
        self.inv = None


class JointGINRef(Encoder):
    """v1.1 d=4 joint source objective uses z. Inference always traces R (M=I)."""
    def __init__(self, inputs):
        super().__init__(inputs)
        self.proj_head = nn.Sequential(nn.Linear(128, 128), nn.BatchNorm1d(128),
                                       nn.ReLU(), nn.Linear(128, 128))
        self.f_exo, self.channels = historical_heads(inputs)
        self.base = nn.Linear(128, 2)
        self.W = nn.Parameter(torch.empty(2, 4))
        nn.init.xavier_uniform_(self.W)

    def forward(self, batch, with_z=False):
        x, index, group, n = batch
        h = self.encode_nodes(batch)
        base = self.base(F.normalize(self.proj_head(total(h, group, n)), dim=1))
        z = self.f_exo(x)
        u, v = index[:, :index.size(1)//2]
        w = self.channels(torch.cat((h[u]+h[v], (h[u]-h[v]).abs()), 1)).softmax(1)
        diff = z[u]-z[v]
        outer = diff[:, :, None]*diff[:, None, :]
        q = total(w[:, :, None, None]*outer[:, None], group[u], n)
        q = q / (total(w, group[u], n)[:, :, None, None]+1e-6)
        r = (self.W @ q.flatten(2)).reshape(n, 2, 4, 4)
        logits = base + r.diagonal(dim1=-2, dim2=-1).sum(-1)
        return (logits, z) if with_z else logits


@torch.no_grad()
def recompute_graph_bn_moments(model, batch):
    model.eval()
    for head, a in zip((model.ext, model.inv), model.readouts(batch), strict=True):
        if head and isinstance(head.norm, nn.BatchNorm1d):
            head.norm.running_mean, head.norm.running_var = moments(a)
