import torch
from torch import nn
from .preprocessing import directed


def potential(z, pairs):
    u, v = pairs
    diff = z[u] - z[v]
    return -0.5 * (diff.T @ diff)


class GIN(nn.Module):
    def __init__(self, inputs, d=4, use_base_branch=True, shortcut=False, plain=False, edge_dim=0):
        super().__init__()
        self.layers = nn.ModuleList(
            nn.Sequential(nn.Linear(width, 128), nn.ReLU(), nn.Linear(128, 128),
                          nn.BatchNorm1d(128), nn.ReLU(), nn.Dropout(.5))
            for width in (inputs, 128, 128))
        self.edge_dim = edge_dim
        self.edge_proj = nn.ModuleList(nn.Linear(edge_dim,width,bias=False)
                                       for width in (inputs,128,128)) if edge_dim else None
        self.base = nn.Linear(128, 2) if use_base_branch else None
        self.coord_proj = nn.Linear(128, d)
        self.exo_proj = nn.Linear(inputs, d)
        self.channels = nn.Sequential(nn.Linear(256+edge_dim, 128), nn.ReLU(), nn.Linear(128, 4))
        self.W = nn.Parameter(torch.empty(2, 4))
        nn.init.xavier_uniform_(self.W)
        self.shortcut, self.plain = shortcut, plain

    def edge_features(self, x, edges):
        return x.new_tensor([edges.values.get(e,[0.]*self.edge_dim)
                             for e in edges]).reshape(-1,self.edge_dim)

    def coordinates(self, x, edges):
        index = directed(edges, x.device)
        src, dst = index
        h = x
        if self.edge_dim:
            features = self.edge_features(x,edges).repeat(2,1)
        for i,layer in enumerate(self.layers):
            messages = h[src]
            if self.edge_dim:
                messages = torch.relu(messages+self.edge_proj[i](features))
            msg = torch.zeros_like(h).index_add_(0, dst, messages)
            if self.training and len(h) == 1:
                norm = layer[3]
                norm.eval()
                h = layer(h + msg)
                norm.train()
            else:
                h = layer(h + msg)
        z = self.exo_proj(x) if self.shortcut else self.coord_proj(h)
        return h, z, index[:, :len(edges)]

    def forward(self, x, edges):
        h, z, pairs = self.coordinates(x, edges)
        u, v = pairs
        a = torch.cat((h[u]+h[v], (h[u]-h[v]).abs()), 1)
        if self.edge_dim:
            a = torch.cat((a,self.edge_features(x,edges)),1)
        weights = self.channels(a).softmax(1)
        diff = z[u]-z[v]
        outer = diff.unsqueeze(2)*diff.unsqueeze(1)
        Q = (weights.T @ outer.flatten(1)).reshape(4, z.size(1), z.size(1))
        Q = Q / (weights.sum(0)[:, None, None] + 1e-6)
        base = self.base(h.mean(0)) if self.base else h.new_zeros(2)
        response = (self.W @ Q.flatten(1)).reshape(2, z.size(1), z.size(1))
        if self.plain:
            response = torch.zeros_like(response)
        logits = base + response.diagonal(dim1=1, dim2=2).sum(1)
        return logits, response, z, potential(z, pairs)


def segment_sum(values, ids, size):
    return values.new_zeros((size, *values.shape[1:])).index_add_(0, ids, values)


def local_norm(x, norm, ids, counts):
    """Per-graph BatchNorm with the serial EMA composed over non-singletons."""
    if not norm.training:
        return norm(x)
    mean = segment_sum(x, ids, len(counts)) / counts
    var = segment_sum((x-mean[ids]).square(), ids, len(counts)) / counts
    active = counts > 1
    center = torch.where(active, mean, norm.running_mean.clone())
    scale = torch.where(active, var, norm.running_var.clone())
    with torch.no_grad():
        # Each update decays by the number of subsequent valid graphs.
        steps = active.long().cumsum(0)
        decay = 1 - norm.momentum
        weights = norm.momentum * active * decay**(steps[-1]-steps)
        unbiased = var * counts / (counts-1).clamp_min(1)
        for buffer, value in ((norm.running_mean, mean), (norm.running_var, unbiased)):
            buffer.mul_(decay**steps[-1]).add_((weights*value).sum(0))
        norm.num_batches_tracked.add_(steps[-1, 0])
    y = (x-center[ids])*torch.rsqrt(scale[ids]+norm.eps)
    return y*norm.weight + norm.bias


def batch_forward(model, graphs, originals):
    """One disconnected GIN pass. Only original graphs need classification."""
    nodes, pairs, features, sizes, owners = [], [], [], [], []
    offset = 0
    for i, (x, edges) in enumerate(graphs):
        nodes.append(x)
        sizes.append(len(x))
        owners.extend([i]*len(x))
        pairs.extend((u+offset, v+offset) for u,v in edges)
        if model.edge_dim:
            features.extend(edges.values.get(e, [0.]*model.edge_dim) for e in edges)
        offset += len(x)
    x = torch.cat(nodes)
    group = torch.tensor(owners, device=x.device)
    counts = x.new_tensor(sizes)[:, None]
    index = directed(pairs, x.device)
    src, dst = index
    if model.edge_dim:
        edge_x = x.new_tensor(features).reshape(-1, model.edge_dim)
    h = x
    for i, layer in enumerate(model.layers):
        messages = h[src]
        if model.edge_dim:
            messages = torch.relu(messages + model.edge_proj[i](edge_x.repeat(2,1)))
        agg = torch.zeros_like(h).index_add_(0, dst, messages)
        h = layer[2](layer[1](layer[0](h+agg)))
        h = layer[5](layer[4](local_norm(h, layer[3], group, counts)))
    z = model.exo_proj(x) if model.shortcut else model.coord_proj(h)
    u,v = index[:, :len(pairs)]
    diff = z[u]-z[v]
    edge_group = group[u]
    # Training uses M=I, so only traces of Phi and Q are needed.
    distance = diff.square().sum(1)
    phi = -.5*segment_sum(distance, edge_group, len(graphs))
    pooled = segment_sum(h, group, len(graphs))[:originals]/counts[:originals]
    logits = model.base(pooled) if model.base else h.new_zeros((originals, 2))
    if not model.plain:
        n = sum(len(e) for _,e in graphs[:originals])
        u,v = u[:n],v[:n]
        a = torch.cat((h[u]+h[v], (h[u]-h[v]).abs()), 1)
        if model.edge_dim:
            a = torch.cat((a,edge_x[:n]), 1)
        w = model.channels(a).softmax(1)
        numer = segment_sum(w*distance[:n,None], edge_group[:n], originals)
        denom = segment_sum(w, edge_group[:n], originals)
        logits = logits + (numer/(denom+1e-6)) @ model.W.T
    return logits, z, phi
