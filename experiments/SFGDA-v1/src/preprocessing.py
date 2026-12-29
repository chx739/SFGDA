"""Source-fitted feature interface. A label row is one categorical token."""
import numpy as np
import torch


def canonicalize(graph):
    edges = tuple(sorted({tuple(sorted((int(u), int(v))))
                          for u, v in graph.edge_index.T if u != v}))
    return edges, directed(edges)


def directed(edges, device=None):
    pairs = torch.tensor(edges, dtype=torch.long, device=device).reshape(-1, 2).T
    return torch.cat((pairs, pairs.flip(0)), dim=1)


class FeaturedEdges(tuple):
    """Only the candidate graph's retained edges carry observed attributes."""
    def __new__(cls, edges, values):
        obj = super().__new__(cls, edges)
        obj.values = values
        return obj

    def candidate(self, pairs):
        return FeaturedEdges(pairs, {e:self.values[e] for e in pairs if e in self.values})


def edge_width(g):
    return sum(a.shape[1] for a in (g.edge_labels,g.edge_attributes) if a is not None)


def schema(g):
    return tuple(0 if x is None else x.shape[1]
                 for x in (g.node_labels, g.node_attributes))


def fit(graphs):
    labels, attrs = schema(graphs[0])
    if any(schema(g) != (labels, attrs) or edge_width(g)!=edge_width(graphs[0]) for g in graphs):
        raise ValueError("inconsistent shard")
    if labels not in (0, 1):
        raise ValueError("expected one categorical ID per node")
    tokens = sorted({int(t) for g in graphs for t in g.node_labels[:, 0]}) if labels else []
    return dict(edge_dim=edge_width(graphs[0]), vocab_tokens=tokens,
                node_attribute_dim=attrs, has_node_attributes=bool(attrs),
                input_dim=attrs + len(tokens) + bool(tokens) or 101)


def validate_spec(spec):
    fields = {'edge_dim', 'node_attribute_dim', 'input_dim', 'has_node_attributes', 'vocab_tokens'}
    if type(spec) is not dict or set(spec) != fields:
        raise ValueError("unexpected feature fields")
    tokens = spec['vocab_tokens']
    attrs = spec['node_attribute_dim']
    if (type(tokens) is not list or any(type(t) is not int for t in tokens)
            or tokens != sorted(set(tokens))
            or type(attrs) is not int or attrs < 0 or spec['has_node_attributes'] is not bool(attrs)
            or type(spec['edge_dim']) is not int or spec['edge_dim'] < 0
            or type(spec['input_dim']) is not int
            or spec['input_dim'] != (attrs + len(tokens) + bool(tokens) or 101)):
        raise ValueError("invalid feature specification")


def encode(g, spec, device='cpu'):
    edges, index = canonicalize(g)
    vocab = {t: i for i, t in enumerate(spec['vocab_tokens'])}
    if schema(g) != (int(bool(vocab)), spec['node_attribute_dim']):
        raise ValueError("feature schema mismatch")
    if edge_width(g) != spec['edge_dim']:
        raise ValueError("edge feature schema mismatch")
    if spec['edge_dim']:
        rows = np.concatenate([a for a in (g.edge_labels,g.edge_attributes)
                               if a is not None],axis=1)
        features = {}
        for (u,v),row in zip(g.edge_index.T,rows,strict=True):
            if u == v:
                continue
            key = tuple(sorted((int(u),int(v))))
            if key in features and not np.array_equal(features[key],row):
                raise ValueError("conflicting undirected edge attributes")
            features[key] = row.tolist()
        edges = FeaturedEdges(edges,features)
    parts = []
    if vocab:
        ids = [vocab.get(t, len(vocab)) for t in g.node_labels[:, 0]]
        parts.append(np.eye(len(vocab)+1, dtype=np.float32)[ids])
    if spec['has_node_attributes']:
        parts.append(g.node_attributes)
    if not parts:
        deg = np.bincount(index[0].numpy(), minlength=g.num_nodes)
        parts.append(np.eye(101)[deg.clip(max=100)])
    return torch.tensor(np.concatenate(parts, 1), dtype=torch.float32, device=device), edges
