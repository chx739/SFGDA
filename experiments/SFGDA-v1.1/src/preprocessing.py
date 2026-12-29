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


def schema(g):
    return tuple(0 if x is None else x.shape[1] for x in (g.node_labels, g.node_attributes))


def fit(graphs):
    labels, attrs = schema(graphs[0])
    if labels not in (0, 1) or any(schema(g) != (labels, attrs) for g in graphs):
        raise ValueError("inconsistent node features")
    if labels and any(g.node_labels.dtype.kind not in 'iu' for g in graphs):
        raise ValueError("integer tokens required")
    tokens = sorted({int(t) for g in graphs for t in g.node_labels[:, 0]}) if labels else []
    return dict(vocab_tokens=tokens, has_node_attributes=bool(attrs),
                degree_feature_dim=2, input_dim=attrs + len(tokens) + labels + 2)


def validate_spec(spec):
    if type(spec) is not dict or set(spec) != {
            'input_dim','vocab_tokens','has_node_attributes','degree_feature_dim'}:
        raise ValueError("unexpected feature fields")
    v = spec['vocab_tokens']
    if (type(v) is not list or any(type(t) is not int for t in v)
            or v != sorted(set(v)) or type(spec['input_dim']) is not int
            or type(spec['degree_feature_dim']) is not int or spec['degree_feature_dim'] != 2):
        raise ValueError("invalid feature specification")
    attrs = spec['input_dim'] - len(v) - bool(v) - 2
    if attrs < 0 or spec['has_node_attributes'] is not bool(attrs):
        raise ValueError("invalid attributes")


def encode(g, spec, device='cpu'):
    validate_spec(spec)
    edges, index = canonicalize(g)
    vocab = {t:i for i,t in enumerate(spec['vocab_tokens'])}
    if schema(g) != (int(bool(vocab)), spec['input_dim']-len(vocab)-bool(vocab)-2):
        raise ValueError("feature schema mismatch")
    parts = []
    if vocab:
        ids = [vocab.get(t, len(vocab)) for t in g.node_labels[:,0]]
        parts.append(np.eye(len(vocab)+1, dtype=np.float32)[ids])
    if spec['has_node_attributes']:
        parts.append(g.node_attributes)
    deg = np.bincount(index[0].numpy(), minlength=g.num_nodes)
    parts.append(np.column_stack((np.log1p(deg), deg/(1+deg))))
    return torch.tensor(np.concatenate(parts,1), dtype=torch.float32, device=device), edges
