"""One source vocabulary, one OOV column and two local degree columns."""
import numpy as np
import torch


def canonicalize(graph):
    if graph.num_nodes <= 0:
        raise ValueError("empty graph")
    edges = tuple(sorted({(min(int(i), int(j)), max(int(i), int(j)))
                          for i, j in graph.edge_index.T if i != j}))
    return edges, directed(edges)


def directed(edges, device=None):
    pairs = torch.tensor(edges, device=device, dtype=torch.long).reshape(-1, 2).T
    return torch.cat((pairs, pairs.flip(0)), dim=1)


def tokens(g):
    if (g.num_nodes <= 0 or g.node_labels is None or g.node_labels.shape != (g.num_nodes, 1)
            or g.node_labels.dtype.kind not in 'iu' or g.node_attributes is not None
            or g.edge_labels is not None or g.edge_attributes is not None):
        raise ValueError("require nonempty graph with only integer node tokens")
    return g.node_labels[:, 0]


def fit(graphs):
    if not graphs:
        raise ValueError("empty source")
    vocab = sorted({int(x) for g in graphs for x in tokens(g)})
    return dict(vocab_tokens=vocab, input_dim=len(vocab) + 3,
                has_node_attributes=False, degree_feature_dim=2)


def validate_spec(spec):
    if type(spec) is not dict or any(type(k) is not str for k in spec) or set(spec) != {
            'input_dim', 'vocab_tokens', 'has_node_attributes', 'degree_feature_dim'}:
        raise ValueError("unexpected feature fields")
    vocab = spec['vocab_tokens']
    if (type(vocab) is not list or not vocab or any(type(t) is not int for t in vocab)
            or vocab != sorted(set(vocab)) or spec['has_node_attributes'] is not False
            or type(spec['input_dim']) is not int or spec['input_dim'] != len(vocab) + 3
            or type(spec['degree_feature_dim']) is not int or spec['degree_feature_dim'] != 2):
        raise ValueError("invalid feature specification")


def encode(graph, spec, device='cpu'):
    validate_spec(spec)
    vocab = {t: i for i, t in enumerate(spec['vocab_tokens'])}
    ids = [vocab.get(int(t), len(vocab)) for t in tokens(graph)]
    edges, index = canonicalize(graph)
    degree = np.bincount(index[0].numpy(), minlength=graph.num_nodes)
    x = np.zeros((graph.num_nodes, spec['input_dim']), dtype=np.float32)
    x[np.arange(graph.num_nodes), ids] = 1.
    x[:, -2] = np.log1p(degree)
    x[:, -1] = degree / (1 + degree)
    return torch.as_tensor(x, device=device), edges


def replicate(item, k):
    """k disconnected copies with a single graph owner, including isolated nodes."""
    if type(k) is not int or k < 1:
        raise ValueError("positive integer copy count required")
    x, edges = item
    return x.repeat(k, 1), tuple((u + i*len(x), v + i*len(x))
                                for i in range(k) for u, v in edges)
