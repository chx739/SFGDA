"""Only the current source training subset may be passed to fit()."""
import math

import numpy as np
import torch

LABELS = 'node_labels'
CONTINUOUS = 'continuous_source_zscore'
INTEGER = 'multicolumn_integer_source_vocab'


def class_codes(registration, official_codes=None):
    """Pin polarity from the registration or a pre-open controller record, never a shard."""
    codes = registration['classes']
    if type(codes) is str:
        if (registration['dataset'] != 'FRANKENSTEIN' or
                codes != 'ascending_official_tu_label_codes_min_to_0_max_to_1_pinned_before_phase2_open'):
            raise ValueError('unregistered class convention')
        codes = official_codes
    if (type(codes) not in (list, tuple) or len(codes) != 2
            or any(type(c) is not int for c in codes) or codes[0] == codes[1]):
        raise ValueError('two predeclared, distinct integer class codes required')
    return sorted(codes)


def directed(edges, device=None):
    pairs = torch.tensor(edges, device=device, dtype=torch.long).reshape(-1, 2).T
    return torch.cat((pairs, pairs.flip(0)), dim=1)


def canonicalize(graph):
    edges = tuple(sorted({(min(int(i), int(j)), max(int(i), int(j)))
                          for i, j in graph.edge_index.T if i != j}))
    return edges, directed(edges)


def features(graph, kind):
    labels = kind == LABELS
    x = graph.node_labels if labels else graph.node_attributes
    other = graph.node_attributes if labels else graph.node_labels
    if (kind not in (LABELS, INTEGER, CONTINUOUS) or x is None or other is not None
            or graph.edge_labels is not None or graph.edge_attributes is not None
            or labels and x.shape[1] != 1
            or x.dtype.kind not in ('f' if kind == CONTINUOUS else 'iu')):
        raise ValueError('unexpected graph feature modality')
    return x


def fit(graphs, kind=LABELS):
    x = np.concatenate([features(g, kind) for g in graphs])
    if kind == CONTINUOUS:
        x = x.astype(np.float64)
        spec = dict(kind=kind, input_dim=x.shape[1]+2, mean=x.mean(0).tolist(),
                    std=np.maximum(x.std(0, ddof=0), 1e-6).tolist())
    else:
        vocab = [np.unique(col).tolist() for col in x.T]
        spec = dict(kind=kind, input_dim=sum(len(v)+1 for v in vocab)+2, vocab_tokens=vocab)
    validate_spec(spec)
    return spec


def validate_spec(spec):
    if (type(spec) is not dict or type(spec.get('kind')) is not str
            or any(type(k) is not str for k in spec) or type(spec.get('input_dim')) is not int):
        raise ValueError('invalid input spec')
    if spec['kind'] == CONTINUOUS:
        if (set(spec) != {'input_dim', 'kind', 'mean', 'std'} or spec['input_dim'] < 3
                or any(type(spec[k]) is not list or len(spec[k]) != spec['input_dim']-2
                       or any(type(v) is not float or not math.isfinite(v) for v in spec[k])
                       for k in ('mean', 'std')) or min(spec['std']) < 1e-6):
            raise ValueError('invalid continuous stats')
    else:
        vs = spec.get('vocab_tokens')
        if (spec['kind'] not in (LABELS, INTEGER) or set(spec) != {'input_dim', 'kind', 'vocab_tokens'}
                or type(vs) is not list or not vs or spec['kind'] == LABELS and len(vs) != 1
                or any(type(v) is not list or not v or any(type(t) is not int for t in v)
                       or v != sorted(set(v)) for v in vs)
                or spec['input_dim'] != 2+sum(len(v)+1 for v in vs)):
            raise ValueError('invalid column vocabularies')


def encode(graph, spec, device='cpu'):
    validate_spec(spec)
    rows = features(graph, spec['kind'])
    x = np.zeros((graph.num_nodes, spec['input_dim']), dtype=np.float32)
    if spec['kind'] == CONTINUOUS:
        if rows.shape[1] != len(spec['mean']):
            raise ValueError('feature width changed')
        x[:, :-2] = (rows - spec['mean']) / spec['std']
    else:
        offset = 0
        for col, vocab in zip(rows.T, spec['vocab_tokens'], strict=True):
            lookup = {t: offset+i for i, t in enumerate(vocab)}
            unk = offset+len(vocab)
            x[np.arange(len(rows)), [lookup.get(t, unk) for t in col]] = 1.
            offset = unk+1
    edges, index = canonicalize(graph)
    degree = np.bincount(index[0].numpy(), minlength=graph.num_nodes)
    x[:, -2] = np.log1p(degree)
    x[:, -1] = degree / (1 + degree)
    if not np.isfinite(x).all():
        raise ValueError('nonfinite feature')
    return torch.as_tensor(x, device=device), edges
