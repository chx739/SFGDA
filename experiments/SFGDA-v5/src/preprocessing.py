"""Current-domain graph validation and source-fitted, native float64 inputs."""
import math

import numpy as np

from sfgda._arrays import graph_ids

CATEGORICAL = 'categorical_vocab'
CONTINUOUS = 'continuous_zscore'
OFFICIAL = 'ascending_official_tu_label_codes_min_to_0_max_to_1_pinned_in_phase2_approval_before_open'


def class_codes(registration, official_codes=None):
    codes = registration['classes']
    if isinstance(codes, str):
        if codes != OFFICIAL or registration['dataset'] != 'FRANKENSTEIN':
            raise ValueError('unregistered polarity')
        codes = official_codes
    if (type(codes) not in (list, tuple) or len(codes) != 2
            or any(type(x) is not int for x in codes) or codes[0] == codes[1]):
        raise ValueError('two distinct predeclared integer codes required')
    return sorted(codes) if registration['classes'] == OFFICIAL else list(codes)


def ordered(graphs):
    graphs = list(graphs)
    graph_ids([g.gid for g in graphs])
    if any(g.num_nodes < 1 for g in graphs):
        raise ValueError('empty graph')
    return sorted(graphs, key=lambda g: g.gid)


def features(graph, kind):
    labels, attrs = graph.node_labels, graph.node_attributes
    x = labels if labels is not None else attrs
    if (x is None or (labels is not None and attrs is not None)
            or x.ndim != 2 or x.shape[0] != graph.num_nodes or min(x.shape) < 1
            or not np.isfinite(x).all()):
        raise ValueError('missing, mixed or nonfinite node inputs')
    if kind == CONTINUOUS and labels is None and x.dtype.kind == 'f':
        return np.asarray(x, dtype=np.float64)
    if kind == CATEGORICAL and x.dtype.kind in 'iu' and int(x.max()) < 2**63:
        return np.asarray(x, dtype=np.int64)
    raise ValueError('unregistered node modality')


def canonicalize(graph):
    """Sorted bidirected simple edges. Edge attributes have no downstream use."""
    i, j = graph.edge_index
    keep = i != j
    pairs = np.stack((i[keep], j[keep])).astype(np.int64)
    return np.unique(np.concatenate((pairs, pairs[::-1]), axis=1), axis=1)


def validate_spec(spec):
    base = {'kind', 'input_dim', 'degree_features_dim'}
    if (type(spec) is not dict or not base <= spec.keys() or type(spec['kind']) is not str
            or type(spec['degree_features_dim']) is not int or spec['degree_features_dim'] != 2
            or type(spec['input_dim']) is not int or spec['input_dim'] < 3):
        raise ValueError('invalid input specification')
    width = spec['input_dim'] - 2
    if spec['kind'] == CONTINUOUS:
        if (spec.keys() != base | {'raw_dim', 'mean', 'std'}
                or type(spec['raw_dim']) is not int or spec['raw_dim'] != width
                or any(type(spec[k]) is not list or len(spec[k]) != width
                       or any(type(x) is not float or not math.isfinite(x) for x in spec[k])
                       for k in ('mean', 'std')) or min(spec['std']) < 1e-6):
            raise ValueError('invalid source population statistics')
    else:
        vs = spec.get('vocab_tokens')
        if (spec['kind'] != CATEGORICAL or spec.keys() != base | {'num_columns', 'vocab_tokens'}
                or type(vs) is not list or not vs or type(spec['num_columns']) is not int
                or spec['num_columns'] != len(vs)
                or any(type(v) is not list or not v
                       or any(type(t) is not int or not -2**63 <= t < 2**63 for t in v)
                       or sorted(set(v)) != v for v in vs)
                or width != sum(len(v)+1 for v in vs)):
            raise ValueError('invalid source vocabularies')


def fit(graphs, kind=CATEGORICAL):
    graphs = ordered(graphs)
    if len({g.node_labels is None for g in graphs}) != 1:
        raise ValueError('mixed input fields')
    rows = [features(g, kind) for g in graphs]
    columns = rows[0].shape[1]
    if any(r.shape[1] != columns for r in rows):
        raise ValueError('inconsistent feature widths')
    spec = dict(kind=kind, degree_features_dim=2)
    if kind == CONTINUOUS:
        # Two passes over source nodes only. Avoid a second domain-sized matrix.
        count = sum(len(x) for x in rows)
        mean = sum(x.sum(0) for x in rows) / count
        var = sum(((x - mean)**2).sum(0) for x in rows) / count
        spec.update(raw_dim=columns, input_dim=columns+2, mean=mean.tolist(),
                    std=np.maximum(np.sqrt(var), 1e-6).tolist())
    else:
        vs = [np.unique(np.concatenate([x[:, j] for x in rows])).tolist() for j in range(columns)]
        spec.update(num_columns=columns, vocab_tokens=vs, input_dim=2+sum(len(v)+1 for v in vs))
    validate_spec(spec)
    return spec


def encode_rows(rows, degree, spec):
    """Encode a bounded node tile with precomputed full-graph degrees."""
    x = np.zeros((len(rows), spec['input_dim']), dtype=np.float64)
    if rows.shape[1] != spec.get('raw_dim', spec.get('num_columns')):
        raise ValueError('feature width changed')
    if spec['kind'] == CONTINUOUS:
        x[:, :-2] = (rows - spec['mean']) / spec['std']
    else:
        offset = 0
        for col, tokens in zip(rows.T, spec['vocab_tokens'], strict=True):
            vocab = np.asarray(tokens, np.int64)
            pos = np.searchsorted(vocab, col)
            pos[vocab[np.minimum(pos, len(vocab)-1)] != col] = len(vocab)
            x[np.arange(len(col)), offset+pos] = 1.0
            offset += len(vocab)+1
    d = np.asarray(degree, np.float64)
    x[:, -2] = np.log1p(d)
    x[:, -1] = d / (1.0+d)
    if not np.isfinite(x).all():
        raise ValueError('nonfinite encoded nodes')
    return x


def encode(graph, spec):
    validate_spec(spec)
    edges = canonicalize(graph)
    degree = np.bincount(edges[0], minlength=graph.num_nodes)
    return encode_rows(features(graph, spec['kind']), degree, spec), edges
