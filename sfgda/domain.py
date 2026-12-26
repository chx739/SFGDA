"""Portable domain shards. The preparer, not the adapter, sees the full graph list."""

import numpy as np

from ._arrays import graph_ids, read_npz, write_npz
from .graphs import Graph

_FIELDS = ("node_labels", "node_attributes", "edge_labels", "edge_attributes")
_CORE = ("ids", "node_ptr", "edge_ptr", "edge_index")


def write_domain(path, graphs, ids):
    """Trusted preparer: write just the requested graphs, in roster order.

    Inputs are raw Graph instances in file order. No graph labels, fitted
    statistics, embeddings or non-domain samples are included.
    """
    chosen = graph_ids(ids, len(graphs))
    rows = [graphs[int(i)] for i in chosen]
    if any(not isinstance(g, Graph) or g.gid != i
           for g, i in zip(rows, chosen, strict=True)):
        raise ValueError("graph roster does not match original file order")
    out = dict(ids=chosen,
               node_ptr=np.cumsum([0] + [g.num_nodes for g in rows], dtype=np.int64),
               edge_ptr=np.cumsum([0] + [g.edge_index.shape[1] for g in rows], dtype=np.int64),
               edge_index=np.concatenate([g.edge_index for g in rows], axis=1))
    for field in _FIELDS:
        blocks = [getattr(g, field) for g in rows]
        if all(x is None for x in blocks):
            continue
        if any(x is None for x in blocks) or len({x.dtype for x in blocks}) != 1:
            raise ValueError(f"inconsistent field {field}")
        out[field] = np.concatenate(blocks, axis=0)
    return write_npz(path, **out)


def load_domain(path, *, sha256):
    """Blind reader: only the single authorized shard and its pinned SHA-256."""
    parts = read_npz(path, sha256, _CORE, _FIELDS)
    ids = graph_ids(parts["ids"])
    nodes, edges, index = parts["node_ptr"], parts["edge_ptr"], parts["edge_index"]
    for ptr, minimum in ((nodes, 1), (edges, 0)):
        if (ptr.shape != (ids.size + 1,) or ptr.dtype != np.int64 or ptr[0] != 0
                or np.any(ptr < 0) or np.any(np.diff(ptr) < minimum)):
            raise ValueError("malformed domain offsets")
    if index.shape != (2, int(edges[-1])):
        raise ValueError("edge count mismatch")
    attrs = {}
    for field in _FIELDS:
        if field in parts:
            values = parts[field]
            ptr = nodes if field.startswith("node_") else edges
            if values.ndim != 2 or values.shape[0] != ptr[-1]:
                raise ValueError(f"incorrect row count for {field}")
            attrs[field] = (values, ptr)
    result = []
    for i, gid in enumerate(ids.tolist()):
        kwargs = {key: x[ptr[i]:ptr[i+1]] for key, (x, ptr) in attrs.items()}
        result.append(Graph(gid, int(nodes[i+1] - nodes[i]),
                            index[:, edges[i]:edges[i+1]], **kwargs))
    return result
