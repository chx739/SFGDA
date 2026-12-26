"""For trusted data preparation only. Never fit features across domains."""

import io
import json
from pathlib import Path

import numpy as np

from ._arrays import checked_bytes, graph_ids

_PINS = Path(__file__).with_name("index_sha256.json")


def read_partition(paths, *, sha256, n_graphs):
    """Read files in domain order. Preserve the index order within each file."""
    paths, sha256 = list(paths), list(sha256)
    if len(paths) < 2 or len(sha256) != len(paths):
        raise ValueError("require a digest for each of at least two domains")
    parts = []
    for path, pin in zip(paths, sha256, strict=True):
        raw = checked_bytes(path, pin)
        ids = np.load(io.BytesIO(raw), allow_pickle=False)
        parts.append(graph_ids(ids, n_graphs))
    flat = np.concatenate(parts)
    if flat.size != n_graphs or np.unique(flat).size != n_graphs:
        raise ValueError("partition must cover every graph exactly once")
    return tuple(parts)


def load_partition(dataset, shift, *, n_graphs, root=None):
    """Load the four candidate domains for one dataset and node/edge shift.

    n_graphs comes from the original graph list, not from the index files.
    Membership alone cannot establish that the raw graph ordering matches.
    """
    prefix = {"node": "node", "edge": "idx"}.get(shift.lower())
    if prefix is None:
        raise ValueError("expected node or edge")
    stem = "molhiv" if dataset == "ogbg-molhiv" else dataset
    files = [f"{prefix}_{stem}_{i}.npy" for i in range(4)]
    pins = json.loads(_PINS.read_text(encoding="utf-8"))
    if any(name not in pins for name in files):
        raise ValueError(f"unregistered split: {dataset} {shift}")
    base = Path(root) if root is not None else _PINS.parent.parent / "data"
    return read_partition([base / f for f in files],
                          sha256=[pins[f] for f in files], n_graphs=n_graphs)
