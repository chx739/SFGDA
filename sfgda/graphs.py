"""Raw graph inputs for the trusted, graph-label-free splitter only.

The caller controls access to the original files and releases individual splits.
Readers retain the stored edges, including direction, order, multiplicity and loops.
"""

import gzip
import re
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

import numpy as np


TU_FIELDS = ("node_labels", "node_attributes", "edge_labels", "edge_attributes")
OGB_FILES = (
    "num-node-list.csv.gz",
    "num-edge-list.csv.gz",
    "edge.csv.gz",
    "node-feat.csv.gz",
    "edge-feat.csv.gz",
)


@dataclass(frozen=True, slots=True, eq=False)
class Graph:
    """A zero-based graph with local edge endpoints and optional row matrices."""

    gid: int
    num_nodes: int
    edge_index: np.ndarray
    node_labels: np.ndarray | None = None
    node_attributes: np.ndarray | None = None
    edge_labels: np.ndarray | None = None
    edge_attributes: np.ndarray | None = None

    def __post_init__(self) -> None:
        for name, minimum in (("gid", 0), ("num_nodes", 1)):
            value = getattr(self, name)
            if type(value) is not int and not (
                isinstance(value, np.integer) and value.dtype.kind in "iu"
            ):
                raise ValueError(f"{name} must be an integer")
            if int(value) < minimum:
                raise ValueError(f"{name} must be at least {minimum}")

        edges = self.edge_index
        if (type(edges) is not np.ndarray or edges.ndim != 2
                or edges.shape[0] != 2 or edges.dtype.kind not in "iu"):
            raise ValueError("edge_index must be an integer array of shape [2, E]")
        if edges.size and (int(edges.min()) < 0 or int(edges.max()) >= int(self.num_nodes)):
            raise ValueError("edge endpoint outside graph")

        for name in TU_FIELDS:
            matrix = getattr(self, name)
            if matrix is None:
                continue
            rows = self.num_nodes if name.startswith("node_") else edges.shape[1]
            kinds = "iu" if name.endswith("_labels") else "iuf"
            if (type(matrix) is not np.ndarray or matrix.ndim != 2
                    or matrix.shape[0] != rows or matrix.shape[1] < 1
                    or matrix.dtype.kind not in kinds or not np.isfinite(matrix).all()):
                raise ValueError(f"invalid {name} matrix for {rows} rows")


def _table(path: Path, columns: int | None = None, *, continuous: bool = False) -> np.ndarray:
    """Read one row per record. Integer conversion must reject fractional IDs."""
    if path.resolve(strict=True) != path.absolute() or not path.is_file():
        raise ValueError(f"expected a regular file without symlinks: {path.name}")
    opener = gzip.open if path.suffix == ".gz" else open
    dtype = np.float64 if continuous else np.int64
    with opener(path, "rb") as stream:
        if not stream.peek(1):
            if columns is None:
                raise ValueError(f"cannot infer feature width from empty {path.name}")
            return np.empty((0, columns), dtype=dtype)

        def rows():
            for number, line in enumerate(stream, 1):
                if not line.strip():
                    raise ValueError(f"empty row in {path.name} at {number}")
                yield line

        values = np.loadtxt(
            rows(), dtype=dtype, delimiter=",", comments=None, ndmin=2,
            converters=None if continuous else int,
        )
    if columns is not None and values.shape[1] != columns:
        raise ValueError(f"{path.name} requires {columns} columns")
    return values


def _groups(owners: np.ndarray, count: int) -> list[np.ndarray]:
    """Group original row positions by graph ID, preserving order within a graph."""
    cuts = np.bincount(owners, minlength=count).cumsum()[:-1]
    return np.split(np.argsort(owners, kind="stable"), cuts)


def load_tu(root: str | Path, name: str, *, fields: Iterable[str] = ()) -> list[Graph]:
    """Load TU structure and only the requested optional fields from the raw directory."""
    if not isinstance(name, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", name):
        raise ValueError("invalid TU file prefix")
    fields = tuple(fields)
    if (any(type(field) is not str or field not in TU_FIELDS for field in fields)
            or len(fields) != len(set(fields))):
        raise ValueError("unexpected or duplicate TU field")

    def raw(field: str, columns: int | None = None) -> np.ndarray:
        return _table(Path(root) / f"{name}_{field}.txt", columns,
                      continuous=field.endswith("_attributes"))

    owners = raw("graph_indicator", 1)[:, 0]
    if not len(owners) or owners.min() < 1 or owners.max() > len(owners):
        raise ValueError("invalid TU graph IDs")
    count = int(owners.max())
    owners -= 1
    nodes = _groups(owners, count)
    local = np.empty_like(owners)
    for ids in nodes:
        if not len(ids):
            raise ValueError("missing TU graph ID")
        local[ids] = np.arange(len(ids))

    edges = raw("A", 2)
    if edges.size and (edges.min() < 1 or edges.max() > len(owners)):
        raise ValueError("invalid TU endpoint")
    edges -= 1
    edge_owners = owners[edges[:, 0]]
    if not np.array_equal(edge_owners, owners[edges[:, 1]]):
        raise ValueError("cross-graph TU edge")

    data = {}
    for field in fields:
        values = raw(field)
        if len(values) != (len(owners) if field.startswith("node_") else len(edges)):
            raise ValueError(f"wrong row count for {field}")
        data[field] = values

    result = []
    for gid, rows in enumerate(_groups(edge_owners, count)):
        features = {
            field: values[nodes[gid] if field.startswith("node_") else rows]
            for field, values in data.items()
        }
        result.append(Graph(gid, len(nodes[gid]), local[edges[rows]].T.copy(), **features))
    return result


def load_ogb(root: str | Path) -> list[Graph]:
    """Load the five raw OGB CSV.gz tables with integer node and edge features."""
    node_counts, edge_counts, endpoints, node_features, edge_features = (
        Path(root) / name for name in OGB_FILES
    )
    nodes = _table(node_counts, 1)[:, 0].tolist()
    edges = _table(edge_counts, 1)[:, 0].tolist()
    if not nodes or len(nodes) != len(edges) or min(nodes) < 1 or min(edges) < 0:
        raise ValueError("invalid OGB graph counts")
    pairs = _table(endpoints, 2)
    x = _table(node_features)
    attr = _table(edge_features)
    if sum(nodes) != len(x) or not (sum(edges) == len(pairs) == len(attr)):
        raise ValueError("inconsistent OGB row counts")

    result = []
    i = j = 0
    for gid, (n, m) in enumerate(zip(nodes, edges, strict=True)):
        result.append(Graph(
            gid, n, pairs[j:j + m].T.copy(),
            node_attributes=x[i:i + n].copy(),
            edge_attributes=attr[j:j + m].copy(),
        ))
        i += n
        j += m
    return result
