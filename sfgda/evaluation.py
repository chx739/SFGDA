"""Scorer-only I/O. Obtain external authorization before invoking these functions."""

import gzip
import json
from pathlib import Path
import re

import numpy as np

from ._arrays import graph_ids
from .metrics import binary_metrics
from .predictions import check_predictions


def read_binary_labels(path, ids, *, n_graphs, classes):
    """Read only requested labels, preserving roster order.

    Supports TU graph_labels.txt and OGB graph-label.csv.gz with one integer
    per line. classes=(negative, positive) must be fixed in advance. Never
    infer the mapping by looking at the target class distribution.
    """
    ids = graph_ids(ids, n_graphs)
    if (not isinstance(classes, (tuple, list)) or len(classes) != 2
            or any(type(x) is not int for x in classes) or classes[0] == classes[1]):
        raise ValueError("predeclare two distinct integer classes")
    positions = {int(gid): i for i, gid in enumerate(ids)}
    y = np.empty(len(ids), dtype=np.int64)
    opener = gzip.open if Path(path).suffix == ".gz" else open
    with opener(path, "rb") as f:
        for gid in range(n_graphs):
            raw = f.readline()
            if not raw:
                raise ValueError("short label file")
            if gid not in positions:
                continue
            raw = raw.strip()
            if not re.fullmatch(rb"[+-]?[0-9]+", raw) or int(raw) not in classes:
                raise ValueError("unknown or malformed class")
            y[positions[gid]] = int(raw) == classes[1]
        if f.read(1):
            raise ValueError("extra rows in label file")
    return y


def score_frozen(path, *, sha256, unit, expected_ids, label_path, n_graphs,
                 classes, threshold=0.5, bins=15):
    """Score one preapproved unit in an isolated scorer or fresh verifier.

    Pin every argument in the external run record, including label identity,
    expected IDs, class order and decision rule. This library does not grant
    access or implement run-level approval.
    """
    ids = graph_ids(expected_ids, n_graphs)
    scores = check_predictions(path, sha256=sha256, unit=unit, expected_ids=ids)
    labels = read_binary_labels(label_path, ids, n_graphs=n_graphs, classes=classes)
    metrics = binary_metrics(labels, scores, threshold=threshold, bins=bins)
    return {"unit": unit, "sha256": sha256, "classes": list(classes),
            "threshold": threshold, "bins": bins, "count": len(ids), "metrics": metrics}


def report_bytes(result):
    """Canonical UTF-8, LF. Recompute in another process and compare exact bytes."""
    return (json.dumps(result, allow_nan=False, sort_keys=True,
                       separators=(",", ":")) + "\n").encode("utf-8")
