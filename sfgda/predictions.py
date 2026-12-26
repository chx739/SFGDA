"""Blind prediction transport, independent of label files and scoring."""

import numpy as np
from numpy.ma import is_masked

from ._arrays import graph_ids, read_npz, write_npz


def _check_scores(scores, ids):
    if is_masked(scores):
        raise ValueError("masked predictions")
    p = np.asarray(scores)
    if (p.shape != ids.shape or p.dtype.kind not in "iuf" or not np.isfinite(p).all()
            or (p < 0).any() or (p > 1).any()):
        raise ValueError("expected one positive-class probability per graph")
    return p.astype(np.float64, copy=False)


def save_predictions(path, ids, scores, *, unit):
    """Return a candidate digest for the coordinator, not a scoring release."""
    if not isinstance(unit, str) or not unit.strip() or "\x00" in unit:
        raise ValueError("require a nonempty run-specific unit key")
    ids = graph_ids(ids)
    return write_npz(path, ids=ids, scores=_check_scores(scores, ids), unit=np.asarray(unit))


def check_predictions(path, *, sha256, unit, expected_ids):
    """Match the controller's frozen digest, unit identity and original roster."""
    payload = read_npz(path, sha256, ("ids", "scores", "unit"))
    key = payload["unit"]
    if (key.shape != () or key.dtype.kind != "U" or key.item() != unit
            or not isinstance(unit, str) or not unit.strip() or "\x00" in unit):
        raise ValueError("prediction unit mismatch")
    ids = graph_ids(payload["ids"])
    if not np.array_equal(ids, graph_ids(expected_ids)):
        raise ValueError("prediction ID or order mismatch")
    return _check_scores(payload["scores"], ids)
