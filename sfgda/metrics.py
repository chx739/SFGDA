"""Pure scoring helpers for the independent scorer after blind freeze.

The caller verifies authorization, example alignment and the split/configuration
identity. Target labels and these results must stay out of adaptation and model
selection. This module performs no I/O.
"""

import math
import sys
from bisect import bisect_right
from collections import defaultdict
from collections.abc import Iterable
from numbers import Integral, Real

import numpy as np
from numpy.ma import is_masked
from numpy.typing import ArrayLike


Metrics = dict[str, float | None]
_RATES = {"accuracy", "roc_auc", "balanced_accuracy", "ece", "positive_rate",
          "recall_0", "recall_1"}


def _integer(value: int) -> int:
    if isinstance(value, bool) or not isinstance(value, Integral):
        raise ValueError("expected an integer identifier or bin count")
    return int(value)


def _number(value: Real) -> float:
    if isinstance(value, bool) or not isinstance(value, Real):
        raise ValueError("expected a real number")
    try:
        result = float(value)
    except OverflowError as exc:
        raise ValueError("number outside float64 range") from exc
    if not math.isfinite(result):
        raise ValueError("expected a finite number")
    return result


def _auc(y: np.ndarray, p: np.ndarray) -> float:
    """Count positive-negative pairs by ascending score, awarding half for ties."""
    levels, group = np.unique(p, return_inverse=True)
    pos = np.bincount(group[y], minlength=len(levels))
    neg = np.bincount(group[~y], minlength=len(levels))
    wins = pos * (np.cumsum(neg) - 0.5 * neg)
    return math.fsum(wins) / (int(pos.sum()) * int(neg.sum()))


def _ece(y: np.ndarray, p: np.ndarray, bins: int) -> float:
    # Compare to k/bins directly so exact boundaries go to the right bin.
    # Only occupied bins require storage. fsum avoids order-sensitive cancellation.
    edges = range(1, bins)
    residuals = defaultdict(list)
    for probability, label in zip(p.tolist(), y.tolist(), strict=True):
        index = bisect_right(edges, probability, key=lambda k: k / bins)
        residuals[index].append(probability - label)
    return math.fsum(abs(math.fsum(group)) for group in residuals.values()) / len(y)


def binary_metrics(y_true: ArrayLike, scores: ArrayLike, *,
                   threshold: float = 0.5, bins: int = 15) -> Metrics:
    """Score two aligned, nonempty 1-D vectors of 0/1 labels and P(Y=1).

    Probabilities are evaluated in float64. Predictions use p >= threshold.
    All rates use [0, 1], including positive_rate (predicted positive fraction).
    ROC AUC uses the original probabilities with half credit for tied pairs.
    A missing class makes its recall, balanced accuracy and ROC AUC undefined
    (None). NLL is in nats with the true-class probability floored at 1e-15
    for this metric alone. ECE weights each bin's absolute difference between
    mean probability and positive frequency by its fraction of examples.
    Equal-width bins include the left endpoint, with 1 in the final bin.
    """
    threshold, bins = _number(threshold), _integer(bins)
    if not 0 <= threshold <= 1 or not 1 <= bins <= sys.maxsize:
        raise ValueError("threshold must be in [0, 1] and bins a positive index")
    if is_masked(y_true) or is_masked(scores):
        raise ValueError("masked observations are not allowed")
    y, p = np.asarray(y_true), np.asarray(scores)
    if y.ndim != 1 or not y.size or p.shape != y.shape:
        raise ValueError("expected equal-sized nonempty vectors")
    if y.dtype.kind not in "biuf" or not np.all((y == 0) | (y == 1)):
        raise ValueError("expected binary labels")
    if p.dtype.kind not in "iuf" or not np.all((0 <= p) & (p <= 1)):
        raise ValueError("expected finite positive-class probabilities in [0, 1]")
    y, p = y.astype(bool, copy=False), p.astype(np.float64, copy=False)
    predicted = p >= threshold
    n = len(y)
    pos = int(y.sum())
    rec0 = int((~predicted & ~y).sum()) / (n - pos) if pos < n else None
    rec1 = int((predicted & y).sum()) / pos if pos else None
    both = rec0 is not None and rec1 is not None

    # Keep log1p precision near zero and cap infinite losses at the endpoints.
    with np.errstate(divide="ignore"):
        loss = np.where(y, -np.log(p), -np.log1p(-p))
    return {
        "accuracy": int((predicted == y).sum()) / n,
        "roc_auc": _auc(y, p) if both else None,
        "balanced_accuracy": (rec0 + rec1) / 2 if both else None,
        "nll": math.fsum(np.minimum(loss, -math.log(1e-15))) / n,
        "ece": _ece(y, p, bins),
        "positive_rate": int(predicted.sum()) / n,
        "recall_0": rec0,
        "recall_1": rec1,
    }


def _validated(metrics: Metrics) -> Metrics:
    if not isinstance(metrics, dict) or not metrics:
        raise ValueError("expected a nonempty metric dictionary")
    result = {}
    for name, value in metrics.items():
        if not isinstance(name, str) or not name.strip():
            raise ValueError("invalid metric name")
        if value is not None:
            value = _number(value)
            if name in _RATES and not 0 <= value <= 1:
                raise ValueError(f"{name} outside [0, 1]")
            if name == "nll" and value < 0:
                raise ValueError("negative NLL")
        result[name] = value
    return result


def _mean(group: list[Metrics]) -> Metrics:
    result = {}
    for name in sorted(group[0]):
        values = [row[name] for row in group]
        result[name] = None if None in values else math.fsum(values) / len(values)
    return result


def aggregate(rows: Iterable[tuple[int, int, int, Metrics]], *,
              directions: Iterable[tuple[int, int]], seeds: Iterable[int]) -> dict:
    """Aggregate one split and configuration over an explicit paired grid.

    Supply unique non-self (source, target) pairs and unique integer seeds.
    Each (source, target, seed, metrics) row must occur exactly once in this
    grid. Every cell must contain the same nonempty set of named metrics, each
    a finite number or None. Any None propagates for that metric at both levels.

    Returns sorted "seeds", sorted "directions" records (source, target and
    the seed means in "metrics"), and "overall" (equal-weight direction means).
    """
    pairs = [(_integer(s), _integer(t)) for s, t in directions]
    ids = sorted(_integer(seed) for seed in seeds)
    if not pairs or len(set(pairs)) != len(pairs) or any(s == t for s, t in pairs):
        raise ValueError("expected unique non-self directions")
    if not ids or len(set(ids)) != len(ids):
        raise ValueError("expected unique seeds")

    pending = {(s, t, seed) for s, t in pairs for seed in ids}
    cells = {}
    names = None
    for source, target, seed, metrics in rows:
        key = (_integer(source), _integer(target), _integer(seed))
        if key not in pending:
            raise ValueError(f"duplicate or unregistered cell {key}")
        pending.remove(key)
        cells[key] = _validated(metrics)
        if names is None:
            names = cells[key].keys()
        elif cells[key].keys() != names:
            raise ValueError(f"inconsistent metric names in cell {key}")
    if pending:
        raise ValueError(f"missing cells {sorted(pending)}")

    records = []
    for s, t in sorted(pairs):
        metrics = _mean([cells[s, t, seed] for seed in ids])
        records.append({"source": s, "target": t, "metrics": metrics})
    return {"seeds": ids, "directions": records,
            "overall": _mean([record["metrics"] for record in records])}
