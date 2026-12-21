"""Distance and similarity metrics implemented from scratch in pure Python.

Score conventions (what search returns):
    cosine    -> cosine similarity, higher is better (range [-1, 1])
    dot       -> dot product, higher is better (unbounded)
    euclidean -> Euclidean distance, lower is better (>= 0)

``metric_distance`` returns a lower-is-better *internal* distance used by the
ANN index.  For Euclidean it is the squared L2 distance (same ordering, no
sqrt).  ``score_to_distance`` / ``distance_to_score`` convert between the two
conventions.

Zero vectors: cosine similarity with a zero vector is defined as 0.0 (instead
of NaN), so a zero query scores everything equally at 0.0.
"""

from __future__ import annotations

from collections.abc import Sequence
import math

METRICS = ("cosine", "dot", "euclidean")
HIGHER_IS_BETTER = {"cosine": True, "dot": True, "euclidean": False}


def validate_metric(metric: str) -> None:
    if metric not in METRICS:
        raise ValueError(f"unknown metric {metric!r}; expected one of {METRICS}")


def _check_same_dim(a: Sequence[float], b: Sequence[float]) -> None:
    if len(a) != len(b):
        raise ValueError(f"dimension mismatch: {len(a)} vs {len(b)}")


def dot(a: Sequence[float], b: Sequence[float]) -> float:
    """Dot product of two equal-length vectors."""
    _check_same_dim(a, b)
    total = 0.0
    for x, y in zip(a, b):
        total += float(x) * float(y)
    return total


def _l2_norm(a: Sequence[float]) -> float:
    total = 0.0
    for x in a:
        x = float(x)
        total += x * x
    return math.sqrt(total)


def euclidean(a: Sequence[float], b: Sequence[float]) -> float:
    """Euclidean (L2) distance between two equal-length vectors."""
    _check_same_dim(a, b)
    total = 0.0
    for x, y in zip(a, b):
        d = float(x) - float(y)
        total += d * d
    return math.sqrt(total)


def cosine_similarity(a: Sequence[float], b: Sequence[float]) -> float:
    """Cosine similarity; 0.0 if either vector has zero norm."""
    _check_same_dim(a, b)
    na = _l2_norm(a)
    nb = _l2_norm(b)
    if na == 0.0 or nb == 0.0:
        return 0.0
    return dot(a, b) / (na * nb)


def metric_score(metric: str, a: Sequence[float], b: Sequence[float]) -> float:
    """User-facing score in the metric's natural direction."""
    validate_metric(metric)
    if metric == "cosine":
        return cosine_similarity(a, b)
    if metric == "dot":
        return dot(a, b)
    return euclidean(a, b)


def metric_distance(metric: str, a: Sequence[float], b: Sequence[float]) -> float:
    """Lower-is-better internal distance (Euclidean is squared, no sqrt)."""
    validate_metric(metric)
    if metric == "cosine":
        return 1.0 - cosine_similarity(a, b)
    if metric == "dot":
        return -dot(a, b)
    return euclidean(a, b) ** 2


def score_to_distance(metric: str, score: float) -> float:
    validate_metric(metric)
    if metric == "cosine":
        return 1.0 - score
    if metric == "dot":
        return -score
    return score * score


def distance_to_score(metric: str, distance: float) -> float:
    validate_metric(metric)
    if metric == "cosine":
        # clamp tiny float32 overshoot so cosine stays in [-1, 1]
        return min(1.0, max(-1.0, 1.0 - distance))
    if metric == "dot":
        return -distance
    return math.sqrt(max(distance, 0.0))
