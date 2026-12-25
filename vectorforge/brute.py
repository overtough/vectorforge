"""Exhaustive brute-force nearest-neighbour search (the exact baseline).

The scan is a vectorised NumPy pass: matrix-vector products for cosine/dot,
a squared-difference norm for Euclidean.  Selection uses ``np.argpartition``
followed by an explicit sort of the kept candidates.  Ties are broken by
ascending row index (insertion order).
"""

from __future__ import annotations

import numpy as np

from . import _native
from .store import VectorStore, as_vector, filter_predicate


def validate_k(k) -> int:
    if isinstance(k, bool) or not isinstance(k, (int, np.integer)) or k < 0:
        raise ValueError("k must be a non-negative integer")
    return int(k)


def score_vectors(
    vectors: np.ndarray,
    query: np.ndarray,
    metric: str,
    norms: np.ndarray | None = None,
) -> np.ndarray:
    """Scores of each row of a ``(m, d)`` float32 matrix against one query.

    ``norms`` optionally supplies precomputed float64 row L2 norms for cosine
    (e.g. ``VectorStore.row_norms()`` selected to the same rows); when omitted
    they are computed here.  An optional compiled C helper handles the same
    operations when available; otherwise the pure NumPy path below runs.
    """
    if metric == "euclidean":
        native = _native.scan_l2(vectors, query)
        if native is not None:
            return native
    if metric == "dot":
        return (vectors @ query).astype(np.float64)
    if metric == "cosine":
        out = np.zeros(len(vectors), dtype=np.float64)
        q_norm = float(np.linalg.norm(query.astype(np.float64)))
        if q_norm == 0.0 or len(vectors) == 0:
            return out
        if norms is None:
            norms = np.linalg.norm(vectors, axis=1).astype(np.float64)
        else:
            norms = np.asarray(norms, dtype=np.float64)
        denom = norms * q_norm
        dots = (vectors @ query).astype(np.float64)
        np.divide(dots, denom, out=out, where=denom > 0)
        np.clip(out, -1.0, 1.0, out=out)
        return out
    diff = vectors - query
    return np.sqrt(np.einsum("ij,ij->i", diff, diff)).astype(np.float64)


def select_top_k(scores: np.ndarray, k: int, higher_is_better: bool) -> np.ndarray:
    """Indices of the best ``k`` scores, best first; ties -> lower index."""
    n = len(scores)
    k = min(int(k), n)
    if k <= 0:
        return np.empty(0, dtype=np.int64)
    key = -scores if higher_is_better else scores
    if k < n:
        part = np.argpartition(key, k - 1)[:k]
    else:
        part = np.arange(n)
    order = np.lexsort((part, key[part]))
    return np.asarray(part[order][:k], dtype=np.int64)


class BruteForceIndex:
    def __init__(self, store: VectorStore):
        self.store = store

    def _scores(self, query: np.ndarray, rows: np.ndarray | None = None) -> np.ndarray:
        vectors = self.store.vectors if rows is None else self.store.vectors[rows]
        norms = None
        if self.store.metric == "cosine":
            all_norms = self.store.row_norms()
            norms = all_norms if rows is None else all_norms[rows]
        return score_vectors(vectors, query, self.store.metric, norms=norms)

    def search(self, query, k: int = 10, filter=None) -> list[tuple[str, float]]:
        """Exact top-k among alive rows matching ``filter``.

        ``filter`` is a metadata dict (every key must be present and equal) or
        a ``callable(metadata, id) -> bool``; it is combined with the alive
        mask.  Ties are broken by ascending row index, and if fewer than ``k``
        rows are allowed all of them are returned.
        """
        k = validate_k(k)
        q = as_vector(query, self.store.dim)
        predicate = filter_predicate(self.store, filter)
        if k == 0 or len(self.store) == 0:
            return []
        metric = self.store.metric
        higher_is_better = metric in ("cosine", "dot")
        if predicate is None and self.store.active_count == len(self.store):
            # No tombstones: scan the store's contiguous matrix directly instead
            # of copying every row through a fancy-index mask on each query.
            scores = score_vectors(
                self.store.vectors,
                q,
                metric,
                norms=self.store.row_norms() if metric == "cosine" else None,
            )
            chosen = select_top_k(scores, k, higher_is_better)
            return [(self.store.id_at(int(i)), float(scores[i])) for i in chosen]
        if predicate is None:
            rows = np.flatnonzero(self.store.alive)
        else:
            rows = np.fromiter(
                (row for row in range(len(self.store)) if predicate(row)),
                dtype=np.int64,
            )
        if len(rows) == 0:
            return []
        scores = self._scores(q, rows)
        chosen = select_top_k(scores, k, higher_is_better)
        return [(self.store.id_at(int(rows[i])), float(scores[i])) for i in chosen]
