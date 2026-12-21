"""Exhaustive brute-force nearest-neighbour search (the exact baseline).

The scan is a vectorised NumPy pass: matrix-vector products for cosine/dot,
a squared-difference norm for Euclidean.  Selection uses ``np.argpartition``
followed by an explicit sort of the kept candidates.  Ties are broken by
ascending row index (insertion order).
"""

from __future__ import annotations

import numpy as np

from .store import VectorStore, as_vector


def validate_k(k) -> int:
    if isinstance(k, bool) or not isinstance(k, (int, np.integer)) or k < 0:
        raise ValueError("k must be a non-negative integer")
    return int(k)


class BruteForceIndex:
    def __init__(self, store: VectorStore):
        self.store = store

    def _scores(self, query: np.ndarray) -> np.ndarray:
        vectors = self.store.vectors
        metric = self.store.metric
        if metric == "dot":
            return (vectors @ query).astype(np.float64)
        if metric == "cosine":
            q_norm = float(np.linalg.norm(query.astype(np.float64)))
            out = np.zeros(len(vectors), dtype=np.float64)
            if q_norm == 0.0 or len(vectors) == 0:
                return out
            norms = np.linalg.norm(vectors, axis=1).astype(np.float64)
            denom = norms * q_norm
            dots = (vectors @ query).astype(np.float64)
            np.divide(dots, denom, out=out, where=denom > 0)
            np.clip(out, -1.0, 1.0, out=out)
            return out
        diff = vectors - query
        return np.sqrt(np.einsum("ij,ij->i", diff, diff)).astype(np.float64)

    def search(self, query, k: int = 10) -> list[tuple[str, float]]:
        k = validate_k(k)
        q = as_vector(query, self.store.dim)
        n = len(self.store)
        if k == 0 or n == 0:
            return []
        k = min(k, n)
        scores = self._scores(q)
        higher_is_better = self.store.metric in ("cosine", "dot")
        key = -scores if higher_is_better else scores
        if k < n:
            part = np.argpartition(key, k - 1)[:k]
        else:
            part = np.arange(n)
        order = np.lexsort((part, key[part]))
        chosen = part[order][:k]
        return [(self.store.id_at(int(row)), float(scores[row])) for row in chosen]
