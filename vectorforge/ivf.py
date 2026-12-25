"""IVF-Flat inverted-file ANN index with a from-scratch k-means quantizer.

Vectors are partitioned into up to ``nlist`` Voronoi cells:

1. ``_kmeanspp`` seeds centroids with k-means++ (seeded RNG).
2. Lloyd iterations alternate squared-L2 assignment (``_assign``) and centroid
   means (``_update``); empty clusters are reseeded to the points farthest
   from their current centroid.
3. Each stored row is assigned to its nearest centroid, forming inverted lists
   of row ids.
4. A query ranks all centroids with the store's metric, scans the rows in the
   ``nprobe`` best lists (probing further only if fewer than ``k`` candidates
   were collected), and applies the exact metric to those candidates.

NumPy is used for basic linear algebra only (matrix products, inverse-free
centroid means via a one-hot indicator matrix); the clustering loop, list
management, probing and ranking logic live here.  Rows are store row ids, and
``insert_row`` appends incrementally to the nearest existing cell (centroids are
not retrained until ``build`` is called again).
"""

from __future__ import annotations

import struct

import numpy as np

from .brute import score_vectors, select_top_k, validate_k
from .metrics import HIGHER_IS_BETTER
from .store import VectorStore, as_vector, filter_predicate

DEFAULT_NLIST = 64
DEFAULT_NPROBE = 8
DEFAULT_KMEANS_ITERS = 20

_UINT32 = struct.Struct("<I")


def validate_ivf_params(nlist, nprobe, kmeans_iters, seed) -> tuple[int, int, int, int]:
    for name, value, minimum in (
        ("nlist", nlist, 1),
        ("nprobe", nprobe, 1),
        ("kmeans_iters", kmeans_iters, 1),
    ):
        if isinstance(value, bool) or not isinstance(value, (int, np.integer)) or int(value) < minimum:
            raise ValueError(f"{name} must be an integer >= {minimum}")
    if isinstance(seed, bool) or not isinstance(seed, (int, np.integer)):
        raise ValueError("seed must be an integer")
    return int(nlist), int(nprobe), int(kmeans_iters), int(seed)


def _l2_norms(matrix: np.ndarray) -> np.ndarray:
    return np.einsum("ij,ij->i", matrix, matrix).astype(np.float32)


def _sq_l2_to_centroid(vectors: np.ndarray, x_norms: np.ndarray, centroid: np.ndarray) -> np.ndarray:
    """Squared L2 distance from every row to one point (BLAS expansion)."""
    d = x_norms + float(np.dot(centroid, centroid)) - 2.0 * (vectors @ centroid)
    return np.maximum(d, 0.0).astype(np.float32)


def _assign(vectors: np.ndarray, x_norms: np.ndarray, centroids: np.ndarray):
    """Assign each row to its nearest centroid; returns (labels, min_dists)."""
    c_norms = _l2_norms(centroids)
    dists = x_norms[:, None] - 2.0 * (vectors @ centroids.T) + c_norms[None, :]
    labels = np.argmin(dists, axis=1)
    min_d = dists[np.arange(len(vectors)), labels]
    return labels.astype(np.int64), np.maximum(min_d, 0.0).astype(np.float64)


def _kmeanspp(vectors: np.ndarray, k: int, rng: np.random.Generator) -> np.ndarray:
    """k-means++ seeding: each new centroid sampled ∝ squared distance."""
    n = len(vectors)
    centroids = np.empty((k, vectors.shape[1]), dtype=np.float32)
    x_norms = _l2_norms(vectors)
    first = int(rng.integers(n))
    centroids[0] = vectors[first]
    chosen = np.zeros(n, dtype=bool)
    chosen[first] = True
    closest = _sq_l2_to_centroid(vectors, x_norms, centroids[0]).astype(np.float64)
    for c in range(1, k):
        total = float(closest.sum())
        if total > 0.0:
            idx = int(rng.choice(n, p=closest / total))
        else:
            remaining = np.flatnonzero(~chosen)
            idx = int(remaining[rng.integers(len(remaining))]) if len(remaining) else int(rng.integers(n))
        centroids[c] = vectors[idx]
        chosen[idx] = True
        if c + 1 < k:
            new_d = _sq_l2_to_centroid(vectors, x_norms, centroids[c]).astype(np.float64)
            closest = np.minimum(closest, new_d)
            closest[chosen] = 0.0
    return centroids


def _update(
    vectors: np.ndarray,
    labels: np.ndarray,
    min_d: np.ndarray,
    centroids: np.ndarray,
) -> np.ndarray:
    """Centroid means; empty clusters are reseeded to farthest points."""
    n = len(vectors)
    k = len(centroids)
    indicator = np.zeros((k, n), dtype=np.float32)
    indicator[labels, np.arange(n)] = 1.0
    counts = indicator.sum(axis=1)
    new_centroids = np.empty_like(centroids)
    sums = indicator @ vectors  # (k, n) @ (n, d) -> per-cluster sums
    nonempty = counts > 0
    new_centroids[nonempty] = sums[nonempty] / counts[nonempty, None]
    empty = np.flatnonzero(~nonempty)
    if len(empty):
        far = np.argsort(-min_d, kind="stable")
        for pos, cluster in enumerate(empty):
            new_centroids[cluster] = vectors[far[pos % n]]
    return new_centroids


def kmeans(vectors: np.ndarray, k: int, iters: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """Lloyd's k-means with k-means++ init over ``vectors`` (n >= k >= 1)."""
    rng = np.random.default_rng(seed)
    centroids = _kmeanspp(vectors, k, rng)
    x_norms = _l2_norms(vectors)
    labels: np.ndarray | None = None
    for _ in range(iters):
        new_labels, min_d = _assign(vectors, x_norms, centroids)
        if labels is not None and np.array_equal(new_labels, labels):
            labels = new_labels
            break
        labels = new_labels
        centroids = _update(vectors, labels, min_d, centroids)
    labels, _ = _assign(vectors, x_norms, centroids)
    return centroids.astype(np.float32, copy=False), labels


class IvfFlatIndex:
    def __init__(
        self,
        store: VectorStore,
        nlist: int = DEFAULT_NLIST,
        nprobe: int = DEFAULT_NPROBE,
        kmeans_iters: int = DEFAULT_KMEANS_ITERS,
        seed: int = 42,
    ):
        self.nlist, self.nprobe, self.kmeans_iters, self.seed = validate_ivf_params(
            nlist, nprobe, kmeans_iters, seed
        )
        self.store = store
        self.centroids = np.empty((0, store.dim), dtype=np.float32)
        self.labels = np.empty(0, dtype=np.uint32)
        self._lists: list[np.ndarray] = []

    # ------------------------------------------------------------------- build
    def _rebuild_lists(self) -> None:
        k = len(self.centroids)
        order = np.argsort(self.labels, kind="stable")
        counts = np.bincount(self.labels, minlength=k) if k else np.empty(0, dtype=np.int64)
        self._lists = []
        start = 0
        for count in counts:
            self._lists.append(np.asarray(order[start : start + count], dtype=np.int64))
            start += int(count)

    def build(self) -> "IvfFlatIndex":
        """Retrain k-means on all stored vectors and rebuild inverted lists."""
        n = len(self.store)
        if n == 0:
            self.centroids = np.empty((0, self.store.dim), dtype=np.float32)
            self.labels = np.empty(0, dtype=np.uint32)
            self._lists = []
            return self
        k = min(self.nlist, n)
        centroids, labels = kmeans(self.store.vectors, k, self.kmeans_iters, self.seed)
        self.centroids = centroids
        self.labels = labels.astype(np.uint32)
        self._rebuild_lists()
        return self

    def _nearest_centroid(self, vector: np.ndarray) -> int:
        scores = score_vectors(self.centroids, vector, self.store.metric)
        if HIGHER_IS_BETTER[self.store.metric]:
            return int(np.argmax(scores))
        return int(np.argmin(scores))

    def insert_row(self, row: int | None = None) -> None:
        """Append a newly stored row to the nearest existing inverted list."""
        if row is None:
            row = len(self.store) - 1
        if row < 0 or row >= len(self.store):
            raise ValueError(f"row {row} out of range")
        if row != len(self.labels):
            raise ValueError(
                f"rows must be inserted in order: expected {len(self.labels)}, got {row}"
            )
        if len(self.centroids) == 0:
            # index was built over an empty store: train on the current rows
            self.build()
            return
        label = self._nearest_centroid(self.store.vectors[row])
        self.labels = np.concatenate([self.labels, np.array([label], dtype=np.uint32)])
        self._lists[label] = np.append(self._lists[label], np.int64(row))

    # ------------------------------------------------------------------ search
    def search(
        self,
        query,
        k: int = 10,
        nprobe: int | None = None,
        filter=None,
    ) -> list[tuple[str, float]]:
        """Exact-metric top-k among alive rows matching ``filter``.

        Only probed lists contribute candidates; probing expands one list at a
        time until at least ``k`` allowed rows are collected or every list has
        been probed.  Deleted rows and rows rejected by the filter are
        skipped (they do not count toward the ``k`` candidates), so fewer
        than ``k`` results only happen when fewer than ``k`` allowed rows
        exist in all lists.  Tie order follows ascending row index.
        """
        k = validate_k(k)
        if nprobe is not None and (
            isinstance(nprobe, bool) or not isinstance(nprobe, (int, np.integer)) or nprobe < 1
        ):
            raise ValueError("nprobe must be an integer >= 1")
        q = as_vector(query, self.store.dim)
        predicate = filter_predicate(self.store, filter)
        n = len(self.store)
        n_clusters = len(self.centroids)
        if k == 0 or n == 0 or n_clusters == 0:
            return []
        probe = min(self.nprobe if nprobe is None else int(nprobe), n_clusters)
        higher = HIGHER_IS_BETTER[self.store.metric]
        centroid_scores = score_vectors(self.centroids, q, self.store.metric)
        ranking = select_top_k(centroid_scores, n_clusters, higher)
        alive_buf = self.store._alive_buf
        collected = np.empty(0, dtype=np.int64)
        probed = 0
        # probe further until k allowed candidates are collected or all lists are used
        while True:
            for c in ranking[probed:probe]:
                rows = self._lists[int(c)]
                if predicate is not None:
                    if len(rows):
                        keep = np.fromiter(
                            (predicate(int(row)) for row in rows),
                            dtype=bool,
                            count=len(rows),
                        )
                        rows = rows[keep]
                else:
                    rows = rows[alive_buf[rows]]
                if len(rows):
                    collected = np.concatenate([collected, rows])
            probed = probe
            if len(collected) >= k or probe >= n_clusters:
                break
            probe += 1
        if len(collected) == 0:
            return []
        candidates = np.sort(collected)
        norms = None
        if self.store.metric == "cosine":
            norms = self.store.row_norms()[candidates]
        scores = score_vectors(
            self.store.vectors[candidates], q, self.store.metric, norms=norms
        )
        chosen = select_top_k(scores, k, higher)
        return [(self.store.id_at(int(candidates[i])), float(scores[i])) for i in chosen]

    # -------------------------------------------------------------- serialising
    def memory_bytes(self) -> int:
        """Packed footprint: centroids + labels + inverted-list row ids."""
        return (
            self.centroids.nbytes
            + self.labels.nbytes
            + sum(int(a.nbytes) for a in self._lists)
        )

    def meta(self) -> dict:
        return {
            "type": "ivf",
            "nlist": self.nlist,
            "clusters": int(len(self.centroids)),
            "nprobe": self.nprobe,
            "kmeans_iters": self.kmeans_iters,
            "seed": self.seed,
        }

    def write_state(self, f) -> None:
        """Write uint32 cluster count, float32 centroids, uint32 row labels."""
        k = len(self.centroids)
        f.write(_UINT32.pack(k))
        if k:
            f.write(np.ascontiguousarray(self.centroids, dtype="<f4").tobytes())
        f.write(np.ascontiguousarray(self.labels, dtype="<u4").tobytes())

    @classmethod
    def from_state(cls, store: VectorStore, meta: dict, f) -> "IvfFlatIndex":
        try:
            params = {key: int(meta[key]) for key in ("nlist", "nprobe", "kmeans_iters", "seed")}
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError("corrupt index: bad IVF metadata") from exc
        index = cls(store, **params)
        n = len(store)
        raw = f.read(4)
        if len(raw) != 4:
            raise ValueError("corrupt index: truncated IVF header")
        (k,) = _UINT32.unpack(raw)
        if "clusters" in meta and int(meta["clusters"]) != k:
            raise ValueError("corrupt index: cluster count mismatch")
        if (n == 0 and k != 0) or (n > 0 and not 1 <= k <= min(index.nlist, n)):
            raise ValueError("corrupt index: invalid IVF cluster count")
        raw = f.read(k * store.dim * 4)
        if len(raw) != k * store.dim * 4:
            raise ValueError("corrupt index: truncated IVF centroids")
        centroids = np.frombuffer(raw, dtype="<f4").reshape(k, store.dim).astype(np.float32, copy=True)
        if not np.all(np.isfinite(centroids)):
            raise ValueError("corrupt index: non-finite IVF centroids")
        raw = f.read(n * 4)
        if len(raw) != n * 4:
            raise ValueError("corrupt index: truncated IVF labels")
        labels = np.frombuffer(raw, dtype="<u4").astype(np.uint32, copy=True)
        if n and np.any(labels >= k):
            raise ValueError("corrupt index: IVF label out of range")
        index.centroids = centroids
        index.labels = labels
        index._rebuild_lists()
        return index
