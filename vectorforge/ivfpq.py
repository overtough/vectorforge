"""IVF-PQ: inverted-file index with residual Product Quantization (from scratch).

Coarse quantizer: k-means (``ivf.kmeans``) over the effective vectors into up to
``nlist`` cells.  For cosine the effective vectors are L2-normalised rows (unit
vectors); for dot and euclidean they are the raw rows.  Each row is stored as
its coarse cell label plus a residual PQ code ``PQ(x_eff - centroid)``.

A query:
1. ranks the coarse centroids by squared L2 distance in the same effective
   space and probes the ``nprobe`` nearest cells (expanding further only if
   fewer than ``k`` alive rows matching the filter were collected);
2. scores candidate codes by Asymmetric Distance Computation (ADC):
   - cosine/dot: ``dot(q_eff, centroid) + sum_m dot(q_eff_sub, codebook_m[code_m])``
   - euclidean : ``sum_m ||(q_eff - centroid)_sub - codebook_m[code_m]||^2``
3. returns Top-K in the metric's normal direction.

With ``rerank_k > 0`` the Top-``max(k, rerank_k)`` ADC candidates (from the
probed cells, which expand until that many candidates exist or all cells are
probed) are rescored exactly against the raw stored vectors with the store
metric, and the best ``k`` exact scores are returned.  ``rerank_k == 0`` (the
default) keeps the pure ADC path and its approximate scores.

Deleted rows and rows rejected by the search filter are never collected or
returned, and they do not count toward the candidate target (``k`` or
``max(k, rerank_k)``); they stay encoded in their lists so row ids remain
stable.

Cosine zero vectors keep the exact-search convention (score 0.0): a zero query
scores every candidate 0.0 and a stored zero row scores 0.0 against any query.

Incremental ``insert_row`` encodes a new residual against the existing
codebooks and appends to the nearest cell; codebooks/centroids are retrained
only on ``build()``.
"""

from __future__ import annotations

import struct

import numpy as np

from .brute import score_vectors, select_top_k, validate_k
from .ivf import kmeans, validate_ivf_params
from .metrics import HIGHER_IS_BETTER
from .pq import (
    DEFAULT_N_CENTROIDS,
    DEFAULT_N_SUBQUANTIZERS,
    DEFAULT_PQ_KMEANS_ITERS,
    ProductQuantizer,
)
from .store import VectorStore, as_vector, filter_predicate

_UINT32 = struct.Struct("<I")


def _validate_rerank_k(rerank_k) -> int:
    if (
        isinstance(rerank_k, bool)
        or not isinstance(rerank_k, (int, np.integer))
        or int(rerank_k) < 0
    ):
        raise ValueError("rerank_k must be an integer >= 0")
    return int(rerank_k)


def _normalize_rows(vectors: np.ndarray):
    """L2-normalise rows; zero rows stay zero. Returns (unit_rows, zero_mask)."""
    x = np.asarray(vectors, dtype=np.float32)
    norms = np.linalg.norm(x.astype(np.float64), axis=1)
    out = np.zeros_like(x, dtype=np.float32)
    nonzero = norms > 0
    out[nonzero] = (x[nonzero] / norms[nonzero, None]).astype(np.float32)
    return out, ~nonzero


def _normalize_one(vector: np.ndarray):
    x = np.asarray(vector, dtype=np.float32)
    norm = float(np.linalg.norm(x.astype(np.float64)))
    if norm == 0.0:
        return np.zeros_like(x, dtype=np.float32), True
    return (x / norm).astype(np.float32), False


class IvfPqIndex:
    def __init__(
        self,
        store: VectorStore,
        nlist: int = 64,
        nprobe: int = 8,
        n_subquantizers: int = DEFAULT_N_SUBQUANTIZERS,
        n_centroids: int = DEFAULT_N_CENTROIDS,
        kmeans_iters: int = 20,
        pq_kmeans_iters: int = DEFAULT_PQ_KMEANS_ITERS,
        seed: int = 42,
        rerank_k: int = 0,
    ):
        self.nlist, self.nprobe, self.kmeans_iters, self.seed = validate_ivf_params(
            nlist, nprobe, kmeans_iters, seed
        )
        if (
            isinstance(pq_kmeans_iters, bool)
            or not isinstance(pq_kmeans_iters, (int, np.integer))
            or int(pq_kmeans_iters) < 1
        ):
            raise ValueError("pq_kmeans_iters must be an integer >= 1")
        self.pq_kmeans_iters = int(pq_kmeans_iters)
        self.rerank_k = _validate_rerank_k(rerank_k)
        # validates dim divisibility, ranges and seeds
        self.pq = ProductQuantizer(
            store.dim,
            n_subquantizers=n_subquantizers,
            n_centroids=n_centroids,
            kmeans_iters=self.pq_kmeans_iters,
            seed=self.seed,
        )
        self.n_subquantizers = self.pq.n_subquantizers
        self.n_centroids = self.pq.n_centroids
        self.store = store
        self.centroids = np.empty((0, store.dim), dtype=np.float32)
        self.labels = np.empty(0, dtype=np.uint32)
        self.codes = np.empty((0, self.n_subquantizers), dtype=self.pq.code_dtype)
        self._lists: list[np.ndarray] = []
        self._zero_rows: np.ndarray | None = (
            np.empty(0, dtype=bool) if store.metric == "cosine" else None
        )

    # --------------------------------------------------------------- indexing
    def _rebuild_lists(self) -> None:
        k = len(self.centroids)
        order = np.argsort(self.labels, kind="stable")
        counts = np.bincount(self.labels, minlength=k) if k else np.empty(0, dtype=np.int64)
        self._lists = []
        start = 0
        for count in counts:
            self._lists.append(np.asarray(order[start : start + count], dtype=np.int64))
            start += int(count)

    def _nearest_centroid(self, x_eff: np.ndarray) -> int:
        diff = self.centroids - x_eff
        dists = np.einsum("ij,ij->i", diff, diff)
        return int(np.argmin(dists))

    def build(self) -> "IvfPqIndex":
        """Retrain coarse k-means and residual PQ codebooks over all rows."""
        n = len(self.store)
        dim = self.store.dim
        self.pq = ProductQuantizer(
            dim,
            n_subquantizers=self.n_subquantizers,
            n_centroids=self.n_centroids,
            kmeans_iters=self.pq_kmeans_iters,
            seed=self.seed,
        )
        if n == 0:
            self.centroids = np.empty((0, dim), dtype=np.float32)
            self.labels = np.empty(0, dtype=np.uint32)
            self.codes = np.empty((0, self.n_subquantizers), dtype=self.pq.code_dtype)
            self._lists = []
            self._zero_rows = np.empty(0, dtype=bool) if self.store.metric == "cosine" else None
            return self
        if self.store.metric == "cosine":
            x_eff, zero_rows = _normalize_rows(self.store.vectors)
            self._zero_rows = zero_rows
        else:
            x_eff = self.store.vectors
        k = min(self.nlist, n)
        centroids, labels = kmeans(x_eff, k, self.kmeans_iters, self.seed)
        residuals = (x_eff - centroids[labels]).astype(np.float32)
        self.pq.train(residuals)
        self.centroids = centroids.astype(np.float32, copy=True)
        self.labels = labels.astype(np.uint32)
        self.codes = self.pq.encode(residuals)
        self._rebuild_lists()
        return self

    def insert_row(self, row: int | None = None) -> None:
        """Encode one newly stored row against existing coarse centroids/PQ."""
        if row is None:
            row = len(self.store) - 1
        if row < 0 or row >= len(self.store):
            raise ValueError(f"row {row} out of range")
        if row != len(self.labels):
            raise ValueError(
                f"rows must be inserted in order: expected {len(self.labels)}, got {row}"
            )
        if len(self.centroids) == 0:
            self.build()
            return
        x = self.store.vectors[row]
        if self.store.metric == "cosine":
            x_eff, is_zero = _normalize_one(x)
            assert self._zero_rows is not None
            self._zero_rows = np.append(self._zero_rows, is_zero)
        else:
            x_eff = x
        label = self._nearest_centroid(x_eff)
        residual = (x_eff - self.centroids[label]).reshape(1, -1).astype(np.float32)
        code = self.pq.encode(residual)
        self.labels = np.concatenate([self.labels, np.array([label], dtype=np.uint32)])
        self.codes = np.concatenate([self.codes, code], axis=0)
        self._lists[label] = np.append(self._lists[label], np.int64(row))

    # ----------------------------------------------------------------- search
    def search(
        self,
        query,
        k: int = 10,
        nprobe: int | None = None,
        rerank_k: int | None = None,
        filter=None,
    ) -> list[tuple[str, float]]:
        """Approximate top-k among alive rows matching ``filter``.

        Probing expands until enough allowed candidates are collected for
        ``k`` (and for the ``max(k, rerank_k)`` exact-rerank shortlist) or
        every list is probed.  ``filter`` is a metadata dict (subset
        equality) or ``callable(metadata, id) -> bool``, combined with the
        alive mask.  Fewer than ``k`` results are returned only when fewer
        than ``k`` allowed rows exist.
        """
        k = validate_k(k)
        if nprobe is not None and (
            isinstance(nprobe, bool) or not isinstance(nprobe, (int, np.integer)) or nprobe < 1
        ):
            raise ValueError("nprobe must be an integer >= 1")
        rerank = self.rerank_k if rerank_k is None else _validate_rerank_k(rerank_k)
        q = as_vector(query, self.store.dim)
        predicate = filter_predicate(self.store, filter)
        n = len(self.store)
        n_clusters = len(self.centroids)
        if k == 0 or n == 0 or n_clusters == 0:
            return []
        metric = self.store.metric
        zero_query = False
        if metric == "cosine":
            q_eff, zero_query = _normalize_one(q)
        else:
            q_eff = q
        probe = min(self.nprobe if nprobe is None else int(nprobe), n_clusters)
        # coarse ranking by squared L2 in effective space (consistent with kmeans assignment)
        diff = self.centroids - q_eff
        centroid_dists = np.einsum("ij,ij->i", diff, diff)
        ranking = select_top_k(centroid_dists, n_clusters, higher_is_better=False)
        needed = max(k, rerank)
        alive_buf = self.store._alive_buf
        collected = np.empty(0, dtype=np.int64)
        probed = 0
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
            if len(collected) >= needed or probe >= n_clusters:
                break
            probe += 1
        if len(collected) == 0:
            return []
        candidates = np.sort(collected)

        codes_c = self.codes[candidates]
        labels_c = self.labels[candidates]
        scores = np.zeros(len(candidates), dtype=np.float64)
        probed = [int(c) for c in ranking[:probe]]
        higher = HIGHER_IS_BETTER[metric]

        if metric == "euclidean":
            for label in probed:
                mask = labels_c == label
                if not np.any(mask):
                    continue
                q_res = (q_eff - self.centroids[label]).astype(np.float32)
                tables = self.pq.lookup_tables(q_res, "l2")
                scores[mask] = self.pq.apply_tables(tables, codes_c[mask])
            scores = np.sqrt(np.maximum(scores, 0.0))
        else:
            tables = self.pq.lookup_tables(q_eff, "dot")
            coarse = (self.centroids @ q_eff).astype(np.float64)
            # Cosine/dot residuals share the query table; look up every
            # candidate in one batch, then add the coarse centroid term.
            scores = coarse[labels_c] + self.pq.apply_tables(tables, codes_c)
            if metric == "cosine":
                scores = np.clip(scores, -1.0, 1.0)
                if zero_query:
                    scores[:] = 0.0
                elif self._zero_rows is not None:
                    scores[self._zero_rows[candidates]] = 0.0

        if rerank > 0:
            shortlist = select_top_k(scores, needed, higher)
            rows = candidates[shortlist]
            norms = self.store.row_norms()[rows] if metric == "cosine" else None
            exact_scores = score_vectors(
                self.store.vectors[rows], q, metric, norms=norms
            )
            chosen = select_top_k(exact_scores, k, higher)
            return [
                (self.store.id_at(int(rows[i])), float(exact_scores[i])) for i in chosen
            ]

        chosen = select_top_k(scores, k, higher)
        return [(self.store.id_at(int(candidates[i])), float(scores[i])) for i in chosen]

    # --------------------------------------------------------------- metadata
    def memory_bytes(self) -> int:
        total = (
            self.centroids.nbytes
            + self.labels.nbytes
            + self.codes.nbytes
            + self.pq.memory_bytes()
            + sum(int(a.nbytes) for a in self._lists)
        )
        if self._zero_rows is not None:
            total += int(self._zero_rows.nbytes)
        return total

    def codes_bytes(self) -> int:
        return int(self.codes.nbytes)

    def codebook_bytes(self) -> int:
        return self.pq.memory_bytes()

    def meta(self) -> dict:
        return {
            "type": "ivf_pq",
            "nlist": self.nlist,
            "clusters": int(len(self.centroids)),
            "nprobe": self.nprobe,
            "n_subquantizers": self.n_subquantizers,
            "n_centroids": self.n_centroids,
            "kmeans_iters": self.kmeans_iters,
            "pq_kmeans_iters": self.pq_kmeans_iters,
            "seed": self.seed,
            "rerank_k": self.rerank_k,
            "code_dtype": "uint8" if self.pq.code_dtype.itemsize == 1 else "uint16",
        }

    def write_state(self, f) -> None:
        k = len(self.centroids)
        f.write(_UINT32.pack(k))
        if k:
            f.write(np.ascontiguousarray(self.centroids, dtype="<f4").tobytes())
        f.write(np.ascontiguousarray(self.labels, dtype="<u4").tobytes())
        f.write(np.ascontiguousarray(self.codes, dtype=self.pq.code_dtype).tobytes())
        if k:
            self.pq.write_state(f)

    @classmethod
    def from_state(cls, store: VectorStore, meta: dict, f) -> "IvfPqIndex":
        try:
            params = {
                "nlist": int(meta["nlist"]),
                "nprobe": int(meta["nprobe"]),
                "n_subquantizers": int(meta["n_subquantizers"]),
                "n_centroids": int(meta["n_centroids"]),
                "kmeans_iters": int(meta["kmeans_iters"]),
                "pq_kmeans_iters": int(meta["pq_kmeans_iters"]),
                "seed": int(meta["seed"]),
                "rerank_k": _validate_rerank_k(meta.get("rerank_k", 0)),
            }
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError("corrupt index: bad IVF-PQ metadata") from exc
        index = cls(store, **params)
        if meta.get("code_dtype") not in (
            None,
            "uint8" if index.pq.code_dtype.itemsize == 1 else "uint16",
        ):
            raise ValueError("corrupt index: code dtype mismatch")
        n = len(store)
        raw = f.read(4)
        if len(raw) != 4:
            raise ValueError("corrupt index: truncated IVF-PQ header")
        (k,) = _UINT32.unpack(raw)
        if "clusters" in meta and int(meta["clusters"]) != k:
            raise ValueError("corrupt index: cluster count mismatch")
        if (n == 0 and k != 0) or (n > 0 and not 1 <= k <= min(index.nlist, n)):
            raise ValueError("corrupt index: invalid IVF-PQ cluster count")
        raw = f.read(k * store.dim * 4)
        if len(raw) != k * store.dim * 4:
            raise ValueError("corrupt index: truncated IVF-PQ centroids")
        centroids = np.frombuffer(raw, dtype="<f4").reshape(k, store.dim).astype(np.float32, copy=True)
        if not np.all(np.isfinite(centroids)):
            raise ValueError("corrupt index: non-finite IVF-PQ centroids")
        raw = f.read(n * 4)
        if len(raw) != n * 4:
            raise ValueError("corrupt index: truncated IVF-PQ labels")
        labels = np.frombuffer(raw, dtype="<u4").astype(np.uint32, copy=True)
        if n and np.any(labels >= k):
            raise ValueError("corrupt index: IVF-PQ label out of range")
        m = index.n_subquantizers
        item = index.pq.code_dtype.itemsize
        raw = f.read(n * m * item)
        if len(raw) != n * m * item:
            raise ValueError("corrupt index: truncated IVF-PQ codes")
        codes = np.frombuffer(raw, dtype=index.pq.code_dtype).reshape(n, m).astype(index.pq.code_dtype, copy=True)
        if n and np.any(codes >= index.n_centroids):
            raise ValueError("corrupt index: IVF-PQ code out of range")
        index.centroids = centroids
        index.labels = labels
        index.codes = codes
        if k:
            pq_meta = {
                "dim": store.dim,
                "n_subquantizers": index.n_subquantizers,
                "n_centroids": index.n_centroids,
                "kmeans_iters": index.pq_kmeans_iters,
                "seed": index.seed,
                "code_dtype": meta.get("code_dtype"),
            }
            index.pq = ProductQuantizer.from_state(pq_meta, f)
        index._zero_rows = None
        if store.metric == "cosine":
            index._zero_rows = ~np.any(store.vectors != 0, axis=1)
        index._rebuild_lists()
        return index
