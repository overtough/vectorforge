"""Product Quantization (PQ) trained from scratch.

The vector space is split into ``n_subquantizers`` contiguous subspaces.  Each
subspace has its own k-means codebook (``n_centroids`` entries) trained with the
from-scratch Lloyd/k-means++ implementation in ``ivf.py``.  A vector is stored
as one code per subspace (``uint8`` for ≤ 256 centroids, else ``uint16``).

Asymmetric distance computation (ADC): a query stays uncompressed; a lookup
table of distances/scores from each query subspace to each codebook centroid is
computed once, then a code is scored by summing the table entries selected by
its codes.  Supported table modes:

* ``"l2"``  - squared L2 distance from query subspace to centroid
* ``"dot"`` - dot product of query subspace and centroid

NumPy is used for basic linear algebra only (matrix products, sub-vector
norms); k-means and all PQ logic live in this repository.
"""

from __future__ import annotations

import numpy as np

from . import _native
from .ivf import kmeans

DEFAULT_N_SUBQUANTIZERS = 8
DEFAULT_N_CENTROIDS = 256
DEFAULT_PQ_KMEANS_ITERS = 10


def _validate_int(name: str, value, minimum: int = 1) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)) or int(value) < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")
    return int(value)


class ProductQuantizer:
    def __init__(
        self,
        dim: int,
        n_subquantizers: int = DEFAULT_N_SUBQUANTIZERS,
        n_centroids: int = DEFAULT_N_CENTROIDS,
        kmeans_iters: int = DEFAULT_PQ_KMEANS_ITERS,
        seed: int = 42,
    ):
        self.dim = _validate_int("dim", dim)
        self.n_subquantizers = _validate_int("n_subquantizers", n_subquantizers)
        self.n_centroids = _validate_int("n_centroids", n_centroids)
        if self.n_centroids > 65535:
            raise ValueError("n_centroids must be <= 65535")
        if self.dim % self.n_subquantizers != 0:
            raise ValueError(
                f"dim ({self.dim}) must be divisible by n_subquantizers ({self.n_subquantizers})"
            )
        self.sub_dim = self.dim // self.n_subquantizers
        self.kmeans_iters = _validate_int("kmeans_iters", kmeans_iters)
        if isinstance(seed, bool) or not isinstance(seed, (int, np.integer)):
            raise ValueError("seed must be an integer")
        self.seed = int(seed)
        self.code_dtype = np.dtype("<u1" if self.n_centroids <= 256 else "<u2")
        self.codebooks = np.empty(
            (self.n_subquantizers, self.n_centroids, self.sub_dim), dtype=np.float32
        )
        self._fitted = False

    # ------------------------------------------------------------------ helpers
    @property
    def fitted(self) -> bool:
        return self._fitted

    def _check_fitted(self) -> None:
        if not self._fitted:
            raise RuntimeError("ProductQuantizer is not trained; call train() first")

    def _check_matrix(self, vectors) -> np.ndarray:
        arr = np.asarray(vectors, dtype=np.float32)
        if arr.ndim != 2 or arr.shape[1] != self.dim:
            raise ValueError(f"expected vectors of shape (n, {self.dim}), got {arr.shape}")
        if not np.all(np.isfinite(arr)):
            raise ValueError("vectors contain NaN or infinity")
        return arr

    def _check_query(self, query) -> np.ndarray:
        arr = np.asarray(query, dtype=np.float32)
        if arr.ndim != 1 or arr.shape[0] != self.dim:
            raise ValueError(f"expected a query of shape ({self.dim},), got {arr.shape}")
        if not np.all(np.isfinite(arr)):
            raise ValueError("query contains NaN or infinity")
        return arr

    def _check_codes(self, codes) -> np.ndarray:
        arr = np.asarray(codes)
        if arr.ndim != 2 or arr.shape[1] != self.n_subquantizers:
            raise ValueError(
                f"expected codes of shape (n, {self.n_subquantizers}), got {arr.shape}"
            )
        if not np.issubdtype(arr.dtype, np.integer):
            raise ValueError("codes must be an integer array")
        if arr.size and int(arr.max()) >= self.n_centroids:
            raise ValueError("code out of range")
        return arr

    # ------------------------------------------------------------------ training
    def train(self, vectors) -> "ProductQuantizer":
        x = self._check_matrix(vectors)
        if len(x) == 0:
            raise ValueError("cannot train on an empty matrix")
        n = len(x)
        k = min(self.n_centroids, n)
        codebooks = np.empty_like(self.codebooks)
        for m in range(self.n_subquantizers):
            start = m * self.sub_dim
            sub = x[:, start : start + self.sub_dim]
            centroids, _ = kmeans(sub, k, self.kmeans_iters, self.seed + 7919 * m)
            codebooks[m, :k] = centroids
            if k < self.n_centroids:
                # unused codes stay equal to the last trained centroid; they are
                # never selected by argmin because real centroids come first
                codebooks[m, k:] = centroids[-1]
        self.codebooks = codebooks
        self._fitted = True
        return self

    # ---------------------------------------------------------------- encoding
    def encode(self, vectors) -> np.ndarray:
        self._check_fitted()
        x = self._check_matrix(vectors)
        n = len(x)
        codes = np.empty((n, self.n_subquantizers), dtype=self.code_dtype)
        if n == 0:
            return codes
        for m in range(self.n_subquantizers):
            start = m * self.sub_dim
            sub = x[:, start : start + self.sub_dim]
            cb = self.codebooks[m]
            x_norms = np.einsum("ij,ij->i", sub, sub).astype(np.float32)
            c_norms = np.einsum("ij,ij->i", cb, cb).astype(np.float32)
            dists = x_norms[:, None] - 2.0 * (sub @ cb.T) + c_norms[None, :]
            codes[:, m] = np.argmin(dists, axis=1).astype(self.code_dtype)
        return codes

    # ------------------------------------------------------------------ scoring
    def lookup_tables(self, query, mode: str = "l2") -> np.ndarray:
        """(n_subquantizers, n_centroids) table of distances/scores."""
        self._check_fitted()
        q = self._check_query(query)
        if mode not in ("l2", "dot"):
            raise ValueError("mode must be 'l2' or 'dot'")
        tables = np.empty((self.n_subquantizers, self.n_centroids), dtype=np.float32)
        for m in range(self.n_subquantizers):
            start = m * self.sub_dim
            q_sub = q[start : start + self.sub_dim]
            cb = self.codebooks[m]
            if mode == "l2":
                diff = cb - q_sub
                tables[m] = np.einsum("ij,ij->i", diff, diff)
            else:
                tables[m] = cb @ q_sub
        return tables

    def apply_tables(self, tables: np.ndarray, codes) -> np.ndarray:
        """Sum per-subspace table lookups for each row of ``codes``."""
        self._check_fitted()
        tables = np.asarray(tables)
        if tables.shape != (self.n_subquantizers, self.n_centroids):
            raise ValueError("tables have the wrong shape")
        arr = self._check_codes(codes)
        native = _native.pq_apply_tables(tables, arr)
        if native is not None:
            return native
        out = np.zeros(len(arr), dtype=np.float64)
        for m in range(self.n_subquantizers):
            out += tables[m, arr[:, m].astype(np.intp)]
        return out

    def approx_scores(self, query, codes, mode: str = "l2") -> np.ndarray:
        return self.apply_tables(self.lookup_tables(query, mode), codes)

    def reconstruct(self, codes) -> np.ndarray:
        self._check_fitted()
        arr = self._check_codes(codes)
        out = np.empty((len(arr), self.dim), dtype=np.float32)
        for m in range(self.n_subquantizers):
            start = m * self.sub_dim
            out[:, start : start + self.sub_dim] = self.codebooks[m, arr[:, m].astype(np.intp)]
        return out

    # -------------------------------------------------------------- serialising
    def memory_bytes(self) -> int:
        return int(self.codebooks.nbytes)

    def meta(self) -> dict:
        return {
            "dim": self.dim,
            "n_subquantizers": self.n_subquantizers,
            "n_centroids": self.n_centroids,
            "kmeans_iters": self.kmeans_iters,
            "seed": self.seed,
            "code_dtype": "uint8" if self.code_dtype.itemsize == 1 else "uint16",
        }

    def write_state(self, f) -> None:
        self._check_fitted()
        f.write(np.ascontiguousarray(self.codebooks, dtype="<f4").tobytes())

    @classmethod
    def from_state(cls, meta: dict, f) -> "ProductQuantizer":
        try:
            pq = cls(
                dim=int(meta["dim"]),
                n_subquantizers=int(meta["n_subquantizers"]),
                n_centroids=int(meta["n_centroids"]),
                kmeans_iters=int(meta["kmeans_iters"]),
                seed=int(meta["seed"]),
            )
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError("corrupt index: bad PQ metadata") from exc
        expected_dtype = "uint8" if pq.code_dtype.itemsize == 1 else "uint16"
        if meta.get("code_dtype") not in (None, expected_dtype):
            raise ValueError("corrupt index: code dtype mismatch")
        expected = pq.n_subquantizers * pq.n_centroids * pq.sub_dim * 4
        raw = f.read(expected)
        if len(raw) != expected:
            raise ValueError("corrupt index: truncated PQ codebooks")
        codebooks = np.frombuffer(raw, dtype="<f4").reshape(
            pq.n_subquantizers, pq.n_centroids, pq.sub_dim
        )
        if not np.all(np.isfinite(codebooks)):
            raise ValueError("corrupt index: non-finite PQ codebooks")
        pq.codebooks = codebooks.astype(np.float32, copy=True)
        pq._fitted = True
        return pq
