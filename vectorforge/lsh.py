"""Random-hyperplane LSH (SimHash) approximate index, implemented from scratch.

Each of ``n_tables`` hash tables holds ``hash_bits`` random hyperplanes
(Gaussian directions drawn deterministically from ``seed``).  A vector's key in
a table is the sign pattern of its projections (one bit per hyperplane: 1 when
the projection is >= 0).  Vectors with high cosine similarity collide with high
probability, so a query collects the rows in its own bucket (plus buckets
within Hamming distance ``probe``) across all tables and rescores only those
candidates with the exact store metric.

All three store metrics use this cosine sign hashing through exact monotone
embeddings (the embeddings are only hashed; candidates are always scored on
the raw stored vectors):

* cosine    -> ``x`` (L2-normalised); query ``q`` (L2-normalised).
* dot       -> ``[x, sqrt(M^2 - ||x||^2)]`` with ``M = max ||x||`` over the
  indexed rows; query ``[q, 0]``.  The embedding norm is ``M`` and
  ``cos(embed(x), embed(q)) = dot(x, q) / (M ||q||)``, so ordering by cosine
  matches ordering by dot product for a fixed (non-zero) query.
* euclidean -> ``[x, ||x||^2, sqrt(M^2 - ||x||^2 - ||x||^4)]`` with ``M^2``
  the largest ``||x||^2 + ||x||^4``; query ``[2q, -1, 0]``.  The cosine of the
  embeddings is proportional to ``||q||^2 - ||x - q||^2``, an exact monotone
  reduction of nearest-neighbour search to cosine.

The embeddings never approximate a score: candidates are always rescored
exactly.  They only shape the hash signatures.  Sign random projections are
native to cosine; the dot and euclidean reductions are exact in ranking but
compress angles (the euclidean/MIPS-style embedding puts most pairs near 90
degrees), so at equal parameters their buckets are less selective and recall
is lower than for cosine -- raise ``n_tables``/``hash_bits``/``probe`` or use
exact search when Euclidean recall matters.

Zero queries, ``probe >= hash_bits`` (the whole table) and a shortfall of
allowed candidates (fewer than ``k`` alive/filtered rows in the probed
buckets) fall back to an exact scan over the allowed rows.  The cosine
zero-vector convention therefore matches exact search: a zero query scores
everything 0.0 and a zero stored row scores 0.0 against any query.  Fewer than
``k`` results are returned only when fewer than ``k`` allowed rows exist.
Candidates are sorted by row id before scoring, so ties break by ascending row
index.  ``# ponytail:`` the probe ball enumerates ``sum C(hash_bits, i)``
buckets; when that is larger than a linear scan the code falls back to exact.

Incremental ``insert_row`` hashes the new row into every table.  For dot and
euclidean the norm cap ``M`` can grow with a new row; when it does, every row's
signature is recomputed against the same hyperplanes and the tables rebuilt.
Hyperplanes depend only on ``(seed, n_tables, hash_bits, dim)``.
"""

from __future__ import annotations

import itertools
import math

import numpy as np

from .brute import score_vectors, select_top_k, validate_k
from .metrics import HIGHER_IS_BETTER
from .store import VectorStore, as_vector, filter_predicate

DEFAULT_N_TABLES = 8
DEFAULT_HASH_BITS = 8
DEFAULT_PROBE = 1
MAX_HASH_BITS = 64


def _validate_int(name: str, value, minimum: int) -> int:
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, np.integer))
        or int(value) < minimum
    ):
        raise ValueError(f"{name} must be an integer >= {minimum}")
    return int(value)


def _validate_params(
    n_tables: int, hash_bits: int, probe: int, seed: int
) -> tuple[int, int, int, int]:
    n_tables = _validate_int("n_tables", n_tables, 1)
    hash_bits = _validate_int("hash_bits", hash_bits, 1)
    if hash_bits > MAX_HASH_BITS:
        raise ValueError(f"hash_bits must be <= {MAX_HASH_BITS}")
    probe = _validate_int("probe", probe, 0)
    if isinstance(seed, bool) or not isinstance(seed, (int, np.integer)):
        raise ValueError("seed must be an integer")
    return n_tables, hash_bits, probe, int(seed)


def _hyperplane_dim(metric: str, dim: int) -> int:
    if metric == "cosine":
        return dim
    if metric == "dot":
        return dim + 1
    return dim + 2


def _row_norms2(vectors) -> np.ndarray:
    x = np.asarray(vectors, dtype=np.float64)
    return np.einsum("ij,ij->i", x, x)


def _embedding_measure(metric: str, norm2: float) -> float:
    """Squared embedding norm before the final padding coordinate is added."""
    if metric == "dot":
        return norm2
    if metric == "euclidean":
        return norm2 + norm2 * norm2
    return 0.0


def _limit2_for(metric: str, vectors) -> float:
    """Largest squared embedding norm over ``vectors`` (0.0 for cosine/empty)."""
    if metric == "cosine" or len(vectors) == 0:
        return 0.0
    norms2 = _row_norms2(vectors)
    measures = norms2 if metric == "dot" else norms2 + norms2 * norms2
    return float(np.max(measures))


def _embed_rows(vectors, metric: str, limit2: float) -> np.ndarray:
    """Embed ``(n, dim)`` rows for sign hashing; see the module docstring."""
    x = np.asarray(vectors, dtype=np.float64)
    n, dim = x.shape
    if metric == "cosine":
        norms = np.linalg.norm(x, axis=1)
        out = np.zeros_like(x)
        nonzero = norms > 0.0
        out[nonzero] = x[nonzero] / norms[nonzero, None]
        return out
    norm2 = _row_norms2(x)
    out = np.zeros((n, _hyperplane_dim(metric, dim)), dtype=np.float64)
    out[:, :dim] = x
    if metric == "dot":
        out[:, dim] = np.sqrt(np.maximum(limit2 - norm2, 0.0))
    else:
        out[:, dim] = norm2
        out[:, dim + 1] = np.sqrt(np.maximum(limit2 - norm2 - norm2 * norm2, 0.0))
    return out


def _embed_query(query, metric: str, dim: int) -> np.ndarray:
    q = np.asarray(query, dtype=np.float64)
    if metric == "cosine":
        norm = float(np.linalg.norm(q))
        return q / norm if norm > 0.0 else np.zeros(dim, dtype=np.float64)
    out = np.zeros(_hyperplane_dim(metric, dim), dtype=np.float64)
    out[:dim] = 2.0 * q if metric == "euclidean" else q
    if metric == "euclidean":
        out[dim] = -1.0
    return out


class LshIndex:
    def __init__(
        self,
        store: VectorStore,
        n_tables: int = DEFAULT_N_TABLES,
        hash_bits: int = DEFAULT_HASH_BITS,
        probe: int = DEFAULT_PROBE,
        seed: int = 42,
    ):
        self.n_tables, self.hash_bits, self.probe, self.seed = _validate_params(
            n_tables, hash_bits, probe, seed
        )
        self.store = store
        self.dim = store.dim
        self.metric = store.metric
        self._hp_dim = _hyperplane_dim(self.metric, self.dim)
        rng = np.random.default_rng(self.seed)
        self.hyperplanes = np.ascontiguousarray(
            rng.standard_normal((self.n_tables, self.hash_bits, self._hp_dim)),
            dtype=np.float64,
        )
        self.codes = np.empty((0, self.n_tables), dtype=np.uint64)
        self._limit2 = 0.0
        self._tables: list[dict[int, list[int]]] = [{} for _ in range(self.n_tables)]
        self._mask_cache: dict[int, tuple[int, ...]] = {}

    # ---------------------------------------------------------------- hashing
    def _pack_signs(self, projections: np.ndarray) -> np.ndarray:
        """Pack ``(n, hash_bits)`` sign bits into ``(n,)`` uint64 keys."""
        out = np.zeros(len(projections), dtype=np.uint64)
        signs = projections >= 0.0
        for bit in range(self.hash_bits):
            out |= signs[:, bit].astype(np.uint64) << np.uint64(bit)
        return out

    def _encode_rows(self, embeddings: np.ndarray) -> np.ndarray:
        codes = np.zeros((len(embeddings), self.n_tables), dtype=np.uint64)
        for table in range(self.n_tables):
            projections = embeddings @ self.hyperplanes[table].T
            codes[:, table] = self._pack_signs(projections)
        return codes

    def _encode_one(self, embedding: np.ndarray) -> np.ndarray:
        code = np.zeros(self.n_tables, dtype=np.uint64)
        for table in range(self.n_tables):
            projections = embedding.reshape(1, -1) @ self.hyperplanes[table].T
            code[table] = self._pack_signs(projections)[0]
        return code

    def _rebuild_tables(self) -> None:
        tables: list[dict[int, list[int]]] = []
        for table in range(self.n_tables):
            buckets: dict[int, list[int]] = {}
            for row, key in enumerate(self.codes[:, table].tolist()):
                buckets.setdefault(key, []).append(row)
            tables.append(buckets)
        self._tables = tables

    # ---------------------------------------------------------------- indexing
    def build(self) -> "LshIndex":
        """(Re)draw nothing: hash every stored row with the seeded hyperplanes."""
        vectors = self.store.vectors
        n = len(vectors)
        self._limit2 = _limit2_for(self.metric, vectors)
        if n == 0:
            self.codes = np.empty((0, self.n_tables), dtype=np.uint64)
            self._tables = [{} for _ in range(self.n_tables)]
            return self
        embeddings = _embed_rows(vectors, self.metric, self._limit2)
        self.codes = self._encode_rows(embeddings)
        self._rebuild_tables()
        return self

    def insert_row(self, row: int | None = None) -> None:
        """Hash one newly stored row into every table (rows arrive in order)."""
        if row is None:
            row = len(self.store) - 1
        if row < 0 or row >= len(self.store):
            raise ValueError(f"row {row} out of range")
        if row != len(self.codes):
            raise ValueError(
                f"rows must be inserted in order: expected {len(self.codes)}, got {row}"
            )
        if self.metric != "cosine":
            vector = self.store.vectors[row].astype(np.float64)
            norm2 = float(np.dot(vector, vector))
            if _embedding_measure(self.metric, norm2) > self._limit2:
                # The norm cap grew: the old signatures used a smaller M.
                self._limit2 = _embedding_measure(self.metric, norm2)
                inserted = self.store.vectors[: row + 1]
                self.codes = self._encode_rows(
                    _embed_rows(inserted, self.metric, self._limit2)
                )
                self._rebuild_tables()
                return
        embedding = _embed_rows(
            self.store.vectors[row].reshape(1, -1), self.metric, self._limit2
        )[0]
        code = self._encode_one(embedding)
        self.codes = np.concatenate([self.codes, code.reshape(1, -1)], axis=0)
        for table in range(self.n_tables):
            self._tables[table].setdefault(int(code[table]), []).append(row)

    # ------------------------------------------------------------------ search
    def _probe_masks(self, radius: int) -> tuple[int, ...]:
        cached = self._mask_cache.get(radius)
        if cached is not None:
            return cached
        masks = [0]
        for size in range(1, radius + 1):
            for combo in itertools.combinations(range(self.hash_bits), size):
                mask = 0
                for bit in combo:
                    mask |= 1 << bit
                masks.append(mask)
        cached = tuple(masks)
        self._mask_cache[radius] = cached
        return cached

    def _exact_search(self, q: np.ndarray, k: int, predicate) -> list[tuple[str, float]]:
        if predicate is None:
            rows = np.flatnonzero(self.store.alive)
        else:
            rows = np.fromiter(
                (row for row in range(len(self.store)) if predicate(row)),
                dtype=np.int64,
            )
        if len(rows) == 0:
            return []
        scores = score_vectors(
            self.store.vectors[rows],
            q,
            self.metric,
            norms=self.store.row_norms()[rows] if self.metric == "cosine" else None,
        )
        chosen = select_top_k(scores, k, HIGHER_IS_BETTER[self.metric])
        return [(self.store.id_at(int(rows[i])), float(scores[i])) for i in chosen]

    def search(
        self,
        query,
        k: int = 10,
        probe: int | None = None,
        filter=None,
    ) -> list[tuple[str, float]]:
        """Approximate top-k among alive rows matching ``filter``.

        ``probe`` overrides the index's Hamming radius for this query (``0``
        = exact bucket signature only).  Candidates are rescored with the
        exact store metric; zero queries / full-radius probes / shortfalls
        fall back to an exact scan over allowed rows.
        """
        k = validate_k(k)
        if probe is not None:
            probe = _validate_int("probe", probe, 0)
        q = as_vector(query, self.store.dim)
        predicate = filter_predicate(self.store, filter)
        n = len(self.store)
        if k == 0 or n == 0 or len(self.codes) == 0:
            return []
        radius = self.probe if probe is None else int(probe)
        if not np.any(q) or radius >= self.hash_bits:
            return self._exact_search(q, k, predicate)
        # ponytail: the Hamming ball enumerates sum C(hash_bits, i) buckets; once
        # that exceeds a linear scan, scan exactly instead of probing every key.
        if sum(math.comb(self.hash_bits, i) for i in range(radius + 1)) >= n:
            return self._exact_search(q, k, predicate)
        query_code = self._encode_one(_embed_query(q, self.metric, self.dim))
        masks = self._probe_masks(radius)
        collected: set[int] = set()
        for table in range(self.n_tables):
            buckets = self._tables[table]
            base = int(query_code[table])
            for mask in masks:
                rows = buckets.get(base ^ mask)
                if rows:
                    collected.update(rows)
        if not collected:
            return self._exact_search(q, k, predicate)
        candidates = np.array(sorted(collected), dtype=np.int64)
        if predicate is None:
            allowed = candidates[self.store._alive_buf[candidates]]
        else:
            allowed = np.array(
                [row for row in candidates if predicate(int(row))], dtype=np.int64
            )
        if len(allowed) < k:
            return self._exact_search(q, k, predicate)
        scores = score_vectors(
            self.store.vectors[allowed],
            q,
            self.metric,
            norms=self.store.row_norms()[allowed] if self.metric == "cosine" else None,
        )
        chosen = select_top_k(scores, k, HIGHER_IS_BETTER[self.metric])
        return [(self.store.id_at(int(allowed[i])), float(scores[i])) for i in chosen]

    # -------------------------------------------------------------- serialising
    def bucket_count(self) -> int:
        return sum(len(buckets) for buckets in self._tables)

    def memory_bytes(self) -> int:
        """Packed footprint: hyperplanes + signatures + bucket row ids (8 B each)."""
        bucket_ids = sum(
            8 * len(rows) for buckets in self._tables for rows in buckets.values()
        )
        return int(self.hyperplanes.nbytes + self.codes.nbytes + bucket_ids)

    def meta(self) -> dict:
        return {
            "type": "lsh",
            "n_tables": self.n_tables,
            "hash_bits": self.hash_bits,
            "probe": self.probe,
            "seed": self.seed,
            "stored": int(len(self.codes)),
            "buckets": self.bucket_count(),
            "memory_bytes": self.memory_bytes(),
        }

    def write_state(self, f) -> None:
        """Write float64 hyperplanes then uint64 per-row signatures."""
        f.write(np.ascontiguousarray(self.hyperplanes, dtype="<f8").tobytes())
        f.write(np.ascontiguousarray(self.codes, dtype="<u8").tobytes())

    @classmethod
    def from_state(cls, store: VectorStore, meta: dict, f) -> "LshIndex":
        params = {}
        for key in ("n_tables", "hash_bits", "probe", "seed"):
            value = meta.get(key)
            if isinstance(value, bool) or not isinstance(value, int):
                raise ValueError("corrupt index: bad LSH metadata")
            params[key] = value
        try:
            index = cls(store, **params)
        except ValueError as exc:
            raise ValueError("corrupt index: bad LSH metadata") from exc
        n = len(store)
        if "stored" in meta:
            stored = meta["stored"]
            if isinstance(stored, bool) or not isinstance(stored, int) or stored != n:
                raise ValueError("corrupt index: LSH row count mismatch")
        expected = index.n_tables * index.hash_bits * index._hp_dim * 8
        raw = f.read(expected)
        if len(raw) != expected:
            raise ValueError("corrupt index: truncated LSH hyperplanes")
        hyperplanes = np.frombuffer(raw, dtype="<f8").reshape(
            index.n_tables, index.hash_bits, index._hp_dim
        )
        if not np.all(np.isfinite(hyperplanes)):
            raise ValueError("corrupt index: non-finite LSH hyperplanes")
        expected = n * index.n_tables * 8
        raw = f.read(expected)
        if len(raw) != expected:
            raise ValueError("corrupt index: truncated LSH codes")
        codes = np.frombuffer(raw, dtype="<u8").reshape(n, index.n_tables)
        if index.hash_bits < 64 and n and np.any(codes >= (1 << index.hash_bits)):
            raise ValueError("corrupt index: LSH code out of range")
        index.hyperplanes = hyperplanes.astype(np.float64, copy=True)
        index.codes = codes.astype(np.uint64, copy=True)
        index._limit2 = _limit2_for(store.metric, store.vectors)
        index._rebuild_tables()
        if "buckets" in meta:
            buckets = meta["buckets"]
            if (
                isinstance(buckets, bool)
                or not isinstance(buckets, int)
                or buckets != index.bucket_count()
            ):
                raise ValueError("corrupt index: LSH bucket count mismatch")
        return index
