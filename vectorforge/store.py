"""Vector storage: unique string ids, configurable dimension, float32 vectors.

Rows are append-only and indexed by position; the HNSW graph and the IVF lists
refer to rows by position, so rows are never moved or removed.  Every row has a
JSON metadata dict (``{}`` by default) and an alive flag.  Deletion is a
tombstone: the row, vector, id and metadata stay in place and keep their row
index, but the row is no longer alive and search must never return it.  A
deleted id stays taken, so it cannot be re-added (no resurrection).

``len(store)`` is the total number of rows including tombstones;
``store.active_count`` counts alive rows and ``store.deleted_count`` is the
difference.  Vectors and metadata are validated at the trust boundary (shape,
finiteness, JSON-serializability) before anything is committed.
"""

from __future__ import annotations

import copy
import json
import os
from pathlib import Path
import struct

import numpy as np

from .metrics import METRICS, validate_metric

STORE_MAGIC = b"VFSTORE1\n"
STORE_VERSION = 2


class DuplicateIDError(ValueError):
    """Raised when inserting an id that already exists in the store."""


def as_vector(vector, dim: int, dtype=np.float32) -> np.ndarray:
    """Validate and convert a single vector to a 1-D array of length ``dim``."""
    arr = np.asarray(vector, dtype=dtype)
    if arr.ndim != 1 or arr.shape[0] != dim:
        raise ValueError(f"expected a vector of shape ({dim},), got {arr.shape}")
    if not np.all(np.isfinite(arr)):
        raise ValueError("vector contains NaN or infinity")
    return arr


def validate_metadata(metadata, *, what: str = "metadata") -> dict:
    """Validate and JSON-normalise a metadata dict; returns a fresh dict.

    ``None`` becomes ``{}``.  Anything else must be a ``dict`` with string
    keys whose values survive ``json.dumps(..., allow_nan=False)``.  The
    round trip normalises tuples to lists and detaches the result from the
    caller's object.
    """
    if metadata is None:
        return {}
    if not isinstance(metadata, dict):
        raise ValueError(f"{what} must be a JSON object (dict)")
    if any(not isinstance(key, str) for key in metadata):
        raise ValueError(f"{what} keys must be strings")
    try:
        encoded = json.dumps(metadata, ensure_ascii=False, allow_nan=False)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{what} must be JSON-serializable: {exc}") from exc
    return json.loads(encoded)


def filter_predicate(store: "VectorStore", filter_):
    """Compile a search filter to ``predicate(row) -> bool`` (alive included).

    ``None`` returns ``None``: no filter was supplied and the caller handles
    tombstones itself.  A dict requires every key to be present with an equal
    value (a subset match on the row's metadata); a callable is invoked as
    ``filter_(metadata, id)`` with a copy of the metadata.  Invalid filters
    raise ``ValueError``.  The alive check comes first, so the callable is
    never invoked for a deleted row.
    """
    if filter_ is None:
        return None
    if callable(filter_):
        def predicate(row: int) -> bool:
            if not store._alive_buf[row]:
                return False
            return bool(
                filter_(copy.deepcopy(store._metadata[row]), store._ids[row])
            )
        return predicate
    if not isinstance(filter_, dict):
        raise ValueError("filter must be a dict or callable")
    spec = validate_metadata(filter_, what="filter")
    items = tuple(spec.items())

    def predicate(row: int) -> bool:
        if not store._alive_buf[row]:
            return False
        meta = store._metadata[row]
        return all(key in meta and meta[key] == value for key, value in items)

    return predicate


class VectorStore:
    """In-memory column of vectors with id -> row mapping and binary save/load."""

    def __init__(self, dim: int, metric: str = "cosine"):
        if isinstance(dim, bool) or not isinstance(dim, (int, np.integer)) or int(dim) <= 0:
            raise ValueError("dim must be a positive integer")
        validate_metric(metric)
        self.dim = int(dim)
        self.metric = metric
        self._ids: list[str] = []
        self._id_to_row: dict[str, int] = {}
        self._vectors = np.empty((0, self.dim), dtype=np.float32)
        self._alive_buf = np.zeros(0, dtype=bool)
        self._metadata: list[dict] = []
        self._size = 0
        # Lazy cache of per-row float64 L2 norms (see row_norms); invalidated
        # when the row count changes.  Never mutated by callers.
        self._norms_cache: tuple[int, np.ndarray] | None = None

    # ------------------------------------------------------------------ read
    def __len__(self) -> int:
        return self._size

    def __contains__(self, vector_id: object) -> bool:
        return vector_id in self._id_to_row

    @property
    def ids(self) -> list[str]:
        return list(self._ids)

    @property
    def vectors(self) -> np.ndarray:
        """Read-only view of the stored vectors, shape (count, dim)."""
        return self._vectors[: self._size]

    def row_norms(self) -> np.ndarray:
        """Cached float64 L2 norms of every stored row (read-only).

        Cosine scans divide by these norms on every query; recomputing them
        per query dominated exact/IVF/LSH search.  The cache is keyed by row
        count, so appends (tombstones do not change vectors) recompute lazily.
        """
        cache = self._norms_cache
        if cache is not None and cache[0] == self._size:
            return cache[1]
        norms = np.linalg.norm(self.vectors, axis=1).astype(np.float64)
        self._norms_cache = (self._size, norms)
        return norms

    @property
    def alive(self) -> np.ndarray:
        """Copy of the boolean alive mask, one flag per row in row order."""
        return self._alive_buf[: self._size].copy()

    @property
    def active_count(self) -> int:
        return int(np.count_nonzero(self._alive_buf[: self._size]))

    @property
    def deleted_count(self) -> int:
        return self._size - self.active_count

    def id_at(self, row: int) -> str:
        return self._ids[row]

    def row_of(self, vector_id: str) -> int:
        return self._id_to_row[vector_id]

    def get(self, vector_id: str) -> np.ndarray:
        return self.vectors[self._id_to_row[vector_id]].copy()

    def metadata_of(self, vector_id: str) -> dict:
        """Copy of the metadata dict for ``vector_id`` (also for deleted ids)."""
        return copy.deepcopy(self._metadata[self._id_to_row[vector_id]])

    def metadata_at(self, row: int) -> dict:
        """Copy of the metadata dict stored at ``row``."""
        return copy.deepcopy(self._metadata[row])

    def all_metadata(self) -> list[dict]:
        """Copies of every row's metadata, in row order (tombstones included)."""
        return [copy.deepcopy(meta) for meta in self._metadata[: self._size]]

    def is_alive(self, vector_id: str) -> bool:
        return bool(self._alive_buf[self._id_to_row[vector_id]])

    def is_row_alive(self, row: int) -> bool:
        return bool(self._alive_buf[row])

    # ----------------------------------------------------------------- write
    def _reserve(self, extra: int) -> None:
        needed = self._size + extra
        cap = self._vectors.shape[0]
        if needed <= cap:
            return
        new_cap = max(needed, cap * 2, 16)
        buf = np.empty((new_cap, self.dim), dtype=np.float32)
        buf[: self._size] = self._vectors[: self._size]
        self._vectors = buf
        alive = np.zeros(new_cap, dtype=bool)
        alive[: self._size] = self._alive_buf[: self._size]
        self._alive_buf = alive

    def add(self, vector_id: str, vector, metadata=None) -> int:
        """Insert one vector. Returns its row index."""
        self.add_batch([(vector_id, vector, metadata)])
        return self._size - 1

    def add_batch(self, items) -> None:
        """Insert many ``(id, vector)`` or ``(id, vector, metadata)`` items atomically.

        Every item is validated before any row is committed, so a bad item
        (duplicate id, wrong dimension, NaN, invalid metadata) leaves the
        store unchanged.
        """
        new_ids: list[str] = []
        new_rows: list[np.ndarray] = []
        new_metadata: list[dict] = []
        seen: set[str] = set()
        for item in items:
            if not isinstance(item, (tuple, list)) or len(item) not in (2, 3):
                raise ValueError(
                    "add_batch items must be (id, vector) or (id, vector, metadata)"
                )
            vector_id, vector = item[0], item[1]
            metadata = item[2] if len(item) == 3 else None
            if not isinstance(vector_id, str) or not vector_id:
                raise ValueError("vector_id must be a non-empty string")
            if vector_id in self._id_to_row or vector_id in seen:
                raise DuplicateIDError(f"duplicate vector id: {vector_id!r}")
            seen.add(vector_id)
            new_ids.append(vector_id)
            new_rows.append(as_vector(vector, self.dim))
            new_metadata.append(validate_metadata(metadata))
        if not new_rows:
            return
        start = self._size
        self._reserve(len(new_rows))
        self._vectors[start : start + len(new_rows)] = np.stack(new_rows)
        self._alive_buf[start : start + len(new_rows)] = True
        for offset, vector_id in enumerate(new_ids):
            self._id_to_row[vector_id] = start + offset
        self._ids.extend(new_ids)
        self._metadata.extend(new_metadata)
        self._size += len(new_rows)

    def delete(self, vector_id: str) -> bool:
        """Tombstone ``vector_id``; returns True if it was alive before.

        Raises ``KeyError`` for an unknown id.  Deleting an already-deleted id
        is a no-op returning False.  Row ids, vectors, metadata and the id
        itself stay in place; none of them can be resurrected by ``add``.
        """
        row = self._id_to_row[vector_id]
        if not self._alive_buf[row]:
            return False
        self._alive_buf[row] = False
        return True

    def _install(
        self,
        ids: list[str],
        vectors: np.ndarray,
        metadata=None,
        alive=None,
    ) -> None:
        """Replace contents from trusted-ish saved data (validated here)."""
        if vectors.ndim != 2 or vectors.shape[1] != self.dim:
            raise ValueError(f"stored vectors have wrong shape {vectors.shape}")
        if len(ids) != vectors.shape[0]:
            raise ValueError("stored id count does not match vector count")
        if any(not isinstance(v, str) or not v for v in ids):
            raise ValueError("stored ids must be non-empty strings")
        if len(set(ids)) != len(ids):
            raise ValueError("stored ids are not unique")
        if not np.all(np.isfinite(vectors)):
            raise ValueError("stored vectors contain NaN or infinity")
        ids = list(ids)
        n = len(ids)
        if metadata is None:
            meta_list = [{} for _ in range(n)]
        else:
            if not isinstance(metadata, list) or len(metadata) != n:
                raise ValueError("stored metadata must be a list matching id count")
            meta_list = [validate_metadata(m, what="stored metadata") for m in metadata]
        if alive is None:
            alive_arr = np.ones(n, dtype=bool)
        elif isinstance(alive, np.ndarray):
            if alive.dtype != np.bool_ or alive.shape != (n,):
                raise ValueError("stored alive flags must be booleans matching id count")
            alive_arr = alive.astype(bool, copy=True)
        elif (
            isinstance(alive, list)
            and len(alive) == n
            and all(isinstance(flag, bool) for flag in alive)
        ):
            alive_arr = np.array(alive, dtype=bool)
        else:
            raise ValueError("stored alive flags must be booleans matching id count")
        vectors = np.ascontiguousarray(vectors, dtype=np.float32)
        buf = np.empty((len(ids), self.dim), dtype=np.float32)
        buf[:] = vectors
        self._ids = ids
        self._id_to_row = {v: i for i, v in enumerate(ids)}
        self._vectors = buf
        self._alive_buf = alive_arr
        self._metadata = meta_list
        self._size = len(ids)
        self._norms_cache = None

    # ----------------------------------------------------------- persistence
    def save(self, path) -> Path:
        path = Path(path)
        header = {
            "version": STORE_VERSION,
            "dim": self.dim,
            "metric": self.metric,
            "count": self._size,
            "ids": self._ids,
            "metadata": self.all_metadata(),
            "alive": [bool(flag) for flag in self._alive_buf[: self._size]],
        }
        header_bytes = json.dumps(header, ensure_ascii=False).encode("utf-8")
        tmp = path.with_name(path.name + ".tmp")
        try:
            with open(tmp, "wb") as f:
                f.write(STORE_MAGIC)
                f.write(struct.pack("<Q", len(header_bytes)))
                f.write(header_bytes)
                f.write(np.ascontiguousarray(self.vectors, dtype="<f4").tobytes())
            os.replace(tmp, path)
        except BaseException:
            try:
                os.unlink(tmp)
            except OSError:
                pass
            raise
        return path

    @classmethod
    def load(cls, path) -> "VectorStore":
        with open(path, "rb") as f:
            magic = f.read(len(STORE_MAGIC))
            if magic != STORE_MAGIC:
                raise ValueError("not a VectorForge store file")
            (header_len,) = struct.unpack("<Q", f.read(8))
            if header_len > 1 << 31:
                raise ValueError("corrupt store: header too large")
            header = json.loads(f.read(header_len))
            version = header.get("version")
            if isinstance(version, bool) or version not in (1, 2):
                raise ValueError(f"unsupported store version {version!r}")
            dim = header["dim"]
            metric = header.get("metric")
            if metric not in METRICS:
                raise ValueError(f"invalid metric {metric!r}")
            store = cls(dim, metric)
            count = header["count"]
            ids = header["ids"]
            if not isinstance(count, int) or count < 0 or not isinstance(ids, list) or len(ids) != count:
                raise ValueError("corrupt store: id count mismatch")
            raw = f.read(count * store.dim * 4)
            if len(raw) != count * store.dim * 4:
                raise ValueError("corrupt store: truncated vectors")
            vectors = np.frombuffer(raw, dtype="<f4").reshape(count, store.dim)
            metadata = alive = None
            if version == 2:
                metadata = header.get("metadata")
                alive = header.get("alive")
                if metadata is None or alive is None:
                    raise ValueError("corrupt store: missing metadata or alive flags")
            store._install(ids, vectors, metadata=metadata, alive=alive)
        return store
