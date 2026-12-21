"""Vector storage: unique string ids, configurable dimension, float32 vectors.

Rows are append-only and indexed by position; the HNSW graph refers to rows by
position, so rows are never moved or removed.  Vectors are validated at the
trust boundary (shape, finiteness) before anything is committed.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
import struct

import numpy as np

from .metrics import METRICS, validate_metric

STORE_MAGIC = b"VFSTORE1\n"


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
        self._size = 0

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

    def id_at(self, row: int) -> str:
        return self._ids[row]

    def row_of(self, vector_id: str) -> int:
        return self._id_to_row[vector_id]

    def get(self, vector_id: str) -> np.ndarray:
        return self.vectors[self._id_to_row[vector_id]].copy()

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

    def add(self, vector_id: str, vector) -> int:
        """Insert one vector. Returns its row index."""
        self.add_batch([(vector_id, vector)])
        return self._size - 1

    def add_batch(self, items) -> None:
        """Insert many (id, vector) pairs atomically.

        Every pair is validated before any row is committed, so a bad pair
        (duplicate id, wrong dimension, NaN) leaves the store unchanged.
        """
        new_ids: list[str] = []
        new_rows: list[np.ndarray] = []
        seen: set[str] = set()
        for vector_id, vector in items:
            if not isinstance(vector_id, str) or not vector_id:
                raise ValueError("vector_id must be a non-empty string")
            if vector_id in self._id_to_row or vector_id in seen:
                raise DuplicateIDError(f"duplicate vector id: {vector_id!r}")
            seen.add(vector_id)
            new_ids.append(vector_id)
            new_rows.append(as_vector(vector, self.dim))
        if not new_rows:
            return
        start = self._size
        self._reserve(len(new_rows))
        self._vectors[start : start + len(new_rows)] = np.stack(new_rows)
        for offset, vector_id in enumerate(new_ids):
            self._id_to_row[vector_id] = start + offset
        self._ids.extend(new_ids)
        self._size += len(new_rows)

    def _install(self, ids: list[str], vectors: np.ndarray) -> None:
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
        vectors = np.ascontiguousarray(vectors, dtype=np.float32)
        buf = np.empty((len(ids), self.dim), dtype=np.float32)
        buf[:] = vectors
        self._ids = ids
        self._id_to_row = {v: i for i, v in enumerate(ids)}
        self._vectors = buf
        self._size = len(ids)

    # ----------------------------------------------------------- persistence
    def save(self, path) -> Path:
        path = Path(path)
        header = {
            "version": 1,
            "dim": self.dim,
            "metric": self.metric,
            "count": self._size,
            "ids": self._ids,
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
            if header.get("version") != 1:
                raise ValueError(f"unsupported store version {header.get('version')!r}")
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
            store._install(ids, vectors)
        return store
