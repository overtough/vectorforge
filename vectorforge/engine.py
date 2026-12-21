"""VectorForge facade: store + exact search + optional HNSW index, one .vf file.

File layout (all little-endian):
    magic "VFORGE1\\n"
    uint64 header length
    UTF-8 JSON header: format, version, dim, metric, count, ids, hnsw meta
    count * dim float32 vectors
    HNSW adjacency (only if "hnsw" is not null): per node, per layer,
        uint32 neighbour count followed by that many uint32 row indices
"""

from __future__ import annotations

import json
import os
from pathlib import Path
import struct

import numpy as np

from .brute import BruteForceIndex, validate_k
from .hnsw import HnswIndex
from .metrics import validate_metric
from .store import VectorStore

FILE_MAGIC = b"VFORGE1\n"
MAX_HEADER_BYTES = 1 << 30


class VectorForge:
    """In-memory vector search engine with exact and HNSW-approximate search."""

    def __init__(
        self,
        dim: int,
        metric: str = "cosine",
        M: int = 16,
        ef_construction: int = 200,
        ef_search: int = 50,
        seed: int = 42,
    ):
        validate_metric(metric)
        self.store = VectorStore(dim, metric)
        self._exact = BruteForceIndex(self.store)
        self.M = int(M)
        self.ef_construction = int(ef_construction)
        self.ef_search = int(ef_search)
        self.seed = int(seed)
        self._index: HnswIndex | None = None

    # ---------------------------------------------------------------- helpers
    @property
    def dim(self) -> int:
        return self.store.dim

    @property
    def metric(self) -> str:
        return self.store.metric

    def __len__(self) -> int:
        return len(self.store)

    @property
    def has_index(self) -> bool:
        return self._index is not None

    # ------------------------------------------------------------------ write
    def add(self, vector_id: str, vector) -> None:
        self.store.add(vector_id, vector)
        if self._index is not None:
            self._index.insert_row(len(self.store) - 1)

    def add_batch(self, items) -> None:
        start = len(self.store)
        self.store.add_batch(items)
        if self._index is not None:
            for row in range(start, len(self.store)):
                self._index.insert_row(row)

    def build_index(
        self,
        M: int | None = None,
        ef_construction: int | None = None,
        ef_search: int | None = None,
        seed: int | None = None,
    ) -> HnswIndex:
        """Build (or rebuild) the HNSW graph from the current vectors."""
        params = {
            "M": self.M if M is None else M,
            "ef_construction": self.ef_construction if ef_construction is None else ef_construction,
            "ef_search": self.ef_search if ef_search is None else ef_search,
            "seed": self.seed if seed is None else seed,
        }
        index = HnswIndex(self.store, **params)
        index.build()
        self.M = index.M
        self.ef_construction = index.ef_construction
        self.ef_search = index.ef_search
        self.seed = index.seed
        self._index = index
        return index

    # ----------------------------------------------------------------- search
    def search(
        self,
        query,
        k: int = 10,
        mode: str = "auto",
        ef_search: int | None = None,
    ) -> list[tuple[str, float]]:
        """Return ``[(id, score), ...]`` best first.

        mode: "exact" (brute force), "ann" (HNSW, requires built index) or
        "auto" (use the index if one is built, otherwise exact search).
        """
        if mode not in ("auto", "exact", "ann"):
            raise ValueError("mode must be 'auto', 'exact' or 'ann'")
        validate_k(k)
        if mode == "auto":
            mode = "ann" if self._index is not None else "exact"
        if mode == "exact":
            return self._exact.search(query, k)
        if self._index is None:
            raise RuntimeError("no ANN index built; call build_index() or use mode='exact'")
        return self._index.search(query, k, ef_search=ef_search)

    def search_exact(self, query, k: int = 10) -> list[tuple[str, float]]:
        return self._exact.search(query, k)

    def search_ann(self, query, k: int = 10, ef_search: int | None = None) -> list[tuple[str, float]]:
        return self.search(query, k, mode="ann", ef_search=ef_search)

    def info(self) -> dict:
        info = {
            "count": len(self),
            "dim": self.dim,
            "metric": self.metric,
            "has_index": self.has_index,
        }
        if self._index is not None:
            info["index"] = {
                "type": "hnsw",
                **self._index.meta(),
                "edges": self._index.edge_count(),
            }
        return info

    # ------------------------------------------------------------ persistence
    def save(self, path) -> Path:
        path = Path(path)
        header = {
            "format": "vectorforge",
            "version": 1,
            "dim": self.dim,
            "metric": self.metric,
            "count": len(self),
            "ids": self.store.ids,
            "hnsw": self._index.meta() if self._index is not None else None,
        }
        header_bytes = json.dumps(header, ensure_ascii=False).encode("utf-8")
        tmp = path.with_name(path.name + ".tmp")
        try:
            with open(tmp, "wb") as f:
                f.write(FILE_MAGIC)
                f.write(struct.pack("<Q", len(header_bytes)))
                f.write(header_bytes)
                f.write(np.ascontiguousarray(self.store.vectors, dtype="<f4").tobytes())
                if self._index is not None:
                    self._index.write_edges(f)
            os.replace(tmp, path)
        except BaseException:
            try:
                os.unlink(tmp)
            except OSError:
                pass
            raise
        return path

    @classmethod
    def load(cls, path) -> "VectorForge":
        with open(path, "rb") as f:
            if f.read(len(FILE_MAGIC)) != FILE_MAGIC:
                raise ValueError("not a VectorForge file")
            raw_len = f.read(8)
            if len(raw_len) != 8:
                raise ValueError("corrupt file: missing header length")
            (header_len,) = struct.unpack("<Q", raw_len)
            if header_len > MAX_HEADER_BYTES:
                raise ValueError("corrupt file: header too large")
            raw_header = f.read(header_len)
            if len(raw_header) != header_len:
                raise ValueError("corrupt file: truncated header")
            header = json.loads(raw_header)
            if not isinstance(header, dict) or header.get("format") != "vectorforge":
                raise ValueError("corrupt file: bad header")
            if header.get("version") != 1:
                raise ValueError(f"unsupported file version {header.get('version')!r}")
            metric = header.get("metric")
            validate_metric(metric)
            dim = header.get("dim")
            count = header.get("count")
            ids = header.get("ids")
            if (
                isinstance(dim, bool)
                or not isinstance(dim, int)
                or dim <= 0
                or isinstance(count, bool)
                or not isinstance(count, int)
                or count < 0
                or not isinstance(ids, list)
                or len(ids) != count
            ):
                raise ValueError("corrupt file: bad dim/count/ids")
            engine = cls(dim, metric)
            vector_bytes = count * dim * 4
            raw = f.read(vector_bytes)
            if len(raw) != vector_bytes:
                raise ValueError("corrupt file: truncated vectors")
            vectors = np.frombuffer(raw, dtype="<f4").reshape(count, dim)
            engine.store._install(ids, vectors)
            hnsw_meta = header.get("hnsw")
            if hnsw_meta is not None:
                if not isinstance(hnsw_meta, dict):
                    raise ValueError("corrupt file: bad index metadata")
                index = HnswIndex.from_edges(engine.store, hnsw_meta, f)
                engine._index = index
                engine.M = index.M
                engine.ef_construction = index.ef_construction
                engine.ef_search = index.ef_search
                engine.seed = index.seed
        return engine
