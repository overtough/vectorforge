"""VectorForge facade: store + exact search + optional ANN index, one .vf file.

Five ANN index types can be attached: HNSW (``HnswIndex``), IVF-Flat
(``IvfFlatIndex``), IVF-PQ (``IvfPqIndex``, coarse IVF + residual product
quantization), random-hyperplane LSH (``LshIndex``) or flat scalar
quantization (``SqIndex``).  They all read vectors from the shared
``VectorStore`` and receive new rows incrementally through ``insert_row``.

``len(engine)`` is the number of stored rows including tombstones;
``active_count`` is the number of alive (searchable) rows and
``deleted_count`` the difference.  Deleted rows keep their row id, vector,
metadata and index entries (so row ids in HNSW/IVF/IVF-PQ stay valid) but are
never returned by exact or ANN search.  A deleted id cannot be re-added.

File layout (all little-endian, version 4):
    magic "VFORGE1\\n"
    uint64 header length
    UTF-8 JSON header: format, version, dim, metric, count, ids,
        "metadata": list of count JSON metadata objects,
        "alive": list of count booleans,
        "hnsw": metadata or null, "ivf": metadata or null,
        "ivf_pq": metadata or null (includes "rerank_k", default 0 for old files),
        "lsh": metadata or null, "sq": metadata or null
    count * dim float32 vectors
    index state (only if an index is present):
        HNSW: per node, per layer: uint32 neighbour count + uint32 row ids
        IVF:  uint32 cluster count + clusters*dim float32 centroids
              + count uint32 labels
        IVF-PQ: uint32 cluster count + clusters*dim float32 coarse centroids
              + count uint32 labels + count*n_subquantizers codes
              + PQ codebooks (n_subquantizers*n_centroids*sub_dim float32)
        LSH: n_tables*hash_bits*hyperplane_dim float64 hyperplanes
             + count*n_tables uint64 signatures
        SQ: (if fitted) 2*dim float64 lo/step + count*packed_width uint8 codes
Version 1 (HNSW only), version 2 (HNSW/IVF) and version 3 (IVF-PQ) files are
still readable; they load with metadata ``{}`` for every row and all rows alive.
Version 4 files written before LSH/SQ existed (no "lsh"/"sq" keys) are
readable too; the two optional keys extend version 4 without a version bump.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import json
import math
import os
from pathlib import Path
import struct

import numpy as np

from .brute import BruteForceIndex, validate_k
from .hnsw import HnswIndex
from .ivf import DEFAULT_KMEANS_ITERS, DEFAULT_NLIST, DEFAULT_NPROBE, IvfFlatIndex
from .ivfpq import IvfPqIndex
from .lsh import DEFAULT_HASH_BITS, DEFAULT_N_TABLES, DEFAULT_PROBE, LshIndex
from .metrics import validate_metric
from .pq import DEFAULT_N_CENTROIDS, DEFAULT_N_SUBQUANTIZERS, DEFAULT_PQ_KMEANS_ITERS
from .sq import DEFAULT_SQ_BITS, SqIndex
from .store import VectorStore

FILE_MAGIC = b"VFORGE1\n"
FILE_VERSION = 4
MAX_HEADER_BYTES = 1 << 30


def _validate_workers(workers) -> int | None:
    """Validate the batch search worker count (``None`` means serial)."""
    if workers is None:
        return None
    if (
        isinstance(workers, bool)
        or not isinstance(workers, (int, np.integer))
        or int(workers) < 1
    ):
        raise ValueError("workers must be an integer >= 1")
    return int(workers)


class VectorForge:
    """In-memory vector search engine: exact search plus an optional ANN index."""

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
        self.ivf_nlist = DEFAULT_NLIST
        self.ivf_nprobe = DEFAULT_NPROBE
        self.ivf_kmeans_iters = DEFAULT_KMEANS_ITERS
        self.pq_n_subquantizers = DEFAULT_N_SUBQUANTIZERS
        self.pq_n_centroids = DEFAULT_N_CENTROIDS
        self.pq_kmeans_iters = DEFAULT_PQ_KMEANS_ITERS
        self.ivf_pq_rerank_k = 0
        self.lsh_n_tables = DEFAULT_N_TABLES
        self.lsh_hash_bits = DEFAULT_HASH_BITS
        self.lsh_probe = DEFAULT_PROBE
        self.sq_bits = DEFAULT_SQ_BITS
        self.seed = int(seed)
        self._index: HnswIndex | IvfFlatIndex | IvfPqIndex | LshIndex | SqIndex | None = None

    # ---------------------------------------------------------------- helpers
    @property
    def dim(self) -> int:
        return self.store.dim

    @property
    def metric(self) -> str:
        return self.store.metric

    def __len__(self) -> int:
        return len(self.store)

    def __contains__(self, vector_id: object) -> bool:
        return vector_id in self.store

    @property
    def active_count(self) -> int:
        return self.store.active_count

    @property
    def deleted_count(self) -> int:
        return self.store.deleted_count

    @property
    def has_index(self) -> bool:
        return self._index is not None

    @property
    def index_type(self) -> str | None:
        if self._index is None:
            return None
        if isinstance(self._index, HnswIndex):
            return "hnsw"
        if isinstance(self._index, IvfFlatIndex):
            return "ivf"
        if isinstance(self._index, IvfPqIndex):
            return "ivf_pq"
        if isinstance(self._index, LshIndex):
            return "lsh"
        return "sq"

    @property
    def index(self) -> HnswIndex | IvfFlatIndex | IvfPqIndex | LshIndex | SqIndex | None:
        return self._index

    # ------------------------------------------------------------------ write
    def add(self, vector_id: str, vector, metadata=None) -> None:
        """Add one vector with optional JSON metadata (validated before insert)."""
        self.store.add(vector_id, vector, metadata=metadata)
        if self._index is not None:
            self._index.insert_row(len(self.store) - 1)

    def add_batch(self, items) -> None:
        """Add many ``(id, vector)`` or ``(id, vector, metadata)`` items atomically."""
        start = len(self.store)
        self.store.add_batch(items)
        if self._index is not None:
            for row in range(start, len(self.store)):
                self._index.insert_row(row)

    def delete(self, vector_id: str) -> bool:
        """Tombstone ``vector_id``; returns True if it was alive before.

        Raises ``KeyError`` for an unknown id; deleting an already-deleted id
        is a no-op returning False.  The row stays in the store and in any
        built index (row ids remain stable), is never returned by a search,
        and its id cannot be re-added.
        """
        return self.store.delete(vector_id)

    def metadata_of(self, vector_id: str) -> dict:
        """Copy of the JSON metadata dict for ``vector_id`` (``{}`` by default)."""
        return self.store.metadata_of(vector_id)

    def build_index(
        self,
        index_type: str = "hnsw",
        M: int | None = None,
        ef_construction: int | None = None,
        ef_search: int | None = None,
        seed: int | None = None,
        nlist: int | None = None,
        nprobe: int | None = None,
        kmeans_iters: int | None = None,
        n_subquantizers: int | None = None,
        n_centroids: int | None = None,
        pq_kmeans_iters: int | None = None,
        rerank_k: int | None = None,
        n_tables: int | None = None,
        hash_bits: int | None = None,
        probe: int | None = None,
        bits: int | None = None,
    ) -> HnswIndex | IvfFlatIndex | IvfPqIndex | LshIndex | SqIndex:
        """Build (or rebuild) an ANN index.

        ``index_type`` is ``"hnsw"``, ``"ivf"``, ``"ivf_pq"``, ``"lsh"`` or
        ``"sq"``.  ``n_tables``/``hash_bits``/``probe`` apply only to LSH;
        ``bits`` (4 or 8) applies only to SQ.  Other index types reject them.
        """
        if index_type not in ("hnsw", "ivf", "ivf_pq", "lsh", "sq"):
            raise ValueError("index_type must be 'hnsw', 'ivf', 'ivf_pq', 'lsh' or 'sq'")
        if rerank_k is not None and index_type != "ivf_pq":
            raise ValueError("rerank_k applies only to index_type='ivf_pq'")
        for name, value, owner in (
            ("n_tables", n_tables, "lsh"),
            ("hash_bits", hash_bits, "lsh"),
            ("probe", probe, "lsh"),
            ("bits", bits, "sq"),
        ):
            if value is not None and index_type != owner:
                raise ValueError(f"{name} applies only to index_type={owner!r}")
        use_seed = self.seed if seed is None else seed
        if index_type == "hnsw":
            index = HnswIndex(
                self.store,
                M=self.M if M is None else M,
                ef_construction=self.ef_construction if ef_construction is None else ef_construction,
                ef_search=self.ef_search if ef_search is None else ef_search,
                seed=use_seed,
            )
            index.build()
            self.M = index.M
            self.ef_construction = index.ef_construction
            self.ef_search = index.ef_search
        elif index_type == "ivf":
            index = IvfFlatIndex(
                self.store,
                nlist=self.ivf_nlist if nlist is None else nlist,
                nprobe=self.ivf_nprobe if nprobe is None else nprobe,
                kmeans_iters=self.ivf_kmeans_iters if kmeans_iters is None else kmeans_iters,
                seed=use_seed,
            )
            index.build()
            self.ivf_nlist = index.nlist
            self.ivf_nprobe = index.nprobe
            self.ivf_kmeans_iters = index.kmeans_iters
        elif index_type == "ivf_pq":
            index = IvfPqIndex(
                self.store,
                nlist=self.ivf_nlist if nlist is None else nlist,
                nprobe=self.ivf_nprobe if nprobe is None else nprobe,
                n_subquantizers=(
                    self.pq_n_subquantizers if n_subquantizers is None else n_subquantizers
                ),
                n_centroids=self.pq_n_centroids if n_centroids is None else n_centroids,
                kmeans_iters=self.ivf_kmeans_iters if kmeans_iters is None else kmeans_iters,
                pq_kmeans_iters=(
                    self.pq_kmeans_iters if pq_kmeans_iters is None else pq_kmeans_iters
                ),
                seed=use_seed,
                rerank_k=self.ivf_pq_rerank_k if rerank_k is None else rerank_k,
            )
            index.build()
            self.ivf_nlist = index.nlist
            self.ivf_nprobe = index.nprobe
            self.ivf_kmeans_iters = index.kmeans_iters
            self.pq_n_subquantizers = index.n_subquantizers
            self.pq_n_centroids = index.n_centroids
            self.pq_kmeans_iters = index.pq_kmeans_iters
            self.ivf_pq_rerank_k = index.rerank_k
        elif index_type == "lsh":
            index = LshIndex(
                self.store,
                n_tables=self.lsh_n_tables if n_tables is None else n_tables,
                hash_bits=self.lsh_hash_bits if hash_bits is None else hash_bits,
                probe=self.lsh_probe if probe is None else probe,
                seed=use_seed,
            )
            index.build()
            self.lsh_n_tables = index.n_tables
            self.lsh_hash_bits = index.hash_bits
            self.lsh_probe = index.probe
        else:
            index = SqIndex(self.store, bits=self.sq_bits if bits is None else bits)
            index.build()
            self.sq_bits = index.bits
        if hasattr(index, "seed"):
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
        nprobe: int | None = None,
        rerank_k: int | None = None,
        probe: int | None = None,
        filter=None,
    ) -> list[tuple[str, float]]:
        """Return ``[(id, score), ...]`` best first.

        mode: "exact" (brute force), "ann" (the built ANN index: HNSW, IVF,
        IVF-PQ, LSH or SQ) or "auto" (use the index if one is built, otherwise
        exact search).  ``ef_search`` applies to HNSW, ``nprobe`` to IVF and
        IVF-PQ, ``rerank_k`` to IVF-PQ and ``probe`` to LSH (overrides the
        index's stored value for this query).
        ``filter`` is a metadata dict (subset equality: every key must be
        present with an equal value) or ``callable(metadata, id) -> bool``;
        it is combined with the alive mask in every mode.  Deleted rows are
        never returned, and fewer than ``k`` results are returned only when
        fewer than ``k`` allowed rows exist.
        """
        if mode not in ("auto", "exact", "ann"):
            raise ValueError("mode must be 'auto', 'exact' or 'ann'")
        validate_k(k)
        if mode == "auto":
            mode = "ann" if self._index is not None else "exact"
        if mode == "exact":
            return self._exact.search(query, k, filter=filter)
        if self._index is None:
            raise RuntimeError("no ANN index built; call build_index() or use mode='exact'")
        if isinstance(self._index, HnswIndex):
            if rerank_k is not None:
                raise ValueError("rerank_k applies only to IVF-PQ indexes")
            if probe is not None:
                raise ValueError("probe applies only to LSH indexes")
            return self._index.search(query, k, ef_search=ef_search, filter=filter)
        if isinstance(self._index, IvfFlatIndex):
            if rerank_k is not None:
                raise ValueError("rerank_k applies only to IVF-PQ indexes")
            if probe is not None:
                raise ValueError("probe applies only to LSH indexes")
            return self._index.search(query, k, nprobe=nprobe, filter=filter)
        if isinstance(self._index, LshIndex):
            if rerank_k is not None:
                raise ValueError("rerank_k applies only to IVF-PQ indexes")
            if nprobe is not None:
                raise ValueError("nprobe applies only to IVF/IVF-PQ indexes")
            return self._index.search(query, k, probe=probe, filter=filter)
        if isinstance(self._index, SqIndex):
            if rerank_k is not None:
                raise ValueError("rerank_k applies only to IVF-PQ indexes")
            if nprobe is not None:
                raise ValueError("nprobe applies only to IVF/IVF-PQ indexes")
            if probe is not None:
                raise ValueError("probe applies only to LSH indexes")
            return self._index.search(query, k, filter=filter)
        if probe is not None:
            raise ValueError("probe applies only to LSH indexes")
        return self._index.search(query, k, nprobe=nprobe, rerank_k=rerank_k, filter=filter)

    def search_exact(self, query, k: int = 10, filter=None) -> list[tuple[str, float]]:
        return self._exact.search(query, k, filter=filter)

    def search_ann(
        self,
        query,
        k: int = 10,
        ef_search: int | None = None,
        nprobe: int | None = None,
        rerank_k: int | None = None,
        probe: int | None = None,
        filter=None,
    ) -> list[tuple[str, float]]:
        return self.search(
            query,
            k,
            mode="ann",
            ef_search=ef_search,
            nprobe=nprobe,
            rerank_k=rerank_k,
            probe=probe,
            filter=filter,
        )

    def search_batch(
        self,
        queries,
        k: int = 10,
        mode: str = "auto",
        workers: int | None = None,
        ef_search: int | None = None,
        nprobe: int | None = None,
        rerank_k: int | None = None,
        probe: int | None = None,
        filter=None,
    ) -> list[list[tuple[str, float]]]:
        """Run :meth:`search` for many queries, optionally on worker threads.

        ``queries`` is any iterable of query vectors.  Results are returned in
        input order and equal calling :meth:`search` serially with the same
        ``k``, ``mode``, overrides and ``filter``.  ``workers=None`` (the
        default) or ``1`` runs serially in the calling thread; an integer >= 1
        uses ``ThreadPoolExecutor(max_workers=workers)``.  An empty ``queries``
        returns ``[]``.

        Thread-safety: searches only read engine state, so concurrent searches
        are safe.  Writes (``add``, ``add_batch``, ``delete``, ``build_index``,
        ``save``) must not run while a batch is in flight: the engine has no
        lock, and a mutation racing with readers is undefined.  A callable
        ``filter`` is invoked from worker threads and must be thread-safe.
        """
        if mode not in ("auto", "exact", "ann"):
            raise ValueError("mode must be 'auto', 'exact' or 'ann'")
        validate_k(k)
        workers = _validate_workers(workers)
        queries = list(queries)
        if not queries:
            return []
        if mode == "auto":
            mode = "ann" if self._index is not None else "exact"
        if mode == "ann":
            if self._index is None:
                raise RuntimeError(
                    "no ANN index built; call build_index() or use mode='exact'"
                )
            self._warm_read_caches(probe)

        def one(query):
            return self.search(
                query,
                k,
                mode=mode,
                ef_search=ef_search,
                nprobe=nprobe,
                rerank_k=rerank_k,
                probe=probe,
                filter=filter,
            )

        if workers is None or workers == 1:
            return [one(query) for query in queries]
        # executor.map yields in input order and re-raises the first error;
        # the context manager joins the pool before the exception propagates.
        with ThreadPoolExecutor(max_workers=workers) as pool:
            return list(pool.map(one, queries))

    def _warm_read_caches(self, probe) -> None:
        """Fill lazy search caches before worker threads start.

        HNSW normalises rows and LSH expands probe-bit masks lazily inside
        search; warming them here keeps the parallel phase read-only.
        """
        if isinstance(self._index, HnswIndex):
            self._index._ensure_units()
        elif isinstance(self._index, LshIndex):
            index = self._index
            radius = index.probe if probe is None else probe
            if (
                not isinstance(radius, bool)
                and isinstance(radius, (int, np.integer))
                and 0 <= int(radius) < index.hash_bits
                and sum(
                    math.comb(index.hash_bits, i) for i in range(int(radius) + 1)
                )
                < len(self)
            ):
                index._probe_masks(int(radius))

    def info(self) -> dict:
        info = {
            "count": len(self),
            "active_count": self.active_count,
            "deleted_count": self.deleted_count,
            "dim": self.dim,
            "metric": self.metric,
            "has_index": self.has_index,
        }
        if self._index is not None:
            index_info = dict(self._index.meta())
            if isinstance(self._index, HnswIndex):
                index_info = {"type": "hnsw", **index_info, "edges": self._index.edge_count()}
            info["index"] = index_info
            info["index_type"] = index_info["type"]
        return info

    # ------------------------------------------------------------ persistence
    def save(self, path) -> Path:
        path = Path(path)
        hnsw = self._index if isinstance(self._index, HnswIndex) else None
        ivf = self._index if isinstance(self._index, IvfFlatIndex) else None
        ivfpq = self._index if isinstance(self._index, IvfPqIndex) else None
        lsh = self._index if isinstance(self._index, LshIndex) else None
        sq = self._index if isinstance(self._index, SqIndex) else None
        header = {
            "format": "vectorforge",
            "version": FILE_VERSION,
            "dim": self.dim,
            "metric": self.metric,
            "count": len(self),
            "ids": self.store.ids,
            "metadata": self.store.all_metadata(),
            "alive": [bool(flag) for flag in self.store.alive],
            "hnsw": hnsw.meta() if hnsw is not None else None,
            "ivf": ivf.meta() if ivf is not None else None,
            "ivf_pq": ivfpq.meta() if ivfpq is not None else None,
            "lsh": lsh.meta() if lsh is not None else None,
            "sq": sq.meta() if sq is not None else None,
        }
        header_bytes = json.dumps(header, ensure_ascii=False).encode("utf-8")
        tmp = path.with_name(path.name + ".tmp")
        try:
            with open(tmp, "wb") as f:
                f.write(FILE_MAGIC)
                f.write(struct.pack("<Q", len(header_bytes)))
                f.write(header_bytes)
                f.write(np.ascontiguousarray(self.store.vectors, dtype="<f4").tobytes())
                if hnsw is not None:
                    hnsw.write_edges(f)
                elif ivf is not None:
                    ivf.write_state(f)
                elif ivfpq is not None:
                    ivfpq.write_state(f)
                elif lsh is not None:
                    lsh.write_state(f)
                elif sq is not None:
                    sq.write_state(f)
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
            version = header.get("version")
            if isinstance(version, bool) or version not in (1, 2, 3, 4):
                raise ValueError(f"unsupported file version {version!r}")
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
            metadata = alive = None
            if version >= 4:
                metadata = header.get("metadata")
                alive = header.get("alive")
                if metadata is None or alive is None:
                    raise ValueError("corrupt file: missing metadata or alive flags")
            engine.store._install(ids, vectors, metadata=metadata, alive=alive)
            hnsw_meta = header.get("hnsw")
            ivf_meta = header.get("ivf") if version >= 2 else None
            ivfpq_meta = header.get("ivf_pq") if version >= 3 else None
            lsh_meta = header.get("lsh") if version >= 4 else None
            sq_meta = header.get("sq") if version >= 4 else None
            if sum(m is not None for m in (hnsw_meta, ivf_meta, ivfpq_meta, lsh_meta, sq_meta)) > 1:
                raise ValueError("corrupt file: multiple indexes present")
            if hnsw_meta is not None:
                if not isinstance(hnsw_meta, dict):
                    raise ValueError("corrupt file: bad index metadata")
                index = HnswIndex.from_edges(engine.store, hnsw_meta, f)
                engine._index = index
                engine.M = index.M
                engine.ef_construction = index.ef_construction
                engine.ef_search = index.ef_search
                engine.seed = index.seed
            elif ivf_meta is not None:
                if not isinstance(ivf_meta, dict):
                    raise ValueError("corrupt file: bad index metadata")
                ivf = IvfFlatIndex.from_state(engine.store, ivf_meta, f)
                engine._index = ivf
                engine.ivf_nlist = ivf.nlist
                engine.ivf_nprobe = ivf.nprobe
                engine.ivf_kmeans_iters = ivf.kmeans_iters
                engine.seed = ivf.seed
            elif ivfpq_meta is not None:
                if not isinstance(ivfpq_meta, dict):
                    raise ValueError("corrupt file: bad index metadata")
                ivfpq = IvfPqIndex.from_state(engine.store, ivfpq_meta, f)
                engine._index = ivfpq
                engine.ivf_nlist = ivfpq.nlist
                engine.ivf_nprobe = ivfpq.nprobe
                engine.ivf_kmeans_iters = ivfpq.kmeans_iters
                engine.pq_n_subquantizers = ivfpq.n_subquantizers
                engine.pq_n_centroids = ivfpq.n_centroids
                engine.pq_kmeans_iters = ivfpq.pq_kmeans_iters
                engine.ivf_pq_rerank_k = ivfpq.rerank_k
                engine.seed = ivfpq.seed
            elif lsh_meta is not None:
                if not isinstance(lsh_meta, dict):
                    raise ValueError("corrupt file: bad index metadata")
                lsh = LshIndex.from_state(engine.store, lsh_meta, f)
                engine._index = lsh
                engine.lsh_n_tables = lsh.n_tables
                engine.lsh_hash_bits = lsh.hash_bits
                engine.lsh_probe = lsh.probe
                engine.seed = lsh.seed
            elif sq_meta is not None:
                if not isinstance(sq_meta, dict):
                    raise ValueError("corrupt file: bad index metadata")
                sq = SqIndex.from_state(engine.store, sq_meta, f)
                engine._index = sq
                engine.sq_bits = sq.bits
        return engine
