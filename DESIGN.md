# VectorForge — Design & Engineering Notes

VectorForge is a vector search engine built from scratch in Python, created as a personal project to explore exact and approximate nearest-neighbour search. It stores float32 vectors with unique string identifiers, per-row JSON metadata and tombstone deletion state, computes Cosine / Dot / Euclidean metrics itself, answers exact queries by brute-force scan, and accelerates or compresses queries with five from-scratch ANN indexes — HNSW, IVF-Flat, IVF-PQ (Product Quantization with optional exact reranking), LSH (random-hyperplane SimHash) and SQ (scalar quantization, 4-bit or 8-bit). Everything is importable as a Python library or usable from a command line; an engine and its index round-trip through a single `.vf` file (version 4, loading versions 1–4), with an optional compiled C helper for a few numeric hot paths.

---

## 1. Goals and constraints

- **From-scratch core.** Storage, all three metrics, exact search, HNSW graph construction/search, IVF k-means and inverted lists, Product Quantization, residual IVF-PQ, LSH hashing/bucketing, scalar quantization, exact reranking, tombstone/metadata/filter semantics, persistence, and the retrieval demos are written in this repository. No ANN/vector-index libraries are used (`faiss`, `hnswlib`, `annoy`, `nmslib`, `scann`, `usearch`, `chromadb`, `sklearn.neighbors`, …) and no black-box distance, clustering, quantization or hashing routines (`scipy.spatial.distance`, `sklearn.cluster.KMeans`, PQ/LSH libraries).
- **NumPy boundary.** NumPy is used as a *basic numerical helper only*: float32 array storage, matrix-vector products (`@` / `np.dot`) for distance evaluation, norms (`np.linalg.norm`), element-wise arithmetic for brute-force scoring, `np.argpartition`/`np.lexsort` for top-k selection, matrix products for k-means assignment/means and PQ/SQ table/encoding arithmetic, and random-Gaussian projections plus matrix products for LSH hashing. The HNSW heaps, graph, search loops and neighbour selection are pure Python; the metric definitions live in `vectorforge/metrics.py` as pure-Python loops and are tested against the vectorised paths used for speed.
- **Optional native boundary.** `vectorforge/_native.c` is a small plain-C99 helper written in this repository. It uses no Python or NumPy C API (ctypes passes raw contiguous array pointers) and implements only elementary numeric kernels: a float32 squared-difference Euclidean scan and PQ/SQ asymmetric-distance table gathers. It is compiled locally with the system C compiler (`python3 -m vectorforge._native_build`), its build directory is git-ignored, and it is never required: missing, failed or disabled (`VECTORFORGE_DISABLE_NATIVE=1`) checks fall back transparently to the pure NumPy/Python paths, which remain the correctness reference.
- **Demo-only dependencies.** `Flask` is used only by `web/app.py` (extra `.[web]`), Matplotlib only for benchmark plots (`.[bench]`), and `sentence-transformers` only by the semantic search demo (`examples/semantic_search.py`, requirements-demo.txt / `.[demo]`). None of them is imported by the core library. The pretrained embedding model is allowed for that demo only, never inside the core engine.
- **Readable algorithms.** Files are small and named after their job; tricky invariants, edge cases and deliberate ceilings are documented in the code.
- Only Python ≥ 3.10 and NumPy are needed for the core library and the non-UI tests. Flask is needed to run the 13 web-UI tests, which is why CI installs `pip install -e ".[web]"`. Matplotlib is only needed to regenerate benchmark plots; `sentence-transformers` and a cached model are optional for the semantic demo's real-model test.

## 2. Architecture and repository layout

![VectorForge architecture](docs/architecture.png)

The engine is layered so the interfaces stay thin:

- **Interfaces** — `cli.py`, the importable library, the TF-IDF and semantic demos (`examples/`), the Flask comparison UI (`web/app.py`) and the benchmark harnesses (`bench/`) all go through `VectorForge` (the demos/web use the library; benchmarks use both).
- **Facade** (`engine.py`) — owns `VectorStore` (metadata, tombstones and alive mask), `BruteForceIndex` and an optional single ANN index (`HnswIndex`, `IvfFlatIndex`, `IvfPqIndex`, `LshIndex` or `SqIndex`); routes queries (`exact` / `ann` / `auto`), combines alive state with metadata filters, keeps the active index in sync on inserts, runs batch queries serially or on worker threads, and implements `.vf` v4 atomic save/load.
- **Core structures** — `VectorStore` owns ids ↔ rows, validation, float32 storage, per-row JSON metadata and alive flags; `BruteForceIndex` is the optimized exact baseline; `HnswIndex` is the layered graph index; `IvfFlatIndex` is the inverted-file index with a k-means coarse quantizer; `IvfPqIndex` adds residual Product Quantization (`ProductQuantizer`) and optional exact `rerank_k` rescoring; `LshIndex` stores random-hyperplane SimHash tables with Hamming-ball probing and exact rescoring; `SqIndex` stores packed 4/8-bit scalar codes with asymmetric ADC scoring (`ScalarQuantizer`). All indexes read row vectors, metadata and alive flags from the store.
- **Optional native helper** (`_native.c`, `_native.py`, `_native_build.py`) — a ctypes bridge to locally compiled C loops for the Euclidean scan and PQ/SQ ADC gathers; returns `None` and the pure NumPy/Python path runs when unavailable or disabled.
- **Foundations** — `metrics.py` (pure-Python metric definitions), the `.vf` v4 / `.vfstore` v2 persistence formats, and NumPy used only for basic numerical helpers.

Source of the diagram: [`docs/make_architecture.py`](docs/make_architecture.py) (regenerates `docs/architecture.png` and `.svg`). Editable Mermaid version:

```mermaid
flowchart TB
    subgraph IF["Interfaces"]
        CLI["CLI · cli.py"]
        API["Python API / library"]
        DEMOS["Demos · examples/document_search.py · semantic_search.py"]
        WEB["Web UI · web/app.py"]
        BENCH["Benchmarks · bench/*_benchmark.py"]
    end
    ENGINE["VectorForge facade · engine.py"]
    STORE["VectorStore · store.py (metadata + tombstones)"]
    BRUTE["BruteForceIndex · brute.py"]
    HNSW["HnswIndex · hnsw.py"]
    IVF["IvfFlatIndex · ivf.py"]
    IVFPQ["IvfPqIndex · ivfpq.py"]
    PQ["ProductQuantizer · pq.py"]
    LSH["LshIndex · lsh.py"]
    SQ["SqIndex · sq.py"]
    SQZ["ScalarQuantizer · sq.py"]
    NATIVE["Optional native helper · _native.c / _native.py"]
    subgraph FOUND["Foundations"]
        METRICS["metrics.py · pure Python"]
        PERSIST["Persistence · .vf v4 / .vfstore v2"]
        NUMPY["NumPy · basic helpers only"]
    end
    CLI & API & DEMOS & WEB & BENCH --> ENGINE
    ENGINE --> STORE
    ENGINE --> BRUTE
    ENGINE --> HNSW
    ENGINE --> IVF
    ENGINE --> IVFPQ
    ENGINE --> LSH
    ENGINE --> SQ
    BRUTE --> STORE
    HNSW --> STORE
    IVF --> STORE
    IVFPQ --> STORE
    LSH --> STORE
    SQ --> STORE
    IVFPQ --> PQ
    SQ --> SQZ
    STORE & BRUTE & HNSW & IVF & IVFPQ & LSH & SQ --> METRICS
    STORE & BRUTE & HNSW & IVF & IVFPQ & LSH & SQ --> NUMPY
    BRUTE & IVFPQ & SQ -. optional ctypes .-> NATIVE
    ENGINE & STORE & HNSW & IVF & IVFPQ & LSH & SQ --> PERSIST
```

### Repository layout

| Path | Purpose |
| --- | --- |
| `docs/architecture.{png,svg}` | Architecture diagram (+ `docs/make_architecture.py` generator) |
| `vectorforge/metrics.py` | Pure-Python dot, Euclidean, cosine; score/distance conversions |
| `vectorforge/store.py` | `VectorStore`: append-only float32 rows + id ↔ row map; JSON metadata; alive/tombstone mask; validation; `.vfstore` v2 save/load (v1 still loads) |
| `vectorforge/brute.py` | `BruteForceIndex`: exact top-k, optimized contiguous/masked scans, `select_top_k` shared selection baseline |
| `vectorforge/hnsw.py` | `HnswIndex`: layered graph, insertion, alive/filter-aware search with beam extension, adjacency serialisation |
| `vectorforge/ivf.py` | `IvfFlatIndex`: from-scratch k-means++/Lloyd quantizer, inverted lists, filter-aware probing |
| `vectorforge/pq.py` | `ProductQuantizer`: subspace k-means codebooks, encode/reconstruct, ADC lookup tables (`uint8`/`uint16` codes) |
| `vectorforge/ivfpq.py` | `IvfPqIndex`: IVF-Flat + residual PQ codes, ADC, optional exact `rerank_k` rescoring |
| `vectorforge/lsh.py` | `LshIndex`: random-hyperplane SimHash tables, Hamming-ball probing, exact rescoring, fallbacks and persistence |
| `vectorforge/sq.py` | `ScalarQuantizer` (per-dimension affine 4-bit packed / 8-bit codes) + `SqIndex` flat asymmetric ADC index |
| `vectorforge/engine.py` | `VectorForge` facade: store + exact + one of five ANN indexes + deletion/metadata/filter/batch + `.vf` v4 save/load |
| `vectorforge/cli.py` | `python -m vectorforge` JSON command-line interface |
| `vectorforge/_native.c`, `_native.py`, `_native_build.py` | Optional plain-C hot-path helpers, ctypes bridge/fallback, local build command (`_native_build/` ignored) |
| `web/app.py`, `web/templates/`, `web/static/`, `web/README.md` | Flask comparison UI (exact vs HNSW vs IVF-Flat), docs and tests wiring |
| `examples/document_search.py` | Offline TF-IDF demo: 16 documents, HNSW cosine search |
| `examples/semantic_search.py`, `semantic_corpus.py` | Semantic demo: 26 documents, MiniLM 384-d embeddings, optional `sentence-transformers` |
| `tests/` | 222 `unittest` tests (core, indexes, deletion/metadata, persistence, CLI, parallel, optimization, demos, web UI) |
| `bench/benchmark.py`, `ivf_benchmark.py`, `ivfpq_benchmark.py` | Reproducible HNSW, IVF-Flat and IVF-PQ scale/sweep benchmarks (+ IVF-PQ rerank sweep) and plots |
| `bench/parallel_benchmark.py` | Threaded `search_batch` scaling benchmark and plots |
| `bench/optimization_benchmark.py` | Legacy (`072abd2`) vs fallback vs native ablation benchmark and plots |
| `bench/scale_1m_benchmark.py` | 1M-vector scale benchmark (exact/IVF/IVF-PQ+rerank/SQ8/LSH) and plots; HNSW excluded with measured basis |
| `bench/ablation/` | Earlier HNSW batched-distance baseline rows + comparison script |
| `bench/results/` | Committed experiment outputs (`*.json`, `*.csv`, `*.png`, environment files) |
| `bench/results_1m/` | Committed 1M-vector results (`scale_1m.{json,csv}`), four plots, `environment.json` (exclusions/RAM/RSS) |
| `.github/workflows/tests.yml` | CI on Python 3.10/3.12/3.14: `pip install -e ".[web]"` then the full unittest suite |
| `requirements.txt`, `requirements-demo.txt`, `pyproject.toml` | Runtime deps, demo-only deps, optional extras (`web`, `bench`, `demo`) and console script |

## 3. Data model and API conventions

`VectorStore(dim, metric)` holds append-only rows by position:

- `dim`: positive integer, validated at construction and on every insert/load.
- `metric`: one of `cosine`, `dot`, `euclidean`.
- `ids`: list of unique non-empty strings; duplicate ids (with existing rows or within a batch) raise `DuplicateIDError` and leave the store unchanged (single `add` and atomic `add_batch`).
- `metadata`: one JSON-serialisable object per row, default `{}`. `add(id, vector, metadata=None)` and `add_batch` items `(id, vector)` or `(id, vector, metadata)` accept it. Validation requires a `dict` with string keys whose values survive `json.dumps(..., allow_nan=False)`; tuples are normalised to lists and stored as a detached copy, so neither stored metadata nor `metadata_of(id)` aliases caller data. An invalid item aborts the whole batch before any row is committed.
- `alive`: one boolean per row, all `True` on insert. Rows store float32 in a growable `(capacity, dim)` buffer; `NaN`/`inf` and shape mismatches are rejected before commit.

**Deletion is by tombstone.** Rows, vectors, ids, metadata and index entries stay in place so HNSW/IVF/IVF-PQ row references remain valid; only the alive flag flips. `store.delete(id)` / `engine.delete(id)` returns `True` if the row was alive, `False` on an already-deleted id, and raises `KeyError` for an unknown id (the CLI reports an error for an unknown id and `"already_deleted": true` for a repeat). Deleted rows are never returned by exact or ANN search, any search may return fewer than `k` results only when fewer than `k` allowed rows exist, and a deleted id **cannot be re-added** (the id stays taken and `add` raises `DuplicateIDError`; there is no resurrect/compact API). `metadata_of(id)` still returns a copy for deleted ids. Tombstones and metadata persist in `.vf` v4 and `.vfstore` v2.

`len(store)` and `len(engine)` count **all stored rows including tombstones**; `active_count` is the number of alive rows and `deleted_count` is `len - active_count`. Existing tests that used `len` as the vector count are preserved because normal inserts have no tombstones. `engine.info()` reports `count`, `active_count`, `deleted_count`, dimension/metric/index metadata and, for HNSW, the edge count.

**Metadata filtering** is accepted by `search_exact`, `search_ann`, `search`, `search_batch` and every index's `search`:

- `filter=None`: only the alive mask applies.
- `filter=dict`: subset match — every key in the filter must be present in the row's metadata with an equal value; extra metadata keys are ignored and `{}` matches every alive row. Filters are validated/normalised like metadata; equality is Python equality on JSON-decoded values.
- `filter=callable`: called as `filter_(metadata, id)` with a deep copy of the metadata and the string id. The alive check runs first, so deleted rows are never passed to the callable; a truthy return keeps the row. Invalid filters (not `None`, dict or callable) raise `ValueError`.

The filter is combined with the alive mask in **every** mode (exact and all five ANN indexes), so a filtered search can never return a deleted row. When fewer than `k` rows satisfy alive + filter, all allowed rows are returned (fewer than `k`). Index behaviour under deletions/filters is specified in §6: candidate collection skips disallowed rows and probes/beams extend to fill `k` allowed results; a callable runs per examined row and must be thread-safe when used with `search_batch` workers.

**Scores returned by search** follow each metric's natural direction:

| Metric | Score | Direction | Notes |
| --- | --- | --- | --- |
| `cosine` | cosine similarity ∈ [-1, 1] | higher is better | 0.0 if either vector has zero norm |
| `dot` | dot product | higher is better | unbounded |
| `euclidean` | L2 distance ≥ 0 | lower is better | |

Internally the ANN index uses a lower-is-better distance: `1 - cosine`, `-dot`, or **squared** L2 (same ordering, no `sqrt`). `score_to_distance` / `distance_to_score` in `metrics.py` convert between conventions; tests check round-trips and ordering.

**Edge cases (explicit):**

- `k` is validated as a non-negative integer; `k == 0` returns `[]`; `k > n` returns `min(k, n)` results; an empty index returns `[]` (both exact and ANN, including an index built over zero vectors).
- Wrong dimension, non-finite query, non-1-D query → `ValueError`.
- **Ties:** exact, IVF, IVF-PQ, SQ and LSH rescoring break ties by ascending row index (insertion order) among allowed rows. HNSW uses its own deterministic heap tie order and may not visit every tied node, so the *set* of tied results can differ from exact search. Cosine/euclidean ties mostly occur for zero-score or duplicate vectors.
- Cosine with a zero query returns every result with score 0.0 (defined instead of NaN). Cosine with a zero stored vector scores 0.0 against any query; the index treats its distance as 1.0.
- `search_batch` preserves query order and matches serial `search` result-for-result (including filters and overrides); see §8 for worker semantics. Search calls only read state and are safe concurrently; mutations must not race a batch.

**Rows are append-only, including tombstones.** HNSW and IVF indexes refer to vectors by row position, so rows are never moved or physically removed. Persistence/load compatibility and validation are in §7; remaining compaction/filtering limits are in §11.

## 4. Metrics (from scratch)

`vectorforge/metrics.py` implements, in pure Python over sequences:

- `dot(a, b) = Σ aᵢ·bᵢ`
- `euclidean(a, b) = √Σ (aᵢ − bᵢ)²`
- `cosine_similarity(a, b) = dot(a, b) / (‖a‖·‖b‖)`, with `0.0` when either norm is 0.

All three validate equal lengths. `metric_score` dispatches by name; `metric_distance` gives the internal ordering distance. Complexity O(d) time, O(1) extra space.

The exact search and HNSW compute the same quantities with NumPy operations on float32 rows (documented in §5–§6); tests (`tests/test_brute.py`) compare vectorised results against the pure-Python reference for all metrics.

## 5. Exact search (`BruteForceIndex`)

For a query `q` (validated and cast to float32), `k` and the optional metadata `filter`:

1. If `k == 0` or the store is empty return `[]`. Compile `filter` to a predicate and determine the allowed rows:
   - **fast path** — no filter and no tombstones (`active_count == len(store)`): scan the store's contiguous `(n, d)` float32 matrix directly, avoiding a per-query fancy-index copy;
   - **masked path** — tombstones or a filter exist: `rows = flatnonzero(alive)` (or the rows satisfying `predicate(row)`), return `[]` if none, and score `store.vectors[rows]`. Filter predicates are evaluated in Python per row (linear in `n` / candidate rows).
2. Score every allowed row vectorised through `score_vectors`:
   - dot: `(vectors @ q)` cast to float64;
   - cosine: if `‖q‖ == 0` every score is `0.0` (early-out); otherwise divide `vectors @ q` by `row_norms * ‖q‖`, with zero denominators mapped to 0.0 and scores clamped to [-1, 1] to hide float32 overshoot. `VectorStore.row_norms()` caches float64 L2 norms keyed by row count (invalidated on appends), avoiding recomputing them every query;
   - euclidean: `√(Σ (vᵢ − q)²)` row-wise. When the optional native helper is enabled and inputs are contiguous float32, `vf_scan_l2` computes the same L2 distances in C; otherwise NumPy's diff + `einsum` path runs. Both produce the same rows and ordering (native float accumulation can move scores by floating-point noise; measured maximum 1.57e-6 in §9).
3. Keep the best `min(k, allowed_count)` rows with `np.argpartition` on the direction-correct key, sort them with `np.lexsort((part, key[part]))` (score then row index) for deterministic output, and map rows to ids. Ties therefore resolve to lower stored row index (insertion order), including after deletions/filters.

- **Time:** O(allowed_rows·d) scoring per query + O(n) predicate evaluation when a callable filter is used; O(n) average selection. **Space:** O(n·d) vectors, O(n) temporary scores (`masked path` also materialises allowed rows for scoring).
- This is the ground truth for Recall@K and latency speedup. It is vectorised through BLAS, so in pure Python it is a strong baseline; the optimization pass in `289e5b3` (cached norms, contiguous direct scan, optional native Euclidean) made cosine/dot ~2.2–4.9× and Euclidean ~1.8–2.1× faster vs the pre-change package (§9).

## 6. ANN indexes

Five ANN indexes are implemented from scratch over the shared `VectorStore`:

- **HNSW** (`HnswIndex`) — a hierarchical navigable small-world graph (Malkov & Yashunin, arXiv:1603.09320).
- **IVF-Flat** (`IvfFlatIndex`) — an inverted-file index whose cells come from a from-scratch k-means quantizer.
- **IVF-PQ** (`IvfPqIndex`) — IVF-Flat plus residual Product Quantization (`ProductQuantizer`) with ADC scoring and optional exact `rerank_k` rescoring.
- **LSH** (`LshIndex`) — random-hyperplane SimHash tables, Hamming-ball bucket probing and exact rescoring.
- **SQ** (`SqIndex`) — flat scalar quantization (`ScalarQuantizer`, 4-bit packed or 8-bit codes) with asymmetric ADC scoring.

An engine attaches one ANN index at a time (`build_index(index_type="hnsw" | "ivf" | "ivf_pq" | "lsh" | "sq")`); rebuilding with any type replaces the previous index. All indexes expose the same protocol: `build`, `insert_row`, `search`, `meta`, `memory_bytes`, and binary state serialisation. Every `search` takes the optional metadata `filter` and honours the store's alive mask; the [§3](#3-data-model-and-api-conventions) filter and `len` conventions apply uniformly. Incremental insertion appends rows in row order and updates the existing index without retraining/rebuilding (HNSW inserts a node, IVF appends to a cell, IVF-PQ encodes against existing codebooks, LSH hashes into buckets, SQ encodes against existing ranges). A rebuilt index replaces the old graph/lists/codes.

### 6.1 HNSW (`HnswIndex`)

An implementation of Malkov & Yashunin's HNSW (arXiv:1603.09320) with the standard layered structure.

#### Parameters

| Name | Default | Meaning |
| --- | --- | --- |
| `M` | 16 | target neighbours per node; layer 0 cap is `2M`, upper layers cap `M` |
| `ef_construction` | 200 | beam width while searching for a new node's neighbours |
| `ef_search` | 50 | default beam width for queries (`max(ef_search, k)` is used) |
| `seed` | 42 | RNG seed for reproducible level assignment and build |
| `heuristic` | True | Algorithm 4 diversity heuristic for the new node's neighbour selection |

#### Construction

- A node's top level is `floor(-ln(U) · 1/ln(M))` with `U ∈ (0, 1)` from a private `random.Random(seed)`. Node levels mean `M` controls the layer decay (`1/ln(M)`).
- The first node becomes the entry point. For each later node:
  1. Greedily descend the upper layers from the current entry point down to just above the node's level (ef = 1).
  2. For each layer from `min(level, max_level)` down to 0, run the layer search with `ef = ef_construction` to get candidates; choose up to `M` neighbours with the heuristic (accept a candidate if it is closer to the query than to every already-selected neighbour, fill remaining slots with skipped candidates).
  3. Add bidirectional links. Each neighbour's list is capped at `2M` (layer 0) or `M` (above) by keeping the closest links (sorted by internal distance; Python's stable sort breaks ties by insertion order).
  4. The closest candidate found on layer `l` becomes the entry for layer `l−1`.
- If the new node's level exceeds `max_level`, it becomes the new entry point (its layers above the old top have no links, as in the paper).
- Construction is deterministic for a fixed (vectors, parameters, seed): the reference test rebuilds twice and compares the whole graph metadata plus query results.
- **Incremental insertion** is supported: `VectorForge.add` / `add_batch` append rows and insert them into an existing graph in order, so a loaded/indexed database accepts new vectors without a rebuild.

#### Query

1. Greedily descend from `entry_point` through layers `max_level … 1`.
2. On layer 0 run best-first search with `ef = max(ef_search, k)` keeping:
   - a min-heap of candidates by distance,
   - a bounded max-heap of best results (worst result at the root),
   - a visited set.
   Stop when the closest candidate is farther than the current worst result and the result list is full.
3. Return the best `k` as `(id, score)` with scores converted to the metric's convention.

**Deletions and filters.** Deleted nodes remain in the graph and may be traversed as waypoints, but they are never returned. After the layer-0 search fills a beam of `ef` nodes, only alive rows passing the optional filter are selected. If fewer than `k` allowed nodes were found, the search layer is retried with a wider beam (`ef` grows to `min(n, max(ef + 1, 2·ef))`) until `k` allowed results are found, `ef >= n`, or the search returned fewer than `ef` nodes (exhausted). Thus fewer than `k` results occur only when fewer than `k` allowed rows exist. Filter predicates are evaluated on the search-layer result candidates; a callable may therefore be invoked more than once for a row across retries. HNSW tie order remains its own deterministic heap order.

**Vectorised expansion (optimisation).** `_greedy`, `_search_layer` and link pruning gather the unvisited neighbours of an expanded node and compute all their distances with one NumPy matvec (`_dist_to_nodes` / `_node_dists`) instead of one tiny `np.dot` call per neighbour. The neighbour-selection heuristic keeps the per-neighbour `_node_dist` with short-circuiting because most candidates are rejected by the first selected neighbour; batching there was measurably slower on clustered data. Ablation results are in §9.

#### Cosine optimisation

For `cosine`, rows are L2-normalised once into a growable float32 buffer (`_unit`), so both query and stored-node distances are `1 − dot(unit_a, unit_b)` without repeated norm/division. Zero rows stay zero and naturally produce distance 1.0. This buffer is included in the reported index memory. The unit buffer is extended lazily as rows are appended.

#### Complexity (d = dimension, M = degree cap, N = vectors)

- **Space:** graph O(N·M) links + vectors O(N·d) + (cosine) normalised copy O(N·d).
- **Build:** expected O(N · log N · ef_construction · M · d) float operations and heap work. Empirically ~8.5 s for 10k × 128 on an Apple M4 (see §9).
- **Query:** expected O(log N · M · d) for the greedy descent + O(ef_search · M · d) for layer-0 search; `ef_search` trades recall against latency directly.
- Distance evaluations call `np.dot` on 128-d float32 rows; heaps and graph traversal are Python.

#### Serialisation hooks

`HnswIndex.meta()` stores construction parameters, `entry_point`, `max_level`, and per-node levels; `write_edges()` writes adjacency (uint32 counts + uint32 row ids); `from_edges()` rebuilds and validates a graph against a store (and recomputes the normalised buffer for cosine). The RNG state is **not** saved: after loading, future incremental inserts use the seeded RNG from its initial state. Build results from the same starting data + seed are reproducible.

### 6.2 IVF-Flat (`IvfFlatIndex`)

An inverted-file index with flat (uncompressed) vectors and a from-scratch k-means coarse quantizer, following the standard IVF-Flat design. Vectors are partitioned into up to `nlist` Voronoi cells; a query scans only the rows in the `nprobe` nearest cells.

#### Parameters

| Name | Default | Meaning |
| --- | --- | --- |
| `nlist` | 64 | requested number of k-means clusters (effective clusters = `min(nlist, n)`) |
| `nprobe` | 8 | number of nearest cells scanned per query |
| `kmeans_iters` | 20 | maximum Lloyd iterations |
| `seed` | 42 | RNG seed for k-means++ initialisation (deterministic builds) |

#### Training (k-means from scratch)

- `_kmeanspp` seeds centroids with k-means++: the first centroid is a uniformly random point; every next centroid is sampled with probability proportional to its squared distance to the nearest chosen centroid (chosen points get zero weight). All stored vectors participate in training (no sampling), so training cost scales with N.
- Lloyd iterations: `_assign` computes squared L2 distances to every centroid with the BLAS expansion `‖x‖² − 2·x·c + ‖c‖²` (basic linear algebra only) and labels each row by argmin; `_update` computes per-cluster means by multiplying a dense one-hot indicator matrix by the vectors, and reseeds empty clusters to points farthest from their current centroid. Training stops early when labels stop changing or after `kmeans_iters`.
- The final assignment gives `labels` (row → cluster) and `_lists` (cluster → sorted row ids). Effective clusters are `min(nlist, n)`; fewer cells are used when n < nlist, and an empty store yields zero centroids.

#### Query

1. Validate the query and score it against all centroids with the store's metric (cosine/dot higher is better; Euclidean lower is better).
2. Rank all centroids best-first with the shared `select_top_k` helper.
3. Scan the allowed rows in the `nprobe` best cells: deleted rows and rows rejected by the filter are skipped and do not count toward `k`. If those cells contain fewer than `k` allowed candidates, probe further cells one at a time in rank order until at least `k` allowed candidates exist or every cell has been probed. Allowed candidate rows are concatenated and sorted so tie-breaking is deterministic.
4. Score the candidates with the exact metric (`score_vectors`) and return the `select_top_k` best with the store's score convention.

With `nprobe >= nlist` every allowed row is scanned and results (ids, scores and tie order) are identical to exact search over the alive/filter-allowed rows — tested for all three metrics, including deletion/filter cases. Fewer than `k` results occur only when fewer than `k` allowed rows exist.

#### Incremental insertion

`insert_row(row)` assigns the new row to the nearest existing centroid (same metric ordering) and appends it to that inverted list; centroids are not retrained until `build()` is called again. An index built over an empty store has no centroids; the first `insert_row` then trains on the rows present so far (tested). Build rebuilds `labels` and `_lists` from scratch.

#### Complexity (d = dimension, k = clusters ≤ nlist, N = vectors)

- **Space:** centroids O(k·d) + labels O(N) + inverted lists O(N) row ids. For N = 100,000, k = 64, d = 128: 0.03 MB + 0.4 MB + 0.8 MB ≈ 1.23 MB (vs 62 MB for HNSW, whose index bytes include the normalised copy of the vectors).
- **Build:** k-means++ seeding O(k·N·d); each Lloyd iteration O(N·k·d) for assignment plus O(k·N·d) for the means; total O(kmeans_iters·N·k·d). Measured: 0.35 s for 100,000 × 128 with 20 iterations.
- **Query:** O(k·d) to rank centroids + expected O((nprobe·N/k)·d) for scanning probed cells, plus selection. `nprobe` is the recall/latency knob; `nlist` trades coarse-quantizer precision against per-list scan size and memory.

#### Serialisation

`IvfFlatIndex.meta()` stores `{type: "ivf", nlist, clusters, nprobe, kmeans_iters, seed}`. `write_state` appends a `uint32` cluster count, `clusters × dim` float32 centroids, and `count` uint32 labels. `from_state` validates the metadata, cluster count (`0` for an empty store, otherwise `1 ≤ clusters ≤ min(nlist, n)`), centroid finiteness, full byte reads and label ranges, then rebuilds the inverted lists. RNG state is not saved (same caveat as HNSW).

### 6.3 IVF-PQ (`IvfPqIndex`) and Product Quantization (`ProductQuantizer`)

IVF-PQ combines the IVF coarse quantizer with Product Quantization of residuals (standard IVF-PQ with Asymmetric Distance Computation, ADC). It is the compressed, high-memory-saving option in VectorForge. Optional exact reranking (`rerank_k > 0`) rescores the top ADC candidates with the raw stored vectors to recover recall at a small latency cost.

#### Parameters

| Name | Default | Meaning |
| --- | --- | --- |
| `nlist` | 64 | coarse k-means cells (effective clusters = `min(nlist, n)`) |
| `nprobe` | 8 | coarse cells probed per query (extends to collect `max(k, rerank_k)` allowed candidates) |
| `n_subquantizers` (`M`) | 8 (benchmarks use 16) | number of PQ subspaces; **must divide `dim`** |
| `n_centroids` (`ksub`) | 256 | codebook centroids per subspace (≤ 65535; codes are `uint8` for ≤256 else `uint16`) |
| `kmeans_iters` | 20 | max Lloyd iterations for the coarse quantizer |
| `pq_kmeans_iters` | 10 | max Lloyd iterations per PQ subspace |
| `rerank_k` | 0 | if `> 0`, exactly rescore the top `max(k, rerank_k)` ADC candidates against stored raw rows; `0` = pure ADC |
| `seed` | 42 | seed for coarse k-means and subspace k-means (subspace `m` uses `seed + 7919*m`) |

#### Training and encoding

- **Effective space:** for `cosine` the stored rows are L2-normalised (zero rows stay zero) so inner products equal cosine similarity; for `dot`/`euclidean` the raw rows are used.
- **Coarse quantizer:** `ivf.kmeans` trains up to `min(nlist, n)` centroids on the effective rows and assigns each row a cell label. Rows are grouped into inverted lists.
- **Residual PQ:** residual `r_i = x_eff_i - centroid[label_i]`. `ProductQuantizer.train` splits the residual dimension into `M` contiguous subspaces of size `dim/M`; each subspace trains its own k-means++/Lloyd codebook with up to `min(n_centroids, n)` centroids (padded with the last trained centroid if fewer are needed; padded entries are never selected by argmin). `encode` assigns each residual subspace a code (argmin squared L2); codes are stored as `(n, M)` `uint8` or `uint16` arrays.
- **ADC scoring:** `lookup_tables(query_sub, mode)` builds an `(M, n_centroids)` table of squared-L2 distances (`"l2"`) or dot products (`"dot"`) between query subspaces and codebook entries; `apply_tables` sums the table entries selected by a row's codes. `reconstruct(codes)` decodes a code back to an approximate residual. All PQ operations are written here over NumPy matrix products; no quantization library is used.
- **Empty/small inputs:** an empty store yields an untrained PQ and no centroids; the first incremental insert then trains on the rows present. `n_centroids` may exceed the number of rows without error.

#### Query

1. Validate the query; for `cosine` normalise it (zero query flagged).
2. Rank coarse centroids by squared L2 distance between the effective query and centroids (consistent with k-means assignment). Start with the nearest `min(nprobe, clusters)` cells and probe further cells one at a time until `max(k, rerank_k)` allowed candidates have been collected or every cell is probed.
3. Collect allowed rows from probed cells: deleted rows and rows rejected by the filter are skipped, never scored and never counted toward `max(k, rerank_k)`. Candidate rows are sorted so tie order is deterministic.
4. For each probed cell `l`, score candidate codes by ADC:
   - `euclidean`: query residual `q_eff - centroid[l]` with `"l2"` tables → `sqrt(max(0, sum))` returned as the L2 score;
   - `dot`: `dot(q_eff, centroid[l]) + apply_tables(dot tables for q_eff, codes)`;
   - `cosine`: same form as dot in the unit-vector space, clamped to [-1, 1]; a zero query scores every candidate 0.0, and stored zero rows score 0.0.
5. If `rerank_k == 0`: return Top-K by ADC in the metric's direction with deterministic row-order tie-breaking. If `rerank_k > 0`: take the best `needed = max(k, rerank_k)` candidates (or all collected if fewer) by ADC, rescore them exactly with `score_vectors` against the raw stored rows using the store metric (including cosine zero-vector rules), and return the best `k` exact scores, ties by ascending row index.

Fewer than `k` results are returned only when fewer than `k` allowed rows exist (the probe loop exhausts all cells). Reranking can only recover candidates that entered the ADC shortlist from probed cells; it does not create new candidates, so recall is bounded by shortlist/probe coverage as well as code error. `rerank_k` is an IVF-PQ property persisted with the index; a per-query override is available through `VectorForge.search`/`search_ann` and `search_batch` (`rerank_k=...`), while the CLI sets the stored value with `build --rerank-k` (CLI search commands have no per-query rerank flag).

#### Incremental insertion

`insert_row(row)` computes the effective vector, finds the nearest existing coarse centroid by squared L2, encodes its residual with the trained PQ, appends the label/code and adds the row id to the cell's list. Centroids/codebooks are not retrained until `build()` is called again; an index built empty trains on the first rows when they arrive. Deleted rows keep their label/codes/list entry so row ids remain stable; reranking reads their raw vectors only if they were allowed (never for deleted/filtered rows).

#### Complexity (d = dimension, M = n_subquantizers, K = n_centroids, k = coarse clusters, N = vectors)

- **Space:** coarse centroids O(k·d) + labels O(N) + inverted-list row ids O(N) + codes O(N·M·itemsize) + codebooks O(M·K·(d/M)) = O(K·d). For N=100k, d=128, M=16, K=256: codes 1.6 MB, codebooks 131 KB, coarse centroids 32 KB, labels 0.4 MB, lists 0.8 MB → index 3.06 MB (vs 1.23 MB IVF-Flat, ~62 MB HNSW). Raw float32 vectors remain in the store (51.2 MB at 100k) for exact search.
- **Build:** coarse k-means O(kmeans_iters·N·k·d) + PQ training O(pq_kmeans_iters·N·K·d) + encoding O(N·K·d) (matrix products). Measured 11 s at 100k × 128 with `M=16, K=256`.
- **Query:** O(k·d) centroid ranking + per-probe table construction O(K·d) (L2 tables per cell for Euclidean; dot tables once) + O(nprobe·(N/k)·M) code lookups/ADC, plus selection and, when `rerank_k > 0`, O(S·d) exact scoring of the `S = min(max(k, rerank_k), allowed candidates)` shortlist. `rerank_k` does not change build time or index memory; it trades query latency for exact scores/recall, and raw stored vectors stay in the store for rescoring.
- **Compression:** `M` bytes/vector for `uint8` codes (e.g. 16 B vs 512 B raw 128-d float32 = 32×) or `2M` for `uint16`.

#### Serialisation

`IvfPqIndex.meta()` stores `{type: "ivf_pq", nlist, clusters, nprobe, n_subquantizers, n_centroids, kmeans_iters, pq_kmeans_iters, rerank_k, seed, code_dtype}`. `rerank_k` was added without a file-version bump: old `.vf` v3/v4 files without it load with `rerank_k = 0` (pure ADC). `write_state` appends a `uint32` cluster count, coarse centroids, uint32 labels, the `(count, M)` codes, and (if non-empty) the PQ codebooks. `from_state` validates metadata (including non-negative integer `rerank_k`), cluster count, centroid finiteness, label ranges, code ranges (`< n_centroids`), code dtype and codebook finiteness, then rebuilds the inverted lists (and the cosine zero-row mask from the store). Empty IVF-PQ files skip the codebook bytes. RNG state is not saved; same caveat as HNSW/IVF-Flat.

### 6.4 LSH (`LshIndex`)

`LshIndex` is a from-scratch random-hyperplane LSH/SimHash index. Each of `n_tables` independent hash tables maps a SimHash bucket key to the row ids that land in it. A query collects candidates from its own bucket and buckets within Hamming distance `probe` in every table, then **rescores those candidates with the exact store metric** — hashing only decides which rows are examined, never the returned score.

#### Parameters

| Name | Default | Meaning |
| --- | ---: | --- |
| `n_tables` | 8 | number of independent hash tables (≥ 1) |
| `hash_bits` | 8 | sign bits / random hyperplanes per table (1–64) |
| `probe` | 1 | Hamming radius of buckets probed per table (≥ 0); `>= hash_bits` probes the whole table |
| `seed` | 42 | deterministic seed for hyperplanes (integer) |

#### Hashing and metric embeddings

- Each table has `hash_bits` independent Gaussian hyperplanes drawn from a private deterministic RNG (`numpy.random.default_rng(seed)`); a row's signature bit is 1 when its dot product with the hyperplane is ≥ 0, packed into one `uint64` per table per row. Buckets are keyed by that integer.
- **Cosine** hashes the L2-normalised row and query (zero vectors stay zero).
- **Dot** uses `embed(x) = [x, sqrt(M² − ‖x‖²)]` where `M²` is the largest `‖x‖²` among indexed rows, and `embed(q) = [q, 0]`; then `cos(embed(x), embed(q)) = dot(x, q) / (M·‖q‖)`, so cosine ordering on the embeddings matches dot ordering for a fixed non-zero query.
- **Euclidean** uses `embed(x) = [x, ‖x‖², sqrt(M² − ‖x‖² − ‖x‖⁴)]` with `M²` the largest `‖x‖² + ‖x‖⁴` over indexed rows, and `embed(q) = [2q, −1, 0]`; the cosine of embeddings is an exact monotone function of `‖q‖² − ‖x − q‖²`, so nearest-neighbour ranking (smallest L2) is preserved.

The embeddings are **only hashed**; candidates are always rescored on raw stored vectors with the exact metric. The reductions for dot/Euclidean are exact in ranking but compress angles (most pairs end up near 90°), so their buckets are less selective and recall is lower at equal parameters — a documented limitation; cosine is the native SimHash case. Hyperplane dimension is `dim` for cosine, `dim+1` for dot and `dim+2` for Euclidean.

#### Build, insertion and query

- `build()` hashes all stored rows into `codes` and rebuilds the bucket tables. `insert_row(row)` must arrive in row order; it hashes the new row into every table and appends it to the corresponding buckets. For dot/Euclidean, if the new row raises the norm cap `M²`, every row is re-embedded/re-hashed against the same hyperplanes and the tables are rebuilt; hyperplanes depend only on `(seed, n_tables, hash_bits, embedding_dim)`. An empty store builds empty tables; the first inserts proceed incrementally.
- Query validates `k`, the vector and filter (and optional `probe` override ≥ 0 in `search`). A zero query, `probe >= hash_bits`, a Hamming-ball larger than the store (`Σ_{i=0..probe} C(hash_bits, i) >= n`), no collected candidates, or fewer than `k` allowed collected candidates falls back to an exact scan over the allowed rows. Otherwise it probes buckets `base_key XOR mask` for every mask of Hamming weight 0..`probe` in every table, unions the allowed candidates (alive mask + optional filter), rescores them exactly with `score_vectors`, and returns the `select_top_k` best (ties by ascending row index).
- The exact fallbacks preserve cosine/Euclidean/dot zero-vector and zero-query conventions: a zero cosine query scores every alive/allowed row `0.0`, and cosine zero stored rows score `0.0`. Fewer than `k` results only occur when fewer than `k` allowed rows exist. `# ponytail:` the probe ball enumerates combinatorially many buckets; when that exceeds a linear scan the query falls back to exact, which bounds worst-case work at the cost of skipping the index.

#### Complexity, memory and persistence

- **Space:** per-row signatures `8·n_tables` bytes plus bucket row-id membership `8` bytes per row per table (the packed `memory_bytes()` counts hyperplanes + codes + bucket row ids; Python dict overhead is excluded). Hyperplanes are `n_tables · hash_bits · embedding_dim · 8` bytes.
- **Build/insert:** hashing is `O(n_tables · hash_bits · embedding_dim)` arithmetic per row (matrix products), plus O(rows) bucket inserts; a dot/Euclidean norm-cap increase rehashes all rows. **Query:** probing visits at most `n_tables · Σ_{i=0..probe} C(hash_bits, i)` buckets and exact-rescores the collected allowed candidates `O(C·d)`; fallback is a full exact scan over allowed rows. **Recall** depends on bucket collisions/data; see §9 for committed LSH rows.
- `LshIndex.meta()` returns `{type: "lsh", n_tables, hash_bits, probe, seed, stored, buckets, memory_bytes}`. The `.vf` state writes `n_tables × hash_bits × embedding_dim` float64 hyperplanes followed by `count × n_tables` uint64 signatures. `from_state` validates metadata integers, row-count and bucket-count consistency when present, reads and checks finite hyperplanes, validates signature range (`< 2^hash_bits` when `hash_bits < 64` for non-empty), recomputes the norm cap from the store and rebuilds the bucket tables. `seed` determines the hyperplanes, so no RNG state is needed. Corrupt metadata/truncated state raises `ValueError`; old v4 files without the optional `lsh` key simply load with no LSH index.

### 6.5 Scalar quantization (`SqIndex`, `ScalarQuantizer`)

`ScalarQuantizer` is a from-scratch per-dimension affine quantizer; `SqIndex` is a flat index that stores only packed codes and per-dimension codebooks (float64 `lo`/`step`), scoring queries asymmetrically (ADC) while the query stays uncompressed. It is an educational/compression tool, not a pruning index — every allowed row is scored.

#### Parameters and quantizer

| Name | Default | Meaning |
| --- | ---: | --- |
| `bits` | 8 | code width: 4 (two codes packed per byte) or 8 (one uint8 per dimension) |

`fit(vectors)` sets per dimension `lo[d] = min x[d]`, `hi[d] = max x[d]`, `step[d] = (hi[d] − lo[d]) / (2^bits − 1)` (0 for a constant dimension), and `levels = 2^bits`. `encode` maps each coordinate to `clip(floor((x − lo)/step + 0.5), 0, 2^bits − 1)` (a zero-step dimension encodes as 0; out-of-range values clip to the end codes); `reconstruct` returns `lo + code·step`. For 4-bit codes, the even dimension is the low nibble and the odd dimension the high nibble; `packed_width = ceil(dim/2)` (an odd last dimension leaves its high nibble zero). For 8-bit, `packed_width = dim`. `level_values()` returns the `(dim, levels)` reconstructed values used by the ADC table. `ScalarQuantizer` is also usable standalone (`fit`, `encode`, `reconstruct`, `pack_codes`, `unpack_codes`, `level_values`, `codebook_bytes`, `meta`), with shape/finiteness/dtype/range validation and a deterministic result (no RNG).

#### Build, insertion and query

- `SqIndex.build()` fits the quantizer on all current rows and encodes them; an empty store leaves the quantizer unfitted and codes empty. `insert_row(row)` in row order encodes a new row against the existing ranges; if the index was built empty, the first insert fits the quantizer on the rows then present. Ranges are retrained only by `build()`. Deleted rows stay encoded and are skipped by the allowed-row mask. `_norm2` holds `‖reconstructed_row‖²` for cosine; the zero-row mask is computed from the raw store rows before quantization.
- Query: `k`, query and filter are validated; `k == 0`, an empty store/codes or an unfitted quantizer returns `[]`. Determine allowed rows (`flatnonzero(alive)` or predicate rows). Build the per-query ADC table once:
  - cosine / dot: `table[d, c] = q[d] · (lo[d] + c·step[d])`; gathered entries selected by each row's codes are summed into an approximate dot product. `dot` returns the sum; `cosine` divides by `‖q‖ · sqrt(_norm2[row])` (reconstructed-row norm) and clips to [-1, 1]. A zero query scores every allowed row `0.0`; stored zero rows (detected from raw rows) score `0.0` against any query.
  - Euclidean: `table[d, c] = (q[d] − (lo[d] + c·step[d]))²`; rows sum the table entries selected by their codes, and `sqrt(max(0, sum))` is returned as the approximate L2 score.
  - The gather uses `vf_gather_sum_f64_packed4` (4-bit) or `vf_gather_sum_f64_u8` (8-bit) when the optional native helper is enabled, otherwise a NumPy advanced-index gather; both paths produce the same top-k ids/order and equal scores to floating-point tolerance (tests cover both). Ties break by ascending row index. Scores are approximate reconstructions, not exact raw-vector scores; fewer than `k` results only when fewer than `k` allowed rows exist (flat scan of all allowed rows).

#### Complexity and persistence

- **Space:** codes `N · ceil(d/2)` bytes for 4-bit or `N · d` bytes for 8-bit, plus codebook `2 · d · 8` bytes (`lo`/`step` float64), `8·N` bytes for `_norm2` (cosine), and `N` bytes for the zero-row mask (cosine). Raw float32 vectors remain in `VectorStore` (needed for exact search and cosine zero detection), so total engine memory still includes `4·N·d` bytes; the index alone is much smaller (e.g. 64 B/vector at 4-bit, 128 B at 8-bit for 128-d vs 512 B raw).
- **Build:** O(N·d) fit/encode plus O(d·2^bits) table/codebook work. **Query:** O(A·d) table gathers/scoring for A allowed rows (no early pruning) plus O(d·2^bits) table construction; incremental insertion O(d) per row. Per-dimension codes can clip values outside the fitted range; 4-bit loses more accuracy than 8-bit (see §9 evidence).
- `SqIndex.meta()` returns `{type: "sq", dim, bits, levels, packed, fitted, stored, codes_shape, codes_bytes, codebook_bytes, memory_bytes}`. The `.vf` state writes (only if fitted) `dim` float64 `lo` then `dim` float64 `step`, then `count × packed_width` uint8 codes. `from_state` validates `bits` (4/8), `packed` matches `bits == 4`, `levels == 2^bits`, boolean `fitted`, stored count/codes shape consistency, fitted codebook finiteness and non-negative steps, rejects rows with an unfitted quantizer, reads codes and validates their unpacked ranges, then recomputes `_norm2` and the zero-row mask from the store. Corrupt/truncated state raises `ValueError`; old v4 files without the optional `sq` key load with no SQ index.

## 7. Persistence (single `.vf` file)

`VectorForge.save(path)` writes atomically (a temporary file in the same directory, then `os.replace`; the temporary is removed on failure) and `VectorForge.load(path)` returns a fully reconstructed engine. All integers/floats are little-endian. The current format is **version 4** and still loads versions 1 (HNSW-only), 2 (HNSW/IVF), and 3 (adds IVF-PQ); version-4 files written before LSH/SQ existed (no `lsh`/`sq` header keys) also load.

1. Magic `VFORGE1\n` (9 bytes).
2. `uint64` header length (bounded by `MAX_HEADER_BYTES = 1 GiB` on load).
3. UTF-8 JSON header:
   ```json
   {"format": "vectorforge", "version": 4, "dim": 128, "metric": "cosine",
    "count": 10000, "ids": ["v0", "..."],
    "metadata": [{"color": "red"}, {}, "..."],
    "alive": [true, false, "..."],
    "hnsw": null | {"M":16, "ef_construction":200, "ef_search":50, "seed":42,
                    "heuristic":true, "entry_point":123, "max_level":3,
                    "levels":[...]},
    "ivf":  null | {"type":"ivf","nlist":64,"clusters":64,"nprobe":8,
                    "kmeans_iters":20,"seed":7},
    "ivf_pq": null | {"type":"ivf_pq","nlist":64,"clusters":64,"nprobe":8,
                    "n_subquantizers":16,"n_centroids":256,"kmeans_iters":20,
                    "pq_kmeans_iters":10,"rerank_k":200,"seed":7,"code_dtype":"uint8"},
    "lsh": null | {"type":"lsh","n_tables":8,"hash_bits":8,"probe":1,"seed":42,
                   "stored":10000,"buckets":1234,"memory_bytes":...},
    "sq":  null | {"type":"sq","dim":128,"bits":4,"levels":16,"packed":true,
                   "fitted":true,"stored":10000,"codes_shape":[10000,64],
                   "codes_bytes":...,"codebook_bytes":...,"memory_bytes":...}}
   ```
   `metadata` (one JSON object per row) and `alive` (one boolean per row) are required for version 4 and omitted by older versions; at most one index metadata object among `hnsw`, `ivf`, `ivf_pq`, `lsh`, `sq` may be non-null.
4. `count × dim` little-endian float32 vectors.
5. Index state, at most one of the five (more than one non-null is rejected on load):
   - `"hnsw"` present: for each node in row order, for each layer `0..levels[node]`, a `uint32` neighbour count followed by that many `uint32` neighbour row ids.
   - `"ivf"` present: a `uint32` cluster count, `clusters × dim` float32 centroids, then `count` `uint32` row → cluster labels.
   - `"ivf_pq"` present: a `uint32` cluster count, `clusters × dim` float32 coarse centroids, `count` `uint32` labels, `count × n_subquantizers` codes (`uint8` when `code_dtype` is `"uint8"`/≤256 centroids, else `uint16`), then (only if non-empty) `n_subquantizers × n_centroids × sub_dim` float32 PQ codebooks.
   - `"lsh"` present: `n_tables × hash_bits × hyperplane_dim` float64 hyperplanes (`hyperplane_dim = dim` for cosine, `dim + 1` for dot, `dim + 2` for Euclidean), then `count × n_tables` uint64 signatures.
   - `"sq"` present: if the quantizer is fitted, `dim` float64 `lo` then `dim` float64 `step`; then always `count × packed_width` uint8 codes (`packed_width = ceil(dim/2)` for 4-bit packed nibbles, `dim` for 8-bit).

**Backward compatibility.** Version-1/2/3 files carry no `metadata` or `alive`: every loaded row gets metadata `{}` and `alive = true`. Version-3/4 IVF-PQ files without `rerank_k` default to `rerank_k = 0` (pure ADC). Version-4 files without `lsh`/`sq` keys load with those index slots `None`. A `.vf` file written by an older version of the code therefore loads without a migration step. A version-4 header that omits `metadata` or `alive` is rejected as corrupt.

**Load-time validation.** The loader checks magic, header length/shape/size, `format == "vectorforge"`, version ∈ {1, 2, 3, 4}, metric, `dim > 0`, `count ≥ 0`, `len(ids) == count`, unique non-empty ids, finite vectors, full byte reads, metadata (list of `count` JSON objects with string keys), alive flags (list of `count` booleans; booleans only), and at most one index present. HNSW checks: level list length/range, entry-point existence and `levels[entry_point] == max_level`, neighbour-count bound (`≤ 2M`), neighbour ids in range, no self-links, no duplicates within a neighbour list. IVF checks: metadata fields, cluster count (`0` when empty, otherwise `1 ≤ clusters ≤ min(nlist, n)`), cluster-count consistency with the metadata, centroid finiteness and label ranges. IVF-PQ adds metadata fields, `rerank_k ≥ 0`, cluster consistency, centroid/codebook finiteness/shape, code dtype and code ranges (`< n_centroids`). LSH checks integer metadata, stored row count (`stored`) and bucket count (`buckets`) consistency when present, finite hyperplanes of shape `(n_tables, hash_bits, hyperplane_dim)`, and signature range (`< 2^hash_bits` when `hash_bits < 64` and `count > 0`). SQ checks `bits ∈ {4, 8}`, `packed` matching `bits == 4`, `levels == 2^bits`, the boolean `fitted` flag, `stored`/`codes_shape` consistency, finite `lo` and non-negative finite `step`, rejects rows with an unfitted quantizer, and validates unpacked code ranges. Corrupt, truncated or foreign files raise `ValueError`. On load the derived state is rebuilt from validated data: HNSW's cosine unit buffer, IVF/IVF-PQ inverted lists, IVF-PQ cosine zero-row mask, LSH's norm cap + bucket tables, SQ's `_norm2` + zero-row mask, and `VectorStore`'s id→row map and row-norm cache. RNG state is not saved (HNSW/LSH built state is reproducible from the seed and parameters; future incremental insertion after load follows the seeded generator, which is not identical to continuing an unsaved process for HNSW).

**Standalone store.** `VectorStore.save/load` use the analogous format with magic `VFSTORE1\n`, a `uint64` JSON header length, header `{version: 2, dim, metric, count, ids, metadata, alive}` and `count × dim` float32 vectors; version-1 `.vfstore` files load with `{}` metadata and all rows alive. Neither `.vf` nor `.vfstore` has a checksum yet (see §11).

## 8. Interfaces

### Library

```python
from vectorforge import VectorForge, ScalarQuantizer, ProductQuantizer

engine = VectorForge(dim=3, metric="cosine", M=16, ef_construction=200, ef_search=50, seed=42)
engine.add("a", [1, 0, 0], metadata={"color": "red"})
engine.add_batch([("b", [0, 1, 0]), ("c", [1, 1, 0], {"color": "blue"})])  # (id, vec[, meta])
engine.metadata_of("a")                      # {"color": "red"} (copy; also works for deleted ids)
engine.delete("b")                           # True; repeat -> False; unknown id -> KeyError
len(engine), engine.active_count, engine.deleted_count   # rows incl. tombstones, alive, deleted

engine.search_exact([1, 0, 0], k=2)          # [("a", 1.0), ("c", 0.707...)]
engine.search_exact([1, 0, 0], k=2, filter={"color": "red"})
engine.search_exact([1, 0, 0], k=2, filter=lambda meta, vid: meta.get("color") == "red")
engine.search([1, 0, 0], k=2, mode="auto")   # ANN if built, else exact

engine.build_index()                         # HNSW (default), replaces any previous index
engine.build_index("ivf", nlist=64, nprobe=8, kmeans_iters=20)
engine.build_index("ivf_pq", nlist=64, nprobe=8, n_subquantizers=1, n_centroids=256)
engine.build_index("ivf_pq", rerank_k=200)   # exact rescore of top max(k, rerank_k) ADC candidates
engine.search_ann([1, 0, 0], k=2, nprobe=4, rerank_k=50, filter={"color": "red"})
engine.search_ann([1, 0, 0], k=2, filter=lambda meta, vid: meta.get("color") == "red")
engine.build_index("lsh", n_tables=8, hash_bits=8, probe=1, seed=42)
engine.search_ann([1, 0, 0], k=2, probe=2)   # per-query Hamming radius override
engine.build_index("sq", bits=4)             # 4-bit packed or 8-bit codes (default 8)
engine.search_ann([1, 0, 0], k=2)

batch = engine.search_batch(               # order preserved; equals serial search
    [[1, 0, 0], [0, 1, 0]], k=2, mode="auto", workers=4, filter=None,
)
engine.save("db.vf")                         # atomic .vf v4
loaded = VectorForge.load("db.vf")           # metadata, alive flags, index type/state/params (incl. rerank_k)
```

`build_index(index_type=...)` accepts `"hnsw"`, `"ivf"`, `"ivf_pq"`, `"lsh"` or `"sq"`; rebuilding any type replaces the previous index. Index-specific keyword arguments are rejected for mismatched types (`rerank_k` only IVF-PQ, `n_tables`/`hash_bits`/`probe` only LSH, `bits` only SQ) with `ValueError`. Defaults: HNSW `M=16, ef_construction=200, ef_search=50, seed=42`; IVF `nlist=64, nprobe=8, kmeans_iters=20`; IVF-PQ `nlist=64, nprobe=8, n_subquantizers=8, n_centroids=256, kmeans_iters=20, pq_kmeans_iters=10, rerank_k=0` (benchmarks use `n_subquantizers=16`); LSH `n_tables=8, hash_bits=8, probe=1, seed=42`; SQ `bits=8`.

`search(query, k, mode="auto"|"exact"|"ann", ef_search=None, nprobe=None, rerank_k=None, probe=None, filter=None)` (and `search_exact` / `search_ann` wrappers) validates `k`, the query and the filter; `mode="ann"` without an index raises `RuntimeError`, and an override for another index type raises `ValueError`. `filter` is `None`, a metadata subset dict or `callable(metadata, id) -> bool` per §3. `search_batch(queries, k=10, mode="auto", workers=None, ...same overrides/filter...)` validates `workers` as `None` or a non-boolean integer ≥ 1 (so `workers=1` runs serially in the calling thread, `workers >= 2` uses a fresh `ThreadPoolExecutor` per call), returns `[]` for empty `queries`, preserves query order, and returns the same results as calling `search` serially (the batch API prewarms lazy index caches before worker threads start). Searches are read-only; engine mutations (`add`, `add_batch`, `delete`, `build_index`, `save`) must not run concurrently with a batch, and a callable `filter` runs on worker threads so it must be thread-safe. `ScalarQuantizer` and `ProductQuantizer` are exported for direct use; `info()` reports counts/alive/deleted, dim, metric, `has_index`, and the active index metadata.

### CLI (`python -m vectorforge …` or console script `vectorforge`)

```
create       db.vf --dim 128 --metric cosine [--M 16 --ef-construction 200 --ef-search 50 --seed 42]
add          db.vf --id a --vector "[1, 2, 3]" [--metadata '{"color": "red"}']
delete       db.vf (ID | --id ID)
add-batch    db.vf --vectors data.npy --ids ids.txt
build        db.vf [--type hnsw|ivf|ivf_pq|lsh|sq] [--M 16 --ef-construction 200 --ef-search 50 --seed 42]
             [--nlist 64 --nprobe 8 --kmeans-iters 20]
             [--n-subquantizers 8 --n-centroids 256 --pq-kmeans-iters 10 --rerank-k 0]
             [--n-tables 8 --hash-bits 8 --probe 1] [--bits 4|8]
search       db.vf --vector "[1, 2, 3]" [-k 10] [--mode auto|exact|ann]
             [--ef-search N] [--nprobe N] [--probe N] [--filter '{"color": "red"}']
search-batch db.vf --queries '[[1, 2, 3], [0, 1, 0]]' [-k 10] [--mode auto|exact|ann] [--workers N]
             [--ef-search N] [--nprobe N] [--probe N] [--filter '{"color": "red"}']
info         db.vf
```

Output is JSON (one object per invocation); errors go to stderr with exit code 1. `create` refuses to overwrite an existing file. `add --metadata` accepts a JSON object (validated); `add-batch` has no metadata argument (rows default to `{}`). `delete` accepts the id positionally or via `--id` (not both; unknown id → error, repeat → `"already_deleted": true`). Adding to an indexed database updates the active index incrementally (HNSW graph, IVF lists, IVF-PQ codes, LSH signatures or SQ codes) and persists it. Search overrides for the wrong index type are rejected with an explanatory error (`--ef-search` only HNSW, `--nprobe` only IVF/IVF-PQ, `--probe` only LSH); `build_index` rejects `rerank_k` unless IVF-PQ, `n_tables`/`hash_bits`/`probe` unless LSH, and `bits` unless SQ (the CLI exposes these as `build --rerank-k`, `--n-tables`/`--hash-bits`/`--probe` and `--bits`; parameters not owned by the chosen index type are otherwise ignored by `build`). `search-batch` `--queries` is a JSON list of vectors; `--workers` is optional (omitted/1 serial, ≥2 thread pool) and there is no per-query rerank flag on the CLI. For IVF-PQ, `dim` must be divisible by `n_subquantizers`. The optional C helper is built separately with `python3 -m vectorforge._native_build [--force]` (never required; `VECTORFORGE_DISABLE_NATIVE=1` or missing library forces fallback; `VECTORFORGE_NATIVE_LIB` selects an explicit library).

## 9. Benchmarks

Benchmark harnesses: `bench/benchmark.py` (HNSW), `bench/ivf_benchmark.py` (IVF-Flat), `bench/ivfpq_benchmark.py` (IVF-PQ / PQ + rerank sweep), `bench/parallel_benchmark.py` (threaded batch search), `bench/optimization_benchmark.py` (legacy vs fallback vs native ablation) and `bench/scale_1m_benchmark.py` (1M-vector scale); the earlier HNSW batched-distance ablation lives in `bench/ablation/`. Raw outputs (JSON/CSV), plots and environment files are committed under `bench/results/` and `bench/results_1m/`. Everything is synthetic and seeded, so the runs are reproducible offline.

### Protocol

- **Data:** two distributions, `d = 128`, cosine metric, `K = 10`, 100 held-out queries per dataset drawn from the same distribution (5 unmeasured warm-up queries for both search modes):
  - `clustered`: 64 random Gaussian centers, points = center + 0.15·N(0, I). Represents structured embedding-like data (easy for graph indexes).
  - `gaussian`: i.i.d. N(0, I). Harder: distances concentrate in high dimension.
- **Seeds:** data seed 42, HNSW seed 7.
- **Main config:** `M=16`, `ef_construction=200`, `ef_search=100`.
- **Scale:** N ∈ {1,000, 10,000, 100,000}.
- **Sweeps:** `ef_search` ∈ {10, 20, 40, 80, 160, 320} at N=10,000 for both datasets; `M` ∈ {4, 8, 16, 32} and `ef_construction` ∈ {50, 100, 200, 400} on `gaussian` at N=10,000 with `ef_search=100`.
- **Metrics:**
  - `Recall@K = mean over queries of |Exact Top-K ∩ ANN Top-K| / K` (K = 10).
  - `exact_ms` / `ann_ms` = wall-clock query loop time / number of queries (ms). Both modes searched the same queries on the same machine in the same process.
  - `speedup = exact_ms / ann_ms` (>1 means ANN is faster).
  - `build_s` = HNSW graph construction time only (excludes data generation and vector insertion).
  - **Memory** = packed logical footprint: stored vectors `n·d·4` + HNSW adjacency (`4 + 4·degree` bytes per node-layer list) + for cosine the normalised copy `n·d·4`. Python object overhead (lists, dicts, heaps) is excluded; see `memory_report` / `HnswIndex.memory_bytes()`.
- **Hardware/runtime:** see `bench/results/environment.json` (recorded by the run) and the summary below.
- **Later benchmarks** use the same datasets/seeds/protocol unless their section says otherwise: rerank sweep (10k, `rerank_k` values), parallel batch (workers 1/2/4/8, repeats of full batch wall time), optimization ablation (10k/100k, legacy `072abd2`, fallback, native; 3 repeats, identity assertions) and the 1M scale run (1,000,000 vectors, single untuned pass, `bench/results_1m/environment.json`). Environment/protocol details are in each results directory's JSON files.

### Results

Run on Apple M4 (10 cores), macOS 27.4 arm64, Python 3.14.7, NumPy 2.5.2 (see `bench/results/environment.json`; timestamp 2026-12-21T16:32:22Z). Raw outputs: `bench/results/scale.{json,csv}`, `sweep_ef.{json,csv}`, `sweep_M.{json,csv}`, `sweep_ef_construction.{json,csv}` and the three plots.

> **Pre-optimization baseline timing note.** The HNSW, IVF-Flat and IVF-PQ baseline tables and the earlier HNSW batched-distance ablation below predate the optimization pass in commit `289e5b3`. Recall and memory values are unaffected, but their exact/ANN latency and speedup columns are legacy baseline values. HNSW was left unchanged by `289e5b3`; exact search, IVF-Flat, IVF-PQ and SQ timings improved (see the Optimization ablation and Current cross-algorithm perspective sections below). LSH/SQ evidence comes from the optimization benchmark.

#### Main scale run (`M=16`, `ef_construction=200`, `ef_search=100`, cosine, 128-d, K=10)

| Dataset | N | Build (s) | Exact (ms/q) | HNSW (ms/q) | Speedup | Recall@10 | Index (MB) | Total (MB) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| clustered | 1,000 | 0.717 | 0.058 | 0.370 | 0.16× | 1.000 | 0.62 | 1.14 |
| clustered | 10,000 | 8.860 | 0.403 | 0.292 | 1.38× | 1.000 | 6.21 | 11.33 |
| clustered | 100,000 | 112.216 | 5.192 | 0.735 | 7.06× | 0.932 | 61.97 | 113.17 |
| gaussian | 1,000 | 0.586 | 0.056 | 0.486 | 0.12× | 0.998 | 0.63 | 1.14 |
| gaussian | 10,000 | 13.388 | 0.401 | 0.970 | 0.41× | 0.771 | 6.24 | 11.36 |
| gaussian | 100,000 | 209.295 | 6.718 | 1.480 | 4.54× | 0.309 | 62.17 | 113.37 |

Memory breakdown at 100k: vectors = 51.2 MB (100,000 × 128 × 4). Index = 61.97 MB (clustered) / 62.17 MB (gaussian), of which 51.2 MB is the cosine normalised-vector buffer and 10.77 / 10.97 MB is packed adjacency (`4 + 4·degree` per node-layer list). Total 113.2–113.4 MB. Excludes Python list/dict/heap overhead, so real RSS is higher.

#### `ef_search` sweep (N=10,000, `M=16`, `ef_construction=200`)

| `ef_search` | clustered recall | clustered ms | clustered speedup | gaussian recall | gaussian ms | gaussian speedup |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 10 | 0.955 | 0.094 | 4.23× | 0.215 | 0.142 | 2.84× |
| 20 | 0.994 | 0.120 | 3.30× | 0.351 | 0.209 | 1.92× |
| 40 | 0.999 | 0.171 | 2.32× | 0.505 | 0.374 | 1.07× |
| 80 | 1.000 | 0.242 | 1.64× | 0.697 | 0.664 | 0.61× |
| 160 | 1.000 | 0.399 | 1.00× | 0.886 | 1.182 | 0.34× |
| 320 | 1.000 | 0.806 | 0.49× | 0.973 | 2.497 | 0.16× |

(Sweep builds took 11.05 s clustered / 13.71 s gaussian in these separate runs; scale-run builds of the same configuration took 8.86 s / 13.39 s — build time varies with machine state.)

#### `M` sweep (gaussian, N=10,000, `ef_construction=200`, `ef_search=100`)

| M | Build (s) | Recall@10 | HNSW (ms) | Speedup | Index (MB) | Total (MB) |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 4 | 9.91 | 0.239 | 0.499 | 0.80× | 5.47 | 10.59 |
| 8 | 10.62 | 0.499 | 0.614 | 0.66× | 5.72 | 10.84 |
| 16 | 12.33 | 0.771 | 0.729 | 0.54× | 6.24 | 11.36 |
| 32 | 18.30 | 0.938 | 1.146 | 0.34× | 7.28 | 12.40 |

#### `ef_construction` sweep (gaussian, N=10,000, `M=16`, `ef_search=100`)

| `ef_construction` | Build (s) | Recall@10 |
| ---: | ---: | ---: |
| 50 | 4.69 | 0.718 |
| 100 | 7.31 | 0.758 |
| 200 | 11.73 | 0.771 |
| 400 | 21.08 | 0.778 |

#### Optimisation ablation: batched neighbour distances

Before the vectorised-expansion change (`_dist_to_nodes`), each neighbour's distance was one `np.dot` call. Both versions were benchmarked with the identical protocol and seeds; baseline outputs are committed under `bench/ablation/baseline_per_neighbor/`, the comparison is reproducible with `python3 -m bench.ablation.compare`, and recall was identical at every scale point (clustered 1.000 / 1.000 / 0.932; gaussian 0.998 / 0.771 / 0.309).

| Dataset | N | Build before → after (s) | ANN ms before → after | ANN Δ |
| --- | ---: | ---: | ---: | ---: |
| clustered | 1,000 | 0.69 → 0.72 | 0.338 → 0.370 | +9.6% |
| clustered | 10,000 | 8.68 → 8.86 | 0.300 → 0.292 | −2.8% |
| clustered | 100,000 | 116.86 → 112.22 | 0.886 → 0.735 | −17.0% |
| gaussian | 1,000 | 0.61 → 0.59 | 0.528 → 0.486 | −7.8% |
| gaussian | 10,000 | 16.47 → 13.39 | 1.145 → 0.970 | −15.3% |
| gaussian | 100,000 | 299.88 → 209.29 | 1.766 → 1.480 | −16.2% |

The batched expansion helps when searches are long and neighbour lists are wide (gaussian / 100k: build −19% to −30%, query −15% to −17%). On easy clustered data at 1k–10k, graph searches terminate quickly and the gather+matvec overhead sits within run-to-run timing noise. We also learned that batching the neighbour-selection heuristic was a regression on clustered data (it lost short-circuiting when candidates are rejected by the first selected neighbour); that part was reverted and only search + pruning use batched distances.

#### Interpretation and threats to validity

- **Baseline timing note:** every latency/speedup figure in this section is from the pre-optimization baseline run (before `289e5b3`); recall, build-time shape and memory findings stand. HNSW was not changed by `289e5b3` (see the cross-algorithm table below for its unchanged timings against the optimized exact scan).
- **Exact is BLAS-vectorised, HNSW is Python.** In the baseline, the O(N·d) scan is a single BLAS matvec for cosine/dot and a vectorised diff for Euclidean; HNSW performs Python-level heap/graph work and tiny matvecs per expansion. This explains speedup < 1 at N ≤ 10k and why speedup only becomes large at 100k. HNSW has no native/C path (task-7 profiling found no safe meaningful win); the optimized exact scan also shrinks these baseline ratios.
- **Data difficulty dominates recall.** Clustered data (embedding-like structure) is easy: Recall@10 ≈ 1.0 even at 100k (`ef=100` gives 0.932; `ef=80` at 10k gives 1.000). Isotropic Gaussian 128-d is the hard regime: NN distances concentrate, and recall drops to 0.309 at 100k with the default parameters. The 10k sweeps confirm recall is not saturated for Gaussian: M=32 gives 0.938 (at 1.15 ms vs exact 0.40 ms), `ef_search=320` gives 0.973 (at 2.50 ms). Raising both at 100k would trade speed for recall; we did not run that additional scale point, so we make no claim about its exact latency.
- **Memory** grows linearly in N (total 1.14 MB → 11.3 MB → 113.2 MB). For cosine the index doubles the vector footprint (normalised copy); storing a normalised store in place of raw vectors would remove that copy and is a straightforward next optimisation.
- **Timing variance.** This is a single warm-up + 100-query timing on a laptop. Recall is deterministic given data/seed; latency figures vary by roughly 10–25% between runs (see efc sweep and exact_ms fluctuations 0.39–0.55 ms at 10k). Treat small latency differences (< ~15%) as noise and large ratios (e.g. 7.06×, M-sweep memory deltas) as signal.
- **Only cosine is benchmarked at scale.** All three metrics are tested for correctness and recall in `tests/`, but scale/parameter experiments cover cosine. Euclidean/dot performance is expected to differ (Euclidean uses a diff+einsum or optional native scan path; dot avoids normalisation), and later optimization rows measure them at 10k/100k; no other scale claims are made.

### IVF-Flat benchmarks (`bench/ivf_benchmark.py`)

Same protocol as above (cosine, 128-d, K=10, 100 queries, 5-query warm-up, data seed 42, index seed 7) with IVF-Flat defaults `nlist=64`, `nprobe=8`, `kmeans_iters=20`. Run: `python3 -m bench.ivf_benchmark`. Outputs: `bench/results/ivf_scale.{json,csv}`, `ivf_sweep_nprobe.{json,csv}`, `ivf_sweep_nlist.{json,csv}`, and the `ivf_*.png` plots.

#### IVF-Flat scale (`nlist=64`, `nprobe=8`, `kmeans_iters=20`)

| Dataset | N | Build (s) | Exact (ms/q) | IVF (ms/q) | Speedup | Recall@10 | Index (MB) | Total (MB) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| clustered | 1,000 | 0.003 | 0.058 | 0.043 | 1.37× | 1.000 | 0.04 | 0.56 |
| clustered | 10,000 | 0.015 | 0.416 | 0.163 | 2.56× | 1.000 | 0.15 | 5.27 |
| clustered | 100,000 | 0.348 | 5.117 | 1.749 | 2.93× | 1.000 | 1.23 | 52.43 |
| gaussian | 1,000 | 0.003 | 0.060 | 0.041 | 1.46× | 0.376 | 0.04 | 0.56 |
| gaussian | 10,000 | 0.027 | 0.410 | 0.143 | 2.87× | 0.364 | 0.15 | 5.27 |
| gaussian | 100,000 | 0.347 | 4.932 | 1.775 | 2.78× | 0.370 | 1.23 | 52.43 |

Index memory is centroids + labels + inverted-list row ids; total adds the float32 vectors. IVF build times are 0.003–0.35 s versus HNSW's 0.72–112 s (clustered) / 0.59–209 s (gaussian), and the IVF index at 100k is 1.23 MB versus ~62 MB HNSW (HNSW's index bytes include its cosine normalised copy).

#### `nprobe` sweep (N=10,000, `nlist=64`)

| `nprobe` | clustered recall | clustered ms | speedup | gaussian recall | gaussian ms | speedup |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 0.982 | 0.047 | 8.69× | 0.081 | 0.050 | 8.05× |
| 2 | 1.000 | 0.057 | 7.08× | 0.127 | 0.069 | 5.82× |
| 4 | 1.000 | 0.096 | 4.26× | 0.241 | 0.095 | 4.25× |
| 8 | 1.000 | 0.139 | 2.94× | 0.364 | 0.138 | 2.92× |
| 16 | 1.000 | 0.263 | 1.54× | 0.557 | 0.228 | 1.77× |
| 32 | 1.000 | 0.480 | 0.85× | 0.807 | 0.460 | 0.88× |
| 64 | 1.000 | 0.751 | 0.54× | 1.000 | 0.736 | 0.55× |

#### `nlist` sweep (gaussian, N=10,000, `nprobe=8`, `kmeans_iters=20`)

| `nlist` | clusters | Build (s) | Recall@10 | IVF (ms/q) | Speedup | Index (MB) |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 16 | 16 | 0.010 | 0.727 | 0.426 | 0.95× | 0.13 |
| 32 | 32 | 0.014 | 0.524 | 0.219 | 1.87× | 0.14 |
| 64 | 64 | 0.025 | 0.364 | 0.123 | 3.27× | 0.15 |
| 128 | 128 | 0.045 | 0.257 | 0.093 | 4.42× | 0.19 |

![IVF-Flat recall vs latency](bench/results/ivf_recall_vs_latency.png)

![IVF-Flat scaling](bench/results/ivf_scaling.png)

![IVF-Flat nlist sweep](bench/results/ivf_sweeps.png)

#### Interpretation

- **Baseline timing note:** latency and speedup values in this section are pre-optimization baseline values; recall/build/memory conclusions stand (see Optimization ablation for current timings).
- **Build and memory:** IVF-Flat is dramatically cheaper to build and smaller than HNSW on the same data: 0.35 s and 1.23 MB index at 100k vs 112–209 s and ~62 MB for HNSW. Its build cost is dominated by BLAS k-means iterations; HNSW's is Python-level graph insertion.
- **Clustered data:** with k-means cells aligned to the true clusters, IVF reaches Recall@10 = 1.000 at every measured size with `nprobe=8`. At 10k, `nprobe=1` already gives 0.982 recall at 8.69× speedup and `nprobe=2` gives 1.000 at 7.08×. It also wins at small N (1.37–1.46× at 1k) because the coarse ranking plus short candidate scan is cheap in NumPy, while HNSW's per-node Python heap work dominates.
- **Gaussian data:** with 64 Voronoi cells and `nprobe=8`, recall is only 0.36–0.38 because true nearest neighbours are scattered across many cells. Recall climbs to 0.807 at `nprobe=32` and 1.000 at `nprobe=64` (all cells), where it is slower than exact search because the full scan now includes probing/ranking overhead.
- **`nlist` trade-off:** with `nprobe` fixed at 8 on gaussian, more cells make each scan smaller (latency 0.426 → 0.093 ms) but probe a smaller fraction of cells (recall 0.727 → 0.257), while build time and index memory grow. `nlist` and `nprobe` therefore trade recall against latency/build/memory in opposite directions.
- **Cross-algorithm picture at 100k (cosine):** HNSW gives 0.735 ms at 0.932 recall on clustered and 1.48 ms at 0.309 recall on gaussian; IVF at `nprobe=8` gives 1.75 ms at 1.000 recall on clustered and 1.78 ms at 0.370 recall on gaussian. IVF's defaults are far cheaper to construct; HNSW's parameter sweeps reach higher Gaussian recall at 10k. Timing caveats from above apply; recall values are deterministic.

### IVF-PQ benchmarks (`bench/ivfpq_benchmark.py`)

Same protocol as above (cosine, 128-d, K=10, 100 queries, 5-query warm-up, data seed 42, index seed 7), main IVF-PQ config: `nlist=64`, `nprobe=8`, `n_subquantizers=16`, `n_centroids=256`, `kmeans_iters=20`, `pq_kmeans_iters=10`. Run: `python3 -m bench.ivfpq_benchmark` (about 1 minute, including the rerank sweep). Outputs: `bench/results/ivfpq_scale.{json,csv}`, `ivfpq_sweep_nprobe.{json,csv}`, `ivfpq_sweep_rerank.{json,csv}`, `ivfpq_sweep_subquantizers.{json,csv}`, `ivfpq_sweep_centroids.{json,csv}`, and `ivfpq_*.png` (including `ivfpq_rerank.png`).

#### IVF-PQ scale (`nlist=64`, `nprobe=8`, `n_subquantizers=16`, `n_centroids=256`)

| Dataset | N | Build (s) | Exact (ms/q) | IVF-PQ (ms/q) | Speedup | Recall@10 | Index (MB) | Codes/vec | Compression | Total (MB) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| clustered | 1,000 | 0.12 | 0.059 | 0.195 | 0.30× | 0.758 | 0.19 | 16 B | 32× | 0.70 |
| clustered | 10,000 | 0.89 | 0.407 | 0.294 | 1.38× | 0.165 | 0.45 | 16 B | 32× | 5.57 |
| clustered | 100,000 | 11.07 | 4.876 | 1.466 | 3.33× | 0.022 | 3.06 | 16 B | 32× | 54.26 |
| gaussian | 1,000 | 0.11 | 0.057 | 0.188 | 0.30× | 0.347 | 0.19 | 16 B | 32× | 0.70 |
| gaussian | 10,000 | 0.88 | 0.407 | 0.289 | 1.41× | 0.212 | 0.45 | 16 B | 32× | 5.57 |
| gaussian | 100,000 | 10.88 | 4.933 | 1.213 | 4.07× | 0.151 | 3.06 | 16 B | 32× | 54.26 |

Index memory = coarse centroids + labels + inverted-list row ids + PQ codes + codebooks. At 100k: codes 1.6 MB, codebooks 131 KB, coarse centroids 32 KB, labels 0.4 MB, lists 0.8 MB (index 3.06 MB). "Total" adds the full float32 store (51.2 MB), which the engine keeps for exact search and for optional exact reranking (`rerank_k`). Compression compares M=16 bytes of code per 128-d vector with 512 bytes of float32 raw vector.

#### IVF-PQ `nprobe` sweep (N=10,000, `nlist=64`, `n_subquantizers=16`, `n_centroids=256`)

| `nprobe` | clustered recall | clustered ms | speedup | gaussian recall | gaussian ms | speedup |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 0.164 | 0.068 | 5.99× | 0.082 | 0.067 | 6.06× |
| 2 | 0.165 | 0.101 | 4.02× | 0.114 | 0.098 | 4.15× |
| 4 | 0.165 | 0.166 | 2.46× | 0.151 | 0.158 | 2.57× |
| 8 | 0.165 | 0.290 | 1.41× | 0.212 | 0.283 | 1.44× |
| 16 | 0.165 | 0.549 | 0.74× | 0.264 | 0.549 | 0.74× |
| 32 | 0.165 | 1.108 | 0.37× | 0.305 | 1.129 | 0.36× |
| 64 | 0.165 | 2.385 | 0.17× | 0.321 | 2.430 | 0.17× |

#### IVF-PQ capacity sweeps (gaussian, N=10,000, `nprobe=8`)

`n_subquantizers` sweep (`n_centroids=256`):

| M | Codes/vec | Compression | Build (s) | PQ (ms) | Recall@10 | Codes (KB) |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 8 | 8 B | 64× | 0.46 | 0.221 | 0.110 | 80 |
| 16 | 16 B | 32× | 0.88 | 0.284 | 0.212 | 160 |
| 32 | 32 B | 16× | 1.75 | 0.437 | 0.327 | 320 |

`n_centroids` sweep (`n_subquantizers=16`):

| `n_centroids` | Codebook (KB) | Build (s) | PQ (ms) | Recall@10 |
| ---: | ---: | ---: | ---: | ---: |
| 16 | 8.2 | 0.10 | 0.278 | 0.085 |
| 64 | 32.8 | 0.24 | 0.286 | 0.141 |
| 256 | 131.1 | 0.91 | 0.285 | 0.212 |

![IVF-PQ recall vs latency](bench/results/ivfpq_recall_vs_latency.png)

![IVF-PQ scaling](bench/results/ivfpq_scaling.png)

![IVF-PQ sweeps](bench/results/ivfpq_sweeps.png)

#### Interpretation

- **Baseline timing note:** latency and speedup values in this section are pre-optimization baseline values (pure ADC, `rerank_k=0`); recall and memory conclusions stand. See the rerank sweep, Optimization ablation and Current cross-algorithm perspective below.
- **Compression vs recall.** With 16-byte codes (32× smaller than float32 vectors) the index is 3.06 MB at 100k (vs 1.23 MB IVF-Flat and ~62 MB HNSW) and builds in ~11 s (vs 112–209 s HNSW). Pure ADC recall is much lower: gaussian 0.212 at 10k / 0.151 at 100k; clustered 0.758 at 1k → 0.165 at 10k → 0.022 at 100k.
- **Why clustered data collapses:** k-means recovers the true clusters, but within-cluster top-10 margins shrink as the cluster population grows; PQ quantization error swamps them. Extra probes do not help at 10k clustered (recall flat 0.165 for `nprobe=2..64`) — the bottleneck is code error, not missed cells. Gaussian recall rises with `nprobe` (0.082→0.321) and with capacity (`M` 8→32: 0.110→0.327; `n_centroids` 16→256: 0.085→0.212), each at more build time, memory and latency.
- **Memory accounting caveat:** the index's compressed state is tiny, but `VectorStore` still retains raw float32 rows (needed for exact search and used by `rerank_k`), so total memory in the table includes 51.2 MB at 100k. No engine mode currently drops the raw store.
- **Latency:** at 100k, IVF-PQ is 1.21–1.47 ms (3.3–4.1× faster than exact). Higher `nprobe` on gaussian buys recall only to 0.321 at 2.4 ms (slower than exact at 10k); `nprobe=8` is a reasonable default.
- **Reranking (`rerank_k`):** implemented and measured in the next subsection; capacity sweeps still show that more PQ subspaces/centroids raise ADC recall at modest index-memory cost, and reranking complements them by rescoring a shortlist with raw vectors.

#### IVF-PQ rerank sweep (`bench/results/ivfpq_sweep_rerank.{json,csv}`)

Protocol: N=10,000, cosine, 128-d, K=10, 100 held-out queries, 5 warm-up queries, data seed 42, index seed 7; main IVF-PQ config (`nlist=64`, `nprobe=8`, `n_subquantizers=16`, `n_centroids=256`, `kmeans_iters=20`, `pq_kmeans_iters=10`); `rerank_k ∈ {0, 50, 200}`. The run predates `289e5b3`, so timings are pre-optimization; build time is identical across `rerank_k` because reranking only affects search.

| Dataset | `rerank_k` | Recall@10 | IVF-PQ (ms/q) | Speedup vs exact | Build (s) |
| --- | ---: | ---: | ---: | ---: | ---: |
| clustered | 0 | 0.165 | 0.291 | 1.38× | 0.8224 |
| clustered | 50 | 0.528 | 0.312 | 1.28× | 0.8224 |
| clustered | 200 | 1.000 | 0.332 | 1.21× | 0.8224 |
| gaussian | 0 | 0.212 | 0.281 | 1.43× | 0.8498 |
| gaussian | 50 | 0.338 | 0.305 | 1.32× | 0.8498 |
| gaussian | 200 | 0.372 | 0.328 | 1.22× | 0.8498 |

On clustered 10k data exact rescoring lifts recall from 0.165 (ADC) to 0.528 at `rerank_k=50` and 1.000 at `rerank_k=200`, costing 0.021–0.041 ms per query (+7–14%) in this run. Gaussian gains are smaller (0.212 → 0.338 → 0.372): with true neighbours scattered across cells and a short ADC shortlist, many true neighbours never enter the top-`max(k, rerank_k)` candidate pool. The optimization benchmark's 100k rows confirm the same shape: `rerank_k=200` raises recall from 0.022 to 0.337 (clustered) and from 0.151 to 0.354 (gaussian), at about 0.02–0.04 ms above ADC on that machine. Reranking never recovers candidates outside the shortlist; increasing `rerank_k`/`nprobe` trades latency for recall.

![IVF-PQ reranking](bench/results/ivfpq_rerank.png)

### Parallel batch search (`bench/parallel_benchmark.py`)

Protocol: same synthetic datasets and protocol (cosine, 128-d, K=10, 100 queries, 5 warm-up, data seed 42, index seed 7), sizes 10k and 100k; methods `exact`, `ivf` (`nlist=64`, `nprobe=8`, `kmeans_iters=20`) and `hnsw` (`M=16`, `ef_construction=200`, `ef_search=100`). Each `(dataset, N, method)` runs the same query batch through `search_batch` with workers `{1, 2, 4, 8}`. Every timed batch creates a fresh `ThreadPoolExecutor` (matching `search_batch` behaviour), reports the median wall time of 3 repeats after a 5-query warm-up batch, and `per_query_ms` divides batch wall time by 100 (including pool creation/join). Every non-serial configuration asserts result equality with serial search (`equal_to_serial = true`), so speedups cannot come from skipped work. The run predates `289e5b3`, so absolute latencies are pre-optimization; the threading speedups are the evidence. Environment: Apple M4, macOS 27.4, CPython 3.14.7 with GIL enabled (`gil_enabled: true`), NumPy 2.5.2, thread environment variables unset (`bench/results/parallel_environment.json`, timestamp 2026-12-25T18:59:40Z).

100,000 vectors (`per_query_ms`; speedup = serial median / that worker count's median):

| Dataset | Method | 1 worker | 2 workers | 4 workers | 8 workers |
| --- | --- | ---: | ---: | ---: | ---: |
| clustered | exact | 6.735 (1.00×) | 4.779 (1.41×) | 4.138 (1.63×) | 4.105 (1.64×) |
| clustered | IVF | 1.793 (1.00×) | 1.113 (1.61×) | 0.764 (2.35×) | 0.727 (2.47×) |
| clustered | HNSW | 0.767 (1.00×) | 1.035 (0.74×) | 1.065 (0.72×) | 1.076 (0.71×) |
| gaussian | exact | 7.343 (1.00×) | 5.059 (1.45×) | 4.622 (1.59×) | 4.435 (1.66×) |
| gaussian | IVF | 1.912 (1.00×) | 1.226 (1.56×) | 0.838 (2.28×) | 0.765 (2.50×) |
| gaussian | HNSW | 1.076 (1.00×) | 1.365 (0.79×) | 1.376 (0.78×) | 1.381 (0.78×) |

At 10,000 vectors gains are modest and peak early: exact reaches 1.41–1.43× at 8 workers (peak 1.56× at 2), IVF 0.98–1.01× at 8 workers after peaking at 1.29–1.35× at 2, and HNSW regresses to 0.60–0.65×. Exact and IVF benefit most because sizeable NumPy/BLAS kernels release the GIL and larger batches amortize pool creation; HNSW's Python graph/heap walk mostly holds the GIL, so threads add scheduling overhead and never beat serial in these rows. Full 10k/100k rows, min/max and `throughput_qps` are in `bench/results/parallel_scale.{json,csv}`; see the plot `parallel_workers.png`. This is read-only concurrency only (`search_batch` does not lock mutations); expect diminishing or negative returns beyond a few workers, especially for GIL-bound HNSW.

![Parallel batch workers](bench/results/parallel_workers.png)

### Optimization ablation (`289e5b3`)

Protocol: cosine, 128-d, K=10, 100 held-out queries, 5 warm-up, 3 repeats (median per-query latency), data seed 42, index seed 7; clustered and Gaussian at 10k and 100k. Three views on the same data/queries:

1. **legacy** — the package extracted from git commit `072abd2` with `git archive` and executed in a worker subprocess (the benchmark's `--legacy-commit` default);
2. **fallback** — current package with the native helper disabled, i.e. the optimized pure NumPy/Python path;
3. **native** — current package with locally built `libvectorforge_native.so` loaded via ctypes (`optimization_environment.json` records `available: true`, `enabled: true`; timestamp 2026-12-25T19:33:03Z).

Top-K IDs are asserted identical for every query between fallback and native and between optimized and legacy; scores agree within rtol 1e-4 / atol 1e-5. The maximum observed score delta is 1.57e-6 (Gaussian 10k Euclidean; native C scan accumulates in float32 vs NumPy's float64 output), while recall is unchanged (`recall` equals `recall_legacy`). HNSW was left unchanged after profiling found no safe meaningful win: it is excluded from the default run (`--include-hnsw` adds it), and unchanged committed HNSW rows (`scale.json`) plus build-100k policy are recorded in `optimization_environment.json`. Outputs: `optimization_scale.{json,csv}`, `optimization_legacy.json`, `optimization_environment.json`, `optimization_speedup.png`, `optimization_native.png`.

Speedup versus pre-change legacy (`optimized_ms` = native where the helper is used, otherwise fallback; `speedup_vs_legacy` from the CSV):

| Method | 10k clustered | 10k gaussian | 100k clustered | 100k gaussian | Range |
| --- | ---: | ---: | ---: | ---: | ---: |
| exact cosine | 4.92× | 4.92× | 4.38× | 4.14× | 4.14–4.92× |
| exact dot | 2.50× | 2.51× | 2.24× | 2.20× | 2.20–2.51× |
| exact euclidean | 1.78× | 1.84× | 2.06× | 2.07× | 1.78–2.07× |
| IVF-Flat | 1.47× | 1.44× | 1.31× | 1.17× | 1.17–1.47× |
| IVF-PQ ADC (`rerank_k=0`) | 3.09× | 3.13× | 2.57× | 2.56× | 2.56–3.13× |
| IVF-PQ rerank (`rerank_k=200`) | 2.73× | 2.74× | 2.48× | 2.47× | 2.47–2.74× |
| LSH | 1.27× | 1.25× | 1.15× | 1.18× | 1.15–1.27× |
| SQ 8-bit | 5.65× | 5.50× | 6.30× | 6.13× | 5.50–6.30× |
| SQ 4-bit | 6.99× | 6.87× | 6.97× | 7.47× | 6.87–7.47× |

Native helper versus pure-NumPy fallback on the same rows (`fallback_ms / native_ms`, i.e. >1 means the C helper is faster). Only these five methods set `native_uses_c=true`; all other rows have the C path unused and `native_vs_fallback` within 0.99–1.02× noise.

| Method using C helper | 10k clustered | 10k gaussian | 100k clustered | 100k gaussian |
| --- | ---: | ---: | ---: | ---: |
| exact euclidean | 1.236× | 1.25× | 1.376× | 1.453× |
| IVF-PQ ADC | 1.294× | 1.283× | 1.423× | 1.417× |
| IVF-PQ rerank (`rerank_k=200`) | 1.225× | 1.237× | 1.404× | 1.384× |
| SQ 8-bit | 5.715× | 5.609× | 6.123× | 5.929× |
| SQ 4-bit | 6.936× | 6.84× | 6.947× | 7.085× |

**Where the gains come from and honest caveats:**

- Pure NumPy/Python changes (cached row norms, direct contiguous exact scan when no tombstones/filter, shared query/ADC tables) account for the exact cosine/dot, IVF and LSH improvements; the C helper is not used for those methods.
- Euclidean scanning builds on a pure-NumPy gain (fallback vs legacy ≈ 1.42–1.50×) and the optional C `vf_scan_l2` adds 1.24–1.45× on top; IVF-PQ ADC and reranking combine shared ADC tables with the C gather helpers; SQ's large 5.5–7.5× total gain is almost entirely the optional C 4/8-bit gather (fallback vs legacy is ≈ 0.98–1.03×, i.e. roughly unchanged). Without a built helper SQ stays near legacy speed on this data.
- The C helper is optional, built locally (`python3 -m vectorforge._native_build`), and `.gitignore` excludes `vectorforge/_native_build/`; CI installs only Python packages and tests the pure fallback. A missing library, failed build, `VECTORFORGE_DISABLE_NATIVE=1` or non-eligible inputs fall back transparently.
- Timings are medians of 3 repeats on synthetic data on one Apple M4; the legacy side runs in a separate subprocess via `git archive`, fallback/native sweeps alternate order, and per-query times are small (sub-millisecond at 10k), so small deltas are noise. Ratio `native_vs_fallback` near 1 for non-C methods is noise, not a C effect. Raw values, build times and flags are in the CSV/JSON files; `optimization_legacy.json` holds the timing-only legacy view.

### LSH and SQ evidence

No dedicated LSH or SQ **parameter-sweep** benchmark exists; the committed evidence is the optimization benchmark rows (10k/100k, clustered/Gaussian, cosine, 100 queries, seeds 42/7, median of 3 repeats) plus the 1M scale rows in the next subsection. LSH uses `n_tables=8`, `hash_bits=8`, `probe=1` and the pure fallback (native not used); SQ uses `bits=8` or `4` with the native gather (1M measures SQ8 only). Recall is deterministic; latency is native/fallback optimized (pre-optimization legacy times are in the CSV).

| Dataset | N | LSH recall | LSH legacy → optimized (ms/q) | LSH speedup | SQ8 recall | SQ8 optimized (ms/q) | SQ4 recall | SQ4 optimized (ms/q) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| clustered | 10,000 | 1.000 | 0.425 → 0.336 | 1.27× | 0.960 | 0.753 | 0.481 | 0.606 |
| clustered | 100,000 | 1.000 | 5.316 → 4.611 | 1.15× | 0.917 | 6.996 | 0.268 | 5.801 |
| gaussian | 10,000 | 0.567 | 0.405 → 0.324 | 1.25× | 0.984 | 0.745 | 0.775 | 0.610 |
| gaussian | 100,000 | 0.659 | 4.982 → 4.224 | 1.18× | 0.977 | 7.001 | 0.722 | 5.818 |

LSH's SimHash is cosine-native; on clustered data default parameters retrieve all true top-10 (recall 1.000), but on Gaussian only 0.567–0.659 because collision probability and bucket coverage are limited. Its dot/Euclidean embeddings are exact for ranking but compress angles, so recall is expected to be lower at equal parameters; that configuration is covered by correctness tests, not measured here. SQ8 stays at 0.917–0.984 recall while SQ4 loses much more on clustered data (0.268–0.481) and moderately on Gaussian (0.722–0.775). Memory formulas (not measured by this benchmark): LSH saves no raw vectors and adds 8 bytes per table signature plus bucket ids; SQ reduces index codes to 64 B (4-bit) or 128 B (8-bit) per 128-d vector vs 512 B float32, but the engine retains the raw store for exact search/cosine zero detection.

### Current cross-algorithm perspective (optimized timings)

The table below puts current committed evidence side by side. Exact/IVF/IVF-PQ/LSH/SQ rows come from `optimization_scale.csv` (native enabled, 2026-12-25T19:33Z); HNSW rows come from the unchanged `scale.json` run (2026-12-21, same protocol/seeds but different date and HNSW code untouched by `289e5b3`). Cross-run ratios are therefore approximate, and HNSW's own latency is unchanged; recall values are deterministic for the same data/seeds.

| Algorithm (main config) | 10k clustered (ms / recall) | 10k gaussian (ms / recall) | 100k clustered (ms / recall) | 100k gaussian (ms / recall) |
| --- | ---: | ---: | ---: | ---: |
| Exact cosine (optimized) | 0.110 / 1.000 | 0.110 / 1.000 | 1.482 / 1.000 | 1.524 / 1.000 |
| IVF-Flat (`nprobe=8`) | 0.092 / 1.000 | 0.091 / 0.364 | 1.311 / 1.000 | 1.433 / 0.370 |
| IVF-PQ ADC (`rerank_k=0`) | 0.099 / 0.165 | 0.095 / 0.212 | 0.631 / 0.022 | 0.520 / 0.151 |
| IVF-PQ rerank200 | 0.126 / 1.000 | 0.122 / 0.372 | 0.673 / 0.337 | 0.560 / 0.354 |
| LSH (`n_tables=8, hash_bits=8, probe=1`) | 0.336 / 1.000 | 0.324 / 0.567 | 4.611 / 1.000 | 4.224 / 0.659 |
| SQ 8-bit (native) | 0.753 / 0.960 | 0.745 / 0.984 | 6.996 / 0.917 | 7.001 / 0.977 |
| SQ 4-bit (native) | 0.606 / 0.481 | 0.610 / 0.775 | 5.801 / 0.268 | 5.818 / 0.722 |
| HNSW (`M=16, ef_search=100`; old run) | 0.292 / 1.000 | 0.970 / 0.771 | 0.735 / 0.932 | 1.480 / 0.309 |

Reading the optimized picture honestly:

- **Exact is now fast.** Cached norms + direct contiguous scans (plus optional C Euclidean) put exact cosine at ~0.11 ms (10k) / ~1.5 ms (100k). IVF-Flat's default `nprobe=8` is only ~1.2× faster at 10k and ~1.1–1.2× at 100k on this data, with lower Gaussian recall; the older 2.6–2.9× ratios compared against the legacy exact scan.
- **IVF-PQ is the compression/latency play, with reranking as a recall dial.** ADC is ~1.1–1.2× faster than exact at 10k and ~2.4–2.9× at 100k; rerank200 is slower than exact at 10k (~0.87–0.90×) but ~2.2–2.7× faster at 100k with recall 0.337–1.000 depending on data/size, at the cost of retaining raw vectors.
- **HNSW, left unchanged, depends on data and scale.** At 100k clustered it is ~2.0× faster than optimized exact at 0.932 recall; at 10k it is ~2.7× slower; at 100k Gaussian it is near parity at only 0.309 recall. Its own timings are from an older run; treat cross-run ratios as indicative.
- **LSH and SQ are not query-speed competitors at 128-d here.** LSH sits at ~3× the optimized exact latency with 1.000 clustered / 0.567–0.659 Gaussian recall, and SQ (with native) is ~4–7× slower than optimized exact while also approximating scores (recall 0.917–0.984 at 8-bit). Their interest is educational/structural and, for SQ, index compression (64–128 B/vector codes vs 512 B raw) — not end-to-end speed or memory savings in the current engine, which keeps raw vectors.

### 1M-vector scale benchmark (`bench/scale_1m_benchmark.py`)

Command: `python3 -m bench.scale_1m_benchmark` (full run writes `bench/results_1m/`; `--quick --out /tmp/...` is a 10k/20-query smoke run; `VECTORFORGE_DISABLE_NATIVE=1 python3 -m bench.scale_1m_benchmark` reruns on fallback). Protocol: N=1,000,000 × 128-d float32, cosine, K=10, 100 held-out queries, 5 warm-up, data seed 42, index seed 7; the same clustered (64 Gaussian centres, noise 0.15) and isotropic-Gaussian generators as the benchmarks above. Fixed prior-protocol configs (untuned at 1M): IVF-Flat `nlist=64`, `nprobe=8`, `kmeans_iters=20`; IVF-PQ `nlist=64`, `nprobe=8`, `n_subquantizers=16`, `n_centroids=256`, `kmeans_iters=20`, `pq_kmeans_iters=10`, `rerank_k ∈ {0, 200}`; SQ `bits=8` (4-bit not run); LSH `n_tables=8`, `hash_bits=8`, `probe=1`. Environment (`bench/results_1m/environment.json`, timestamp 2026-12-25T19:49:12Z): Apple M4 (10 cores), 24 GiB RAM, macOS 27.4 arm64, Python 3.14.7, NumPy 2.5.2; optional native helper available and enabled (`native_enabled: true`; it affects IVF-PQ ADC and SQ query paths, while cosine exact and IVF-Flat are NumPy-only). Benchmark wall 335.2 s (`benchmark_wall_s` 335.249; total wall 335.956 s), peak RSS 6.98 GiB (7,496,089,600 bytes). Raw vectors are 512 MB per dataset, generated on the fly and never written to disk. `build_s` covers only `build_index()`; loading with `add_batch` (`load_s` 1.779 s clustered / 1.733 s Gaussian) and data generation (0.918 s / 0.651 s) are separate. Single run, no repeats.

| Dataset | Method | Build (s) | Recall@10 | Latency (ms/q) | Speedup | Index (MB) | Total incl vectors (MB) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| clustered | exact | — | 1.000 | 17.162 | 1.000× | 0.00 | 512.00 |
| clustered | IVF-Flat | 3.6521 | 1.000 | 15.970 | 1.075× | 12.03 | 524.03 |
| clustered | IVF-PQ ADC (`rerank_k=0`) | 115.6555 | 0.006 | 8.419 | 2.039× | 29.16 | 541.16 |
| clustered | IVF-PQ rerank200 | 115.6555 | 0.072 | 8.182 | 2.098× | 29.16 | 541.16 |
| clustered | SQ 8-bit | 1.4593 | 0.919 | 80.829 | 0.212× | 137.00 | 649.00 |
| clustered | LSH | 1.3613 | 1.000 | 72.465 | 0.237× | 128.07 | 640.07 |
| gaussian | exact | — | 1.000 | 15.814 | 1.000× | 0.00 | 512.00 |
| gaussian | IVF-Flat | 3.5355 | 0.383 | 16.782 | 0.942× | 12.03 | 524.03 |
| gaussian | IVF-PQ ADC (`rerank_k=0`) | 153.576 | 0.133 | 8.868 | 1.783× | 29.16 | 541.16 |
| gaussian | IVF-PQ rerank200 | 153.576 | 0.349 | 8.329 | 1.899× | 29.16 | 541.16 |
| gaussian | SQ 8-bit | 2.0662 | 0.974 | 113.588 | 0.139× | 137.00 | 649.00 |
| gaussian | LSH | 1.5974 | 0.686 | 73.896 | 0.214× | 128.07 | 640.07 |

Raw rows: `bench/results_1m/scale_1m.{json,csv}`; plots: `bench/results_1m/scale_1m_{latency,recall_vs_latency,build,memory}.png`.

![1M query latency](bench/results_1m/scale_1m_latency.png)

![1M recall vs latency](bench/results_1m/scale_1m_recall_vs_latency.png)

![1M build time](bench/results_1m/scale_1m_build.png)

![1M memory](bench/results_1m/scale_1m_memory.png)

**Interpretation and caveats:**

- **Exact scales to 1M on this machine:** a 512 MB store scans in 17.162 ms (clustered) / 15.814 ms (Gaussian) per query with vectorised BLAS and cached float64 norms. IVF-Flat's default `nprobe=8` is only 1.075× faster than exact on clustered (recall 1.000) and slower than exact on Gaussian (0.942×, recall 0.383); its index is 12.03 MB and build 3.65 / 3.54 s. Parameter tuning (`nprobe`/`nlist`) was not run at 1M.
- **IVF-PQ is the fastest 1M method but its untuned recall is low:** ADC takes 8.419 / 8.868 ms (2.039× / 1.783× exact) with recall 0.006 / 0.133; `rerank_k=200` takes 8.182 / 8.329 ms (2.098× / 1.899×) and lifts recall to 0.072 / 0.349 for little extra latency at 1M. Build is expensive at this scale (115.655 / 153.576 s). The packed index is 29.16 MB (16 B codes/vector, 32× smaller than 512 B raw), but total memory is 541.16 MB because the raw float32 store is retained for exact search and reranking. Better codebooks, more subquantizers/probes or a larger shortlist would be needed for high recall at 1M; those sweeps were not run there.
- **SQ8 and LSH are slower than exact at 1M:** SQ8's index is 137.00 MB (128 MB codes = 128 B/vector + 8 MB `_norm2` + 1 MB zero mask + 2 KB codebook), total 649.00 MB; it takes 80.829 / 113.588 ms (0.212× / 0.139×) at recall 0.919 / 0.974 even with the native gather. LSH's packed index is 128.07 MB (64 MB signatures + 64 MB bucket ids), total 640.07 MB; it takes 72.465 / 73.896 ms (0.237× / 0.214×) at recall 1.000 / 0.686. SQ4 and parameter sweeps were not measured at 1M.
- **HNSW is excluded, not omitted silently:** pure-Python builds at 100k are 112.2 s / 209.3 s (`bench/results/scale.json`); a naive 10× extrapolation is 1122 s / 2093 s (~19–35 minutes) before any query, and HNSW construction is superlinear at larger n. `environment.json` records the exclusion, the measured basis and the extrapolation; no 1M HNSW timing or recall is claimed. HNSW's committed evidence remains the 10k/100k tables above.
- **Scope/validity:** one run with no repeats on one Apple M4; timings and RSS vary with machine load. Fixed untuned parameters, cosine only, SQ8 only (no SQ4), no parameter sweeps; the native helper was enabled for IVF-PQ ADC/SQ paths and no 1M pure-NumPy fallback timings were recorded (`environment.json` points to the committed 100k fallback reference: clustered IVF-PQ rerank200 fallback 0.945 ms vs native 0.673 ms, SQ8 fallback 42.84 ms vs native 7.00 ms). `total_bytes` = vectors + packed index; the 8 MB cosine norm cache is separate (`total_with_norms_bytes` gives 520.00 / 532.03 / 549.16 / 657.00 / 648.07 MB for exact / IVF / IVF-PQ / SQ8 / LSH). Packed index bytes exclude Python object overhead (notably LSH bucket dicts/lists), so real RSS is higher (peak 6.98 GiB). Raw datasets are never written to disk.

## 10. Correctness evidence

`tests/` contains **222 stdlib `unittest` tests** (no test framework dependency), run with:

```bash
python3 -m unittest discover -s tests -v
```

| File | Tests | Covers |
| --- | ---: | --- |
| `test_metrics.py` | 11 | Metric values vs hand computation, zero-vector cosine = 0.0, score↔distance ordering and round-trips, invalid metric/dim |
| `test_store.py` | 15 | Insert/read validation, duplicate ids, atomic batches, growth, `.vfstore` round-trip/atomicity/corruption, metadata + delete semantics |
| `test_brute.py` | 10 | Exact vs pure-Python reference for all metrics, ordering, ties, `k`/query edges, zero query/vector, deleted/filtered rows |
| `test_hnsw.py` | 20 | Recall ≥ 0.95 on clustered data (all metrics), determinism, incremental insert/add_batch, k/ef edges, heuristic on/off, deletions + beam extension, round-trips, corruption, atomic save |
| `test_ivf.py` | 21 | Probe-all equals exact (all metrics), few-probe recall, k-means determinism, cluster clamping, incremental insert after empty build, deleted/filter probes, persistence v1/v2/truncation |
| `test_ivfpq.py` | 27 | PQ codebooks/encoding/reconstruction/ADC tables, padded/`uint16` codebooks, IVF-PQ exactness/recall, **rerank** (tight-cluster recall, exact scores all metrics, overrides/edges/ties/zero rules, persistence + old-file default 0), deletions/filters, round-trips, corruption |
| `test_lsh.py` | 17 | Hyperplane params/overrides, exact monotone embeddings, recall vs exact all metrics, full-probe exactness, incremental insert equals fresh build, zero/ties, filter/delete, persistence v1–v4/corruption |
| `test_sq.py` | 18 | `ScalarQuantizer` fit/encode/reconstruct/packing/nibbles/edges/padding, `SqIndex` ADC vs decoded vectors all metrics, recall sanity, zero rules, incremental fixed ranges, filter/delete, persistence all metrics/bits/v1–v4/corruption |
| `test_deletion_metadata.py` | 29 | Store metadata/validation/tombstones, `.vfstore` v2 + v1, deletion/filter matrix across **all five indexes × metrics × modes**, HNSW beam extension + deleted-only graph, IVF/IVF-PQ probe past disallowed, rerank + deletion, engine API/re-add rejection, persistence metadata/tombstones, old versions default, v4 corruption, CLI metadata/filter/delete/info |
| `test_parallel.py` | 12 | `search_batch` equals serial and preserves order, empty queries, workers validation, all index types/modes/k, metrics/filters/deletions, error propagation, LSH prewarm, determinism, state unchanged, CLI `search-batch` |
| `test_optimization.py` | 11 | Native status/disable, missing-library fallback, row-norm cache invalidation, fast/native/fallback exact agreement all metrics, IVF/IVF-PQ/LSH/SQ native vs fallback, HNSW unaffected, SQ packed-4 odd dim, PQ `uint8`/`uint16` gather, helper target path |
| `test_cli.py` | 12 | End-to-end workflows for HNSW, IVF, IVF-PQ (+ rerank), metadata/delete/filter, LSH, SQ, `search-batch`, validation errors and module entry point |
| `test_semantic_demo.py` | 6 | Corpus shape/expected topics, injected-embedder HNSW CLI, exact mode, built-in queries, load-failure error, cached real-model retrieval (skips if model/deps unavailable) |
| `test_web_ui.py` | 13 | Flask test client: home/form, HTML/JSON search, exact-vs-ANN overlap/index switching, Euclidean ordering, bounds/400s, escaping, media allow-list/security headers |

**Observed runs in this workspace (2026-12-26):** all **222 pass** locally (Python 3.14.7, NumPy 2.5.2, Apple M4) with the cached MiniLM model and the native helper built; the suite also passes with `VECTORFORGE_DISABLE_NATIVE=1` and with the library absent (pure fallback paths, tested by `test_optimization.py`). CI (`.github/workflows/tests.yml`) runs on Python **3.10, 3.12 and 3.14**, installs `pip install -e ".[web]"` (NumPy + Flask) and runs `python -m unittest discover -s tests -v`; without the optional demo dependencies/model, the cached-model test skips cleanly, so CI reports **221 passed + 1 skipped** per version. CI was green through commit `5ff4308`; the web tests require `.[web]` (Flask), which is why that extra is installed in CI. No GPU, network or compiled helper is required by the suite.

**Key correctness checks:** exact vs pure-Python reference all metrics; IVF and LSH full-coverage equivalence to exact; IVF-PQ exactness when residuals are representable and ADC vs decoded vectors; SQ ADC vs reconstructed vectors; HNSW/IVF/IVF-PQ/LSH/SQ all excluded deleted/filtered rows and fill `k` only from allowed rows; reranking exact scores all metrics with deterministic ties; v1–v4 `.vf` and v1–v2 `.vfstore` backward compatibility plus corruption/truncation rejection; filtered exact and ANN results with dict/callable filters; native/fallback ID identity and score tolerance; `search_batch` serial-equality and ordering; CLI subprocess workflows.

## 11. Limitations and future work

- **Tombstones are never compacted or purged.** Rows (vectors, ids, metadata, index entries) stay forever so row ids remain stable; `len` includes tombstones; every search applies the alive mask; HNSW may traverse deleted nodes and retries with a wider beam, and all candidate loops keep expanding until enough *allowed* candidates exist, so heavy deletion can degrade latency. A deleted id cannot be re-added (`DuplicateIDError`) and there is no reset/undelete/compact API. Tombstones are a correctness feature, not a space-reclamation feature.
- **Metadata and filters have no index.** Metadata lives as a JSON list in the `.vf` header; dict/callable filters are evaluated in Python per examined row (linear in rows or candidates), adding cost to every filtered search and to `len`; callable filters must be thread-safe for `search_batch`. Equality is on JSON-decoded values with subset semantics (extra keys ignored).
- **HNSW is pure Python and unchanged by task-7.** Distance evaluation is vectorised (cosine pre-normalisation + batched neighbour expansion, with the earlier ablation under `bench/ablation/`), but heap/graph work stays in Python while exact scanning is BLAS-vectorized. HNSW now beats the optimized exact scan in committed evidence only at 100k clustered (about 2×) and loses at 10k; Gaussian recall is low at default `M=16, ef_search=100` (0.309 at 100k). It was not run at 1M: pure-Python 100k builds take 112.2 s / 209.3 s, extrapolating linearly to ~19–35 minutes before queries (superlinear in practice), so `scale_1m` excludes it with that measured basis and makes no 1M HNSW claim. A native/SIMD HNSW or other graph re-engineering was not attempted after profiling found no safe meaningful win; storing normalized vectors in place (avoiding the cosine buffer) is also still open.
- **IVF-Flat caveats.** k-means++/Lloyd trains on all vectors (no sampling) and `_update` builds a dense `k × n` indicator matrix, fine at 100k × 128 and still runnable at 1M in this benchmark (builds 3.65 / 3.54 s), but scaling poorly to 10M+ vectors or thousands of clusters. Incremental inserts assign to existing cells without retraining, so distribution shift requires a rebuild. High recall on isotropic Gaussian data needs a large `nprobe`; with the optimized exact baseline, default `nprobe=8` is only ~1.1–1.2× faster than exact at 10k/100k and at 1M it is near parity on clustered (1.075×, recall 1.000) and slower on Gaussian (0.942×, recall 0.383). No `nprobe`/`nlist` sweep was run at 1M.
- **IVF-PQ caveats.** Pure ADC (`rerank_k=0`) is lossy: at the main config (16-byte codes, 32× compression) recall is low on tight clustered data (0.758 at 1k → 0.165 at 10k → 0.022 at 100k → 0.006 at 1M) and modest on Gaussian (0.151 at 100k, 0.133 at 1M); raising `n_subquantizers`/`n_centroids`/`nprobe` costs memory, build time and latency. `rerank_k > 0` rescores only the top `max(k, rerank_k)` ADC candidates from probed cells: clustered 10k jumps from 0.165 to 1.000 at 200, but Gaussian stays modest (0.372 at 10k, 0.354 at 100k, 0.349 at 1M) and clustered recall at 1M is only 0.072 (from 0.006) because code error and the 200-candidate shortlist remain limiting; reranking costs latency (slower than exact at 10k, faster at 100k/1M). At 1M, builds take 115.7 / 153.6 s, the packed index is 29.16 MB, and total memory is 541.16 MB because raw vectors stay in the store. Reranking cannot recover candidates outside the shortlist/probed cells; there is no IVF-SQ variant, no flat PQ index, and no per-query CLI rerank flag (Python `search`/`search_batch` support the override; CLI sets it at `build`). `n_subquantizers` must divide `dim`, incremental inserts do not retrain coarse/PQ codebooks, k-means training uses dense `k × n` matrices per subspace (same scaling caveat as IVF), and no parameter sweeps were run at 1M.
- **LSH caveats.** SimHash is cosine-native; dot/Euclidean hashing uses exact monotone embeddings that compress angles, so those metrics are less selective and have lower recall at equal parameters (covered by tests, not benchmarks). Committed LSH rows show recall 1.000 on clustered but 0.567–0.659 on Gaussian at 10k/100k, and 1.000 / 0.686 at 1M; latency is ~3× slower than optimized exact at 128-d at 10k/100k and 72.5 / 73.9 ms vs 17.2 / 15.8 ms at 1M. There is no LSH parameter-sweep benchmark or tuning study yet. `probe` enumerates `Σ C(hash_bits, i)` buckets, falling back to exact when that exceeds a linear scan, on zero queries, `probe >= hash_bits`, or candidate shortfall; `hash_bits ≤ 64`. Per-row memory is 8 bytes per table for signatures plus 8 bytes per table for bucket membership (128.07 MB packed at 1M); bucket dictionaries/heaps have Python overhead not counted.
- **SQ caveats.** Flat scan of all allowed rows (no pruning); scores are approximate reconstructions, not exact raw scores. 8-bit recall is 0.917–0.984 (0.919 / 0.974 at 1M) while 4-bit drops to 0.268–0.481 on clustered data; 4-bit packed codes lose accuracy at the low end. With the native gather enabled, SQ is still ~4–7× slower than optimized exact at 128-d (at 1M: 80.8 / 113.6 ms vs 17.2 / 15.8 ms); without the helper it is ~legacy speed (the entire huge speedup vs legacy depends on the optional C gather). Cost/benefit is index memory (64 B/vector 4-bit or 128 B 8-bit vs 512 B raw for 128-d; 137.00 MB packed at 1M for SQ8), but the engine keeps raw vectors for exact search/cosine zero detection, so total memory does not drop (649.00 MB at 1M) unless a deployment drops the store (no engine mode supports that). There is no IVF-SQ variant; incremental codes use fixed ranges until rebuild; SQ4 was not measured at 1M.
- **Optional native helper limits.** Built locally with the system compiler into an ignored directory; not committed and not built in CI (pure fallback is tested). It implements only the Euclidean scan and PQ/SQ gathers (plain C99, no Python/NumPy C API, no SIMD hand-tuning, no fast-math); cosine/dot/IVF/LSH/HNSW stay pure NumPy/Python. Missing compiler/library fails cleanly to fallback (`build` command exits 1 with a message; search still works), `VECTORFORGE_DISABLE_NATIVE=1` forces fallback, and `VECTORFORGE_NATIVE_LIB` can point at an explicit library. Native/fallback score differences are floating-point noise (max measured 1.57e-6) and IDs match in tests.
- **Persistence caveats.** No checksum: structural corruption and truncation are rejected, silent bit flips are not detected. RNG state is not saved: HNSW post-load incremental insertion uses the seeded RNG from its initial state (reproducible from the seed, not identical to continuing an unsaved process); LSH hyperplanes depend only on seed/params, so existing signatures remain valid. Ties may yield a different subset/order in HNSW than exact search. Metadata/alive live in the JSON header (linear size, no index).
- **Process/concurrency limits.** Single-process, in-memory, CPU-only; no mmap, GPU or multi-process. `search_batch` provides read-only concurrency with a fresh `ThreadPoolExecutor` and no lock: mutations must not race a batch. HNSW/LSH measurements show the GIL still limits thread scaling (HNSW regresses with workers); exact/IVF gain most from BLAS/NumPy releasing it.
- **Dataset/demo scope.** Benchmark scale evidence is synthetic 128-d **cosine** data (clustered + isotropic Gaussian) on one Apple M4, up to 1M vectors; all three metrics have correctness/recall tests, and optimization rows also measure dot/Euclidean at 10k/100k, but no embedding-dataset or other-dimensionality scale study is committed. The 1M run is a single untuned pass with no repeats, excludes HNSW (build extrapolation), runs SQ8 only (no SQ4), has no parameter sweeps, uses the native helper for IVF-PQ/SQ paths, and records no 1M pure-fallback timing (100k fallback reference only); peak RSS 6.98 GiB and packed memory totals exclude Python object overhead. The TF-IDF and web demos use 16 documents (135-d), the semantic demo uses 26 original documents with an optional downloaded MiniLM model, and the web UI is a local Flask demo (not production, fixed corpus/index parameters, live latency is not a benchmark claim).
- **Future ideas:** tombstone compaction/purge with a documented re-add policy, metadata indexes, dedicated LSH/SQ parameter-sweep benchmarks plus tuning, a faster/native HNSW path, IVF-SQ or other hybrid variants, checksums, safe read/write concurrency, and larger or real-embedding evaluation.
