# VectorForge — Design & Engineering Notes

VectorForge is a vector search engine built from scratch for the ACM Student Chapter IIT Roorkee problem statement. It stores vectors with unique string identifiers, computes Cosine / Dot / Euclidean metrics itself, answers exact queries by brute-force scan, and accelerates queries with an HNSW approximate index built on top of the same storage. Everything is importable as a Python library or usable from a command line; indexes round-trip through a single binary file.

---

## 1. Goals and constraints

- **From-scratch core.** Storage, all three metrics, exact search, HNSW graph construction/search, persistence, and the retrieval demo are written in this repository. No `faiss`, `hnswlib`, `annoy`, `nmslib`, `scann`, `usearch`, `chromadb`, `sklearn.neighbors`, `scipy.spatial.distance`, or `sklearn.cluster`.
- **NumPy boundary.** NumPy is used as a *basic numerical helper only*: float32 array storage, matrix-vector products (`@` / `np.dot`) for distance evaluation, norms (`np.linalg.norm`), element-wise arithmetic for brute-force scoring, and `np.argpartition`/`np.lexsort` for top-k selection. The HNSW heaps, graph, search loops and neighbour selection are pure Python. The metric definitions live in `vectorforge/metrics.py` as pure-Python loops and are tested against the vectorised paths used for speed.
- **Readable algorithms.** Files are small and named after their job; tricky invariants are documented in the code.
- Only Python ≥ 3.10 and NumPy are needed for the core. Matplotlib is only required to regenerate benchmark plots.

## 2. Architecture and repository layout

![VectorForge architecture](docs/architecture.png)

The engine is layered so the interfaces stay thin:

- **Interfaces** — `cli.py`, the importable library, the demo app and the benchmark harness all go through `VectorForge`.
- **Facade** (`engine.py`) — owns `VectorStore`, `BruteForceIndex` and an optional ANN index (`HnswIndex`, `IvfFlatIndex` or `IvfPqIndex`); routes queries (`exact` / `ann` / `auto`), keeps the active index in sync on inserts, and implements `.vf` save/load.
- **Core structures** — `VectorStore` owns ids ↔ rows, validation and float32 storage; `BruteForceIndex` is the exact baseline; `HnswIndex` is the layered graph index; `IvfFlatIndex` is the inverted-file index with a k-means coarse quantizer; `IvfPqIndex` adds residual Product Quantization (`ProductQuantizer`) to IVF. All indexes read row vectors from the store.
- **Foundations** — `metrics.py` (pure-Python metric definitions), the persistence format, and NumPy used only for basic numerical helpers.

Source of the diagram: [`docs/make_architecture.py`](docs/make_architecture.py) (regenerates `docs/architecture.png` and `.svg`). Editable Mermaid version:

```mermaid
flowchart TB
    subgraph IF["Interfaces"]
        CLI["CLI · cli.py"]
        API["Python API / library"]
        DEMO["Demo app · examples/document_search.py"]
        BENCH["Benchmarks · bench/benchmark.py"]
    end
    ENGINE["VectorForge facade · engine.py"]
    STORE["VectorStore · store.py"]
    BRUTE["BruteForceIndex · brute.py"]
    HNSW["HnswIndex · hnsw.py"]
    IVF["IvfFlatIndex · ivf.py"]
    IVFPQ["IvfPqIndex · ivfpq.py"]
    PQ["ProductQuantizer · pq.py"]
    subgraph FOUND["Foundations"]
        METRICS["metrics.py · pure Python"]
        PERSIST["Persistence · single .vf file"]
        NUMPY["NumPy · basic helpers only"]
    end
    CLI & API & DEMO & BENCH --> ENGINE
    ENGINE --> STORE
    ENGINE --> BRUTE
    ENGINE --> HNSW
    ENGINE --> IVF
    ENGINE --> IVFPQ
    BRUTE --> STORE
    HNSW --> STORE
    IVF --> STORE
    IVFPQ --> STORE
    IVFPQ --> PQ
    STORE & BRUTE & HNSW --> METRICS
    STORE & BRUTE & HNSW & IVF & IVFPQ --> NUMPY
    ENGINE & STORE & HNSW & IVF & IVFPQ --> PERSIST
```

### Repository layout

| Path | Purpose |
| --- | --- |
| `docs/architecture.{png,svg}` | Architecture diagram (+ `docs/make_architecture.py` generator) |
| `vectorforge/metrics.py` | Pure-Python dot, Euclidean, cosine; score/distance conversions |
| `vectorforge/store.py` | `VectorStore`: append-only float32 vectors + id ↔ row map; validation; binary save/load |
| `vectorforge/brute.py` | `BruteForceIndex`: exact top-k scan, the correctness baseline |
| `vectorforge/hnsw.py` | `HnswIndex`: HNSW graph, insertion, search, adjacency serialisation |
| `vectorforge/ivf.py` | `IvfFlatIndex`: from-scratch k-means++/Lloyd quantizer, inverted lists, probing |
| `vectorforge/pq.py` | `ProductQuantizer`: subspace k-means codebooks, encode/reconstruct, ADC lookup tables |
| `vectorforge/ivfpq.py` | `IvfPqIndex`: IVF-Flat + residual Product Quantization (compressed codes) |
| `vectorforge/engine.py` | `VectorForge` facade: store + exact + optional HNSW/IVF/IVF-PQ + single-file save/load |
| `vectorforge/cli.py` | `python -m vectorforge` command-line interface |
| `tests/` | `unittest` suite (metrics, store, exact search, HNSW, IVF, PQ/IVF-PQ, persistence, CLI) |
| `bench/benchmark.py` | Reproducible HNSW scale + parameter-sweep benchmarks and plots |
| `bench/ivf_benchmark.py` | Reproducible IVF-Flat scale + nprobe/nlist sweep benchmarks and plots |
| `bench/ivfpq_benchmark.py` | Reproducible IVF-PQ scale + nprobe/subquantizer/centroid sweep benchmarks and plots |
| `bench/results/` | Committed experiment outputs (`*.json`, `*.csv`, `*.png`, `environment.json`) |
| `examples/document_search.py` | FR10 demo: TF-IDF document retrieval using the engine |

## 3. Data model and API conventions

`VectorStore(dim, metric)` holds:

- `dim`: positive integer, validated at construction and on every insert/load.
- `metric`: one of `cosine`, `dot`, `euclidean`.
- `ids`: list of unique non-empty strings; duplicate ids raise `DuplicateIDError` and leave the store unchanged (single `add` and atomic `add_batch`).
- vectors stored as float32 in a growable `(capacity, dim)` buffer; `NaN`/`inf` and shape mismatches are rejected before commit.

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
- **Ties:** exact search breaks ties by ascending row index (insertion order). HNSW uses its own deterministic tie order in heaps; because it may not visit every tied node, the *set* of tied results can differ from exact search. Cosine/euclidean ties mostly occur for zero-score or duplicate vectors.
- Cosine with a zero query returns every result with score 0.0 (defined instead of NaN). Cosine with a zero stored vector scores 0.0 against any query; the index treats its distance as 1.0.

**Rows are append-only.** HNSW refers to vectors by row position, so vectors are never moved or deleted. Deletion is a documented non-goal for this version (see §11).

## 4. Metrics (from scratch)

`vectorforge/metrics.py` implements, in pure Python over sequences:

- `dot(a, b) = Σ aᵢ·bᵢ`
- `euclidean(a, b) = √Σ (aᵢ − bᵢ)²`
- `cosine_similarity(a, b) = dot(a, b) / (‖a‖·‖b‖)`, with `0.0` when either norm is 0.

All three validate equal lengths. `metric_score` dispatches by name; `metric_distance` gives the internal ordering distance. Complexity O(d) time, O(1) extra space.

The exact search and HNSW compute the same quantities with NumPy operations on float32 rows (documented in §5–§6); tests (`tests/test_brute.py`) compare vectorised results against the pure-Python reference for all metrics.

## 5. Exact search (`BruteForceIndex`)

For a query `q` (validated and cast to float32):

1. Score every stored row vectorised:
   - dot: `vectors @ q`
   - cosine: `dots / (row_norms * ‖q‖)` with zero denominators mapped to 0.0, clamped to [-1, 1] to hide float32 overshoot
   - euclidean: `√(Σ (vᵢ − q)²)` row-wise
2. Keep the best `k = min(k, n)` rows with `np.argpartition` on the direction-correct key, sort them with `np.lexsort` (score then row index) for deterministic output, and map rows to ids.

- **Time:** O(n·d) scoring per query; O(n) average selection. **Space:** O(n·d) vectors, O(n) temporary scores.
- This is the ground truth for Recall@K and latency speedup. It is vectorised through BLAS, so in pure Python it is a strong baseline at small n.

## 6. ANN indexes

Two ANN algorithms are implemented from scratch over the shared `VectorStore`:

- **HNSW** (`HnswIndex`) — a hierarchical navigable small-world graph (Malkov & Yashunin, arXiv:1603.09320).
- **IVF-Flat** (`IvfFlatIndex`) — an inverted-file index whose cells come from a from-scratch k-means quantizer.

An engine attaches one ANN index at a time (`build_index(index_type="hnsw" | "ivf")`); rebuilding with the other type replaces it. Both indexes expose the same protocol: `build`, `insert_row`, `search`, `meta`, `memory_bytes`, and binary state serialisation.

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
3. Scan the rows in the `nprobe` best cells. If those cells contain fewer than `k` rows, probe further cells in rank order until at least `k` candidates exist or every cell has been probed. Candidate rows are concatenated and sorted so tie-breaking is deterministic.
4. Score the candidates with the exact metric (`score_vectors`) and return the `select_top_k` best with the store's score convention.

With `nprobe >= nlist` every row is scanned and results (ids, scores and tie order) are identical to exact search — tested for all three metrics.

#### Incremental insertion

`insert_row(row)` assigns the new row to the nearest existing centroid (same metric ordering) and appends it to that inverted list; centroids are not retrained until `build()` is called again. An index built over an empty store has no centroids; the first `insert_row` then trains on the rows present so far (tested). Build rebuilds `labels` and `_lists` from scratch.

#### Complexity (d = dimension, k = clusters ≤ nlist, N = vectors)

- **Space:** centroids O(k·d) + labels O(N) + inverted lists O(N) row ids. For N = 100,000, k = 64, d = 128: 0.03 MB + 0.4 MB + 0.8 MB ≈ 1.23 MB (vs 62 MB for HNSW, whose index bytes include the normalised copy of the vectors).
- **Build:** k-means++ seeding O(k·N·d); each Lloyd iteration O(N·k·d) for assignment plus O(k·N·d) for the means; total O(kmeans_iters·N·k·d). Measured: 0.35 s for 100,000 × 128 with 20 iterations.
- **Query:** O(k·d) to rank centroids + expected O((nprobe·N/k)·d) for scanning probed cells, plus selection. `nprobe` is the recall/latency knob; `nlist` trades coarse-quantizer precision against per-list scan size and memory.

#### Serialisation

`IvfFlatIndex.meta()` stores `{type: "ivf", nlist, clusters, nprobe, kmeans_iters, seed}`. `write_state` appends a `uint32` cluster count, `clusters × dim` float32 centroids, and `count` uint32 labels. `from_state` validates the metadata, cluster count (`0` for an empty store, otherwise `1 ≤ clusters ≤ min(nlist, n)`), centroid finiteness, full byte reads and label ranges, then rebuilds the inverted lists. RNG state is not saved (same caveat as HNSW).

### 6.3 IVF-PQ (`IvfPqIndex`) and Product Quantization (`ProductQuantizer`)

IVF-PQ combines the IVF coarse quantizer with Product Quantization of residuals (standard IVF-PQ with Asymmetric Distance Computation, ADC). It is the compressed, high-memory-saving option in VectorForge.

#### Parameters

| Name | Default | Meaning |
| --- | --- | --- |
| `nlist` | 64 | coarse k-means cells (effective clusters = `min(nlist, n)`) |
| `nprobe` | 8 | coarse cells probed per query (can extend to collect `k` candidates) |
| `n_subquantizers` (`M`) | 8 (benchmarks use 16) | number of PQ subspaces; **must divide `dim`** |
| `n_centroids` (`ksub`) | 256 | codebook centroids per subspace (≤ 65535; codes are `uint8` for ≤256 else `uint16`) |
| `kmeans_iters` | 20 | max Lloyd iterations for the coarse quantizer |
| `pq_kmeans_iters` | 10 | max Lloyd iterations per PQ subspace |
| `seed` | 42 | seed for coarse k-means and subspace k-means (subspace `m` uses `seed + 7919*m`) |

#### Training and encoding

- **Effective space:** for `cosine` the stored rows are L2-normalised (zero rows stay zero) so inner products equal cosine similarity; for `dot`/`euclidean` the raw rows are used.
- **Coarse quantizer:** `ivf.kmeans` trains up to `min(nlist, n)` centroids on the effective rows and assigns each row a cell label. Rows are grouped into inverted lists.
- **Residual PQ:** residual `r_i = x_eff_i - centroid[label_i]`. `ProductQuantizer.train` splits the residual dimension into `M` contiguous subspaces of size `dim/M`; each subspace trains its own k-means++/Lloyd codebook with up to `min(n_centroids, n)` centroids (padded with the last trained centroid if fewer are needed; padded entries are never selected by argmin). `encode` assigns each residual subspace a code (argmin squared L2); codes are stored as `(n, M)` `uint8` or `uint16` arrays.
- **ADC scoring:** `lookup_tables(query_sub, mode)` builds an `(M, n_centroids)` table of squared-L2 distances (`"l2"`) or dot products (`"dot"`) between query subspaces and codebook entries; `apply_tables` sums the table entries selected by a row's codes. `reconstruct(codes)` decodes a code back to an approximate residual. All PQ operations are written here over NumPy matrix products; no quantization library is used.
- **Empty/small inputs:** an empty store yields an untrained PQ and no centroids; the first incremental insert then trains on the rows present. `n_centroids` may exceed the number of rows without error.

#### Query

1. Validate the query; for `cosine` normalise it (zero query flagged).
2. Rank coarse centroids by squared L2 distance between the effective query and centroids (consistent with k-means assignment); probe the nearest `nprobe` cells, extending only if fewer than `k` candidates were collected.
3. For each probed cell `l`, score candidate codes by ADC:
   - `euclidean`: query residual `q_eff - centroid[l]` with `"l2"` tables → `sqrt(max(0, sum))` returned as the L2 score;
   - `dot`: `dot(q_eff, centroid[l]) + apply_tables(dot tables for q_eff, codes)`;
   - `cosine`: same form as dot in the unit-vector space, clamped to [-1, 1]; a zero query scores every candidate 0.0, and stored zero rows score 0.0.
4. Return Top-K in the metric's direction with deterministic row-order tie-breaking.

#### Incremental insertion

`insert_row(row)` computes the effective vector, finds the nearest existing coarse centroid by squared L2, encodes its residual with the trained PQ, appends the label/code and adds the row id to the cell's list. Centroids/codebooks are not retrained until `build()` is called again; an index built empty trains on the first rows when they arrive.

#### Complexity (d = dimension, M = n_subquantizers, K = n_centroids, k = coarse clusters, N = vectors)

- **Space:** coarse centroids O(k·d) + labels O(N) + inverted-list row ids O(N) + codes O(N·M·itemsize) + codebooks O(M·K·(d/M)) = O(K·d). For N=100k, d=128, M=16, K=256: codes 1.6 MB, codebooks 131 KB, coarse centroids 32 KB, labels 0.4 MB, lists 0.8 MB → index 3.06 MB (vs 1.23 MB IVF-Flat, ~62 MB HNSW). Raw float32 vectors remain in the store (51.2 MB at 100k) for exact search.
- **Build:** coarse k-means O(kmeans_iters·N·k·d) + PQ training O(pq_kmeans_iters·N·K·d) + encoding O(N·K·d) (matrix products). Measured 11 s at 100k × 128 with `M=16, K=256`.
- **Query:** O(k·d) centroid ranking + per-probe table construction O(K·d) (L2 tables per cell for Euclidean; dot tables once) + O(nprobe·(N/k)·M) code lookups/ADC, plus selection.
- **Compression:** `M` bytes/vector for `uint8` codes (e.g. 16 B vs 512 B raw 128-d float32 = 32×) or `2M` for `uint16`.

#### Serialisation

`IvfPqIndex.meta()` stores `{type: "ivf_pq", nlist, clusters, nprobe, n_subquantizers, n_centroids, kmeans_iters, pq_kmeans_iters, seed, code_dtype}`. `write_state` appends a `uint32` cluster count, coarse centroids, uint32 labels, the `(count, M)` codes, and (if non-empty) the PQ codebooks. `from_state` validates metadata, cluster count, centroid finiteness, label ranges, code ranges (`< n_centroids`), code dtype and codebook finiteness, then rebuilds the inverted lists (and the cosine zero-row mask from the store). Empty IVF-PQ files skip the codebook bytes. RNG state is not saved; same caveat as HNSW/IVF-Flat.

## 7. Persistence (single `.vf` file)

`VectorForge.save(path)` writes atomically (temporary file in the same directory + `os.replace`) and `VectorForge.load(path)` returns a fully reconstructed engine.

All little-endian, format version 3 (`VectorForge.load` still accepts version-1 HNSW-only and version-2 HNSW/IVF files):

1. Magic `VFORGE1\n` (9 bytes).
2. `uint64` header length.
3. UTF-8 JSON header:
   ```json
   {"format": "vectorforge", "version": 3, "dim": 128, "metric": "cosine",
    "count": 10000, "ids": ["v0", "..."],
    "hnsw": null | {"M":16, "ef_construction":200, "ef_search":50, "seed":42,
                    "heuristic":true, "entry_point":123, "max_level":3,
                    "levels":[...]},
    "ivf":  null | {"type":"ivf","nlist":64,"clusters":64,"nprobe":8,
                    "kmeans_iters":20,"seed":7},
    "ivf_pq": null | {"type":"ivf_pq","nlist":64,"clusters":64,"nprobe":8,
                    "n_subquantizers":16,"n_centroids":256,"kmeans_iters":20,
                    "pq_kmeans_iters":10,"seed":7,"code_dtype":"uint8"}}
   ```
4. `count × dim` float32 vectors.
5. Index state, at most one of the three (more than one non-null is rejected on load):
   - `"hnsw"` present: for each node in row order, for each layer `0..levels[node]`, a `uint32` neighbour count followed by that many `uint32` neighbour row ids.
   - `"ivf"` present: a `uint32` cluster count, `clusters × dim` float32 centroids, then `count` `uint32` row → cluster labels.
   - `"ivf_pq"` present: a `uint32` cluster count, `clusters × dim` float32 coarse centroids, `count` `uint32` labels, `count × n_subquantizers` codes (`uint8` or `uint16`), then (only if non-empty) `n_subquantizers × n_centroids × sub_dim` float32 PQ codebooks.

Load-time validation includes: magic, format/version (`1`, `2` or `3`), metric, dim/count/id consistency, unique non-empty ids, finite vectors, full byte reads, at most one index present. HNSW checks: level list length and range, entry point existence and `levels[entry_point] == max_level`, neighbour count bound (`≤ 2M`), neighbour ids in range, no self-links and no duplicates within a list. IVF checks: metadata fields, cluster count (`0` when empty, otherwise `1 ≤ clusters ≤ min(nlist, n)`), cluster-count consistency with metadata, centroid finiteness, label ranges. IVF-PQ additionally checks metadata fields, cluster-count consistency, centroid finiteness, label ranges, code dtype and code ranges (`< n_centroids`), and PQ codebook finiteness/shape. Corrupt/truncated/foreign files raise `ValueError`. On load the HNSW normalised buffer, IVF inverted lists, or IVF-PQ inverted lists (and cosine zero-row mask from the store) are rebuilt from the validated state.

`VectorStore.save/load` use an analogous standalone format with magic `VFSTORE1\n`. Neither format has a checksum yet (see §11).

## 8. Interfaces

### Library

```python
from vectorforge import VectorForge
engine = VectorForge(dim=3, metric="cosine", M=16, ef_construction=200, ef_search=50)
engine.add("a", [1, 0, 0])
engine.add_batch([("b", [0, 1, 0]), ("c", [1, 1, 0])])
engine.search_exact([1, 0, 0], k=2)        # [("a", 1.0), ("c", 0.707...)]
engine.build_index()                       # HNSW (default)
engine.search_ann([1, 0, 0], k=2)          # HNSW search
engine.build_index("ivf", nlist=64, nprobe=8, kmeans_iters=20)  # IVF-Flat replaces it
engine.search_ann([1, 0, 0], k=2, nprobe=4) # IVF search (probe override)
engine.build_index("ivf_pq", nlist=64, nprobe=8, n_subquantizers=8, n_centroids=256)  # IVF-PQ replaces it
engine.search_ann([1, 0, 0], k=2, nprobe=4) # IVF-PQ search
engine.search([1, 0, 0], k=2, mode="auto") # ANN if built, else exact
engine.save("db.vf"); loaded = VectorForge.load("db.vf")
```

### CLI (`python -m vectorforge …` or console script `vectorforge`)

```
create   db.vf --dim 128 --metric cosine [--M 16 --ef-construction 200 --ef-search 50 --seed 42]
add      db.vf --id a --vector "[1, 2, 3]"
add-batch db.vf --vectors data.npy --ids ids.txt
build    db.vf [--type hnsw|ivf|ivf_pq] [--M 16 --ef-construction 200 --ef-search 50 --seed 42]
         [--nlist 64 --nprobe 8 --kmeans-iters 20]
         [--n-subquantizers 8 --n-centroids 256 --pq-kmeans-iters 10]
search   db.vf --vector "[1, 2, 3]" [-k 10] [--mode auto|exact|ann] [--ef-search N] [--nprobe N]
info     db.vf
```

Output is JSON (one object per invocation); errors go to stderr with exit code 1. `create` refuses to overwrite an existing file. Adding to an indexed database updates the active index incrementally (HNSW graph, IVF lists, or IVF-PQ labels/codes) and persists it. `--ef-search` is accepted only for HNSW indexes and `--nprobe` only for IVF/IVF-PQ indexes; mismatches are rejected with an explanatory error. For IVF-PQ, `dim` must be divisible by `n_subquantizers`.

## 9. Benchmarks

Benchmark harnesses: `bench/benchmark.py` (HNSW), `bench/ivf_benchmark.py` (IVF-Flat) and `bench/ivfpq_benchmark.py` (IVF-PQ / PQ); raw outputs and plots in `bench/results/`. Everything is synthetic and seeded, so the runs are fully reproducible offline.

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

### Results

Run on Apple M4 (10 cores), macOS 27.4 arm64, Python 3.14.7, NumPy 2.5.2 (see `bench/results/environment.json`; timestamp 2026-12-21T16:32:22Z). Raw outputs: `bench/results/scale.{json,csv}`, `sweep_ef.{json,csv}`, `sweep_M.{json,csv}`, `sweep_ef_construction.{json,csv}` and the three plots.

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

- **Exact is BLAS-vectorised, HNSW is Python.** The O(N·d) baseline is a single BLAS matvec for cosine/dot and a vectorised diff for Euclidean; HNSW performs Python-level heap/graph work and tiny matvecs per expansion. This explains speedup < 1 at N ≤ 10k and why speedup only becomes large at 100k. A native-extension HNSW would shift the crossover point, but that is not implemented.
- **Data difficulty dominates recall.** Clustered data (embedding-like structure) is easy: Recall@10 ≈ 1.0 even at 100k (`ef=100` gives 0.932; `ef=80` at 10k gives 1.000). Isotropic Gaussian 128-d is the hard regime: NN distances concentrate, and recall drops to 0.309 at 100k with the default parameters. The 10k sweeps confirm recall is not saturated for Gaussian: M=32 gives 0.938 (at 1.15 ms vs exact 0.40 ms), `ef_search=320` gives 0.973 (at 2.50 ms). Raising both at 100k would trade speed for recall; we did not run that additional scale point, so we make no claim about its exact latency.
- **Memory** grows linearly in N (total 1.14 MB → 11.3 MB → 113.2 MB). For cosine the index doubles the vector footprint (normalised copy); storing a normalised store in place of raw vectors would remove that copy and is a straightforward next optimisation.
- **Timing variance.** This is a single warm-up + 100-query timing on a laptop. Recall is deterministic given data/seed; latency figures vary by roughly 10–25% between runs (see efc sweep and exact_ms fluctuations 0.39–0.55 ms at 10k). Treat small latency differences (< ~15%) as noise and large ratios (e.g. 7.06×, M-sweep memory deltas) as signal.
- **Only cosine is benchmarked at scale.** All three metrics are tested for correctness and recall in `tests/`, but scale/parameter experiments cover cosine. Euclidean/dot performance is expected to differ (Euclidean uses a diff+einsum path; dot avoids normalisation), but no claims are made without measurements.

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

- **Build and memory:** IVF-Flat is dramatically cheaper to build and smaller than HNSW on the same data: 0.35 s and 1.23 MB index at 100k vs 112–209 s and ~62 MB for HNSW. Its build cost is dominated by BLAS k-means iterations; HNSW's is Python-level graph insertion.
- **Clustered data:** with k-means cells aligned to the true clusters, IVF reaches Recall@10 = 1.000 at every measured size with `nprobe=8`. At 10k, `nprobe=1` already gives 0.982 recall at 8.69× speedup and `nprobe=2` gives 1.000 at 7.08×. It also wins at small N (1.37–1.46× at 1k) because the coarse ranking plus short candidate scan is cheap in NumPy, while HNSW's per-node Python heap work dominates.
- **Gaussian data:** with 64 Voronoi cells and `nprobe=8`, recall is only 0.36–0.38 because true nearest neighbours are scattered across many cells. Recall climbs to 0.807 at `nprobe=32` and 1.000 at `nprobe=64` (all cells), where it is slower than exact search because the full scan now includes probing/ranking overhead.
- **`nlist` trade-off:** with `nprobe` fixed at 8 on gaussian, more cells make each scan smaller (latency 0.426 → 0.093 ms) but probe a smaller fraction of cells (recall 0.727 → 0.257), while build time and index memory grow. `nlist` and `nprobe` therefore trade recall against latency/build/memory in opposite directions.
- **Cross-algorithm picture at 100k (cosine):** HNSW gives 0.735 ms at 0.932 recall on clustered and 1.48 ms at 0.309 recall on gaussian; IVF at `nprobe=8` gives 1.75 ms at 1.000 recall on clustered and 1.78 ms at 0.370 recall on gaussian. IVF's defaults are far cheaper to construct; HNSW's parameter sweeps reach higher Gaussian recall at 10k. Timing caveats from above apply; recall values are deterministic.

### IVF-PQ benchmarks (`bench/ivfpq_benchmark.py`)

Same protocol as above (cosine, 128-d, K=10, 100 queries, 5-query warm-up, data seed 42, index seed 7), main IVF-PQ config: `nlist=64`, `nprobe=8`, `n_subquantizers=16`, `n_centroids=256`, `kmeans_iters=20`, `pq_kmeans_iters=10`. Run: `python3 -m bench.ivfpq_benchmark` (~35 s). Outputs: `bench/results/ivfpq_scale.{json,csv}`, `ivfpq_sweep_nprobe.{json,csv}`, `ivfpq_sweep_subquantizers.{json,csv}`, `ivfpq_sweep_centroids.{json,csv}`, and `ivfpq_*.png`.

#### IVF-PQ scale (`nlist=64`, `nprobe=8`, `n_subquantizers=16`, `n_centroids=256`)

| Dataset | N | Build (s) | Exact (ms/q) | IVF-PQ (ms/q) | Speedup | Recall@10 | Index (MB) | Codes/vec | Compression | Total (MB) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| clustered | 1,000 | 0.12 | 0.059 | 0.195 | 0.30× | 0.758 | 0.19 | 16 B | 32× | 0.70 |
| clustered | 10,000 | 0.89 | 0.407 | 0.294 | 1.38× | 0.165 | 0.45 | 16 B | 32× | 5.57 |
| clustered | 100,000 | 11.07 | 4.876 | 1.466 | 3.33× | 0.022 | 3.06 | 16 B | 32× | 54.26 |
| gaussian | 1,000 | 0.11 | 0.057 | 0.188 | 0.30× | 0.347 | 0.19 | 16 B | 32× | 0.70 |
| gaussian | 10,000 | 0.88 | 0.407 | 0.289 | 1.41× | 0.212 | 0.45 | 16 B | 32× | 5.57 |
| gaussian | 100,000 | 10.88 | 4.933 | 1.213 | 4.07× | 0.151 | 3.06 | 16 B | 32× | 54.26 |

Index memory = coarse centroids + labels + inverted-list row ids + PQ codes + codebooks. At 100k: codes 1.6 MB, codebooks 131 KB, coarse centroids 32 KB, labels 0.4 MB, lists 0.8 MB (index 3.06 MB). "Total" adds the full float32 store (51.2 MB), which the engine keeps for exact search and for a future exact-reranking pass. Compression compares M=16 bytes of code per 128-d vector with 512 bytes of float32 raw vector.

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

- **Compression vs recall.** With 16-byte codes (32× smaller than float32 vectors) the index is 3.06 MB at 100k (vs 1.23 MB IVF-Flat and ~62 MB HNSW) and builds in ~11 s (vs 112–209 s HNSW). Pure ADC recall is much lower: gaussian 0.212 at 10k / 0.151 at 100k; clustered 0.758 at 1k → 0.165 at 10k → 0.022 at 100k.
- **Why clustered data collapses:** k-means recovers the true clusters, but within-cluster top-10 margins shrink as the cluster population grows; PQ quantization error swamps them. Extra probes do not help at 10k clustered (recall flat 0.165 for `nprobe=2..64`) — the bottleneck is code error, not missed cells. Gaussian recall rises with `nprobe` (0.082→0.321) and with capacity (`M` 8→32: 0.110→0.327; `n_centroids` 16→256: 0.085→0.212), each at more build time, memory and latency.
- **Memory accounting caveat:** the index's compressed state is tiny, but `VectorStore` still retains raw float32 rows (needed for exact search), so total memory in the table includes 51.2 MB at 100k. A deployment that relies solely on IVF-PQ could drop raw vectors after building; a future exact-reranking pass would instead use them deliberately.
- **Latency:** at 100k, IVF-PQ is 1.21–1.47 ms (3.3–4.1× faster than exact). Higher `nprobe` on gaussian buys recall only to 0.321 at 2.4 ms (slower than exact at 10k); `nprobe=8` is a reasonable default.
- **Next improvement:** exact reranking of top ADC candidates (using the stored raw vectors) is not implemented; capacity sweeps show that more PQ subspaces/centroids raise recall at modest index-memory cost and should be the first tuning knob.

## 10. Correctness evidence

- `tests/` (97 tests, stdlib `unittest`): metrics vs hand-computed values, zero-vector cosine, dimension mismatches; store validation, duplicate ids, atomic batches, capacity growth, save/load and corruption; brute force against the pure-Python reference for all metrics, ordering, ties, k edge cases, zero query; HNSW recall ≥ 0.95 against brute force on clustered data for all metrics, self-query top-1, determinism, incremental insert, k/ef edge cases, parameter validation, heuristic on/off; IVF probe-all identical to exact for all metrics, recall with few probes, self-query top-1, effective-cluster clamping (`nlist > n`), k/nprobe edge cases, empty build then incremental insert, incremental add/add_batch, determinism (centroids/labels/results), duplicates and zero vectors, direct k-means determinism, parameter/query validation, metadata/memory; PQ codebook training/encoding/reconstruction, ADC lookup-table and sum correctness, determinism, padded codebooks when n < centroids, `uint16` codes (>256 centroids), PQ binary serialisation; IVF-PQ exact ids/scores when residuals are representable (all metrics), high-capacity recall ≥ 0.9 (all metrics), ADC score vs decoded-vector consistency, k/nprobe/query edges, zero-vector cosine rules, empty build + incremental insert, incremental add/add_batch, determinism, parameter/type validation; persistence round-trips for HNSW/IVF/IVF-PQ and empty IVF-PQ, version-1 and version-2 compatibility, continued insertion after load, index-type switching, truncation corruption; CLI workflow end-to-end for HNSW, IVF and IVF-PQ including subprocess entry point.
- Run: `python -m unittest discover -s tests -v`.

## 11. Limitations and future work

- **No deletion yet.** Store is append-only (needed for stable HNSW row ids). Dynamic deletion would need tombstones + result filtering + neighbour re-linking, and periodic compaction.
- **HNSW is pure Python.** Distance evaluation is vectorised (cosine pre-normalisation + batched neighbour expansion), but heap/graph work stays in Python, while the exact baseline is one BLAS call. HNSW only starts winning at larger N (see results). A Cython/C/C++ extension, or storing normalized vectors in place of raw rows for cosine (avoiding the extra buffer), are natural next optimisations.
- **IVF-Flat caveats.** k-means++/Lloyd trains on all vectors (no sampling) and `_update` builds a dense `k × n` indicator matrix, which is fine for 100k × 128 but scales poorly to 10M+ vectors or thousands of clusters. Incremental inserts assign to existing cells without retraining, so distribution shift requires a rebuild. High recall on isotropic Gaussian data needs a large `nprobe`.
- **IVF-PQ caveats.** Pure ADC (no exact reranking) is lossy: at the main config (16-byte codes, 32× compression) recall is low on tight clustered data (0.758 at 1k → 0.165 at 10k → 0.022 at 100k) and modest on Gaussian (0.151 at 100k); raising `n_subquantizers`/`n_centroids`/`nprobe` helps but costs memory, build time and latency. `n_subquantizers` must divide `dim`, incremental inserts do not retrain coarse/PQ codebooks, and k-means training uses dense `k × n` indicator matrices per subspace (same scaling caveat as IVF). Raw float32 vectors remain in `VectorStore` for exact search, so total memory still includes them. Exact reranking of top ADC candidates is not implemented.
- **No checksum in the file format.** Validation catches structural corruption and truncation, not silent bit flips in vectors.
- **RNG state not persisted**, so post-load incremental insertion is deterministic from the seed but not identical to continuing an unsaved process.
- **Ties / duplicate vectors:** ANN may return a different subset/order of tied results than exact search.
- **Single-process, in-memory; CPU only.** No concurrency, mmap, SIMD hand-tuning, or GPU.
- **Brownie points:** implemented — multiple ANN algorithms (HNSW + IVF-Flat + IVF-PQ, all from scratch), incremental insertion (dynamic insertion; deletion still missing), vector compression & quantization (Product Quantization + IVF-PQ), and a measured original optimisation (cosine pre-normalisation + batched neighbour distances, §9 ablation). Not yet implemented: LSH, SQ/scalar quantization, IVF-PQ exact reranking, multithreaded queries, metadata filtering, dynamic deletion, interactive visualisation, 1M+ benchmark. Priorities next: deletion + metadata filtering, IVF-PQ reranking, and a real-world embedding dataset.
- **Dataset scope:** synthetic clustered and Gaussian benchmarks only; no real-world embedding dataset yet (planned: a small real corpus with pretrained embeddings for the demo).
- **Demo video** is still to be recorded and linked in the README (deadline 20 Jan 2027).
