# VectorForge

[![tests](https://github.com/overtough/vectorforge/actions/workflows/tests.yml/badge.svg)](https://github.com/overtough/vectorforge/actions/workflows/tests.yml)

A vector search engine built from scratch in Python — a personal project for exploring how vector indexes work under the hood.

It stores float32 vectors with unique ids and configurable dimensions, keeps per-row JSON metadata and tombstone deletion state, implements Cosine, Euclidean and Dot-Product metrics in pure Python, answers exact Top-K queries with a vectorised brute-force scan, and adds five from-scratch approximate indexes: **HNSW**, **IVF-Flat**, **IVF-PQ** (Product Quantization with ADC and optional exact reranking), **LSH** (random-hyperplane SimHash) and **SQ** (scalar quantization, 4-bit or 8-bit). Metadata filters and deleted rows are handled consistently in every search mode, batch queries can run on worker threads, and hot paths have an optional compiled C helper with a transparent pure-NumPy fallback. Everything is usable as a Python library or JSON CLI, persists to a single `.vf` file (v4; older versions still load) or a standalone `.vfstore` v2 file, and is backed by 222 tests, three demos and reproducible benchmarks up to 1,000,000 vectors.

NumPy is used only as a basic numerical helper; the metrics, k-means, graph search, Product Quantization, LSH, scalar quantization, tombstone/filter semantics and persistence format are implemented in this repository. An optional small C helper (`vectorforge/_native.c`, built locally with `python3 -m vectorforge._native_build`) covers Euclidean scanning and PQ/SQ table gathers and is never required. See [DESIGN.md](DESIGN.md) for architecture, complexity, file format, benchmark methodology and limitations.

---

## Features

- **Storage** (`vectorforge/store.py`): unique string ids, configurable dimension, float32 vectors, per-row JSON metadata, tombstone deletion state (`alive` mask), atomic batch inserts, duplicate/dimension/NaN/metadata rejection, binary `.vfstore` v2 save/load (v1 still loads).
- **Metrics from scratch** (`vectorforge/metrics.py`): cosine similarity, Euclidean distance, dot product — pure Python; explicit zero-vector cosine rule (0.0) and score-direction conventions.
- **Exact search** (`vectorforge/brute.py`): vectorised brute-force Top-K, the ground-truth baseline (ties broken by insertion order). The optimized path scans contiguous rows directly with cached row norms when no tombstones/filter are active; masked scans handle deletions and filters; Euclidean can use the optional native helper.
- **HNSW from scratch** (`vectorforge/hnsw.py`): layered graph, ef construction/search, Algorithm 4 diversity heuristic, cosine row normalisation, incremental insertion, deterministic seeded builds; deletion- and filter-aware searches extend the beam to fill `k` allowed results.
- **IVF-Flat from scratch** (`vectorforge/ivf.py`): k-means++/Lloyd coarse quantizer written from scratch, inverted lists, `nprobe` probing, incremental insertion, deterministic seeded training; probes past deleted/filtered rows and expands when needed.
- **Product Quantization & IVF-PQ from scratch** (`vectorforge/pq.py`, `vectorforge/ivfpq.py`): subspace k-means++/Lloyd codebooks, residual encoding, asymmetric distance computation (ADC) lookup tables, `uint8`/`uint16` codes, incremental encoding, deterministic seeded training, and optional `rerank_k` exact rescoring of the top ADC shortlist against stored raw vectors.
- **LSH from scratch** (`vectorforge/lsh.py`): random-hyperplane SimHash with multiple hash tables, `n_tables`/`hash_bits`/`probe`/`seed` parameters, Hamming-radius bucket probing across tables, exact metric rescoring of candidates, deterministic builds, incremental insertion and fallback to exact search on zero queries, full-radius probes or a candidate shortfall. Cosine uses sign hashing natively; dot and Euclidean are mapped to cosine through exact monotone embeddings for hashing only (candidates are still rescored exactly).
- **Scalar quantization from scratch** (`vectorforge/sq.py`): per-dimension affine `ScalarQuantizer` with 4-bit packed nibbles or 8-bit codes, `SqIndex` asymmetric ADC table scoring for cosine/dot/Euclidean (preserving the zero-vector cosine rules), incremental encoding against the fitted ranges, and persistence.
- **Deletion, metadata and filtering** (`store.py`, `engine.py`, all index classes): `add(..., metadata=...)`, `add_batch` items as `(id, vector)` or `(id, vector, metadata)`, `metadata_of(id)`, tombstone `delete(id)` (returns whether the row was alive; unknown id raises `KeyError`; deleting twice is a no-op), `filter=dict` subset match or `filter=callable(metadata, id)` in every search mode. `len` counts all rows including tombstones; `active_count`/`deleted_count` report the split. Deleted rows are never returned and their ids cannot be re-added.
- **Multithreaded batch search** (`engine.py`, CLI `search-batch`): `search_batch(queries, k, mode, workers=...)` uses stdlib `ThreadPoolExecutor` when `workers >= 2` (serial for `None`/`1`), preserves input order, validates workers, and runs the same filters/overrides as `search`. Searches are read-only and safe concurrently; mutations must not race a batch.
- **Optional native helper and optimizations**: `vectorforge/_native.c` is compiled locally into an ignored shared library (`python3 -m vectorforge._native_build`) and loaded with ctypes; it accelerates the Euclidean scan and PQ/SQ ADC gathers. Missing/disabled (`VECTORFORGE_DISABLE_NATIVE=1`) falls back to pure NumPy/Python. Pure-NumPy work also added cached row norms, contiguous exact scans and shared ADC tables; HNSW was left unchanged after profiling showed no safe meaningful win.
- **Persistence** (`vectorforge/engine.py`, `vectorforge/store.py`): single `.vf` v4 file round-trips vectors, ids, dimension, metric, metadata, alive flags and the active index state (HNSW adjacency, IVF centroids/labels, IVF-PQ centroids/labels/codes/codebooks plus `rerank_k`, LSH hyperplanes/signatures, or SQ codebook/codes); validated load; atomic save; version-1, version-2 and version-3 files still load with empty metadata and all rows alive; v4 files written before LSH/SQ keys existed still load. Standalone `.vfstore` v2 round-trips metadata/alive and still loads v1.
- **Interfaces**: Python library `VectorForge`, CLI `python -m vectorforge` (`create`, `add`, `delete`, `add-batch`, `build`, `search`, `search-batch`, `info`), three demos (TF-IDF, semantic embeddings, Flask UI) and benchmark harnesses.
- **Benchmarks** (`bench/benchmark.py`, `bench/ivf_benchmark.py`, `bench/ivfpq_benchmark.py`, `bench/parallel_benchmark.py`, `bench/optimization_benchmark.py`, `bench/scale_1m_benchmark.py`): 1k / 10k / 100k and 1M vectors, 128-d, two data distributions, Recall@K / latency / build time / memory / speedup, parameter sweeps, IVF-PQ rerank sweep, threaded batch speedup, legacy-vs-optimized ablation, committed raw results and plots.
- **Demo apps**: offline TF-IDF document search (`examples/document_search.py`), pretrained sentence-embedding semantic search (`examples/semantic_search.py`, optional `sentence-transformers`, `all-MiniLM-L6-v2`, 384-d, 26 documents) and a local Flask comparison UI (`web/app.py`) for exact/HNSW/IVF results.

## Architecture

![VectorForge architecture](docs/architecture.png)

Interfaces → `VectorForge` facade (`engine.py`) → core structures (`VectorStore` with metadata/tombstones, `BruteForceIndex`, `HnswIndex`, `IvfFlatIndex`, `IvfPqIndex` + `ProductQuantizer`, `LshIndex`, `SqIndex` + `ScalarQuantizer`) → shared foundations (`metrics.py`, persistence v4/v2, optional native helper, NumPy helpers). Full explanation, editable Mermaid source and per-file layout: [DESIGN.md §2](DESIGN.md#2-architecture-and-repository-layout).

## Quick start

Requirements: Python ≥ 3.10 and NumPy (tested on Python 3.14.7, NumPy 2.5.2, macOS arm64 / Apple M4). Optional extras are declared in `pyproject.toml`: `.[bench]` adds Matplotlib for benchmark plots, `.[web]` adds Flask for the web demo, and `.[demo]` adds `sentence-transformers` for the semantic demo (`requirements-demo.txt` is equivalent for that demo). The core library and tests need only NumPy; the optional native helper needs a C compiler when built.

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
# optional: install the package + `vectorforge` console script
pip install -e .
# optional extras
pip install -e ".[bench]"      # matplotlib (benchmark plots)
pip install -e ".[web]"        # Flask UI (also what CI installs for the full test suite)
pip install -e ".[demo]"       # sentence-transformers (semantic demo; downloads MiniLM on first run)
```

### CLI walkthrough

```bash
python3 -m vectorforge create demo.vf --dim 3 --metric cosine
python3 -m vectorforge add demo.vf --id a --vector "[1, 0, 0]" --metadata '{"color": "red"}'
python3 -m vectorforge add demo.vf --id b --vector "[0, 1, 0]" --metadata '{"color": "blue"}'
python3 -m vectorforge add demo.vf --id c --vector "[1, 1, 0]" --metadata '{"color": "red"}'

python3 -m vectorforge search demo.vf --vector "[1, 0, 0]" -k 2 --mode exact
python3 -m vectorforge search demo.vf --vector "[1, 0, 0]" -k 2 --mode exact --filter '{"color": "red"}'

# tombstone b (deleted rows are never returned, and b cannot be re-added)
python3 -m vectorforge delete demo.vf --id b
python3 -m vectorforge search demo.vf --vector "[1, 0, 0]" -k 5 --mode exact

# HNSW index
python3 -m vectorforge build demo.vf --type hnsw
python3 -m vectorforge search demo.vf --vector "[1, 0, 0]" -k 2 --mode ann

# or replace it with an IVF-Flat index
python3 -m vectorforge build demo.vf --type ivf --nlist 2 --nprobe 1 --kmeans-iters 5
python3 -m vectorforge search demo.vf --vector "[1, 0, 0]" -k 2 --mode ann --nprobe 2

# or an IVF-PQ compressed index (dim must be divisible by n_subquantizers)
python3 -m vectorforge build demo.vf --type ivf_pq --nlist 2 --nprobe 1 --n-subquantizers 1 --n-centroids 2 --kmeans-iters 5 --pq-kmeans-iters 5
python3 -m vectorforge search demo.vf --vector "[1, 0, 0]" -k 2 --mode ann --nprobe 2

# exact reranking for IVF-PQ (rerank_k is stored with the index; old files default to 0)
python3 -m vectorforge build demo.vf --type ivf_pq --nlist 2 --nprobe 1 --n-subquantizers 1 --n-centroids 2 --kmeans-iters 5 --pq-kmeans-iters 5 --rerank-k 2
python3 -m vectorforge search demo.vf --vector "[1, 0, 0]" -k 2 --mode ann --nprobe 2

# or a random-hyperplane LSH index (cosine)
python3 -m vectorforge build demo.vf --type lsh --n-tables 4 --hash-bits 4 --probe 1
python3 -m vectorforge search demo.vf --vector "[1, 0, 0]" -k 2 --mode ann --probe 1

# or 4-bit scalar quantization (8-bit is the default with --bits 8)
python3 -m vectorforge build demo.vf --type sq --bits 4
python3 -m vectorforge search demo.vf --vector "[1, 0, 0]" -k 2 --mode ann

# batch query (JSON list of vectors; worker threads optional)
python3 -m vectorforge search-batch demo.vf --queries '[[1, 0, 0], [0, 1, 0]]' -k 2 --mode exact --workers 2

python3 -m vectorforge info demo.vf
```

For bulk data, `add-batch` reads a `.npy` matrix `(n, dim)` and a text file with one id per line:

```bash
python3 -m vectorforge create big.vf --dim 128 --metric cosine
python3 -m vectorforge add-batch big.vf --vectors vectors.npy --ids ids.txt
python3 -m vectorforge build big.vf --type hnsw --M 16 --ef-construction 200 --ef-search 50
# or: --type ivf --nlist 64 --nprobe 8 --kmeans-iters 20
# or: --type ivf_pq --n-subquantizers 8 --n-centroids 256
```

All CLI commands print JSON; failures print `error: …` to stderr and exit with code 1. `create` refuses to overwrite an existing file. `delete` takes the id positionally or with `--id`; deleting an unknown id is an error while deleting an already-deleted id reports `"already_deleted": true`. Adding vectors to a database that already has an index updates the active index incrementally (HNSW graph, IVF lists, IVF-PQ codes, LSH signatures or SQ codes). Index-specific search overrides are accepted only for their index: `--ef-search` for HNSW, `--nprobe` for IVF/IVF-PQ, `--probe` for LSH; `--filter` is a JSON metadata object. `build` accepts `--rerank-k` for IVF-PQ, `--n-tables`/`--hash-bits`/`--probe` for LSH, and `--bits 4|8` for SQ. `search-batch` accepts `--queries` (a JSON list of vectors) and `--workers`; it does not accept a per-query rerank override.

### Python API

```python
from vectorforge import VectorForge

engine = VectorForge(dim=3, metric="cosine", M=16, ef_construction=200, ef_search=50, seed=42)
engine.add("a", [1, 0, 0], metadata={"color": "red"})
engine.add_batch([("b", [0, 1, 0]), ("c", [1, 1, 0], {"color": "blue"})])  # (id, vector[, metadata])

engine.search_exact([1, 0, 0], k=2)        # [('a', 1.0), ('c', 0.707...)]
engine.search_exact([1, 0, 0], k=2, filter={"color": "red"})   # dict = subset match
engine.search_exact([1, 0, 0], k=2, filter=lambda meta, vid: meta.get("color") == "red")

engine.delete("b")                          # True (tombstone); second delete -> False; unknown id -> KeyError
len(engine), engine.active_count, engine.deleted_count   # (3, 2, 1) - len includes tombstones
engine.metadata_of("a")                     # {"color": "red"} (also works for deleted ids)

engine.build_index()                       # HNSW (default)
engine.search_ann([1, 0, 0], k=2)          # approximate top-k among alive/allowed rows

engine.build_index("ivf", nlist=64, nprobe=8, kmeans_iters=20)  # IVF-Flat replaces it
engine.search_ann([1, 0, 0], k=2, nprobe=4)

engine.build_index("ivf_pq", nlist=64, nprobe=8, n_subquantizers=1, n_centroids=256)  # IVF-PQ replaces it
engine.search_ann([1, 0, 0], k=2, nprobe=4)
engine.build_index("ivf_pq", rerank_k=200)  # exact rescoring of the top max(k, rerank_k) ADC candidates
engine.search_ann([1, 0, 0], k=2, rerank_k=50, filter={"color": "red"})  # per-query override

engine.build_index("lsh", n_tables=8, hash_bits=8, probe=1, seed=42)
engine.search_ann([1, 0, 0], k=2, probe=2)  # Hamming-radius override

engine.build_index("sq", bits=4)            # flat scalar quantization: 4-bit packed or 8-bit codes
engine.search_ann([1, 0, 0], k=2)

engine.search([1, 0, 0], k=2, mode="auto", filter=None)  # ANN if built, else exact
engine.search_batch([[1, 0, 0], [0, 1, 0]], k=2, mode="auto", workers=4)
engine.save("db.vf")
loaded = VectorForge.load("db.vf")         # v4: includes metadata, alive flags, index type/state/params (and rerank_k)
```

Score direction: `cosine` and `dot` are higher-is-better; `euclidean` is lower-is-better. `k == 0`, `k > n`, and empty indexes are handled; invalid dimensions/NaN queries raise `ValueError`. One ANN index is attached at a time; rebuilding with another type replaces it. Defaults: HNSW `M=16, ef_construction=200, ef_search=50, seed=42`; IVF `nlist=64, nprobe=8, kmeans_iters=20`; IVF-PQ `nlist=64, nprobe=8, n_subquantizers=8, n_centroids=256, kmeans_iters=20, pq_kmeans_iters=10, rerank_k=0`; LSH `n_tables=8, hash_bits=8, probe=1, seed=42`; SQ `bits=8`.

`dim` must be divisible by `n_subquantizers` for IVF-PQ. `rerank_k=0` is pure ADC; `rerank_k > 0` selects the top `max(k, rerank_k)` ADC candidates across probed cells (expanding the probe if needed to reach that many allowed candidates) and rescores them exactly with the store metric. Filters are either a dict (every key must be present with an equal value; extra metadata keys are ignored) or a callable `(metadata, id) -> bool`; the alive check runs first, so deleted rows are never passed to a callable, and a filter is combined with the alive mask in every exact/ANN mode. If fewer than `k` allowed rows exist, all allowed rows are returned. In `search_batch`, `workers=None`/`1` runs serially and `workers >= 2` uses a fresh `ThreadPoolExecutor`; results stay in input order and match serial search. Writes (`add`, `add_batch`, `delete`, `build_index`, `save`) must not run concurrently with a batch, and a callable filter must be thread-safe.

## Tests

```bash
python3 -m unittest discover -s tests -v
```

**222 tests** (stdlib `unittest`, no test framework dependency; all green locally). They cover metrics; store validation/atomicity/metadata/tombstones/persistence; brute-force correctness vs the pure-Python reference and deletion/filter semantics; HNSW/IVF/IVF-PQ/LSH/SQ recall, determinism, edge cases, incremental insertion and persistence; IVF-PQ reranking (all metrics, overrides, ties, empty/zero cases, backward compatibility); tombstone + metadata filtering across every index type, metric and mode; v1–v4 `.vf` compatibility and corruption validation; multithreaded `search_batch` ordering/equality/validation and CLI; optional native/fallback agreement and pure-NumPy optimizations; the CLI end-to-end (including delete/filter/lsh/sq/search-batch); the semantic demo with an injected embedder plus a cached-model test; and 13 Flask UI tests. The cached pretrained-model semantic test skips cleanly when `sentence-transformers` or the cached model is unavailable.

CI (`.github/workflows/tests.yml`) runs on Python 3.10, 3.12 and 3.14: it installs `pip install -e ".[web]"` (NumPy + Flask) and runs `python -m unittest discover -s tests -v`. Without the demo extra/model, CI reports 221 passes and 1 skip (the cached-model test); locally with the model cached, all 222 pass. The optional native library is not required: the suite passes with it built, with `VECTORFORGE_DISABLE_NATIVE=1`, and with the library missing. See [DESIGN.md §10](DESIGN.md#10-correctness-evidence).

## Benchmarks

```bash
python3 -m bench.benchmark                 # HNSW full suite (about 8–10 minutes on Apple M4)
python3 -m bench.benchmark --quick         # tiny smoke run
python3 -m bench.ivf_benchmark             # IVF-Flat suite (about 5 seconds)
python3 -m bench.ivf_benchmark --quick     # tiny IVF smoke run
python3 -m bench.ivfpq_benchmark           # IVF-PQ / PQ + rerank sweep (about 1 minute)
python3 -m bench.ivfpq_benchmark --quick   # tiny IVF-PQ smoke run
python3 -m bench.parallel_benchmark        # threaded batch search (about 2–3 minutes)
python3 -m bench.parallel_benchmark --quick
python3 -m bench.optimization_benchmark    # legacy vs fallback vs native ablation (a few minutes)
python3 -m bench.optimization_benchmark --quick
python3 -m bench.scale_1m_benchmark         # full 1M-vector run (~5.6 minutes; default out bench/results_1m)
python3 -m bench.scale_1m_benchmark --quick --out /tmp/vf_scale_quick   # 10k/20-query smoke run
```

Raw outputs (`*.json`, `*.csv`) and plots (`*.png`) are committed under [`bench/results/`](bench/results) and [`bench/results_1m/`](bench/results_1m), with machine/software info in `bench/results/environment.json`, `parallel_environment.json`, `optimization_environment.json` and `bench/results_1m/environment.json`. Protocol and discussion: [DESIGN.md §9](DESIGN.md#9-benchmarks).

> **Timing note.** The HNSW, IVF-Flat and IVF-PQ baseline tables below (plus the earlier HNSW batched-distance ablation) were measured before the optimization pass in commit `289e5b3`. Recall and memory numbers are unchanged, but their `Exact (ms/query)` and all ANN latency/speedup columns are **pre-optimization baseline** values. The optimization benchmark measures legacy (`072abd2`), optimized pure-NumPy fallback and native timings on the same data/seeds; see [Optimization ablation](#optimization-ablation-289e5b3) for current timings, native-vs-fallback effects and cross-algorithm caveats. LSH and SQ evidence also comes from that benchmark and the 1M scale run below.

### Results

**Environment:** Apple M4 (10 cores), macOS 27.4 arm64, Python 3.14.7, NumPy 2.5.2. Protocol: cosine, 128-d, K=10, 100 held-out queries, data seed 42, index seed 7, 5 warm-up queries; `speedup = exact_ms / ann_ms` (>1 means ANN is faster). HNSW main config: `M=16`, `ef_construction=200`, `ef_search=100`; IVF-Flat main config: `nlist=64`, `nprobe=8`, `kmeans_iters=20`; IVF-PQ main config: `nlist=64`, `nprobe=8`, `n_subquantizers=16`, `n_centroids=256`, `kmeans_iters=20`, `pq_kmeans_iters=10`.

#### HNSW: scale — exact brute force vs HNSW

| Dataset | N | Build (s) | Exact (ms/query) | HNSW (ms/query) | Speedup | Recall@10 | Total memory (MB) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| clustered | 1,000 | 0.72 | 0.058 | 0.370 | 0.16× | 1.000 | 1.14 |
| clustered | 10,000 | 8.86 | 0.403 | 0.292 | 1.38× | 1.000 | 11.33 |
| clustered | 100,000 | 112.22 | 5.192 | 0.735 | 7.06× | 0.932 | 113.17 |
| gaussian | 1,000 | 0.59 | 0.056 | 0.486 | 0.12× | 0.998 | 1.14 |
| gaussian | 10,000 | 13.39 | 0.401 | 0.970 | 0.41× | 0.771 | 11.36 |
| gaussian | 100,000 | 209.29 | 6.718 | 1.480 | 4.54× | 0.309 | 113.37 |

HNSW memory is the packed logical footprint (float32 vectors + adjacency + normalised cosine copy); Python object overhead is excluded. At 100k this is 51.2 MB of vectors + 62.0–62.2 MB of index.

#### HNSW: `ef_search` sweep at N=10,000 (`M=16`, `ef_construction=200`)

| `ef_search` | clustered recall | clustered ms | clustered speedup | gaussian recall | gaussian ms | gaussian speedup |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 10 | 0.955 | 0.094 | 4.23× | 0.215 | 0.142 | 2.84× |
| 20 | 0.994 | 0.120 | 3.30× | 0.351 | 0.209 | 1.92× |
| 40 | 0.999 | 0.171 | 2.32× | 0.505 | 0.374 | 1.07× |
| 80 | 1.000 | 0.242 | 1.64× | 0.697 | 0.664 | 0.61× |
| 160 | 1.000 | 0.399 | 1.00× | 0.886 | 1.182 | 0.34× |
| 320 | 1.000 | 0.806 | 0.49× | 0.973 | 2.497 | 0.16× |

#### HNSW: `M` sweep at N=10,000 on gaussian (`ef_construction=200`, `ef_search=100`)

| M | Build (s) | Recall@10 | HNSW (ms) | Index memory (MB) | Total memory (MB) |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 4 | 9.91 | 0.239 | 0.499 | 5.5 | 10.6 |
| 8 | 10.62 | 0.499 | 0.614 | 5.7 | 10.8 |
| 16 | 12.33 | 0.771 | 0.729 | 6.2 | 11.4 |
| 32 | 18.30 | 0.938 | 1.146 | 7.3 | 12.4 |

#### HNSW: `ef_construction` sweep at N=10,000 on gaussian (`M=16`, `ef_search=100`)

| `ef_construction` | Build (s) | Recall@10 |
| ---: | ---: | ---: |
| 50 | 4.69 | 0.718 |
| 100 | 7.31 | 0.758 |
| 200 | 11.73 | 0.771 |
| 400 | 21.08 | 0.778 |

![Recall vs latency](bench/results/recall_vs_latency.png)

![Scaling](bench/results/scaling.png)

![Construction sweeps](bench/results/construction_sweeps.png)

#### HNSW: what the numbers say

These latency and speedup figures are pre-optimization baseline values (the exact scan is now much faster); recall, build and memory conclusions are unaffected. See the optimization benchmark and cross-algorithm notes below.

- **HNSW pays off with scale, not at tiny N.** At 1,000 vectors the vectorised BLAS exact scan (0.06 ms) beats pure-Python graph traversal (0.37–0.49 ms); HNSW only wins once the scan's O(N·d) cost outgrows Python-level graph search (100k: 7.06× on clustered, 4.54× on gaussian).
- **Recall is tunable.** On clustered data `ef_search=10` already gives 0.955 recall at 4.23×; `ef=80` reaches 1.000. On hard isotropic Gaussian data recall rises from 0.215 (`ef=10`) to 0.973 (`ef=320`) as latency rises.
- **Isotropic 128-d Gaussian is a genuinely hard case.** At 100k the default `M=16, ef=100` reaches only 0.309 recall (4.54×) — graph traversal struggles when distances concentrate and there is no cluster structure. The 10k sweeps show larger `M`/`ef_search` fixes recall at higher memory/build/latency cost.
- **Build cost.** Construction grows superlinearly with N (clustered 0.72 → 8.86 → 112.22 s; gaussian 0.59 → 13.39 → 209.29 s). `ef_construction` shows diminishing returns past 200 on this data while build time keeps rising.
- **Run-to-run variance.** Recall numbers are deterministic (fixed seeds/data); timings fluctuate (roughly 10–25% on this laptop) because sweep builds were run in separate builds/process phases, so small latency differences should be treated as noise.

#### HNSW optimisation ablation (committed)

This earlier ablation covers batched neighbour-distance evaluation (HNSW code was left unchanged in `289e5b3`). It is a separate optimisation stage from the legacy-vs-optimized benchmark below.

Baseline results (before batched neighbour-distance evaluation) are kept in [`bench/ablation/baseline_per_neighbor/`](bench/ablation/baseline_per_neighbor); `python3 -m bench.ablation.compare` prints the comparison. Recall was identical at every point:

| Dataset | N | Build Δ | ANN latency Δ |
| --- | ---: | ---: | ---: |
| clustered | 1,000 | +3.9% | +9.6% (noise) |
| clustered | 10,000 | +2.1% | −2.8% |
| clustered | 100,000 | −4.0% | −17.0% |
| gaussian | 1,000 | −3.3% | −7.8% |
| gaussian | 10,000 | −18.7% | −15.3% |
| gaussian | 100,000 | −30.2% | −16.2% |

Negative Δ = faster. Batching helps where queries are hard and expand many nodes; on easy clustered data at small N the small overhead is within noise. Details in [DESIGN.md §9](DESIGN.md#9-benchmarks).

#### IVF-Flat: scale (`nlist=64`, `nprobe=8`, `kmeans_iters=20`)

| Dataset | N | Build (s) | Exact (ms/query) | IVF (ms/query) | Speedup | Recall@10 | Index memory (MB) | Total memory (MB) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| clustered | 1,000 | 0.003 | 0.058 | 0.043 | 1.37× | 1.000 | 0.04 | 0.56 |
| clustered | 10,000 | 0.015 | 0.416 | 0.163 | 2.56× | 1.000 | 0.15 | 5.27 |
| clustered | 100,000 | 0.348 | 5.117 | 1.749 | 2.93× | 1.000 | 1.23 | 52.43 |
| gaussian | 1,000 | 0.003 | 0.060 | 0.041 | 1.46× | 0.376 | 0.04 | 0.56 |
| gaussian | 10,000 | 0.027 | 0.410 | 0.143 | 2.87× | 0.364 | 0.15 | 5.27 |
| gaussian | 100,000 | 0.347 | 4.932 | 1.775 | 2.78× | 0.370 | 1.23 | 52.43 |

IVF index memory = centroids + labels + inverted-list row ids; total adds the float32 vectors. Build times are 0.003–0.35 s vs HNSW's 0.72–112 s (clustered) / 0.59–209 s (gaussian); the 100k IVF index is 1.23 MB vs ~62 MB for HNSW.

#### IVF-Flat: `nprobe` sweep at N=10,000 (`nlist=64`)

| `nprobe` | clustered recall | clustered ms | clustered speedup | gaussian recall | gaussian ms | gaussian speedup |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 0.982 | 0.047 | 8.69× | 0.081 | 0.050 | 8.05× |
| 2 | 1.000 | 0.057 | 7.08× | 0.127 | 0.069 | 5.82× |
| 4 | 1.000 | 0.096 | 4.26× | 0.241 | 0.095 | 4.25× |
| 8 | 1.000 | 0.139 | 2.94× | 0.364 | 0.138 | 2.92× |
| 16 | 1.000 | 0.263 | 1.54× | 0.557 | 0.228 | 1.77× |
| 32 | 1.000 | 0.480 | 0.85× | 0.807 | 0.460 | 0.88× |
| 64 | 1.000 | 0.751 | 0.54× | 1.000 | 0.736 | 0.55× |

#### IVF-Flat: `nlist` sweep on gaussian at N=10,000 (`nprobe=8`)

| `nlist` | clusters | Build (s) | Recall@10 | IVF (ms) | Speedup | Index memory (MB) |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 16 | 16 | 0.010 | 0.727 | 0.426 | 0.95× | 0.13 |
| 32 | 32 | 0.014 | 0.524 | 0.219 | 1.87× | 0.14 |
| 64 | 64 | 0.025 | 0.364 | 0.123 | 3.27× | 0.15 |
| 128 | 128 | 0.045 | 0.257 | 0.093 | 4.42× | 0.19 |

![IVF-Flat recall vs latency](bench/results/ivf_recall_vs_latency.png)

![IVF-Flat scaling](bench/results/ivf_scaling.png)

![IVF-Flat nlist sweep](bench/results/ivf_sweeps.png)

#### IVF-Flat: what the numbers say

Latency and speedup values below are pre-optimization baseline values; recall and memory conclusions are unaffected. See the optimization benchmark below.

- **Build and memory:** IVF-Flat is dramatically cheaper to build and smaller than HNSW: 0.35 s and 1.23 MB index at 100k vs 112–209 s and ~62 MB for HNSW. Its build cost is dominated by BLAS k-means iterations; HNSW's is Python-level graph insertion.
- **Clustered data:** with k-means cells aligned to the true clusters, IVF reaches Recall@10 = 1.000 at all measured sizes with `nprobe=8`; at 10k, `nprobe=1` gives 0.982 at 8.69× and `nprobe=2` gives 1.000 at 7.08×. It also beats exact search at 1k (1.37–1.46×).
- **Gaussian data:** with 64 cells and `nprobe=8`, recall is only 0.36–0.38 because true nearest neighbours scatter across cells; recall climbs to 0.807 at `nprobe=32` and 1.000 at `nprobe=64` (all cells, slower than exact due to probe overhead).
- **`nlist` trade-off:** with `nprobe` fixed at 8 on gaussian, more cells → smaller scans (latency 0.426 → 0.093 ms) but a smaller probed fraction (recall 0.727 → 0.257), with more build time and memory.
- **Cross-algorithm at 100k (pre-optimization baseline):** HNSW gives 0.735 ms at 0.932 recall (clustered) / 1.48 ms at 0.309 (gaussian); IVF with `nprobe=8` gives 1.75 ms at 1.000 recall (clustered) / 1.78 ms at 0.370 (gaussian). HNSW's tunable graph pays off in recall at low latency on hard data; IVF's defaults are far cheaper to train and store. With the optimized exact baseline, IVF's default speed advantage is much smaller — see the cross-algorithm table below.
- Same timing-variance caveat as HNSW: recall is deterministic; latency figures vary 10–25% across runs.

#### IVF-PQ: scale (`nlist=64`, `nprobe=8`, `n_subquantizers=16`, `n_centroids=256`, `kmeans_iters=20`, `pq_kmeans_iters=10`)

| Dataset | N | Build (s) | Exact (ms/query) | IVF-PQ (ms/query) | Speedup | Recall@10 | Index memory (MB) | Codes / vector | Compression vs float32 | Total memory (MB) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| clustered | 1,000 | 0.12 | 0.059 | 0.195 | 0.30× | 0.758 | 0.19 | 16 B | 32× | 0.70 |
| clustered | 10,000 | 0.89 | 0.407 | 0.294 | 1.38× | 0.165 | 0.45 | 16 B | 32× | 5.57 |
| clustered | 100,000 | 11.07 | 4.876 | 1.466 | 3.33× | 0.022 | 3.06 | 16 B | 32× | 54.26 |
| gaussian | 1,000 | 0.11 | 0.057 | 0.188 | 0.30× | 0.347 | 0.19 | 16 B | 32× | 0.70 |
| gaussian | 10,000 | 0.88 | 0.407 | 0.289 | 1.41× | 0.212 | 0.45 | 16 B | 32× | 5.57 |
| gaussian | 100,000 | 10.88 | 4.933 | 1.213 | 4.07× | 0.151 | 3.06 | 16 B | 32× | 54.26 |

IVF-PQ index memory = coarse centroids + labels + inverted-list row ids + PQ codes + codebooks. Codes alone are 16 bytes per 128-d vector (32× smaller than a 512-byte float32 vector; 1.6 MB for 100k). "Total" adds the full float32 store, which the engine retains for exact search and which `rerank_k` uses for exact rescoring.

#### IVF-PQ: `nprobe` sweep at N=10,000 (`nlist=64`, `n_subquantizers=16`, `n_centroids=256`)

| `nprobe` | clustered recall | clustered ms | clustered speedup | gaussian recall | gaussian ms | gaussian speedup |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 0.164 | 0.068 | 5.99× | 0.082 | 0.067 | 6.06× |
| 2 | 0.165 | 0.101 | 4.02× | 0.114 | 0.098 | 4.15× |
| 4 | 0.165 | 0.166 | 2.46× | 0.151 | 0.158 | 2.57× |
| 8 | 0.165 | 0.290 | 1.41× | 0.212 | 0.283 | 1.44× |
| 16 | 0.165 | 0.549 | 0.74× | 0.264 | 0.549 | 0.74× |
| 32 | 0.165 | 1.108 | 0.37× | 0.305 | 1.129 | 0.36× |
| 64 | 0.165 | 2.385 | 0.17× | 0.321 | 2.430 | 0.17× |

#### IVF-PQ: PQ capacity sweeps on gaussian at N=10,000 (`nprobe=8`)

`n_subquantizers` sweep (`n_centroids=256`):

| M | Codes / vector | Compression | Build (s) | PQ (ms) | Recall@10 | Codes memory (KB) |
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

#### IVF-PQ: what the numbers say

Latency and speedup values below are pre-optimization baseline values; recall and memory conclusions are unaffected. The rerank sweep and optimization benchmark below add exact reranking and current timings.

- **Compression is real; recall is the price.** With 16-byte codes (32× smaller than float32 vectors) the index at 100k is 3.06 MB vs 1.23 MB IVF-Flat and ~62 MB HNSW; building takes 11 s vs 112–209 s for HNSW. But pure ADC (no exact reranking) recall is modest: gaussian 0.212 at 10k and 0.151 at 100k; clustered falls from 0.758 at 1k to 0.165 at 10k and 0.022 at 100k.
- **Where the loss comes from.** At 10k clustered, extra probes do not help at all (0.165 flat from nprobe=2 to 64): the bottleneck is PQ quantization error on tiny within-cluster margins, not missed cells. Gaussian improves with nprobe (0.082 → 0.321) and with more PQ capacity: `n_subquantizers` 8→32 lifts 0.110→0.327; `n_centroids` 16→256 lifts 0.085→0.212 — each at higher build time, memory, and latency.
- **Latency:** at 100k IVF-PQ is 1.21–1.47 ms (3.3–4.1× faster than exact); at 10k it is 1.4× faster at nprobe=8. Higher nprobe increases recall on gaussian but quickly exceeds exact-search latency in pure Python.
- **Reranking changes the accuracy picture:** exact rescoring of a shortlist is now implemented via `rerank_k`; on the 10k rerank sweep (next section) clustered recall rises from 0.165 to 1.000 at `rerank_k=200` for about 0.04 ms extra. Without reranking, at default settings IVF-PQ remains a high-compression, lower-recall option.

#### IVF-PQ rerank sweep (`bench/results/ivfpq_sweep_rerank.*`)

Protocol: N=10,000, cosine, 128-d, K=10, 100 held-out queries, 5 warm-up queries, data seed 42, index seed 7; main IVF-PQ config (`nlist=64`, `nprobe=8`, `n_subquantizers=16`, `n_centroids=256`, `kmeans_iters=20`, `pq_kmeans_iters=10`); `rerank_k ∈ {0, 50, 200}`. Raw rows: `bench/results/ivfpq_sweep_rerank.csv` and `.json` (6 rows). These timings were recorded before the task-7 optimization pass.

| Dataset | `rerank_k` | Recall@10 | IVF-PQ (ms/q) | Speedup vs exact | Build (s) |
| --- | ---: | ---: | ---: | ---: | ---: |
| clustered | 0 | 0.165 | 0.291 | 1.38× | 0.8224 |
| clustered | 50 | 0.528 | 0.312 | 1.28× | 0.8224 |
| clustered | 200 | 1.000 | 0.332 | 1.21× | 0.8224 |
| gaussian | 0 | 0.212 | 0.281 | 1.43× | 0.8498 |
| gaussian | 50 | 0.338 | 0.305 | 1.32× | 0.8498 |
| gaussian | 200 | 0.372 | 0.328 | 1.22× | 0.8498 |

`rerank_k>0` selects the top `max(k, rerank_k)` ADC candidates from the probed cells, scores them exactly against the raw stored vectors and returns the best `k`. On clustered 10k data this recovers recall from 0.165 to 0.528 (`rerank_k=50`) and 1.000 (`rerank_k=200`) for +0.021/+0.041 ms per query. On isotropic Gaussian data the gain is smaller (0.212 → 0.338 → 0.372): the true neighbours scatter across cells and the ADC shortlist, so a larger shortlist/probe would be needed for higher recall. Build time is unchanged (`rerank_k` only affects search). The optimization benchmark also measures `rerank_k=200` at 10k and 100k: at 100k recall is 0.022 → 0.337 (clustered) and 0.151 → 0.354 (gaussian), again still limited by the shortlist/probe pool.

![IVF-PQ reranking](bench/results/ivfpq_rerank.png)

#### Parallel batch search (`bench/results/parallel_scale.*`)

Protocol: same synthetic datasets and protocol (cosine, 128-d, K=10, 100 queries, 5 warm-up, data seed 42, index seed 7), sizes 10k and 100k, methods `exact`, `ivf` (`nlist=64`, `nprobe=8`, `kmeans_iters=20`) and `hnsw` (`M=16`, `ef_construction=200`, `ef_search=100`). For each `(dataset, N, method)` the same query batch runs through `search_batch` with workers `{1, 2, 4, 8}`; each timed batch creates a fresh `ThreadPoolExecutor`, reports the median wall time of 3 repeats after a 5-query warm-up batch, and per-query time is batch wall time divided by 100 (including pool creation and joining). `equal_to_serial` is true for every row: batch results match serial search, so speedups cannot come from skipped work. This run predates `289e5b3`, so absolute latencies are pre-optimization; the threading ratios are the evidence here.

100,000 vectors:

| Dataset | Method | 1 worker (ms/q) | 2 workers (speedup) | 4 workers (speedup) | 8 workers (speedup) |
| --- | --- | ---: | ---: | ---: | ---: |
| clustered | exact | 6.735 | 4.779 (1.41×) | 4.138 (1.63×) | 4.105 (1.64×) |
| clustered | IVF | 1.793 | 1.113 (1.61×) | 0.764 (2.35×) | 0.727 (2.47×) |
| clustered | HNSW | 0.767 | 1.035 (0.74×) | 1.065 (0.72×) | 1.076 (0.71×) |
| gaussian | exact | 7.343 | 5.059 (1.45×) | 4.622 (1.59×) | 4.435 (1.66×) |
| gaussian | IVF | 1.912 | 1.226 (1.56×) | 0.838 (2.28×) | 0.765 (2.50×) |
| gaussian | HNSW | 1.076 | 1.365 (0.79×) | 1.376 (0.78×) | 1.381 (0.78×) |

At 10,000 vectors gains are smaller and saturate: exact reaches 1.41–1.43× at 8 workers (peak 1.56× at 2 workers), IVF is 0.98–1.01× at 8 workers after peaking at 1.29–1.35× with 2 workers, and HNSW regresses to 0.60–0.65×. Exact and IVF gain most because their heavy NumPy/BLAS kernels release the GIL and the batch is large enough to amortize thread-pool overhead; HNSW's Python heap/graph walk mostly holds the GIL, so extra threads add overhead and never beat serial in these runs. Throughput values (`throughput_qps`) and min/max are in `bench/results/parallel_scale.csv`; environment (Apple M4, CPython 3.14.7 with GIL enabled, NumPy 2.5.2, thread env unset, executor details) is in `bench/results/parallel_environment.json`. Expect diminishing or negative returns beyond a few workers; `search_batch` is read-only concurrency, not a license to mutate the engine concurrently.

![Parallel batch workers](bench/results/parallel_workers.png)

### Optimization ablation (`289e5b3`)

Protocol: `python3 -m bench.optimization_benchmark`; cosine, 128-d, K=10, 100 held-out queries, 5 warm-up, 3 repeats (median per-query time), data seed 42, index seed 7; sizes 10k and 100k on clustered and Gaussian. Three views on the same data/queries:

- **legacy** — the package extracted from git commit `072abd2` (before the optimization pass) and run in a worker subprocess via `git archive`;
- **fallback** — the current package with the native library disabled (optimized pure NumPy/Python path);
- **native** — the current package with the locally built `libvectorforge_native.so` loaded.

Top-K IDs are asserted identical between fallback/native and between optimized/legacy for every query; scores agree within tolerance (rtol 1e-4, atol 1e-5); the maximum observed score delta is **1.57e-6** (gaussian 10k Euclidean, native float accumulation vs NumPy). Recall is unchanged (`recall_legacy` equals `recall`). HNSW was deliberately left unchanged after profiling showed no safe meaningful win: it is excluded from the default run (`--include-hnsw` adds it) and unchanged committed HNSW rows are referenced in `optimization_environment.json`. Environment: Apple M4, Python 3.14.7, NumPy 2.5.2, native helper available and enabled at run time (`bench/results/optimization_environment.json`, timestamp 2026-12-25T19:33:03Z).

Speedup of the optimized package versus the pre-change legacy package (`optimized_ms` is native where the helper is used, otherwise fallback; all values from `bench/results/optimization_scale.csv`):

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

Native helper vs pure-NumPy fallback on the same rows (ratio `fallback_ms / native_ms`; only the five rows below use the C helper, all other methods have `native_uses_c=false` and differ by 0.99–1.02× noise):

| Method | 10k clustered | 10k gaussian | 100k clustered | 100k gaussian |
| --- | ---: | ---: | ---: | ---: |
| exact euclidean | 1.236× | 1.25× | 1.376× | 1.453× |
| IVF-PQ ADC | 1.294× | 1.283× | 1.423× | 1.417× |
| IVF-PQ rerank (`rerank_k=200`) | 1.225× | 1.237× | 1.404× | 1.384× |
| SQ 8-bit | 5.715× | 5.609× | 6.123× | 5.929× |
| SQ 4-bit | 6.936× | 6.84× | 6.947× | 7.085× |

What drives the gains: exact cosine/dot, IVF and LSH gains are pure NumPy/Python (cached row norms, contiguous scans when no tombstones/filter are active, shared query tables; the native helper is not used for cosine/dot/IVF/LSH). Euclidean scanning uses the optional C `vf_scan_l2` on top of a pure-NumPy improvement; IVF-PQ ADC and reranking use the C gather helpers on top of shared query tables; SQ's 5.5–7.5× total gain comes almost entirely from the optional C gather — without the built helper, SQ remains near legacy speed (fallback vs legacy ≈ 0.98–1.03×). All of these are measured with medians of 3 repeats on synthetic data on one laptop; the legacy side is a git-archive subprocess and native/fallback sweeps alternate order, so small differences (and any native-vs-fallback value near 1) are noise. Raw per-row values, build times, identity flags and environment details are in `bench/results/optimization_scale.{json,csv}`, `optimization_legacy.json`, `optimization_environment.json`; plots: `optimization_speedup.png`, `optimization_native.png`.

#### LSH and SQ evidence (`bench/results/optimization_scale.csv`)

There is no dedicated LSH or SQ parameter-sweep benchmark; committed evidence here is the optimization benchmark rows (10k/100k, clustered/gaussian, cosine, 100 queries, same seeds), with 1M scale rows in the next section. Recall is per the protocol. LSH is the optimized package (fallback/native identical, no C used); SQ timings use the native gather (fallback timings are in the CSV).

| Dataset | N | LSH recall | LSH legacy → optimized (ms/q) | LSH speedup | SQ8 recall | SQ8 optimized (ms/q) | SQ4 recall | SQ4 optimized (ms/q) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| clustered | 10,000 | 1.000 | 0.425 → 0.336 | 1.27× | 0.960 | 0.753 | 0.481 | 0.606 |
| clustered | 100,000 | 1.000 | 5.316 → 4.611 | 1.15× | 0.917 | 6.996 | 0.268 | 5.801 |
| gaussian | 10,000 | 0.567 | 0.405 → 0.324 | 1.25× | 0.984 | 0.745 | 0.775 | 0.610 |
| gaussian | 100,000 | 0.659 | 4.982 → 4.224 | 1.18× | 0.977 | 7.001 | 0.722 | 5.818 |

LSH (`n_tables=8`, `hash_bits=8`, `probe=1`) behaves as a cosine-native approximate filter: recall is 1.000 on clustered data but only 0.567–0.659 on Gaussian. Its hashing is native to cosine; dot/Euclidean are reduced to cosine for hashing via exact monotone embeddings and are less selective (recall lower, not separately benchmarked). SQ has no exact recall because scores are computed from reconstructed codes; SQ8 stays at 0.917–0.984 recall while SQ4 drops to 0.268–0.481 on clustered data. Both remain flat scans (SQ) or bucket probes (LSH); see the cross-algorithm table next for how they compare with the much faster optimized exact path.

#### Current cross-algorithm perspective (optimized timings)

The table combines committed rows from `bench/results/optimization_scale.csv` (exact, IVF, IVF-PQ, LSH, SQ; native enabled) and the unchanged HNSW rows from the older `bench/results/scale.json` (same protocol but a different run; HNSW code was not changed by `289e5b3`). Cross-run ratios are approximate; recall is deterministic for the same seeds.

| Algorithm (main config) | 10k clustered ms / recall | 10k gaussian ms / recall | 100k clustered ms / recall | 100k gaussian ms / recall |
| --- | ---: | ---: | ---: | ---: |
| Exact cosine (optimized) | 0.110 / 1.000 | 0.110 / 1.000 | 1.482 / 1.000 | 1.524 / 1.000 |
| IVF-Flat (`nprobe=8`) | 0.092 / 1.000 | 0.091 / 0.364 | 1.311 / 1.000 | 1.433 / 0.370 |
| IVF-PQ ADC (`rerank_k=0`) | 0.099 / 0.165 | 0.095 / 0.212 | 0.631 / 0.022 | 0.520 / 0.151 |
| IVF-PQ rerank200 | 0.126 / 1.000 | 0.122 / 0.372 | 0.673 / 0.337 | 0.560 / 0.354 |
| LSH (`n_tables=8, hash_bits=8, probe=1`) | 0.336 / 1.000 | 0.324 / 0.567 | 4.611 / 1.000 | 4.224 / 0.659 |
| SQ 8-bit (native) | 0.753 / 0.960 | 0.745 / 0.984 | 6.996 / 0.917 | 7.001 / 0.977 |
| SQ 4-bit (native) | 0.606 / 0.481 | 0.610 / 0.775 | 5.801 / 0.268 | 5.818 / 0.722 |
| HNSW (`M=16, ef=100`, unchanged; old run) | 0.292 / 1.000 | 0.970 / 0.771 | 0.735 / 0.932 | 1.480 / 0.309 |

- **Exact is now a strong baseline.** The optimized cosine scan is 0.11 ms at 10k and ~1.5 ms at 100k, so IVF-Flat at `nprobe=8` is only ~1.2× faster at 10k and ~1.1–1.2× at 100k (with much lower recall on Gaussian). Earlier baseline speedups (2.6–2.9×) compare against the old exact scan.
- **IVF-PQ trades recall for memory/speed:** ADC is ~1.1–1.2× faster than optimized exact at 10k and ~2.4–2.9× at 100k; `rerank_k=200` is slower than exact at 10k (~0.87–0.90×) but ~2.2–2.7× faster at 100k with much higher recall than ADC. Raw vectors are still retained for reranking/exact search, so total memory includes the store.
- **HNSW is unchanged and data-dependent:** at 100k clustered it is ~2.0× faster than optimized exact with 0.932 recall; at 10k it is ~2.7× slower; at 100k Gaussian it is near parity with exact and recall is only 0.309. These numbers use different run dates, so treat small ratios as indicative.
- **LSH and SQ are not speed winners at 128-d here:** LSH sits at ~3× the optimized exact latency (with lower Gaussian recall), and SQ with its native helper is ~4–7× slower than optimized exact while also losing recall; SQ's benefit is index compression (64 B/vector at 4-bit, 128 B at 8-bit for 128-d vs 512 B float32), not query speed in this setup.

### 1M-vector scale benchmark (`bench/results_1m/*`)

```bash
python3 -m bench.scale_1m_benchmark          # full 1M run (~5.6 min); default --out bench/results_1m
python3 -m bench.scale_1m_benchmark --quick --out /tmp/vf_scale_quick   # 10k/20-query smoke run
VECTORFORGE_DISABLE_NATIVE=1 python3 -m bench.scale_1m_benchmark        # fallback command (no committed 1M fallback run)
```

Protocol: N=1,000,000 × 128-d float32, cosine, K=10, 100 held-out queries, 5 warm-up, data seed 42, index seed 7; the same synthetic clustered (64 Gaussian centres, noise 0.15) and isotropic-Gaussian generators as above. Fixed prior-protocol defaults, untuned at this scale: IVF-Flat `nlist=64, nprobe=8, kmeans_iters=20`; IVF-PQ `nlist=64, nprobe=8, n_subquantizers=16, n_centroids=256, kmeans_iters=20, pq_kmeans_iters=10, rerank_k=0` and `rerank_k=200`; SQ `bits=8`; LSH `n_tables=8, hash_bits=8, probe=1`. Environment (`bench/results_1m/environment.json`): Apple M4 (10 cores), 24 GiB RAM, macOS 27.4 arm64, Python 3.14.7, NumPy 2.5.2, optional native helper available and enabled (used only by IVF-PQ ADC and SQ query paths; exact cosine and IVF-Flat are NumPy-only). Benchmark wall time 335.2 s (336.0 s total including setup); peak RSS 6.98 GiB (7,496,089,600 bytes). Raw vectors are 512 MB per dataset, generated on the fly and never written to disk. `build_s` covers only `build_index()`; loading vectors with `add_batch` took 1.779 s clustered / 1.733 s Gaussian separately (data generation 0.918 s / 0.651 s). This is a single run with no repeats.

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

Raw rows are in `bench/results_1m/scale_1m.{json,csv}` and environment/exclusions in `bench/results_1m/environment.json`.

![1M query latency](bench/results_1m/scale_1m_latency.png)

![1M recall vs latency](bench/results_1m/scale_1m_recall_vs_latency.png)

![1M build time](bench/results_1m/scale_1m_build.png)

![1M memory](bench/results_1m/scale_1m_memory.png)

- **Exact remains a strong 1M baseline:** the 512 MB scan takes 17.162 ms (clustered) / 15.814 ms (Gaussian) per query with cached norms. IVF-Flat at fixed `nprobe=8` is nearly at parity on clustered data (1.075×, recall 1.000) and slower than exact on Gaussian (0.942×, recall 0.383); `nprobe`/`nlist` tuning was not run at 1M.
- **IVF-PQ trades build time and memory for the fastest 1M queries, with low untuned recall:** building takes 115.7 s (clustered) / 153.6 s (Gaussian) and the index is 29.16 MB (16 B codes/vector, 32× smaller than 512 B raw), but total memory is 541.16 MB because the raw float32 store is retained. ADC is 8.419 / 8.868 ms (2.039× / 1.783× faster than exact) at recall 0.006 / 0.133; `rerank_k=200` costs almost nothing extra at 1M (8.182 / 8.329 ms, 2.098× / 1.899×) and raises recall to 0.072 / 0.349, still limited by the shortlist/probe coverage and untuned codebooks at this scale.
- **SQ8 and LSH are slower than exact at 1M here:** SQ8 uses 137.00 MB for codes (128 B/vector) + norms/mask/codebook and totals 649.00 MB with vectors, taking 80.829 / 113.588 ms at recall 0.919 / 0.974; LSH uses 128.07 MB (total 640.07 MB) and takes 72.465 / 73.896 ms at recall 1.000 / 0.686. Both use the native helper where applicable and both are ~4–7× slower than exact at this scale; SQ4 was not measured.
- **HNSW is excluded, not faked:** pure-Python HNSW builds are 112.2 s / 209.3 s at 100k (committed `scale.json`); a naive 10× extrapolation is ~1122 s / ~2093 s (about 19–35 minutes) before any queries, and construction is superlinear. `environment.json` records the exclusion and measured 100k basis; no 1M HNSW timing or recall is claimed.
- **Scope and honesty:** one run, no repeats, fixed untuned parameters, cosine-only, single machine. No 1M SQ4 or LSH/IVF parameter sweeps were run, and no 1M pure-NumPy fallback timings were recorded (`environment.json` cites the committed 100k fallback reference: clustered IVF-PQ rerank200 fallback 0.945 ms vs native 0.673 ms, SQ8 fallback 42.84 ms vs native 7.00 ms). Memory totals are vectors + packed index; the cosine row-norm cache adds 8.00 MB (so totals-with-norms are 520.00 / 532.03 / 549.16 / 657.00 / 648.07 MB for exact / IVF / IVF-PQ / SQ8 / LSH), and LSH bucket dictionaries/lists plus other Python objects are excluded from packed index bytes — real RSS is higher (peak 6.98 GiB).

## Demos and web UI

### Offline TF-IDF document search

```bash
python3 examples/document_search.py
python3 examples/document_search.py --query "bread baking with yeast" --k 3
```

Indexes a built-in 16-document corpus using from-scratch TF-IDF vectors (135 dimensions in the default corpus), builds an HNSW index (`M=6, ef_construction=100, ef_search=50`) and answers cosine-similarity queries, printing exact-recall@k next to the returned results. It runs offline with no model downloads; zero-score ties can be ordered differently by HNSW than by exact search.

### Semantic search with pretrained embeddings

```bash
python3 -m pip install -r requirements-demo.txt      # or: pip install -e ".[demo]"
python3 examples/semantic_search.py
python3 examples/semantic_search.py --query "Why is the night sky dark?" --k 3
python3 examples/semantic_search.py --query "What makes bread rise?" --k 5 --exact
```

`examples/semantic_search.py` embeds the 26 original short documents in `examples/semantic_corpus.py` with `sentence-transformers/all-MiniLM-L6-v2` (384-d, L2-normalised), builds a cosine HNSW index through the normal `VectorForge` API and prints ranked documents, scores and HNSW-vs-exact id overlap. Built-in queries are paraphrases chosen so keyword matching misses (`--query` adds a custom query; `--exact` compares brute force). `sentence-transformers` is an optional **demo-only** dependency (`requirements-demo.txt` / `.[demo]`), never part of the core. The first run downloads the model (~91 MB of weights, ~174 MB with tokenizer/cache overhead) into the Hugging Face cache and later runs reuse it offline; a model/load failure prints a clear error and exit code 1. Tests use an injected deterministic embedder (no model needed) plus one cached-model test that asserts 384-d HNSW cosine behaviour on the built-in queries and skips cleanly when the cached model or package is absent. Embedding recall is not a benchmark claim; the demo is a small real-world application example.

### Flask comparison UI

```bash
python3 -m pip install -e ".[web]"
python3 web/app.py                              # http://127.0.0.1:5000
# or: flask --app web.app run
PORT=8000 python3 web/app.py
```

`web/app.py` is a small offline Flask UI over the 16-document TF-IDF corpus (135-d): it builds exact plus HNSW and IVF-Flat indexes once per process and compares ranked results, score bars, query latency, exact-match overlap and live index info. Routes: `GET /` (search form with a starter query), `GET /search` (HTML results), `GET /api/search` (same search as JSON), and `GET /media/<path>` (read-only images from `bench/results/` and `docs/`, `.png`/`.svg` only; everything else 404). Parameters: `q` (≤200 chars), `k` (1–10, default 5), `metric` (`cosine`/`dot`/`euclidean`, default `cosine`), `mode` (`exact`/`hnsw`/`ivf`, default `hnsw`); bad input returns `400` with a per-field error and HTML output is escaped with a restrictive CSP. It binds to loopback, uses no external requests, fonts or scripts, and is a local demo — not a production server. See [web/README.md](web/README.md) for the JSON shape and full behaviour; 13 Flask test-client tests cover it without a server. Its live latency display is not a benchmark claim; committed plots are served as static artifacts.

## Engineering highlights

- **Five ANN indexes from scratch** — HNSW, IVF-Flat, IVF-PQ (+ exact reranking), LSH and SQ, with committed benchmark evidence for scale, sweeps, threaded batches and optimization (`bench/results/*`).
- **Compression & quantization** — from-scratch Product Quantization (subspace codebooks, residual IVF-PQ codes, ADC tables) and per-dimension affine scalar quantization (4-bit packed / 8-bit), benchmarked with capacity sweeps and legacy ablations.
- **Deletion, metadata and filtering** — append-only rows with stable row ids, JSON metadata, tombstone masks, dict/callable filters combined with alive state in every exact/ANN mode, and v4 persistence; 29 dedicated tests exercise the defaults and edge cases.
- **Incremental insertion everywhere** — `add` / `add_batch` update an existing HNSW graph, IVF lists, IVF-PQ codes, LSH signatures or SQ codes without rebuilding.
- **Exact reranking** — `rerank_k` rescores the top ADC candidates with raw vectors; measured recall/latency trade-off in the 10k sweep and legacy ablation.
- **Multithreaded batch search** — `search_batch` / CLI `search-batch` with measured speedups on exact/IVF, GIL-limited HNSW regression reported honestly, and result ordering/equality checked.
- **Measured optimization with ablation** — cached row norms, contiguous scans, shared ADC tables, optional ctypes C helper (Euclidean scan, PQ/SQ gathers), legacy baseline in `optimization_scale.*`; earlier HNSW batched-distance baseline in `bench/ablation/`.
- **Persistence and interfaces** — validated atomic `.vf` v4 (loads v1–v4) and `.vfstore` v2, Python library, JSON CLI, three demos, 222 tests and CI.

### From-scratch boundary

The core engine is implemented in this repository. No ANN/vector-index libraries are used (`faiss`, `hnswlib`, `annoy`, `nmslib`, `scann`, `usearch`, `chromadb`, `sklearn.neighbors`, …), and no library black-box distance or clustering/quantization routines (`scipy.spatial.distance`, `sklearn.cluster.KMeans`, PQ/LSH libraries). NumPy is used only as a basic numerical helper (float32 storage, dot products, norms, element-wise arithmetic for brute-force scoring, top-k selection helpers, matrix products for k-means assignment/means, PQ/SQ distance-table and encoding arithmetic, LSH projections); details in [DESIGN.md §1](DESIGN.md#1-goals-and-constraints). The optional `vectorforge/_native.c` helper is also written in this repository (plain C99, no Python/NumPy C API, compiled locally with the system compiler) and implements only elementary Euclidean scanning and table-gather loops; the pure NumPy/Python paths remain the reference. `Flask` (web UI) and `sentence-transformers` (semantic demo) are optional demo-only dependencies and never enter the core library.

## Repository layout

```
docs/                  architecture diagram (png/svg) + make_architecture.py generator
vectorforge/           core: metrics, store, brute, hnsw, ivf, pq, ivfpq, lsh, sq, engine, cli
vectorforge/_native*   optional C helper (source, ctypes bridge, local build command)
tests/                 222 stdlib unittest tests across every module, CLI, demo, native path and web UI
web/                   Flask comparison UI (app.py, templates, static, README)
examples/              document_search.py (TF-IDF), semantic_search.py + semantic_corpus.py
bench/benchmark.py     HNSW scale + parameter sweep benchmark + plots
bench/ivf_benchmark.py IVF-Flat scale + sweep benchmark + plots
bench/ivfpq_benchmark.py IVF-PQ scale + sweeps + rerank sweep + plots
bench/parallel_benchmark.py threaded search_batch benchmark + plots
bench/optimization_benchmark.py legacy vs fallback vs native ablation + plots
bench/scale_1m_benchmark.py 1M-vector scale benchmark + plots
bench/ablation/        earlier baseline rows for HNSW batched-distance optimisation
bench/results/         committed raw metrics (json/csv), plots, environment files
bench/results_1m/      committed 1M-row results, plots, environment/exclusions
.github/workflows/     CI: Python 3.10/3.12/3.14, pip install -e ".[web]", full unittest suite
requirements.txt       NumPy + Matplotlib (plots)
requirements-demo.txt  sentence-transformers (semantic demo only)
pyproject.toml         package metadata + optional extras web / bench / demo
DESIGN.md              architecture, algorithms, complexity, format, interfaces, evidence, limitations
README.md              this file
```

## Limitations & roadmap

- **Tombstones are never compacted or purged.** Deletion keeps the row, vector, metadata, id and index entry in place so row ids stay stable; `len` includes deleted rows, every search must apply the alive mask, HNSW may traverse deleted nodes while looking for allowed results, and a deleted id can never be re-added (no resurrection/reset). There is no compaction API, no metadata index (metadata is a JSON list in the header and filters are evaluated linearly per allowed/candidate row), and filter cost grows with rows/candidates. A callable filter passed to `search_batch` runs on worker threads and must be thread-safe.
- **HNSW is pure Python** on top of NumPy distance batches; `289e5b3` left it unchanged after profiling found no safe meaningful win. Against the optimized exact scan it only wins in the 100k clustered row of committed evidence (and is slower at 10k), and isotropic Gaussian recall stays low at default `M=16, ef_search=100` (0.309 at 100k). It was excluded from the 1M run: pure-Python 100k builds take 112.2 s / 209.3 s, extrapolating to ~19–35 minutes before queries; no 1M HNSW result is claimed. Larger `M`/`ef_search` help recall at higher build/memory/latency; there is no SIMD/C HNSW path.
- **IVF-Flat training scales with all vectors:** k-means++/Lloyd uses a dense `k × n` indicator matrix in `_update` (fine at 100k × 128 and manageable at 1M, not at 10M+ or thousands of clusters), incremental inserts assign to existing cells without retraining, and high recall on isotropic Gaussian data needs a large `nprobe` (which can exceed exact latency). With the optimized exact baseline, default IVF's speed edge is modest (≈1.1–1.2× at 10k/100k); at 1M with fixed `nprobe=8` it is 1.075× on clustered (recall 1.000) but 0.942× on Gaussian (recall 0.383), and parameter tuning was not run there.
- **IVF-PQ is lossy without reranking:** pure ADC recall is 0.022 at 100k clustered / 0.151 at 100k Gaussian at default settings; raising `n_subquantizers`/`n_centroids`/`nprobe` costs memory/build/latency. `rerank_k>0` rescores only the top `max(k, rerank_k)` ADC candidates from probed cells — recall improves a lot on clustered data (1.000 at 10k with 200) but Gaussian remains modest (0.372 at 10k, 0.354 at 100k), and at 1M untuned fixed settings ADC is 0.006 / 0.133 and rerank200 is 0.072 / 0.349 (clustered / Gaussian). Reranking costs latency (slower than exact at 10k; faster at 100k/1M) and cannot recover candidates outside the shortlist/probed cells. `dim % n_subquantizers` is required, incremental inserts do not retrain codebooks, 1M builds take 115.7 s / 153.6 s, raw float32 vectors stay in the store for exact/rerank use so total memory still includes them, and there is no IVF-SQ variant or flat PQ index. Reranking exists only for IVF-PQ; no 1M parameter sweeps were run.
- **LSH is approximate and unoptimized for speed here:** sign random projections are native to cosine; dot/Euclidean use exact monotone embeddings only for hashing and are less selective (higher recall cost). In the committed optimization rows LSH reaches recall 1.000 on clustered data but 0.567–0.659 on Gaussian and is ~3× slower than optimized exact at 128-d; at 1M it is 72.5 / 73.9 ms vs exact 17.2 / 15.8 ms (recall 1.000 / 0.686). It falls back to an exact scan on zero queries, `probe >= hash_bits` or a shortfall of allowed candidates, and large Hamming balls enumerate many buckets. There is no dedicated LSH parameter-sweep benchmark or tuning study yet, and `hash_bits ≤ 64`.
- **SQ is a lossy flat scan:** 8-bit recall is 0.917–0.984 and 4-bit drops to 0.268–0.481 on clustered data; the query is asymmetric (uncompressed) and every allowed row is scored, so it is not an ANN pruning index. Its large speedup over *legacy* SQ requires the optional native gather; with the optimized exact baseline, SQ with the helper is still ~4–7× slower than exact in committed rows (1M: 80.8 / 113.6 ms vs exact 17.2 / 15.8 ms at recall 0.919 / 0.974). Index memory falls to 4-bit (64 B/vector at 128-d) or 8-bit (128 B) codes (137.00 MB index at 1M for SQ8), but the engine still retains raw vectors, so total memory does not shrink (649.00 MB at 1M incl vectors) unless a deployment drops the raw store (no engine mode supports that). Incremental inserts encode against fixed ranges until a rebuild; there is no IVF-SQ variant; SQ4 was not measured at 1M.
- **Optional native helper:** the C helper is built locally (`python3 -m vectorforge._native_build`), its build directory is git-ignored, and CI does not build it (tests run the pure fallback; the suite also passes with it built or disabled). It only covers Euclidean scanning and PQ/SQ table gathers; cosine/dot/IVF/LSH/HNSW are pure NumPy/Python. Without a compiler installed those rows use fallback (SQ near legacy speed; Euclidean/IVF-PQ slower than native). `VECTORFORGE_DISABLE_NATIVE=1` or a missing library forces fallback; `VECTORFORGE_NATIVE_LIB` can point at an explicit library.
- **Persistence details:** no checksum (structural corruption and truncation are caught, silent bit flips are not); RNG state is not saved, so post-load incremental insertion is deterministic from the seed but not identical to continuing an unsaved process; ANN ties may return a different tied subset/order than exact search. Squared L2 is used internally for ordering; returned Euclidean scores are true L2 distances.
- **Process and dataset scope:** single-process, in-memory, CPU-only. `search_batch` offers read-only thread parallelism only; there is no lock for concurrent writers (mutations must not race searches), no mmap, no GPU and no multi-process support. Benchmarks use synthetic 128-d cosine data (clustered and isotropic Gaussian) on one Apple M4; correctness tests cover all three metrics, but scale evidence is cosine (up to 1M). The 1M run is a single untuned pass with no repeats: HNSW was excluded (build extrapolation), SQ4 and parameter sweeps were not run, the native helper was enabled for IVF-PQ/SQ paths, and no 1M pure-fallback timings were recorded (100k fallback reference only). Peak RSS at 1M was 6.98 GiB and packed-memory totals exclude Python object overhead. The web UI is a small TF-IDF Flask demo, and the semantic demo depends on an optional package and first-run model download.
- **Future ideas:** tombstone compaction/purge and re-add policy, metadata indexes, dedicated LSH/SQ parameter-sweep benchmarks plus tuning, a faster HNSW path, IVF-SQ or other hybrid variants, checksums, read/write concurrency, and larger/real-embedding evaluation.
