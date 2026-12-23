# VectorForge

A vector search engine built from scratch — exact brute-force search plus three approximate nearest-neighbour indexes (**HNSW**, **IVF-Flat** and **IVF-PQ** with Product Quantization compression), with Cosine, Euclidean and Dot-Product metrics written by hand, a Python library, a JSON CLI, single-file persistence, reproducible benchmarks, and a small document-retrieval demo.

Built for the ACM Student Chapter IIT Roorkee **VectorForge** problem statement. See [DESIGN.md](DESIGN.md) for architecture, algorithms, complexity and experiment analysis.

---

## Features

- **Storage** (`vectorforge/store.py`): unique string ids, configurable dimension, float32 vectors, atomic batch inserts, duplicate/dimension/NaN rejection, binary save/load.
- **Metrics from scratch** (`vectorforge/metrics.py`): cosine similarity, Euclidean distance, dot product — pure Python; explicit zero-vector cosine rule (0.0) and score-direction conventions.
- **Exact search** (`vectorforge/brute.py`): vectorised brute-force Top-K, the ground-truth baseline (ties broken by insertion order).
- **HNSW from scratch** (`vectorforge/hnsw.py`): layered graph, ef construction/search, Algorithm 4 diversity heuristic, cosine row normalisation, incremental insertion, deterministic seeded builds.
- **IVF-Flat from scratch** (`vectorforge/ivf.py`): k-means++/Lloyd coarse quantizer written from scratch, inverted lists, `nprobe` probing, incremental insertion, deterministic seeded training.
- **Product Quantization & IVF-PQ from scratch** (`vectorforge/pq.py`, `vectorforge/ivfpq.py`): subspace k-means++/Lloyd codebooks, residual encoding, asymmetric distance computation (ADC) lookup tables, `uint8`/`uint16` codes, incremental encoding, deterministic seeded training.
- **Persistence** (`vectorforge/engine.py`): single `.vf` file round-trips vectors, ids, dimension, metric and the active index state (HNSW parameters/levels/adjacency, IVF centroids/labels, or IVF-PQ centroids/labels/codes/codebooks); validated load; atomic save; version-1 and version-2 files still load.
- **Interfaces**: Python library `VectorForge` and CLI `python -m vectorforge` (`create`, `add`, `add-batch`, `build`, `search`, `info`).
- **Benchmarks** (`bench/benchmark.py`, `bench/ivf_benchmark.py`, `bench/ivfpq_benchmark.py`): 1k / 10k / 100k vectors, 128-d, two data distributions, Recall@K / latency / build time / memory / speedup, parameter sweeps, plots, committed raw results.
- **Demo app** (`examples/document_search.py`): TF-IDF document retrieval using the engine's HNSW index.

## Architecture

![VectorForge architecture](docs/architecture.png)

Interfaces → `VectorForge` facade (`engine.py`) → core structures (`VectorStore`, `BruteForceIndex`, `HnswIndex`, `IvfFlatIndex`, `IvfPqIndex` + `ProductQuantizer`) → shared foundations (`metrics.py`, persistence, NumPy helpers). Full explanation, editable Mermaid source and per-file layout: [DESIGN.md §2](DESIGN.md#2-architecture-and-repository-layout).

## Quick start

Requirements: Python ≥ 3.10 and NumPy (tested on Python 3.14.7, NumPy 2.5.2, macOS arm64 / Apple M4). Matplotlib is only needed to regenerate benchmark plots.

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
# optional: install the package + `vectorforge` console script
pip install -e .
```

### CLI walkthrough

```bash
python3 -m vectorforge create demo.vf --dim 3 --metric cosine
python3 -m vectorforge add demo.vf --id a --vector "[1, 0, 0]"
python3 -m vectorforge add demo.vf --id b --vector "[0, 1, 0]"
python3 -m vectorforge add demo.vf --id c --vector "[1, 1, 0]"

python3 -m vectorforge search demo.vf --vector "[1, 0, 0]" -k 2 --mode exact

# HNSW index
python3 -m vectorforge build demo.vf --type hnsw
python3 -m vectorforge search demo.vf --vector "[1, 0, 0]" -k 2 --mode ann

# or replace it with an IVF-Flat index
python3 -m vectorforge build demo.vf --type ivf --nlist 2 --nprobe 1 --kmeans-iters 5
python3 -m vectorforge search demo.vf --vector "[1, 0, 0]" -k 2 --mode ann --nprobe 2

# or an IVF-PQ compressed index (dim must be divisible by n_subquantizers)
python3 -m vectorforge build demo.vf --type ivf_pq --nlist 2 --nprobe 1 --n-subquantizers 1 --n-centroids 2 --kmeans-iters 5 --pq-kmeans-iters 5
python3 -m vectorforge search demo.vf --vector "[1, 0, 0]" -k 2 --mode ann --nprobe 2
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

All CLI commands print JSON; failures print `error: …` to stderr and exit with code 1. `create` refuses to overwrite an existing file. Adding vectors to a database that already has an index updates the active index incrementally (HNSW graph or IVF lists). `--ef-search` is accepted only for HNSW indexes and `--nprobe` only for IVF indexes.

### Python API

```python
from vectorforge import VectorForge

engine = VectorForge(dim=3, metric="cosine", M=16, ef_construction=200, ef_search=50, seed=42)
engine.add("a", [1, 0, 0])
engine.add_batch([("b", [0, 1, 0]), ("c", [1, 1, 0])])

engine.search_exact([1, 0, 0], k=2)        # [('a', 1.0), ('c', 0.707...)]

engine.build_index()                       # HNSW (default)
engine.search_ann([1, 0, 0], k=2)          # approximate top-k

engine.build_index("ivf", nlist=64, nprobe=8, kmeans_iters=20)  # IVF-Flat replaces it
engine.search_ann([1, 0, 0], k=2, nprobe=4)

engine.build_index("ivf_pq", nlist=64, nprobe=8, n_subquantizers=8, n_centroids=256)  # IVF-PQ replaces it
engine.search_ann([1, 0, 0], k=2, nprobe=4)

engine.search([1, 0, 0], k=2, mode="auto") # ANN if built, else exact
engine.save("db.vf")
loaded = VectorForge.load("db.vf")         # includes index type, state and parameters
```

Score direction: `cosine` and `dot` are higher-is-better; `euclidean` is lower-is-better. `k == 0`, `k > n`, and empty indexes are handled; invalid dimensions/NaN queries raise `ValueError`. One ANN index is attached at a time; rebuilding with another type replaces it. `dim` must be divisible by `n_subquantizers` for IVF-PQ.

## Tests

```bash
python3 -m unittest discover -s tests -v
```

97 tests (stdlib `unittest`, no test framework dependency) cover metrics, store validation/atomicity/persistence, brute-force correctness vs the pure-Python reference, HNSW recall (≥ 0.95 vs exact on clustered data for all three metrics) and edge cases, IVF-Flat exact-equivalence when all lists are probed, recall with few probes, determinism, k-means edge cases, incremental insertion, deterministic builds, PQ codebook/table/encoding/reconstruction correctness and serialization, IVF-PQ exactness when residuals are representable and high-capacity recall, persistence round-trips (HNSW, IVF and IVF-PQ, plus version-1/version-2 compatibility), corruption handling, and the CLI end-to-end. See [DESIGN.md §10](DESIGN.md#10-correctness-evidence).

## Benchmarks

```bash
python3 -m bench.benchmark                 # HNSW full suite (about 8–10 minutes on Apple M4)
python3 -m bench.benchmark --quick         # tiny smoke run
python3 -m bench.ivf_benchmark             # IVF-Flat suite (about 5 seconds)
python3 -m bench.ivf_benchmark --quick     # tiny IVF smoke run
python3 -m bench.ivfpq_benchmark           # IVF-PQ / PQ suite (about 35 seconds)
python3 -m bench.ivfpq_benchmark --quick   # tiny IVF-PQ smoke run
```

Raw outputs (`*.json`, `*.csv`) and plots (`*.png`) are committed under [`bench/results/`](bench/results), with machine/software info in [`bench/results/environment.json`](bench/results/environment.json). Protocol and discussion: [DESIGN.md §9](DESIGN.md#9-benchmarks).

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

- **HNSW pays off with scale, not at tiny N.** At 1,000 vectors the vectorised BLAS exact scan (0.06 ms) beats pure-Python graph traversal (0.37–0.49 ms); HNSW only wins once the scan's O(N·d) cost outgrows Python-level graph search (100k: 7.06× on clustered, 4.54× on gaussian).
- **Recall is tunable.** On clustered data `ef_search=10` already gives 0.955 recall at 4.23×; `ef=80` reaches 1.000. On hard isotropic Gaussian data recall rises from 0.215 (`ef=10`) to 0.973 (`ef=320`) as latency rises.
- **Isotropic 128-d Gaussian is a genuinely hard case.** At 100k the default `M=16, ef=100` reaches only 0.309 recall (4.54×) — graph traversal struggles when distances concentrate and there is no cluster structure. The 10k sweeps show larger `M`/`ef_search` fixes recall at higher memory/build/latency cost.
- **Build cost.** Construction grows superlinearly with N (clustered 0.72 → 8.86 → 112.22 s; gaussian 0.59 → 13.39 → 209.29 s). `ef_construction` shows diminishing returns past 200 on this data while build time keeps rising.
- **Run-to-run variance.** Recall numbers are deterministic (fixed seeds/data); timings fluctuate (roughly 10–25% on this laptop) because sweep builds were run in separate builds/process phases, so small latency differences should be treated as noise.

#### HNSW optimisation ablation (committed)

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

- **Build and memory:** IVF-Flat is dramatically cheaper to build and smaller than HNSW: 0.35 s and 1.23 MB index at 100k vs 112–209 s and ~62 MB for HNSW. Its build cost is dominated by BLAS k-means iterations; HNSW's is Python-level graph insertion.
- **Clustered data:** with k-means cells aligned to the true clusters, IVF reaches Recall@10 = 1.000 at all measured sizes with `nprobe=8`; at 10k, `nprobe=1` gives 0.982 at 8.69× and `nprobe=2` gives 1.000 at 7.08×. It also beats exact search at 1k (1.37–1.46×).
- **Gaussian data:** with 64 cells and `nprobe=8`, recall is only 0.36–0.38 because true nearest neighbours scatter across cells; recall climbs to 0.807 at `nprobe=32` and 1.000 at `nprobe=64` (all cells, slower than exact due to probe overhead).
- **`nlist` trade-off:** with `nprobe` fixed at 8 on gaussian, more cells → smaller scans (latency 0.426 → 0.093 ms) but a smaller probed fraction (recall 0.727 → 0.257), with more build time and memory.
- **Cross-algorithm at 100k:** HNSW gives 0.735 ms at 0.932 recall (clustered) / 1.48 ms at 0.309 (gaussian); IVF with `nprobe=8` gives 1.75 ms at 1.000 recall (clustered) / 1.78 ms at 0.370 (gaussian). HNSW's tunable graph pays off in recall at low latency on hard data; IVF's defaults are far cheaper to train and store.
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

IVF-PQ index memory = coarse centroids + labels + inverted-list row ids + PQ codes + codebooks. Codes alone are 16 bytes per 128-d vector (32× smaller than a 512-byte float32 vector; 1.6 MB for 100k). "Total" adds the full float32 store, which the engine retains for exact search (and which a future exact-reranking pass could use).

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

- **Compression is real; recall is the price.** With 16-byte codes (32× smaller than float32 vectors) the index at 100k is 3.06 MB vs 1.23 MB IVF-Flat and ~62 MB HNSW; building takes 11 s vs 112–209 s for HNSW. But pure ADC (no exact reranking) recall is modest: gaussian 0.212 at 10k and 0.151 at 100k; clustered falls from 0.758 at 1k to 0.165 at 10k and 0.022 at 100k.
- **Where the loss comes from.** At 10k clustered, extra probes do not help at all (0.165 flat from nprobe=2 to 64): the bottleneck is PQ quantization error on tiny within-cluster margins, not missed cells. Gaussian improves with nprobe (0.082 → 0.321) and with more PQ capacity: `n_subquantizers` 8→32 lifts 0.110→0.327; `n_centroids` 16→256 lifts 0.085→0.212 — each at higher build time, memory, and latency.
- **Latency:** at 100k IVF-PQ is 1.21–1.47 ms (3.3–4.1× faster than exact); at 10k it is 1.4× faster at nprobe=8. Higher nprobe increases recall on gaussian but quickly exceeds exact-search latency in pure Python.
- **Next improvement:** exact reranking of the top ADC candidates (raw vectors are still in the store) would raise recall substantially at low latency cost; not implemented yet. At default settings IVF-PQ is best treated as a high-compression, lower-recall option.

## Demo application (FR10)

```bash
python3 examples/document_search.py
python3 examples/document_search.py --query "bread baking with yeast" --k 3
```

Indexes a built-in 16-document corpus using from-scratch TF-IDF vectors (135 dimensions in the default corpus), builds an HNSW index and answers cosine-similarity queries, printing exact-recall@k next to the returned results. It runs offline with no model downloads; zero-score ties can be ordered differently by HNSW than by exact search.

## Requirements coverage

| ID | Requirement | Status | Where |
| --- | --- | --- | --- |
| FR1 | Store vectors with unique ids and configurable dimensions | Done | `store.py` (`VectorStore`), tests |
| FR2 | Cosine / Euclidean / Dot Product from scratch | Done | `metrics.py` (pure Python) |
| FR3 | Brute-force nearest-neighbour search | Done | `brute.py` (`BruteForceIndex`) |
| FR4 | At least one ANN algorithm from scratch | Done — three: HNSW, IVF-Flat, IVF-PQ | `hnsw.py`, `ivf.py`, `ivfpq.py` (+ `pq.py`) |
| FR5 | Configurable Top-K retrieval | Done | `k`, `ef_search` / `nprobe` in search APIs |
| FR6 | Bulk insertion and index construction | Done | `add_batch`, `build_index`, incremental `add` |
| FR7 | Save and load indexes from disk | Done | `engine.py` + `hnsw.py` / `ivf.py` / `ivfpq.py`, `.vf` / `.vfstore` |
| FR8 | CLI, API, library, or web interface | Done | Python API + `cli.py` |
| FR9 | Benchmark ANN against brute force | Done | `bench/benchmark.py`, `bench/ivf_benchmark.py`, `bench/ivfpq_benchmark.py`, `bench/results/` |
| FR10 | Practical application demo | Done (v0) | `examples/document_search.py` |

### Extras (brownie points progress)

- **Multiple ANN algorithms** — HNSW, IVF-Flat and IVF-PQ, all from scratch, benchmarked side by side (`bench/results/ivf_*`, `ivfpq_*`).
- **Vector compression & quantization** — from-scratch Product Quantization with subspace codebooks and IVF-PQ (`vectorforge/pq.py`, `vectorforge/ivfpq.py`), benchmarked with capacity sweeps (`bench/results/ivfpq_sweep_*`).
- **Dynamic insertion** — incremental `add` / `add_batch` updates an HNSW graph or IVF lists without rebuilding. Deletion is not implemented yet.
- **Original optimisation with ablation evidence** — cosine row pre-normalisation and batched neighbour-distance evaluation; baseline results are committed under `bench/ablation/`.

### From-scratch boundary

The core engine is implemented in this repository. No ANN/vector-index libraries are used (`faiss`, `hnswlib`, `annoy`, `nmslib`, `scann`, `usearch`, `chromadb`, `sklearn.neighbors`, …), and no library black-box distance or clustering/quantization routines (`scipy.spatial.distance`, `sklearn.cluster.KMeans`, PQ libraries). NumPy is used only as a basic numerical helper (float32 storage, dot products, norms, element-wise arithmetic for brute-force scoring, top-k selection helpers, matrix products for k-means assignment/means and PQ distance-table/encoding arithmetic); details in [DESIGN.md §1](DESIGN.md#1-goals-and-constraints).

## Repository layout

```
docs/                 architecture diagram (png/svg) + generator script
vectorforge/          core library (metrics, store, brute, hnsw, ivf, pq, ivfpq, engine, cli)
tests/                unittest suite (test_ivf.py, test_ivfpq.py cover IVF / PQ)
bench/benchmark.py    reproducible HNSW benchmark + plots
bench/ivf_benchmark.py reproducible IVF-Flat benchmark + plots
bench/ivfpq_benchmark.py reproducible IVF-PQ benchmark + plots
bench/results/        committed metrics (json/csv), plots, environment
bench/ablation/       baseline results for the batched-distance optimisation
examples/             document-search demo
DESIGN.md             architecture, algorithms, complexity, experiment analysis
README.md             this file
```

## Limitations & roadmap

- HNSW is pure Python on top of NumPy dot products; at small N the vectorised BLAS brute-force scan is faster (see results). Batched neighbour distances help at scale; native extensions are the next step.
- IVF-Flat trains k-means on all vectors (`_update` uses a dense `k × n` indicator matrix — fine at 100k × 128, not at 10M+), does not retrain centroids on incremental inserts, and needs a larger `nprobe` for high recall on isotropic Gaussian data.
- IVF-PQ's pure ADC search is lossy: on tight clustered data within-cluster margins are smaller than PQ quantization error, so recall is low at defaults (0.022 at 100k clustered); raising `n_subquantizers`/`n_centroids`/`nprobe` helps but costs memory/build/latency. Exact reranking of top candidates is not implemented yet. Raw float32 vectors remain in the store (needed for exact search), so total memory still includes them.
- High-dimensional isotropic Gaussian data is intrinsically hard for both indexes; HNSW recall is low at 100k with M=16/ef=100 and improves with larger M/ef (see sweeps); IVF improves with larger `nprobe` or smaller `nlist`.
- Squared L2 is used internally for ordering; returned Euclidean scores are true L2 distances.
- No deletion, metadata filtering, PQ/SQ quantization, multithreading or real-world embedding dataset yet.
- Demo video to be recorded (≤ 10 min) and linked here before submission; repository must be public.

## Submission reminder

Before the **20 January 2027** deadline verify: GitHub repo is public; `README.md` includes the demo-video link (publicly accessible without requesting permission, ≤ 10 minutes); benchmarks/results and tests reproduce from a fresh clone; `DESIGN.md` matches the implementation.
