# VectorForge

A vector search engine built from scratch — exact brute-force search plus an HNSW approximate nearest-neighbour index, with Cosine, Euclidean and Dot-Product metrics written by hand, a Python library, a JSON CLI, single-file persistence, reproducible benchmarks, and a small document-retrieval demo.

Built for the ACM Student Chapter IIT Roorkee **VectorForge** problem statement. See [DESIGN.md](DESIGN.md) for architecture, algorithms, complexity and experiment analysis.

---

## Features

- **Storage** (`vectorforge/store.py`): unique string ids, configurable dimension, float32 vectors, atomic batch inserts, duplicate/dimension/NaN rejection, binary save/load.
- **Metrics from scratch** (`vectorforge/metrics.py`): cosine similarity, Euclidean distance, dot product — pure Python; explicit zero-vector cosine rule (0.0) and score-direction conventions.
- **Exact search** (`vectorforge/brute.py`): vectorised brute-force Top-K, the ground-truth baseline (ties broken by insertion order).
- **ANN from scratch** (`vectorforge/hnsw.py`): HNSW graph (layered links, ef construction/search, Algorithm 4 diversity heuristic, cosine row normalisation), incremental insertion, deterministic seeded builds.
- **Persistence** (`vectorforge/engine.py`): single `.vf` file round-trips vectors, ids, dimension, metric, HNSW parameters, levels and adjacency; validated load; atomic save.
- **Interfaces**: Python library `VectorForge` and CLI `python -m vectorforge` (`create`, `add`, `add-batch`, `build`, `search`, `info`).
- **Benchmarks** (`bench/benchmark.py`): 1k / 10k / 100k vectors, 128-d, two data distributions, Recall@K / latency / build time / memory / speedup, parameter sweeps, plots, committed raw results.
- **Demo app** (`examples/document_search.py`): TF-IDF document retrieval using the engine's HNSW index.

## Architecture

![VectorForge architecture](docs/architecture.png)

Interfaces → `VectorForge` facade (`engine.py`) → core structures (`VectorStore`, `BruteForceIndex`, `HnswIndex`) → shared foundations (`metrics.py`, persistence, NumPy helpers). Full explanation, editable Mermaid source and per-file layout: [DESIGN.md §2](DESIGN.md#2-architecture-and-repository-layout).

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
python3 -m vectorforge build demo.vf
python3 -m vectorforge search demo.vf --vector "[1, 0, 0]" -k 2 --mode ann
python3 -m vectorforge info demo.vf
```

For bulk data, `add-batch` reads a `.npy` matrix `(n, dim)` and a text file with one id per line:

```bash
python3 -m vectorforge create big.vf --dim 128 --metric cosine
python3 -m vectorforge add-batch big.vf --vectors vectors.npy --ids ids.txt
python3 -m vectorforge build big.vf --M 16 --ef-construction 200 --ef-search 50
```

All CLI commands print JSON; failures print `error: …` to stderr and exit with code 1. `create` refuses to overwrite an existing file. Adding vectors to a database that already has an index updates the HNSW graph incrementally.

### Python API

```python
from vectorforge import VectorForge

engine = VectorForge(dim=3, metric="cosine", M=16, ef_construction=200, ef_search=50, seed=42)
engine.add("a", [1, 0, 0])
engine.add_batch([("b", [0, 1, 0]), ("c", [1, 1, 0])])

engine.search_exact([1, 0, 0], k=2)        # [('a', 1.0), ('c', 0.707...)]
engine.build_index()                       # HNSW over everything stored
engine.search_ann([1, 0, 0], k=2)          # approximate top-k
engine.search([1, 0, 0], k=2, mode="auto") # ANN if built, else exact
engine.save("db.vf")
loaded = VectorForge.load("db.vf")         # includes index + parameters
```

Score direction: `cosine` and `dot` are higher-is-better; `euclidean` is lower-is-better. `k == 0`, `k > n`, and empty indexes are handled; invalid dimensions/NaN queries raise `ValueError`.

## Tests

```bash
python3 -m unittest discover -s tests -v
```

56 tests (stdlib `unittest`, no test framework dependency) cover metrics, store validation/atomicity/persistence, brute-force correctness vs the pure-Python reference, HNSW recall (≥ 0.95 vs exact on clustered data for all three metrics) and edge cases, incremental insertion, deterministic builds, persistence round-trips and corruption handling, and the CLI end-to-end. See [DESIGN.md §10](DESIGN.md#10-correctness-evidence).

## Benchmarks

```bash
python3 -m bench.benchmark                 # full suite (about 8–10 minutes on Apple M4)
python3 -m bench.benchmark --quick         # tiny smoke run
python3 -m bench.benchmark --out bench/results   # default output directory
```

Raw outputs (`*.json`, `*.csv`) and plots (`*.png`) are committed under [`bench/results/`](bench/results), with machine/software info in [`bench/results/environment.json`](bench/results/environment.json). Protocol and discussion: [DESIGN.md §9](DESIGN.md#9-benchmarks).

### Results

**Environment:** Apple M4 (10 cores), macOS 27.4 arm64, Python 3.14.7, NumPy 2.5.2. Protocol: cosine, 128-d, K=10, 100 held-out queries, seeds 42 (data) / 7 (HNSW), `M=16`, `ef_construction=200`, `ef_search=100`; 5 warm-up queries; `speedup = exact_ms / ann_ms` (>1 means HNSW is faster). Raw data: [`bench/results/`](bench/results); machine info: [`environment.json`](bench/results/environment.json).

#### Scale: exact brute force vs HNSW

| Dataset | N | Build (s) | Exact (ms/query) | HNSW (ms/query) | Speedup | Recall@10 | Total memory (MB) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| clustered | 1,000 | 0.72 | 0.058 | 0.370 | 0.16× | 1.000 | 1.14 |
| clustered | 10,000 | 8.86 | 0.403 | 0.292 | 1.38× | 1.000 | 11.33 |
| clustered | 100,000 | 112.22 | 5.192 | 0.735 | 7.06× | 0.932 | 113.17 |
| gaussian | 1,000 | 0.59 | 0.056 | 0.486 | 0.12× | 0.998 | 1.14 |
| gaussian | 10,000 | 13.39 | 0.401 | 0.970 | 0.41× | 0.771 | 11.36 |
| gaussian | 100,000 | 209.29 | 6.718 | 1.480 | 4.54× | 0.309 | 113.37 |

Memory is the packed logical footprint (float32 vectors + HNSW adjacency + normalised cosine copy); Python object overhead is excluded. At 100k this is 51.2 MB of vectors + 62.0–62.2 MB of index.

#### `ef_search` sweep at N=10,000 (`M=16`, `ef_construction=200`)

| `ef_search` | clustered recall | clustered ms | clustered speedup | gaussian recall | gaussian ms | gaussian speedup |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 10 | 0.955 | 0.094 | 4.23× | 0.215 | 0.142 | 2.84× |
| 20 | 0.994 | 0.120 | 3.30× | 0.351 | 0.209 | 1.92× |
| 40 | 0.999 | 0.171 | 2.32× | 0.505 | 0.374 | 1.07× |
| 80 | 1.000 | 0.242 | 1.64× | 0.697 | 0.664 | 0.61× |
| 160 | 1.000 | 0.399 | 1.00× | 0.886 | 1.182 | 0.34× |
| 320 | 1.000 | 0.806 | 0.49× | 0.973 | 2.497 | 0.16× |

#### `M` sweep at N=10,000 on gaussian (`ef_construction=200`, `ef_search=100`)

| M | Build (s) | Recall@10 | HNSW (ms) | Index memory (MB) | Total memory (MB) |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 4 | 9.91 | 0.239 | 0.499 | 5.5 | 10.6 |
| 8 | 10.62 | 0.499 | 0.614 | 5.7 | 10.8 |
| 16 | 12.33 | 0.771 | 0.729 | 6.2 | 11.4 |
| 32 | 18.30 | 0.938 | 1.146 | 7.3 | 12.4 |

#### `ef_construction` sweep at N=10,000 on gaussian (`M=16`, `ef_search=100`)

| `ef_construction` | Build (s) | Recall@10 |
| ---: | ---: | ---: |
| 50 | 4.69 | 0.718 |
| 100 | 7.31 | 0.758 |
| 200 | 11.73 | 0.771 |
| 400 | 21.08 | 0.778 |

![Recall vs latency](bench/results/recall_vs_latency.png)

![Scaling](bench/results/scaling.png)

![Construction sweeps](bench/results/construction_sweeps.png)

#### What the numbers say

- **HNSW pays off with scale, not at tiny N.** At 1,000 vectors the vectorised BLAS exact scan (0.06 ms) beats pure-Python graph traversal (0.37–0.49 ms); HNSW only wins once the scan's O(N·d) cost outgrows Python-level graph search (100k: 7.06× on clustered, 4.54× on gaussian).
- **Recall is tunable.** On clustered data `ef_search=10` already gives 0.955 recall at 4.23×; `ef=80` reaches 1.000. On hard isotropic Gaussian data recall rises from 0.215 (`ef=10`) to 0.973 (`ef=320`) as latency rises.
- **Isotropic 128-d Gaussian is a genuinely hard case.** At 100k the default `M=16, ef=100` reaches only 0.309 recall (4.54×) — graph traversal struggles when distances concentrate and there is no cluster structure. The 10k sweeps show larger `M`/`ef_search` fixes recall at higher memory/build/latency cost.
- **Build cost.** Construction grows superlinearly with N (clustered 0.72 → 8.86 → 112.22 s; gaussian 0.59 → 13.39 → 209.29 s). `ef_construction` shows diminishing returns past 200 on this data while build time keeps rising.
- **Run-to-run variance.** Recall numbers are deterministic (fixed seeds/data); timings fluctuate (roughly 10–25% on this laptop) because sweep builds were run in separate builds/process phases, so small latency differences should be treated as noise.

#### Optimisation ablation (committed)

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
| FR4 | At least one ANN algorithm from scratch | Done | `hnsw.py` (`HnswIndex`) |
| FR5 | Configurable Top-K retrieval | Done | `k`, `ef_search` in all search APIs |
| FR6 | Bulk insertion and index construction | Done | `add_batch`, `build_index`, incremental `add` |
| FR7 | Save and load indexes from disk | Done | `engine.py` + `store.py`, `.vf` / `.vfstore` |
| FR8 | CLI, API, library, or web interface | Done | Python API + `cli.py` |
| FR9 | Benchmark ANN against brute force | Done | `bench/benchmark.py`, `bench/results/` |
| FR10 | Practical application demo | Done (v0) | `examples/document_search.py` |

### From-scratch boundary

The core engine is implemented in this repository. No ANN/vector-index libraries are used (`faiss`, `hnswlib`, `annoy`, `nmslib`, `scann`, `usearch`, `chromadb`, `sklearn.neighbors`, …), and no library black-box distance or clustering routines (`scipy.spatial.distance`, `sklearn.cluster.KMeans`). NumPy is used only as a basic numerical helper (float32 storage, dot products, norms, element-wise arithmetic for brute-force scoring, top-k selection helpers); details in [DESIGN.md §1](DESIGN.md#1-goals-and-constraints).

## Repository layout

```
docs/                 architecture diagram (png/svg) + generator script
vectorforge/          core library (metrics, store, brute, hnsw, engine, cli)
tests/                unittest suite
bench/benchmark.py    reproducible benchmark + plots
bench/results/        committed metrics (json/csv), plots, environment
bench/ablation/       baseline results for the batched-distance optimisation
examples/             document-search demo
DESIGN.md             architecture, algorithms, complexity, experiment analysis
README.md             this file
```

## Limitations & roadmap

- HNSW is pure Python on top of NumPy dot products; at small N the vectorised BLAS brute-force scan is faster (see results). Large-N and recall-focused speedups come from batching neighbour distances (implemented) and could go further with native extensions.
- High-dimensional isotropic Gaussian data is intrinsically hard for graph indexes; recall is low at 100k with M=16/ef=100 and improves with larger M/ef (see sweeps).
- Squared L2 is used internally for ordering; returned Euclidean scores are true L2 distances.
- No deletion, metadata filtering, quantization, multithreading or real-world embedding dataset yet.
- Demo video to be recorded (≤ 10 min) and linked here before submission; repository must be public.

## Submission reminder

Before the **20 January 2027** deadline verify: GitHub repo is public; `README.md` includes the demo-video link (publicly accessible without requesting permission, ≤ 10 minutes); benchmarks/results and tests reproduce from a fresh clone; `DESIGN.md` matches the implementation.
