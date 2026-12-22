# VectorForge — Project Memory

> **Source**: VectorForge Problem Statement · ACM Student Chapter IIT Roorkee  
> **Initialized**: 2026-12-21  
> **Submission Deadline**: **20 January 2027**

---

## 1. Project Overview

Build a **Vector Search Engine from Scratch** (**VectorForge**), backed by reproducible experimental results demonstrating its performance, scalability, and limitations.

---

## 2. Mandatory Functional Requirements (FR1–FR10)

| ID | Requirement | Status |
| --- | --- | --- |
| FR1 | Store vectors with unique identifiers and configurable dimensions. | Done (VectorStore, validation, tests) |
| FR2 | Implement Cosine Similarity, Euclidean Distance, and Dot Product from scratch. | Done (pure-Python metrics + tests) |
| FR3 | Implement brute-force nearest-neighbour search. | Done (BruteForceIndex + tests) |
| FR4 | Implement at least one ANN algorithm from scratch. | Done (HNSW from scratch: insertion, search, heuristic) |
| FR5 | Support configurable Top-K nearest-neighbour retrieval. | Done (k incl. edge cases, ef_search override) |
| FR6 | Support bulk vector insertion and index construction. | Done (add_batch, build_index, incremental insertion) |
| FR7 | Support saving and loading indexes from disk. | Done (single .vf file, atomic save, validated load, tests) |
| FR8 | Provide a CLI, API, library, or web interface. | Done (Python library + `python -m vectorforge` CLI) |
| FR9 | Benchmark approximate search against brute-force search. | Done (scale + ef/M/efc sweeps, plots, results + ablation in `bench/results`, `bench/ablation`; documented in README/DESIGN) |
| FR10 | Demonstrate a practical application using your search engine. | Demo v0 done (examples/document_search.py: TF-IDF document search with HNSW) |

---

## 3. Brownie Points (Optional Enhancements)

- [ ] Multiple ANN algorithms (e.g., HNSW, IVF, LSH, PQ/IVF-PQ, etc.)
- [ ] Dynamic insertion and deletion of vectors
- [ ] Multithreading and parallel query processing
- [ ] Vector compression and quantization (e.g., SQ / PQ)
- [ ] Metadata-based filtering
- [ ] Interactive visualization of the search process
- [ ] Benchmarking on 1,000,000+ vectors
- [ ] Original algorithmic optimizations supported by experimental results

---

## 4. Benchmarking & Analysis Requirements

- **Dataset sizes**: at least `1,000`, `10,000`, and `100,000` vectors.
- **Dimensionality**: at least one dataset with `>= 128` dimensions.
- **Baseline**: brute-force exact search.
- **Required metrics**:
  - `Recall@K`: fraction of actual nearest neighbours retrieved
    $$\text{Recall@K} = \frac{|\text{Exact Top-K} \cap \text{Approximate Top-K}|}{K}$$
  - `Query Latency`: average time per query
  - `Index Construction Time`: time required to build the index
  - `Memory Consumption`: memory occupied by vectors and indexing structures
  - `Speedup`: improvement over brute-force search
- **Parameter sweeps**: experiment with algorithm-specific parameters and produce plots showing trade-offs between accuracy, speed, and memory consumption.
- **Reproducibility**: all performance claims must be supported by reproducible experiments.

---

## 5. Real-World Application Options (Pick at Least One)

- Semantic document search
- Image similarity search
- Movie or music recommendation
- Research paper retrieval
- Duplicate detection
- Retrieval-Augmented Generation (RAG)
- Custom original application idea

---

## 6. Evaluation Criteria (100%)

| Criteria | Weightage |
| --- | --- |
| Algorithmic Implementation | 30% |
| Correctness and Functionality | 20% |
| Benchmarking and Experimental Analysis | 20% |
| Performance and Optimization | 15% |
| Code Quality and Documentation | 10% |
| Demonstration and Application | 5% |
| **Total** | **100%** |

---

## 7. Deliverables Checklist

Submit a **public GitHub repository link** containing:

- [ ] Complete source code with a well-organised project structure
- [ ] `README.md` with installation instructions, execution commands, and example usage
- [ ] `DESIGN.md` explaining architecture, algorithms, design decisions, complexity analysis, and limitations
- [ ] Benchmarking scripts, experimental results, and performance plots
- [ ] Test cases demonstrating correctness
- [ ] Demo video (up to 10 minutes) explaining the implementation, demonstrating the working search engine, and discussing experimental results — link included in `README.md` and accessible without requesting permission

---

## 8. Suggested Timeline

| Period | Milestone |
| --- | --- |
| 18–24 Dec 2026 | Study vector search, implement storage and brute-force search |
| 25–31 Dec 2026 | Design and implement an ANN algorithm |
| 1–7 Jan 2027 | Optimization, index persistence, and application development |
| 8–14 Jan 2027 | Benchmarking and experimental analysis |
| 15–20 Jan 2027 | Testing, documentation, demo video, and submission |

**Note**: Current date is 2026-12-21 — right inside Milestone 1 (18–24 Dec).

---

## 9. Reference Resources

- [ANN Benchmarks and Datasets](https://ann-benchmarks.com/)
- [HNSW Research Paper](https://arxiv.org/abs/1603.09320)
- [Product Quantization for Nearest Neighbor Search](https://doi.org/10.1109/TPAMI.2010.57)
- [Billion-scale Similarity Search with GPUs](https://arxiv.org/abs/1702.08734)
- [FAISS Wiki — Concepts and Indexing Techniques](https://github.com/facebookresearch/faiss/wiki)
- [Sentence Transformers](https://www.sbert.net/)
- [Hugging Face Datasets](https://huggingface.co/datasets)

---

## 10. Current State & Open Decisions

### Workspace State
- Repository root: `/Users/anuragkrishnavennela/Projects/ACM`
- Git repo initialized. Source in `vectorforge/`, tests in `tests/`, benchmark in `bench/`, demo in `examples/`, docs `README.md` + `DESIGN.md`, benchmark outputs in `bench/results/`.
- `python -m unittest discover -s tests` -> 56 tests passing.
- Full benchmark completed: `bench/results/` (scale, sweeps, plots, environment) + `bench/ablation/baseline_per_neighbor/` (pre-optimisation baseline). Headlines: clustered 100k build 112.2s, exact 5.19ms → HNSW 0.735ms (7.06×), recall 0.932; gaussian 100k build 209.3s, exact 6.72ms → HNSW 1.48ms (4.54×), recall 0.309 (hard isotropic data; M=32/ef=320 sweeps show 0.94–0.97 at 10k). Pure-Python HNSW loses to BLAS exact at N≤10k; wins at 100k.
- `README.md` and `DESIGN.md` complete with measured results; 56 tests pass; `examples/document_search.py` demo works offline.
- Remaining deliverables: public GitHub repo push and ≤10-min demo video link (user must record). Next technical milestones: IVF-Flat/PQ brownie points, deletion, real-world embedding demo, native speedups.

### Decisions Taken (provisional defaults while user said "start working" — confirm if you want changes)
1. **Language/runtime:** Python 3.10+ with NumPy for basic linear algebra only (per rules); core algorithms pure Python. Tested on Python 3.14 / NumPy 2.5.2 (Apple M4).
2. **ANN algorithm:** HNSW from scratch (M=16, ef_construction=200, ef_search=50 default; heuristic neighbour selection; cosine row pre-normalisation). Other algorithms (IVF-Flat, PQ, LSH) deferred — next priority for brownie points.
3. **Persistence:** single custom binary `.vf` file (magic `VFORGE1\n` + JSON header + float32 vectors + uint32 adjacency), atomic write, validated load; standalone store format `.vfstore`. No checksum yet.
4. **Interface:** Python library (`VectorForge`) + JSON CLI (`python -m vectorforge create|add|add-batch|build|search|info`).
5. **FR10 application:** `examples/document_search.py` — built-in 16-document corpus, from-scratch TF-IDF vectors, HNSW cosine search, predefined + custom queries (offline, no embedding model).
6. **Benchmark datasets:** synthetic clustered (64 centers + noise, 128-d) and isotropic Gaussian (128-d), N ∈ {1000, 10000, 100000}, cosine, K=10, 100 queries, seeds 42 (data) / 7 (HNSW). Parameter sweeps for ef_search, M, ef_construction.
7. **Brownie points:** none yet; planned order IVF-Flat (+PQ), deletion, metadata filtering, multithreading, 1M+ benchmark.

---

## 11. Decision Log

| Date | Decision | Rationale |
| --- | --- | --- |
| 2026-12-21 | Created `.agents/memory.md` and `.agents/rules.md` from the official VectorForge problem statement. | Establish persistent project spec, constraints, and working rules before architecture and implementation. |
| 2026-12-21 | Stack: Python + NumPy (basic linear algebra only); pure-Python metrics and algorithms. | Fastest path to a correct, explainable engine within the timeline; NumPy allowed by rules for basic numerical helpers. |
| 2026-12-21 | Primary ANN: HNSW from scratch; single-file custom binary persistence; library + CLI. | Highest algorithmic score per line of code; CLI+library satisfy FR8 with no server dependency. |
| 2026-12-21 | FR10 demo: TF-IDF document retrieval over a built-in mini corpus. | Offline, zero model downloads, exercises cosine + HNSW end-to-end. |
| 2026-12-21 | Benchmarks: clustered + Gaussian synthetic datasets (128-d), 1k/10k/100k. | Reproducible offline; easy + hard distributions expose real recall/speed trade-offs. |
| 2026-12-21 | HNSW optimization: cosine row pre-normalisation + batched neighbour distances in search/pruning (not heuristic); baseline results kept under `bench/ablation/baseline_per_neighbor`. | Measured: gaussian 100k build −30%, query −16%; clustered 100k query −17%; recall unchanged. Heuristic batching was reverted (slower on clustered due to lost short-circuiting). |
| 2026-12-21 | Experiment findings recorded in README/DESIGN. | BLAS-vectorised exact beats pure-Python HNSW below ~10k–100k; isotropic Gaussian 128-d is hard for graph ANN at defaults; sweep evidence supports tunable recall/speed/memory. |
