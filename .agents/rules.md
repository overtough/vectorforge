# VectorForge — Project Rules & Constraints

These rules apply to all design, code, benchmarks, documentation, and agent actions in this repository.

---

## 1. Non-Negotiable Implementation Constraints

1. **No Existing ANN / Vector Index Libraries in Core Engine**:
   - Prohibited for core implementation: `FAISS`, `ChromaDB`, `Pinecone`, `Milvus`, `Annoy`, `hnswlib`, `scann`, `usearch`, `nmslib`, `sklearn.neighbors`, or any prebuilt vector indexing / nearest-neighbour search library.
   - Allowed: language standard libraries, standard data structures, basic numerical libraries (e.g., `NumPy`), pretrained embedding models (for FR10 only), and plotting/visualization libraries.
2. **Everything Core Built From Scratch**:
   - Distance/similarity metrics (Cosine Similarity, Euclidean Distance, Dot Product) must be implemented independently.
   - Brute-force exact search, ANN indexing algorithms, retrieval logic, and any supporting algorithms (e.g., k-means clustering if implementing IVF, graph construction/search if implementing HNSW, codebook training if implementing PQ) must be written from scratch.
   - Do not delegate core algorithmic steps to library black boxes (e.g., no `scipy.spatial.distance`, no `sklearn.cluster.KMeans`).
3. **External Libraries Boundary**:
   - If a numerical helper is used (e.g., BLAS/NumPy dot products or matrix operations), confirm it stays clearly within "basic numerical libraries" and document exact usage in `DESIGN.md`.

---

## 2. AI Usage, Originality & Explainability

1. **Every Line Must Be Understandable & Justifiable**:
   - Evaluation may ask the participant to explain or modify any part of the implementation live.
   - Favor clean, readable, well-structured algorithms over clever obfuscated code.
   - Document key trade-offs, invariants, edge cases, and complexity analysis in `DESIGN.md` as components are built.
2. **Original Engineering Over Boilerplate**:
   - Clearly document any algorithmic optimizations, data-layout choices, or heuristics and back them with ablation/benchmark evidence.

---

## 3. Correctness & API Guardrails

1. **FR Compliance**:
   - Unique vector IDs must be enforced (reject or explicitly handle duplicates; document behavior).
   - Dimensions must be configurable and validated on insert/query/load.
   - Support all 3 metrics: Cosine Similarity, Euclidean Distance, Dot Product (be explicit about higher-is-better similarity vs. lower-is-better distance, and zero-vector handling for cosine).
   - Support configurable `Top-K` (including edge cases like `K > N`, `K == 0`, empty index, ties).
   - Disk persistence (save/load) must faithfully round-trip vectors, IDs, dimension, metric, index parameters, and graph/cluster structures (and metadata if present).
2. **Test Coverage**:
   - Every core module (storage, metrics, brute-force, ANN index, persistence, filtering/deletion if added) must have automated unit/integration tests covering happy paths and edge cases.
   - Always cross-check ANN implementations against exact brute-force results in tests (sanity check on small datasets and expected high Recall@K bounds).

---

## 4. Benchmarking & Experimental Rigor

1. **No Unsubstantiated Claims**:
   - Never write performance numbers in `README.md`, `DESIGN.md`, or slides unless produced by committed, reproducible benchmark scripts and saved result files.
2. **Standardized Benchmark Protocol**:
   - Fix and record random seeds, hardware/CPU/RAM/OS specs, compiler/runtime flags, dataset details, `K`, query count, and warm-up policy.
   - Cover at least `1,000`, `10,000`, and `100,000` vectors, with at least one dataset having `>= 128` dimensions.
   - Compute `Recall@K` strictly as: `|Exact Top-K ∩ Approximate Top-K| / K`.
   - Always report: `Recall@K`, `Query Latency`, `Index Construction Time`, `Memory Consumption`, and `Speedup` vs. brute-force.
   - Sweep algorithm-specific parameters and generate clear trade-off plots (accuracy vs. latency, memory vs. recall, scaling vs. N).
3. **Fair Comparisons**:
   - Brute-force and ANN benchmarks must run on the exact same data, queries, distance metric, and machine/build mode.

---

## 5. Repository & Documentation Hygiene

1. **Well-Organised Project Structure**:
   - Separate core library/engine code, CLI/API/app layer, benchmarks, plots/results, tests, and docs cleanly.
   - Do not commit large raw datasets, compiled binaries, or temporary scratch artifacts unless intentionally small fixtures.
2. **Docs Stay in Sync**:
   - Update `README.md` when CLI/API/install/run commands change.
   - Update `DESIGN.md` when architecture, algorithms, file format, or complexity trade-offs change.
   - Never put secrets, API keys, or private credentials in the repo.
3. **Demo Readiness**:
   - Keep the real-world application (FR10) and demo workflow easy to run cleanly from a fresh setup before the **20 January 2027** deadline.

---

## 6. Agent Working Rules

1. **Read & Maintain Context**:
   - Keep `.agents/memory.md` updated whenever major architectural decisions are made, milestones complete, or FR statuses change.
2. **Ask Before Locking Major Choices**:
   - Confirm language/stack, primary ANN algorithm(s), interface, and FR10 application with the user before writing large amounts of code.
3. **Verify Before Declaring Done**:
   - Run relevant tests/checks after implementing or modifying code, and report exact outcomes honestly.
4. **Stay Focused on Evaluation Weights**:
   - Prioritize Algorithmic Implementation (30%), Correctness (20%), Benchmarking (20%), and Performance (15%) before secondary polish.
5. **Respect Submission Rules**:
   - Remind the user before final submission to verify the GitHub repo is public, the demo video is `<= 10 minutes`, publicly accessible without requesting permission, and linked in `README.md`.
