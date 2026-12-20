# VectorForge: 3-week plan

A vector search engine built from scratch for the ACM IIT Roorkee Winter Open Projects.

- **Build window:** 20 December 2026 to 9 January 2027 (3 weeks)
- **Buffer:** 10 to 20 January, for fixes, the demo video and submission
- **Final deadline:** 20 January 2027

## Approach

| Decision | Choice | Reason |
|---|---|---|
| Language | Python 3.11 | Fast to build, test and plot in |
| Numerics | NumPy, plus Numba for hot loops from Week 2 | NumPy is explicitly allowed. HNSW's graph walk is too slow in pure Python. Numba only compiles our own code. |
| Baseline | Exact brute force | Required, and the ground truth for every recall figure |
| ANN index 1 | IVF-Flat with our own k-means | Simple to explain, with one clear speed/recall knob (`nprobe`) |
| ANN index 2 | HNSW | Usually the strongest speed/recall trade-off, at a memory cost |
| Compression | Product Quantization, combined as IVF-PQ | Shows the memory side of the trade-off |
| Application | Semantic search over research papers | Easy to demo, and metadata filters (year, category) fit naturally |

**Not allowed in the core:** FAISS, ChromaDB, Pinecone, Milvus, Annoy, hnswlib, or any ready-made
nearest-neighbour or clustering code. scikit-learn's `KMeans` and `NearestNeighbors` are therefore out too.

## Week 1 (20 to 26 December): storage and exact search

| Task | Covers |
|---|---|
| Vector store: unique IDs, fixed configurable dimension, growable contiguous `float32` array | FR1 |
| Bulk insert with validation (wrong dimension, duplicate IDs, NaN or infinity) | FR6 |
| Cosine, Euclidean and dot product, each with a plain-loop reference and a vectorised version | FR2 |
| Brute-force search, with queries processed in batches to bound memory | FR3 |
| Top-K by partial selection, with deterministic tie-breaking | FR5 |
| Save and load the store | FR7 (part) |
| CLI: `build`, `search`, `info` | FR8 (part) |
| Benchmark harness, and baseline at 1k, 10k and 100k vectors, 128 dimensions | FR9 (part) |
| Unit tests, README, first version of DESIGN.md | Deliverables |

**Done when:** vectorised search matches the plain-loop reference on random data for all three metrics,
all tests pass, and baseline results are saved in the repository.

**Be able to explain:**
- Why brute force costs O(ND) per query, and why it is still fast for small N
- Why cosine similarity becomes a dot product after normalising
- How `||a - b||² = ||a||² + ||b||² - 2a·b` speeds up Euclidean search, and where it loses precision
- Why partial selection beats a full sort for top-K

## Week 2 (27 December to 2 January): ANN indexes

| Task | Covers |
|---|---|
| K-means from scratch: k-means++ seeding, Lloyd iterations, empty-cluster handling | FR4 |
| IVF-Flat: inverted lists, `nlist` and `nprobe` | FR4 |
| HNSW: layered graph, `M`, `efConstruction`, `efSearch`, neighbour-selection heuristic | Brownie: multiple ANN algorithms |
| Dynamic insert, and deletion using tombstones | Brownie: dynamic updates |
| Versioned save and load for every index | FR7 |
| Recall@K, and first recall vs latency sweeps | FR9 |

**Done when:** IVF with `nprobe = nlist` returns exactly the brute-force result, at least one index reaches
Recall@10 of 0.95 while beating brute force at 100k vectors, and a reloaded index gives identical results.

**Be able to explain:**
- What `nprobe` and `efSearch` change, and why recall rises with them
- Why HNSW needs several layers, and what the neighbour heuristic prevents
- Why IVF misses neighbours near cluster boundaries

## Week 3 (3 to 9 January): optimisation, application, analysis

| Task | Covers |
|---|---|
| Product Quantization and IVF-PQ, with exact re-ranking | Brownie: compression |
| Multithreaded batch queries | Brownie: parallelism |
| Metadata filtering | Brownie: filtering |
| Research-paper search with a small web interface | FR8, FR10 |
| Full benchmarks at 1k, 10k and 100k on a real 128-dimension dataset (SIFT); 1M if time allows | FR9, brownie: 1M vectors |
| Plots: recall vs latency, memory vs recall, build time vs N, speedup vs N | Analysis |
| Final README and DESIGN.md with complexity analysis and limitations | Deliverables |

**Done when:** every number in the README can be regenerated with one documented command, and the
application runs from a clean clone.

**Be able to explain:**
- How PQ turns distance calculations into table lookups
- Which index you would choose for a given memory or latency budget, using your own results

## Buffer (10 to 20 January)

- 10 to 13 January: fix issues, test installation from a clean clone
- 14 to 17 January: record the demo video (10 minutes at most) and link it in the README with open access
- 18 to 20 January: final check and submission

## Evaluation weights

| Criterion | Weight | Where it is earned |
|---|---|---|
| Algorithmic implementation | 30% | Week 2, PQ in Week 3 |
| Correctness and functionality | 20% | Tests every week |
| Benchmarking and analysis | 20% | Harness in Week 1, full study in Week 3 |
| Performance and optimisation | 15% | Weeks 2 and 3 |
| Code quality and documentation | 10% | Every week |
| Demonstration and application | 5% | Week 3 and buffer |

## Risks

| Risk | Response |
|---|---|
| HNSW takes longer than planned | IVF comes first and alone satisfies FR4 |
| Synthetic data gives misleading recall | Use clustered data early and real SIFT data for final claims |
| 1M vectors strain 16 GB of RAM | Treat 1M as optional. Raw vectors need about 0.5 GB, and HNSW links come on top. |
| Timing noise on a laptop | Warm up, repeat runs, report median and p95, record the hardware |
