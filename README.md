# VectorForge

A vector search engine built from scratch, for the ACM IIT Roorkee Winter Open Projects 2026-27.

- **Exact search** by brute force, and two approximate indexes: **IVF-Flat** (with our own k-means) and **HNSW**
- Cosine similarity, Euclidean distance and dot product
- Insertion and deletion after an index is built
- Every index saves to, and loads from, a single file
- Python library and command-line interface

Weeks 1 and 2 of [PLAN.md](PLAN.md) are done. Compression, parallel queries, filtering, the demo
application and tests on real data come in Week 3. [DESIGN.md](DESIGN.md) explains how it works.

## Install

Needs Python 3.10 or newer.

```
git clone https://github.com/Piyoosh693/VectorForge.git
cd VectorForge
python -m pip install -e ".[dev]"
```

## Use

From Python:

```python
import numpy as np
from vectorforge import HNSWIndex, VectorStore, load_index, save_index

vectors = np.random.default_rng(0).normal(size=(1000, 128)).astype("float32")
store = VectorStore(dim=128)
store.add_batch(range(1000), vectors)

index = HNSWIndex(store, metric="cosine")  # or IVFIndex, or BruteForceIndex
ids, scores = index.search(vectors[:3], k=5)

store.add(1000, vectors[0])  # found by the next search
store.delete(7)              # never returned again

save_index(index, "index.vf")
index = load_index("index.vf")
```

From the command line, with vectors in NumPy `.npy` files:

```
python -m vectorforge.cli build --input vectors.npy --index hnsw --metric cosine --output index.vf
python -m vectorforge.cli info --store index.vf
python -m vectorforge.cli search --store index.vf --queries queries.npy --k 5 --ef 100
```

`--index` is `flat` (exact, the default), `ivf` or `hnsw`. Raise `--nprobe` (IVF) or `--ef` (HNSW)
for better recall and slower queries. The first HNSW run takes a few extra seconds to compile.

## Results

100,000 clustered synthetic vectors, 128 dimensions, cosine, top 10, one query at a time. For each
index, the fastest setting tested that reached a Recall@10 of 0.95, and of 0.99:

| Index | Setting | Recall@10 | Median latency | Speedup | Build time | Index memory |
|---|---|---|---|---|---|---|
| Brute force | | 1.000 | 6.28 ms | 1x | none | none |
| IVF | nprobe 4 | 0.977 | 0.53 ms | 11.8x | 7.3 s | 1.0 MB |
| IVF | nprobe 8 | 1.000 | 0.91 ms | 6.9x | 7.3 s | 1.0 MB |
| HNSW | ef 40 | 0.956 | 0.38 ms | 16.5x | 41.5 s | 15.6 MB |
| HNSW | ef 80 | 0.993 | 0.46 ms | 13.6x | 41.5 s | 15.6 MB |

The vectors themselves take another 51.2 MB.

![Recall against latency](results/ann.png)

At 1,000 vectors brute force is as fast as either index, so an index is not worth building.

Two cautions: the synthetic clusters are well separated, which makes the search easier than on many
real datasets, and timings on a laptop vary between runs. Every row, with the machine details, is in
[results/ann.json](results/ann.json).

## Test and benchmark

```
python -m pytest
python benchmarks/run_baseline.py
python benchmarks/run_ann.py
```

The benchmarks cover 1,000, 10,000 and 100,000 vectors and write to `results/`.

## Layout

| Path | Contents |
|---|---|
| `vectorforge/metrics.py` | The three measures |
| `vectorforge/store.py` | Vector storage and file format |
| `vectorforge/search.py` | Top-K and brute-force search |
| `vectorforge/kmeans.py`, `ivf.py` | Clustering and the IVF index |
| `vectorforge/hnsw.py` | The HNSW index |
| `vectorforge/persistence.py`, `cli.py` | Index files and the command line |
| `tests/`, `benchmarks/`, `results/` | Tests, benchmark scripts and their output |

## Use of AI tools

Claude Code wrote the code, tests, benchmarks and documentation for Weeks 1 and 2, under the
author's direction.
