# VectorForge

A vector search engine built from scratch, for the ACM IIT Roorkee Winter Open Projects 2026-27.

> **Status: Week 1 in progress.** The tests, command-line interface and benchmark script are ready.
> The vector store, metrics and brute-force search are still stubs, so most tests fail for now.

See [PLAN.md](PLAN.md) for the 3-week plan, [WEEK1.md](WEEK1.md) for the current tasks and
[DESIGN.md](DESIGN.md) for the architecture.

## Install

Needs Python 3.10 or newer.

```
git clone https://github.com/Piyoosh693/VectorForge.git
cd VectorForge
python -m pip install -e ".[dev]"
```

## Use

These commands work once the Week 1 stubs are written. Vectors are read from NumPy `.npy` files.

```
python -m vectorforge.cli build --input vectors.npy --output store.npz
python -m vectorforge.cli info --store store.npz
python -m vectorforge.cli search --store store.npz --queries queries.npy --k 5 --metric cosine
```

From Python:

```python
import numpy as np
from vectorforge import BruteForceIndex, VectorStore

vectors = np.random.default_rng(0).normal(size=(1000, 128)).astype("float32")
store = VectorStore(dim=128)
store.add_batch(range(1000), vectors)
ids, scores = BruteForceIndex(store, metric="cosine").search(vectors[0], k=5)
```

## Test and benchmark

```
python -m pytest
python benchmarks/run_baseline.py
```

The benchmark covers 1,000, 10,000 and 100,000 vectors of 128 dimensions and writes to `results/`.

## Layout

| Path | Contents |
|---|---|
| `vectorforge/` | Metrics, store, search and CLI |
| `tests/` | Correctness tests |
| `benchmarks/` | Synthetic data and the baseline benchmark |
| `results/` | Benchmark output |

## Use of AI tools

Claude Code wrote the project plan, stubs, tests, CLI and benchmark script.
