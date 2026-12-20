# Design

This document grows with the project. Sections marked TODO are for the author to complete.

## Components

```mermaid
flowchart LR
    A[CLI or Python code] --> B[BruteForceIndex]
    B --> C[metrics.pairwise]
    B --> D[top_k]
    B --> E[VectorStore]
    E <--> F[(.npz file)]
```

| Component | Responsibility |
|---|---|
| `VectorStore` | Owns vectors and IDs, validates input, saves and loads |
| `metrics` | Scores queries against vectors |
| `top_k` | Picks the best scores in a fixed order |
| `BruteForceIndex` | Combines the three, one batch of queries at a time |

The ANN indexes planned for Week 2 will offer the same `search(queries, k)` method, so the CLI and
benchmarks can treat every index alike.

## Conventions

- Vectors are `float32`, IDs are unique `int64` values.
- Dot product and cosine are similarities (higher is better). Euclidean is a distance (lower is better).
- Cosine similarity with a zero vector is 0.
- Equal scores are ordered by insertion order.
- A bulk insert succeeds completely or changes nothing.

## Complexity

N vectors, D dimensions, top K, for one query.

| Operation | Time | Extra memory |
|---|---|---|
| Score all vectors | O(ND) | O(N) |
| Full sort | O(N log N) | O(N) |
| Partial selection, then sort K | O(N + K log K) on average | O(N) |
| Insert one vector | O(D) amortised | |

## Decisions

TODO, with your own reasoning:

- How the store grows, and why
- How Euclidean distance is computed, and its precision limits
- How `top_k` selects results and keeps ties in order
- The choice of batch size

## Limitations

TODO after the baseline benchmark.
