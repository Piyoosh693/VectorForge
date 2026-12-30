# Design

## Components

```mermaid
flowchart LR
    A[CLI or Python code] --> F[BruteForceIndex]
    A --> I[IVFIndex]
    A --> H[HNSWIndex]
    I --> K[k-means]
    F --> M[metrics and top_k]
    I --> M
    F --> S[VectorStore]
    I --> S
    H --> S
    P[save_index, load_index] <--> D[(one .npz file)]
```

All three indexes offer `search(queries, k)` and share one `VectorStore`. The store owns the vectors.
An index holds only row numbers, so building one does not copy the data.

## Conventions

- Vectors are `float32`, IDs are unique non-negative integers.
- Dot product and cosine are similarities (higher is better). Euclidean is a distance (lower is better).
- Cosine similarity with a zero vector is 0.
- Brute force and IVF order equal scores by insertion order.
- An approximate search that finds fewer than K vectors fills the rest with ID -1.

## Storage

- **Growth:** the arrays double when full, so inserting N vectors one by one copies O(N) rows in total.
  Growing by one row each time would copy O(N²).
- **Inserts** are checked completely before anything changes, so a bad batch leaves no trace.
- **Norms** are stored at insertion. Cosine and Euclidean both need them, and recomputing them would
  cost as much as the search itself.
- **Deletion** marks a row as dead instead of moving others, so row numbers in the indexes stay valid.
- **New rows** are indexed by the next `build()` or `search()`.
- **Saving** writes a temporary file and then swaps it in, so a crash cannot destroy the old file.
  Pickle is disabled, and a loaded HNSW graph is checked because its compiled code does not check bounds.

## Exact search

Scoring a batch is one matrix multiplication, which NumPy passes to an optimised library. Euclidean uses
`|q - v|² = |q|² + |v|² - 2 q·v`, with small negative rounding results set to zero. When two vectors are
nearly equal but long, that subtracts large, similar numbers and loses precision.

Queries run 256 at a time: enough to gain from matrix multiplication, while the score table stays at
256 × N values.

`top_k` finds the K-th best score by partial selection, keeps everything at least as good, and sorts only
those. `argpartition` alone would pick arbitrarily among scores tied at the cut-off.

## IVF-Flat

1. K-means groups the vectors into `nlist` clusters, by default √N.
2. Each cluster keeps a list of its row numbers.
3. A query is compared with every centroid, then with the vectors in the `nprobe` nearest clusters.

K-means uses k-means++ seeding, which spreads the first centroids out, then up to 20 Lloyd iterations.
An empty cluster is moved to one of the points farthest from its centroid. Training uses at most 256
vectors per cluster. For cosine, clusters are formed from unit vectors.

It misses a neighbour when that neighbour lies just across the border of a cluster it did not probe.
Raising `nprobe` fixes that at the price of more comparisons, and `nprobe = nlist` is exact.

## HNSW

Each vector is a node linked to near neighbours. Every node is on layer 0, and each higher layer keeps
about 1/M of the nodes below it. A query starts at the top, where links are long, and walks greedily
downwards. On layer 0 it keeps the `ef_search` best nodes found so far and stops when no unexplored node
can improve them.

- **Choosing links:** a candidate is skipped if it is closer to an already chosen neighbour than to the
  node itself. Without this, a node in a dense cluster would link only inside it, and clusters would
  become unreachable from each other.
- **Deleted nodes** are still walked through, so the graph stays connected, but are not returned.
- **Numba** compiles the walk, which visits one vector at a time and is slow in plain Python. A test
  checks that compiled and plain Python code build the same graph. It was added after a compiled build
  silently lost links.

| Parameter | Default | Raising it |
|---|---|---|
| `m` | 16 | Better recall, more memory, slower build |
| `ef_construction` | 100 | Better graph, slower build |
| `ef_search` | 64 | Better recall, slower queries |

## Complexity

N vectors, D dimensions, top K, one query. HNSW costs are the usual empirical behaviour, not guarantees.

| | Query time | Build time | Index memory |
|---|---|---|---|
| Brute force | O(ND) | none | none |
| IVF | O(nlist · D + nprobe · (N / nlist) · D) | O(iterations · T · nlist · D + N · nlist · D), T training vectors | O(N + nlist · D) |
| HNSW | about O(ef · M · D + log N) | about O(N · ef_construction · M · D) | O(N · M) |

## Limitations

- Results so far use synthetic clusters. Real data (SIFT) is planned for Week 3.
- HNSW assumes a true distance. Dot product is not one, so its recall can suffer when vector lengths
  vary a lot.
- IVF centroids are trained once. If the data changes character, build a new index.
- Deleted rows keep their memory, and many deletions slow HNSW down.
- One HNSW index must not be searched from several threads at once.
- Everything must fit in memory.
