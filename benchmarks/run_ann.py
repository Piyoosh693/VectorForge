"""Compare IVF and HNSW with brute force. Writes results/ann.csv, .json and .png.

Run from the repository root: python benchmarks/run_ann.py
"""

import argparse
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from benchmarks.datasets import clustered  # noqa: E402
from benchmarks.run_baseline import query_latencies, write_results  # noqa: E402
from vectorforge import (  # noqa: E402
    METRICS,
    BruteForceIndex,
    HNSWIndex,
    IVFIndex,
    VectorStore,
)

SWEEPS = [
    (IVFIndex, "nprobe", [1, 2, 4, 8, 16, 32]),
    (HNSWIndex, "ef_search", [10, 20, 40, 80, 160, 320]),
]


def recall_at_k(found: np.ndarray, exact: np.ndarray) -> float:
    """Average share of the exact top K that was found."""
    return float(np.mean([np.isin(e, f).mean() for f, e in zip(found, exact)]))


def measure(count: int, dim: int, query_count: int, k: int, metric: str, seed: int):
    vectors, queries = clustered(count, query_count, dim=dim, seed=seed)
    store = VectorStore(dim)
    store.add_batch(np.arange(count), vectors)
    vector_mb = store.vectors.nbytes / 1e6

    exact = BruteForceIndex(store, metric)
    exact_ids, _ = exact.search(queries, k)  # also warms up
    exact_ms = float(np.median(query_latencies(exact, queries, k)))

    def row(index, parameter, value, latencies, recall, build_seconds, index_bytes):
        median = float(np.median(latencies))
        return {
            "vectors": count,
            "dim": dim,
            "index": index,
            "parameter": parameter,
            "value": value,
            "recall": round(recall, 4),
            "median_ms": round(median, 4),
            "p95_ms": round(float(np.percentile(latencies, 95)), 4),
            "speedup": round(exact_ms / median, 2),
            "build_seconds": round(build_seconds, 3),
            "index_mb": round(index_bytes / 1e6, 2),
            "vector_mb": round(vector_mb, 2),
        }

    rows = [row("flat", "", "", [exact_ms], 1.0, 0, 0)]
    for Index, parameter, values in SWEEPS:
        index = Index(store, metric)
        start = time.perf_counter()
        index.build()
        build_seconds = time.perf_counter() - start
        for value in values:
            setattr(index, parameter, value)
            ids, _ = index.search(queries, k)  # also warms up
            latencies = query_latencies(index, queries, k)
            recall = recall_at_k(ids, exact_ids)
            rows.append(
                row(index.kind, parameter, value, latencies, recall, build_seconds, index.nbytes)
            )
    return rows


def plot(rows: list[dict], path: Path, k: int) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    sizes = sorted({row["vectors"] for row in rows})
    figure, panels = plt.subplots(
        1, len(sizes), figsize=(4.5 * len(sizes), 4.2), sharey=True, squeeze=False
    )
    for axes, size in zip(panels[0], sizes):
        for kind, marker in (("ivf", "o"), ("hnsw", "s")):
            points = [r for r in rows if r["vectors"] == size and r["index"] == kind]
            axes.plot(
                [r["median_ms"] for r in points],
                [r["recall"] for r in points],
                marker=marker,
                label=f"{kind} ({points[0]['parameter']})",
            )
        exact = next(r for r in rows if r["vectors"] == size and r["index"] == "flat")
        axes.axvline(exact["median_ms"], color="grey", linestyle="--", label="brute force")
        axes.set(xscale="log", xlabel="Median latency per query (ms)", title=f"{size:,} vectors")
        axes.grid(alpha=0.3)
    panels[0][0].set_ylabel(f"Recall@{k}")
    panels[0][-1].legend(loc="lower right")
    figure.tight_layout()
    figure.savefig(path, dpi=150)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sizes", type=int, nargs="+", default=[1_000, 10_000, 100_000])
    parser.add_argument("--dim", type=int, default=128)
    parser.add_argument("--queries", type=int, default=200)
    parser.add_argument("--k", type=int, default=10)
    parser.add_argument("--metric", choices=METRICS, default="cosine")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--output", type=Path, default=Path("results"))
    args = parser.parse_args()

    rows = []
    # Compile HNSW first, so that no build time includes the compiler.
    measure(100, args.dim, 5, 5, args.metric, args.seed)
    for size in args.sizes:
        new = measure(size, args.dim, args.queries, args.k, args.metric, args.seed)
        rows += new
        for r in new:
            print(
                f"{size:>7} {r['index']:<5}{r['parameter']:>10} {r['value']!s:>4}  "
                f"recall {r['recall']:.3f}  {r['median_ms']:8.3f} ms  {r['speedup']:6.1f}x  "
                f"build {r['build_seconds']:.2f} s  index {r['index_mb']} MB"
            )
    settings = {name: value for name, value in vars(args).items() if name != "output"}
    write_results(rows, settings, args.output / "ann")
    plot(rows, args.output / "ann.png", args.k)


if __name__ == "__main__":
    main()
