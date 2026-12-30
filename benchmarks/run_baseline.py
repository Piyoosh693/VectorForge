"""Measure brute-force search and write results/baseline.csv, .json and .png.

Run from the repository root: python benchmarks/run_baseline.py
"""

import argparse
import csv
import json
import os
import platform
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from benchmarks.datasets import clustered  # noqa: E402
from vectorforge import METRICS, BruteForceIndex, VectorStore  # noqa: E402


def query_latencies(index, queries: np.ndarray, k: int, repeats: int = 3) -> np.ndarray:
    """Milliseconds for each query, sent one at a time. Median of several passes."""
    passes = np.empty((repeats, len(queries)))
    for times in passes:
        for i, query in enumerate(queries):
            start = time.perf_counter()
            index.search(query, k=k)
            times[i] = (time.perf_counter() - start) * 1000
    return np.median(passes, axis=0)


def environment() -> dict:
    return {
        "python": platform.python_version(),
        "numpy": np.__version__,
        "system": f"{platform.system()} {platform.release()}",
        "processor": platform.processor(),
        "logical_cpus": os.cpu_count(),
    }


def write_results(rows: list[dict], settings: dict, path: Path) -> None:
    """Write path.csv, and path.json with the machine and settings added."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path.with_suffix(".csv"), "w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    report = {"environment": environment(), "settings": settings, "results": rows}
    path.with_suffix(".json").write_text(json.dumps(report, indent=2))


def measure(count: int, dim: int, query_count: int, k: int, seed: int) -> list[dict]:
    vectors, queries = clustered(count, query_count, dim=dim, seed=seed)
    start = time.perf_counter()
    store = VectorStore(dim=dim)
    store.add_batch(np.arange(count), vectors)
    insert_seconds = time.perf_counter() - start

    rows = []
    for metric in METRICS:
        index = BruteForceIndex(store, metric=metric)
        index.search(queries[:5], k=k)  # warm-up, not timed

        latencies = query_latencies(index, queries, k)

        start = time.perf_counter()
        index.search(queries, k=k)
        batch_seconds = time.perf_counter() - start

        rows.append(
            {
                "vectors": count,
                "dim": dim,
                "metric": metric,
                "k": k,
                "mean_ms": round(float(np.mean(latencies)), 4),
                "median_ms": round(float(np.median(latencies)), 4),
                "p95_ms": round(float(np.percentile(latencies, 95)), 4),
                "batch_queries_per_second": round(query_count / batch_seconds, 1),
                "insert_seconds": round(insert_seconds, 4),
                "vector_memory_mb": round(store.vectors.nbytes / 1e6, 2),
            }
        )
    return rows


def plot(rows: list[dict], path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    figure, axes = plt.subplots(figsize=(7, 4.5))
    for metric, marker in zip(METRICS, "os^"):
        points = [row for row in rows if row["metric"] == metric]
        axes.plot(
            [row["vectors"] for row in points],
            [row["median_ms"] for row in points],
            marker=marker,
            label=metric,
        )
    axes.set(
        xscale="log",
        yscale="log",
        xlabel="Number of vectors",
        ylabel="Median latency per query (ms)",
        title=f"Brute-force search, {rows[0]['dim']} dimensions",
    )
    axes.grid(alpha=0.3)
    axes.legend()
    figure.tight_layout()
    figure.savefig(path, dpi=150)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sizes", type=int, nargs="+", default=[1_000, 10_000, 100_000])
    parser.add_argument("--dim", type=int, default=128)
    parser.add_argument("--queries", type=int, default=200)
    parser.add_argument("--k", type=int, default=10)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--output", type=Path, default=Path("results"))
    args = parser.parse_args()

    rows = []
    for count in args.sizes:
        rows += measure(count, args.dim, args.queries, args.k, args.seed)
        for row in rows[-len(METRICS) :]:
            print(f"{count:>8} {row['metric']:<10} median {row['median_ms']:.3f} ms")

    write_results(
        rows, {"seed": args.seed, "queries": args.queries}, args.output / "baseline"
    )
    plot(rows, args.output / "baseline.png")
    print(f"Wrote results to {args.output}")


if __name__ == "__main__":
    main()
