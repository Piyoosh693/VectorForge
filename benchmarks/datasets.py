"""Synthetic data for benchmarks."""

import numpy as np


def clustered(count: int, queries: int, dim: int = 128, clusters: int = 100, seed: int = 0):
    """Return (vectors, queries) drawn from the same Gaussian clusters.

    Real embeddings form clusters. Uniform random vectors do not, which makes
    them an unrealistically hard case for the ANN indexes coming in Week 2.
    """
    rng = np.random.default_rng(seed)
    centres = rng.normal(size=(clusters, dim))
    total = count + queries
    noise = rng.normal(scale=0.5, size=(total, dim))
    points = (centres[rng.integers(clusters, size=total)] + noise).astype(np.float32)
    return points[:count], points[count:]
