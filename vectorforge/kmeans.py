"""K-means clustering from scratch: k-means++ seeding and Lloyd iterations."""

from __future__ import annotations

import numpy as np

from .metrics import pairwise, row_norms


def assign(points: np.ndarray, centroids: np.ndarray, batch_size: int = 4096):
    """Return (index of the nearest centroid, distance to it) for each point."""
    labels = np.empty(len(points), np.int64)
    distances = np.empty(len(points), np.float32)
    norms = row_norms(centroids)
    for start in range(0, len(points), batch_size):
        batch = slice(start, start + batch_size)
        table = pairwise(points[batch], centroids, "euclidean", norms)
        labels[batch] = table.argmin(axis=1)
        distances[batch] = table.min(axis=1)
    return labels, distances


def seed_centroids(points: np.ndarray, k: int, rng: np.random.Generator) -> np.ndarray:
    """k-means++: pick each new centroid far from those already chosen."""
    norms = row_norms(points)
    chosen = [int(rng.integers(len(points)))]
    nearest = np.full(len(points), np.inf)
    while len(chosen) < k:
        newest = points[chosen[-1]][None]
        nearest = np.minimum(nearest, pairwise(newest, points, "euclidean", norms)[0])
        nearest[chosen[-1]] = 0
        weights = np.square(nearest, dtype=np.float64)
        total = weights.sum()
        if total == 0:  # every point equals a chosen centroid
            chosen.append(int(rng.integers(len(points))))
        else:
            chosen.append(int(rng.choice(len(points), p=weights / total)))
    return points[chosen].copy()


def kmeans(points: np.ndarray, k: int, iterations: int = 20, seed: int = 0) -> np.ndarray:
    """Return k centroids, shape (k, D)."""
    if not 1 <= k <= len(points):
        raise ValueError(f"k must be between 1 and {len(points)}, got {k}")
    centroids = seed_centroids(points, k, np.random.default_rng(seed))
    previous = None
    for _ in range(iterations):
        labels, distances = assign(points, centroids)
        if previous is not None and np.array_equal(labels, previous):
            break
        previous = labels
        sizes = np.bincount(labels, minlength=k)
        for cluster in np.flatnonzero(sizes):
            centroids[cluster] = points[labels == cluster].mean(axis=0)
        # Move each empty cluster onto one of the worst-served points.
        empty = np.flatnonzero(sizes == 0)
        centroids[empty] = points[np.argsort(-distances)[: len(empty)]]
    return centroids
