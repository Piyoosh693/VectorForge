"""Exact (brute-force) nearest-neighbour search."""

from __future__ import annotations

import numpy as np

from .metrics import higher_is_better, pairwise
from .store import VectorStore


def top_k(scores: np.ndarray, k: int, largest: bool) -> np.ndarray:
    """Return the column indices of the best k scores in each row, best first.

    scores has shape (Q, N); the result has shape (Q, min(k, N)).
    Equal scores are ordered by the lower column index.
    """
    if k < 1:
        raise ValueError("k must be at least 1")
    k = min(k, scores.shape[1])
    best = np.empty((len(scores), k), np.int64)
    if k == 0:
        return best
    for i, row in enumerate(scores):
        if largest:
            row = -row
        # argpartition may keep any of several scores tied at the cut-off, so
        # find the cut-off value, keep everything up to it, then sort those few.
        cutoff = np.partition(row, k - 1)[k - 1]
        candidates = np.flatnonzero(row <= cutoff)
        best[i] = candidates[np.argsort(row[candidates], kind="stable")[:k]]
    return best


def check_queries(store: VectorStore, queries, k: int) -> np.ndarray:
    """Return queries as a float32 array of shape (Q, dim), or raise ValueError."""
    queries = np.atleast_2d(np.asarray(queries, np.float32))
    if queries.ndim != 2 or queries.shape[1] != store.dim:
        raise ValueError(f"expected queries of dimension {store.dim}, got shape {queries.shape}")
    if not np.isfinite(queries).all():
        raise ValueError("queries must not contain NaN or infinity")
    if k < 1:
        raise ValueError("k must be at least 1")
    if len(store) == 0:
        raise ValueError("the store is empty")
    return queries


class BruteForceIndex:
    """Compares each query with every stored vector, so results are exact."""

    kind = "flat"

    def __init__(
        self, store: VectorStore, metric: str = "cosine", batch_size: int = 256
    ) -> None:
        higher_is_better(metric)  # raises ValueError on an unknown metric
        if batch_size < 1:
            raise ValueError("batch_size must be at least 1")
        self.store = store
        self.metric = metric
        self.batch_size = batch_size

    def search(self, queries, k: int = 10) -> tuple[np.ndarray, np.ndarray]:
        """Return (ids, scores), each of shape (Q, min(k, N)), best first.

        queries has shape (Q, dim), or (dim,) for a single query (then Q is 1).
        """
        store = self.store
        queries = check_queries(store, queries, k)
        k = min(k, len(store))
        largest = higher_is_better(self.metric)
        ids = np.empty((len(queries), k), np.int64)
        scores = np.empty((len(queries), k), np.float32)
        for start in range(0, len(queries), self.batch_size):
            batch = slice(start, start + self.batch_size)
            all_scores = pairwise(queries[batch], store.vectors, self.metric, store.norms)
            if len(store) < store.rows:
                all_scores[:, ~store.alive] = -np.inf if largest else np.inf
            best = top_k(all_scores, k, largest)
            ids[batch] = store.ids[best]
            scores[batch] = np.take_along_axis(all_scores, best, axis=1)
        return ids, scores

    def to_arrays(self) -> dict:
        return {}

    @classmethod
    def from_arrays(cls, store: VectorStore, metric: str, arrays: dict) -> "BruteForceIndex":
        return cls(store, metric)
