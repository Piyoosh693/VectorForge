"""Exact (brute-force) nearest-neighbour search."""

from __future__ import annotations

import numpy as np

from .metrics import higher_is_better
from .store import VectorStore


def top_k(scores: np.ndarray, k: int, largest: bool) -> np.ndarray:
    """Return the column indices of the best k scores in each row, best first.

    scores has shape (Q, N); the result has shape (Q, min(k, N)).
    Equal scores are ordered by the lower column index.
    Raise ValueError if k is below 1.

    Start with a full stable sort, get the tests passing, then make it faster
    with np.argpartition. Watch out: when several scores tie at position k,
    argpartition may keep any of them, which breaks the tie rule.
    """
    raise NotImplementedError("search.top_k")


class BruteForceIndex:
    """Compares each query with every stored vector, so results are exact."""

    def __init__(
        self, store: VectorStore, metric: str = "cosine", batch_size: int = 256
    ) -> None:
        higher_is_better(metric)  # raises ValueError on an unknown metric
        if batch_size < 1:
            raise ValueError("batch_size must be at least 1")
        self.store = store
        self.metric = metric
        self.batch_size = batch_size

    def search(self, queries: np.ndarray, k: int = 10) -> tuple[np.ndarray, np.ndarray]:
        """Return (ids, scores), each of shape (Q, min(k, N)), best first.

        queries has shape (Q, dim), or (dim,) for a single query (then Q is 1).
        Raise ValueError if the dimension is wrong, k is below 1, or the store
        is empty.

        Score at most batch_size queries at a time with metrics.pairwise, so
        memory stays at batch_size * N scores however many queries arrive.
        Return the store's IDs, not row numbers.
        """
        raise NotImplementedError("BruteForceIndex.search")
