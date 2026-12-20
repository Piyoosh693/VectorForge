"""Similarity and distance measures.

Each measure exists twice: a plain-loop version that is obviously correct, and
a vectorised version that is fast. The tests check one against the other.

Conventions
-----------
* dot and cosine are similarities: higher is better.
* euclidean is the true distance (not squared): lower is better.
* Cosine similarity with a zero vector is defined as 0.0.
"""

from __future__ import annotations

import numpy as np

METRICS = ("cosine", "euclidean", "dot")


def higher_is_better(metric: str) -> bool:
    """Return True for similarities and False for distances."""
    if metric not in METRICS:
        raise ValueError(f"unknown metric {metric!r}, expected one of {METRICS}")
    return metric != "euclidean"


# --- Step 1: plain-loop reference versions -----------------------------------
# Use ordinary Python loops and math.sqrt only. No NumPy operations.


def dot_naive(a, b) -> float:
    """Sum of a[i] * b[i]."""
    raise NotImplementedError("metrics.dot_naive")


def euclidean_naive(a, b) -> float:
    """Square root of the sum of (a[i] - b[i]) squared."""
    raise NotImplementedError("metrics.euclidean_naive")


def cosine_naive(a, b) -> float:
    """dot(a, b) / (|a| * |b|), or 0.0 if either vector is all zeros."""
    raise NotImplementedError("metrics.cosine_naive")


# --- Step 2: vectorised versions ---------------------------------------------
# Input:  queries (Q, D) and vectors (N, D). Output: scores (Q, N).
# No Python loop over vectors, and no (Q, N, D) temporary array.


def dot_pairwise(queries: np.ndarray, vectors: np.ndarray) -> np.ndarray:
    """Dot product of every query with every vector."""
    raise NotImplementedError("metrics.dot_pairwise")


def euclidean_pairwise(queries: np.ndarray, vectors: np.ndarray) -> np.ndarray:
    """Euclidean distance from every query to every vector.

    Hint: |q - v|^2 = |q|^2 + |v|^2 - 2 q.v
    Watch out: rounding can make that slightly negative before the square root.
    """
    raise NotImplementedError("metrics.euclidean_pairwise")


def cosine_pairwise(queries: np.ndarray, vectors: np.ndarray) -> np.ndarray:
    """Cosine similarity of every query with every vector.

    Hint: normalise the rows, then this is a dot product. Handle zero rows.
    """
    raise NotImplementedError("metrics.cosine_pairwise")


def pairwise(queries: np.ndarray, vectors: np.ndarray, metric: str) -> np.ndarray:
    """Dispatch to the vectorised version of the chosen metric."""
    higher_is_better(metric)  # raises ValueError on an unknown metric
    functions = {
        "dot": dot_pairwise,
        "euclidean": euclidean_pairwise,
        "cosine": cosine_pairwise,
    }
    return functions[metric](queries, vectors)
