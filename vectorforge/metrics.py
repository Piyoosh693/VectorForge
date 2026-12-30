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

import math

import numpy as np

METRICS = ("cosine", "euclidean", "dot")


def higher_is_better(metric: str) -> bool:
    """Return True for similarities and False for distances."""
    if metric not in METRICS:
        raise ValueError(f"unknown metric {metric!r}, expected one of {METRICS}")
    return metric != "euclidean"


def dot_naive(a, b) -> float:
    """Sum of a[i] * b[i]."""
    return sum(float(x) * float(y) for x, y in zip(a, b, strict=True))


def euclidean_naive(a, b) -> float:
    """Square root of the sum of (a[i] - b[i]) squared."""
    return math.sqrt(sum((float(x) - float(y)) ** 2 for x, y in zip(a, b, strict=True)))


def cosine_naive(a, b) -> float:
    """dot(a, b) / (|a| * |b|), or 0.0 if either vector is all zeros."""
    product = math.sqrt(dot_naive(a, a)) * math.sqrt(dot_naive(b, b))
    return dot_naive(a, b) / product if product else 0.0


def row_norms(rows: np.ndarray) -> np.ndarray:
    """Length of each row."""
    return np.sqrt(np.einsum("ij,ij->i", rows, rows))


def pairwise(
    queries: np.ndarray, vectors: np.ndarray, metric: str, norms: np.ndarray | None = None
) -> np.ndarray:
    """Score queries (Q, D) against vectors (N, D). Returns shape (Q, N).

    norms are the lengths of the vectors. Pass them when they are already
    known, because recomputing them costs as much as the search itself.
    """
    higher_is_better(metric)  # raises ValueError on an unknown metric
    scores = queries @ vectors.T
    if metric == "dot":
        return scores

    query_norms = row_norms(queries)[:, None]
    if norms is None:
        norms = row_norms(vectors)
    if metric == "cosine":
        # A zero vector has dot product 0, so dividing by 1 gives the 0 we want.
        scores /= np.where(query_norms == 0, 1, query_norms)
        scores /= np.where(norms == 0, 1, norms)
        return scores

    # |q - v|^2 = |q|^2 + |v|^2 - 2 q.v, which rounding can push below zero.
    scores *= -2
    scores += query_norms**2
    scores += norms**2
    return np.sqrt(np.maximum(scores, 0, out=scores), out=scores)
