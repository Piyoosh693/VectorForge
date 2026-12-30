"""HNSW: a layered graph that is walked greedily towards the query.

Based on Malkov and Yashunin, "Efficient and robust approximate nearest
neighbor search using Hierarchical Navigable Small World graphs" (2016).

The graph walk touches one vector at a time, which is slow in plain Python, so
the functions at the top of this file are compiled with Numba.

Links are stored in two arrays, padded with -1:
  * base[row]                       up to 2M neighbours on layer 0
  * upper[upper_start[row] + l - 1] up to M neighbours on layer l, for l >= 1
"""

from __future__ import annotations

import heapq
import math

import numpy as np
from numba import njit

from .metrics import higher_is_better
from .search import check_queries
from .store import VectorStore, grow

EUCLIDEAN, COSINE, DOT = 0, 1, 2
METRIC_CODES = {"euclidean": EUCLIDEAN, "cosine": COSINE, "dot": DOT}


@njit(cache=True, fastmath=True)
def _distance(metric, a, a_norm, b, b_norm):
    """Lower is better: squared distance, or the negated similarity."""
    total = np.float32(0)
    if metric == EUCLIDEAN:
        for i in range(a.shape[0]):
            difference = a[i] - b[i]
            total += difference * difference
        return total
    for i in range(a.shape[0]):
        total += a[i] * b[i]
    if metric == COSINE and a_norm > 0 and b_norm > 0:
        total /= a_norm * b_norm
    return -total


@njit(cache=True)
def _links(row, layer, base, upper, upper_start):
    return base[row] if layer == 0 else upper[upper_start[row] + layer - 1]


@njit(cache=True)
def _search_layer(
    query, query_norm, entries, ef, layer, metric, vectors, norms, alive, only_alive,
    base, upper, upper_start, visited, stamp,
):  # fmt: skip
    """Best-first search of one layer. Returns up to ef (distance, row), nearest first.

    Deleted rows are still walked through, but left out if only_alive is set.
    visited[row] == stamp marks rows already seen, so it needs no clearing.
    """
    candidates = [(np.float32(0), 0) for _ in range(0)]  # nearest on top
    results = [(np.float32(0), 0) for _ in range(0)]  # farthest on top, negated
    for row in entries:
        visited[row] = stamp
        distance = _distance(metric, query, query_norm, vectors[row], norms[row])
        heapq.heappush(candidates, (distance, row))
        if alive[row] or not only_alive:
            heapq.heappush(results, (-distance, row))
    while len(results) > ef:
        heapq.heappop(results)

    while candidates:
        distance, row = heapq.heappop(candidates)
        if len(results) >= ef and distance > -results[0][0]:
            break
        for neighbour in _links(row, layer, base, upper, upper_start):
            if neighbour < 0:
                break
            if visited[neighbour] == stamp:
                continue
            visited[neighbour] = stamp
            distance = _distance(
                metric, query, query_norm, vectors[neighbour], norms[neighbour]
            )
            if len(results) < ef or distance < -results[0][0]:
                heapq.heappush(candidates, (distance, np.int64(neighbour)))
                if alive[neighbour] or not only_alive:
                    heapq.heappush(results, (-distance, np.int64(neighbour)))
                    if len(results) > ef:
                        heapq.heappop(results)
    return sorted([(-negated, row) for negated, row in results])


@njit(cache=True)
def _connect(row, candidates, links, limit, metric, vectors, norms):
    """Fill `links` with at most `limit` candidates (nearest first). Returns how many.

    A candidate is skipped if it is closer to a neighbour already chosen than
    to the row itself. That keeps links pointing in different directions, so
    separate clusters stay connected.
    """
    count = 0
    for distance, candidate in candidates:
        if count == limit:
            break
        if candidate == row:
            continue
        for chosen in links[:count]:
            between = _distance(
                metric, vectors[candidate], norms[candidate], vectors[chosen], norms[chosen]
            )
            if between < distance:
                break
        else:
            links[count] = candidate
            count += 1
    links[count:] = -1
    return count


@njit(cache=True)
def _descend(
    query, query_norm, entry, top, bottom, metric, vectors, norms, alive,
    base, upper, upper_start, visited, stamp,
):  # fmt: skip
    """Walk greedily from layer `top` down to, but not into, layer `bottom`."""
    for layer in range(top, bottom, -1):
        stamp += 1
        entry = _search_layer(
            query, query_norm, [entry], 1, layer, metric, vectors, norms, alive, False,
            base, upper, upper_start, visited, stamp,
        )[0][1]  # fmt: skip
    return entry, stamp


@njit(cache=True)
def _link_back(row, neighbour, theirs, metric, vectors, norms):
    """Add row to a neighbour's links, choosing again among them if they are full.

    Keep this out of _insert: with Numba 0.65, a link written there through the
    view that _links returns was silently lost.
    """
    options = [
        (
            _distance(metric, vectors[neighbour], norms[neighbour], vectors[row], norms[row]),
            np.int64(row),
        )
    ]
    for place, other in enumerate(theirs):
        if other < 0:
            theirs[place] = row
            return
        distance = _distance(
            metric, vectors[neighbour], norms[neighbour], vectors[other], norms[other]
        )
        options.append((distance, np.int64(other)))
    options.sort()
    _connect(neighbour, options, theirs, len(theirs), metric, vectors, norms)


@njit(cache=True)
def _insert(
    start, end, m, ef, metric, vectors, norms, alive, levels,
    base, upper, upper_start, entry, top, visited, stamp,
):  # fmt: skip
    """Insert rows start to end - 1. Returns the new (entry, top, stamp)."""
    for row in range(start, end):
        level = levels[row]
        if entry < 0:
            entry, top = row, level
            continue
        nearest, stamp = _descend(
            vectors[row], norms[row], entry, top, level, metric, vectors, norms, alive,
            base, upper, upper_start, visited, stamp,
        )  # fmt: skip
        entries = [nearest]
        for layer in range(min(top, level), -1, -1):
            stamp += 1
            found = _search_layer(
                vectors[row], norms[row], entries, ef, layer, metric, vectors, norms,
                alive, False, base, upper, upper_start, visited, stamp,
            )  # fmt: skip
            entries = [candidate for _, candidate in found]
            links = _links(row, layer, base, upper, upper_start)
            count = _connect(row, found, links, m, metric, vectors, norms)

            for neighbour in links[:count]:
                theirs = _links(neighbour, layer, base, upper, upper_start)
                _link_back(row, neighbour, theirs, metric, vectors, norms)
        if level > top:
            entry, top = row, level
    return entry, top, stamp


@njit(cache=True)
def _search(
    queries, query_norms, k, ef, metric, vectors, norms, alive,
    base, upper, upper_start, entry, top, visited, stamp, out_rows, out_distances,
):  # fmt: skip
    for i in range(len(queries)):
        nearest, stamp = _descend(
            queries[i], query_norms[i], entry, top, 0, metric, vectors, norms, alive,
            base, upper, upper_start, visited, stamp,
        )  # fmt: skip
        stamp += 1
        found = _search_layer(
            queries[i], query_norms[i], [nearest], ef, 0, metric, vectors, norms,
            alive, True, base, upper, upper_start, visited, stamp,
        )  # fmt: skip
        for place, (distance, row) in enumerate(found[:k]):
            out_rows[i, place] = row
            out_distances[i, place] = distance
    return stamp


class HNSWIndex:
    """m is the links per node, ef_construction and ef_search the search widths.

    Larger values raise recall. m costs memory, ef_construction build time and
    ef_search query time.

    shortcut: one index must not be searched from several threads at once,
    because searches share the `visited` array. Week 3 adds parallel queries.
    """

    kind = "hnsw"

    def __init__(
        self,
        store: VectorStore,
        metric: str = "cosine",
        m: int = 16,
        ef_construction: int = 100,
        ef_search: int = 64,
        seed: int = 0,
    ) -> None:
        higher_is_better(metric)  # raises ValueError on an unknown metric
        if m < 2 or ef_construction < 1:
            raise ValueError("m must be at least 2 and ef_construction at least 1")
        self.store = store
        self.metric = metric
        self.m = m
        self.ef_construction = ef_construction
        self.ef_search = ef_search
        self.seed = seed
        self.indexed = 0  # rows of the store already in the graph
        self.entry = -1
        self.top = 0
        self.upper_rows = 0
        self.levels = np.empty(0, np.int64)
        self.base = np.empty((0, 2 * m), np.int32)
        self.upper = np.empty((0, m), np.int32)
        self.upper_start = np.empty(0, np.int64)
        self._visited = np.empty(0, np.int64)
        self._stamp = 0

    def build(self) -> None:
        """Insert every row added since the last call. `search` calls this too."""
        start, end = self.indexed, self.store.rows
        if start == end:
            return
        # Each layer holds about 1/m of the nodes of the layer below.
        uniform = 1 - np.random.default_rng([self.seed, start]).random(end - start)
        levels = (-np.log(uniform) / math.log(self.m)).astype(np.int64)
        ends = self.upper_rows + np.cumsum(levels)

        self.levels = grow(self.levels, end)
        self.levels[start:end] = levels
        self.upper_start = grow(self.upper_start, end)
        self.upper_start[start:end] = ends - levels
        self.base = grow(self.base, end, fill=-1)
        self.upper = grow(self.upper, int(ends[-1]), fill=-1)
        self.upper_rows = int(ends[-1])
        self._visited = grow(self._visited, end, fill=0)

        self.entry, self.top, self._stamp = _insert(
            start, end, self.m, self.ef_construction, METRIC_CODES[self.metric],
            self.store.vectors, self.store.norms, self.store.alive, self.levels,
            self.base, self.upper, self.upper_start, self.entry, self.top,
            self._visited, self._stamp,
        )  # fmt: skip
        self.indexed = end

    def search(self, queries, k: int = 10) -> tuple[np.ndarray, np.ndarray]:
        """Return (ids, scores), each of shape (Q, min(k, N)), best first.

        If the walk finds fewer than k vectors, the remaining places have ID -1
        and the worst possible score.
        """
        store = self.store
        queries = np.ascontiguousarray(check_queries(store, queries, k))
        if self.ef_search < 1:
            raise ValueError("ef_search must be at least 1")
        self.build()
        k = min(k, len(store))
        rows = np.full((len(queries), k), -1, np.int64)
        distances = np.full((len(queries), k), np.inf, np.float32)
        self._stamp = _search(
            queries, np.linalg.norm(queries, axis=1).astype(np.float32), k,
            max(self.ef_search, k), METRIC_CODES[self.metric],
            store.vectors, store.norms, store.alive,
            self.base, self.upper, self.upper_start, self.entry, self.top,
            self._visited, self._stamp, rows, distances,
        )  # fmt: skip
        ids = np.where(rows < 0, -1, store.ids[rows])
        if self.metric == "euclidean":
            return ids, np.sqrt(distances)
        return ids, -distances

    @property
    def nbytes(self) -> int:
        """Memory used by the index itself, without the stored vectors."""
        arrays = (self.levels, self.base, self.upper, self.upper_start, self._visited)
        return sum(array.nbytes for array in arrays)

    def to_arrays(self) -> dict:
        self.build()
        return {
            "parameters": np.array(
                [self.m, self.ef_construction, self.ef_search, self.seed, self.entry, self.top]
            ),
            "levels": self.levels[: self.indexed],
            "base": self.base[: self.indexed],
            "upper": self.upper[: self.upper_rows],
            "upper_start": self.upper_start[: self.indexed],
        }

    @classmethod
    def from_arrays(cls, store: VectorStore, metric: str, arrays: dict) -> "HNSWIndex":
        m, ef_construction, ef_search, seed, entry, top = arrays["parameters"].tolist()
        index = cls(store, metric, m, ef_construction, ef_search, seed)
        index.entry, index.top = entry, top
        index.levels = arrays["levels"]
        index.base = arrays["base"]
        index.upper = arrays["upper"]
        index.upper_start = arrays["upper_start"]
        # The compiled code does not check bounds, so a damaged file must stop here.
        sizes = {len(index.levels), len(index.base), len(index.upper_start), store.rows}
        in_range = all(
            array.size == 0 or (array.min() >= -1 and array.max() < store.rows)
            for array in (index.base, index.upper)
        )
        layers_fit = np.array_equal(
            index.upper_start, np.cumsum(index.levels) - index.levels
        ) and len(index.upper) == index.levels.sum()
        entry_fits = store.rows == 0 or (
            0 <= entry < store.rows and top == index.levels[entry] == index.levels.max()
        )
        if len(sizes) != 1 or not (in_range and layers_fit and entry_fits):
            raise ValueError("the stored HNSW graph is damaged")
        index.upper_rows = len(index.upper)
        index._visited = np.zeros(store.rows, np.int64)
        index.indexed = store.rows
        return index
