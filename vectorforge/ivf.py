"""IVF-Flat: cluster the vectors, then search only the most promising clusters."""

from __future__ import annotations

import numpy as np

from .kmeans import assign, kmeans
from .metrics import higher_is_better, pairwise
from .search import check_queries, top_k
from .store import VectorStore

TRAINING_POINTS_PER_LIST = 256


class IVFIndex:
    """nlist is the number of clusters (default: sqrt(N)), nprobe how many to search.

    With nprobe >= nlist every vector is compared and the result is exact.
    """

    kind = "ivf"

    def __init__(
        self,
        store: VectorStore,
        metric: str = "cosine",
        nlist: int | None = None,
        nprobe: int = 8,
        seed: int = 0,
    ) -> None:
        higher_is_better(metric)  # raises ValueError on an unknown metric
        if nlist is not None and nlist < 1:
            raise ValueError("nlist must be at least 1")
        self.store = store
        self.metric = metric
        self.nlist = nlist
        self.nprobe = nprobe
        self.seed = seed
        self.centroids: np.ndarray | None = None
        self.lists: list[np.ndarray] = []  # row numbers in each cluster
        self.indexed = 0  # rows of the store already in a list

    def _direction(self, vectors: np.ndarray, norms: np.ndarray) -> np.ndarray:
        """Cosine ignores length, so clusters are formed from unit vectors."""
        if self.metric != "cosine":
            return vectors
        return vectors / np.where(norms == 0, 1, norms)[:, None]

    def build(self) -> None:
        """Index every row added since the last call. `search` calls this too.

        shortcut: centroids are trained once, on the first call. Build a new
        index if the data later changes character or grows many times over.
        """
        store = self.store
        if self.indexed == store.rows:
            return
        if self.centroids is None:
            nlist = min(self.nlist or max(1, round(store.rows**0.5)), store.rows)
            size = min(store.rows, nlist * TRAINING_POINTS_PER_LIST)
            sample = np.random.default_rng(self.seed).choice(store.rows, size, replace=False)
            sample.sort()
            points = self._direction(store.vectors[sample], store.norms[sample])
            self.centroids = kmeans(points, nlist, seed=self.seed)
            self.lists = [np.empty(0, np.int64) for _ in range(nlist)]

        new = slice(self.indexed, store.rows)
        labels, _ = assign(
            self._direction(store.vectors[new], store.norms[new]), self.centroids
        )
        order = np.argsort(labels, kind="stable")
        clusters, starts = np.unique(labels[order], return_index=True)
        for cluster, rows in zip(clusters, np.split(order + self.indexed, starts[1:])):
            self.lists[cluster] = np.concatenate([self.lists[cluster], rows])
        self.indexed = store.rows

    def search(self, queries, k: int = 10) -> tuple[np.ndarray, np.ndarray]:
        """Return (ids, scores), each of shape (Q, min(k, N)), best first.

        If the probed clusters hold fewer than k vectors, the remaining places
        have ID -1 and the worst possible score.
        """
        store = self.store
        queries = check_queries(store, queries, k)
        if self.nprobe < 1:
            raise ValueError("nprobe must be at least 1")
        self.build()
        k = min(k, len(store))
        largest = higher_is_better(self.metric)
        ids = np.full((len(queries), k), -1, np.int64)
        scores = np.full((len(queries), k), -np.inf if largest else np.inf, np.float32)

        query_norms = np.linalg.norm(queries, axis=1)
        centroid_metric = "dot" if self.metric == "dot" else "euclidean"
        centroid_scores = pairwise(
            self._direction(queries, query_norms), self.centroids, centroid_metric
        )
        probes = top_k(centroid_scores, self.nprobe, higher_is_better(centroid_metric))
        for i, probe in enumerate(probes):
            rows = np.concatenate([self.lists[cluster] for cluster in probe])
            rows = np.sort(rows[store.alive[rows]])  # row order settles ties
            if len(rows) == 0:
                continue
            found = pairwise(
                queries[i : i + 1], store.vectors[rows], self.metric, store.norms[rows]
            )
            best = top_k(found, k, largest)[0]
            ids[i, : len(best)] = store.ids[rows[best]]
            scores[i, : len(best)] = found[0, best]
        return ids, scores

    @property
    def nbytes(self) -> int:
        """Memory used by the index itself, without the stored vectors."""
        if self.centroids is None:
            return 0
        return self.centroids.nbytes + sum(rows.nbytes for rows in self.lists)

    def to_arrays(self) -> dict:
        self.build()
        arrays = {"nlist": self.nlist or 0, "nprobe": self.nprobe, "seed": self.seed}
        if self.centroids is not None:
            arrays["centroids"] = self.centroids
            arrays["list_sizes"] = np.array([len(rows) for rows in self.lists])
            arrays["list_rows"] = np.concatenate(self.lists)
        return arrays

    @classmethod
    def from_arrays(cls, store: VectorStore, metric: str, arrays: dict) -> "IVFIndex":
        index = cls(
            store,
            metric,
            nlist=int(arrays["nlist"]) or None,
            nprobe=int(arrays["nprobe"]),
            seed=int(arrays["seed"]),
        )
        if "centroids" in arrays:
            index.centroids = arrays["centroids"]
            index.lists = np.split(arrays["list_rows"], np.cumsum(arrays["list_sizes"])[:-1])
            index.indexed = store.rows
        return index
