"""In-memory vector storage with integer IDs."""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np

from .metrics import row_norms

FORMAT_VERSION = 1


def grow(array: np.ndarray, rows: int, fill=None) -> np.ndarray:
    """Return array with room for at least `rows` rows, doubling when it is full."""
    if rows <= len(array):
        return array
    bigger = np.empty((max(rows, 2 * len(array)), *array.shape[1:]), array.dtype)
    bigger[: len(array)] = array
    if fill is not None:
        bigger[len(array) :] = fill
    return bigger


def write_arrays(path: str | Path, arrays: dict) -> None:
    """Write an .npz file, replacing `path` only once the new file is complete."""
    temporary = f"{path}.tmp"
    try:
        with open(temporary, "wb") as file:
            np.savez(file, format_version=FORMAT_VERSION, **arrays)
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.remove(temporary)


def read_arrays(path: str | Path) -> dict:
    with open(path, "rb") as file:
        try:
            with np.load(file, allow_pickle=False) as data:
                arrays = dict(data)
        except Exception as error:  # NumPy raises many types for damaged files
            raise ValueError(f"{path} is not a readable VectorForge file") from error
    if arrays.get("format_version") != FORMAT_VERSION:
        raise ValueError(f"{path} is not a version {FORMAT_VERSION} VectorForge file")
    return arrays


class VectorStore:
    """Vectors of one fixed dimension, kept in a single float32 array.

    Row i of `vectors` belongs to `ids[i]`, in insertion order. Deleting a
    vector only clears `alive[i]`, so row numbers held by indexes stay valid.
    `len(store)` counts live vectors, `store.rows` counts every row.
    """

    def __init__(self, dim: int, capacity: int = 1024) -> None:
        if dim < 1 or capacity < 1:
            raise ValueError("dim and capacity must be at least 1")
        self.dim = dim
        self.rows = 0
        self._vectors = np.empty((capacity, dim), np.float32)
        self._norms = np.empty(capacity, np.float32)
        self._ids = np.empty(capacity, np.int64)
        self._alive = np.empty(capacity, bool)
        self._row_of: dict[int, int] = {}

    def _view(self, array: np.ndarray) -> np.ndarray:
        view = array[: self.rows]
        view.flags.writeable = False
        return view

    @property
    def ids(self) -> np.ndarray:
        """ID of every row, shape (rows,). A read-only view, like the three below."""
        return self._view(self._ids)

    @property
    def vectors(self) -> np.ndarray:
        """Every row, shape (rows, dim), dtype float32."""
        return self._view(self._vectors)

    @property
    def norms(self) -> np.ndarray:
        """Length of every row's vector."""
        return self._view(self._norms)

    @property
    def alive(self) -> np.ndarray:
        """False for rows whose vector was deleted."""
        return self._view(self._alive)

    def __len__(self) -> int:
        return len(self._row_of)

    def __contains__(self, vector_id: int) -> bool:
        return vector_id in self._row_of

    def get(self, vector_id: int) -> np.ndarray:
        """Return a copy of one vector. Raise KeyError if the ID is unknown."""
        return self._vectors[self._row_of[vector_id]].copy()

    def add(self, vector_id: int, vector) -> None:
        """Insert one vector."""
        self.add_batch([vector_id], [vector])

    def add_batch(self, ids, vectors) -> None:
        """Insert many vectors, all or nothing.

        Raise ValueError and leave the store unchanged if a shape is wrong, an
        ID is negative, repeated or already stored, or a value is not finite.
        """
        ids = np.asarray(ids)
        vectors = np.asarray(vectors, np.float32)
        if vectors.ndim != 2 or vectors.shape[1] != self.dim:
            raise ValueError(f"expected vectors of shape (M, {self.dim}), got {vectors.shape}")
        if ids.shape != (len(vectors),):
            raise ValueError(f"expected {len(vectors)} IDs, got shape {ids.shape}")
        if len(ids) == 0:
            return
        if ids.dtype.kind not in "iu" or ids.min() < 0:
            raise ValueError("IDs must be non-negative integers")
        id_list = ids.tolist()
        if len(set(id_list)) != len(id_list):
            raise ValueError("an ID is repeated in the batch")
        if any(vector_id in self._row_of for vector_id in id_list):
            raise ValueError("an ID is already stored")
        if not np.isfinite(vectors).all():
            raise ValueError("vectors must not contain NaN or infinity")

        start, end = self.rows, self.rows + len(ids)
        self._vectors = grow(self._vectors, end)
        self._norms = grow(self._norms, end)
        self._ids = grow(self._ids, end)
        self._alive = grow(self._alive, end)
        self._vectors[start:end] = vectors
        self._norms[start:end] = row_norms(vectors)
        self._ids[start:end] = ids
        self._alive[start:end] = True
        self._row_of.update(zip(id_list, range(start, end)))
        self.rows = end

    def delete(self, vector_id: int) -> None:
        """Remove a vector from all future results. Raise KeyError if unknown.

        shortcut: the row's memory is not reclaimed, rebuild the store once a
        large share of it is deleted.
        """
        self._alive[self._row_of.pop(vector_id)] = False

    def to_arrays(self) -> dict:
        return {"ids": self.ids, "vectors": self.vectors, "alive": self.alive}

    @classmethod
    def from_arrays(cls, arrays: dict) -> "VectorStore":
        try:
            ids, vectors, alive = arrays["ids"], arrays["vectors"], arrays["alive"]
        except KeyError as error:
            raise ValueError(f"the file has no {error} array") from None
        if vectors.ndim != 2 or not len(ids) == len(vectors) == len(alive):
            raise ValueError("the stored arrays do not match each other")
        store = cls(vectors.shape[1])
        # Row numbers stand in for IDs here: a deleted ID may appear again later.
        store.add_batch(np.arange(len(ids)), vectors)
        store._ids[: len(ids)] = ids
        store._alive[: len(ids)] = alive
        store._row_of = {int(ids[row]): int(row) for row in np.flatnonzero(alive)}
        return store

    def save(self, path: str | Path) -> None:
        """Write the store to exactly `path`, in NumPy's .npz format."""
        write_arrays(path, self.to_arrays())

    @classmethod
    def load(cls, path: str | Path) -> "VectorStore":
        """Read a store written by `save`."""
        return cls.from_arrays(read_arrays(path))
