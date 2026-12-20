"""In-memory vector storage with integer IDs."""

from __future__ import annotations

from pathlib import Path

import numpy as np


class VectorStore:
    """Vectors of one fixed dimension, kept in a single float32 array.

    Row i of `vectors` belongs to `ids[i]`, in insertion order.

    Suggested internals:
      * a float32 array of shape (capacity, dim) that doubles when it is full
      * an int64 array of IDs with the same capacity
      * a dict from ID to row number, for fast lookup and duplicate checks
      * the number of rows in use
    """

    def __init__(self, dim: int, capacity: int = 1024) -> None:
        """Create an empty store. Raise ValueError if dim or capacity is below 1."""
        raise NotImplementedError("VectorStore.__init__")

    @property
    def dim(self) -> int:
        raise NotImplementedError("VectorStore.dim")

    @property
    def ids(self) -> np.ndarray:
        """Used IDs only, shape (N,), dtype int64."""
        raise NotImplementedError("VectorStore.ids")

    @property
    def vectors(self) -> np.ndarray:
        """Used rows only, shape (N, dim), dtype float32. A read-only view, not a copy.

        Hint: ndarray.flags.writeable
        """
        raise NotImplementedError("VectorStore.vectors")

    def __len__(self) -> int:
        raise NotImplementedError("VectorStore.__len__")

    def __contains__(self, vector_id: int) -> bool:
        raise NotImplementedError("VectorStore.__contains__")

    def get(self, vector_id: int) -> np.ndarray:
        """Return a copy of one vector. Raise KeyError if the ID is unknown."""
        raise NotImplementedError("VectorStore.get")

    def add(self, vector_id: int, vector) -> None:
        """Insert one vector. This can simply call add_batch."""
        raise NotImplementedError("VectorStore.add")

    def add_batch(self, ids, vectors) -> None:
        """Insert many vectors, all or nothing.

        Raise ValueError and leave the store unchanged if:
          * vectors is not of shape (M, dim), or the number of IDs is not M
          * an ID is repeated in the batch or already stored
          * any value is NaN or infinite
        """
        raise NotImplementedError("VectorStore.add_batch")

    def save(self, path: str | Path) -> None:
        """Write the store to exactly `path` in NumPy's .npz format.

        Hint: np.savez adds ".npz" to a file name but not to an open file object.
        """
        raise NotImplementedError("VectorStore.save")

    @classmethod
    def load(cls, path: str | Path) -> "VectorStore":
        """Read a store written by `save`. Keep allow_pickle=False."""
        raise NotImplementedError("VectorStore.load")
