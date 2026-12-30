"""Save any index, together with its vectors, to one file."""

from __future__ import annotations

from pathlib import Path

from .hnsw import HNSWIndex
from .ivf import IVFIndex
from .search import BruteForceIndex
from .store import VectorStore, read_arrays, write_arrays

INDEXES = {index.kind: index for index in (BruteForceIndex, IVFIndex, HNSWIndex)}


def save_index(index, path: str | Path) -> None:
    arrays = {f"index_{name}": value for name, value in index.to_arrays().items()}
    write_arrays(
        path, {"kind": index.kind, "metric": index.metric, **index.store.to_arrays(), **arrays}
    )


def load_index(path: str | Path):
    arrays = read_arrays(path)
    if "kind" not in arrays:
        raise ValueError(f"{path} holds a plain vector store, not an index")
    store = VectorStore.from_arrays(arrays)
    index_arrays = {
        name.removeprefix("index_"): value
        for name, value in arrays.items()
        if name.startswith("index_")
    }
    return INDEXES[str(arrays["kind"])].from_arrays(store, str(arrays["metric"]), index_arrays)
