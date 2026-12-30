"""Command-line interface: build, search and info."""

from __future__ import annotations

import argparse
import sys

import numpy as np

from .metrics import METRICS
from .persistence import INDEXES, load_index, save_index
from .store import VectorStore


def _build(args: argparse.Namespace) -> None:
    vectors = np.load(args.input, allow_pickle=False)
    if vectors.ndim != 2:
        raise ValueError(f"expected a 2-D array of vectors, got shape {vectors.shape}")
    if args.ids:
        ids = np.load(args.ids, allow_pickle=False)
    else:
        ids = np.arange(len(vectors))
    store = VectorStore(dim=vectors.shape[1])
    store.add_batch(ids, vectors)
    index = INDEXES[args.index](store, args.metric)
    save_index(index, args.output)
    print(f"Saved {len(store)} vectors of dimension {store.dim} to {args.output}")


def _search(args: argparse.Namespace) -> None:
    index = load_index(args.store)
    if args.nprobe is not None:
        index.nprobe = args.nprobe
    if args.ef is not None:
        index.ef_search = args.ef
    queries = np.load(args.queries, allow_pickle=False)
    ids, scores = index.search(queries, k=args.k)
    for number, (row_ids, row_scores) in enumerate(zip(ids, scores)):
        print(f"Query {number}")
        for rank, (vector_id, score) in enumerate(zip(row_ids, row_scores), start=1):
            if vector_id >= 0:  # -1 marks an unfilled place
                print(f"  {rank:>3}. id={vector_id}  {index.metric}={score:.6f}")


def _info(args: argparse.Namespace) -> None:
    index = load_index(args.store)
    store = index.store
    print(f"Index:     {index.kind}, {index.metric}")
    print(f"Vectors:   {len(store)}")
    print(f"Dimension: {store.dim}")
    print(f"Raw size:  {store.vectors.nbytes / 1e6:.2f} MB")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="vectorforge", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)

    build = commands.add_parser("build", help="build an index from a .npy file")
    build.add_argument("--input", required=True, help=".npy array of shape (N, D)")
    build.add_argument("--ids", help=".npy array of N integer IDs (default: 0 to N-1)")
    build.add_argument("--index", choices=INDEXES, default="flat", help="flat is exact")
    build.add_argument("--metric", choices=METRICS, default="cosine")
    build.add_argument("--output", required=True, help="index file to write")
    build.set_defaults(run=_build)

    search = commands.add_parser("search", help="find the nearest vectors")
    search.add_argument("--store", required=True)
    search.add_argument("--queries", required=True, help=".npy array, (Q, D) or (D,)")
    search.add_argument("--k", type=int, default=10)
    search.add_argument("--nprobe", type=int, help="clusters to search (ivf only)")
    search.add_argument("--ef", type=int, help="search width (hnsw only)")
    search.set_defaults(run=_search)

    info = commands.add_parser("info", help="describe an index")
    info.add_argument("--store", required=True)
    info.set_defaults(run=_info)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        args.run(args)
    except (OSError, ValueError) as error:
        print(f"Error: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
