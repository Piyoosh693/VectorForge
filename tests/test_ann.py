"""Tests for k-means, IVF, HNSW, deletion and index files."""

import os
import subprocess
import sys

import numpy as np
import pytest

from vectorforge import (
    METRICS,
    BruteForceIndex,
    HNSWIndex,
    IVFIndex,
    VectorStore,
    load_index,
    save_index,
)
from vectorforge.cli import main
from vectorforge.kmeans import assign, kmeans

ALL_INDEXES = [BruteForceIndex, IVFIndex, HNSWIndex]
ANN_INDEXES = [IVFIndex, HNSWIndex]


def random_vectors(count, dim=16, seed=0):
    return np.random.default_rng(seed).normal(size=(count, dim)).astype(np.float32)


def make_store(count=1500, dim=16):
    store = VectorStore(dim)
    store.add_batch(np.arange(count) + 5000, random_vectors(count, dim))
    return store


def recall(found, exact):
    return np.mean([len(set(a) & set(b)) / len(b) for a, b in zip(found, exact)])


def test_kmeans_finds_separate_clusters():
    centres = np.array([[0, 0], [50, 0], [0, 50]], dtype=np.float32)
    points = np.repeat(centres, 40, axis=0) + random_vectors(120, 2)
    centroids = kmeans(points, 3)
    labels, _ = assign(centres, centroids)
    assert sorted(labels) == [0, 1, 2]
    np.testing.assert_allclose(centroids[labels], centres, atol=1)


def test_kmeans_survives_duplicate_points():
    centroids = kmeans(np.ones((20, 3), dtype=np.float32), 5)
    assert centroids.shape == (5, 3)
    assert np.isfinite(centroids).all()


@pytest.mark.parametrize("k", [0, 4])
def test_kmeans_rejects_impossible_k(k):
    with pytest.raises(ValueError):
        kmeans(np.ones((3, 2), dtype=np.float32), k)


@pytest.mark.parametrize("metric", METRICS)
def test_ivf_with_every_cluster_is_exact(metric):
    store = make_store()
    queries = random_vectors(30, seed=1)
    exact_ids, exact_scores = BruteForceIndex(store, metric).search(queries)
    ids, scores = IVFIndex(store, metric, nlist=20, nprobe=20).search(queries)
    np.testing.assert_array_equal(ids, exact_ids)
    np.testing.assert_allclose(scores, exact_scores, rtol=1e-4)


@pytest.mark.parametrize("metric", METRICS)
def test_hnsw_recall_and_scores(metric):
    store = make_store()
    queries = random_vectors(50, seed=1)
    exact_ids, _ = BruteForceIndex(store, metric).search(queries)
    ids, scores = HNSWIndex(store, metric, ef_search=200).search(queries)
    assert recall(ids, exact_ids) >= 0.95
    all_ids, all_scores = BruteForceIndex(store, metric).search(queries, k=len(store))
    for i in range(len(queries)):
        true_score = dict(zip(all_ids[i], all_scores[i]))
        np.testing.assert_allclose(scores[i], [true_score[x] for x in ids[i]], atol=1e-3)


def test_searching_harder_does_not_lower_recall():
    store = make_store()
    queries = random_vectors(50, seed=1)
    exact, _ = BruteForceIndex(store).search(queries)
    ivf, hnsw = IVFIndex(store, nlist=30), HNSWIndex(store)
    ivf_recall, hnsw_recall = [], []
    for nprobe, ef in [(1, 10), (6, 40), (30, 300)]:
        ivf.nprobe, hnsw.ef_search = nprobe, ef
        ivf_recall.append(recall(ivf.search(queries)[0], exact))
        hnsw_recall.append(recall(hnsw.search(queries)[0], exact))
    assert ivf_recall == sorted(ivf_recall)
    assert hnsw_recall == sorted(hnsw_recall)


def test_hnsw_links_are_valid():
    index = HNSWIndex(make_store(), m=4)
    index.build()
    assert index.top > 0
    for row in range(index.indexed):
        for layer in range(index.levels[row] + 1):
            links = index.base[row] if layer == 0 else index.upper[index.upper_start[row] + layer - 1]
            used = links[links >= 0]
            assert (links[len(used) :] == -1).all()
            assert row not in used
            assert len(set(used)) == len(used)
            assert (index.levels[used] >= layer).all()


@pytest.mark.parametrize("metric", METRICS)
def test_compiled_graph_matches_plain_python(metric):
    # Guards against compiler faults: the same code, run without Numba.
    script = (
        "import sys, numpy as np; from vectorforge import HNSWIndex, VectorStore;"
        "s = VectorStore(8); s.add_batch(range(150),"
        " np.random.default_rng(0).integers(-9, 9, (150, 8)));"
        f"i = HNSWIndex(s, '{metric}', m=4, ef_construction=20); i.build();"
        "print(i.base[:150].tolist(), i.upper[:i.upper_rows].tolist())"
    )
    graphs = [
        subprocess.run(
            [sys.executable, "-c", script],
            env={**os.environ, "NUMBA_DISABLE_JIT": disable},
            capture_output=True,
            text=True,
            check=True,
        ).stdout
        for disable in ("0", "1")
    ]
    assert graphs[0] == graphs[1]


@pytest.mark.parametrize("Index", ALL_INDEXES)
def test_vectors_added_after_building_are_found(Index):
    store = make_store(300)
    index = Index(store)
    index.search(store.get(5000))
    extra = random_vectors(200, seed=9)
    store.add(1, extra[0])
    index.search(extra[0])
    store.add_batch(range(2, 201), extra[1:])
    ids, _ = index.search(extra, k=1)
    np.testing.assert_array_equal(ids[:, 0], np.arange(1, 201))


@pytest.mark.parametrize("Index", ALL_INDEXES)
def test_deleted_vectors_are_never_returned(Index):
    store = make_store(400)
    index = Index(store)
    index.search(store.get(5000))
    for vector_id in range(5000, 5390):
        store.delete(vector_id)
    assert len(store) == 10
    index.nprobe = 100  # used by IVF only
    ids, _ = index.search(random_vectors(20, seed=2), k=50)
    assert ids.shape == (20, 10)
    assert (np.sort(ids, axis=1) == np.arange(5390, 5400)).all()


def test_delete_frees_the_id():
    store = make_store(5)
    store.delete(5002)
    assert 5002 not in store
    with pytest.raises(KeyError):
        store.delete(5002)
    store.add(5002, np.ones(16))
    np.testing.assert_array_equal(store.get(5002), np.ones(16))
    ids, _ = BruteForceIndex(store).search(np.ones(16), k=5)
    assert sorted(ids[0]) == [5000, 5001, 5002, 5003, 5004]


def test_ivf_marks_unfilled_places():
    store = VectorStore(2)
    store.add_batch([1, 2], [[0, 0], [100, 100]])
    ids, scores = IVFIndex(store, "euclidean", nlist=2, nprobe=1).search([0, 0], k=2)
    np.testing.assert_array_equal(ids, [[1, -1]])
    assert scores[0, 1] == np.inf


@pytest.mark.parametrize("Index", ANN_INDEXES)
@pytest.mark.parametrize("metric", METRICS)
def test_zero_and_duplicate_vectors(Index, metric):
    store = VectorStore(4)
    store.add_batch(range(60), np.repeat([[0, 0, 0, 0], [1, 0, 0, 0]], 30, axis=0))
    ids, scores = Index(store, metric).search([[1, 0, 0, 0], [0, 0, 0, 0]], k=5)
    assert (ids[0] >= 30).all()
    assert np.isfinite(scores).all()


@pytest.mark.parametrize("Index", ALL_INDEXES)
@pytest.mark.parametrize("metric", METRICS)
def test_reloaded_index_gives_identical_results(Index, metric, tmp_path):
    store = make_store(500)
    index = Index(store, metric)
    index.search(store.get(5000))
    store.delete(5003)
    store.add(5003, random_vectors(1, seed=7)[0])  # one ID on a dead and a live row
    queries = random_vectors(20, seed=3)
    expected = index.search(queries)

    save_index(index, tmp_path / "index.vf")
    loaded = load_index(tmp_path / "index.vf")

    assert type(loaded) is Index
    for actual, wanted in zip(loaded.search(queries), expected):
        np.testing.assert_array_equal(actual, wanted)
    loaded.store.add(1, queries[0])
    assert 1 in loaded.search(queries[0], k=500)[0]


@pytest.mark.parametrize("Index", ALL_INDEXES)
def test_empty_index_round_trip(Index, tmp_path):
    save_index(Index(VectorStore(3)), tmp_path / "empty.vf")
    loaded = load_index(tmp_path / "empty.vf")
    with pytest.raises(ValueError):
        loaded.search([1, 2, 3])
    loaded.store.add(7, [1, 2, 3])
    assert loaded.search([1, 2, 3])[0].tolist() == [[7]]


def test_damaged_files_are_rejected(tmp_path):
    path = tmp_path / "bad.vf"
    path.write_bytes(b"not an index")
    with pytest.raises(ValueError):
        load_index(path)

    index = HNSWIndex(make_store(50))
    index.build()
    index.base[0, 0] = 10**6  # would read outside the vector array
    save_index(index, path)
    with pytest.raises(ValueError):
        load_index(path)


def test_failed_save_keeps_the_old_file(tmp_path, monkeypatch):
    path = tmp_path / "store.vf"
    store = make_store(3)
    store.save(path)

    def fail(*args, **kwargs):
        raise OSError("disk full")

    monkeypatch.setattr(np, "savez", fail)
    with pytest.raises(OSError):
        store.save(path)
    assert len(VectorStore.load(path)) == 3
    assert list(tmp_path.iterdir()) == [path]


@pytest.mark.parametrize("arguments", [{"nlist": 0}, {"metric": "manhattan"}])
def test_ivf_rejects_bad_parameters(arguments):
    with pytest.raises(ValueError):
        IVFIndex(VectorStore(2), **arguments)


@pytest.mark.parametrize("arguments", [{"m": 1}, {"ef_construction": 0}])
def test_hnsw_rejects_bad_parameters(arguments):
    with pytest.raises(ValueError):
        HNSWIndex(VectorStore(2), **arguments)


@pytest.mark.parametrize("kind, option", [("ivf", "--nprobe"), ("hnsw", "--ef")])
def test_cli_with_ann_indexes(kind, option, tmp_path, capsys):
    vectors, index = str(tmp_path / "v.npy"), str(tmp_path / "i.vf")
    np.save(vectors, random_vectors(100))
    assert main(["build", "--input", vectors, "--index", kind, "--output", index]) == 0
    assert main(["search", "--store", index, "--queries", vectors, "--k", "1", option, "50"]) == 0
    assert "Query 42\n    1. id=42 " in capsys.readouterr().out
