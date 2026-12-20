import numpy as np
import pytest

from vectorforge import METRICS, BruteForceIndex, VectorStore, metrics, top_k


def make_store(count=60, dim=12, seed=0):
    data = np.random.default_rng(seed).normal(size=(count, dim)).astype(np.float32)
    store = VectorStore(dim=dim)
    store.add_batch(np.arange(count) + 1000, data)
    return store


def test_top_k_largest_and_smallest():
    scores = np.array([[0.1, 0.9, 0.5], [3.0, 1.0, 2.0]])
    np.testing.assert_array_equal(top_k(scores, 2, largest=True), [[1, 2], [0, 2]])
    np.testing.assert_array_equal(top_k(scores, 2, largest=False), [[0, 2], [1, 2]])


def test_top_k_is_limited_to_the_number_of_scores():
    assert top_k(np.array([[1.0, 2.0]]), 10, largest=True).shape == (1, 2)


@pytest.mark.parametrize("largest", [True, False])
def test_top_k_breaks_ties_by_lower_index(largest):
    # Many ties, including at the cut-off, compared with a full stable sort.
    scores = np.random.default_rng(2).integers(0, 4, size=(20, 200)).astype(float)
    expected = np.argsort(-scores if largest else scores, axis=1, kind="stable")[:, :15]
    np.testing.assert_array_equal(top_k(scores, 15, largest), expected)


def test_top_k_rejects_k_below_one():
    with pytest.raises(ValueError):
        top_k(np.ones((1, 3)), 0, largest=True)


@pytest.mark.parametrize("metric", METRICS)
def test_search_matches_plain_loops(metric):
    store = make_store()
    queries = np.random.default_rng(1).normal(size=(6, 12)).astype(np.float32)
    naive = getattr(metrics, f"{metric}_naive")
    sign = -1 if metrics.higher_is_better(metric) else 1

    ids, scores = BruteForceIndex(store, metric).search(queries, k=5)

    assert ids.shape == scores.shape == (6, 5)
    for query, row_ids, row_scores in zip(queries, ids, scores):
        reference = [naive(query, vector) for vector in store.vectors]
        order = sorted(range(len(store)), key=lambda i: sign * reference[i])[:5]
        np.testing.assert_array_equal(row_ids, store.ids[order])
        np.testing.assert_allclose(row_scores, [reference[i] for i in order], rtol=1e-3)


@pytest.mark.parametrize("metric", ["cosine", "euclidean"])
def test_stored_vector_finds_itself(metric):
    store = make_store()
    ids, _ = BruteForceIndex(store, metric).search(store.vectors, k=1)
    np.testing.assert_array_equal(ids[:, 0], store.ids)


def test_batch_size_does_not_change_results():
    store = make_store()
    queries = np.random.default_rng(3).normal(size=(11, 12)).astype(np.float32)
    whole, _ = BruteForceIndex(store, batch_size=100).search(queries, k=7)
    split, _ = BruteForceIndex(store, batch_size=4).search(queries, k=7)
    np.testing.assert_array_equal(whole, split)


def test_single_query_and_large_k():
    store = make_store(count=4)
    ids, scores = BruteForceIndex(store).search(store.get(1000), k=50)
    assert ids.shape == scores.shape == (1, 4)
    assert ids[0, 0] == 1000


def test_invalid_searches_are_rejected():
    store = make_store()
    with pytest.raises(ValueError):
        BruteForceIndex(store).search(np.ones((1, 5), dtype=np.float32))
    with pytest.raises(ValueError):
        BruteForceIndex(store).search(np.ones((1, 12), dtype=np.float32), k=0)
    with pytest.raises(ValueError):
        BruteForceIndex(VectorStore(dim=12)).search(np.ones((1, 12), dtype=np.float32))
    with pytest.raises(ValueError):
        BruteForceIndex(store, metric="manhattan")
