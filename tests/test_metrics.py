import numpy as np
import pytest

from vectorforge import metrics

NAIVE = {
    "dot": "dot_naive",
    "euclidean": "euclidean_naive",
    "cosine": "cosine_naive",
}


def test_naive_dot_known_value():
    assert metrics.dot_naive([1, 2, 3], [4, 5, 6]) == pytest.approx(32)


def test_naive_euclidean_known_value():
    assert metrics.euclidean_naive([0, 0], [3, 4]) == pytest.approx(5)


@pytest.mark.parametrize(
    "a, b, expected",
    [([1, 0], [0, 2], 0), ([1, 1], [5, 5], 1), ([1, 2], [-1, -2], -1), ([0, 0], [1, 2], 0)],
)
def test_naive_cosine_known_values(a, b, expected):
    assert metrics.cosine_naive(a, b) == pytest.approx(expected)


@pytest.mark.parametrize("metric", metrics.METRICS)
def test_pairwise_matches_plain_loops(metric):
    rng = np.random.default_rng(0)
    queries = rng.normal(size=(5, 16)).astype(np.float32)
    vectors = rng.normal(size=(40, 16)).astype(np.float32)
    naive = getattr(metrics, NAIVE[metric])
    expected = [[naive(q, v) for v in vectors] for q in queries]

    actual = metrics.pairwise(queries, vectors, metric)

    assert actual.shape == (5, 40)
    np.testing.assert_allclose(actual, expected, rtol=1e-4, atol=1e-4)


def test_pairwise_euclidean_never_gives_nan():
    # Rounding can push the squared distance of identical vectors below zero.
    vectors = np.random.default_rng(1).normal(size=(200, 64)).astype(np.float32) * 10
    distances = metrics.pairwise(vectors, vectors, "euclidean")
    assert np.isfinite(distances).all()
    assert (distances >= 0).all()


def test_pairwise_cosine_handles_zero_vectors():
    queries = np.array([[0, 0], [1, 0]], dtype=np.float32)
    vectors = np.array([[1, 0], [0, 0]], dtype=np.float32)
    np.testing.assert_allclose(
        metrics.pairwise(queries, vectors, "cosine"), [[0, 0], [1, 0]], atol=1e-6
    )


@pytest.mark.parametrize("metric", metrics.METRICS)
def test_pairwise_does_not_change_its_inputs(metric):
    queries = np.array([[3, 4]], dtype=np.float32)
    vectors = np.array([[6, 8], [1, 1]], dtype=np.float32)
    before = queries.copy(), vectors.copy()
    metrics.pairwise(queries, vectors, metric)
    np.testing.assert_array_equal(queries, before[0])
    np.testing.assert_array_equal(vectors, before[1])


def test_unknown_metric_is_rejected():
    with pytest.raises(ValueError):
        metrics.pairwise(np.ones((1, 2)), np.ones((1, 2)), "manhattan")
