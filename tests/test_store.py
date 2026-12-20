import numpy as np
import pytest

from vectorforge import VectorStore


@pytest.fixture
def store():
    store = VectorStore(dim=3)
    store.add_batch([10, 20], [[1, 2, 3], [4, 5, 6]])
    return store


def test_new_store_is_empty():
    store = VectorStore(dim=4)
    assert len(store) == 0
    assert store.dim == 4
    assert store.vectors.shape == (0, 4)
    assert store.ids.shape == (0,)


@pytest.mark.parametrize("arguments", [{"dim": 0}, {"dim": -1}, {"dim": 3, "capacity": 0}])
def test_invalid_sizes_are_rejected(arguments):
    with pytest.raises(ValueError):
        VectorStore(**arguments)


def test_batch_insert_and_lookup(store):
    assert len(store) == 2
    assert 10 in store and 99 not in store
    np.testing.assert_array_equal(store.get(20), [4, 5, 6])
    np.testing.assert_array_equal(store.ids, [10, 20])
    assert store.vectors.dtype == np.float32
    assert store.ids.dtype == np.int64


def test_single_insert(store):
    store.add(30, [7, 8, 9])
    np.testing.assert_array_equal(store.get(30), [7, 8, 9])


def test_unknown_id_raises_key_error(store):
    with pytest.raises(KeyError):
        store.get(99)


def test_grows_past_initial_capacity():
    data = np.random.default_rng(0).normal(size=(50, 8)).astype(np.float32)
    store = VectorStore(dim=8, capacity=2)
    store.add(0, data[0])
    store.add_batch(range(1, 50), data[1:])
    np.testing.assert_array_equal(store.vectors, data)
    np.testing.assert_array_equal(store.ids, np.arange(50))


@pytest.mark.parametrize(
    "ids, vectors",
    [
        ([1], [[1, 2]]),  # wrong dimension
        ([1], [1, 2, 3]),  # not two-dimensional
        ([1, 2], [[1, 2, 3]]),  # more IDs than vectors
        ([1, 1], [[1, 2, 3], [4, 5, 6]]),  # ID repeated in the batch
        ([1, 10], [[1, 2, 3], [4, 5, 6]]),  # ID already stored
        ([1, 2], [[1, 2, 3], [4, np.nan, 6]]),
        ([1, 2], [[1, 2, 3], [4, np.inf, 6]]),
    ],
)
def test_bad_batch_is_rejected_and_changes_nothing(store, ids, vectors):
    with pytest.raises(ValueError):
        store.add_batch(ids, vectors)
    assert len(store) == 2
    assert 1 not in store


def test_vectors_view_is_read_only(store):
    with pytest.raises(ValueError):
        store.vectors[0, 0] = 100


def test_get_returns_a_copy(store):
    store.get(10)[0] = 100
    np.testing.assert_array_equal(store.get(10), [1, 2, 3])


def test_store_does_not_alias_the_input():
    data = np.ones((2, 3), dtype=np.float32)
    store = VectorStore(dim=3)
    store.add_batch([1, 2], data)
    data[:] = 0
    np.testing.assert_array_equal(store.get(1), [1, 1, 1])


@pytest.mark.parametrize("name", ["store.npz", "store.vf"])
def test_save_and_load_round_trip(store, tmp_path, name):
    path = tmp_path / name
    store.save(path)
    assert path.exists()
    loaded = VectorStore.load(path)
    assert loaded.dim == 3
    np.testing.assert_array_equal(loaded.ids, store.ids)
    np.testing.assert_array_equal(loaded.vectors, store.vectors)
    loaded.add(30, [7, 8, 9])  # a loaded store must still accept inserts
    assert len(loaded) == 3


def test_empty_store_round_trip(tmp_path):
    path = tmp_path / "empty.npz"
    VectorStore(dim=5).save(path)
    loaded = VectorStore.load(path)
    assert len(loaded) == 0
    assert loaded.dim == 5
