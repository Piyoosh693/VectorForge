import numpy as np

from vectorforge.cli import main


def test_build_info_and_search(tmp_path, capsys):
    vectors, queries, store = (str(tmp_path / n) for n in ("v.npy", "q.npy", "s.npz"))
    np.save(vectors, np.eye(4, dtype=np.float32))
    np.save(queries, np.array([[0, 0, 1, 0]], dtype=np.float32))

    assert main(["build", "--input", vectors, "--output", store]) == 0
    assert main(["info", "--store", store]) == 0
    assert "Vectors:   4" in capsys.readouterr().out
    assert main(["search", "--store", store, "--queries", queries, "--k", "1"]) == 0
    assert "id=2" in capsys.readouterr().out


def test_missing_file_gives_a_clean_error(tmp_path, capsys):
    missing = str(tmp_path / "missing.npy")
    assert main(["build", "--input", missing, "--output", str(tmp_path / "s.npz")]) == 1
    assert "Error:" in capsys.readouterr().err
