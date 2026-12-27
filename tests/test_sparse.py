import numpy as np
import pytest
from backend.services import sparse, bm25
from backend.services.scope import generation


def test_selection():
    assert list(sparse.top(np.array([1, 2, 2, 3, 2]), 3)) == [3, 1, 2]
    assert list(sparse.top(np.array([-1, 0]), 3)) == []


@pytest.mark.parametrize("kind", ["partial", "bm25s"])
def test_sparse_parity_and_corruption(kind, tmp_path):
    texts = ["a b a", "b c", "d n", "b", "x y z"]
    with generation(tmp_path):
        bm25.build_bm25_index(texts, [{"i": i} for i in range(5)], "reference")
        expected = bm25.search_bm25("a a b")
    with generation(tmp_path / "other"):
        bm25.build_bm25_index(texts, [{"i": i} for i in range(5)], kind)
        assert expected and bm25.search_bm25("a a b") == expected
        assert bm25.search_bm25("missing") == [] and bm25.failure.get() is None
        bm25.paths()[2].write_text("[{}, {}, {}, {}, {}]")
        with pytest.raises(ValueError):
            bm25._load_index()
