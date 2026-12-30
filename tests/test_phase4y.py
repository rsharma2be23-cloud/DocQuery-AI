import pytest
from evaluation.phase4y.common import evaluate, delta


def test_oracle_depth_and_paired_delta():
    q = dict(gold=["a", "b"])
    ids = ["a"] + list(map(str, range(19))) + ["b"]
    r = evaluate(ids, q)
    assert r["recall@20"] == 0.5 and r["recall@50"] == 1
    assert delta([r], [r])["recall@10"] == [0, 0, 0]
    with pytest.raises(ValueError):
        delta([r], [])
