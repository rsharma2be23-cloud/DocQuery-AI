from evaluation.phase7 import oracle, metrics


def test_phase7_oracle_uses_full_ideal():
    g = {"a": 2, "b": 1}
    assert 0 < oracle(["b", "b"], g) < 0.5
    assert oracle(["b", "a"], g) == 1
    assert metrics(["a", "a"], g)["recall@10"] == 0.5
    assert metrics([], g)["hit@10"] == 0
