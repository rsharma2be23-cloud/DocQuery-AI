from evaluation.phase7 import oracle, metrics


def test_phase7_oracle_uses_full_ideal():
    g = {"a": 2, "b": 1}
    assert 0 < oracle(["b", "b"], g) < 0.5
    assert oracle(["b", "a"], g) == 1
    assert metrics(["a", "a"], g)["recall@10"] == 0.5
    assert metrics([], g)["hit@10"] == 0


def test_phase7_fusion_is_stable_and_ignores_empty_branch():
    import numpy as np
    from evaluation.phase7.candidates import blend, ranks, normalize
    from evaluation.phase7.fusion import combine

    x = np.array([3.0, 1.0, 2.0])
    z = np.zeros_like(x)
    assert ranks(blend([x, z], mode="rrf")).tolist() == [0, 2, 1]
    assert not normalize(z).any()
    assert np.allclose(combine("duo", {"granite": x, "tuned": z}), normalize(x))
    assert ranks(blend([x, x[::-1]], [1, 0.05], "rank"))[0] == 0


def test_confirmation_labels_need_freeze(monkeypatch, tmp_path):
    from evaluation.phase7 import data
    import pytest

    monkeypatch.setattr(data, "OUT", tmp_path)
    with pytest.raises(FileNotFoundError, match="freeze"):
        data.archive("scidocs", "test")
