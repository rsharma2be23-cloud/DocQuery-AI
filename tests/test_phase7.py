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


def test_selective_residual_preserves_confident_order():
    from evaluation.phase7.residual import residual
    import numpy as np

    prior = np.array([0.9, 0.6, 0.5])
    mismatch = np.array([-5.0, 3.0, 1.0])
    assert residual(prior, mismatch, "selective").argmax() == 0
    for method in ("bounded", "logistic", "ranks", "selective"):
        assert np.isfinite(residual(prior, mismatch, method)).all()


def test_semantic_windows_do_not_cross_parents():
    import numpy as np
    from evaluation.phase7.semantic import group

    v = np.array([[1.0, 0], [1.0, 0], [1.0, 0], [0.0, 1.0]])
    x, p = group(v, [0, 0, 1, 1])
    assert p.tolist() == [0, 1, 1]
    assert np.allclose(np.linalg.norm(x, axis=1), 1)


def test_swap_weighted_fit_prefers_relevant():
    import numpy as np
    from evaluation.phase7.ltr import fit

    w, summary = fit(np.array([[[0.0], [1.0]]]), np.array([[0, 1]]))
    assert summary["after"] < summary["before"]
    assert w[0] > 0


def test_training_positive_mask():
    import pytest

    pytest.importorskip("torch")
    from evaluation.phase7.train import mask

    a = dict(domain="a", p=1, h=2, gold=[1, 3])
    b = dict(domain="a", p=3, h=4, gold=[3])
    assert mask([a, b], True) == [
        [False, True, False, False],
        [False, False, False, False],
    ]
    b["domain"] = "b"
    assert not mask([a, b], False)[0][1]
