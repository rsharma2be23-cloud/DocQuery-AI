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


def test_snapshot_caps_work_and_preserves_positions():
    from backend.services.quality_ranking import Snapshot
    import numpy as np
    import pytest

    texts = ["short", "long", "other"]
    seen = []

    def score(pairs):
        seen.extend(pairs)
        return [0.0, 1.0]

    snap = Snapshot(
        texts,
        np.eye(3),
        lambda q: np.array([0.9, 0.5, 0.1]),
        None,
        score,
        weight=0,
        feedback=False,
        depth=2,
        share=1,
    )
    assert snap.search("q") == ([0, 1], [1, 0])
    assert seen == [("q", "short"), ("q", "long")]
    with pytest.raises(ValueError):
        snap.search("")
    with snap.lock, pytest.raises(RuntimeError):
        snap.search("busy")
    snap.encode = lambda q: np.full(3, np.nan)
    with pytest.raises(ValueError):
        snap.search("invalid")
    assert not snap.lock.locked()


def test_holm_and_scoring():
    from evaluation.phase7.results import adjusted
    from evaluation.phase7.confirm import assess

    assert adjusted({"a": 0.01, "b": 0.015, "c": 0.4}) == {
        "a": 0.03,
        "b": 0.03,
        "c": 0.4,
    }
    v = assess(dict(candidates=["a", "b"], order=["a"]), {"b": 1})
    assert v["candidate_recall"] == 1 and v["ndcg@10"] == 0
    assert assess(dict(candidates=[], order=[]), {"b": 1})["ndcg@10"] == 0


def test_calibration_can_veto_but_cannot_reorder():
    from evaluation.phase7.freeze import choose

    plan = {
        "chosen": ["a", "b", "c"],
        "values": {k: {"spec": [k, "rank" if k == "a" else None]} for k in "abc"},
    }
    scores = {
        "a": [0.65, 0.4],
        "b": [0.51, 0.51],
        "c": [0.55, 0.55],
        "bare": [0.5, 0.5],
    }
    assert choose(plan, scores) == ("b", "b")
    scores["a"] = [0.51, 0.51]
    assert choose(plan, scores) == ("b", "a")


def test_committed_profile_fingerprints_and_pairs():
    from evaluation.phase7 import OUT, key, read
    from pathlib import Path

    plan = read(OUT / "freeze.json")
    for p, sha in plan["code"].items():
        assert key(Path(p).read_text(encoding="utf8")) == sha
    for d in ("arguana", "scidocs"):
        manifest = read(OUT / f"split-{d}.json")
        assert manifest["archive_sha256"] == plan["archives"][d]
        for arm in ("cpu", "fast", "balanced", "maximum", "hybrid"):
            result = read(OUT / f"G-{d}-{arm}.json")
            assert manifest["ids"] == [r["id"] for r in result["rows"]]
            assert manifest["documents"] == result["documents"]
            assert result["failures"] == sum(bool(r["error"]) for r in result["rows"])
            assert all("question" not in r and "text" not in r for r in result["rows"])


def test_pareto_excludes_dominated_points():
    from evaluation.phase7.chart import frontier

    profiles = {
        key: dict(quality={"metric": q}, latency_ms={"p95": cost})
        for key, q, cost in [("a", 0.4, 1), ("b", 0.3, 2), ("c", 0.6, 2)]
    }
    assert frontier(profiles, "metric") == ["a", "c"]


def test_pdf_cli_refuses_invalid_profile_and_unvalidated_gate(monkeypatch):
    import pytest
    import evaluation.phase7 as phase
    from backend.quality import retrieve

    with pytest.raises(ValueError):
        retrieve([], "q", profile="automatic")
    monkeypatch.setattr(phase, "read", lambda path: {"gate": {"ci_positive": False}})
    with pytest.raises(RuntimeError, match="gate"):
        retrieve([], "q")


def test_confirmation_score_receipts():
    from evaluation.phase7 import read, OUT
    import numpy as np

    data = read(OUT / "confirmation.json")
    for arm in ("balanced", "maximum", "fast", "cpu"):
        rows = [
            r
            for domain in ("arguana", "scidocs")
            for r in read(OUT / f"G-{domain}-{arm}.json")["rows"]
        ]
        pooled = data["pooled"]["profiles"][arm]
        assert len(rows) == pooled["n"] == 200
        assert np.isclose(
            np.mean([r["scores"]["ndcg@10"] for r in rows]),
            pooled["quality"]["ndcg@10"],
        )
    assert data["gate"]["ci_positive"] == (
        data["pooled"]["against_fast"]["maximum"]["ndcg@10"]["ci95"][0] > 0
    )
