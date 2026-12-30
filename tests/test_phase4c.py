import pytest

from evaluation.phase4c.metrics import coverage, paired, rank_metrics


def test_graded_rank_scores_and_misses():
    grades = {"a": 2, "b": 1}
    report = rank_metrics(["b", "b", "x", "a"], grades)
    assert report["ndcg@1"] == 0.5
    assert report["recall@5"] == 1
    assert report["precision@5"] == 0.4
    assert report["ap@5"] == pytest.approx((1 + 2 / 3) / 2)
    assert coverage(["b", "b"], grades) == 0.5


def test_paired_effects_include_ties():
    result = paired([0.2, 0.3], [0.4, 0.3])
    assert result["delta"] == pytest.approx(0.1)
    assert result["ci95"] == pytest.approx([0, 0.2])
    assert (result["wins"], result["ties"], result["losses"]) == (1, 1, 0)
