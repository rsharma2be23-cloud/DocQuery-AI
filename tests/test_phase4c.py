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


def test_paired_binary_accuracy():
    assert paired([True, False], [True, True])["delta"] == 0.5


def test_graded_metrics_match_ir_measures():
    from ir_measures import AP, P, RR, calc_aggregate, nDCG

    gold = {"q": {"a": 3, "b": 1, "c": 2}}
    run = {"q": {"b": 3, "a": 2, "x": 1}}
    names = ("ndcg@5", "precision@5", "rr@5", "ap@5")
    measures = (nDCG @ 5, P @ 5, RR @ 5, AP @ 5)
    ours = rank_metrics(list(run["q"]), gold["q"])
    reference = calc_aggregate(measures, gold, run)
    for key, measure in zip(names, measures, strict=True):
        assert ours[key] == pytest.approx(reference[measure], abs=1.0e-12)


def test_span_support_requires_full_coverage_and_known_citations():
    from evaluation.phase4c.qa_report import numeric, score

    row = {
        "id": "q",
        "domain": "squad",
        "references": ["12"],
        "support": [["one", "overlap"], ["two"]],
    }
    assert score(row, "12", ["one", "two"], 0, True)["supported"]
    partial = score(row, "12", ["one", "unknown"], 0, True)
    assert partial["em"] and not partial["supported"] and partial["matched"] == 1
    assert numeric("12.0%", ["12%"])
    assert not numeric("12%", ["12"])
    assert not numeric("Infinity", ["12"])
    numeric_row = dict(row, domain="finqa", references=["33"])
    wrong_unit = score(numeric_row, "-33%", ["one"], 0, True)
    assert wrong_unit["text_exact"] and not wrong_unit["em"]
    negative = dict(row, references=[""], support=[])
    truncated = score(negative, "", [], 0, False, format_valid=False)
    assert not truncated["em"] and not truncated["abstained"]
    assert score(negative, "", [], 0, False)["abstained"]
