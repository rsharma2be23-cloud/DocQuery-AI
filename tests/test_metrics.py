import pytest
from evaluation.metrics import retrieval, generation, reliability
from evaluation.runners import score


def test_library_parity():
    import ir_measures as ir

    ranked = ["x", "a", "b"]
    gold = ["a", "b", "c"]
    result = retrieval(ranked, gold)
    for measure, key in [
        (ir.R @ 3, "recall@3"),
        (ir.P @ 5, "precision@5"),
        (ir.nDCG @ 5, "ndcg@5"),
        (ir.RR @ 10, "mrr@10"),
        (ir.AP @ 10, "ap@10"),
    ]:
        expected = ir.calc_aggregate(
            [measure], {"q": dict.fromkeys(gold, 1)}, {"q": {"x": 3, "a": 2, "b": 1}}
        )
        assert result[key] == pytest.approx(expected[measure])
    assert score([dict(ranked=ranked, gold=gold)])["map@10"] == pytest.approx(
        (1 / 2 + 2 / 3) / 3
    )


def test_boundary_metrics():
    r = retrieval(
        ["a", "x"],
        ["a", "b"],
        before=["x", "a"],
        candidates=["a", "b"],
        exact=["a", "b"],
        docs=["d"],
        gold_docs=["d"],
        evidence=["e"],
        gold_evidence=["e", "f"],
        contexts=["Hi", "hi"],
    )
    assert r["ann_recall"] == r["context_redundancy"] == r["evidence_coverage"] == 0.5
    assert r["candidate_recall"] == r["hit@1"] == r["document_coverage"] == 1
    assert r["uplift_ndcg@5"] > 0
    with pytest.raises(ValueError):
        retrieval(["a", "a"], ["a"])


def test_review_and_reliability():
    r = generation(
        dict(
            answer="about 4",
            references=["4"],
            numbers=[4],
            review=dict(supported_claims=[True, False], valid_citations=[True]),
        )
    )
    assert r["token_f1"] == pytest.approx(2 / 3)
    assert (
        r["unsupported_claim_rate"] == 0.5
        and r["citation_precision"] == r["numerical_correctness"] == 1
    )
    assert "answer_correctness" not in r
    x = reliability(
        [
            dict(
                answerable=False,
                abstained=True,
                fields={"a": ["ok"]},
                gold_fields={"a": ["ok"], "b": ["x"]},
            )
        ]
    )
    assert (
        x["abstention"]["f1"] == 1
        and x["extraction_macro_f1"] == 0.5
        and x["extraction_micro_f1"] == pytest.approx(2 / 3)
    )
