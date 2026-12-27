import pytest
from evaluation.datasets import span, prepare, public_rows, TARGETS


def test_release(tmp_path):
    assert sum(TARGETS.values()) == 1000
    a = dict(
        id="a",
        documents=["x"],
        question="how many?",
        label="synthetic",
        split="validation",
        evidence=[span("x", 1, "ten", "ten")],
        category="numerical",
    )
    b = dict(a, id="b", question="when", documents=["x", "y"])
    assert prepare([a, b], tmp_path, "1") == prepare([b, a], tmp_path, "1")
    with pytest.raises(ValueError):
        prepare([a], tmp_path, "2")
    with pytest.raises(ValueError, match="leakage"):
        prepare([a, dict(b, split="test")], tmp_path / "s", "1")
    with pytest.raises(ValueError, match="Duplicate"):
        prepare([a, dict(b, question="How many")], tmp_path / "d", "1")
    with pytest.raises(ValueError):
        span("x", 1, "ten", "five")


def test_formats():
    q = dict(
        question_id="q",
        question="yes?",
        answers=[dict(answer=dict(yes_no=False, evidence=["no"]))],
    )
    assert next(public_rows("qasper", {"d": {"qas": [q]}}, "dev"))["references"] == [
        "no"
    ]
    h = dict(
        _id="q",
        question="x",
        answer="t",
        context=[["a", ["t"]]],
        supporting_facts=[["a", 0]],
    )
    assert next(public_rows("hotpot", [h], "dev"))["evidence"][0]["sentence"] == 0
    s = dict(
        data=[
            dict(
                title="d",
                paragraphs=[
                    dict(
                        context="t",
                        qas=[
                            dict(id="x", question="q", answers=[], is_impossible=True)
                        ],
                    )
                ],
            )
        ]
    )
    assert not next(public_rows("squad", s, "dev"))["answerable"]
    f = dict(
        filename="f",
        id="x",
        table=[["4"]],
        qa=dict(question="?", answer=4, gold_inds={"table_0": "4"}),
    )
    assert next(public_rows("finqa", [f], "train"))["references"] == ["4"]
