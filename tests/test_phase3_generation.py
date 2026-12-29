from evaluation.phase3.reliability import fixture, guarded, judge, summary
from evaluation.phase3.short_answers import audit
from evaluation.phase3 import read, REPORT
from backend.services.verification import parse


def test_no_generation_credit_for_replacement():
    docs, refs, auth = fixture(1, ["Vega used 25 mg."])

    def answer(text):
        return guarded("Vega used what dose?", text, refs, auth, docs, False)

    assert answer("Vega used 25 mg. [E1]") == ([refs["E1"]], "verified")
    for text in [
        "Vega used 95 mg. [E1]",
        "Vega used 25 mg. [E99]",
        "Vega used 25 mg.",
        "Vega used 25 mg. [E1] Extra false claim.",
    ]:
        assert answer(text) == ([refs["E1"]], "replacement")
    assert not judge(parse("Vega used 25 mg. [E99]", refs), refs, [1], set())[
        "valid_citations"
    ]
    assert summary([judge([], refs, [], set())])["faithfulness"] is None


def test_report_accounting():
    run = read(REPORT / "generation.json")
    assert len(run["per_query"]) == 24
    for mode, stats in run["overall"].items():
        assert stats == summary([r["scores"][mode] for r in run["per_query"]])
    assert audit() == read(REPORT / "short-answers.json")
    assert run["human_reviewed"] == run["simulated"] == 0
