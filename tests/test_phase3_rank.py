import pytest
from evaluation.phase3 import read, REPORT
from evaluation.phase3.mining import identifiers, numbers
from evaluation.phase3.ranking import features, FIELDS, order
from backend.services.rrf import rrf_merge


def test_inference_fields_and_fallback():
    d = [
        ({"chunk_id": "a"}, 0.1, "CD4 response 85%"),
        ({"chunk_id": "b"}, 0.4, "Other"),
    ]
    s = [(d[0][0], 3, d[0][2])]
    f = rrf_merge(d, s)
    rows = features("CD4 response 85%", d, s, f)
    assert all(len(r) == len(FIELDS) for r in rows)
    assert rows[0][-5:] == [1, 1, 0, 0, 0]
    assert rows[1][-3] > 0
    assert order(None, "q", d, s, f, True) == (f, 20)
    assert identifiers("CD4 on RNA") == {"CD4", "RNA"}
    assert numbers("0.25%") == {"0.25"}


def test_fit_provenance():
    m = read(REPORT / "mining.json")
    r = read(REPORT / "lambda.json")
    assert m["fit"] == read(REPORT / "split.json")["fit"]["signature"]
    assert m["fingerprint"] == r["mining"]
    assert sum(m["by_source"].values()) == m["hard"] == m["ordinary"]
    assert r["groups"] <= m["queries"]
    assert set(r["gain"]) == set(FIELDS) == set(r["fields"])


def test_bad_score():
    class Bad:
        def predict(self, *args, **kwargs):
            return [float("nan")]

    f = [({"chunk_id": "x"}, 0.1, "text")]
    with pytest.raises(ValueError):
        order(Bad(), "query", f, [], f, False)
