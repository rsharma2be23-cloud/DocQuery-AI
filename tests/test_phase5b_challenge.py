"""Verify published run accounting without touching any final evaluation corpus."""

import json
from pathlib import Path

REPORT = Path("evaluation/reports/phase5b")


def read(name):
    return json.loads((REPORT / (name + ".json")).read_text(encoding="utf8"))


def test_challenge_controls():
    result = read("challenge")
    assert len(result["operations"]) == 6
    assert all(
        r["contained"] and r.get("recovered", True) for r in result["operations"]
    )
    assert {r["case"] for r in result["semantic"] if not r["passed"]} <= {
        "wrong_relation",
        "ambiguous",
    }


def test_matched_load_accounts_for_failures():
    a, b, c = [read("load-" + k) for k in ("default", "multi", "scoped")]
    for field in (
        "questions",
        "fixture",
        "payloads",
        "engine",
        "duration_target_s",
        "target_offered_per_second",
    ):
        assert a[field] == b[field] == c[field]
    for row in (a, b, c):
        for stage in ("steady", "burst"):
            r = row[stage]
            assert sum(r["status"].values()) == r["completed"]
            assert r["offered"] == r["completed"] + r.get("client_unsent", 0)
            assert r["rejection"] == r["status"].get("429", 0)
            assert r["successful_ms"]["n"] == r["success"]


def test_abstention_accounting():
    data = read("answerability")
    rows = data["rows"]
    assert len({r["id"] for r in rows}) == read("split")["test"]["n"]
    assert sum(r["negative"] for r in rows) == len(rows) // 2
    for key, m in data["arms"].items():
        assert (
            sum(r["negative"] and r[key]["answered"] for r in rows)
            == m["false_accepts"]
        )
        assert (
            sum(r[key]["answered"] and not r[key]["span_hit"] for r in rows) / len(rows)
            == m["unsupported_per_question"]
        )
