import json
from xml.etree import ElementTree
from langchain_core.documents import Document
from backend.services import sufficiency as s, retrieval
from evaluation.phase3 import REPORT, read
from evaluation.phase3.calibration import partition


def test_partition_transitive():
    rows = [{"gold": keys} for keys in (["a"], ["b"], ["a", "b"], ["b", "c"])]
    assert len(set(partition({"validation": rows}).values())) == 1


def test_three_actions_and_fallback(tmp_path):
    path = tmp_path / "model.json"
    doc = Document(
        page_content="Alpha dose", metadata=dict(document_id="a", chunk_id="c")
    )
    info = dict(dense_results=[], bm25_results=[])
    assert s.assess("dose", [doc], info, path=path)["action"] == "qualify"
    assert s.assess("dose", [doc], info, ["b"], path)["action"] == "abstain"
    for p, action in [(0.1, "abstain"), (0.4, "qualify"), (0.9, "answer")]:
        path.write_text(
            json.dumps(
                dict(
                    schema=s.SCHEMA,
                    fields=s.FIELDS,
                    model=dict(type="rule"),
                    calibration=dict(type="isotonic", x=[0, 1], y=[p, p]),
                    thresholds=[0.26, 0.71],
                )
            )
        )
        assert s.assess("dose", [doc], info, path=path)["action"] == action


def test_gate_is_scoped(monkeypatch):
    doc = Document(
        page_content="dose",
        metadata=dict(document_id="a", document_name="A", chunk_id="c"),
    )

    def fake(q, k, options):
        assert options.policy == "rule"
        return [doc], {}

    monkeypatch.setenv("RAG_EVIDENCE_POLICY", "calibrated")
    monkeypatch.setattr(retrieval, "hybrid_search_with_diagnostics", fake)
    docs, info = retrieval.evidence_search("dose", {"b": "B"})
    assert not docs and info["sufficiency"]["action"] == "abstain"


def test_model_choice_and_plots():
    report = read(REPORT / "calibration.json")
    assert report["selected"] == min(
        report["comparison"],
        key=lambda k: report["comparison"][k]["selection"]["brier"],
    )
    for split in ("held", "external"):
        ElementTree.parse(REPORT / f"reliability-{split}.svg")
        r = report[split]["challenge"]
        assert abs(r["abstain"] + r["coverage"] + r["qualify"] - 1) < 1e-9
