from langchain_core.documents import Document
from backend.services import corrective as c, evidence


def doc(key, text):
    return Document(
        page_content=text,
        metadata=dict(
            document_id=key, document_name=key, page_number=1, evidence_id=key
        ),
    )


def test_steps_retain_prior_fact(monkeypatch):
    docs = [
        doc("a", "The Atlas satellite is named Vega."),
        doc("b", "Vega was launched from Chile."),
    ]
    monkeypatch.setattr(
        c.retrieval, "hybrid_search_with_diagnostics", lambda q, **kw: (docs[1:], {})
    )
    claims, trace = c.correct(
        "What is the Atlas satellite named?; Where was {previous} launched from?",
        docs[:1],
        {"a": "a", "b": "b"},
    )
    assert {v.evidence_id for v in claims} == {"a", "b"}
    assert trace["steps"][1]["depends_on"] == [1]
    assert len(trace["searches"]) == 1


def test_compression_keeps_distinct_values_and_respects_budget():
    a = evidence.Claim("a", "a", "a", 1, "Atlas recorded 10 mg.")
    b = evidence.Claim("b", "b", "b", 2, "Atlas recorded 12 mg.")
    assert c.compress([[a, a], [b]]) == [a, b]
    assert not c.compress([[a], [b]], budget=2)


def test_comparison_needs_both_documents(monkeypatch):
    a = doc("a", "Atlas latency was 20 ms.")
    b = doc("b", "Atlas latency was 30 ms.")
    monkeypatch.setattr(c.retrieval, "search_vector_db", lambda *args, **kwargs: [b])
    claims, trace = c.correct(
        "Compare Atlas latency", [a], {"a": "a", "b": "b"}, ("a", "b"), compare=True
    )
    assert not claims  # Identically framed metrics disagree across sources.
    assert trace["searches"][0]["document"] == "b"


def test_deadline_and_scope(monkeypatch):
    from time import sleep, monotonic

    def slow(*args, **kwargs):
        sleep(0.25)
        return [doc("outside", "Atlas launched from Chile.")], {}

    monkeypatch.setattr(c, "DEADLINE_SECONDS", 0.03)
    monkeypatch.setattr(c.retrieval, "hybrid_search_with_diagnostics", slow)
    start = monotonic()
    claims, trace = c.correct("Atlas launch location?", [], {"a": "a"})
    assert not claims and trace["stop"] == "deadline" and monotonic() - start < 0.2
