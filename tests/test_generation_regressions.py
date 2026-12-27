from types import SimpleNamespace
from langchain_core.documents import Document
from backend.services import structured_extraction as ex, summarizer as summary


def test_real_schema_prompt_and_cache_boundaries(monkeypatch, tmp_path):
    seen = []

    def model(prompt):
        seen.append(prompt.to_string())
        return SimpleNamespace(content="{}")

    monkeypatch.setattr(ex, "get_llm", lambda: model)
    monkeypatch.setattr(ex, "EXTRACTION_CACHE_DIR", str(tmp_path))
    assert ex._call_llm("x", "{bad}") == "{}"
    assert "{bad}" in seen[0] and ex._SCHEMA_HINT in seen[0]
    for question, text in [("a", "one"), ("a", "one"), ("b", "one"), ("b", "two")]:
        assert "error" not in ex.extract_structured_data(
            "d", [Document(page_content=text)], question=question
        )
    assert len(seen) == 4
    ex.extract_structured_data("multi_document_query", [Document(page_content="other")])
    assert len(seen) == 5 and len(list(tmp_path.iterdir())) == 3


def test_summary_final_failure(tmp_path, monkeypatch):
    monkeypatch.setattr(summary, "SUMMARY_CACHE_DIR", str(tmp_path))
    monkeypatch.setattr(summary, "get_llm", object)
    monkeypatch.setattr(summary, "_summarize_batch", lambda *_: "ok")
    monkeypatch.setattr(summary, "_final_summary", lambda *_: 1 / 0)
    assert "failed" in summary.summarize_document("a", "x", ["t"])
    assert not list(tmp_path.iterdir())
