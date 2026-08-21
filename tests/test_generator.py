from langchain_core.documents import Document

from backend.services.generator import (
    _build_context,
    _build_grouped_context,
    _build_sources,
    _build_history,
)


def _doc(text, **meta):
    return Document(page_content=text, metadata=meta)


def test_build_context_deduplicates_and_numbers_passages():
    docs = [_doc("same passage"), _doc("same passage"), _doc("different passage")]
    context = _build_context(docs)
    assert context.count("PASSAGE") == 2
    assert "same passage" in context
    assert "different passage" in context


def test_build_context_empty_returns_empty_string():
    assert _build_context([]) == ""
    assert _build_context(None) == ""


def test_build_sources_prefers_document_name_and_page():
    docs = [
        _doc("t1", document_name="paper.pdf", page_number=3, document_id="abc123"),
        _doc("t2", document_id="def456"),
    ]
    sources = _build_sources(docs)
    assert "paper.pdf, Page 3" in sources
    assert any(s.startswith("Document ") for s in sources)


def test_build_sources_includes_figure_label():
    docs = [_doc("t1", document_name="paper.pdf", page_number=8, image_id="graph_p8_0")]
    sources = _build_sources(docs)
    assert any("Figure" in s and "graph_p8_0" in s and "Page 8" in s for s in sources)


def test_build_sources_deduplicates():
    docs = [
        _doc("t1", document_name="paper.pdf", page_number=3),
        _doc("t2", document_name="paper.pdf", page_number=3),
    ]
    sources = _build_sources(docs)
    assert sources == ["paper.pdf, Page 3"]


def test_build_grouped_context_groups_by_document():
    docs = [
        _doc("finding A", document_name="doc1.pdf", page_number=1),
        _doc("finding B", document_name="doc2.pdf", page_number=5),
    ]
    grouped_text, doc_names = _build_grouped_context(docs)
    assert doc_names == ["doc1.pdf", "doc2.pdf"]
    assert "=== DOCUMENT: doc1.pdf ===" in grouped_text
    assert "=== DOCUMENT: doc2.pdf ===" in grouped_text
    assert "finding A" in grouped_text and "finding B" in grouped_text


def test_build_history_formats_last_six_turns():
    history = [{"role": "user", "content": f"msg{i}"} for i in range(10)]
    text = _build_history(history)
    assert "msg9" in text
    assert "msg3" not in text  # only last 6 (msg4..msg9) kept


def test_build_history_empty():
    assert _build_history(None) == "No previous conversation."
    assert _build_history([]) == "No previous conversation."


def test_answer_document_question_handles_missing_groq_key_gracefully(monkeypatch):
    import backend.services.generator as generator_module

    def _no_key():
        raise ValueError("GROQ_API_KEY is not set in the .env file")

    monkeypatch.setattr(generator_module, "get_llm", _no_key)

    docs = [_doc("some evidence", document_name="paper.pdf", page_number=1)]
    result = generator_module.answer_document_question("Any question?", docs)
    assert "GROQ_API_KEY" in result
    assert "Traceback" not in result  # never a raw exception surfacing to the UI


def test_answer_document_question_handles_generic_llm_failure_gracefully(monkeypatch):
    import backend.services.generator as generator_module

    def _boom():
        raise RuntimeError("simulated network timeout")

    monkeypatch.setattr(generator_module, "get_llm", _boom)

    docs = [_doc("some evidence", document_name="paper.pdf", page_number=1)]
    result = generator_module.answer_document_question("Any question?", docs)
    assert "could not generate an answer" in result
    assert "Traceback" not in result
