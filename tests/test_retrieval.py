from langchain_core.documents import Document

import backend.services.retrieval as retrieval_module


def _dense_doc(chunk_id, text, page=1):
    return Document(page_content=text, metadata={"chunk_id": chunk_id, "page_number": page})


def test_hybrid_search_falls_back_to_rrf_when_reranker_fails(monkeypatch):
    dense_docs = [_dense_doc("c1", "alpha text"), _dense_doc("c2", "beta text")]
    monkeypatch.setattr(retrieval_module, "search_vector_db", lambda query, k: dense_docs)
    monkeypatch.setattr(retrieval_module, "search_bm25", lambda query, top_k: [])

    def _boom(*args, **kwargs):
        raise RuntimeError("reranker model failed to load")

    monkeypatch.setattr(retrieval_module, "rerank_candidates", _boom)

    documents, diagnostics = retrieval_module.hybrid_search_with_diagnostics("query", k=2)

    assert diagnostics["reranker_used"] is False
    assert "reranker_error" in diagnostics
    # Falls back to RRF ordering instead of crashing.
    assert len(documents) == 2
    assert {d.metadata["chunk_id"] for d in documents} == {"c1", "c2"}


def test_hybrid_search_returns_empty_when_nothing_retrieved(monkeypatch):
    monkeypatch.setattr(retrieval_module, "search_vector_db", lambda query, k: [])
    monkeypatch.setattr(retrieval_module, "search_bm25", lambda query, top_k: [])

    documents = retrieval_module.hybrid_search("query")
    assert documents == []


def test_hybrid_search_falls_back_to_dense_only_when_bm25_raises(monkeypatch):
    """bm25.search_bm25() is itself designed to never raise (see bm25.py's
    own try/except), but retrieval.py guards this call site too -- the
    same defense-in-depth pattern used for the reranker -- so even a
    violation of that contract degrades to dense-only results instead of
    crashing the whole query."""
    dense_docs = [_dense_doc("c1", "alpha text"), _dense_doc("c2", "beta text")]
    monkeypatch.setattr(retrieval_module, "search_vector_db", lambda query, k: dense_docs)

    def _bm25_boom(query, top_k):
        raise RuntimeError("simulated BM25 index corruption")

    monkeypatch.setattr(retrieval_module, "search_bm25", _bm25_boom)
    monkeypatch.setattr(retrieval_module, "rerank_candidates", lambda query, candidates, top_k: candidates[:top_k])

    documents, diagnostics = retrieval_module.hybrid_search_with_diagnostics("query", k=2)
    assert "bm25_error" in diagnostics
    assert diagnostics["bm25_results"] == []
    assert {d.metadata["chunk_id"] for d in documents} == {"c1", "c2"}


def test_hybrid_search_falls_back_to_bm25_only_when_dense_raises(monkeypatch):
    """Symmetric guard: a transient Chroma/embedding failure degrades to
    BM25-only results instead of crashing the whole query."""
    bm25_result = ({"chunk_id": "b1", "page_number": 2}, 3.0, "bm25 evidence text")

    def _dense_boom(query, k):
        raise RuntimeError("simulated Chroma connection failure")

    monkeypatch.setattr(retrieval_module, "search_vector_db", _dense_boom)
    monkeypatch.setattr(retrieval_module, "search_bm25", lambda query, top_k: [bm25_result])
    monkeypatch.setattr(retrieval_module, "rerank_candidates", lambda query, candidates, top_k: candidates[:top_k])

    documents, diagnostics = retrieval_module.hybrid_search_with_diagnostics("query", k=2)
    assert "dense_error" in diagnostics
    assert diagnostics["dense_results"] == []
    assert len(documents) == 1
    assert documents[0].metadata["chunk_id"] == "b1"


def test_hybrid_search_uses_reranker_when_available(monkeypatch):
    dense_docs = [_dense_doc("c1", "alpha text"), _dense_doc("c2", "beta text")]
    monkeypatch.setattr(retrieval_module, "search_vector_db", lambda query, k: dense_docs)
    monkeypatch.setattr(retrieval_module, "search_bm25", lambda query, top_k: [])

    def _fake_rerank(query, candidates, top_k):
        # Reverse order deterministically so we can prove this path ran.
        return list(reversed(candidates))[:top_k]

    monkeypatch.setattr(retrieval_module, "rerank_candidates", _fake_rerank)

    documents, diagnostics = retrieval_module.hybrid_search_with_diagnostics("query", k=2)
    assert diagnostics["reranker_used"] is True
    assert len(documents) == 2
