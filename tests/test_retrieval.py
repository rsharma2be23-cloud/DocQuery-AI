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
