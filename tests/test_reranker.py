import backend.services.reranker as reranker_module


class _FakeCrossEncoder:
    """Deterministic stand-in for sentence_transformers.CrossEncoder so
    tests don't need to download the real model or use torch."""

    def __init__(self, pairs_to_scores):
        self._pairs_to_scores = pairs_to_scores

    def predict(self, pairs):
        return [self._pairs_to_scores.get(text, 0.0) for _, text in pairs]


def test_rerank_candidates_reorders_by_score(monkeypatch):
    fake_scores = {"low relevance text": 0.1, "high relevance text": 0.9, "mid relevance text": 0.5}
    monkeypatch.setattr(reranker_module, "_cached_model", _FakeCrossEncoder(fake_scores))
    monkeypatch.setattr(reranker_module, "_get_model", lambda: reranker_module._cached_model)

    candidates = [
        ({"chunk_id": "a"}, 0.01, "low relevance text"),
        ({"chunk_id": "b"}, 0.02, "high relevance text"),
        ({"chunk_id": "c"}, 0.03, "mid relevance text"),
    ]
    result = reranker_module.rerank_candidates("query", candidates, top_k=3)
    ordered_ids = [meta["chunk_id"] for meta, _, _ in result]
    assert ordered_ids == ["b", "c", "a"]


def test_rerank_candidates_respects_top_k(monkeypatch):
    fake_scores = {"t1": 0.1, "t2": 0.2, "t3": 0.3}
    monkeypatch.setattr(reranker_module, "_cached_model", _FakeCrossEncoder(fake_scores))
    monkeypatch.setattr(reranker_module, "_get_model", lambda: reranker_module._cached_model)

    candidates = [({"chunk_id": k}, 0.0, k) for k in ["t1", "t2", "t3"]]
    result = reranker_module.rerank_candidates("q", candidates, top_k=2)
    assert len(result) == 2


def test_rerank_candidates_empty_input_returns_empty():
    assert reranker_module.rerank_candidates("q", [], top_k=5) == []
