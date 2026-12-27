from langchain_core.documents import Document

from backend.services import cache, reranker, retrieval, semantic_cache
from backend.services.scope import generation


def test_cache_is_bounded_and_expiring(monkeypatch):
    clock = iter([1, 2, 3, 12])
    monkeypatch.setattr(cache, "monotonic", lambda: next(clock))
    value = cache.Cache(capacity=1, max_bytes=10, ttl=3)
    value.put("old", "x", 1)
    value.put("new", "y", 1)
    assert value.get("new") == "y"
    assert value.get("new") is None
    assert value.stats() == {"hits": 1, "misses": 1, "entries": 0, "estimated_bytes": 0}


def test_exact_cache_keeps_generation_isolation(tmp_path, monkeypatch):
    monkeypatch.setenv("RAG_CACHE", "on")
    calls = []

    def run(query, k, **kwargs):
        calls.append(query)
        return [Document(page_content="original")], {}

    monkeypatch.setattr(retrieval, "_run_pipeline", run)
    with generation(tmp_path / "A"):
        first, _ = retrieval.hybrid_search_with_diagnostics("question")
        first[0].page_content = "mutated"
        again, info = retrieval.hybrid_search_with_diagnostics("question")
        assert again[0].page_content == "original"
        assert info["cache"] == "exact"
    with generation(tmp_path / "B"):
        retrieval.hybrid_search_with_diagnostics("question")
    assert calls == ["question", "question"]


def test_semantic_guard_rejects_number_entity_and_negation_changes():
    original = semantic_cache.signature("Does BRCA1 increase survival by 10%?")
    assert original != semantic_cache.signature("Does BRCA2 increase survival by 10%?")
    assert original != semantic_cache.signature("Does BRCA1 increase survival by 12%?")
    assert original != semantic_cache.signature(
        "Does BRCA1 not increase survival by 10%?"
    )


def test_pair_cache_reuses_scores_across_result_depths(tmp_path, monkeypatch):
    calls = []

    class Model:
        def predict(self, pairs):
            calls.extend(pairs)
            return [float(len(text)) for _, text in pairs]

    model = Model()
    monkeypatch.setenv("RAG_CACHE", "on")
    monkeypatch.setattr(reranker, "_get_model", lambda: model)
    candidates = [
        ({"chunk_id": "a"}, 0.1, "short"),
        ({"chunk_id": "b"}, 0.05, "longer"),
    ]
    with generation(tmp_path):
        short = reranker.rerank_candidates("query", candidates, top_k=1)
        full = reranker.rerank_candidates("query", candidates, top_k=2)
    assert short == full[:1]
    assert calls == [("query", "short"), ("query", "longer")]
