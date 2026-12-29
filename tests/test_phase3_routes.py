import pytest
from langchain_core.documents import Document
from backend.services import adaptive, learned, retrieval
from backend.services.search_options import SearchOptions


def hits(start=0):
    return [({"chunk_id": str(i)}, 0.3, str(i)) for i in range(start, start + 15)]


def test_guarded_routes(monkeypatch):
    dense = hits()
    assert adaptive.decide("rule", "text", dense, dense) == ("hybrid", 0)
    assert adaptive.decide("rule", "text", dense, hits(4)) == ("select", 10)
    assert adaptive.decide("rule", "text", dense, hits(20)) == ("correct", 30)
    assert adaptive.decide("rule", "before and after", dense, dense) == ("full", 20)
    monkeypatch.setattr(learned, "choose", lambda x: "sparse")
    assert adaptive.decide("learned", "text", dense, hits(4)) == ("select", 10)
    assert adaptive.decide("learned", "text", dense, dense[:4]) == ("full", 20)
    assert adaptive.decide("learned", "text", dense, dense) == ("sparse", 0)
    dense[0] = (dense[0][0], 0, "0")
    assert adaptive.decide("rule", "text", dense, hits(1)) == ("dense", 0)


@pytest.mark.parametrize("missing", [True, False])
def test_pipeline_budget_and_fallback(monkeypatch, missing):
    dense = [Document(metadata=m, page_content=t) for m, _, t in hits()]
    monkeypatch.setattr(retrieval, "search_vector_db", lambda q, k: dense)
    calls = []

    def sparse(q, top_k):
        calls.append(top_k)
        return hits(4 if missing else 20)

    def absent(x):
        raise FileNotFoundError

    monkeypatch.setattr(retrieval, "search_bm25", sparse)
    monkeypatch.setattr(learned, "choose", absent)

    def score(q, candidates, top_k):
        calls.append(len(candidates))
        return candidates[:top_k]

    monkeypatch.setattr(retrieval, "rerank_candidates", score)
    docs, info = retrieval.hybrid_search_with_diagnostics(
        "text", 10, options=SearchOptions(policy="learned")
    )
    assert len(docs) == 10
    assert info["route"] == ("fallback" if missing else "correct")
    assert calls == ([15, 19] if missing else [15, 30, 30])
    assert bool(retrieval.retrieval_warning(info)) == missing


def test_version_guard(tmp_path):
    path = tmp_path / "policy.json"
    path.write_text('{"schema":"wrong"}')
    with pytest.raises(ValueError):
        learned._load(path, 0)
    with pytest.raises(ValueError):
        SearchOptions(policy="unknown")
    assert SearchOptions().policy == ""
