"""No GPU needed to verify dispatch or the initialization fallback."""

from backend.services import inference, reranker, telemetry


def test_optional_cuda_failure_uses_cpu(monkeypatch):
    calls = []
    events = []

    def scorer(backend):
        calls.append(backend)
        if backend == "L4-cuda":
            raise RuntimeError("unavailable")
        return backend

    monkeypatch.setattr(reranker, "_cached_model", None)
    monkeypatch.setattr(inference, "PairScorer", scorer)
    monkeypatch.setattr(telemetry, "observe", lambda key, items: events.append(key))
    monkeypatch.setenv("RAG_RANKER", "L4-cuda")
    assert reranker._get_model() == "L2-int8"
    assert reranker._get_model() == "L2-int8"
    assert calls == ["L4-cuda", "L2-int8"]
    assert events == ["cuda_fallback"]
