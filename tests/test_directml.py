"""No physical GPU or model artifact needed."""

import pytest
from backend.services import inference, reranker, telemetry


def test_optional_device_falls_back_once(monkeypatch):
    seen = []
    metrics = []
    cpu = object()

    def factory(k):
        seen.append(k)
        if k == "L2-int8":
            return cpu
        raise RuntimeError("no adapter")

    monkeypatch.setenv("RAG_RANKER", "L4-dml")
    monkeypatch.setattr(reranker, "_cached_model", None)
    monkeypatch.setattr(inference, "PairScorer", factory)
    token = telemetry.sink.set(lambda name, *args: metrics.append(name))
    try:
        assert reranker._get_model() is cpu
        assert reranker._get_model() is cpu
    finally:
        telemetry.sink.reset(token)
    assert metrics == ["directml_fallback"]
    assert seen == ["L4-dml", "L2-int8"]


def test_failed_cpu_artifact_is_not_silently_accepted(monkeypatch):
    def failed(k):
        raise ValueError(k)

    monkeypatch.setenv("RAG_RANKER", "L4-dml")
    monkeypatch.setattr(reranker, "_cached_model", None)
    monkeypatch.setattr(inference, "PairScorer", failed)
    with pytest.raises(ValueError, match="L2-int8"):
        reranker._get_model()
    assert reranker._cached_model is None
