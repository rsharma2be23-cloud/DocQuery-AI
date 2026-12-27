import backend.services.summarizer as summarizer_module


def test_summarize_document_empty_chunks_returns_message(tmp_path, monkeypatch):
    monkeypatch.setattr(summarizer_module, "SUMMARY_CACHE_DIR", str(tmp_path))
    result = summarizer_module.summarize_document("doc1", "paper.pdf", [])
    assert "does not contain enough" in result


def test_summarize_document_handles_missing_groq_key_gracefully(tmp_path, monkeypatch):
    monkeypatch.setattr(summarizer_module, "SUMMARY_CACHE_DIR", str(tmp_path))
    monkeypatch.setattr(summarizer_module, "_cache_path", lambda doc_id: str(tmp_path / f"{doc_id}.json"))

    def _no_key():
        raise ValueError("GROQ_API_KEY is not set in the .env file")

    monkeypatch.setattr(summarizer_module, "get_llm", _no_key)

    result = summarizer_module.summarize_document("doc_nokey", "paper.pdf", ["chunk a"])
    assert "GROQ_API_KEY" in result
    assert "Traceback" not in result


def test_summarize_document_batches_and_combines(tmp_path, monkeypatch):
    monkeypatch.setattr(summarizer_module, "SUMMARY_CACHE_DIR", str(tmp_path))
    monkeypatch.setattr(summarizer_module, "_cache_path", lambda doc_id: str(tmp_path / f"{doc_id}.json"))
    monkeypatch.setattr(summarizer_module, "get_llm", lambda: object())

    batch_calls = []

    def _fake_batch(llm, batch_text):
        batch_calls.append(batch_text)
        return f"partial summary of: {batch_text[:10]}"

    def _fake_final(llm, document_name, partials):
        return "## Overview\n" + "\n".join(partials)

    monkeypatch.setattr(summarizer_module, "_summarize_batch", _fake_batch)
    monkeypatch.setattr(summarizer_module, "_final_summary", _fake_final)

    # 20 chunks with BATCH_SIZE=8 -> 3 batches (8, 8, 4).
    chunks = [f"chunk {i}" for i in range(20)]
    result = summarizer_module.summarize_document("doc2", "paper.pdf", chunks)

    assert len(batch_calls) == 3
    assert "## Overview" in result


def test_summarize_document_skips_failed_batches(tmp_path, monkeypatch):
    monkeypatch.setattr(summarizer_module, "SUMMARY_CACHE_DIR", str(tmp_path))
    monkeypatch.setattr(summarizer_module, "_cache_path", lambda doc_id: str(tmp_path / f"{doc_id}.json"))
    monkeypatch.setattr(summarizer_module, "get_llm", lambda: object())

    call_count = {"n": 0}

    def _flaky_batch(llm, batch_text):
        call_count["n"] += 1
        if call_count["n"] == 1:
            raise RuntimeError("simulated LLM failure")
        return "ok partial"

    monkeypatch.setattr(summarizer_module, "_summarize_batch", _flaky_batch)
    monkeypatch.setattr(summarizer_module, "_final_summary", lambda llm, name, partials: "FINAL:" + ",".join(partials))

    chunks = [f"chunk {i}" for i in range(16)]  # 2 batches, first one fails
    result = summarizer_module.summarize_document("doc3", "paper.pdf", chunks)
    assert result.startswith("Partial summary")
    assert result.endswith("FINAL:ok partial")
    assert not list(tmp_path.glob("*.json"))


def test_summarize_document_uses_cache_on_second_call(tmp_path, monkeypatch):
    monkeypatch.setattr(summarizer_module, "SUMMARY_CACHE_DIR", str(tmp_path))
    monkeypatch.setattr(summarizer_module, "_cache_path", lambda doc_id: str(tmp_path / f"{doc_id}.json"))
    monkeypatch.setattr(summarizer_module, "get_llm", lambda: object())

    calls = {"n": 0}

    def _fake_batch(llm, batch_text):
        calls["n"] += 1
        return "partial"

    monkeypatch.setattr(summarizer_module, "_summarize_batch", _fake_batch)
    monkeypatch.setattr(summarizer_module, "_final_summary", lambda llm, name, partials: "FINAL SUMMARY")

    chunks = ["chunk a", "chunk b"]
    first = summarizer_module.summarize_document("doc4", "paper.pdf", chunks)
    assert calls["n"] == 1
    assert first == "FINAL SUMMARY"

    second = summarizer_module.summarize_document("doc4", "paper.pdf", chunks)
    assert second == "FINAL SUMMARY"
    assert calls["n"] == 1  # not recomputed — cache hit


def test_summarize_document_returns_controlled_error_when_all_batches_fail(tmp_path, monkeypatch):
    """If every batch call fails (e.g. Groq is unreachable), summarization
    must return a controlled, honest message -- never crash, never
    fabricate a summary from nothing."""
    monkeypatch.setattr(summarizer_module, "SUMMARY_CACHE_DIR", str(tmp_path))
    monkeypatch.setattr(summarizer_module, "_cache_path", lambda doc_id: str(tmp_path / f"{doc_id}.json"))
    monkeypatch.setattr(summarizer_module, "get_llm", lambda: object())

    def _always_fails(llm, batch_text):
        raise RuntimeError("simulated Groq outage")

    monkeypatch.setattr(summarizer_module, "_summarize_batch", _always_fails)

    final_calls = {"n": 0}
    monkeypatch.setattr(
        summarizer_module,
        "_final_summary",
        lambda llm, name, partials: final_calls.__setitem__("n", final_calls["n"] + 1) or "should not be reached",
    )

    chunks = ["chunk a", "chunk b"]
    result = summarizer_module.summarize_document("doc_outage", "paper.pdf", chunks)

    assert "does not contain enough information" in result
    assert final_calls["n"] == 0  # never fabricates a final summary from zero partials
    # Nothing is cached on failure -- a retry later should try again, not
    # replay the same failure message forever.
    assert not (tmp_path / "doc_outage.json").exists()


def test_summarize_document_force_refresh_bypasses_cache(tmp_path, monkeypatch):
    monkeypatch.setattr(summarizer_module, "SUMMARY_CACHE_DIR", str(tmp_path))
    monkeypatch.setattr(summarizer_module, "_cache_path", lambda doc_id: str(tmp_path / f"{doc_id}.json"))
    monkeypatch.setattr(summarizer_module, "get_llm", lambda: object())
    monkeypatch.setattr(summarizer_module, "_summarize_batch", lambda llm, t: "partial")

    calls = {"n": 0}

    def _fake_final(llm, name, partials):
        calls["n"] += 1
        return f"FINAL {calls['n']}"

    monkeypatch.setattr(summarizer_module, "_final_summary", _fake_final)

    chunks = ["chunk a"]
    first = summarizer_module.summarize_document("doc5", "paper.pdf", chunks)
    second = summarizer_module.summarize_document("doc5", "paper.pdf", chunks, force_refresh=True)
    assert first == "FINAL 1"
    assert second == "FINAL 2"
