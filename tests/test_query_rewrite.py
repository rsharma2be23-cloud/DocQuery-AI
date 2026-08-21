from backend.services.query_rewrite import rewrite_query


def test_rewrite_query_returns_original_when_no_history():
    result = rewrite_query("What are its limitations?", None)
    assert result == "What are its limitations?"

    result = rewrite_query("What are its limitations?", [])
    assert result == "What are its limitations?"


def test_rewrite_query_falls_back_to_original_on_llm_failure(monkeypatch):
    import backend.services.generator as generator_module

    def _broken_llm():
        raise RuntimeError("GROQ_API_KEY is not set in the .env file")

    monkeypatch.setattr(generator_module, "get_llm", _broken_llm)

    history = [
        {"role": "user", "content": "What methodology does the paper use?"},
        {"role": "assistant", "content": "It uses a transformer-based approach."},
    ]
    result = rewrite_query("What are its limitations?", history)
    # Must never raise — falls back to the original query.
    assert result == "What are its limitations?"


def test_rewrite_query_uses_llm_when_history_present(monkeypatch):
    import backend.services.generator as generator_module

    class _FakeResponse:
        content = "What are the limitations of the transformer-based approach described in the paper?"

    class _FakeChain:
        def invoke(self, _inputs):
            return _FakeResponse()

    class _FakePrompt:
        def __or__(self, _llm):
            return _FakeChain()

    monkeypatch.setattr(generator_module, "get_llm", lambda: object())

    import backend.services.query_rewrite as qr_module
    from langchain_core.prompts import ChatPromptTemplate

    monkeypatch.setattr(
        ChatPromptTemplate,
        "from_messages",
        classmethod(lambda cls, messages: _FakePrompt()),
    )

    history = [
        {"role": "user", "content": "What methodology does the paper use?"},
        {"role": "assistant", "content": "It uses a transformer-based approach."},
    ]
    result = qr_module.rewrite_query("What are its limitations?", history)
    assert "limitations" in result.lower()
    assert result != "What are its limitations?"
