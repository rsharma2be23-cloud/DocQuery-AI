"""Provider transport doubles. No hosted requests."""

from types import SimpleNamespace as Object

import groq
import httpx
import pytest
from langchain_core.documents import Document

from backend.answers import Provider
from backend.workspaces import ServiceError


class Stream:
    def __init__(self, values):
        self.values = values

    def __enter__(self):
        return iter(self.values)

    def __exit__(self, *args):
        return False


class ProviderClient:
    def __init__(self, create):
        self.chat = Object(completions=Object(create=create))

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False


def chunk(text):
    return Object(choices=[Object(delta=Object(content=text))])


@pytest.fixture
def passage():
    return Document(
        page_content="Atlas reported 92 percent accuracy.",
        metadata=dict(
            document_id="same",
            document_name="Report.pdf",
            page_number=1,
            evidence_id="a",
        ),
    )


def test_native_stream_verification_and_quota(monkeypatch, passage):
    monkeypatch.setenv("GROQ_API_KEY", "local-test-placeholder")
    monkeypatch.setenv("DOCQUERY_GROQ_CALLS", "4")
    modes = iter(["valid", "fabricated", "quota"])

    def fake(**kwargs):
        assert kwargs["max_retries"] == 0

        def create(**kwargs):
            assert kwargs["stream"] is True
            mode = next(modes)
            if mode == "quota":
                response = httpx.Response(
                    429, request=httpx.Request("POST", "https://example.invalid")
                )
                raise groq.RateLimitError("quota", response=response, body=None)
            return Stream(
                [
                    chunk("Atlas reported "),
                    chunk(
                        "92 percent accuracy. [E1]"
                        if mode == "valid"
                        else "99 percent accuracy. [E1]"
                    ),
                ]
            )

        return ProviderClient(create)

    monkeypatch.setattr(groq, "Groq", fake)
    provider = Provider(True)

    def run():
        return provider.answer(
            "Atlas reported what accuracy?", [passage], {"same": "Report.pdf"}
        )

    claims, _ = run()
    assert len(claims) == 1 and claims[0].evidence_id == "a"
    for code in ("provider_verification_failed", "provider_quota", "provider_cooldown"):
        with pytest.raises(ServiceError, match=code):
            run()
    assert provider.calls == 3
