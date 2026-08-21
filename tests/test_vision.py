import backend.services.vision as vision_module


def test_vision_unavailable_without_api_key(monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    assert vision_module.vision_available() is False


def test_describe_document_images_skips_gracefully_without_api_key(monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    pages = [{"page_num": 1, "text": "...", "images": ["/tmp/does_not_matter.png"]}]
    doc_meta = {"document_id": "abc123", "document_name": "paper.pdf"}
    result = vision_module.describe_document_images(pages, doc_meta)
    assert result == []


def test_describe_document_images_never_raises_on_model_failure(monkeypatch, tmp_path):
    monkeypatch.setenv("OPENAI_API_KEY", "fake-key-for-test")
    monkeypatch.setattr(vision_module, "VISION_CACHE_DIR", str(tmp_path))

    class _FakeClient:
        class chat:
            class completions:
                @staticmethod
                def create(**kwargs):
                    raise RuntimeError("simulated vision API failure")

    class _FakeOpenAI:
        def __init__(self, *a, **kw):
            pass

        chat = _FakeClient.chat

    fake_module = type(vision_module)("openai")
    fake_module.OpenAI = _FakeOpenAI

    import sys
    monkeypatch.setitem(sys.modules, "openai", fake_module)

    img_path = tmp_path / "graph_p1_0.png"
    img_path.write_bytes(b"\x89PNG\r\n\x1a\nnotarealpngbutbytes")

    pages = [{"page_num": 1, "text": "...", "images": [str(img_path)]}]
    doc_meta = {"document_id": "doc999", "document_name": "paper.pdf"}

    # Must not raise, and must return [] (no fake description produced).
    result = vision_module.describe_document_images(pages, doc_meta)
    assert result == []


def test_describe_document_images_caches_by_document_id(monkeypatch, tmp_path):
    monkeypatch.setenv("OPENAI_API_KEY", "fake-key-for-test")
    monkeypatch.setattr(vision_module, "VISION_CACHE_DIR", str(tmp_path))

    calls = {"count": 0}

    def _fake_call(client, image_path):
        calls["count"] += 1
        return "A bar chart showing quarterly revenue growth."

    monkeypatch.setattr(vision_module, "_call_vision_model", _fake_call)

    class _FakeOpenAI:
        def __init__(self, *a, **kw):
            pass

    fake_module = type(vision_module)("openai")
    fake_module.OpenAI = _FakeOpenAI
    import sys
    monkeypatch.setitem(sys.modules, "openai", fake_module)

    img_path = tmp_path / "graph_p1_0.png"
    img_path.write_bytes(b"fake image bytes")
    pages = [{"page_num": 1, "text": "...", "images": [str(img_path)]}]
    doc_meta = {"document_id": "doc555", "document_name": "paper.pdf"}

    first = vision_module.describe_document_images(pages, doc_meta)
    assert len(first) == 1
    assert calls["count"] == 1

    # Second call for the same document/image should hit the cache, not
    # call the model again.
    second = vision_module.describe_document_images(pages, doc_meta)
    assert len(second) == 1
    assert calls["count"] == 1
