import json

import backend.services.structured_extraction as extraction_module
from langchain_core.documents import Document


VALID_JSON = json.dumps({
    "experiments": ["Experiment 1: baseline vs proposed method"],
    "datasets": ["ImageNet"],
    "models": ["ResNet-50"],
    "metrics": ["Top-1 accuracy: 76.3%"],
    "key_findings": ["The proposed method outperforms the baseline."],
})

INVALID_JSON = "not valid json at all {{{"


def _docs():
    return [Document(page_content="some evidence text", metadata={"document_id": "doc1"})]


def test_extract_structured_data_valid_on_first_try(tmp_path, monkeypatch):
    monkeypatch.setattr(extraction_module, "EXTRACTION_CACHE_DIR", str(tmp_path))
    monkeypatch.setattr(extraction_module, "_cache_path", lambda doc_id: str(tmp_path / f"{doc_id}.json"))
    monkeypatch.setattr(extraction_module, "_call_llm", lambda context, correction="": VALID_JSON)

    result = extraction_module.extract_structured_data("doc1", _docs())
    assert result["datasets"] == ["ImageNet"]
    assert result["models"] == ["ResNet-50"]
    assert "error" not in result


def test_extract_structured_data_retries_then_succeeds(tmp_path, monkeypatch):
    monkeypatch.setattr(extraction_module, "EXTRACTION_CACHE_DIR", str(tmp_path))
    monkeypatch.setattr(extraction_module, "_cache_path", lambda doc_id: str(tmp_path / f"{doc_id}.json"))

    calls = {"n": 0}

    def _fake_call(context, correction=""):
        calls["n"] += 1
        return INVALID_JSON if calls["n"] == 1 else VALID_JSON

    monkeypatch.setattr(extraction_module, "_call_llm", _fake_call)

    result = extraction_module.extract_structured_data("doc2", _docs())
    assert calls["n"] == 2
    assert result["datasets"] == ["ImageNet"]


def test_extract_structured_data_fails_safely_after_two_bad_attempts(tmp_path, monkeypatch):
    monkeypatch.setattr(extraction_module, "EXTRACTION_CACHE_DIR", str(tmp_path))
    monkeypatch.setattr(extraction_module, "_cache_path", lambda doc_id: str(tmp_path / f"{doc_id}.json"))
    monkeypatch.setattr(extraction_module, "_call_llm", lambda context, correction="": INVALID_JSON)

    result = extraction_module.extract_structured_data("doc3", _docs())
    assert "error" in result


def test_extract_structured_data_strips_code_fences(tmp_path, monkeypatch):
    monkeypatch.setattr(extraction_module, "EXTRACTION_CACHE_DIR", str(tmp_path))
    monkeypatch.setattr(extraction_module, "_cache_path", lambda doc_id: str(tmp_path / f"{doc_id}.json"))
    fenced = f"```json\n{VALID_JSON}\n```"
    monkeypatch.setattr(extraction_module, "_call_llm", lambda context, correction="": fenced)

    result = extraction_module.extract_structured_data("doc4", _docs())
    assert result["datasets"] == ["ImageNet"]


def test_extract_structured_data_handles_missing_groq_key_gracefully(tmp_path, monkeypatch):
    monkeypatch.setattr(extraction_module, "EXTRACTION_CACHE_DIR", str(tmp_path))
    monkeypatch.setattr(extraction_module, "_cache_path", lambda doc_id: str(tmp_path / f"{doc_id}.json"))

    def _no_key(context, correction=""):
        raise ValueError("GROQ_API_KEY is not set in the .env file")

    monkeypatch.setattr(extraction_module, "_call_llm", _no_key)

    result = extraction_module.extract_structured_data("doc_nokey", _docs())
    assert "error" in result
    assert "Traceback" not in result["error"]


def test_extract_structured_data_empty_context_returns_error(tmp_path, monkeypatch):
    monkeypatch.setattr(extraction_module, "EXTRACTION_CACHE_DIR", str(tmp_path))
    monkeypatch.setattr(extraction_module, "_cache_path", lambda doc_id: str(tmp_path / f"{doc_id}.json"))
    result = extraction_module.extract_structured_data("doc5", [])
    assert "error" in result


def test_extract_structured_data_missing_fields_default_to_empty_list(tmp_path, monkeypatch):
    monkeypatch.setattr(extraction_module, "EXTRACTION_CACHE_DIR", str(tmp_path))
    monkeypatch.setattr(extraction_module, "_cache_path", lambda doc_id: str(tmp_path / f"{doc_id}.json"))
    partial_json = json.dumps({"experiments": [], "key_findings": ["Only this was found."]})
    monkeypatch.setattr(extraction_module, "_call_llm", lambda context, correction="": partial_json)

    result = extraction_module.extract_structured_data("doc6", _docs())
    assert result["datasets"] == []  # missing stays missing, not hallucinated
    assert result["key_findings"] == ["Only this was found."]


def test_extract_structured_data_uses_cache_on_second_call(tmp_path, monkeypatch):
    monkeypatch.setattr(extraction_module, "EXTRACTION_CACHE_DIR", str(tmp_path))
    monkeypatch.setattr(extraction_module, "_cache_path", lambda doc_id: str(tmp_path / f"{doc_id}.json"))
    calls = {"n": 0}

    def _fake_call(context, correction=""):
        calls["n"] += 1
        return VALID_JSON

    monkeypatch.setattr(extraction_module, "_call_llm", _fake_call)

    extraction_module.extract_structured_data("doc7", _docs())
    extraction_module.extract_structured_data("doc7", _docs())
    assert calls["n"] == 1  # second call hit the cache
