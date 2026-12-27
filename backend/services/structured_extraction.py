"""Schema-validated structured extraction using the existing Groq LLM.

Extracts experiments, datasets, models, metrics, and key findings from
retrieved document evidence as JSON validated against a Pydantic schema.
Missing information is left missing (empty lists) — the model is
instructed never to invent fields, and output is schema-validated with
one corrective retry before failing safely.

Cache identity includes document, question, ordered evidence, model and schema.
"""

import hashlib
import json
import os
import re
from typing import List, Optional

from pydantic import BaseModel, Field, ValidationError
from langchain_core.prompts import ChatPromptTemplate

from .scope import scoped
from .config import GROQ_MODEL_NAME, EXTRACTION_CACHE_DIR, debug_log, is_debug
from .generator import get_llm, _build_context


class DocumentExtraction(BaseModel):
    """Schema for structured extraction results.

    Every field defaults to an empty list — the LLM is instructed to leave
    a category empty rather than guess, so an empty list means "not found
    in the retrieved evidence", not "not asked about".
    """

    experiments: List[str] = Field(default_factory=list, description="Named experiments or studies described.")
    datasets: List[str] = Field(default_factory=list, description="Named datasets used or referenced.")
    models: List[str] = Field(default_factory=list, description="Named models, architectures, or systems used.")
    metrics: List[str] = Field(default_factory=list, description="Named evaluation metrics with values, if stated.")
    key_findings: List[str] = Field(default_factory=list, description="Explicit key findings or conclusions.")


_SCHEMA_HINT = json.dumps(DocumentExtraction.model_json_schema())
_CODE_FENCE_RE = re.compile(r"^```(?:json)?\s*|\s*```$", re.IGNORECASE | re.MULTILINE)


def _strip_code_fences(text: str) -> str:
    return _CODE_FENCE_RE.sub("", text.strip()).strip()


def _cache_path(document_id: str) -> str:
    return os.path.join(scoped(EXTRACTION_CACHE_DIR), f"{document_id}.json")


def _load_cached(document_id: str) -> Optional[dict]:
    path = _cache_path(document_id)
    if not os.path.exists(path):
        return None
    try:
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return None


def _save_cached(document_id: str, data: dict) -> None:
    os.makedirs(scoped(EXTRACTION_CACHE_DIR), exist_ok=True)
    with open(_cache_path(document_id), "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)


def _call_llm(context_text: str, correction: str = "") -> str:
    llm = get_llm()
    system_prompt = (
        "You extract structured information from research document "
        "passages. Only include items EXPLICITLY supported by the "
        "passages below. Do not invent, guess, or infer items that are "
        "not clearly stated. If a category has no supported items, "
        "return an empty list for it — never fabricate an entry just to "
        "fill a field.\n\n"
        "Respond with ONLY a single JSON object matching this schema "
        "(no markdown code fences, no commentary, no extra keys):\n"
        "{schema}\n\n"
        "{correction}\n\n"
        "DOCUMENT PASSAGES:\n{context}"
    )
    prompt = ChatPromptTemplate.from_messages([
        ("system", system_prompt),
        ("human", "Extract the structured data now."),
    ])
    chain = prompt | llm
    return chain.invoke({"context": context_text, "schema": _SCHEMA_HINT, "correction": correction}).content.strip()


def extract_structured_data(
    document_id: str,
    retrieved_context: list,
    force_refresh: bool = False,
    question: str = "",
) -> dict:
    """Run schema-validated structured extraction over retrieved evidence.

    Returns a dict matching `DocumentExtraction`'s fields on success, or
    `{"error": "..."}` (optionally with `"details"` in DEBUG_MODE) if the
    model's output could not be validated even after one corrective retry.
    Never raises.
    """
    evidence = [(getattr(d, "metadata", {}), d.page_content) for d in retrieved_context or []]
    identity = [document_id, question, GROQ_MODEL_NAME, _SCHEMA_HINT,
                [(m.get("chunk_id"), m.get("document_id"), text) for m, text in evidence]]
    key = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
    cacheable = document_id != "multi_document_query" and len({
        m.get("document_id") for m, _ in evidence}) <= 1
    if cacheable and not force_refresh:
        cached = _load_cached(key)
        if cached and "error" not in cached:
            debug_log("EXTRACT", f"Cache hit for document {document_id[:8]}.")
            return cached

    context_text = _build_context(retrieved_context)
    if not context_text:
        return {"error": "No document context available for extraction."}

    try:
        raw = _call_llm(context_text)
        data = DocumentExtraction.model_validate_json(_strip_code_fences(raw))
    except ValidationError as e:
        debug_log("EXTRACT", f"First attempt failed schema validation: {e}. Retrying with correction.")
        try:
            correction = f"Your previous response was invalid: {e}. Return corrected, valid JSON only."
            raw2 = _call_llm(context_text, correction=correction)
            data = DocumentExtraction.model_validate_json(_strip_code_fences(raw2))
        except Exception as e2:
            debug_log("EXTRACT", f"Retry also failed: {e2}.")
            result = {"error": "Structured extraction failed schema validation."}
            if is_debug():
                result["details"] = str(e2)
            return result
    except Exception as e:
        debug_log("EXTRACT", f"LLM call failed: {e}.")
        result = {"error": "Structured extraction failed."}
        if is_debug():
            result["details"] = str(e)
        return result

    result = data.model_dump()
    if cacheable:
        try:
            _save_cached(key, result)
        except OSError:
            debug_log("EXTRACT", "Cache unavailable")
    return result
