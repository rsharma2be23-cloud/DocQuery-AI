"""Hierarchical document summarization using the existing Groq LLM.

chunks -> chunk-group summaries -> final aggregated structured summary.
Deliberately reuses `generator.get_llm()` rather than adding a separate
heavyweight summarization model (e.g. BART) per the project's stated
constraint.

Summaries are cached under `data/summaries/<document_id>.json`, keyed by
the SHA-256 document id, so re-processing the same PDF bytes reuses the
existing summary instead of recomputing it.
"""

import json
import os
from typing import List

from langchain_core.prompts import ChatPromptTemplate

from .scope import scoped
from .config import SUMMARY_CACHE_DIR, debug_log
from .generator import get_llm

BATCH_SIZE = 8  # chunks per intermediate summary call


def _cache_path(document_id: str) -> str:
    return os.path.join(scoped(SUMMARY_CACHE_DIR), f"{document_id}.json")


def _load_cached_summary(document_id: str) -> str | None:
    path = _cache_path(document_id)
    if not os.path.exists(path):
        return None
    try:
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        return data.get("summary")
    except Exception:
        return None


def _save_cached_summary(document_id: str, document_name: str, summary: str) -> None:
    os.makedirs(scoped(SUMMARY_CACHE_DIR), exist_ok=True)
    with open(_cache_path(document_id), "w", encoding="utf-8") as f:
        json.dump(
            {"document_id": document_id, "document_name": document_name, "summary": summary},
            f,
            ensure_ascii=False,
            indent=2,
        )


def _summarize_batch(llm, batch_text: str) -> str:
    prompt = ChatPromptTemplate.from_messages([
        (
            "system",
            "Summarize the following excerpt from a document in 3-5 sentences. "
            "Preserve specific facts, numbers, names, and technical terms. "
            "Do not add information that is not present in the excerpt. "
            "Do not comment on the summarization task itself.",
        ),
        ("human", "{text}"),
    ])
    chain = prompt | llm
    return chain.invoke({"text": batch_text}).content.strip()


def _final_summary(llm, document_name: str, partial_summaries: List[str]) -> str:
    combined = "\n\n".join(f"- {s}" for s in partial_summaries)
    prompt = ChatPromptTemplate.from_messages([
        (
            "system",
            "You are combining partial summaries of sections of a document "
            "titled '{document_name}' into one structured final summary. "
            "Use ONLY the information in the partial summaries below — do "
            "not invent details. If a section (e.g. methodology, results) "
            "is not covered by the partial summaries, say it is not "
            "described rather than guessing.\n\n"
            "Produce Markdown with exactly these headings, in this order:\n"
            "## Overview\n## Key Findings\n## Methodology\n## Results\n"
            "## Limitations\n## Beginner-Friendly Explanation\n\n"
            "Keep each section concise (2-6 sentences or a short bullet list).",
        ),
        ("human", "PARTIAL SUMMARIES:\n{combined}"),
    ])
    chain = prompt | llm
    return chain.invoke({"document_name": document_name, "combined": combined}).content.strip()


def summarize_document(
    document_id: str,
    document_name: str,
    chunks: List[str],
    force_refresh: bool = False,
) -> str:
    """Produce (or reuse a cached) hierarchical summary for a document.

    Args:
        document_id: SHA-256 hash of the source PDF (cache key).
        document_name: Display name of the document.
        chunks: The document's text chunks, in order (image/figure chunks
            should be excluded by the caller — summaries are text-focused).
        force_refresh: Bypass the cache and recompute.

    Returns a Markdown-formatted structured summary. Never fabricates
    sections not supported by the document's own text.
    """
    if not force_refresh:
        cached = _load_cached_summary(document_id)
        if cached:
            debug_log("SUMMARIZER", f"Cache hit for document {document_id[:8]}.")
            return cached

    if not chunks:
        return "The provided document does not contain enough text to summarize."

    try:
        llm = get_llm()
    except Exception as e:
        debug_log("SUMMARIZER", f"Could not initialize LLM: {e}")
        if isinstance(e, ValueError) and "GROQ_API_KEY" in str(e):
            return (
                "The assistant is not configured correctly: GROQ_API_KEY is "
                "missing. Please set it in your .env file and restart the app."
            )
        return "The document could not be summarized right now due to a generation service error. Please try again."

    partial_summaries = []
    for i in range(0, len(chunks), BATCH_SIZE):
        batch = chunks[i : i + BATCH_SIZE]
        batch_text = "\n\n".join(batch)
        try:
            partial = _summarize_batch(llm, batch_text)
            if partial:
                partial_summaries.append(partial)
        except Exception as e:
            debug_log("SUMMARIZER", f"Batch {i // BATCH_SIZE} failed: {e}. Skipping batch.")

    if not partial_summaries:
        return "The provided document does not contain enough information to summarize."

    try:
        final = _final_summary(llm, document_name, partial_summaries)
    except Exception:
        return "Final summary generation failed. Please retry."
    if len(partial_summaries) != len(range(0, len(chunks), BATCH_SIZE)):
        return "Partial summary (some sections failed, retry recommended)\n\n" + final
    try:
        _save_cached_summary(document_id, document_name, final)
    except OSError:
        debug_log("SUMMARIZER", "Cache unavailable")
    debug_log("SUMMARIZER", f"Built and cached summary for document {document_id[:8]} ({len(partial_summaries)} batches).")
    return final
