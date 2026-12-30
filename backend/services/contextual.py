"""Deterministic search text paired with unchanged citation evidence."""

import os
import re


def mode():
    value = os.getenv("RAG_CONTEXTUAL", "off")
    if value not in {"off", "dense", "lexical", "both"}:
        raise ValueError(f"Unknown RAG_CONTEXTUAL mode {value!r}")
    return value


def prefix(metadata, parent_excerpt=""):
    fields = (
        ("Title", metadata.get("title") or metadata.get("document_name")),
        ("Section", metadata.get("section")),
        ("Subsection", metadata.get("subsection")),
        ("Heading", metadata.get("heading")),
        ("Page", metadata.get("page_number")),
        ("Table", metadata.get("table_caption")),
        ("Figure", metadata.get("figure_caption")),
        ("Parent", parent_excerpt),
    )
    lines = []
    seen = set()
    for label, value in fields:
        value = " ".join(str(value or "").split())
        if value and value not in seen:
            lines.append(f"{label}: {value[:240]}")
            seen.add(value)
    return "\n".join(lines)


def indexed_text(evidence, context, *, dense):
    if not context:
        return evidence
    if not dense:
        return context + "\n\n" + evidence

    from .windows import tokenizer

    native, budget = tokenizer()
    words = context.split()
    # Only shorten the contextual prefix. Evidence and citation offsets are stable.
    low, high = 0, len(words)
    selected = evidence
    while low <= high:
        count = (low + high) // 2
        candidate = " ".join(words[:count]) + "\n\n" + evidence if count else evidence
        if len(native.encode(candidate, add_special_tokens=False).ids) <= budget:
            selected = candidate
            low = count + 1
        else:
            high = count - 1
    return selected


def build_dense(evidence, metadata, index_texts):
    """Store dense vectors of search text alongside the raw evidence."""
    from .local_chroma import persistent

    from . import vector_store
    from .config import CHROMA_COLLECTION_NAME
    from .hnsw import configuration
    from .scope import scoped

    if not (len(evidence) == len(metadata) == len(index_texts)):
        raise ValueError("Misaligned contextual dense inputs")
    model = vector_store.get_embedding_model()
    path = scoped(vector_store.DB_DIR)
    name = vector_store.version(CHROMA_COLLECTION_NAME, model)
    with persistent(path) as client:
        collection = client.get_or_create_collection(
            name, embedding_function=None, configuration=configuration()
        )
        size = min(256, client.get_max_batch_size())
        for start in range(0, len(evidence), size):
            stop = start + size
            collection.add(
                ids=[m["chunk_id"] for m in metadata[start:stop]],
                documents=evidence[start:stop],
                metadatas=metadata[start:stop],
                embeddings=model.embed_documents(index_texts[start:stop]),
            )
    vector_store.invalidate_handles()


_CAPTION = re.compile(r"(?im)^\s*(Table|Fig(?:ure)?\.?)\s+[A-Z]?\d+[.:\s]([^\n]*)")


def captions(text):
    return [
        (
            "table_caption" if hit[1].lower() == "table" else "figure_caption",
            hit[0].strip(),
        )
        for hit in _CAPTION.finditer(text)
    ]
