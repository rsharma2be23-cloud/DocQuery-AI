"""Character ranges in the parser's normalized page, measured by the embedding tokenizer."""

import json
import os
import re
from functools import lru_cache
from pathlib import Path
from tokenizers import Tokenizer
from .scope import scoped
from .resources import serialized


@serialized
@lru_cache(maxsize=1)
def tokenizer():
    from .vector_store import get_embedding_model

    model = get_embedding_model()
    native = (
        model.tokenizer if hasattr(model, "tokenizer") else model.model.model.tokenizer
    )
    copy = Tokenizer.from_str(native.to_str())
    limit = getattr(model, "max_input_tokens", None) or (copy.truncation or {}).get(
        "max_length", 512
    )
    copy.no_truncation()
    copy.no_padding()
    budget = limit - copy.num_special_tokens_to_add(False)
    prefix = getattr(model, "passage_prefix", "")
    return copy, budget - len(copy.encode(prefix, add_special_tokens=False).ids)


def count(text):
    return len(tokenizer()[0].encode(text, add_special_tokens=False).ids)


def windows(text, size, overlap, kind):
    if size < 2 or not 0 <= overlap < size:
        raise ValueError("Invalid window")
    tokens = tokenizer()[0].encode(text, add_special_tokens=False).offsets
    start = 0
    while start < len(tokens):
        end = min(len(tokens), start + size)
        if end < len(tokens) and kind in ("sentence", "section"):
            for i in range(end, start + max(overlap, size // 2), -1):
                sep = text[tokens[i - 1][1] - 1 : tokens[i][0]]
                if "\n" in sep if kind == "section" else re.search(r"[.!?]\s", sep):
                    end = i
                    break
        a = tokens[start][0]
        while end > start and count(text[a : tokens[end - 1][1]]) > size:
            end -= 1
        if end == start:
            raise ValueError("Token boundary cannot be preserved")
        b = tokens[end - 1][1]
        yield a, b
        if end == len(tokens):
            break
        start = max(start + 1, end - overlap)


def segments(text, kind=None, size=None, overlap=None):
    from .chunker import chunk_document_text

    kind = kind or os.getenv("RAG_CHUNKER", "sentence")
    if kind == "recursive":
        cursor = 0
        for part in chunk_document_text(text):
            a = text.find(part, cursor)
            if a < 0:
                raise ValueError("Split offset unavailable")
            yield part, a, a + len(part), None
            cursor = a + 1
        return
    if kind not in {"token", "sentence", "section", "hierarchical"}:
        raise ValueError(kind)
    budget = tokenizer()[1]
    size = min(size or int(os.getenv("RAG_CHUNK_SIZE", "224")), budget)
    overlap = float(os.getenv("RAG_OVERLAP", "0.1")) if overlap is None else overlap
    parents = (
        windows(text, 900, 0, "section") if kind == "hierarchical" else [(0, len(text))]
    )
    for left, right in parents:
        for a, b in windows(
            text[left:right],
            size,
            int(size * overlap),
            "sentence" if kind == "hierarchical" else kind,
        ):
            yield (
                text[left + a : left + b],
                left + a,
                left + b,
                (left, right) if kind == "hierarchical" else None,
            )


def expand(docs, budget=None):
    """Expand once per parent. Retain a child if a parent cannot fit."""
    if not any(d.metadata.get("parent_id") for d in docs):
        return docs
    from langchain_core.documents import Document

    remaining = (
        budget if budget is not None else int(os.getenv("RAG_CONTEXT_BUDGET", "3000"))
    )
    seen = set()
    result = []
    for d in docs:
        m = d.metadata
        parent = m.get("parent_id")
        if parent in seen:
            continue
        text = d.page_content
        if parent:
            if not re.fullmatch(r"[0-9a-f]{64}_p\d+_\d+_\d+", parent):
                raise ValueError("Invalid parent identity")
            path = Path(scoped("parents")) / (parent + ".json")
            data = json.loads(path.read_text(encoding="utf8"))
            if count(data["text"]) <= remaining:
                text = data["text"]
                m = {
                    **m,
                    "child_id": m["chunk_id"],
                    "chunk_id": parent,
                    "start": data["start"],
                    "end": data["end"],
                    "evidence_id": parent,
                }
                seen.add(parent)
        n = count(text)
        if n <= remaining:
            result.append(Document(page_content=text, metadata=m))
            remaining -= n
    return result
