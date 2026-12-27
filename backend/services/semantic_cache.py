"""Opt-in query reuse after lexical guards and an embedding similarity check."""

import os
import re

import numpy as np

from .cache import Cache


_cache = Cache(capacity=32, max_bytes=2 * 1024**2, ttl=300)
_NEGATION = re.compile(
    r"\b(?:no|not|never|none|without|except|neither|nor)\b|n['’]t\b", re.I
)
_NUMBER = re.compile(r"(?<!\w)[+−-]?\d+(?:[.,]\d+)*(?:\s*%)?")
_ENTITY = re.compile(r"\b[A-Z][\w-]*|\b\w*\d\w*")
_POLITE = re.compile(
    r"^(?:(?:please|kindly)\s+)|(?:\s+(?:please|thank you)[.!?]*$)", re.I
)


def signature(text):
    stripped = _POLITE.sub("", text).strip()
    return (
        tuple(_ENTITY.findall(stripped)),
        tuple(_NUMBER.findall(stripped)),
        tuple(v.casefold() for v in _NEGATION.findall(stripped)),
        tuple(re.findall(r"\w+|[^\w\s.!?]", stripped.casefold())),
    )


def enabled():
    return os.getenv("RAG_SEMANTIC_CACHE", "off") == "on"


def lookup(scope_and_settings, query):
    candidate = _cache.get((scope_and_settings, signature(query)))
    if candidate is None:
        return None
    original, result = candidate
    from .vector_store import get_embedding_model

    model = get_embedding_model()
    left, right = (
        np.asarray(model.embed_query(original)),
        np.asarray(model.embed_query(query)),
    )
    denominator = np.linalg.norm(left) * np.linalg.norm(right)
    if denominator and float(left @ right / denominator) >= 0.995:
        return result
    return None


def store(scope_and_settings, query, result, size):
    _cache.put((scope_and_settings, signature(query)), (query, result), size)
