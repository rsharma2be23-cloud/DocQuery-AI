"""Process-level initialization and thread budgets."""

import os
from threading import RLock
from functools import wraps


def bounded(key, default, limit=8):
    return min(limit, max(1, int(os.getenv(key, default))))


THREADS = bounded("RAG_THREADS", 2)
WORKERS = bounded("RAG_WORKERS", 2, 4)


def serialized(func):
    lock = RLock()

    @wraps(func)
    def guarded(*args, **kwargs):
        with lock:
            return func(*args, **kwargs)

    return guarded


def warmup(rerank=True):
    from .vector_store import get_embedding_model
    from .reranker import _get_model

    get_embedding_model().embed_query("warmup")
    if rerank:
        _get_model().predict([("warmup", "warmup")])
