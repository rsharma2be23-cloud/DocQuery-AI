"""Optional private GPU search over the current immutable generation only."""

from functools import lru_cache
from threading import Lock

import numpy as np
from langchain_core.documents import Document

from . import bm25, cache, cancellation
from .quality_ranking import order
from .scope import active_generation
from .windows import expand

_lock = Lock()


@lru_cache(maxsize=1)
def _encoder():
    from evaluation.phase7.dense import Dense
    from evaluation.phase8 import OLD, OUT, ROOT, checksum, read
    from evaluation.phase8.replay import Replay

    if not read(OUT / "retrieval.json")["gates"]["efficiency"]:
        raise RuntimeError("Replay has no confirmation receipt")
    receipt = read(OLD / "granite-assets.json")
    path = ROOT.parent / "7/granite/model.safetensors"
    if checksum(path) != receipt["files"][path.name]:
        raise RuntimeError("Unexpected Granite model")
    model = Dense("granite")
    if model.revision != receipt["revision"]:
        raise RuntimeError("Unexpected Granite revision")
    return model, Replay(model)


def retrieve(query, k):
    """Fail over to the standard pipeline at the caller on resource errors."""
    scope = active_generation()
    if scope is None or not 1 <= k <= 20 or not 0 < len(query) <= 16384:
        raise ValueError("Outside replay limits")
    if not _lock.acquire(blocking=False):
        raise RuntimeError("GPU busy")
    try:
        cancellation.checkpoint()
        _, metadata, chunks = bm25._load_index()
        if not 1 <= len(chunks) <= 4096 or len(chunks) != len(metadata):
            raise ValueError("Unsupported snapshot")
        model, encode = _encoder()
        # The scope is immutable. Bind vectors to the actual row ordering too.
        from hashlib import sha256

        stamp = sha256()
        for text in chunks:
            stamp.update(sha256(text.encode()).digest())
        identity = (scope, "replay", model.revision, stamp.digest())
        matrix = cache.replay_cache.get(identity)
        hit = matrix is not None
        if matrix is None:
            blocks = []
            for start in range(0, len(chunks), 12):
                cancellation.checkpoint()
                blocks.append(model.encode(chunks[start : start + 12]))
            matrix = np.vstack(blocks)
            if not np.isfinite(matrix).all():
                raise ValueError("Invalid vectors")
            cache.replay_cache.put(identity, matrix, matrix.nbytes)
        cancellation.checkpoint()
        scores = matrix @ encode(query)
        if not np.isfinite(scores).all():
            raise ValueError("Invalid query scores")
        indices = order(scores, k)
        docs = expand(
            [
                Document(page_content=chunks[i], metadata=dict(metadata[i]))
                for i in indices
            ]
        )
        return docs, dict(
            profile="replay",
            matrix_hit=hit,
            reranker_used=False,
            final_results=[
                {
                    "chunk_id": d.metadata.get("chunk_id"),
                    "page": d.metadata.get("page_number"),
                }
                for d in docs
            ],
        )
    finally:
        _lock.release()
