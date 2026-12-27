"""Cross-encoder reranking for hybrid retrieval candidates.

Uses `cross-encoder/ms-marco-MiniLM-L-6-v2` via `sentence-transformers`.
The model is loaded lazily and cached in memory (module-level singleton,
matching the existing FastEmbed caching pattern in vector_store.py) so it
is only downloaded/initialized once per process.

If reranking fails for any reason (model download failure, OOM, bad
input, etc.) the caller is expected to catch the exception and fall back
to the pre-rerank (RRF) ordering — this module raises rather than
swallowing errors itself, so failures are visible in DEBUG_MODE while
still allowing a silent, graceful fallback in production per the retrieval
pipeline's contract.
"""

import os
from .resources import serialized, THREADS
from typing import List, Tuple

from .config import RERANKER_MODEL_NAME, debug_log

_cached_model = None


@serialized
def _get_model():
    global _cached_model
    if _cached_model is not None:
        return _cached_model

    engine = os.getenv("RAG_RANKER", "auto")
    if engine != "torch":
        from .inference import PairScorer

        try:
            _cached_model = PairScorer("L2-int8" if engine == "auto" else engine)
            return _cached_model
        except Exception as exc:
            if engine != "auto":
                raise
            debug_log("RERANKER", f"Falling back to torch ({type(exc).__name__})")
    import torch

    torch.set_num_threads(THREADS)
    from sentence_transformers import CrossEncoder

    debug_log(
        "RERANKER",
        f"Loading cross-encoder model '{RERANKER_MODEL_NAME}' (first use only)...",
    )
    _cached_model = CrossEncoder(RERANKER_MODEL_NAME, device="cpu")
    return _cached_model


def rerank_candidates(
    query: str,
    candidates: List[Tuple[dict, float, str]],
    top_k: int,
) -> List[Tuple[dict, float, str]]:
    """Rerank `candidates` (metadata, score, text) tuples against `query`.

    Returns the top_k candidates sorted by cross-encoder relevance score,
    descending. Raises on failure so callers can apply their own fallback.
    """
    if not candidates:
        return []

    model = _get_model()
    pairs = [(query, text) for _, _, text in candidates]
    raw_scores = model.predict(pairs)

    rescored = [
        (meta, float(score), text)
        for (meta, _, text), score in zip(candidates, raw_scores)
    ]
    rescored.sort(key=lambda x: x[1], reverse=True)
    result = rescored[:top_k]
    debug_log(
        "RERANKER",
        f"Reranked {len(candidates)} candidates -> returning top {len(result)}.",
    )
    return result
