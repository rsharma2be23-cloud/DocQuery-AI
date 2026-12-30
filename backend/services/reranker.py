"""Cross-encoder reranking for hybrid retrieval candidates.

Prefers a local L2 INT8 export. Explicit DirectML and CUDA profiles fall back to
that export if initialization fails. Auto mode also supports PyTorch L6.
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
from . import cache
from .resources import serialized, THREADS
from .scope import active_generation
from .telemetry import observe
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
            if engine in {"L2-dml", "L4-dml", "L6-dml", "L4-cuda"}:
                from .telemetry import observe

                observe(
                    "cuda_fallback" if engine == "L4-cuda" else "directml_fallback",
                    items=1,
                )
                _cached_model = PairScorer("L2-int8")
                return _cached_model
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
    scope = active_generation()
    if scope and cache.enabled():
        keys = [(scope, id(model), q, t) for q, t in pairs]
        raw_scores = [cache.pair_cache.get(key) for key in keys]
        missing = [i for i, score in enumerate(raw_scores) if score is None]
        observe("pair_cache_hit", items=len(pairs) - len(missing))
        observe("pair_cache_miss", items=len(missing))
        if missing:
            predicted = model.predict([pairs[i] for i in missing])
            if len(predicted) != len(missing):
                raise ValueError("Reranker returned an unexpected number of scores")
            for i, score in zip(missing, predicted):
                raw_scores[i] = float(score)
                cache.pair_cache.put(
                    keys[i],
                    raw_scores[i],
                    64 + len(query.encode("utf8")) + len(pairs[i][1].encode("utf8")),
                )
    else:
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
