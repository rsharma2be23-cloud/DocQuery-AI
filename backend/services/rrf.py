from typing import List, Tuple

# Reciprocal Rank Fusion (RRF): RRF_score(d) = sum(1 / (k + rank(d)))
# Ranks (not raw scores) are combined so dense cosine-similarity scores and
# BM25 scores — which live on different, incomparable scales — never need
# to be averaged or normalized against each other.


def _chunk_key(meta: dict, text: str) -> str:
    """Stable identifier for a candidate, preferring the metadata chunk_id.

    Falls back to the chunk text itself if chunk_id is missing (e.g. legacy
    data indexed before Phase 1 metadata existed), so fusion never raises a
    KeyError on malformed/partial metadata.
    """
    chunk_id = (meta or {}).get("chunk_id")
    return chunk_id if chunk_id else f"__text__:{text}"


def rrf_merge(
    dense_results: List[Tuple[dict, float, str]],
    bm25_results: List[Tuple[dict, float, str]],
    k: int = 60,
) -> List[Tuple[dict, float, str]]:
    """Combine dense and BM25 results using Reciprocal Rank Fusion (RRF).

    Each result list contains tuples ``(metadata, score, text)``. The raw
    ``score`` values are ignored for fusion purposes — only each result's
    *rank* within its own list matters. ``k`` is the RRF damping constant.

    Returns a list of ``(metadata, fused_score, text)`` sorted by descending
    fused score, deduplicated by chunk identity, with metadata preserved.
    """
    dense_rank = {
        _chunk_key(meta, text): rank + 1
        for rank, (meta, _, text) in enumerate(dense_results or [])
    }
    bm25_rank = {
        _chunk_key(meta, text): rank + 1
        for rank, (meta, _, text) in enumerate(bm25_results or [])
    }

    # Index metadata/text by key from both sources (dense wins on conflict
    # since it already carries fully-populated Chroma metadata).
    lookup: dict = {}
    for meta, _, text in (bm25_results or []):
        lookup[_chunk_key(meta, text)] = (meta, text)
    for meta, _, text in (dense_results or []):
        lookup[_chunk_key(meta, text)] = (meta, text)

    all_ids = set(dense_rank) | set(bm25_rank)
    fused: List[Tuple[dict, float, str]] = []
    for chunk_id in all_ids:
        r_dense = dense_rank.get(chunk_id)
        r_bm25 = bm25_rank.get(chunk_id)
        score = 0.0
        if r_dense is not None:
            score += 1.0 / (k + r_dense)
        if r_bm25 is not None:
            score += 1.0 / (k + r_bm25)
        meta, text = lookup[chunk_id]
        fused.append((meta, score, text))

    fused.sort(key=lambda x: (-x[1], _chunk_key(x[0], x[2])))
    return fused
