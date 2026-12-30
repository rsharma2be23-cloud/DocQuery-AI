from typing import List, Tuple
import os
import re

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
    *,
    dense_weight: float = 1.0,
    sparse_weight: float = 1.0,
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
    for meta, _, text in bm25_results or []:
        lookup[_chunk_key(meta, text)] = (meta, text)
    for meta, _, text in dense_results or []:
        lookup[_chunk_key(meta, text)] = (meta, text)

    all_ids = set(dense_rank) | set(bm25_rank)
    fused: List[Tuple[dict, float, str]] = []
    for chunk_id in all_ids:
        r_dense = dense_rank.get(chunk_id)
        r_bm25 = bm25_rank.get(chunk_id)
        score = 0.0
        if r_dense is not None:
            score += dense_weight / (k + r_dense)
        if r_bm25 is not None:
            score += sparse_weight / (k + r_bm25)
        meta, text = lookup[chunk_id]
        fused.append((meta, score, text))

    fused.sort(key=lambda x: (-x[1], _chunk_key(x[0], x[2])))
    return fused


def settings(default_k=60):
    mode = os.getenv("RAG_FUSION", "rrf")
    k = int(os.getenv("RAG_RRF_K", str(default_k)))
    weight = float(os.getenv("RAG_DENSE_WEIGHT", "0.5"))
    diversity = float(os.getenv("RAG_MMR_LAMBDA", "1"))
    if mode not in {"rrf", "weighted", "score", "adaptive", "agreement"} or k < 0:
        raise ValueError("Invalid fusion mode or damping")
    if not (0 <= weight <= 1 and 0 <= diversity <= 1):
        raise ValueError("Fusion weights must be in [0, 1]")
    return mode, k, weight, diversity


def fuse(query, dense, sparse, mode="rrf", k=60, dense_weight=0.5):
    if mode == "rrf" or not dense or not sparse:
        return rrf_merge(dense, sparse, k)
    if mode == "agreement":
        keys = {_chunk_key(m, t) for m, _, t in dense[:10]}
        overlap = any(_chunk_key(m, t) in keys for m, _, t in sparse[:10])
        return rrf_merge(dense, sparse, k, sparse_weight=0.8 if overlap else 0.35)
    if mode == "adaptive":
        # Identifiers and numbers are usually useful exact-match cues.
        dense_weight = (
            min(dense_weight, 0.35)
            if re.search(r"\d|\b[A-Z]{2,}\b", query)
            else dense_weight
        )
    if mode in {"weighted", "adaptive"}:
        return rrf_merge(
            dense, sparse, k, dense_weight=dense_weight, sparse_weight=1 - dense_weight
        )

    combined = {}
    for branch, direction, weight in (
        (sparse, 1, 1 - dense_weight),
        (dense, -1, dense_weight),
    ):
        values = [
            direction * score if score is not None else 0 for _, score, _ in branch
        ]
        if not values:
            continue
        lo, hi = min(values), max(values)
        for (meta, _, text), score in zip(branch, values):
            key = _chunk_key(meta, text)
            previous = combined.get(key, (meta, 0, text))[1]
            scaled = (score - lo) / (hi - lo) if hi > lo else 1
            combined[key] = (meta, previous + weight * scaled, text)
    return sorted(
        combined.values(), key=lambda row: (-row[1], _chunk_key(row[0], row[2]))
    )


def diversify(candidates, weight, limit):
    """Dedupe within a source and apply MMR with token-set Jaccard similarity."""
    unique = []
    seen = set()
    for candidate in candidates:
        meta, _, text = candidate
        origin = meta.get("document_id") or meta.get("document_name")
        if origin:
            keys = {(origin, "text", " ".join(text.casefold().split()))}
            if meta.get("evidence_id"):
                keys.add((origin, "evidence", meta["evidence_id"]))
        else:
            keys = {_chunk_key(meta, text)}
        if seen.isdisjoint(keys):
            unique.append(candidate)
            seen.update(keys)
    if weight == 1 or not unique:
        return unique[:limit]
    tokens = [set(re.findall(r"\w+", row[2].casefold())) for row in unique]
    scores = [row[1] for row in unique]
    lo, hi = min(scores), max(scores)
    relevance = [(score - lo) / (hi - lo) if hi > lo else 1 for score in scores]
    remaining = list(range(len(unique)))
    selected = []
    redundancy = [0.0] * len(unique)
    while remaining and len(selected) < limit:
        best = max(
            remaining,
            key=lambda i: weight * relevance[i] - (1 - weight) * redundancy[i],
        )
        selected.append(unique[best])
        remaining.remove(best)
        for i in remaining:
            union = tokens[i] | tokens[best]
            similarity = len(tokens[i] & tokens[best]) / len(union) if union else 0
            redundancy[i] = max(redundancy[i], similarity)
    return selected
