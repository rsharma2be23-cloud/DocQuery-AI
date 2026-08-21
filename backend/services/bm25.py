"""BM25 keyword retrieval, persisted alongside the Chroma vector store.

The index is built once per ingestion ("Process & Build Memory") and
persisted under `data/bm25_index/` so it survives an application restart.
It is never rebuilt on a per-query basis: `search_bm25` lazily loads the
persisted index and keeps an in-memory `BM25Okapi` instance cached until
the on-disk index changes.
"""

import os
import pickle
import json
from typing import List, Tuple

from .config import BM25_INDEX_DIR, debug_log

CORPUS_PATH = os.path.join(BM25_INDEX_DIR, "corpus.pkl")
CHUNKS_PATH = os.path.join(BM25_INDEX_DIR, "chunks.pkl")
METADATA_PATH = os.path.join(BM25_INDEX_DIR, "metadata.json")
MANIFEST_PATH = os.path.join(BM25_INDEX_DIR, "manifest.json")


def _tokenize(text: str) -> List[str]:
    """Simple, dependency-free whitespace/lowercase tokenizer."""
    return text.lower().split()


def build_bm25_index(chunks: List[str], metadatas: List[dict]) -> None:
    """Build and persist a BM25 index for the given chunks.

    Called once per ingestion batch (not per query). Overwrites any
    previously persisted index, matching the existing "reset before
    rebuild" behavior of the Chroma collection.

    Args:
        chunks: List of raw text chunks (same chunks indexed into Chroma).
        metadatas: Corresponding list of metadata dicts for each chunk
            (expected to carry document_id, document_name, document_version,
            page_number, chunk_id, chunk_index per the existing metadata
            schema from `backend/services/metadata.py`).
    """
    os.makedirs(BM25_INDEX_DIR, exist_ok=True)
    tokenized_corpus = [_tokenize(c) for c in chunks]

    with open(CORPUS_PATH, "wb") as f:
        pickle.dump(tokenized_corpus, f)
    with open(CHUNKS_PATH, "wb") as f:
        pickle.dump(chunks, f)
    with open(METADATA_PATH, "w", encoding="utf-8") as f:
        json.dump(metadatas, f, ensure_ascii=False, indent=2)

    document_ids = sorted({m.get("document_id") for m in metadatas if m.get("document_id")})
    manifest = {"document_ids": document_ids, "chunk_count": len(chunks)}
    with open(MANIFEST_PATH, "w", encoding="utf-8") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=2)

    # Invalidate the in-memory cache so the next search reloads fresh data.
    _invalidate_cache()
    debug_log("BM25", f"Index built with {len(chunks)} chunks across {len(document_ids)} document(s).")


# --- In-memory cache: avoid rebuilding the BM25Okapi model on every query ---
_cached_bm25 = None
_cached_metadatas: List[dict] | None = None
_cached_chunks: List[str] | None = None
_cached_mtime: float | None = None


def _invalidate_cache() -> None:
    global _cached_bm25, _cached_metadatas, _cached_chunks, _cached_mtime
    _cached_bm25, _cached_metadatas, _cached_chunks, _cached_mtime = None, None, None, None


def _load_index():
    """Load (and cache) the persisted BM25 index.

    Returns (bm25_model, metadatas, chunks). Raises FileNotFoundError if
    no index has been built yet.
    """
    global _cached_bm25, _cached_metadatas, _cached_chunks, _cached_mtime

    if not (os.path.exists(CORPUS_PATH) and os.path.exists(METADATA_PATH) and os.path.exists(CHUNKS_PATH)):
        raise FileNotFoundError("BM25 index files not found.")

    mtime = os.path.getmtime(CORPUS_PATH)
    if _cached_bm25 is not None and _cached_mtime == mtime:
        return _cached_bm25, _cached_metadatas, _cached_chunks

    with open(CORPUS_PATH, "rb") as f:
        tokenized_corpus = pickle.load(f)
    with open(METADATA_PATH, "r", encoding="utf-8") as f:
        metadatas = json.load(f)
    with open(CHUNKS_PATH, "rb") as f:
        chunks = pickle.load(f)

    from rank_bm25 import BM25Okapi
    bm25 = BM25Okapi(tokenized_corpus)

    _cached_bm25, _cached_metadatas, _cached_chunks, _cached_mtime = bm25, metadatas, chunks, mtime
    debug_log("BM25", f"Loaded and cached index ({len(chunks)} chunks) from disk.")
    return bm25, metadatas, chunks


def search_bm25(query: str, top_k: int = 10) -> List[Tuple[dict, float, str]]:
    """Search the persisted BM25 index.

    Returns a list of (metadata, score, chunk_text) tuples sorted by
    descending score. Gracefully returns an empty list (never raises) if
    no index has been built yet or if BM25 dependencies are unavailable,
    so callers (hybrid retrieval) can fall back to dense-only results.
    """
    try:
        bm25, metadatas, chunks = _load_index()
    except FileNotFoundError:
        debug_log("BM25", "Index not found. Returning empty results (dense-only fallback).")
        return []
    except Exception as e:
        debug_log("BM25", f"Failed to load index: {e}. Returning empty results.")
        return []

    try:
        query_tokens = _tokenize(query)
        scores = bm25.get_scores(query_tokens)
    except Exception as e:
        debug_log("BM25", f"Scoring failed: {e}. Returning empty results.")
        return []

    results = list(zip(metadatas, scores, chunks))
    results.sort(key=lambda x: x[1], reverse=True)
    top = [r for r in results[:top_k] if r[1] > 0]
    debug_log("BM25", f"Retrieved {len(top)} results for query: '{query}'")
    return top
