"""JSON-only BM25 persistence. Legacy pickle indexes must be rebuilt."""

import json
from pathlib import Path
from contextvars import ContextVar
from functools import lru_cache

from .config import BM25_INDEX_DIR
from .scope import scoped

CORPUS_PATH, CHUNKS_PATH, METADATA_PATH, MANIFEST_PATH = [
    str(Path(BM25_INDEX_DIR) / f"{name}.json")
    for name in ("corpus", "chunks", "metadata", "manifest")
]
failure = ContextVar("bm25_error", default=None)


def paths():
    return [
        Path(scoped(BM25_INDEX_DIR)) / Path(p).name
        for p in (CORPUS_PATH, CHUNKS_PATH, METADATA_PATH, MANIFEST_PATH)
    ]


def _tokenize(text):
    return text.lower().split()


def build_bm25_index(chunks, metadatas):
    if not chunks or len(chunks) != len(metadatas):
        raise ValueError("Inconsistent BM25 inputs")
    corpus = [_tokenize(t) for t in chunks]
    manifest = dict(
        document_ids=sorted(
            {m["document_id"] for m in metadatas if m.get("document_id")}
        ),
        chunk_count=len(chunks),
    )
    for path, data in zip(paths(), (corpus, chunks, metadatas, manifest)):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(data, ensure_ascii=False), encoding="utf8")
    _invalidate_cache()


@lru_cache(maxsize=2)
def _cached_bm25(files, stamps):
    from rank_bm25 import BM25Okapi

    corpus, chunks, metadata, manifest = [
        json.loads(p.read_text(encoding="utf8")) for p in files
    ]
    if not (
        len(corpus) == len(chunks) == len(metadata) == manifest["chunk_count"]
        and all(isinstance(m, dict) for m in metadata)
        and all(_tokenize(t) == tokens for t, tokens in zip(chunks, corpus))
    ):
        raise ValueError("Inconsistent BM25 records")
    return BM25Okapi(corpus), metadata, chunks


def _invalidate_cache():
    _cached_bm25.cache_clear()


def _load_index():
    files = tuple(paths())
    return _cached_bm25(files, tuple(p.stat().st_mtime_ns for p in files))


def search_bm25(query, top_k=10):
    failure.set(None)
    try:
        model, meta, chunks = _load_index()
        scores = model.get_scores(_tokenize(query))
        rows = zip(meta, scores, chunks)
        return sorted((row for row in rows if row[1] > 0), key=lambda row: -row[1])[
            :top_k
        ]
    except Exception as exc:
        failure.set(type(exc).__name__)
        return []
