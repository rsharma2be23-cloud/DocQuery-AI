"""JSON-only BM25 persistence. Legacy pickle indexes must be rebuilt."""

import json
import os
from . import sparse
from .cache import Cache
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
# Opt-in host profile. Charge the complete on-disk generation, including
# memory-mapped arrays. This budget does not measure Python object overhead.
_resident = Cache(5, 256 * 1024**2, 900)


def paths():
    return [
        Path(scoped(BM25_INDEX_DIR)) / Path(p).name
        for p in (CORPUS_PATH, CHUNKS_PATH, METADATA_PATH, MANIFEST_PATH)
    ]


def _tokenize(text):
    return text.lower().split()


def build_bm25_index(chunks, metadatas, backend=None, *, index_texts=None):
    if not chunks or len(chunks) != len(metadatas):
        raise ValueError("Inconsistent BM25 inputs")
    backend = backend or os.getenv("RAG_LEXICAL", "bm25s")
    if backend not in ("reference", "partial", "bm25s", "numba"):
        raise ValueError(backend)
    if index_texts is not None and len(index_texts) != len(chunks):
        raise ValueError("Misaligned contextual BM25 inputs")
    corpus = [_tokenize(t) for t in (chunks if index_texts is None else index_texts)]
    manifest = dict(
        document_ids=sorted(
            {m["document_id"] for m in metadatas if m.get("document_id")}
        ),
        chunk_count=len(chunks),
    )
    for path, data in zip(paths(), (corpus, chunks, metadatas, manifest)):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(data, ensure_ascii=False), encoding="utf8")
    folder = paths()[0].parent
    assets = paths()[:3]
    if backend in ("bm25s", "numba"):
        sparse.build(corpus, folder)
        assets += sparse.files(folder)
    manifest.update(
        version=3 if index_texts is not None else 2,
        backend=backend,
        checksums={p.name: sparse.checksum(p) for p in assets},
    )
    paths()[-1].write_text(json.dumps(manifest), encoding="utf8")
    _invalidate_cache(folder)


@lru_cache(maxsize=2)
def _cached_bm25(files, stamps):
    from rank_bm25 import BM25Okapi

    corpus, chunks, metadata, manifest = [
        json.loads(p.read_text(encoding="utf8")) for p in (*files[:3], files[-1])
    ]
    if not (
        len(corpus) == len(chunks) == len(metadata) == manifest["chunk_count"]
        and all(isinstance(m, dict) for m in metadata)
        and (
            manifest.get("version") == 3
            or all(_tokenize(t) == tokens for t, tokens in zip(chunks, corpus))
        )
    ):
        raise ValueError("Inconsistent BM25 records")
    kind = manifest.get("backend", "reference")
    if manifest.get("version", 1) not in (1, 2, 3):
        raise ValueError("Unknown index version")
    if manifest.get("version", 1) >= 2:
        for f in files[:-1] if kind in ("bm25s", "numba") else files[:3]:
            if sparse.checksum(f) != manifest["checksums"][f.name]:
                raise ValueError("Checksum mismatch")
    model = (
        sparse.Sparse(files[0].parent, len(chunks), kind == "numba")
        if kind in ("bm25s", "numba")
        else BM25Okapi(corpus)
    )
    model.variant = kind
    return model, metadata, chunks


def _invalidate_cache(folder=None):
    """A publication in one workspace must not flush other resident generations."""
    _cached_bm25.cache_clear()
    with _resident.lock:
        for key in tuple(_resident.data):
            files, _ = key
            if folder is None or files[0].parent == folder:
                _resident._remove(key)


def _load_index():
    files = tuple(paths())
    folder = files[0].parent
    if (folder / "data.npy").exists():
        files = files[:-1] + tuple(sparse.files(folder)) + files[-1:]
    stats = [p.stat() for p in files]
    stamps = tuple((s.st_ino, s.st_size, s.st_mtime_ns) for s in stats)
    if os.getenv("RAG_LEXICAL_RESIDENCY") != "multi":
        return _cached_bm25(files, stamps)
    key = files, stamps
    value = _resident.get(key)
    if value is None:
        value = _cached_bm25.__wrapped__(files, stamps)
        _resident.put(key, value, sum(s.st_size for s in stats))
    return value


def search_bm25(query, top_k=10):
    failure.set(None)
    try:
        model, meta, chunks = _load_index()
        scores = model.get_scores(_tokenize(query))
        if model.variant != "reference":
            return [
                (meta[i], float(scores[i]), chunks[i])
                for i in sparse.top(scores, top_k)
            ]
        rows = zip(meta, scores, chunks)
        return sorted((row for row in rows if row[1] > 0), key=lambda row: -row[1])[
            :top_k
        ]
    except Exception as exc:
        failure.set(type(exc).__name__)
        return []
