"""Chroma HNSW settings for a newly built collection."""

import os


SETTINGS = {
    "RAG_HNSW_SPACE": ("space", str),
    "RAG_HNSW_EF_SEARCH": ("ef_search", int),
    "RAG_HNSW_EF_CONSTRUCTION": ("ef_construction", int),
    "RAG_HNSW_MAX_NEIGHBORS": ("max_neighbors", int),
    "RAG_HNSW_THREADS": ("num_threads", int),
}


def configuration():
    options = {
        field: cast(os.environ[key])
        for key, (field, cast) in SETTINGS.items()
        if key in os.environ
    }
    if options.get("space", "l2") not in {"l2", "cosine", "ip"}:
        raise ValueError("Invalid HNSW distance")
    if any(isinstance(v, int) and v < 1 for v in options.values()):
        raise ValueError("HNSW settings must be positive")
    if options.get("num_threads", 1) > 8:
        raise ValueError("RAG_HNSW_THREADS must be at most 8")
    return {"hnsw": options} if options else None
