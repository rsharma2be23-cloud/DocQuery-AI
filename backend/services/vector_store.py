from .resources import serialized
from collections import OrderedDict
from threading import RLock
from langchain_chroma import Chroma

from .hnsw import configuration
from .scope import scoped
from .telemetry import stage
from .config import (
    DB_DIR as _DB_DIR,
    CHROMA_COLLECTION_NAME,
    private_request,
)

# Kept as a module-level name for backward compatibility with any code
# (or notebooks/scripts) that imported vector_store.DB_DIR directly.
DB_DIR = _DB_DIR

_global_embedding_model = None


@serialized
def get_embedding_model():
    """
    Load the configured CPU encoder once per process.
    """
    global _global_embedding_model

    if _global_embedding_model is not None:
        return _global_embedding_model

    from .encoder import Encoder

    _global_embedding_model = Encoder()

    return _global_embedding_model


def version(name, model):
    key = getattr(model, "key", None)
    # MiniLM uses the same FastEmbed checkpoint and embedding space as old indexes.
    return f"{name}_v2_{key}" if key and key != "mini" else name


def create_vector_db(
    chunks: list[str],
    metadatas: list[dict] | None = None,
    collection_name: str = CHROMA_COLLECTION_NAME,
):
    """
    Embeds the text chunks locally and stores them in ChromaDB.
    Optionally stores per‑chunk metadata.
    """
    try:
        embeddings = get_embedding_model()

        vector_store = Chroma.from_texts(
            texts=chunks,
            metadatas=metadatas,
            embedding=embeddings,
            collection_name=version(collection_name, embeddings),
            persist_directory=scoped(DB_DIR),
            collection_configuration=configuration(),
        )

        invalidate_handles()
        return vector_store
    except Exception as e:
        print(f"Error creating vector database: {str(e)}")
        return None


def reset_vector_db(collection_name: str = CHROMA_COLLECTION_NAME):
    """Clear the active collection before storing a new document set."""
    vector_store = Chroma(
        collection_name=version(collection_name, get_embedding_model()),
        persist_directory=scoped(DB_DIR),
    )
    vector_store.reset_collection()
    invalidate_handles()


def search_vector_db(
    query: str,
    collection_name: str = CHROMA_COLLECTION_NAME,
    k: int = 2,
    document_id=None,
):
    """
    Searches the database for the most semantically relevant chunks.
    """
    embeddings = get_embedding_model()
    path = scoped(DB_DIR)
    name = version(collection_name, embeddings)
    filters = {"document_id": document_id} if document_id else None
    if private_request.get():
        from pathlib import Path
        from .local_chroma import persistent

        if not (Path(path) / "chroma.sqlite3").is_file():
            raise FileNotFoundError("Dense index unavailable")
        from .snapshots import active

        lease = active.get()
        pool = lease[1] if lease else None
        with (
            pool.acquire(path) if pool else persistent(path)
        ) as client:
            store = Chroma(
                client=client,
                collection_name=name,
                embedding_function=embeddings,
                create_collection_if_not_exists=False,
            )
            with stage("query_embedding"):
                vector = embeddings.embed_query(query)
            with stage("vector_lookup"):
                pairs = store.similarity_search_by_vector_with_relevance_scores(
                    vector, k=k, filter=filters
                )
    else:
        pairs = handle(path, name, embeddings).similarity_search_with_score(
            query, k=k, filter=filters
        )
    for doc, distance in pairs:
        doc.metadata["dense_distance"] = float(distance)
    return [doc for doc, _ in pairs]


_handles = OrderedDict()
_lock = RLock()


def invalidate_handles():
    with _lock:
        _handles.clear()


def handle(path, collection, model):
    key = (path, collection, id(model))
    with _lock:
        if key not in _handles:
            _handles[key] = Chroma(
                collection_name=collection,
                embedding_function=model,
                persist_directory=path,
            )
            if len(_handles) > 4:
                _handles.popitem(last=False)
        _handles.move_to_end(key)
        return _handles[key]
