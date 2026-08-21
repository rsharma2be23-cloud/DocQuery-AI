from langchain_chroma import Chroma
import os

from .config import (
    DB_DIR as _DB_DIR,
    CHROMA_COLLECTION_NAME,
    EMBEDDING_MODEL_NAME,
    EMBEDDING_BATCH_SIZE,
    EMBEDDING_THREADS,
)

# Kept as a module-level name for backward compatibility with any code
# (or notebooks/scripts) that imported vector_store.DB_DIR directly.
DB_DIR = _DB_DIR

_global_embedding_model = None


def get_embedding_model():
    """
    Uses FastEmbed with the lightest available model and keeps it cached in memory.
    """
    global _global_embedding_model

    if _global_embedding_model is not None:
        return _global_embedding_model

    from langchain_community.embeddings.fastembed import FastEmbedEmbeddings

    _global_embedding_model = FastEmbedEmbeddings(
        model_name=EMBEDDING_MODEL_NAME,
        batch_size=EMBEDDING_BATCH_SIZE,
        threads=EMBEDDING_THREADS,
    )

    return _global_embedding_model


def create_vector_db(chunks: list[str], metadatas: list[dict] | None = None, collection_name: str = CHROMA_COLLECTION_NAME):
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
            collection_name=collection_name,
            persist_directory=DB_DIR
        )

        return vector_store
    except Exception as e:
        print(f"Error creating vector database: {str(e)}")
        return None


def reset_vector_db(collection_name: str = CHROMA_COLLECTION_NAME):
    """Clear the active collection before storing a new document set."""
    vector_store = Chroma(
        collection_name=collection_name,
        persist_directory=DB_DIR
    )
    vector_store.reset_collection()


def search_vector_db(query: str, collection_name: str = CHROMA_COLLECTION_NAME, k: int = 2):
    """
    Searches the database for the most semantically relevant chunks.
    """
    embeddings = get_embedding_model()
    vector_store = Chroma(
        collection_name=collection_name,
        embedding_function=embeddings,
        persist_directory=DB_DIR
    )

    results = vector_store.similarity_search(query, k=k)
    return results
