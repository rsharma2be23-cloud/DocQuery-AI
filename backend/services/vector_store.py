from langchain_chroma import Chroma
import os

DB_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(__file__))), "data", "chroma_db")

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
        model_name="sentence-transformers/all-MiniLM-L6-v2",
        batch_size=8,
        threads=1
    )

    return _global_embedding_model


def create_vector_db(chunks: list[str], collection_name: str = "document_rag"):
    """
    Embeds the text chunks locally and stores them in ChromaDB.
    """
    try:
        embeddings = get_embedding_model()

        vector_store = Chroma.from_texts(
            texts=chunks,
            embedding=embeddings,
            collection_name=collection_name,
            persist_directory=DB_DIR
        )

        return vector_store
    except Exception as e:
        print(f"Error creating vector database: {str(e)}")
        return None


def search_vector_db(query: str, collection_name: str = "document_rag", k: int = 2):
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
