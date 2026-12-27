import chromadb

from backend.services.hnsw import configuration


def test_hnsw_settings_roundtrip_through_installed_chroma(tmp_path, monkeypatch):
    monkeypatch.setenv("RAG_HNSW_SPACE", "cosine")
    monkeypatch.setenv("RAG_HNSW_EF_SEARCH", "32")
    monkeypatch.setenv("RAG_HNSW_EF_CONSTRUCTION", "64")
    monkeypatch.setenv("RAG_HNSW_MAX_NEIGHBORS", "8")
    with chromadb.PersistentClient(path=str(tmp_path)) as client:
        collection = client.create_collection(
            "hnsw-test", configuration=configuration(), embedding_function=None
        )
        actual = collection.configuration["hnsw"]
        assert actual["space"] == "cosine"
        assert actual["ef_search"] == 32
        assert actual["ef_construction"] == 64
        assert actual["max_neighbors"] == 8
