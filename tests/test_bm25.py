import importlib

import backend.services.bm25 as bm25_module


def _reload_bm25_with_dir(monkeypatch, index_dir):
    """Point the BM25 module at an isolated tmp directory and reset its
    module-level file paths + in-memory cache."""
    monkeypatch.setattr(bm25_module, "BM25_INDEX_DIR", str(index_dir))
    monkeypatch.setattr(bm25_module, "CORPUS_PATH", str(index_dir / "corpus.pkl"))
    monkeypatch.setattr(bm25_module, "CHUNKS_PATH", str(index_dir / "chunks.pkl"))
    monkeypatch.setattr(bm25_module, "METADATA_PATH", str(index_dir / "metadata.json"))
    monkeypatch.setattr(bm25_module, "MANIFEST_PATH", str(index_dir / "manifest.json"))
    bm25_module._invalidate_cache()
    return bm25_module


def test_search_bm25_returns_empty_when_no_index_built(tmp_path, monkeypatch):
    mod = _reload_bm25_with_dir(monkeypatch, tmp_path / "bm25_index")
    results = mod.search_bm25("anything", top_k=5)
    assert results == []


def test_build_and_search_bm25_roundtrip_and_persistence(tmp_path, monkeypatch):
    index_dir = tmp_path / "bm25_index"
    mod = _reload_bm25_with_dir(monkeypatch, index_dir)

    chunks = [
        "The quick brown fox jumps over the lazy dog.",
        "Machine learning models require large datasets for training.",
        "The Groq LPU provides extremely fast language model inference.",
    ]
    metadatas = [
        {"chunk_id": f"doc1_p1_c{i}", "document_id": "doc1", "page_number": 1}
        for i in range(len(chunks))
    ]

    mod.build_bm25_index(chunks, metadatas)

    # Index files must exist on disk (survives restart).
    assert (index_dir / "corpus.pkl").exists()
    assert (index_dir / "chunks.pkl").exists()
    assert (index_dir / "metadata.json").exists()
    assert (index_dir / "manifest.json").exists()

    results = mod.search_bm25("Groq language model inference", top_k=2)
    assert len(results) >= 1
    top_meta, top_score, top_text = results[0]
    assert "Groq" in top_text
    assert top_score > 0


def test_bm25_manifest_records_document_ids(tmp_path, monkeypatch):
    index_dir = tmp_path / "bm25_index"
    mod = _reload_bm25_with_dir(monkeypatch, index_dir)

    chunks = ["alpha text", "beta text"]
    metadatas = [
        {"chunk_id": "docA_c0", "document_id": "docA"},
        {"chunk_id": "docB_c0", "document_id": "docB"},
    ]
    mod.build_bm25_index(chunks, metadatas)

    import json
    manifest = json.loads((index_dir / "manifest.json").read_text())
    assert set(manifest["document_ids"]) == {"docA", "docB"}
    assert manifest["chunk_count"] == 2


def test_bm25_in_memory_cache_reused_across_queries(tmp_path, monkeypatch):
    index_dir = tmp_path / "bm25_index"
    mod = _reload_bm25_with_dir(monkeypatch, index_dir)
    mod.build_bm25_index(["one two three"], [{"chunk_id": "c0"}])

    mod.search_bm25("one")
    first_cached_obj = mod._cached_bm25
    mod.search_bm25("two")
    # Same in-memory BM25Okapi instance reused -> not rebuilt per query.
    assert mod._cached_bm25 is first_cached_obj
