from pathlib import Path
from types import SimpleNamespace
import pytest
from langchain_core.documents import Document
from backend.services import bm25, ingest, retrieval, vector_store, generator
from backend.services.scope import generation
from backend.services.rrf import rrf_merge


def test_snapshot_order_cleanup_and_rollback(tmp_path, monkeypatch):
    monkeypatch.setattr(ingest.config, "DATA_DIR", str(tmp_path))
    seen = []

    def parse(path, *, checkpoint=lambda: None):
        checkpoint()
        seen.append(Path(path))
        return (
            [{"page_num": 1, "text": "example", "section": "heading"}],
            [],
            {"document_id": Path(path).read_text()},
        )

    monkeypatch.setattr(ingest, "extract_text_and_images", parse)
    monkeypatch.setattr(ingest, "segments", lambda t: [(t, 0, len(t), None)])
    monkeypatch.setattr(ingest.vision, "describe_document_images", lambda *_: [])
    monkeypatch.setattr(ingest.dense_build, "build", lambda *_: {})
    a, b = [
        SimpleNamespace(name=n + ".pdf", getvalue=lambda n=n: n.encode()) for n in "ab"
    ]
    first = ingest.prepare([a, b, a])
    other = ingest.prepare([b, a])
    assert first["active_documents"] == ["a.pdf", "b.pdf"]
    m = first["all_metadatas"][0]
    assert m == other["all_metadatas"][1]
    assert m["document_name"] == "a.pdf" and m["start"] == 0 and m["end"] == 7
    assert m["page_id"] == "a_p1" and m["section"] == "heading"

    def failed_build(*_):
        raise RuntimeError("simulated vector build failure")

    monkeypatch.setattr(ingest.dense_build, "build", failed_build)
    with pytest.raises(RuntimeError):
        ingest.prepare([a])
    monkeypatch.setattr(ingest, "segments", lambda _: [])
    with pytest.raises(ValueError):
        ingest.prepare([a])
    assert not any(p.exists() for p in seen)
    with generation(first["index_directory"]):
        assert bm25._load_index()[1][0]["document_id"] == "a"
        with generation(other["index_directory"]):
            assert bm25._load_index()[1][0]["document_id"] == "b"
        assert bm25._load_index()[1][0]["document_id"] == "a"
        assert all(p.suffix == ".json" for p in bm25.paths())
        bm25.paths()[1].write_text("[]")
        assert bm25.search_bm25("query") == [] and bm25.failure.get()


def test_comparison_and_failures(monkeypatch):
    a, b = [
        Document(
            page_content="same", metadata={"document_id": n, "document_name": "paper"}
        )
        for n in "ab"
    ]
    monkeypatch.setattr(
        retrieval, "hybrid_search_with_diagnostics", lambda q, k: ([a][:k], {})
    )
    monkeypatch.setattr(retrieval, "search_vector_db", lambda q, k, document_id: [b])
    docs, info = retrieval.comparison_search("x", ["a", "b"])
    assert docs == [a, b] and not retrieval.retrieval_warning(info)
    assert len(generator._build_grouped_context(docs)[1]) == 2
    monkeypatch.setattr(retrieval, "search_vector_db", lambda *a, **kw: [])
    assert retrieval.retrieval_warning(retrieval.comparison_search("x", ["a", "b"])[1])
    assert retrieval.retrieval_warning({"dense_error": "down", "bm25_error": "down"})


def test_dense_distance_and_ties(monkeypatch):
    monkeypatch.setattr(vector_store, "get_embedding_model", object)
    monkeypatch.setattr(
        vector_store,
        "Chroma",
        lambda **kw: SimpleNamespace(
            similarity_search_with_score=lambda *a, **kw: [
                (Document(page_content="x"), 0.25)
            ]
        ),
    )
    assert vector_store.search_vector_db("x")[0].metadata["dense_distance"] == 0.25
    a, b = [({"chunk_id": n}, 1, n) for n in "ab"]
    assert rrf_merge([b], [a])[0][2] == "a"
