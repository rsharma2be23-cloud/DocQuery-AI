from backend.services import bm25
from backend.services.scope import generation


def test_residency_bounded_and_scoped(tmp_path, monkeypatch):
    monkeypatch.setenv("RAG_LEXICAL_RESIDENCY", "multi")
    for i in range(6):
        with generation(tmp_path / str(i)):
            bm25.build_bm25_index(
                [f"test {i}", "example", "other"], [{"document_id": str(i)}] * 3
            )
    for i in range(6):
        with generation(tmp_path / str(i)):
            for _ in range(2):
                assert bm25.search_bm25("test")[0][2] == f"test {i}"
    assert bm25._resident.stats()["entries"] == 5
    with generation(tmp_path / "4"):
        bm25._invalidate_cache(bm25.paths()[0].parent)
    assert bm25._resident.stats()["entries"] == 4
    with generation(tmp_path / "5"):
        hits = bm25._resident.stats()["hits"]
        assert bm25.search_bm25("test")[0][2] == "test 5"
        assert bm25._resident.stats()["hits"] == hits + 1
    with generation(tmp_path / "5"):
        bm25.paths()[-1].write_text("{}", encoding="utf8")
        assert not bm25.search_bm25("test")
    bm25._invalidate_cache()
    assert not bm25._resident.stats()["entries"]
