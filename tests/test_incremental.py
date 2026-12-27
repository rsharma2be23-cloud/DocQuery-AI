from pathlib import Path

from backend.services import dense_build, vector_store
from backend.services.scope import generation


def test_reuse_requires_identical_indexed_text_and_publishes_only_current_ids(
    tmp_path, monkeypatch
):
    embedded = []

    class Encoder:
        name = "fake"
        revision = "test"

        def embed_documents(self, texts):
            embedded.extend(texts)
            return [[float(len(text)), 1] for text in texts]

        def embed_query(self, query):
            return self.embed_documents([query])[0]

    model = Encoder()
    monkeypatch.setattr(vector_store, "get_embedding_model", lambda: model)
    previous = tmp_path / "previous"
    with generation(previous):
        dense_build.build(
            ["keep", "change", "deleted"],
            [{"chunk_id": key} for key in ("a", "b", "c")],
            ["keep", "old prefix change", "deleted"],
        )
    current = tmp_path / "current"
    embedded.clear()
    with generation(current):
        stats = dense_build.build(
            ["keep", "change", "inserted"],
            [{"chunk_id": key} for key in ("a", "b", "d")],
            ["keep", "new prefix change", "inserted"],
            previous / Path(vector_store.DB_DIR).name,
        )
        store = vector_store.handle(
            str(current / Path(vector_store.DB_DIR).name),
            vector_store.CHROMA_COLLECTION_NAME,
            model,
        )
    assert embedded == ["new prefix change", "inserted"]
    assert stats["reused_vectors"] == 1
    records = store.get(include=["documents"])
    assert dict(zip(records["ids"], records["documents"])) == {
        "a": "keep",
        "b": "change",
        "d": "inserted",
    }
