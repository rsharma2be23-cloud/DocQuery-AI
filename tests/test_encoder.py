import numpy as np

from backend.services.encoder import Encoder
from backend.services import vector_store as vs


def test_prefixes():
    e = Encoder.__new__(Encoder)
    e.batch = 1
    e.query_prefix = "query: "
    e.passage_prefix = "passage: "
    e._batch = lambda x: x
    assert e.embed_query("hi") == "query: hi"
    assert e.embed_documents(["x", "y"]) == ["passage: x", "passage: y"]


def test_collection_version():
    assert vs.version("abc", type("Encoder", (), {"key": "mini"})()) == "abc"
    assert (
        vs.version("abc", type("Encoder", (), {"key": "bge-small"})())
        == "abc_v2_bge-small"
    )


def test_onnx_encoder_normalizes_vectors():
    class Embedder:
        def embed(self, texts, **kwargs):
            for _ in texts:
                yield np.array([3, 4], dtype=np.float32)

    encoder = Encoder.__new__(Encoder)
    encoder.e5 = False
    encoder.model = Embedder()
    encoder.batch = 8
    encoder.passage_prefix = ""
    encoder.query_prefix = ""
    assert encoder.embed_documents([]) == []
    assert np.allclose(encoder.embed_query("test"), [0.6, 0.8])
    assert np.allclose(encoder.embed_documents(["test"]), [[0.6, 0.8]])
