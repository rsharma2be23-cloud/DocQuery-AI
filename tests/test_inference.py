import numpy as np
from threading import Lock
from types import SimpleNamespace
from backend.services.inference import PairScorer


def test_restore_order_and_padding():
    model = PairScorer.__new__(PairScorer)
    model.limit = 8
    model.batch = 2
    model.lock = Lock()
    model.tokenizer = SimpleNamespace(
        encode_batch=lambda pairs: [
            SimpleNamespace(ids=[n] * n, type_ids=[0] * n) for n in pairs
        ]
    )
    shapes = []

    def run(inputs):
        shapes.append(inputs["input_ids"].shape)
        return np.sum(inputs["attention_mask"], axis=1)

    model.run = run
    assert list(model.predict([5, 1, 3])) == [5, 1, 3]
    assert shapes == [(2, 3), (1, 5)]


def test_real_pair_regression_when_exported():
    from backend.services.inference import ROOT
    import pytest

    if not (ROOT / "L6" / "export.json").exists():
        pytest.skip("Run the optional local ONNX export first")
    fp = PairScorer("L6-fp32")
    quant = PairScorer("L6-int8")
    pairs = [("bird", "bird species"), ("bird", "snowfall " * 700)]
    assert len(fp.tokenizer.encode(*pairs[1]).ids) == 512
    scores = fp.predict(pairs)
    assert np.argmax(scores) == np.argmax(quant.predict(pairs))
    assert np.max(abs(scores - quant.predict(pairs))) < 2
