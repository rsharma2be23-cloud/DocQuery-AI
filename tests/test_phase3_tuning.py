from argparse import Namespace
import numpy as np
from evaluation.phase3 import finetune as ft


def test_checkpoint_and_resume(tmp_path, monkeypatch):
    monkeypatch.setattr(ft, "ROOT", tmp_path)
    x = np.random.default_rng(4).normal(size=(3, 384)).astype("float32")
    x /= np.linalg.norm(x, axis=1, keepdims=True)
    monkeypatch.setattr(ft, "queries", lambda *args: x[:1])
    data = {"q": {"positive": ["b"], "hard": {"c": "dense"}}}
    rows = [{"id": "q", "gold": ["b"]}]

    def run(n):
        return ft.train(
            "hard",
            data,
            dict(fit=rows, validation=rows),
            dict.fromkeys("abc"),
            x,
            "rev",
            Namespace(batch=1, lr=0.00025, epochs=n),
        )

    _, a = run(1)
    w, b = run(2)
    assert len(b["history"]) == 2 and b["history"][:1] == a["history"]
    assert not np.allclose(w.numpy(), np.eye(384))
    assert np.allclose(np.linalg.norm(ft.project(x, w), axis=1), 1)
    assert run(2)[1] == b


def test_unseen_and_index_versions():
    report = ft.read(ft.REPORT / "embeddings.json")
    assert (
        len(
            {
                r["index"]
                for split in ("held", "external")
                for r in report[split].values()
            }
        )
        == 6
    )
    assert report["held"]["hard"]["unseen"]["n"] < report["held"]["hard"]["n"]
    assert (
        report["models"]["hard"]["best_epoch"]
        == max(
            report["models"]["hard"]["history"],
            key=lambda x: x["validation"]["ndcg@10"],
        )["epoch"]
    )
