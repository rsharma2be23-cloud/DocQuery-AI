"""Score exactly the saved FiQA pool with the fixed GPU finalist."""

import numpy as np
from evaluation.phase2 import timed, peak
from evaluation.phase3 import read, save, metrics, digest
from . import ROOT, REPORT, publish, stats
from .models import ranker
from .tournament import average


def run():
    engine = read(REPORT / "selection.json")["gpu"]
    model = ranker(engine)
    assert model.session.get_providers()[0] == "DmlExecutionProvider"
    results = []
    for key in read(ROOT / "finance.json")["selected_ids"]:
        item = read(ROOT / "confirm-pool" / (key + ".json"))
        pairs = [(item["question"], t) for t in item["texts"]]
        path = ROOT / "confirm-scores" / (digest([engine, pairs]) + ".json")
        if not path.exists():
            values, ms = timed(lambda: model.predict(pairs))
            order = [item["ids"][j] for j in np.argsort(-values, kind="stable")]
            save(path, dict(id=key, ms=ms, ids=order[:10], scores=metrics(order, item)))
        results.append(read(path))
    result = dict(
        engine=engine,
        quality=average([r["scores"] for r in results]),
        rows=results,
        ms=stats([r["ms"] for r in results]),
        peak_bytes=peak(),
    )
    publish("gpu-fiqa", result)
    print(result["quality"], result["ms"])


if __name__ == "__main__":
    run()
