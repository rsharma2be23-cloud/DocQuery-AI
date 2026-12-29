"""Check paired order and numerical compatibility only for the same L2 checkpoint."""

import numpy as np
from . import REPORT, publish
from evaluation.phase3 import read


def compare(ref, other):
    assert [x["id"] for x in ref] == [x["id"] for x in other]
    delta = []
    for a, b in zip(ref, other, strict=True):
        assert set(a["ids"]) == set(b["ids"])
        delta.extend(abs(np.asarray(a["raw"]) - b["raw"]))
    return dict(
        max_abs=float(max(delta)),
        mean_abs=float(np.mean(delta)),
        top1=float(np.mean([a["ids"][0] == b["ids"][0] for a, b in zip(ref, other)])),
        overlap10=float(
            np.mean(
                [
                    len(set(a["ids"][:10]) & set(b["ids"][:10])) / len(a["ids"][:10])
                    for a, b in zip(ref, other)
                ]
            )
        ),
        exact_order=sum(a["ids"] == b["ids"] for a, b in zip(ref, other)),
    )


if __name__ == "__main__":
    runs = {
        k: v["rows"]
        for path in ("cpu", "gpu", "pytorch")
        for k, v in read(REPORT / (path + ".json"))["results"].items()
    }
    result = {
        k: compare(runs["L2-fp32"], runs[k])
        for k in ("L2-int8", "L2-openvino", "torch", "dml")
    }
    publish("agreement", result)
    print(result)
