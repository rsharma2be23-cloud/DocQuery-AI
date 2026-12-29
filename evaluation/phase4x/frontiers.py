"""Paired query bootstrap, selection integrity, attribution and Pareto sets."""

import numpy as np
from evaluation.phase3 import read
from . import REPORT, ROOT, publish
from .select import frontier, select, METRICS


def paired(base, trial):
    assert [r["id"] for r in base] == [r["id"] for r in trial]
    rng = np.random.default_rng(43)
    res = {}
    for key in METRICS:
        delta = np.array(
            [b["scores"][key] - a["scores"][key] for a, b in zip(base, trial)]
        )
        est = rng.choice(delta, size=(5000, len(delta)), replace=True).mean(axis=1)
        res[key] = dict(
            delta=float(delta.mean()),
            interval=np.percentile(est, [2.5, 97.5]).tolist(),
            wins=int(sum(delta > 0)),
            losses=int(sum(delta < 0)),
        )
    return res


def main():
    def data(key):
        return read(REPORT / (key + ".json"))

    assert data("selection") == select()
    out = {}
    for split in ("validation", "external", "fiqa"):
        groups = data("rank-" + split)
        reference = groups["rows"]["full"]
        gpu = data("gpu-fiqa" if split == "fiqa" else "gpu4-" + split)
        live_ref = reference if split == "fiqa" else data("clean2-" + split)["rows"]
        checks = {
            k: paired(reference, rows)
            for k, rows in groups["rows"].items()
            if k != "full"
        }
        checks["gpu4"] = paired(live_ref, gpu["rows"])
        diag = groups["diagnostics"]
        checks["diagnostics"] = {
            k: float(np.mean([r[k] for r in diag]))
            if k.endswith("recall")
            else sum(r[k] for r in diag)
            for k in (
                "candidate_recall",
                "kept_recall",
                "pruned",
                "pruned_top10",
                "cascade_loss",
                "rescues",
                "rrf_bypass_loss",
            )
        }
        if split != "fiqa":
            other = data("tuned4-" + split)["rows"]
            checks["thread_sensitivity"] = dict(
                changed_ids=sum(a["ids"] != b["ids"] for a, b in zip(live_ref, other)),
                changed_metrics=sum(
                    a["scores"] != b["scores"] for a, b in zip(live_ref, other)
                ),
            )
        out[split] = checks
    index = data("indexes")["results"]
    vectors = {
        k: [v["quality"][m] for m in METRICS]
        + [v["exact10"], -v["ms"]["p95"], -v["index_bytes"]]
        for k, v in index.items()
    }
    generation = data("qwen")["overall"]
    gen = {
        k: [
            v["correct"],
            v["complete"],
            v["abstention_f1"],
            -v["input_tokens"],
            -v["ms"]["p95"],
        ]
        for k, v in generation.items()
    }
    http = {
        name + "-" + k: [v["qps"], -v["p95"], -v["peak_bytes"]]
        for name in ("http-serial", "http-shared", "http-final", "http-gpu")
        for k, v in data(name)["cases"].items()
        if k.startswith("retrieve")
    }
    out["frontiers"] = dict(
        live=select()["live_frontier"],
        vectors=frontier(vectors),
        generation=frontier(gen),
        concurrent=frontier(http),
        highest_qps=max(http, key=lambda k: http[k][0]),
    )
    training = read(ROOT / "students.json")
    out["training"] = {k: v for k, v in training.items() if k != "weights"}
    out["confirmation"] = read(ROOT / "finance.json")
    publish("frontiers", out)
    print(out["frontiers"])


if __name__ == "__main__":
    main()
