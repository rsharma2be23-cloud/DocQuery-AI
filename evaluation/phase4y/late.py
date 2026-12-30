"""Compressed candidate-token cache and online segmented MaxSim, no gold-based routing."""

import string
from collections import defaultdict
import numpy as np
from evaluation.phase2 import timed, peak
from evaluation.phase3 import workload, read, digest
from evaluation.phase3.splits import partitions
from evaluation.phase4x import ROOT as X, stats
from evaluation.phase4x.models import Tokens
from .common import sample, summarize, mean, delta
from . import ROOT, publish


def pack(values):
    return np.rint(127 * np.clip(values, -1, 1)).astype("i1")


def maxsim(q, docs):
    starts = np.cumsum([0] + [len(x) for x in docs[:-1]])
    sim = q @ np.vstack(docs).astype("f").T
    return np.maximum.reduceat(sim, starts, axis=1).sum(0) / 127


def run(name, split):
    rows = sample(partitions()[split], 48)
    docs = workload(name)[0]
    profiles = {
        label: [read(X / (label + "-" + split) / (r["id"] + ".json")) for r in rows]
        for label in ("tuned4", "gpu4")
    }

    def pools(label):
        return [
            [x["chunk_id"] for x in r["info"]["rrf_results"][:20]]
            for r in profiles[label]
        ]

    pools4 = pools("tuned4")
    matched = [i for i, (a, b) in enumerate(zip(pools4, pools("gpu4"))) if a == b]
    rows = [rows[i] for i in matched]
    for label in profiles:
        profiles[label] = [profiles[label][i] for i in matched]
    pools4 = pools("tuned4")
    return benchmark(rows, docs, profiles, pools4, name)


def finance():
    from evaluation.phase4x import REPORT as XR

    rows = [
        read(X / "confirm-pool" / (k + ".json"))
        for k in read(X / "finance.json")["selected_ids"]
    ]
    docs = {k: t for r in rows for k, t in zip(r["ids"], r["texts"])}
    profiles = {
        "gpu4": read(XR / "gpu-fiqa.json")["rows"],
        "tuned4": read(XR / "rank-fiqa.json")["rows"]["full"],
    }
    assert read(XR / "selection.json")["arms"]["full"] == "L2-int8"
    for records in profiles.values():
        for r, v in zip(rows, records, strict=True):
            assert v["id"] == r["id"] and set(v["ids"]) <= set(r["ids"])
            v["stages"] = {"rerank": v["ms"]}
    return benchmark(rows, docs, profiles, [r["ids"] for r in rows], "finance")


def benchmark(rows, docs, profiles, pools4, name):
    keys = sorted({k for pool in pools4 for k in pool})
    model = Tokens("col", 127, 4)
    model.skip = {model.tok.token_to_id(t) for t in string.punctuation}
    index = {}
    total = 0
    for i in range(0, len(keys), 32):
        chunk = keys[i : i + 32]
        texts = [docs[k] for k in chunk]
        path = ROOT / ("col127-" + digest(texts) + ".npz")
        if not path.exists():
            block, ms = timed(lambda: [pack(a) for a in model.encode(texts, marker=2)])
            temp = path.with_suffix(".tmp.npz")
            np.savez(
                temp, x=np.vstack(block), ptr=np.cumsum([len(a) for a in block]), ms=ms
            )
            temp.replace(path)
        with np.load(path) as z:
            index.update(zip(chunk, np.split(z["x"], z["ptr"][:-1]), strict=True))
            total += float(z["ms"])
    orders = defaultdict(list)
    times = defaultdict(list)
    fallback = 0
    for i, (r, pool) in enumerate(zip(rows, pools4)):

        def score():
            q = model.encode([r["question"]], marker=1)[0]
            scores = maxsim(q, [index[k] for k in pool]) / len(q)
            ranking = np.argsort(-scores, kind="stable")
            return [pool[j] for j in ranking], float(
                scores[ranking[0]] - scores[ranking[1]]
            )

        (rank, gap), cost = timed(score)
        orders["maxsim"].append(rank[:10])
        times["maxsim"].append(cost)
        for label, records in profiles.items():
            orders[label].append(records[i]["ids"])
            times[label].append(records[i]["stages"]["rerank"])
        use = gap < 0.03
        fallback += int(use)
        orders["cascade"].append(orders["gpu4"][-1] if use else rank[:10])
        times["cascade"].append(cost + (times["gpu4"][-1] if use else 0))
    ref = summarize(rows, orders["tuned4"])
    result = {}
    for k, ranks in orders.items():
        scores = summarize(rows, ranks)
        result[k] = dict(
            ms=stats(times[k]), quality=mean(scores), paired=delta(ref, scores)
        )
        print(
            name, k, result[k]["quality"]["ndcg@10"], result[k]["ms"]["p95"], flush=True
        )
    return dict(
        n=len(rows),
        indexed=len(keys),
        fingerprint=digest([rows, pools4]),
        bytes=sum(v.nbytes for v in index.values()) + 8 * (len(keys) + 1),
        build_ms=total,
        docs_s=len(keys) * 1000 / total,
        fallback=fallback,
        peak_bytes=peak(),
        arms=result,
    )


if __name__ == "__main__":
    import sys

    if "finance" in sys.argv:
        publish("late-finance", finance())
    else:
        publish(
            "late",
            {
                s: run(n, s)
                for n, s in [("nfcorpus", "external"), ("scifact", "validation")]
            },
        )
