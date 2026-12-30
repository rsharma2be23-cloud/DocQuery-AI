"""Matched L4 FP16 validation against the saved DirectML FP32 ordering."""

import numpy as np
import torch
from backend.services.inference import PairScorer
from evaluation.phase3 import read, digest, workload
from evaluation.phase3.splits import partitions
from evaluation.phase4x import ROOT as X, REPORT as XR, stats
from evaluation.phase2 import timed, peak
from .common import sample, summarize, mean, delta
from . import publish


def pools(split):
    if split == "finance":
        for r in read(XR / "gpu-fiqa.json")["rows"]:
            c = read(X / "confirm-pool" / (r["id"] + ".json"))
            yield c, c["ids"], c["texts"], r["ids"], r["ms"]
    else:
        docs = workload("nfcorpus" if split == "external" else "scifact")[0]
        for row in sample(partitions()[split], 48):
            r = read(X / ("gpu4-" + split) / (row["id"] + ".json"))
            ids = [x["chunk_id"] for x in r["info"]["rrf_results"][:20]]
            yield row, ids, [docs[k] for k in ids], r["ids"], r["stages"]["rerank"]


def run():
    torch.set_num_threads(2)
    model, init = timed(lambda: PairScorer("L4-cuda"))
    _, cold = timed(lambda: model.predict([("warm", "up")]))
    result = dict(
        init_ms=init,
        first_ms=cold,
        weights=model.size,
        batch=model.batch,
        torch=str(torch.__version__),
    )
    for split in ("validation", "external", "finance"):
        rows = []
        base = []
        gpu = []
        times = []
        prior = []
        keys = []
        for row, ids, texts, old, ms in pools(split):
            pairs = [(row["question"], t) for t in texts]
            values, t = timed(lambda: model.predict(pairs))
            order = [ids[i] for i in np.argsort(-values, kind="stable")[:10]]
            gpu.append(order)
            base.append(old)
            prior.append(ms)
            times.append(t)
            keys.append(ids)
            rows.append(row)
        a = summarize(rows, base)
        b = summarize(rows, gpu)
        result[split] = dict(
            n=len(rows),
            signature=digest([rows, keys]),
            fp32=mean(a),
            fp16=mean(b),
            paired=delta(a, b),
            fp16_ms=stats(times),
            prior_ms=stats(prior),
            top1_same=sum(x[0] == y[0] for x, y in zip(base, gpu)),
            overlap10=np.mean(
                [len(set(x) & set(y)) / len(x) for x, y in zip(base, gpu)]
            ),
            peak_bytes=peak(),
            gpu_peak=torch.cuda.max_memory_allocated(),
        )
        print(
            split,
            mean(a)["ndcg@10"],
            mean(b)["ndcg@10"],
            stats(times)["p95"],
            flush=True,
        )
    publish("gpu", result)


if __name__ == "__main__":
    run()
