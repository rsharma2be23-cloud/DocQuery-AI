"""Validate the optional fusion mode against actual Chroma and BM25 retrieval."""

import os
from evaluation.phase3 import ROOT, read, digest
from evaluation.phase2 import timed
from evaluation.phase3.splits import partitions
from evaluation.phase4x import stats
from backend.services.retrieval import (
    hybrid_search_with_diagnostics as search,
    retrieval_warning,
    SearchOptions,
)
from backend.services.scope import generation
from .common import summarize, delta, mean
from . import publish


def run(name, split):
    rows = partitions()[split]
    opt = SearchOptions.from_env()
    assert opt.fusion == "agreement" and os.environ["RAG_CACHE"] == "off"
    arms = {"control": SearchOptions(), "agreement": opt}
    ranks = {k: [] for k in arms}
    times = {k: [] for k in arms}
    with generation(read(ROOT / name / "ready.json")["directory"]):
        for i, r in enumerate([rows[0]] + rows):
            for k in list(arms)[:: 1 if i % 2 else -1]:
                (_, info), ms = timed(
                    lambda: search(r["question"], 20, rerank=False, options=arms[k])
                )
                assert not retrieval_warning(info)
                if i:
                    times[k].append(ms)
                    ranks[k].append([d["chunk_id"] for d in info["rrf_results"][:20]])
    result = dict(n=len(rows), signature=digest(rows))
    for k in arms:
        scores = summarize(rows, ranks[k])
        if k == "control":
            ref = scores
        result[k] = dict(
            ms=stats(times[k]), quality=mean(scores), paired=delta(ref, scores)
        )
        print(
            name,
            k,
            result[k]["quality"]["ndcg@10"],
            result[k]["quality"]["recall@20"],
            flush=True,
        )
    return result


if __name__ == "__main__":
    publish(
        "agreement",
        {
            s: run(n, s)
            for n, s in [("nfcorpus", "external"), ("scifact", "validation")]
        },
    )
