"""Full-corpus search. Cost is summed branch time plus fusion, excluding startup."""

from collections import defaultdict
import sys
import numpy as np
from evaluation.phase4x import ROOT as X, stats
from evaluation.phase4x.branches import matrix, lexical, top, fuse
from evaluation.phase4x.neural import sparse_index, size
from evaluation.phase4x.data import finance, vectors
from evaluation.phase2 import timed, peak
from evaluation.phase3 import digest
from evaluation.phase3.splits import partitions
from backend.services.vector_store import get_embedding_model
from .common import summarize, mean, delta, sample
from . import publish


def inverted(index, q):
    # Touch only vocabulary postings present in the query.
    return np.asarray(index[:, q.indices] @ q.data).ravel()


def blend(lists):
    # Put less weight on a noisy lexical branch with no top ten agreement.
    d, b = lists[:2]
    w = 0.35 if set(d[:10]).isdisjoint(b[:10]) else 0.8
    return fuse(lists, [1, w] + [1] * (len(lists) - 2), damping=10)


def run(name):
    if name == "finance":
        docs, rows, _ = finance()
        x, _ = vectors(list(docs.values()), "fiqa-index")
    else:
        docs, x = matrix(name)
        rows = sample(
            partitions()["external" if name == "nfcorpus" else "validation"], 323
        )
    texts = list(docs.values())
    keys = list(docs)
    model = get_embedding_model()
    _, ms = timed(lambda: model.embed_documents(texts[:32]))
    bm, build = timed(lambda: lexical(texts, "bm25s"))
    index = {
        "d": dict(bytes=x.nbytes, sample_n=32, docs_s=32000 / ms),
        "b": dict(
            bytes=sum(
                p.stat().st_size for p in (X / ("bm25-" + digest(texts)[:12])).iterdir()
            ),
            docs_s=len(keys) * 1000 / build,
            ms=build,
        ),
    }
    branches = {"d": lambda q: x @ np.asarray(model.embed_query(q), dtype="f"), "b": bm}
    arms = {"control": "db", "adaptive": "db"}
    if name == "nfcorpus":
        enc, mat, ms = sparse_index(texts, "sparsefp")
        assert mat.has_canonical_format and mat.getnnz(axis=1).min() > 0
        index["s"] = dict(
            bytes=size(mat), docs_s=len(keys) * 1000 / ms, ms=ms, nnz=int(mat.nnz)
        )
        branches["s"] = lambda q: inverted(mat, enc(q, 32))
        arms.update(sparse="s", semantic="ds", triple="dbs", adaptive3="dbs")
    orders = defaultdict(list)
    lat = defaultdict(list)
    for row in rows:
        q = row["question"]
        ranks = {k: timed(lambda: top(f(q), 100)) for k, f in branches.items()}
        for a, c in arms.items():
            depth = 100 if a.startswith("adaptive") else 15
            lists = [ranks[k][0][:depth] for k in c]
            result, cost = timed(
                lambda: blend(lists) if a.startswith("adaptive") else fuse(lists)
            )
            orders[a].append([keys[j] for j in result])
            lat[a].append(cost + sum(ranks[k][1] for k in c))
    reports = {}
    for a, c in arms.items():
        scores = summarize(rows, orders[a])
        if a == "control":
            ref = scores
        reports[a] = dict(
            branches=c,
            quality=mean(scores),
            paired=delta(ref, scores),
            ms=stats(lat[a]),
            bytes=sum(index[k]["bytes"] for k in c),
        )
        print(
            name,
            a,
            *[round(reports[a]["quality"][k], 4) for k in ["ndcg@10", "recall@20"]],
            flush=True,
        )
    publish(
        "pool-" + name,
        dict(
            n=len(rows),
            docs=len(keys),
            fingerprint=digest([docs, rows]),
            index=index,
            peak_bytes=peak(),
            arms=reports,
        ),
    )


if __name__ == "__main__":
    run(sys.argv[1])
