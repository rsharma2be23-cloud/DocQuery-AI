"""FAISS volume test. Real vectors first, perturbed copies above 10k."""

import sys
import numpy as np
import faiss
from backend.services.vector_store import get_embedding_model
from backend.services.inference import PairScorer
from evaluation.phase4x import stats
from evaluation.phase3.splits import partitions
from evaluation.phase3 import digest
from evaluation.phase2 import timed, peak
from .common import sample
from .store import sources
from . import ROOT, publish


def run(n):
    faiss.omp_set_num_threads(2)
    texts, base = sources(min(n, 10000))
    rng = np.random.default_rng(43)
    x = np.empty((n + 100, base.shape[1]), dtype="f")
    x[: len(base)] = base
    for i in range(len(base), len(x), 1000):
        block = x[i : i + 1000]
        block[:] = base[
            np.arange(i, i + len(block)) % len(base)
        ] + 0.01 * rng.standard_normal(block.shape, dtype="f")
        faiss.normalize_L2(block)
    queries = [r["question"] for r in sample(partitions()["external"], 32)]
    enc = get_embedding_model()
    scorer = PairScorer("L2-int8")
    index = faiss.IndexHNSWFlat(x.shape[1], 16, faiss.METRIC_INNER_PRODUCT)
    index.hnsw.efConstruction = 64
    index.hnsw.efSearch = 64

    def build():
        for i in range(0, n, 1000):
            index.add(x[i : min(n, i + 1000)])

    _, ms = timed(build)
    dest = ROOT / f"hnsw-{n}.idx"
    faiss.write_index(index, str(dest))
    q = np.array([enc.embed_query(t) for t in queries], dtype="f")
    exact = faiss.IndexFlatIP(x.shape[1])
    exact.add(x[:n])
    truth = exact.search(q, 10)[1]
    del exact
    index.search(q[:1], 20)
    hits = []
    ann = []
    for _ in range(3):
        for i, v in enumerate(q):
            ids, t = timed(lambda: index.search(v[None, :], 20)[1][0])
            ann.append(t)
            hits.append(len(set(ids[:10]) & set(truth[i])) / 10)

    def search(text):
        v = np.array([enc.embed_query(text)], dtype="f")
        ids = index.search(v, 20)[1][0]
        pairs = [(text, texts[j % len(base)]) for j in ids]
        return ids[np.argsort(-scorer.predict(pairs))[:10]]

    search(queries[0])
    full = [timed(lambda: search(t))[1] for t in queries[:16]]
    _, update = timed(lambda: index.add(x[n:]))
    assert index.ntotal == n + 100
    result = dict(
        n=n,
        real=len(base),
        signature=digest([texts, queries]),
        peak_bytes=peak(),
        index_bytes=dest.stat().st_size,
        build_ms=ms,
        passages_s=n * 1000 / ms,
        append100_ms=update,
        append_s=100000 / update,
        ann_ms=stats(ann),
        ann_qps=1000 / np.mean(ann),
        overlap10=np.mean(hits),
        dense_rerank_ms=stats(full),
        dense_rerank_qps=1000 / np.mean(full),
    )
    print(n, ms, result["ann_ms"]["p95"], result["dense_rerank_ms"]["p95"], flush=True)
    publish("hnsw" + str(n), result)


if __name__ == "__main__":
    run(int(sys.argv[1]))
