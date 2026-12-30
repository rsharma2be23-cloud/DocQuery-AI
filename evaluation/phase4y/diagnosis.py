"""Replay the shipped ranking errors. Also query deeper pools without reranking."""

from collections import Counter
import json
import os
from unittest.mock import patch
from backend.answers import citation
from backend.services import telemetry, vector_store
from backend.services.scope import generation
from backend.services.retrieval import (
    hybrid_search_with_diagnostics as search,
    SearchOptions,
    retrieval_warning,
)
from evaluation.phase2 import timed
from evaluation.phase3 import ROOT as P3, digest, read, workload
from evaluation.phase3.splits import partitions
from evaluation.phase4x import ROOT as X, stats
from .common import sample, summarize, mean
from . import publish


def profile(rows):
    model = vector_store.get_embedding_model()
    embed = model.embed_query

    def traced(q):
        with telemetry.stage("encode_only"):
            return embed(q)

    stages = Counter()
    token = telemetry.sink.set(
        lambda key, seconds, items: (
            stages.update({key: seconds * 1000}) if seconds else None
        )
    )

    def run(q):
        docs, info = search(q, k=10)
        assert info["reranker_used"] and not retrieval_warning(info)
        with telemetry.stage("citations"):
            data = [dict(text=d.page_content, citation=citation(d)) for d in docs]
        with telemetry.stage("json"):
            return json.dumps(data).encode()

    values = []
    try:
        with patch.object(model, "embed_query", traced):
            _, first = timed(lambda: run(rows[0]["question"]))
            for r in rows[:12]:
                stages.clear()
                _, ms = timed(lambda: run(r["question"]))
                values.append(
                    dict(
                        stages,
                        total=ms,
                        ann_plus_fetch=stages["dense"] - stages["encode_only"],
                        prep_residual=stages["rerank"]
                        - stages["pair_batch"]
                        - stages["pair_tokenize"],
                    )
                )
    finally:
        telemetry.sink.reset(token)
    return dict(
        first_ms=first, warm={k: stats([v[k] for v in values]) for k in values[0]}
    )


def ids(info, key):
    return [v["chunk_id"] for v in info[key + "_results"]]


def run(name, split):
    rows = sample(partitions()[split], 48)
    docs = workload(name)[0]
    shallow = []
    wide = []
    final = []
    counts = Counter()
    cases = {}
    with generation(read(P3 / name / "ready.json")["directory"]):
        timings = profile(rows)
        for r in rows:
            old = read(X / ("tuned4-" + split) / (r["id"] + ".json"))
            q = r["question"]
            info = old["info"]
            assert info["query"] == q
            pool = ids(info, "rrf")[:20]
            g = set(r["gold"])
            d, b = [set(ids(info, k)) for k in ("dense", "bm25")]
            _, more = search(q, k=100, rerank=False, options=SearchOptions(100, 100))
            assert not retrieval_warning(more)
            shallow.append(pool)
            wide.append(ids(more, "rrf")[:100])
            final.append(old["ids"])
            words = set(q.lower().split())
            events = dict(
                no_gold20=g.isdisjoint(pool),
                rank_loss=not g.isdisjoint(pool) and g.isdisjoint(old["ids"]),
                lexical_only=bool(g & b) and not g & d,
                dense_only=bool(g & d) and not g & b,
                zero_lex_overlap=all(
                    words.isdisjoint(docs[k].lower().split()) for k in g
                ),
                short_query=len(words) <= 3,
                tail_only=any(
                    words.isdisjoint(docs[k].lower().split()[:128])
                    and not words.isdisjoint(docs[k].lower().split()[128:])
                    for k in g
                ),
            )
            for k, v in events.items():
                counts[k] += int(v)
                if v:
                    cases.setdefault(k, r["id"])
    return dict(
        signature=digest([docs, rows]),
        n=len(rows),
        errors=counts,
        first_example=cases,
        shipped_pool=mean(summarize(rows, shallow)),
        deep_pool=mean(summarize(rows, wide)),
        final10=mean(summarize(rows, final)),
        timing=timings,
    )


if __name__ == "__main__":
    assert os.environ["RAG_CACHE"] == "off"
    publish(
        "diagnosis",
        {
            s: run(n, s)
            for n, s in [("nfcorpus", "external"), ("scifact", "validation")]
        },
    )
