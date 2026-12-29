"""Bounded missing-title rescue and complete supporting-document evaluation."""

import re
from collections import defaultdict
import numpy as np
from evaluation.phase3 import ROOT as P3, read, metrics, digest
from evaluation.phase3.entity_graph import graph, candidates
from evaluation.phase2 import timed
from backend.services.vector_store import get_embedding_model
from . import stats, publish
from .branches import lexical, top, fuse
from .tournament import average
from .data import vectors


def expand(q, rank, edges, articles):
    def terms(x):
        return set(re.findall(r"\w{4,}", x.casefold()))

    seen = set(rank[:3])
    neighbors = {v for k in rank[:3] for v in edges.get(k, [])[:4]} - seen
    if not neighbors:
        return rank
    words = terms(q)

    def strength(k):
        return len(terms(k) & words) * 2 + len(terms(articles[k]) & words)

    ordered = sorted(neighbors, key=lambda k: (-strength(k), k))
    links = [k for k in ordered if strength(k) > 0][:2]
    return list(dict.fromkeys(rank[:3] + links + rank[3:]))


def main():
    rows = [item["row"] for item in read(P3 / "hotpot-dev24.json")["rows"]]
    articles = {}
    for item in rows:
        c = item["context"]
        for title, sentences in zip(c["title"], c["sentences"]):
            articles.setdefault(title, " ".join(sentences))
    keys = list(articles)
    texts = [k + ". " + articles[k] for k in keys]
    x, _ = vectors(texts, "bridges")
    model = get_embedding_model()
    search = lexical(texts, "technical")
    edges = graph(articles)

    def retrieve(q):
        return [
            keys[i]
            for i in fuse(
                [top(x @ np.array(model.embed_query(q), dtype="f")), top(search(q))]
            )
        ]

    def reformulate(q, base):
        if not edges.get(base[0]):
            return base
        # One supplemental retrieval. Anchor on the first matched entity.
        other = retrieve(q + " " + base[0])
        return list(dict.fromkeys(base[:3] + fuse([base, other], [0.55, 0.45])))

    hits = defaultdict(list)
    for row in rows:
        q = row["question"]
        gold = set(row["supporting_facts"]["title"])
        base, ms = timed(lambda: retrieve(q))
        for name, fn in [
            ("base", lambda: base),
            ("title", lambda: candidates(base, edges)),
            ("conditioned", lambda: expand(q, base, edges, articles)),
            ("reformulate", lambda: reformulate(q, base)),
        ]:
            order, extra = timed(fn)
            hits[name].append(
                metrics(order, dict(gold=list(gold)))
                | dict(
                    all5=int(gold <= set(order[:5])),
                    all10=int(gold <= set(order[:10])),
                    ms=ms + extra,
                )
            )
    result = {
        k: average(v) | dict(ms=stats([x["ms"] for x in v])) for k, v in hits.items()
    }
    publish("bridges", dict(n=len(rows), source=digest(rows), results=result))
    print({k: r["all5"] for k, r in result.items()})


if __name__ == "__main__":
    main()
