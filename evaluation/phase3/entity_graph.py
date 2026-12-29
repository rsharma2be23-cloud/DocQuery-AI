"""One-hop article-title links over the same public HotpotQA subset."""

from collections import defaultdict
from time import perf_counter
from uuid import uuid4
import re

import numpy as np
from backend.services import bm25, dense_build, retrieval
from backend.services.search_options import SearchOptions
from evaluation.metrics import retrieval as metrics
from evaluation.phase2 import peak
from . import ROOT, REPORT, digest, generation, read, save


def graph(articles):
    """Find exact article-title mentions, ignoring titles shorter than six characters."""
    names = {title.casefold(): title for title in articles if len(title) >= 6}
    if not names:
        return {}
    regex = re.compile(
        r"(?<!\w)(?:"
        + "|".join(map(re.escape, sorted(names, key=len, reverse=True)))
        + r")(?!\w)",
        re.I,
    )
    return {
        k: sorted(
            {
                names[match[0].casefold()]
                for match in regex.finditer(v)
                if match[0].casefold() in names
            }
            - {k}
        )
        for k, v in articles.items()
    }


def candidates(base, edges):
    # Preserve the top three results and reserve two slots for linked evidence.
    links = list(
        dict.fromkeys(
            neighbor
            for title in base[:3]
            for neighbor in edges.get(title, [])[:3]
            if neighbor not in base[:3]
        )
    )
    return list(dict.fromkeys(base[:3] + links[:2] + base[3:]))[:10]


def main():
    rows = read(ROOT / "hotpot-dev24.json")["rows"]
    articles = {}
    for item in rows:
        c = item["row"]["context"]
        for title, sentences in zip(c["title"], c["sentences"], strict=True):
            articles.setdefault(title, " ".join(sentences))
    start = perf_counter()
    edges = graph(articles)
    build_ms = (perf_counter() - start) * 1000
    keys = list(articles)
    texts = [title + ". " + articles[title] for title in keys]
    meta = [dict(chunk_id=title, document_id=title) for title in keys]
    result = defaultdict(list)
    with generation(ROOT / ("graph-" + uuid4().hex)):
        dense_build.build(texts, meta, texts)
        bm25.build_bm25_index(texts, meta)

        def fetch(q):
            return [
                d.metadata["chunk_id"]
                for d in retrieval.hybrid_search_with_diagnostics(
                    q, k=10, options=SearchOptions()
                )[0]
            ]

        fetch(rows[0]["row"]["question"])
        for item in rows:
            row = item["row"]
            gold = set(row["supporting_facts"]["title"])
            start = perf_counter()
            base = fetch(row["question"])
            retrieval_ms = (perf_counter() - start) * 1000
            start = perf_counter()
            augmented = candidates(base, edges)
            add_ms = (perf_counter() - start) * 1000
            for key, rank, ms in [
                ("deployed", base, retrieval_ms),
                ("linked", augmented, retrieval_ms + add_ms),
            ]:
                score = metrics(rank, gold)
                result[key].append(
                    dict(
                        **{
                            k: score[k]
                            for k in ("recall@5", "recall@10", "mrr@10", "ndcg@10")
                        },
                        complete_at_5=gold <= set(rank[:5]),
                        ms=ms,
                        failed=not rank,
                    )
                )
    report = dict(
        n=len(rows),
        articles=len(articles),
        edges=sum(map(len, edges.values())),
        build_ms=build_ms,
        peak_bytes=peak(),
        source=digest(rows),
        metrics={
            k: {
                f: float(np.mean([row[f] for row in group]))
                for f in group[0]
                if f != "ms"
            }
            | {"p95_ms": float(np.percentile([row["ms"] for row in group], 95))}
            for k, group in result.items()
        },
    )
    save(REPORT / "entity-graph.json", report)
    print(report)


if __name__ == "__main__":
    main()
