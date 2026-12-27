"""Paired SciFact development probe of contextual indexing on raw abstracts."""

import argparse
import os
from uuid import uuid4

from backend.services import bm25, contextual, retrieval as pipeline, vector_store
from backend.services.scope import generation
from backend.services.windows import count, tokenizer
from evaluation.metrics import aggregate, retrieval
from evaluation.repro import digest

from . import REPORT, ROOT, measure, report, sample, timed


def main(mode):
    os.environ["RAG_CACHE"] = "off"
    use_dense = mode in {"dense", "both", "rerank"}
    use_lexical = mode in {"lexical", "both", "rerank"}
    label = f"context-{mode}"
    if (REPORT / f"{label}.json").exists():
        return
    ids, combined, rows = sample()
    # The BEIR adapter joins title and abstract with a newline.
    records = [entry.partition("\n") for entry in combined]
    texts = [body if separator else title for title, separator, body in records]
    metadata = [
        dict(chunk_id=key, title=title) for key, (title, _, _) in zip(ids, records)
    ]
    contexts = [contextual.prefix(m) for m in metadata]
    folder = ROOT / f"{label}-{uuid4().hex}"
    dense_texts = None
    with generation(folder):

        def build():
            nonlocal dense_texts
            dense_texts = (
                [
                    contextual.indexed_text(t, c, dense=True)
                    for t, c in zip(texts, contexts)
                ]
                if use_dense
                else None
            )
            lexical_texts = (
                [
                    contextual.indexed_text(t, c, dense=False)
                    for t, c in zip(texts, contexts)
                ]
                if use_lexical
                else None
            )
            if dense_texts is not None:
                contextual.build_dense(texts, metadata, dense_texts)
            elif vector_store.create_vector_db(texts, metadata) is None:
                raise RuntimeError("Dense index build failed")
            bm25.build_bm25_index(texts, metadata, index_texts=lexical_texts)

        _, build_ms = timed(build)

        def search(query):
            docs, diagnostics = pipeline.hybrid_search_with_diagnostics(
                query, k=10, rerank=mode in {"off-rerank", "rerank"}
            )
            for doc in docs:
                assert doc.page_content == raw_by_id[doc.metadata["chunk_id"]]
            return [
                doc.metadata["chunk_id"] for doc in docs
            ], pipeline.retrieval_warning(diagnostics)

        raw_by_id = dict(zip(ids, texts))
        results = [search(row["question"]) for row in rows]
        per_query = [
            {
                "id": row["id"],
                "metrics": retrieval(hits, row["gold"]),
                "degraded": bool(warning),
            }
            for row, (hits, warning) in zip(rows, results)
        ]
        perf = measure(search, [row["question"] for row in rows] * 2)
        budget = tokenizer()[1]
        raw_truncated = sum(count(t) > budget for t in texts)
        indexed_truncated = (
            sum(count(t) > budget for t in dense_texts) if use_dense else raw_truncated
        )
        assert indexed_truncated <= raw_truncated
    report(
        label,
        {
            "workload": digest([ids, rows]),
            "documents": len(ids),
            "queries": len(rows),
            "build_ms": build_ms,
            "perf": perf,
            "quality": aggregate([r["metrics"] for r in per_query]),
            "degraded": sum(r["degraded"] for r in per_query),
            "empty": sum(not hits for hits, _ in results),
            "raw_over_budget": raw_truncated,
            "indexed_over_budget": indexed_truncated,
            "dense_context_rows": sum(a != b for a, b in zip(texts, dense_texts))
            if use_dense
            else 0,
            "per_query": per_query,
        },
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument(
        "mode", choices=("off", "dense", "lexical", "both", "off-rerank", "rerank")
    )
    main(parser.parse_args().mode)
