"""Compare private full and incremental builds of the same revised corpus."""

import os
from pathlib import Path
from uuid import uuid4

from backend.services import bm25, cache, dense_build, vector_store
from backend.services.retrieval import hybrid_search_with_diagnostics, retrieval_warning
from backend.services.scope import generation
from evaluation.repro import digest

from . import REPORT, ROOT, measure, report, sample, timed


def build(path, ids, texts, previous=None):
    metadata = [{"chunk_id": key} for key in ids]
    with generation(path):
        reuse, dense_ms = timed(
            lambda: dense_build.build(texts, metadata, texts, previous)
        )
        _, sparse_ms = timed(lambda: bm25.build_bm25_index(texts, metadata))
        return reuse | {"dense_ms": dense_ms, "lexical_ms": sparse_ms}


def main():
    ids, texts, rows = sample()
    signature = digest([ids, texts, rows])
    prefix = f"updates-{signature[:12]}"
    if all(
        (REPORT / f"{prefix}-{part}.json").exists() for part in (1, 5, 10, 25, "cache")
    ):
        return
    home = ROOT / (prefix + "-" + uuid4().hex)
    home.mkdir()
    base = home / "base"
    build(base, ids, texts)
    prior = base / Path(vector_store.DB_DIR).name
    for percent in (1, 5, 10, 25):
        label = f"{prefix}-{percent}"
        if (REPORT / f"{label}.json").exists():
            continue
        n = max(1, round(len(ids) * percent / 100))
        changed_ids = [f"revised-{key}" for key in ids[:n]] + ids[n:]
        changed_texts = ["Revised version. " + text for text in texts[:n]] + texts[n:]
        full, full_ms = timed(
            lambda: build(home / f"full-{percent}", changed_ids, changed_texts)
        )
        path = home / f"incremental-{percent}"
        inc, inc_ms = timed(lambda: build(path, changed_ids, changed_texts, prior))
        assert inc["reused_vectors"] == len(ids) - n
        with generation(path):
            model = vector_store.get_embedding_model()
            store = vector_store.handle(
                str(path / Path(vector_store.DB_DIR).name),
                vector_store.version(vector_store.CHROMA_COLLECTION_NAME, model),
                model,
            )
            assert set(store.get(include=[])["ids"]) == set(changed_ids)
        report(
            label,
            {
                "documents": len(ids),
                "replaced": n,
                "full_ms": full_ms,
                "incremental_ms": inc_ms,
                "full": full,
                "incremental": inc,
                "speedup": full_ms / inc_ms,
            },
        )
    label = f"{prefix}-cache"
    if not (REPORT / f"{label}.json").exists():
        with generation(base):

            def query(text):
                docs, diagnostics = hybrid_search_with_diagnostics(text)
                assert not retrieval_warning(diagnostics)
                return [doc.metadata["chunk_id"] for doc in docs]

            queries = [row["question"] for row in rows]
            os.environ["RAG_CACHE"] = "off"
            expected = [query(text) for text in queries]
            uncached = measure(query, queries * 2)
            os.environ["RAG_CACHE"] = "on"
            assert [query(text) for text in queries] == expected
            cached = measure(query, queries * 2)
            report(
                label,
                {
                    "uncached": uncached,
                    "warm_exact_cache": cached,
                    "retrieval_cache": cache.retrieval_cache.stats(),
                    "pair_cache": cache.pair_cache.stats(),
                },
            )


if __name__ == "__main__":
    main()
