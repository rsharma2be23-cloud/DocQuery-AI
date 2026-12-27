"""Materialize development-only inputs using the application retrievers."""

import tempfile
from backend.services import vector_store as vs, bm25
from backend.services.rrf import rrf_merge
from backend.services.scope import generation
from evaluation.repro import save
from . import ROOT, sample


def main():
    ids, texts, rows = sample()
    meta = [dict(document_id=i, chunk_id=i) for i in ids]
    with generation(tempfile.mkdtemp(dir=ROOT)):
        assert vs.create_vector_db(texts, meta) is not None
        bm25.build_bm25_index(texts, meta)
        pairs = []
        for r in rows:
            q = r["question"]
            dense = [
                (d.metadata, d.metadata["dense_distance"], d.page_content)
                for d in vs.search_vector_db(q, k=15)
            ]
            sparse = bm25.search_bm25(q, 15)
            pairs.append(
                {
                    **r,
                    "dense": dense,
                    "sparse": sparse,
                    "candidates": rrf_merge(dense, sparse)[:20],
                }
            )
        save(ROOT / "pairs.json", pairs)


if __name__ == "__main__":
    main()
