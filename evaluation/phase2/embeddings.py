"""Same single-abstract unit as B0. Includes synthetic paraphrases separately."""

import os
import sys
from uuid import uuid4
import numpy as np
from backend.services import vector_store as vs
from backend.services.config import EMBEDDING_BATCH_SIZE, EMBEDDING_THREADS
from backend.services.scope import generation
from evaluation.metrics import retrieval, aggregate
from . import sample, ROOT, REPORT, peak, report, timed, measure

REWRITES = {
    "2": "How prevalent is abnormal prion protein positivity in the United Kingdom?",
    "88": "Can macrophages that reside in adult tissue renew themselves?",
    "998": "Does pyridostatin keep double-stranded breaks from accumulating?",
    "1085": "Is heart attack risk lower with adverse effects from antidepressant use?",
    "1168": "Does herpes simplex virus type two usually cause no symptoms?",
    "1327": "Are UK regions with fewer inhabitants per square kilometre more affected by TB?",
    "1178": "Does MDA5 contain a carboxy-terminal domain?",
    "214": "Does higher CRP predict death after a coronary bypass?",
}


def main(key):
    os.environ["RAG_ENCODER"] = key
    batch = os.getenv(
        "RAG_EMBED_BATCH", str(EMBEDDING_BATCH_SIZE if key == "mini" else 8)
    )
    threads = os.getenv(
        "RAG_EMBED_THREADS", str(EMBEDDING_THREADS if key == "mini" else 1)
    )
    label = f"embed-{key}-{batch}-{threads}"
    completed = (REPORT / (label + ".json")).exists()
    checkpoint = ROOT / (label + ".npz")
    if completed and checkpoint.exists():
        return
    ids, texts, rows = sample()
    folder = ROOT / f"{label}-{uuid4().hex}"
    folder.mkdir()
    with generation(folder):
        model, init = timed(vs.get_embedding_model)
        store, ingest = timed(
            lambda: vs.create_vector_db(texts, [dict(chunk_id=i) for i in ids])
        )
        if store is None:
            raise ValueError("Index failure")
        record = store.get(include=["embeddings", "metadatas"])
        mapping = {
            m["chunk_id"]: v for m, v in zip(record["metadatas"], record["embeddings"])
        }
        vectors = np.array([mapping[i] for i in ids], dtype=np.float32)
        assert np.allclose(np.linalg.norm(vectors, axis=1), 1, atol=0.001)

        def search(q):
            return [d.metadata["chunk_id"] for d in vs.search_vector_db(q, k=10)]

        q = [r["question"] for r in rows]
        perf = measure(search, q * 2)

        def score(queries):
            return aggregate(
                [retrieval(search(query), r["gold"]) for query, r in zip(queries, rows)]
            )

        original = score(q)
        rewritten = score([REWRITES[r["id"]] for r in rows])
        tmp = checkpoint.with_suffix(".tmp.npz")
        np.savez(
            tmp,
            document_ids=ids,
            query_ids=[r["id"] for r in rows],
            docs=vectors,
            queries=[model.embed_query(t) for t in q],
        )
        tmp.replace(checkpoint)
        if completed:
            return
        _, encode_ms = timed(lambda: model.embed_documents(texts))
        report(
            label,
            dict(
                original=original,
                paraphrases=rewritten,
                perf=perf,
                init_ms=init,
                ingest_ms=ingest,
                index_docs_s=len(ids) * 1000 / ingest,
                embedding_docs_s=len(ids) * 1000 / encode_ms,
                documents=len(ids),
                query_count=len(rows),
                dimensions=vectors.shape[1],
                model=model.name,
                peak=peak(),
                bytes=sum(p.stat().st_size for p in folder.rglob("*") if p.is_file()),
            ),
        )


if __name__ == "__main__":
    main(sys.argv[1])
