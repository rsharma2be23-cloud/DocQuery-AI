"""Seed private HTTP fixtures from real BEIR passages with cached embeddings."""

import sys
import json
import sqlite3
from uuid import uuid4
import numpy as np
from backend.services import bm25, dense_build
from backend.services.scope import generation
from evaluation.phase2 import timed, peak
from evaluation.phase3 import digest, read, save
from evaluation.phase4x.branches import matrix
from evaluation.phase4x.data import finance, vectors
from . import ROOT, publish


def sources(n):
    docs = []
    xs = []
    for name in ("nfcorpus", "scifact", "finance"):
        if name == "finance":
            corpus, _, _ = finance()
            x, _ = vectors(list(corpus.values()), "fiqa-index")
        else:
            corpus, x = matrix(name)
        docs.extend(corpus.values())
        xs.append(x)
        if len(docs) >= n:
            break
    return docs[:n], np.vstack(xs)[:n]


def fixture(n):
    return ROOT / ("store" + str(n))


def register(root):
    # Startup retires orphan generations. Register before starting the service.
    index = read(root / "ready.json")["id"]
    assert (root / "indexes" / "bench" / index / "snapshot.json").is_file()
    with sqlite3.connect(root / "state.sqlite3") as db:
        db.execute(
            "CREATE TABLE IF NOT EXISTS live (workspace TEXT PRIMARY KEY, generation TEXT NOT NULL)"
        )
        db.execute("INSERT OR REPLACE INTO live VALUES (?,?)", ("bench", index))


def build(n):
    texts, x = sources(n)
    root = fixture(n)
    meta = [
        dict(
            chunk_id=str(i),
            document_id=f"volume{i % 16}",
            document_name=f"volume{i % 16}.pdf",
            page_number=i // 16 + 1,
            evidence_id=str(i),
        )
        for i in range(n)
    ]

    def index():
        path = root / "indexes" / "bench" / uuid4().hex
        with generation(path):
            _, dense = timed(
                lambda: dense_build.build(texts, meta, texts, precomputed=x)
            )
            _, sparse = timed(lambda: bm25.build_bm25_index(texts, meta))
            (path / "snapshot.json").write_text(
                json.dumps(dict(all_chunks=texts, all_metadatas=meta)), encoding="utf8"
            )
        return path, dense, sparse

    (path, dense, sparse), total = timed(index)
    result = dict(
        signature=digest(texts),
        n=n,
        ms=total,
        dense=dense,
        sparse=sparse,
        passages_s=n * 1000 / total,
        peak_bytes=peak(),
        bytes=sum(p.stat().st_size for p in path.rglob("*") if p.is_file()),
    )
    save(root / "ready.json", dict(id=path.name, **result))
    register(root)
    publish("store" + str(n) + ("-repair" if "repair" in sys.argv else ""), result)
    print(n, total, flush=True)


if __name__ == "__main__":
    build(int(sys.argv[1]))
