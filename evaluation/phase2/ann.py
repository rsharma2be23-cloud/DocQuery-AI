"""Staged Chroma HNSW sweep against exhaustive float32 search."""

import argparse
from uuid import uuid4

import chromadb
import numpy as np
import psutil

from backend.services.vector_store import get_embedding_model
from evaluation.benchmarks import workload
from evaluation.metrics import aggregate, retrieval
from evaluation.repro import digest

from . import REPORT, ROOT, measure, report, timed


def inputs(profile, ids, texts, rows):
    fingerprint = digest([ids, rows, texts])
    model = get_embedding_model()
    revision = digest(model.revision)[:8]
    path = ROOT / f"ann-{profile}-{model.key}-{revision}-{fingerprint[:12]}.npz"
    if not path.exists():
        docs = np.asarray(model.embed_documents(texts), dtype="float32")
        queries = np.asarray(
            [model.embed_query(row["question"]) for row in rows], dtype="float32"
        )
        tmp = path.with_suffix(".tmp.npz")
        np.savez(tmp, docs=docs, queries=queries)
        tmp.replace(path)
    with np.load(path, allow_pickle=False) as data:
        return data["docs"], data["queries"], fingerprint


def exact(docs, queries, ids, k, space):
    scores = queries @ docs.T
    if space == "cosine":
        scores /= np.linalg.norm(queries, axis=1)[:, None] * np.linalg.norm(
            docs, axis=1
        )
    elif space == "l2":
        scores = scores * 2 - np.square(docs).sum(axis=1)
    return [[ids[i] for i in np.lexsort((ids, -row))[:k]] for row in scores]


def trial(profile, tag, ids, rows, docs, queries, fingerprint, options, depths=(10,)):
    label = f"ann-{profile}-{tag}"
    if (REPORT / f"{label}.json").exists():
        import json

        return json.loads((REPORT / f"{label}.json").read_text(encoding="utf8"))
    folder = ROOT / f"{label}-{uuid4().hex}"
    process = psutil.Process()
    before = process.memory_info().rss
    with chromadb.PersistentClient(path=str(folder)) as client:
        collection = client.create_collection(
            "vectors",
            embedding_function=None,
            configuration={"hnsw": options} if options else None,
        )

        def add():
            for start in range(0, len(ids), 256):
                stop = start + 256
                collection.add(ids=ids[start:stop], embeddings=docs[start:stop])

        _, build_ms = timed(add)
        measurements = {}
        for k in depths:

            def search(query):
                return collection.query(
                    query_embeddings=query[None, :], n_results=k, include=[]
                )["ids"][0]

            targets = exact(docs, queries, ids, k, options.get("space", "l2"))
            predictions = [search(query) for query in queries]
            per_query = [
                retrieval(hits, row["gold"], exact=target)
                for hits, row, target in zip(predictions, rows, targets)
            ]
            measurements[str(k)] = {
                "perf": measure(search, list(queries) * 2),
                "quality": aggregate(per_query),
                "per_query": dict(zip((r["id"] for r in rows), per_query)),
            }
        config = collection.configuration["hnsw"]
        rss = process.memory_info().rss
    result = {
        "settings": config,
        "workload": fingerprint,
        "documents": len(ids),
        "queries": len(rows),
        "build_ms": build_ms,
        "vectors_per_s": len(ids) * 1000 / build_ms,
        "index_bytes": sum(p.stat().st_size for p in folder.rglob("*") if p.is_file()),
        "process_rss": rss,
        "rss_change": rss - before,
        "measurements": measurements,
    }
    report(label, result)
    return result


def main(profile):
    ids, texts, rows, _ = workload(".phase1/scifact.zip", "scifact", profile)
    docs, queries, fingerprint = inputs(profile, ids, texts, rows)

    def run(tag, options=None, depths=(10,)):
        return trial(
            profile, tag, ids, rows, docs, queries, fingerprint, options or {}, depths
        )

    run("default", depths=(5, 10, 30))
    construction = {"ef_construction": 100, "max_neighbors": 16, "ef_search": 100}
    search_trials = [
        run(f"ef-search-{ef}", construction | {"ef_search": ef})
        for ef in (16, 32, 64, 100, 128, 256)
    ]

    def rank(result):
        stats = result["measurements"]["10"]
        recall = stats["quality"]["ann_recall"]
        return (recall < 0.99, -recall if recall < 0.99 else 0, stats["perf"]["p95"])

    ef = min(search_trials, key=rank)["settings"]["ef_search"]
    selected = construction | {"ef_search": ef}
    for build_ef, neighbors in (
        (64, 8),
        (64, 16),
        (100, 8),
        (100, 32),
        (200, 16),
        (200, 32),
    ):
        run(
            f"build-{build_ef}-{neighbors}",
            selected | {"ef_construction": build_ef, "max_neighbors": neighbors},
        )
    for space in ("cosine", "ip"):
        run(space, selected | {"space": space}, depths=(5, 10, 30))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument(
        "--profile", choices=("light", "standard", "full"), default="standard"
    )
    main(parser.parse_args().profile)
