"""Application search on complete development indexes, independent of HTTP fixture."""

import os
import sys
from collections import defaultdict
from time import process_time

import numpy as np
from backend.services import telemetry, reranker
from backend.services.retrieval import hybrid_search_with_diagnostics, retrieval_warning
from backend.services.scope import generation
from evaluation.phase2 import peak, timed
from evaluation.phase3 import ROOT as P3, read, save, metrics, digest
from evaluation.phase3.splits import partitions
from . import ROOT, stats, publish
from .tournament import average


def run(label, split, n=48):
    assert os.environ["RAG_CACHE"] == "off"
    engine = os.environ["RAG_RANKER"]
    name = "nfcorpus" if split == "external" else "scifact"
    data = sorted(partitions()[split], key=lambda r: digest(r["id"]))[:n]
    path = read(P3 / name / "ready.json")["directory"]
    model = reranker._get_model()
    providers = model.session.get_providers()
    if engine.endswith("dml"):
        assert providers[0] == "DmlExecutionProvider"
    stages = defaultdict(float)

    def record(key, seconds, items):
        if seconds:
            stages[key] += seconds * 1000

    token = telemetry.sink.set(record)

    def query(q):
        docs, info = hybrid_search_with_diagnostics(q, k=10)
        assert info["reranker_used"] and not retrieval_warning(info), info
        return [d.metadata["chunk_id"] for d in docs], info

    rows = []
    try:
        with generation(path):
            query(data[0]["question"])
            for row in data:
                checkpoint = ROOT / label / (row["id"] + ".json")
                if not checkpoint.exists():
                    stages.clear()
                    start = process_time()
                    (ids, info), ms = timed(lambda: query(row["question"]))
                    save(
                        checkpoint,
                        dict(
                            id=row["id"],
                            ms=ms,
                            ids=ids,
                            stages=dict(stages),
                            scores=metrics(ids, row),
                            cpu_ms=1000 * (process_time() - start),
                            pairs=min(20, len(info["rrf_results"])),
                            info=info,
                        ),
                    )
                rows.append(read(checkpoint))
    finally:
        telemetry.sink.reset(token)
    elapsed = sum(r["ms"] for r in rows)
    stages_out = {}
    for key in rows[0]["stages"]:
        values = [r["stages"].get(key, 0) for r in rows]
        stages_out[key] = stats(values) | dict(fraction=sum(values) / elapsed)
    result = dict(
        name=name,
        split=split,
        engine=engine,
        threads=str(model.session.get_session_options().intra_op_num_threads),
        providers=providers,
        ms=stats([r["ms"] for r in rows]),
        qps=len(rows) * 1000 / elapsed,
        peak_bytes=peak(),
        cpu_fraction=sum(r["cpu_ms"] for r in rows) / elapsed,
        quality=average([r["scores"] for r in rows]),
        stages=stages_out,
        rows=[{k: r[k] for k in ("id", "ids", "ms", "scores", "pairs")} for r in rows],
    )
    publish(label, result)
    print(label, result["ms"], result["quality"], flush=True)


if __name__ == "__main__":
    for split in ("validation", "external"):
        run(sys.argv[1] + "-" + split, split)
