import json, sys, os
import numpy as np
from . import ROOT, REPORT, report, peak, timed
from evaluation.repro import save
from evaluation.metrics import retrieval, aggregate
from evaluation.benchmarks import stats
from backend.services import reranker


def main(name):
    os.environ["RAG_RANKER"] = name
    label = f"rank-{name}-{os.getenv('RAG_PAIR_BATCH', '4')}-{os.getenv('RAG_THREADS', '2')}"
    if (REPORT / (label + ".json")).exists() and (ROOT / (label + ".json")).exists():
        return
    rows = json.loads((ROOT / "pairs.json").read_text())
    model, init = timed(reranker._get_model)
    if name != "torch" and not hasattr(model, "size"):
        raise ValueError("Unexpected fallback")
    model.predict([("warm up", "short"), ("warm up", "word " * 700)])
    ranks = []
    scores = []
    latency = []
    metrics = []
    for row in rows:
        results, t = timed(
            lambda: reranker.rerank_candidates(row["question"], row["candidates"], 20)
        )
        latency.append(t)
        ids = [m["chunk_id"] for m, _, _ in results]
        ranks.append(ids)
        scores.append(
            [s for _, s, _ in sorted(results, key=lambda x: x[0]["chunk_id"])]
        )
        metrics.append(retrieval(ids, row["gold"]))
    save(ROOT / (label + ".json"), dict(ranks=ranks, scores=scores))
    ref = json.loads((ROOT / "rank-torch-4-2.json").read_text())
    diffs = np.abs(np.concatenate(scores) - np.concatenate(ref["scores"]))
    if name == "L6-fp32" and diffs.max() > 0.01:
        raise ValueError(diffs.max())
    size = getattr(model, "size", None)
    if size is None:
        from huggingface_hub import hf_hub_download
        from pathlib import Path

        size = (
            Path(
                hf_hub_download(
                    reranker.RERANKER_MODEL_NAME,
                    "model.safetensors",
                    local_files_only=True,
                )
            )
            .stat()
            .st_size
        )
    report(
        label,
        dict(
            backend=name,
            init_ms=init,
            bytes=size,
            peak=peak(),
            latency=stats(latency),
            docs_per_s=sum(map(len, ranks)) * 1000 / sum(latency),
            top1_agreement=sum(a[0] == b[0] for a, b in zip(ranks, ref["ranks"]))
            / len(rows),
            top5_overlap=sum(
                len(set(a[:5]) & set(b[:5])) for a, b in zip(ranks, ref["ranks"])
            )
            / (len(rows) * 5),
            max_logit_difference=float(diffs.max()),
            mean_logit_difference=float(diffs.mean()),
            quality=aggregate(metrics),
        ),
    )


if __name__ == "__main__":
    main(sys.argv[1])
