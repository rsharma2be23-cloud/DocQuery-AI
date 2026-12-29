"""Matched warm scoring of the same pre-retrieved Phase 3 pool for every arm."""

import os
import sys
import numpy as np
from evaluation.phase2 import timed, peak
from evaluation.phase3 import read, save, digest, metrics
from evaluation.phase3.train import examples
from . import ROOT, stats, publish
from .models import ranker


def sample(split, n):
    return sorted(examples(split), key=lambda e: digest(e[0]["id"]))[:n]


def average(rows):
    return {k: float(np.mean([r[k] for r in rows])) for k in rows[0]}


def run(label, names, n=12, split="validation"):
    data = sample(split, n)
    result = {}
    for name in names:
        model, init = timed(lambda: ranker(name))
        scores = []
        for i, (row, _, d, s, f, _) in enumerate(data):
            pool = f[:20]
            pairs = [(row["question"], t) for _, _, t in pool]
            ids = [m["chunk_id"] for m, _, _ in pool]
            key = digest([label, name, pairs])
            path = ROOT / "scores" / (key + ".json")
            if i == 0:
                model.predict(pairs[:2])
            if not path.exists():
                raw, ms = timed(lambda m=model: m.predict(pairs))
                assert len(raw) == len(pool) and np.isfinite(raw).all()
                order = np.argsort(-np.asarray(raw), kind="stable")
                save(
                    path,
                    dict(
                        id=row["id"],
                        raw=np.asarray(raw).tolist(),
                        ms=ms,
                        ids=[ids[j] for j in order],
                        vector_bytes=getattr(model, "vector_bytes", 0),
                    ),
                )
            item = read(path)
            scores.append(
                item
                | dict(
                    quality=metrics(item["ids"], row),
                    candidate_recall=len(set(ids) & set(row["gold"]))
                    / len(row["gold"]),
                )
            )
        times = [r["ms"] for r in scores]
        result[name] = dict(
            quality=average([r["quality"] for r in scores]),
            ms=stats(times),
            init_ms=init,
            peak_bytes=peak(),
            pairs_per_second=1000 * sum(len(r["ids"]) for r in scores) / sum(times),
            candidate_recall=float(np.mean([r["candidate_recall"] for r in scores])),
            mean_token_vector_bytes=float(np.mean([r["vector_bytes"] for r in scores])),
            rows=scores,
        )
        print(
            name, round(result[name]["quality"]["ndcg@10"], 4), stats(times), flush=True
        )
        del model
    publish(
        label,
        dict(
            split=split,
            threads=os.environ.get("RAG_THREADS", "2"),
            limit=os.environ.get("RAG_PAIR_LIMIT", "512"),
            results=result,
        ),
    )


if __name__ == "__main__":
    run(
        sys.argv[1],
        sys.argv[2:],
        int(os.getenv("PILOT_N", "12")),
        os.getenv("PILOT_SPLIT", "validation"),
    )
