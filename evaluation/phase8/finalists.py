"""Frozen Phase 7 and graph replay use identical document vectors."""

from time import perf_counter
import numpy as np
from backend.services.quality_ranking import Snapshot
from evaluation.phase7.dense import Dense, index
from evaluation.phase7.pipeline import frozen
from evaluation.phase7.rankers import ranker
from . import DEV, OUT, read, report, summary, latency, rank_metrics, average
from .replay import Replay


def configs():
    prev = frozen()
    depth, share, learned = read(OUT / "selection.json")["chosen"].split("-")
    assert learned == "False"
    return dict(
        balanced=prev["balanced"],
        maximum=prev["maximum"],
        replay=prev["balanced"],
        hybrid=prev["maximum"] | dict(depth=20, share=0, model=None),
        challenger=prev["maximum"] | dict(depth=int(depth), share=float(share)),
    )


def build(model, x, texts, profile, cfg, lex, rank):
    fast = profile not in ("balanced", "maximum")
    query = Replay(model) if fast else model.query
    engine = Snapshot(
        texts,
        x,
        query,
        lex,
        rank.predict if cfg["share"] else None,
        **{k: cfg[k] for k in ("weight", "feedback", "depth", "share")},
    )
    if fast:
        for width in (4, 60, 200):
            query("warm " * width)
    engine.search("fresh evidence")
    return engine


def run():
    from .protocol import dev
    from evaluation.phase4x.branches import lexical

    model = Dense("granite")
    rank = ranker("L4-cuda")
    for d in DEV:
        if (OUT / f"live-{d}.json").exists():
            continue
        docs, rows = dev(d)
        texts = list(docs.values())
        keys = np.array(list(docs))
        x, _ = index(model, texts)
        lex = lexical(texts, "tuned")
        out = {}
        for profile in ("replay", "challenger"):
            engine = build(model, x, texts, profile, configs()[profile], lex, rank)
            times = []
            scores = []
            for r in rows:
                start = perf_counter()
                _, ids = engine.search(r["question"])
                times.append((perf_counter() - start) * 1000)
                scores.append(rank_metrics(keys[ids[:20]], r["grades"]))
            out[profile] = dict(ms=latency(times), quality=average(scores))
            print(
                d,
                profile,
                out[profile]["quality"]["ndcg@10"],
                out[profile]["ms"]["p95"],
                flush=True,
            )
        report(f"live-{d}", out)


if __name__ == "__main__":
    run()
