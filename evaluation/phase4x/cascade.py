"""Validation-only selection followed by fixed policy transfer. No final judgments."""

from collections import defaultdict
import sys
import numpy as np
from scipy.special import expit
from backend.services.rrf import rrf_merge, fuse
from backend.services.vector_store import get_embedding_model
from evaluation.phase2 import timed, peak
from evaluation.phase3 import read, digest, metrics, save, workload
from evaluation.phase3.ranking import features, load
from evaluation.phase3.train import branches
from evaluation.phase3.splits import partitions
from . import ROOT, REPORT, publish, stats
from .branches import lexical, top
from .data import finance, vectors
from .models import ranker
from .tournament import average


def finance_pool():
    docs, rows, meta = finance()
    assert meta["signature"] == read(ROOT / "finance.json")["signature"]
    keys = list(docs)
    x, _ = vectors(list(docs.values()), "fiqa-index")
    model = get_embedding_model()
    bm = lexical(list(docs.values()), "bm25s")

    def branch(scores, dist=False):
        return [
            (
                dict(chunk_id=keys[i], document_id=keys[i]),
                float(2 - 2 * scores[i] if dist else scores[i]),
                docs[keys[i]],
            )
            for i in top(scores)
        ]

    for row in rows:

        def fetch():
            q = row["question"]
            d = branch(x @ np.array(model.embed_query(q), dtype="f"), True)
            s = branch(bm(q))
            return d, s, rrf_merge(d, s)

        pool, ms = timed(fetch)
        yield row, *pool, ms


def frozen_pool(split):
    corpus = workload("scifact" if split == "validation" else "nfcorpus")[0]
    for row in sorted(partitions()[split], key=lambda r: digest(r["id"]))[:48]:
        rec = read(ROOT / ("tuned4-" + split) / (row["id"] + ".json"))
        d, s, f = branches(rec, corpus)
        assert [m["chunk_id"] for m, _, _ in f] == [
            m["chunk_id"] for m in rec["info"]["rrf_results"]
        ]
        yield row, d, s, f, None


def normalize(x):
    return (x - np.median(x)) / max(np.std(x), 1e-6)


def choose(x, weights):
    # Rescue branch leaders and strongly supported tail documents. Near ties widen
    # the boundary. Stable original order keeps equal-length batches reproducible.
    student = np.mean(
        [normalize(x @ weights[k]) for k in ("margin", "listwise", "point")], axis=0
    )
    signal = 0.6 * student + 0.4 * normalize(x[:, 4])
    rank = np.argsort(-signal, kind="stable")
    keep = set(range(min(len(x), 5))) | set(
        np.flatnonzero(np.maximum(x[:, 2], x[:, 3]) >= 1 / 3)
    )
    depth = 12
    if len(rank) > 12 and signal[rank[11]] - signal[rank[12]] < 0.12:
        depth = 16
    keep.update(rank[:depth])
    return sorted(keep)


def robust(d, s):
    accum = defaultdict(float)
    for branch, sign in [(d, -1), (s, 1)]:
        if not branch:
            continue
        z = np.array([sign * v for _, v, _ in branch])
        scores = expit(
            (z - np.median(z))
            / max(0.0001, np.percentile(z, 75) - np.percentile(z, 25))
        )
        for (m, _, _), p in zip(branch, scores):
            accum[m["chunk_id"]] += p
    return sorted(accum, key=lambda k: (-accum[k], k))


def benchmark(split, arms):
    students = read(ROOT / "students.json")
    weights = {k: np.array(v) for k, v in students["weights"].items()}
    lm = load()
    models = {k: ranker(k) for k in set(arms.values())}
    records = defaultdict(list)
    sample = []
    info = []
    pools = finance_pool() if split == "fiqa" else frozen_pool(split)
    for row, d, s, f, branch_ms in pools:
        q = row["question"]
        pool = f[:20]
        ids = [m["chunk_id"] for m, _, _ in pool]
        if split == "fiqa":
            save(
                ROOT / "confirm-pool" / (row["id"] + ".json"),
                row | dict(ids=ids, texts=[t for _, _, t in pool]),
            )
        gold = set(row["gold"])

        def promote():
            x = np.array(features(q, d, s, pool))
            return x, choose(x, weights)

        (x, selected), ms = timed(promote)
        sample.extend(x)

        def add(key, order, scored=(), elapsed=0):
            records[key].append(
                dict(
                    id=row["id"],
                    scores=metrics(order, row),
                    pairs=len(scored),
                    ms=elapsed,
                    ids=order[:10],
                )
            )

        add("rrf", ids)
        add("robust", robust(d, s))
        for mode in ("score", "adaptive", "weighted"):
            add(mode, [m["chunk_id"] for m, _, _ in fuse(q, d, s, mode, 60, 0.65)])
        for key, val in [("lambda", lm.predict(x, num_threads=1))] + [
            (k, x @ w) for k, w in weights.items()
        ]:
            add(key, [ids[i] for i in np.argsort(-val, kind="stable")])
        for arm, engine in arms.items():
            idx = selected if arm == "cascade" else list(range(len(ids)))
            pairs = [(q, pool[i][2]) for i in idx]
            checkpoint = (
                ROOT / "rerun" / (digest(["v1", split, arm, engine, pairs]) + ".json")
            )
            if not checkpoint.exists():
                raw, elapsed = timed(lambda: models[engine].predict(pairs))
                if not np.isfinite(raw).all():
                    raise ValueError("Nonfinite scores")
                save(checkpoint, dict(ms=elapsed, raw=raw.tolist()))
            rec = read(checkpoint)
            order = [
                ids[idx[j]] for j in np.argsort(-np.array(rec["raw"]), kind="stable")
            ]
            add(arm, order, idx, rec["ms"] + (ms if arm == "cascade" else 0))
        kept = {ids[j] for j in selected}
        base = records["full"][-1]
        trimmed = records["cascade"][-1]
        lower = lambda a: any(
            a["scores"][k] < base["scores"][k]
            for k in ("recall@5", "recall@10", "ndcg@10")
        )
        info.append(
            dict(
                id=row["id"],
                branch_ms=branch_ms,
                feature_ms=ms,
                candidate_recall=len(set(ids) & gold) / len(gold),
                kept_recall=len(kept & gold) / len(gold),
                pruned=len((set(ids) & gold) - kept),
                pruned_top10=len((set(base["ids"]) & gold) - kept),
                rescues=len((kept - set(ids[: len(kept)])) & gold),
                cascade_loss=lower(trimmed),
                rrf_bypass_loss=lower(records["rrf"][-1]),
            )
        )
        if len(info) % 16 == 0:
            print(split, len(info), flush=True)
    out = {}
    for key, rows in records.items():
        out[key] = dict(
            quality=average([x["scores"] for x in rows]),
            pairs=float(np.mean([r["pairs"] for r in rows])),
        )
        if key in arms:
            out[key]["ms"] = stats([r["ms"] for r in rows])
            if split == "fiqa":
                out[key]["combined_ms"] = stats(
                    [x["branch_ms"] + r["ms"] for x, r in zip(info, rows)]
                )
    shift = (np.mean(sample, axis=0) - students["fit_mean"]) / students["fit_scale"]
    report = dict(
        results=out,
        n=len(info),
        arms=arms,
        peak_bytes=peak(),
        shift=dict(zip(students["fields"], shift.tolist())),
        diagnostics=info,
        rows={k: v for k, v in records.items() if k in arms},
    )
    publish("rank-" + split, report)
    print(
        split,
        [(k, round(v["quality"]["ndcg@10"], 4)) for k, v in out.items()],
        flush=True,
    )


if __name__ == "__main__":
    split = sys.argv[1]
    arms = dict(full="L2-int8", cascade="L2-int8", ettin="e17", quality="e32")
    if split != "validation":
        chosen = read(REPORT / "selection.json")
        arms = chosen["arms"]
    benchmark(split, arms)
