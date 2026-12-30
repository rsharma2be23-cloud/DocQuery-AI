"""Graded nDCG and binary top-k metrics, with paired query-level inference."""

from math import log2
import numpy as np

DEPTHS = (1, 5, 10, 20)


def rank_metrics(order, grades):
    ranked = list(dict.fromkeys(order))
    relevant = {k: v for k, v in grades.items() if v > 0}
    ideal = sorted(relevant.values(), reverse=True)
    if not ideal:
        raise ValueError("Expected at least one positive judgment")
    out = {}
    for cutoff in DEPTHS:
        values = [relevant.get(d, 0) for d in ranked[:cutoff]]
        ranks = [i for i, v in enumerate(values, 1) if v]

        def dcg(scores):
            return sum(v / log2(i + 2) for i, v in enumerate(scores))

        out[f"recall@{cutoff}"] = len(ranks) / len(ideal)
        out[f"precision@{cutoff}"] = len(ranks) / cutoff
        out[f"ndcg@{cutoff}"] = dcg(values) / dcg(ideal[:cutoff])
        out[f"rr@{cutoff}"] = 1 / ranks[0] if ranks else 0.0
        out[f"ap@{cutoff}"] = sum(i / r for i, r in enumerate(ranks, 1)) / len(ideal)
    return out


def coverage(ids, grades):
    relevant = {k for k, v in grades.items() if v > 0}
    return len(set(ids) & relevant) / len(relevant)


def paired(before, after):
    if len(before) != len(after) or not len(before):
        raise ValueError("Expected matched nonempty vectors")
    changes = np.asarray(after, dtype=float) - np.asarray(before, dtype=float)
    rng = np.random.default_rng(43)
    bootstrap = changes[rng.integers(len(changes), size=(2000, len(changes)))].mean(1)
    spread = changes.std(ddof=1) if len(changes) > 1 else 0.0
    return dict(
        n=len(changes),
        delta=float(changes.mean()),
        ci95=np.percentile(bootstrap, [2.5, 97.5]).tolist(),
        paired_dz=float(changes.mean() / spread) if spread else None,
        wins=int(sum(changes > 0)),
        ties=int(sum(changes == 0)),
        losses=int(sum(changes < 0)),
    )


def latency(ms):
    return (
        dict(
            zip(
                ("p50", "p95", "p99"),
                np.percentile(ms, [50, 95, 99]).tolist(),
                strict=True,
            )
        )
        if ms
        else None
    )
