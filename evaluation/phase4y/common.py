from evaluation.phase3 import digest, metrics
import numpy as np


def evaluate(ids, row):
    gold = set(row["gold"])
    return metrics(ids, row) | {
        f"recall@{k}": len(set(ids[:k]) & gold) / len(gold) for k in (20, 50, 100)
    }


def summarize(rows, orders):
    return [evaluate(o, r) for r, o in zip(rows, orders, strict=True)]


def mean(records):
    return {k: float(np.mean([r[k] for r in records])) for k in records[0]}


def delta(a, b):
    if len(a) != len(b):
        raise ValueError("Unpaired")
    idx = np.random.default_rng(43).integers(len(a), size=(2000, len(a)))
    out = {}
    for key in a[0]:
        diff = np.array([y[key] - x[key] for x, y in zip(a, b)])
        out[key] = [
            float(diff.mean()),
            *np.percentile(diff[idx].mean(1), [2.5, 97.5]).tolist(),
        ]
    return out


def sample(rows, n):
    return sorted(rows, key=lambda r: digest(r["id"]))[:n]


def false_negatives(batch):
    """Mask known positives from other slots, retaining each diagonal target."""
    candidates = [(r["domain"], r[k]) for k in ("p", "h") for r in batch]
    return [
        [
            i != j and d == r["domain"] and k in r["gold"]
            for j, (d, k) in enumerate(candidates)
        ]
        for i, r in enumerate(batch)
    ]
