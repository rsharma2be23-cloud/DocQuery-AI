"""Phase 7. Private precomputed features, public scores without source text."""

from pathlib import Path
from statistics import mean
from evaluation.phase4c.metrics import rank_metrics, coverage
from evaluation.phase4c import read, key, checksum
from evaluation.repro import digest, save

ROOT = Path(".phase1/7")
OUT = Path("evaluation/reports/phase7")
DEPTHS = (10, 20, 50, 100, 200, 500)


def average(rows):
    return {k: mean(float(r[k]) for r in rows) for k in rows[0]}


def oracle(order, grades):
    hits = set(order) & grades.keys()
    return rank_metrics(sorted(hits, key=grades.get, reverse=True), grades)["ndcg@10"]


def metrics(order, grades):
    out = rank_metrics(order, grades)
    for k in DEPTHS:
        if k > 20 and len(order) < k:
            continue
        out[f"hit@{k}"] = int(bool(set(order[:k]) & grades.keys()))
        out[f"recall@{k}"] = coverage(order[:k], grades)
    return out


def compact(path, obj):
    import json

    path.parent.mkdir(exist_ok=True, parents=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(
        json.dumps(obj, allow_nan=False, separators=(",", ":")) + "\n", encoding="utf8"
    )
    tmp.replace(path)
