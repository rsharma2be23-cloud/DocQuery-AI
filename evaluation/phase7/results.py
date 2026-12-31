"""Pair by source ID. Distinguish historical regression from sealed public transfer."""

import numpy as np
from evaluation.phase4c import REPORT
from evaluation.phase4c.metrics import paired, latency
from evaluation.phase4c.data import ARCHIVES
from . import OUT, read, save, average
from .data import TEST

METRICS = (
    "ndcg@1",
    "ndcg@5",
    "ndcg@10",
    "ndcg@20",
    "rr@10",
    "recall@10",
    "candidate_recall",
    "ap@20",
    "hit@10",
)


def adjusted(p):
    names = sorted(p, key=p.get)
    results = {}
    maximum = 0.0
    for i, k in enumerate(names):
        maximum = max(maximum, min(1.0, (len(names) - i) * p[k]))
        results[k] = maximum
    return results


def compare(runs):
    base = runs["fast"]
    p = {}
    out = {}
    for name, rows in runs.items():
        if name == "fast":
            continue
        assert [r["id"] for r in rows] == [r["id"] for r in base]
        comparisons = {}
        for k in METRICS:
            x, y = ([r["scores"][k] for r in group] for group in (base, rows))
            comparisons[k] = paired(x, y)
            if k == "ndcg@10":
                rng = np.random.default_rng(43)
                diff = np.asarray(y) - x
                extreme = 0
                for _ in range(100):
                    signs = (
                        2 * rng.integers(2, size=(100, len(diff)), dtype=np.int8) - 1
                    )
                    extreme += int(
                        (
                            np.abs((signs * diff).mean(1)) >= abs(diff.mean()) - 1e-12
                        ).sum()
                    )
                p[name] = (1 + extreme) / 10001
        out[name] = comparisons
    for k, value in adjusted(p).items():
        out[k]["ndcg@10"].update(p_two_sided=p[k], holm=value)
    return out


def collect(group):
    historical = group == "historical"
    domains = tuple(ARCHIVES) if historical else TEST
    old = read(REPORT / "retrieval.json")["domains"] if historical else {}
    arms = (
        ("cpu", "fast", "balanced", "maximum")
        if historical
        else ("cpu", "fast", "bare", "hybrid", "balanced", "maximum")
    )
    result = {}
    aggregate = {a: [] for a in arms}
    for d in domains:
        runs = {}
        for a in arms:
            if historical and a in ("cpu", "fast"):
                rows = old[d]["cuda" if a == "fast" else a]["rows"]
                for r in rows:
                    r["scores"]["hit@10"] = float(r["scores"]["recall@10"] > 0)
            else:
                rows = read(OUT / f"G-{d}-{a}.json")["rows"]
            runs[a] = rows
            aggregate[a].extend(rows)
        result[d] = summarize(runs)
    result["pooled"] = summarize(aggregate)
    result["macro"] = {
        a: average([result[d]["profiles"][a]["quality"] for d in domains]) for a in arms
    }
    if not historical:
        r = result["pooled"]
        c = r["against_fast"]["maximum"]
        result["gate"] = dict(
            ci_positive=c["ndcg@10"]["ci95"][0] > 0,
            domain_floor=all(
                result[d]["against_fast"]["maximum"]["ndcg@10"]["delta"] >= -0.02
                for d in domains
            ),
            recall=c["recall@10"]["delta"] >= 0,
            no_failures=all(not p["errors"] for p in r["profiles"].values()),
            bounded=all(
                read(OUT / f"G-{d}-maximum.json")["resources"]["peak_cuda_allocated"]
                < 4096 * 2**20
                for d in domains
            ),
        )
    save(OUT / f"{group}.json", result)
    print(
        group,
        {
            k: round(v["quality"]["ndcg@10"], 5)
            for k, v in result["pooled"]["profiles"].items()
        },
        result.get("gate"),
    )


def summarize(runs):
    profiles = {}
    for a, rows in runs.items():
        times = [r["ms"] for r in rows if not r["error"]]
        profiles[a] = dict(
            n=len(rows),
            errors=len(rows) - len(times),
            latency_ms=latency(times),
            successful_serial_qps=1000 * len(times) / sum(r["ms"] for r in rows),
            quality=average([r["scores"] for r in rows]),
        )
    return dict(profiles=profiles, against_fast=compare(runs))


if __name__ == "__main__":
    import sys

    for group in sys.argv[1:]:
        collect(group)
