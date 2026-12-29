"""Staged, finite screening. Only SciFact validation data enters selection."""

from evaluation.phase3 import read, digest
from . import REPORT, publish

METRICS = ("recall@5", "recall@10", "ndcg@10", "mrr@10")


def dominates(a, b):
    if len(a) != len(b):
        raise ValueError("Mismatched objectives")
    return all(x >= y for x, y in zip(a, b)) and any(x > y for x, y in zip(a, b))


def frontier(points):
    return sorted(
        k
        for k, p in points.items()
        if not any(dominates(v, p) for v in points.values())
    )


def eligible(row, base):
    return all(row[k] >= base[k] for k in ("recall@10", "ndcg@10"))


def select():
    names = ["clean2", "tuned4", "directml", "gpu4", "gpu6"]
    live = {name: read(REPORT / (name + "-validation.json")) for name in names}
    inputs = [r["id"] for r in live["clean2"]["rows"]]
    assert all([r["id"] for r in run["rows"]] == inputs for run in live.values())
    points = {
        k: [r["quality"][m] for m in METRICS]
        + [-r["ms"]["p95"], -r["ms"]["p99"], r["qps"], -r["peak_bytes"]]
        for k, r in live.items()
    }
    base = live["clean2"]["quality"]
    allowed = [k for k, v in live.items() if eligible(v["quality"], base)]
    fastest = min(allowed, key=lambda k: live[k]["ms"]["p95"])
    pilots = read(REPORT / "rank-validation.json")
    viable = [
        k for k in pilots["arms"] if eligible(pilots["results"][k]["quality"], base)
    ]
    strongest = max(viable, key=lambda k: pilots["results"][k]["quality"]["ndcg@10"])
    selected = {
        k: pilots["arms"][k] for k in dict.fromkeys(["full", "cascade", strongest])
    }
    return dict(
        live_frontier=frontier(points),
        eligible=allowed,
        balanced=fastest,
        quality=strongest,
        arms=selected,
        gpu=live[fastest]["engine"],
        validation=digest(inputs),
        note="Include the pruned cascade for error analysis even if it failed selection.",
    )


if __name__ == "__main__":
    result = select()
    publish("selection", result)
    print(result)
