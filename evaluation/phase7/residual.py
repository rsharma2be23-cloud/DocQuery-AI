"""Development error attribution and residual scoring. Frozen features only."""

import numpy as np
from . import ROOT, OUT, save, average
from .data import DEV, dataset
from .candidates import features, normalize, ranks, report
from evaluation.phase4c.metrics import rank_metrics, paired


def residual(prior, logits, method):
    a = normalize(prior)
    b = normalize(logits)
    if method == "selective" and a[0] - a[1] > 0.15:
        return a
    if method == "logistic":
        b = 1 / (1 + np.exp(-np.clip(logits / 2, -30, 30)))
    if method == "bounded":
        return a + 0.2 * (b - 0.5)
    if method == "ranks":
        return 0.65 / (5 + np.arange(len(a))) + 0.35 / (5 + np.argsort(ranks(b)))
    return 0.65 * a + 0.35 * b


def main():
    results = {}
    for domain in DEV:
        docs, rows = dataset(domain)
        keys = np.array(list(docs))
        for branch in ("granite", "duo"):
            x, cost = features(domain, branch)
            for name, depth in (("L4-cuda", 50), ("ettin", 20)):
                tag = f"{domain}-{branch}-{name}"
                with np.load(ROOT / f"C-{tag}-{depth}-64.npz") as z:
                    vals, ts, j = z["scores"], z["ms"], z["idx"]
                assert all(np.array_equal(t, ranks(v, depth)) for t, v in zip(j, x))
                counts = []
                for s, i, r in zip(vals, j, rows):
                    p = keys[i]
                    final = p[ranks(s)]
                    g = r["grades"]

                    def score(a):
                        return rank_metrics(a, g)["ndcg@10"]

                    counts.append(
                        dict(
                            before=score(p),
                            after=score(final),
                            lost10=len((set(p[:10]) - set(final[:10])) & g.keys()),
                            gained10=len((set(final[:10]) - set(p[:10])) & g.keys()),
                            lost1=int(p[0] in g and final[0] not in g),
                            gained1=int(final[0] in g and p[0] not in g),
                        )
                    )
                stats = average(counts)
                stats["change"] = paired(
                    [q["before"] for q in counts], [q["after"] for q in counts]
                )
                results[tag] = stats
                for method in ("bounded", "logistic", "ranks", "selective"):
                    orders = []
                    times = []
                    skips = 0
                    for v, s, i, t, b in zip(x, vals, j, ts, cost):
                        prior = v[i]
                        if method == "selective" and normalize(prior)[1] < 0.85:
                            t = 0
                            skips += 1
                        orders.append(keys[i[ranks(residual(prior, s, method))]])
                        times.append(t + b)
                    report(
                        OUT / f"C-{tag}-{method}.json",
                        rows[:64],
                        orders,
                        times,
                        skipped=skips,
                        cost="replay estimate",
                    )
    save(OUT / "rerank-loss.json", results)


if __name__ == "__main__":
    main()
