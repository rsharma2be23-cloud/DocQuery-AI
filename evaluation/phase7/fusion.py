"""Controlled development grid on independent raw scores per query."""

import numpy as np
from time import perf_counter
from . import OUT, ROOT, save, read
from .data import DEV, dataset
from .candidates import features, report, ranks, blend

ARMS = {
    "original": (["mini", "bm25"], [1, 1], "rrf", 15, 60),
    "etech": (["base", "tuned"], [1, 0.5], "score", 200, 10),
    "duo": (["granite", "tuned"], [1, 0.5], "score", 200, 10),
    "deep": (["base", "granite"], [1, 1], "score", 200, 10),
    "lexical": (["splade", "tuned"], [1, 1], "score", 200, 10),
    "neural": (["granite", "splade"], [1, 0.7], "score", 200, 10),
    "mix": (["granite", "splade", "tuned"], [1, 0.7, 0.4], "score", 200, 10),
    "quad": (
        ["granite", "splade", "tuned", "base"],
        [1, 0.7, 0.4, 0.7],
        "score",
        200,
        10,
    ),
    "equal": (["granite", "splade", "tuned"], [1, 1, 1], "rrf", 200, 60),
    "weighted": (["granite", "splade", "tuned"], [1, 0.7, 0.4], "rrf", 200, 10),
    "percentile": (["granite", "splade", "tuned"], [1, 0.7, 0.4], "rank", 200, 10),
    "adaptive": (["granite", "splade", "tuned"], [1, 0.7, 0.4], "adaptive", 200, 10),
    "cheap": (["small", "tuned"], [1, 0.5], "score", 200, 10),
    "sparsemini": (["mini", "splade", "tuned"], [1, 0.7, 0.4], "score", 200, 10),
}


def combine(name, scores):
    names, weights, method, depth, damping = ARMS[name]
    xs = [scores[k] for k in names]
    if method == "adaptive":
        weights = [
            1,
            0.7,
            0.7 if set(ranks(xs[0], 10)) & set(ranks(xs[2], 10)) else 0.15,
        ]
        method = "score"
    return blend(xs, weights, method, depth, damping)


def run(domain):
    docs, rows = dataset(domain)
    keys = np.array(list(docs))
    all_names = sorted(set(k for v in ARMS.values() for k in v[0]))
    data = {k: features(domain, k) for k in all_names}
    unique = {}
    for depth in (20, 100, 200):
        counts = {k: 0 for k in all_names}
        for i, r in enumerate(rows[:64]):
            h = {
                k: set(keys[ranks(x[i], depth)]) & r["grades"].keys()
                for k, (x, _) in data.items()
            }
            for k in h:
                counts[k] += len(
                    h[k] - set().union(*(v for j, v in h.items() if j != k))
                )
        unique[depth] = counts
    save(OUT / f"unique-{domain}.json", unique)
    for name, conf in ARMS.items():
        values, ms, orders = [], [], []
        for i, r in enumerate(rows):
            t = perf_counter()
            x = combine(name, {k: v[0][i] for k, v in data.items()})
            o = ranks(x, 20 if name == "original" else 200)
            if name == "original":
                o = o[x[o] > 0]
            orders.append(keys[o])
            values.append(x)
            ms.append(sum(data[k][1][i] for k in conf[0]) + 1000 * (perf_counter() - t))
        np.savez(ROOT / f"{domain}-{name}.npz", x=values, ms=ms)
        report(
            OUT / f"B-{domain}-{name}.json",
            rows[:64],
            orders[:64],
            ms[:64],
            config=conf,
            cost="sum serial branch and merge",
        )


if __name__ == "__main__":
    for d in DEV:
        run(d)
