"""Same candidate lists for all rerankers. Smaller deterministic pilot is nested."""

import sys
from time import perf_counter
import numpy as np
from . import ROOT, OUT, read, save, digest
from .data import dataset, DEV
from .candidates import features, ranks, normalize, resources, report
from .rankers import ranker, late


def score_run(domain, branch, name, depth, n):
    docs, rows = dataset(domain)
    rows = rows[:n]
    keys = np.asarray(list(docs))
    x, ms = features(domain, branch)
    idx = [ranks(v, depth) for v in x[:n]]
    pools = [keys[j].tolist() for j in idx]
    start = perf_counter()
    extra = {}
    if name == "late":
        scorer, extra = late(docs, pools, rows)
    else:
        model = ranker(name)

        def scorer(q, pool):
            return model.predict([(q, docs[k]) for k in pool])

    setup = perf_counter() - start
    raw, times = [], []
    for r, pool in zip(rows, pools):
        q = r["question"]
        path = (
            ROOT
            / "scores"
            / (digest([name, q, pool, [docs[k] for k in pool]]) + ".json")
        )
        if not path.exists():
            t = perf_counter()
            scores = np.asarray(scorer(q, pool), dtype=float).reshape(-1)
            assert len(scores) == depth and np.isfinite(scores).all()
            save(path, dict(scores=scores.tolist(), ms=(perf_counter() - t) * 1000))
        entry = read(path)
        raw.append(entry["scores"])
        times.append(entry["ms"])
    meta = dict(
        setup_s=setup,
        model=name,
        branch=branch,
        depth=depth,
        n=n,
        cost="rerank only",
        pool_sha=digest(pools),
        **resources(),
        **extra,
    )
    dest = f"C-{domain}-{branch}-{name}-{depth}-{n}"
    np.savez(ROOT / (dest + ".npz"), scores=raw, ms=times, idx=idx)
    report(
        OUT / (dest + ".json"),
        rows,
        [np.array(p)[ranks(np.array(s))] for p, s in zip(pools, raw)],
        times,
        **meta,
    )


def aggregate(domain, branch, n, specs):
    docs, rows = dataset(domain)
    keys = np.asarray(list(docs))
    x, ms = features(domain, branch)
    for name, depth in specs:
        with np.load(ROOT / f"C-{domain}-{branch}-{name}-{depth}-{n}.npz") as z:
            raw = z["scores"]
            times = z["ms"]
            idx = z["idx"]
        for k in (20, 50, 100, 200):
            if k > depth:
                continue
            for w in (0, 0.35, 0.65):
                orders = []
                for v, s, j in zip(x, raw, idx):
                    a = (1 - w) * normalize(s[:k]) + w * normalize(v[j[:k]])
                    orders.append(keys[j[:k][ranks(a)]])
                report(
                    OUT
                    / f"C-{domain}-{branch}-{name}-{depth}-{n}-top{k}-prior{w}.json",
                    rows[:n],
                    orders,
                    times + ms[:n],
                    pool=branch,
                    cost=f"serial including all {depth} pairs",
                )


if __name__ == "__main__":
    b, depth, n, *models = sys.argv[1:]
    for name in models:
        for d in DEV:
            score_run(d, b, name, int(depth), int(n))
            aggregate(d, b, int(n), [(name, int(depth))])
