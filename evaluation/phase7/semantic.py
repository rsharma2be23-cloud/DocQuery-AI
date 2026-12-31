"""Group adjacent sentence windows by angular similarity before parent aggregation."""

from time import perf_counter
import numpy as np
from .data import dataset, DEV
from .dense import Dense, index
from .transform import windows
from .candidates import ranks, report, features, resources, blend
from . import OUT


def group(vectors, parents, threshold=0.85):
    groups = []
    owners = []
    for i, p in enumerate(parents):
        if (
            not groups
            or owners[-1] != p
            or len(groups[-1]) >= 3
            or float(vectors[i] @ vectors[i - 1]) < threshold
        ):
            owners.append(p)
            groups.append([])
        groups[-1].append(vectors[i])
    x = np.asarray([np.mean(g, axis=0) for g in groups])
    return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-9), np.asarray(
        owners
    )


def run(domain):
    docs, rows = dataset(domain)
    model = Dense("small")
    keys = np.asarray(list(docs))
    parents, texts = zip(
        *[(i, u) for i, t in enumerate(docs.values()) for u in windows(t, "sentence")]
    )
    vectors, s = index(model, texts)
    t = perf_counter()
    x, p = group(vectors, parents)
    ms = perf_counter() - t
    original, cost = features(domain, "small")
    orders = []
    times = []
    for i, r in enumerate(rows[:64]):
        t = perf_counter()
        chunk = np.full(len(keys), -np.inf)
        np.maximum.at(chunk, p, x @ model.query(r["question"]))
        orders.append(keys[ranks(blend([original[i], chunk], [1, 0.7]), 200)])
        times.append(cost[i] + 1000 * (perf_counter() - t))
    report(
        OUT / f"D-{domain}-semantic.json",
        rows[:64],
        orders,
        times,
        threshold=0.85,
        group_s=ms,
        build_s=s,
        source_windows=len(parents),
        vectors=len(p),
        bytes=x.nbytes + p.nbytes,
        **resources(),
    )


if __name__ == "__main__":
    for d in DEV:
        run(d)
