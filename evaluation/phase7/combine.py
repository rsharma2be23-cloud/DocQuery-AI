"""Forward selection. Cache shared branch scores before joining the cross-encoder."""

import sys
from time import perf_counter
import numpy as np
from backend.services.quality_ranking import first_stage, rerank, order
from . import OUT, ROOT, read, checksum
from .candidates import features, report
from .data import DEV, dataset
from .dense import Dense, index

GRID = {
    "bare": (None, 0, False),
    "feedback2": (None, 0, True),
    "light": (None, 0.2, False),
    "hybrid": (None, 0.35, True),
    "strong": (None, 0.65, True),
    "mixed": ("mixed", 0, False),
    "trained": ("mixed", 0.35, True),
    "hard": ("hard", 0, False),
    "hardmix": ("hard", 0.35, True),
    "hardlight": ("hard", 0.2, False),
    "single": ("single", 0.35, True),
    "distilled": ("distill", 0.35, True),
}


def project(arm):
    if arm is None:
        return lambda x: x
    from safetensors.numpy import load_file
    from scipy.special import ndtr

    path = ROOT / f"train-{arm}.safetensors"
    if checksum(path) != read(OUT / f"train-{arm}.json")["sha256"]:
        raise ValueError("adapter changed")
    state = load_file(path)

    def apply(x):
        h = x @ state["down.weight"].T
        y = x + (h * ndtr(h)) @ state["up.weight"].T
        return y / np.maximum(np.linalg.norm(y, axis=-1, keepdims=True), 1e-8)

    return apply


def stage(domain):
    docs, rows = dataset(domain)
    keys = np.array(list(docs))
    model = Dense("granite")
    m, s = index(model, list(docs.values()))
    lexical, lc = features(domain, "tuned")
    path = ROOT / f"queries-{domain}.npz"
    if not path.exists():
        model.query("warm up")
        q = []
        times = []
        for r in rows:
            start = perf_counter()
            q.append(model.query(r["question"]))
            times.append(1000 * (perf_counter() - start))
        np.savez(path, q=q, ms=times)
    with np.load(path) as z:
        queries, qt = z["q"], z["ms"]
    for label, (arm, w, feedback) in GRID.items():
        proj = project(arm)
        t = perf_counter()
        matrix = proj(m)
        extra = perf_counter() - t
        vs = []
        orders = []
        cost = []
        for i, q in enumerate(queries):
            t = perf_counter()
            v = first_stage(matrix, proj(q), lexical[i], w, feedback)
            orders.append(keys[order(v, 200)])
            vs.append(v)
            cost.append((perf_counter() - t) * 1000 + qt[i] + (lc[i] if w else 0))
        np.savez(ROOT / f"{domain}-{label}.npz", x=vs, ms=cost)
        report(
            OUT / f"F-{domain}-{label}.json",
            rows[:64],
            orders[:64],
            cost[:64],
            adapter=arm,
            lexical=w,
            feedback=feedback,
            projection_s=extra,
        )


def compare(domain, branch, model, depth, n):
    docs, rows = dataset(domain)
    keys = np.array(list(docs))
    x, cost = features(domain, branch)
    with np.load(ROOT / f"C-{domain}-{branch}-{model}-{depth}-{n}.npz") as z:
        idx, scores, t = z["idx"], z["scores"], z["ms"]
    for k in (20, 50):
        if k > depth:
            continue
        for share in (0.15, 0.25, 0.35, 0.5):
            tag = f"{branch}-{model}-{k}-{share}"
            orders = []
            for a, j, v in zip(x, idx, scores):
                assert np.array_equal(order(a, depth), j)
                orders.append(keys[j[:k][rerank(a[j[:k]], v[:k], share)]])
            report(
                OUT / f"F-{domain}-{tag}.json",
                rows[:n],
                orders,
                t + cost[:n],
                branch=branch,
                model=model,
                computed=depth,
                k=k,
                share=share,
            )


if __name__ == "__main__":
    for d in DEV:
        if len(sys.argv) == 1:
            stage(d)
        else:
            compare(d, sys.argv[1], sys.argv[2], int(sys.argv[3]), 64)
