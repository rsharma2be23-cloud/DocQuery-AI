"""Cross-domain development-only pairwise calibration with DCG swap weights."""

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit
from time import perf_counter
from . import ROOT, OUT, save
from .data import DEV, dataset
from .candidates import normalize, features, ranks, report


def fit(x, y):
    # Weight pairs by changing their positions in the initial Granite order.
    disc = np.where(
        np.arange(x.shape[1]) < 10, 1 / np.log2(2 + np.arange(x.shape[1])), 0
    )
    q, a, b = np.where(y[:, :, None] > y[:, None, :])
    dx = x[q, a] - x[q, b]
    ideal = np.sort(y, axis=1)[:, ::-1] @ disc
    weight = (y[q, a] - y[q, b]) * abs(disc[a] - disc[b]) / ideal[q]

    def loss(w):
        z = dx @ w
        return weight @ np.logaddexp(0, -z) + 0.5 * (w @ w), w - dx.T @ (
            weight * expit(-z)
        )

    initial = np.zeros(x.shape[2])
    res = minimize(loss, initial, jac=True, method="L-BFGS-B")
    assert res.success
    return res.x, dict(
        weights=res.x.tolist(),
        before=float(loss(initial)[0]),
        after=float(res.fun),
        pairs=int(np.count_nonzero(weight)),
    )


def main():
    data = {}
    for d in DEV:
        docs, rows = dataset(d)
        keys = np.asarray(list(docs))
        f = {k: features(d, k) for k in ("granite", "tuned", "splade")}
        with np.load(ROOT / f"C-{d}-granite-ettin-20-64.npz") as z:
            idx, s, t = z["idx"], z["scores"], z["ms"]
        with np.load(ROOT / f"C-{d}-granite-L4-cuda-50-64.npz") as z:
            assert np.array_equal(z["idx"][:, :20], idx)
            l = z["scores"][:, :20]
            t = t + z["ms"]
        x = np.asarray(
            [
                np.column_stack(
                    [normalize(f[k][0][i][j]) for k in f]
                    + [normalize(l[i]), normalize(s[i])]
                )
                for i, j in enumerate(idx)
            ]
        )
        y = np.asarray(
            [[r["grades"].get(k, 0) for k in keys[j]] for r, j in zip(rows, idx)]
        )
        data[d] = (x, y, rows[:64], keys[idx], t + sum(a[1][:64] for a in f.values()))
    results = {}
    for train, test in (DEV, DEV[::-1]):
        x, y, *_ = data[train]
        z, _, rows, pools, cost = data[test]
        for tag, cols in dict(
            all=[0, 1, 2, 3, 4],
            no_sparse=[0, 3, 4],
            no_cross=[0, 1, 2],
            single_cross=[0, 1, 3],
        ).items():
            start = perf_counter()
            w, meta = fit(x[:, :, cols], y)
            results[f"{train}-{tag}"] = dict(
                **meta, train_s=perf_counter() - start, cols=cols
            )
            orders = [p[ranks(a)] for p, a in zip(pools, z[:, :, cols] @ w)]
            report(
                OUT / f"E-{test}-fit-{tag}.json",
                rows,
                orders,
                cost,
                train=train,
                cost="all features precomputed, common upper cost",
            )
    save(OUT / "ltr.json", results)


if __name__ == "__main__":
    main()
