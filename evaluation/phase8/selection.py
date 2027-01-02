"""Small development-only effort frontier. No confirmation imports."""

import numpy as np
import torch
from . import ROOT, DEV, report, read, OUT, rank_metrics
from .protocol import dev
from .ranking import objective
from backend.services.quality_ranking import order, scale


def fit(groups):
    x, y = [
        torch.tensor(np.vstack([g[k] for g in groups]), dtype=torch.float32)
        for k in ("x", "y")
    ]
    x = x[:, :, :10]
    w = torch.zeros(10, requires_grad=True)
    opt = torch.optim.Adam([w], lr=0.055)
    for _ in range(32):
        opt.zero_grad()
        s = 6 * (0.85 * x[:, :, 0] + 0.15 * x[:, :, 3] + 0.12 * torch.tanh(x @ w))
        loss = objective("lambda", s, y) + 0.002 * w.square().mean()
        loss.backward()
        opt.step()
    return w.detach().numpy()


def select():
    data = {d: dict(np.load(ROOT / f"{d}-E.npz")) for d in DEV}
    out = {}
    for d, z in data.items():
        docs, rows = dev(d)
        keys = np.array(list(docs))
        w = fit([g for k, g in data.items() if k != d])
        out[d] = {}
        for depth in (12, 20, 32, 50):
            for share in (0.10, 0.15, 0.25):
                for learned in (
                    (False, True) if depth == 50 and share == 0.15 else (False,)
                ):
                    values = []
                    for x, r, ids in zip(z["x"], rows, z["ids"]):
                        s = (1 - share) * scale(x[:depth, 0]) + share * scale(
                            x[:depth, 3]
                        )
                        if learned:
                            s += 0.12 * np.tanh(x[:, :10] @ w)
                        values.append(
                            rank_metrics(keys[ids[order(s, depth)]], r["grades"])[
                                "ndcg@10"
                            ]
                        )
                    out[d][f"{depth}-{share}-{learned}"] = float(np.mean(values))
    means = {k: float(np.mean([r[k] for r in out.values()])) for k in out[DEV[0]]}
    # Prefer the least work within .001 of the best macro mean.
    eligible = [k for k in means if means[k] >= max(means.values()) - 0.001]
    chosen = min(
        eligible, key=lambda k: (int(k.split("-")[0]), k.endswith("True"), -means[k])
    )
    report(
        "selection",
        dict(
            folds=out,
            macro=means,
            chosen=chosen,
            weights=fit(list(data.values())).tolist(),
        ),
    )
    print(chosen, means)


if __name__ == "__main__":
    select()
