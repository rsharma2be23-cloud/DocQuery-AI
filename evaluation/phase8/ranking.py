"""Bounded residual ranking with query-list supervision."""

import numpy as np
import torch
from torch.nn import functional as F
from backend.services.quality_ranking import scale, order
from evaluation.phase4x.branches import tokens
from evaluation.phase4x.neural import sparse_index
from evaluation.phase4y.candidates import inverted
from . import ROOT, DEV, cache, report, rank_metrics
from .protocol import dev


def prepare(d):
    docs, rows = dev(d)
    texts = list(docs.values())
    keys = np.array(list(docs))
    with np.load(ROOT / f"{d}-granite.npz") as z:
        raw, lex, h = [z[k] for k in ("raw", "lex", "hybrid")]
    logits = np.load(ROOT / f"{d}-C.npz")["logits"]
    if d != "fiqa":
        model, index, _ = sparse_index(texts, "sparsefp")
    X = []
    Y = []
    ranks = []
    for r, v, l, b, p in zip(rows, raw, lex, h, logits):
        ids = order(b, 50)
        q = r["question"]
        words = set(tokens(q))
        terms = [set(tokens(texts[j])) for j in ids]
        title = [set(tokens(texts[j].partition("\n")[0])) for j in ids]
        entities = set(tokens(" ".join(t for t in q.split() if t.istitle())))
        fields = [
            b[ids],
            v[ids],
            l[ids],
            p,
            1 / (1 + np.arange(50)),
            np.argsort(np.argsort(-l[ids])) + np.argsort(np.argsort(-v[ids])),
            [len(t & words) for t in terms],
            [len(t & words) for t in title],
            [len(t & entities) for t in terms],
            [len(words) / (1 + len(t)) for t in terms],
            inverted(index, model(q, 32))[ids] if d != "fiqa" else np.zeros(50),
        ]
        X.append(np.column_stack([scale(np.asarray(c, dtype=float)) for c in fields]))
        Y.append([r["grades"].get(i, 0) for i in keys[ids]])
        ranks.append(ids)
    cache(ROOT / f"{d}-E.npz", x=X, y=Y, ids=ranks)


def objective(mode, s, y):
    if mode == "listnet":
        return (
            -(y / y.sum(1, keepdim=True).clamp_min(1) * s.log_softmax(1)).sum(1).mean()
        )
    if mode == "approx":
        ranks = 0.5 + torch.sigmoid((s[:, None, :] - s[:, :, None]) * 3).sum(2)
        return -(y / torch.log2(1 + ranks)).sum(1).mean()
    mask = y[:, :, None] > y[:, None, :]
    loss = F.softplus(s[:, None, :] - s[:, :, None])
    if mode == "lambda":
        r = s.detach().argsort(descending=True).argsort()
        discount = (r < 10) / torch.log2(r + 2.0)
        ideal = y.sort(descending=True).values[:, :10]
        dcg = (ideal / torch.log2(torch.arange(2, 12))).sum(1).clamp_min(1)
        loss = (
            loss
            * (discount[:, :, None] - discount[:, None, :]).abs()
            * (y[:, :, None] - y[:, None, :]).abs()
            / dcg[:, None, None]
        )
    return (loss * mask).sum((1, 2)).div(mask.sum((1, 2)).clamp_min(1)).mean()


def run():
    data = {}
    for d in DEV:
        path = ROOT / f"{d}-E.npz"
        if not path.exists():
            prepare(d)
        data[d] = dict(np.load(path))
    out = {}
    for d, z in data.items():
        docs, rows = dev(d)
        keys = np.array(list(docs))

        def assess(s):
            return float(
                np.mean(
                    [
                        rank_metrics(keys[ids[order(v, 20)]], r["grades"])["ndcg@10"]
                        for ids, v, r in zip(z["ids"], s, rows)
                    ]
                )
            )

        x, y = [
            torch.tensor(
                np.vstack([data[t][k] for t in DEV if t != d]), dtype=torch.float32
            )
            for k in ("x", "y")
        ]
        prior = lambda a: 0.85 * a[:, :, 0] + 0.15 * a[:, :, 3]
        out[d] = dict(
            maximum=assess(prior(z["x"])),
            sparse10=assess(prior(z["x"]) + 0.1 * z["x"][:, :, -1]),
        )
        for mode in ("ranknet", "lambda", "listnet", "approx"):
            w = torch.zeros(x.shape[-1], requires_grad=True)
            opt = torch.optim.Adam([w], lr=0.055)
            curve = []
            for _ in range(32):
                opt.zero_grad()
                s = 6 * (prior(x) + 0.12 * torch.tanh(x @ w))
                loss = objective(mode, s, y) + 0.002 * w.square().mean()
                loss.backward()
                opt.step()
                curve.append(float(loss.detach()))
            a = w.detach().numpy()
            out[d][mode] = dict(
                ndcg=assess(prior(z["x"]) + 0.12 * np.tanh(z["x"] @ a)),
                weights=a.tolist(),
                curve=curve,
            )
        print(
            d,
            [
                round(v if isinstance(v, float) else v["ndcg"], 5)
                for v in out[d].values()
            ],
            flush=True,
        )
        report("E", out)


if __name__ == "__main__":
    run()
