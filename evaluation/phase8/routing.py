"""Out-of-domain routing replay. Label access only to score outcomes and fit other folds."""

from time import perf_counter
import sys
import numpy as np
from backend.services.quality_ranking import order, scale
from evaluation.phase7.rankers import ranker
from . import ROOT, DEV, cache, report, latency, rank_metrics
from .protocol import dev


def features(q, v, l, texts):
    from evaluation.phase4x.branches import tokens

    a = order(v, 20)
    b = order(l, 20)
    words = set(tokens(q))
    p = np.exp(30 * (v[a] - v[a[0]]))
    p /= p.sum()
    return [
        len(q),
        len(words),
        sum(t.istitle() for t in q.split()),
        sum(any(c.isdigit() for c in t) for t in words),
        len(set(a[:10]) & set(b[:10])) / 10,
        float(v[a[0]]),
        float(v[a[0]] - v[a[1]]),
        float(-np.sum(p * np.log(p + 1e-12))),
        float(l[b[0]]),
        len(words & set(tokens(texts[a[0]]))) / max(1, len(words)),
    ]


def blend(base, logits, k, w):
    ids = order(base, k)
    scores = base.copy()
    scores[ids] = 1 + base.max() + (1 - w) * scale(base[ids]) + w * scale(logits[:k])
    return scores


def prepare(d, model):
    docs, rows = dev(d)
    texts = list(docs.values())
    keys = np.array(list(docs))
    with np.load(ROOT / f"{d}-granite.npz") as z:
        raw, lex, fb, h = [z[k] for k in ("raw", "lex", "fb", "hybrid")]
    times = []
    xs = []
    costs = []
    logits = []
    ys = []
    token = []
    if d == "nfcorpus":
        with np.load(ROOT / "B.npz") as z:
            late = z["weighted50"]
    for i, r in enumerate(rows):
        q = r["question"]
        path = ROOT / "logits" / f"{d}-{i}.npz"
        ids = order(h[i], 50)
        if not path.exists():
            t = perf_counter()
            pred = model.predict([(q, texts[j]) for j in ids])
            cache(path, ids=ids, logits=pred, ms=1000 * (perf_counter() - t))
        with np.load(path) as z:
            assert np.array_equal(z["ids"], ids)
            pred = z["logits"].reshape(-1)
            logits.append(pred)
            costs.append(float(z["ms"]))
        t = perf_counter()
        x = features(q, raw[i], lex[i], texts)
        times.append(1000 * (perf_counter() - t))
        xs.append(x)

        def score(v):
            return rank_metrics(keys[order(v, 20)], r["grades"])["ndcg@10"]

        choices = [
            raw[i],
            fb[i],
            h[i],
            blend(h[i], pred, 12, 0.15),
            blend(h[i], pred, 50, 0.15),
        ]
        ys.append([score(v) for v in choices])
        if d == "nfcorpus":
            token.append(
                score(blend(h[i], late[i, ids], 50, 0.2)) if x[4] < 0.3 else ys[-1][2]
            )
    cache(
        ROOT / f"{d}-C.npz",
        x=xs,
        y=ys,
        ms=times,
        cost=costs,
        logits=logits,
        token=token,
    )


def run():
    from sklearn.ensemble import ExtraTreesRegressor

    data = {d: dict(np.load(ROOT / f"{d}-C.npz")) for d in DEV}
    out = {}
    for d, z in data.items():
        train = [data[n] for n in DEV if n != d]
        model = ExtraTreesRegressor(n_estimators=32, min_samples_leaf=8, random_state=8)
        y = np.vstack([r["y"] for r in train])
        model.fit(np.vstack([r["x"] for r in train]), y - y[:, 0:1])
        pred = []
        times = []
        for x in z["x"]:
            t = perf_counter()
            pred.append(model.predict(x[None, :])[0])
            times.append(1000 * (perf_counter() - t))
        rec = dict(
            fixed=z["y"].mean(0).tolist(),
            features_ms=latency(z["ms"].tolist()),
            route_ms=latency(times),
            L4_50_ms=latency(z["cost"].tolist()),
        )
        if z["token"].size:
            rec["conditional_token"] = float(z["token"].mean())
            rec["token_calls"] = int((z["x"][:, 4] < 0.3).sum())
        for label, penalty in [("low", 0.10), ("balanced", 0.025), ("quality", 0)]:
            actions = np.argmax(
                np.array(pred) - penalty * np.array([0, 0.02, 0.03, 0.3, 1]), axis=1
            )
            rec[label] = dict(
                ndcg=float(z["y"][np.arange(len(actions)), actions].mean()),
                counts=np.bincount(actions, minlength=5).tolist(),
                pairs=int(np.array([0, 0, 0, 12, 50])[actions].sum()),
            )
        out[d] = rec
        print(d, rec["fixed"], [rec[k]["ndcg"] for k in ("low", "balanced", "quality")])
    report("C", out)


if __name__ == "__main__":
    model = ranker("L4-cuda")
    for d in DEV:
        if not (ROOT / f"{d}-C.npz").exists():
            prepare(d, model)
    run()
