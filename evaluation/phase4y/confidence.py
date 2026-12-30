"""Predict whether the actual first result has a positive development judgment."""

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from evaluation.phase3 import read, save, digest, norm
from evaluation.phase3.train import examples
from evaluation.phase4x.models import ranker
from . import ROOT, publish


def features(split, model):
    data = []
    for row, record, d, s, f, _ in examples(split):
        q = row["question"]
        texts = {m["chunk_id"]: t for m, _, t in f}
        ids = record["ids"][:3]
        pairs = [(q, texts[i]) for i in ids]
        path = ROOT / "confidence" / (digest(["L2-128", pairs]) + ".json")
        if not path.exists():
            save(path, model.predict(pairs).tolist())
        z = read(path)

        def keys(branch):
            return {m["chunk_id"] for m, _, _ in branch[:10]}

        terms = set(norm(q).split())

        def coverage(t):
            return len(terms & set(norm(t).split())) / max(1, len(terms))

        x = [
            z[0],
            z[0] - max(z[1:]),
            np.std(z),
            d[0][1],
            d[1][1] - d[0][1],
            len(keys(d) & keys(s)),
            int(ids[0] in keys(d) & keys(s)),
            len(terms),
            coverage(texts[ids[0]]),
            coverage(" ".join(t for _, t in pairs)),
            int(any(w.isdigit() for w in q)),
        ]
        data.append((row["id"], x, int(ids[0] in row["gold"])))
    return (
        np.array([x for _, x, _ in data]),
        np.array([y for _, _, y in data]),
        digest(data),
    )


def report(y, p):
    bins = np.minimum(9, (p * 10).astype(int))
    ece = sum(abs((p - y)[bins == i].sum()) for i in range(10)) / len(y)

    def policy(mask):
        return dict(
            coverage=float(mask.mean()),
            risk=float(1 - y[mask].mean()) if mask.any() else None,
            false_accept=float(mask[y == 0].mean()),
            accepted=int(mask.sum()),
        )

    return dict(
        n=len(y),
        prevalence=float(y.mean()),
        auroc=roc_auc_score(y, p),
        auprc=average_precision_score(y, p),
        brier=np.mean((p - y) ** 2),
        ece=ece,
        at80=policy(p >= 0.8),
        curve=[
            policy(np.argsort(np.argsort(-p, kind="stable")) < round(c * len(y)))
            for c in (0.1, 0.25, 0.5, 0.75, 1)
        ],
    )


def run():
    teacher = ranker("L2-int8")
    teacher.tokenizer.enable_truncation(max_length=128)
    data = {s: features(s, teacher) for s in ("fit", "validation", "held", "external")}
    result = {"fingerprints": {s: v[2] for s, v in data.items()}}
    for name, n in [("logit", 1), ("evidence", 11)]:
        x, y, _ = data["fit"]
        model = make_pipeline(
            StandardScaler(), LogisticRegression(C=0.2, random_state=43)
        ).fit(x[:, :n], y)

        def scores(split):
            return model.decision_function(data[split][0][:, :n]).reshape(-1, 1)

        platt = LogisticRegression(random_state=43).fit(
            scores("validation"), data["validation"][1]
        )
        result[name] = {}
        for s in ("held", "external"):
            r = report(data[s][1], platt.predict_proba(scores(s))[:, 1])
            result[name][s] = r
            print(s, name, r["auroc"], r["brier"], r["at80"], flush=True)
    publish("confidence", result)


if __name__ == "__main__":
    run()
