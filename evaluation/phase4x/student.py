"""Fit-only fixed-feature students. Unknown documents are weak negatives."""

from itertools import combinations
import numpy as np
from scipy.optimize import minimize
from scipy.special import softmax, log_softmax
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.preprocessing import StandardScaler
from evaluation.phase3 import read, save, digest
from evaluation.phase3.mining import dataset
from evaluation.phase3.ranking import features, FIELDS
from evaluation.phase2 import timed
from . import ROOT
from .models import ranker
from .tournament import sample


def teach():
    # L4 had the best full-length MiniLM pilot. Cap teacher inputs at 256.
    model = ranker("L4-int8")
    model.tokenizer.enable_truncation(max_length=256)
    mined = dataset()
    batches = []
    for row, _, d, s, f, _ in sample("fit", 128):
        group = mined.get(row["id"])
        if not group:
            continue
        q = row["question"]
        wanted = set(group["positive"]) | set(group["hard"])
        x = features(q, d, s, f)
        keep = [i for i, (m, _, _) in enumerate(f) if m["chunk_id"] in wanted]
        y = [int(f[i][0]["chunk_id"] in group["positive"]) for i in keep]
        if len(set(y)) < 2:
            continue
        pairs = [(q, f[i][2]) for i in keep]
        path = ROOT / "teacher" / (digest(["L4-int8-256", pairs]) + ".json")
        if not path.exists():
            logits, ms = timed(lambda: model.predict(pairs))
            save(path, dict(logits=logits.tolist(), ms=ms))
        batches.append(dict(id=row["id"], x=[x[i] for i in keep], y=y, **read(path)))
    return batches


def fit(batches):
    x = np.vstack([b["x"] for b in batches])
    y = np.concatenate([b["y"] for b in batches])
    scores = np.concatenate([b["logits"] for b in batches])
    scaler = StandardScaler().fit(x)
    z = scaler.transform(x)
    groups = np.split(np.arange(len(y)), np.cumsum([len(b["y"]) for b in batches])[:-1])
    a, b = np.array([pair for g in groups for pair in combinations(g, 2)]).T
    dx = z[a] - z[b]
    dy = scores[a] - scores[b]

    def logistic(x, y):
        return LogisticRegression(C=0.1, max_iter=500).fit(x, y).coef_[0]

    def objective(w):
        loss = w @ w
        grad = 2 * w
        for g in groups:
            pred = z[g] @ w
            target = softmax(scores[g] / 2)
            loss -= target @ log_softmax(pred)
            grad += z[g].T @ (softmax(pred) - target)
        return loss, grad

    opt = minimize(objective, np.zeros(z.shape[1]), jac=True, method="L-BFGS-B")
    assert opt.success
    models = dict(
        supervised=logistic(z, y),
        point=Ridge(alpha=20).fit(z, scores).coef_,
        pair=logistic(np.vstack([dx, -dx]), np.r_[dy > 0, dy < 0]),
        margin=Ridge(alpha=20, fit_intercept=False).fit(dx, dy).coef_,
        listwise=opt.x,
    )
    # Constant intercepts and centering cancel in within-query ordering.
    return dict(
        weights={k: (w / scaler.scale_).tolist() for k, w in models.items()},
        queries=len(groups),
        pairs=len(y),
        positives=int(sum(y)),
        comparisons=len(dx),
        fields=FIELDS,
        teacher_ms=sum(b["ms"] for b in batches),
        fingerprint=digest([(b["id"], b["x"], b["logits"]) for b in batches]),
        fit_mean=scaler.mean_.tolist(),
        fit_scale=scaler.scale_.tolist(),
    )


if __name__ == "__main__":
    batches = teach()
    models, ms = timed(lambda: fit(batches))
    save(ROOT / "students.json", models | dict(train_ms=ms))
    print(models["queries"], models["pairs"], ms)
