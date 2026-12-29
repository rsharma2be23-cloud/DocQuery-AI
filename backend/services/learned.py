"""Versioned numerical models, loaded only from a local experiment directory."""

from functools import lru_cache
import json
from pathlib import Path
import numpy as np
from .config import PROJECT_ROOT
from .adaptive import RANK_FIELDS, ROUTES, ranking_features, rule

ROOT = Path(PROJECT_ROOT) / ".phase1" / "phase3"
SCHEMA = "minilm-l2-v1"


@lru_cache(maxsize=6)
def _load(path, stamp):
    model = json.loads(path.read_text(encoding="utf8"))
    if model["schema"] != SCHEMA:
        raise ValueError("Incompatible Phase 3 model")
    return model


def model(name):
    path = ROOT / (name + ".json")
    return _load(path, path.stat().st_mtime_ns)


def logits(m, values):
    x = (np.asarray(values) - m["mean"]) / m["scale"]
    scores = x @ np.asarray(m["weights"]).T + m["bias"]
    if not np.isfinite(scores).all():
        raise ValueError("Invalid model scores")
    return scores


def choose(x):
    m = model("policy")
    route = m["classes"][int(np.argmax(logits(m, x)))]
    if route not in ROUTES:
        raise ValueError("Invalid route")
    return route


def order(query, dense, sparse, fused):
    m = model("rank")
    if m["fields"] != RANK_FIELDS:
        raise ValueError("Ranking feature mismatch")
    scores = logits(m, ranking_features(query, dense, sparse, fused)).ravel()
    return [
        (fused[i][0], float(scores[i]), fused[i][2])
        for i in np.argsort(-scores, kind="stable")
    ]


def confidence(x):
    m = model("confidence")
    z = float(logits(m, x)[0])
    p = float(1 / (1 + np.exp(-np.clip(z, -40, 40))))
    return dict(
        probability=p,
        threshold=m["threshold"],
        outlier=bool(np.max(np.abs((np.asarray(x) - m["mean"]) / m["scale"])) > 5),
    )
