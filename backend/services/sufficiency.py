"""Evidence-level confidence. Only authorized returned passages enter these features."""

from math import exp, log, isfinite
from pathlib import Path
import json
import numpy as np
from .adaptive import distribution, entities
from .config import PROJECT_ROOT
from .evidence import terms

PATH = Path(PROJECT_ROOT) / ".phase1" / "phase3" / "sufficiency.json"
SCHEMA = "evidence-v1"
FIELDS = "similarity margin entropy spread lexical lexical_margin lexical_entropy lexical_spread agreement overlap coverage entities complexity required_coverage".split()


def features(query, docs, info, required=()):
    keys = {d.metadata.get("child_id") or d.metadata.get("chunk_id") for d in docs}
    sources = {d.metadata["document_id"] for d in docs}
    dense = {
        r["chunk_id"]: 1 / (1 + max(0, r["distance"]))
        for r in info["dense_results"]
        if r["chunk_id"] in keys and r["distance"] is not None
    }
    sparse = {
        r["chunk_id"]: max(0, r["score"])
        for r in info["bm25_results"]
        if r["chunk_id"] in keys
    }
    query_terms = terms(query)
    names = entities(query)
    tokens = [terms(d.page_content) for d in docs]

    def coverage(t):
        return len(query_terms & t) / max(1, len(query_terms))

    return [
        *distribution(sorted(dense.values(), reverse=True)),
        *distribution(sorted(sparse.values(), reverse=True)),
        len(dense.keys() & sparse.keys()) / max(1, len(keys)),
        max(map(coverage, tokens), default=0),
        coverage(set().union(*tokens)),
        len(names & set().union(*(entities(d.page_content) for d in docs)))
        / max(1, len(names)),
        len(query.split()),
        len(sources.intersection(required)) / len(required) if required else 1.0,
    ]


def heuristic(x):
    return (0.45 * x[9] + 0.25 * x[8] + 0.30 * x[0]) * x[-1]


def sigmoid(x):
    return 1 / (1 + exp(-np.clip(x, -40, 40)))


def logit(p):
    return log(max(1e-7, p) / max(1e-7, 1 - p))


def raw(model, x):
    if model["type"] == "rule":
        return heuristic(x)
    if model["type"] == "linear":
        return sigmoid(
            ((np.array(x) - model["mean"]) / model["scale"]) @ model["coef"]
            + model["bias"]
        )
    if model["type"] != "forest":
        raise ValueError("Unknown classifier")

    def leaf(tree):
        i = 0
        for _ in tree:
            j, threshold, left, right, value = tree[i]
            if left < 0:
                return value
            i = left if np.float32(x[j]) <= threshold else right
        raise ValueError("Invalid tree")

    return float(np.mean([leaf(t) for t in model["trees"]]))


def calibrate(cal, p):
    if cal["type"] == "platt":
        return sigmoid(cal["a"] * logit(p) + cal["b"])
    if cal["type"] == "isotonic":
        return float(np.interp(p, cal["x"], cal["y"]))
    if cal["type"] != "raw":
        raise ValueError("Unknown calibration")
    return p


def assess(query, docs, info, required=(), path=None):
    if not docs or set(required) - {d.metadata.get("document_id") for d in docs}:
        return dict(action="abstain", reason="missing evidence")
    try:
        m = json.loads((path or PATH).read_text(encoding="utf8"))
        if m["schema"] != SCHEMA or m["fields"] != FIELDS:
            raise ValueError("Feature mismatch")
        x = features(query, docs, info, required)
        p = calibrate(m["calibration"], raw(m["model"], x))
        lo, hi = m["thresholds"]
        if not all(map(isfinite, x)) or not 0 <= p <= 1 or not 0 <= lo < hi <= 1:
            raise ValueError("Invalid confidence")
        return dict(
            action="answer" if p >= hi else "abstain" if p < lo else "qualify",
            probability=p,
        )
    except (OSError, ValueError, TypeError, KeyError, IndexError, ArithmeticError):
        return dict(action="qualify", reason="confidence unavailable")
