"""Retrieval-time features shared by the development and application paths."""

from collections import Counter
from math import log
import re
import numpy as np
from .query_intent import detect_intent


def distribution(scores):
    if not scores:
        return [0.0] * 4
    total = sum(scores)
    entropy = (
        -sum((s / total) * log(s / total) for s in scores if s > 0) if total else 0
    )
    return [
        scores[0],
        scores[0] - (scores[1] if len(scores) > 1 else 0),
        entropy,
        float(np.std(scores)),
    ]


def entities(text):
    return set(re.findall(r"\b(?:[A-Z][\w-]+|\w*\d[\w-]*)\b", text))


def features(query, dense, sparse):
    words = query.split()
    intent = detect_intent(query).value
    d = [m["chunk_id"] for m, _, _ in dense]
    s = [m["chunk_id"] for m, _, _ in sparse]
    overlap = len(set(d[:5]) & set(s[:5]))
    numeric = len(re.findall(r"\d+(?:\.\d+)?", query))
    constraints = len(
        re.findall(r"\b(?:and|or|after|before|except|without|between)\b", query, re.I)
    )
    technical = sum(len(w) > 10 or w.isupper() or "-" in w for w in words)
    complexity = (
        constraints + int(len(words) > 16) + int(intent in ("comparison", "follow_up"))
    )
    return [
        len(words),
        technical,
        len(entities(query)),
        numeric,
        int(intent == "comparison"),
        constraints,
        int(intent == "follow_up"),
        complexity,
        overlap,
        int(bool(d and s and d[0] == s[0])),
        len({m.get("document_id") for m, _, _ in dense[:5] + sparse[:5]}),
        *distribution([1 / (1 + max(0, v or 0)) for _, v, _ in dense]),
        *distribution([max(0, v) for _, v, _ in sparse]),
    ]


def rule(x):
    if x[4] or x[7] >= 2:
        return "full"
    if x[9] and x[8] >= 2:
        return "hybrid"
    if x[3] and x[16] > 1.5 and x[8] >= 2:
        return "sparse"
    if x[12] > 0.055 and x[8]:
        return "dense"
    if not x[8] and x[12] < 0.01 and x[15]:
        return "correct"
    return "select" if x[8] else "full"


def decide(policy, query, dense, sparse):
    x = features(query, dense, sparse)
    route = rule(x)
    if policy == "learned" and route not in ("full", "correct"):
        from .learned import choose

        route = choose(x)
        if route in ("dense", "sparse", "hybrid") and not (x[9] or x[8] >= 3):
            route = "select"
    if route == "sparse" and len(sparse) < 10 or route == "dense" and len(dense) < 10:
        route = "full"
    return route, depth(route)


def category(query):
    intent = detect_intent(query).value
    if intent != "normal":
        return intent
    if re.search(r"\d", query):
        return "numerical"
    return "long" if len(query.split()) > 16 else "short"


def ranking_features(query, dense, sparse, fused):
    def lookup(branch):
        return {m["chunk_id"]: (i + 1, score) for i, (m, score, _) in enumerate(branch)}

    d, s = lookup(dense), lookup(sparse)
    words = lambda t: set(re.findall(r"\w+", t.casefold()))
    q = words(query)
    names = entities(query)
    numbers = set(re.findall(r"\d+(?:\.\d+)?", query))
    intent = detect_intent(query).value
    out = []
    for meta, rrf, text in fused:
        key = meta["chunk_id"]
        dr, dist = d.get(key, (99, 2))
        sr, bm = s.get(key, (99, 0))
        heading = meta.get("heading", "")
        title = meta.get("title") or text.partition("\n")[0][:180]
        overlap = lambda t: len(q & words(t)) / max(1, len(q))
        out.append(
            [
                1 / (1 + max(0, dist or 0)),
                bm,
                1 / dr,
                1 / sr,
                rrf,
                overlap(text),
                len(names & entities(text)),
                overlap(heading),
                len(numbers & set(re.findall(r"\d+(?:\.\d+)?", text))),
                len(text.split()),
                int("result" in meta.get("section", "").lower()),
                overlap(title),
                int(key in d and key in s),
                int(intent == "comparison"),
                int(intent == "follow_up"),
            ]
        )
    return out


RANK_FIELDS = "similarity lexical dense_rr lexical_rr fusion overlap entities heading numbers length results title agreement comparison followup".split()
ROUTES = ("dense", "sparse", "hybrid", "select", "full", "correct")


def depth(route):
    return {"select": 10, "full": 20, "correct": 30}.get(route, 0)


def branch_order(route, dense, sparse, fused):
    if route == "dense" and dense:
        return [(m, 1 / (i + 1), t) for i, (m, _, t) in enumerate(dense)]
    if route == "sparse" and sparse:
        return sparse
    return fused
