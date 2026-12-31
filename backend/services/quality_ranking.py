"""Pure exact retrieval on a caller-authorized, bounded document snapshot."""

import numpy as np


def order(scores, k):
    return np.argsort(-scores, kind="stable")[:k]


def scale(scores):
    return (scores - scores.min()) / max(float(np.ptp(scores)), 1e-8)


def first_stage(matrix, query, lexical, weight, feedback):
    """Add a local centroid and technical lexical scores without changing evidence."""
    raw = matrix @ query
    if not np.isfinite(raw).all():
        raise ValueError("Non-finite embedding score")
    if not feedback and not weight:
        return raw
    out = np.zeros(len(raw), dtype=float)

    def add(scores, w):
        idx = order(scores, 200)
        out[idx] += w * scale(scores[idx])

    add(raw, 1)
    if feedback:
        centroid = matrix[order(raw, 3)].mean(0)
        add(matrix @ (0.8 * query + 0.2 * centroid), 0.6)
        out /= 1.6
    if weight:
        if lexical.shape != raw.shape or not np.isfinite(lexical).all():
            raise ValueError("Misaligned lexical scores")
        add(lexical, weight)
    return out


def rerank(prior, logits, share):
    if (
        prior.shape != logits.shape
        or not np.isfinite(logits).all()
        or not 0 <= share <= 1
    ):
        raise ValueError("Invalid ranking inputs")
    return order((1 - share) * scale(prior) + share * scale(logits), len(prior))


from threading import Lock
from time import monotonic


class Snapshot:
    """Bounded local search. Caller supplies a single authorized immutable corpus."""

    def __init__(
        self,
        texts,
        matrix,
        encode,
        lexical,
        score,
        *,
        weight,
        feedback,
        depth,
        share,
        seconds=15,
    ):
        if (
            matrix.ndim != 2
            or len(texts) != len(matrix)
            or not 1 <= len(texts) <= 60000
        ):
            raise ValueError("Bad snapshot dimensions")
        if (
            not 1 <= depth <= 200
            or not 0 < seconds <= 60
            or not 0 <= weight <= 1
            or not 0 <= share <= 1
        ):
            raise ValueError("Invalid quality profile")
        if (weight and lexical is None) or (share and score is None):
            raise ValueError("Missing branch")
        self.texts = tuple(texts)
        self.matrix = matrix
        self.encode = encode
        self.lexical = lexical
        self.score = score
        self.weight = weight
        self.feedback = feedback
        self.depth = depth
        self.share = share
        self.seconds = seconds
        self.lock = Lock()

    def search(self, query):
        if not isinstance(query, str) or not query.strip() or len(query) > 16384:
            raise ValueError("Invalid query length")
        deadline = monotonic() + self.seconds

        def check():
            if monotonic() > deadline:
                raise TimeoutError("Quality search deadline exceeded")

        if not self.lock.acquire(blocking=False):
            raise RuntimeError("Snapshot busy")
        try:
            vec = self.encode(query)
            check()
            lex = self.lexical(query) if self.weight else None
            raw = first_stage(self.matrix, vec, lex, self.weight, self.feedback)
            ids = order(raw, self.depth)
            check()
            final = ids
            if self.share:
                scores = self.score([(query, self.texts[i]) for i in ids])
                check()
                final = ids[rerank(raw[ids], np.asarray(scores), self.share)]
            return ids.tolist(), final.tolist()
        finally:
            self.lock.release()
