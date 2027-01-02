"""Blockwise AnswerAI document token generation for MaxSim."""

import string
from time import perf_counter
import numpy as np
from . import ROOT, cache, digest
from .protocol import dev


def encoder():
    from evaluation.phase4x.models import Tokens

    model = Tokens("col", 127, 4)
    model.skip = {model.tok.token_to_id(t) for t in string.punctuation}
    return model


def blocks(model, docs):
    for start in range(0, len(docs), 48):
        texts = docs[start : start + 48]
        path = ROOT / "tokens" / (digest(["col127", texts]) + ".npz")
        if not path.exists():
            t = perf_counter()
            rows = model.encode(texts, batch=8, marker=2)
            cache(
                path,
                x=np.vstack(rows),
                lengths=[len(r) for r in rows],
                seconds=perf_counter() - t,
            )
        with np.load(path) as z:
            yield z["x"], z["lengths"], float(z["seconds"])


if __name__ == "__main__":
    docs, _ = dev("nfcorpus")
    print(sum(s for x, l, s in blocks(encoder(), list(docs.values()))))
