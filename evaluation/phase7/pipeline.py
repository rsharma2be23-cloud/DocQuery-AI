"""Opt-in private, exact offline pipeline. No fallback or hosted inference."""

from time import perf_counter
from backend.services.quality_ranking import Snapshot
from .combine import GRID, project
from .dense import Dense, index
from .rankers import ranker
from . import OUT, read


def profile(spec):
    b, m, k, w = spec
    arm, lex, fb = (
        GRID[b]
        if b in GRID
        else {"granite": (None, 0, False), "duo": (None, 0.5, False)}[b]
    )
    return dict(adapter=arm, weight=lex, feedback=fb, model=m, depth=k, share=w)


def build(texts, config, *, benchmark=False):
    from evaluation.phase4x.branches import lexical
    import numpy as np

    if not 1 <= len(texts) <= 60000:
        raise ValueError("Bad snapshot size")
    model = Dense("granite")
    proj = project(config["adapter"])
    if benchmark:
        matrix, s = index(model, texts)
    else:
        begin = perf_counter()
        matrix = np.vstack(
            [model.encode(texts[i : i + 12]) for i in range(0, len(texts), 12)]
        )
        s = perf_counter() - begin
    start = perf_counter()
    matrix = proj(matrix)
    lex = lexical(texts, "tuned") if config["weight"] else None
    size = matrix.nbytes
    if lex:
        for cell in lex.__closure__:
            v = cell.cell_contents
            if hasattr(v, "indptr"):
                size += v.indices.nbytes + v.data.nbytes + v.indptr.nbytes
    s += perf_counter() - start
    scorer = ranker(config["model"]) if config["model"] else None
    pipeline = Snapshot(
        texts,
        matrix,
        lambda q: proj(model.query(q)),
        lex,
        scorer.predict if scorer else None,
        **{k: config[k] for k in ("weight", "feedback", "depth", "share")},
    )
    return pipeline, dict(build_s=s, docs_s=len(texts) / s, array_bytes=size)


def frozen():
    return read(OUT / "freeze.json")["profiles"]
