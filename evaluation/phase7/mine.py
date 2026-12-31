"""Private train-only examples for adapters and a pairwise reranker."""

from pathlib import Path
import numpy as np
from time import perf_counter
from evaluation.phase3.splits import partitions
from evaluation.phase4c.data import load
from evaluation.phase4c import ROOT as OLD
from evaluation.phase3 import ROOT as P3
from evaluation.phase4x.branches import matrix
from evaluation.metrics import norm
from backend.services.vector_store import get_embedding_model
from backend.services.sparse import Sparse, top
from . import ROOT, OUT, read, save, key, digest
from .data import DEV, dataset, archive
from .candidates import ranks, resources
from .rankers import ranker


def mine():
    start = perf_counter()
    forbidden = set()
    blocked = set()
    for name in DEV:
        docs, rows = dataset(name)
        forbidden.update(norm(r["question"]) for r in rows)
        blocked.update(norm(docs[k]) for r in rows for k in r["grades"])
    for d in (*DEV, "fiqa"):
        # Overlap audit only. Historical grades do not enter training.
        forbidden.update(norm(r["question"]) for r in load(d, corpus=False)[1])
    model = get_embedding_model()
    teacher = ranker("L4-cuda")
    for d, n in (("scifact", 96), ("fiqa", 48)):
        dest = ROOT / f"mine-{d}.json"
        docs, rows = archive(d, "train")
        root = P3 / d if d == "scifact" else OLD / d
        state = read(root / "ready.json")
        if d == "scifact":
            rows = partitions()["fit"]
            original, x = matrix(d)
            assert list(original.items()) == list(docs.items())
        else:
            x = np.vstack(
                [
                    np.load(root / f"{state['signature'][:12]}-{i}.npz")["x"]
                    for i in range(0, len(docs), 256)
                ]
            )
        bm = Sparse(
            next(Path(state["directory"]).rglob("vocab.json")).parent, len(docs), False
        )
        keys = list(docs)
        selected = read(dest) if dest.exists() else []
        seen = {r["id"] for r in selected}
        forbidden.update(norm(r["q"]) for r in selected)
        for row in sorted(rows, key=lambda r: key(r["id"])):
            if len(selected) == n:
                break
            q = row["question"]
            g = row["grades"]
            if (
                row["id"] in seen
                or norm(q) in forbidden
                or any(norm(docs[k]) in blocked for k in g)
            ):
                continue
            p = sorted(g, key=lambda i: (-g[i], i))[0]
            a = ranks(x @ np.asarray(model.embed_query(q), dtype="f"), 10)
            b = top(bm.get_scores(q.lower().split()), 10)
            ids = list(
                dict.fromkeys(
                    keys[i]
                    for i in [*a[:4], *b[:4]]
                    if keys[i] not in g
                    and norm(docs[keys[i]]) not in blocked
                    and norm(docs[keys[i]]) != norm(docs[p])
                )
            )
            scores = teacher.predict([(q, docs[k]) for k in [p] + ids])
            ok = [i for i, s in enumerate(scores[1:]) if s < scores[0] - 0.5]
            if not ok:
                continue
            j = max(ok, key=lambda i: scores[i + 1])
            selected.append(
                dict(
                    domain=d,
                    id=row["id"],
                    q=q,
                    p=p,
                    h=ids[j],
                    gold=sorted(g),
                    margin=float(scores[0] - scores[j + 1]),
                )
            )
            forbidden.add(norm(q))
            save(dest, selected)
        assert len(selected) == n
        print(d, n, flush=True)
    both = read(ROOT / "mine-scifact.json") + read(ROOT / "mine-fiqa.json")
    save(
        OUT / "mining.json",
        dict(
            fingerprint=digest(both),
            queries=[key(norm(r["q"])) for r in both],
            counts=[96, 48],
            blocked_dev_texts=len(blocked),
            wall_s=perf_counter() - start,
            **resources(),
        ),
    )


if __name__ == "__main__":
    mine()
