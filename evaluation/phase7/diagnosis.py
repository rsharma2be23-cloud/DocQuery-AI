"""Replay archived CUDA stages and compare wider, exact full-corpus pools."""

import re
import numpy as np
from evaluation.phase4c import ROOT as OLD, REPORT
from evaluation.phase4c.data import load, ARCHIVES
from evaluation.phase4c.metrics import rank_metrics, coverage
from evaluation.phase4x.branches import matrix, fuse
from backend.services.vector_store import get_embedding_model
from backend.services.sparse import Sparse, top
from evaluation.phase3 import ROOT as P3
from . import OUT, ROOT, DEPTHS, average, compact, digest, read, save, oracle


def gap(run, grades):
    d, b, c, f = [
        set(run[k]) & grades.keys() for k in ("dense", "lexical", "candidates", "final")
    ]

    def score(s):
        return rank_metrics(run[s], grades)["ndcg@10"]

    limit = oracle(run["candidates"], grades)
    return dict(
        positive=len(grades),
        dense_only=len(d - b),
        bm25_only=len(b - d),
        fusion_removed=len((d | b) - c),
        hit=int(bool(c)),
        coverage=coverage(run["candidates"], grades),
        demoted10=len(
            (set(run["candidates"][:10]) - set(run["final"][:10])) & grades.keys()
        ),
        oracle=limit,
        candidate_gap=1 - limit,
        rank_gap=limit - score("final"),
        rerank_delta=score("final") - score("candidates"),
        ndcg=score("final"),
        overlap=len(set(run["dense"]) & set(run["lexical"])),
    )


def run(name):
    docs, rows, _ = load(name)
    keys = list(docs)
    directory = OLD / "fiqa" if name == "fiqa" else P3 / name
    state = read(directory / "ready.json")
    if name == "fiqa":
        x = np.vstack(
            [
                np.load(directory / f"{state['signature'][:12]}-{i}.npz")["x"]
                for i in range(0, len(keys), 256)
            ]
        )
    else:
        original, x = matrix(name)
        assert list(original.items()) == list(docs.items())
    index = next(
        __import__("pathlib").Path(state["directory"]).rglob("vocab.json")
    ).parent
    bm = Sparse(index, len(keys), False)
    encoder = get_embedding_model()
    assert len(x) == len(keys)
    x = x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-9)
    out = {}
    for r in rows:
        q = r["question"]
        g = r["grades"]
        a = read(OLD / "rank" / "cuda" / name / (digest(r["id"]) + ".json"))
        assert not a["error"] and a["id"] == r["id"]
        v = np.array(encoder.embed_query(q), dtype="f")
        dense = np.argsort(-(x @ v), kind="stable")[:500].tolist()
        bmids = list(map(int, top(bm.get_scores(q.lower().split()), 500)))
        exact = {keys[i] for i in dense[:15]}
        rec = gap(a, g)
        rec.update(
            ann_overlap15=len(exact & set(a["dense"])) / 15,
            ann_missed_positive=len((exact - set(a["dense"])) & g.keys()),
            short_query=int(len(q.split()) < 4),
            technical=int(bool(re.search(r"[A-Z]{2,}|\d|\w-\w", q))),
            lexical_mismatch=int(
                not any(
                    set(q.lower().split()) & set(docs[i].lower().split()) for i in g
                )
            ),
            long_positive=int(any(len((q + " " + docs[i]).split()) > 400 for i in g)),
            no_title_proxy=int(any("\n" not in docs[i] for i in g)),
        )
        for k in DEPTHS:
            pool = [keys[i] for i in fuse([dense[:k], bmids[:k]])[:k]]
            rec.update(
                {
                    f"wide_{k}_{m}": v
                    for m, v in dict(
                        recall=coverage(pool, g),
                        oracle=oracle(pool, g),
                        oracle_rr=int(bool(set(pool) & g.keys())),
                        dense=coverage([keys[i] for i in dense[:k]], g),
                        bm25=coverage([keys[i] for i in bmids[:k]], g),
                    ).items()
                }
            )
        out[r["id"]] = rec
    compact(OUT / f"diagnosis-{name}.json", out)
    print(name, len(out), average(list(out.values()))["ndcg"], flush=True)
    return list(out.values())


if __name__ == "__main__":
    records = {}
    for name in ARCHIVES:
        dest = OUT / f"diagnosis-{name}.json"
        records[name] = list(read(dest).values()) if dest.exists() else run(name)
    pooled = sum(records.values(), [])
    baseline = read(REPORT / "retrieval.json")
    assert (
        abs(
            average(pooled)["ndcg"] - baseline["aggregate"]["cuda"]["pooled"]["ndcg@10"]
        )
        < 1e-8
    )
    save(
        OUT / "diagnosis.json",
        {k: average(v) for k, v in dict(records, pooled=pooled).items()},
    )
