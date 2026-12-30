"""Fixed all-positive panels with hash distractors. Never use to estimate full-corpus recall."""

import numpy as np
from backend.services.vector_store import get_embedding_model
from evaluation.phase4x.models import Tokens, unit
from evaluation.phase4x.branches import matrix
from evaluation.phase4x.data import finance, vectors
from evaluation.phase4x import stats, ROOT as X
from evaluation.phase2 import timed, peak
from evaluation.phase3 import digest, save
from evaluation.phase3.splits import partitions
from .common import sample, summarize, mean, delta
from . import ROOT


def panels():
    for name, split in [
        ("scifact", "validation"),
        ("nfcorpus", "external"),
        ("finance", None),
    ]:
        if split:
            docs, x = matrix(name)
            rows = partitions()[split]
        else:
            docs, rows, _ = finance()
            x, _ = vectors(list(docs.values()), "fiqa-index")
        rows = sample(rows, 48)
        gold = {d for r in rows for d in r["gold"]}
        keys = sorted(gold | set(sorted(docs.keys() - gold, key=digest)[:512]))
        idx = {k: i for i, k in enumerate(docs)}
        texts = [docs[k] for k in keys]
        yield name, rows, keys, texts, x[[idx[k] for k in keys]]


def score(keys, rows, x, q, ms, ref=None):
    ranks = [[keys[j] for j in np.argsort(-v, kind="stable")[:100]] for v in q @ x.T]
    records = summarize(rows, ranks)
    return dict(
        quality=mean(records),
        paired=delta(ref if ref else records, records),
        query_ms=stats(ms),
        query_qps=len(ms) * 1000 / sum(ms),
        index_bytes=x.nbytes,
    ), records


def pilots():
    model = get_embedding_model()
    gte = Tokens("gte", 128, 4)

    def encode(texts):
        return unit(np.vstack([a.mean(0) for a in gte.encode(texts, batch=8)]))

    for name, rows, keys, texts, x in panels():
        dest = ROOT / (name + "-pilot.json")
        if dest.exists():
            continue
        q, ms = zip(*(timed(lambda: model.embed_query(r["question"])) for r in rows))
        base, ref = score(keys, rows, x, np.array(q, dtype="f"), ms)
        _, build = timed(lambda: model.embed_documents(texts[:32]))
        base.update(
            docs_s_sample=32000 / build,
            model_bytes=sum(p.stat().st_size for p in model_dir().rglob("*.onnx")),
            peak_bytes=peak(),
        )
        blocks = []
        elapsed = 0
        for i in range(0, len(keys), 64):
            batch = texts[i : i + 64]
            cache = ROOT / ("gte128-" + digest(batch) + ".npz")
            if not cache.exists():
                v, t = timed(lambda: encode(batch))
                tmp = cache.with_suffix(".tmp.npz")
                np.savez(tmp, v=v, t=t)
                tmp.replace(cache)
            with np.load(cache) as data:
                blocks.append(data["v"])
                elapsed += float(data["t"])
        q, ms = zip(*(timed(lambda: encode([r["question"]])[0]) for r in rows))
        alt, _ = score(keys, rows, np.vstack(blocks), np.vstack(q), ms, ref)
        alt.update(
            docs_s=len(keys) * 1000 / elapsed,
            model_bytes=next((X / "gte").rglob("*.onnx")).stat().st_size,
            peak_bytes=peak(),
        )
        save(
            dest,
            dict(
                signature=digest([keys, texts, rows]),
                queries=len(rows),
                documents=len(keys),
                ref=ref,
                mini=base,
                gte=alt,
            ),
        )
        print(
            name,
            len(keys),
            base["quality"]["ndcg@10"],
            alt["quality"]["ndcg@10"],
            flush=True,
        )


def model_dir():
    from pathlib import Path

    return Path(".phase1/fastembed/models--qdrant--all-MiniLM-L6-v2-onnx/snapshots")


if __name__ == "__main__":
    pilots()
