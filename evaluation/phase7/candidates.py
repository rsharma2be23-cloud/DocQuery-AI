"""Raw features stay local. Public outputs contain metrics, costs and query IDs."""

import sys
import numpy as np
from time import perf_counter
from evaluation.phase2 import peak, timed
from evaluation.phase4c.metrics import latency, paired, coverage
from . import ROOT, OUT, save, read, compact, metrics, average, digest, oracle
from .data import dataset, DEV


def resources():
    import torch

    return dict(
        peak_process_bytes=peak(), peak_cuda_allocated=torch.cuda.max_memory_allocated()
    )


def ranks(x, k=500):
    return np.argsort(-x, kind="stable")[:k]


def normalize(x):
    return (x - x.min()) / max(float(np.ptp(x)), 1e-8)


def blend(xs, weights=None, mode="score", depth=200, damping=10):
    out = np.zeros_like(xs[0], dtype=np.float64)
    for x, w in zip(xs, weights or [1] * len(xs), strict=True):
        idx = ranks(x, depth)
        if mode != "score":
            idx = idx[x[idx] > 0] if x.min() == 0 else idx
            if not len(idx):
                continue
        if mode == "rrf":
            out[idx] += w / (damping + 1 + np.arange(len(idx)))
        elif mode == "rank":
            out[idx] += w * (1 - np.arange(len(idx)) / len(idx))
        else:
            out[idx] += w * normalize(x[idx])
    return out


def report(path, rows, orders, ms, **meta):
    assert len(rows) == len(orders) == len(ms)
    records = []
    for r, o, t in zip(rows, orders, ms):
        assert len(set(o)) == len(o)
        q = metrics(o, r["grades"])
        q["oracle20"] = oracle(o[:20], r["grades"])
        records.append(
            dict(
                id=r["id"],
                ms=float(t),
                scores={k: round(float(v), 7) for k, v in q.items()},
            )
        )
    summary = average([r["scores"] for r in records])
    compact(
        path,
        dict(
            meta=meta,
            latency_ms=latency(list(ms)),
            serial_qps=float(1000 / np.mean(ms)),
            mean=summary,
            rows=records,
        ),
    )
    print(
        path.stem, *[round(summary[k], 4) for k in ("ndcg@10", "recall@20")], flush=True
    )


def branch(name, docs, rows, domain):
    from evaluation.phase4x.branches import matrix, lexical

    texts = list(docs.values())
    start = perf_counter()
    meta = {}
    if name == "mini":
        from backend.services.vector_store import get_embedding_model

        model = get_embedding_model()
        old, x = matrix(domain)
        assert list(old.items()) == list(docs.items())
        meta.update(revision=model.revision, bytes=x.nbytes, prebuilt=True)

        def search(q):
            return x @ np.asarray(model.embed_query(q), dtype="f")
    elif name in ("small", "base", "granite"):
        from .dense import Dense, index

        model = Dense(name)
        x, s = index(model, texts)
        meta.update(
            revision=model.revision,
            bytes=x.nbytes,
            build_s=s,
            docs_s=len(x) / s,
            batch=model.batch,
            limit=512,
            precision="CUDA FP16",
        )

        def search(q):
            return x @ model.query(q)
    elif name == "bge":
        from backend.services.encoder import Encoder
        import os
        from .dense import index

        os.environ["RAG_ENCODER"] = "bge-small"
        os.environ["RAG_EMBED_THREADS"] = "3"
        model = Encoder()
        model.name = "bge"
        model.encode = lambda b: np.asarray(model.embed_documents(b), dtype="f")
        x, s = index(model, texts)
        meta.update(
            revision=model.revision,
            bytes=x.nbytes,
            build_s=s,
            docs_s=len(x) / s,
            batch=model.batch,
            limit=model.max_input_tokens,
            precision="CPU ONNX Q",
        )

        def search(q):
            return x @ np.asarray(model.embed_query(q), dtype="f")
    elif name == "splade":
        from evaluation.phase4x.neural import sparse_index, size
        from evaluation.phase4y.candidates import inverted

        model, x, ms = sparse_index(texts, "sparsefp")
        x.eliminate_zeros()
        assert (
            x.getnnz(axis=1).min() > 0
            and x.data.min() > 0
            and np.isfinite(x.data).all()
        )
        meta.update(
            bytes=size(x),
            build_s=ms / 1000,
            docs_s=len(texts) * 1000 / ms,
            nnz=int(x.nnz),
            min_terms=int(x.getnnz(axis=1).min()),
            precision="CPU FP32",
        )

        def search(q):
            v = model(q, 32)
            assert v.max() > 0
            return inverted(x, v)
    else:
        if name == "bm25":
            from evaluation.phase3 import ROOT as P3
            from backend.services.sparse import Sparse
            from pathlib import Path

            folder = next(
                Path(read(P3 / domain / "ready.json")["directory"]).rglob("vocab.json")
            ).parent
            model = Sparse(folder, len(texts), False)
            meta.update(
                bytes=sum(p.stat().st_size for p in folder.iterdir() if p.is_file()),
                prebuilt=True,
            )

            def search(q):
                return model.get_scores(q.lower().split())
        else:
            search = lexical(texts, name)
            s = perf_counter() - start
            arrays = [
                c.cell_contents
                for c in search.__closure__
                if hasattr(c.cell_contents, "indptr")
            ]
            from evaluation.phase4x.neural import size

            meta.update(
                build_s=s, docs_s=len(texts) / s, bytes=sum(size(x) for x in arrays)
            )
    meta["setup_wall_s"] = perf_counter() - start
    search("warm up")
    values, ms = [], []
    for r in rows:
        t = perf_counter()
        v = np.asarray(search(r["question"]), dtype="f")
        assert np.isfinite(v).all() and len(v) == len(texts)
        ranks(v)
        ms.append(1000 * (perf_counter() - t))
        values.append(v)
    meta.update(resources())
    return np.array(values), np.array(ms), meta


def features(domain, name):
    with np.load(ROOT / f"{domain}-{name}.npz") as z:
        return z["x"], z["ms"]


def experiment(domain, names):
    docs, rows = dataset(domain)
    keys = np.asarray(list(docs))
    for name in names:
        path = ROOT / f"{domain}-{name}.npz"
        dest = OUT / f"B-{domain}-{name}.json"
        if path.exists():
            x, ms = features(domain, name)
            meta = read(dest)["meta"]
        else:
            x, ms, meta = branch(name, docs, rows, domain)

        def ordered(a):
            idx = ranks(a)
            return (
                keys[idx]
                if name in ("base", "mini", "granite", "small", "bge")
                else keys[idx[a[idx] > 0]]
            )

        report(dest, rows[:64], [ordered(a) for a in x[:64]], ms[:64], **meta)
        if path.exists():
            continue
        np.savez(path.with_suffix(".tmp.npz"), x=x, ms=ms)
        path.with_suffix(".tmp.npz").replace(path)


if __name__ == "__main__":
    for name in sys.argv[1:]:
        for d in DEV:
            experiment(d, [name])
