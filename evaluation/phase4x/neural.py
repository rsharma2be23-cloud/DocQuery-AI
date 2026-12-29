"""Reduced-corpus neural sparse, GTE and late pooling development pilots."""

import sys
from time import perf_counter

import numpy as np
from scipy.sparse import csr_matrix, vstack
from backend.services import windows
from backend.services.vector_store import get_embedding_model
from evaluation.phase2 import peak, timed
from evaluation.phase3 import digest, workload
from evaluation.phase3.splits import partitions
from . import ROOT, stats, publish
from .models import Tokens, unit
from .branches import lexical, top, fuse, summary
from .data import vectors


class SparseEncoder:
    def __init__(self, name="splade"):
        self.model = Tokens(name, 128, 4)

    def __call__(self, text, k=64):
        # Max of log(1+ReLU(logit)) over non-padding tokens. Max commutes
        # with this monotone activation, keeping temporary memory bounded.
        logits = self.model.encode([text])[0].max(axis=0)
        values = np.log1p(np.maximum(logits, 0))
        keep = top(values, k)
        return csr_matrix(
            (values[keep], ([0] * len(keep), keep)), shape=(1, len(values))
        )


def size(x):
    return x.indices.nbytes + x.data.nbytes + x.indptr.nbytes


def sparse_index(texts, name):
    model = SparseEncoder(name)
    version = "int8-128-64" if name == "splade" else "fp-128-64"
    blocks = []
    total = 0
    for start in range(0, len(texts), 16):
        batch = texts[start : start + 16]
        path = ROOT / "sparse" / (digest([version, batch]) + ".npz")
        if not path.exists():
            block, ms = timed(lambda: vstack([model(t) for t in batch], format="csr"))
            path.parent.mkdir(parents=True, exist_ok=True)
            tmp = path.with_suffix(".tmp.npz")
            np.savez(
                tmp, ms=ms, data=block.data, indices=block.indices, ptr=block.indptr
            )
            tmp.replace(path)
        with np.load(path, allow_pickle=False) as z:
            blocks.append(
                csr_matrix(
                    (z["data"], z["indices"], z["ptr"]), shape=(len(batch), 30522)
                )
            )
            total += float(z["ms"])
    index = vstack(blocks, format="csc")
    return model, index, total


def dense_gte(texts, qs, rows, keys):
    model = Tokens("gte", 512, 4)
    qdata = [timed(lambda: unit(model.encode([q])[0].mean(0))) for q in qs]

    def evaluate(x, parents, ms):
        def search(v):
            scores = x @ v
            merged = np.full(len(keys), -np.inf)
            np.maximum.at(merged, parents, scores)
            return top(merged, 20)

        runs = [timed(lambda: search(v)) for v, _ in qdata]
        return dict(
            chunks=len(parents),
            bytes=x.nbytes,
            ms=ms,
            documents_s=len(keys) * 1000 / ms,
            query_ms=stats([a[1] + b[1] for a, b in zip(qdata, runs)]),
            quality=summary(rows, keys, [r[0] for r in runs]),
        )

    full = []
    late = []
    parent = []
    spans = []
    start = perf_counter()
    for i in range(0, len(texts), 4):
        batch = texts[i : i + 4]
        for j, (text, tokens) in enumerate(zip(batch, model.encode(batch))):
            full.append(tokens.mean(0))
            offsets = model.tok.encode(text).offsets
            for a in range(1, len(tokens) - 1, 96):
                b = min(a + 96, len(tokens) - 1)
                late.append(tokens[a:b].mean(0))
                parent.append(i + j)
                spans.append([i + j, offsets[a][0], offsets[b - 1][1]])
    ms = 1000 * (perf_counter() - start)
    result = {
        "full": evaluate(unit(np.vstack(full)), np.arange(len(keys)), ms),
        "late96": evaluate(unit(np.vstack(late)), parent, ms),
    }
    result["late96"]["span_digest"] = digest(spans)
    result["late96"]["truncated_documents"] = sum(
        b < len(texts[i].rstrip()) for i, b in {i: b for i, a, b in spans}.items()
    )
    return result


def run(split, name="splade"):
    corpus = workload("scifact" if split == "validation" else "nfcorpus")[0]
    rows = sorted(partitions()[split], key=lambda r: digest(r["id"]))[:24]
    positives = {k for r in rows for k in r["gold"]}
    # Exclude no positives. Limit the NFCorpus pilot by sampling fewer queries.
    if split == "external":
        rows = rows[:6]
        positives = {k for r in rows for k in r["gold"]}
    keys = sorted(positives | set(sorted(corpus.keys() - positives, key=digest)[:256]))
    texts = [corpus[k] for k in keys]
    qs = [r["question"] for r in rows]
    result = dict(n=len(rows), documents=len(keys), signature=digest([keys, rows]))
    model = get_embedding_model()
    x, ms = vectors(texts, "mini-pilot")
    dense = [
        timed(lambda: top(x @ np.asarray(model.embed_query(q), dtype="f"), 20))
        for q in qs
    ]
    result["mini"] = dict(
        ms=ms,
        bytes=x.nbytes,
        query_ms=stats([m for _, m in dense]),
        documents_s=len(keys) * 1000 / ms,
    )
    bm, build = timed(lambda: lexical(texts, "bm25s"))
    lexical_rows = [timed(lambda: top(bm(q), 20)) for q in qs]
    result["bm25s"] = dict(
        ms=build,
        query_ms=stats([m for _, m in lexical_rows]),
        bytes=sum(
            p.stat().st_size for p in (ROOT / ("bm25-" + digest(texts)[:12])).iterdir()
        ),
    )
    encoder, index, ms = sparse_index(texts, name)
    sparse_rows = [
        timed(lambda: top((index @ encoder(q, 32).T).toarray().ravel(), 20)) for q in qs
    ]
    result["splade"] = dict(
        encoder=name,
        empty_documents=int(sum(index.getnnz(axis=1) == 0)),
        empty_results=sum(not rank for rank, _ in sparse_rows),
        ms=ms,
        bytes=size(index),
        peak_bytes=peak(),
        documents_s=len(keys) * 1000 / ms,
        query_ms=stats([m for _, m in sparse_rows]),
    )
    arms = dict(d=dense, b=lexical_rows, s=sparse_rows)
    for combo in ("d", "b", "s", "db", "ds", "dbs"):
        r = []
        times = []
        for i in range(len(qs)):
            orders, elapsed = zip(*(arms[k][i] for k in combo))
            rank, extra = timed(lambda: fuse(orders))
            r.append(rank)
            times.append(sum(elapsed) + extra)
        result[combo] = dict(quality=summary(rows, keys, r), serial_ms=stats(times))
    if name == "sparsefp":
        publish("sparsefp-" + split, result)
        print(split, result["s"]["quality"], flush=True)
        return
    result["gte"] = dense_gte(texts, qs, rows, keys)
    if split == "validation":
        for kind in ("token", "sentence", "section", "hierarchical", "title"):
            start = perf_counter()
            parts = []
            parents = []
            offsets = []
            for i, text in enumerate(texts):
                for chunk, a, b, _ in windows.segments(
                    text, "sentence" if kind == "title" else kind, 96, 0.1
                ):
                    assert text[a:b] == chunk
                    parts.append(
                        (
                            text.partition("\n")[0] + "\n"
                            if kind == "title" and a
                            else ""
                        )
                        + chunk
                    )
                    parents.append(i)
                    offsets.append([i, a, b])
            seg = 1000 * (perf_counter() - start)
            emb, cost = vectors(parts, "mini-chunk")

            def search(q):
                scores = emb @ np.asarray(model.embed_query(q), dtype="f")
                merged = np.full(len(keys), -np.inf)
                np.maximum.at(merged, parents, scores)
                return top(merged, 20)

            runs = [timed(lambda: search(q)) for q in qs]
            result[kind] = dict(
                chunks=len(parts),
                ms=seg + cost,
                bytes=emb.nbytes,
                span_digest=digest(offsets),
                quality=summary(rows, keys, [a for a, _ in runs]),
                query_ms=stats([b for _, b in runs]),
            )
    result["peak_bytes"] = peak()
    publish("neural-" + split, result)
    print(
        split,
        {
            k: round(r["quality"]["ndcg@10"], 4)
            for k, r in result.items()
            if isinstance(r, dict) and "quality" in r
        },
    )


if __name__ == "__main__":
    run(*sys.argv[1:])
