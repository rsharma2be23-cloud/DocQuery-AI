"""Full development corpora. Lexical ablations and exact-neighbor controls."""

from collections import Counter
import re
import sys
import numpy as np
from scipy.sparse import csr_matrix
from sklearn.feature_extraction.text import TfidfVectorizer
from backend.services import sparse
from backend.services.vector_store import get_embedding_model
from evaluation.phase2 import timed, peak
from evaluation.phase3 import ROOT as P3, workload, metrics, read, digest
from evaluation.phase3.splits import partitions
from . import ROOT, stats, publish
from .tournament import average


def matrix(name):
    corpus = workload(name)[0]
    root = P3 / name
    key = read(root / "ready.json")["signature"][:12]
    x = np.vstack(
        [
            np.load(root / f"{key}-{i}.npy", allow_pickle=False)
            for i in range(0, len(corpus), 128)
        ]
    )
    assert len(x) == len(corpus)
    return corpus, x


def tokens(text):
    parts = re.findall(r"[a-z0-9]+(?:[-./][a-z0-9]+)*%?", text.casefold())
    return parts + [v for t in parts if "-" in t for v in t.split("-")]


def lexical(texts, kind):
    if kind == "char":
        vec = TfidfVectorizer(
            analyzer="char_wb", ngram_range=(3, 4), min_df=5, dtype=np.float32
        )
        x = vec.fit_transform(texts)
        return lambda q: (x @ vec.transform([q]).T).toarray().ravel()
    if kind == "bm25s":
        folder = ROOT / ("bm25-" + digest(texts)[:12])
        folder.mkdir(exist_ok=True, parents=True)
        sparse.build([t.lower().split() for t in texts], folder)
        model = sparse.Sparse(folder, len(texts), False)
        return lambda q: model.get_scores(q.lower().split())
    vocab = {}
    data = []
    indices = []
    ptr = [0]
    lengths = []
    for text in texts:
        words = tokens(text)
        counts = Counter(words)
        if kind == "title":
            counts.update(tokens(text.partition("\n")[0]))
        lengths.append(sum(counts.values()))
        for term, count in counts.items():
            indices.append(vocab.setdefault(term, len(vocab)))
            data.append(count)
        ptr.append(len(data))
    x = csr_matrix(
        (np.array(data, dtype="f"), indices, ptr), shape=(len(texts), len(vocab))
    ).tocsc()
    n = np.diff(x.indptr)
    idf = np.log1p((len(texts) - n + 0.5) / (n + 0.5))
    k, b = (0.9, 0.4) if kind == "tuned" else (1.5, 0.75)
    tf = x.data
    norm = (1 - b) + b * np.array(lengths)[x.indices] / np.mean(lengths)
    if kind == "L":
        value = tf / norm + 0.5
        weight = value * (k + 1) / (value + k)
    else:
        weight = tf * (k + 1) / (tf + k * norm) + int(kind == "plus")
    x.data = (weight * np.repeat(idf, n)).astype("f")

    def search(q):
        keys = [vocab[w] for w in tokens(q) if w in vocab]
        return np.asarray(x[:, keys].sum(axis=1)).ravel()

    return search


def top(scores, k=15):
    return sparse.top(scores, k).tolist()


def fuse(lists, weights=None, damping=60):
    scores = Counter()
    for branch, w in zip(lists, weights or [1] * len(lists), strict=True):
        for i, key in enumerate(branch, 1):
            scores[key] += w / (damping + i)
    return sorted(scores, key=lambda k: (-scores[k], k))


def summary(rows, keys, orders):
    return average(
        [
            metrics([keys[j] for j in order], r)
            | dict(
                candidate20=len(set(keys[j] for j in order[:20]) & set(r["gold"]))
                / len(r["gold"])
            )
            for r, order in zip(rows, orders, strict=True)
        ]
    )


def lexical_run(name, split):
    corpus, x = matrix(name)
    keys = list(corpus)
    rows = partitions()[split]
    model = get_embedding_model()
    qs = [r["question"] for r in rows]
    dense = [top(x @ np.asarray(model.embed_query(q), dtype="f")) for q in qs]
    result = {}
    for kind in ("bm25s", "technical", "tuned", "plus", "L", "title", "char"):
        search, ms = timed(lambda: lexical(list(corpus.values()), kind))
        measured = [timed(lambda: top(search(q))) for q in qs]
        orders, times = zip(*measured)
        if kind == "bm25s":
            empty = [i for i, order in enumerate(orders) if not order]
            vocabulary = {t for text in corpus.values() for t in text.lower().split()}
            result["empty_oov"] = sum(
                vocabulary.isdisjoint(qs[i].lower().split()) for i in empty
            )
        result[kind] = dict(
            ms=stats(times),
            build_ms=ms,
            empty=orders.count([]),
            recovered=sum(bool(orders[i]) for i in empty),
            alone=summary(rows, keys, orders),
            hybrid=summary(rows, keys, [fuse([d, s]) for d, s in zip(dense, orders)]),
            peak_bytes=peak(),
        )
        print(
            name,
            kind,
            result[kind]["empty"],
            result[kind]["hybrid"]["ndcg@10"],
            flush=True,
        )
    publish("lexical-" + name, result)


def indexes():
    import faiss

    faiss.omp_set_num_threads(2)
    corpus, x = matrix("scifact")
    keys = list(corpus)
    rows = partitions()["validation"]
    model = get_embedding_model()
    qs = np.array([model.embed_query(r["question"]) for r in rows], dtype="f")
    n, dim = x.shape
    path = ROOT / "full.npy"
    np.save(path, x)
    mapped = np.load(path, mmap_mode="r")

    def best(v, k=10):
        return np.argsort(-v, kind="stable")[:k]

    truth = [best(x @ q) for q in qs]
    result = {}

    def bench(name, fn, size, build=0):
        fn(qs[0])
        ranks, times = zip(*(timed(lambda: fn(q)) for q in qs))
        result[name] = dict(
            ms=stats(times),
            index_bytes=size,
            build_ms=build,
            peak_bytes=peak(),
            quality=summary(rows, keys, ranks),
            exact10=float(
                np.mean([len(set(r) & set(t)) / 10 for r, t in zip(ranks, truth)])
            ),
        )

    bench("numpy", lambda q: best(x @ q), x.nbytes)
    bench("mmap", lambda q: best(mapped @ q), path.stat().st_size)
    half = x.astype(np.float16)
    bench("half-storage", lambda q: best(half.astype("f") @ q), half.nbytes)
    scalar = np.rint(x * 127).astype(np.int8)
    binary = np.packbits(x > 0, axis=1)
    for name, query, size in [
        ("scalar", lambda q: scalar.astype("f") @ q, scalar.nbytes),
        (
            "sign",
            lambda q: -np.bitwise_count(binary ^ np.packbits(q > 0)).sum(1).astype(int),
            binary.nbytes,
        ),
    ]:
        bench(name, lambda q: best(query(q)), size)

        def rescore(q):
            subset = best(query(q), 100)
            return subset[best(x[subset] @ q)]

        bench(name + "-rescore100", rescore, size + x.nbytes)
    for factory in ("Flat", "HNSW16", "IVF64,Flat", "IVF64,PQ24x6"):
        index = faiss.index_factory(dim, factory, faiss.METRIC_INNER_PRODUCT)
        if factory.startswith("IVF"):
            index.nprobe = 8

        def build():
            index.train(x)
            index.add(x)

        _, ms = timed(build)
        bench(
            factory,
            lambda q: index.search(q[None, :], 10)[1][0],
            len(faiss.serialize_index(index)),
            ms,
        )
    publish("indexes", dict(n=n, results=result))
    print([(k, v["exact10"]) for k, v in result.items()])


if __name__ == "__main__":
    if sys.argv[1] == "indexes":
        indexes()
    else:
        lexical_run("scifact", "validation")
        lexical_run("nfcorpus", "external")
