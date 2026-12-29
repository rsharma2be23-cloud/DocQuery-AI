"""Development-only FiQA adapter with fixed selection and local vector checkpoints."""

from hashlib import sha256
import csv
import io
import json
from zipfile import ZipFile
from collections import defaultdict
import numpy as np
from evaluation.phase3 import workload, norm, save, digest
from evaluation.phase3.splits import partitions
from backend.services.vector_store import get_embedding_model
from evaluation.phase2 import timed, peak
from . import ROOT

ARCHIVE = "32c7df99ed21252fdfb2cf3f5673502a8d245ee0c44c4a133570d92ce2b3ad02"


def order(key):
    return sha256(key.encode()).digest()


def finance():
    path = ROOT / "fiqa.zip"
    with path.open("rb") as f:
        if sha256(f.read()).hexdigest() != ARCHIVE:
            raise ValueError("Unexpected FiQA archive")
    rel = defaultdict(set)
    with ZipFile(path) as z:
        with z.open("fiqa/qrels/dev.tsv") as f:
            rows = csv.reader(io.TextIOWrapper(f), delimiter="\t")
            next(rows)
            for q, d, v in rows:
                if int(v) > 0:
                    rel[q].add(d)

        def records(file):
            with z.open("fiqa/" + file + ".jsonl") as stream:
                for line in stream:
                    item = json.loads(line)
                    yield str(item["_id"]), item["text"].strip()

        queries = {k: q for k, q in records("queries") if k in rel}
        corpus = dict(records("corpus"))
    positives = set.union(*rel.values())
    others = sorted(corpus.keys() - positives, key=order)[:4096]
    docs = {k: corpus[k] for k in sorted(positives | set(others))}
    previous = {norm(r["question"]) for group in partitions().values() for r in group}
    sources = {
        sha256(norm(t).encode()).digest()
        for name in ("scifact", "nfcorpus")
        for t in workload(name)[0].values()
    }
    normalized = [sha256(norm(t).encode()).digest() for t in docs.values()]
    seen = set()
    rows = []
    for k in sorted(queries, key=order):
        key = norm(queries[k])
        if key and key not in previous and key not in seen:
            rows.append(dict(id=k, question=queries[k], gold=sorted(rel[k])))
            seen.add(key)
    info = dict(
        archive=ARCHIVE,
        dev=len(rel),
        positives=len(positives),
        documents=len(docs),
        selected_ids=[r["id"] for r in rows[:64]],
        prior_questions=sum(norm(q) in previous for q in queries.values()),
        duplicate_or_empty_or_prior=len(rel) - len(rows),
        prior_docs=len(sources.intersection(normalized)),
        duplicate_docs=len(docs) - len(set(normalized)),
        signature=digest([docs, rows[:64]]),
    )
    return docs, rows[:64], info


def vectors(texts, tag):
    model = get_embedding_model()
    assert model.key == "mini"
    blocks = []
    elapsed = 0
    for i in range(0, len(texts), 64):
        batch = texts[i : i + 64]
        path = ROOT / tag / (digest([model.revision, model.batch, batch]) + ".npz")
        if not path.exists():
            x, ms = timed(lambda: model.embed_documents(batch))
            path.parent.mkdir(exist_ok=True, parents=True)
            tmp = path.with_suffix(".tmp.npz")
            np.savez(tmp, x=np.array(x, dtype="f"), ms=ms)
            tmp.replace(path)
            if i % 512 == 0:
                print(tag, i, flush=True)
        with np.load(path, allow_pickle=False) as z:
            blocks.append(z["x"])
            elapsed += float(z["ms"])
    return np.vstack(blocks), elapsed


if __name__ == "__main__":
    docs, rows, info = finance()
    x, ms = vectors(list(docs.values()), "fiqa-index")
    save(ROOT / "finance.json", info | dict(ms=ms, peak_bytes=peak(), bytes=x.nbytes))
    print(len(docs), ms)
