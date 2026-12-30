"""Build bounded train-only weak negatives and a teacher margin per triple."""

import numpy as np
from evaluation.datasets import beir
from evaluation.phase3 import digest, norm, read, save
from evaluation.phase3.splits import partitions
from evaluation.phase3.mining import dataset
from evaluation.phase4x.branches import matrix, top, fuse, lexical
from evaluation.phase4x.models import ranker
from backend.services.vector_store import get_embedding_model
from . import ROOT
from .common import sample


def mine():
    parts = partitions()
    groups = dataset()
    teacher = ranker("L2-int8")
    teacher.tokenizer.enable_truncation(max_length=192)
    seen = {
        norm(r["question"])
        for split, rows in parts.items()
        if split != "fit"
        for r in rows
    }
    result = {}
    for name, n in [("scifact", 128), ("nfcorpus", 64)]:
        docs, x = matrix(name)
        keys = list(docs)
        if name == "nfcorpus":
            _, rows = beir(".phase1/nfcorpus.zip", name, "train")
            bm = lexical(list(docs.values()), "bm25s")
            enc = get_embedding_model()
        else:
            rows = parts["fit"]
        triples = []
        for row in sample(rows, len(rows)):
            q = row["question"]
            if norm(q) in seen:
                continue
            assert row["split"] == "train"
            gold = set(row["gold"])
            p = sorted(gold)[0]
            if name == "scifact":
                neg = list(groups.get(row["id"], {}).get("hard", {}))
            else:
                d = top(x @ np.array(enc.embed_query(q), dtype="f"))
                b = top(bm(q))
                neg = [keys[i] for i in fuse([d, b])[2:]]
            terms = set(norm(docs[p]).split())
            neg = [
                i
                for i in neg
                if i not in gold
                and len(terms & set(norm(docs[i]).split())) < 0.6 * len(terms)
            ]
            if not neg:
                continue
            pairs = [(q, docs[i]) for i in [p] + neg[:2]]
            cache = ROOT / "teacher" / (digest(["L2-192", pairs]) + ".json")
            if not cache.exists():
                save(cache, teacher.predict(pairs).tolist())
            scores = read(cache)
            j = next((i for i, v in enumerate(scores[1:]) if v < scores[0]), None)
            if j is None:
                continue
            triples.append(
                dict(
                    id=row["id"],
                    q=q,
                    p=p,
                    h=neg[j],
                    gold=sorted(gold),
                    margin=scores[0] - scores[j + 1],
                    domain=name,
                )
            )
            seen.add(norm(q))
            if len(triples) == n:
                break
        assert len(triples) == n
        result[name] = triples
        print(name, len(triples), flush=True)
    save(ROOT / "triples.json", result)


if __name__ == "__main__":
    mine()
