"""Cohort projection. No retrieval qrels read for confirmation."""

import json
from zipfile import ZipFile
from evaluation.metrics import norm
from evaluation.phase7.data import archive
from evaluation.phase4c.qa_data import squad, HASHES
from . import ROOT, OUT, OLD, DEV, TEST, key, digest, read, checksum, report


def dev(name):
    if name == "scifact":
        from evaluation.phase3.splits import partitions
        from evaluation.phase3 import workload

        docs = workload(name)[0]
        rows = sorted(partitions()["validation"], key=lambda r: key(r["id"]))[96:160]
    elif name in DEV:
        docs, rows = archive(name, "dev" if name == "fiqa" else "train")
        old = (
            set(read(OLD / f"split-{name}.json")["ids"])
            if name == "nfcorpus"
            else set()
        )
        rows = [r for r in rows if r["id"] not in old][: 32 if name == "fiqa" else 64]
    else:
        raise ValueError(name)
    if (OUT / "lock.json").exists():
        assert (
            digest([list(docs.items()), rows]) == read(OUT / "lock.json")[name]["hash"]
        )
    return docs, rows


def reserve(pairs, excluded, seen, limit):
    ids = []
    for i, q in sorted(pairs, key=lambda r: key("phase8:" + r[0])):
        if i in excluded or norm(q) in seen:
            continue
        ids.append(i)
        seen.add(norm(q))
        if len(ids) == limit:
            break
    assert len(ids) == limit
    return ids


def lock():
    from sklearn.feature_extraction.text import TfidfVectorizer

    seen = set()
    plan = {}
    for d in DEV:
        docs, rows = dev(d)
        seen.update(norm(r["question"]) for r in rows)
        plan[d] = dict(
            ids=[r["id"] for r in rows],
            documents=len(docs),
            hash=digest([list(docs.items()), rows]),
        )
    for d in TEST:
        path = ROOT.parent / "7" / (d + ".zip")
        prev = read(OLD / f"split-{d}.json")
        assert checksum(path) == prev["archive_sha256"]
        with ZipFile(path) as z, z.open(d + "/queries.jsonl") as stream:
            q = {str(r["_id"]): r["text"] for line in stream if (r := json.loads(line))}
        old = set(prev["ids"])
        seen.update(norm(q[i]) for i in old)
        ids = reserve(q.items(), old, seen, 200)
        x = TfidfVectorizer(ngram_range=(1, 2)).fit_transform(
            [q[i] for i in ids + sorted(old)]
        )
        near = (x[:200] @ x.T).toarray()
        plan[d] = dict(
            ids=ids,
            archive=checksum(path),
            same_corpus_as_phase7=True,
            near_pairs_085=int((near[:, :200] > 0.85).sum() - 200) // 2,
            near_prior=int((near[:, 200:] > 0.85).sum()),
        )
    # SQuAD bundles annotations. Only project question, ID, article and context hash here.
    prior = {r["id"] for r in read(OLD.parent / "phase4c/qa-manifest.json")["cases"]}
    seen.update(norm(r["question"]) for _, _, r in squad("squad-train.json"))
    items = [
        (r["id"], r["question"], t, key(ctx)) for t, ctx, r in squad("squad-dev.json")
    ]
    titles = {t for i, q, t, c in items if i in prior}
    seen.update(norm(q) for i, q, t, c in items if i in prior)
    ids = reserve([(i, q) for i, q, t, c in items if t not in titles], prior, seen, 600)
    plan["qa"] = dict(
        ids=ids,
        articles=len({t for i, q, t, c in items if i in ids}),
        contexts=len({c for i, q, t, c in items if i in ids}),
        sources=HASHES,
    )
    ROOT.mkdir(exist_ok=True, parents=True)
    if (OUT / "lock.json").exists():
        assert plan == read(OUT / "lock.json")
    else:
        report("lock", plan)
    print({d: len(x["ids"]) for d, x in plan.items()})


if __name__ == "__main__":
    lock()
