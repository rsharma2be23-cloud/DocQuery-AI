"""Load checked source archives and audit query overlap without altering the main cohort."""

import csv
import io
import json
from collections import defaultdict
from zipfile import ZipFile
from evaluation.metrics import norm
from evaluation.repro import digest, save
from . import ROOT, REPORT, checksum, key

ARCHIVES = {
    "scifact": (
        ".phase1/scifact.zip",
        "536e14446a0ba56ed1398ab1055f39fe852686ecad24a6306c80c490fa8e0165",
    ),
    "nfcorpus": (
        ".phase1/nfcorpus.zip",
        "efe5be03f8c5b86a5870102d0599d227c8c6e2484328e68c6522560385671b0b",
    ),
    "fiqa": (
        ".phase1/4x/fiqa.zip",
        "32c7df99ed21252fdfb2cf3f5673502a8d245ee0c44c4a133570d92ce2b3ad02",
    ),
}


def load(name, *, corpus=True):
    from pathlib import Path

    filename, expected = ARCHIVES[name]
    assert checksum(Path(filename)) == expected
    with ZipFile(filename) as archive:

        def records(member):
            with archive.open(f"{name}/{member}.jsonl") as source:
                for line in source:
                    yield json.loads(line)

        def judgments(split):
            path = f"{name}/qrels/{split}.tsv"
            scores = defaultdict(dict)
            if path not in archive.namelist():
                return scores
            with archive.open(path) as source:
                for q, d, score in list(
                    csv.reader(
                        io.TextIOWrapper(source, encoding="utf8"), delimiter="\t"
                    )
                )[1:]:
                    if int(score) > 0:
                        scores[q][d] = int(score)
            return scores

        gold = judgments("test")
        prior = judgments("train").keys() | judgments("dev").keys()
        queries = {str(r["_id"]): r["text"] for r in records("queries")}
        docs = (
            {
                str(r["_id"]): (r.get("title", "") + "\n" + r["text"]).strip()
                for r in records("corpus")
            }
            if corpus
            else {}
        )
    assert set(gold) <= queries.keys() and gold
    if corpus:
        assert all(set(grades) <= docs.keys() for grades in gold.values())
    rows = [
        dict(id=q, question=queries[q], grades=gold[q]) for q in sorted(gold, key=key)
    ]
    return docs, rows, {q: queries[q] for q in prior}


def overlap(rows, prior):
    historical = {norm(q) for q in prior.values()}
    tokens = [(q, set(q.split())) for q in historical]
    flags, seen = {}, set()
    for row in rows:
        question = norm(row["question"])
        words = set(question.split())
        near = any(
            question != old
            and len(words | w)
            and len(words & w) / len(words | w) >= 0.9
            for old, w in tokens
            if 0.9 * len(words) <= len(w) <= len(words) / 0.9
        )
        flags[row["id"]] = dict(
            prior_id=row["id"] in prior,
            prior_exact=question in historical,
            prior_jaccard90=near,
            test_repeat=question in seen,
        )
        seen.add(question)
    return flags


def manifest():
    results = {}
    for name in ARCHIVES:
        docs, rows, prior = load(name)
        flags = overlap(rows, prior)
        results[name] = dict(
            archive_sha256=ARCHIVES[name][1],
            corpus_sha256=digest(list(docs.items())),
            test_sha256=digest(rows),
            documents=len(docs),
            queries=len(rows),
            prior_queries=len(prior),
            strict_queries=sum(not any(v.values()) for v in flags.values()),
            flagged={k: v for k, v in flags.items() if any(v.values())},
            original_ids=[r["id"] for r in rows[:16]],
        )
    save(REPORT / "manifest.json", results)
    print(
        {
            k: (v["documents"], v["queries"], v["strict_queries"])
            for k, v in results.items()
        }
    )


if __name__ == "__main__":
    manifest()
