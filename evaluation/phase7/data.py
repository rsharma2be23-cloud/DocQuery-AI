from zipfile import ZipFile
import json, csv, io
from collections import defaultdict
from evaluation.phase4c.data import ARCHIVES
from evaluation.metrics import norm
from . import ROOT, OUT, key, digest, checksum, save, read

DEV = ("scifact", "nfcorpus")
TEST = ("arguana", "scidocs")


def archive(name, split):
    if name in TEST:
        frozen = read(OUT / "freeze.json")
        path = ROOT / (name + ".zip")
        assert checksum(path) == frozen["archives"][name]
    else:
        path = ARCHIVES[name][0]
    with ZipFile(path) as z:

        def records(file):
            with z.open(f"{name}/{file}.jsonl") as f:
                for line in f:
                    yield json.loads(line)

        docs = {
            str(r["_id"]): (r.get("title", "") + "\n" + r["text"]).strip()
            for r in records("corpus")
        }
        queries = {str(r["_id"]): r["text"] for r in records("queries")}
        labels = defaultdict(dict)
        with z.open(f"{name}/qrels/{split}.tsv") as f:
            reader = csv.reader(io.TextIOWrapper(f, encoding="utf8"), delimiter="\t")
            next(reader)
            for q, d, g in reader:
                if int(g) > 0:
                    labels[q][d] = int(g)
    return docs, [
        dict(id=q, question=queries[q], grades=labels[q])
        for q in sorted(labels, key=key)
    ]


def dataset(name):
    if name in DEV:
        from evaluation.phase3.splits import partitions
        from evaluation.phase3 import workload

        docs = workload(name)[0]
        group = partitions()["validation" if name == "scifact" else "external"]
        rows = sorted(group, key=lambda r: key(r["id"]))[:96]
        assert len(rows) == 96
        path, expected = ARCHIVES[name]
        from pathlib import Path

        assert checksum(Path(path)) == expected
    else:
        assert name in TEST
        docs, all_rows = archive(name, "test")
        rows = all_rows[:100]
        expected = checksum(ROOT / (name + ".zip"))
    assert all(r["grades"].keys() <= docs.keys() for r in rows)
    seen = {norm(r["question"]) for r in rows}
    summary = dict(
        documents=len(docs),
        queries=len(rows),
        duplicate_queries=len(rows) - len(seen),
        duplicate_docs=len(docs) - len({norm(t) for t in docs.values()}),
        judgments=sum(len(r["grades"]) for r in rows),
        archive_sha256=expected,
        corpus=digest(list(docs.items())),
        cohort=digest(rows),
        ids=[r["id"] for r in rows],
    )
    if name in DEV:
        summary["shared_positive_docs"] = len(
            {i for r in rows[:64] for i in r["grades"]}
            & {i for r in rows[64:] for i in r["grades"]}
        )
    else:
        summary.update(
            eligible=len(all_rows),
            all_judgments=sum(len(r["grades"]) for r in all_rows),
        )
    dest = OUT / f"split-{name}.json"
    if dest.exists():
        assert summary == read(dest)
    else:
        save(dest, summary)
    return docs, rows
