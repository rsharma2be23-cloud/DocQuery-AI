"""Read only approved local sources. Never infer a gold answer from a prediction."""

import csv
import io
import json
import hashlib
from collections import Counter, defaultdict
from pathlib import Path
from zipfile import ZipFile
from evaluation.metrics import norm
from evaluation.repro import digest, save


TARGETS = dict(
    factual=150,
    paraphrase=150,
    numerical=100,
    multi_document=100,
    multi_hop=100,
    unanswerable=150,
    table_figure=100,
    follow_up=75,
    adversarial=75,
)


def beir(archive, name, split):
    if name not in ("scifact", "nfcorpus") or split not in ("train", "dev", "test"):
        raise ValueError("Unknown source or split")
    with ZipFile(archive) as z:

        def records(path):
            with z.open(name + "/" + path) as f:
                for line in f:
                    yield json.loads(line)

        qrels = defaultdict(dict)
        with z.open(f"{name}/qrels/{split}.tsv") as f:
            reader = csv.reader(io.TextIOWrapper(f, encoding="utf8"), delimiter="\t")
            next(reader)
            for q, d, s in reader:
                if int(s) > 0:
                    qrels[q][d] = int(s)
        queries = {
            str(r["_id"]): r["text"]
            for r in records("queries.jsonl")
            if str(r["_id"]) in qrels
        }
        corpus = {
            str(r["_id"]): (r.get("title", "") + "\n" + r["text"]).strip()
            for r in records("corpus.jsonl")
        }
    return corpus, [
        dict(
            id=q,
            question=queries[q],
            gold=sorted(g),
            grades=g,
            split=split,
            label="public",
        )
        for q, g in sorted(qrels.items())
    ]


def span(doc, page, text, quote, start=None):
    if start is None:
        start = text.find(quote)
    if start < 0 or not quote or text[start : start + len(quote)] != quote:
        raise ValueError("Unverified evidence")
    return dict(
        document=doc,
        page=page,
        start=start,
        end=start + len(quote),
        sha256=digest(quote),
    )


def pdf_labels(pdf, annotations):
    import fitz

    pdf = Path(pdf)
    doc = hashlib.sha256(pdf.read_bytes()).hexdigest()
    with fitz.open(pdf) as pages:
        for a in annotations:
            p = a["page"]
            if not 1 <= p <= len(pages):
                raise ValueError("page")
            yield {
                **a,
                "documents": [doc],
                "evidence": [
                    span(doc, p, pages[p - 1].get_text(), a["quote"], a.get("start"))
                ],
            }


def public_rows(kind, data, split):
    """QASPER JSON, SQuAD v2, HotpotQA full JSON and FinQA canonical records."""

    def row(uid, q, refs, docs, evidence, **extra):
        return dict(
            id=str(uid),
            question=q,
            references=refs,
            documents=docs,
            evidence=evidence,
            split=split,
            label="public",
            **extra,
        )

    if kind == "qasper":
        for doc, paper in data.items():
            for qa in paper["qas"]:
                answers = [a["answer"] for a in qa["answers"]]
                refs = []
                for a in answers:
                    if a.get("unanswerable"):
                        continue
                    if a.get("yes_no") is not None:
                        refs.append("yes" if a["yes_no"] else "no")
                    elif a.get("free_form_answer"):
                        refs.append(a["free_form_answer"])
                    elif a.get("extractive_spans"):
                        refs.append(" ".join(a["extractive_spans"]))
                yield row(
                    qa["question_id"],
                    qa["question"],
                    refs,
                    [doc],
                    [
                        {"document": doc, "quote": e}
                        for a in answers
                        for e in a.get("evidence", [])
                    ],
                    answerable=bool(refs),
                )
    elif kind == "squad":
        for article in data["data"]:
            doc = article["title"]
            for p in article["paragraphs"]:
                for qa in p["qas"]:
                    yield row(
                        qa["id"],
                        qa["question"],
                        [a["text"] for a in qa["answers"]],
                        [doc],
                        [
                            dict(
                                span(
                                    doc,
                                    None,
                                    p["context"],
                                    a["text"],
                                    a["answer_start"],
                                ),
                                paragraph=digest(p["context"]),
                            )
                            for a in qa["answers"]
                        ],
                        answerable=not qa.get("is_impossible", False),
                    )
    elif kind == "hotpot":
        for ex in data:
            context = dict(ex["context"])
            facts = ex["supporting_facts"]
            yield row(
                ex["_id"],
                ex["question"],
                [ex["answer"]],
                sorted({d for d, i in facts}),
                [
                    dict(document=d, sentence=i, sha256=digest(context[d][i]))
                    for d, i in facts
                ],
            )
    elif kind == "finqa":
        for ex in data:
            qa = ex["qa"]
            doc = ex["filename"]
            yield row(
                ex["id"],
                qa["question"],
                [str(qa["answer"])],
                [doc],
                [
                    dict(document=doc, locator=k, quote=v)
                    for k, v in qa["gold_inds"].items()
                ],
                table=ex["table"],
            )
    else:
        raise ValueError(kind)


def prepare(rows, folder, version):
    """Seal a project release once. Split connected document components together."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    rows = sorted(rows, key=lambda x: x["id"])
    if not rows or len({r["id"] for r in rows}) != len(rows):
        raise ValueError("empty or duplicate IDs")
    identity = digest([version, rows])
    final = folder / "manifest.json"
    if final.exists():
        prev = json.loads(final.read_text())
        if prev["sha256"] != identity or digest(prev["rows"]) != prev["records_sha256"]:
            raise ValueError("Release changed")
        return prev
    parent = {}

    def find(x):
        parent.setdefault(x, x)
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for r in rows:
        if not r["documents"] or r["label"] not in (
            "public",
            "synthetic",
            "human-reviewed",
        ):
            raise ValueError("Invalid provenance")
        for d in r["documents"]:
            a, b = sorted((find(d), find(r["documents"][0])))
            parent[b] = a
    groups = {}
    for r in rows:
        root = find(r["documents"][0])
        if "split" in r:
            if groups.setdefault(root, r["split"]) != r["split"]:
                raise ValueError("Document leakage")
    seen = defaultdict(list)
    output = []
    for r in rows:
        root = find(r["documents"][0])
        n = int(digest(root)[:8], 16) % 100
        split = groups.get(
            root, "train" if n < 70 else "validation" if n < 85 else "test"
        )
        tokens = set(norm(r["question"]).split())
        if not tokens:
            raise ValueError("Empty question")
        for token in tokens:
            if any(len(tokens & old) / len(tokens | old) >= 0.9 for old in seen[token]):
                raise ValueError("Duplicate or near-duplicate question")
        for token in tokens:
            seen[token].append(tokens)
        if r.get("answerable", True) and not r["evidence"]:
            raise ValueError("Missing evidence")
        if any(e["document"] not in r["documents"] for e in r["evidence"]):
            raise ValueError("Evidence leakage")
        if r["label"] == "human-reviewed" and not r.get("reviewer"):
            raise ValueError("Missing review")
        if split == "test" and r["label"] == "synthetic" and not r.get("reviewer"):
            raise ValueError("Unreviewed test row")
        checkpoint = folder / (digest([identity, r["id"]]) + ".json")
        record = {**r, "split": split}
        if not checkpoint.exists() or json.loads(checkpoint.read_text()) != record:
            save(checkpoint, record)
        output.append(record)
    manifest = dict(
        version=version,
        sha256=identity,
        records_sha256=digest(output),
        rows=output,
        counts=dict(Counter(r["category"] for r in rows)),
        targets=TARGETS,
    )
    with final.open("x", encoding="utf8") as f:
        json.dump(manifest, f, sort_keys=True)
    return manifest
