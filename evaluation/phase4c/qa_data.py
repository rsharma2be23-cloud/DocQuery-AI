"""Question sampling from pinned public annotations, with private evidence windows."""

from collections import Counter
import re
from evaluation.metrics import norm
from evaluation.repro import digest, save
from . import ROOT, REPORT, read, checksum, key

HASHES = {
    "squad-dev.json": "80a5225e94905956a6446d296ca1093975c4d3b3260f1d6c8f68bc2ab77182d8",
    "squad-train.json": "68dcfbb971bd3e96d5b46c7177b16c1a4e7d4bdef19fb204502738552dede002",
    "hotpot-dev.parquet": "c20b638ca82b21d04fe12e14ff417ad05153d4d215a65de54497fca4e972f7c6",
    "finqa-test.json": "831dbfb2e785dbc227f895ce3f24046433467aec67b09db2bd6ac7692a8a30dc",
}


def passages(text, width=70, stride=50):
    tokens = list(re.finditer(r"\S+", text))
    spans = []
    for i in range(0, len(tokens), stride):
        spans.append((tokens[i].start(), tokens[min(len(tokens), i + width) - 1].end()))
        if i + width >= len(tokens):
            break
    return spans


def squad(filename):
    for article in read(ROOT / filename)["data"]:
        for paragraph in article["paragraphs"]:
            for qa in paragraph["qas"]:
                yield article["title"], paragraph["context"], qa


def select(cases, n, excluded, audit):
    rows = []
    for row in sorted(cases, key=lambda r: key(r["id"])):
        name = norm(row["question"])
        if name in excluded:
            audit["exact_or_duplicate"] += 1
            continue
        excluded.add(name)
        rows.append(row)
        if len(rows) == n:
            break
    assert len(rows) == n
    return rows


def gather():
    for name, expected in HASHES.items():
        assert checksum(ROOT / name) == expected, name
    audit = Counter()
    old_squad = {norm(qa["question"]) for _, _, qa in squad("squad-train.json")}
    cases = []
    unanswerable = []
    for title, text, qa in squad("squad-dev.json"):
        spans = passages(text)
        docs = {f"p{i}": text[a:b] for i, (a, b) in enumerate(spans)}
        answers = qa["answers"]
        ids = [
            f"p{i}"
            for i, (a, b) in enumerate(spans)
            if any(
                a <= v["answer_start"] and v["answer_start"] + len(v["text"]) <= b
                for v in answers
            )
        ]
        row = dict(
            id=qa["id"],
            domain="squad",
            question=qa["question"],
            references=[v["text"] for v in answers] or [""],
            docs=docs,
            support=[ids] if answers else [],
            case_type="span" if answers else "unanswerable",
        )
        (unanswerable if qa["is_impossible"] else cases).append(row)
    subset = select(cases, 24, old_squad, audit) + select(
        unanswerable, 24, old_squad, audit
    )
    from pyarrow.parquet import read_table

    old = read(ROOT.parent / "phase3/hotpot-dev24.json")["rows"]
    old_ids = {str(x["row"].get("id", x["row"].get("_id"))) for x in old}
    old_queries = {norm(x["row"]["question"]) for x in old}
    hotpot = []
    for batch in read_table(ROOT / "hotpot-dev.parquet").to_batches(max_chunksize=256):
        for row in batch.to_pylist():
            if row["id"] in old_ids:
                continue
            ctx = row["context"]
            docs = {
                t: t + " | " + " ".join(s)
                for t, s in zip(ctx["title"], ctx["sentences"], strict=True)
            }
            support = list(dict.fromkeys(row["supporting_facts"]["title"]))
            hotpot.append(
                dict(
                    id=row["id"],
                    domain="hotpot",
                    question=row["question"],
                    references=[row["answer"]],
                    docs=docs,
                    support=[[k] for k in support],
                    case_type=row["type"],
                )
            )
    subset += select(hotpot, 16, old_queries, audit)
    prior_fin = read(ROOT.parent / "phase3/finqa-dev.json")
    prior_q = {norm(row["qa"]["question"]) for row in prior_fin}
    prior_ids = {row["id"] for row in prior_fin}
    prior_filenames = {row["filename"] for row in prior_fin}
    financial = []
    for row in read(ROOT / "finqa-test.json"):
        if row["id"] in prior_ids or row["filename"] in prior_filenames:
            continue
        qa = row["qa"]
        table = row["table"]
        all_text = row["pre_text"] + row["post_text"]
        docs = {f"text_{i}": s for i, s in enumerate(all_text) if s.strip()}
        docs.update(
            {
                f"table_{i}": " | ".join(table[0]) + " :: " + " | ".join(line)
                for i, line in enumerate(table)
                if i > 0
            }
        )
        refs = list(dict.fromkeys([str(qa["answer"]), str(qa["exe_ans"])]))
        if not any(t.strip() for t in refs):
            continue
        financial.append(
            dict(
                id=row["id"],
                domain="finqa",
                question=qa["question"],
                references=refs,
                docs=docs,
                support=[[k] for k in qa["gold_inds"]],
                case_type="numerical",
            )
        )
    subset += select(financial, 16, prior_q, audit)
    save(ROOT / "qa-inputs.json", subset)
    save(
        REPORT / "qa-manifest.json",
        dict(
            source_hashes=HASHES,
            signature=digest(subset),
            counts=dict(Counter(r["domain"] for r in subset)),
            exact_checks=dict(audit),
            scope="SQuAD train, inspected Hotpot dev24 and FinQA dev. Unknown pretrained model exposure.",
            cases=[
                dict(
                    id=r["id"],
                    domain=r["domain"],
                    kind=r["case_type"],
                    positive=bool(r["support"]),
                    missing_labels=sum(
                        not set(ids) & r["docs"].keys() for ids in r["support"]
                    ),
                )
                for r in subset
            ],
        ),
    )
    print(dict(Counter(r["domain"] for r in subset)), flush=True)


if __name__ == "__main__":
    gather()
