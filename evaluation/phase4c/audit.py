"""Inventory provenance, actual project training overlap, and annotation coverage."""

from collections import Counter
from evaluation.metrics import norm
from evaluation.repro import digest, save
from . import ROOT, REPORT, read, checksum
from .data import ARCHIVES, load


def main():
    triples = read(ROOT.parent / "4y/triples.json")
    training = []
    for domain, rows in triples.items():
        for row in rows:
            question = row.get("q") or row.get("question")
            assert isinstance(question, str)
            training.append((domain, norm(question)))
    known = {question for _, question in training}
    domains = {}
    for domain in ARCHIVES:
        docs, rows, _ = load(domain)
        seen = Counter(norm(q["question"]) for q in rows)
        duplicate_doc_texts = len(docs) - len({digest(text) for text in docs.values()})
        domains[domain] = dict(
            project_training_exact=[
                r["id"] for r in rows if norm(r["question"]) in known
            ],
            repeated_normalized_queries=sum(n - 1 for n in seen.values()),
            identical_document_texts_after_first=duplicate_doc_texts,
        )
    qa = read(ROOT / "qa-inputs.json")
    fixture = next((ROOT.parent / "fixture").rglob("manifest.json"))
    fixture_data = read(fixture)
    counts = dict(Counter(r["label"] for r in fixture_data["rows"]))
    target = sum(fixture_data["targets"].values())
    completed = sum(r["label"] == "human-reviewed" for r in fixture_data["rows"])
    save(
        REPORT / "leakage.json",
        dict(
            retrieval=domains,
            project_training_fingerprint=digest(training),
            project_training_rows=len(training),
            qa_project_training_exact=[
                r["id"] for r in qa if norm(r["question"]) in known
            ],
            qa_exact_duplicates=len(qa) - len({norm(r["question"]) for r in qa}),
            qa_source_types=dict(Counter(r["domain"] for r in qa)),
            project_fixture=dict(
                sha256=checksum(fixture),
                counts=counts,
                human_reviewed=completed,
                target=target,
            ),
            limitations=[
                "Candidate corpora intentionally share indexed document collections with prior declared public splits.",
                "Identifier, normalized text and Jaccard checks do not detect all paraphrase or source leakage.",
                "QA excludes exact prior examples in available project comparisons, with no full Hotpot or FinQA training audit.",
                "Training-corpus exposure of upstream pretrained embedding, reranker and decoder weights is unknown.",
            ],
        ),
    )
    print(domains, counts, target, flush=True)


if __name__ == "__main__":
    main()
