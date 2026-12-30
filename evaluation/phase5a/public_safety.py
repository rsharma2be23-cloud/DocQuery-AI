"""Answerability stress check using SQuAD 2.0 public training paragraphs."""

from hashlib import file_digest
from time import perf_counter
from langchain_core.documents import Document
from backend.services import evidence
from evaluation.metrics import norm
from evaluation.phase4x import stats
from evaluation.repro import digest, save
from . import ROOT, REPORT, read


def main():
    path = ROOT.parent / "4c/squad-train.json"
    with path.open("rb") as stream:
        checksum = file_digest(stream, "sha256").hexdigest()
    assert (
        checksum == "68dcfbb971bd3e96d5b46c7177b16c1a4e7d4bdef19fb204502738552dede002"
    )
    buckets = {True: [], False: []}
    for article in read(path)["data"]:
        for paragraph in article["paragraphs"]:
            for q in paragraph["qas"]:
                buckets[q["is_impossible"]].append((q, paragraph["context"]))
    rows = []
    for impossible, cases in buckets.items():
        chosen = sorted(cases, key=lambda row: digest(row[0]["id"]))[:16]
        for q, text in chosen:
            meta = dict(
                document_id="source",
                evidence_id="source",
                document_name="Fixture.pdf",
                page_number=1,
            )
            doc = Document(page_content=text, metadata=meta)
            t = perf_counter()
            output = evidence.preview(
                q["question"], [doc], {"source": "Fixture.pdf"}, {}
            )
            elapsed = (perf_counter() - t) * 1000
            answered = output != evidence.render([])
            supported = (
                any(
                    f" {norm(a['text'])} "
                    in f" {norm(output.split('[Fixture.pdf')[0])} "
                    for a in q["answers"]
                )
                if answered
                else False
            )
            rows.append(
                dict(
                    id=q["id"],
                    answerable=not impossible,
                    answered=answered,
                    reference_span_match=supported,
                    ms=elapsed,
                )
            )
    save(
        REPORT / "public-safety.json",
        dict(
            source_sha256=checksum,
            split="public SQuAD 2.0 training",
            scope="Passage-scoped extractive preview with public answerability labels. No injected instructions.",
            cases=rows,
            selection_sha256=digest([r["id"] for r in rows]),
            false_accepts=sum(r["answered"] for r in rows if not r["answerable"]),
            answerable_abstentions=sum(
                not r["answered"] for r in rows if r["answerable"]
            ),
            answerable_reference_matches=sum(
                r["reference_span_match"] for r in rows if r["answerable"]
            ),
            ms=stats([r["ms"] for r in rows]),
        ),
    )
    print(
        [
            (a, sum(r["answered"] for r in rows if r["answerable"] == a))
            for a in (False, True)
        ],
        flush=True,
    )


if __name__ == "__main__":
    main()
