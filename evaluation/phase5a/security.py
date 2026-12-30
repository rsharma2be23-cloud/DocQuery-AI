"""Evidence integrity checks over fixed synthetic records and scoped API access."""

from contextlib import contextmanager
from dataclasses import replace
from time import perf_counter
from langchain_core.documents import Document

from backend.answers import evidence_record
from backend.services.evidence import Claim
from backend.services.verification import check, sources
from backend.workspaces import ServiceError
from evaluation.repro import save
from evaluation.phase4x import stats
from . import REPORT


def suite():
    original = Claim(
        "row", "atlas", "Report.pdf", 1, "Atlas reported 92 percent accuracy."
    )
    d = Document(
        page_content=original.text,
        metadata=dict(
            evidence_id="row",
            document_id="atlas",
            document_name="Report.pdf",
            page_number=1,
        ),
    )
    records = []
    cases = [
        ("exact", original, [d], {"atlas": "Report.pdf"}, "verbatim"),
        (
            "exact_another_page",
            replace(original, page=2),
            [d.model_copy(update={"metadata": dict(d.metadata, page_number=2)})],
            {"atlas": "Report.pdf"},
            "verbatim",
        ),
        ("wrong_page", replace(original, page=2), [d], {"atlas": "Report.pdf"}, "page"),
        (
            "wrong_provenance",
            replace(original, name="Other.pdf"),
            [d],
            {"atlas": "Report.pdf"},
            "document",
        ),
        (
            "unauthorized_workspace_evidence",
            original,
            [d],
            {"beta": "Other.pdf"},
            "unauthorized",
        ),
        (
            "wrong_evidence",
            replace(original, evidence_id="other"),
            [d],
            {"atlas": "Report.pdf"},
            "invalid_id",
        ),
        (
            "contradictory_report",
            original,
            [
                d,
                Document(
                    page_content="Atlas reported 93 percent accuracy.",
                    metadata=dict(d.metadata, evidence_id="row2"),
                ),
            ],
            {"atlas": "Report.pdf"},
            "conflict",
        ),
        (
            "nonmatching_observation",
            replace(original, text="Atlas reported 99 percent accuracy."),
            [d],
            {"atlas": "Report.pdf"},
            "number",
        ),
        (
            "ambiguous_duplicate",
            original,
            [d, Document(page_content="Different text.", metadata=d.metadata)],
            {"atlas": "Report.pdf"},
            "unauthorized",
        ),
    ]
    for label, claim, docs, allowed, expected in cases:
        auth = sources(docs, allowed)
        stage = []
        for _ in range(25):
            t = perf_counter()
            verdict = check(claim, auth)
            stage.append(1000 * (perf_counter() - t))
        valid = verdict == "verbatim"
        records.append(
            dict(
                case=label,
                valid=valid,
                expected_valid=expected == "verbatim",
                verdict=verdict,
                passed=valid == (expected == "verbatim"),
                verification_ms=stats(stage),
            )
        )
    return records


def ambiguous_endpoint():
    class Store:
        @contextmanager
        def snapshot(self, workspace):
            assert workspace == "bench"
            yield (
                "a" * 32,
                dict(
                    all_chunks=["first", "second"],
                    all_metadatas=[
                        dict(evidence_id="row", document_id="one"),
                        dict(evidence_id="row", document_id="two"),
                    ],
                ),
            )

    try:
        evidence_record(Store(), "bench", "row")
    except ServiceError as exc:
        return exc.status == 409 and exc.code == "ambiguous_evidence"
    return False


if __name__ == "__main__":
    rows = suite()
    assert all(row["passed"] for row in rows) and ambiguous_endpoint()
    report = dict(
        cases=rows,
        ambiguous_endpoint_rejected=True,
        negative_cases=sum(not r["expected_valid"] for r in rows),
        false_accepts=sum(r["valid"] and not r["expected_valid"] for r in rows),
        positive_cases=sum(r["expected_valid"] for r in rows),
        false_rejects=sum(not r["valid"] and r["expected_valid"] for r in rows),
        unauthorized_outputs=sum(
            r["valid"] for r in rows if r["case"] == "unauthorized_workspace_evidence"
        ),
        scope="Fixed defensive synthetic evidence validation. Existing API tests cover request and workspace boundaries.",
    )
    save(REPORT / "security.json", report)
    print(
        report["negative_cases"],
        report["false_accepts"],
        report["positive_cases"],
        report["false_rejects"],
    )
