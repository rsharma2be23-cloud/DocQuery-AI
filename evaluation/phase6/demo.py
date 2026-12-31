"""Run the real private API with generated PDFs and no external provider."""

from argparse import ArgumentParser
from pathlib import Path
from tempfile import TemporaryDirectory
from uuid import uuid4

import fitz
from fastapi.testclient import TestClient

from backend.main import create_app
from evaluation.phase5a.recovery import wait

PAPERS = {
    "Atlas results.pdf": "Atlas reported 92 percent accuracy in the daytime trial.",
    "Vega results.pdf": "Vega reported 85 percent accuracy in the daytime trial.",
}
QUESTION = "What accuracy did Atlas report?"


def fixtures(directory):
    directory.mkdir(parents=True, exist_ok=True)
    for name, line in PAPERS.items():
        with fitz.open() as pdf:
            pdf.new_page().insert_text((54, 72), "Synthetic evaluation results")
            page = pdf.new_page()
            page.insert_text((54, 72), line)
            if name.startswith("Atlas"):
                x, y = (54, 170, 290), (124, 150, 176, 202)
                for v in x:
                    page.draw_line((v, y[0]), (v, y[-1]))
                for v in y:
                    page.draw_line((x[0], v), (x[-1], v))
                for bottom, cells in zip(
                    y, [("Model", "Accuracy (%)"), ("Atlas", "92"), ("Vega", "85")]
                ):
                    for left, cell in zip(x, cells):
                        page.insert_text((left + 6, bottom + 17), cell)
            pdf.save(directory / name, no_new_id=True)


def run(root):
    import os

    os.environ["DOCQUERY_METRICS_WORKSPACE"] = "demo"
    os.environ["RAG_PDF"] = "auto"
    tokens = {key: uuid4().hex for key in ("demo", "other")}
    headers = {"Authorization": "Bearer " + tokens["demo"]}
    remote = {"Authorization": "Bearer " + tokens["other"]}
    sample = root / "sample"
    fixtures(sample)

    def client():
        return TestClient(
            create_app(root / "data", tokens, enable_provider=False), headers=headers
        )

    def post(c, name, query, **extra):
        return (
            c.post(f"/v1/{name}", json={"query": query, **extra})
            .raise_for_status()
            .json()
        )

    with client() as c:
        c.get("/ready").raise_for_status()
        assert c.get("/v1/documents", headers={"Authorization": ""}).status_code == 401
        bad = {"Content-Type": "application/pdf", "X-Filename": "invalid.pdf"}
        assert (
            c.post("/v1/documents", headers=bad, content=b"not a PDF").status_code
            == 415
        )
        docs = {}
        for file in sample.glob("*.pdf"):
            r = c.post(
                "/v1/documents",
                headers=bad | {"X-Filename": file.name},
                content=file.read_bytes(),
            )
            docs[file.name] = r.raise_for_status().json()["id"]
        assert len(docs) == len(c.get("/v1/documents").json()) == 2
        index = wait(c, c.post("/v1/index").raise_for_status().json()["id"])
        assert index["state"] == "succeeded", index
        atlas = docs["Atlas results.pdf"]
        vega = docs["Vega results.pdf"]
        retrieval = post(c, "retrieve", QUESTION, documents=[atlas])
        assert retrieval["status"] == "ok" and retrieval["passages"]
        assert all(p["document_id"] == atlas for p in retrieval["passages"])
        answer = post(c, "answer", QUESTION, documents=[atlas])
        assert (
            "92 percent accuracy" in answer["answer"]
            and answer["source"] == "extractive"
        )
        proof = next(
            p for p in answer["passages"] if p["evidence_id"] in answer["answer"]
        )
        evidence_path = "/v1/evidence/" + proof["evidence_id"]
        assert c.get(evidence_path).json()["page_number"] == 2
        assert c.get(evidence_path, headers=remote).status_code == 404
        assert c.get("/v1/documents", headers=remote).json() == []
        compared = post(
            c,
            "compare",
            "What accuracy did Atlas and Vega report?",
            documents=[atlas, vega],
        )
        assert all(
            value in compared["answer"] for value in ("92 percent", "85 percent")
        ), compared
        summary = post(c, "summarize", "summary", documents=[atlas])
        assert summary["source"] == "extractive_summary" and summary["claims"]
        table = post(
            c, "table", "difference Accuracy for Atlas vs Vega", documents=[atlas]
        )
        assert table["calculation"]["value"] == "7 percentage points", table
        assert all(s["page"] == 2 for s in table["calculation"]["sources"])
        assert (
            post(c, "answer", "What revenue did Atlas report?")["status"]
            == "insufficient"
        )
        stream = (
            c.post("/v1/answer/stream", json={"query": QUESTION, "documents": [atlas]})
            .raise_for_status()
            .text
        )
        assert all(
            s in stream
            for s in ("event: status", "event: final", "92 percent accuracy")
        )
        metrics = c.get("/v1/ops/telemetry").raise_for_status().json()
        for stage in (
            "document_embedding",
            "bm25",
            "pair_compute",
            "verification",
            "stream_complete",
        ):
            assert metrics["events"].get(stage), stage
        print(
            "Two PDFs indexed. Scoped retrieval, cited answers, comparison, summary, table calculation, abstention, streaming, workspace isolation and telemetry passed."
        )

    with client() as c:
        assert post(c, "answer", QUESTION, documents=[atlas]) == answer
        deleted = wait(
            c, c.delete(f"/v1/documents/{atlas}").raise_for_status().json()["id"]
        )
        assert deleted["state"] == "succeeded"
        assert c.get(evidence_path).status_code == 404
        assert [row["id"] for row in c.get("/v1/documents").json()] == [vega]
        print(
            "Cited answer survived restart. Deletion invalidated its evidence and retained the other document."
        )


if __name__ == "__main__":
    parser = ArgumentParser()
    parser.add_argument(
        "--samples", type=Path, help="Write only the synthetic PDFs to this directory"
    )
    args = parser.parse_args()
    if args.samples:
        fixtures(args.samples)
    else:
        Path(".phase1").mkdir(exist_ok=True)
        with TemporaryDirectory(prefix="demo-", dir=".phase1") as directory:
            run(Path(directory))
