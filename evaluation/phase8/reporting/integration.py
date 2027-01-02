"""Real PDF API smoke. Never serialize test secrets, filenames or query strings."""

import os
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
from uuid import uuid4
from fastapi.testclient import TestClient
from backend.main import create_app
from backend.services import replay_search, cache
from evaluation.phase6.demo import wait, fixtures, QUESTION
from .. import ROOT, report


def run(root):
    os.environ["RAG_RETRIEVAL_PROFILE"] = "replay"
    os.environ["RAG_CACHE"] = "on"
    os.environ["RAG_PDF"] = "auto"
    keys = {k: uuid4().hex for k in ["first", "other"]}
    headers = {k: {"Authorization": "Bearer " + s} for k, s in keys.items()}
    sample = root / "sample"
    fixtures(sample)

    def client():
        return TestClient(
            create_app(root / "data", keys, enable_provider=False),
            headers=headers["first"],
        )

    events = []
    original = replay_search.retrieve

    def track(q, k):
        result = original(q, k)
        events.append(result[1]["matrix_hit"])
        return result

    def ask(c, op="retrieve"):
        return c.post("/v1/" + op, json={"query": QUESTION}).raise_for_status().json()

    with patch.object(replay_search, "retrieve", track):
        with client() as c:
            assert (
                c.get("/v1/documents", headers={"Authorization": ""}).status_code == 401
            )
            ids = {}
            for f in sample.glob("*.pdf"):
                res = c.post(
                    "/v1/documents",
                    headers={"X-Filename": f.name, "Content-Type": "application/pdf"},
                    content=f.read_bytes(),
                )
                ids[f.stem.split()[0]] = res.raise_for_status().json()["id"]
            assert (
                wait(c, c.post("/v1/index").raise_for_status().json()["id"])["state"]
                == "succeeded"
            )
            first = ask(c)
            assert first["passages"][0]["document_id"] == ids["Atlas"]
            answer = ask(c, "answer")
            assert "92 percent accuracy" in answer["answer"]
            doc = next(
                p for p in answer["passages"] if p["evidence_id"] in answer["answer"]
            )
            proof = "/v1/evidence/" + doc["evidence_id"]
            assert c.get(proof).json()["page_number"] == 2
            assert c.get(proof, headers=headers["other"]).status_code == 404
            assert events == [False, True], events
            os.environ["RAG_RETRIEVAL_PROFILE"] = "standard"
            assert ask(c)["status"] == "ok" and len(events) == 2
            os.environ["RAG_RETRIEVAL_PROFILE"] = "replay"
            assert ask(c)["passages"] == first["passages"] and len(events) == 3
        with client() as c:
            assert ask(c, "answer")["answer"] == answer["answer"]
            job = (
                c.delete("/v1/documents/" + ids["Atlas"])
                .raise_for_status()
                .json()["id"]
            )
            assert wait(c, job)["state"] == "succeeded"
            assert c.get(proof).status_code == 404
            assert all(p["document_id"] == ids["Vega"] for p in ask(c)["passages"])
            assert len(events) == 5 and not events[-1]
    report(
        "pdf",
        dict(
            auth=True,
            workspace_isolation=True,
            page=2,
            documents=2,
            profile_switch=True,
            restart=True,
            deleted=True,
            replay_matrix_hits=events,
        ),
    )


if __name__ == "__main__":
    with TemporaryDirectory(dir=ROOT) as root:
        run(Path(root))
