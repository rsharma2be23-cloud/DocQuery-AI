"""Local fault and recovery probe on disposable synthetic PDF storage."""

from pathlib import Path
from shutil import copytree
from time import monotonic, perf_counter, sleep
from unittest.mock import patch
from uuid import uuid4
import os

from fastapi.testclient import TestClient
from backend.main import create_app
from backend.services import bm25, ingest, reranker
from backend.services.scope import generation
from evaluation.runners.smoke import upload
from evaluation.repro import save
from . import ROOT, REPORT


def wait(client, job_id):
    started = monotonic()
    while monotonic() - started < 60:
        result = client.get("/v1/jobs/" + job_id).raise_for_status().json()
        if result["state"] in ("succeeded", "failed", "cancelled"):
            return result
        sleep(0.3)
    raise TimeoutError("fixture indexing exceeded deadline")


def main():
    assert os.environ["RAG_CACHE"] == "off"
    root = ROOT / ("recovery-" + uuid4().hex)
    token = uuid4().hex + uuid4().hex

    def app(path):
        return create_app(path, {"bench": token}, enable_provider=False)

    headers = {"Authorization": "Bearer " + token}
    rows = []
    body = {"query": "What accuracy did Atlas report?"}

    def answer(client):
        return client.post("/v1/answer", json=body)

    def refuse(response):
        assert response.status_code == 503 and "answer" not in response.json()

    def same(response, expected):
        assert response.status_code == 200 and response.json() == expected

    with TestClient(app(root), headers=headers) as client:
        raw = upload("Atlas.pdf", "Atlas reported 92 percent accuracy.").getvalue()
        record = (
            client.post(
                "/v1/documents",
                content=raw,
                headers={"Content-Type": "application/pdf", "X-Filename": "Atlas.pdf"},
            )
            .raise_for_status()
            .json()
        )
        original = wait(
            client, client.post("/v1/index").raise_for_status().json()["id"]
        )
        assert original["state"] == "succeeded"
        expected = answer(client).raise_for_status().json()
        assert expected["status"] == "answered" and "92 percent" in expected["answer"]
        with patch.object(
            reranker,
            "_get_model",
            side_effect=RuntimeError("fixture model unavailable"),
        ):
            refuse(answer(client))
        start = perf_counter()
        same(answer(client), expected)
        rows.append(
            dict(
                case="unavailable_reranker",
                recovered=True,
                ms=(perf_counter() - start) * 1000,
            )
        )

        with client.app.state.store.snapshot("bench") as (_, snapshot):
            with generation(snapshot["index_directory"]):
                path = bm25.paths()[-1]
        previous = path.read_bytes()
        try:
            path.write_bytes(b"invalid fixture manifest")
            refuse(answer(client))
        finally:
            path.write_bytes(previous)
            bm25._invalidate_cache()
        start = perf_counter()
        same(answer(client), expected)
        rows.append(
            dict(
                case="corrupt_lexical_manifest",
                recovered=True,
                ms=(perf_counter() - start) * 1000,
            )
        )

        start = perf_counter()
        with patch.object(
            ingest, "prepare", side_effect=RuntimeError("fixture interruption")
        ):
            failed = wait(
                client, client.post("/v1/index").raise_for_status().json()["id"]
            )
        assert failed["state"] == "failed"
        same(answer(client), expected)
        rows.append(
            dict(
                case="index_build_failure_old_generation_visible",
                recovered=True,
                ms=(perf_counter() - start) * 1000,
            )
        )
    backup = root.with_name(root.name + "-restored")
    start = perf_counter()
    copytree(root, backup)
    with TestClient(app(backup), headers=headers) as client:
        same(answer(client), expected)
        rows.append(
            dict(
                case="stopped_backup_restore",
                recovered=True,
                ms=(perf_counter() - start) * 1000,
            )
        )
        start = perf_counter()
        job = wait(
            client,
            client.delete("/v1/documents/" + record["id"])
            .raise_for_status()
            .json()["id"],
        )
        assert job["state"] == "succeeded"
        assert client.get("/v1/documents").raise_for_status().json() == []
        assert client.get(
            "/v1/evidence/" + expected["passages"][0]["evidence_id"]
        ).status_code in (404, 409)
        assert "answer" not in answer(client).json()
        rows.append(
            dict(
                case="delete_after_restore_invalidates_evidence",
                recovered=True,
                ms=(perf_counter() - start) * 1000,
            )
        )
    save(
        REPORT / "recovery.json",
        dict(
            cases=rows,
            passed=len(rows),
            total=len(rows),
            engine=os.environ["RAG_RANKER"],
            scope="One synthetic PDF, local TestClient, no provider calls",
        ),
    )
    print([(r["case"], round(r["ms"], 2)) for r in rows], flush=True)


if __name__ == "__main__":
    main()
