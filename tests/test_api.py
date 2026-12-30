from concurrent.futures import ThreadPoolExecutor
from threading import Event
from time import monotonic, sleep

import fitz
from fastapi.testclient import TestClient
from langchain_core.documents import Document

from backend.main import create_app
from backend import answers, workspaces

TOKENS = {"alpha": "a" * 48, "beta": "b" * 48}


def headers(side="alpha"):
    return {"Authorization": "Bearer " + TOKENS[side]}


def pdf():
    with fitz.open() as doc:
        doc.new_page().insert_text((45, 50), "Atlas reported 92 percent accuracy.")
        return doc.tobytes()


def upload(client, side="alpha", name="Study.pdf", body=None):
    return client.post(
        "/v1/documents",
        headers=headers(side) | {"Content-Type": "application/pdf", "X-Filename": name},
        content=pdf() if body is None else body,
    )


def wait(client, job, side="alpha"):
    deadline = monotonic() + 8
    while monotonic() < deadline:
        response = client.get("/v1/jobs/" + job, headers=headers(side))
        data = response.json()
        if data["state"] in {"cancelled", "failed", "succeeded"}:
            return data
        sleep(0.025)
    raise AssertionError("job did not finish")


def build(files, progress, *, directory, allow_vision, previous=None):
    directory.mkdir(parents=True)
    metas = []
    for file in files:
        from hashlib import sha256

        k = sha256(file.getvalue()).hexdigest()
        metas.append(
            dict(
                document_id=k,
                document_name=file.name,
                evidence_id=k + ":1",
                page_number=1,
                chunk_id=k,
            )
        )
    return dict(
        index_directory=str(directory),
        all_metadatas=metas,
        all_chunks=["Atlas reported 92 percent accuracy." for _ in metas],
    )


def app(root):
    return create_app(root, TOKENS, readiness=lambda: None)


def test_auth_validation_and_redaction(tmp_path, caplog):
    caplog.set_level("INFO", logger="docquery.api")
    with TestClient(app(tmp_path)) as c:
        assert c.get("/health").status_code == 200
        assert c.get("/ready").status_code == 200
        r = c.get("/v1/documents")
        assert (
            r.status_code == 401
            and r.json()["error"]["request_id"] == r.headers["X-Request-ID"]
        )
        assert upload(c, name="invalid/name.pdf").status_code == 422
        assert upload(c, body=b"not pdf").status_code == 415
        assert upload(c, body=b"%PDF-1.7 corrupted").status_code == 422
        assert upload(c, body=b"x" * (16 * 1024 * 1024 + 1)).status_code == 413
        query = c.post(
            "/v1/retrieve",
            headers=headers(),
            json={"query": "private words", "workspace": "beta"},
        )
        assert query.status_code == 422 and "private words" not in query.text
        accepted = upload(c, name="Confidential.pdf")
        assert accepted.status_code == 201
        assert c.get("/v1/documents", headers=headers("beta")).json() == []
        assert "Confidential" not in caplog.text and TOKENS["alpha"] not in caplog.text


def test_index_cancel_restart_and_delete(tmp_path, monkeypatch):
    monkeypatch.setattr(workspaces.ingest, "prepare", build)
    with TestClient(app(tmp_path)) as c:
        payload = pdf()
        k = upload(c, body=payload).json()["id"]
        job = c.post("/v1/index", headers=headers()).json()["id"]
        assert wait(c, job)["state"] == "succeeded"
        assert c.get(f"/v1/jobs/{job}", headers=headers("beta")).status_code == 404
        assert (
            c.delete(f"/v1/documents/{k}", headers=headers("beta")).status_code == 404
        )
        entered, release = Event(), Event()

        def blocking(*args, **kwargs):
            entered.set()
            assert release.wait(3)
            return build(*args, **kwargs)

        monkeypatch.setattr(workspaces.ingest, "prepare", blocking)
        rebuild = c.post("/v1/index", headers=headers()).json()["id"]
        assert entered.wait(2)
        assert c.post("/v1/index", headers=headers()).status_code == 409
        assert c.delete(f"/v1/jobs/{rebuild}", headers=headers()).status_code == 200
        release.set()
        assert wait(c, rebuild)["state"] == "cancelled"
    with TestClient(app(tmp_path)) as c:
        assert c.get("/v1/documents", headers=headers()).json()[0]["id"] == k
        with c.app.state.store.snapshot("alpha") as (live, _):
            assert live == job
        deletion = c.delete(f"/v1/documents/{k}", headers=headers()).json()["id"]
        assert wait(c, deletion)["state"] == "succeeded"
        assert c.get("/v1/documents", headers=headers()).json() == []
        assert not (tmp_path / "indexes" / "alpha" / job).exists()
        assert (
            c.post(
                "/v1/retrieve", headers=headers(), json={"query": "Atlas"}
            ).status_code
            == 409
        )


def test_evidence_scope_sse_and_provider(tmp_path, monkeypatch):
    monkeypatch.setattr(workspaces.ingest, "prepare", build)
    with TestClient(app(tmp_path)) as c:
        payload = pdf()
        k = upload(c, body=payload).json()["id"]
        assert (
            wait(c, c.post("/v1/index", headers=headers()).json()["id"])["state"]
            == "succeeded"
        )
        k2 = upload(c, "beta", body=payload).json()["id"]
        assert k == k2  # identical PDFs still live in separate workspaces
        assert (
            wait(c, c.post("/v1/index", headers=headers("beta")).json()["id"], "beta")[
                "state"
            ]
            == "succeeded"
        )

        def search(q, allowed):
            ident = next(iter(allowed))
            return [
                Document(
                    page_content="Atlas reported 92 percent accuracy.",
                    metadata=dict(
                        document_id=ident,
                        document_name=allowed[ident],
                        page_number=1,
                        evidence_id=ident + ":1",
                    ),
                ),
                Document(
                    page_content="Private evidence.",
                    metadata=dict(
                        document_id="other",
                        document_name="Private",
                        page_number=9,
                        evidence_id="other",
                    ),
                ),
            ], {}

        monkeypatch.setattr(answers.retrieval, "evidence_search", search)
        body = {"query": "Atlas reported what accuracy?"}
        with ThreadPoolExecutor(2) as pool:
            output = list(
                pool.map(
                    lambda ws: c.post("/v1/answer", json=body, headers=headers(ws)),
                    TOKENS,
                )
            )
        assert all(
            r.status_code == 200
            and "92 percent" in r.json()["answer"]
            and "Private" not in r.text
            for r in output
        )
        assert output[0].json()["generation"] != output[1].json()["generation"]
        summary = c.post(
            "/v1/summarize", json={"query": "summary"}, headers=headers()
        ).json()
        assert (
            summary["source"] == "extractive_summary"
            and summary["claims"][0]["page"] == 1
        )
        extract = c.post("/v1/extract", json=body, headers=headers()).json()
        assert extract["fields"]["quantities"][0]["value"] == "92"
        assert extract["fields"]["quantities"][0]["unit"] == "percent"
        with monkeypatch.context() as guard:
            guard.setattr(
                answers.retrieval,
                "evidence_search",
                lambda q, allowed: (
                    search(q, allowed)[0],
                    {"sufficiency": {"action": "abstain"}},
                ),
            )
            rejected = c.post("/v1/extract", json=body, headers=headers()).json()
            assert rejected["status"] == "insufficient"
            assert rejected["fields"] == {"evidence": [], "quantities": []}
        response = c.get(f"/v1/evidence/{k}:1", headers=headers())
        assert response.status_code == 200 and response.json()["page_number"] == 1
        assert c.get("/v1/evidence/other", headers=headers()).status_code == 404
        assert c.get(f"/v1/evidence/{k}:1").status_code == 401
        response = c.post("/v1/answer/stream", json=body, headers=headers())
        assert (
            "event: status" in response.text
            and "event: final" in response.text
            and "Atlas reported" in response.text
        )
        assert (
            c.post(
                "/v1/answer", json=body | {"external": True}, headers=headers()
            ).status_code
            == 422
        )
        assert (
            c.post(
                "/v1/answer",
                json=body | {"external": True, "consent": True},
                headers=headers(),
            ).status_code
            == 503
        )
        assert (
            c.post(
                "/v1/retrieve", json=body | {"documents": ["f" * 64]}, headers=headers()
            ).status_code
            == 404
        )
        monkeypatch.setattr(
            answers.retrieval,
            "evidence_search",
            lambda *a: ([], {"dense_error": "off", "bm25_error": "off"}),
        )
        assert c.post("/v1/answer", json=body, headers=headers()).status_code == 503


def test_retrieve_respects_depth_without_expanding_answer_context(
    tmp_path, monkeypatch
):
    monkeypatch.setattr(workspaces.ingest, "prepare", build)
    with TestClient(app(tmp_path)) as c:
        key = upload(c).json()["id"]
        wait(c, c.post("/v1/index", headers=headers()).json()["id"])
        depths = []

        def search(query, k):
            depths.append(k)
            return [
                Document(
                    page_content=f"Row {i}.",
                    metadata=dict(
                        document_id=key,
                        document_name="Study.pdf",
                        page_number=1,
                        chunk_id=str(i),
                        evidence_id=f"{key}:{i}",
                    ),
                )
                for i in range(k)
            ], {}

        monkeypatch.setattr(answers.retrieval, "hybrid_search_with_diagnostics", search)
        body = {"query": "Which row?", "limit": 10}
        for scoped in ({}, {"documents": [key]}):
            r = c.post("/v1/retrieve", json=body | scoped, headers=headers())
            assert r.status_code == 200 and len(r.json()["passages"]) == 10
        assert c.post("/v1/answer", json=body, headers=headers()).status_code == 200
        assert depths == [10, 10, 5]


def test_interrupted_jobs_and_readiness(tmp_path):
    store = workspaces.Workspaces(tmp_path)
    with store.db() as db:
        db.execute(
            "INSERT INTO jobs VALUES (?,?,?,?,?,?,?,?,?)",
            ("alpha", "b" * 32, "running", "index", None, "processing_pdf", 0, 0, None),
        )
    store.close()

    def unavailable():
        raise RuntimeError("sensitive artifact path")

    with TestClient(create_app(tmp_path, TOKENS, readiness=unavailable)) as c:
        recovered = c.get("/v1/jobs/" + "b" * 32, headers=headers()).json()
        assert recovered["state"] == "failed" and recovered["error"] == "interrupted"
        response = c.get("/ready")
        assert response.status_code == 503 and "sensitive" not in response.text


def test_failed_rebuild_keeps_last_index_and_evidence_isolated(tmp_path, monkeypatch):
    monkeypatch.setattr(workspaces.ingest, "prepare", build)
    with TestClient(app(tmp_path)) as client:
        doc_id = upload(client).json()["id"]
        job_id = client.post("/v1/index", headers=headers()).json()["id"]
        assert wait(client, job_id)["state"] == "succeeded"
        assert (
            client.get(f"/v1/evidence/{doc_id}:1", headers=headers("beta")).status_code
            == 404
        )

        def broken(*args, **kwargs):
            raise RuntimeError("private model path")

        monkeypatch.setattr(workspaces.ingest, "prepare", broken)
        rebuild = client.post("/v1/index", headers=headers()).json()["id"]
        outcome = wait(client, rebuild)
        assert outcome["state"] == "failed" and outcome["error"] == "indexing_failed"
        assert (
            client.get(f"/v1/evidence/{doc_id}:1", headers=headers()).json()[
                "generation"
            ]
            == job_id
        )


def test_request_deadline_keeps_native_call_bounded():
    import asyncio
    import pytest
    from backend.main import Executor

    pool = Executor(1)
    entered = Event()
    release = Event()

    def stalled():
        entered.set()
        release.wait(1)
        return "late"

    async def scenario():
        task = asyncio.create_task(pool.call(stalled, timeout=0.06))
        assert await asyncio.to_thread(entered.wait, 1)
        with pytest.raises(workspaces.ServiceError, match="request_deadline"):
            await task
        with pytest.raises(workspaces.ServiceError, match="request_deadline"):
            await pool.call(lambda: "should not run", timeout=0.02)
        release.set()
        assert await pool.call(lambda: "ready", timeout=1) == "ready"

    try:
        asyncio.run(scenario())
    finally:
        release.set()
        pool.pool.shutdown(wait=True)


def test_expired_queue_entries_hold_slots_until_drained():
    import asyncio
    import pytest
    from backend.main import Executor

    executor = Executor(1, queue_capacity=1)
    entered = Event()
    release = Event()
    ran = Event()

    def stalled():
        entered.set()
        assert release.wait(5)

    async def scenario():
        active = asyncio.create_task(executor.call(stalled))
        assert await asyncio.to_thread(entered.wait, 2)
        with pytest.raises(workspaces.ServiceError, match="request_deadline"):
            await executor.call(ran.set, timeout=0.01)
        with pytest.raises(workspaces.ServiceError, match="request_queue_full"):
            await executor.call(ran.set)
        release.set()
        await active

    try:
        asyncio.run(scenario())
    finally:
        release.set()
        executor.pool.shutdown(wait=True)
    assert not ran.is_set()
    assert executor.slots.acquire(blocking=False)
    assert executor.slots.acquire(blocking=False)
    assert not executor.slots.acquire(blocking=False)
