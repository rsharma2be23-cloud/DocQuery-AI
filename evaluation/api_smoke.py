"""Run real PDF, CPU retrieval, API restart and deletion with in-process HTTP."""

from concurrent.futures import ThreadPoolExecutor
import os
from shutil import copytree
from time import monotonic, perf_counter, sleep
from uuid import uuid4

from fastapi.testclient import TestClient
import numpy as np

from backend.main import create_app
from evaluation.phase2 import peak
from evaluation.repro import save
from evaluation.runners.smoke import upload

TOKEN = uuid4().hex + uuid4().hex
HEADERS = {"Authorization": "Bearer " + TOKEN}
TEXTS = [
    "Atlas measured rainfall in Turin.",
    "The Cedar survey reported 92.5% accuracy.",
    "The Orion trial used 25 mg in May.",
]
QUERIES = [
    "What did Atlas measure in Turin?",
    "What accuracy did the Cedar survey report?",
    "What dose did the Orion trial use in May?",
]
EXPECTED = ["rainfall", "92.5%", "25 mg"]


def wait(client, job):
    start = monotonic()
    while monotonic() - start < 100:
        response = client.get(f"/v1/jobs/{job}", headers=HEADERS)
        info = response.json()
        if info["state"] in {"succeeded", "failed", "cancelled"}:
            assert info["state"] == "succeeded", info
            return info
        sleep(0.2)
    raise AssertionError("Indexing timed out")


def main():
    from pathlib import Path

    assert os.getenv("HF_HUB_OFFLINE") == "1"
    root = Path(".phase1") / ("api-smoke-" + uuid4().hex)
    app = lambda path: create_app(path, {"bench": TOKEN})
    count = 12
    with TestClient(app(root)) as client:
        assert client.get("/ready").status_code == 200
        ids = []
        for i, text in enumerate(TEXTS):
            response = client.post(
                "/v1/documents",
                content=upload(f"Study{i + 1}.pdf", text).getvalue(),
                headers=HEADERS
                | {
                    "Content-Type": "application/pdf",
                    "X-Filename": f"Study{i + 1}.pdf",
                },
            )
            assert response.status_code == 201, response.text
            ids.append(response.json()["id"])
        index = client.post("/v1/index", headers=HEADERS).json()["id"]
        wait(client, index)

        def request(i, endpoint="retrieve"):
            start = perf_counter()
            r = client.post(
                f"/v1/{endpoint}", headers=HEADERS, json={"query": QUERIES[i % 3]}
            )
            return r, (perf_counter() - start) * 1000

        for i in range(3):
            r, _ = request(i, "answer")
            assert r.status_code == 200 and EXPECTED[i] in r.json()["answer"], r.text
            assert r.json()["generation"] == index
        performance = {}
        for workers in (1, 2, 4, 8):
            with client.app.state.executor.lock:
                before = client.app.state.executor.queue.copy()
            start = perf_counter()
            with ThreadPoolExecutor(workers) as pool:
                responses = list(pool.map(request, range(count)))
            total = perf_counter() - start
            with client.app.state.executor.lock:
                after = client.app.state.executor.queue.copy()
            times = [ms for _, ms in responses]
            performance[str(workers)] = dict(
                n=count,
                p50_ms=float(np.median(times)),
                p95_ms=float(np.percentile(times, 95)),
                qps=count / total,
                errors=sum(
                    r.status_code != 200 or r.json()["status"] == "degraded"
                    for r, _ in responses
                ),
                mean_queue_ms=1000 * (after["seconds"] - before["seconds"]) / count,
                peak_bytes=peak(),
            )
    backup = root.with_name(root.name + "-restored")
    copytree(
        root,
        backup,
        ignore=lambda _, names: ["owner.lock"] if "owner.lock" in names else [],
    )
    with TestClient(app(backup)) as client:
        req = dict(query=QUERIES[0])
        old = client.post("/v1/answer", headers=HEADERS, json=req)
        assert old.status_code == 200 and EXPECTED[0] in old.json()["answer"]
        job = client.delete("/v1/documents/" + ids[0], headers=HEADERS).json()["id"]
        deletion = wait(client, job)
        after = client.post("/v1/retrieve", headers=HEADERS, json=req)
        assert after.status_code == 200 and after.json()["generation"] != index
        assert all(p["document_id"] != ids[0] for p in after.json()["passages"])
        assert deletion["error"] is None, deletion
        assert not (backup / "indexes" / "bench" / index).exists()
    report = dict(
        workload="TestClient, three generated PDFs, real offline MiniLM/BM25/INT8 retrieval, cache disabled",
        cases=performance,
        answers_verified=3,
        backup_and_restore=True,
        deletion_and_purge=True,
    )
    save(Path("evaluation/reports/phase4-api.json"), report)
    print(report)


if __name__ == "__main__":
    main()
