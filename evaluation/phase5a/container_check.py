"""Container lifecycle test using a fixed generated PDF and bounded waits."""

import json
import os
from pathlib import Path
from subprocess import check_output, run
from time import perf_counter, sleep, time
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen


def call(path, *, method="GET", body=None, headers=None, expected=200):
    request = Request(
        "http://127.0.0.1:8000" + path,
        data=body,
        method=method,
        headers={
            "Authorization": "Bearer " + json.loads(os.environ["DOCQUERY_TOKENS"])["ci"]
        }
        | (headers or {}),
    )
    try:
        with urlopen(request, timeout=8) as response:
            assert response.status == expected, response.status
            return json.load(response)
    except HTTPError as exc:
        if expected < 400 or exc.code != expected:
            raise
        return None


def wait_health():
    started = perf_counter()
    for _ in range(80):
        try:
            call("/health")
            return round(1000 * (perf_counter() - started), 2)
        except (URLError, TimeoutError, ConnectionError):
            sleep(0.25)
    raise TimeoutError("Container health")


def wait_job(job):
    for _ in range(100):
        result = call("/v1/jobs/" + job)
        if result["state"] in ("succeeded", "cancelled", "failed"):
            assert result["state"] == "succeeded", result
            return
        sleep(0.25)
    raise TimeoutError("Container job")


def main():
    cold = wait_health()
    start_to_health = round(
        time() * 1000 - int(os.environ["DOCQUERY_CONTAINER_START_MS"]), 2
    )
    call("/ready")
    pdf = check_output(
        [
            "docker",
            "exec",
            "docquery-ci",
            "python",
            "-c",
            'import fitz,sys; d=fitz.open(); d.new_page().insert_text((40,50),"Atlas reported 92 percent accuracy."); sys.stdout.buffer.write(d.tobytes())',
        ]
    )
    doc = call(
        "/v1/documents",
        method="POST",
        body=pdf,
        headers={"Content-Type": "application/pdf", "X-Filename": "Fixture.pdf"},
        expected=201,
    )
    wait_job(call("/v1/index", method="POST", expected=202)["id"])
    request = dict(
        method="POST",
        body=json.dumps({"query": "What accuracy did Atlas report?"}).encode(),
        headers={"Content-Type": "application/json"},
    )

    def verify():
        retrieved = call("/v1/retrieve", **request)
        answer = call("/v1/answer", **request)
        assert (
            retrieved["status"] == "ok"
            and answer["status"] == "answered"
            and "92 percent accuracy" in answer["answer"]
        )
        evidence = answer["passages"][0]["evidence_id"]
        assert call("/v1/evidence/" + evidence)["document_id"] == doc["id"]
        return answer, evidence

    before, evidence = verify()
    restart = perf_counter()
    run(["docker", "restart", "docquery-ci"], check=True, capture_output=True)
    wait_health()
    restart_ms = round((perf_counter() - restart) * 1000, 2)
    after, _ = verify()
    assert before == after
    wait_job(call("/v1/documents/" + doc["id"], method="DELETE", expected=202)["id"])
    assert call("/v1/documents") == []
    call("/v1/evidence/" + evidence, expected=404)
    call("/v1/answer", expected=409, **request)
    size = int(
        check_output(
            ["docker", "image", "inspect", "--format", "{{.Size}}", "docquery-ci"]
        )
    )
    report = dict(
        image_bytes=size,
        start_to_health_ms=start_to_health,
        post_run_health_poll_ms=cold,
        restart_command_to_health_ms=restart_ms,
        checks=[
            "upload",
            "index",
            "retrieval",
            "extractive_answer",
            "evidence_lookup",
            "restart_payload_parity",
            "deletion",
        ],
        model_scope="fixture encoder/reranker, real PyMuPDF, Chroma, BM25S and answer verification",
    )
    Path("container-measurement.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf8"
    )
    print(json.dumps(report))


if __name__ == "__main__":
    main()
