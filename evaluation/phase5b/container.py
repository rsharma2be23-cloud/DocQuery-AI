"""Run native and Docker sequentially against the same generated two-page PDF."""

import json, os, secrets, sys, subprocess as sp, tempfile
from pathlib import Path
from time import perf_counter
import fitz
from evaluation.phase5a.container_check import call, wait_health, wait_job
from evaluation.phase4x import stats
from .assets import MODELS
from . import ROOT


def elapsed(start):
    return 1000 * (perf_counter() - start)


def check(pdf, start):
    wait_health()
    report = dict(health_ms=elapsed(start))
    start = perf_counter()
    call("/ready")
    report["ready_ms"] = elapsed(start)
    doc = call(
        "/v1/documents",
        method="POST",
        body=pdf,
        headers={"Content-Type": "application/pdf", "X-Filename": "Proof.pdf"},
        expected=201,
    )
    start = perf_counter()
    wait_job(call("/v1/index", method="POST", expected=202)["id"])
    report["index_ms"] = elapsed(start)
    req = dict(
        method="POST",
        body=json.dumps({"query": "What accuracy did Atlas report?"}).encode(),
        headers={"Content-Type": "application/json"},
    )

    def verify():
        response = call("/v1/answer", **req)
        assert (
            response["status"] == "answered"
            and response["source"] == "extractive"
            and "92 percent accuracy" in response["answer"]
        ), response
        key = response["passages"][0]["evidence_id"]
        assert key in response["answer"]
        proof = call("/v1/evidence/" + key)
        assert (
            proof["document_id"] == doc["id"]
            and proof["page_number"] == 2
            and "92 percent accuracy" in proof["text"]
        )
        call(
            "/v1/evidence/" + key,
            headers={
                "Authorization": "Bearer "
                + json.loads(os.environ["DOCQUERY_TOKENS"])["other"]
            },
            expected=404,
        )
        return response, key

    answer, key = verify()
    times = []
    begin = perf_counter()
    for _ in range(24):
        start = perf_counter()
        r = call("/v1/retrieve", **req)
        times.append(elapsed(start))
        assert r["status"] == "ok" and r["passages"][0]["evidence_id"] == key
    report.update(
        retrieval_ms=stats(times), success_s=len(times) / (perf_counter() - begin)
    )
    events = call("/v1/ops/telemetry")["events"]
    report["events"] = {
        k: events.get(k, 0)
        for k in (
            "document_embedding",
            "query_embedding",
            "bm25",
            "fusion",
            "pair_compute",
            "verification",
        )
    }
    assert all(report["events"].values()) and not events.get("retrieval_cache_hit"), (
        events
    )

    def delete():
        wait_job(
            call("/v1/documents/" + doc["id"], method="DELETE", expected=202)["id"]
        )
        assert call("/v1/documents") == []
        call("/v1/evidence/" + key, expected=404)

    def confirm():
        assert verify() == (answer, key)

    return report, confirm, delete, answer["answer"]


def docker(*args):
    return sp.check_output(["docker", *args], text=True).strip()


def main(local=False):
    os.environ.update(
        DOCQUERY_TOKENS=json.dumps({k: secrets.token_hex(32) for k in ("ci", "other")}),
        DOCQUERY_METRICS_WORKSPACE="ci",
        RAG_CACHE="off",
        RAG_RANKER="L2-int8",
    )
    if not local:
        for name, d in dict(
            RAG_ARTIFACTS="phase2",
            FASTEMBED_CACHE_PATH="fastembed",
            TIKTOKEN_CACHE_DIR="tokens",
            HF_HOME="hf",
        ).items():
            os.environ[name] = str(MODELS.resolve() / d)
    with fitz.open() as pdf:
        for line in (
            "Iris recorded 48 percent precision.",
            "Atlas reported 92 percent accuracy.",
        ):
            pdf.new_page().insert_text((40, 50), line)
        data = pdf.tobytes()
    ROOT.mkdir(exist_ok=True, parents=True)
    with tempfile.TemporaryDirectory(dir=ROOT) as tmp:
        os.environ["DOCQUERY_DATA"] = str(Path(tmp).resolve())
        start = perf_counter()
        proc = sp.Popen(
            [
                sys.executable,
                "-m",
                "uvicorn",
                "backend.main:app",
                "--host",
                "127.0.0.1",
                "--port",
                "8000",
                "--no-access-log",
                "--no-proxy-headers",
            ]
        )
        try:
            native, _, delete, expected = check(data, start)
            delete()
        finally:
            if os.name == "nt":
                import psutil

                # The Windows venv redirector can outlive or detach its interpreter.
                if proc.poll() is None:
                    for child in psutil.Process(proc.pid).children(recursive=True):
                        child.terminate()
                        child.wait(10)
            proc.terminate()
            proc.wait(timeout=30)
    print("Native", native, flush=True)
    if local:
        return
    from resource import getrusage, RUSAGE_CHILDREN

    native["maxrss_bytes"] = getrusage(RUSAGE_CHILDREN).ru_maxrss * 1024
    name = "docquery-real"

    def launch(volume):
        docker(
            "run",
            "-d",
            "--name",
            name,
            "--init",
            "--cpus",
            "2",
            "--memory",
            "2g",
            "--read-only",
            "--tmpfs",
            "/tmp:rw,noexec,size=128m,mode=1777",
            "--cap-drop",
            "ALL",
            "--security-opt",
            "no-new-privileges",
            "-p",
            "127.0.0.1:8000:8000",
            "-e",
            "DOCQUERY_TOKENS",
            "-e",
            "DOCQUERY_METRICS_WORKSPACE",
            "-e",
            "RAG_CACHE",
            "-v",
            volume + ":/var/lib/docquery",
            "-v",
            str(MODELS.resolve()) + ":/opt/docquery-models:ro",
            "docquery-ci",
        )

    start = perf_counter()
    launch("proof-data")
    container, confirm, delete, actual = check(data, start)
    assert actual == expected
    container["image_bytes"] = int(
        docker("image", "inspect", "--format", "{{.Size}}", "docquery-ci")
    )
    container["cgroup_peak_bytes"] = int(
        docker("exec", name, "cat", "/sys/fs/cgroup/memory.peak")
    )
    start = perf_counter()
    docker("restart", name)
    wait_health()
    container["restart_health_ms"] = elapsed(start)
    confirm()
    docker("stop", name)
    docker(
        "run",
        "--rm",
        "--user",
        "0:0",
        "--network",
        "none",
        "-v",
        "proof-data:/from:ro",
        "-v",
        "proof-restored:/to",
        "docquery-ci",
        "cp",
        "-a",
        "/from/.",
        "/to/",
    )
    docker("rm", name)
    start = perf_counter()
    launch("proof-restored")
    wait_health()
    confirm()
    container["restore_to_answer_ms"] = elapsed(start)
    delete()
    docker("stop", name)
    report = dict(
        native=native,
        docker=container,
        checks=[
            "upload",
            "embedding",
            "hybrid",
            "rank",
            "extractive_citation",
            "tenant_denied",
            "native_parity",
            "restart",
            "restore",
            "delete",
        ],
    )
    Path("real-model.json").write_text(json.dumps(report, indent=2) + "\n")
    print("RESULT5B", json.dumps(report), flush=True)


if __name__ == "__main__":
    main("--native" in sys.argv)
