"""Paced multi-workspace load and controlled 16-client burst on a pinned local fixture."""

from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from shutil import copytree
import os
import sqlite3
from time import perf_counter, sleep
from uuid import uuid4
import httpx

from backend.main import create_app
from evaluation.phase4x.http import server, TOKEN
from evaluation.phase4x import stats
from evaluation.phase4y.store import fixture
from evaluation.phase3.splits import partitions
from evaluation.phase4y.common import sample
from evaluation.runners.smoke import upload
from evaluation.repro import save, digest
from . import ROOT, REPORT, read


def main(rate=None, *, trial=None):
    engine = os.environ["RAG_RANKER"]
    assert os.environ["RAG_CACHE"] == "off"
    default = {"L2-int8": 2, "L4-cuda": 6}[engine]
    rate = rate or default
    if not 1 <= rate <= 12:
        raise ValueError("Use 1–12 requests per second across four workspaces")
    root = ROOT / ("load-" + uuid4().hex)
    original = fixture(10000)
    info = read(original / "ready.json")
    index = info["id"]
    tenants = [f"tenant{i}" for i in range(4)]
    for tenant in tenants:
        copytree(
            original / "indexes" / "bench" / index, root / "indexes" / tenant / index
        )
    with sqlite3.connect(root / "state.sqlite3") as db:
        db.execute(
            "CREATE TABLE live (workspace TEXT PRIMARY KEY, generation TEXT NOT NULL)"
        )
        db.executemany("INSERT INTO live VALUES (?,?)", [(t, index) for t in tenants])
    tokens = {t: uuid4().hex + uuid4().hex for t in tenants}
    tokens.update(bench=TOKEN, updates=uuid4().hex + uuid4().hex)
    os.environ.update(
        DOCQUERY_METRICS_WORKSPACE="bench",
        DOCQUERY_REQUEST_WORKERS="4",
        DOCQUERY_REQUEST_QUEUE="4",
        DOCQUERY_REQUEST_SECONDS="15",
    )
    queries = [r["question"] for r in sample(partitions()["external"], 16)]
    app = create_app(root, tokens, enable_provider=False)
    model_setup_ms = None
    if engine == "L4-cuda":
        from backend.services.reranker import _get_model

        start = perf_counter()
        assert _get_model().backend == engine
        model_setup_ms = (perf_counter() - start) * 1000
    with server(app) as client:

        def headers(tenant):
            return {"Authorization": "Bearer " + tokens[tenant], "Connection": "close"}

        def request(i):
            t = tenants[i % 4]
            started = perf_counter()
            try:
                r = client.post(
                    "/v1/retrieve", headers=headers(t), json={"query": queries[i % 16]}
                )
            except httpx.TransportError:
                return "transport_error", 1000 * (perf_counter() - started)
            elapsed = 1000 * (perf_counter() - started)
            if r.status_code == 200:
                body = r.json()
                assert (
                    body["generation"] == index
                    and body["status"] == "ok"
                    and body["passages"]
                )
                if trial:
                    trial.verify(i, body)
            return r.status_code, elapsed

        def observed():
            snap = client.get("/v1/ops/telemetry").raise_for_status().json()
            return snap["resources"], snap["executor"]

        def summary(values, seconds, offered):
            success = [ms for code, ms in values if code == 200]
            counts = Counter(str(code) for code, _ in values)
            return dict(
                offered=offered,
                completed=len(values),
                accepted=counts["200"] + counts["503"] + counts["504"],
                rejection=counts["429"],
                transport_errors=counts["transport_error"],
                timeouts=counts["504"],
                success=counts["200"],
                status=dict(counts),
                seconds=seconds,
                goodput=len(success) / seconds,
                successful_ms=stats(success) if success else None,
                all_attempt_ms=stats([v for _, v in values]),
            )

        first = request(0)
        assert first[0] == 200
        for i in range(1, 16):
            assert request(i)[0] == 200
        prior, queue_start = observed()
        measurements = []

        def update():
            started = perf_counter()
            raw = upload(
                "Current.pdf", "Atlas reported 92 percent accuracy."
            ).getvalue()
            auth = headers("updates")
            u = (
                client.post(
                    "/v1/documents",
                    headers=auth
                    | {"Content-Type": "application/pdf", "X-Filename": "Current.pdf"},
                    content=raw,
                )
                .raise_for_status()
                .json()
            )

            def wait_job(job):
                for _ in range(100):
                    response = client.get("/v1/jobs/" + job, headers=auth)
                    if response.status_code == 429:
                        sleep(0.4)
                        continue
                    r = response.raise_for_status().json()
                    if r["state"] in ("succeeded", "failed", "cancelled"):
                        assert r["state"] == "succeeded", r
                        return
                    sleep(0.25)
                raise TimeoutError("Index update did not finish")

            wait_job(
                client.post("/v1/index", headers=auth).raise_for_status().json()["id"]
            )
            assert (
                client.post(
                    "/v1/answer",
                    headers=auth,
                    json={"query": "What accuracy did Atlas report?"},
                )
                .raise_for_status()
                .json()["status"]
                == "answered"
            )
            wait_job(
                client.delete("/v1/documents/" + u["id"], headers=auth)
                .raise_for_status()
                .json()["id"]
            )
            assert (
                client.get("/v1/documents", headers=auth).raise_for_status().json()
                == []
            )
            return (perf_counter() - started) * 1000

        # Keep each authenticated workspace below its existing 240/min quota.
        with ThreadPoolExecutor(16) as workers:
            started = perf_counter()
            if trial:
                decoding = workers.submit(trial.decode, started)
            future = []
            update_job = None
            for i in range(rate * 65):
                sleep(max(0, started + i / rate - perf_counter()))
                pending = sum(f is not None and not f.done() for f in future)
                future.append(workers.submit(request, i) if pending < 16 else None)
                if i == rate * 25:
                    update_job = workers.submit(update)
                if i % (rate * 5) == 0:
                    resources, queue = observed()
                    measurements.append(
                        dict(
                            seconds=perf_counter() - started,
                            resources=resources,
                            inflight=queue["inflight"],
                        )
                    )
            steady = summary(
                [f.result() for f in future if f is not None],
                perf_counter() - started,
                rate * 65,
            )
            try:
                mixed = {"completed": True, "ms": update_job.result()}
            except httpx.HTTPStatusError as exc:
                mixed = {
                    "completed": False,
                    "error": "http",
                    "status": exc.response.status_code,
                }
            except Exception as exc:
                mixed = {"completed": False, "error": type(exc).__name__}
            if trial:
                decoding.result()
        end, queue_end = observed()
        steady["client_unsent"] = steady["offered"] - steady["completed"]
        steady["queue_mean_ms"] = (
            1000
            * (queue_end.get("seconds", 0) - queue_start.get("seconds", 0))
            / max(1, queue_end.get("count", 0) - queue_start.get("count", 0))
        )
        with ThreadPoolExecutor(16) as burst:
            started = perf_counter()
            # Up to 32 attempts with 16 client workers.
            readings = list(burst.map(request, range(32)))
            burst_stats = summary(readings, perf_counter() - started, 32)
        recovery_started = perf_counter()
        recovered = request(0)
        for _ in range(3):
            if recovered[0] == 200:
                break
            sleep(0.25)
            recovered = request(0)
        recovery_ms = (
            (perf_counter() - recovery_started) * 1000 if recovered[0] == 200 else None
        )
        profile = "cuda" if engine.endswith("cuda") else "cpu"
        save(
            trial.path
            if trial
            else REPORT
            / ("load-" + profile + (f"-{rate}" if rate != default else "") + ".json"),
            dict(
                engine=engine,
                fixture=info["signature"],
                questions=digest(queries),
                duration_target_s=65,
                target_offered_per_second=rate,
                workspaces=4,
                steady=steady,
                burst=burst_stats,
                first_ms=first[1],
                model_setup_ms=model_setup_ms,
                after_burst_ms=recovered[1],
                after_burst_status=recovered[0],
                after_burst_recovery_ms=recovery_ms,
                mixed_update=mixed,
                resources_start=prior,
                resources_end=end,
                resource_samples=measurements,
                **(trial.report() if trial else {}),
            ),
        )
        print(
            engine,
            steady["status"],
            round(steady["goodput"], 2),
            burst_stats["status"],
            flush=True,
        )


if __name__ == "__main__":
    from argparse import ArgumentParser

    parser = ArgumentParser()
    parser.add_argument("--rate", type=int)
    main(parser.parse_args().rate)
