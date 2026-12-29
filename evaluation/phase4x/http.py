"""Real loopback HTTP, one workspace, stable PDF contents and uncached queries."""

from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
import os
import socket
import sys
from threading import Thread
from time import perf_counter, sleep
from uuid import uuid4

import httpx
import uvicorn

from backend.main import create_app
from backend.services import telemetry
from evaluation.api_smoke import TOKEN, HEADERS, QUERIES, TEXTS, EXPECTED, upload
from evaluation.phase2 import peak, timed
from evaluation.repro import digest
from . import ROOT, publish, stats


@contextmanager
def server(app):
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        url = "http://127.0.0.1:%d" % sock.getsockname()[1]
        config = uvicorn.Config(app, access_log=False, log_level="warning")
        runner = uvicorn.Server(config)
        thread = Thread(target=runner.run, kwargs={"sockets": [sock]})
        thread.start()
        try:
            while not runner.started:
                if not thread.is_alive():
                    raise RuntimeError("startup failed")
                sleep(0.01)
            with httpx.Client(
                base_url=url, headers=HEADERS, trust_env=False, timeout=30
            ) as c:
                yield c
        finally:
            runner.should_exit = True
            thread.join()


def main(label):
    assert os.environ["RAG_CACHE"] == "off" and os.environ["HF_HUB_OFFLINE"] == "1"
    app = create_app(
        ROOT / ("http-" + uuid4().hex), {"bench": TOKEN}, enable_provider=False
    )
    log = defaultdict(list)
    original = telemetry.observe

    def track(name, seconds=0.0, items=0):
        original(name, seconds, items)
        if seconds:
            log[name].append(1000 * seconds)

    # Capture both child-thread spans and main request stages.
    telemetry.observe = track
    report = dict(workload=digest([TEXTS, QUERIES]), cases={}, builds={})

    def stages(wall):
        return {
            k: stats(v) | dict(sum_over_total=sum(v) / wall)
            for k, v in sorted(log.items())
            if v
        }

    try:
        with server(app) as c:
            c.get("/ready").raise_for_status()
            store = app.state.store

            def put(i, text):
                name = f"Study{i}.pdf"
                return (
                    c.post(
                        "/v1/documents",
                        content=upload(name, text).getvalue(),
                        headers={"Content-Type": "application/pdf", "X-Filename": name},
                    )
                    .raise_for_status()
                    .json()["id"]
                )

            def build(name, remove=None):
                log.clear()
                start = perf_counter()
                job = (
                    (
                        c.delete("/v1/documents/" + remove)
                        if remove
                        else c.post("/v1/index")
                    )
                    .raise_for_status()
                    .json()["id"]
                )
                while True:
                    info = store.job("bench", job)
                    if info["state"] in ("failed", "cancelled", "succeeded"):
                        assert info["state"] == "succeeded" and not info["error"], info
                        break
                    assert perf_counter() - start < 150
                    sleep(0.025)
                ms = 1000 * (perf_counter() - start)
                snapshot = store.state("bench", job)
                report["builds"][name] = dict(
                    ms=ms, stages=stages(ms), **snapshot["indexing_stats"]
                )
                return {m["document_id"] for m in snapshot["all_metadatas"]}

            ids = {put(i, t) for i, t in enumerate(TEXTS)}
            assert build("initial") == ids

            def request(i, endpoint="retrieve"):
                r, ms = timed(
                    lambda: c.post("/v1/" + endpoint, json={"query": QUERIES[i % 3]})
                )
                value = r.raise_for_status().json()
                if endpoint == "answer":
                    assert EXPECTED[i % 3] in value["answer"]
                else:
                    assert (
                        value["status"] != "degraded"
                        and {p["document_id"] for p in value["passages"]} == ids
                    ), value
                return ms

            for i in range(3):
                request(i, "answer")
            for level, endpoint, count in [(1, "answer", 9)] + [
                (x, "retrieve", 24) for x in (1, 2, 4, 8)
            ]:
                log.clear()
                before = app.state.executor.queue.copy()
                start = perf_counter()
                with ThreadPoolExecutor(level) as pool:
                    times = list(pool.map(lambda i: request(i, endpoint), range(count)))
                elapsed = perf_counter() - start
                result = stats(times) | dict(
                    qps=count / elapsed,
                    peak_bytes=peak(),
                    mean_queue_ms=1000
                    * (app.state.executor.queue["seconds"] - before["seconds"])
                    / count,
                    stages=stages(sum(times)),
                )
                report["cases"][endpoint + str(level)] = result
                print(endpoint, level, result["p95"], result["qps"], flush=True)
            more = {
                put(i, "Evidence %d. " % i + "Annual change was measured. " * 6)
                for i in range(3, 13)
            }
            assert build("add") == ids | more
            assert build("unchanged") == ids | more
            target = sorted(more)[0]
            assert build("delete", target) == (ids | more) - {target}
            with store.snapshot("bench") as (_, snap):
                assert target not in str(snap["all_metadatas"])
            assert len(list((store.root / "indexes" / "bench").iterdir())) == 1
            report["visibility_verified"] = True
    finally:
        telemetry.observe = original
    publish(label, report)


if __name__ == "__main__":
    main(sys.argv[1])
