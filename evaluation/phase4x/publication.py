"""Paired full and incremental publication with real readers on the loopback API."""

from collections import defaultdict
import os
from time import perf_counter, sleep
import tracemalloc
from uuid import uuid4
from unittest.mock import patch
import json

from backend.main import create_app
from backend.answers import scoped_documents
from backend.services import telemetry
from evaluation.api_smoke import TOKEN, upload
from evaluation.phase2 import peak, timed
from evaluation.repro import digest
from . import ROOT, publish, stats
from .http import server


def run(payloads, mode):
    root = ROOT / ("publish-" + uuid4().hex)
    app = create_app(root, {"bench": TOKEN}, enable_provider=False)
    report = {}
    with patch.dict(os.environ, DOCQUERY_INCREMENTAL=mode), server(app) as client:
        client.get("/ready").raise_for_status()
        store = app.state.store

        def put(i):
            return (
                client.post(
                    "/v1/documents",
                    content=payloads[i],
                    headers={
                        "Content-Type": "application/pdf",
                        "X-Filename": f"study-{i}.pdf",
                    },
                )
                .raise_for_status()
                .json()["id"]
            )

        ids = [put(i) for i in range(7)]

        def retrieve():
            item = (
                client.post(
                    "/v1/retrieve",
                    json=dict(query="Which study measured rainfall?", limit=10),
                )
                .raise_for_status()
                .json()
            )
            assert item["status"] == "ok"
            return item

        def wait(job):
            limit = perf_counter() + 60
            while perf_counter() < limit:
                info = store.job("bench", job)
                if info["state"] == "succeeded":
                    assert info["error"] is None
                    return
                assert info["state"] in ("queued", "running", "cleaning"), info
                sleep(0.01)
            raise TimeoutError(job)

        def build():
            key = client.post("/v1/index").raise_for_status().json()["id"]
            wait(key)
            return key

        build()
        retrieve()

        def verify(stage, key):
            item = retrieve()
            assert item["generation"] == key
            assert {p["document_id"] for p in item["passages"]} == set(ids)
            state = store.state("bench", key)
            # A fresh parse has its own timestamp. Compare every source and
            # citation field, including names, page IDs, exact spans and text.
            stable = [
                {k: v for k, v in meta.items() if k != "ingest_timestamp"}
                for meta in state["all_metadatas"]
            ]
            fingerprint = digest([state["all_chunks"], stable])
            report[stage] = dict(visibility=fingerprint, **state["indexing_stats"])
            return fingerprint

        ids.append(put(7))
        key, ms = timed(build)
        before = verify("add", key)
        report["add"]["ms"] = ms
        times = []
        for _ in range(3):
            key, ms = timed(build)
            times.append(ms)
            assert verify("same", key) == before
        report["same"]["ms"] = stats(times)
        with store.snapshot("bench") as (old, snapshot):
            target = ids.pop(1)
            deletion = (
                client.delete("/v1/documents/" + target).raise_for_status().json()["id"]
            )
            path = store.location("bench", deletion) / "snapshot.json"
            deadline = perf_counter() + 30
            while not path.exists() and perf_counter() < deadline:
                sleep(0.01)
            assert path.exists()
            assert target in scoped_documents(snapshot)
            with store.db() as db:
                assert store.live_id("bench", db) == old
            assert store.location("bench", old).exists()
        wait(deletion)
        verify("delete", deletion)
        assert not store.location("bench", old).exists()
        assert (
            client.post(
                "/v1/retrieve", json={"query": "rainfall", "documents": [target]}
            ).status_code
            == 404
        )
        result = retrieve()
        spans = defaultdict(list)
        original = telemetry.observe

        def capture(name, seconds=0.0, items=0):
            if seconds:
                spans[name].append(1000 * seconds)
            original(name, seconds, items)

        with patch.object(telemetry, "observe", capture):
            tracemalloc.start()
            try:
                for _ in range(6):
                    retrieve()
                _, mem = tracemalloc.get_traced_memory()
            finally:
                tracemalloc.stop()
        state = store.state("bench", deletion)
        report["diagnostics"] = dict(
            traced_python_peak_bytes=mem,
            peak_process_bytes=peak(),
            metadata_ms=stats(
                [timed(lambda: scoped_documents(state))[1] for _ in range(50)]
            ),
            json_ms=stats([timed(lambda: json.dumps(result))[1] for _ in range(50)]),
            stages={k: stats(v) for k, v in spans.items()},
        )
    return report


def main():
    assert os.environ["RAG_CACHE"] == "off"
    payloads = [
        upload(
            f"study-{i}.pdf", f"Study {i} measured rainfall of {100 + i} mm."
        ).getvalue()
        for i in range(8)
    ]
    out = {mode: run(payloads, mode) for mode in ("off", "on")}
    for stage in ("add", "same", "delete"):
        assert out["off"][stage]["visibility"] == out["on"][stage]["visibility"]
    assert (
        out["on"]["same"]["reused_vectors"] == 8
        and out["off"]["same"]["reused_vectors"] == 0
    )
    publish("publication", out)
    print([(k, v["same"]) for k, v in out.items()])


if __name__ == "__main__":
    main()
