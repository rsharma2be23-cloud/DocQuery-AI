"""Paired loopback benchmark with identical fixture and query order."""

from time import perf_counter
from statistics import median
import os

from backend.main import create_app
from evaluation.phase4x.http import server, TOKEN
from evaluation.phase4y.store import fixture, register
from evaluation.phase4x import stats
from evaluation.repro import digest, save
from evaluation.phase3.splits import partitions
from evaluation.phase4y.common import sample
from . import REPORT, ROOT


def main():
    assert os.environ["RAG_CACHE"] == "off"
    root = fixture(1000)
    register(root)
    q = [r["question"] for r in sample(partitions()["external"], 16)]
    trials = []
    reference = None
    for enabled in (False, True, True, False, False, True):
        app = create_app(
            root, {"bench": TOKEN}, observability=enabled, enable_provider=False
        )
        with server(app) as client:

            def call(idx):
                t = perf_counter()
                result = client.post("/v1/retrieve", json={"query": q[idx % 16]})
                elapsed = (perf_counter() - t) * 1000
                body = result.raise_for_status().json()
                assert body["status"] == "ok"
                return elapsed, digest(body)

            for i in range(4):
                call(i)
            started = perf_counter()
            values = [call(i) for i in range(32)]
            total = perf_counter() - started
            order = [h for _, h in values]
            if reference is None:
                reference = order
            assert reference == order
            snapshot = client.get("/v1/ops/telemetry").raise_for_status().json()
            assert snapshot["enabled"] == enabled
            trials.append(
                dict(
                    enabled=enabled,
                    ms=stats([ms for ms, _ in values]),
                    requests=len(values),
                    qps=len(values) / total,
                    errors=0,
                )
            )
            print("telemetry", enabled, round(trials[-1]["ms"]["p95"], 1), flush=True)
            if enabled:
                snapshot.pop("trace")
                save(ROOT / "telemetry-example.json", snapshot)
    summary = {
        str(enabled): median(t["ms"]["p95"] for t in trials if t["enabled"] == enabled)
        for enabled in (True, False)
    }
    save(
        REPORT / "observability.json",
        dict(
            trials=trials,
            median_trial_p95=summary,
            p95_delta_ms=summary["True"] - summary["False"],
            queries=digest(q),
            identical_responses=True,
            engine=os.environ["RAG_RANKER"],
            passages=1000,
        ),
    )


if __name__ == "__main__":
    main()
