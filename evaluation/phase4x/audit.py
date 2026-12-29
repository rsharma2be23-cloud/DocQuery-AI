"""Retain the original held wall-clock outlier and repeat its query for diagnosis."""

from collections import defaultdict
from time import process_time
import numpy as np
from backend.services import telemetry
from backend.services.retrieval import hybrid_search_with_diagnostics, retrieval_warning
from backend.services.scope import generation
from evaluation.phase2 import timed, peak
from evaluation.phase3 import ROOT as P3, REPORT as R3, read, metrics
from evaluation.phase3.splits import partitions
from . import publish, stats


def investigate():
    prior = read(R3 / "scifact-deployed.json")["per_query"]
    held = partitions()["held"]
    times = {r["id"]: prior[r["id"]]["ms"] for r in held}
    extreme = max(times, key=times.get)
    assert extreme == "175"
    target = next(r for r in held if r["id"] == extreme)

    def summarize(values):
        return stats(values) | dict(max=max(values), qps=1000 / float(np.mean(values)))

    records = []

    def run():
        docs, info = hybrid_search_with_diagnostics(target["question"], k=10)
        assert not retrieval_warning(info) and info["reranker_used"]
        return [d.metadata["chunk_id"] for d in docs]

    captures = defaultdict(float)
    token = telemetry.sink.set(
        lambda k, t, n: captures.__setitem__(k, captures[k] + 1000 * t)
    )
    try:
        with generation(read(P3 / "scifact" / "ready.json")["directory"]):
            run()
            for _ in range(5):
                captures.clear()
                start = process_time()
                hits, ms = timed(run)
                records.append(
                    dict(
                        ms=ms,
                        cpu_ms=1000 * (process_time() - start),
                        stages=dict(captures),
                        scores=metrics(hits, target),
                    )
                )
    finally:
        telemetry.sink.reset(token)
    return dict(
        id=extreme,
        primary=summarize(list(times.values())),
        sensitivity=summarize([v for k, v in times.items() if k != extreme]),
        repeat=records,
        peak_bytes=peak(),
    )


if __name__ == "__main__":
    report = investigate()
    publish("outlier", report)
    print(report["primary"], report["sensitivity"], [r["ms"] for r in report["repeat"]])
