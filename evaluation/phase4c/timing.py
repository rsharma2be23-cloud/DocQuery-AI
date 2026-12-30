"""Serial matched retrieval timings. Two fixed passes over the SciFact slice."""

import sys
from time import perf_counter
from evaluation.phase2 import peak
from evaluation.repro import digest, save
from . import REPORT
from .data import load
from .metrics import latency
from .rank import current, legacy


def run(arm):
    corpus, rows, _ = load("scifact", corpus=arm == "b1")
    rows = rows[:16]
    start = perf_counter()
    if arm == "b1":
        retrieve, scope, _ = legacy("scifact", corpus)
    else:
        retrieve, scope, _ = current("scifact", arm)
    setup = (perf_counter() - start) * 1000

    def call(row):
        t = perf_counter()
        docs, info = retrieve(row["question"], k=20)
        return dict(
            id=row["id"],
            ms=(perf_counter() - t) * 1000,
            error=not info["reranker_used"]
            or any(k.endswith("_error") and v for k, v in info.items()),
            output=digest([d.metadata["chunk_id"] for d in docs]),
        )

    with scope:
        first = call(rows[0])
        start = perf_counter()
        passes = [[call(row) for row in rows] for _ in range(2)]
        elapsed = perf_counter() - start
    events = [r for batch in passes for r in batch]
    good = [r["ms"] for r in events if not r["error"]]
    save(
        REPORT / f"serial-{arm}.json",
        dict(
            signature=digest(rows),
            profile=arm,
            setup_ms=setup,
            first=first,
            attempted=len(events),
            successes=len(good),
            goodput=len(good) / elapsed,
            attempted_qps=len(events) / elapsed,
            successful_ms=latency(good),
            attempt_ms=latency([r["ms"] for r in events]),
            process_peak_bytes=peak(),
            passes=passes,
        ),
    )
    print(arm, latency(good), len(good), flush=True)


if __name__ == "__main__":
    run(sys.argv[1])
