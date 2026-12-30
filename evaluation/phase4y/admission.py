"""Matched queue-capacity trials on the existing private 10k fixture."""

from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from time import perf_counter
from unittest.mock import patch
import os

from backend.main import create_app
from backend.services.reranker import _get_model
from evaluation.phase2 import peak, timed
from evaluation.phase3.splits import partitions
from evaluation.phase4x import stats
from evaluation.phase4x.http import server, TOKEN
from evaluation.repro import digest
from . import publish
from .common import sample
from .store import fixture, register


def main():
    import torch

    root = fixture(10000)
    register(root)
    expected = _get_model()
    assert expected.backend == "L4-cuda"
    queries = [r["question"] for r in sample(partitions()["external"], 16)]
    references = {}
    results = []
    for queue in (4, 12, 12, 4, 4, 12):
        settings = {
            "DOCQUERY_REQUEST_QUEUE": str(queue),
            "DOCQUERY_REQUEST_WORKERS": "4",
            "DOCQUERY_REQUEST_SECONDS": "15",
            "DOCQUERY_RETRIEVAL_VIEW": "on",
            "RAG_CACHE": "off",
        }
        with (
            patch.dict(os.environ, settings),
            server(
                app := create_app(root, {"bench": TOKEN}, enable_provider=False)
            ) as client,
        ):

            def request(index):
                reply, ms = timed(
                    lambda: client.post(
                        "/v1/retrieve", json={"query": queries[index % 16]}
                    )
                )
                if reply.status_code != 200:
                    return index, reply.status_code, ms, None
                result = reply.json()
                assert result["status"] == "ok"
                return (
                    index,
                    200,
                    ms,
                    digest([result["generation"], result["passages"]]),
                )

            for i in range(16):
                _, code, _, payload = request(i)
                assert code == 200 and references.setdefault(i, payload) == payload
            before = app.state.executor.queue.copy()
            torch.cuda.reset_peak_memory_stats()
            with ThreadPoolExecutor(16) as workers:
                started = perf_counter()
                rows = list(workers.map(request, range(128)))
                elapsed = perf_counter() - started
            waited = app.state.executor.queue - before
            success = [ms for _, code, ms, _ in rows if code == 200]
            assert all(
                key == references[i % 16] for i, code, _, key in rows if code == 200
            )
            record = {
                "queue_capacity": queue,
                "status": dict(Counter(str(code) for _, code, _, _ in rows)),
                "qps": len(success) / elapsed,
                "elapsed_seconds": elapsed,
                "successful_ms": stats(success),
                "attempt_ms": stats([ms for _, _, ms, _ in rows]),
                "queue_mean_ms": 1000 * waited["seconds"] / max(1, waited["count"]),
                "process_peak_bytes": peak(),
                "torch_peak_allocated_bytes": torch.cuda.max_memory_allocated(),
                "torch_peak_reserved_bytes": torch.cuda.max_memory_reserved(),
                "payloads_match": True,
            }
            print(queue, record["status"], round(record["qps"], 2), flush=True)
            results.append(record)
    publish(
        "admission-10000",
        {
            "engine": expected.backend,
            "query_signature": digest(queries),
            "clients": 16,
            "workers": 4,
            "attempts_per_run": 128,
            "trials": results,
        },
    )


if __name__ == "__main__":
    main()
