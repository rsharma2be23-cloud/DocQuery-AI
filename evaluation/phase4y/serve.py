"""Real authenticated retrieval on existing private generations, with overload visible."""

from concurrent.futures import ThreadPoolExecutor
from collections import Counter, defaultdict
from time import perf_counter
import os
import sys
from backend.main import create_app
from backend.services import telemetry, cache
from evaluation.phase4x.http import server, TOKEN
from evaluation.phase4x import stats
from evaluation.phase2 import peak, timed
from evaluation.phase3.splits import partitions
from evaluation.phase3 import digest, read, save
from . import ROOT, publish
from .store import fixture, register
from .common import sample


def main(n, label):
    root = fixture(n)
    ready = read(root / "ready.json")
    register(root)
    engine = os.environ["RAG_RANKER"]
    assert os.environ["RAG_CACHE"] == "off"
    app = create_app(root, {"bench": TOKEN}, enable_provider=False)
    questions = [r["question"] for r in sample(partitions()["external"], 16)]
    out = dict(
        engine=engine, signature=digest([ready["signature"], questions]), n=n, cases={}
    )
    if engine.endswith(("cuda", "dml")):
        from backend.services.reranker import _get_model

        # Keep optional backend import outside the API request deadline.
        model, out["model_setup_ms"] = timed(_get_model)
        assert model.backend == engine
        if engine.endswith("dml"):
            assert model.session.get_providers()[0]=="DmlExecutionProvider"
    spans = defaultdict(list)
    prior = telemetry.observe

    def record(key, seconds=0, items=0):
        prior(key, seconds, items)
        if seconds:
            spans[key].append(1000 * seconds)

    telemetry.observe = record
    try:
        with server(app) as c:

            def request(i):
                result, ms = timed(
                    lambda: c.post("/v1/retrieve", json={"query": questions[i % 16]})
                )
                if result.status_code != 200:
                    return str(result.status_code), ms, None
                resp = result.json()
                assert (
                    resp["generation"] == ready["id"]
                    and resp["status"] != "degraded"
                    and resp["passages"]
                )
                assert all(
                    p["document_id"] == f"volume{int(p['evidence_id']) % 16}"
                    for p in resp["passages"]
                )
                return "ok", ms, digest([p["evidence_id"] for p in resp["passages"]])

            status, out["first_ms"], _ = request(0)
            assert status == "ok", status
            out["first_stages"] = {k: sum(v) for k, v in spans.items()}
            for key, level in [(str(i), i) for i in (1, 2, 4, 8, 16)] + [("hits", 4)]:
                if key == "hits":
                    os.environ["RAG_CACHE"] = "on"
                    for j in range(4):
                        assert request(j)[0] == "ok"
                part = ROOT / f"{label}-{n}-{key}.json"
                if part.exists():
                    out["cases"][key] = read(part)
                    continue
                spans.clear()
                hits = cache.retrieval_cache.hits
                queue = app.state.executor.queue.copy()
                start = perf_counter()
                with ThreadPoolExecutor(level) as executor:
                    results = list(
                        executor.map(
                            request,
                            [j % 4 if key == "hits" else j % 16 for j in range(32)],
                        )
                    )
                elapsed = perf_counter() - start
                queue = app.state.executor.queue - queue
                ok = [ms for status, ms, _ in results if status == "ok"]
                r = dict(
                    qps=len(ok) / elapsed,
                    status=dict(Counter(x[0] for x in results)),
                    ms=stats(ok),
                    attempt_ms=stats([x[1] for x in results]),
                    queue_mean_ms=1000 * queue["seconds"] / max(1, queue["count"]),
                    peak_bytes=peak(),
                    hits=cache.retrieval_cache.hits - hits,
                    stages={k: stats(v) for k, v in spans.items()},
                    orders=[v for _, _, v in results],
                )
                if engine.endswith("cuda"):
                    import torch

                    r["gpu_bytes"] = torch.cuda.max_memory_allocated()
                if key == "hits":
                    assert r["hits"] == 32
                out["cases"][key] = r
                save(part, r)
                print(
                    label,
                    n,
                    key,
                    r["status"],
                    round(r["ms"]["p95"]),
                    round(r["qps"], 2),
                    flush=True,
                )
    finally:
        telemetry.observe = prior
        os.environ["RAG_CACHE"] = "off"
    publish(f"http-{label}-{n}", out)


if __name__ == "__main__":
    main(int(sys.argv[1]), sys.argv[2])
