"""Frozen online search calls. Labels join the returned document IDs only."""

from contextlib import contextmanager
from time import perf_counter
from pathlib import Path
import sys
from evaluation.phase4c.data import load, ARCHIVES
from evaluation.phase4c.metrics import latency, coverage, rank_metrics
from . import ROOT, OUT, save, read, digest, compact, average, key, oracle
from .data import TEST, dataset
from .pipeline import frozen, build
from .candidates import resources


def assess(result, grades):
    order = result["order"]
    c = result["candidates"]
    m = rank_metrics(order, grades)
    for k in (1, 5, 10, 20):
        m[f"hit@{k}"] = int(bool(set(order[:k]) & grades.keys()))
    m.update(
        candidate_recall=coverage(c[:20], grades),
        pool_recall=coverage(c, grades),
        oracle=oracle(c, grades),
    )
    return m


@contextmanager
def service(name, docs, arm):
    keys = list(docs)
    if arm in ("cpu", "fast"):
        from backend.services import reranker, retrieval
        from backend.services.scope import generation
        from backend.services.search_options import SearchOptions

        ready = read(ROOT / f"{name}-ready.json")
        assert ready["signature"] == digest(list(docs.items()))
        assert SearchOptions.from_env() == SearchOptions()
        assert reranker._get_model().backend == (
            "L4-cuda" if arm == "fast" else "L2-int8"
        )

        def search(q):
            hits, info = retrieval.hybrid_search_with_diagnostics(q, k=20)
            if not info["reranker_used"] or any(
                v for k, v in info.items() if k.endswith("_error")
            ):
                raise RuntimeError("Degraded fast path")
            return [str(r["chunk_id"]) for r in info["rrf_results"][:20]], [
                str(h.metadata["chunk_id"]) for h in hits
            ]

        with generation(Path(ready["path"])):
            yield search, read(OUT / f"index-{name}-fast.json")
    else:
        cfg = frozen()[arm]
        engine, stats = build(list(docs.values()), cfg, benchmark=True)

        def search(q):
            ids, order = engine.search(q)
            return [keys[i] for i in ids], [keys[i] for i in order[:20]]

        yield search, stats


def run(name, arm):
    plan = read(OUT / "freeze.json")
    for p, h in plan["code"].items():
        if key(Path(p).read_text(encoding="utf8")) != h:
            raise ValueError(f"Frozen code changed: {p}")
    docs, rows = dataset(name) if name in TEST else load(name)[:2]
    stamp = digest([plan, arm, name, digest(list(docs.items()))])
    root = ROOT / "runs" / stamp
    dest = OUT / f"G-{name}-{arm}.json"
    if dest.exists():
        assert read(dest)["signature"] == stamp
        return
    if arm in plan["profiles"]:
        for alias, cfg in plan["profiles"].items():
            prev = OUT / f"G-{name}-{alias}.json"
            if cfg == plan["profiles"][arm] and prev.exists():
                record = read(prev)
                assert record["signature"] == digest(
                    [plan, alias, name, digest(list(docs.items()))]
                )
                compact(dest, dict(record, signature=stamp, profile=arm, reused=alias))
                return
    started = perf_counter()
    with service(name, docs, arm) as (search, stats):
        search("water and public research")
        setup = perf_counter() - started
        public = []
        for i, r in enumerate(rows):
            path = root / (key(r["id"]) + ".json")
            if not path.exists():
                t = perf_counter()
                try:
                    c, o = search(r["question"])
                    elapsed = 1000 * (perf_counter() - t)
                    assert set(c + o) <= docs.keys() and len(set(o)) == len(o)
                    error = None
                except (RuntimeError, TimeoutError, ValueError) as e:
                    c, o, error = [], [], type(e).__name__
                    elapsed = 1000 * (perf_counter() - t)
                # Standard BEIR scoring exclusion outside the search function.
                record = dict(
                    id=r["id"],
                    ms=elapsed,
                    error=error,
                    self_removed=int(name in TEST and r["id"] in c),
                    candidates=[u for u in c if name not in TEST or u != r["id"]],
                    order=[u for u in o if name not in TEST or u != r["id"]],
                )
                save(path, record)
            record = read(path)
            assert record["id"] == r["id"]
            m = assess(record, r["grades"])
            public.append(
                dict(
                    id=r["id"],
                    ms=record["ms"],
                    error=record["error"],
                    self_removed=record["self_removed"],
                    order_hash=digest(record["order"]),
                    scores=m,
                )
            )
            if (i + 1) % 100 == 0:
                print(name, arm, i + 1, flush=True)
    times = [r["ms"] for r in public if not r["error"]]
    summary = average([r["scores"] for r in public])
    compact(
        dest,
        dict(
            signature=stamp,
            profile=arm,
            domain=name,
            documents=len(docs),
            queries=len(rows),
            failures=len(rows) - len(times),
            setup_warm_s=setup,
            latency_ms=latency(times),
            serial_qps=1000 * len(times) / sum(r["ms"] for r in public),
            resources=resources(),
            index=stats,
            mean=summary,
            rows=public,
        ),
    )
    print(name, arm, len(rows), len(times), summary["ndcg@10"], flush=True)


if __name__ == "__main__":
    for name in sys.argv[2:]:
        if name not in (*TEST, *ARCHIVES):
            raise ValueError(name)
        run(name, sys.argv[1])
