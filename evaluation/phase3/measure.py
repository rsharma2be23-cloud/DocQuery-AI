"""Uncached live development requests with atomic per-query resume."""

import os, time
from backend.services.retrieval import hybrid_search_with_diagnostics, retrieval_warning
from backend.services.search_options import SearchOptions
from evaluation.phase2 import timed, peak
from . import (
    ROOT,
    REPORT,
    digest,
    generation,
    index,
    metrics,
    read,
    save,
    summary,
    workload,
)
from .splits import partitions

STATIC = dict(
    dense=SearchOptions(sparse_k=0, candidates=0),
    sparse=SearchOptions(dense_k=0, candidates=0),
    hybrid=SearchOptions(candidates=0),
)


def run(split, label, options, *, sample=None):
    assert os.getenv("RAG_CACHE") == "off" and os.getenv("RAG_RANKER") == "L2-int8"
    rows = partitions()[split]
    assert digest(rows) == read(REPORT / "split.json")[split]["signature"]
    if sample:
        rows = sorted(rows, key=lambda r: digest(r["id"]))[:sample]
        label += f"-probe{sample}"
    name = "nfcorpus" if split == "external" else "scifact"
    path = index(name, workload(name)[0])
    folder = ROOT / name / (split + "-" + label)
    description = repr(options)
    if not options.policy:
        description = description.replace(", policy=''", "")
    elif options.policy == "learned":
        description += digest(read(ROOT / "policy.json"))
    signature = digest([str(path), description, label])
    results = {}

    def request():
        return hybrid_search_with_diagnostics(row["question"], k=10, options=options)

    warm = False
    with generation(path):
        for i, row in enumerate(rows):
            key = row["id"]
            target = folder / (key + ".json")
            if not target.exists():
                if not warm:
                    request()
                    warm = True
                start = time.process_time()
                (docs, info), ms = timed(request)
                cpu = 1000 * (time.process_time() - start)
                ids = [d.metadata["chunk_id"] for d in docs]
                failed = bool(retrieval_warning(info) or not ids)
                pairs = (
                    info.get("pairs", min(options.candidates, len(info["rrf_results"])))
                    if info["reranker_used"]
                    else 0
                )
                save(
                    target,
                    dict(
                        signature=signature,
                        ids=ids,
                        scores=metrics(ids, row),
                        ms=ms,
                        cpu=cpu,
                        peak=peak(),
                        failed=failed,
                        pairs=pairs,
                        route=info.get("route", label),
                    ),
                )
                if i % 50 == 0:
                    print(split, label, i, ms, flush=True)
            record = read(target)
            assert record.pop("signature") == signature
            results[key] = record
    records = list(results.values())
    overall = summary(records)
    overall.update(
        cpu_pct=100 * sum(r["cpu"] for r in records) / sum(r["ms"] for r in records),
        failed=sum(r["failed"] for r in records),
        peak_bytes=max(r["peak"] for r in records),
    )
    print(split, label, overall, flush=True)
    save(REPORT / f"{split}-{label}.json", dict(overall=overall, per_query=results))


if __name__ == "__main__":
    for split in ("held", "external"):
        for label, options in STATIC.items():
            run(split, label, options)
    for n in (10,):
        run("validation", f"rrf{n}", SearchOptions(candidates=n))
