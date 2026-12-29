"""Run the deployed configuration and Phase 2 balanced trial on full corpora."""

from . import (
    DATA,
    ROOT,
    REPORT,
    index,
    workload,
    save,
    metrics,
    summary,
    read,
    generation,
)
from backend.services.retrieval import hybrid_search_with_diagnostics, retrieval_warning
from backend.services.search_options import SearchOptions
from evaluation.phase2 import timed, peak
import os


def run(name):
    corpus, rows = workload(name)
    path = index(name, corpus)
    print(name, len(corpus), len(rows), flush=True)
    with generation(path):
        for label, options in [
            ("deployed", SearchOptions()),
            (
                "balanced",
                SearchOptions(
                    sparse_k=25, candidates=0, fusion="adaptive", diversity=0.75
                ),
            ),
        ]:
            folder = ROOT / name / label
            folder.mkdir(exist_ok=True)

            def search(q):
                docs, info = hybrid_search_with_diagnostics(q, k=10, options=options)
                if (
                    retrieval_warning(info)
                    or bool(options.candidates) != info["reranker_used"]
                ):
                    raise RuntimeError(info)
                return [d.metadata["chunk_id"] for d in docs], info

            records = []
            warmed = False
            for i, row in enumerate(rows):
                target = folder / (row["id"] + ".json")
                if not target.exists():
                    if not warmed:
                        search(row["question"])
                        warmed = True
                    (ids, info), ms = timed(lambda: search(row["question"]))
                    save(
                        target,
                        dict(
                            ids=ids,
                            scores=metrics(ids, row),
                            ms=ms,
                            pairs=min(options.candidates, len(info["rrf_results"])),
                            info=info,
                        ),
                    )
                    if i % 25 == 0:
                        print(name, label, i, flush=True)
                records.append(read(target))
            out = REPORT / f"{name}-{label}.json"
            if not out.exists():
                save(
                    out,
                    dict(
                        documents=len(corpus),
                        peak_bytes=peak(),
                        overall=summary(records),
                        per_query={
                            row["id"]: {k: r[k] for k in ("scores", "ms", "pairs")}
                            for row, r in zip(rows, records)
                        },
                    ),
                )


if __name__ == "__main__":
    os.environ.update(RAG_CACHE="off", RAG_RANKER="L2-int8")
    for name in DATA:
        index(name, workload(name)[0])
    for name in DATA:
        run(name)
