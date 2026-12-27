import tempfile, sys, json
from pathlib import Path
from evaluation.datasets import beir
from evaluation.metrics import aggregate, retrieval
from backend.services import bm25
from backend.services.scope import generation
from . import timed, measure, peak, ROOT, report


def main(kind):
    corpus, rows = beir(".phase1/scifact.zip", "scifact", "train")
    rows = rows[:24]
    for n in [128, 1000, 5183]:
        ids = list(dict.fromkeys([d for r in rows for d in r["gold"]] + list(corpus)))[
            :n
        ]
        folder = Path(tempfile.mkdtemp(dir=ROOT))
        with generation(folder):
            _, build = timed(
                lambda: bm25.build_bm25_index(
                    [corpus[d] for d in ids], [{"chunk_id": d} for d in ids], kind
                )
            )

            def search(r):
                hits = bm25.search_bm25(r["question"], 10)
                if bm25.failure.get():
                    raise RuntimeError(bm25.failure.get())
                return [m["chunk_id"] for m, _, _ in hits]

            _, load = timed(lambda: search(rows[0]))
            perf = measure(search, rows)
            ranks = [search(r) for r in rows]
            path = ROOT / f"rank-{n}.json"
            if kind == "reference":
                path.write_text(json.dumps(ranks))
            baseline = json.loads(path.read_text())
            scores = aggregate([retrieval(a, r["gold"]) for a, r in zip(ranks, rows)])
            report(
                f"lexical-{kind}-{n}",
                dict(
                    perf=perf,
                    build_ms=build,
                    first_ms=load,
                    recall10=scores["recall@10"],
                    ndcg10=scores["ndcg@10"],
                    exact_order=sum(a == b for a, b in zip(ranks, baseline))
                    / len(rows),
                    bytes=sum(
                        f.stat().st_size for f in folder.rglob("*") if f.is_file()
                    ),
                    peak=peak(),
                ),
            )
            bm25._invalidate_cache()


if __name__ == "__main__":
    main(sys.argv[1])
