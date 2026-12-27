import cProfile
import pstats
import tempfile
from backend.services import vector_store as vs, chunker
from backend.services.scope import generation
from . import ROOT, sample, measure, peak, report, timed


def main():
    ids, texts, rows = sample()
    with generation(tempfile.mkdtemp(dir=ROOT)):
        model, init = timed(vs.get_embedding_model)
        assert (
            vs.create_vector_db(texts[:32], [{"chunk_id": i} for i in ids[:32]])
            is not None
        )

        def lookup(q):
            return vs.search_vector_db(q, k=15)

        def fresh(q):
            vs.invalidate_handles()
            return lookup(q)

        queries = [r["question"] for r in rows] * 3
        assert [d.page_content for d in fresh(queries[0])] == [
            d.page_content for d in lookup(queries[0])
        ]

        def uncached(t):
            chunker.splitter.cache_clear()
            return chunker.chunk_document_text(t)

        output = {
            "model_init_ms": init,
            "new_handle": measure(fresh, queries),
            "reuse": measure(lookup, queries),
            "fresh_splitter": measure(uncached, texts[:32]),
            "reuse_splitter": measure(chunker.chunk_document_text, texts[:32]),
        }
        for f in (fresh, lookup):
            profile = cProfile.Profile()
            profile.runcall(lambda: [f(q) for q in queries[:8]])
            s = pstats.Stats(profile)
            output[f.__name__] = dict(
                calls=s.total_calls,
                top_cumulative_ms=[
                    [Path(key[0]).name, key[2], round(v[3] * 1000, 2)]
                    for key, v in sorted(s.stats.items(), key=lambda x: -x[1][3])[:12]
                ],
            )
        report("profile", output | {"peak_bytes": peak()})


if __name__ == "__main__":
    from pathlib import Path

    main()
