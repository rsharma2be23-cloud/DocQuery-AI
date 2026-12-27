from backend.services import bm25, vector_store as vs
from backend.services.scope import generation
from backend.services.branches import dispatch
from . import sample, ROOT, measure, report
import tempfile


def main():
    ids, texts, rows = sample()
    with generation(tempfile.mkdtemp(dir=ROOT)):
        meta = [{"chunk_id": i} for i in ids]
        bm25.build_bm25_index(texts, meta)
        assert vs.create_vector_db(texts, meta) is not None
        out = {}
        baseline = {}
        for mode in ("serial", "thread", "async"):

            def f(q):
                d, s, i = dispatch(
                    lambda: vs.search_vector_db(q, k=15),
                    lambda: bm25.search_bm25(q, 15),
                    mode,
                )
                assert not any(k.endswith("_error") for k in i) and d and s
                hits = (
                    [a.metadata["chunk_id"] for a in d],
                    [m["chunk_id"] for m, _, _ in s],
                )
                assert hits == baseline.setdefault(q, hits)

            out[mode] = measure(f, [r["question"] for r in rows] * 6)
        report("branches", out)


if __name__ == "__main__":
    main()
