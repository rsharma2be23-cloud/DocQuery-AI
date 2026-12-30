"""Measure incremental dense builds separately from uploads, lexical and publication."""

from uuid import uuid4
from backend.services import dense_build, incremental
from backend.services.scope import generation
from evaluation.phase2 import timed, peak
from evaluation.phase3 import read, save, digest
from . import ROOT, publish
from .store import fixture


def run(n):
    root = fixture(n)
    path = root / "indexes" / "bench" / read(root / "ready.json")["id"]
    state = read(path / "snapshot.json")
    previous = incremental.prior_vector_path(dict(index_directory=path))
    texts = state["all_chunks"]
    meta = state["all_metadatas"]
    for j in range(16):
        texts.append(f"Supplement {j}. Outcomes were recorded over {j + 1} months.")
        meta.append(
            dict(
                meta[j],
                chunk_id=str(n + j),
                evidence_id=str(n + j),
                page_number=1 + n // 16,
            )
        )

    def build(size):
        with generation(ROOT / "updates" / uuid4().hex):
            return dense_build.build(texts, meta, texts, previous, batch_size=size)

    records = []
    for i, batch in enumerate([256, 768, 768, 256] if n == 1000 else [256]):
        checkpoint = ROOT / f"update-{n}-{i}.json"
        if not checkpoint.exists():
            values, t = timed(lambda: build(batch))
            assert values["embedded_texts"] == 16 and values["reused_vectors"] == n
            save(checkpoint, values | dict(ms=t, batch=batch, peak_bytes=peak()))
        records.append(read(checkpoint))
    print(n, [round(r["ms"]) for r in records], flush=True)
    publish(f"updates{n}", dict(fingerprint=digest(texts), records=records))


if __name__ == "__main__":
    import sys

    run(int(sys.argv[1]))
