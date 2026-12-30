"""Private corpus generations. Reuse prior vectors only in a verified embedding space."""

import sys
from uuid import uuid4
from time import perf_counter
import numpy as np
from backend.services import bm25, dense_build, vector_store
from backend.services.scope import generation
from evaluation.phase2 import peak
from evaluation.phase3 import ROOT as P3
from evaluation.phase4x import ROOT as PX
from evaluation.repro import digest, save
from . import ROOT, REPORT, read
from .data import load


def prepared(name, shard=None):
    docs, _, _ = load(name)
    model = vector_store.get_embedding_model()
    ident = digest([list(docs.items()), model.revision, model.batch, model.threads])
    if name in ("scifact", "nfcorpus"):
        ready = read(P3 / name / "ready.json")
        assert ready["signature"] == ident
        return ready | {"reused_generation": True}
    root = ROOT / name
    root.mkdir(parents=True, exist_ok=True)
    target = root / "ready.json"
    if target.exists():
        result = read(target)
        assert result["signature"] == ident
        return result
    texts = list(docs.values())
    # Phase 4X FiQA cached a known document subset. Reconstruct its keys
    # from the dev adapter and verify shape before transferring by document ID.
    from evaluation.phase4x.data import finance

    old, _, _ = finance()
    if any(docs.get(k) != text for k, text in old.items()):
        raise ValueError("Cached FiQA texts differ from frozen corpus texts")
    old_texts = list(old.values())
    reusable = {}
    for i in range(0, len(old), 64):
        group = old_texts[i : i + 64]
        path = (
            PX / "fiqa-index" / (digest([model.revision, model.batch, group]) + ".npz")
        )
        if path.exists():
            with np.load(path, allow_pickle=False) as f:
                reusable.update(zip(list(old)[i : i + 64], f["x"], strict=True))
    if reusable:
        probes = [k for k in reusable if k in docs][:8]
        np.testing.assert_allclose(
            model.embed_documents([docs[k] for k in probes]),
            [reusable[k] for k in probes],
            atol=2e-6,
            rtol=0,
        )
    keys = list(docs)
    blocks, seconds = [], 0.0
    starts = list(range(0, len(keys), 256))
    if shard is not None:
        # Supplement a running sequential builder with a disjoint reverse
        # shard. Write the same content-addressed blocks with the same encoder.
        starts = starts[shard::2][::-1]
    for start in starts:
        ids = keys[start : start + 256]
        path = root / f"{ident[:12]}-{start}.npz"
        if not path.exists():
            t = perf_counter()
            missing = [k for k in ids if k not in reusable]
            fresh = dict(
                zip(
                    missing,
                    model.embed_documents([docs[k] for k in missing]),
                    strict=True,
                )
            )
            block = np.asarray(
                [reusable[k] if k in reusable else fresh[k] for k in ids],
                dtype="float32",
            )
            temp = path.with_name(f"{path.stem}-{uuid4().hex}.tmp.npz")
            np.savez(temp, x=block, seconds=perf_counter() - t)
            if path.exists():
                temp.unlink()
            else:
                temp.replace(path)
            if start % 2048 == 0:
                print(name, start, "/", len(keys), flush=True)
        if shard is None:
            with np.load(path, allow_pickle=False) as data:
                blocks.append(data["x"])
                seconds += float(data["seconds"])
    if shard is not None:
        return {"processed_shard": shard}
    directory = root / uuid4().hex
    meta = [dict(chunk_id=k, document_id=k) for k in keys]
    t = perf_counter()
    with generation(directory):
        dense_build.build(texts, meta, texts, precomputed=np.vstack(blocks))
        dense_s = perf_counter() - t
        bm25.build_bm25_index(texts, meta)
    report = dict(
        directory=str(directory),
        signature=ident,
        documents=len(keys),
        reused_vectors=len(reusable),
        vector_preparation_s=seconds,
        index_s=perf_counter() - t,
        dense_s=dense_s,
        index_bytes=sum(f.stat().st_size for f in directory.rglob("*") if f.is_file()),
        peak_bytes=peak(),
    )
    save(target, report)
    save(
        REPORT / "index-fiqa.json",
        {k: v for k, v in report.items() if k != "directory"},
    )
    return report


if __name__ == "__main__":
    print(prepared(sys.argv[1], int(sys.argv[2]) if len(sys.argv) == 3 else None))
