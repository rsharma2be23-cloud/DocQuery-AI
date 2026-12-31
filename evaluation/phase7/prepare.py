"""Blind corpus preparation. No access to queries or judgments."""

import sys
import json
from zipfile import ZipFile
from time import perf_counter
from uuid import uuid4
import numpy as np
from . import ROOT, OUT, save, read, checksum, digest
from .data import TEST


def corpus(name):
    assert name in TEST
    with ZipFile(ROOT / (name + ".zip")) as z:
        with z.open(name + "/corpus.jsonl") as f:
            return {
                str(r["_id"]): (r.get("title", "") + "\n" + r["text"]).strip()
                for line in f
                if (r := json.loads(line))
            }


def build(name, arm):
    from evaluation.phase2 import peak

    docs = corpus(name)
    texts = list(docs.values())
    dest = OUT / f"index-{name}-{arm}.json"
    if dest.exists():
        assert read(dest)["signature"] == digest(list(docs.items()))
        return
    start = perf_counter()
    if arm == "fast":
        from backend.services import bm25, dense_build, vector_store
        from backend.services.scope import generation

        model = vector_store.get_embedding_model()
        assert model.key == "mini"
        blocks, s = [], 0
        for i in range(0, len(texts), 128):
            b = texts[i : i + 128]
            file = ROOT / (digest([model.revision, model.batch, b]) + ".npz")
            if not file.exists():
                t = perf_counter()
                v = np.asarray(model.embed_documents(b), dtype="f")
                tmp = file.with_suffix(".tmp.npz")
                np.savez(tmp, x=v, s=perf_counter() - t)
                tmp.replace(file)
            with np.load(file) as z:
                blocks.append(z["x"])
                s += float(z["s"])
        directory = ROOT / str(uuid4())
        meta = [dict(chunk_id=k, document_id=k) for k in docs]
        t = perf_counter()
        with generation(directory):
            dense_build.build(texts, meta, texts, precomputed=np.vstack(blocks))
            bm25.build_bm25_index(texts, meta)
        s += perf_counter() - t
        size = sum(p.stat().st_size for p in directory.rglob("*") if p.is_file())
        save(
            ROOT / f"{name}-ready.json",
            dict(path=str(directory), signature=digest(list(docs.items()))),
        )
        gpu = 0
    else:
        import torch
        from .dense import Dense, index

        model = Dense(arm)
        x, s = index(model, texts)
        size = x.nbytes
        gpu = torch.cuda.max_memory_allocated()
    result = dict(
        signature=digest(list(docs.items())),
        count=len(texts),
        archive=checksum(ROOT / (name + ".zip")),
        revision=model.revision,
        bytes=size,
        build_s=s,
        docs_s=len(docs) / s,
        peak_bytes=peak(),
        cuda_allocated=gpu,
        wall_s=perf_counter() - start,
    )
    save(dest, result)
    print(name, arm, result, flush=True)


if __name__ == "__main__":
    for name in sys.argv[2:]:
        build(name, sys.argv[1])
