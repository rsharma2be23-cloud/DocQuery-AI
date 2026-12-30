"""Run the frozen rankers and keep query-level checkpoints."""

import argparse
from contextlib import nullcontext
import os
from pathlib import Path
import subprocess
import sys
from time import perf_counter
from uuid import uuid4

from evaluation.repro import digest, save
from . import ROOT, read
from .data import ARCHIVES, load


def legacy(name, corpus):
    import torch

    torch.set_num_threads(2)
    original = Path(".phase1/original").resolve()
    assert (
        subprocess.check_output(
            ["git", "-C", str(original), "rev-parse", "HEAD"], text=True
        ).strip()
        == "93fb2f1d8ccb1c51b125a158ea3738015fbb94d9"
    )
    assert not subprocess.check_output(
        ["git", "-C", str(original), "diff", "HEAD", "--name-only"]
    )
    assert "backend" not in sys.modules
    sys.path.insert(0, str(original))
    from backend.services import config, bm25, vector_store, retrieval

    target = ROOT / "original" / name
    ready = target / "ready.json"
    signature = digest(list(corpus.items()))
    directory = (
        Path(read(ready)["directory"]) if ready.exists() else target / uuid4().hex
    )
    bm25.BM25_INDEX_DIR = str(directory / "lexical")
    vector_store.DB_DIR = str(directory / "dense")
    for attr in ("CORPUS_PATH", "CHUNKS_PATH", "METADATA_PATH", "MANIFEST_PATH"):
        setattr(
            bm25, attr, str(Path(bm25.BM25_INDEX_DIR) / Path(getattr(bm25, attr)).name)
        )
    if ready.exists():
        assert read(ready)["signature"] == signature
    else:
        build_started = perf_counter()
        ids = list(corpus)
        texts = list(corpus.values())
        meta = [dict(chunk_id=k, document_id=k) for k in ids]
        # The legacy and current MiniLM checkpoints use the same vector
        # space. Check a spread of raw legacy vectors before reusing.
        from langchain_chroma import Chroma
        import numpy as np

        previous = ROOT / name if name == "fiqa" else ROOT.parent / "phase3" / name
        current_ready = read(previous / "ready.json")
        filename = current_ready["signature"][:12]
        embedding = vector_store.get_embedding_model()
        collection = Chroma(
            collection_name=config.CHROMA_COLLECTION_NAME,
            persist_directory=vector_store.DB_DIR,
            embedding_function=embedding,
        )
        width = 256 if name == "fiqa" else 128
        for start in range(0, len(ids), width):
            if name == "fiqa":
                with np.load(
                    previous / f"{filename}-{start}.npz", allow_pickle=False
                ) as block:
                    vectors = block["x"]
            else:
                vectors = np.load(
                    previous / f"{filename}-{start}.npy", allow_pickle=False
                )
            count = len(vectors)
            if start % 4096 == 0:
                np.testing.assert_allclose(
                    embedding.embed_documents(texts[start : start + 2]),
                    vectors[:2],
                    rtol=0,
                    atol=2e-6,
                )
            collection._collection.add(
                ids=ids[start : start + count],
                documents=texts[start : start + count],
                metadatas=meta[start : start + count],
                embeddings=vectors,
            )
        dense_s = perf_counter() - build_started
        bm25.build_bm25_index(texts, meta)
        save(
            ready,
            dict(
                directory=str(directory),
                signature=signature,
                dense_s=dense_s,
                index_s=perf_counter() - build_started,
                reused_vectors=True,
            ),
        )
    return (
        retrieval.hybrid_search_with_diagnostics,
        nullcontext(),
        config.RERANKER_CANDIDATE_COUNT,
    )


def current(name, arm):
    from backend.services import config, retrieval, reranker
    from backend.services.scope import generation
    from backend.services.search_options import SearchOptions
    from .index import prepared

    options = SearchOptions.from_env()
    assert options == SearchOptions()
    assert os.environ["RAG_RANKER"] == {"cpu": "L2-int8", "cuda": "L4-cuda"}[arm]
    directory = prepared(name)["directory"]
    model = reranker._get_model()
    assert model.backend == os.environ["RAG_RANKER"] and model.limit == 512
    assert model.batch == (4 if arm == "cpu" else 20)
    return (
        retrieval.hybrid_search_with_diagnostics,
        generation(directory),
        config.RERANKER_CANDIDATE_COUNT,
    )


def run(arm, name):
    corpus, rows, _ = load(name, corpus=arm == "b1")
    assert os.environ["RAG_CACHE"] == "off"
    if arm == "b1":
        rows = rows[:16]
        retrieve, scope, budget = legacy(name, corpus)
    else:
        retrieve, scope, budget = current(name, arm)
    root = ROOT / "rank" / arm / name
    failures = 0
    with scope:
        for i, row in enumerate(rows):
            dest = root / (digest(row["id"]) + ".json")
            if dest.exists():
                failures += int(bool(read(dest)["error"]))
                continue
            start = perf_counter()
            docs, info = retrieve(row["question"], k=20)
            elapsed = (perf_counter() - start) * 1000
            errors = sorted(k for k in info if k.endswith("_error") and info[k])
            if not info.get("reranker_used"):
                errors.append("reranker_not_used")
            failures += int(bool(errors))

            def ids(key):
                return [str(r["chunk_id"]) for r in info[key]]

            save(
                dest,
                dict(
                    id=row["id"],
                    ms=elapsed,
                    error=errors,
                    final=[str(d.metadata["chunk_id"]) for d in docs],
                    dense=ids("dense_results"),
                    lexical=ids("bm25_results"),
                    fused=ids("rrf_results"),
                    candidates=ids("rrf_results")[:budget],
                ),
            )
            if (i + 1) % 64 == 0:
                print(arm, name, i + 1, "/", len(rows), flush=True)
    print(arm, name, len(rows), "degraded:", failures, flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("arm", choices=("cpu", "cuda", "b1"))
    cli.add_argument("domain", choices=ARCHIVES)
    args = cli.parse_args()
    run(args.arm, args.domain)
