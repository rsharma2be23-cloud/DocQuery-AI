"""Fresh process per run. Profiling wrappers never alter rank or model inputs."""

import hashlib
import json
import os
import platform
import random
import statistics
import subprocess
import sys
import tempfile
import time
from collections import defaultdict
from contextlib import contextmanager
from importlib.metadata import version
from pathlib import Path
from unittest.mock import patch
import psutil
from evaluation.datasets import beir
from evaluation.metrics import retrieval, aggregate
from evaluation.repro import digest, save

PROFILES = {"light": (128, 8, 2), "standard": (1000, 30, 3), "full": (5183, 100, 5)}
SEED = 412


def stats(xs):
    xs = sorted(xs)

    def percentile(q):
        i = (len(xs) - 1) * q
        return xs[int(i)] + (xs[min(int(i) + 1, len(xs) - 1)] - xs[int(i)]) * (
            i - int(i)
        )

    rng = random.Random(SEED)
    means = sorted(statistics.mean(rng.choices(xs, k=len(xs))) for _ in range(500))
    return dict(
        n=len(xs),
        mean=statistics.mean(xs),
        p50=percentile(0.5),
        p90=percentile(0.9),
        p95=percentile(0.95),
        p99=percentile(0.99),
        mean_ci95=[means[12], means[487]],
    )


class Timer:
    def __init__(self):
        self.samples = defaultdict(list)

    @contextmanager
    def stage(self, name):
        start = time.perf_counter_ns()
        try:
            yield
        finally:
            self.samples[name].append((time.perf_counter_ns() - start) / 1e6)

    def generate(self, invoke, *args, **kwargs):
        """Instrument a caller-supplied local generator. No provider configured here."""
        with self.stage("generation"):
            response = invoke(*args, **kwargs)
        usage = getattr(response, "usage_metadata", None) or {}
        return response, usage.get("total_tokens")

    def wrap(self, obj, attr, name, record=None):
        original = getattr(obj, attr)

        def call(*args, **kw):
            with self.stage(name):
                result = original(*args, **kw)
            if record is not None:
                record(result)
            return result

        return patch.object(obj, attr, call)


def workload(archive, name, profile):
    n, q, reps = PROFILES[profile]
    corpus, rows = beir(archive, name, "train" if name == "scifact" else "dev")
    rng = random.Random(SEED)
    rows = rng.sample(rows, q)
    selected = {d for r in rows for d in r["gold"]}
    ids = sorted(selected) + rng.sample(
        sorted(set(corpus) - selected), max(0, min(n, len(corpus)) - len(selected))
    )
    rng.shuffle(ids)
    return ids, [corpus[d] for d in ids], rows, reps


def run(args):
    import numpy as np

    root = Path(args.root).resolve()
    commit = subprocess.check_output(
        ["git", "-C", str(root), "rev-parse", "HEAD"], text=True
    ).strip()
    if args.variant in ("B0", "B1") and not commit.startswith("93fb2f1"):
        raise ValueError("Use original worktree")
    if "backend" in sys.modules:
        raise RuntimeError("Start a new process")
    sys.path.insert(0, str(root))
    from backend.services import (
        vector_store as vs,
        retrieval as r,
        bm25,
        generator,
        config,
    )
    from contextlib import ExitStack

    archive = Path(args.archive)
    ids, texts, rows, reps = workload(archive, args.dataset, args.profile)
    signature = dict(
        commit=commit,
        variant=args.variant,
        profile=args.profile,
        dataset=args.dataset,
        archive_sha256=hashlib.sha256(archive.read_bytes()).hexdigest(),
        seed=SEED,
        workload=digest([ids, rows]),
        documents=len(ids),
        queries=len(rows),
        repeats=reps,
        python=platform.python_version(),
        system=platform.system(),
        logical_cpu=os.cpu_count(),
        versions={
            p: version(p)
            for p in (
                "fastembed",
                "chromadb",
                "rank-bm25",
                "torch",
                "sentence-transformers",
                "psutil",
            )
        },
        embedding=config.EMBEDDING_MODEL_NAME,
        reranker=config.RERANKER_MODEL_NAME,
        threads=os.getenv("OMP_NUM_THREADS"),
    )
    if hasattr(r, "SearchOptions"):
        from dataclasses import asdict

        signature["search_options"] = asdict(r.SearchOptions.from_env())
        signature["encoder_option"] = os.getenv("RAG_ENCODER", "mini")
        signature["ranker_option"] = os.getenv("RAG_RANKER", "auto")
    output = Path(args.out)
    if output.exists():
        if json.loads(output.read_text())["manifest"] != signature:
            raise ValueError("Use a new output")
        print("Already complete")
        return
    folder = Path(tempfile.mkdtemp(dir=archive.resolve().parent))
    vs.DB_DIR = str(folder / "vectors")
    bm25.BM25_INDEX_DIR = str(folder / "lexical")
    for key in ("CORPUS_PATH", "CHUNKS_PATH", "METADATA_PATH", "MANIFEST_PATH"):
        setattr(
            bm25, key, str(Path(bm25.BM25_INDEX_DIR) / Path(getattr(bm25, key)).name)
        )
    metadata = [
        dict(chunk_id=d, document_id=d, document_name=d, page_number=1) for d in ids
    ]
    proc = psutil.Process()
    timer = Timer()
    vectors = []
    query_vectors = []
    with timer.stage("model_init"):
        model = vs.get_embedding_model()
    with ExitStack() as stack:

        def wrap(*a):
            stack.enter_context(timer.wrap(*a))

        wrap(type(model), "embed_documents", "embedding", vectors.extend)
        wrap(type(model), "embed_query", "query_embedding", query_vectors.append)
        with timer.stage("vector_build_inclusive"):
            store = vs.create_vector_db(texts, metadata)
            if store is None:
                raise RuntimeError("Vector build failed")
        if args.variant != "B0":
            with timer.stage("bm25_build"):
                bm25.build_bm25_index(texts, metadata)
        matrix = np.asarray(vectors, dtype=np.float32)
        if len(matrix) != len(ids):
            raise ValueError("Vector count mismatch")
        wrap(r, "search_vector_db", "dense_inclusive")
        wrap(r, "search_bm25", "sparse")
        wrap(r, "fuse" if hasattr(r, "fuse") else "rrf_merge", "fusion")
        wrap(r, "rerank_candidates", "rerank")
        wrap(generator, "_build_context", "context")
        wrap(generator, "_build_sources", "citations")
        cache = []
        wrap(bm25, "_load_index", "lexical_load", lambda x: cache.append(x[0]))

        def query(row):
            with timer.stage("end_to_end_no_generation"):
                with timer.stage("retrieval"):
                    if args.variant == "B0":
                        docs = r.search_vector_db(row["question"], k=5)
                        dense = [d.metadata["chunk_id"] for d in docs]
                        before = dense
                    else:
                        docs, info = r.hybrid_search_with_diagnostics(row["question"])
                        configured_rerank = (
                            signature.get("search_options", {}).get("candidates", 20)
                            > 0
                        )
                        if (configured_rerank and not info["reranker_used"]) or any(
                            k.endswith("_error") for k in info
                        ):
                            raise RuntimeError(
                                "Degraded pipeline "
                                + str([k for k in info if k.endswith("_error")])
                            )
                        dense = [m["chunk_id"] for m in info["dense_results"]]
                        before = [m["chunk_id"] for m in info["rrf_results"][:20]]
                generator._build_context(docs)
                generator._build_sources(docs)
            return [d.metadata["chunk_id"] for d in docs], dense, before

        query(rows[0])
        build = {
            k: sum(v)
            for k, v in timer.samples.items()
            if k in ("vector_build_inclusive", "model_init", "embedding", "bm25_build")
        }
        build["vector_index_residual"] = (
            build["vector_build_inclusive"] - build["embedding"]
        )
        cold = {k: sum(v) for k, v in timer.samples.items() if k not in build}
        query(rows[-1])
        timer.samples.clear()
        proc.cpu_percent()
        start = time.perf_counter()
        hits = []
        for _ in range(reps):
            for row in rows:
                hits.append((*query(row), query_vectors[-1] if query_vectors else None))
        duration = time.perf_counter() - start
        cpu = proc.cpu_percent()
    scores = []
    for row, (rank, dense, before, vec) in zip(rows, hits):
        exact = (
            [
                ids[i]
                for i in np.argsort(np.sum((matrix - np.asarray(vec)) ** 2, axis=1))[
                    : len(dense)
                ]
            ]
            if dense and vec is not None
            else []
        )
        result = retrieval(rank, row["gold"], candidates=before, before=before)
        if exact:
            result["ann_recall"] = len(set(dense) & set(exact)) / len(exact)
        scores.append(result)
    samples = timer.samples
    dense_overhead = [
        a - b
        for a, b in zip(
            samples.get("dense_inclusive", []), samples.get("query_embedding", [])
        )
    ]
    if dense_overhead:
        samples["dense_excluding_embedding"] = dense_overhead
    files = sum(p.stat().st_size for p in folder.rglob("*") if p.is_file())
    quality = aggregate(scores)
    # Default final depth is five, so deeper-cutoff metrics are censored.
    for key in list(quality):
        if key.endswith(("@10", "@20")):
            del quality[key]
    save(
        output,
        dict(
            manifest=signature,
            quality=quality,
            build_ms=build,
            cold_ms=cold,
            warm_ms={k: stats(v) for k, v in samples.items()},
            qps=len(hits) / duration,
            cpu_percent=cpu,
            peak_working_set_bytes=getattr(proc.memory_info(), "peak_wset", None),
            index_bytes=files,
            chunks_per_second=len(ids) * 1000 / build["vector_build_inclusive"],
            completed=len(hits),
            errors=len(rows) * reps - len(hits),
            timeouts=None,
            cache_hits=sum(a is b for a, b in zip(cache[1:], cache[2:]))
            if cache
            else None,
            generation_ms=None,
            tokens=None,
        ),
    )
    print(output)
