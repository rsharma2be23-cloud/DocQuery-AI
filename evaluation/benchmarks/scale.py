"""Synthetic lexical scaling. One fresh process per size for independent peaks."""

import random
import tempfile
import time
from pathlib import Path
import psutil
from evaluation.benchmarks import SEED, stats, Timer
from evaluation.repro import save


def scale(size, out):
    from backend.services import bm25
    from backend.services.scope import generation

    if Path(out).exists():
        raise FileExistsError(out)
    rng = random.Random(SEED)
    terms = [f"topic{i}" for i in range(1024)]
    chunks = [" ".join(rng.choices(terms, k=16)) for _ in range(size)]
    metadata = [{"document_id": str(i // 10), "chunk_id": str(i)} for i in range(size)]
    timer = Timer()
    process = psutil.Process()
    with tempfile.TemporaryDirectory() as path, generation(path):
        with timer.stage("build"):
            bm25.build_bm25_index(chunks, metadata)
        with timer.stage("cold"):
            bm25._load_index()
        bm25.search_bm25(terms[0], 15)
        cached = bm25._load_index()[0]
        hits = 0
        process.cpu_percent()
        start = time.perf_counter()
        for term in rng.sample(terms, 20):
            with timer.stage("warm"):
                bm25.search_bm25(term, 15)
            if bm25.failure.get():
                raise ValueError("Scoring failed")
            hits += int(cached is bm25._load_index()[0])
        seconds = time.perf_counter() - start
        del cached
        bm25._invalidate_cache()
        save(
            out,
            dict(
                chunks=size,
                seed=SEED,
                workload="synthetic BM25 16 tokens",
                cpu_percent=process.cpu_percent(),
                peak_working_set_bytes=getattr(
                    process.memory_info(), "peak_wset", None
                ),
                build_ms=timer.samples["build"][0],
                load_ms=timer.samples["cold"][0],
                chunks_per_second=size * 1000 / timer.samples["build"][0],
                cache_hit_rate=hits / 20,
                warm_ms=stats(timer.samples["warm"]),
                qps=20 / seconds,
                index_bytes=sum(p.stat().st_size for p in Path(path).rglob("*") if p.is_file()),
            ),
        )
