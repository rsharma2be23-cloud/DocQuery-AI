"""Service-independent stage probes. Closed-loop clients, bounded dynamic batches."""

import importlib.util
import json
import queue
import threading
from concurrent.futures import ThreadPoolExecutor
from time import perf_counter
import torch
import numpy as np
from evaluation.phase2 import peak
from evaluation.phase7.rankers import ranker
from evaluation.phase7.dense import Dense, index
from evaluation.phase4x.branches import lexical
from backend.services.quality_ranking import first_stage, order, rerank
from . import ROOT, report, latency, summary
from .protocol import dev
from .replay import Replay


def load(replay, x, queries, n):
    jobs = queue.Queue(maxsize=8)

    def worker():
        while True:
            first = jobs.get()
            if first is None:
                break
            batch = [first]
            until = perf_counter() + (0.0015 if n > 1 else 0)
            while len(batch) < min(n, 8):
                try:
                    batch.append(jobs.get(timeout=max(0, until - perf_counter())))
                except queue.Empty:
                    break
            start = perf_counter()
            try:
                vs, _ = replay.batch([b[0] for b in batch])
                for v, b in zip(vs, batch):
                    b[3].extend(
                        [order(x @ v, 20).tolist(), 1000 * (start - b[1]), len(batch)]
                    )
            finally:
                for b in batch:
                    b[2].set()

    thread = threading.Thread(target=worker, daemon=True)
    thread.start()

    def task(q):
        event = threading.Event()
        result = []
        t = perf_counter()
        try:
            jobs.put_nowait((q, t, event, result))
        except queue.Full:
            return None
        if not event.wait(20) or not result:
            return None
        return [1000 * (perf_counter() - t), result[1], result[2]]

    with ThreadPoolExecutor(n) as pool:
        list(pool.map(task, queries[:8]))
        t = perf_counter()
        results = list(pool.map(task, queries))
        s = perf_counter() - t
    jobs.put(None)
    thread.join()
    ok = [r for r in results if r]
    return dict(
        attempts=len(results),
        failed=len(results) - len(ok),
        qps=len(ok) / s,
        queue_ms=latency([x[1] for x in ok]),
        elapsed_ms=latency([x[0] for x in ok]),
        avg_batch=float(np.mean([x[2] for x in ok])),
    )


def large(model):
    docs, rows = dev("fiqa")
    x, _ = index(model, list(docs.values()))
    q = np.load(ROOT / "fiqa-granite.npz")["q"]
    truth = np.argsort(-(q @ x.T), axis=1)[:, :10]
    results = {}
    for kind in ["float", "half", "int8", "coarse"]:
        a = torch.tensor(x, device="cuda")
        if kind == "half":
            a = a.half()
        elif kind == "int8":
            a = (a * 512).round().clamp(-127, 127).to(torch.int8)
        elif kind == "coarse":
            short = a[:, :128].contiguous()

        def search(row, a=a):
            v = torch.from_numpy(row).cuda()
            if kind == "coarse":
                ids = (short @ v[:128]).topk(512).indices
                return ids[(a[ids] @ v).topk(10).indices].cpu().numpy()
            return (
                (
                    (a.float() if kind == "int8" else a)
                    @ v.to(torch.float16 if kind == "half" else torch.float32)
                )
                .topk(10)
                .indices.cpu()
                .numpy()
            )

        search(q[0])
        overlap = []
        times = []
        for v, ids in zip(q, truth):
            t = perf_counter()
            found = search(v)
            times.append(1000 * (perf_counter() - t))
            overlap.append(len(set(ids) & set(found)) / 10)
        results[kind] = dict(
            ms=latency(times),
            overlap=float(np.mean(overlap)),
            bytes=a.nbytes + (short.nbytes if kind == "coarse" else 0),
        )
        del a
    return results


def run():
    import onnxruntime

    docs, rows = dev("nfcorpus")
    texts = list(docs.values())
    queries = [r["question"] for r in rows]
    model = Dense("granite")
    x, _ = index(model, texts)
    replay = Replay(model)
    lex = lexical(texts, "tuned")
    rank = ranker("L4-cuda")
    gpu = torch.from_numpy(x).cuda()
    for n in (1, 4, 8):
        for length in [5, 50, 160]:
            replay.batch(["hello " * length] * n)
    rank.predict([("query", "warm up")])
    times = []
    vectors = []
    for q in queries:
        values, m = replay.batch([q])
        v = values[0]
        vectors.append(v)
        t = perf_counter()
        vgpu = torch.from_numpy(v).cuda()
        torch.cuda.synchronize()
        t1 = perf_counter()
        score = gpu @ vgpu
        torch.cuda.synchronize()
        t2 = perf_counter()
        score.topk(20).indices.cpu()
        t3 = perf_counter()
        raw = first_stage(x, v, lex(q), 0.35, True)
        ids = order(raw, 50)
        t4 = perf_counter()
        p = rank.predict([(q, texts[i]) for i in ids])
        order50 = ids[rerank(raw[ids], np.asarray(p), 0.15)]
        t5 = perf_counter()
        json.dumps(order50[:20].tolist())
        times.append(
            dict(
                **m,
                transfer=1000 * (t1 - t),
                dot=1000 * (t2 - t1),
                select_d2h=1000 * (t3 - t2),
                fusion_cpu=1000 * (t4 - t3),
                rank=1000 * (t5 - t4),
                serialize=1000 * (perf_counter() - t5),
            )
        )
    reference = np.load(ROOT / "nfcorpus-granite.npz")["q"]
    loads = {n: load(replay, x, queries * 2, n) for n in (1, 4, 8)}
    big = large(model)
    model.model.float()
    fp32 = np.stack([model.query(q) for q in queries])
    vals = {}
    for k, v in dict(
        fp32_query=fp32, eager=reference, replay=np.stack(vectors)
    ).items():
        vals[k] = dict(
            metrics=summary(v @ x.T, docs, rows),
            cos_min=float(np.min((v * fp32).sum(1))),
        )
    result = dict(
        stages={k: latency([m[k] for m in times]) for k in times[0]},
        load=loads,
        large=big,
        peak_process=peak(),
        peak_cuda=torch.cuda.max_memory_allocated(),
        parity=vals,
        ort=onnxruntime.get_available_providers(),
        packages={
            k: bool(importlib.util.find_spec(k))
            for k in ("faiss", "tensorrt", "triton")
        },
    )
    report("G", result)
    print(loads, big)


if __name__ == "__main__":
    run()
