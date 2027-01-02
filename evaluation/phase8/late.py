"""Exact segmented MaxSim, quantized corpus, centroid and dense gates."""

from time import perf_counter
import numpy as np
from evaluation.phase2 import peak
from evaluation.phase4y.late import pack
from backend.services.quality_ranking import order, scale
from . import ROOT, report, summary, latency, cache
from .tokens import blocks, encoder
from .protocol import dev


def sim(q, x, lens):
    starts = np.cumsum(np.r_[0, lens[:-1]])
    return np.maximum.reduceat(q @ x.T, starts, axis=1)


def run():
    docs, rows = dev("nfcorpus")
    model = encoder()
    chunks = list(blocks(model, list(docs.values())))
    x = np.vstack([a for a, _, _ in chunks])
    lens = np.concatenate([b for _, b, _ in chunks])
    build = sum(c for _, _, c in chunks)
    del chunks
    starts = np.r_[0, np.cumsum(lens)]
    t = perf_counter()
    small = pack(x)
    centroids = np.add.reduceat(x, starts[:-1], axis=0) / lens[:, None]
    centroids = (centroids / np.linalg.norm(centroids, axis=1, keepdims=True)).astype(
        "f"
    )
    pack_s = perf_counter() - t
    with np.load(ROOT / "nfcorpus-granite.npz") as z:
        dense = z["hybrid"]
    result = {}
    scores = {}
    for arm in ["full", "int8", "centroid256", "dense50", "weighted50"]:
        times = []
        vals = []
        mixes = []
        for r, v in zip(rows, dense):
            t = perf_counter()
            q = model.encode([r["question"]], marker=1)[0]
            if arm in ("full", "int8"):
                ids = np.arange(len(docs))
                mx = sim(q, x if arm == "full" else small.astype("f") / 127, lens)
            else:
                ids = (
                    order(centroids @ q.mean(0), 256)
                    if arm == "centroid256"
                    else order(v, 50)
                )
                selected = np.vstack([small[starts[i] : starts[i + 1]] for i in ids])
                mx = sim(q, selected.astype("f") / 127, lens[ids])
            weights = 1 / (0.05 + np.abs(mx.mean(1))) if arm == "weighted50" else None
            raw = np.full(len(v), -1e6)
            raw[ids] = np.average(mx, axis=0, weights=weights)
            mix = raw.copy()
            mix[ids] = 0.8 * scale(v[ids]) + 0.2 * scale(raw[ids])
            order(mix, 20)
            times.append((perf_counter() - t) * 1000)
            vals.append(raw)
            mixes.append(mix)
        scores[arm] = np.stack(vals)
        m = summary(scores[arm], docs, rows)
        blend = summary(
            np.stack(mixes), docs, rows, dense if "50" in arm else scores[arm]
        )
        result[arm] = dict(
            raw=m,
            residual=blend,
            ms=latency(times),
            qps=1000 / np.mean(times),
            index_bytes=int(
                (x if arm == "full" else small).nbytes
                + starts.nbytes
                + (centroids.nbytes if arm == "centroid256" else 0)
            ),
        )
        print(arm, m["ndcg@10"], blend["ndcg@10"], flush=True)
        cache(ROOT / "B.npz", **scores)
        report(
            "B",
            dict(
                arms=result,
                build_s=build,
                pack_centroid_s=pack_s,
                peak_process=peak(),
                gpu_bytes=0,
                docs=len(docs),
                tokens=len(x),
            ),
        )


if __name__ == "__main__":
    run()
