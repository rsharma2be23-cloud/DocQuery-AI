"""Local Phase 8 experiments. No source texts or weights in public results."""

from pathlib import Path
import numpy as np
from evaluation.phase7 import key, digest, checksum, read, save, average, compact
from evaluation.phase4c.metrics import rank_metrics, coverage, latency

ROOT = Path(".phase1/8")
OUT = Path("evaluation/reports/phase8")
OLD = OUT.parent / "phase7"
DEV = ("scifact", "nfcorpus", "fiqa")
TEST = ("arguana", "scidocs")


def cache(path, **kwargs):
    path.parent.mkdir(exist_ok=True, parents=True)
    tmp = path.with_suffix(".tmp.npz")
    np.savez(tmp, **kwargs)
    tmp.replace(path)


def report(wave, data):
    save(OUT / (wave + ".json"), data)


def summary(scores, docs, rows, candidates=None):
    keys = np.array(list(docs))
    result = []
    for i, r in enumerate(rows):

        def top(s):
            return keys[np.argsort(-s[i], kind="stable")[:20]].tolist()

        order = top(scores)
        m = rank_metrics(order, r["grades"])
        m["candidate20"] = coverage(
            top(candidates) if candidates is not None else order, r["grades"]
        )
        result.append(m)
    return average(result)
