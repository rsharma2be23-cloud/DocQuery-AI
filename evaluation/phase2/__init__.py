"""Offline CPU experiments. All runs use development judgments."""

import time
from pathlib import Path
import psutil
from evaluation.benchmarks import stats, workload
from evaluation.repro import save

ROOT = Path(".phase1/phase2")
ROOT.mkdir(exist_ok=True, parents=True)
REPORT = Path("evaluation/reports/phase2")


def sample():
    return workload(".phase1/scifact.zip", "scifact", "light")[:3]


def timed(fn):
    start = time.perf_counter_ns()
    value = fn()
    return value, (time.perf_counter_ns() - start) / 1e6


def measure(fn, inputs):
    fn(inputs[0])
    samples = [timed(lambda: fn(x))[1] for x in inputs]
    s = stats(samples)
    return {k: round(s[k], 5) for k in ("mean", "p50", "p95", "p99")} | {
        "qps": 1000 / s["mean"],
        "n": len(inputs),
    }


def peak():
    info = psutil.Process().memory_info()
    return getattr(info, "peak_wset", info.rss)


def report(name, data):
    save(REPORT / (name + ".json"), data)
    print(name, data, flush=True)
