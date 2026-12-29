"""Bounded development experiments. No final evaluation entry point."""

from pathlib import Path

import numpy as np
from evaluation.repro import save

ROOT = Path(".phase1/4x")
REPORT = Path("evaluation/reports/phase4x")


def stats(ms):
    return dict(
        n=len(ms),
        mean=float(np.mean(ms)),
        **{f"p{i}": float(np.percentile(ms, i)) for i in (50, 95, 99)},
    )


def publish(key, data):
    path = REPORT / (key + ".json")
    path.parent.mkdir(exist_ok=True, parents=True)
    if path.exists():
        raise FileExistsError("Use a new report name")
    save(path, data)
