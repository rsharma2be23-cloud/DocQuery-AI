"""Pair serial trials by held-out query and retain all attempts in latency deltas."""

from statistics import mean
import numpy as np
from evaluation.repro import save
from . import REPORT, read
from .metrics import paired


def main():
    arms = {arm: read(REPORT / f"serial-{arm}.json") for arm in ("b1", "cpu", "cuda")}
    assert len({run["signature"] for run in arms.values()}) == 1
    ids = [[r["id"] for r in run["passes"][0]] for run in arms.values()]
    assert all(keys == ids[0] for keys in ids)
    matrices = {
        arm: np.asarray([[r["ms"] for r in batch] for batch in run["passes"]])
        for arm, run in arms.items()
    }
    n = len(ids[0])
    indices = np.random.default_rng(43).integers(n, size=(2000, n))
    results = {}
    for before, after in (("b1", "cpu"), ("b1", "cuda"), ("cpu", "cuda")):
        a, b = matrices[before], matrices[after]
        bootstrap_a = np.percentile(a[:, indices], 95, axis=(0, 2))
        bootstrap_b = np.percentile(b[:, indices], 95, axis=(0, 2))
        results[f"{before}-{after}"] = {
            "p95_delta_ms": float(np.percentile(b, 95) - np.percentile(a, 95)),
            "p95_delta_ci95_ms": np.percentile(
                bootstrap_b - bootstrap_a, [2.5, 97.5]
            ).tolist(),
            "mean_paired_ms": paired(a.mean(0), b.mean(0)),
            "mean_ms": {before: mean(a.ravel()), after: mean(b.ravel())},
        }
    http = {k: read(REPORT / f"http-{k}-10000.json") for k in ("cpu", "cuda")}
    assert http["cpu"]["signature"] == http["cuda"]["signature"]
    assert http["cpu"]["selected_ids"] == http["cuda"]["selected_ids"]
    save(
        REPORT / "performance-comparison.json",
        {
            "serial_paired_all_attempts": results,
            "http_identical_matched_responses": {
                k: sum(
                    a == b and a is not None
                    for a, b in zip(
                        http["cpu"]["cases"][k]["orders"],
                        http["cuda"]["cases"][k]["orders"],
                        strict=True,
                    )
                )
                for k in http["cpu"]["cases"]
            },
            "bootstrap_unit": "Held-out query with both serial repetitions retained",
            "bootstrap_samples": 2000,
            "seed": 43,
        },
    )


if __name__ == "__main__":
    main()
