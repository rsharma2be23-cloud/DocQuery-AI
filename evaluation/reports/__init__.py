"""Consolidate sanitized summaries only. Never read document or query content."""

import csv
import json
from pathlib import Path
from evaluation.repro import save


def consolidate(source, destination):
    source = Path(source)
    destination = Path(destination)
    runs = {}
    rows = []
    for variant in ["B0", "B1", "B2"]:
        d = json.loads((source / f"scifact-{variant}.json").read_text())
        if d["manifest"]["variant"] != variant:
            raise ValueError("Variant mismatch")
        if runs and runs["B0"]["manifest"]["workload"] != d["manifest"]["workload"]:
            raise ValueError("Unpaired workloads")
        d["quality"] = {
            k: v for k, v in d["quality"].items() if not k.endswith(("@10", "@20"))
        }
        d["timeouts"] = None
        d["cache_hit_rate"] = (
            d["cache_hits"] / d["completed"] if d["cache_hits"] is not None else None
        )
        d["error_rate"] = d["errors"] / d["completed"]
        runs[variant] = d
        rows.append([variant, d["manifest"]["documents"], d["warm_ms"]["retrieval"], d])
    scales = []
    for size in (1000, 10000, 50000, 100000):
        d = json.loads((source / f"scale-{size}.json").read_text())
        if d["chunks"] != size:
            raise ValueError("Wrong scale")
        scales.append(d)
        rows.append(["synthetic_bm25", size, d["warm_ms"], d])
    save(destination / "baseline.json", dict(scifact=runs, synthetic=scales))
    with (destination / "baseline.csv").open("w", newline="", encoding="utf8") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(
            [
                "variant",
                "size",
                "n",
                "mean_ms",
                "median_ms",
                "p90_ms",
                "p95_ms",
                "p99_ms",
                "qps",
                "peak_bytes",
                "index_bytes",
                "recall5",
                "ndcg5",
            ]
        )
        for variant, n, s, d in rows:
            writer.writerow(
                [
                    variant,
                    n,
                    s["n"],
                    s["mean"],
                    s["p50"],
                    s["p90"],
                    s["p95"],
                    s["p99"],
                    d["qps"],
                    d["peak_working_set_bytes"],
                    d["index_bytes"],
                    d.get("quality", {}).get("recall@5"),
                    d.get("quality", {}).get("ndcg@5"),
                ]
            )
