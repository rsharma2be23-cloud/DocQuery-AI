"""Confirm the tuning-quality selection on a separate NFCorpus dev workload."""

import argparse
import json
import os
from pathlib import Path

from backend.services.retrieval import hybrid_search_with_diagnostics
from backend.services.scope import generation
from backend.services.search_options import SearchOptions
from evaluation.benchmarks import workload
from evaluation.repro import digest

from . import REPORT, report
from .tune import evaluate, setup


def main(path):
    study = json.loads(path.read_text(encoding="utf8"))
    baseline = SearchOptions(**study["held_development"]["default"]["configuration"])
    chosen = SearchOptions(
        **study["held_development"]["maximum_quality"]["configuration"]
    )
    label = f"confirm-nfcorpus-{digest([study['workload'], study['selections']])[:12]}"
    if (REPORT / f"{label}.json").exists():
        return
    os.environ["RAG_CACHE"] = "off"
    ids, texts, rows, _ = workload(".phase1/nfcorpus.zip", "nfcorpus", "standard")
    directory, fingerprint = setup(ids, texts, rows)
    with generation(directory):
        hybrid_search_with_diagnostics(rows[0]["question"], k=10, options=baseline)
        control = evaluate(rows, baseline)
        candidate = evaluate(rows, chosen)
    changes = {
        key: candidate["quality"][key] - control["quality"][key]
        for key in ("recall@5", "ndcg@10", "mrr@10")
    }
    report(
        label,
        {
            "trial": study["selections"]["maximum_quality"],
            "source_report": path.name,
            "dataset": "NFCorpus dev",
            "workload": fingerprint,
            "documents": len(ids),
            "queries": len(rows),
            "baseline": control,
            "candidate": candidate,
            "quality_delta": changes,
            "promotion_gate": {
                "minimum_recall5_delta": -0.01,
                "minimum_ndcg10_delta": -0.01,
                "passed": changes["recall@5"] >= -0.01
                and changes["ndcg@10"] >= -0.01
                and candidate["perf"]["p95"] < control["perf"]["p95"],
            },
        },
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument("study", type=Path)
    main(parser.parse_args().study)
