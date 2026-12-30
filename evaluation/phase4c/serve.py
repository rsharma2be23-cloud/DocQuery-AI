"""Use the authenticated 4Y harness with a frozen held-out query stream."""

import os
from evaluation.phase4y import serve
from evaluation.repro import save
from . import ROOT, REPORT
from .data import load


def main():
    from . import key

    os.environ.update(
        DOCQUERY_REQUEST_WORKERS="4",
        DOCQUERY_REQUEST_QUEUE="4",
        DOCQUERY_REQUEST_SECONDS="15",
        DOCQUERY_RETRIEVAL_VIEW="on",
    )

    _, rows, _ = load("nfcorpus", corpus=False)
    # The existing harness selects 16 by hash using its own deterministic
    # selector. Restrict its input to the predeclared cohort.
    assert len(rows) >= 16 and rows == sorted(rows, key=lambda r: key(r["id"]))
    serve.partitions = lambda: {"external": rows[:16]}
    serve.ROOT = ROOT / "serve"
    serve.ROOT.mkdir(parents=True, exist_ok=True)

    def publish(label, result):
        assert all(case["status"] for case in result["cases"].values())
        for case in result["cases"].values():
            attempted = sum(case["status"].values())
            successes = case["status"].get("ok", 0)
            case["attempts"] = attempted
            case["rejected"] = case["status"].get("429", 0)
            case["other_failures"] = attempted - successes - case["rejected"]
            case["attempted_qps"] = (
                case["qps"] * attempted / successes if successes else None
            )
        result["queue"] = {"active": 4, "waiting": 4, "deadline_seconds": 15}
        result["selected_ids"] = [r["id"] for r in rows[:16]]
        if result["engine"] == "L4-cuda":
            import torch

            result["torch_peak_reserved_bytes"] = torch.cuda.max_memory_reserved()
        save(REPORT / (label + ".json"), result)

    serve.publish = publish
    serve.main(10000, {"L2-int8": "cpu", "L4-cuda": "cuda"}[os.environ["RAG_RANKER"]])


if __name__ == "__main__":
    main()
