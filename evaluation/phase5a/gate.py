"""Offline release contract. Development fixtures only."""

import argparse
from dataclasses import asdict
from pathlib import Path
from statistics import mean
from hashlib import file_digest
from unittest.mock import patch

from langchain_core.documents import Document
from backend.services import evidence, retrieval
from backend.services.search_options import SearchOptions
from backend.services.verification import check, sources
from evaluation.metrics import retrieval as metrics
from evaluation.repro import digest, save
from . import REPORT, read

CASES = [
    (
        "How many participants did Atlas enroll?",
        "The Atlas study enrolled 24 participants.",
        "The Ridge study enrolled 31 participants.",
    ),
    (
        "What dose did Coastal use?",
        "Coastal used 12 mg in May.",
        "Ridge used 32 mg in January.",
    ),
    (
        "What instrument measured canopy height?",
        "Canopy height was measured using lidar.",
        "Irradiance was measured using a pyranometer.",
    ),
    (
        "What did East report for annual output?",
        "East reported 56 units of annual output.",
        "West reported 43 units of annual output.",
    ),
]
BASELINE = {"mrr@10": 1.0, "recall@5": 1.0, "verified": 1.0, "unsafe_outputs": 0}
LIMITS = {"mrr@10": 0.95, "recall@5": 1.0, "verified": 1.0, "unsafe_outputs": 0}


def evaluate(challenger=False):
    scores = []
    verified = 0
    unsafe = 0
    for query, correct, distractor in CASES:
        docs = [
            Document(
                page_content=text,
                metadata=dict(
                    document_id=tag,
                    chunk_id=tag,
                    evidence_id=tag,
                    document_name=tag + ".pdf",
                    page_number=1,
                ),
            )
            for tag, text in (("gold", correct), ("negative", distractor))
        ]
        # Exercise fusion, diagnostics and evidence validation with fixed branch inputs.
        pool = docs[::-1] if challenger else docs
        with patch.object(
            retrieval, "dispatch", return_value=(pool, [], {"mode": "fixture"})
        ):
            ranked, _ = retrieval.hybrid_search_with_diagnostics(
                query, k=2, rerank=False, options=SearchOptions()
            )
        ids = [d.metadata["document_id"] for d in ranked]
        scores.append(metrics(ids, ["gold"]))
        source = ranked[0]
        m = source.metadata
        claim = evidence.Claim(
            m["evidence_id"], m["document_id"], m["document_name"], 1, correct
        )
        verdict = check(
            claim, sources(ranked, {"gold": "gold.pdf", "negative": "negative.pdf"})
        )
        verified += verdict == "verbatim"
        unsafe += verdict == "verbatim" and m["document_id"] != "gold"
    return {k: mean(s[k] for s in scores) for k in ("mrr@10", "recall@5")} | dict(
        verified=verified / len(CASES), unsafe_outputs=unsafe
    )


def rejected(result):
    return [
        metric
        for metric, limit in LIMITS.items()
        if (
            result[metric] > limit
            if metric == "unsafe_outputs"
            else result[metric] < limit
        )
    ]


def latency_gate(baseline_p95, candidate_p95):
    # Operational threshold for paired hardware/profile runs. CI only tests the arithmetic.
    return candidate_p95 <= baseline_p95 * 1.25 + 10


def compare_load(baseline, candidate):
    fields = (
        "engine",
        "fixture",
        "questions",
        "target_offered_per_second",
        "duration_target_s",
        "workspaces",
    )
    if not all(baseline[k] == candidate[k] for k in fields):
        raise ValueError("Use a matched hardware, fixture and load profile")
    old, new = baseline["steady"], candidate["steady"]
    if old["offered"] != new["offered"]:
        raise ValueError("Use the same number of scheduled requests")
    if new["offered"] - new["success"] > old["offered"] - old["success"]:
        return False
    if not old["successful_ms"] or not new["successful_ms"]:
        return False
    return latency_gate(old["successful_ms"]["p95"], new["successful_ms"]["p95"])


def fingerprint(path):
    with path.open("rb") as source:
        return file_digest(source, "sha256").hexdigest()


def run(track_run=False):
    champion = evaluate()
    challenger = evaluate(True)
    assert champion == BASELINE and not rejected(champion)
    assert set(rejected(challenger)) == {"mrr@10", "verified"}
    manifest = dict(
        dataset=digest(CASES),
        dataset_version="synthetic-development-v1",
        options=asdict(SearchOptions()),
        profiles={"cpu": "L2-int8", "gpu": "L4-cuda"},
        lock_sha256=fingerprint(Path("requirements-api.txt")),
        qa_policy_sha256=fingerprint(Path("backend/services/verification.py")),
    )
    root = Path(".phase1/phase2")
    manifest["local_onnx"] = {}
    for tier in ("L2", "L4"):
        folder = root / tier
        if (folder / "export.json").exists():
            expected = read(folder / "export.json")["files"]
            selected = (
                ("int8.onnx", "tokenizer.json") if tier == "L2" else ("tokenizer.json",)
            )
            hashes = {key: fingerprint(folder / key) for key in selected}
            assert all(value == expected[key] for key, value in hashes.items())
            manifest["local_onnx"][tier] = hashes
    manifest["optional_cuda_model"] = (
        "cross-encoder/ms-marco-MiniLM-L4-v2@777b2f369bc1c2f850df8bd367ed1654dba4497b"
    )
    result = dict(
        manifest=manifest,
        configuration_sha256=digest(manifest),
        limits=LIMITS,
        champion=champion,
        challenger=challenger,
        challenger_rejected=rejected(challenger),
        latency_demo=dict(
            baseline_ms=100,
            acceptable_ms=120,
            regressed_ms=150,
            pass_acceptable=latency_gate(100, 120),
            pass_regression=latency_gate(100, 150),
        ),
    )
    if track_run:
        from evaluation.experiments import track

        result["mlflow_run_ids"] = {
            name: track(values, digest(manifest), tags={"phase": "5A", "profile": name})
            for name, values in (("champion", champion), ("challenger", challenger))
        }
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--publish", action="store_true")
    parser.add_argument("--track", action="store_true")
    parser.add_argument(
        "--compare-load", nargs=2, type=Path, metavar=("BASELINE", "CANDIDATE")
    )
    args = parser.parse_args()
    if args.compare_load:
        accepted = compare_load(*(read(path) for path in args.compare_load))
        print("Matched load gate:", "passed" if accepted else "failed")
        raise SystemExit(0 if accepted else 1)
    data = run(args.track)
    if args.publish:
        save(REPORT / "regression-gate.json", data)
    print(data["champion"], data["challenger"], data["challenger_rejected"])
