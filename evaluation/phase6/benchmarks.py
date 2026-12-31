"""Build the portfolio evidence ledger without reading any evaluation datasets."""

from functools import lru_cache
from hashlib import sha256
from html import escape
import json
from pathlib import Path
from subprocess import check_output

from evaluation.repro import save

ROOT = Path("evaluation/reports")
OUT = ROOT / "phase6"
HOST = "Windows, Ryzen 7 5800HS, 16 logical CPUs, RTX 3050 Laptop 4 GiB"


@lru_cache
def read(name):
    path = ROOT / name
    raw = path.read_bytes()
    revision = check_output(
        ["git", "log", "-1", "--format=%H", "--", str(path)], text=True
    ).strip()
    if not revision:
        raise ValueError(f"Untracked source {path}")
    return json.loads(raw), dict(
        path=path.as_posix(), sha256=sha256(raw).hexdigest(), commit=revision
    )


def value(name, *keys):
    data, _ = read(name)
    for key in keys:
        data = data[key]
    return data


def group(
    title, workload, configs, metric, sources, command, limits, rows, *, host=HOST
):
    baseline = rows[0][1]
    return dict(
        title=title,
        workload=workload,
        configurations=configs,
        metric=metric,
        sources=[read(name)[1] for name in sources],
        reproduction=command,
        limitations=limits,
        hardware=host,
        observations=[
            dict(
                profile=label,
                value=answer,
                baseline=baseline,
                absolute_delta=answer - baseline,
                relative_delta=None
                if baseline == 0
                else (answer - baseline) / baseline,
                n=n,
            )
            for label, answer, n in rows
        ],
    )


def comparisons():
    serial = [f"phase4c/serial-{p}.json" for p in ("b1", "cpu", "cuda")]
    qa = "phase4c/qa.json"
    ranking = "phase4c/retrieval.json"
    answer = "phase5b/answerability.json"
    loads = [f"phase5b/load-{p}.json" for p in ("default", "multi", "scoped")]
    http = [f"phase4c/http-{p}-10000.json" for p in ("cpu", "cuda")]
    scales = [f"phase4y/hnsw{n}.json" for n in (1000, 10000, 50000, 100000)]
    panels = []
    for p in ("p50", "p95", "p99"):
        panels.append(
            group(
                "Warm serial " + p,
                "Held-out SciFact, two repetitions of 16 IDs per profile",
                "Original B1 PyTorch L6, CPU L2 INT8, optional CUDA L4 FP16",
                "ms",
                serial,
                "python -m evaluation.phase4c.timing {b1,cpu,cuda}",
                "Application retrieval without HTTP. Warm phase; correct CPU/CUDA profiles required.",
                [
                    (label, value(f, "successful_ms", p), value(f, "successes"))
                    for label, f in zip(("Original hybrid", "CPU", "CUDA"), serial)
                ],
            )
        )
    for scope in ("quality_matched_48", "pooled"):
        groups = (
            ("b1", "cpu", "cuda") if scope.startswith("quality") else ("cpu", "cuda")
        )
        for metric in ("ndcg@10", "recall@5", "rr@10"):
            panels.append(
                group(
                    scope.replace("_", " ").capitalize() + " " + metric,
                    "Matched 16 queries per domain"
                    if len(groups) == 3
                    else "SciFact, NFCorpus and FiQA held-out pool",
                    "Original hybrid when present, CPU L2 INT8, optional CUDA L4 FP16",
                    metric,
                    [ranking],
                    "python -m evaluation.phase4c.rank PROFILE DOMAIN; python -m evaluation.phase4c.rank_report",
                    "Accuracy sample differs from the 16-query timing slice. Run the frozen protocol only for audit, never for tuning.",
                    [
                        (
                            p.upper(),
                            value(ranking, "aggregate", p, scope, metric),
                            48 if len(groups) == 3 else 1271,
                        )
                        for p in groups
                    ],
                )
            )
    for domain in ("scifact", "nfcorpus", "fiqa"):
        for metric in ("recall@5", "rr@10", "ndcg@10"):
            panels.append(
                group(
                    f"{domain} {metric}",
                    f"{domain} held-out ranking",
                    "RRF ablation, CPU L2 INT8, CUDA L4 FP16",
                    metric,
                    [ranking],
                    "python -m evaluation.phase4c.rank PROFILE DOMAIN; python -m evaluation.phase4c.rank_report",
                    "Fused row is the CPU candidate order before cross-encoder scoring.",
                    [
                        (
                            label,
                            value(
                                ranking, "domains", domain, p, "metrics", order, metric
                            ),
                            value(ranking, "domains", domain, p, "n"),
                        )
                        for label, p, order in (
                            ("CPU RRF", "cpu", "fused"),
                            ("CPU reranked", "cpu", "final"),
                            ("CUDA reranked", "cuda", "final"),
                        )
                    ],
                )
            )
    for source, profile in zip(http, ("CPU", "CUDA")):
        panels.append(
            group(
                profile + " exact-cache p95",
                "Same 10k passage fixture, four clients",
                profile,
                "ms",
                [source],
                "python -m evaluation.phase4c.serve",
                "Compare with uncached four-client case; repeated exact cache keys.",
                [
                    (
                        label,
                        value(source, "cases", k, "ms", "p95"),
                        value(source, "cases", k, "ms", "n"),
                    )
                    for label, k in (("Uncached", "4"), ("Cached", "hits"))
                ],
            )
        )
    for clients in ("1", "4", "8", "16"):
        for metric, unit in (
            ("qps", "successful requests/s"),
            ("rejected", "HTTP 429"),
            ("peak_bytes", "process memory bytes"),
        ):
            panels.append(
                group(
                    f"HTTP {clients} clients {metric}",
                    "10k passage fixture, 32 attempts per arm",
                    "CPU L2 INT8 vs optional CUDA L4 FP16",
                    unit,
                    http,
                    "python -m evaluation.phase4c.serve",
                    "Uncached. Goodput uses all attempted time. Peak process memory excludes CUDA allocator.",
                    [
                        (p, value(f, "cases", clients, metric), 32)
                        for p, f in zip(("CPU", "CUDA"), http)
                    ],
                )
            )
    for field, unit in (
        ("goodput", "successful requests/s"),
        ("success", "successful requests"),
        ("rejection", "HTTP 429"),
    ):
        panels.append(
            group(
                "Paced CUDA " + field,
                "Four 10k workspaces, 65 s at 6/s, fifth workspace updates and local decoder",
                "L4 FP16, equal admission limits; lexical cache off-profile, five slots, generation-scoped",
                unit,
                loads,
                "python -m evaluation.phase6.benchmarks; serving commands in Phase 5B handoff",
                "Fixed trial order, one run per profile; separate burst still rejects traffic.",
                [
                    (name, value(f, "steady", field), 390)
                    for name, f in zip(
                        ("Default residency", "Five slots", "Scoped invalidation"),
                        loads,
                    )
                ],
            )
        )
    for percentile in ("p50", "p95", "p99"):
        panels.append(
            group(
                f"Paced CUDA {percentile}",
                "Four held workspaces with 10k passages each; mixed ingest and decoding",
                "CUDA L4 FP16, baseline and optional cache profiles",
                "successful latency ms",
                loads,
                "python -m evaluation.phase5b.serving default; python -m evaluation.phase5b.serving scoped",
                "390 offered per arm; n reports successful requests. All rejections are included in separate panels.",
                [
                    (
                        p,
                        value(f, "steady", "successful_ms", percentile),
                        value(f, "steady", "success"),
                    )
                    for p, f in zip(
                        ("Default residency", "Five slots", "Scoped invalidation"),
                        loads,
                    )
                ],
            )
        )
    for field in (
        "false_accepts",
        "abstain_f1",
        "coverage",
        "unsupported_per_question",
        "answerable_span_recall",
        "citation_completeness",
    ):
        panels.append(
            group(
                "Public answerability " + field,
                "SQuAD 2.0 public-training article-disjoint test; supplied paragraph",
                "Prior extraction, default premise guard, trained GPU reader (experimental)",
                field,
                [answer],
                "python -m evaluation.phase5b.answerability",
                "Reference match and citation completeness are proxies; no semantic judge or retrieval stage.",
                [
                    (
                        arm,
                        value(answer, "arms", arm, field),
                        300
                        if field
                        in {
                            "false_accepts",
                            "coverage",
                            "answerable_span_recall",
                            "citation_completeness",
                        }
                        else 600,
                    )
                    for arm in ("baseline", "guard", "reader")
                ],
            )
        )
    for key in ("ann_ms", "overlap10"):
        panels.append(
            group(
                "Experimental FAISS " + key,
                "Cached vectors with synthetic scaling beyond 10k",
                "FAISS HNSW ANN; never promoted to production",
                "ms p95" if key == "ann_ms" else "exact overlap@10",
                scales,
                "python -m evaluation.phase4y.scale SIZE",
                "ANN only; low latency does not imply equivalent retrieval.",
                [
                    (
                        f"{value(f, 'n'):,} vectors",
                        value(f, key, "p95") if key == "ann_ms" else value(f, key),
                        value(f, "ann_ms", "n"),
                    )
                    for f in scales
                ],
            )
        )
    for field in ("citation_recall", "abstain_f1", "em"):
        arms = [
            value(qa, "arms", p, "overall")
            for p in ("generated", "fallback", "extraction")
        ]
        if field in arms[0]:
            panels.append(
                group(
                    "Local QA " + field,
                    "80 public judgments across SQuAD, HotpotQA and FinQA",
                    "Qwen 2.5 1.5B Q4, verified generation with fallback, deterministic extraction",
                    field,
                    [qa],
                    "python -m evaluation.phase4c.qa_report",
                    "Different workloads from Phase 5B. Short-answer matches and citation metrics use annotation proxies.",
                    [
                        (name, a[field], 80)
                        for name, a in zip(
                            ("Generated", "Fallback-assisted", "Extraction"), arms
                        )
                    ],
                )
            )
    return panels


SNAPSHOTS = {
    "phase1_reference": ("baseline.json", "scifact"),
    "phase2_ranker": ("phase2/rank-L2-int8-4-2.json", None),
    "phase3_structured_arithmetic": ("phase3/finqa-tables.json", None),
    "phase4x_tradeoff": ("phase4x/frontiers.json", None),
    "phase4c_timing": (
        "phase4c/performance-comparison.json",
        "serial_paired_all_attempts",
    ),
    "phase4c_cuda_memory": (
        "phase4c/http-cuda-10000.json",
        "torch_peak_reserved_bytes",
    ),
    "phase4c_golden_provenance": ("phase4c/leakage.json", "project_fixture"),
    "phase4y_precision_parity": ("phase4y/gpu.json", None),
    "phase4c_indexing": ("phase4c/index-fiqa.json", None),
    "phase5a_gate": ("phase5a/regression-gate.json", None),
    "phase5b_docker": ("phase5b/real-model.json", None),
    "phase5b_robustness": ("phase5b/challenge.json", None),
    "phase5b_recovery": ("phase5b/recovery.json", None),
    "phase5b_audit": ("phase5b/audit.json", None),
}


def dashboard(panels):
    body = []
    # Each chart has its own linear scale and unit, with full values in the table.
    picks = {
        "Warm serial p95",
        "Paced CUDA goodput",
        "Paced CUDA rejection",
        "Experimental FAISS ann_ms",
        "Experimental FAISS overlap10",
        "Public answerability false_accepts",
        "Public answerability abstain_f1",
    }
    for block in panels:
        title = escape(block["title"])
        body.append(f"<section><h2>{title}</h2><p>{escape(block['workload'])}</p>")
        rows = block["observations"]
        high = max(r["value"] for r in rows) or 1
        body.append(
            f"<table><caption>{escape(block['metric'])}</caption><thead><tr><th>Profile</th><th>Value</th><th>n</th></tr></thead><tbody>"
        )
        for row in rows:
            raw = row["value"]
            bar = (
                f'<meter value="{raw}" min="0" max="{high}">{raw}</meter> '
                if title in picks
                else ""
            )
            body.append(
                f'<tr><th scope="row">{escape(row["profile"])}</th><td>{bar}{raw:.4g}</td><td>{row["n"]}</td></tr>'
            )
        body.append("</tbody></table>")
        body.append(f"<p>{escape(block['limitations'])}</p><p>")
        for source in block["sources"]:
            path = source["path"]
            body.append(
                f'<a href="../{escape(path)}">{escape(path.split("/")[-1])}</a> '
            )
        body.append("</p></section>")
    return (
        """<!doctype html><html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>DocQuery-AI benchmarks</title>
<style>
body{font:1rem/1.55 system-ui,sans-serif;color:#142235;background:#f5f7fa;margin:0}
main{max-width:66rem;margin:auto;padding:1.5rem}h1,h2{line-height:1.18}
section{border-top:1px solid #c2cbd6;padding:.5rem 0}a{color:#174c87}
table{border-collapse:collapse;width:100%;max-width:44rem;text-align:left}
td,th{padding:.35rem .65rem;border-bottom:1px solid #ccd6e1}
caption{text-align:left;font-weight:600}meter{width:clamp(2rem,24vw,12rem)}
a:focus-visible{outline:2px solid #174c87;outline-offset:3px}
</style><main><h1>DocQuery-AI benchmarks</h1>
<p>Archived measurements grouped by workload. Optional CUDA and experimental models are labelled. Sample sizes describe each plotted measurement.</p>
<p><a href="PHASE_5B_RELIABILITY_REPORT.md">Reliability report</a> · <a href="../evaluation/reports/phase6/consolidated.json">Data and provenance</a></p>
<p><a href="phase4c-tradeoff.svg">Held-out accuracy and latency</a> · <a href="../evaluation/reports/phase2/pareto-8c455535bd2d-12.svg">Development Pareto frontier</a> · <a href="phase4y-candidates.svg">Candidate ablation</a></p>"""
        + "".join(body)
        + "</main></html>\n"
    )


def main():
    panels = comparisons()
    snapshots = {}
    for key, (name, selection) in SNAPSHOTS.items():
        data, source = read(name)
        snapshots[key] = dict(
            source=source, data=data if selection is None else data[selection]
        )
    save(
        OUT / "consolidated.json",
        dict(schema=1, comparisons=panels, snapshots=snapshots),
    )
    Path("docs/phase6-benchmarks.html").write_text(dashboard(panels), encoding="utf8")
    print(f"{len(panels)} comparable panels and {len(snapshots)} contextual snapshots")


if __name__ == "__main__":
    main()
