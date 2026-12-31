"""Render comparable profile metrics from the immutable per-query receipts."""

from pathlib import Path
from . import read, OUT


def render(group):
    data = read(OUT / f"{group}.json")
    historical = group == "historical"
    runs = data["pooled"]["profiles"]
    arms = ["cpu", "fast", "balanced", "maximum"]
    rows = [
        "## "
        + ("Disclosed Phase 4C regression" if historical else "Public confirmation"),
        "",
        f"[Machine-readable summary](../evaluation/reports/phase7/{group}.json) · {runs['fast']['n']:,} paired queries",
        "",
        "|Metric|Comparable CPU baseline|Phase 4C CUDA|Phase 7 fast|Balanced|Maximum|Maximum vs fast|Context|",
        "|---|---:|---:|---:|---:|---:|---:|---|",
    ]
    for metric in (
        "ndcg@1",
        "ndcg@5",
        "ndcg@10",
        "ndcg@20",
        "rr@10",
        "ap@20",
        "precision@10",
        "recall@1",
        "recall@5",
        "recall@10",
        "recall@20",
        "candidate_recall",
        "hit@10",
    ):
        values = [runs[k]["quality"][metric] for k in arms]
        a, b, c, d = values
        old = f"{b:.4f}" if historical else "—"
        label = (
            metric.replace("ndcg", "nDCG")
            .replace("candidate_recall", "Candidate R@20")
            .replace("rr@", "MRR@")
            .replace("ap@", "MAP@")
            .replace("hit@", "Success@")
        )
        ctx = "4C cohorts" if historical else "2 × 100"
        rows.append(
            f"|{label}|{a:.4f}|{old}|{b:.4f}|{c:.4f}|{d:.4f}|{d / b - 1:+.1%}|{ctx}|"
        )
    rows.extend(
        [
            "",
            "|Domain|CPU|Fast|Balanced|Maximum|Paired gain vs fast [95% CI]|Holm p|",
            "|---|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for name, entry in data.items():
        if name in ("gate", "macro"):
            continue
        delta = entry["against_fast"]["maximum"]["ndcg@10"]
        low, high = delta["ci95"]
        row = "|".join(
            f"{entry['profiles'][k]['quality']['ndcg@10']:.4f}" for k in arms
        )
        rows.append(
            f"|{name}|{row}|{delta['delta']:+.4f} [{low:+.4f}, {high:+.4f}]|{delta['holm']:.4f}|"
        )
    values = "|".join(f"{data['macro'][k]['ndcg@10']:.4f}" for k in arms)
    rows.extend(
        [
            f"|Macro|{values}|—|—|",
            "",
            "|Arm|Calls|Errors|p50 ms|p95 ms|p99 ms|Serial successes/s|",
            "|---|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for name in arms:
        r = runs[name]
        t = r["latency_ms"]
        rows.append(
            f"|{name}|{r['n']}|{r['errors']}|{t['p50']:.1f}|{t['p95']:.1f}|{t['p99']:.1f}|{r['successful_serial_qps']:.2f}|"
        )
    rows.extend(["", f"![{group} quality and latency](phase7-{group}.svg)", ""])
    return rows


if __name__ == "__main__":
    lines = [
        "# Matched ranking comparisons",
        "",
        "The CPU baseline is the validated MiniLM L2 INT8 system. The pre-optimization legacy implementation has only 48 archived observations and cannot fill a 1,271-query column. The historical fast column reuses the same L4 evidence as Phase 4C CUDA. Public confirmation uses fresh L2 and L4 runs. Compare quality within each cohort. Relative changes use unrounded values.",
        "",
        "The domain tables show nDCG@10. Bootstrap intervals are paired by query. Holm correction covers the comparisons against fast within each table row, including the duplicate bare control on confirmation. Quality includes failures. Timing covers successful calls and goodput includes time spent on failures. These are serial, local search calls. Historical CPU and fast timing includes initial model and index effects and comes from a different run date.",
        "",
    ]
    for group in ("confirmation", "historical"):
        lines.extend(render(group))
    Path("docs/PHASE_7_RESULTS.md").write_text(
        "\n".join(lines).rstrip() + "\n", encoding="utf8"
    )
