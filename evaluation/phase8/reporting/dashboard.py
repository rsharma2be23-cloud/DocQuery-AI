"""Regenerate display tables and resource frontiers from public receipts."""

from pathlib import Path
from xml.sax.saxutils import escape
from .. import read, report, OUT, OLD, TEST, DEV
from .results import METRICS

DOC = Path("docs")
LABELS = {
    "balanced": "Balanced",
    "replay": "Replay",
    "maximum": "Maximum",
    "hybrid": "Hybrid",
    "challenger": "Depth 32",
}
FRESH = read(OUT / "confirmation.json")
QA = read(OUT / "I-qa.json")
HIST = read(OUT / "historical.json")


def svg(name, title, caption, points, unit, metric):
    # Axes use cost to minimize, score to maximize.
    pts = sorted(points, key=lambda r: (r[1], -r[2]))
    front = []
    for row in pts:
        if not front or row[2] > front[-1][2]:
            front.append(row)
    x0, x1 = min(r[1] for r in pts), max(r[1] for r in pts)
    y0, y1 = min(r[2] for r in pts), max(r[2] for r in pts)
    dx = max(0.01, x1 - x0)
    dy = max(0.001, y1 - y0)
    x0 -= dx * 0.08
    y0 -= dy * 0.1
    dx *= 1.16
    dy *= 1.2
    X = lambda v: 100 + 650 * (v - x0) / dx
    Y = lambda v: 362 - 225 * (v - y0) / dy
    out = [
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1100 450" font-family="Segoe UI, sans-serif" fill="#152b43">',
        '<rect width="1100" height="450" rx="12" fill="#f8fafc"/>',
    ]

    def text(x, y, s, sz=16, weight=400, anchor="start", color="#152b43"):
        out.append(
            f'<text x="{x}" y="{y}" font-size="{sz}" font-weight="{weight}" text-anchor="{anchor}" fill="{color}">{escape(s)}</text>'
        )

    text(40, 46, title, 27, 700)
    text(40, 79, caption, 17)
    text(100, 117, metric, 16, 600)
    for j in range(5):
        u = x0 + dx * j / 4
        v = y0 + dy * j / 4
        out.append(f'<path d="M100 {Y(v)}H750 M{X(u)} 137V362" stroke="#d5dfe8"/>')
        text(88, Y(v) + 5, f"{v:.3f}", 15, 400, "end")
        text(X(u), 389, f"{u:.1f}", 15, 400, "middle")
    text(425, 425, unit, 16, 600, "middle")
    coords = " ".join(f"{X(x)},{Y(y)}" for l, x, y in front)
    out.append(
        f'<polyline points="{coords}" fill="none" stroke="#00776d" stroke-width="3"/>'
    )
    text(797, 117, "Observed frontier", 16, 600, color="#00776d")
    for i, (label, x, y) in enumerate(pts):
        color = "#00776d" if (label, x, y) in front else "#93512b"
        out.append(
            f'<circle cx="{X(x)}" cy="{Y(y)}" r="7" fill="{color}" stroke="white" stroke-width="1.5"><title>{escape(label)}</title></circle>'
        )
        text(800, 155 + i * 45, f"{label}    {x:.1f}  /  {y:.4f}", 16, 600, color=color)
    out.append("</svg>")
    (OUT / f"{name}.svg").write_text("\n".join(out) + "\n", encoding="utf8")
    return dict(points=pts, frontier=front)


def charts():
    profiles = FRESH["pooled"]["profiles"]
    charts = {}
    for metric, n in [("ndcg@10", "ranking"), ("recall@10", "recall")]:
        pts = [
            (LABELS[a], v["ms"]["p95"], v["quality"][metric])
            for a, v in profiles.items()
        ]
        charts[n] = svg(
            n,
            "Retrieval quality and response time",
            "400 reserved queries · serial warm calls · all attempts successful · lower cost and higher quality preferred",
            pts,
            "Warm p95 (ms)",
            metric,
        )
    cuda = [
        (
            LABELS[a],
            max(
                read(OUT / f"I-{d}-{a}.json")["resources"]["peak_cuda_allocated"]
                for d in TEST
            )
            / 2**20,
            v["quality"]["ndcg@10"],
        )
        for a, v in profiles.items()
    ]
    charts["memory"] = svg(
        "memory",
        "Ranking and GPU allocation",
        "Peak Torch allocation across both domains includes loaded models and graph buffers.",
        cuda,
        "Peak allocated MiB",
        "nDCG@10",
    )
    b = read(OUT / "B.json")["arms"]
    pts = [
        (a, b[a]["index_bytes"] / 2**20, b[a]["raw"]["ndcg@10"])
        for a in ("full", "int8", "centroid256")
    ]
    charts["storage"] = svg(
        "storage",
        "Token index size and retrieval quality",
        "NFCorpus development · 64 queries · 3,633 documents · token and offset arrays only",
        pts,
        "Token index MiB",
        "nDCG@10",
    )
    curve = QA["curve"]
    pts = [
        (n, 100 * QA[n]["coverage"], 100 * (1 - QA[n]["far"]))
        for n in ("guard", "reader")
    ]
    charts["risk"] = dict(frozen=pts, descriptive=curve)
    # Sort by decreasing answerable coverage, retain improvements in specificity.
    frontier = []
    for p in sorted(curve, key=lambda p: (-p["coverage"], p["far"])):
        if not frontier or p["far"] < frontier[-1]["far"]:
            frontier.append(p)
    charts["risk"]["frontier"] = frontier
    out = [
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1000 430" font-family="Segoe UI, sans-serif" fill="#152b43"><rect width="1000" height="430" fill="#f8fafc" rx="12"/>',
        '<text x="36" y="45" font-size="27" font-weight="700">Passage verification at different coverage levels</text>',
        '<text x="36" y="79" font-size="17">600 reserved questions · 305 impossible · only the two solid points were primary operating policies</text>',
        '<text x="80" y="119">Correct rejection (%)</text>',
    ]
    for i in range(5):
        out.append(
            f'<path d="M80 {350 - 55 * i}H720 M{80 + 160 * i} 130V350" stroke="#d5dfe8"/><text x="42" y="{356 - 55 * i}">{25 * i}</text><text x="{70 + 160 * i}" y="376">{25 * i}</text>'
        )
    coords = " ".join(
        f"{80 + 640 * p['coverage']},{130 + 220 * p['far']}" for p in frontier
    )
    out.append(
        f'<polyline points="{coords}" stroke="#709da5" stroke-width="3" fill="none"/>'
    )
    for i, (label, x, y) in enumerate(pts):
        color = ["#93512b", "#00776d"][i]
        out.append(
            f'<circle cx="{80 + x * 6.4}" cy="{350 - y * 2.2}" r="8" fill="{color}"/><text x="752" y="{210 - i * 38}" font-weight="700" fill="{color}">{label}   {x:.1f} / {y:.1f}</text>'
        )
    out.append(
        '<text x="752" y="257">Line is descriptive</text><text x="305" y="410">Answerable coverage (%)</text></svg>'
    )
    (OUT / "risk.svg").write_text("\n".join(out) + "\n", encoding="utf8")
    report("frontiers", charts)


def tables():
    s = [
        "# Phase 8 results",
        "",
        "The deployable change is optional CUDA graph replay. Depth 32 failed the quality gate. The passage reader is an offline experiment. [Report](PHASE_8_OPTIMIZATION_REPORT.md) · [Handoff](PHASE_8_HANDOFF.md) · [Artifacts](../evaluation/reports/phase8/)",
        "",
        "## Comparable historical regression",
        "",
        "All 1,271 disclosed queries. The earliest complete matched baseline is the CPU reference. The older 48-query legacy run cannot populate this table. Gains compare the Phase 8 challenger with Phase 7 Maximum. [Archived results](../evaluation/reports/phase7/historical.json) · [Matched differences](../evaluation/reports/phase8/historical.json)",
        "",
        "| Metric | Original comparable baseline | Phase 4C CUDA | Phase 7 Maximum | Phase 8 challenger | Absolute gain | Relative gain | Benchmark context |",
        "|---|---:|---:|---:|---:|---:|---:|---|",
    ]
    old = read(OLD / "historical.json")
    for d in ("pooled", *DEV):
        p = old[d]["profiles"]
        for k in METRICS if d == "pooled" else ["ndcg@10"]:
            x = [p[a]["quality"][k] for a in ("cpu", "fast", "maximum")] + [
                HIST[d]["profiles"]["challenger"]["quality"][k]
            ]
            s.append(
                "| "
                + k
                + " | "
                + " | ".join(f"{v:.4f}" for v in x)
                + f" | {x[3] - x[2]:+.5f} | {x[3] / x[2] - 1:+.2%} | {d} |"
            )
    s += [
        "",
        "## Independent confirmation",
        "",
        "Each domain contributes 200 new queries. Recall and nDCG use the final list. Candidate recall uses the first 20 before reranking. QPS is serial. [All predictions and contrasts](../evaluation/reports/phase8/confirmation.json)",
        "",
        "| Collection | Profile | nDCG@1 | nDCG@10 | MRR@10 | R@10 | Candidate R@20 | p50 / p95 / p99 ms | QPS | Failed |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for d in ("pooled", *TEST):
        for a, name in LABELS.items():
            r = FRESH[d]["profiles"][a]
            s.append(
                f"| {d} | {name} | "
                + " | ".join(f"{r['quality'][k]:.4f}" for k in METRICS[:5])
                + " | "
                + " / ".join(f"{r['ms'][k]:.1f}" for k in ("p50", "p95", "p99"))
                + f" | {r['qps']:.1f} | {r['failures']} |"
            )
    s += [
        "",
        "### Paired nDCG@10 differences",
        "",
        "| Sample | Difference | Δ | Relative | 95% interval | W / T / L | Paired dz |",
        "|---|---|---:|---:|---|---|---:|",
    ]
    for d, res in [("history", HIST["pooled"]), ("fresh", FRESH["pooled"])]:
        for name, m in res["paired"].items():
            z = m["ndcg@10"]
            s.append(
                f"| {d} | {name} | {z['delta']:+.5f} | {z['relative']:+.2%} | [{z['ci95'][0]:+.5f}, {z['ci95'][1]:+.5f}] | {z['wins']} / {z['ties']} / {z['losses']} | {z['paired_dz']:.3f} |"
            )
    s += [
        "",
        "## Resource frontiers",
        "",
        "Green marks the observed nondominated points. Warm prepared search excludes PDF ingestion and HTTP. The storage panel is a separate development experiment. Full and compressed scans differ in representation precision. Centroid pruning also changes candidate selection. [Values](../evaluation/reports/phase8/frontiers.json)",
    ]
    for n in ("ranking", "recall", "memory", "storage", "risk"):
        s.extend(["", f"![{n} comparison](../evaluation/reports/phase8/{n}.svg)"])
    s += [
        "",
        "## Passage verification",
        "",
        "Reference matches and citation measures are proxies on a supplied paragraph. [Predictions, calibration and curves](../evaluation/reports/phase8/I-qa.json)",
        "",
        "| Metric | Guard | Reader |",
        "|---|---:|---:|",
    ]
    for k in (
        "false_accept",
        "far",
        "frr",
        "coverage",
        "abstention_f1",
        "correct_with_abstention",
        "reference_precision",
        "unsupported_proxy",
        "verbatim",
        "citation_precision",
        "citation_recall",
        "auroc",
        "auprc",
        "brier",
        "ece",
    ):
        s.append(f"| {k} | {QA['guard'][k]:.4f} | {QA['reader'][k]:.4f} |")
    (DOC / "PHASE_8_RESULTS.md").write_text("\n".join(s) + "\n", encoding="utf8")


if __name__ == "__main__":
    charts()
    tables()
