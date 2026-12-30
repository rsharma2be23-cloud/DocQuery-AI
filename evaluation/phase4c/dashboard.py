"""Generate standalone, script-free dashboard and vector charts from benchmark results."""

from html import escape
from pathlib import Path
from . import REPORT, read

DOCS = Path("docs")


def load(key):
    return read(REPORT / (key + ".json"))


def table(headers, rows):
    def cells(tag, values):
        return "".join(f"<{tag}>{escape(str(x))}</{tag}>" for x in values)

    return (
        '<div class="table"><table><thead><tr>'
        + cells("th", headers)
        + "</tr></thead><tbody>"
        + "".join("<tr>" + cells("td", row) + "</tr>" for row in rows)
        + "</tbody></table></div>"
    )


def bars(name, title, subtitle, records, xmax, fmt):
    width = 960
    height = 132 + 52 * len(records)
    svg = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}" role="img" aria-labelledby="title description">',
        f'<title id="title">{escape(title)}</title><desc id="description">{escape(subtitle)}</desc>',
        f'<rect width="{width}" height="{height}" fill="#f8fafc"/>',
        '<g fill="#0f172a" font-family="Segoe UI, system-ui, sans-serif">',
        f'<text x="30" y="37" font-size="24" font-weight="700">{escape(title)}</text>',
        f'<text x="30" y="64" font-size="15" fill="#334155">{escape(subtitle)}</text>',
    ]
    for i in range(6):
        x = 296 + 520 * i / 5
        svg.append(f'<path d="M{x} 90V{height - 44}" stroke="#cbd5e1"/>')
        svg.append(
            f'<text x="{x}" y="{height - 24}" font-size="14" text-anchor="middle">{escape(fmt(xmax * i / 5))}</text>'
        )
    for i, (label, value, color) in enumerate(records):
        y = 107 + 52 * i
        svg.append(f'<text x="30" y="{y + 11}" font-size="16">{escape(label)}</text>')
        svg.append(
            f'<rect x="296" y="{y - 8}" width="{520 * value / xmax:.2f}" height="24" rx="3" fill="{color}"/>'
        )
        svg.append(
            f'<text x="922" y="{y + 11}" font-size="16" text-anchor="end" font-weight="600">{escape(fmt(value))}</text>'
        )
    svg.append("</g></svg>")
    (DOCS / name).write_text("\n".join(svg) + "\n", encoding="utf8")


def scatter(records):
    # Same 16-query cohort for both accuracy and speed.
    from math import log10, ceil, floor

    items = [(label, lat, quality, color) for label, lat, quality, color in records]
    lo = floor(log10(min(a[1] for a in items)))
    hi = ceil(log10(max(a[1] for a in items)))
    ymin = 0
    ymax = 1

    def point(lat, quality):
        return 104 + 680 * (log10(lat) - lo) / max(hi - lo, 1), 310 - 210 * (
            quality - ymin
        ) / (ymax - ymin)

    lines = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="960" height="392" viewBox="0 0 960 392" role="img" aria-labelledby="title desc">',
        '<title id="title">Matched accuracy and latency on SciFact</title>',
        '<desc id="desc">16 hashed held-out queries. The horizontal axis uses logarithmic milliseconds.</desc>',
        '<rect width="960" height="392" fill="#f8fafc"/>',
        '<g font-family="Segoe UI, system-ui, sans-serif" fill="#0f172a"><text x="24" y="38" font-weight="700" font-size="24">Matched accuracy and latency on SciFact</text>',
        '<text x="24" y="64" font-size="15">16 held-out queries · mean nDCG@10 against warm p95 · lower latency is better</text>',
    ]
    for i in range(6):
        score = i / 5
        _, y = point(10**lo, score)
        lines.append(
            f'<path d="M104 {y}H784" stroke="#cbd5e1"/><text x="45" y="{y + 5}" font-size="14">{score:.1f}</text>'
        )
    for i in range(lo, hi + 1):
        x, _ = point(10**i, 0)
        lines.append(
            f'<path d="M{x} 100V310" stroke="#cbd5e1"/><text x="{x}" y="335" font-size="14" text-anchor="middle">{10**i:,} ms</text>'
        )
    for i, (name, lat, score, color) in enumerate(items):
        x, y = point(lat, score)
        lines.append(
            f'<circle cx="{x:.2f}" cy="{y:.2f}" r="8" fill="{color}"><title>{escape(name)} · {lat:.1f} ms · {score:.3f}</title></circle>'
        )
        lines.append(
            f'<circle cx="{120 + 252 * i}" cy="369" r="5" fill="{color}"/><text x="{131 + 252 * i}" y="374" font-size="14">{escape(name)} · {lat:.1f} ms · {score:.3f}</text>'
        )
    (DOCS / "phase4c-tradeoff.svg").write_text(
        "\n".join(lines + ["</g></svg>"]) + "\n", encoding="utf8"
    )


def main():
    retrieval = load("retrieval")
    qa = load("qa")
    cpu = load("http-cpu-10000")
    gpu = load("http-cuda-10000")
    colors = {"b1": "#64748b", "cpu": "#075985", "cuda": "#0f766e"}
    profiles = {"b1": "Original B1", "cpu": "Production CPU", "cuda": "Optional CUDA"}
    domain_names = {"scifact": "SciFact", "nfcorpus": "NFCorpus", "fiqa": "FiQA"}
    bar_data = []
    retrieval_rows = []
    for domain, name in domain_names.items():
        for arm in ("cpu", "cuda"):
            results = retrieval["domains"][domain][arm]
            m = results["metrics"]["final"]
            bar_data.append((f"{name} · {profiles[arm]}", m["ndcg@10"], colors[arm]))
            retrieval_rows.append(
                (
                    name,
                    profiles[arm],
                    results["n"],
                    f"{m['recall@5']:.3f}",
                    f"{m['ndcg@10']:.3f}",
                    f"{m['ap@20']:.3f}",
                    f"{m['candidate_recall']:.3f}",
                )
            )
    bars(
        "phase4c-retrieval.svg",
        "Independent retrieval quality",
        "Full BEIR test splits · graded nDCG@10 · higher is better",
        bar_data,
        1,
        lambda x: f"{x:.3f}",
    )
    data = []
    for arm, profile in profiles.items():
        d = load("serial-" + arm)
        rows = retrieval["domains"]["scifact"][arm]["rows"][:16]
        accuracy = sum(r["scores"]["ndcg@10"] for r in rows) / len(rows)
        data.append((profile, d["successful_ms"]["p95"], accuracy, colors[arm]))
    scatter(data)
    serving_rows = []
    for level in ("1", "2", "4", "8", "16", "hits"):
        for label, result in (("CPU", cpu), ("CUDA", gpu)):
            m = result["cases"][level]
            serving_rows.append(
                (
                    level,
                    label,
                    f"{m['ms']['p95']:.1f}",
                    f"{m['attempt_ms']['p95']:.1f}",
                    f"{m['qps']:.2f}",
                    m["status"].get("ok", 0),
                    m["rejected"],
                )
            )
    qa_rows = []
    for label, arm in qa["arms"].items():
        m = arm["overall"]
        qa_rows.append(
            (
                label,
                m["n"],
                f"{m['em']:.1%}",
                f"{m['token_f1']:.3f}",
                f"{m['coverage']:.1%}",
                f"{m['citation_recall']:.1%}",
                f"{m['abstain_f1']:.3f}",
            )
        )
    art = "../evaluation/reports/phase4c/"
    markup = """<!doctype html>
<html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>DocQuery-AI | Independent evaluation</title>
<style>
:root{color-scheme:light;font-family:system-ui,sans-serif;color:#0f172a;background:#f0f4f8}
body{margin:0}main{width:min(1080px,calc(100% - 2rem));margin:0 auto 4rem}
header{padding:3rem 0 1rem}h1{font-size:clamp(1.8rem,5vw,3rem);margin:.25rem 0}
h2{margin-top:0}section{background:#fff;border:1px solid #dbe4ed;padding:1.4rem;margin:1.25rem 0;border-radius:12px}
p{max-width:75ch;line-height:1.55}a{color:#075985}nav a{display:inline-block;margin:0 1rem .35rem 0}
img{display:block;width:100%;height:auto;margin:1.25rem 0}
.table{overflow-x:auto}table{border-collapse:collapse;width:100%;font-variant-numeric:tabular-nums}
th,td{border-bottom:1px solid #dbe4ed;padding:.65rem;text-align:left;white-space:nowrap}
th{background:#f0f6fa}
</style><main><header><p>DOCQUERY-AI · PHASE 4C</p><h1>Independent evaluation</h1>
<nav aria-label="Report sections"><a href="#retrieval">Retrieval</a><a href="#serving">Serving</a><a href="#qa">Answer quality</a><a href="PHASE_4C_EVALUATION_REPORT.md">Technical report</a></nav></header>"""
    markup += '<section id="retrieval"><h2>Held-out retrieval</h2><img src="phase4c-retrieval.svg" alt="Graded ranking quality by domain and profile">'
    markup += table(
        (
            "Domain",
            "Profile",
            "Queries",
            "Recall@5",
            "nDCG@10",
            "MAP@20",
            "Candidate recall",
        ),
        retrieval_rows,
    )
    markup += '<img src="phase4c-tradeoff.svg" alt="Matched SciFact accuracy and retrieval latency by profile">'
    markup += f'<p><a href="{art}retrieval.json">Retrieval data and paired intervals</a></p></section>'
    markup += '<section id="serving"><h2>Authenticated loopback HTTP</h2><p>10,000 passages · four workers · four waiting slots. Goodput counts completed successful responses.</p>'
    markup += table(
        (
            "Clients",
            "Profile",
            "Success p95 ms",
            "All p95 ms",
            "Goodput /s",
            "Succeeded",
            "Rejected",
        ),
        serving_rows,
    )
    markup += f'<p><a href="{art}http-cpu-10000.json">CPU workload</a> · <a href="{art}http-cuda-10000.json">CUDA workload</a></p></section>'
    markup += '<section id="qa"><h2>Public annotated questions</h2><p>Oracle generation uses annotated context. Source attribution and exactness are proxies. Human entailment review was unavailable.</p>'
    markup += table(
        (
            "Workflow",
            "Cases",
            "Exact match",
            "Token F1",
            "Coverage",
            "Citation recall",
            "Abstain F1",
        ),
        qa_rows,
    )
    markup += f'<p><a href="{art}qa.json">Question metrics and generation diagnostics</a></p></section></main></html>'
    (DOCS / "phase4c-dashboard.html").write_text(markup + "\n", encoding="utf8")


if __name__ == "__main__":
    main()
