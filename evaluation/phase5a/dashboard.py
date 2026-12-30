"""Render an authenticated telemetry export to a standalone local dashboard."""

from html import escape
from pathlib import Path
import sys
from . import read


def table(columns, rows):
    header = "".join(f'<th scope="col">{escape(str(c))}</th>' for c in columns)
    body = "".join(
        "<tr>" + "".join(f"<td>{escape(str(v))}</td>" for v in row) + "</tr>"
        for row in rows
    )
    return f"<table><thead><tr>{header}</tr></thead><tbody>{body}</tbody></table>"


def render(data):
    responses = data["responses"]
    requests = sum(responses.values())
    errors = sum(v for k, v in responses.items() if int(k) >= 400)
    events = data["events"]
    hits = events.get("retrieval_cache_hit", 0)
    lookups = hits + events.get("retrieval_cache_miss", 0)

    def frac(n, d):
        return f"{n / d:.1%}" if d else "—"

    uptime = data["uptime_seconds"]
    overview = [
        ("Responses", requests),
        ("HTTP response rate", f"{requests / max(uptime, 1e-9):.2f}/s"),
        ("HTTP error ratio", frac(errors, requests)),
        ("Cache hit ratio", frac(hits, lookups)),
        ("Queue rejected", events.get("request_rejected", 0)),
        (
            "Queue occupancy",
            f"{data['executor']['inflight']}/{data['executor']['capacity']}",
        ),
        (
            "Abstention ratio",
            frac(
                events.get("answer_insufficient", 0),
                sum(
                    events.get(k, 0)
                    for k in (
                        "answer_answered",
                        "answer_insufficient",
                        "answer_degraded",
                    )
                ),
            ),
        ),
        ("Process RSS", f"{data['resources']['resident_bytes'] / 2**20:.1f} MiB"),
        (
            "CPU core equivalents since startup",
            f"{data['resources']['cpu_seconds'] / max(uptime, 1):.2f}",
        ),
        ("Citation failures", events.get("citation_rejected", 0)),
    ]

    def ms(value):
        return f"{value * 1000:.0f}" if value is not None else ">180,000"

    def distributions(kind):
        return table(
            (
                "Operation" if kind == "operations" else "Stage",
                "Samples",
                "p50 bound (ms)",
                "p95 bound (ms)",
                "p99 bound (ms)",
            ),
            [
                (k, v["count"], *[ms(v[f"p{x}_bound"]) for x in (50, 95, 99)])
                for k, v in sorted(data[kind].items())
            ],
        )

    ingredients = [
        "<h2>Service overview</h2>" + table(("Signal", "Value"), overview),
        "<h2>HTTP response headers</h2>" + distributions("operations"),
        "<h2>Stage latency</h2>" + distributions("stages"),
        "<h2>Last 24 recorded trace events</h2>"
        + table(
            ("Request ID", "Stage", "Offset ms", "Duration ms", "Items"),
            [
                (r["request_id"], r["stage"], r["offset_ms"], r["ms"], r["items"])
                for r in data["trace"][-24:]
            ],
        ),
    ]
    return (
        """<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>DocQuery-AI local operations</title><style>
body{background:#f3f7fa;color:#102335;font-family:system-ui,sans-serif;margin:0}main{max-width:1080px;margin:auto;padding:2rem 1.25rem}
section{background:white;border:1px solid #d4e0e8;padding:1rem 1.4rem;margin:1.2rem 0;border-radius:12px;overflow-x:auto}
table{border-collapse:collapse;width:100%;font-variant-numeric:tabular-nums}td,th{text-align:left;padding:.55rem;border-bottom:1px solid #c8d7e2}
th{background:#eaf4f7}p{max-width:70ch}</style><main><h1>DocQuery-AI local operations</h1>
<p>Process counters since startup. Percentiles show the upper bound of the containing histogram bucket. Streaming outcomes appear as separate stage events.</p>"""
        + "".join("<section>" + section + "</section>" for section in ingredients)
        + "</main></html>\n"
    )


if __name__ == "__main__":
    Path(sys.argv[2]).write_text(render(read(Path(sys.argv[1]))), encoding="utf8")
