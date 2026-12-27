"""Create a self-contained SVG from recorded Optuna objective values."""

import argparse
from html import escape
import json
from math import log10
from pathlib import Path


def render(data):
    points = [trial for trial in data["trials"] if trial["values"] is not None]
    frontier = {p["trial"] for p in data["frontier"]}
    selected = {}
    for label, trial in data["selections"].items():
        selected.setdefault(trial, []).append(label.replace("_", " "))
    width, height = 900, 520
    left, right, top, bottom = 90, 860, 68, 445
    latency = [log10(t["values"][3]) for t in points]
    lo, hi = min(latency) - 0.08, max(latency) + 0.08
    quality = [p["values"][1] for p in points]
    floor, ceiling = max(0, min(quality) - 0.025), min(1.01, max(quality) + 0.025)

    def xy(x, y):
        return (
            left + (log10(x) - lo) / (hi - lo) * (right - left),
            bottom - (y - floor) / (ceiling - floor) * (bottom - top),
        )

    lines = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}" role="img" aria-labelledby="title summary">',
        '<title id="title">Retrieval quality and latency in the Optuna tuning study</title>',
        '<desc id="summary">nDCG at 10 versus p95 retrieval milliseconds on a log scale. Teal points belong to the six-objective Pareto frontier. Hover over a point for detail.</desc>',
        '<rect width="900" height="520" fill="white"/>',
        '<g font-family="system-ui, sans-serif" fill="#172d3c">',
        '<text x="90" y="28" font-size="20" font-weight="700">Retrieval quality and latency</text>',
        '<text x="90" y="50" font-size="13" fill="#475b68">SciFact train tuning queries · teal indicates the six-objective Pareto frontier</text>',
    ]
    for tick in range(6):
        y_value = floor + tick * (ceiling - floor) / 5
        _, y = xy(10**lo, y_value)
        lines.extend(
            [
                f'<path d="M{left} {y:.2f}H{right}" stroke="#dce4e8"/>',
                f'<text x="{left - 12}" y="{y + 4:.2f}" text-anchor="end" font-size="12">{y_value:.3f}</text>',
            ]
        )
    for tick in range(6):
        x_value = 10 ** (lo + tick * (hi - lo) / 5)
        x, _ = xy(x_value, floor)
        lines.extend(
            [
                f'<path d="M{x:.2f} {bottom}V{top}" stroke="#edf1f3"/>',
                f'<text x="{x:.2f}" y="{bottom + 22}" text-anchor="middle" font-size="12">{x_value:.0f}</text>',
            ]
        )
    lines += [
        f'<path d="M{left} {top}V{bottom}H{right}" fill="none" stroke="#596c77"/>',
        '<text x="475" y="500" text-anchor="middle" font-size="14">p95 retrieval latency (ms, log scale)</text>',
        '<text x="23" y="256" text-anchor="middle" transform="rotate(-90 23 256)" font-size="14">nDCG@10</text>',
    ]
    for point in sorted(points, key=lambda t: t["trial"] in frontier):
        trial = point["trial"]
        _, dcg, _, p95, _, _ = point["values"]
        x, y = xy(p95, dcg)
        colour = "#087d73" if trial in frontier else "#8d9ba4"
        summary = escape(
            f"Trial {trial} · {p95:.2f} ms · nDCG@10 {dcg:.4f}"
            + (f" · {', '.join(selected[trial])}" if trial in selected else "")
        )
        radius = 8 if trial in selected else 5
        lines.append(
            f'<circle cx="{x:.2f}" cy="{y:.2f}" r="{radius}" fill="{colour}" stroke="white">'
            f"<title>{summary}</title></circle>"
        )
    return "\n".join(lines + ["</g></svg>", ""])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument("study", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    with args.output.open("x", encoding="utf8") as out:
        out.write(render(json.loads(args.study.read_text(encoding="utf8"))))
