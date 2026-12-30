"""Generate accessible static frontiers from published results. No plotting dependency."""

from math import log10
from pathlib import Path
import json
from . import REPORT


def load(key):
    return json.loads((REPORT / (key + ".json")).read_text())


def frontier(points):
    return {
        k
        for k, (x, y) in points.items()
        if not any(a <= x and b >= y and (a < x or b > y) for a, b in points.values())
    }


def chart(title, groups, filename):
    svg = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="900" height="{100 + 260 * len(groups)}" role="img" aria-label="{title}">',
        '<rect width="100%" height="100%" fill="#f8fafc"/><g font-family="Segoe UI, sans-serif" fill="#172554">',
        f'<text x="24" y="32" font-size="22" font-weight="bold">{title}</text>',
        '<text x="24" y="58" font-size="14">Higher nDCG@10 and lower p95 are better. Teal marks the measured frontier. Latency uses a log axis.</text>',
    ]
    for i, (name, points) in enumerate(groups.items()):
        xs, ys = zip(*points.values())
        lo = log10(min(xs)) - 0.08
        hi = log10(max(xs)) + 0.08
        low = min(ys) - 0.006
        high = max(ys) + 0.006

        def loc(k):
            x, y = points[k]
            return 90 + 415 * (log10(x) - lo) / (hi - lo), 192 - 146 * (y - low) / (
                high - low
            )

        line = sorted(frontier(points), key=points.get)
        svg.extend(
            [
                f'<g transform="translate(0 {78 + 260 * i})" font-size="14">',
                f'<text x="24" y="19" font-weight="bold">{name}</text>',
            ]
        )
        for j in range(4):
            y = 192 - 146 * j / 3
            svg.append(
                f'<path d="M85 {y}h430" stroke="#cbd5e1"/><text x="24" y="{y + 5}">{low + (high - low) * j / 3:.3f}</text>'
            )
            svg.append(
                f'<text x="{90 + 415 * j / 3}" y="218" text-anchor="middle">{10 ** (lo + (hi - lo) * j / 3):.1f} ms</text>'
            )
        coords = " ".join("%g,%g" % loc(k) for k in line)
        svg.append(
            f'<polyline points="{coords}" stroke="#0d9488" stroke-width="2" fill="none"/>'
        )
        svg.append(
            '<text x="555" y="23" font-weight="bold">Configuration</text><text x="734" y="23">p95 ms</text><text x="812" y="23">nDCG</text>'
        )
        for j, k in enumerate(points):
            x, y = loc(k)
            a, b = points[k]
            color = "#0f766e" if k in line else "#64748b"
            svg.append(
                f'<circle cx="{x}" cy="{y}" r="5" fill="{color}"><title>{k}</title></circle><g fill="{color}" transform="translate(0 {53 + 26 * j})"><text x="555">{k}</text><text x="734">{a:.2f}</text><text x="812">{b:.4f}</text></g>'
            )
        svg.append("</g>")
    Path("docs/" + filename + ".svg").write_text(
        "\n".join(svg + ["</g></svg>"]) + "\n", encoding="utf8"
    )


def main():
    groups = {}
    for name in ("nfcorpus", "scifact", "finance"):
        r = load("pool-" + name)
        groups[name + "  /  " + str(r["n"]) + " queries"] = {
            k: (v["ms"]["p95"], v["quality"]["ndcg@10"]) for k, v in r["arms"].items()
        }
    chart("Candidate search on development corpora", groups, "phase4y-candidates")
    late = load("late") | {"finance": load("late-finance")}
    gpu = load("gpu")
    groups = {}
    for s, v in late.items():
        points = {
            k: (r["ms"]["p95"], r["quality"]["ndcg@10"]) for k, r in v["arms"].items()
        }
        if gpu[s]["n"] == v["n"]:
            points["CUDA FP16"] = (gpu[s]["fp16_ms"]["p95"], gpu[s]["fp16"]["ndcg@10"])
        groups[s + "  /  " + str(v["n"]) + " queries"] = points
    chart("Ranking only, with document tokens precomputed", groups, "phase4y-ranking")


if __name__ == "__main__":
    main()
