"""Dependency-free SVG, keep cohorts and timing regimes separate."""

from math import log10
from pathlib import Path
from . import OUT, read, save

COLORS = dict(
    cpu="#64748b",
    fast="#0369a1",
    bare="#8958ac",
    hybrid="#be256d",
    balanced="#057768",
    maximum="#b54c19",
)
LABELS = dict(
    cpu="CPU L2",
    fast="Fast L4",
    bare="Granite alone",
    hybrid="Hybrid",
    balanced="Balanced",
    maximum="Maximum",
)


def frontier(profiles, metric):
    ordered = sorted(
        profiles,
        key=lambda a: (
            profiles[a]["latency_ms"]["p95"],
            -profiles[a]["quality"][metric],
        ),
    )
    best = -1
    keep = []
    for arm in ordered:
        value = profiles[arm]["quality"][metric]
        if value > best:
            keep.append(arm)
            best = value
    return keep


def plot(group):
    data = read(OUT / (group + ".json"))
    runs = data["pooled"]["profiles"]
    if group == "confirmation":
        for aux in ("bare", "hybrid"):
            if any(runs[aux] == runs[tag] for tag in ("balanced", "maximum")):
                del runs[aux]
    n = runs["fast"]["n"]
    title = (
        "Public confirmation" if group == "confirmation" else "Historical regression"
    )
    note = (
        "Serial warm calls, two full corpora"
        if group == "confirmation"
        else "Three full corpora. Earlier CPU and Fast timings are archival."
    )
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1040 548" role="img"><title>{title} ?? ranking quality and search cost</title><rect width="1040" height="548" rx="14" fill="#f8fafc"/>'
    ]

    def label(x, y, t, fill="#193249", size=15, weight=400, anchor="start"):
        parts.append(
            f'<text x="{x}" y="{y}" fill="{fill}" font-family="Arial,sans-serif" font-weight="{weight}" font-size="{size}" text-anchor="{anchor}">{t}</text>'
        )

    def line(x, y, u, v, color="#d8e2ea", width=1):
        parts.append(
            f'<path d="M{x},{y} L{u},{v}" stroke="{color}" stroke-width="{width}"/>'
        )

    label(40, 48, f"{title}  /  {n:,} queries", size=27, weight=700)
    label(40, 77, note + "  ??  Lower latency is better.", size=16)
    low = min(log10(a["latency_ms"]["p95"]) for a in runs.values()) - 0.13
    high = max(log10(a["latency_ms"]["p95"]) for a in runs.values()) + 0.13
    fronts = {}
    for offset, metric, text in [
        (0, "ndcg@10", "Ranking  /  nDCG@10"),
        (510, "recall@10", "Coverage  /  Recall@10"),
    ]:
        label(45 + offset, 132, text, size=19, weight=700)
        miny = max(0, min(a["quality"][metric] for a in runs.values()) - 0.03)
        maxy = min(1, max(a["quality"][metric] for a in runs.values()) + 0.03)
        for i in range(5):
            y = 354 - 46 * i
            label(
                65 + offset,
                y + 5,
                f"{miny + (maxy - miny) * i / 4:.2f}",
                size=13,
                anchor="end",
            )
            line(75 + offset, y, 480 + offset, y)
            x = 75 + offset + 405 * i / 4
            label(
                x,
                377,
                f"{10 ** (low + (high - low) * i / 4):.0f}",
                size=13,
                anchor="middle",
            )
        label(
            278 + offset,
            402,
            "p95 milliseconds  ??  log scale",
            size=14,
            anchor="middle",
        )
        pts = {
            k: (
                75
                + offset
                + 405 * (log10(r["latency_ms"]["p95"]) - low) / (high - low),
                354 - 184 * (r["quality"][metric] - miny) / (maxy - miny),
            )
            for k, r in runs.items()
        }
        keep = frontier(runs, metric)
        fronts[metric] = keep
        if group == "confirmation":
            for a, b in zip(keep, keep[1:]):
                line(*pts[a], *pts[b], "#7b8997", 2)
        for i, (k, (x, y)) in enumerate(pts.items(), 1):
            parts.append(
                f'<circle cx="{x}" cy="{y}" r="10" fill="{COLORS[k]}" stroke="white" stroke-width="2"/>'
            )
            label(x, y + 4, i, "white", 12, 700, "middle")
    for i, (k, r) in enumerate(runs.items()):
        x = 36 + i * (990 // len(runs))
        label(x, 448, f"{i + 1}  {LABELS[k]}", COLORS[k], 17, 700)
        label(
            x, 474, f"{r['quality']['ndcg@10']:.4f}  /  {r['quality']['recall@10']:.4f}"
        )
        label(x, 498, f"{r['latency_ms']['p95']:.1f} ms", size=14)
    label(
        40,
        530,
        "Legend shows nDCG / Recall and p95. "
        + (
            "Lines connect non-dominated observations."
            if group == "confirmation"
            else "No shared latency frontier across dates."
        ),
        size=14,
    )
    parts.append("</svg>")
    Path(f"docs/phase7-{group}.svg").write_text("\n".join(parts), encoding="utf8")
    if group == "confirmation":
        save(OUT / "frontiers.json", fronts)


if __name__ == "__main__":
    for group in ("confirmation", "historical"):
        plot(group)
