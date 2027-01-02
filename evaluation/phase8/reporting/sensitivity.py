"""Supplementary paired latency uncertainty and matched generation slice."""

import numpy as np
from .. import TEST, OUT, report, read


def run():
    result = {}
    for a, b in [("balanced", "replay"), ("maximum", "challenger")]:
        groups = [
            [row for d in TEST for row in read(OUT / f"I-{d}-{arm}.json")["rows"]]
            for arm in (a, b)
        ]
        assert [r["id"] for r in groups[0]] == [r["id"] for r in groups[1]]
        assert all(not r["error"] for group in groups for r in group)
        x, y = (np.array([r["ms"] for r in group]) for group in groups)
        rng = np.random.default_rng(43)
        ids = rng.integers(len(x), size=(2000, len(x)))
        u, v = (np.percentile(z[ids], 95, axis=1) for z in (x, y))
        result[b] = dict(
            reference=a,
            p95_delta=float(np.percentile(y, 95) - np.percentile(x, 95)),
            p95_delta_ci95=np.percentile(v - u, [2.5, 97.5]).tolist(),
            relative_ci95=np.percentile(v / u - 1, [2.5, 97.5]).tolist(),
            faster=int((y < x).sum()),
            ties=int((y == x).sum()),
            slower=int((y > x).sum()),
        )
    raw = read(OUT / "I-generated.json")["rows"]
    qa = read(OUT / "I-qa.json")["rows"][: len(raw)]
    assert [(r["id"], r["negative"]) for r in raw] == [
        (r["id"], r["negative"]) for r in qa
    ]
    result["diagnostic"] = {
        a: dict(
            accepted=sum(r[a] for r in qa),
            false_accept=sum(r[a] and r["negative"] for r in qa),
        )
        for a in ("guard", "reader")
    }
    result["diagnostic"]["raw"] = dict(
        exact_cited=sum(r["exact"] and r["cited"] for r in raw),
        copied_cited=sum(r["copied"] and r["cited"] for r in raw),
    )
    report("sensitivity", result)
    print(result)


if __name__ == "__main__":
    run()
