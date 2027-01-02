"""Paired inference from saved predictions, with no selection loop."""

import sys
import numpy as np
from evaluation.phase7.results import adjusted
from evaluation.phase4c.metrics import paired
from .. import TEST, DEV, OUT, OLD, average, latency, read, report

METRICS = ("ndcg@1", "ndcg@10", "rr@10", "recall@10", "candidate_recall", "ap@20")


def contrast(before, after, test=False):
    r = paired(before, after)
    delta = np.array(after, dtype=float) - before
    r["relative"] = r["delta"] / float(np.mean(before)) if np.mean(before) else None
    if test:
        rng = np.random.default_rng(43)
        extreme = 0
        for _ in range(100):
            signs = 2 * rng.integers(2, size=(100, len(before)), dtype=np.int8) - 1
            extreme += int(
                (np.abs((signs * delta).mean(1)) >= abs(r["delta"]) - 1e-12).sum()
            )
        r["p"] = (1 + extreme) / 10001
    return r


def collect(domains):
    history = domains == DEV
    arms = (
        ["balanced", "maximum", "challenger"]
        if history
        else ["balanced", "maximum", "replay", "hybrid", "challenger"]
    )
    out = {}
    pooled = {a: [] for a in arms}
    for d in (*domains, "pooled"):
        if d != "pooled":
            groups = {}
            for a in arms:
                old = history and a != "challenger"
                path = OLD / f"G-{d}-{a}.json" if old else OUT / f"I-{d}-{a}.json"
                rows = read(path)["rows"]
                groups[a] = rows
                pooled[a] += rows
        else:
            groups = pooled
        metrics = {}
        for a, items in groups.items():
            ms = [r["ms"] for r in items if not r["error"]]
            metrics[a] = dict(
                n=len(items),
                quality=average([r["scores"] for r in items]),
                failures=len(items) - len(ms),
                ms=latency(ms),
                qps=1000 * len(ms) / sum(r["ms"] for r in items),
            )
        diff = {}
        for a, b in [
            ("challenger", "maximum"),
            ("challenger", "balanced"),
            ("replay", "balanced"),
            ("replay", "maximum"),
            ("hybrid", "replay"),
            ("challenger", "hybrid"),
        ]:
            if a not in arms or b not in arms:
                continue
            assert [r["id"] for r in groups[a]] == [r["id"] for r in groups[b]]
            diff[f"{a}-{b}"] = {
                k: contrast(
                    *[[r["scores"][k] for r in groups[u]] for u in (b, a)],
                    test=k == "ndcg@10",
                )
                for k in METRICS
            }
        out[d] = dict(profiles=metrics, paired=diff)
    out["macro"] = {
        a: average([out[d]["profiles"][a]["quality"] for d in domains]) for a in arms
    }
    return out


def main():
    fresh = collect(TEST)
    pool = fresh["pooled"]
    perf = pool["profiles"]
    delta = pool["paired"]["challenger-maximum"]
    gain = delta["ndcg@10"]
    no_errors = not any(v["failures"] for v in perf.values())
    ratio = perf["replay"]["ms"]["p95"] / perf["balanced"]["ms"]["p95"]
    eff = pool["paired"]["replay-balanced"]["ndcg@10"]
    gates = dict(
        efficiency=bool(no_errors and ratio < 0.90 and eff["ci95"][0] > -0.01),
        p95_ratio=ratio,
    )
    report("retrieval", dict(**fresh, gates=gates.copy()))
    if "partial" not in sys.argv:
        qa = read(OUT / "I-qa.json")
        contrasts = {}
        for name, flag in [("far", True), ("coverage", False)]:
            subset = [r for r in qa["rows"] if r["negative"] == flag]
            contrasts[name] = contrast(
                *[[int(r[k]) for r in subset] for k in ("guard", "reader")], test=True
            )
            groups = sorted({r["article"] for r in subset})
            counts = np.array(
                [
                    [
                        sum(
                            int(r["reader"]) - int(r["guard"])
                            for r in subset
                            if r["article"] == a
                        ),
                        sum(r["article"] == a for r in subset),
                    ]
                    for a in groups
                ]
            )
            samples = counts[
                np.random.default_rng(43).integers(
                    len(groups), size=(2000, len(groups))
                )
            ].sum(1)
            contrasts[name]["article_ci95"] = np.percentile(
                samples[:, 0] / samples[:, 1], [2.5, 97.5]
            ).tolist()
        holm = adjusted(dict(ndcg=gain["p"], far=contrasts["far"]["p"]))
        gates.update(
            holm=holm,
            qa=contrasts,
            quality=bool(
                holm["ndcg"] < 0.05
                and gain["ci95"][0] > 0
                and no_errors
                and delta["candidate_recall"]["delta"] >= -0.01
                and all(
                    fresh[d]["paired"]["challenger-maximum"]["ndcg@10"]["delta"]
                    >= -0.02
                    for d in TEST
                )
            ),
            reader=bool(
                holm["far"] < 0.05
                and contrasts["far"]["ci95"][1] < 0
                and contrasts["coverage"]["delta"] >= -0.03
                and qa["reader"]["coverage"] >= 0.60
            ),
        )
        report("historical", collect(DEV))
        report("confirmation", dict(**fresh, gates=gates))
    print(
        {
            a: (
                round(v["quality"]["ndcg@10"], 5),
                round(v["ms"]["p95"], 2),
                v["failures"],
            )
            for a, v in perf.items()
        }
    )
    print(gates, gain, eff)


if __name__ == "__main__":
    main()
