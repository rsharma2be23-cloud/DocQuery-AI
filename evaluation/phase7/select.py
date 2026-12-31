"""Development selection and calibration gate. No test source access."""

from . import OUT, ROOT, read, save
from .data import DEV, dataset
from .combine import GRID, compare
from .candidates import report, features
from .tournament import score_run
from backend.services.quality_ranking import rerank, order
import numpy as np
import sys


def shortlist():
    for b in ("granite", "duo"):
        for model, depth in (("L4-cuda", 50), ("ettin", 20)):
            for d in DEV:
                compare(d, b, model, depth, 64)
    specs = {}
    for k in GRID:
        specs[k] = [k, None, 20, 0]
    for b in ("granite", "duo", "hybrid", "hardmix"):
        for m in ("L4-cuda", "ettin"):
            for k in [20, 50] if m == "L4-cuda" else [20]:
                for w in (0.15, 0.25, 0.35, 0.5):
                    specs[f"{b}-{m}-{k}-{w}"] = [b, m, k, w]
    values = {}
    for name, spec in specs.items():
        results = [read(OUT / f"F-{d}-{name}.json") for d in DEV]
        values[name] = dict(
            spec=spec,
            domains=[a["mean"]["ndcg@10"] for a in results],
            pooled=float(np.mean([a["mean"]["ndcg@10"] for a in results])),
            recall=float(np.mean([a["mean"]["recall@10"] for a in results])),
        )
    ranking = sorted(values, key=lambda k: -values[k]["pooled"])
    # Advance the best two first stages and best variant per pool and reranker.
    chosen = []
    seen = set()
    for name in ranking:
        branch, model, _, _ = specs[name]
        cat = (branch, model)
        if cat in seen:
            continue
        if model is None and len([n for n in chosen if specs[n][1] is None]) >= 2:
            continue
        seen.add(cat)
        chosen.append(name)
    print([(n, round(values[n]["pooled"], 4)) for n in chosen])
    save(OUT / "shortlist.json", dict(ranking=ranking, chosen=chosen, values=values))


def calibration():
    plan = read(OUT / "shortlist.json")
    valid = {}
    for d in DEV:
        docs, rows = dataset(d)
        keys = np.array(list(docs))
        for name in list(dict.fromkeys(plan["chosen"] + ["bare", "hybrid"])):
            b, m, k, w = plan["values"][name]["spec"]
            x, cost = features(d, b)
            orders = []
            times = []
            if m:
                full = 50 if m == "L4-cuda" else 20
                path = ROOT / f"C-{d}-{b}-{m}-{full}-96.npz"
                if not path.exists():
                    score_run(d, b, m, full, 96)
                with np.load(path) as z:
                    scores = z["scores"]
                    ms = z["ms"]
            for i in range(64, 96):
                j = order(x[i], k)
                if m:
                    j = j[rerank(x[i][j], scores[i, :k], w)]
                orders.append(keys[j])
                times.append(cost[i] + (ms[i] if m else 0))
            path = OUT / f"cal-{d}-{name}.json"
            report(
                path,
                rows[64:],
                orders,
                times,
                cost="replay using full 50 L4 or 20 Ettin",
            )
            valid.setdefault(name, []).append(read(path)["mean"]["ndcg@10"])
    save(OUT / "calibration.json", valid)


if __name__ == "__main__":
    {"shortlist": shortlist, "calibrate": calibration}[sys.argv[1]]()
