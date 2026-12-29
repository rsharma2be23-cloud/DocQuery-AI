"""Document-disjoint sufficiency proxy and validation-only model selection."""

from collections import defaultdict
import numpy as np
from langchain_core.documents import Document
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import roc_auc_score, average_precision_score
from backend.services import sufficiency as s
from . import ROOT, REPORT, save, read, digest, workload
from .splits import partitions


def partition(parts):
    # Connected positive components never cross calibration and model selection.
    owner = {}
    for split, rows in parts.items():
        if split == "external":
            continue
        for row in rows:
            for k in row["gold"]:
                if k in owner:
                    assert owner[k] == split
                owner[k] = split
    components = {}
    for row in parts["validation"]:
        merged = set(row["gold"])
        for k in row["gold"]:
            merged.update(components.get(k, ()))
        for k in merged:
            components[k] = merged
    for k, c in components.items():
        owner[k] = "calibration" if int(digest(sorted(c))[:8], 16) % 2 else "selection"
    return owner


def samples():
    parts = partitions()
    owner = partition(parts)
    samples = defaultdict(list)
    used = defaultdict(set)
    for split, rows in parts.items():
        assert digest(rows) == read(REPORT / "split.json")[split]["signature"]
        external = split == "external"
        name = "nfcorpus" if external else "scifact"
        corpus = workload(name)[0]
        for row in rows:
            rec = read(ROOT / name / "deployed" / (row["id"] + ".json"))
            info = rec["info"]
            group = "external" if external else owner[row["gold"][0]]
            assert external or all(owner[k] == group for k in row["gold"])

            def assigned(k):
                if external:
                    return True
                bucket = int(digest(k)[:8], 16) % 10
                return (
                    owner.get(
                        k,
                        (
                            "fit"
                            if bucket < 6
                            else "calibration"
                            if bucket == 6
                            else "selection"
                            if bucket == 7
                            else "held"
                        ),
                    )
                    == group
                )

            ids = list(
                dict.fromkeys(rec["ids"] + [r["chunk_id"] for r in info["rrf_results"]])
            )
            ids = [k for k in ids if assigned(k)]
            gold = set(row["gold"])
            natural = ids[:5]

            def add(keys, kind):
                docs = [
                    Document(
                        page_content=corpus[k], metadata=dict(document_id=k, chunk_id=k)
                    )
                    for k in keys
                ]
                used[group].update(keys)
                samples[group].append(
                    (
                        s.features(row["question"], docs, info),
                        int(bool(gold.intersection(keys))),
                        kind,
                    )
                )

            add(natural, "retrieved")
            if gold.intersection(natural):
                add([k for k in ids if k not in gold][:5], "removed")
    groups = list(used.keys() - {"external"})
    for i, g in enumerate(groups):
        for h in groups[:i]:
            assert used[g].isdisjoint(used[h])
    return samples, {
        g: dict(documents=len(v), fingerprint=digest(sorted(v)))
        for g, v in used.items()
    }


def train(x, y):
    scale = StandardScaler().fit(x)
    linear = LogisticRegression(C=0.3, max_iter=500).fit(scale.transform(x), y)
    rf = RandomForestClassifier(
        n_estimators=40, max_depth=5, min_samples_leaf=8, random_state=43, n_jobs=1
    ).fit(x, y)
    trees = []
    for estimator in rf.estimators_:
        t = estimator.tree_
        trees.append(
            [
                [
                    int(t.feature[i]),
                    float(t.threshold[i]),
                    int(t.children_left[i]),
                    int(t.children_right[i]),
                    float(v[0, 1] / v.sum()),
                ]
                for i, v in enumerate(t.value)
            ]
        )
    models = [
        dict(type="rule"),
        dict(
            type="linear",
            mean=scale.mean_.tolist(),
            scale=scale.scale_.tolist(),
            coef=linear.coef_[0].tolist(),
            bias=float(linear.intercept_[0]),
        ),
        dict(type="forest", trees=trees),
    ]
    for model, expected in zip(
        models[1:], [linear.predict_proba(scale.transform(x)), rf.predict_proba(x)]
    ):
        assert np.allclose([s.raw(model, v) for v in x], expected[:, 1])
    return models


def calibrators(p, y):
    z = [[s.logit(v)] for v in p]
    lr = LogisticRegression(C=10).fit(z, y)
    iso = IsotonicRegression(out_of_bounds="clip").fit(p, y)
    return [
        dict(type="raw"),
        dict(type="platt", a=float(lr.coef_[0, 0]), b=float(lr.intercept_[0])),
        dict(
            type="isotonic", x=iso.X_thresholds_.tolist(), y=iso.y_thresholds_.tolist()
        ),
    ]


def ratio(n, d):
    return float(n / max(1, d))


def metrics(p, y, lo=0.25, hi=0.5):
    answer = p >= hi
    tp = sum(answer & (y == 1))
    fp = sum(answer & (y == 0))
    fn = sum(~answer & (y == 1))
    bins = []
    for i in range(10):
        use = np.minimum((p * 10).astype(int), 9) == i
        if use.any():
            bins.append([int(use.sum()), float(p[use].mean()), float(y[use].mean())])
    return dict(
        n=len(y),
        positive=int(y.sum()),
        precision=ratio(tp, tp + fp),
        recall=ratio(tp, tp + fn),
        f1=ratio(2 * tp, 2 * tp + fp + fn),
        auroc=float(roc_auc_score(y, p)),
        auprc=float(average_precision_score(y, p)),
        brier=float(np.mean((p - y) ** 2)),
        ece=sum(n * abs(a - b) for n, a, b in bins) / len(y),
        bins=bins,
        false_acceptance=ratio(fp, sum(y == 0)),
        false_rejection=ratio(fn, sum(y == 1)),
        coverage=float(answer.mean()),
        abstain=float((p < lo).mean()),
        qualify=float(((p >= lo) & ~answer).mean()),
    )


def plot(split, series, y):
    svg = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="840" height="390" viewBox="0 0 840 390"><rect width="100%" height="100%" fill="white"/><g font-family="Arial" font-size="13" fill="#243451">'
    ]
    for left, title in [
        (55, "Observed sufficiency vs confidence"),
        (480, "False fraction vs answer coverage"),
    ]:
        svg.append(f'<text x="{left}" y="25" font-size="16">{title}</text>')
        for i in range(6):
            v = i / 5
            svg.append(
                f'<path d="M{left} {310 - 260 * v}h280" stroke="#ddd"/><text x="{left - 30}" y="{315 - 260 * v}">{v:.1f}</text><text x="{left + 280 * v - 10}" y="331">{v:.1f}</text>'
            )
    svg.append('<path d="M55 310L335 50" stroke="#999" stroke-dasharray="4 4"/>')
    for i, (label, p) in enumerate(series.items()):
        color = ["#bb4524", "#1767bd", "#168463"][i]
        points = [(a, b) for n, a, b in metrics(p, y)["bins"]]
        risk = []
        for threshold in sorted(set(p), reverse=True):
            a = p >= threshold
            risk.append((a.mean(), 1 - y[a].mean()))
        for left, values in [(55, points), (480, risk)]:
            coords = " ".join(
                f"{left + 280 * x:.1f},{310 - 260 * z:.1f}" for x, z in values
            )
            svg.append(
                f'<polyline points="{coords}" stroke="{color}" stroke-width="2" fill="none"/>'
            )
        svg.append(f'<text x="{55 + 250 * i}" y="367" fill="{color}">{label}</text>')
    (REPORT / f"reliability-{split}.svg").write_text(
        "".join(svg) + "</g></svg>", encoding="utf8"
    )


def main():
    data, documents = samples()
    x = {g: [r[0] for r in rows] for g, rows in data.items()}
    y = {g: np.array([r[1] for r in rows]) for g, rows in data.items()}
    report = dict(documents=documents, signature=digest(data), comparison={})
    options = {}
    for model in train(x["fit"], y["fit"]):
        raw = {g: [s.raw(model, v) for v in values] for g, values in x.items()}
        for cal in calibrators(raw["calibration"], y["calibration"]):
            key = model["type"] + "-" + cal["type"]
            prob = {
                g: np.array([s.calibrate(cal, p) for p in values])
                for g, values in raw.items()
            }
            report["comparison"][key] = {
                g: metrics(prob[g], y[g]) for g in ("selection", "held", "external")
            }
            options[key] = (model, cal, prob)
    key = min(options, key=lambda k: report["comparison"][k]["selection"]["brier"])
    model, cal, prob = options[key]
    p = prob["selection"]
    labels = y["selection"]
    # Maximize validation coverage with at least 90% precision and ten accepts.
    feasible = [
        v / 100
        for v in range(50, 101)
        if sum(p >= v / 100) >= 10 and labels[p >= v / 100].mean() >= 0.90
    ]
    hi = min(feasible, default=0.95)
    lo = max(
        (
            v / 100
            for v in range(1, 50)
            if sum(p < v / 100) >= 10 and labels[p < v / 100].mean() <= 0.10
        ),
        default=0.10,
    )
    artifact = dict(
        schema=s.SCHEMA,
        fields=s.FIELDS,
        model=model,
        calibration=cal,
        thresholds=[lo, hi],
    )
    report.update(
        selected=key,
        thresholds=[lo, hi],
        model_hash=digest(artifact),
        counts={g: [len(v), int(v.sum())] for g, v in y.items()},
    )
    for g in ("selection", "held", "external"):
        mask = np.array([r[2] == "retrieved" for r in data[g]])
        report[g] = dict(
            challenge=metrics(prob[g], y[g], lo, hi),
            retrieved=metrics(prob[g][mask], y[g][mask], lo, hi),
        )
        if g != "selection":
            plot(g, {k: v[2][g] for k, v in options.items() if v[0] is model}, y[g])
    save(ROOT / "sufficiency.json", artifact)
    save(REPORT / "calibration.json", report)
    print(key, lo, hi, report["counts"])
    for g in ("selection", "held", "external"):
        print(g, {k: v for k, v in report[g]["challenge"].items() if k != "bins"})


if __name__ == "__main__":
    main()
