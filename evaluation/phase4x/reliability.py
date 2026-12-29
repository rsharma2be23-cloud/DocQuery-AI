"""Out-of-domain proxy risk and actual synthetic claim checks, kept separate."""

from collections import Counter
import json
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from evaluation.phase2 import timed
from evaluation.phase3 import read
from evaluation.phase3.calibration import samples, metrics
from evaluation.phase3.reliability import fixture, guarded, judge, summary
from evaluation.phase3.workloads import CASES
from . import REPORT, stats, publish


def risk():
    groups, meta = samples()

    def arrays(split):
        return np.array([x for x, y, _ in groups[split]]), np.array(
            [y for x, y, _ in groups[split]]
        )

    x, y = arrays("fit")
    scale = StandardScaler().fit(x)
    lr = LogisticRegression(C=0.2, max_iter=500).fit(scale.transform(x), y)
    rf = RandomForestClassifier(
        n_estimators=80, min_samples_leaf=12, max_depth=5, random_state=43, n_jobs=1
    ).fit(x, y)

    def features(z):
        scaled = scale.transform(z)
        a = lr.predict_proba(scaled)[:, 1]
        b = rf.predict_proba(z)[:, 1]
        return np.column_stack(
            [(a + b) / 2, np.abs(a - b), np.max(np.minimum(abs(scaled), 8), axis=1)]
        )

    z, ycal = arrays("calibration")
    model = LogisticRegression(C=3).fit(features(z), ycal)
    z, ys = arrays("selection")
    p = model.predict_proba(features(z))[:, 1]
    # Highest validation F1 with at least 40 percent coverage.
    choices = [
        (metrics(p, ys, hi=t)["f1"], float(t))
        for t in np.arange(0.1, 0.91, 0.05)
        if (p >= t).mean() >= 0.4
    ]
    _, t = max(choices)
    result = {}
    for split in ("selection", "held", "external"):
        x, y = arrays(split)
        f = features(x)
        result[split] = {}
        for name, p in (("mean", f[:, 0]), ("stacked", model.predict_proba(f)[:, 1])):
            result[split][name] = metrics(p, y, lo=0, hi=t) | dict(
                risk={
                    str(c): float(
                        1 - y[np.argsort(-p, kind="stable")[: round(len(y) * c)]].mean()
                    )
                    for c in (0.4, 0.6, 0.8, 1)
                }
            )
    return dict(proxy=result, threshold=t, metadata=meta)


def verification():
    result = {}
    for arm in ("full", "dedup", "json"):
        runs = [r for r in read(REPORT / "qwen.json")["records"] if r["mode"] == arm]
        rows = []
        actions = Counter()
        times = []
        for i, ((kind, q, lines, gold), run) in enumerate(
            zip(CASES, runs, strict=True), 1
        ):
            assert run["id"] == i
            docs, refs, auth = fixture(i, lines)
            raw = run["raw"]
            if arm == "json" and not run["malformed"]:
                value = json.loads(raw)
                raw = value["answer"] + "".join(f" [{k}]" for k in value["sources"])
            (claims, action), ms = timed(
                lambda: guarded(q, raw, refs, auth, docs, q.startswith("Compare "))
            )
            times.append(ms)
            actions[action] += 1
            rows.append(
                judge(claims, refs, gold, {"E1"} if i in (19, 21, 22, 24) else set())
            )
        result[arm] = summary(rows) | dict(
            actions=dict(actions), verification_ms=stats(times)
        )
    return result


if __name__ == "__main__":
    result = risk() | dict(guarded=verification())
    publish("reliability", result)
    print(result["guarded"]["json"], result["threshold"])
